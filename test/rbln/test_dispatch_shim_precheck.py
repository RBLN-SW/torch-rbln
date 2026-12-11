# Owner(s): ["module: PrivateUse1"]

"""Test suite for the C++ dispatch shim's pre-check behavior.

The shim short-circuits to the CPU fallback path on these conditions
(see `DispatchShim.cpp::quick_fallback_check`):

  1. any input tensor whose dtype is not float16 (with a per-op
     `skip_dtype_args` allowlist for typed inputs e.g. bool predicates),
  2. all input tensors are scalar (ndim == 0),
  3. any input tensor contains NaN or Inf, when ``TORCH_RBLN_CHECK_NAN_INF=ON``,
     deploy mode is off, and ``nan_inf`` / ``all`` fallback checks are not disabled.
     The C++ scan runs before warm-cache lookup; the Python path uses the same gates.

``TORCH_RBLN_DEV_DISABLE_OP_CPU_FALLBACK`` turns these off by case (``dtype``,
``scalar``, ``nan_inf`` or ``all``), as it does the Python checks.

Two important non-trivial properties:

  * Wrapped Python scalars (0-dim tensors with `is_wrapped_number=True`)
    must be skipped from the dtype check so that `tensor + 1.0` does not
    incorrectly trip the shortcut.
  * Storage-offset != 0 contiguous inputs must NOT short-circuit; they
    must fall through to the Python wrapper which dispatches via
    `cpu_fallback_path` (this preserves correctness on the rebel runtime
    — see in-source notes in DispatchShim.cpp).

These tests are end-to-end (drive a real op through the registered
shim) so they catch regressions in either the C++ pre-check or the Python
wrapper path together.
"""

import math
import os
from contextlib import contextmanager
from unittest import mock

import pytest
import torch
from torch.testing._internal.common_device_type import dtypes, instantiate_device_type_tests
from torch.testing._internal.common_utils import parametrize, run_tests, TestCase

from test.utils import SUPPORTED_DTYPES
from torch_rbln import _C
from torch_rbln._internal.compile_cache import _compiled_op_cache
from torch_rbln._internal.device_arch_utils import is_atom_device
from torch_rbln._internal.ops_utils import can_use_out_tensor_directly, get_fallback_reason


def _dispatch_counts() -> tuple[int, int, int, int]:
    """(n_total, n_fallback, n_warm_hit, n_miss) from the dispatch-shim diagnostics."""
    d = _C._dispatch_shim_diag_dump()
    return d[0], d[1], d[2], d[3]


class TestBoolOperandGate(TestCase):
    def test_only_predicates_are_exempt_from_dtype_matching(self):
        cond = torch.ones(64, dtype=torch.bool)
        x = torch.ones(64, dtype=torch.bfloat16)
        self.assertIsNone(get_fallback_reason((cond, x, x), skip_dtype_args=(0,)))
        self.assertIsNone(get_fallback_reason((x, cond, 5.0), skip_dtype_args=(1,)))
        self.assertEqual(get_fallback_reason((cond, x, x.half()), skip_dtype_args=(0,)), "dtype")
        self.assertEqual(get_fallback_reason((cond, x.double(), x.double()), skip_dtype_args=(0,)), "dtype")
        self.assertEqual(get_fallback_reason((cond, x, x)), "dtype")

    def test_out_may_alias_only_the_reusable_input(self):
        x = torch.ones(64)
        y = torch.ones(64)
        mask = torch.ones(64, dtype=torch.bool)
        self.assertTrue(can_use_out_tensor_directly((x, mask, 5.0), {"out": y}, reusable=x))
        self.assertTrue(can_use_out_tensor_directly((x, mask, 5.0), {"out": x}, reusable=x))
        self.assertFalse(can_use_out_tensor_directly((x, mask, 5.0), {"out": x}))
        self.assertFalse(can_use_out_tensor_directly((x, mask, 5.0), {"out": x}, reusable=mask))
        self.assertFalse(can_use_out_tensor_directly((x, mask, x.view(64)), {"out": x}, reusable=x))
        self.assertFalse(can_use_out_tensor_directly((x, mask, 5.0), {"out": x.view(64)}, reusable=x))


@pytest.mark.npu(count=1)
class TestBoolOperandCompilation(TestCase):
    @pytest.fixture(autouse=True)
    def use_default_scan_policy(self, monkeypatch):
        monkeypatch.delenv("TORCH_RBLN_CHECK_NAN_INF", raising=False)
        monkeypatch.delenv("TORCH_RBLN_DEPLOY", raising=False)
        monkeypatch.delenv("TORCH_RBLN_DEV_DISABLE_OP_CPU_FALLBACK", raising=False)

    def setUp(self):
        _C._warmcache_clear()
        _C._dispatch_fallback_by_op_reset()

    @dtypes(*SUPPORTED_DTYPES)
    def test_where_compiles_and_warm_hit_reads_updated_input(self, device, dtype):
        x_cpu = torch.arange(256, dtype=dtype).reshape(4, 64)
        mask_cpu = torch.arange(256).reshape(4, 64) % 2 == 0
        x, mask = x_cpu.to(device), mask_cpu.to(device)
        y = torch.full((4, 64), -3.0, dtype=dtype, device=device)
        expected = torch.where(mask_cpu, x_cpu, torch.full_like(x_cpu, -3.0))
        size = _C._warmcache_size()
        self.assertEqual(torch.where(mask, x, y).cpu(), expected)
        self.assertGreater(_C._warmcache_size(), size, "where did not install a compiled runtime")
        hits = _dispatch_counts()[2]
        self.assertEqual(torch.where(mask, x, y).cpu(), expected)
        self.assertGreater(_dispatch_counts()[2], hits, "where did not use the warm cache")
        y.fill_(7.0)
        hits = _dispatch_counts()[2]
        self.assertEqual(torch.where(mask, x, y).cpu(), torch.where(mask_cpu, x_cpu, torch.full_like(x_cpu, 7.0)))
        self.assertGreater(_dispatch_counts()[2], hits)
        self.assertFalse(
            any(name.startswith("aten::where") for name, count in _C._dispatch_fallback_by_op() if count),
            "where used dispatch CPU fallback",
        )

    @dtypes(*SUPPORTED_DTYPES)
    def test_masked_fill_inplace_reuses_program_without_copy_back(self, device, dtype):
        x_cpu = torch.arange(256, dtype=dtype).reshape(4, 64)
        mask_cpu = torch.arange(256).reshape(4, 64) % 2 == 0
        x, mask = x_cpu.to(device), mask_cpu.to(device)
        compiled = len(_compiled_op_cache)
        ptr = x.data_ptr()
        self.assertIs(x.masked_fill_(mask, 5.0), x)
        self.assertEqual(x.data_ptr(), ptr)
        self.assertEqual(x.cpu(), x_cpu.masked_fill(mask_cpu, 5.0))
        self.assertGreater(len(_compiled_op_cache), compiled, "masked_fill_ did not compile")
        compiled = len(_compiled_op_cache)
        y_cpu = x_cpu + 1
        y = y_cpu.to(device)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
            self.assertIs(y.masked_fill_(mask, 5.0), y)
            torch.rbln.synchronize()
        self.assertEqual(y.cpu(), y_cpu.masked_fill(mask_cpu, 5.0))
        self.assertEqual(len(_compiled_op_cache), compiled)
        self.assertNotIn("aten::copy_", [event.key for event in prof.key_averages()])

    @dtypes(*SUPPORTED_DTYPES)
    @parametrize("layout", ["full", "row_prefix", "row_offset", "transposed", "column_slice"])
    def test_masked_fill_inplace_self_reuse_contract(self, device, dtype, layout):
        # ``self`` is bound as the output only when it reaches the compiler as-is;
        # a rewritten view takes the copy-back path. Both keep in-place semantics.
        views = {
            "full": lambda t: t,
            "row_prefix": lambda t: t[:2],
            "row_offset": lambda t: t[1:3],
            "transposed": lambda t: t.T,
            "column_slice": lambda t: t[:, :32],
        }
        bound = layout in ("full", "row_prefix")
        base_cpu = torch.arange(4 * 64, dtype=dtype).reshape(4, 64)
        # First call compiles; the copy-back check below profiles the warm call.
        views[layout](base_cpu.to(device)).masked_fill_(views[layout](base_cpu).to(device) > 100, -7.0)
        base = base_cpu.to(device)
        x, x_cpu = views[layout](base), views[layout](base_cpu)
        mask, mask_cpu = x > 100, x_cpu > 100
        ptr, shape = x.data_ptr(), x.shape
        torch.rbln.synchronize()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
            self.assertIs(x.masked_fill_(mask, -7.0), x)
            torch.rbln.synchronize()
        x_cpu.masked_fill_(mask_cpu, -7.0)
        self.assertEqual(x.data_ptr(), ptr)
        self.assertEqual(x.shape, shape)
        self.assertEqual(base.cpu(), base_cpu)
        copied = "aten::copy_" in [event.key for event in prof.key_averages()]
        self.assertEqual(copied, not bound, f"{layout}: copy-back {'missing' if bound else 'expected'}")

    @dtypes(*SUPPORTED_DTYPES)
    @parametrize("scan_enabled", [False, True])
    def test_masked_fill_neg_inf_respects_scan_policy(self, device, dtype, scan_enabled):
        # With the scan off the fill runs on the device, which has no infinities
        # for float32, nor for bfloat16 on CA devices; -inf comes back saturated.
        inf_kept = scan_enabled or not (dtype == torch.float32 or (dtype == torch.bfloat16 and is_atom_device()))
        x_cpu = torch.arange(256, dtype=dtype).reshape(4, 64)
        mask_cpu = torch.arange(256).reshape(4, 64) % 2 == 0
        x, mask = x_cpu.to(device), mask_cpu.to(device)
        compiled = len(_compiled_op_cache)
        with mock.patch.dict(os.environ, {"TORCH_RBLN_CHECK_NAN_INF": "ON"} if scan_enabled else {}):
            x.masked_fill_(mask, -float("inf"))
        if inf_kept:
            self.assertEqual(x.cpu(), x_cpu.masked_fill(mask_cpu, -float("inf")))
        if scan_enabled:
            self.assertEqual(len(_compiled_op_cache), compiled)
        else:
            self.assertGreater(len(_compiled_op_cache), compiled, "default-off -inf fill did not compile")
        fell_back = any(name.startswith("aten::masked_fill") for name, count in _C._dispatch_fallback_by_op() if count)
        self.assertEqual(fell_back, scan_enabled)

    @dtypes(*SUPPORTED_DTYPES)
    def test_where_permuted_operand_with_scalar_matches_cpu(self, device, dtype):
        # The pinned compiler crashes on a permuted operand next to a 0-dim operand; the
        # handler makes the inputs contiguous first (TODO: that guard will be removed;
        # this test must keep passing without it).
        # Values stay below 1024, which the device's float32 format holds exactly.
        a_cpu = (torch.arange(64 * 128) % 1000).to(dtype).reshape(64, 128)
        a = a_cpu.to(device)
        cond_cpu, cond = a_cpu.T > 100, a.T > 100
        self.assertEqual(torch.where(cond, -1.0, a.T).cpu(), torch.where(cond_cpu, -1.0, a_cpu.T))
        self.assertEqual(torch.where(cond, a.T, 0.0).cpu(), torch.where(cond_cpu, a_cpu.T, 0.0))
        self.assertEqual(torch.where(cond.contiguous(), 1.0, a.T).cpu(), torch.where(cond_cpu, 1.0, a_cpu.T))

    @dtypes(*SUPPORTED_DTYPES)
    def test_masked_fill_empty_self_with_scalar_mask_skips_compile(self, device, dtype):
        # The OpInfo harness applies a 0-dim mask to an empty sample; the program
        # must not be compiled (runtime creation fails on an empty input).
        compiled = len(_compiled_op_cache)
        x = torch.empty(0, dtype=dtype, device=device)
        mask = torch.ones((), dtype=torch.bool, device=device)
        self.assertIs(x.masked_fill_(mask, 0), x)
        self.assertEqual(x.shape, (0,))
        out = torch.masked_fill(torch.empty(0, 3, dtype=dtype, device=device), mask, 1.0)
        self.assertEqual(out.shape, (0, 3))
        self.assertEqual(out.dtype, dtype)
        self.assertEqual(len(_compiled_op_cache), compiled)

    @dtypes(*SUPPORTED_DTYPES)
    @parametrize("op", ["where", "masked_fill"])
    @parametrize("value_on_cpu", [False, True])
    def test_rank0_tensor_value_is_read_on_each_call(self, device, dtype, op, value_on_cpu):
        x_cpu = torch.arange(256, dtype=dtype).reshape(4, 64)
        mask_cpu = torch.arange(256).reshape(4, 64) % 2 == 0
        x, mask = x_cpu.to(device), mask_cpu.to(device)
        # A CPU 0-dim value is a scalar operand, as on CUDA.
        value = torch.tensor(2.5, dtype=dtype, device="cpu" if value_on_cpu else device)
        compiled = len(_compiled_op_cache)
        for scalar in (2.5, 4.0):
            value.fill_(scalar)
            if op == "where":
                result = torch.where(mask, value, x)
                expected = torch.where(mask_cpu, torch.tensor(scalar, dtype=dtype), x_cpu)
            else:
                result = x.masked_fill_(mask, value)
                expected = x_cpu.masked_fill(mask_cpu, scalar)
            self.assertEqual(result.cpu(), expected)
        # The value must be read by the compiled program, not by a CPU fallback.
        self.assertGreater(len(_compiled_op_cache), compiled, f"{op} with a rank-0 value did not compile")
        self.assertFalse(
            any(name.startswith(f"aten::{op}") for name, count in _C._dispatch_fallback_by_op() if count),
            f"{op} with a rank-0 value used dispatch CPU fallback",
        )

    @parametrize("shapes", [((0, 1), (0, 3)), ((1, 64), (0, 64)), ((0, 2), (0, 3))])
    @parametrize("tensor_value", [False, True])
    def test_functional_masked_fill_empty_broadcast(self, device, shapes, tensor_value):
        x = torch.empty(shapes[0], device=device, dtype=torch.float16)
        mask = torch.empty(shapes[1], device=device, dtype=torch.bool)
        value = x.new_tensor(2.0) if tensor_value else 2.0
        if shapes == ((0, 2), (0, 3)):
            with self.assertRaisesRegex(RuntimeError, "must match"):
                x.masked_fill(mask, value)
        else:
            result = x.masked_fill(mask, value)
            self.assertEqual(result.shape, torch.broadcast_shapes(*shapes))
            self.assertEqual(result.dtype, x.dtype)

    @parametrize("shape", [(64,), (0, 64)])
    def test_functional_masked_fill_rejects_non_scalar_value(self, device, shape):
        x = torch.empty(shape, device=device, dtype=torch.float16)
        mask = torch.ones((), device=device, dtype=torch.bool)
        with self.assertRaisesRegex(RuntimeError, "only supports a 0-dimensional value tensor"):
            x.masked_fill(mask, x.new_ones((2, 64)))

    @parametrize("self_shape", [(4, 1), (1, 1)])
    def test_functional_masked_fill_broadcast_self_compiles(self, device, self_shape):
        # A size-1 last dim of self is broadcast to the mask, not sent to the
        # alignment fallback.
        x_cpu = torch.arange(math.prod(self_shape), dtype=torch.float16).reshape(self_shape)
        mask_cpu = torch.arange(256).reshape(4, 64) % 2 == 0
        x, mask = x_cpu.to(device), mask_cpu.to(device)
        compiled = len(_compiled_op_cache)
        result = x.masked_fill(mask, -7.0)
        self.assertEqual(result.cpu(), x_cpu.masked_fill(mask_cpu, -7.0))
        self.assertGreater(len(_compiled_op_cache), compiled, "masked_fill with a broadcast self did not compile")
        self.assertFalse(
            any(name.startswith("aten::masked_fill") for name, count in _C._dispatch_fallback_by_op() if count),
            "masked_fill with a broadcast self used dispatch CPU fallback",
        )

    @parametrize("self_shape,mask_shape", [((1, 64), (4, 64)), ((0, 64), (4, 64)), ((4, 64), (3,))])
    def test_masked_fill_inplace_shape_errors_match_cpu(self, device, self_shape, mask_shape):
        # Binding self as the compiled output must not change the error for a
        # mask that does not broadcast to self.
        mask_cpu = torch.zeros(mask_shape, dtype=torch.bool)
        with self.assertRaises(RuntimeError) as cpu_err:
            torch.zeros(self_shape, dtype=torch.float16).masked_fill_(mask_cpu, 5.0)
        with self.assertRaises(RuntimeError) as dev_err:
            torch.zeros(self_shape, dtype=torch.float16, device=device).masked_fill_(mask_cpu.to(device), 5.0)
        self.assertEqual(str(dev_err.exception), str(cpu_err.exception))


@pytest.mark.npu(count=2)
def test_functional_masked_fill_empty_result_device():
    with torch.rbln.device(0):
        x = torch.empty((0, 64), device="rbln:1", dtype=torch.float16)
        mask = torch.empty_like(x, dtype=torch.bool)
        result = x.masked_fill(mask, 1.0)
        assert result.device == x.device, f"expected {x.device}, got {result.device}"


@pytest.mark.npu(count=1)
class TestDispatchShimWrappedScalar(TestCase):
    """A python-number operand is a wrapped 0-dim tensor at the dispatcher and a
    graph constant in the compiled program.

    Two things follow for the shim. The pre-check must not count it against the
    "all-scalar inputs" rule, or `add(tensor, 1.0)` would take the CPU fallback.
    The warm cache must distinguish scalar values and argument positions.
    It must also keep wrapped scalars out of runtime inputs: passing the host
    pointer on a hit used to fail and erase the entry.
    """

    def setUp(self) -> None:
        _C._warmcache_clear()

    def test_add_tensor_python_scalar_runs_on_rbln(self) -> None:
        x = torch.arange(8, dtype=torch.float16, device="rbln")
        y = x + 1.0
        self.assertEqual(y.device.type, "rbln")
        self.assertEqual(y.to("cpu"), torch.arange(8, dtype=torch.float16) + 1.0)

    def test_mul_tensor_python_scalar_runs_on_rbln(self) -> None:
        x = torch.arange(8, dtype=torch.float16, device="rbln")
        y = x * 2.5
        self.assertEqual(y.device.type, "rbln")
        self.assertEqual(y.to("cpu"), torch.arange(8, dtype=torch.float16) * 2.5)

    def test_python_scalar_warm_hits_and_keeps_entry(self) -> None:
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                _C._warmcache_clear()
                a = torch.ones(1, 64, dtype=dtype, device="rbln")
                _ = a + 1  # compile + install
                self.assertEqual(_C._warmcache_size(), 1)
                before = _dispatch_counts()
                out = a + 1
                delta = tuple(b - c for c, b in zip(before, _dispatch_counts(), strict=True))
                self.assertEqual(delta, (1, 0, 1, 0), "second `a + 1` must be a warm hit (total, fallback, hit, miss)")
                self.assertEqual(_C._warmcache_size(), 1, "the hit must not erase the entry")
                self.assertEqual(out.cpu(), torch.full((1, 64), 2.0, dtype=dtype))

    def test_distinct_python_scalars_are_distinct_entries(self) -> None:
        a = torch.ones(1, 64, dtype=torch.float16, device="rbln")
        r1 = (a + 1).cpu()
        r2 = (a + 2).cpu()
        self.assertEqual(_C._warmcache_size(), 2, "`a + 1` and `a + 2` must not share a key")
        before = _dispatch_counts()
        again1 = (a + 1).cpu()
        again2 = (a + 2).cpu()
        _, _, warm, miss = tuple(b - c for c, b in zip(before, _dispatch_counts(), strict=True))
        self.assertEqual((warm, miss), (2, 0))
        self.assertEqual(again1, r1)
        self.assertEqual(again2, r2)
        self.assertEqual(r1[0, 0].item(), 2.0)
        self.assertEqual(r2[0, 0].item(), 3.0)

    @parametrize("clear_cpp_cache", [False, True])
    def test_sub_preserves_scalar_position(self, device, clear_cpp_cache) -> None:
        cpu = torch.arange(64, dtype=torch.float32)
        x = cpu.to(device)
        self.assertEqual((x - 3).cpu(), cpu - 3)
        if clear_cpp_cache:
            _C._warmcache_clear()
        self.assertEqual((3 - x).cpu(), 3 - cpu)
        self.assertEqual((x - 3).cpu(), cpu - 3)
        self.assertEqual(_C._warmcache_size(), 2)

    def test_int_float_and_op_scalars_do_not_collide(self) -> None:
        a = torch.ones(1, 64, dtype=torch.float16, device="rbln")
        self.assertEqual((a + 1).cpu()[0, 0].item(), 2.0)
        self.assertEqual((a + 1.5).cpu()[0, 0].item(), 2.5)
        self.assertEqual((a * 3).cpu()[0, 0].item(), 3.0)
        self.assertEqual((a - 0.5).cpu()[0, 0].item(), 0.5)
        self.assertEqual(_C._warmcache_size(), 4)
        before = _dispatch_counts()
        self.assertEqual((a + 1.5).cpu()[0, 0].item(), 2.5)
        self.assertEqual((a * 3).cpu()[0, 0].item(), 3.0)
        _, _, warm, miss = tuple(b - c for c, b in zip(before, _dispatch_counts(), strict=True))
        self.assertEqual((warm, miss), (2, 0))

    def test_inplace_python_scalar_add(self) -> None:
        a = torch.ones(1, 64, dtype=torch.float16, device="rbln")
        a += 1
        a += 1
        self.assertEqual(a.cpu(), torch.full((1, 64), 3.0, dtype=torch.float16))

    def test_zero_dim_device_tensor_stays_a_runtime_input(self) -> None:
        a = torch.ones(1, 64, dtype=torch.float16, device="rbln")
        s = torch.tensor(1.0, dtype=torch.float16, device="rbln")
        self.assertEqual((a + s).cpu()[0, 0].item(), 2.0)
        self.assertEqual((a + s).cpu()[0, 0].item(), 2.0)
        s.fill_(3.0)
        self.assertEqual((a + s).cpu()[0, 0].item(), 4.0, "a real 0-dim tensor is read at run time, not baked in")

    @dtypes(*SUPPORTED_DTYPES)
    def test_cpu_zero_dim_tensor_as_first_operand(self, dtype) -> None:
        # A CPU 0-dim tensor is a scalar operand (the CUDA rule): `tensor(2.0) * x`
        # runs on the device like `x * tensor(2.0)`, and its value is read per call.
        for shape in ((1,), (64,)):
            x_cpu = torch.full(shape, 3.0, dtype=dtype)
            x = x_cpu.to("rbln")
            for op in (torch.mul, torch.sub):
                for value in (2.0, 5.0):
                    s = torch.tensor(value, dtype=dtype)
                    got = op(s, x)
                    self.assertEqual(got.device.type, "rbln")
                    self.assertEqual(got.cpu(), op(s, x_cpu), msg=f"{op.__name__} {shape} {value}")


@pytest.mark.npu(count=1)
class TestDispatchShimLastDimOneBroadcast(TestCase):
    """Aligned last-dim-size-one broadcasts use the device and warm cache."""

    def setUp(self) -> None:
        _C._warmcache_clear()

    @contextmanager
    def _expect_warm_hit(self):
        before = _dispatch_counts()[2]
        yield
        self.assertGreater(_dispatch_counts()[2], before, "call must use the warm cache")

    def test_aligned_output_takes_device_path_and_warm_hits(self) -> None:
        x = torch.arange(4 * 64, dtype=torch.float16, device="rbln").reshape(4, 64)
        s = torch.tensor([[1.0], [2.0], [3.0], [4.0]], dtype=torch.float16, device="rbln")
        expected = x.cpu() * s.cpu()
        self.assertEqual((x * s).cpu(), expected)
        self.assertGreater(_C._warmcache_size(), 0, "the broadcast did not install a device entry")
        with self._expect_warm_hit():
            self.assertEqual((x * s).cpu(), expected)
        s.fill_(0.5)
        with self._expect_warm_hit():
            self.assertEqual((x * s).cpu(), x.cpu() * 0.5)

    @dtypes(*SUPPORTED_DTYPES)
    @parametrize("op", [torch.eq, torch.ne, torch.gt, torch.ge, torch.lt, torch.le])
    def test_comparison_broadcast_warm_hit_reads_updated_input(self, dtype, op) -> None:
        x_cpu = torch.arange(4 * 64, dtype=dtype).reshape(4, 64)
        threshold_cpu = torch.tensor([[16.0], [80.0], [144.0], [208.0]], dtype=dtype)
        x, threshold = x_cpu.to("rbln"), threshold_cpu.to("rbln")
        expected = op(x_cpu, threshold_cpu)
        self.assertEqual(op(x, threshold).cpu(), expected)
        self.assertGreater(_C._warmcache_size(), 0, "the comparison did not install a device entry")
        with self._expect_warm_hit():
            self.assertEqual(op(x, threshold).cpu(), expected)

        threshold.fill_(128.0)
        updated = op(x_cpu, torch.full_like(threshold_cpu, 128.0))
        self.assertFalse(torch.equal(expected, updated), "updated threshold must change the result")
        with self._expect_warm_hit():
            self.assertEqual(op(x, threshold).cpu(), updated)

    def test_unaligned_output_takes_device_path(self) -> None:
        x = torch.arange(4 * 8, dtype=torch.float16, device="rbln").reshape(4, 8)
        s = torch.tensor([[1.0], [2.0], [3.0], [4.0]], dtype=torch.float16, device="rbln")
        self.assertEqual((x * s).cpu(), x.cpu() * s.cpu())
        self.assertGreater(_C._warmcache_size(), 0, "mul is align-exempt and must install a device entry")

    def test_empty_output_keeps_the_cpu_fallback(self) -> None:
        x_cpu = torch.empty((4, 0), dtype=torch.float16)
        s_cpu = torch.ones((4, 1), dtype=torch.float16)
        x, s = x_cpu.to("rbln"), s_cpu.to("rbln")
        _C._dispatch_fallback_by_op_reset()
        self.assertEqual((x * s).cpu(), x_cpu * s_cpu)
        self.assertTrue(any(name.startswith("aten::mul") and count for name, count in _C._dispatch_fallback_by_op()))
        self.assertEqual(_C._warmcache_size(), 0)


@pytest.mark.npu(count=1)
class TestDispatchShimAllScalarFallback(TestCase):
    """All-scalar inputs trip the fallback (the shortcut is correct here).

    A binary op with two true 0-dim tensor operands has no shape leverage
    on the RBLN device; the fallback path is both the cheaper and the
    safer choice. Verify the shim takes that path without crashing and
    that the result is numerically correct.
    """

    def test_two_zero_dim_add_uses_fallback_correctly(self) -> None:
        x = torch.tensor(2.5, dtype=torch.float16, device="rbln")
        y = torch.tensor(0.5, dtype=torch.float16, device="rbln")
        z = x + y
        # Result is on RBLN regardless of which path was taken.
        self.assertEqual(z.device.type, "rbln")
        self.assertEqual(z.to("cpu"), torch.tensor(3.0, dtype=torch.float16))


@pytest.mark.npu(count=1)
class TestDispatchShimDtypeMismatch(TestCase):
    """Unsupported or mixed input dtypes preserve CPU semantics."""

    def test_int32_add_runs_correctly(self) -> None:
        # fp16-only ops must still produce correct results when the input
        # dtype is not fp16 — they go through the cpu fallback path.
        x = torch.arange(8, dtype=torch.int32, device="rbln")
        y = x + 3
        self.assertEqual(y.device.type, "rbln")
        self.assertEqual(y.to("cpu"), torch.arange(8, dtype=torch.int32) + 3)

    @parametrize(
        "op,left_dtype,right_dtype",
        [
            (torch.sub, torch.float32, torch.bfloat16),
            (torch.Tensor.sub_, torch.bfloat16, torch.float32),
            (torch.where, torch.bfloat16, torch.float32),
        ],
    )
    def test_mixed_supported_dtypes_use_native_fallback(self, op, left_dtype, right_dtype) -> None:
        x_cpu = torch.arange(64, dtype=left_dtype)
        y_cpu = torch.full((64,), 1.25, dtype=right_dtype)
        x, y = x_cpu.to("rbln"), y_cpu.to("rbln")
        args_cpu, args = (x_cpu, y_cpu), (x, y)
        op_name = "aten::sub.out"
        if op is torch.where:
            mask_cpu = torch.arange(64) % 2 == 0
            args_cpu = (mask_cpu, *args_cpu)
            args = (mask_cpu.to("rbln"), *args)
            op_name = "aten::where.self"
        expected = op(*args_cpu)
        ptr = x.data_ptr()
        _C._dispatch_fallback_by_op_reset()
        before = _dispatch_counts()
        result = op(*args)
        after = _dispatch_counts()
        self.assertEqual(result.cpu(), expected)
        self.assertEqual(after[1] - before[1], 1, "mixed dtypes did not use native CPU fallback")
        self.assertEqual(after[3], before[3], "mixed dtypes entered the Python shim")
        self.assertIn((op_name, "dtype", 1), _C._dispatch_fallback_by_op_reason())
        if op is torch.Tensor.sub_:
            self.assertIs(result, x)
            self.assertEqual(x.data_ptr(), ptr)

    @parametrize("cpu_self", [False, True], name_fn=lambda cpu_self: "cpu_self" if cpu_self else "rbln_self")
    def test_mixed_where_with_a_cpu_scalar_cond_returns_on_rbln(self, cpu_self) -> None:
        cond = torch.ones((), dtype=torch.bool)
        x_cpu = torch.tensor(2.5, dtype=torch.bfloat16) if cpu_self else torch.arange(64, dtype=torch.bfloat16)
        y_cpu = torch.full((64,), 1.25, dtype=torch.float32)
        x = x_cpu if cpu_self else x_cpu.to("rbln")
        y = y_cpu.to("rbln")
        _C._dispatch_fallback_by_op_reset()
        before = _dispatch_counts()
        result = torch.where(cond, x, y)
        self.assertEqual(_dispatch_counts()[1] - before[1], 1, "mixed dtypes did not use native CPU fallback")
        self.assertIn(("aten::where.self", "dtype", 1), _C._dispatch_fallback_by_op_reason())
        self.assertEqual(result.device, y.device)
        self.assertEqual(result.cpu(), torch.where(cond, x_cpu, y_cpu))

    def test_mixed_empty_inputs_keep_the_no_fallback_path(self) -> None:
        x = torch.empty((0, 64), dtype=torch.bfloat16, device="rbln")
        y = torch.empty((0, 64), dtype=torch.float32, device="rbln")
        _C._dispatch_fallback_by_op_reset()
        before = _dispatch_counts()
        self.assertIs(x.sub_(y), x)
        self.assertEqual(x.shape, (0, 64))
        self.assertEqual(x.dtype, torch.bfloat16)
        self.assertEqual(_dispatch_counts()[1], before[1])
        self.assertEqual(_C._dispatch_fallback_by_op_reason(), [])

    @parametrize("offset_operand", [0, 1])
    def test_mixed_contiguous_offset_keeps_python_fallback(self, offset_operand) -> None:
        inputs_cpu = [torch.arange(128, dtype=torch.bfloat16), torch.full((128,), 1.25, dtype=torch.float32)]
        inputs = [t.to("rbln") for t in inputs_cpu]
        inputs_cpu[offset_operand] = inputs_cpu[offset_operand][64:]
        inputs[offset_operand] = inputs[offset_operand][64:]
        inputs_cpu[1 - offset_operand] = inputs_cpu[1 - offset_operand][:64]
        inputs[1 - offset_operand] = inputs[1 - offset_operand][:64]
        _C._dispatch_fallback_by_op_reset()
        before = _dispatch_counts()
        result = inputs[0].sub_(inputs[1])
        after = _dispatch_counts()
        self.assertEqual(result.cpu(), inputs_cpu[0].sub_(inputs_cpu[1]))
        self.assertEqual(after[1], before[1], "offset input entered native CPU fallback")
        self.assertEqual(after[3] - before[3], 1)
        self.assertIn(("aten::sub.out", "dtype", 1), _C._dispatch_fallback_by_op_reason())


@pytest.mark.npu(count=1)
class TestDispatchShimNanInfFallback(TestCase):
    """Opted-in NaN/Inf inputs must fall back even after a clean call primes the cache.

    The shared ``enable_nan_inf_checks`` fixture sets ``TORCH_RBLN_CHECK_NAN_INF=ON``;
    production dispatch leaves the scan off by default. These tests also require
    deploy mode to be off and ``TORCH_RBLN_DEV_DISABLE_OP_CPU_FALLBACK`` to contain
    neither ``nan_inf`` nor ``all``. Either override skips the scan despite the opt-in.
    """

    def setUp(self) -> None:
        # Each test starts with an empty warm cache so warm-hit interactions
        # are deterministic.
        _C._warmcache_clear()

    def test_nan_input_falls_back_and_propagates(self) -> None:
        x = torch.tensor([1.0, float("nan"), 3.0], dtype=torch.float16, device="rbln")
        y = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float16, device="rbln")
        z = x + y
        self.assertEqual(z.device.type, "rbln")
        result = z.to("cpu")
        # CPU semantics: NaN + 2.0 = NaN.  If we'd taken the device path the
        # rbln runtime would have returned wrong (non-NaN) values for slot 1.
        self.assertTrue(torch.isnan(result[1]))
        self.assertEqual(result[0].item(), 2.0)
        self.assertEqual(result[2].item(), 6.0)

    def test_pos_inf_input_falls_back_and_propagates(self) -> None:
        x = torch.tensor([1.0, float("inf"), 3.0], dtype=torch.float16, device="rbln")
        y = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float16, device="rbln")
        z = x + y
        result = z.to("cpu")
        self.assertTrue(torch.isinf(result[1]))
        self.assertEqual(result[1].item(), float("inf"))
        self.assertEqual(result[0].item(), 2.0)
        self.assertEqual(result[2].item(), 6.0)

    def test_neg_inf_input_falls_back_and_propagates(self) -> None:
        x = torch.tensor([1.0, float("-inf"), 3.0], dtype=torch.float16, device="rbln")
        y = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float16, device="rbln")
        z = x + y
        result = z.to("cpu")
        self.assertTrue(torch.isinf(result[1]))
        self.assertEqual(result[1].item(), float("-inf"))

    def test_nan_in_second_operand_also_caught(self) -> None:
        x = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float16, device="rbln")
        y = torch.tensor([float("nan"), 2.0, 3.0], dtype=torch.float16, device="rbln")
        z = x + y
        result = z.to("cpu")
        self.assertTrue(torch.isnan(result[0]))

    @dtypes(*SUPPORTED_DTYPES)
    def test_clean_input_takes_device_path(self, dtype) -> None:
        # Regression: clean inputs of every dispatch dtype must NOT be
        # misclassified as needing fallback. Two pieces of evidence: no CPU
        # fallback was recorded on any path, and a warm-cache entry was
        # installed (the fallback path never installs).
        # Use a 64-elem-aligned shape so ``compile_and_run_view_aware`` keeps
        # the call on the device path; unaligned last-dim now routes through
        # ``cpu_fallback_path`` and never primes the warm cache.
        x = torch.arange(64, dtype=dtype, device="rbln")
        y = torch.ones(64, dtype=dtype, device="rbln")
        size_before = _C._warmcache_size()
        _C._dispatch_fallback_by_op_reset()
        z = x + y
        self.assertEqual(_C._dispatch_fallback_by_op(), [])
        self.assertEqual(z.to("cpu"), torch.arange(1, 65, dtype=dtype))
        # At least one new warm-cache entry was installed.
        self.assertGreater(_C._warmcache_size(), size_before)

    def test_warm_hit_does_not_bypass_late_nan(self) -> None:
        self._check_warm_hit_does_not_bypass_late_nan(torch.float16)

    def test_warm_hit_does_not_bypass_late_nan_float32(self) -> None:
        self._check_warm_hit_does_not_bypass_late_nan(torch.float32)

    def _check_warm_hit_does_not_bypass_late_nan(self, dtype: torch.dtype) -> None:
        """The critical regression case for the fixup.

        Step 1: clean inputs install a warm-cache entry for shape (64,).
        Step 2: same shape, but one input has NaN. Without this fixup the
                C++ shim would hit the warm cache, bypass the Python check,
                and hand the NaN tensor to the rbln runtime — wrong result.
        Step 3: NaN must propagate (proves the late NaN was caught and
                routed to the CPU fallback path even with the entry hot).
        """
        # Use a 64-aligned shape so the first call lands on the device path
        # (and thus primes the warm cache); unaligned shapes route through
        # ``cpu_fallback_path`` and never install an entry.
        n = 64
        # Step 1: prime the warm cache with clean inputs.
        x_clean = torch.arange(n, dtype=dtype, device="rbln")
        y = torch.ones(n, dtype=dtype, device="rbln")
        _ = x_clean + y
        self.assertGreater(_C._warmcache_size(), 0)

        # Step 2: same shape, NaN injected on one slot.
        x_dirty_cpu = torch.arange(n, dtype=dtype)
        x_dirty_cpu[3] = float("nan")
        x_dirty = x_dirty_cpu.to("rbln")
        z = x_dirty + y
        result = z.to("cpu")

        # Step 3: NaN preserved (fallback path was taken).
        self.assertTrue(torch.isnan(result[3]))
        self.assertEqual(result[0].item(), 1.0)
        self.assertEqual(result[n - 1].item(), float(n))

    def test_unaligned_clean_input_routes_to_cpu_fallback(self) -> None:
        """Sibling to ``test_clean_input_takes_device_path``: locks in the
        ``compile_and_run_view_aware`` 64-alignment guard.

        The two warm-cache tests above pick a 64-aligned shape so the device
        path runs and primes the warm cache. This test inverts the contract
        for unaligned shapes: clean fp16 inputs whose last-dim is NOT a
        multiple of 64 must route through ``cpu_fallback_path`` instead of
        torch.compile, and therefore must NOT install a warm-cache entry. If
        the alignment guard regresses (e.g. accidentally short-circuits to
        always-true or always-false), this test catches it from the other
        direction than ``test_clean_input_takes_device_path``.

        Correctness on the value side is also asserted: the cpu fallback
        result must match the upstream CPU result element-wise.
        """
        size_before = _C._warmcache_size()
        # 8 % 64 != 0 → ``_last_dim_unaligned`` returns True → cpu_fallback.
        x = torch.arange(8, dtype=torch.float16, device="rbln")
        z = torch.logical_not(x)
        self.assertEqual(z.to("cpu"), torch.logical_not(x.cpu()))
        # No new warm-cache entry was installed (cpu_fallback never primes).
        self.assertEqual(_C._warmcache_size(), size_before)

    def test_nan_with_wrapped_python_scalar(self) -> None:
        # Wrapped 0-dim Python scalars (``tensor + 1.0``) are skipped from
        # the dtype shortcut but MUST still pass through the NaN/Inf scan —
        # ``tensor + math.nan`` would otherwise feed NaN to the device.
        x = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float16, device="rbln")
        z = x + math.nan
        result = z.to("cpu")
        # All slots must be NaN if the scan caught the wrapped scalar.
        self.assertTrue(torch.isnan(result).all())


@pytest.mark.npu(count=1)
class TestDispatchShimGateLiveRead(TestCase):
    """The deploy and fallback-disable overrides are read live per dispatch.

    The shared fixture keeps ``TORCH_RBLN_CHECK_NAN_INF=ON`` while these tests toggle
    ``TORCH_RBLN_DEPLOY`` and ``TORCH_RBLN_DEV_DISABLE_OP_CPU_FALLBACK`` separately.
    A process-lifetime cache in either override would fail its toggle. Live reads of
    the opt-in flag itself are covered in ``test_nan_inf_opt_in.py``.
    """

    _GATE_ENVS = ("TORCH_RBLN_DEPLOY", "TORCH_RBLN_DEV_DISABLE_OP_CPU_FALLBACK")

    def _nan_add(self, n):
        # All-NaN fp16 input with a 64-aligned last dim so the device path is eligible
        # once the scan is off (the NaN value doesn't affect compilation).
        x = torch.full((n,), float("nan"), dtype=torch.float16, device="rbln")
        y = torch.ones(n, dtype=torch.float16, device="rbln")
        (x + y).to("cpu")

    def _assert_gate_read_live(self, env_name, scan_off_value) -> None:
        """Toggle one gate off -> on -> off in a single process and assert the warm
        cache is primed only while the scan is off. With the shared fixture's opt-in
        active, clearing both override envs restores the scan at each baseline;
        ``env_name=scan_off_value`` disables it.
        """
        if not _C._warmcache_is_enabled():
            self.skipTest("warm cache disabled; the device-path install is unobservable")

        def scan_on_baseline():
            for env in self._GATE_ENVS:
                os.environ.pop(env, None)

        scan_on_baseline()
        _C._warmcache_clear()
        base = _C._warmcache_size()
        self._nan_add(128)
        self.assertEqual(_C._warmcache_size(), base, "scan on: NaN op must fall back, not prime the cache")

        os.environ[env_name] = scan_off_value
        self._nan_add(128)
        self.assertGreater(_C._warmcache_size(), base, f"{env_name} live: scan off must take the device path")
        after_off = _C._warmcache_size()

        scan_on_baseline()
        self._nan_add(192)  # fresh shape
        self.assertEqual(_C._warmcache_size(), after_off, f"{env_name} live: scan re-enabled must fall back again")

    def test_deploy_gate_read_live_per_dispatch(self) -> None:
        with mock.patch.dict(os.environ):  # restores the full environment on exit
            self._assert_gate_read_live("TORCH_RBLN_DEPLOY", "ON")

    def test_nan_inf_disable_gate_read_live_per_dispatch(self) -> None:
        with mock.patch.dict(os.environ):  # restores the full environment on exit
            self._assert_gate_read_live("TORCH_RBLN_DEV_DISABLE_OP_CPU_FALLBACK", "nan_inf")


@pytest.mark.npu(count=1)
class TestDispatchShimDisabledCases(TestCase):
    """A case ``TORCH_RBLN_DEV_DISABLE_OP_CPU_FALLBACK`` names skips its C++ check."""

    @parametrize(
        "case,lhs_dtype,rhs_dtype,shape",
        [
            ("dtype", torch.int32, torch.int32, (64,)),  # outside the dispatch catalog
            # mixed supported dtypes; the promoted dtype first, or the out_dtype check
            # (which has no switch) decides first
            ("dtype", torch.float32, torch.bfloat16, (64,)),
            ("scalar", torch.float16, torch.float16, ()),  # all 0-dim
        ],
    )
    def test_disabled_case_skips_native_fallback(self, case, lhs_dtype, rhs_dtype, shape) -> None:
        x = torch.ones(shape, dtype=lhs_dtype, device="rbln")
        y = torch.ones(shape, dtype=rhs_dtype, device="rbln")
        _C._dispatch_fallback_by_op_reset()
        before = _dispatch_counts()
        with mock.patch.dict(os.environ, {"TORCH_RBLN_DEV_DISABLE_OP_CPU_FALLBACK": case}):
            torch.add(x, y)
        self.assertEqual(_dispatch_counts()[1], before[1], f"disabled {case} check still used native CPU fallback")
        self.assertNotIn(case, [reason for _, reason, _ in _C._dispatch_fallback_by_op_reason()])


instantiate_device_type_tests(TestDispatchShimWrappedScalar, globals(), only_for="privateuse1")
instantiate_device_type_tests(TestDispatchShimLastDimOneBroadcast, globals(), only_for="privateuse1")
instantiate_device_type_tests(TestBoolOperandCompilation, globals(), only_for="privateuse1")
instantiate_device_type_tests(TestDispatchShimAllScalarFallback, globals(), only_for="privateuse1")
instantiate_device_type_tests(TestDispatchShimDtypeMismatch, globals(), only_for="privateuse1")
instantiate_device_type_tests(TestDispatchShimNanInfFallback, globals(), only_for="privateuse1")
instantiate_device_type_tests(TestDispatchShimGateLiveRead, globals(), only_for="privateuse1")
instantiate_device_type_tests(TestDispatchShimDisabledCases, globals(), only_for="privateuse1")


if __name__ == "__main__":
    run_tests()
