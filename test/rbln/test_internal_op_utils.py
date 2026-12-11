# Owner(s): ["module: PrivateUse1"]

"""Test suite for internal utilities used in op kernel implementations."""

import os
from unittest.mock import patch

import pytest
import torch
from torch.testing._internal.common_device_type import instantiate_device_type_tests
from torch.testing._internal.common_utils import run_tests, TestCase
from torch.utils._python_dispatch import TorchDispatchMode

from torch_rbln import _C
from torch_rbln._internal.compile_cache import _compiled_op_cache
from torch_rbln._internal.ops_utils import (
    broadcast_args_general,
    can_use_out_tensor_directly,
    cpu_fallback_path,
    extract_warm_cache_key,
    finalize_output_tensor,
    get_fallback_reason,
    handle_empty_addmm,
    handle_empty_binary,
    handle_empty_linear,
    handle_empty_mm,
    handle_empty_reduction,
    handle_empty_tensor,
    handle_empty_where,
    is_inplace_op,
    prepare_args_for_contiguous,
    SupportedDtypes,
)


def _is_host_latest(t: torch.Tensor) -> bool:
    """True when ``t``'s host view is the authoritative copy.

    Cloning a device tensor takes the runtime's device-to-device plan unless
    the source is host-latest; then the runtime routes the copy through the
    host and counts it in its hidden-copy telemetry.
    """
    before = sum(count for count, _bytes in _C._rt_prof_hidden())
    t.clone()
    torch.rbln.synchronize()
    return sum(count for count, _bytes in _C._rt_prof_hidden()) > before


def _host_latest_out(shape) -> torch.Tensor:
    """A device tensor whose host view is authoritative, as a CPU->device copy leaves
    it.
    """
    out = torch.empty(shape, device="rbln:0", dtype=torch.float16)
    out.copy_(torch.zeros(shape, dtype=torch.float16))
    return out


def _h2d_bytes() -> int:
    """Bytes the runtime has moved host->device by a real transfer so far."""
    return _C._rt_prof_host_sync()[1][1]


@pytest.mark.npu(count=1)
class TestInternalOpUtils(TestCase):
    # =========================================================================
    # cpu_fallback_path tests
    # =========================================================================

    def test_cpu_fallback_path_basic_addition(self):
        t = torch.tensor([1.0, 2.0], dtype=torch.float32, device="rbln")
        args = [t]
        kwargs = {}

        def add1(x):
            return x + 1.0

        out = cpu_fallback_path(add1, args, op_name="test::add1", reason="dtype", **kwargs)

        self.assertIsInstance(out, torch.Tensor)
        self.assertEqual(out.device.type, "rbln")
        expected = torch.tensor([2.0, 3.0], dtype=torch.float32, device="cpu")
        self.assertEqual(out.to("cpu"), expected)

    def test_cpu_fallback_path_with_kwargs_multiplication(self):
        t1 = torch.tensor([3], dtype=torch.float32, device="cpu")
        t2 = torch.tensor([4], dtype=torch.float32, device="rbln")
        args = [t1]
        kwargs = {"y": t2}

        def mul(x, y):
            return x * y

        out = cpu_fallback_path(mul, args, op_name="test::mul", reason="dtype", **kwargs)

        self.assertIsInstance(out, torch.Tensor)
        self.assertEqual(out.device.type, "rbln")
        self.assertEqual(out.to("cpu"), torch.tensor([12], dtype=torch.float32))

    # =========================================================================
    # finalize_output_tensor tests
    # =========================================================================

    def test_finalize_output_tensor_no_change(self):
        # Case: shape and storage already match => no-op
        out = torch.empty((2, 2), device="rbln")
        result = out
        result_shape = out.shape

        # no exception, in-place operation
        finalize_output_tensor(out, result, result_shape)

        # shape unchanged
        self.assertEqual(out.shape, result_shape)
        # storage pointer unchanged
        self.assertEqual(out.data_ptr(), result.data_ptr())

    def test_finalize_output_tensor_resize_and_warn(self):
        # Case: shape mismatch with existing elements => warn and resize, then copy data
        out = torch.empty((2, 2), device="rbln")
        out.fill_(5.0)
        result = torch.ones((3, 3), device="rbln")
        result_shape = result.shape

        with self.assertWarns(UserWarning):
            finalize_output_tensor(out, result, result_shape)

        # shape updated
        self.assertEqual(out.shape, result_shape)
        # data copied from result
        self.assertEqual(out.to("cpu"), result.to("cpu"))

    def test_finalize_output_tensor_dtype_sync(self):
        # Case: dtype mismatch => dtype should be synchronized before copy
        out = torch.empty((2, 2), dtype=torch.float16, device="rbln")

        result = torch.ones((2, 2), dtype=torch.float16, device="rbln")

        result_shape = result.shape

        finalize_output_tensor(out, result, result_shape)

        self.assertEqual(out.to("cpu"), result.to("cpu"))

    # =========================================================================
    # handle_empty_* tests
    # =========================================================================

    def test_handle_empty_reduction_default(self):
        t = torch.empty((0, 3), device="rbln")
        out, _ = handle_empty_reduction(torch.sum, t)
        self.assertEqual(out.shape, torch.Size([]))
        self.assertEqual(out.dtype, t.dtype)
        self.assertEqual(out.device, t.device)

    def test_handle_empty_reduction_keepdim(self):
        t = torch.empty((2, 0, 4), device="rbln")
        out, _ = handle_empty_reduction(torch.sum, t, dim=1, keepdim=True)
        self.assertEqual(out.shape, torch.Size([2, 1, 4]))

    def test_handle_empty_reduction_identity(self):
        t = torch.empty((0, 64), dtype=torch.float16, device="rbln")
        out, _ = handle_empty_reduction(torch.sum, t, dim=0)
        self.assertEqual(out.cpu(), torch.zeros(64, dtype=torch.float16))
        out, _ = handle_empty_reduction(torch.mean, t)
        self.assertTrue(out.cpu().isnan().item())

    def test_handle_empty_mm(self):
        t1 = torch.randn((2, 5), device="rbln")
        t2 = torch.randn((5, 3), device="rbln")
        out, _ = handle_empty_mm([t1, t2])
        self.assertEqual(out.shape, torch.Size([2, 3]))
        self.assertEqual(out, torch.zeros_like(out))

    def test_handle_empty_linear_basic(self):
        # input: [0, 3], weight: [4, 3] -> output: [0, 4]
        inp = torch.empty((0, 3), device="rbln", dtype=torch.float16)
        weight = torch.randn((4, 3), device="rbln", dtype=torch.float16)
        out, shape = handle_empty_linear([inp, weight])
        self.assertEqual(out.shape, torch.Size([0, 4]))
        self.assertEqual(shape, (0, 4))
        self.assertEqual(out.dtype, inp.dtype)
        self.assertEqual(out.device, inp.device)

    def test_handle_empty_linear_batched(self):
        # input: [2, 0, 3], weight: [5, 3] -> output: [2, 0, 5]
        inp = torch.empty((2, 0, 3), device="rbln", dtype=torch.float16)
        weight = torch.randn((5, 3), device="rbln", dtype=torch.float16)
        out, shape = handle_empty_linear([inp, weight])
        self.assertEqual(out.shape, torch.Size([2, 0, 5]))
        self.assertEqual(shape, (2, 0, 5))

    def test_handle_empty_where(self):
        cond = torch.empty((4, 1), device="rbln", dtype=torch.bool)
        x = torch.full((4, 1), 7.5, device="rbln")
        out, _ = handle_empty_where((cond, x, x))
        self.assertEqual(out.shape, cond.shape)
        self.assertEqual(out.dtype, x.dtype)

    def test_handle_empty_binary_and_empty_tensor(self):
        t = torch.zeros((3, 2), device="rbln")
        out1, _ = handle_empty_binary((None, t))
        self.assertEqual(out1.shape, t.shape)
        self.assertEqual(out1.dtype, t.dtype)
        out2, _ = handle_empty_tensor([t])
        self.assertEqual(out2.shape, t.shape)

    # =========================================================================
    # broadcast_args_general tests
    # =========================================================================

    def test_broadcast_args_general_pass_through(self):
        # Default contract (2026-04-30+): broadcast_args_general validates
        # broadcast compatibility but does NOT explicitly broadcast tensors
        # for patterns rebel-backend handles in-graph (RMSNorm, leading-dim,
        # middle-dim broadcast, etc.). Raw shapes flow through to
        # compile_rbln_cached.
        # Use a leading-dim broadcast pattern (last dims match) — this is the
        # rebel-implicit-broadcast path, no host materialization expected.
        a = torch.randn((1, 4), device="rbln")
        b = torch.randn((3, 4), device="rbln")
        args = (a, "foo", b)
        tensor_args = [a, b]
        new_args = broadcast_args_general(tensor_args, args)
        # non-tensor args preserved
        self.assertEqual(new_args[1], "foo")
        # tensor shapes preserved as raw (NOT broadcasted)
        self.assertEqual(new_args[0].shape, torch.Size([1, 4]))
        self.assertEqual(new_args[2].shape, torch.Size([3, 4]))
        # underlying tensors unchanged (same data_ptr)
        self.assertEqual(new_args[0].data_ptr(), a.data_ptr())
        self.assertEqual(new_args[2].data_ptr(), b.data_ptr())

    def test_broadcast_args_general_last_dim_one_passes_through(self):
        # Shape and storage are preserved even when alignment later forces fallback.
        a = torch.randn((3, 4), device="rbln")
        b = torch.randn((3, 1), device="rbln")
        args = (a, b)
        tensor_args = [a, b]
        new_args = broadcast_args_general(tensor_args, args)
        self.assertEqual(new_args[0].shape, torch.Size([3, 4]))
        self.assertEqual(new_args[1].shape, torch.Size([3, 1]))
        self.assertEqual(new_args[0].data_ptr(), a.data_ptr())
        self.assertEqual(new_args[1].data_ptr(), b.data_ptr())

    def test_broadcast_args_general_compatibility_check(self):
        # Even though we don't broadcast, we still validate compatibility so
        # mismatched shapes raise here with full context (not deeper inside
        # torch.compile / rebel runtime).
        a = torch.randn((3, 4), device="rbln")
        b = torch.randn((5, 4), device="rbln")  # 3 vs 5 — not broadcastable
        with self.assertRaises(RuntimeError) as cm:
            broadcast_args_general([a, b], (a, b))
        # Error message should contain the shapes for diagnosability
        self.assertIn("(3, 4)", str(cm.exception))
        self.assertIn("(5, 4)", str(cm.exception))

    def test_broadcast_args_general_same_shape_skip(self):
        # When all tensor inputs share a shape, no validation is needed at all.
        a = torch.randn((4, 5), device="rbln")
        b = torch.randn((4, 5), device="rbln")
        new_args = broadcast_args_general([a, b], (a, b))
        # Pass-through, identity check
        self.assertIs(new_args[0], a)
        self.assertIs(new_args[1], b)

    # =========================================================================
    # prepare_args_for_contiguous tests
    # =========================================================================

    def test_prepare_args_no_change(self):
        t1 = torch.tensor([1, 2], device="rbln")
        args = (t1, 42, "x")
        kwargs = {"y": torch.tensor([[3]], device="rbln"), "z": None}
        (new_args, new_kwargs), changed = prepare_args_for_contiguous(args, kwargs)
        # No contiguous change expected (all args are already contiguous)
        self.assertFalse(changed)
        self.assertIsInstance(new_args, tuple)
        self.assertIsInstance(new_kwargs, dict)
        # values preserved
        self.assertEqual(new_args[0], t1)
        self.assertEqual(new_args[1], 42)
        self.assertEqual(new_kwargs["z"], None)

    def test_prepare_args_change_noncontiguous(self):
        base = torch.arange(4, device="rbln").view(2, 2).t()
        self.assertFalse(base.is_contiguous())
        args = (base,)
        kwargs = {}
        (new_args, _), changed = prepare_args_for_contiguous(args, kwargs)
        # Should have made contiguous
        self.assertTrue(changed)
        contig = new_args[0]
        self.assertTrue(contig.is_contiguous())
        # Data values preserved
        self.assertEqual(contig.flatten(), base.flatten())

    # =========================================================================
    # SupportedDtypes.dispatch tests
    # =========================================================================

    def test_supported_dtypes_dispatch(self):
        """Tuple of ``float16``, ``bfloat16`` and ``float32``; excludes other dtypes."""
        self.assertIsInstance(SupportedDtypes.dispatch, tuple)
        self.assertIn(torch.bfloat16, SupportedDtypes.dispatch)
        self.assertIn(torch.float16, SupportedDtypes.dispatch)
        self.assertIn(torch.float32, SupportedDtypes.dispatch)
        self.assertNotIn(torch.bool, SupportedDtypes.dispatch)

    def test_supported_dtypes_sdpa(self):
        """Tuple of ``float16`` and ``bfloat16``; the SDPA path must stay float-only."""
        self.assertIsInstance(SupportedDtypes.sdpa, tuple)
        self.assertIn(torch.bfloat16, SupportedDtypes.sdpa)
        self.assertIn(torch.float16, SupportedDtypes.sdpa)
        self.assertNotIn(torch.float32, SupportedDtypes.sdpa)
        self.assertNotIn(torch.int32, SupportedDtypes.sdpa)

    def test_supported_dtypes_amp(self):
        """Empty: AMP autocast is not implemented (no AutocastPrivateUse1 policy),
        so the catalog advertises no dtypes and torch disables autocast.
        """
        self.assertIsInstance(SupportedDtypes.amp, tuple)
        self.assertEqual(SupportedDtypes.amp, ())

    def test_get_amp_supported_dtype_matches_catalog(self):
        """``get_amp_supported_dtype()`` delegates to ``SupportedDtypes.amp``."""
        self.assertEqual(
            tuple(torch.rbln.get_amp_supported_dtype()),
            SupportedDtypes.amp,
        )

    # =========================================================================
    # get_fallback_reason tests
    # =========================================================================

    def test_get_fallback_reason_dtype(self):
        a = torch.tensor([1, 2], dtype=torch.float32, device="rbln")
        b = torch.tensor([3, 4], dtype=torch.float16, device="rbln")
        # float32 and float16 do not share a dtype
        self.assertEqual(get_fallback_reason((a, b)), "dtype")

    def test_get_fallback_reason_dtype_float16(self):
        """``float16`` non-scalar tensor passes the dtype gate."""
        fp16_tensor = torch.tensor([1.0, 2.0], dtype=torch.float16, device="rbln")
        self.assertIsNone(get_fallback_reason((fp16_tensor,)))

    def test_get_fallback_reason_dtype_bfloat16(self):
        """``bfloat16`` non-scalar tensor passes the dtype gate."""
        bf16_tensor = torch.tensor([1.0, 2.0], dtype=torch.bfloat16, device="rbln")
        self.assertIsNone(get_fallback_reason((bf16_tensor,)))

    def test_get_fallback_reason_dtype_unsupported(self):
        """Unsupported dtype (e.g. ``float64``) falls back to CPU."""
        unsupported_fp64_tensor = torch.tensor([1.0, 2.0], dtype=torch.float64, device="rbln")
        self.assertEqual(get_fallback_reason((unsupported_fp64_tensor,)), "dtype")

    def test_get_fallback_reason_dtype_mixed_unsupported(self):
        """When any arg uses an unsupported dtype, fall back to CPU."""
        supported_fp16_tensor = torch.tensor([1.0, 2.0], dtype=torch.float16, device="rbln")
        unsupported_fp64_tensor = torch.tensor([3.0, 4.0], dtype=torch.float64, device="rbln")
        self.assertEqual(get_fallback_reason((supported_fp16_tensor, unsupported_fp64_tensor)), "dtype")

    def test_get_fallback_reason_dtype_mixed_supported(self):
        """``float16`` + ``bfloat16`` falls back even though each is individually
        supported: the compute path requires all tensor args to share the same dtype.
        """
        fp16_tensor = torch.tensor([1.0, 2.0], dtype=torch.float16, device="rbln")
        bf16_tensor = torch.tensor([3.0, 4.0], dtype=torch.bfloat16, device="rbln")
        self.assertEqual(get_fallback_reason((fp16_tensor, bf16_tensor)), "dtype")

    def test_get_fallback_reason_trace(self):
        """When sys.gettrace() is set (e.g. pdb, coverage), get_fallback_reason
        returns ``"trace"`` (0a).
        """
        t = torch.tensor([1.0, 2.0], dtype=torch.float16, device="rbln")
        args = (t,)
        with patch("sys.gettrace", return_value=lambda *_a, **_k: None):
            self.assertEqual(
                get_fallback_reason(args),
                "trace",
                "CPU fallback should be triggered when a trace function is set",
            )
        with patch("sys.gettrace", return_value=None):
            # Same args without trace: no fallback from 0a (other conditions may still
            # apply)
            # A float16 1D tensor trips no other case either (scalar needs every
            # tensor to be 0-d).
            self.assertIsNone(get_fallback_reason(args), "Without trace, float16 1D rbln should not fall back")

    def test_get_fallback_reason_trace_disabled(self):
        """When TORCH_RBLN_DEV_DISABLE_OP_CPU_FALLBACK=trace, trace check is skipped."""
        t = torch.tensor([1.0, 2.0], dtype=torch.float16, device="rbln")
        args = (t,)
        # The gate reads the env live, so patch.dict alone is enough (no cache to
        # clear).
        with (
            patch.dict(os.environ, {"TORCH_RBLN_DEV_DISABLE_OP_CPU_FALLBACK": "trace"}, clear=False),
            patch("sys.gettrace", return_value=lambda *_a, **_k: None),
        ):
            self.assertIsNone(
                get_fallback_reason(args),
                "With trace disabled via env, gettrace() set should not trigger fallback",
            )

    def test_get_fallback_reason_reentrant(self):
        """When already inside RBLN compile op (depth > 0), get_fallback_reason
        returns ``"reentrant"`` and logs warning (6).
        """
        t = torch.tensor([1.0, 2.0], dtype=torch.float16, device="rbln")
        args = (t,)
        with (
            patch(
                "torch_rbln._internal.torch_compile_patch_helpers.get_rbln_compile_op_depth",
                return_value=1,
            ),
            patch("torch_rbln._internal.ops_utils.rbln_log_warn") as mock_warn,
        ):
            self.assertEqual(
                get_fallback_reason(args),
                "reentrant",
                "CPU fallback should be triggered when reentrant (depth > 0)",
            )
            mock_warn.assert_called_once()
            self.assertIn("reentrant", mock_warn.call_args[0][0].lower())

    def test_get_fallback_reason_reentrant_disabled(self):
        """When TORCH_RBLN_DEV_DISABLE_OP_CPU_FALLBACK=reentrant, reentrancy check is
        skipped.
        """
        t = torch.tensor([1.0, 2.0], dtype=torch.float16, device="rbln")
        args = (t,)
        # The gate reads the env live, so patch.dict alone is enough (no cache to
        # clear).
        with (
            patch.dict(os.environ, {"TORCH_RBLN_DEV_DISABLE_OP_CPU_FALLBACK": "reentrant"}, clear=False),
            patch(
                "torch_rbln._internal.torch_compile_patch_helpers.get_rbln_compile_op_depth",
                return_value=1,
            ),
        ):
            self.assertIsNone(
                get_fallback_reason(args),
                "With reentrant disabled via env, depth > 0 should not trigger fallback",
            )

    # =========================================================================
    # is_inplace_op tests
    # =========================================================================

    def test_self_inplace(self):
        """Tests the case where the input tensor itself is passed as the out argument.

        This test checks if the `is_inplace_op` function returns True when the same
        tensor is used both as an input and the output (in-place operation).

        Args:
            self (TestCase): The test case instance.

        Returns:
            None

        Raises:
            AssertionError: If the function does not return True as expected.
        """
        x = torch.randn(8, device="rbln")
        self.assertTrue(is_inplace_op((x,), {"out": x}))

    def test_view_alias(self):
        """Tests the case where a tensor created via view is passed as the out argument.

        This test checks if the `is_inplace_op` function returns True when a view of the
        base tensor (which shares storage with the base) is used as the output. The data
        pointers of the base and view should be the same, indicating an in-place
        operation.

        Args:
            self (TestCase): The test case instance.

        Returns:
            None

        Raises:
            AssertionError: If the function does not return True as expected.
        """
        base = torch.randn(4, 4, device="rbln")
        view = base.view(-1)
        self.assertTrue(is_inplace_op((base,), {"out": view}))

    def test_out_variant_alias(self):
        """Tests the case where src and dst are different instances but share the same
        storage.

        This test checks if the `is_inplace_op` function returns True when two tensors,
        created from the same base tensor (thus sharing storage), are used as input and
        output respectively. Despite being different instances, they should point to the
        same data, indicating an in-place operation.

        Args:
            self (TestCase): The test case instance.

        Returns:
            None

        Raises:
            AssertionError: If the function does not return True as expected.
        """
        src = torch.zeros(16, device="rbln")
        dst = src.view(2, 8)
        self.assertTrue(is_inplace_op((src,), {"out": dst}))

    def test_not_inplace(self):
        """Tests the case where the out tensor has a separate storage.

        This test checks if the `is_inplace_op` function returns False when the output
        tensor is created with its own storage, independent of the input tensor. This
        indicates that the operation is not in-place.

        Args:
            self (TestCase): The test case instance.

        Returns:
            None

        Raises:
            AssertionError: If the function does not return False as expected.
        """
        src = torch.ones(10, device="rbln")
        dst = torch.empty_like(src)
        self.assertFalse(is_inplace_op((src,), {"out": dst}))

    def test_no_out_argument(self):
        """Tests the case where there is no out argument.

        This test checks if the `is_inplace_op` function returns False when no output
        tensor is specified. In this scenario, there can be no in-place operation since
        there is no designated output tensor.

        Args:
            self (TestCase): The test case instance.

        Returns:
            None

        Raises:
            AssertionError: If the function does not return False as expected.
        """
        x = torch.randn(5, device="rbln")
        y = torch.randn(5, device="rbln")
        self.assertFalse(is_inplace_op((x, y), {}))

    def test_warm_cache_key_keeps_tensor_values_out_of_containers(self):
        """A tensor inside a list argument enters the key by profile, never by value."""
        device = torch.device("rbln:0")
        a = torch.ones(2, 64, device=device, dtype=torch.float16)
        b = torch.zeros(2, 64, device=device, dtype=torch.float16)
        c = torch.full((2, 64), 3.0, device=device, dtype=torch.float16)
        self.assertEqual(extract_warm_cache_key([a, b], 0), extract_warm_cache_key([a, c], 0))
        self.assertNotEqual(extract_warm_cache_key([a, b], 0), extract_warm_cache_key([a, b], 1))
        self.assertNotEqual(extract_warm_cache_key([a, b], 0), extract_warm_cache_key([a], 0))

    def test_warm_cache_key_separates_inputs_sharing_a_buffer(self):
        """Inputs over one buffer compile to one port, so they need their own key."""
        device = torch.device("rbln:0")
        a = torch.ones(2, 64, device=device, dtype=torch.float16)
        b = torch.zeros(2, 64, device=device, dtype=torch.float16)
        self.assertNotEqual(extract_warm_cache_key(a, a.view(2, 64)), extract_warm_cache_key(a, b))
        self.assertEqual(extract_warm_cache_key(a, a.view(2, 64)), extract_warm_cache_key(b, b.view(2, 64)))


@pytest.mark.npu(count=1)
class TestOutTensors(TestCase):
    """Test operations using out tensors with various contiguity and storage offset
    properties.
    """

    atol = 0.01
    rtol = 0.01

    def test_host_latest_out_becomes_device_resident_on_every_path(self):
        """An ``out`` whose host view is authoritative ends device-resident after
        the compile miss, the C++ warm hit, and the Python path a view input takes.

        Filling it by device copy would not do that: the runtime serves a copy
        into a host-latest destination on the host view, and ``out`` reaches
        the device only when something else consumes it. Binding it as the
        program's output writes the device and marks it so.
        """
        device = torch.device("rbln:0")
        shape = (3, 192)
        x = torch.randn(shape, device=device, dtype=torch.float16)
        y = torch.randn(shape, device=device, dtype=torch.float16)
        self.assertTrue(_is_host_latest(_host_latest_out(shape)), "the probe must see the starting state")

        reference = torch.sub(x.cpu(), y.cpu())
        for path in ("compile miss", "warm hit"):
            out = _host_latest_out(shape)
            out_ptr = out.data_ptr()
            torch.sub(x, y, out=out)
            self.assertEqual(out.data_ptr(), out_ptr, path)
            self.assertEqual(out.cpu(), reference, atol=self.atol, rtol=self.rtol, msg=path)
            self.assertFalse(_is_host_latest(out), path)

        # A permuted input never installs into the warm cache, so every call
        # below is the Python path; from the second one on it drives the
        # cached runtime directly. The view sits on the second argument: its
        # replay is traced before the op, so the graph takes it first and the
        # call's tensors reach the runtime in graph order, not argument order.
        xv = torch.randn(shape[::-1], device=device, dtype=torch.float16).t()
        reference = torch.sub(y.cpu(), xv.cpu())
        outs = [_host_latest_out(shape), _host_latest_out(shape)]
        for call in range(3):
            out = outs[call % 2]
            out_ptr = out.data_ptr()
            torch.sub(y, xv, out=out)
            self.assertEqual(out.data_ptr(), out_ptr, f"view path, call {call}")
            self.assertEqual(out.cpu(), reference, atol=self.atol, rtol=self.rtol, msg=f"view path, call {call}")
            self.assertFalse(_is_host_latest(out), f"view path, call {call}")

        # The same tensor twice is one graph input, and the runtime is driven
        # with one tensor. Two distinct tensors of the same shapes are another
        # graph: reusing the first one would compute ``x + x`` for ``x + y``.
        # With the warm cache off every hit is the Python path.
        warm_cache_was_enabled = _C._warmcache_is_enabled()
        _C._warmcache_set_enabled(enabled=False)
        try:
            reference = torch.add(x.cpu(), x.cpu())
            for call in range(2):
                out = _host_latest_out(shape)
                torch.add(x, x, out=out)
                self.assertEqual(out.cpu(), reference, atol=self.atol, rtol=self.rtol, msg=f"aliased, call {call}")
                self.assertFalse(_is_host_latest(out), f"aliased, call {call}")
            out = _host_latest_out(shape)
            torch.add(x, y, out=out)
            self.assertEqual(out.cpu(), torch.add(x.cpu(), y.cpu()), atol=self.atol, rtol=self.rtol)
        finally:
            _C._warmcache_set_enabled(warm_cache_was_enabled)

    def test_warm_hit_binds_alternating_out_buffers(self):
        """The C++ hit path writes whichever ``out`` each call passes and keeps its
        entry.
        """
        device = torch.device("rbln:0")
        shape = (5, 192)
        x = torch.randn(shape, device=device, dtype=torch.float16)
        y = torch.randn(shape, device=device, dtype=torch.float16)
        reference = torch.add(x.cpu(), y.cpu())
        torch.add(x, y, out=_host_latest_out(shape))  # compile and install
        size = _C._warmcache_size()
        outs = [_host_latest_out(shape), _host_latest_out(shape)]
        for call in range(4):
            out = outs[call % 2]
            out_ptr = out.data_ptr()
            torch.add(x, y, out=out)
            self.assertEqual(out.data_ptr(), out_ptr, f"call {call}")
            self.assertEqual(out.cpu(), reference, atol=self.atol, rtol=self.rtol, msg=f"call {call}")
            self.assertFalse(_is_host_latest(out), f"call {call}")
            self.assertEqual(_C._warmcache_size(), size, f"call {call}: the entry must survive a warm hit")

    def test_binding_out_moves_no_bytes_to_the_device(self):
        """Binding a host-latest or zero-initialized ``out`` as the program's
        output transfers nothing to the device. The program overwrites all of
        it, so the runtime skips both the push of the stale host view and the
        zero fill it would otherwise do before the run. Checked on the C++ warm
        hit and on the Python path a view input takes; the compile miss is left
        out because the compile itself uploads the program.
        """
        device = torch.device("rbln:0")
        shape = (3, 320)
        x = torch.randn(shape, device=device, dtype=torch.float16)
        y = torch.randn(shape, device=device, dtype=torch.float16)
        xv = torch.randn(shape[::-1], device=device, dtype=torch.float16).t()
        torch.sub(x, y, out=torch.empty(shape, device=device, dtype=torch.float16))
        torch.sub(y, xv, out=torch.empty(shape, device=device, dtype=torch.float16))
        torch.rbln.synchronize()

        def zero_initialized_out():
            return torch.zeros(shape, device=device, dtype=torch.float16)

        paths = (
            ("warm hit", lambda out: torch.sub(x, y, out=out), torch.sub(x.cpu(), y.cpu())),
            ("view path", lambda out: torch.sub(y, xv, out=out), torch.sub(y.cpu(), xv.cpu())),
        )
        for state, make_out in (
            ("host-latest", lambda: _host_latest_out(shape)),
            ("zero-initialized", zero_initialized_out),
        ):
            for path, op, reference in paths:
                out = make_out()
                h2d_before = _h2d_bytes()
                op(out)
                torch.rbln.synchronize()
                self.assertEqual(_h2d_bytes(), h2d_before, f"{state} out, {path}: the bind pushed host bytes")
                self.assertEqual(out.cpu(), reference, atol=self.atol, rtol=self.rtol, msg=f"{state} out, {path}")
                self.assertFalse(_is_host_latest(out), f"{state} out, {path}")

    def test_compile_miss_with_out_keeps_no_extra_output_alive(self):
        """The first run of a fresh compile fills the runtime's own buffer before a
        second run binds ``out``; that first buffer must not stay allocated.
        """
        device = torch.device("rbln:0")
        shape = (3, 256)
        xv = torch.randn(shape[::-1], device=device, dtype=torch.float16).t()  # Python path
        y = torch.randn(shape, device=device, dtype=torch.float16)
        torch.rbln.synchronize()

        # One runtime-owned output's share of live device memory, taken on a sibling op.
        result = torch.maximum(xv, y)
        torch.rbln.synchronize()
        with_result = torch.rbln.memory_allocated()
        del result
        torch.rbln.synchronize()
        unit = with_result - torch.rbln.memory_allocated()
        self.assertGreater(unit, 0, "memory_allocated must account for a runtime-owned output")

        out = _host_latest_out(shape)
        torch.minimum(xv, y, out=out)
        torch.rbln.synchronize()
        with_out = torch.rbln.memory_allocated()
        del out
        torch.rbln.synchronize()
        # What that call left alive is the program's own buffers plus out's
        # device view; a retained first-run output would show as a second unit.
        self.assertEqual(with_out - torch.rbln.memory_allocated(), unit)

    def test_python_path_separates_what_the_skipped_guards_would(self):
        """On the Python path the cached runtime runs without the compiled
        callable's guards, so the cache key must separate scalar operands, and
        only what recompiles: one entry per scalar value, none for grad mode.
        One runtime per entry shows no guard was missed, since a Dynamo
        recompile inside a callable appends a second one.
        """
        device = torch.device("rbln:0")
        shape = (3, 320)
        xv = torch.randn(shape[::-1], device=device, dtype=torch.float16).t()  # Python path
        for _ in range(2):
            self.assertEqual(torch.mul(xv, 2).cpu(), xv.cpu() * 2, atol=self.atol, rtol=self.rtol)
            self.assertEqual(torch.mul(xv, 3).cpu(), xv.cpu() * 3, atol=self.atol, rtol=self.rtol)
            with torch.no_grad():
                self.assertEqual(torch.mul(xv, 2).cpu(), xv.cpu() * 2, atol=self.atol, rtol=self.rtol)
        self.assertEqual(len(_compiled_op_cache), 2, "one compile per scalar value, none for the grad mode")
        for entry in _compiled_op_cache.values():
            self.assertEqual(len(entry.runtime_holder), 1)

    def test_add_using_contiguous_out(self):
        """Test add operation using contiguous out tensor."""
        device = torch.device("rbln:0")
        x = torch.randn(4, 60, device=device, dtype=torch.float16)
        y = torch.randn(4, 60, device=device, dtype=torch.float16)

        # Create contiguous out tensor with zero storage offset
        out = torch.empty(4, 60, device=device, dtype=torch.float16)
        self.assertTrue(out.is_contiguous())
        self.assertEqual(out.storage_offset(), 0)
        original_data_ptr = out.data_ptr()

        # Verify out tensor can be used directly
        self.assertTrue(can_use_out_tensor_directly((x, y), {"out": out}))

        # Perform operation
        result = torch.add(x, y, out=out)
        cpu_reference = torch.add(x.cpu(), y.cpu())

        # Verify the returned result is the same as the out tensor
        self.assertIs(result, out)
        self.assertEqual(result.data_ptr(), original_data_ptr)
        self.assertEqual(result.device, out.device)
        self.assertEqual(result.dtype, out.dtype)
        self.assertEqual(result.shape, out.shape)
        self.assertEqual(result.cpu(), out.cpu())

        # Verify result correctness
        self.assertEqual(result.cpu(), cpu_reference, atol=self.atol, rtol=self.rtol)

    def test_add_using_non_contiguous_out(self):
        """Test add operation using non-contiguous out tensor."""
        device = torch.device("rbln:0")
        x = torch.randn(4, 60, device=device, dtype=torch.float16)
        y = torch.randn(4, 60, device=device, dtype=torch.float16)

        # Create non-contiguous out tensor with zero storage offset
        base = torch.empty(60, 4, device=device, dtype=torch.float16)
        out = base.t()  # Transpose creates non-contiguous view
        self.assertFalse(out.is_contiguous())
        self.assertEqual(out.storage_offset(), 0)
        original_data_ptr = out.data_ptr()

        # Verify out tensor cannot be used directly due to non-contiguity
        self.assertFalse(can_use_out_tensor_directly((x, y), {"out": out}))

        # Perform operation
        result = torch.add(x, y, out=out)
        cpu_reference = torch.add(x.cpu(), y.cpu())

        # Verify the returned result is the same as the out tensor
        self.assertIs(result, out)
        self.assertEqual(result.data_ptr(), original_data_ptr)
        self.assertEqual(result.device, out.device)
        self.assertEqual(result.dtype, out.dtype)
        self.assertEqual(result.shape, out.shape)
        self.assertEqual(result.cpu(), out.cpu())

        # Verify result correctness
        self.assertEqual(result.cpu(), cpu_reference, atol=self.atol, rtol=self.rtol)

    def test_add_using_contiguous_out_with_non_zero_storage_offset(self):
        """Test add operation using contiguous out tensor with non-zero storage
        offset.
        """
        device = torch.device("rbln:0")
        x = torch.randn(4, 60, device=device, dtype=torch.float16)
        y = torch.randn(4, 60, device=device, dtype=torch.float16)

        # Create contiguous out tensor with non-zero storage offset
        base = torch.empty(8, 60, device=device, dtype=torch.float16)
        out = base[1:5]
        self.assertTrue(out.is_contiguous())
        self.assertNotEqual(out.storage_offset(), 0)
        original_data_ptr = out.data_ptr()

        # Verify out tensor cannot be used directly due to non-zero storage offset
        self.assertFalse(can_use_out_tensor_directly((x, y), {"out": out}))

        # Perform operation
        result = torch.add(x, y, out=out)
        cpu_reference = torch.add(x.cpu(), y.cpu())

        # Verify the returned result is the same as the out tensor
        self.assertIs(result, out)
        self.assertEqual(result.data_ptr(), original_data_ptr)
        self.assertEqual(result.device, out.device)
        self.assertEqual(result.dtype, out.dtype)
        self.assertEqual(result.shape, out.shape)
        self.assertEqual(result.cpu(), out.cpu())

        # Verify result correctness
        self.assertEqual(result.cpu(), cpu_reference, atol=self.atol, rtol=self.rtol)

    def test_add_using_non_contiguous_out_with_non_zero_storage_offset(self):
        """Test add operation using non-contiguous out tensor with non-zero storage
        offset.
        """
        device = torch.device("rbln:0")
        x = torch.randn(4, 60, device=device, dtype=torch.float16)
        y = torch.randn(4, 60, device=device, dtype=torch.float16)

        # Create non-contiguous out tensor with non-zero storage offset
        base = torch.empty(8, 64, device=device, dtype=torch.float16)
        out = base[4::2]
        self.assertFalse(out.is_contiguous())
        self.assertNotEqual(out.storage_offset(), 0)
        original_data_ptr = out.data_ptr()

        # Verify out tensor cannot be used directly due to non-contiguity
        self.assertFalse(can_use_out_tensor_directly((x, y), {"out": out}))

        # Perform operation
        result = torch.add(x, y, out=out)
        cpu_reference = torch.add(x.cpu(), y.cpu())

        # Verify the returned result is the same as the out tensor
        self.assertEqual(result.data_ptr(), original_data_ptr)
        self.assertIs(result, out)
        self.assertEqual(result.device, out.device)
        self.assertEqual(result.dtype, out.dtype)
        self.assertEqual(result.shape, out.shape)
        self.assertEqual(result.cpu(), out.cpu())

        # Verify result correctness
        self.assertEqual(result.cpu(), cpu_reference, atol=self.atol, rtol=self.rtol)


@pytest.mark.npu(count=1)
class TestTorchDispatchModeWithRbln(TestCase):
    """Tests that rbln ops do not recurse infinitely when a TorchDispatchMode is
    active.
    """

    class _LoggingMode(TorchDispatchMode):
        """TorchDispatchMode that logs each op and forwards to the real
        implementation.
        """

        def __init__(self, log=None):
            super().__init__()
            self.log = log if log is not None else []

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            self.log.append(func.__name__)
            return func(*args, **(kwargs or {}))

    def test_add_under_torch_dispatch_mode_no_recursion(self):
        """With a non-infra TorchDispatchMode active, add on rbln tensors should
        complete without RecursionError.
        """
        log = []
        with self._LoggingMode(log=log):
            x = torch.randn(3, dtype=torch.float16, device="rbln") + torch.randn(3, dtype=torch.float16, device="rbln")
        self.assertIsInstance(x, torch.Tensor)
        self.assertEqual(x.device.type, "rbln")
        self.assertEqual(x.shape, (3,))
        self.assertEqual(x.dtype, torch.float16)
        # Mode should have seen at least one add (name may be "add" or "add.Tensor"
        # etc.)
        self.assertTrue(
            any("add" in name for name in log),
            f"LoggingMode should have intercepted add; got log: {log}",
        )

    def test_add_under_torch_dispatch_mode_result_consistent(self):
        """Result of add under TorchDispatchMode should match CPU reference (CPU
        fallback path).
        """
        log = []
        with self._LoggingMode(log=log):
            a = torch.randn(4, dtype=torch.float16, device="rbln")
            b = torch.randn(4, dtype=torch.float16, device="rbln")
            rbln_result = a + b
        cpu_a = a.cpu()
        cpu_b = b.cpu()
        expected = cpu_a + cpu_b
        self.assertEqual(rbln_result.cpu(), expected, atol=1e-2, rtol=1e-2)


@pytest.mark.npu(count=1)
class TestWarmCacheNonContigOut(TestCase):
    """Regression guard for the warm-cache hit path serving stale layouts.

    Cache keys exclude the write-alias `out=` arg (build_cache_key skips it),
    so a contig and a non-contig out= for the same op + input shapes share
    one entry. The runtime cached for the contig profile would write
    numel*itemsize contiguous bytes into the non-contig view's data_ptr —
    laying values at the wrong strided positions. try_warmcache_hit must
    detect non-contig out= and fall through to the pybind miss path.
    """

    atol = 0.01
    rtol = 0.01

    def _diag_warm_hits(self):
        # _dispatch_shim_diag_dump → (n_total, n_fallback, n_warm_hit, n_miss,
        #                             ns_warm_hit, ns_miss)
        return _C._dispatch_shim_diag_dump()[2]

    def test_warmcache_bypassed_on_non_contig_out(self):
        device = torch.device("rbln:0")
        _C._warmcache_clear()
        _C._dispatch_shim_diag_reset()

        x = torch.randn(4, 60, device=device, dtype=torch.float16)
        y = torch.randn(4, 60, device=device, dtype=torch.float16)

        # Populate cache with contig out: first call misses, second hits.
        out_c = torch.empty(4, 60, device=device, dtype=torch.float16)
        torch.add(x, y, out=out_c)
        torch.add(x, y, out=out_c)
        contig_hits = self._diag_warm_hits()

        # Non-contig out= must not consume a warm-cache entry.
        base = torch.empty(60, 4, device=device, dtype=torch.float16)
        out_nc = base.t()
        self.assertFalse(out_nc.is_contiguous())
        result = torch.add(x, y, out=out_nc)
        cpu_ref = torch.add(x.cpu(), y.cpu())
        self.assertEqual(result.cpu(), cpu_ref, atol=self.atol, rtol=self.rtol)
        nc_hits = self._diag_warm_hits()
        self.assertEqual(
            nc_hits,
            contig_hits,
            "warm-cache hit counter increased on non-contig out= dispatch; "
            "the guard in try_warmcache_hit was bypassed.",
        )


@pytest.mark.npu(count=1)
class TestCpuFallbackOptionalTensor(TestCase):
    """Regression guard for cpu_fallback's schema-typed arg_kind dispatch.

    The cpu_fallback rewrite cached arg kinds by FunctionSchema type. The
    initial classifier missed `Tensor?` (OptionalType(TensorType)), so a
    schema arg like linear's `bias` fell through to `Other` and Step 1
    skipped converting it to CPU. The RBLN tensor stayed on the stack
    when the CPU kernel ran, and the next dispatch hop failed with
    `Could not run aten::_copy_from_and_resize`.
    """

    atol = 1e-3
    rtol = 1e-3

    def test_linear_fp64_with_bias_through_cpu_fallback(self):
        # fp64 is outside the dispatch dtypes, so linear takes cpu_fallback.
        device = torch.device("rbln:0")
        weight = torch.randn(20, 10, device=device, dtype=torch.float64)
        bias = torch.randn(20, device=device, dtype=torch.float64)
        x = torch.randn(5, 10, device=device, dtype=torch.float64)
        out_rbln = torch.nn.functional.linear(x, weight, bias)
        out_cpu = torch.nn.functional.linear(x.cpu(), weight.cpu(), bias.cpu())
        self.assertEqual(out_rbln.cpu(), out_cpu, atol=self.atol, rtol=self.rtol)

    def test_linear_fp64_with_bias_none_through_cpu_fallback(self):
        # Optional[Tensor] arg may also be None; the dispatch must still skip
        # the slot without tripping on toTensor() of a None IValue.
        device = torch.device("rbln:0")
        weight = torch.randn(20, 10, device=device, dtype=torch.float64)
        x = torch.randn(5, 10, device=device, dtype=torch.float64)
        out_rbln = torch.nn.functional.linear(x, weight, None)
        out_cpu = torch.nn.functional.linear(x.cpu(), weight.cpu(), None)
        self.assertEqual(out_rbln.cpu(), out_cpu, atol=self.atol, rtol=self.rtol)


@pytest.mark.npu(count=2)
class TestEmptyHandlersOnSecondDevice(TestCase):
    """An empty-input result lands on its input's device, not the current one."""

    def setUp(self):
        super().setUp()
        torch.rbln.set_device(0)
        self.device = torch.device("rbln:1")

    def _empty(self, *shape, dtype=torch.float32):
        return torch.empty(shape, dtype=dtype, device=self.device)

    def test_handlers_keep_input_device(self):
        cond = self._empty(0, dtype=torch.bool)
        cases = {
            "reduction": lambda: handle_empty_reduction(torch.sum, self._empty(0, 3), 0),
            "mm": lambda: handle_empty_mm([self._empty(3, 0), self._empty(0, 4)]),
            "where": lambda: handle_empty_where((cond, self._empty(0), self._empty(0))),
            "binary": lambda: handle_empty_binary((self._empty(0), self._empty(0))),
            "addmm": lambda: handle_empty_addmm([self._empty(3, 4), self._empty(3, 0), self._empty(0, 4)], 1),
            "linear": lambda: handle_empty_linear([self._empty(3, 0), self._empty(5, 0)]),
            "tensor": lambda: handle_empty_tensor([self._empty(0)]),
        }
        for name, handler in cases.items():
            with self.subTest(handler=name):
                out, _ = handler()
                self.assertEqual(out.device, self.device)

    def test_linear_and_where_keep_input_device(self):
        # Both reach their empty handler without a device guard, so the
        # current device (rbln:0) differs from the inputs' device there.
        x, w, b = (t.to(self.device) for t in (torch.empty(3, 0), torch.empty(5, 0), torch.arange(1.0, 6.0)))
        self.assertEqual(torch.nn.functional.linear(x, w, b).device, self.device)
        cond = self._empty(0, dtype=torch.bool)
        self.assertEqual(torch.where(cond, self._empty(0), self._empty(0)).device, self.device)

    def test_empty_result_rejects_mixed_devices(self):
        x = self._empty(3, 0)
        mixed = {
            "linear": lambda: torch.nn.functional.linear(torch.empty(3, 0), self._empty(5, 0)),
            "where": lambda: torch.where(torch.empty(0, dtype=torch.bool), self._empty(0), self._empty(0)),
            "mm across rbln devices": lambda: torch.mm(x, torch.empty(0, 4, device="rbln:0")),
        }
        for name, call in mixed.items():
            with self.subTest(op=name), self.assertRaisesRegex(RuntimeError, "same device"):
                call()
        # A CPU 0-dim operand is allowed, as in upstream.
        self.assertEqual((self._empty(0, 64) + torch.tensor(2.0)).device, self.device)


@pytest.mark.torch_rbln_only
@pytest.mark.npu(count=1)
class TestEmptyInputOps(TestCase):
    """Ops with an empty operand match the CPU result without compiling a program.

    Last dims are multiples of 64 so a non-empty call would reach the device.
    """

    def setUp(self):
        super().setUp()
        _C._dispatch_fallback_by_op_reset()

    def tearDown(self):
        fallbacks = {op: n for op, n in dict(_C._dispatch_fallback_by_op()).items() if n}
        self.assertEqual(fallbacks, {})
        super().tearDown()

    def _check(self, op, *cpu_args):
        expected = op(*cpu_args)
        # A CPU 0-dim operand stays on the host, as a Python scalar tensor would.
        actual = op(*[a if a.dim() == 0 else a.to("rbln") for a in cpu_args])
        self.assertEqual(actual.device.type, "rbln")
        self.assertEqual(actual.cpu(), expected, exact_dtype=True)

    def test_binary_with_one_empty_operand(self):
        empty = torch.empty(0, 64, dtype=torch.float16)
        others = {
            "row": torch.randn(64, dtype=torch.float16),
            "cpu scalar": torch.tensor(2.0, dtype=torch.float16),
            "size-1 dim": torch.randn(1, 64, dtype=torch.float16),
        }
        for op in (torch.add, torch.mul, torch.maximum, torch.eq):
            for name, other in others.items():
                with self.subTest(op=op.__name__, other=name):
                    self._check(op, empty, other)
                    self._check(op, other, empty)

    def test_bmm_with_empty_operand(self):
        cases = {
            "k=0": ((2, 3, 0), (2, 0, 64)),
            "m=0": ((2, 0, 64), (2, 64, 64)),
            "batch=0": ((0, 3, 64), (0, 64, 64)),
        }
        for name, (s1, s2) in cases.items():
            with self.subTest(case=name):
                self._check(torch.bmm, torch.randn(s1, dtype=torch.float16), torch.randn(s2, dtype=torch.float16))

    def test_full_max_min_of_empty_raises(self):
        x = torch.empty(0, 64, dtype=torch.float16, device="rbln")
        for op in (torch.max, torch.min):
            with self.subTest(op=op.__name__), self.assertRaisesRegex(RuntimeError, "Expected reduction dim"):
                op(x)

    @pytest.mark.usefixtures("enable_deploy_mode")  # keeps the NaN bias off the NaN/Inf CPU fallback
    def test_addmm_with_empty_operand(self):
        bias = torch.randn(3, 64, dtype=torch.float16)
        k0 = (torch.empty(3, 0, dtype=torch.float16), torch.empty(0, 64, dtype=torch.float16))
        self._check(lambda b, m1, m2: torch.addmm(b, m1, m2, beta=2, alpha=3), bias, *k0)
        # beta=0 ignores the bias, NaN included.
        self._check(lambda b, m1, m2: torch.addmm(b, m1, m2, beta=0), torch.full_like(bias, float("nan")), *k0)
        rows0 = (torch.empty(0, 64, dtype=torch.float16), torch.randn(64, 64, dtype=torch.float16))
        self._check(torch.addmm, torch.randn(64, dtype=torch.float16), *rows0)

    def test_linear_with_empty_operand(self):
        cases = {
            "in_features=0": ((3, 0), (64, 0)),
            "out_features=0": ((3, 64), (0, 64)),
            "batch=0": ((0, 64), (64, 64)),
        }
        for name, (x_shape, w_shape) in cases.items():
            x = torch.randn(x_shape, dtype=torch.float16)
            w = torch.randn(w_shape, dtype=torch.float16)
            b = torch.randn(w_shape[0], dtype=torch.float16)
            with self.subTest(case=name):
                self._check(torch.nn.functional.linear, x, w, b)
                self._check(torch.nn.functional.linear, x, w)

    def test_linear_backward_with_empty_features(self):
        cases = {"in_features=0": ((3, 0), (64, 0)), "out_features=0": ((3, 64), (0, 64))}
        for name, (x_shape, w_shape) in cases.items():
            with self.subTest(case=name):
                cpu = [torch.randn(s, dtype=torch.float16, requires_grad=True) for s in (x_shape, w_shape)]
                dev = [t.detach().to("rbln").requires_grad_() for t in cpu]
                for x, w in (cpu, dev):
                    out = torch.nn.functional.linear(x, w)
                    out.backward(torch.ones_like(out))
                for c, d in zip(cpu, dev, strict=True):
                    self.assertEqual(d.grad.cpu(), c.grad)

    def test_where_with_empty_operand(self):
        cases = {
            "broadcast": (torch.zeros(0, 1, dtype=torch.bool), torch.empty(0, 64), torch.randn(1, 64)),
            "empty x only": (torch.ones(1, dtype=torch.bool), torch.empty(0), torch.empty(0)),
            "empty cond only": (torch.zeros(0, 1, dtype=torch.bool), torch.randn(64), torch.randn(64)),
        }
        for name, (cond, x, y) in cases.items():
            with self.subTest(case=name):
                self._check(torch.where, cond, x.half(), y.half())


instantiate_device_type_tests(TestInternalOpUtils, globals(), only_for="privateuse1")
instantiate_device_type_tests(TestOutTensors, globals(), only_for="privateuse1")
instantiate_device_type_tests(TestTorchDispatchModeWithRbln, globals(), only_for="privateuse1")
instantiate_device_type_tests(TestWarmCacheNonContigOut, globals(), only_for="privateuse1")
instantiate_device_type_tests(TestCpuFallbackOptionalTensor, globals(), only_for="privateuse1")
instantiate_device_type_tests(TestEmptyHandlersOnSecondDevice, globals(), only_for="privateuse1")
instantiate_device_type_tests(TestEmptyInputOps, globals(), only_for="privateuse1")

if __name__ == "__main__":
    run_tests()
