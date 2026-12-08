# Owner(s): ["module: PrivateUse1"]

"""``copy_`` from a strided device source, served by one compiled device program.

A device->device copy whose source is a view had two routes: the strided v2v engine,
which spends a descriptor per contiguous run, and above its cap a host round-trip.
Neither fits a copy that is one reshape away from contiguous -- a KV block read
head-major and written token-major breaks into runs of a single head_size row, far past
the cap. Replaying the view inside a compiled graph moves it in one program instead.

Which route ran is observable, and it takes two counters, not one. Without the program
the copy either round-trips the host, recorded as a bounce, or -- where the device runs
strided copies as-is -- goes to the v2v engine, recorded as a v2v_multi or
v2v_strided_multi call. Either separates "served" from "declined", which the result
cannot, since the slow routes are correct too. But a served copy can still reach the
host: below the compiler's last-dim alignment the program is lowered with its input
on the host, and the runtime feeds it there without any bounce being recorded. So the
served cases also assert that the runtime ran no host primitive.
"""

from __future__ import annotations

import pytest
import torch
from torch.testing._internal.common_device_type import dtypes, instantiate_device_type_tests
from torch.testing._internal.common_utils import parametrize, run_tests, TestCase

from test.utils_v2v import to_dev as _to_dev
from torch_rbln._internal.ops_utils import _detect_view_recipe


# Past ::rbln::kMaxV2VMultiCopies once permuted when every run is its own copy, so
# without strided support the alternative to the program is a host bounce.
_ROWS, _HEADS, _BLOCK, _DIM = 2, 4, 256, 128


_HOST_PRIMITIVES = ("v2h", "h2v")
# Batched v2v, flat or strided. The strided engine serves these shapes without a bounce
# where the device runs strided copies as-is.
_V2V_ENGINE = ("v2v_multi", "v2v_strided_multi")


def _bounces(report: dict) -> int:
    return int(report["hidden_host_bounce"]["total_count"])


def _host_primitives(report: dict) -> dict:
    """Routes other than the program that a bounce count does not cover: the runtime's
    own host transfers and the strided engine.
    """
    by_primitive = report["rebel_runtime"]["by_primitive"]
    return {k: v for k, v in by_primitive.items() if k in (*_HOST_PRIMITIVES, *_V2V_ENGINE)}


def _copy_and_count(dst: torch.Tensor, src: torch.Tensor) -> tuple[int, dict]:
    with torch.rbln.explain() as p:
        dst.copy_(src)
    report = p.dump()
    return _bounces(report), _host_primitives(report)


def _declined(dst: torch.Tensor, src: torch.Tensor) -> bool:
    """The copy took a route other than the program: a bounce or the strided engine."""
    with torch.rbln.explain() as p:
        dst.copy_(src)
    report = p.dump()
    return _bounces(report) > 0 or any(k in report["rebel_runtime"]["by_primitive"] for k in _V2V_ENGINE)


# View chains the detector classifies. Each maps a contiguous host tensor to the view
# whose copy is under test; the reference is the same chain taken on the host.
_CHAINS = {
    "permute": (
        (_ROWS, _HEADS, _BLOCK, _DIM),
        lambda t: t.permute(0, 2, 1, 3),
    ),
    # leading dims merged before the permute -- what a KV transfer writes
    "reshape_then_permute": (
        (2, _ROWS, _HEADS, _BLOCK, _DIM),
        lambda t: t.reshape(2 * _ROWS, _HEADS, _BLOCK, _DIM).permute(0, 2, 1, 3),
    ),
    # one dim split instead of merged
    "split_then_permute": (
        (_ROWS * _HEADS, _BLOCK, _DIM),
        lambda t: t.reshape(_ROWS, _HEADS, _BLOCK, _DIM).permute(0, 2, 1, 3),
    ),
    # a slice of a larger buffer: the recipe carries select and narrow too
    "select_then_permute": (
        (2, _ROWS, _HEADS, _BLOCK, _DIM),
        lambda t: t[1].permute(0, 2, 1, 3),
    ),
    "narrow_then_permute": (
        (2 * _ROWS, _HEADS, _BLOCK, _DIM),
        lambda t: t[:_ROWS].permute(0, 2, 1, 3),
    ),
    # not a permutation of the leading dims at all
    "transpose_last_two": (
        (_ROWS, _HEADS, _BLOCK, _DIM),
        lambda t: t.transpose(-1, -2),
    ),
}


class TestViewCopy(TestCase):
    """Device->device ``copy_`` whose source is a view."""

    def _run(self, shape, view_fn, dtype=torch.bfloat16):
        """Returns (bounces, device result, host reference)."""
        host = torch.randint(-1000, 1000, shape).to(dtype)
        src = view_fn(_to_dev(host))
        dst = torch.empty(src.shape, dtype=dtype, device=src.device)
        bounces, host_primitives = _copy_and_count(dst, src)
        return (bounces, host_primitives), dst.cpu(), view_fn(host).contiguous()

    def _run_declined(self, shape, view_fn, dtype=torch.bfloat16):
        """Returns (declined, device result, host reference)."""
        host = torch.randint(-1000, 1000, shape).to(dtype)
        src = view_fn(_to_dev(host))
        dst = torch.empty(src.shape, dtype=dtype, device=src.device)
        return _declined(dst, src), dst.cpu(), view_fn(host).contiguous()

    # ---- chains the program serves ----

    @pytest.mark.npu(count=1)
    @parametrize("chain", sorted(_CHAINS))
    def test_a_classifiable_view_is_served_by_the_program(self, chain):
        shape, view_fn = _CHAINS[chain]
        (bounces, host_primitives), got, want = self._run(shape, view_fn)
        self.assertEqual(bounces, 0, f"{chain} must not round-trip the host")
        self.assertEqual(host_primitives, {}, f"{chain} ran on the host, not the device")
        self.assertTrue(torch.equal(got, want), f"{chain} returned different values")

    @pytest.mark.npu(count=1)
    @parametrize("chain", sorted(_CHAINS))
    def test_a_repeated_copy_stays_on_the_program(self, chain):
        """The program is cached per view pattern; a repeat must not fall off it."""
        shape, view_fn = _CHAINS[chain]
        host = torch.randint(-1000, 1000, shape).to(torch.bfloat16)
        src = view_fn(_to_dev(host))
        dst = torch.empty(src.shape, dtype=torch.bfloat16, device=src.device)
        for i in range(3):
            bounces, host_primitives = _copy_and_count(dst, src)
            self.assertEqual(bounces, 0, f"{chain} bounced on call {i}")
            self.assertEqual(host_primitives, {}, f"{chain} reached the host on call {i}")
        self.assertTrue(torch.equal(dst.cpu(), view_fn(host).contiguous()))

    @pytest.mark.npu(count=1)
    def test_the_detector_classifies_every_served_chain(self):
        """A route regression surfaces here first: once the detector stops classifying a
        chain, its copy drops back to the slow route and only the timing shows it.
        """
        for chain, (shape, view_fn) in sorted(_CHAINS.items()):
            view = view_fn(torch.empty(shape, dtype=torch.bfloat16))
            self.assertIsNotNone(_detect_view_recipe(view), f"{chain} is no longer classified")

    # ---- what stays on the existing route ----

    @pytest.mark.npu(count=1)
    @dtypes(torch.float16, torch.float32, torch.int32, torch.bool)
    def test_a_dtype_the_device_rewrites_keeps_the_slow_route(self, dtype):
        """Only bf16 reaches the device as itself; the rest are rewritten to a narrower
        float, and ``copy_`` is not a compute op -- both routes have to agree.
        """
        shape, view_fn = _CHAINS["permute"]
        declined, got, want = self._run_declined(shape, view_fn, dtype=dtype)
        self.assertTrue(declined, f"{dtype} must not take the program")
        self.assertTrue(torch.equal(got, want))

    @pytest.mark.npu(count=1)
    @parametrize("last_dim", [96, 127, 1])
    def test_an_unaligned_last_dim_keeps_the_slow_route(self, last_dim):
        """Below the compiler's last-dim alignment the tensor stays on the host, where
        the program is orders of magnitude slower than the walk it would replace.
        """
        shape = (_ROWS, _HEADS, _BLOCK, last_dim)
        declined, got, want = self._run_declined(shape, lambda t: t.permute(0, 2, 1, 3))
        self.assertTrue(declined, f"last dim {last_dim} must not take the program")
        self.assertTrue(torch.equal(got, want))

    @pytest.mark.npu(count=1)
    def test_a_strided_destination_keeps_the_slow_route(self):
        """The program writes a contiguous buffer; scattering into a strided destination
        is not something the out-tensor path can express.
        """
        host = torch.randint(-1000, 1000, (_ROWS, _HEADS, _BLOCK, _DIM)).to(torch.bfloat16)
        src = _to_dev(host)
        dst = torch.empty((_ROWS, _BLOCK, _HEADS, _DIM), dtype=torch.bfloat16, device=src.device).permute(0, 2, 1, 3)
        self.assertTrue(_declined(dst, src), "a strided destination must not take the program")
        self.assertTrue(torch.equal(dst.contiguous().cpu(), host))

    @pytest.mark.npu(count=1)
    def test_an_unclassifiable_view_keeps_the_slow_route(self):
        """The op has to answer before ``prepare_args_view_aware`` would reach for
        ``.contiguous()``, which re-enters ``copy_``.
        """
        host = torch.randint(-1000, 1000, (_ROWS, _HEADS, _BLOCK, _DIM)).to(torch.bfloat16)
        # Strides no chain of view ops produces: the middle one is not a product of the
        # sizes below it, so the rows overlap rather than tile.
        sizes, strides = (_ROWS, _HEADS, _BLOCK, _DIM), (100000, 20000, _DIM + 1, 1)
        src = _to_dev(host).as_strided(sizes, strides, 0)
        dst = torch.empty(sizes, dtype=torch.bfloat16, device=src.device)
        self.assertTrue(_declined(dst, src), "an unclassified view must not take the program")
        self.assertTrue(torch.equal(dst.cpu(), host.as_strided(sizes, strides, 0).contiguous()))

    @pytest.mark.npu(count=1)
    def test_a_contiguous_copy_is_untouched(self):
        host = torch.randint(-1000, 1000, (_ROWS, _HEADS, _BLOCK, _DIM)).to(torch.bfloat16)
        src = _to_dev(host)
        dst = torch.empty_like(src)
        self.assertEqual(_copy_and_count(dst, src), (0, {}), "a direct copy must not bounce")
        self.assertTrue(torch.equal(dst.cpu(), host))

    @pytest.mark.npu(count=1)
    def test_a_destination_at_a_storage_offset_is_served(self):
        """The compile path writes the caller's buffer only when it starts at offset 0;
        otherwise it hands back its own and the result is moved across. Still on device
        -- the move is a v2v -- but it is the one branch where the two buffers differ.
        """
        host = torch.randint(-1000, 1000, (_ROWS, _HEADS, _BLOCK, _DIM)).to(torch.bfloat16)
        src = _to_dev(host).permute(0, 2, 1, 3)
        storage = torch.empty((2 * _ROWS, _BLOCK, _HEADS, _DIM), dtype=torch.bfloat16, device=src.device)
        dst = storage[_ROWS:]
        self.assertNotEqual(dst.storage_offset(), 0)
        bounces, host_primitives = _copy_and_count(dst, src)
        self.assertEqual(bounces, 0, "an offset destination must not round-trip the host")
        self.assertEqual(host_primitives, {}, "an offset destination must stay on device")
        self.assertTrue(torch.equal(dst.cpu(), host.permute(0, 2, 1, 3).contiguous()))

    @pytest.mark.npu(count=2)
    def test_a_copy_across_devices_is_untouched(self):
        """One program reads and writes one device, so a copy that crosses them is not
        this path's -- and taking it anyway writes the wrong buffer, not just a slow
        one.
        """
        host = torch.randint(-1000, 1000, (_ROWS, _HEADS, _BLOCK, _DIM)).to(torch.bfloat16)
        src = host.to("rbln:0").permute(0, 2, 1, 3)
        dst = torch.empty(src.shape, dtype=torch.bfloat16, device="rbln:1")
        dst.copy_(src)
        torch.rbln.synchronize()
        self.assertTrue(torch.equal(dst.cpu(), host.permute(0, 2, 1, 3).contiguous()))

    @pytest.mark.npu(count=1)
    def test_a_device_to_host_copy_is_untouched(self):
        host = torch.randint(-1000, 1000, (_ROWS, _HEADS, _BLOCK, _DIM)).to(torch.bfloat16)
        src = _to_dev(host).permute(0, 2, 1, 3)
        dst = torch.empty(src.shape, dtype=torch.bfloat16)
        dst.copy_(src)
        torch.rbln.synchronize()
        self.assertTrue(torch.equal(dst, host.permute(0, 2, 1, 3).contiguous()))


instantiate_device_type_tests(TestViewCopy, globals(), only_for="privateuse1")

if __name__ == "__main__":
    run_tests()
