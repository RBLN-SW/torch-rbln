# Owner(s): ["module: PrivateUse1"]

import numpy as np
import pytest
import torch
from torch.testing._internal.common_utils import instantiate_parametrized_tests, parametrize, run_tests, TestCase

import torch_rbln  # noqa: F401

P = torch.rbln.DevicePlacement


def _cut(shape, axis):
    step = shape[axis] // 4
    return [P(0, c, ((axis, step * c, step * c + step),)) for c in range(4)]


# One KV buffer read by a full-attention view and a sliding-window view that
# the compiler cuts differently: gpt-oss after #1373 (both by head, different
# token runs) and Gemma4 (full by token, SWA by head).
CASES = {
    "same_axis": ((4, 2, 8, 1, 512, 64), 2, (16, 2, 8, 1, 128, 64), 2),
    "other_axis": ((4, 2, 2, 1, 1024, 128), 4, (16, 2, 8, 1, 256, 32), 2),
}
S = 4


def _device_areas(t):
    from rebel import _C as rc  # noqa: PLC0415

    out = []
    for b in rc.vmem.get_device_buffers(t.untyped_storage().data_ptr()):
        raw = rc.vmem.debug.read_devmem(b.node_id, b.device_addr, b.size, t.device.index or 0)
        out.append(np.frombuffer(bytes.fromhex(raw), dtype=np.int16))
    return out


def _expected_areas(blocks, owners, cuts):
    """Area c = for each manager block, its owner view's chiplet-c slice, row-major."""
    areas = []
    for c in range(4):
        parts = []
        for b, arr in enumerate(blocks):
            axis = cuts[owners[b]]
            step = arr.shape[axis] // 4
            idx = [slice(None)] * arr.ndim
            idx[axis] = slice(step * c, step * c + step)
            parts.append(np.ascontiguousarray(arr[tuple(idx)]).ravel())
        areas.append(np.concatenate(parts))
    return areas


@pytest.mark.npu(count=1)
class TestViewLayout(TestCase):
    def _setup(self, case, tag):
        full_shape, full_axis, swa_shape, swa_axis = CASES[case]
        base = torch.empty(full_shape, dtype=torch.bfloat16, device="rbln")
        torch.rbln.set_device_alloc(base, _cut(full_shape, full_axis))
        full_l = torch.rbln.view_layout(torch.bfloat16, full_shape, _cut(full_shape, full_axis))
        swa_l = torch.rbln.view_layout(torch.bfloat16, swa_shape, _cut(swa_shape, swa_axis))
        data = torch.randn(full_shape, dtype=torch.bfloat16)
        base.copy_(data)
        full_t, swa_t = base.view(full_shape), base.view(swa_shape)
        if tag:
            torch.rbln.set_view_layout(full_t, full_l)
            torch.rbln.set_view_layout(swa_t, swa_l)
        else:
            torch.rbln.mark_multi_view(base)
        blocks = [data[b : b + 1].view(torch.int16).numpy().copy() for b in range(full_shape[0])]
        owners = ["full"] * full_shape[0]
        cuts = {"full": full_axis, "swa": swa_axis}
        return base, full_t, swa_t, full_l, swa_l, blocks, owners, cuts

    def _assert_device(self, base, blocks, owners, cuts):
        for got, exp in zip(_device_areas(base), _expected_areas(blocks, owners, cuts)):
            np.testing.assert_array_equal(got[: exp.size], exp)

    @parametrize("case", list(CASES))
    @parametrize("api", ["tag", "explicit"])
    def test_sub_block_copy_lands_in_each_view_layout(self, case, api):
        tag = api == "tag"
        base, full_t, swa_t, full_l, swa_l, blocks, owners, cuts = self._setup(case, tag)
        for b in (1, 2):
            new = torch.randn((S,) + tuple(swa_t.shape[1:]), dtype=torch.bfloat16)
            dst = swa_t[b * S : (b + 1) * S]
            if tag:
                dst.copy_(new)
            else:
                torch.rbln.copy_(dst, new, swa_l)
            blocks[b], owners[b] = new.view(torch.int16).numpy().copy(), "swa"
        self._assert_device(base, blocks, owners, cuts)

        nt, fnt = 44, 300
        pairs = [
            (swa_t[2 * S + 3 : 2 * S + 4, ..., :nt, :], swa_t[S : S + 1, ..., :nt, :], swa_l),
            (full_t[3:4, ..., :fnt, :], full_t[0:1, ..., :fnt, :], full_l),
        ]
        if tag:
            torch._foreach_copy_([d for d, _, _ in pairs], [s for _, s, _ in pairs])
        else:
            torch.rbln.foreach_copy_([d for d, _, _ in pairs], [s for _, s, _ in pairs], [lay for _, _, lay in pairs])
        blocks[2][3, ..., :nt, :] = blocks[1][0, ..., :nt, :]
        blocks[3][0, ..., :fnt, :] = blocks[0][0, ..., :fnt, :]
        self._assert_device(base, blocks, owners, cuts)

        part = swa_t[2 * S + 3, ..., :nt, :]
        got = part.cpu() if tag else torch.rbln.to_host(part, swa_l)
        np.testing.assert_array_equal(got.view(torch.int16).numpy(), blocks[2][3, ..., :nt, :])
        if tag:
            np.testing.assert_array_equal(part.clone().cpu().view(torch.int16).numpy(), blocks[2][3, ..., :nt, :])

    def test_tag_follows_view_ops(self):
        _, _, swa_t, _, swa_l, *_ = self._setup("same_axis", tag=True)
        views = [
            swa_t[1:3],
            swa_t[1],
            swa_t.narrow(0, 1, 1)[..., :44, :],
            swa_t.permute(1, 0, 2, 3, 4, 5),
            swa_t.view(-1),
            swa_t.reshape(32, -1),
            swa_t.view(torch.uint8),
            swa_t.unsqueeze(0).squeeze(0),
            swa_t.detach(),
            swa_t.unbind(0)[2],
            swa_t.split(2)[1],
            swa_t.as_strided((2, 64), (64, 1), 128),
        ]
        for v in views:
            self.assertEqual(torch.rbln.get_view_layout(v), swa_l.id)

    def test_partial_copy_without_layout_is_rejected(self):
        _, _, swa_t, *_ = self._setup("other_axis", tag=False)
        with self.assertRaises(RuntimeError):
            swa_t[S : S + 1, ..., :44, :].copy_(swa_t[0:1, ..., :44, :])

    def test_host_read_without_layout_is_rejected(self):
        base, *_ = self._setup("other_axis", tag=False)
        for read in (base.cpu, lambda: base[0].cpu()):
            with self.assertRaises(RuntimeError):
                read()

    def test_eager_op_reads_a_tagged_input_through_its_layout(self):
        _, _, swa_t, *_ = self._setup("other_axis", tag=True)
        swa_t[S : 2 * S].copy_(torch.randn((S,) + tuple(swa_t.shape[1:]), dtype=torch.bfloat16))
        x = swa_t[S + 1 : S + 2]
        self.assertEqual((x + 1).cpu(), x.cpu() + 1)

    def test_eager_in_place_op_on_a_tagged_view(self):
        _, _, swa_t, *_ = self._setup("other_axis", tag=True)
        swa_t[S : 2 * S].copy_(torch.randn((S,) + tuple(swa_t.shape[1:]), dtype=torch.bfloat16))
        x = swa_t[S + 1 : S + 2]
        expected = x.cpu() + 1
        x.add_(1)
        self.assertEqual(x.cpu(), expected)

    def test_multi_view_storage_is_not_relaid_out(self):
        base, *_ = self._setup("other_axis", tag=False)
        with self.assertRaisesRegex(RuntimeError, "rbln_set_device_alloc failed"):
            torch.rbln.set_device_alloc(base, _cut(base.shape, 2) if base.shape[2] >= 4 else [P(0, 0)])

    def test_binding_another_view_on_the_same_areas_keeps_the_bytes(self):
        base, _, swa_t, *_ = self._setup("other_axis", tag=False)
        before = _device_areas(base)
        torch.rbln.set_device_alloc(swa_t, _cut(swa_t.shape, CASES["other_axis"][3]))
        for got, exp in zip(_device_areas(base), before, strict=True):
            np.testing.assert_array_equal(got, exp)

    def test_layout_copy_before_any_bind_is_rejected(self):
        full_shape, full_axis, *_ = CASES["same_axis"]
        base = torch.empty(full_shape, dtype=torch.bfloat16, device="rbln")
        torch.rbln.mark_multi_view(base)
        layout = torch.rbln.view_layout(torch.bfloat16, full_shape, _cut(full_shape, full_axis))
        with self.assertRaisesRegex(RuntimeError, "no program has laid it out"):
            torch.rbln.to_host(base[0:1], layout)

    def test_layout_must_match_the_storage_areas(self):
        base, *_ = self._setup("same_axis", tag=False)
        on_two = torch.rbln.view_layout(torch.bfloat16, base.shape, [P(0, c, ((2, 4 * c, 4 * c + 4),)) for c in range(2)])
        with self.assertRaisesRegex(RuntimeError, "does not fit"):
            torch.rbln.to_host(base[0], on_two)


instantiate_parametrized_tests(TestViewLayout)

if __name__ == "__main__":
    run_tests()
