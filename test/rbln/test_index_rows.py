# Owner(s): ["module: PrivateUse1"]

"""Tests for the row kernel behind ``x[(rows, cols)]`` on a 2-D tensor.

``index.Tensor_out`` and ``_index_put_impl_`` hand two 1-D integer indices into a
contiguous 2-D half/bfloat16 tensor whose last dim is a multiple of 64 to
``torch_rbln/_internal/kernels/index_rows.py``: vLLM's logit bias
(``logits[(req, tok)] += bias``); a single-value put (min-tokens) stays point by point.

Values are integers in [-512, 512), which the device holds exactly (it rounds
fp16 to a shorter mantissa in compiled programs), so results compare bitwise
with the CPU. Each test also checks that the row kernel ran and nothing fell
back to the CPU.
"""

from __future__ import annotations

from unittest import mock

import pytest
import torch
from torch.testing._internal.common_device_type import dtypes, instantiate_device_type_tests
from torch.testing._internal.common_utils import parametrize, run_tests, TestCase

from test.utils_v2v import DEVICE, eq as _eq, to_dev as _to_dev
from torch_rbln import _C
from torch_rbln._internal.kernels import index_rows


_OPS = ("index", "_index_put_impl_")
_B, _V = 8, 4096


def _values(shape, dtype) -> torch.Tensor:
    return torch.randint(-512, 512, shape).to(dtype)


def _points(k: int, *, b: int = _B, v: int = _V, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, b, (k,), generator=g), torch.randint(0, v, (k,), generator=g)


@pytest.mark.npu(count=1)
@pytest.mark.usefixtures("enable_deploy_mode")
class TestIndexRows(TestCase):
    def _run(self, fn, *, row_kernel: bool = True, cpu_fallback: bool = False):
        """Run ``fn``; check whether the row kernel ran and whether it fell back."""
        torch.rbln.synchronize()
        _C._dispatch_fallback_by_op_reset()
        with mock.patch.object(index_rows, "_run", wraps=index_rows._run) as run:
            result = fn()
        torch.rbln.synchronize()
        fallbacks = sum(n for name, n in dict(_C._dispatch_fallback_by_op()).items() if any(op in name for op in _OPS))
        if not cpu_fallback:
            self.assertEqual(fallbacks, 0, msg="fell back to the CPU")
        self.assertEqual(run.called, row_kernel, msg="row kernel ran" if not row_kernel else "row kernel did not run")
        return result

    @parametrize("index_dtype", [torch.int32, torch.int64])
    @dtypes(torch.float16, torch.bfloat16)
    def test_gather(self, device, dtype, index_dtype):  # noqa: ARG002
        x = _values((_B, _V), dtype)
        rows, cols = (i.to(index_dtype) for i in _points(100))
        got = self._run(lambda: _to_dev(x)[(rows.to(DEVICE), cols.to(DEVICE))])
        _eq(got, x[(rows, cols)])

    @dtypes(torch.float16, torch.bfloat16)
    def test_put(self, device, dtype):  # noqa: ARG002
        x, v = _values((_B, _V), dtype), _values((100,), dtype)
        rows, cols = _points(100)
        got = _to_dev(x)
        self._run(lambda: got.index_put_((rows.to(DEVICE), cols.to(DEVICE)), v.to(DEVICE)))
        _eq(got, x.clone().index_put_((rows, cols), v))

    def test_put_scalar_value(self, device):  # noqa: ARG002
        """vLLM's min_tokens: a 0-D -inf put stays on index_put_native (cheaper)."""
        x = _values((_B, _V), torch.bfloat16)
        rows, cols = _points(20)
        neg_inf = torch.tensor(-float("inf"), dtype=torch.bfloat16)
        got = _to_dev(x)

        def setitem():
            got[(rows.to(DEVICE), cols.to(DEVICE))] = neg_inf.to(DEVICE)

        self._run(setitem, row_kernel=False)
        expected = x.clone()
        expected[(rows, cols)] = neg_inf
        _eq(got, expected)

    @parametrize("one_value", [False, True])
    def test_put_accumulate(self, device, one_value):  # noqa: ARG002
        x, v = _values((_B, _V), torch.float16), _values((1 if one_value else 100,), torch.float16)
        rows, cols = _points(100)
        got = _to_dev(x)
        self._run(lambda: got.index_put_((rows.to(DEVICE), cols.to(DEVICE)), v.to(DEVICE), accumulate=True))
        _eq(got, x.clone().index_put_((rows, cols), v, accumulate=True))

    @parametrize("bias_dtype", [torch.float16, torch.float32])
    def test_logit_bias(self, device, bias_dtype):  # noqa: ARG002
        """vLLM's logit bias, ``logits[(req, tok)] += bias``: gather, add, put.
        Upstream vLLM keeps the bias in fp32; ``+=`` keeps the fp16 logits dtype.
        """
        x, bias = _values((_B, _V), torch.float16), _values((64,), bias_dtype)
        rows, cols = _points(64)
        got = _to_dev(x)
        key = (rows.to(DEVICE), cols.to(DEVICE))
        bias_d = bias.to(DEVICE)

        def logit_bias():
            got[key] += bias_d

        self._run(logit_bias)
        expected = x.clone()
        expected[(rows, cols)] += bias
        _eq(got, expected)

    def test_points_sharing_rows(self, device):  # noqa: ARG002
        """Points in one 64-wide row share a slot; a repeated point keeps its last.
        Row 7 holds 5 points, so the put runs 8 layers, 3 of them empty.
        """
        x, v = _values((_B, _V), torch.float16), _values((12,), torch.float16)
        rows = torch.tensor([0, 0, 0, 0, 3, 3, 3, 7, 7, 7, 7, 7])
        cols = torch.tensor([5, 6, 63, 5, 64, 100, 127, 0, 1, 2, 3, 0])
        got = _to_dev(x)
        self._run(lambda: got.index_put_((rows.to(DEVICE), cols.to(DEVICE)), v.to(DEVICE)))
        _eq(got, x.clone().index_put_((rows, cols), v))

        # Without the repeated points, which an accumulate leaves to the CPU.
        keep = torch.ones(12, dtype=torch.bool)
        keep[[3, 11]] = False
        rows_a, cols_a, v_a = rows[keep], cols[keep], v[keep]
        got = _to_dev(x)
        self._run(lambda: got.index_put_((rows_a.to(DEVICE), cols_a.to(DEVICE)), v_a.to(DEVICE), accumulate=True))
        _eq(got, x.clone().index_put_((rows_a, cols_a), v_a, accumulate=True))

        got = self._run(lambda: _to_dev(x)[(rows.to(DEVICE), cols.to(DEVICE))])
        _eq(got, x[(rows, cols)])

    def test_negative_and_host_indices(self, device):  # noqa: ARG002
        x, v = _values((_B, _V), torch.float16), _values((30,), torch.float16)
        rows, cols = _points(30)
        neg_rows, neg_cols = rows - _B, cols - _V
        got = _to_dev(x)
        self._run(lambda: got.index_put_((neg_rows, neg_cols), v.to(DEVICE)))
        _eq(got, x.clone().index_put_((rows, cols), v))

    @parametrize("inference", [False, True])
    def test_index_changed_in_place(self, device, inference):  # noqa: ARG002
        """The plan is cached per index tensor; writing the index rebuilds it, also
        for inference tensors (vLLM's), which have no version counter.
        """
        x = _values((_B, _V), torch.float16)
        rows, cols = _points(40)
        new_cols = (cols + 1000) % _V
        with torch.inference_mode(inference):
            rows_d, cols_d = rows.to(DEVICE), cols.to(DEVICE)
            dx = _to_dev(x)
            _eq(self._run(lambda: dx[(rows_d, cols_d)]), x[(rows, cols)])
            _eq(self._run(lambda: dx[(rows_d, cols_d)]), x[(rows, cols)])
            cols_d.copy_(new_cols.to(DEVICE))
            _eq(self._run(lambda: dx[(rows_d, cols_d)]), x[(rows, new_cols)])

    def test_host_index_changed_in_place(self, device):  # noqa: ARG002
        """A host int64 inference index is its own ``.to("cpu", long)``; the cached
        copy must not follow a later write to it.
        """
        x = _values((_B, _V), torch.float16)
        with torch.inference_mode():
            rows, cols = torch.tensor([0]), torch.tensor([4])
            dx = _to_dev(x)
            _eq(self._run(lambda: dx[(rows, cols)]), x[(rows, cols)])
            cols.copy_(torch.tensor([9]))
            _eq(self._run(lambda: dx[(rows, cols)]), x[(rows, cols)])

    def test_storage_offset_takes_other_paths(self, device):  # noqa: ARG002
        """The runtime takes no storage offset; warm the shape first so the run
        goes straight to the runtime.
        """
        rows, cols = _points(100)
        x, v = _values((_B, _V), torch.float16), _values((100,), torch.float16)
        got = _to_dev(x)
        self._run(lambda: got.index_put_((rows.to(DEVICE), cols.to(DEVICE)), v.to(DEVICE)))

        base, v_base = _values((_B + 1, _V), torch.float16), _values((101,), torch.float16)
        got_base, v_dev = _to_dev(base), v_base.to(DEVICE)
        self._run(lambda: got_base[1:].index_put_((rows.to(DEVICE), cols.to(DEVICE)), v_dev[1:]), row_kernel=False)
        expected = base.clone()
        expected[1:].index_put_((rows, cols), v_base[1:])
        _eq(got_base, expected)

    @parametrize("accumulate", [False, True])
    def test_many_points_per_row_take_other_paths(self, device, accumulate):  # noqa: ARG002
        """Puts with more points in one 64-wide row than the program unrolls; a
        gather has no such limit.
        """
        x, v = _values((_B, _V), torch.float16), _values((500,), torch.float16)
        rows, cols = torch.zeros(500, dtype=torch.long), torch.arange(500) % 64
        got = _to_dev(x)
        self._run(
            lambda: got.index_put_((rows.to(DEVICE), cols.to(DEVICE)), v.to(DEVICE), accumulate=accumulate),
            row_kernel=False,
            cpu_fallback=accumulate,
        )
        _eq(got, x.clone().index_put_((rows, cols), v, accumulate=accumulate))
        _eq(self._run(lambda: _to_dev(x)[(rows.to(DEVICE), cols.to(DEVICE))]), x[(rows, cols)])

    def test_repeated_point_accumulate_takes_other_paths(self, device):  # noqa: ARG002
        """Summing repeats before adding ``x`` can overflow where native does not."""
        x = _values((_B, _V), torch.float16)
        x[0, 0] = -65504
        v = torch.tensor([65504, 65504], dtype=torch.float16)
        rows, cols = torch.tensor([0, 0]), torch.tensor([0, 0])
        got = _to_dev(x)
        self._run(
            lambda: got.index_put_((rows.to(DEVICE), cols.to(DEVICE)), v.to(DEVICE), accumulate=True),
            row_kernel=False,
            cpu_fallback=True,
        )
        _eq(got, x.clone().index_put_((rows, cols), v, accumulate=True))

    def test_padded_values_per_call(self, device):  # noqa: ARG002
        """Padded values get their own buffer per call, as calls may overlap."""
        x = _to_dev(_values((_B, _V), torch.float16))
        rows, cols = _points(100)
        plan = index_rows._plan_for(x, rows, cols)
        v1, v2 = _values((100,), torch.float16), _values((100,), torch.float16)
        p1 = index_rows._padded_values(v1.to(DEVICE), plan)
        p2 = index_rows._padded_values(v2.to(DEVICE), plan)
        self.assertEqual(p1.numel(), 128)
        _eq(p1[:100], v1)
        _eq(p2[:100], v2)

    @parametrize("shape", [(), (1,), (1, 1)])
    def test_put_accumulate_one_value_shapes(self, device, shape):  # noqa: ARG002
        """One value for two points: a scalar or (1,) as in native; (1, 1) raises."""
        x, v = _values((_B, _V), torch.float16), _values(shape, torch.float16)
        rows, cols = _points(2)
        got = _to_dev(x)

        def put():
            got.index_put_((rows.to(DEVICE), cols.to(DEVICE)), v.to(DEVICE), accumulate=True)

        if len(shape) > 1:
            with self.assertRaisesRegex(RuntimeError, "shape mismatch"):
                put()
            return
        self._run(put)
        _eq(got, x.clone().index_put_((rows, cols), v, accumulate=True))

    def test_out_of_bounds_raises(self, device):  # noqa: ARG002
        x = _to_dev(_values((_B, _V), torch.float16))
        rows = torch.tensor([0, 1]).to(DEVICE)
        cols = torch.tensor([0, _V]).to(DEVICE)
        with self.assertRaisesRegex(IndexError, f"index {_V} is out of bounds for dimension 1"):
            x[(rows, cols)]

    @parametrize("shape", [(_B, _V - 1), (_B, 256)])
    def test_other_shapes_take_other_paths(self, device, shape):  # noqa: ARG002
        """A last dim not a multiple of 64, or too few 64-wide rows for the program."""
        x, v = _values(shape, torch.float16), _values((10,), torch.float16)
        rows, cols = _points(10, v=shape[1])
        got = _to_dev(x)
        torch.rbln.synchronize()
        with mock.patch.object(index_rows, "_run", wraps=index_rows._run) as run:
            got.index_put_((rows.to(DEVICE), cols.to(DEVICE)), v.to(DEVICE))
        self.assertFalse(run.called)
        _eq(got, x.clone().index_put_((rows, cols), v))


instantiate_device_type_tests(TestIndexRows, globals(), only_for="privateuse1")


if __name__ == "__main__":
    run_tests()
