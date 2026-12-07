# Owner(s): ["module: PrivateUse1"]

import torch
from torch.testing._internal.common_utils import run_tests, TestCase

from test.utils import assert_extrema_grads_close, COMP_DTYPE_ULP


def _check(grads, refs, a, b, *, is_max=True):
    assert_extrema_grads_close(grads, refs, a=a, b=b, is_max=is_max, atol=0.016, rtol=0.03, equal_nan=False)


class TestExtremaGradsClose(TestCase):
    def test_near_tie_may_route_to_either_input(self):
        a = torch.tensor([1.0, 4.0])
        b = torch.tensor([1.0 + COMP_DTYPE_ULP / 4, 2.0])
        refs = (torch.tensor([0.0, 1.0]), torch.tensor([1.0, 0.0]))
        _check((torch.tensor([1.0, 1.0]), torch.tensor([0.0, 0.0])), refs, a, b)
        _check(refs, refs, a, b)

    def test_clear_winner_must_match(self):
        a = torch.tensor([1.0, 4.0])
        b = torch.tensor([1.0 + COMP_DTYPE_ULP / 4, 2.0])
        refs = (torch.tensor([0.0, 1.0]), torch.tensor([1.0, 0.0]))
        with self.assertRaises(AssertionError):
            _check((torch.tensor([0.0, 0.0]), torch.tensor([1.0, 1.0])), refs, a, b)

    def test_without_near_tie_flip_fails(self):
        a = torch.tensor([1.0])
        b = torch.tensor([1.5])
        with self.assertRaises(AssertionError):
            _check((torch.tensor([1.0]), torch.tensor([0.0])), (torch.tensor([0.0]), torch.tensor([1.0])), a, b)

    def test_min_routes_near_tie(self):
        a = torch.tensor([1.0])
        b = torch.tensor([1.0 + COMP_DTYPE_ULP / 4])
        refs = (torch.tensor([1.0]), torch.tensor([0.0]))
        _check((torch.tensor([0.0]), torch.tensor([1.0])), refs, a, b, is_max=False)

    def test_broadcast_near_tie_flip(self):
        a = torch.tensor([[1.0], [2.0]])
        b = torch.tensor([1.0 + COMP_DTYPE_ULP / 4, 3.0, 0.5])
        refs = (torch.tensor([[1.0], [2.0]]), torch.tensor([1.0, 2.0, 0.0]))
        _check((torch.tensor([[2.0], [2.0]]), torch.tensor([0.0, 2.0, 0.0])), refs, a, b)

    def test_broadcast_duplicated_gradient_fails(self):
        a = torch.tensor([[1.0], [2.0]])
        b = torch.tensor([1.0 + COMP_DTYPE_ULP / 4, 3.0, 0.5])
        refs = (torch.tensor([[1.0], [2.0]]), torch.tensor([1.0, 2.0, 0.0]))
        with self.assertRaises(AssertionError):
            _check((torch.tensor([[2.0], [2.0]]), torch.tensor([1.0, 2.0, 0.0])), refs, a, b)


if __name__ == "__main__":
    run_tests()
