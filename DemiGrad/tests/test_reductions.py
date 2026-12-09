import pytest

from demigrad.grad_check import check_gradients
from demigrad.tensor import Tensor


def test_sum():
    a = Tensor([1, 2, 3, 4, 5, 6], (2, 3))

    result = a.sum()

    assert result.item() == 21
    assert result.shape == ()


def test_mean():
    a = Tensor([1, 2, 3, 4, 5, 6], (2, 3))

    result = a.mean()

    assert result.item() == 3.5
    assert result.shape == ()


def test_single_element_reduction():
    a = Tensor([10], (1,))

    assert a.sum().item() == 10
    assert a.mean().item() == 10


def test_sum_and_mean_with_axis_and_keepdims():
    a = Tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], (2, 3))

    col_sum = a.sum(axis=0)
    assert col_sum.shape == (3,)
    assert col_sum.tolist() == [5.0, 7.0, 9.0]

    row_sum_keep = a.sum(axis=-1, keepdims=True)
    assert row_sum_keep.shape == (2, 1)
    assert row_sum_keep.tolist() == [6.0, 15.0]

    col_mean = a.mean(axis=0)
    assert col_mean.shape == (3,)
    assert col_mean.tolist() == [2.5, 3.5, 4.5]

    full_keep = a.mean(keepdims=True)
    assert full_keep.shape == (1, 1)
    assert full_keep.item() == 3.5


def test_axis_reduction_backward_with_broadcasting():
    x = Tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], (2, 3))
    weights = Tensor([2.0, -1.0], (2, 1))

    assert check_gradients(
        lambda t: (t.sum(axis=1, keepdims=True) * weights).sum(),
        x,
    )
    assert check_gradients(
        lambda t: (t.mean(axis=0) * Tensor([1.0, 2.0, 3.0], (3,))).sum(),
        x,
    )


def test_axis_reduction_errors():
    a = Tensor([1.0, 2.0, 3.0], (3,))
    with pytest.raises(ValueError):
        a.sum(axis=2)

    scalar = Tensor([5.0], ())
    with pytest.raises(ValueError):
        scalar.sum(axis=0)