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