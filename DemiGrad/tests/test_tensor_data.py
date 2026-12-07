import pytest

from demigrad.tensor_data import TensorData


def test_tensor_creation():

    tensor = TensorData(
        [1, 2, 3, 4, 5, 6],
        (2, 3)
    )

    assert tensor.shape == (2, 3)
    assert tensor.dims == 2
    assert tensor.size == 6


def test_stride_calculation():

    tensor = TensorData(
        [1, 2, 3, 4, 5, 6],
        (2, 3)
    )

    assert tensor.strides == (3, 1)


def test_index_to_position():

    tensor = TensorData(
        [1, 2, 3, 4, 5, 6],
        (2, 3)
    )

    assert tensor.index_to_position((0, 0)) == 0
    assert tensor.index_to_position((0, 2)) == 2
    assert tensor.index_to_position((1, 0)) == 3
    assert tensor.index_to_position((1, 2)) == 5


def test_get():

    tensor = TensorData(
        [1, 2, 3, 4, 5, 6],
        (2, 3)
    )

    assert tensor.get((0, 0)) == 1
    assert tensor.get((1, 2)) == 6


def test_set():

    tensor = TensorData(
        [1, 2, 3, 4, 5, 6],
        (2, 3)
    )

    tensor.set((1, 2), 99)

    assert tensor.get((1, 2)) == 99


def test_invalid_shape():

    with pytest.raises(ValueError):
        TensorData([1, 2, 3], (2, 2))


def test_invalid_index():

    tensor = TensorData([1, 2, 3, 4], (2, 2))

    with pytest.raises(IndexError):
        tensor.get((2, 0))