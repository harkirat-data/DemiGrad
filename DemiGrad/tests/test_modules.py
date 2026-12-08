import pytest

from demigrad.modules import Linear, Parameter
from demigrad.tensor import Tensor


def test_linear_forward():

    layer = Linear(3, 4)

    x = Tensor(
        [1.0, 2.0, 3.0,
         4.0, 5.0, 6.0],
        (2, 3)
    )

    output = layer(x)

    assert output.shape == (2, 4)


def test_linear_parameters():

    layer = Linear(3, 4)

    params = layer.parameters()

    assert len(params) == 2

    assert params[0].shape == (3, 4)
    assert params[1].shape == (4,)


def test_linear_backward():

    layer = Linear(3, 2)

    x = Tensor(
        [1.0, 2.0, 3.0],
        (1, 3)
    )

    output = layer(x)

    loss = output.sum()

    loss.backward()

    assert layer.weight.grad is not None
    assert layer.bias.grad is not None


def test_linear_indexes_input_features_for_each_batch_row():
    layer = Linear(2, 3)
    layer.weight = Parameter([1, 2, 3, 4, 5, 6], (2, 3))
    layer.bias = Parameter([0, 0, 0], (3,))

    output = layer(Tensor([1, 2, 3, 4], (2, 2)))

    assert output.shape == (2, 3)
    assert output.tolist() == [9, 12, 15, 19, 26, 33]


def test_linear_rejects_incorrect_input_feature_dimension():
    layer = Linear(2, 1)

    with pytest.raises(ValueError, match="feature size"):
        layer(Tensor([1, 2, 3], (1, 3)))


def test_linear_zero_grad_clears_all_parameters():
    layer = Linear(2, 1)
    for parameter in layer.parameters():
        parameter.grad = Tensor([1.0] * parameter.size, parameter.shape)

    layer.zero_grad()

    assert all(parameter.grad is None for parameter in layer.parameters())