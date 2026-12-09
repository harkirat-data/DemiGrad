import pytest

from demigrad.modules import Linear, Parameter, ReLU, Sequential, Sigmoid, Tanh
from demigrad.tensor import Tensor
from tests.gradient_check import numerical_gradient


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


def test_activation_modules():
    x = Tensor([-1.0, 0.0, 2.0], (3,))

    assert ReLU()(x).tolist() == [0.0, 0.0, 2.0]
    assert abs(Sigmoid()(Tensor([0.0], (1,))).tolist()[0] - 0.5) < 1e-6
    assert abs(Tanh()(Tensor([0.0], (1,))).tolist()[0]) < 1e-6


def test_sequential_forward_parameters_and_zero_grad():
    model = Sequential(
        Linear(2, 3),
        ReLU(),
        Linear(3, 1),
        Sigmoid(),
    )

    params = model.parameters()
    assert len(params) == 4

    x = Tensor([1.0, -2.0, 0.5, 1.5], (2, 2))
    out = model(x)
    assert out.shape == (2, 1)

    loss = out.sum()
    loss.backward()
    assert all(p.grad is not None for p in params)

    model.zero_grad()
    assert all(p.grad is None for p in params)


def test_sequential_backward_matches_numerical_gradient():
    layer1 = Linear(2, 2)
    layer1.weight = Parameter([0.5, -0.3, 0.2, 0.8], (2, 2))
    layer1.bias = Parameter([0.1, -0.2], (2,))

    layer2 = Linear(2, 1)
    layer2.weight = Parameter([0.4, -0.6], (2, 1))
    layer2.bias = Parameter([0.05], (1,))

    model = Sequential(layer1, Tanh(), layer2)
    x = Tensor([1.0, -1.5, 2.0, 0.5], (2, 2))

    loss = model(x).sum()
    loss.backward()
    analytical = list(layer1.weight.grad.tolist())

    def eval_weight1(w_values):
        layer1.weight = Parameter(w_values, (2, 2))
        return model(x).sum().item()

    numerical = numerical_gradient(eval_weight1, [0.5, -0.3, 0.2, 0.8])
    for actual, expected in zip(analytical, numerical):
        assert abs(actual - expected) < 1e-5