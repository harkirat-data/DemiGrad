import math

from demigrad.grad_check import check_gradients
from demigrad.tensor import Tensor
from tests.gradient_check import numerical_gradient

def test_tensor_autograd_setup():

    a = Tensor([2.0], (1,), requires_grad=True)

    assert a.requires_grad is True
    assert a.grad is None
    assert a._prev == set()


def test_backward_initial_gradient():

    a = Tensor([5.0], (1,), requires_grad=True)

    a.backward()

    assert a.grad.tolist() == [1.0]

def test_add_backward():

    a = Tensor([2.0], (1,), requires_grad=True)
    b = Tensor([3.0], (1,), requires_grad=True)

    c = a + b
    c.backward()

    assert a.grad.tolist() == [1.0]
    assert b.grad.tolist() == [1.0]


def test_multiply_backward():

    a = Tensor([2.0], (1,), requires_grad=True)
    b = Tensor([3.0], (1,), requires_grad=True)

    c = a * b
    c.backward()

    assert a.grad.tolist() == [3.0]
    assert b.grad.tolist() == [2.0]


def test_broadcast_backward():

    a = Tensor([1.0, 2.0, 3.0], (3,), requires_grad=True)
    b = Tensor([2.0], (1,), requires_grad=True)

    c = a * b
    c.backward()

    assert a.grad.tolist() == [2.0, 2.0, 2.0]
    assert b.grad.tolist() == [6.0]

def test_matmul_backward():

    a = Tensor(
        [1.0, 2.0, 3.0, 4.0],
        (2, 2),
        requires_grad=True
    )

    b = Tensor(
        [5.0, 6.0, 7.0, 8.0],
        (2, 2),
        requires_grad=True
    )

    c = a @ b

    loss = c.sum()

    loss.backward()

    assert a.grad.tolist() == [11.0, 15.0, 11.0, 15.0]

    assert b.grad.tolist() == [4.0, 4.0, 6.0, 6.0]

def test_sum_backward():
    a = Tensor(
        [2.0, 4.0, 6.0],
        (3,),
        requires_grad=True
    )

    loss = a.sum()
    loss.backward()

    assert a.grad.tolist() == [1.0, 1.0, 1.0]


def test_mean_backward():

    a = Tensor(
        [2.0, 4.0, 6.0],
        (3,),
        requires_grad=True
    )

    loss = a.mean()
    loss.backward()

    expected = [1/3, 1/3, 1/3]

    for actual, target in zip(a.grad.tolist(), expected):
        assert abs(actual - target) < 1e-6

def test_relu_backward():

    a = Tensor(
        [-2.0, 0.0, 3.0],
        (3,),
        requires_grad=True
    )

    loss = a.relu().sum()
    loss.backward()

    assert a.grad.tolist() == [0.0, 0.0, 1.0]


def test_sigmoid_backward():

    a = Tensor(
        [0.0],
        (1,),
        requires_grad=True
    )

    loss = a.sigmoid().sum()
    loss.backward()

    assert abs(a.grad.tolist()[0] - 0.25) < 1e-6


def test_tanh_backward():

    a = Tensor(
        [0.0],
        (1,),
        requires_grad=True
    )

    loss = a.tanh().sum()
    loss.backward()

    assert abs(a.grad.tolist()[0] - 1.0) < 1e-6

def test_gradient_accumulation():

    x = Tensor([2.0], (1,), requires_grad=True)

    y = x * x

    y.backward()

    assert x.grad.tolist() == [4.0]

    y.backward()

    assert x.grad.tolist() == [8.0]

def test_broadcast_gradient_accumulation():

    a = Tensor([1.0, 2.0, 3.0], (3,), requires_grad=True)

    b = Tensor([2.0], (1,), requires_grad=True)

    loss = (a * b).sum()

    loss.backward()

    assert a.grad.tolist() == [2.0, 2.0, 2.0]
    assert b.grad.tolist() == [6.0]

def test_numerical_gradient():

    values = [2.0, 3.0, 4.0]

    # Autograd calculation
    x = Tensor(values, (3,), requires_grad=True)

    loss = (x * x + x * 3).sum()

    loss.backward()

    analytical = x.grad.tolist()

    # Independent numerical calculation
    def function(v):
        return sum(value**2 + 3*value for value in v)

    numerical = numerical_gradient(function, values)

    # Compare both gradients
    for actual, expected in zip(analytical, numerical):

        assert abs(actual - expected) < 1e-5

def test_exp_backward():

    x = Tensor([0.0, 1.0], (2,), requires_grad=True)

    loss = x.exp().sum()
    loss.backward()

    expected = [1.0, math.e]

    for actual, target in zip(x.grad.tolist(), expected):
        assert abs(actual - target) < 1e-6


def test_log_backward():

    x = Tensor([1.0, 2.0], (2,), requires_grad=True)

    loss = x.log().sum()
    loss.backward()

    expected = [1.0, 0.5]

    for actual, target in zip(x.grad.tolist(), expected):
        assert abs(actual - target) < 1e-6


def test_softmax_backward():

    x = Tensor([1.0, 2.0, 3.0], (3,), requires_grad=True)

    loss = x.softmax().sum()
    loss.backward()

    for gradient in x.grad.tolist():
        assert abs(gradient) < 1e-6

def test_reshape_backward():

    x = Tensor(
        [1.0, 2.0, 3.0, 4.0],
        (2, 2),
        requires_grad=True
    )

    y = x.reshape((4,))

    loss = y.sum()
    loss.backward()

    assert x.grad.tolist() == [1.0, 1.0, 1.0, 1.0]


def test_flatten_backward():

    x = Tensor(
        [1.0, 2.0, 3.0, 4.0],
        (2, 2),
        requires_grad=True
    )

    loss = x.flatten().sum()
    loss.backward()

    assert x.grad.tolist() == [1.0, 1.0, 1.0, 1.0]


def test_transpose_backward():

    x = Tensor(
        [1.0, 2.0, 3.0, 4.0],
        (2, 2),
        requires_grad=True
    )

    loss = x.transpose().sum()
    loss.backward()

    assert x.grad.tolist() == [1.0, 1.0, 1.0, 1.0]


def test_transpose_backward_preserves_index_mapping():
    x = Tensor(
        [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        (2, 3),
        requires_grad=True
    )

    transposed = x.transpose()
    transposed.backward(grad=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])

    assert x.grad.tolist() == [1.0, 3.0, 5.0, 2.0, 4.0, 6.0]


def test_neg_and_reverse_operators_backward():
    x = Tensor([2.0, 4.0], (2,), requires_grad=True)

    loss = (10.0 - x).sum() + (12.0 / x).sum() + (-x).sum() + (3.0 * x).sum()
    loss.backward()

    # d/dx (10 - x + 12/x - x + 3x) = -1 - 12/x^2 - 1 + 3 = 1 - 12/x^2
    expected = [1.0 - 12.0 / 4.0, 1.0 - 12.0 / 16.0]
    for actual, target in zip(x.grad.tolist(), expected):
        assert abs(actual - target) < 1e-6


def test_pow_backward_and_numerical_check():
    values = [2.0, -3.0, 4.0]
    x = Tensor(values, (3,), requires_grad=True)

    loss = ((x ** 3) + (x ** 0)).sum()
    loss.backward()

    analytical = x.grad.tolist()
    numerical = numerical_gradient(
        lambda v: sum(val ** 3 + 1.0 for val in v),
        values,
    )

    for actual, expected in zip(analytical, numerical):
        assert abs(actual - expected) < 1e-4


def test_softmax_2d_backward_matches_numerical_gradient():
    values = [1.0, 2.0, 0.5, -1.0, 0.0, 1.5]
    x = Tensor(values, (2, 3), requires_grad=True)
    weights = Tensor([1.0, 2.0, 3.0, 0.5, -1.0, 2.0], (2, 3))

    loss = (x.softmax() * weights).sum()
    loss.backward()
    analytical = x.grad.tolist()

    numerical = numerical_gradient(
        lambda v: (Tensor(v, (2, 3)).softmax() * weights).sum().item(),
        values,
    )
    for actual, expected in zip(analytical, numerical):
        assert abs(actual - expected) < 1e-5


def test_abs_sqrt_clamp_and_slice_backward():
    x = Tensor([-2.5, 1.5, 4.0], (3,))
    assert check_gradients(lambda t: t.abs().sum(), x)

    pos = Tensor([1.0, 4.0, 9.0], (3,))
    assert check_gradients(lambda t: t.sqrt().sum(), pos)

    clamped_input = Tensor([-2.0, 0.5, 3.0], (3,))
    assert check_gradients(
        lambda t: t.clamp(min_val=-1.0, max_val=2.0).sum(),
        clamped_input,
    )

    mat = Tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], (2, 3))
    assert check_gradients(lambda t: (t[:, 1:] * 2.0).sum(), mat)


def test_broadcasting_0d_scalar_tensor_backward():
    a = Tensor([3.0], (), requires_grad=True)
    b = Tensor([1.0, 2.0, 4.0], (3,), requires_grad=True)

    loss = (a * b).sum()
    loss.backward()

    assert a.grad.item() == 7.0
    assert b.grad.tolist() == [3.0, 3.0, 3.0]