from demigrad.scalar import Scalar


def test_scalar_creation():
    a = Scalar(5)

    assert a.data == 5.0
    assert a.grad == 0.0


def test_addition():
    a = Scalar(5)
    b = Scalar(3)

    c = a + b

    assert c.data == 8.0
    assert len(c._prev) == 2
    assert c._op == "+"


def test_multiplication():
    a = Scalar(5)
    b = Scalar(3)

    c = a * b

    assert c.data == 15.0
    assert len(c._prev) == 2
    assert c._op == "*"


def test_subtraction():
    a = Scalar(5)
    b = Scalar(3)

    c = a - b

    assert c.data == 2.0


from demigrad.scalar import Scalar


def test_simple_multiplication_backward():

    a = Scalar(2)
    b = Scalar(3)

    c = a * b

    c.backward()

    assert a.grad == 3.0
    assert b.grad == 2.0


def test_addition_backward():

    a = Scalar(5)
    b = Scalar(3)

    c = a + b

    c.backward()

    assert a.grad == 1.0
    assert b.grad == 1.0


def test_chain_rule():

    a = Scalar(2)
    b = Scalar(3)

    c = a * b
    d = c + a

    d.backward()

    assert a.grad == 4.0
    assert b.grad == 2.0

def test_reverse_addition():
    x = Scalar(5)
    y = 2 + x
    assert y.data == 7


def test_reverse_multiplication():
    x = Scalar(5)
    y = 3 * x
    assert y.data == 15


def test_division_backward():
    a = Scalar(10)
    b = Scalar(2)

    c = a / b
    c.backward()

    assert a.grad == 0.5
    assert b.grad == -2.5


def test_power_backward():
    x = Scalar(3)
    y = x ** 2

    y.backward()

    assert x.grad == 6


def test_exp_backward():
    x = Scalar(0)
    y = x.exp()

    y.backward()

    assert x.grad == 1


def test_log_backward():
    x = Scalar(2)
    y = x.log()

    y.backward()

    assert abs(x.grad - 0.5) < 1e-6


def test_relu_backward():
    x = Scalar(-3)
    y = x.relu()

    y.backward()

    assert x.grad == 0


def test_relu_positive_backward():
    x = Scalar(3)
    y = x.relu()

    y.backward()

    assert x.grad == 1

def test_zero_grad():

    x = Scalar(3)
    y = x * x

    y.backward()

    assert x.grad == 6

    y.zero_grad()

    assert x.grad == 0
    assert y.grad == 0

def test_numerical_gradient():

    x = 3.0
    h = 0.00001

    f = lambda x: x ** 2

    numerical_grad = (
        f(x + h) - f(x - h)
    ) / (2 * h)

    analytical_grad = 2 * x

    assert abs(numerical_grad - analytical_grad) < 1e-5


def test_relu_chain_backward():
    x = Scalar(3)
    y = x.relu() * 4

    y.backward()

    assert x.grad == 4.0