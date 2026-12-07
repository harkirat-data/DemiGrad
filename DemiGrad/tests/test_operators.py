from demigrad.operators import (add, multiply, divide, subtract, negate)

def test_add():
    assert add(2,3) == 5

def test_subtract():
    assert subtract(5,3) == 2

def test_multiply():
    assert multiply(2,3) == 6

def test_divide():
    assert divide(6,2) == 3

def test_negate():
    assert negate(5) == -5

def test_divide_by_zero():
    try:
        divide(5,0)
        assert False, "Expected ZeroDivisionError"
    except ZeroDivisionError:
        pass


import math

from demigrad.operators import (
    exp,
    log,
    sigmoid,
    relu,
    sigmoid_back,
    relu_back,
    log_back,
    exp_back
)


def test_exp():
    assert math.isclose(exp(1), math.e)


def test_log():
    assert math.isclose(log(math.e), 1.0)


def test_sigmoid():
    assert math.isclose(sigmoid(0), 0.5)


def test_relu():
    assert relu(-5) == 0
    assert relu(5) == 5


def test_sigmoid_back():
    assert math.isclose(sigmoid_back(0, 1), 0.25)


def test_relu_back():
    assert relu_back(-2, 1) == 0
    assert relu_back(2, 1) == 1


def test_log_back():
    assert math.isclose(log_back(2, 1), 0.5)


def test_exp_back():
    assert math.isclose(exp_back(0, 1), 1.0)