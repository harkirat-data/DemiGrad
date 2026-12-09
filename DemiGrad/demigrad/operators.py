"""Mathematical operators for demigrad."""

def add(a: float, b: float ) -> float:
    return a + b

def subtract(a: float, b: float) -> float:
    return a - b

def multiply(a: float, b: float) -> float:
    return a * b

def divide(a: float, b: float) -> float:
    if b == 0:
        raise ZeroDivisionError("Cannot divide by zero")
    return a / b

def negate(a: float) -> float:
    return -a



import math

def exp(a: float) -> float:
    return math.exp(a)

def log(a: float) -> float:
    if a<=0:
        raise ValueError("Logarithm undefined for non-positive values")
    return math.log(a)

def sigmoid(a: float) -> float:
    return 1.0 / (1.0 + math.exp(-a))

def relu(a: float) -> float:
    return max(0.0, a)


def sigmoid_back(a: float, grad: float) -> float:
    s = sigmoid(a)
    return grad * s * (1-s)

def relu_back(a: float, grad: float) -> float:
    return grad if a > 0 else 0.0

def log_back(a: float, grad: float) -> float:
    if a <= 0:
        raise ValueError("Logarithm undefined for non-positive values")
    return grad / a

def exp_back(a: float, grad: float) -> float:
    return grad * math.exp(a)