def _check_same_shape(a,b):

    if a.shape != b.shape:
        raise ValueError(
            f"Shape mismatch: {a.shape} and {b.shape}"
        )

def add(a, b):
    from demigrad.tensor import Tensor

    _check_same_shape(a,b)

    result = []

    for i in range(a.size):
        value = a.tolist()[i] + b.tolist()[i]
        result.append(value)

    return Tensor(result, a.shape)

def subtract(a,b):
    from demigrad.tensor import Tensor

    _check_same_shape(a,b)

    result = []

    for i in range(a.size):
        value = a.tolist()[i] - b.tolist()[i]
        result.append(value)

    return Tensor(result, a.shape)

def multiply(a,b):
    from demigrad.tensor import Tensor

    _check_same_shape(a,b)

    result = []

    for i in range(a.size):
        value = a.tolist()[i] * b.tolist()[i]
        result.append(value)
        
    return Tensor(result, a.shape)

def divide(a,b):
    from demigrad.tensor import Tensor

    _check_same_shape(a,b)

    result = []

    for i in range(a.size):
        if b.tolist()[i] == 0:
            raise ZeroDivisionError("Division by zero")
        value = a.tolist()[i] / b.tolist()[i]
        result.append(value)
        
    return Tensor(result, a.shape)

