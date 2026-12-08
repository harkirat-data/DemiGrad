from itertools import product
import math

def broadcast_shape(shape_a, shape_b):

    result = []

    reversed_a = shape_a[::-1]
    reversed_b = shape_b[::-1]

    max_dims = max(len(shape_a), len(shape_b))


    for i in range (max_dims):

        dim_a = reversed_a[i] if i < len(reversed_a) else 1
        dim_b = reversed_b[i] if i < len(reversed_b) else 1

        if dim_a == dim_b:
            result.append(dim_a)

        elif dim_a == 1:
            result.append(dim_b)

        elif dim_b == 1 :
            result.append(dim_a)

        else:
            raise ValueError("Shapes cannot be broadcast together")

    return tuple(result[::-1])

def broadcast_index(output_index, input_shape):
    offset = len(output_index) - len(input_shape)

    input_index = []

    for i, dimension in enumerate(input_shape):
        if dimension == 1:
            input_index.append(0)

        else:
            input_index.append(output_index[offset + i])

    return tuple(input_index)


def _elementwise(a, b, operation):

    from demigrad.tensor import Tensor

    output_shape = broadcast_shape(a.shape, b.shape)

    output_data = []

    indices = product(
        *[range(dimension) for dimension in output_shape]
    )

    for index in indices:

        index_a = broadcast_index(index, a.shape)
        index_b = broadcast_index(index, b.shape)

        value_a = a._tensor_data.get(index_a)
        value_b = b._tensor_data.get(index_b)

        output_data.append(operation(value_a, value_b))

    return Tensor(output_data, output_shape)


def add(a, b):
    return _elementwise(a, b, lambda x, y: x + y)


def subtract(a, b):
    return _elementwise(a, b, lambda x, y: x - y)


def multiply(a, b):
    return _elementwise(a, b, lambda x, y: x * y)


def divide(a, b):

    def safe_divide(x, y):

        if y == 0:
            raise ZeroDivisionError("Division by zero")

        return x / y

    return _elementwise(a, b, safe_divide)

#matrix multiplication
def matmul(a , b):

    from demigrad.tensor import Tensor
    
    #only support 2d matrices for now
    if a.ndim !=2 or b.ndim != 2:
        raise ValueError("matmul currently supports 2D tensors only!")

    rows_a, cols_a = a.shape
    rows_b, cols_b = b.shape

    if cols_a != rows_b:
        raise ValueError("Matrix Dimensions not matching")

    result = []

    for i in range(rows_a):
        for j in range(cols_b):
            total = 0
            for k in range(cols_a):
                total = total + (a[i,k] * b[k,j])
            result.append(total)

    return Tensor(result, (rows_a, cols_b))

def relu(a):
    from demigrad.tensor import Tensor

    result = []

    for value in a.tolist():
        result.append(max(0,value))

    return Tensor(result, a.shape)
    
def sigmoid(a):
    from demigrad.tensor import Tensor

    result = []

    for value in a.tolist():
        if value >= 0:
            output = 1 / (1 + math.exp(-value))

        else:
            exp_value = math.exp(value)
            output = exp_value / (1.0 + exp_value)

        result.append(output)

    return Tensor(result, a.shape)

def tanh(a):
    from demigrad.tensor import Tensor

    result =[]

    for value in a.tolist():
        result.append(math.tanh(value))

    return Tensor(result, a.shape)

def exp_tensor(a):
    from demigrad.tensor import Tensor

    result = []

    for value in a.tolist():
        result.append(math.exp(value))

    return Tensor(result, a.shape)

def log_tensor(a):
    from demigrad.tensor import Tensor

    result = []

    for value in a.tolist():
        if value <= 0 :
            raise ValueError("Log requires positive values")
        result.append(math.log(value))

    return Tensor(result, a.shape)

def softmax(a):
    from demigrad.tensor import Tensor

    if a.ndim != 1:
        raise ValueError("Softmax currently supports 1D tensors only")

    values = a.tolist()

    max_value = max(values)

    exponentials = [math.exp(value - max_value)
                    for value in values]
    total = sum(exponentials)

    result = [
        value / total
        for value in exponentials
    ]

    return Tensor( result , a.shape)

