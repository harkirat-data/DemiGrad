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


def _unbroadcast(grad_values, output_shape, input_shape):
    result = [0.0] * (1 if not input_shape else math.prod(input_shape))

    for index in product(*[range(dimension) for dimension in output_shape]):
        input_index = broadcast_index(index, input_shape)

        position = 0
        stride = 1
        for i in range(len(input_shape) - 1, -1, -1):
            position += input_index[i] * stride
            stride *= input_shape[i]

        output_position = 0
        stride = 1
        for i in range(len(output_shape) - 1, -1, -1):
            output_position += index[i] * stride
            stride *= output_shape[i]

        result[position] += grad_values[output_position]

    return result


def _elementwise(a, b, operation, grad_a, grad_b):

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

    requires_grad = a.requires_grad or b.requires_grad
    result = Tensor(
        output_data,
        output_shape,
        requires_grad=requires_grad,
        _children=(a, b),
        _op="elementwise"
    )

    def _backward():

        if result.grad is None:
            return

        grad_values = result.grad.tolist()

        grad_a_values = [0.0] * a.size
        grad_b_values = [0.0] * b.size

        for index in product(*[range(d) for d in output_shape]):

            index_a = broadcast_index(index, a.shape)
            index_b = broadcast_index(index, b.shape)

            value_a = a._tensor_data.get(index_a)
            value_b = b._tensor_data.get(index_b)

            output_position = result._tensor_data.index_to_position(index)

            upstream = grad_values[output_position]

            position_a = a._tensor_data.index_to_position(index_a)
            position_b = b._tensor_data.index_to_position(index_b)

            if a.requires_grad:
                grad_a_values[position_a] += upstream * grad_a(value_a, value_b)
            if b.requires_grad:
                grad_b_values[position_b] += upstream * grad_b(value_a, value_b)

        if a.requires_grad:
            _accumulate_grad(
                a,
                grad_a_values
            )

        if b.requires_grad:
            _accumulate_grad(
                b,
                grad_b_values
            )

    result._backward = _backward

    return result


def add(a, b):
    return _elementwise(a, b, lambda x, y: x + y, lambda x,y : 1.0 , lambda x,y : 1.0)


def subtract(a, b):
    return _elementwise(a, b, lambda x, y: x - y,lambda x, y: 1.0,
        lambda x, y: -1.0)


def multiply(a, b):
    return _elementwise(a, b, lambda x, y: x * y,lambda x, y: y,
        lambda x, y: x)


def divide(a, b):

    def safe_divide(x, y):

        if y == 0:
            raise ZeroDivisionError("Division by zero")

        return x / y

    return _elementwise(a, b, safe_divide, lambda x,y : 1.0/ y , lambda x,y: -x / (y **2))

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

    result_data = []

    for i in range(rows_a):
        for j in range(cols_b):
            total = 0
            for k in range(cols_a):
                total = total + (a[i,k] * b[k,j])
            result_data.append(total)

    result = Tensor(
        result_data,
        (rows_a, cols_b),
        requires_grad=a.requires_grad or b.requires_grad,
        _children=(a, b),
        _op="matmul"
    )

    def _backward():
        if result.grad is None:
            return

        grad_a = [0.0] * a.size
        grad_b = [0.0] * b.size

        for i in range(rows_a):
            for j in range(cols_b):
                upstream = result.grad[i, j]

                for k in range(cols_a):
                    position_a = i * cols_a + k
                    position_b = k * cols_b + j

                    grad_a[position_a] += upstream * b[k, j]
                    grad_b[position_b] += a[i, k] * upstream

        if a.requires_grad:
            _accumulate_grad(a, grad_a)

        if b.requires_grad:
            _accumulate_grad(b, grad_b)

    result._backward = _backward

    return result

def relu(a):
    from demigrad.tensor import Tensor

    values = a.tolist()

    result = Tensor(
        [max(0.0, x) for x in values],
        a.shape,
        requires_grad=a.requires_grad,
        _children=(a,),
        _op="relu"
    )

    def _backward():

        if result.grad is None:
            return

        if a.requires_grad:

            upstream = result.grad.tolist()

            grad_values = [
                g if x > 0 else 0.0
                for x, g in zip(values, upstream)
            ]

            _accumulate_grad(a, grad_values)

    result._backward = _backward

    return result

def sigmoid(a):
    from demigrad.tensor import Tensor

    values = a.tolist()

    output = []

    for x in values:
        if x >= 0:
            s = 1.0 / (1.0 + math.exp(-x))
        else:
            exp_x = math.exp(x)
            s = exp_x / (1.0 + exp_x)

        output.append(s)

    result = Tensor(
        output,
        a.shape,
        requires_grad=a.requires_grad,
        _children=(a,),
        _op="sigmoid"
    )

    def _backward():

        if result.grad is None:
            return

        if a.requires_grad:

            upstream = result.grad.tolist()

            grad_values = [
                g * s * (1.0 - s)
                for s, g in zip(output, upstream)
            ]

            _accumulate_grad(a, grad_values)

    result._backward = _backward

    return result

def tanh(a):
    from demigrad.tensor import Tensor

    values = a.tolist()

    output = [math.tanh(x) for x in values]

    result = Tensor(
        output,
        a.shape,
        requires_grad=a.requires_grad,
        _children=(a,),
        _op="tanh"
    )

    def _backward():

        if result.grad is None:
            return

        if a.requires_grad:

            upstream = result.grad.tolist()

            grad_values = [
                g * (1.0 - y ** 2)
                for y, g in zip(output, upstream)
            ]

            _accumulate_grad(a, grad_values)

    result._backward = _backward

    return result

def exp_tensor(a):
    from demigrad.tensor import Tensor

    values = a.tolist()
    output = [math.exp(x) for x in values]

    result = Tensor(
        output,
        a.shape,
        requires_grad=a.requires_grad,
        _children=(a,),
        _op="exp"
    )

    def _backward():
        if result.grad is None:
            return
        if a.requires_grad:
            upstream = result.grad.tolist()
            gradients = [g * y for g, y in zip(upstream, output)]
            _accumulate_grad(a, gradients)

    result._backward = _backward
    return result
    
def log_tensor(a):
    from demigrad.tensor import Tensor

    values = a.tolist()

    if any(x <= 0 for x in values):
        raise ValueError("Log requires positive values")

    output = [math.log(x) for x in values]

    result = Tensor(
        output,
        a.shape,
        requires_grad=a.requires_grad,
        _children=(a,),
        _op="log"
    )

    def _backward():
        if result.grad is None:
            return

        if a.requires_grad:
            upstream = result.grad.tolist()

            gradients = [
                g / x for g, x in zip(upstream, values)
            ]

            _accumulate_grad(a, gradients)

    result._backward = _backward
    return result

def softmax(a):
    from demigrad.tensor import Tensor

    if a.ndim not in (1, 2):
        raise ValueError("Softmax currently supports 1D and 2D tensors")

    rows = 1 if a.ndim == 1 else a.shape[0]
    cols = a.shape[-1]
    values = a.tolist()
    output = []

    for row in range(rows):
        start = row * cols
        row_values = values[start : start + cols]
        max_value = max(row_values)
        exponentials = [math.exp(x - max_value) for x in row_values]
        total = sum(exponentials)
        output.extend(x / total for x in exponentials)

    result = Tensor(
        output,
        a.shape,
        requires_grad=a.requires_grad,
        _children=(a,),
        _op="softmax"
    )

    def _backward():
        if result.grad is None:
            return
        if a.requires_grad:
            upstream = result.grad.tolist()
            gradients = []
            for row in range(rows):
                start = row * cols
                row_output = output[start : start + cols]
                row_upstream = upstream[start : start + cols]
                dot_product = sum(g * y for g, y in zip(row_upstream, row_output))
                gradients.extend(
                    y * (g - dot_product)
                    for g, y in zip(row_upstream, row_output)
                )
            _accumulate_grad(a, gradients)

    result._backward = _backward
    return result

def sum_tensor(a):
    from demigrad.tensor import Tensor

    total = sum(a.tolist())
    result = Tensor(
        [total],
        (),
        requires_grad=a.requires_grad,
        _children=(a,),
        _op="sum"
    )

    def _backward():
        if result.grad is None:
            return
        if a.requires_grad:
            upstream = result.grad.item()
            _accumulate_grad(a, [upstream] * a.size)

    result._backward = _backward
    return result

def mean_tensor(a):
    from demigrad.tensor import Tensor

    average = sum(a.tolist()) / a.size

    result = Tensor(
        [average],
        (),
        requires_grad=a.requires_grad,
        _children=(a,),
        _op="mean"
    )

    def _backward():

        if result.grad is None:
            return

        if a.requires_grad:
            upstream = result.grad.item() / a.size

            _accumulate_grad(
                a,
                [upstream] * a.size
            )

    result._backward = _backward

    return result

def pow_tensor(a, power):
    from demigrad.tensor import Tensor

    if isinstance(power, bool) or not isinstance(power, (int, float)):
        raise TypeError("Power must be an int or float")

    values = a.tolist()
    output = [x ** power for x in values]

    result = Tensor(
        output,
        a.shape,
        requires_grad=a.requires_grad,
        _children=(a,),
        _op=f"**{power}"
    )

    def _backward():
        if result.grad is None:
            return
        if a.requires_grad:
            upstream = result.grad.tolist()
            if power == 0:
                gradients = [0.0 for _ in values]
            elif power == 1:
                gradients = list(upstream)
            else:
                gradients = [
                    g * power * (x ** (power - 1))
                    for x, g in zip(values, upstream)
                ]
            _accumulate_grad(a, gradients)

    result._backward = _backward
    return result

def _accumulate_grad(tensor, new_grad):
    from demigrad.tensor import Tensor

    if tensor.grad is None:
        tensor.grad = Tensor(new_grad, tensor.shape)
    else:
        old_grad = tensor.grad.tolist()

        combined = [
            old + new
            for old,new in zip(old_grad, new_grad)
        ]
        tensor.grad = Tensor(combined, tensor.shape)


