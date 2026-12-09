from itertools import product
import math


_grad_enabled = True


def is_grad_enabled():
    return _grad_enabled


class no_grad:
    """Context manager that disables gradient tracking."""

    def __enter__(self):
        global _grad_enabled
        self._prev = _grad_enabled
        _grad_enabled = False
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        global _grad_enabled
        _grad_enabled = self._prev
        return False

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

    requires_grad = is_grad_enabled() and (a.requires_grad or b.requires_grad)
    result = Tensor(
        output_data,
        output_shape,
        requires_grad=requires_grad,
        _children=(a, b) if requires_grad else (),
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

    requires_grad = is_grad_enabled() and (a.requires_grad or b.requires_grad)
    result = Tensor(
        result_data,
        (rows_a, cols_b),
        requires_grad=requires_grad,
        _children=(a, b) if requires_grad else (),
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

    requires_grad = is_grad_enabled() and a.requires_grad
    result = Tensor(
        [max(0.0, x) for x in values],
        a.shape,
        requires_grad=requires_grad,
        _children=(a,) if requires_grad else (),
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

    requires_grad = is_grad_enabled() and a.requires_grad
    result = Tensor(
        output,
        a.shape,
        requires_grad=requires_grad,
        _children=(a,) if requires_grad else (),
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

    requires_grad = is_grad_enabled() and a.requires_grad
    result = Tensor(
        output,
        a.shape,
        requires_grad=requires_grad,
        _children=(a,) if requires_grad else (),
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

    requires_grad = is_grad_enabled() and a.requires_grad
    result = Tensor(
        output,
        a.shape,
        requires_grad=requires_grad,
        _children=(a,) if requires_grad else (),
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

    requires_grad = is_grad_enabled() and a.requires_grad
    result = Tensor(
        output,
        a.shape,
        requires_grad=requires_grad,
        _children=(a,) if requires_grad else (),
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

    requires_grad = is_grad_enabled() and a.requires_grad
    result = Tensor(
        output,
        a.shape,
        requires_grad=requires_grad,
        _children=(a,) if requires_grad else (),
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

def _normalize_axis(axis, ndim):
    if ndim == 0:
        raise ValueError("Cannot reduce along an axis for a 0D scalar tensor")
    if isinstance(axis, bool) or not isinstance(axis, int):
        raise TypeError("Axis must be an integer or None")
    if axis < -ndim or axis >= ndim:
        raise ValueError(f"Axis {axis} is out of bounds for {ndim}D tensor")
    return axis % ndim


def _reduce_tensor(a, axis, keepdims, is_mean):
    from demigrad.tensor import Tensor

    requires_grad = is_grad_enabled() and a.requires_grad
    op_name = "mean" if is_mean else "sum"

    if axis is None:
        total = sum(a.tolist())
        value = total / a.size if is_mean else total
        out_shape = (1,) * a.ndim if keepdims else ()

        result = Tensor(
            [value],
            out_shape,
            requires_grad=requires_grad,
            _children=(a,) if requires_grad else (),
            _op=op_name,
        )

        def _backward():
            if result.grad is None:
                return
            if a.requires_grad:
                upstream = result.grad.item()
                grad_val = upstream / a.size if is_mean else upstream
                _accumulate_grad(a, [grad_val] * a.size)

        result._backward = _backward
        return result

    norm_axis = _normalize_axis(axis, a.ndim)
    axis_size = a.shape[norm_axis]

    if keepdims:
        out_shape = tuple(
            1 if i == norm_axis else dim for i, dim in enumerate(a.shape)
        )
    else:
        out_shape = tuple(
            dim for i, dim in enumerate(a.shape) if i != norm_axis
        )

    outer_dims = a.shape[:norm_axis] + a.shape[norm_axis + 1 :]
    outer_coords = list(product(*[range(d) for d in outer_dims]))

    output_data = []
    for coord in outer_coords:
        total = 0.0
        for k in range(axis_size):
            in_coord = coord[:norm_axis] + (k,) + coord[norm_axis:]
            total += a._tensor_data.get(in_coord)
        output_data.append(total / axis_size if is_mean else total)

    result = Tensor(
        output_data,
        out_shape,
        requires_grad=requires_grad,
        _children=(a,) if requires_grad else (),
        _op=op_name,
    )

    def _backward():
        if result.grad is None:
            return
        if a.requires_grad:
            upstream_vals = result.grad.tolist()
            grad_a = [0.0] * a.size
            for out_pos, coord in enumerate(outer_coords):
                grad_val = upstream_vals[out_pos]
                if is_mean:
                    grad_val = grad_val / axis_size
                for k in range(axis_size):
                    in_coord = coord[:norm_axis] + (k,) + coord[norm_axis:]
                    in_pos = a._tensor_data.index_to_position(in_coord)
                    grad_a[in_pos] += grad_val
            _accumulate_grad(a, grad_a)

    result._backward = _backward
    return result


def sum_tensor(a, axis=None, keepdims=False):
    return _reduce_tensor(a, axis=axis, keepdims=keepdims, is_mean=False)


def mean_tensor(a, axis=None, keepdims=False):
    return _reduce_tensor(a, axis=axis, keepdims=keepdims, is_mean=True)


def abs_tensor(a):
    from demigrad.tensor import Tensor

    values = a.tolist()
    output = [abs(x) for x in values]
    requires_grad = is_grad_enabled() and a.requires_grad

    result = Tensor(
        output,
        a.shape,
        requires_grad=requires_grad,
        _children=(a,) if requires_grad else (),
        _op="abs",
    )

    def _backward():
        if result.grad is None:
            return
        if a.requires_grad:
            upstream = result.grad.tolist()
            gradients = [
                g * (1.0 if x > 0 else (-1.0 if x < 0 else 0.0))
                for x, g in zip(values, upstream)
            ]
            _accumulate_grad(a, gradients)

    result._backward = _backward
    return result


def sqrt_tensor(a):
    from demigrad.tensor import Tensor

    values = a.tolist()
    if any(x < 0 for x in values):
        raise ValueError("Square root requires non-negative values")

    output = [math.sqrt(x) for x in values]
    requires_grad = is_grad_enabled() and a.requires_grad

    result = Tensor(
        output,
        a.shape,
        requires_grad=requires_grad,
        _children=(a,) if requires_grad else (),
        _op="sqrt",
    )

    def _backward():
        if result.grad is None:
            return
        if a.requires_grad:
            upstream = result.grad.tolist()
            gradients = [
                0.0 if y == 0.0 else g * (0.5 / y)
                for y, g in zip(output, upstream)
            ]
            _accumulate_grad(a, gradients)

    result._backward = _backward
    return result


def clamp_tensor(a, min_val=None, max_val=None):
    from demigrad.tensor import Tensor

    if min_val is not None and max_val is not None and min_val > max_val:
        raise ValueError("min_val cannot be greater than max_val")

    values = a.tolist()
    output = []
    for x in values:
        val = x
        if min_val is not None and val < min_val:
            val = min_val
        if max_val is not None and val > max_val:
            val = max_val
        output.append(val)

    requires_grad = is_grad_enabled() and a.requires_grad
    result = Tensor(
        output,
        a.shape,
        requires_grad=requires_grad,
        _children=(a,) if requires_grad else (),
        _op="clamp",
    )

    def _backward():
        if result.grad is None:
            return
        if a.requires_grad:
            upstream = result.grad.tolist()
            gradients = []
            for x, g in zip(values, upstream):
                in_bounds = (min_val is None or x >= min_val) and (
                    max_val is None or x <= max_val
                )
                gradients.append(g if in_bounds else 0.0)
            _accumulate_grad(a, gradients)

    result._backward = _backward
    return result

def pow_tensor(a, power):
    from demigrad.tensor import Tensor

    if isinstance(power, bool) or not isinstance(power, (int, float)):
        raise TypeError("Power must be an int or float")

    values = a.tolist()
    output = [x ** power for x in values]

    requires_grad = is_grad_enabled() and a.requires_grad
    result = Tensor(
        output,
        a.shape,
        requires_grad=requires_grad,
        _children=(a,) if requires_grad else (),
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


