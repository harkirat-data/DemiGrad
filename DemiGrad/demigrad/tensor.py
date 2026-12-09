from itertools import product

from demigrad.tensor_data import TensorData
from demigrad.tensor_ops import (
    _accumulate_grad,
    abs_tensor,
    add,
    clamp_tensor,
    divide,
    exp_tensor,
    is_grad_enabled,
    log_tensor,
    matmul,
    mean_tensor,
    multiply,
    pow_tensor,
    relu,
    sigmoid,
    softmax,
    sqrt_tensor,
    subtract,
    sum_tensor,
    tanh,
)


def _scalar_to_tensor(value, shape):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"Unsupported operand type: {type(value).__name__}")
    size = 1
    for dim in shape:
        size *= dim
    return Tensor([value] * size, shape)


def zeros(shape, requires_grad=False):
    """Create a Tensor filled with 0.0."""
    size = 1
    for dim in shape:
        if isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0:
            raise ValueError("Dimensions must be positive integers")
        size *= dim
    return Tensor([0.0] * size, shape, requires_grad=requires_grad)


def ones(shape, requires_grad=False):
    """Create a Tensor filled with 1.0."""
    size = 1
    for dim in shape:
        if isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0:
            raise ValueError("Dimensions must be positive integers")
        size *= dim
    return Tensor([1.0] * size, shape, requires_grad=requires_grad)


def full(shape, value, requires_grad=False):
    """Create a Tensor filled with a constant numeric value."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError("Fill value must be an int or float")
    size = 1
    for dim in shape:
        if isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0:
            raise ValueError("Dimensions must be positive integers")
        size *= dim
    return Tensor([value] * size, shape, requires_grad=requires_grad)

class Tensor:

    def __init__(self, data, shape, requires_grad = False, _children=(), _op = ""):
         self._tensor_data = TensorData(data, shape)
         self.shape = self._tensor_data.shape
         self.ndim = self._tensor_data.dims
         self.size = self._tensor_data.size

         self.requires_grad = requires_grad
         self.grad = None

         self._prev = set(_children)
         self._op = _op

         self._backward = lambda: None

    def __repr__(self):
         return (
             f"Tensor(shape={self.shape}, "
             f"data={self._tensor_data._storage})"
         )
    
    def _normalize_int_index(self, idx, dim):
        if idx < 0:
            idx += self.shape[dim]
        if idx < 0 or idx >= self.shape[dim]:
            raise IndexError(
                f"Index {idx} out of bounds for dimension {dim} with size {self.shape[dim]}"
            )
        return idx

    def _resolve_slice(self, index):
        if not isinstance(index, tuple):
            index = (index,)

        if len(index) > self.ndim:
            raise IndexError(
                f"Too many indices ({len(index)}) for {self.ndim}D tensor"
            )

        is_full_scalar_index = len(index) == self.ndim and all(
            isinstance(item, int) and not isinstance(item, bool) for item in index
        )
        if is_full_scalar_index:
            norm = tuple(self._normalize_int_index(item, d) for d, item in enumerate(index))
            return True, norm, ()

        padded = index + (slice(None),) * (self.ndim - len(index))
        per_dim_indices = []
        out_shape = []

        for dim, item in enumerate(padded):
            if isinstance(item, int) and not isinstance(item, bool):
                per_dim_indices.append([self._normalize_int_index(item, dim)])
            elif isinstance(item, slice):
                indices = list(range(*item.indices(self.shape[dim])))
                if not indices:
                    raise ValueError("Empty slices are not supported by Tensor")
                per_dim_indices.append(indices)
                out_shape.append(len(indices))
            else:
                raise TypeError(f"Invalid tensor index type: {type(item).__name__}")

        positions = [
            self._tensor_data.index_to_position(coord)
            for coord in product(*per_dim_indices)
        ]
        return False, positions, tuple(out_shape)

    def __getitem__(self, index):
        is_scalar, target, out_shape = self._resolve_slice(index)
        if is_scalar:
            return self._tensor_data.get(target)

        out_data = [self._tensor_data._storage[pos] for pos in target]
        requires_grad = is_grad_enabled() and self.requires_grad
        result = Tensor(
            out_data,
            out_shape,
            requires_grad=requires_grad,
            _children=(self,) if requires_grad else (),
            _op="slice",
        )

        def _backward():
            if result.grad is None:
                return
            if self.requires_grad:
                grad_self = [0.0] * self.size
                for pos, grad_val in zip(target, result.grad.tolist()):
                    grad_self[pos] += grad_val
                _accumulate_grad(self, grad_self)

        result._backward = _backward
        return result

    def __setitem__(self, index, value):
        is_scalar, target, _ = self._resolve_slice(index)
        if is_scalar:
            self._tensor_data.set(target, value)
            return

        if isinstance(value, Tensor):
            values = value.tolist()
        elif isinstance(value, (list, tuple)):
            values = list(value)
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            values = [value] * len(target)
        else:
            raise TypeError(f"Invalid assignment value type: {type(value).__name__}")

        if len(values) != len(target):
            raise ValueError(
                f"Cannot assign {len(values)} values to slice of size {len(target)}"
            )

        for pos, val in zip(target, values):
            self._tensor_data._storage[pos] = val

    def tolist(self):
        return self._tensor_data._storage.copy()


    def __add__(self,other):
        if isinstance(other,Tensor):
            return add(self, other)

        return add(self, _scalar_to_tensor(other, self.shape))

    def __sub__(self,other):
            if isinstance(other,Tensor):
                return subtract(self, other)
    
            return subtract(self, _scalar_to_tensor(other, self.shape))

    def __mul__(self,other):
            if isinstance(other,Tensor):
                return multiply(self, other)
    
            return multiply(self, _scalar_to_tensor(other, self.shape))

    def __truediv__(self,other):
            if isinstance(other,Tensor):
                return divide(self, other)
    
            return divide(self, _scalar_to_tensor(other, self.shape))

    def __neg__(self):
        return self * -1.0

    def __radd__(self, other):
        return self + other

    def __rsub__(self, other):
        if isinstance(other, Tensor):
            return subtract(other, self)

        return subtract(_scalar_to_tensor(other, self.shape), self)

    def __rmul__(self, other):
        return self * other

    def __rtruediv__(self, other):
        if isinstance(other, Tensor):
            return divide(other, self)

        return divide(_scalar_to_tensor(other, self.shape), self)

    def __pow__(self, power):
        return pow_tensor(self, power)

    def reshape(self, *new_shape):
        if len(new_shape) == 1 and isinstance(new_shape[0], (tuple, list)):
            new_shape = tuple(new_shape[0])
        else:
            new_shape = tuple(new_shape)

        known_product = 1
        infer_index = None

        for idx, dimension in enumerate(new_shape):
            if isinstance(dimension, bool) or not isinstance(dimension, int):
                raise ValueError("Invalid shape")
            if dimension == -1:
                if infer_index is not None:
                    raise ValueError("Only one dimension can be -1 in reshape")
                infer_index = idx
            elif dimension <= 0:
                raise ValueError("Invalid shape")
            else:
                known_product *= dimension

        if infer_index is not None:
            if self.size % known_product != 0:
                raise ValueError("Cannot reshape tensor: size mismatch")
            inferred = self.size // known_product
            new_shape = (
                new_shape[:infer_index] + (inferred,) + new_shape[infer_index + 1 :]
            )
        elif known_product != self.size:
            raise ValueError("Cannot reshape tensor: size mismatch")

        requires_grad = is_grad_enabled() and self.requires_grad
        result = Tensor(
            self.tolist(),
            new_shape,
            requires_grad=requires_grad,
            _children=(self,) if requires_grad else (),
            _op="reshape",
        )

        def _backward():
            if result.grad is None:
                return

            if self.requires_grad:
                _accumulate_grad(self, result.grad.tolist())

        result._backward = _backward

        return result

    def flatten(self):

        return self.reshape((self.size,))

    @property
    def T(self):
        return self.transpose()

    def transpose(self):
        if self.ndim != 2:
              raise ValueError("Transpose currently supports 2D tensors only ")

        rows, cols = self.shape

        result_data = []

        for col in range(cols):
              for row in range(rows):
                   result_data.append(self[row,col])

        requires_grad = is_grad_enabled() and self.requires_grad
        result = Tensor(
            result_data,
            (cols, rows),
            requires_grad=requires_grad,
            _children=(self,) if requires_grad else (),
            _op="transpose"
        )
        
        def _backward():
            if result.grad is None:
                return

            if self.requires_grad:

                gradients = []

                for row in range(rows):
                    for col in range(cols):
                        gradients.append(result.grad[col, row])

                _accumulate_grad(self, gradients)

        result._backward = _backward
        return result

    def matmul(self, other):
        if not isinstance(other, Tensor):
            raise TypeError("Matrix multiplication requires a tensor")
        return matmul(self, other)

    def __matmul__(self, other):
        return self.matmul(other)

    def relu(self):
        return relu(self)


    def sigmoid(self):
        return sigmoid(self)


    def tanh(self):
        return tanh(self)


    def exp(self):
        return exp_tensor(self)


    def log(self):
        return log_tensor(self)


    def softmax(self):
        return softmax(self)

    def sum(self, axis=None, keepdims=False):
         return sum_tensor(self, axis=axis, keepdims=keepdims)

    def mean(self, axis=None, keepdims=False):
         return mean_tensor(self, axis=axis, keepdims=keepdims)

    def abs(self):
        return abs_tensor(self)

    def sqrt(self):
        return sqrt_tensor(self)

    def clamp(self, min_val=None, max_val=None):
        return clamp_tensor(self, min_val=min_val, max_val=max_val)

    def item(self):
         if self.size != 1:
              raise ValueError("item() requires a Tensor with exactly one element")
         return self._tensor_data._storage[0]

    def backward(self, grad=None):
        if not self.requires_grad:
            raise RuntimeError("This Tensor does not require gradients")

        topo = []
        visited = set()

        def build_topo(node):
            if node not in visited:
                visited.add(node)
                for child in node._prev:
                    build_topo(child)
                topo.append(node)

        build_topo(self)

        for node in topo:
            if node is not self and node._prev:
                node.grad = None

        if grad is None:
            self.grad = Tensor([1.0] * self.size, self.shape)
        elif isinstance(grad, Tensor):
            if grad.shape != self.shape:
                raise ValueError("Gradient shape must match tensor shape")
            self.grad = grad
        elif isinstance(grad, (int, float)) and not isinstance(grad, bool):
            if self.size != 1:
                raise ValueError("Scalar gradient only valid for 1-element tensors")
            self.grad = Tensor([grad], self.shape)
        else:
            grad_values = list(grad)
            if len(grad_values) != self.size:
                raise ValueError("Gradient size must match tensor size")
            self.grad = Tensor(grad_values, self.shape)

        for node in reversed(topo):
            node._backward()

    def zero_grad(self):
        visited = set()
        stack = [self]

        while stack:
            node = stack.pop()

            if node in visited:
                continue

            visited.add(node)
            node.grad = None

            for child in node._prev:
                stack.append(child)
        