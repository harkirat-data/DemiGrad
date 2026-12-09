from demigrad.tensor_data import TensorData
from demigrad.tensor_ops import (
    add,
    subtract,
    multiply,
    divide,
    matmul,
    relu,
    sigmoid,
    tanh,
    exp_tensor,
    log_tensor,
    softmax,
    sum_tensor,
    mean_tensor,
    pow_tensor,
)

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
    
    def __getitem__(self, index):
         if not isinstance(index, tuple):
             index = (index,)
         return self._tensor_data.get(index)

    def __setitem__(self, index, value):
        if not isinstance(index, tuple):
            index = (index,)
        self._tensor_data.set(index, value)

    def tolist(self):
        return self._tensor_data._storage.copy()


    def __add__(self,other):
        if isinstance(other,Tensor):
            return add(self, other)

        other = Tensor([other] * self.size, self.shape)
        return add(self, other)

    def __sub__(self,other):
            if isinstance(other,Tensor):
                return subtract(self, other)
    
            other = Tensor([other] * self.size, self.shape)
            return subtract(self, other)

    def __mul__(self,other):
            if isinstance(other,Tensor):
                return multiply(self, other)
    
            other = Tensor([other] * self.size, self.shape)
            return multiply(self, other)

    def __truediv__(self,other):
            if isinstance(other,Tensor):
                return divide(self, other)
    
            other = Tensor([other] * self.size, self.shape)
            return divide(self, other)

    def __neg__(self):
        return self * -1.0

    def __radd__(self, other):
        return self + other

    def __rsub__(self, other):
        if isinstance(other, Tensor):
            return subtract(other, self)

        other = Tensor([other] * self.size, self.shape)
        return subtract(other, self)

    def __rmul__(self, other):
        return self * other

    def __rtruediv__(self, other):
        if isinstance(other, Tensor):
            return divide(other, self)

        other = Tensor([other] * self.size, self.shape)
        return divide(other, self)

    def __pow__(self, power):
        return pow_tensor(self, power)

    def reshape(self,new_shape):

        from demigrad.tensor_ops import _accumulate_grad
         
        new_shape = tuple(new_shape)

        new_size = 1

        for dimension in new_shape:
            if isinstance(dimension, bool) or not isinstance(dimension, int) or dimension <= 0:
                  raise ValueError("Invalid shape")
            new_size *= dimension

        if new_size != self.size:
            raise ValueError("Cannot reshape tensor: size mismatch")

        result = Tensor(self.tolist(), new_shape, requires_grad= self.requires_grad, _children = (self,), _op = "reshape")

        def _backward():
            if result.grad is None:
                return

            if self.requires_grad:
                _accumulate_grad(self, result.grad.tolist())

        result._backward = _backward

        return result

    def flatten(self):

        return self.reshape((self.size,))

    def transpose(self):
        from demigrad.tensor_ops import _accumulate_grad

        if self.ndim != 2:
              raise ValueError("Transpose currently supports 2D tensors only ")

        rows, cols = self.shape

        result_data = []

        for col in range(cols):
              for row in range(rows):
                   result_data.append(self[row,col])

        result = Tensor(
            result_data,
            (cols, rows),
            requires_grad=self.requires_grad,
            _children=(self,),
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

    def sum(self):
         return sum_tensor(self)

    def mean(self):
         return mean_tensor(self)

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
        