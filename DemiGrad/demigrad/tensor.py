from demigrad.tensor_data import TensorData
from demigrad.tensor_ops import (add, subtract, multiply, divide, matmul,relu,sigmoid,tanh,exp_tensor,log_tensor,softmax)

class Tensor:

    def __init__(self, data, shape):
         self._tensor_data = TensorData(data, shape)
         self.shape = self._tensor_data.shape
         self.ndim = self._tensor_data.dims
         self.size = self._tensor_data.size
         self.grad = None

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

    def reshape(self,new_shape):
         
        new_shape = tuple(new_shape)

        new_size = 1

        for dimension in new_shape:
            if not isinstance(dimension, int) or dimension <= 0:
                  raise ValueError("Invalid shape")
            new_size *= dimension

        if new_size != self.size:
            raise ValueError("Cannot reshape tensor: size mismatch")

        return Tensor(self.tolist(), new_shape)

    def flatten(self):

        return Tensor(self.tolist(), (self.size,))

    def transpose(self):
        if self.ndim != 2:
              raise ValueError("Transpose currently supports 2D tensors only ")

        rows, cols = self.shape

        result = []

        for col in range(cols):
              for row in range(rows):
                   result.append(self[row,col])

        return Tensor(result,(cols, rows))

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