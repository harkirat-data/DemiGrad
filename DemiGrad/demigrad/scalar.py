import math

class Scalar:
    def __init__(self, data, _children=(), _op=""):
        self.data = float(data)

        self.prev = set(_children)
        self._prev = self.prev
        self._op = _op
        self.grad = 0.0
        self._backward = lambda: None

    def __repr__(self): ## Basically shows the actual scalar value, rather than the memory address of the object, eg -> scalar(5.0) instead of <__main__.Scalar object at 0x000001E2D4B1F250>
        return f"Scalar({self.data})"

    #addition
    def __add__(self, other):
        other = other if isinstance(other, Scalar) else Scalar(other) # if other is not a scalar, convert it to a scalar
        result = Scalar(self.data + other.data, (self, other), "+")

        def _backward():
            self.grad += result.grad
            other.grad += result.grad

        result._backward = _backward
        return result
    
    #multiplication
    def __mul__(self, other):
        other = other if isinstance(other, Scalar) else Scalar(other)
        result = Scalar(self.data * other.data, (self, other), "*")

        def _backward():
            self.grad += other.data * result.grad
            other.grad += self.data * result.grad

        result._backward = _backward
        return result

    def __radd__(self, other):
        return self + other

    def __rmul__(self, other):
        return self * other

    # Negation
    def __neg__(self):
        return self * -1

    # Subtraction
    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return Scalar(other) - self

    # Backpropagation
    def backward(self):

        topo = []
        visited = set()

        def build_topo(node):

            if node not in visited:

                visited.add(node)

                for child in node._prev:
                    build_topo(child)

                topo.append(node)

        build_topo(self)

        # Seed gradient
        self.grad = 1.0

        # Reverse topological order
        for node in reversed(topo):
            node._backward()


    def __truediv__(self, other):
        other = other if isinstance(other, Scalar) else Scalar(other)

        if other.data == 0:
            raise ZeroDivisionError("Cannot divide by zero")

        result = Scalar(self.data / other.data, (self, other), "/")

        def _backward():
            self.grad += (1 / other.data) * result.grad
            other.grad += (-self.data / (other.data ** 2)) * result.grad

        result._backward = _backward
        return result

    def __rtruediv__(self, other):
        return Scalar(other) / self


    def __pow__(self, power):

        if isinstance(power, bool) or not isinstance(power, (int, float)):
            raise TypeError("Power must be an int or float")
        if self.data < 0 and isinstance(power, float) and not power.is_integer():
            raise ValueError("Cannot raise negative values to a fractional power")
        if self.data == 0 and power < 0:
            raise ZeroDivisionError("Cannot raise zero to a negative power")

        result = Scalar(self.data ** power, (self,), f"**{power}")

        def _backward():
            if self.data == 0 and power < 1:
                local = 0.0
            elif power == 0:
                local = 0.0
            else:
                local = power * (self.data ** (power - 1))
            self.grad += local * result.grad

        result._backward = _backward
        return result 

    def exp(self):
        result = Scalar(math.exp(self.data), (self,), "exp")

        def _backward():
            self.grad += math.exp(self.data) * result.grad

        result._backward = _backward
        return result

    def log(self):

        if self.data <= 0:
            raise ValueError("Logarithm undefined for non-positive values")
        result = Scalar(math.log(self.data), (self,), "log")

        def _backward():
            self.grad += (1 / self.data) * result.grad

        result._backward = _backward
        return result

    def relu(self):
        result = Scalar(max(0.0, self.data), (self,), "ReLU")

        def _backward():
            self.grad += (
                1.0 if self.data > 0 else 0.0
            ) * result.grad
        result._backward = _backward
        return result

    def zero_grad(self): ## to rectify the gradient accumulation problem

        visited = set()
        stack = [self]

        while stack:

            node = stack.pop()

            if node not in visited:
                visited.add(node)
                node.grad = 0.0     

                for child in node._prev:
                    stack.append(child)
                    