import math
import random

from demigrad.tensor import Tensor


class Parameter(Tensor):
    def __init__(self, data, shape):
        super().__init__(data, shape, requires_grad=True)


class Module:
    def parameters(self):
        params = []

        for value in self.__dict__.values():
            if isinstance(value, Parameter):
                params.append(value)
            elif isinstance(value, Module):
                params.extend(value.parameters())
            elif isinstance(value, (list, tuple)):
                for item in value:
                    if isinstance(item, Parameter):
                        params.append(item)
                    elif isinstance(item, Module):
                        params.extend(item.parameters())

        return params

    def zero_grad(self):
        for parameter in self.parameters():
            parameter.grad = None

    def __call__(self, x):
        return self.forward(x)

    def forward(self, x):
        raise NotImplementedError


class Linear(Module):
    def __init__(self, in_features, out_features):
        if in_features <= 0 or out_features <= 0:
            raise ValueError("Feature dimensions must be positive")

        self.in_features = in_features
        self.out_features = out_features

        limit = math.sqrt(6.0 / (in_features + out_features))
        weights = [
            random.uniform(-limit, limit)
            for _ in range(in_features * out_features)
        ]
        biases = [0.0] * out_features

        self.weight = Parameter(weights, (in_features, out_features))
        self.bias = Parameter(biases, (out_features,))

    def forward(self, x):
        if x.ndim != 2 or x.shape[-1] != self.in_features:
            raise ValueError("Input must be a 2D tensor with the configured feature size")

        return (x @ self.weight) + self.bias
