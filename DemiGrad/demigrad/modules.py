import math
import random

from demigrad.tensor import Tensor


class Parameter(Tensor):
    def __init__(self, data, shape):
        super().__init__(data, shape, requires_grad=True)


class Module:
    def __init__(self):
        self.training = True

    def train(self, mode=True):
        self.training = mode

        def set_mode(item):
            if isinstance(item, Module):
                item.train(mode)
            elif isinstance(item, (list, tuple)):
                for sub_item in item:
                    set_mode(sub_item)
            elif isinstance(item, dict):
                for sub_item in item.values():
                    set_mode(sub_item)

        for value in self.__dict__.values():
            set_mode(value)

        return self

    def eval(self):
        return self.train(False)

    def parameters(self):
        params = []
        seen = set()

        def collect(item):
            if isinstance(item, Parameter):
                if id(item) not in seen:
                    seen.add(id(item))
                    params.append(item)
            elif isinstance(item, Module):
                for param in item.parameters():
                    if id(param) not in seen:
                        seen.add(id(param))
                        params.append(param)
            elif isinstance(item, (list, tuple)):
                for sub_item in item:
                    collect(sub_item)
            elif isinstance(item, dict):
                for sub_item in item.values():
                    collect(sub_item)

        for value in self.__dict__.values():
            collect(value)

        return params

    def zero_grad(self):
        for parameter in self.parameters():
            parameter.grad = None

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def forward(self, *args, **kwargs):
        raise NotImplementedError


class Linear(Module):
    def __init__(self, in_features, out_features):
        super().__init__()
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


class Sequential(Module):
    def __init__(self, *layers):
        super().__init__()
        if len(layers) == 1 and isinstance(layers[0], (list, tuple)):
            layers = layers[0]
        self.layers = list(layers)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class ReLU(Module):
    def forward(self, x):
        return x.relu()


class Sigmoid(Module):
    def forward(self, x):
        return x.sigmoid()


class Tanh(Module):
    def forward(self, x):
        return x.tanh()
