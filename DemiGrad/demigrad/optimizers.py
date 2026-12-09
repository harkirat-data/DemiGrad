import math


class Optimizer:
    """Base class for parameter optimizers."""

    def __init__(self, parameters, lr=0.01):
        if lr <= 0:
            raise ValueError("Learning rate must be positive")
        self.parameters = list(parameters)
        self.lr = lr

    def set_lr(self, new_lr):
        if new_lr <= 0:
            raise ValueError("Learning rate must be positive")
        self.lr = new_lr

    def zero_grad(self):
        for param in self.parameters:
            param.grad = None

    def step(self):
        raise NotImplementedError


class SGD(Optimizer):
    """Stochastic Gradient Descent optimizer with optional momentum."""

    def __init__(self, parameters, lr=0.01, momentum=0.0):
        super().__init__(parameters, lr=lr)
        if momentum < 0.0 or momentum >= 1.0:
            raise ValueError("Momentum must be in [0.0, 1.0)")
        self.momentum = momentum
        self.velocities = [[0.0] * param.size for param in self.parameters]

    def step(self):
        for idx, param in enumerate(self.parameters):
            if param.grad is None:
                continue

            grads = param.grad.tolist()
            storage = param._tensor_data._storage

            if self.momentum == 0.0:
                for i in range(param.size):
                    storage[i] -= self.lr * grads[i]
            else:
                velocity = self.velocities[idx]
                for i in range(param.size):
                    velocity[i] = self.momentum * velocity[i] + grads[i]
                    storage[i] -= self.lr * velocity[i]


class Adam(Optimizer):
    """Adam optimizer with bias-corrected first and second moment estimates."""

    def __init__(self, parameters, lr=0.001, betas=(0.9, 0.999), eps=1e-8):
        super().__init__(parameters, lr=lr)
        if len(betas) != 2:
            raise ValueError("betas must be a tuple of two floats (beta1, beta2)")
        beta1, beta2 = betas
        if not (0.0 <= beta1 < 1.0) or not (0.0 <= beta2 < 1.0):
            raise ValueError("beta1 and beta2 must be in [0.0, 1.0)")
        if eps <= 0:
            raise ValueError("eps must be positive")

        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.t = 0
        self.m = [[0.0] * param.size for param in self.parameters]
        self.v = [[0.0] * param.size for param in self.parameters]

    def step(self):
        self.t += 1
        bias_correction1 = 1.0 - (self.beta1 ** self.t)
        bias_correction2 = 1.0 - (self.beta2 ** self.t)

        for idx, param in enumerate(self.parameters):
            if param.grad is None:
                continue

            grads = param.grad.tolist()
            storage = param._tensor_data._storage
            m_param = self.m[idx]
            v_param = self.v[idx]

            for i in range(param.size):
                g = grads[i]
                m_param[i] = self.beta1 * m_param[i] + (1.0 - self.beta1) * g
                v_param[i] = self.beta2 * v_param[i] + (1.0 - self.beta2) * (g * g)

                m_hat = m_param[i] / bias_correction1
                v_hat = v_param[i] / bias_correction2

                storage[i] -= self.lr * (m_hat / (math.sqrt(v_hat) + self.eps))


class StepLR:
    """Decays optimizer learning rate by gamma every step_size steps."""

    def __init__(self, optimizer, step_size, gamma=0.1):
        if step_size <= 0:
            raise ValueError("step_size must be a positive integer")
        if gamma <= 0:
            raise ValueError("gamma must be positive")
        self.optimizer = optimizer
        self.step_size = step_size
        self.gamma = gamma
        self.last_step = 0

    def step(self):
        self.last_step += 1
        if self.last_step % self.step_size == 0:
            self.optimizer.set_lr(self.optimizer.lr * self.gamma)
