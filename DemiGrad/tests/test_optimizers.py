import math
import pytest

from demigrad.losses import mse_loss
from demigrad.modules import Linear, Parameter
from demigrad.optimizers import Adam, SGD, StepLR
from demigrad.tensor import Tensor


def test_sgd_single_step_and_zero_grad():
    p = Parameter([4.0, -2.0], (2,))
    optimizer = SGD([p], lr=0.1)

    loss = ((p - Tensor([1.0, 1.0], (2,))) ** 2).sum()
    loss.backward()
    # grad = [2*(4-1), 2*(-2-1)] = [6.0, -6.0]
    optimizer.step()

    assert abs(p.tolist()[0] - 3.4) < 1e-6
    assert abs(p.tolist()[1] - (-1.4)) < 1e-6

    optimizer.zero_grad()
    assert p.grad is None


def test_sgd_with_momentum_updates():
    p = Parameter([10.0], (1,))
    optimizer = SGD([p], lr=0.1, momentum=0.9)

    # Step 1: loss = 0.5 * p^2 -> grad = 10.0, v = 10.0, p = 10 - 0.1*10 = 9.0
    loss = (p ** 2).sum() * 0.5
    loss.backward()
    optimizer.step()
    assert abs(p.item() - 9.0) < 1e-6

    # Step 2: grad = 9.0, v = 0.9*10 + 9 = 18.0, p = 9 - 0.1*18 = 7.2
    optimizer.zero_grad()
    loss = (p ** 2).sum() * 0.5
    loss.backward()
    optimizer.step()
    assert abs(p.item() - 7.2) < 1e-6


def test_adam_step_exact_math_and_convergence():
    p = Parameter([5.0], (1,))
    optimizer = Adam([p], lr=0.5, betas=(0.9, 0.999), eps=1e-8)

    # First step with gradient = 2 * 5 = 10
    loss = (p ** 2).sum()
    loss.backward()
    optimizer.step()
    # m1 = 0.1*10 = 1.0 -> m_hat = 1.0/0.1 = 10.0
    # v1 = 0.001*100 = 0.1 -> v_hat = 0.1/0.001 = 100.0
    # p = 5.0 - 0.5 * (10 / (10 + 1e-8)) ~ 4.5
    assert abs(p.item() - 4.5) < 1e-6

    for _ in range(200):
        optimizer.zero_grad()
        loss = (p ** 2).sum()
        loss.backward()
        optimizer.step()

    assert abs(p.item()) < 1e-2


def test_optimizer_skips_none_grad():
    p_used = Parameter([2.0], (1,))
    p_unused = Parameter([3.0], (1,))
    optimizer = SGD([p_used, p_unused], lr=0.1)

    (p_used ** 2).sum().backward()
    optimizer.step()

    assert abs(p_used.item() - 1.6) < 1e-6
    assert p_unused.item() == 3.0


def test_step_lr_scheduler_and_set_lr():
    p = Parameter([1.0], (1,))
    optimizer = SGD([p], lr=0.1)
    scheduler = StepLR(optimizer, step_size=2, gamma=0.5)

    scheduler.step()
    assert abs(optimizer.lr - 0.1) < 1e-9

    scheduler.step()
    assert abs(optimizer.lr - 0.05) < 1e-9

    optimizer.set_lr(0.02)
    assert abs(optimizer.lr - 0.02) < 1e-9


def test_optimizer_validation_errors():
    p = Parameter([1.0], (1,))

    with pytest.raises(ValueError):
        SGD([p], lr=0.0)
    with pytest.raises(ValueError):
        SGD([p], lr=0.1, momentum=1.0)
    with pytest.raises(ValueError):
        Adam([p], betas=(1.0, 0.999))
    with pytest.raises(ValueError):
        StepLR(SGD([p]), step_size=0)


def test_linear_layer_reduces_loss_with_sgd():
    layer = Linear(2, 1)
    layer.weight = Parameter([0.0, 0.0], (2, 1))
    layer.bias = Parameter([0.0], (1,))

    x = Tensor([1.0, 2.0, 2.0, 1.0], (2, 2))
    y = Tensor([5.0, 4.0], (2, 1))

    optimizer = SGD(layer.parameters(), lr=0.05)
    initial_loss = mse_loss(layer(x), y).item()

    for _ in range(30):
        optimizer.zero_grad()
        loss = mse_loss(layer(x), y)
        loss.backward()
        optimizer.step()

    final_loss = mse_loss(layer(x), y).item()
    assert final_loss < initial_loss * 0.1
