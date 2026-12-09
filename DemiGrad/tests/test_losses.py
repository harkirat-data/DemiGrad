import math
import pytest

from demigrad.losses import (
    BCELoss,
    CrossEntropyLoss,
    MSELoss,
    bce_loss,
    cross_entropy_loss,
    mse_loss,
)
from demigrad.modules import Linear, Sequential, Sigmoid
from demigrad.tensor import Tensor
from tests.gradient_check import numerical_gradient


def test_mse_loss_forward_and_backward():
    preds = Tensor([2.0, 4.0], (2,), requires_grad=True)
    targets = Tensor([1.0, 2.0], (2,))

    loss = MSELoss()(preds, targets)
    # ((2-1)^2 + (4-2)^2) / 2 = (1 + 4) / 2 = 2.5
    assert abs(loss.item() - 2.5) < 1e-6

    loss.backward()
    # d/d_pred = 2 * (pred - target) / 2 = [1.0, 2.0]
    for actual, expected in zip(preds.grad.tolist(), [1.0, 2.0]):
        assert abs(actual - expected) < 1e-6


def test_mse_loss_numerical_gradient():
    values = [1.5, -0.5, 2.0, 0.25]
    targets_data = [1.0, 0.0, 1.0, -1.0]

    preds = Tensor(values, (2, 2), requires_grad=True)
    targets = Tensor(targets_data, (2, 2))
    loss = mse_loss(preds, targets)
    loss.backward()
    analytical = preds.grad.tolist()

    numerical = numerical_gradient(
        lambda v: mse_loss(Tensor(v, (2, 2)), targets).item(),
        values,
    )
    for actual, expected in zip(analytical, numerical):
        assert abs(actual - expected) < 1e-5


def test_bce_loss_forward_and_numerical_gradient():
    values = [0.8, 0.2, 0.9, 0.4]
    targets_data = [1.0, 0.0, 1.0, 0.0]

    preds = Tensor(values, (4, 1), requires_grad=True)
    targets = Tensor(targets_data, (4, 1))
    loss = BCELoss()(preds, targets)

    expected_loss = -(
        math.log(0.8) + math.log(0.8) + math.log(0.9) + math.log(0.6)
    ) / 4.0
    assert abs(loss.item() - expected_loss) < 1e-6

    loss.backward()
    analytical = preds.grad.tolist()
    numerical = numerical_gradient(
        lambda v: bce_loss(Tensor(v, (4, 1)), targets).item(),
        values,
    )
    for actual, expected in zip(analytical, numerical):
        assert abs(actual - expected) < 1e-5


def test_bce_loss_handles_boundary_probabilities_and_rejects_invalid():
    preds = Tensor([0.0, 1.0], (2,))
    targets = Tensor([0.0, 1.0], (2,))
    loss = bce_loss(preds, targets)
    assert loss.item() < 1e-6

    with pytest.raises(ValueError, match="between 0 and 1"):
        bce_loss(Tensor([-0.1, 0.5], (2,)), targets)


def test_cross_entropy_loss_2d_forward_and_numerical_gradient():
    logit_values = [2.0, 1.0, 0.1, 0.5, 2.5, 0.3]
    logits = Tensor(logit_values, (2, 3), requires_grad=True)
    targets = Tensor([0, 1], (2,))

    loss = CrossEntropyLoss()(logits, targets)

    # Row 0 target=0, Row 1 target=1
    row0 = [2.0, 1.0, 0.1]
    row1 = [0.5, 2.5, 0.3]
    exp0 = [math.exp(x - max(row0)) for x in row0]
    exp1 = [math.exp(x - max(row1)) for x in row1]
    expected_loss = (
        -math.log(exp0[0] / sum(exp0)) - math.log(exp1[1] / sum(exp1))
    ) / 2.0
    assert abs(loss.item() - expected_loss) < 1e-6

    loss.backward()
    analytical = logits.grad.tolist()
    numerical = numerical_gradient(
        lambda v: cross_entropy_loss(Tensor(v, (2, 3)), targets).item(),
        logit_values,
    )
    for actual, expected in zip(analytical, numerical):
        assert abs(actual - expected) < 1e-5


def test_cross_entropy_loss_1d_and_large_logits_stability():
    logits = Tensor([1000.0, 1001.0, 999.0], (3,), requires_grad=True)
    loss = cross_entropy_loss(logits, 1)
    assert math.isfinite(loss.item())

    loss.backward()
    assert abs(sum(logits.grad.tolist())) < 1e-6
    assert logits.grad.tolist()[1] < 0.0


def test_cross_entropy_loss_validation_errors():
    with pytest.raises(IndexError):
        cross_entropy_loss(Tensor([1.0, 2.0], (1, 2)), [2])

    with pytest.raises(ValueError):
        mse_loss(Tensor([1.0, 2.0], (2,)), Tensor([1.0], (1,)))


def test_loss_end_to_end_with_sequential_module():
    model = Sequential(Linear(2, 1), Sigmoid())
    x = Tensor([1.0, 2.0, -1.0, 0.5], (2, 2))
    targets = Tensor([1.0, 0.0], (2, 1))

    preds = model(x)
    loss = BCELoss()(preds, targets)
    loss.backward()

    assert all(p.grad is not None for p in model.parameters())
