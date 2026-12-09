import math
import pytest

from demigrad import (
    Adam,
    BCELoss,
    CrossEntropyLoss,
    Parameter,
    SGD,
    Scalar,
    Tensor,
    check_gradients,
    no_grad,
)
from demigrad.losses import bce_loss, cross_entropy_loss


def test_cross_entropy_unnormalized_soft_targets_gradient():
    logits = Tensor([1.0, 2.0, 0.5, -0.5, 0.2, 1.3], (2, 3))
    unnormalized_targets = Tensor([0.5, 1.0, 0.5, 0.2, 0.2, 0.6], (2, 3))

    assert check_gradients(
        lambda z: cross_entropy_loss(z, unnormalized_targets),
        logits,
    )


def test_bce_rejects_nan_and_inf_predictions():
    targets = Tensor([1.0], (1,))
    with pytest.raises(ValueError, match="between 0 and 1"):
        bce_loss(Tensor([float("nan")], (1,)), targets)
    with pytest.raises(ValueError, match="between 0 and 1"):
        bce_loss(Tensor([float("inf")], (1,)), targets)


def test_pow_rejects_complex_and_zero_negative_and_handles_zero_fractional_grad():
    with pytest.raises(ValueError, match="fractional power"):
        _ = Tensor([-2.0], (1,)) ** 0.5
    with pytest.raises(ZeroDivisionError):
        _ = Tensor([0.0], (1,)) ** -1

    with pytest.raises(ValueError, match="fractional power"):
        _ = Scalar(-2.0) ** 0.5
    with pytest.raises(ZeroDivisionError):
        _ = Scalar(0.0) ** -1

    x = Tensor([0.0, 4.0], (2,), requires_grad=True)
    loss = (x ** 0.5).sum()
    loss.backward()
    assert x.grad.tolist()[0] == 0.0
    assert abs(x.grad.tolist()[1] - 0.25) < 1e-6


def test_multidim_broadcasting_and_various_matmul_shapes_gradients():
    a = Tensor([1.2, -0.5, 2.3, 0.7, -1.1, 1.8], (2, 1, 3))
    b = Tensor([0.5, 1.5, -0.8, 2.1], (1, 4, 1))
    c = Tensor([2.0, -1.0, 0.5], (3,))
    assert check_gradients(
        lambda x, y, z: ((x + y) * z - x / (y + 3.0)).sum(),
        a,
        b,
        c,
    )

    for m, k, n in [(1, 3, 1), (3, 2, 4), (4, 4, 4)]:
        ma = Tensor([0.1 * (i + 1) for i in range(m * k)], (m, k))
        mb = Tensor([0.2 * (i - 2) for i in range(k * n)], (k, n))
        assert check_gradients(lambda x, y: (x @ y).sum(), ma, mb)

    sq = Tensor([1.0, 2.0, 3.0, 4.0], (2, 2))
    assert check_gradients(lambda x: (x @ x).sum(), sq)


def test_softmax_1d_and_2d_with_non_uniform_weights():
    x1 = Tensor([1.0, -0.5, 2.0], (3,))
    w1 = Tensor([2.0, -1.5, 0.5], (3,))
    assert check_gradients(lambda z: (z.softmax() * w1).sum(), x1)

    x2 = Tensor([1.2, -0.3, 0.8, -1.1, 2.0, 0.4], (2, 3))
    w2 = Tensor([0.5, 1.2, -0.7, 1.5, -0.4, 0.9], (2, 3))
    assert check_gradients(lambda z: (z.softmax() * w2).sum(), x2)


def test_axis_reductions_3d_keepdims_true_and_false():
    t3 = Tensor([float(i + 1) for i in range(24)], (2, 3, 4))
    w_false = Tensor([1.0, -2.0, 0.5, 1.5, -0.5, 2.0, 1.0, -1.0], (2, 4))
    w_true = Tensor([1.0, -2.0, 0.5, 1.5, -0.5, 2.0, 1.0, -1.0], (2, 1, 4))

    assert check_gradients(lambda x: (x.sum(axis=1, keepdims=False) * w_false).sum(), t3)
    assert check_gradients(lambda x: (x.sum(axis=1, keepdims=True) * w_true).sum(), t3)
    assert check_gradients(
        lambda x: (x.mean(axis=-1, keepdims=False) * Tensor([1, 2, 3, 4, 5, 6], (2, 3))).sum(),
        t3,
    )


def test_manual_momentum_and_adam_two_step_exactness():
    p_m = Parameter([2.0], (1,))
    sgd_m = SGD([p_m], lr=0.1, momentum=0.5)
    (p_m ** 2).sum().backward()
    sgd_m.step()
    assert abs(p_m.item() - 1.6) < 1e-9

    sgd_m.zero_grad()
    (p_m ** 2).sum().backward()
    sgd_m.step()
    assert abs(p_m.item() - 1.08) < 1e-9

    p_a = Parameter([3.0], (1,))
    adam = Adam([p_a], lr=0.1, betas=(0.8, 0.9), eps=1e-8)
    (p_a ** 2).sum().backward()
    adam.step()
    m1 = 0.2 * 6.0
    v1 = 0.1 * 36.0
    expected1 = 3.0 - 0.1 * (m1 / 0.2) / (math.sqrt(v1 / 0.1) + 1e-8)
    assert abs(p_a.item() - expected1) < 1e-9

    adam.zero_grad()
    (p_a ** 2).sum().backward()
    g2 = 2.0 * expected1
    adam.step()
    m2 = 0.8 * m1 + 0.2 * g2
    v2 = 0.9 * v1 + 0.1 * (g2 * g2)
    m2_hat = m2 / (1.0 - 0.8 ** 2)
    v2_hat = v2 / (1.0 - 0.9 ** 2)
    expected2 = expected1 - 0.1 * m2_hat / (math.sqrt(v2_hat) + 1e-8)
    assert abs(p_a.item() - expected2) < 1e-9


def test_repeated_backward_no_grad_and_composite_slice_reshape_transpose():
    x = Tensor([2.0], (1,), requires_grad=True)
    y = (x * 3.0) * (x + 1.0)
    y.backward()
    assert abs(x.grad.item() - 15.0) < 1e-9
    y.backward()
    assert abs(x.grad.item() - 30.0) < 1e-9

    with no_grad():
        blocked = (x * 4.0).relu().sum()
    assert blocked.requires_grad is False
    assert blocked._prev == set()

    mat = Tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], (2, 3))
    assert check_gradients(
        lambda m: (m[-1, ::-1].reshape((3, 1)).T * Tensor([2.0, -1.0, 3.0], (1, 3))).sum(),
        mat,
    )
