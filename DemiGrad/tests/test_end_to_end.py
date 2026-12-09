import random

import demigrad
from demigrad import (
    Adam,
    CrossEntropyLoss,
    Linear,
    ReLU,
    Sequential,
    Tensor,
    check_gradients,
    evaluate,
    no_grad,
    train,
)


def test_public_package_exports():
    x = demigrad.ones((2, 2), requires_grad=True)
    y = demigrad.zeros((2, 2))
    assert (x + y).sum().item() == 4.0


def test_scalar_seed_backward_and_diamond_graph():
    a = Tensor([2.0, 3.0], (2,), requires_grad=True)
    b = Tensor([4.0, 5.0], (2,), requires_grad=True)

    # Diamond graph: `a` feeds both branches
    left = a * b
    right = a + 1.0
    loss = (left * right).sum()
    loss.backward(grad=2.0)

    # d/da [2 * (a*b*(a+1))] = 2 * b * (2a + 1)
    expected_a = [2.0 * 4.0 * 5.0, 2.0 * 5.0 * 7.0]
    for actual, target in zip(a.grad.tolist(), expected_a):
        assert abs(actual - target) < 1e-6

    assert check_gradients(
        lambda ta, tb: ((ta * tb) * (ta + 1.0)).sum(),
        Tensor([2.0, 3.0], (2,)),
        Tensor([4.0, 5.0], (2,)),
    )


def test_multiclass_classification_end_to_end():
    random.seed(11)
    # Three linearly separable clusters in 2D
    x_data = [
        -2.0, -2.0, -1.8, -2.1, -2.2, -1.7,
         0.0,  2.0,  0.2,  1.9, -0.2,  2.2,
         2.0, -1.0,  2.1, -0.8,  1.8, -1.2,
    ]
    y_data = [0, 0, 0, 1, 1, 1, 2, 2, 2]

    x = Tensor(x_data, (9, 2))
    y = Tensor(y_data, (9,))

    model = Sequential(Linear(2, 8), ReLU(), Linear(8, 3))
    optimizer = Adam(model.parameters(), lr=0.05)
    loss_fn = CrossEntropyLoss()

    history = train(model, optimizer, loss_fn, x, y, epochs=80, shuffle=True)
    metrics = evaluate(model, loss_fn, x, y, include_accuracy=True)

    assert history["train_loss"][-1] < history["train_loss"][0]
    assert metrics["accuracy"] == 1.0
    assert model.training is False

    with no_grad():
        preds = model(x)
        assert preds.requires_grad is False
