import random
import pytest

from demigrad.losses import BCELoss, CrossEntropyLoss, MSELoss
from demigrad.modules import Linear, Parameter, Sequential, Sigmoid, Tanh
from demigrad.optimizers import Adam, SGD, StepLR
from demigrad.tensor import Tensor
from demigrad.training import accuracy, evaluate, iter_batches, train, train_step


def test_module_train_and_eval_mode_propagation():
    model = Sequential(Linear(2, 3), Tanh(), Linear(3, 1))
    assert model.training is True
    assert all(layer.training is True for layer in model.layers)

    model.eval()
    assert model.training is False
    assert all(layer.training is False for layer in model.layers)

    model.train()
    assert model.training is True
    assert all(layer.training is True for layer in model.layers)


def test_iter_batches_splits_and_validates():
    x = Tensor([1, 2, 3, 4, 5, 6, 7, 8], (4, 2))
    y = Tensor([10, 20, 30, 40], (4,))

    batches = list(iter_batches(x, y, batch_size=2, shuffle=False))
    assert len(batches) == 2
    assert batches[0][0].shape == (2, 2)
    assert batches[0][1].tolist() == [10, 20]
    assert batches[1][1].tolist() == [30, 40]

    with pytest.raises(ValueError):
        list(iter_batches(x, Tensor([1, 2], (2,)), batch_size=2))


def test_accuracy_binary_and_multiclass():
    # Binary
    preds_bin = Tensor([0.9, 0.2, 0.7, 0.1], (4, 1))
    targets_bin = Tensor([1.0, 0.0, 0.0, 0.0], (4, 1))
    assert abs(accuracy(preds_bin, targets_bin) - 0.75) < 1e-6

    # Multiclass with class indices
    logits = Tensor([2.0, 0.5, 0.1, 0.2, 1.5, 0.3], (2, 3))
    targets_cls = Tensor([0, 2], (2,))
    assert abs(accuracy(logits, targets_cls) - 0.5) < 1e-6

    # Multiclass with one-hot targets
    targets_onehot = Tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], (2, 3))
    assert abs(accuracy(logits, targets_onehot) - 1.0) < 1e-6


def test_train_step_and_linear_regression_training_loop():
    random.seed(42)
    model = Linear(1, 1)
    model.weight = Parameter([0.0], (1, 1))
    model.bias = Parameter([0.0], (1,))

    x = Tensor([1.0, 2.0, 3.0, 4.0], (4, 1))
    y = Tensor([3.0, 5.0, 7.0, 9.0], (4, 1))  # y = 2x + 1

    optimizer = SGD(model.parameters(), lr=0.05)
    loss_fn = MSELoss()

    first_loss = train_step(model, optimizer, loss_fn, x, y)
    history = train(
        model,
        optimizer,
        loss_fn,
        x,
        y,
        epochs=150,
        batch_size=2,
        shuffle=True,
    )

    assert history["train_loss"][-1] < first_loss * 0.01
    eval_metrics = evaluate(model, loss_fn, x, y)
    assert eval_metrics["loss"] < 1e-3
    assert model.training is False


def test_xor_training_with_adam_and_validation_metrics():
    random.seed(7)
    model = Sequential(
        Linear(2, 4),
        Tanh(),
        Linear(4, 1),
        Sigmoid(),
    )
    x = Tensor([0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0], (4, 2))
    y = Tensor([0.0, 1.0, 1.0, 0.0], (4, 1))

    optimizer = Adam(model.parameters(), lr=0.05)
    scheduler = StepLR(optimizer, step_size=150, gamma=0.5)
    loss_fn = BCELoss()

    history = train(
        model,
        optimizer,
        loss_fn,
        x,
        y,
        epochs=250,
        shuffle=False,
        scheduler=scheduler,
        val_x=x,
        val_y=y,
        include_accuracy=True,
    )

    assert len(history["train_loss"]) == 250
    assert len(history["val_loss"]) == 250
    assert history["val_accuracy"][-1] == 1.0

    eval_metrics = evaluate(model, loss_fn, x, y, include_accuracy=True)
    assert eval_metrics["accuracy"] == 1.0
    assert eval_metrics["loss"] < 0.1
