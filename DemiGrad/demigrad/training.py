import random

from demigrad.tensor import Tensor
from demigrad.tensor_ops import no_grad


def _slice_rows(tensor, indices):
    if tensor.ndim < 1:
        raise ValueError("Batch tensors must have at least 1 dimension")

    num_samples = tensor.shape[0]
    row_size = tensor.size // num_samples
    values = tensor.tolist()

    batch_data = []
    for idx in indices:
        start = idx * row_size
        batch_data.extend(values[start : start + row_size])

    batch_shape = (len(indices),) + tensor.shape[1:]
    return Tensor(batch_data, batch_shape, requires_grad=tensor.requires_grad)


def iter_batches(x, y, batch_size=None, shuffle=True):
    """Yield (x_batch, y_batch) Tensor pairs."""
    if not isinstance(x, Tensor) or not isinstance(y, Tensor):
        raise TypeError("x and y must be Tensor instances")
    if x.ndim < 1 or y.ndim < 1:
        raise ValueError("x and y must have at least 1 dimension")
    if x.shape[0] != y.shape[0]:
        raise ValueError(
            f"Sample count mismatch: x has {x.shape[0]} samples, y has {y.shape[0]}"
        )

    num_samples = x.shape[0]
    if batch_size is not None and batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")

    if batch_size is None or batch_size >= num_samples:
        if not shuffle:
            yield x, y
            return
        indices = list(range(num_samples))
        random.shuffle(indices)
        yield _slice_rows(x, indices), _slice_rows(y, indices)
        return

    indices = list(range(num_samples))
    if shuffle:
        random.shuffle(indices)

    for start in range(0, num_samples, batch_size):
        batch_indices = indices[start : start + batch_size]
        yield _slice_rows(x, batch_indices), _slice_rows(y, batch_indices)


def accuracy(predictions, targets):
    """Compute classification accuracy for binary or multiclass predictions."""
    if not isinstance(predictions, Tensor) or not isinstance(targets, Tensor):
        raise TypeError("predictions and targets must be Tensor instances")

    if predictions.ndim == 2 and predictions.shape[1] > 1:
        rows, cols = predictions.shape
        pred_values = predictions.tolist()
        pred_classes = []
        for row in range(rows):
            start = row * cols
            row_vals = pred_values[start : start + cols]
            best_idx = max(range(cols), key=lambda i: row_vals[i])
            pred_classes.append(best_idx)

        if targets.shape == predictions.shape:
            target_values = targets.tolist()
            target_classes = []
            for row in range(rows):
                start = row * cols
                row_vals = target_values[start : start + cols]
                target_classes.append(max(range(cols), key=lambda i: row_vals[i]))
        elif targets.ndim == 1 and targets.shape[0] == rows:
            target_classes = [int(v) for v in targets.tolist()]
        else:
            raise ValueError("Target shape does not match multiclass predictions")

        correct = sum(1 for p, t in zip(pred_classes, target_classes) if p == t)
        return correct / rows

    if predictions.shape != targets.shape:
        raise ValueError(
            f"Shape mismatch: predictions {predictions.shape} and targets {targets.shape}"
        )

    pred_values = predictions.tolist()
    target_values = targets.tolist()
    correct = sum(
        1
        for p, t in zip(pred_values, target_values)
        if (1 if p >= 0.5 else 0) == (1 if t >= 0.5 else 0)
    )
    return correct / len(pred_values)


def train_step(model, optimizer, loss_fn, x_batch, y_batch):
    """Run one gradient descent step and return scalar loss."""
    optimizer.zero_grad()
    predictions = model(x_batch)
    loss = loss_fn(predictions, y_batch)
    loss.backward()
    optimizer.step()
    return loss.item()


def train_epoch(model, optimizer, loss_fn, x, y, batch_size=None, shuffle=True):
    """Train for one full pass over the dataset and return average loss."""
    model.train()
    total_loss = 0.0
    total_samples = 0

    for x_batch, y_batch in iter_batches(x, y, batch_size=batch_size, shuffle=shuffle):
        batch_loss = train_step(model, optimizer, loss_fn, x_batch, y_batch)
        batch_samples = x_batch.shape[0]
        total_loss += batch_loss * batch_samples
        total_samples += batch_samples

    return total_loss / total_samples


def evaluate(model, loss_fn, x, y, include_accuracy=False):
    """Evaluate a model without tracking gradients or updating parameters."""
    model.eval()
    with no_grad():
        predictions = model(x)
        loss = loss_fn(predictions, y).item()

    metrics = {"loss": loss}
    if include_accuracy:
        metrics["accuracy"] = accuracy(predictions, y)
    return metrics


def train(
    model,
    optimizer,
    loss_fn,
    x,
    y,
    epochs=100,
    batch_size=None,
    shuffle=True,
    scheduler=None,
    val_x=None,
    val_y=None,
    include_accuracy=False,
):
    """Train a model for multiple epochs and return recorded loss/metric history."""
    if epochs <= 0:
        raise ValueError("epochs must be a positive integer")

    history = {"train_loss": []}
    has_val = val_x is not None and val_y is not None
    if has_val:
        history["val_loss"] = []
        if include_accuracy:
            history["val_accuracy"] = []

    for _ in range(epochs):
        epoch_loss = train_epoch(
            model,
            optimizer,
            loss_fn,
            x,
            y,
            batch_size=batch_size,
            shuffle=shuffle,
        )
        history["train_loss"].append(epoch_loss)

        if scheduler is not None:
            scheduler.step()

        if has_val:
            val_metrics = evaluate(
                model,
                loss_fn,
                val_x,
                val_y,
                include_accuracy=include_accuracy,
            )
            history["val_loss"].append(val_metrics["loss"])
            if include_accuracy:
                history["val_accuracy"].append(val_metrics["accuracy"])

    return history
