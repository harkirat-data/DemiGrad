import math

from demigrad.modules import Module
from demigrad.tensor import Tensor
from demigrad.tensor_ops import _accumulate_grad, is_grad_enabled


def _validate_matching_tensors(predictions, targets):
    if not isinstance(predictions, Tensor) or not isinstance(targets, Tensor):
        raise TypeError("Predictions and targets must be Tensor instances")
    if predictions.shape != targets.shape:
        raise ValueError(
            f"Shape mismatch: predictions {predictions.shape} and targets {targets.shape}"
        )


def mse_loss(predictions, targets):
    """Mean Squared Error loss: mean((predictions - targets) ** 2)."""
    _validate_matching_tensors(predictions, targets)
    diff = predictions - targets
    return (diff ** 2).mean()


def bce_loss(predictions, targets, eps=1e-12):
    """Binary Cross Entropy loss for probability predictions in [0, 1]."""
    _validate_matching_tensors(predictions, targets)

    pred_values = predictions.tolist()
    target_values = targets.tolist()
    n = predictions.size

    clamped_preds = []
    total_loss = 0.0

    for p, y in zip(pred_values, target_values):
        if not (0.0 <= p <= 1.0):
            raise ValueError("BCE predictions must be probabilities between 0 and 1")
        p_safe = min(max(p, eps), 1.0 - eps)
        clamped_preds.append(p_safe)
        total_loss += -(y * math.log(p_safe) + (1.0 - y) * math.log(1.0 - p_safe))

    requires_grad = is_grad_enabled() and (
        predictions.requires_grad or targets.requires_grad
    )
    result = Tensor(
        [total_loss / n],
        (),
        requires_grad=requires_grad,
        _children=(predictions, targets) if requires_grad else (),
        _op="bce_loss",
    )

    def _backward():
        if result.grad is None:
            return

        upstream = result.grad.item()

        if predictions.requires_grad:
            grad_preds = [
                upstream * ((p_safe - y) / (n * p_safe * (1.0 - p_safe)))
                for p_safe, y in zip(clamped_preds, target_values)
            ]
            _accumulate_grad(predictions, grad_preds)

        if targets.requires_grad:
            grad_targets = [
                upstream * (-(math.log(p_safe) - math.log(1.0 - p_safe)) / n)
                for p_safe in clamped_preds
            ]
            _accumulate_grad(targets, grad_targets)

    result._backward = _backward
    return result


def _parse_class_index(value, num_classes):
    if isinstance(value, bool):
        raise ValueError("Class index cannot be a boolean")
    if isinstance(value, float):
        if not value.is_integer():
            raise ValueError(f"Class index must be an integer, got {value}")
        value = int(value)
    elif not isinstance(value, int):
        raise ValueError(f"Class index must be an integer, got {type(value).__name__}")

    if value < 0 or value >= num_classes:
        raise IndexError(f"Class index {value} out of range for {num_classes} classes")
    return value


def _build_target_rows(logits, targets):
    rows = 1 if logits.ndim == 1 else logits.shape[0]
    num_classes = logits.shape[-1]

    if logits.ndim == 1:
        if isinstance(targets, Tensor):
            if targets.size != 1:
                raise ValueError("For 1D logits, targets tensor must contain one class index")
            raw_indices = [targets.item()]
        elif isinstance(targets, (list, tuple)):
            if len(targets) != 1:
                raise ValueError("For 1D logits, targets list must contain one class index")
            raw_indices = [targets[0]]
        else:
            raw_indices = [targets]
    else:
        if isinstance(targets, Tensor) and targets.shape == logits.shape:
            flat_targets = targets.tolist()
            return [
                flat_targets[row * num_classes : (row + 1) * num_classes]
                for row in range(rows)
            ]
        if isinstance(targets, Tensor) and targets.ndim == 1 and targets.shape[0] == rows:
            raw_indices = targets.tolist()
        elif isinstance(targets, (list, tuple)) and len(targets) == rows:
            raw_indices = list(targets)
        else:
            raise ValueError(
                "Targets must be class indices of length batch_size or match logits shape"
            )

    target_rows = []
    for raw_idx in raw_indices:
        class_idx = _parse_class_index(raw_idx, num_classes)
        one_hot = [0.0] * num_classes
        one_hot[class_idx] = 1.0
        target_rows.append(one_hot)
    return target_rows


def cross_entropy_loss(logits, targets):
    """Cross Entropy loss combining log-softmax and negative log-likelihood."""
    if not isinstance(logits, Tensor):
        raise TypeError("Logits must be a Tensor instance")
    if logits.ndim not in (1, 2):
        raise ValueError("Cross entropy loss supports 1D and 2D logits tensors")

    rows = 1 if logits.ndim == 1 else logits.shape[0]
    num_classes = logits.shape[-1]
    target_rows = _build_target_rows(logits, targets)

    logit_values = logits.tolist()
    probs_all = []
    total_loss = 0.0

    for row in range(rows):
        start = row * num_classes
        row_logits = logit_values[start : start + num_classes]

        # Shift by max logit for numerical stability before exponentiating.
        max_logit = max(row_logits)
        exponentials = [math.exp(z - max_logit) for z in row_logits]
        sum_exp = sum(exponentials)
        log_sum_exp = math.log(sum_exp)

        row_probs = [exp_val / sum_exp for exp_val in exponentials]
        probs_all.extend(row_probs)

        row_log_probs = [(z - max_logit) - log_sum_exp for z in row_logits]
        row_loss = -sum(t * lp for t, lp in zip(target_rows[row], row_log_probs))
        total_loss += row_loss

    requires_grad = is_grad_enabled() and logits.requires_grad
    result = Tensor(
        [total_loss / rows],
        (),
        requires_grad=requires_grad,
        _children=(logits,) if requires_grad else (),
        _op="cross_entropy_loss",
    )

    def _backward():
        if result.grad is None:
            return

        upstream = result.grad.item()

        if logits.requires_grad:
            gradients = []
            for row in range(rows):
                start = row * num_classes
                row_probs = probs_all[start : start + num_classes]
                row_target = target_rows[row]
                row_target_sum = sum(row_target)
                gradients.extend(
                    upstream * ((row_target_sum * prob - target) / rows)
                    for prob, target in zip(row_probs, row_target)
                )
            _accumulate_grad(logits, gradients)

    result._backward = _backward
    return result


class MSELoss(Module):
    def forward(self, predictions, targets):
        return mse_loss(predictions, targets)


class BCELoss(Module):
    def __init__(self, eps=1e-12):
        super().__init__()
        self.eps = eps

    def forward(self, predictions, targets):
        return bce_loss(predictions, targets, eps=self.eps)


class CrossEntropyLoss(Module):
    def forward(self, logits, targets):
        return cross_entropy_loss(logits, targets)
