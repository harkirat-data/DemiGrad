from demigrad.tensor import Tensor
from demigrad.tensor_ops import no_grad


def numerical_gradient(function, values, h=1e-5):
    """Compute central-difference numerical gradients for a Python list of values."""
    gradients = []

    for i in range(len(values)):
        positive = values.copy()
        negative = values.copy()

        positive[i] += h
        negative[i] -= h

        f_positive = function(positive)
        f_negative = function(negative)

        gradients.append((f_positive - f_negative) / (2.0 * h))

    return gradients


def check_gradients(function, *tensors, eps=1e-5, tol=1e-4):
    """Verify Tensor autograd gradients against central-difference numerical gradients."""
    for tensor in tensors:
        if not isinstance(tensor, Tensor):
            raise TypeError("All inputs to check_gradients must be Tensor instances")
        tensor.requires_grad = True
        tensor.grad = None

    output = function(*tensors)
    loss = output if output.size == 1 else output.sum()
    loss.backward()

    for tensor_idx, tensor in enumerate(tensors):
        if tensor.grad is None:
            raise AssertionError(f"Tensor {tensor_idx} did not receive a gradient")

        analytical = tensor.grad.tolist()
        storage = tensor._tensor_data._storage
        original_values = storage.copy()

        try:
            for i in range(tensor.size):
                storage[i] = original_values[i] + eps
                with no_grad():
                    pos_out = function(*tensors)
                    pos_val = (pos_out if pos_out.size == 1 else pos_out.sum()).item()

                storage[i] = original_values[i] - eps
                with no_grad():
                    neg_out = function(*tensors)
                    neg_val = (neg_out if neg_out.size == 1 else neg_out.sum()).item()

                storage[i] = original_values[i]
                numerical = (pos_val - neg_val) / (2.0 * eps)

                diff = abs(analytical[i] - numerical)
                if diff >= tol:
                    raise AssertionError(
                        f"Gradient mismatch at tensor {tensor_idx} index {i}: "
                        f"analytical={analytical[i]}, numerical={numerical}, diff={diff}"
                    )
        finally:
            for i, val in enumerate(original_values):
                storage[i] = val

    return True
