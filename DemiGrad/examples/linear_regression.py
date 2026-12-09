from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.visualize import plot_regression_fit, plot_training_history
from demigrad.losses import MSELoss
from demigrad.modules import Linear
from demigrad.optimizers import SGD
from demigrad.tensor import Tensor
from demigrad.training import evaluate, train


def generate_linear_data(num_samples=40, seed=42):
    random.seed(seed)
    x_vals = []
    y_vals = []
    for i in range(num_samples):
        x_val = -2.0 + 4.0 * (i / (num_samples - 1))
        noise = random.uniform(-0.15, 0.15)
        y_val = 2.5 * x_val - 1.2 + noise
        x_vals.append(x_val)
        y_vals.append(y_val)
    return x_vals, y_vals


def run_linear_regression(epochs=120, lr=0.05, save_plots=True):
    random.seed(42)
    x_vals, y_vals = generate_linear_data(num_samples=40, seed=42)

    indices = list(range(len(x_vals)))
    random.shuffle(indices)
    split = int(0.8 * len(indices))
    train_idx, test_idx = indices[:split], indices[split:]

    x_train = Tensor([x_vals[i] for i in train_idx], (len(train_idx), 1))
    y_train = Tensor([y_vals[i] for i in train_idx], (len(train_idx), 1))
    x_test = Tensor([x_vals[i] for i in test_idx], (len(test_idx), 1))
    y_test = Tensor([y_vals[i] for i in test_idx], (len(test_idx), 1))

    model = Linear(1, 1)
    optimizer = SGD(model.parameters(), lr=lr)
    loss_fn = MSELoss()

    history = train(
        model,
        optimizer,
        loss_fn,
        x_train,
        y_train,
        epochs=epochs,
        batch_size=8,
        val_x=x_test,
        val_y=y_test,
    )

    test_metrics = evaluate(model, loss_fn, x_test, y_test)
    all_x = Tensor(x_vals, (len(x_vals), 1))
    all_preds = model(all_x).tolist()

    if save_plots:
        plot_training_history(
            history,
            "Linear Regression Training Loss",
            ROOT / "experiments" / "linear_regression_loss.png",
        )
        plot_regression_fit(
            x_vals,
            y_vals,
            all_preds,
            "Linear Regression Fit (True: y = 2.5x - 1.2)",
            ROOT / "experiments" / "linear_regression_fit.png",
        )

    return {
        "model": model,
        "history": history,
        "test_loss": test_metrics["loss"],
        "learned_weight": model.weight.item(),
        "learned_bias": model.bias.item(),
    }


if __name__ == "__main__":
    results = run_linear_regression()
    print(f"Learned weight: {results['learned_weight']:.4f} (expected ~2.5000)")
    print(f"Learned bias:   {results['learned_bias']:.4f} (expected ~-1.2000)")
    print(f"Test MSE loss:  {results['test_loss']:.6f}")
