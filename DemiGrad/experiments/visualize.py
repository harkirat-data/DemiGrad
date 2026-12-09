from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_training_history(history, title, output_path):
    """Save training (and optional validation) loss curve to a PNG file."""
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    train_losses = history["train_loss"]
    epochs = list(range(1, len(train_losses) + 1))

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(epochs, train_losses, label="Train Loss", linewidth=2)

    if "val_loss" in history:
        ax.plot(epochs, history["val_loss"], label="Validation Loss", linewidth=2, linestyle="--")

    ax.set_title(title)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_file)
    plt.close(fig)
    return output_file


def plot_regression_fit(x_values, y_true, y_pred, title, output_path):
    """Save scatter plot of ground-truth points and fitted regression line."""
    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    pairs = sorted(zip(x_values, y_pred), key=lambda item: item[0])
    sorted_x = [p[0] for p in pairs]
    sorted_pred = [p[1] for p in pairs]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter(x_values, y_true, label="Data", alpha=0.8)
    ax.plot(sorted_x, sorted_pred, color="red", label="Model Fit", linewidth=2)
    ax.set_title(title)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_file)
    plt.close(fig)
    return output_file
