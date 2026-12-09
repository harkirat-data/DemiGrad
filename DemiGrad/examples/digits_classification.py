from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.visualize import plot_training_history
from demigrad.losses import CrossEntropyLoss
from demigrad.modules import Linear, ReLU, Sequential
from demigrad.optimizers import Adam, StepLR
from demigrad.tensor import Tensor
from demigrad.training import evaluate, train


# Compact 5x5 digit templates (0-4) so digit classification runs quickly
# in pure Python without requiring external downloads.
DIGIT_TEMPLATES = {
    0: [
        0, 1, 1, 1, 0,
        1, 0, 0, 0, 1,
        1, 0, 0, 0, 1,
        1, 0, 0, 0, 1,
        0, 1, 1, 1, 0,
    ],
    1: [
        0, 0, 1, 0, 0,
        0, 1, 1, 0, 0,
        0, 0, 1, 0, 0,
        0, 0, 1, 0, 0,
        0, 1, 1, 1, 0,
    ],
    2: [
        0, 1, 1, 1, 0,
        0, 0, 0, 0, 1,
        0, 1, 1, 1, 0,
        1, 0, 0, 0, 0,
        1, 1, 1, 1, 1,
    ],
    3: [
        1, 1, 1, 1, 0,
        0, 0, 0, 0, 1,
        0, 1, 1, 1, 0,
        0, 0, 0, 0, 1,
        1, 1, 1, 1, 0,
    ],
    4: [
        1, 0, 0, 1, 0,
        1, 0, 0, 1, 0,
        1, 1, 1, 1, 1,
        0, 0, 0, 1, 0,
        0, 0, 0, 1, 0,
    ],
}


def generate_digits_dataset(samples_per_class=12, noise_std=0.15, seed=123):
    random.seed(seed)
    features = []
    labels = []

    for digit, template in DIGIT_TEMPLATES.items():
        for _ in range(samples_per_class):
            noisy = [
                min(1.0, max(0.0, pixel + random.uniform(-noise_std, noise_std)))
                for pixel in template
            ]
            features.append(noisy)
            labels.append(digit)

    combined = list(zip(features, labels))
    random.shuffle(combined)

    flat_x = [pixel for sample, _ in combined for pixel in sample]
    flat_y = [label for _, label in combined]
    return Tensor(flat_x, (len(combined), 25)), Tensor(flat_y, (len(combined),))


def run_digits_classification(epochs=80, lr=0.03, save_plots=True):
    random.seed(123)
    x_train, y_train = generate_digits_dataset(samples_per_class=12, noise_std=0.15, seed=123)
    x_test, y_test = generate_digits_dataset(samples_per_class=6, noise_std=0.2, seed=456)

    model = Sequential(
        Linear(25, 16),
        ReLU(),
        Linear(16, 5),
    )
    optimizer = Adam(model.parameters(), lr=lr)
    scheduler = StepLR(optimizer, step_size=50, gamma=0.5)
    loss_fn = CrossEntropyLoss()

    history = train(
        model,
        optimizer,
        loss_fn,
        x_train,
        y_train,
        epochs=epochs,
        batch_size=15,
        scheduler=scheduler,
        val_x=x_test,
        val_y=y_test,
        include_accuracy=True,
    )

    train_metrics = evaluate(model, loss_fn, x_train, y_train, include_accuracy=True)
    test_metrics = evaluate(model, loss_fn, x_test, y_test, include_accuracy=True)

    if save_plots:
        plot_training_history(
            history,
            "5x5 Digits Classification Loss",
            ROOT / "experiments" / "digits_loss.png",
        )

    return {
        "model": model,
        "history": history,
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
    }


if __name__ == "__main__":
    results = run_digits_classification()
    print(
        f"Train Loss: {results['train_metrics']['loss']:.4f}, "
        f"Train Acc: {results['train_metrics']['accuracy'] * 100:.1f}%"
    )
    print(
        f"Test Loss:  {results['test_metrics']['loss']:.4f}, "
        f"Test Acc:  {results['test_metrics']['accuracy'] * 100:.1f}%"
    )
