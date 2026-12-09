from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.visualize import plot_training_history
from demigrad.losses import BCELoss
from demigrad.modules import Linear, Sequential, Sigmoid, Tanh
from demigrad.optimizers import Adam
from demigrad.tensor import Tensor
from demigrad.training import evaluate, train


def run_xor(epochs=300, lr=0.05, save_plots=True):
    random.seed(7)

    x = Tensor([0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0], (4, 2))
    y = Tensor([0.0, 1.0, 1.0, 0.0], (4, 1))

    model = Sequential(
        Linear(2, 6),
        Tanh(),
        Linear(6, 1),
        Sigmoid(),
    )
    optimizer = Adam(model.parameters(), lr=lr)
    loss_fn = BCELoss()

    history = train(
        model,
        optimizer,
        loss_fn,
        x,
        y,
        epochs=epochs,
        shuffle=False,
    )

    metrics = evaluate(model, loss_fn, x, y, include_accuracy=True)
    predictions = model(x).tolist()

    if save_plots:
        plot_training_history(
            history,
            "XOR Neural Network Training Loss",
            ROOT / "experiments" / "xor_loss.png",
        )

    return {
        "model": model,
        "history": history,
        "loss": metrics["loss"],
        "accuracy": metrics["accuracy"],
        "predictions": predictions,
    }


if __name__ == "__main__":
    results = run_xor()
    inputs = [(0, 0), (0, 1), (1, 0), (1, 1)]
    for pair, pred in zip(inputs, results["predictions"]):
        print(f"XOR{pair} -> prob={pred:.4f}, pred={1 if pred >= 0.5 else 0}")
    print(f"Final loss: {results['loss']:.6f}, Accuracy: {results['accuracy'] * 100:.1f}%")
