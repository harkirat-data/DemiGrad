from examples.digits_classification import run_digits_classification
from examples.linear_regression import run_linear_regression
from examples.xor_nn import run_xor
from experiments.visualize import plot_regression_fit, plot_training_history


def test_linear_regression_example():
    results = run_linear_regression(epochs=100, lr=0.05, save_plots=False)

    assert abs(results["learned_weight"] - 2.5) < 0.2
    assert abs(results["learned_bias"] - (-1.2)) < 0.2
    assert results["test_loss"] < 0.05


def test_xor_example():
    results = run_xor(epochs=250, lr=0.05, save_plots=False)

    assert results["accuracy"] == 1.0
    assert results["loss"] < 0.05


def test_digits_classification_example():
    results = run_digits_classification(epochs=40, lr=0.03, save_plots=False)

    assert results["train_metrics"]["accuracy"] >= 0.95
    assert results["test_metrics"]["accuracy"] >= 0.95


def test_visualization_saves_png_files(tmp_path):
    loss_file = plot_training_history(
        {"train_loss": [1.0, 0.5, 0.2], "val_loss": [1.1, 0.6, 0.3]},
        "Test Loss",
        tmp_path / "loss.png",
    )
    fit_file = plot_regression_fit(
        [0.0, 1.0, 2.0],
        [1.0, 3.0, 5.0],
        [1.1, 2.9, 5.1],
        "Test Fit",
        tmp_path / "fit.png",
    )

    assert loss_file.exists() and loss_file.stat().st_size > 0
    assert fit_file.exists() and fit_file.stat().st_size > 0
