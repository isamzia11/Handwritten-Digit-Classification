"""Plots: loss curves, sample digits, predictions and learning-rate comparison.

Every function saves its figure to a file and closes it, so the code works
the same way on a laptop, in Google Colab and on a GitHub Actions server.
"""

import matplotlib.pyplot as plt


def plot_loss_curves(history, path):
    """Plot training and validation loss for every epoch."""
    epochs = range(1, len(history["train_loss"]) + 1)

    figure, axis = plt.subplots(figsize=(8, 5))
    axis.plot(epochs, history["train_loss"], marker="o", label="Training loss")
    axis.plot(epochs, history["val_loss"], marker="o", label="Validation loss")
    axis.set_title("Training and Validation Loss")
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Loss")
    axis.legend()
    axis.grid(True)
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)
    print(f"Loss curves saved to {path}")


def plot_sample_digits(features, labels, path, count=16):
    """Show a grid of digit images with their actual labels."""
    figure, axes = plt.subplots(4, 4, figsize=(6, 6))
    flat_axes = axes.flatten()

    for index in range(count):
        image = features[index].reshape(8, 8)
        flat_axes[index].imshow(image, cmap="gray_r")
        flat_axes[index].set_title(f"Label: {int(labels[index])}")
        flat_axes[index].axis("off")

    figure.suptitle("Sample Handwritten Digits")
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)
    print(f"Sample digits saved to {path}")


def plot_predictions(features, actual_labels, predicted_labels, path, title, count=12):
    """Show images with actual digit, predicted digit and whether it was correct."""
    figure, axes = plt.subplots(3, 4, figsize=(8, 8.5))
    flat_axes = axes.flatten()

    # Show at most `count` images (there may be fewer, e.g. only a few mistakes)
    count = min(count, len(actual_labels))

    for index in range(len(flat_axes)):
        flat_axes[index].axis("off")

    for index in range(count):
        actual = int(actual_labels[index])
        predicted = int(predicted_labels[index])

        if actual == predicted:
            result = "Correct"
            color = "green"
        else:
            result = "Wrong"
            color = "red"

        image = features[index].reshape(8, 8)
        flat_axes[index].imshow(image, cmap="gray_r")
        flat_axes[index].set_title(
            f"Actual: {actual}  Predicted: {predicted}\n{result}",
            color=color,
            fontsize=9,
        )

    figure.suptitle(title)
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)
    print(f"Prediction examples saved to {path}")


def plot_learning_rate_comparison(histories, path):
    """Compare loss and accuracy curves for several learning rates.

    histories is a dictionary: {learning_rate: history_dictionary}.
    """
    figure, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    for learning_rate, history in histories.items():
        epochs = range(1, len(history["train_loss"]) + 1)
        label = f"lr = {learning_rate}"
        axes[0].plot(epochs, history["train_loss"], label=label)
        axes[1].plot(epochs, history["val_loss"], label=label)
        axes[2].plot(epochs, history["val_accuracy"], label=label)

    titles = ["Training Loss", "Validation Loss", "Validation Accuracy"]
    y_labels = ["Loss", "Loss", "Accuracy"]
    for index in range(3):
        axes[index].set_title(titles[index])
        axes[index].set_xlabel("Epoch")
        axes[index].set_ylabel(y_labels[index])
        axes[index].legend()
        axes[index].grid(True)

    figure.suptitle("Learning Rate Comparison (same data, model and initial weights)")
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)
    print(f"Learning rate comparison saved to {path}")
