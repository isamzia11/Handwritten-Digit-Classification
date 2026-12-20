"""Baseline accuracy, validation metrics and the confusion matrix."""

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from torch import nn

from src.train import validate


def compute_baseline_accuracy(y_train, y_val):
    """Accuracy of always predicting the most frequent training label.

    Any model that actually learns from the pixels should beat this number.
    """
    counts = torch.bincount(y_train)
    most_frequent_label = counts.argmax().item()
    correct = (y_val == most_frequent_label).sum().item()
    accuracy = correct / len(y_val)
    print(f"Most frequent training label: {most_frequent_label}")
    print(f"Baseline accuracy: {accuracy:.3f}")
    print()
    return accuracy


def get_predictions(model, X):
    """Return the predicted digit for every row of X."""
    model.eval()
    with torch.no_grad():
        logits = model(X)
    return logits.argmax(dim=1)


def evaluate_model(model, X_val, y_val):
    """Compute and print loss, accuracy and counts of right/wrong predictions."""
    loss_fn = nn.CrossEntropyLoss()
    val_loss, val_accuracy = validate(model, X_val, y_val, loss_fn)

    predictions = get_predictions(model, X_val)
    num_correct = (predictions == y_val).sum().item()
    num_incorrect = len(y_val) - num_correct

    print("=== Evaluation on validation data ===")
    print(f"Validation Loss: {val_loss:.3f}")
    print(f"Validation Accuracy: {val_accuracy:.3f}")
    print(f"Correct predictions: {num_correct}")
    print(f"Incorrect predictions: {num_incorrect}")
    print()

    results = {
        "val_loss": val_loss,
        "val_accuracy": val_accuracy,
        "num_correct": num_correct,
        "num_incorrect": num_incorrect,
        "predictions": predictions,
    }
    return results


def print_most_confused(matrix, top_n=5):
    """Print the (actual, predicted) pairs that the model mixes up most often."""
    mistakes = []
    for actual in range(matrix.shape[0]):
        for predicted in range(matrix.shape[1]):
            if actual != predicted and matrix[actual, predicted] > 0:
                mistakes.append((matrix[actual, predicted], actual, predicted))

    mistakes.sort(reverse=True)

    print("Most common mistakes (actual -> predicted):")
    if len(mistakes) == 0:
        print("  None, every validation image was classified correctly.")
    for count, actual, predicted in mistakes[:top_n]:
        print(f"  {actual} -> {predicted}: {count} time(s)")
    print()


def plot_confusion_matrix(y_true, y_pred, path):
    """Build the confusion matrix, print it and save it as an image.

    Row = actual digit, column = predicted digit. The diagonal holds correct
    predictions; every number off the diagonal is a specific kind of mistake.
    """
    matrix = confusion_matrix(y_true, y_pred, labels=np.arange(10))

    print("Confusion matrix (rows = actual, columns = predicted):")
    print(matrix)
    print()
    print_most_confused(matrix)

    figure, axis = plt.subplots(figsize=(8, 7))
    display = ConfusionMatrixDisplay(confusion_matrix=matrix, display_labels=np.arange(10))
    display.plot(ax=axis, cmap="Blues", colorbar=True)
    axis.set_title("Confusion Matrix (Validation Set)")
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)
    print(f"Confusion matrix saved to {path}")
    return matrix
