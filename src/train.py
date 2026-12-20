"""Training loop for the digit classifier."""

import csv
import random

import numpy as np
import torch
from torch import nn

from src.data_loader import RANDOM_SEED

LEARNING_RATE = 0.001
EPOCHS = 30
BATCH_SIZE = 32


def set_seed(seed=RANDOM_SEED):
    """Fix all random number generators so results are reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def validate(model, X_val, y_val, loss_fn):
    """Return (validation loss, validation accuracy) without computing gradients."""
    # Evaluation mode: tells layers we are not training (good habit, even
    # though this model has no Dropout or BatchNorm layers).
    model.eval()

    # No gradients are needed for evaluation, which saves memory and time.
    with torch.no_grad():
        logits = model(X_val)
        val_loss = loss_fn(logits, y_val).item()
        predictions = logits.argmax(dim=1)
        correct = (predictions == y_val).sum().item()

    val_accuracy = correct / len(y_val)
    return val_loss, val_accuracy


def train_model(
    model,
    X_train,
    y_train,
    X_val,
    y_val,
    learning_rate=LEARNING_RATE,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    verbose=True,
):
    """Train the model and return the metrics recorded after every epoch."""
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    history = {"train_loss": [], "val_loss": [], "val_accuracy": []}
    num_samples = len(X_train)

    for epoch in range(epochs):
        # 1. Training mode
        model.train()

        # 2. Shuffle: a random order of sample indices for this epoch
        shuffled_indices = torch.randperm(num_samples)

        total_loss = 0.0

        # 3. Go through the data in batches of batch_size samples
        for start in range(0, num_samples, batch_size):
            batch_indices = shuffled_indices[start:start + batch_size]
            X_batch = X_train[batch_indices]
            y_batch = y_train[batch_indices]

            # 4. Forward pass: compute raw scores (logits) for this batch
            logits = model(X_batch)

            # 5. Loss: how wrong the predictions are for this batch
            loss = loss_fn(logits, y_batch)

            # 6. Clear old gradients; PyTorch adds new gradients to old ones by default
            optimizer.zero_grad()

            # 7. Backpropagation: compute the gradient of the loss for every weight
            loss.backward()

            # 8. Update every weight a small step against its gradient (Adam rule)
            optimizer.step()

            # loss is the batch average, so weight it by the batch size
            total_loss += loss.item() * len(X_batch)

        # 9. Average training loss over all samples in this epoch
        train_loss = total_loss / num_samples

        # 10-13. Evaluation mode, no gradients, validation loss and accuracy
        val_loss, val_accuracy = validate(model, X_val, y_val, loss_fn)

        # 14. Save this epoch's metrics
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_accuracy"].append(val_accuracy)

        if verbose:
            print(f"Epoch {epoch + 1}/{epochs}")
            print(f"Train Loss: {train_loss:.3f}")
            print(f"Validation Loss: {val_loss:.3f}")
            print(f"Validation Accuracy: {val_accuracy:.3f}")

    return history


def save_history(history, path):
    """Write the per-epoch metrics to a CSV file."""
    with open(path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["epoch", "train_loss", "val_loss", "val_accuracy"])
        for index in range(len(history["train_loss"])):
            writer.writerow([
                index + 1,
                round(history["train_loss"][index], 4),
                round(history["val_loss"][index], 4),
                round(history["val_accuracy"][index], 4),
            ])
    print(f"Training history saved to {path}")
