#Name : Isam Zia
#Roll no : TRN-2026-000346
"""The neural network and helpers to save and load it.

Architecture: 64 inputs -> 128 hidden neurons (ReLU) -> 10 outputs.

- nn.Linear(64, 128) holds a 128 x 64 weight matrix and 128 biases. Each hidden
  neuron computes a weighted sum of the 64 pixels plus its bias.
- ReLU sets negative values to 0. Without it, two linear layers would collapse
  into a single linear layer and could only learn straight-line boundaries.
- nn.Linear(128, 10) turns the 128 hidden values into 10 raw scores (logits),
  one per digit. The largest score is the predicted digit.

There is no Softmax at the end: nn.CrossEntropyLoss applies log-softmax
internally, so it must receive the raw logits.
"""

import torch
from torch import nn

DEFAULT_HIDDEN_SIZE = 128


class DigitClassifier(nn.Module):

    def __init__(self, hidden_size=DEFAULT_HIDDEN_SIZE):
        super().__init__()

        # hidden_size is 128 for the main model. The bonus experiment uses 8.
        self.network = nn.Sequential(
            nn.Linear(64, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, 10)
        )

    def forward(self, x):
        return self.network(x)


def count_parameters(model):
    """Return the number of trainable weights and biases in the model."""
    total = 0
    for parameter in model.parameters():
        if parameter.requires_grad:
            total += parameter.numel()
    return total


def save_model(model, path):
    """Save only the learned weights (the state dictionary), not the data."""
    torch.save(model.state_dict(), path)
    print(f"Model saved to {path}")


def load_model(path, hidden_size=DEFAULT_HIDDEN_SIZE):
    """Create a fresh model and fill it with saved weights.

    map_location="cpu" lets a model trained anywhere load on any machine.
    weights_only=True only loads tensors, which is the safe loading mode.
    """
    model = DigitClassifier(hidden_size=hidden_size)
    state_dict = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    return model
