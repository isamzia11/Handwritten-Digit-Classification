"""Load, inspect, normalize, split and validate the Scikit-learn digits dataset.

Data flow in this file:
    load_raw_data -> inspect_data -> normalize_features -> split_data
    -> convert_to_tensors -> validate_data

prepare_data() runs all of these steps in order.
"""

import numpy as np
import torch
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

# The same seed is used everywhere so every run gets the same train/validation split.
RANDOM_SEED = 42
VALIDATION_SIZE = 0.2
NUM_FEATURES = 64
NUM_CLASSES = 10
MAX_PIXEL_VALUE = 16.0


def load_raw_data():
    """Load the digits dataset and return features, labels and 8x8 images."""
    digits = load_digits()
    X = digits.data  # shape (1797, 64): each row is one flattened 8x8 image
    y = digits.target  # shape (1797,): the digit (0-9) shown in each image
    images = digits.images  # shape (1797, 8, 8): the original images
    return X, y, images


def inspect_data(X, y):
    """Print basic facts about the dataset before any preprocessing."""
    print("=== Data inspection ===")
    print(f"Dataset size: {X.shape[0]} samples")
    print(f"Feature count: {X.shape[1]}")
    print(f"Number of classes: {len(np.unique(y))}")
    print(f"Minimum pixel value: {X.min()}")
    print(f"Maximum pixel value: {X.max()}")
    print("Examples per class:")
    labels, counts = np.unique(y, return_counts=True)
    for label, count in zip(labels, counts):
        print(f"  Digit {label}: {count}")
    print()


def normalize_features(X):
    """Scale pixel values from the range 0-16 to the range 0-1.

    Small, similar-sized inputs keep the first layer's outputs in a sensible
    range, which makes gradient descent more stable and faster.
    """
    return X / MAX_PIXEL_VALUE


def split_data(X, y):
    """Split into 80% training and 20% validation data.

    stratify=y keeps the same proportion of each digit in both parts.
    random_state fixes the split so all experiments use identical data.
    """
    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=VALIDATION_SIZE,
        stratify=y,
        random_state=RANDOM_SEED,
    )
    return X_train, X_val, y_train, y_val


def convert_to_tensors(X, y):
    """Convert NumPy arrays into PyTorch tensors.

    Features become float32 because the network's weights are float32.
    Labels become long (64-bit integers) because CrossEntropyLoss expects
    the index of the correct class, not a one-hot vector or a float.
    """
    X_tensor = torch.tensor(X, dtype=torch.float32)
    y_tensor = torch.tensor(y, dtype=torch.long)
    return X_tensor, y_tensor


def validate_data(X_train, X_val, y_train, y_val):
    """Run simple sanity checks. Raises an error if something is wrong."""
    assert len(X_train) > 0, "Training set is empty"
    assert len(X_val) > 0, "Validation set is empty"

    assert len(X_train) == len(y_train), "Training inputs and labels have different lengths"
    assert len(X_val) == len(y_val), "Validation inputs and labels have different lengths"

    assert X_train.shape[1] == NUM_FEATURES, "Training data must have 64 features"
    assert X_val.shape[1] == NUM_FEATURES, "Validation data must have 64 features"

    for X_part in [X_train, X_val]:
        assert X_part.min() >= 0.0, "Inputs must be at least 0 after normalization"
        assert X_part.max() <= 1.0, "Inputs must be at most 1 after normalization"

    for y_part in [y_train, y_val]:
        assert y_part.min() >= 0, "Labels must be at least 0"
        assert y_part.max() <= NUM_CLASSES - 1, "Labels must be at most 9"


def prepare_data(verbose=True):
    """Run the full data pipeline and return train/validation tensors."""
    X, y, images = load_raw_data()

    if verbose:
        inspect_data(X, y)

    X = normalize_features(X)
    X_train, X_val, y_train, y_val = split_data(X, y)

    X_train, y_train = convert_to_tensors(X_train, y_train)
    X_val, y_val = convert_to_tensors(X_val, y_val)

    validate_data(X_train, X_val, y_train, y_val)

    if verbose:
        print(f"Training samples: {len(X_train)}")
        print(f"Validation samples: {len(X_val)}")
        print()

    return X_train, X_val, y_train, y_val
