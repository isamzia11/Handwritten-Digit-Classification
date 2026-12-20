#Name : Isam Zia
#Roll no : TRN-2026-000346
"""Tests for the training loop in src/train.py.

These use a small slice of data and 1-2 epochs so they finish in seconds.
"""

import math

import torch
from torch import nn

from src.data_loader import prepare_data
from src.evaluate import compute_baseline_accuracy
from src.model import DigitClassifier
from src.train import set_seed, train_model


def get_small_data():
    X_train, X_val, y_train, y_val = prepare_data(verbose=False)
    return X_train[:200], X_val[:50], y_train[:200], y_val[:50]


def test_small_training_run_completes():
    X_train, X_val, y_train, y_val = get_small_data()
    set_seed()
    model = DigitClassifier()
    history = train_model(model, X_train, y_train, X_val, y_val, epochs=2, verbose=False)

    assert len(history["train_loss"]) == 2
    assert len(history["val_loss"]) == 2
    assert len(history["val_accuracy"]) == 2


def test_loss_is_finite():
    X_train, X_val, y_train, y_val = get_small_data()
    set_seed()
    model = DigitClassifier()
    history = train_model(model, X_train, y_train, X_val, y_val, epochs=1, verbose=False)

    assert math.isfinite(history["train_loss"][0])
    assert math.isfinite(history["val_loss"][0])
    assert 0.0 <= history["val_accuracy"][0] <= 1.0


def test_parameters_change_after_update():
    X_train, X_val, y_train, y_val = get_small_data()
    set_seed()
    model = DigitClassifier()
    weights_before = model.network[0].weight.clone()

    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    loss = loss_fn(model(X_train[:32]), y_train[:32])
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    assert not torch.equal(weights_before, model.network[0].weight)


def test_same_seed_gives_same_initial_weights():
    set_seed()
    first = DigitClassifier()
    set_seed()
    second = DigitClassifier()
    assert torch.equal(first.network[0].weight, second.network[0].weight)


def test_baseline_accuracy_is_low():
    X_train, X_val, y_train, y_val = prepare_data(verbose=False)
    baseline = compute_baseline_accuracy(y_train, y_val)
    # With 10 roughly balanced classes, always guessing one digit gives ~10%
    assert 0.05 < baseline < 0.15
