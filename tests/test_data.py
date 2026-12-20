#Name : Isam Zia
#Roll no : TRN-2026-000346
"""Tests for the data pipeline in src/data_loader.py."""

import torch

from src.data_loader import load_raw_data, normalize_features, prepare_data


def test_dataset_loads():
    X, y, images = load_raw_data()
    assert X.shape == (1797, 64)
    assert y.shape == (1797,)
    assert images.shape == (1797, 8, 8)


def test_input_has_64_features():
    X_train, X_val, y_train, y_val = prepare_data(verbose=False)
    assert X_train.shape[1] == 64
    assert X_val.shape[1] == 64


def test_labels_are_valid():
    X_train, X_val, y_train, y_val = prepare_data(verbose=False)
    all_labels = torch.cat([y_train, y_val])
    assert all_labels.dtype == torch.long
    assert set(all_labels.tolist()) == set(range(10))


def test_normalized_values_between_0_and_1():
    X, y, images = load_raw_data()
    X_normalized = normalize_features(X)
    assert X_normalized.min() >= 0.0
    assert X_normalized.max() <= 1.0


def test_split_sizes():
    X_train, X_val, y_train, y_val = prepare_data(verbose=False)
    # 20% of 1797 rounded up is 360 validation samples
    assert len(X_val) == 360
    assert len(X_train) == 1797 - 360
    assert len(X_train) == len(y_train)
    assert len(X_val) == len(y_val)


def test_split_is_reproducible():
    first = prepare_data(verbose=False)
    second = prepare_data(verbose=False)
    assert torch.equal(first[3], second[3])
