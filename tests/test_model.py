#Name : Isam Zia
#Roll no : TRN-2026-000346
"""Tests for the network in src/model.py."""

import torch
from torch import nn

from src.model import DigitClassifier, count_parameters, load_model, save_model


def test_model_initializes():
    model = DigitClassifier()
    assert isinstance(model, nn.Module)


def test_output_shape():
    model = DigitClassifier()
    batch = torch.rand(5, 64)
    output = model(batch)
    assert output.shape == (5, 10)


def test_output_is_finite():
    model = DigitClassifier()
    output = model(torch.rand(8, 64))
    assert torch.isfinite(output).all()


def test_layer_dimensions():
    model = DigitClassifier()
    first_layer = model.network[0]
    activation = model.network[1]
    last_layer = model.network[2]

    assert first_layer.in_features == 64
    assert first_layer.out_features == 128
    assert isinstance(activation, nn.ReLU)
    assert last_layer.in_features == 128
    assert last_layer.out_features == 10
    assert len(model.network) == 3


def test_parameter_count():
    # (64 * 128 + 128) + (128 * 10 + 10) = 9610
    assert count_parameters(DigitClassifier()) == 9610
    # (64 * 8 + 8) + (8 * 10 + 10) = 610
    assert count_parameters(DigitClassifier(hidden_size=8)) == 610


def test_save_and_load(tmp_path):
    model = DigitClassifier()
    path = tmp_path / "model.pth"
    save_model(model, path)
    loaded = load_model(path)

    x = torch.rand(3, 64)
    with torch.no_grad():
        assert torch.allclose(model(x), loaded(x))
