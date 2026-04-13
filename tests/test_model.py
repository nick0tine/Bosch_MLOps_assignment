"""Unit tests for BiometricFusionModel architecture and shape contracts."""

import pytest
import torch
from src.models.biometric_model import (BiometricFusionModel, FingerprintNet,
                                        IrisNet, build_model)

BATCH = 2
IMG_SIZE = 224


@pytest.fixture()
def dummy_inputs():
    iris = torch.randn(BATCH, 3, IMG_SIZE, IMG_SIZE)
    fp = torch.randn(BATCH, 3, IMG_SIZE, IMG_SIZE)
    return iris, fp


def test_iris_net_output_shape(dummy_inputs):
    iris, _ = dummy_inputs
    model = IrisNet()
    model.eval()
    with torch.no_grad():
        out = model(iris)
    assert out.shape == (BATCH, 256), f"IrisNet output shape mismatch: {out.shape}"


def test_fingerprint_net_output_shape(dummy_inputs):
    _, fp = dummy_inputs
    model = FingerprintNet()
    model.eval()
    with torch.no_grad():
        out = model(fp)
    assert out.shape == (BATCH, 256), f"FingerprintNet output shape mismatch: {out.shape}"


def test_fusion_model_logits_shape(dummy_inputs):
    iris, fp = dummy_inputs
    model = BiometricFusionModel(num_classes=2)
    model.eval()
    with torch.no_grad():
        logits = model(iris, fp)
    assert logits.shape == (BATCH, 2), f"Logits shape mismatch: {logits.shape}"


def test_fusion_model_num_classes(dummy_inputs):
    iris, fp = dummy_inputs
    for num_classes in [2, 5, 100]:
        model = BiometricFusionModel(num_classes=num_classes)
        model.eval()
        with torch.no_grad():
            logits = model(iris, fp)
        assert logits.shape == (BATCH, num_classes)


def test_return_embeddings(dummy_inputs):
    iris, fp = dummy_inputs
    model = BiometricFusionModel(num_classes=2)
    model.eval()
    with torch.no_grad():
        logits, embeddings = model(iris, fp, return_embeddings=True)
    assert logits.shape == (BATCH, 2)
    assert embeddings.shape == (BATCH, 512), f"Embedding shape mismatch: {embeddings.shape}"


def test_build_model_factory():
    model = build_model(num_classes=4)
    assert isinstance(model, BiometricFusionModel)
    param_count = sum(p.numel() for p in model.parameters())
    assert param_count > 0, "Model has no parameters"


def test_build_model_checkpoint_not_found(tmp_path):
    """build_model should raise on a missing checkpoint path."""
    with pytest.raises(Exception):
        build_model(checkpoint_path=str(tmp_path / "nonexistent.pth"))
