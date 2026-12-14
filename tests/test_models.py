"""Unit tests for PyTorch Autoencoder, Focal-Loss ResNet MLP, and evaluation metrics."""

import numpy as np
import torch

from src.models.autoencoder import FraudAutoencoder, compute_reconstruction_errors, train_autoencoder
from src.models.metrics import evaluate_fraud_predictions
from src.models.resnet_mlp import FocalLoss, FraudResNetMLP, predict_proba_mlp, train_resnet_mlp


def test_autoencoder_learns_normal_manifold():
    rng = np.random.default_rng(42)
    X_normal = rng.normal(0.0, 0.5, size=(300, 12)).astype(np.float32)
    X_anomaly = rng.normal(4.0, 0.5, size=(20, 12)).astype(np.float32)

    model, losses = train_autoencoder(X_normal, input_dim=12, latent_dim=4, epochs=5, batch_size=64)
    assert isinstance(model, FraudAutoencoder)
    assert losses[-1] <= losses[0]

    err_norm = compute_reconstruction_errors(model, X_normal)
    err_anom = compute_reconstruction_errors(model, X_anomaly)
    assert float(err_anom.mean()) > float(err_norm.mean())


def test_focal_loss_and_resnet_mlp():
    logits = torch.tensor([2.0, -2.0, 0.0], requires_grad=True)
    targets = torch.tensor([1.0, 0.0, 1.0])
    loss = FocalLoss(alpha=0.75, gamma=2.0)(logits, targets)
    loss.backward()
    assert logits.grad is not None

    rng = np.random.default_rng(7)
    X = rng.normal(0, 1, size=(240, 10)).astype(np.float32)
    y = (X[:, 0] + X[:, 1] > 1.2).astype(int)
    model, hist = train_resnet_mlp(X[:180], y[:180], X[180:], y[180:], hidden_dim=32, epochs=15, batch_size=32, lr=5e-3)
    assert isinstance(model, FraudResNetMLP)
    assert len(hist["val_pr_auc"]) == 15

    probs = predict_proba_mlp(model, X[180:])
    metrics = evaluate_fraud_predictions(y[180:], probs, amounts=np.full(60, 100.0))
    assert metrics["roc_auc"] > 0.65
    assert 0.0 <= metrics["pr_auc"] <= 1.0
