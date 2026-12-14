"""End-to-end PyTorch Fraud Detection training & evaluation pipeline."""

import json
import logging

import numpy as np
import pandas as pd
import torch

from src.config import (
    AE_BATCH_SIZE,
    AE_EPOCHS,
    AE_LATENT_DIM,
    AE_LR,
    FOCAL_ALPHA,
    FOCAL_GAMMA,
    MLP_BATCH_SIZE,
    MLP_EPOCHS,
    MLP_HIDDEN_DIM,
    MLP_LR,
    MODELS_DIR,
    PROCESSED_DIR,
    RANDOM_STATE,
)
from src.data.loader import load_fraud_data
from src.models.autoencoder import compute_reconstruction_errors, train_autoencoder
from src.models.metrics import evaluate_fraud_predictions
from src.models.resnet_mlp import predict_proba_mlp, train_resnet_mlp

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def run_training() -> dict:
    """Train Unsupervised Autoencoder + Supervised Focal-Loss ResNet MLP and evaluate hybrid ensemble."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    X_train, X_val, X_test, y_train, y_val, y_test, amt_test, feat_names = load_fraud_data()
    input_dim = X_train.shape[1]

    # 1. Unsupervised Deep Autoencoder (trained ONLY on legitimate y=0 transactions)
    X_train_normal = X_train[y_train == 0]
    logger.info("Entraînement Autoencoder PyTorch sur %d transactions légitimes...", len(X_train_normal))
    ae_model, ae_losses = train_autoencoder(
        X_train_normal=X_train_normal,
        input_dim=input_dim,
        latent_dim=AE_LATENT_DIM,
        epochs=AE_EPOCHS,
        batch_size=AE_BATCH_SIZE,
        lr=AE_LR,
        seed=RANDOM_STATE,
    )
    ae_val_err = compute_reconstruction_errors(ae_model, X_val)
    ae_test_err = compute_reconstruction_errors(ae_model, X_test)
    ae_metrics = evaluate_fraud_predictions(y_test, ae_test_err, amounts=amt_test)

    # 2. Supervised Deep Residual MLP with Focal Loss
    logger.info("Entraînement ResNet Tabular MLP (Focal Loss) sur %d transactions...", len(X_train))
    mlp_model, mlp_history = train_resnet_mlp(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        hidden_dim=MLP_HIDDEN_DIM,
        epochs=MLP_EPOCHS,
        batch_size=MLP_BATCH_SIZE,
        lr=MLP_LR,
        alpha=FOCAL_ALPHA,
        gamma=FOCAL_GAMMA,
        seed=RANDOM_STATE,
    )
    mlp_test_probs = predict_proba_mlp(mlp_model, X_test)
    mlp_metrics = evaluate_fraud_predictions(y_test, mlp_test_probs, amounts=amt_test)

    # 3. Hybrid Ensemble (ResNet MLP probability + normalized Autoencoder anomaly score)
    p99 = float(np.percentile(ae_val_err, 99)) or 1.0
    ae_norm_test = np.clip(ae_test_err / p99, 0.0, 1.0)
    hybrid_score = 0.85 * mlp_test_probs + 0.15 * ae_norm_test
    hybrid_metrics = evaluate_fraud_predictions(y_test, hybrid_score, amounts=amt_test)

    # Save lightweight test predictions sample for Streamlit dashboard
    scored_df = pd.DataFrame(
        {
            "y_true": y_test,
            "amount": amt_test,
            "ae_reconstruction_error": np.round(ae_test_err, 6),
            "resnet_mlp_prob": np.round(mlp_test_probs, 6),
            "hybrid_score": np.round(hybrid_score, 6),
        }
    )
    scored_df.to_csv(PROCESSED_DIR / "test_predictions.csv", index=False)

    report = {
        "dataset": {
            "name": "ULB Credit Card Fraud Detection (OpenML 1597)",
            "total_transactions": int(len(X_train) + len(X_val) + len(X_test)),
            "train_rows": int(len(X_train)),
            "val_rows": int(len(X_val)),
            "test_rows": int(len(X_test)),
            "test_fraud_count": int(y_test.sum()),
            "fraud_rate_pct": round(float(y_test.mean() * 100.0), 4),
            "n_features": len(feat_names),
        },
        "autoencoder_unsupervised": ae_metrics,
        "resnet_mlp_focal_loss": mlp_metrics,
        "hybrid_dl_ensemble": hybrid_metrics,
        "training_curves": {
            "ae_final_mse": round(ae_losses[-1], 6),
            "mlp_best_val_pr_auc": round(max(mlp_history["val_pr_auc"]), 4),
        },
    }

    (MODELS_DIR / "metrics_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    torch.save(ae_model.state_dict(), MODELS_DIR / "fraud_autoencoder.pt")
    torch.save(mlp_model.state_dict(), MODELS_DIR / "fraud_resnet_mlp.pt")

    logger.info("Entraînement Deep Learning terminé. Rapport : models/metrics_report.json")
    return report


if __name__ == "__main__":
    out = run_training()
    print(json.dumps(out, indent=2, ensure_ascii=False))
