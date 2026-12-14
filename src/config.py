"""Central configuration and hyperparameters for PyTorch Fraud Detection."""

from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT_DIR / "models"

OPENML_FRAUD_ID = 1597
RANDOM_STATE = 42

# Autoencoder hyperparameters
AE_LATENT_DIM = 8
AE_EPOCHS = 12
AE_BATCH_SIZE = 1024
AE_LR = 1e-3

# Residual MLP + Focal Loss hyperparameters
MLP_HIDDEN_DIM = 128
MLP_EPOCHS = 12
MLP_BATCH_SIZE = 1024
MLP_LR = 1e-3
FOCAL_ALPHA = 0.75
FOCAL_GAMMA = 2.0
