"""Unsupervised PyTorch Deep Autoencoder for anomaly-based fraud detection."""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


class FraudAutoencoder(nn.Module):
    """Symmetric Deep Autoencoder trained exclusively on legitimate transactions."""

    def __init__(self, input_dim: int, latent_dim: int = 8):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(0.1),
            nn.Dropout(0.1),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.LeakyReLU(0.1),
            nn.Linear(32, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 32),
            nn.BatchNorm1d(32),
            nn.LeakyReLU(0.1),
            nn.Linear(32, 64),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(0.1),
            nn.Linear(64, input_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x)
        return self.decoder(z)


def train_autoencoder(
    X_train_normal: np.ndarray,
    input_dim: int,
    latent_dim: int = 8,
    epochs: int = 12,
    batch_size: int = 1024,
    lr: float = 1e-3,
    seed: int = 42,
) -> tuple[FraudAutoencoder, list[float]]:
    """Train FraudAutoencoder on legitimate (y=0) transactions using MSE loss."""
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FraudAutoencoder(input_dim=input_dim, latent_dim=latent_dim).to(device)

    dataset = TensorDataset(torch.from_numpy(X_train_normal.astype(np.float32)))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=len(dataset) > batch_size)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.MSELoss()
    losses: list[float] = []

    model.train()
    for _ in range(epochs):
        epoch_loss = 0.0
        n_batches = 0
        for (batch_x,) in loader:
            batch_x = batch_x.to(device)
            optimizer.zero_grad()
            recon = model(batch_x)
            loss = criterion(recon, batch_x)
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item())
            n_batches += 1
        losses.append(epoch_loss / max(n_batches, 1))

    return model, losses


@torch.no_grad()
def compute_reconstruction_errors(model: FraudAutoencoder, X: np.ndarray, batch_size: int = 4096) -> np.ndarray:
    """Compute per-transaction MSE reconstruction error as anomaly score."""
    device = next(model.parameters()).device
    model.eval()
    errors = []
    for i in range(0, len(X), batch_size):
        xb = torch.from_numpy(X[i : i + batch_size].astype(np.float32)).to(device)
        recon = model(xb)
        mse = torch.mean((recon - xb) ** 2, dim=1)
        errors.append(mse.cpu().numpy())
    return np.concatenate(errors)
