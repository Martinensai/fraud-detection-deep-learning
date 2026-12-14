"""Supervised PyTorch Residual Tabular MLP with Focal Loss for extreme class imbalance."""

import copy
import numpy as np
from sklearn.metrics import average_precision_score
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


class ResidualBlock(nn.Module):
    """Tabular residual block with BatchNorm, SiLU, Dropout, and skip connection."""

    def __init__(self, dim: int, dropout: float = 0.2):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
        )
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.block(x))


class FraudResNetMLP(nn.Module):
    """Deep Residual Tabular Neural Network for binary fraud classification."""

    def __init__(self, input_dim: int, hidden_dim: int = 128, dropout: float = 0.2):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.SiLU(),
        )
        self.res1 = ResidualBlock(hidden_dim, dropout=dropout)
        self.res2 = ResidualBlock(hidden_dim, dropout=dropout)
        self.head = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(x)
        h = self.res1(h)
        h = self.res2(h)
        return self.head(h).squeeze(-1)


class FocalLoss(nn.Module):
    """Binary Focal Loss to handle severe fraud class imbalance (e.g. 0.17% positives)."""

    def __init__(self, alpha: float = 0.75, gamma: float = 2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        probs = torch.sigmoid(logits)
        pt = targets * probs + (1.0 - targets) * (1.0 - probs)
        alpha_t = targets * self.alpha + (1.0 - targets) * (1.0 - self.alpha)
        focal_weight = alpha_t * ((1.0 - pt) ** self.gamma)
        return (focal_weight * bce).mean()


@torch.no_grad()
def predict_proba_mlp(model: FraudResNetMLP, X: np.ndarray, batch_size: int = 4096) -> np.ndarray:
    """Return predicted fraud probabilities in [0, 1]."""
    device = next(model.parameters()).device
    model.eval()
    probs = []
    for i in range(0, len(X), batch_size):
        xb = torch.from_numpy(X[i : i + batch_size].astype(np.float32)).to(device)
        logits = model(xb)
        probs.append(torch.sigmoid(logits).cpu().numpy())
    return np.concatenate(probs)


def train_resnet_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    hidden_dim: int = 128,
    epochs: int = 12,
    batch_size: int = 1024,
    lr: float = 1e-3,
    alpha: float = 0.75,
    gamma: float = 2.0,
    seed: int = 42,
) -> tuple[FraudResNetMLP, dict]:
    """Train FraudResNetMLP with Focal Loss and select checkpoint with highest validation PR-AUC."""
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FraudResNetMLP(input_dim=X_train.shape[1], hidden_dim=hidden_dim).to(device)

    dataset = TensorDataset(
        torch.from_numpy(X_train.astype(np.float32)),
        torch.from_numpy(y_train.astype(np.float32)),
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=len(dataset) > batch_size)

    criterion = FocalLoss(alpha=alpha, gamma=gamma)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    best_pr_auc = -1.0
    best_state = copy.deepcopy(model.state_dict())
    history = {"train_loss": [], "val_pr_auc": []}

    for _ in range(epochs):
        model.train()
        total_loss = 0.0
        n_batches = 0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())
            n_batches += 1
        scheduler.step()

        val_probs = predict_proba_mlp(model, X_val)
        val_pr = float(average_precision_score(y_val, val_probs))
        history["train_loss"].append(total_loss / max(n_batches, 1))
        history["val_pr_auc"].append(val_pr)

        if val_pr > best_pr_auc:
            best_pr_auc = val_pr
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    return model, history
