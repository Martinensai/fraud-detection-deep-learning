"""Evaluation metrics for imbalanced banking fraud detection."""

from typing import Dict

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score


def evaluate_fraud_predictions(
    y_true: np.ndarray,
    y_score: np.ndarray,
    amounts: np.ndarray | None = None,
    investigation_cost: float = 15.0,
    alert_budget_pct: float = 0.005,
) -> Dict[str, float]:
    """Compute PR-AUC, ROC-AUC, best F1, Recall@TopK%, and Net Business Savings."""
    y_t = np.asarray(y_true, dtype=int)
    y_s = np.asarray(y_score, dtype=float)

    pr_auc = float(average_precision_score(y_t, y_s))
    roc_auc = float(roc_auc_score(y_t, y_s))

    precision, recall, thresholds = precision_recall_curve(y_t, y_s)
    f1_scores = (2.0 * precision * recall) / np.maximum(precision + recall, 1e-12)
    best_idx = int(np.argmax(f1_scores))
    best_f1 = float(f1_scores[best_idx])
    best_thr = float(thresholds[min(best_idx, len(thresholds) - 1)]) if len(thresholds) > 0 else 0.5

    # Recall within top K% highest-risk alerts (e.g., 0.5% alert capacity)
    k_count = max(1, int(len(y_t) * alert_budget_pct))
    top_idx = np.argsort(y_s)[::-1][:k_count]
    total_frauds = max(int(y_t.sum()), 1)
    recall_top_k = float(y_t[top_idx].sum() / total_frauds)

    net_savings = 0.0
    if amounts is not None:
        alerts = y_s >= best_thr
        caught_fraud_amt = float(amounts[(alerts) & (y_t == 1)].sum())
        alert_cost = float(alerts.sum()) * investigation_cost
        net_savings = caught_fraud_amt - alert_cost

    return {
        "pr_auc": round(pr_auc, 4),
        "roc_auc": round(roc_auc, 4),
        "best_f1": round(best_f1, 4),
        "best_threshold": round(best_thr, 4),
        "recall_at_top_05pct": round(recall_top_k, 4),
        "net_savings_eur": round(net_savings, 2),
    }
