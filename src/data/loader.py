"""Download and preprocess the ULB Credit Card Fraud Detection dataset (284,807 transactions)."""

import logging
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler

from src.config import OPENML_FRAUD_ID, PROCESSED_DIR, RANDOM_STATE

logger = logging.getLogger(__name__)


def load_fraud_data(
    test_size: float = 0.2,
    val_size: float = 0.15,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list]:
    """Fetch OpenML creditcard dataset (id=1597), engineer cyclic/log features, and scale."""
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    logger.info("Chargement du dataset ULB Credit Card Fraud (OpenML id=%d)...", OPENML_FRAUD_ID)
    ds = fetch_openml(data_id=OPENML_FRAUD_ID, as_frame=True, parser="auto")
    df = ds.frame.copy()

    target_col = "Class" if "Class" in df.columns else df.columns[-1]
    y = pd.to_numeric(df[target_col], errors="coerce").fillna(0).astype(int).values
    X_df = df.drop(columns=[target_col]).copy()
    for col in X_df.columns:
        X_df[col] = pd.to_numeric(X_df[col], errors="coerce").fillna(0.0)

    # Feature engineering on Amount & Time
    if "Amount" in X_df.columns:
        raw_amounts = X_df["Amount"].values.astype(float)
        X_df["log_amount"] = np.log1p(np.maximum(raw_amounts, 0.0))
    else:
        raw_amounts = np.ones(len(X_df), dtype=float)

    if "Time" in X_df.columns:
        hours = (X_df["Time"].values / 3600.0) % 24.0
        X_df["hour_sin"] = np.sin(2.0 * np.pi * hours / 24.0)
        X_df["hour_cos"] = np.cos(2.0 * np.pi * hours / 24.0)
        X_df = X_df.drop(columns=["Time"])

    feature_names = list(X_df.columns)
    X = X_df.values.astype(np.float32)

    X_train_full, X_test, y_train_full, y_test, _, amt_test = train_test_split(
        X, y, raw_amounts, test_size=test_size, stratify=y, random_state=RANDOM_STATE
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full, test_size=val_size, stratify=y_train_full, random_state=RANDOM_STATE
    )

    scaler = RobustScaler()
    X_train = scaler.fit_transform(X_train).astype(np.float32)
    X_val = scaler.transform(X_val).astype(np.float32)
    X_test = scaler.transform(X_test).astype(np.float32)

    return X_train, X_val, X_test, y_train, y_val, y_test, amt_test, feature_names
