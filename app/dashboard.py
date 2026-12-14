"""Interactive Streamlit Dashboard for PyTorch Deep Learning Fraud Detection."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import MODELS_DIR, PROCESSED_DIR

st.set_page_config(
    page_title="Deep Learning Fraud Detection — PyTorch",
    page_icon="🛡️",
    layout="wide",
)

st.title("🛡️ Détection de Fraude Bancaire par Deep Learning (PyTorch)")
st.caption(
    "284 807 transactions réelles (ULB Credit Card Fraud, 0.172 % de fraude) · "
    "Autoencoder Non Supervisé + Residual MLP (Focal Loss) + Ensemble Hybride."
)

report_path = MODELS_DIR / "metrics_report.json"
preds_path = PROCESSED_DIR / "test_predictions.csv"

if not (report_path.exists() and preds_path.exists()):
    st.warning("Modèles non entraînés. Exécutez `python -m src.train` pour générer les métriques.")
    st.stop()

report = json.loads(report_path.read_text(encoding="utf-8"))
preds = pd.read_csv(preds_path)

c1, c2, c3, c4 = st.columns(4)
c1.metric("PR-AUC (ResNet MLP)", f"{report['resnet_mlp_focal_loss']['pr_auc']:.4f}", f"ROC-AUC {report['resnet_mlp_focal_loss']['roc_auc']:.4f}")
c2.metric("PR-AUC (Autoencoder)", f"{report['autoencoder_unsupervised']['pr_auc']:.4f}", f"ROC-AUC {report['autoencoder_unsupervised']['roc_auc']:.4f}")
c3.metric("Recall @ Top 0.5% Alertes", f"{report['hybrid_dl_ensemble']['recall_at_top_05pct'] * 100:.1f} %")
c4.metric("Économies Nettes (Test Set)", f"{report['hybrid_dl_ensemble']['net_savings_eur']:,.0f} €")

tab1, tab2 = st.tabs(["📊 Distribution des Scores & Anomalies", "💰 Simulateur de Seuil & Coût Métier"])

with tab1:
    col1, col2 = st.columns(2)
    with col1:
        fig_ae = px.histogram(
            preds,
            x="ae_reconstruction_error",
            color="y_true",
            nbins=60,
            log_y=True,
            barmode="overlay",
            title="Erreur de Reconstruction Autoencoder (MSE) : Légitime vs Fraude",
        )
        st.plotly_chart(fig_ae, use_container_width=True)
    with col2:
        fig_mlp = px.histogram(
            preds,
            x="hybrid_score",
            color="y_true",
            nbins=50,
            log_y=True,
            barmode="overlay",
            title="Distribution du Score Hybride (ResNet MLP + Autoencoder)",
        )
        st.plotly_chart(fig_mlp, use_container_width=True)

with tab2:
    thr = st.slider("Seuil de déclenchement d'alerte fraude", 0.05, 0.99, float(report["hybrid_dl_ensemble"]["best_threshold"]), 0.01)
    inv_cost = st.number_input("Coût d'investigation par alerte (€)", min_value=1.0, value=15.0, step=1.0)

    alerts = preds["hybrid_score"] >= thr
    tp = int(((alerts) & (preds["y_true"] == 1)).sum())
    fp = int(((alerts) & (preds["y_true"] == 0)).sum())
    fn = int(((~alerts) & (preds["y_true"] == 1)).sum())
    caught_amt = float(preds.loc[(alerts) & (preds["y_true"] == 1), "amount"].sum())
    missed_amt = float(preds.loc[(~alerts) & (preds["y_true"] == 1), "amount"].sum())
    net = caught_amt - int(alerts.sum()) * inv_cost

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Fraudes Détectées (TP)", f"{tp} / {tp + fn}")
    m2.metric("Faux Positifs (FP)", f"{fp}")
    m3.metric("Montant Fraude Bloqué", f"{caught_amt:,.0f} €")
    m4.metric("Gain Net (Bloqué - Coût Alertes)", f"{net:,.0f} €", f"Manqué: {missed_amt:,.0f} €")
