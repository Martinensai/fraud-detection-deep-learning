# 🛡️ Détection de Fraude Bancaire par Deep Learning (PyTorch)

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **Système hybride de détection de fraude par carte bancaire en Deep Learning (PyTorch)** entraîné sur **284 807 transactions réelles** (*ULB Credit Card Fraud Detection*), combinant un **Autoencoder non supervisé** et un **Residual Tabular MLP avec Focal Loss** pour gérer le déséquilibre extrême de classe (**0.172 % de fraude**).

---

## 🎯 Contexte, Périmètre & Données

### 1. Contexte Métier
Dans les systèmes de paiement bancaires, la détection de fraude fait face à deux défis majeurs :
- Un **déséquilibre extrême** (moins de 0.2 % de transactions frauduleuses), rendant l'accuracy inutile et la *Binary Cross-Entropy* standard peu sensible aux cas rares.
- L'apparition de **nouveaux schémas de fraude** (*zero-day fraud*), difficiles à capter uniquement par des règles ou des modèles supervisés figés.

### 2. Jeu de Données & Périmètre
- **Source** : **ULB Credit Card Fraud Detection** (`OpenML id=1597`) — **284 807 transactions réelles** de titulaires européens (`train = 193 668`, `val = 34 177`, `test = 56 962` dont `98` fraudes, soit **0.172 %**).
- **Prétraitement** : encodage cyclique de l'heure (`hour_sin`, `hour_cos`), transformation logarithmique du montant (`log_amount`), et normalisation robuste aux valeurs extrêmes via `RobustScaler` (ajusté uniquement sur le train).

### 3. Architectures Deep Learning (PyTorch)
1. **Autoencoder Profond Non Supervisé (`FraudAutoencoder`)** :
   - Entraîné **exclusivement sur les transactions légitimes** (`y = 0`) pour apprendre la variété latente normale (`input_dim -> 64 -> 32 -> 8 -> 32 -> 64 -> input_dim`, `BatchNorm1d`, `LeakyReLU`).
   - En production, l'erreur de reconstruction MSE sert de score d'anomalie capable de repérer des fraudes inédites.
2. **Residual Tabular MLP avec Focal Loss (`FraudResNetMLP`)** :
   - Réseau profond à connexions résiduelles (`ResidualBlock` avec `BatchNorm1d`, `SiLU`, `Dropout`) et scheduler `CosineAnnealingLR`.
   - Optimisé avec la **Focal Loss** ($\alpha = 0.75, \gamma = 2.0$) pour concentrer le gradient sur les fraudes difficiles à classer, avec sélection du meilleur checkpoint sur le **PR-AUC de validation**.
3. **Ensemble Hybride** : combinaison pondérée de la probabilité supervisée (`ResNet MLP`) et du score d'anomalie normalisé (`Autoencoder`).

---

## 📊 Résultats Observés (Test Set — 56 962 transactions, 98 fraudes)

| Modèle PyTorch | PR-AUC | ROC-AUC | F1-Score Max | Recall @ Top 0.5 % Alertes | Économies Nettes (€) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Autoencoder (Non Supervisé)** | 0.4702 | 0.9613 | 0.5758 | 81.63 % | 2 965.11 € |
| **ResNet Tabular MLP (Focal Loss)** | 0.8700 | 0.9735 | **0.8556** | **89.80 %** | **5 658.15 €** |
| **Ensemble Hybride (MLP + AE)** | **0.8702** | **0.9760** | **0.8556** | 88.78 % | **5 658.15 €** |

*(Coût opérationnel d'investigation modélisé à 15 € par alerte déclenchée).*

---

## 📁 Structure du Projet

```text
fraud-detection-deep-learning/
├── src/
│   ├── config.py              # Hyperparamètres PyTorch (Autoencoder, ResNet MLP, Focal Loss)
│   ├── data/loader.py         # Chargement OpenML (284k transactions) + feature engineering + RobustScaler
│   ├── models/
│   │   ├── autoencoder.py     # FraudAutoencoder (non supervisé) + erreur de reconstruction MSE
│   │   ├── resnet_mlp.py      # FraudResNetMLP + FocalLoss + CosineAnnealingLR
│   │   └── metrics.py         # PR-AUC, ROC-AUC, Recall@Top0.5%, Gain Net Métier
│   └── train.py               # Pipeline complet d'entraînement, évaluation et sauvegarde
├── app/
│   └── dashboard.py           # Dashboard Streamlit : distributions MSE/scores & simulateur de seuil
├── tests/
│   └── test_models.py         # Tests unitaires PyTorch (Autoencoder, Focal Loss, ResNet MLP)
├── models/metrics_report.json
└── requirements.txt
```

---

## 🚀 Installation & Utilisation

```bash
# 1. Cloner le dépôt
git clone https://github.com/Martinensai/fraud-detection-deep-learning.git
cd fraud-detection-deep-learning

# 2. Installer les dépendances
pip install -r requirements.txt

# 3. Entraîner les modèles PyTorch sur les 284 807 transactions
python -m src.train

# 4. Lancer les tests unitaires
pytest -v

# 5. Lancer le dashboard interactif Streamlit
streamlit run app/dashboard.py
```

---

## 👨‍💻 Auteur

**Martin AHOUETOGNON** — Ingénieur Data Science & IA (ENSAI)  
GitHub : [Martinensai](https://github.com/Martinensai)
