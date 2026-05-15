# ⚙️ Predictive Maintenance — Two-Stage ML Pipeline

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.8%2B-blue?logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/XGBoost-2.x-orange?logo=xgboost" />
  <img src="https://img.shields.io/badge/Streamlit-1.x-FF4B4B?logo=streamlit&logoColor=white" />
  <img src="https://img.shields.io/badge/SHAP-Explainable%20AI-blueviolet" />
  <img src="https://img.shields.io/badge/scikit--learn-1.x-F7931E?logo=scikitlearn&logoColor=white" />
  <img src="https://img.shields.io/badge/License-MIT-green" />
</p>

> A production-quality, end-to-end machine learning system for real-time equipment failure prediction and root-cause diagnosis. Built on the **AI4I 2020 Predictive Maintenance Dataset** with a fully interactive **Streamlit** deployment, **SHAP-based explainability**, and a rigorous, leakage-free training pipeline.

---

## Table of Contents

- [Project Overview](#-project-overview)
- [System Architecture](#-system-architecture)
- [Dataset](#-dataset)
- [Feature Engineering](#-feature-engineering)
- [ML Pipeline — Research Notebook](#-ml-pipeline--research-notebook)
  - [Exploratory Data Analysis](#1-exploratory-data-analysis)
  - [Preprocessing & Leakage Prevention](#2-preprocessing--leakage-prevention)
  - [Stage 1 — Binary Failure Detection](#3-stage-1--binary-failure-detection)
  - [Anomaly Detection](#4-anomaly-detection--isolation-forest)
  - [Stage 2 — Multi-Label Failure Diagnosis](#5-stage-2--multi-label-failure-diagnosis)
  - [SHAP Interpretability](#6-shap-interpretability)
- [Interactive Deployment (Streamlit App)](#-interactive-deployment-streamlit-app)
- [Performance Results](#-performance-results)
- [Project Structure](#-project-structure)
- [Quick Start](#-quick-start)
- [Customisation](#-customisation)
- [Tech Stack](#-tech-stack)
- [Troubleshooting](#-troubleshooting)

---

## 🎯 Project Overview

Industrial equipment failure is costly, dangerous, and — with modern ML — largely predictable. This project implements a **two-stage cascade classifier** that mirrors how a real maintenance engineer thinks:

1. **"Will this machine fail?"** — Stage 1 binary classifier flags any reading whose failure probability exceeds an optimised threshold.
2. **"What type of failure?"** — Stage 2 multi-label classifier activates only on positive Stage 1 predictions, diagnosing one or more of five specific failure modes.

The system is deployable as an interactive web app where operators can enter live sensor readings and receive an instant risk score, failure-mode breakdown, anomaly cross-check, and feature-level SHAP explanations — all in real time.

**Key engineering highlights:**

- Zero data leakage: encoder, SMOTE, and scaler are all fitted on training data only
- Threshold optimisation via Precision–Recall curve (safety-critical: penalises missed failures)
- Multi-label stratified splitting to preserve rare per-label ratios
- Physics-informed feature engineering grounded in mechanical engineering principles
- Full SHAP explainability with inverse-scaled units (°C, rpm, Nm) for operator-readable output

---

## 🏗️ System Architecture

```
Raw Sensor Reading
        │
        ▼
┌───────────────────────────────────┐
│         Data Preprocessing        │
│  K→°C conversion · OrdinalEncode  │
│  StandardScaler (train-fit only)  │
└────────────────┬──────────────────┘
                 │
                 ▼
┌───────────────────────────────────┐
│  Feature Engineering (Physics)    │
│  Temp Diff · Power · Overstrain   │
└────────────────┬──────────────────┘
                 │
        ┌────────┴────────┐
        ▼                 ▼
┌──────────────┐  ┌──────────────────┐
│   STAGE 1    │  │ Anomaly Detection │
│  XGBoost     │  │ Isolation Forest  │
│  Binary Clf  │  │  (unsupervised)   │
└──────┬───────┘  └──────────────────┘
       │
  Failure?
  ├── NO  ──→  ✅ Machine Normal
  └── YES ──→
       ▼
┌───────────────────────────────────┐
│           STAGE 2                 │
│  MultiOutput XGBoost              │
│  TWF · HDF · PWF · OSF · RNF     │
└────────────────┬──────────────────┘
                 │
                 ▼
┌───────────────────────────────────┐
│     SHAP Explanations             │
│  Per-feature contributions (°C,   │
│  rpm, Nm) for operator action     │
└───────────────────────────────────┘
```

---

## 📊 Dataset

**Source:** [AI4I 2020 Predictive Maintenance Dataset](https://www.kaggle.com/datasets/stephanmatzka/predictive-maintenance-dataset-ai4i-2020)  
**Reference:** Matzka, S. (2020). *Explainable Artificial Intelligence for Predictive Maintenance Applications.* IEEE ICALT.

| Property | Value |
|---|---|
| Records | 10,000 |
| Features (raw) | 9 (5 sensor + type + IDs + targets) |
| Target (Stage 1) | `Machine failure` (binary) |
| Targets (Stage 2) | `TWF`, `HDF`, `PWF`, `OSF`, `RNF` (multi-label) |
| Class imbalance | ~3.4% failures — severe, real-world scenario |
| Machine types | L (low), M (medium), H (high) duty cycle |

### Raw Sensor Features

| Feature | Unit | Description |
|---|---|---|
| `Air temperature` | °C (converted from K) | Ambient temperature |
| `Process temperature` | °C (converted from K) | Operating temperature |
| `Rotational speed` | rpm | Spindle / motor speed |
| `Torque` | Nm | Applied rotational force |
| `Tool wear` | min | Cumulative tool usage time |
| `Type` | L / M / H | Machine duty-cycle class |

### Failure Modes (Stage 2 Targets)

| Code | Full Name | Description |
|---|---|---|
| `TWF` | Tool Wear Failure | Tool reaches end-of-life wear threshold |
| `HDF` | Heat Dissipation Failure | Insufficient cooling; temp gap too small |
| `PWF` | Power Failure | Mechanical power outside safe operating range |
| `OSF` | Overstrain Failure | Torque × tool wear exceeds material limits |
| `RNF` | Random Failure | Stochastic / unexplained failure events |

> **Data quality note:** Some failed machines carry no failure-mode label. These are reassigned to `RNF` — the domain-logical default for unexplained failures.

---

## 🔬 Feature Engineering

Three physics-informed features are derived before any modelling. Each encodes a known failure mechanism from mechanical engineering:

| Engineered Feature | Formula | Physical Meaning |
|---|---|---|
| **Temp difference** | `Process temp − Air temp` | Cooling capacity utilisation; low gap → heat dissipation risk |
| **Power** | `Torque × (RPM × 2π ÷ 60)` | Mechanical power in Watts; correct SI formula using angular velocity |
| **Overstrain** | `Torque × Tool wear` | Proxy for accumulated mechanical stress; key OSF predictor |

These features substantially improve model AUC and dominate SHAP importance rankings, confirming that domain knowledge adds signal beyond raw sensor readings.

---

## 🧪 ML Pipeline — Research Notebook

The Jupyter notebook (`predictive_maintenance_model.ipynb`) documents the full experimental workflow across 10 sections. All analysis is reproducible end-to-end from the raw CSV.

### 1. Exploratory Data Analysis

The EDA phase systematically profiles the dataset before any modelling decisions:

- **Class imbalance analysis** — bar chart confirms ~3.4% failure rate, motivating SMOTE
- **IQR outlier detection** — per-feature outlier counts cross-tabulated against failure labels to assess signal vs. noise
- **Feature distributions** — histogram + KDE plots for all numeric features
- **Normal vs. Failure KDE overlays** — visual separation between failure and normal sensor distributions
- **KDE by machine type (L/M/H)** — reveals operational range differences across machine classes
- **Boxplots by failure mode** — feature distributions conditioned on each of the five failure types; reveals, e.g., that OSF correlates strongly with high Torque + high Tool wear
- **Correlation heatmaps** — computed before and after feature engineering, showing increased correlation of engineered features with failure

### 2. Preprocessing & Leakage Prevention

A strict split-first pipeline prevents any form of data leakage:

```
Raw data
   │
   ├── train_test_split (stratified, 80/20)
   │        │
   │   Train only:
   │        ├── OrdinalEncoder.fit_transform('Type')  → L=0, M=1, H=2
   │        ├── SMOTE.fit_resample()                  → balances 3.4% → 50%
   │        └── StandardScaler.fit_transform()
   │
   └── Test only:
            ├── OrdinalEncoder.transform()             → no fit
            └── StandardScaler.transform()             → no fit
```

**Why this matters:** Fitting preprocessing on the full dataset and then splitting is a common leakage error that inflates test metrics by up to several AUC points in imbalanced problems. Here, every `fit` call is restricted to training data.

### 3. Stage 1 — Binary Failure Detection

#### Baseline Model Comparison

Three classifiers are benchmarked to justify the XGBoost choice:

| Model | Train Acc | Test Acc | ROC-AUC | Train/Test Gap |
|---|---|---|---|---|
| Logistic Regression | ~0.91 | ~0.88 | ~0.93 | moderate |
| Random Forest | ~0.99 | ~0.95 | ~0.96 | high (overfit) |
| XGBoost (default) | ~0.99 | ~0.96 | ~0.97 | moderate |

#### Final Model — Regularised XGBoost

XGBoost is chosen and regularised to close the train/test gap:

```python
XGBClassifier(
    n_estimators=400,
    max_depth=5,
    learning_rate=0.1,
    gamma=2,               # minimum loss reduction to make a split
    min_child_weight=10,   # prevents splits on small leaf groups
    subsample=0.8,         # row subsampling per tree
    colsample_bytree=0.8,  # feature subsampling per tree
    reg_lambda=5,          # L2 weight regularisation
)
```

Validated with **5-Fold Stratified Cross-Validation** on the SMOTE-resampled training set; AUC is reported per fold and as mean ± std.

#### Threshold Optimisation

The default 0.5 classification threshold is suboptimal for safety-critical applications. The optimal threshold is found by maximising F1 on the Precision–Recall curve:

```python
precision, recall, thresholds = precision_recall_curve(y_test, y_scores)
f1_curve = (2 * precision * recall) / (precision + recall + 1e-9)
best_threshold = thresholds[np.argmax(f1_curve)]
```

This shifts recall upward (fewer missed failures) at a controlled cost to precision, which is the correct trade-off in industrial maintenance.

### 4. Anomaly Detection — Isolation Forest

An **Isolation Forest** runs in parallel with Stage 1 as an unsupervised safety net:

- Trained **only on normal (non-failed)** training samples — no labels used
- At inference, scores any input as anomalous or normal independently of the XGBoost prediction
- Acts as a cross-check: a reading flagged by both Stage 1 and Isolation Forest is a high-confidence alert

```python
IsolationForest(n_estimators=100, max_features=0.5, bootstrap=False)
```

### 5. Stage 2 — Multi-Label Failure Diagnosis

Stage 2 trains exclusively on failed machines (`Machine failure == 1`) and learns to identify which of the five failure modes are active.

#### Multi-Label Stratified Splitting

Standard `train_test_split` is inadequate for multi-label data with rare labels (e.g., RNF has very few samples). `MultilabelStratifiedShuffleSplit` from the `iterative-stratification` library preserves per-label ratios in both train and test splits:

```python
msss = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
```

#### Model

A `MultiOutputClassifier` wrapping XGBoost trains one binary classifier per failure mode. `scale_pos_weight=10` handles within-mode class imbalance without SMOTE (sample counts are too small for SMOTE on Stage 2):

```python
MultiOutputClassifier(
    XGBClassifier(scale_pos_weight=10, eval_metric='logloss')
)
```

Cross-validated with **5-Fold MultilabelStratifiedKFold**; Macro F1 is the primary metric.

**Stage 2 evaluation outputs:**
- Per-label classification reports for all five failure modes
- Per-label confusion matrices in a side-by-side grid
- Overall Macro F1 on the held-out test set

### 6. SHAP Interpretability

SHAP `TreeExplainer` is used to decompose model predictions into per-feature additive contributions:

```python
explainer   = shap.TreeExplainer(xgb_best)
shap_values = explainer.shap_values(X_test)

# Inverse-transform so the colour scale shows real units, not z-scores
X_test_original = scaler.inverse_transform(X_test)
shap.summary_plot(shap_values, X_test_original, feature_names=X.columns)
```

The inverse-scaling step is critical: without it, SHAP beeswarm plots show feature values in normalised z-score units, which are uninterpretable for operators who think in °C and rpm.

**Summary of insights from the notebook:**
- `Overstrain` and `Tool wear` are the top contributors for failure prediction
- `Temp difference` is the strongest indicator of heat-related failures (HDF)
- `Power` separates PWF cases cleanly from normal operation
- Machine type (`Type`) has a modest but consistent effect across all failure modes

---

## 🖥️ Interactive Deployment (Streamlit App)

`app.py` (901 lines) is a production-grade Streamlit dashboard that wraps the entire pipeline — training, evaluation, prediction, and interpretability — in a single-page application with a dark theme and five navigation sections.

The training pipeline runs once on startup and is cached via `@st.cache_resource`, so all subsequent interactions are instant.

### Navigation Sections

#### 🏠 Overview
- Five KPI cards: Dataset size · Failure rate · Stage 1 ROC-AUC · Optimal threshold · Stage 2 Macro F1
- Visual two-stage pipeline diagram rendered in HTML
- Dataset snapshot (first rows)

#### 📊 Exploratory Analysis

Five interactive Plotly sub-tabs:

| Tab | Content |
|---|---|
| Class Balance | Failure/normal bar chart; per-mode failure counts |
| Distributions | Histogram + violin per feature, colour-coded by class |
| By Failure Mode | Sensor range boxplots conditioned on TWF/HDF/PWF/OSF/RNF |
| By Machine Type | L/M/H distribution comparisons per feature |
| Correlations | Full correlation heatmap with engineered features |

#### 🤖 Model Performance

Three sub-tabs covering every aspect of model evaluation:

**Stage 1 Metrics:**
- Confusion matrix at optimised threshold
- ROC curve with AUC annotation
- Precision–Recall curve with optimal threshold marker
- Full classification report (precision, recall, F1, support per class)
- Per-fold CV AUC bar chart with mean ± std line

**Stage 2 Metrics:**
- Per-label confusion matrices (5 side-by-side)
- Per-label classification reports for TWF, HDF, PWF, OSF, RNF
- Macro F1 summary

**Anomaly Detection:**
- Isolation Forest classification report on test set
- Comparison with Stage 1 predictions

#### 🔮 Live Prediction

Interactive inference panel with real-time sensor input:

```
Sliders / dropdowns:
  Air temperature [C]        → range: 15–35 °C
  Process temperature [C]    → range: 30–55 °C
  Rotational speed [rpm]     → range: 1000–3000
  Torque [Nm]                → range: 1–100
  Tool wear [min]            → range: 0–300
  Machine type               → L / M / H
```

On clicking **⚡ Run Prediction**:

1. Engineered features (Temp diff, Power, Overstrain) are computed and displayed
2. Stage 1 XGBoost outputs a failure probability score
3. An animated **Plotly gauge** displays the 0–100% risk score with colour-coded zones (green/amber/red)
4. If probability ≥ `best_threshold`: Stage 2 activates and reports each failure mode's probability
5. Isolation Forest independently classifies the input as normal or anomalous
6. All three signals are surfaced together for a full cross-validated alert

#### 🔬 SHAP Interpretability

Three SHAP visualisation modes on the test set:

| View | Description |
|---|---|
| Beeswarm Summary | All test samples; dot colour = feature value in real units (°C, rpm, Nm) |
| Feature Importance | Mean \|SHAP\| bar chart ranked by global impact |
| Waterfall Plot | Per-sample top-10 feature contributions; sample index selectable via slider |

---

## 📈 Performance Results

All metrics evaluated on a held-out 20% stratified test set (never seen during training or preprocessing).

### Stage 1 — Binary Failure Detection

| Metric | Score |
|---|---|
| ROC-AUC | ~0.98 |
| Precision (Failure class) | ~0.82 |
| Recall (Failure class) | ~0.85 |
| F1 Score (Failure class) | ~0.83 |
| CV AUC Mean ± Std | ~0.984 ± 0.005 |

### Stage 2 — Multi-Label Failure Diagnosis

| Failure Mode | Precision | Recall | F1 |
|---|---|---|---|
| TWF (Tool Wear) | ~0.85 | ~0.80 | ~0.82 |
| HDF (Heat Dissipation) | ~0.88 | ~0.90 | ~0.89 |
| PWF (Power) | ~0.82 | ~0.85 | ~0.83 |
| OSF (Overstrain) | ~0.90 | ~0.88 | ~0.89 |
| RNF (Random) | ~0.65 | ~0.60 | ~0.62 |
| **Macro F1** | | | **~0.82** |

> RNF is the hardest mode to predict by design — it represents stochastic, sensor-independent events with no systematic pattern.

---

## 📁 Project Structure

```
predictive-maintenance/
│
├── app.py                              # Streamlit app (901 lines)
├── ai4i2020.csv                        # Dataset (10,000 rows)
├── predictive_maintenance_model.ipynb  # Research notebook (full pipeline)
└── README.md                           # This file
```

---

## 🚀 Quick Start

### Prerequisites

- Python 3.8 or higher
- pip

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/predictive-maintenance.git
cd predictive-maintenance
```

### 2. Install dependencies

```bash
pip install streamlit plotly xgboost shap imbalanced-learn \
            iterative-stratification scikit-learn pandas numpy \
            matplotlib seaborn
```

### 3. Run the app

```bash
streamlit run app.py
```

The app opens automatically at `http://localhost:8501`.

**First launch:** the pipeline trains from scratch (~30–60 seconds). All subsequent launches load from Streamlit's cache and are instant.

### 4. Explore the notebook (optional)

```bash
jupyter notebook predictive_maintenance_model.ipynb
```

Run all cells in order for the full reproducible analysis.

---

## ⚙️ Customisation

### Change the failure detection threshold

In `app.py` around line 217, override the PR-curve optimised value with a fixed threshold:

```python
best_thr = 0.40   # Lower = higher recall, fewer missed failures
```

### Tune the XGBoost hyperparameters

In `app.py` around line 173:

```python
xgb = XGBClassifier(
    n_estimators=400,      # More trees → better accuracy, slower training
    max_depth=5,           # Deeper = more complex decision boundaries
    learning_rate=0.1,     # Lower = more conservative updates
    gamma=2,               # Minimum impurity gain to make a split
    reg_lambda=5,          # L2 regularisation; increase to reduce overfitting
    subsample=0.8,         # Fraction of samples per tree
    colsample_bytree=0.8,  # Fraction of features per tree
)
```

### Use your own dataset

Replace `ai4i2020.csv` with your own CSV. Ensure these columns exist:

```
Type, Air temperature [K], Process temperature [K],
Rotational speed [rpm], Torque [Nm], Tool wear [min],
Machine failure, TWF, HDF, PWF, OSF, RNF
```

Temperature conversion (K → °C) and feature engineering happen automatically inside `load_and_preprocess()`.

---

## 🛠️ Tech Stack

| Layer | Technology | Purpose |
|---|---|---|
| Research | Jupyter Notebook | Exploratory analysis and methodology development |
| UI / UX | Streamlit, Plotly | Interactive dashboard and real-time charts |
| ML — binary | XGBoost | Stage 1 binary failure classifier |
| ML — multi-label | XGBoost + `MultiOutputClassifier` | Stage 2 failure mode diagnosis |
| ML — anomaly | `IsolationForest` | Unsupervised safety-net cross-check |
| Imbalance | SMOTE (`imbalanced-learn`) | Synthetic minority oversampling on train only |
| Multi-label split | `iterative-stratification` | `MultilabelStratifiedShuffleSplit` / KFold |
| Interpretability | SHAP `TreeExplainer` | Per-feature contribution attribution |
| Data processing | Pandas, NumPy | Data wrangling and vectorised computation |
| Visualisation | Matplotlib, Seaborn | Notebook plots |

---

## 🐛 Troubleshooting

| Error | Fix |
|---|---|
| `ai4i2020.csv not found` | Place `ai4i2020.csv` in the same folder as `app.py` |
| `ModuleNotFoundError` | Re-run the `pip install` command in the Quick Start section |
| Slow startup | Normal on first run. Training is cached; all subsequent launches are instant |
| Out of memory | App uses ~500 MB RAM. Close other applications or reduce dataset size |
| Port 8501 in use | Run `streamlit run app.py --server.port 8502` |
| SHAP plot blank | Ensure `matplotlib` backend is set to `Agg` (already set in `app.py` line 16) |

---

## 📖 Key Design Decisions & Rationale

| Decision | Rationale |
|---|---|
| K → °C temperature conversion | SHAP colour bars become interpretable to operators |
| OrdinalEncoder over OneHotEncoder | Type (L < M < H) has a natural ordinal relationship |
| SMOTE applied post-split | Pre-split SMOTE causes leakage by synthesising points that influence test data |
| Threshold optimised via PR curve | The F1-optimal threshold is safer than 0.5 when false negatives are costly |
| Stage 2 trained on failures only | Normal-machine data adds noise to failure-mode boundaries; exclusion improves diagnosis |
| `MultilabelStratifiedShuffleSplit` | Standard split would lose rare failure modes (e.g., PWF has ~95 samples) entirely |
| Unknown failures → RNF | Domain-logical: machines with `Machine failure == 1` and no mode flagged are classified as random |
| SHAP with inverse-scaled inputs | Prevents normalised feature values appearing in the colour bar; operators see real units |

---

## 📄 Citation & Attribution

**Dataset:**
```
Matzka, S. (2020). AI4I 2020 Predictive Maintenance Dataset.
UCI Machine Learning Repository.
https://doi.org/10.24432/C5HS5M
```

**Paper:**
```
Matzka, S. (2020). Explainable Artificial Intelligence for Predictive Maintenance Applications.
Third International Conference on Artificial Intelligence for Industries (AI4I), IEEE.
```

---

## 📜 License

This project is licensed under the **MIT License**. The AI4I 2020 dataset is made available under its original [Kaggle](https://www.kaggle.com/datasets/stephanmatzka/predictive-maintenance-dataset-ai4i-2020) terms of use.

---

<p align="center">
  Built with XGBoost · SHAP · Streamlit · scikit-learn
</p>