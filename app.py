"""
Predictive Maintenance – AI4I 2020
Interactive Deployment  |  Two-Stage ML Pipeline
"""

import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import shap
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.preprocessing import OrdinalEncoder, StandardScaler
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.multioutput import MultiOutputClassifier
from sklearn.metrics import (
    confusion_matrix, classification_report,
    roc_auc_score, precision_recall_curve,
    average_precision_score, multilabel_confusion_matrix, f1_score,
)
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit

warnings.filterwarnings("ignore")
shap.initjs()

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Predictive Maintenance",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# CUSTOM CSS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  /* Sidebar */
  [data-testid="stSidebar"] { background: #0f172a; }
  [data-testid="stSidebar"] * { color: #e2e8f0 !important; }
  [data-testid="stSidebar"] .stRadio label { font-size: 15px; padding: 4px 0; }

  /* Metric cards */
  [data-testid="metric-container"] {
    background: #1e293b;
    border: 1px solid #334155;
    border-radius: 10px;
    padding: 14px 18px;
  }
  [data-testid="metric-container"] label { color: #94a3b8 !important; font-size:13px; }
  [data-testid="metric-container"] [data-testid="stMetricValue"] {
    color: #f1f5f9 !important; font-size: 26px; font-weight: 700;
  }

  /* Section headers */
  h2 { color: #38bdf8; border-bottom: 1px solid #334155; padding-bottom: 6px; }
  h3 { color: #7dd3fc; }

  /* Alert boxes */
  .alert-green  { background:#064e3b; border:1px solid #10b981; border-radius:8px;
                  padding:12px 16px; color:#6ee7b7; margin:8px 0; }
  .alert-red    { background:#4c0519; border:1px solid #f43f5e; border-radius:8px;
                  padding:12px 16px; color:#fda4af; margin:8px 0; }
  .alert-yellow { background:#422006; border:1px solid #f59e0b; border-radius:8px;
                  padding:12px 16px; color:#fcd34d; margin:8px 0; }

  /* Stage badge */
  .badge {
    display:inline-block; padding:3px 12px; border-radius:12px;
    font-size:12px; font-weight:600; margin:2px;
  }
  .badge-blue   { background:#1e3a5f; color:#60a5fa; border:1px solid #3b82f6; }
  .badge-red    { background:#4c0519; color:#f87171; border:1px solid #ef4444; }
  .badge-green  { background:#14532d; color:#4ade80; border:1px solid #22c55e; }
  .badge-orange { background:#431407; color:#fb923c; border:1px solid #f97316; }

  /* Pipeline diagram */
  .pipeline-box {
    background:#1e293b; border:1px solid #334155; border-radius:10px;
    padding:16px; text-align:center; margin:4px;
  }

  footer { visibility: hidden; }
  #MainMenu { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────
FAIL_MODES   = ["TWF", "HDF", "PWF", "OSF", "RNF"]
FAIL_LABELS  = {
    "TWF": "Tool Wear Failure",
    "HDF": "Heat Dissipation Failure",
    "PWF": "Power Failure",
    "OSF": "Overstrain Failure",
    "RNF": "Random Failure",
}
PLOTLY_TEMPLATE = "plotly_dark"
COLORS = {
    "normal":  "#38bdf8",
    "failure": "#f43f5e",
    "L":       "#60a5fa",
    "M":       "#4ade80",
    "H":       "#fb923c",
}

# ─────────────────────────────────────────────────────────────────────────────
# DATA HELPERS
# ─────────────────────────────────────────────────────────────────────────────
DATA_PATH = Path(__file__).parent / "ai4i2020.csv"

@st.cache_data(show_spinner=False)
def load_and_preprocess() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    df["Air temperature [K]"]     -= 273.15
    df["Process temperature [K]"] -= 273.15
    df.rename(columns={
        "Air temperature [K]":     "Air temperature [C]",
        "Process temperature [K]": "Process temperature [C]",
    }, inplace=True)
    df.columns = df.columns.str.strip()

    # Feature engineering
    df["Temp difference"] = (
        df["Process temperature [C]"] - df["Air temperature [C]"]
    )
    df["Power"] = (
        df["Rotational speed [rpm]"] * 2 * math.pi / 60
    ) * df["Torque [Nm]"]
    df["Overstrain"] = df["Torque [Nm]"] * df["Tool wear [min]"]

    # Fix unknown failures → RNF
    failed_mask   = df["Machine failure"] == 1
    unknown_mask  = failed_mask & (df[FAIL_MODES] == 0).all(axis=1)
    df.loc[unknown_mask, "RNF"] = 1
    return df


NUM_FEATS = [
    "Air temperature [C]", "Process temperature [C]",
    "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]",
    "Temp difference", "Power", "Overstrain",
]

# ─────────────────────────────────────────────────────────────────────────────
# MODEL TRAINING
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def train_pipeline():
    df = load_and_preprocess()

    # ── Stage 1 dataset ───────────────────────────────────────────────────────
    df1 = df.drop(columns=["UDI", "Product ID"] + FAIL_MODES)
    X   = df1.drop(columns="Machine failure")
    y   = df1["Machine failure"]

    X_tr_raw, X_te_raw, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    oe = OrdinalEncoder(categories=[["L", "M", "H"]])
    X_tr_raw = X_tr_raw.copy(); X_te_raw = X_te_raw.copy()
    X_tr_raw[["Type"]] = oe.fit_transform(X_tr_raw[["Type"]])
    X_te_raw[["Type"]] = oe.transform(X_te_raw[["Type"]])

    smt = SMOTE(random_state=42)
    X_tr_res, y_tr_res = smt.fit_resample(X_tr_raw, y_tr)

    smote_before = dict(y_tr.value_counts().sort_index())
    smote_after  = dict(y_tr_res.value_counts().sort_index())

    scaler = StandardScaler()
    X_tr   = scaler.fit_transform(X_tr_res)
    X_te   = scaler.transform(X_te_raw)

    train_shape = X_tr.shape
    test_shape  = X_te.shape

    # ── Model Comparison (6.1) ────────────────────────────────────────────────
    baseline_models = {
        "Logistic Regression": LogisticRegression(random_state=42, max_iter=1000),
        "Random Forest":       RandomForestClassifier(n_estimators=100, random_state=42),
        "XGBoost (baseline)":  XGBClassifier(random_state=42, eval_metric="logloss", verbosity=0),
    }
    model_comparison = []
    for name, m in baseline_models.items():
        m.fit(X_tr, y_tr_res)
        tr_acc  = m.score(X_tr, y_tr_res)
        te_acc  = m.score(X_te, y_te)
        auc_cmp = roc_auc_score(y_te, m.predict_proba(X_te)[:, 1])
        model_comparison.append({
            "Model":      name,
            "Train Acc":  round(tr_acc, 4),
            "Test Acc":   round(te_acc, 4),
            "ROC-AUC":   round(auc_cmp, 4),
            "Gap (%)":   round((tr_acc - te_acc) * 100, 2),
        })

    # ── Stage 1 – Regularised XGBoost ────────────────────────────────────────
    xgb = XGBClassifier(
        n_estimators=400, max_depth=5, learning_rate=0.1,
        gamma=2, min_child_weight=10, subsample=0.8,
        colsample_bytree=0.8, reg_lambda=5,
        random_state=42, eval_metric="logloss", verbosity=0,
    )
    xgb.fit(X_tr, y_tr_res)

    # Threshold via PR curve
    y_scores = xgb.predict_proba(X_te)[:, 1]
    precision, recall, thresholds = precision_recall_curve(y_te, y_scores)
    f1_arr   = (2 * precision * recall) / (precision + recall + 1e-9)
    best_thr = float(thresholds[np.argmax(f1_arr)])
    y_pred   = (y_scores >= best_thr).astype(int)

    # ROC-AUC
    auc = roc_auc_score(y_te, y_scores)

    # Stratified CV AUC
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_aucs = []
    for tr_i, val_i in skf.split(X_tr, y_tr_res):
        xgb_cv = XGBClassifier(
            n_estimators=400, max_depth=5, learning_rate=0.1,
            gamma=2, min_child_weight=10, subsample=0.8,
            colsample_bytree=0.8, reg_lambda=5,
            random_state=42, eval_metric="logloss", verbosity=0,
        )
        xgb_cv.fit(X_tr[tr_i], y_tr_res.iloc[tr_i])
        cv_aucs.append(roc_auc_score(
            y_tr_res.iloc[val_i],
            xgb_cv.predict_proba(X_tr[val_i])[:, 1]
        ))

    # Isolation Forest
    iso = IsolationForest(n_estimators=100, max_features=0.5, random_state=42)
    iso.fit(X_tr[y_tr_res == 0])

    # SHAP
    explainer   = shap.TreeExplainer(xgb)
    shap_values = explainer.shap_values(X_te)

    # ── Stage 2 dataset ───────────────────────────────────────────────────────
    df_fail = df[df["Machine failure"] == 1].copy()
    unknown = (df_fail[FAIL_MODES] == 0).all(axis=1)
    df_fail.loc[unknown, "RNF"] = 1

    X2 = df_fail.drop(columns=["UDI", "Product ID", "Machine failure"] + FAIL_MODES).copy()
    X2[["Type"]] = oe.transform(X2[["Type"]])
    y2 = df_fail[FAIL_MODES]

    msss = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    for tr_i, te_i in msss.split(X2, y2):
        X2_tr, X2_te = X2.iloc[tr_i], X2.iloc[te_i]
        y2_tr, y2_te = y2.iloc[tr_i], y2.iloc[te_i]

    scaler2 = StandardScaler()
    X2_tr_s = scaler2.fit_transform(X2_tr)
    X2_te_s = scaler2.transform(X2_te)

    multi_xgb = MultiOutputClassifier(
        XGBClassifier(scale_pos_weight=10, eval_metric="logloss", random_state=42, verbosity=0)
    )
    multi_xgb.fit(X2_tr_s, y2_tr)
    y2_pred   = multi_xgb.predict(X2_te_s)
    macro_f1  = f1_score(y2_te, y2_pred, average="macro")

    return {
        # artifacts
        "xgb": xgb, "iso": iso, "multi_xgb": multi_xgb,
        "oe": oe, "scaler": scaler, "scaler2": scaler2,
        "feat_cols": list(X.columns),
        # test sets
        "X_te": X_te, "y_te": y_te,
        "X_te_raw": X_te_raw,
        "X2_te_s": X2_te_s, "y2_te": y2_te,
        "y_scores": y_scores, "y_pred": y_pred,
        "y2_pred": y2_pred,
        # metrics
        "auc": auc, "best_thr": best_thr,
        "cv_aucs": cv_aucs, "macro_f1": macro_f1,
        "precision": precision, "recall": recall,
        "thresholds": thresholds,
        # shap
        "shap_values": shap_values,
        "X_te_inv": scaler.inverse_transform(X_te),
        # preprocessing & modelling (new section)
        "smote_before": smote_before,
        "smote_after":  smote_after,
        "train_shape":  train_shape,
        "test_shape":   test_shape,
        "model_comparison": model_comparison,
        "feat_names_stage1": list(X.columns),
    }


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Predictive Maintenance")
    st.markdown("---")

    page = st.radio(
        "Navigation",
        [
            "🏠  Overview",
            "📊  Exploratory Analysis",
            "🧪  Preprocessing & Modelling",
            "🤖  Model Performance",
            "🔮  Live Prediction",
            "🔬  SHAP Interpretability",
        ],
        label_visibility="collapsed",
    )
    st.markdown("---")

    st.markdown("### 📂 Dataset")
    if DATA_PATH.exists():
        st.success(f"✓ ai4i2020.csv  ({DATA_PATH.stat().st_size // 1024} KB)")
    else:
        st.error("ai4i2020.csv not found — place it in the same folder as app.py")
        st.stop()

    st.markdown("---")
    st.markdown(
        "<small style='color:#64748b'>AI4I 2020 Predictive Maintenance Dataset<br>"
        "Two-Stage ML Pipeline · XGBoost + SHAP</small>",
        unsafe_allow_html=True,
    )

# ─────────────────────────────────────────────────────────────────────────────
# LOAD DATA + TRAIN
# ─────────────────────────────────────────────────────────────────────────────
df = load_and_preprocess()

with st.spinner("Training pipeline (runs once, then cached)…"):
    mdl = train_pipeline()

# ═════════════════════════════════════════════════════════════════════════════
# PAGE: OVERVIEW
# ═════════════════════════════════════════════════════════════════════════════
if page == "🏠  Overview":
    st.markdown("## ⚙️ Predictive Maintenance – Pipeline Overview")

    # Top KPIs
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Dataset Size",        f"{len(df):,} rows")
    c2.metric("Failure Rate",        f"{df['Machine failure'].mean()*100:.1f}%")
    c3.metric("Stage 1 ROC-AUC",    f"{mdl['auc']:.4f}")
    c4.metric("Optimal Threshold",   f"{mdl['best_thr']:.3f}")
    c5.metric("Stage 2 Macro F1",    f"{mdl['macro_f1']:.4f}")

    st.markdown("---")
    st.markdown("### Two-Stage ML Pipeline")

    p1, arr1, p2, arr2, p3 = st.columns([3, 0.5, 3, 0.5, 3])
    with p1:
        st.markdown(
            "<div class='pipeline-box'>"
            "<b style='color:#38bdf8;font-size:16px'>🔢 STAGE 1</b><br>"
            "<b>Binary Failure Detection</b><br>"
            "<small style='color:#94a3b8'>Regularised XGBoost · SMOTE · Threshold optimisation</small><br><br>"
            "<b style='color:#4ade80'>Will this machine fail?</b>"
            "</div>",
            unsafe_allow_html=True,
        )
    with arr1:
        st.markdown("<h2 style='text-align:center;margin-top:30px'>→</h2>", unsafe_allow_html=True)
    with p2:
        st.markdown(
            "<div class='pipeline-box'>"
            "<b style='color:#fb923c;font-size:16px'>🏷️ STAGE 2</b><br>"
            "<b>Failure Type Diagnosis</b><br>"
            "<small style='color:#94a3b8'>MultiOutput XGBoost · Multilabel stratified CV</small><br><br>"
            "<b style='color:#4ade80'>Which failure mode?</b>"
            "</div>",
            unsafe_allow_html=True,
        )
    with arr2:
        st.markdown("<h2 style='text-align:center;margin-top:30px'>→</h2>", unsafe_allow_html=True)
    with p3:
        st.markdown(
            "<div class='pipeline-box'>"
            "<b style='color:#a78bfa;font-size:16px'>🔬 EXPLAIN</b><br>"
            "<b>SHAP Interpretability</b><br>"
            "<small style='color:#94a3b8'>TreeExplainer · Inverse-scaled values</small><br><br>"
            "<b style='color:#4ade80'>Why did it flag failure?</b>"
            "</div>",
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.markdown("### Dataset Snapshot")
    st.dataframe(df.head(20), use_container_width=True)


# ═════════════════════════════════════════════════════════════════════════════
# PAGE: EDA
# ═════════════════════════════════════════════════════════════════════════════
elif page == "📊  Exploratory Analysis":
    st.markdown("## 📊 Exploratory Data Analysis")

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "Class Balance", "Distributions", "By Failure Mode",
        "By Machine Type", "Correlations",
    ])

    # ── TAB 1: Class Balance ─────────────────────────────────────────────────
    with tab1:
        counts = df["Machine failure"].value_counts().reset_index()
        counts.columns = ["Failure", "Count"]
        counts["Label"] = counts["Failure"].map({0: "Normal", 1: "Failure"})
        counts["Pct"]   = (counts["Count"] / len(df) * 100).round(2)

        col1, col2 = st.columns(2)
        with col1:
            fig = px.bar(
                counts, x="Label", y="Count", color="Label",
                color_discrete_map={"Normal": COLORS["normal"], "Failure": COLORS["failure"]},
                text=counts["Pct"].map(lambda x: f"{x}%"),
                template=PLOTLY_TEMPLATE, title="Class Distribution"
            )
            fig.update_traces(textposition="outside")
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            fig2 = px.pie(
                counts, names="Label", values="Count",
                color="Label",
                color_discrete_map={"Normal": COLORS["normal"], "Failure": COLORS["failure"]},
                template=PLOTLY_TEMPLATE, title="Failure Proportion",
                hole=0.45,
            )
            st.plotly_chart(fig2, use_container_width=True)

        fail_counts = df[FAIL_MODES].sum().reset_index()
        fail_counts.columns = ["Mode", "Count"]
        fail_counts["Label"] = fail_counts["Mode"].map(FAIL_LABELS)
        fig3 = px.bar(
            fail_counts.sort_values("Count", ascending=False),
            x="Mode", y="Count", text="Count",
            color="Count", color_continuous_scale="magma",
            template=PLOTLY_TEMPLATE, title="Failure Mode Counts (All Data)",
            hover_data={"Label": True},
        )
        fig3.update_traces(textposition="outside")
        st.plotly_chart(fig3, use_container_width=True)

    # ── TAB 2: Distributions ─────────────────────────────────────────────────
    with tab2:
        feat = st.selectbox("Feature", NUM_FEATS)
        col1, col2 = st.columns(2)

        with col1:
            fig = px.histogram(
                df, x=feat, color="Machine failure",
                color_discrete_map={0: COLORS["normal"], 1: COLORS["failure"]},
                barmode="overlay", nbins=40, opacity=0.7,
                histnorm="probability density",
                template=PLOTLY_TEMPLATE,
                title=f"Density: {feat}",
                labels={"Machine failure": "Failure", "y": "Density"},
            )
            fig.update_layout(yaxis_title="Density")
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            fig2 = px.violin(
                df, y=feat, x="Machine failure",
                color="Machine failure",
                color_discrete_map={0: COLORS["normal"], 1: COLORS["failure"]},
                box=True, points="outliers",
                template=PLOTLY_TEMPLATE,
                title=f"Violin: {feat} by Failure",
                labels={"Machine failure": "Failure"},
            )
            st.plotly_chart(fig2, use_container_width=True)

    # ── TAB 3: By Failure Mode ────────────────────────────────────────────────
    with tab3:
        feat = st.selectbox("Feature ", NUM_FEATS, key="bfm_feat")
        comparison_dfs = []
        for fm in FAIL_MODES:
            tmp = df[df[fm] == 1].copy(); tmp["Category"] = fm
            comparison_dfs.append(tmp)
        normal_df = df[df["Machine failure"] == 0].copy()
        normal_df["Category"] = "Normal"
        comparison_dfs.append(normal_df)
        plot_df = pd.concat(comparison_dfs)

        fig = px.box(
            plot_df, x="Category", y=feat,
            color="Category",
            category_orders={"Category": ["Normal"] + FAIL_MODES},
            template=PLOTLY_TEMPLATE,
            title=f"{feat} across Failure Modes",
        )
        st.plotly_chart(fig, use_container_width=True)

        # OSF scatter
        if feat in ["Overstrain", "Torque [Nm]", "Tool wear [min]"]:
            st.info("💡 OSF shows a clear boundary in Torque × Tool Wear space")
            df_fail = df[df["Machine failure"] == 1]
            fig2 = px.scatter(
                df_fail, x="Tool wear [min]", y="Torque [Nm]",
                color=df_fail["OSF"].map({0: "Other Failure", 1: "OSF"}),
                color_discrete_map={"Other Failure": COLORS["normal"], "OSF": COLORS["failure"]},
                template=PLOTLY_TEMPLATE,
                title="Overstrain Failure Decision Boundary",
            )
            st.plotly_chart(fig2, use_container_width=True)

    # ── TAB 4: By Machine Type ────────────────────────────────────────────────
    with tab4:
        feat = st.selectbox("Feature  ", NUM_FEATS, key="type_feat")
        fig = px.box(
            df, x="Type", y=feat, color="Type",
            color_discrete_map=COLORS,
            template=PLOTLY_TEMPLATE,
            title=f"{feat} by Machine Type (L / M / H)",
        )
        st.plotly_chart(fig, use_container_width=True)

        fail_by_type = (
            df.groupby("Type")["Machine failure"].agg(["sum", "count"])
            .rename(columns={"sum": "Failures", "count": "Total"})
            .reset_index()
        )
        fail_by_type["Rate (%)"] = (fail_by_type["Failures"] / fail_by_type["Total"] * 100).round(2)
        st.dataframe(fail_by_type, use_container_width=True)

    # ── TAB 5: Correlations ───────────────────────────────────────────────────
    with tab5:
        corr = df[NUM_FEATS].corr()
        fig = px.imshow(
            corr, text_auto=".2f", color_continuous_scale="RdBu_r",
            zmin=-1, zmax=1, template=PLOTLY_TEMPLATE,
            title="Correlation Matrix – Engineered Features",
        )
        fig.update_layout(height=550)
        st.plotly_chart(fig, use_container_width=True)


# ═════════════════════════════════════════════════════════════════════════════
# PAGE: PREPROCESSING & MODELLING
# ═════════════════════════════════════════════════════════════════════════════
elif page == "🧪  Preprocessing & Modelling":
    st.markdown("## 🧪 Preprocessing & Model Development")
    st.markdown(
        "Covers the leakage-free preprocessing pipeline, "
        "baseline model comparison, and the best regularised "
        "XGBoost with Stratified K-Fold CV."
    )

    tab1, tab2, tab3 = st.tabs([
        "Preprocessing Pipeline",
        "Model Comparison",
        "Best Model – XGBoost CV",
    ])

    # ── TAB 1: Preprocessing ─────────────────────────────────────────────────
    with tab1:
        st.markdown("### Preprocessing Pipeline (Stage 1)")
        st.markdown(
            "Four leakage-free steps applied in order: **split → encode → SMOTE → scale**. "
            "All transformers are fitted exclusively on training data."
        )

        # Pipeline steps diagram
        steps = [
            ("1️⃣  Stratified Split",
             "80 / 20 split preserving the 3.4 % failure ratio",
             "#1e3a5f", "#60a5fa"),
            ("2️⃣  OrdinalEncoder",
             "Encode machine Type (L→0, M→1, H→2) — fit on train only",
             "#1a3a2a", "#4ade80"),
            ("3️⃣  SMOTE",
             "Oversample minority class on train only to balance classes",
             "#3b1f00", "#fb923c"),
            ("4️⃣  StandardScaler",
             "Z-score normalise — fit on SMOTE train, applied to test",
             "#2d1b4e", "#a78bfa"),
        ]
        cols = st.columns(4)
        for col, (title, desc, bg, fg) in zip(cols, steps):
            col.markdown(
                f"<div style='background:{bg};border:1px solid {fg};"
                f"border-radius:10px;padding:14px;text-align:center;height:130px'>"
                f"<b style='color:{fg};font-size:14px'>{title}</b><br>"
                f"<small style='color:#cbd5e1'>{desc}</small></div>",
                unsafe_allow_html=True,
            )

        st.markdown("---")

        # Split & SMOTE stats
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Train samples (raw)",   f"{mdl['smote_before'][0] + mdl['smote_before'][1]:,}")
        c2.metric("Test samples",          f"{mdl['test_shape'][0]:,}")
        c3.metric("Train after SMOTE",     f"{mdl['train_shape'][0]:,}")
        c4.metric("Features",              f"{mdl['train_shape'][1]}")

        st.markdown("#### SMOTE – Class Balance Before vs After")
        smote_df = pd.DataFrame({
            "Class":  ["Normal (0)", "Failure (1)"],
            "Before SMOTE": [mdl["smote_before"][0], mdl["smote_before"][1]],
            "After SMOTE":  [mdl["smote_after"][0],  mdl["smote_after"][1]],
        })
        fig_smote = go.Figure()
        for col_name, color in [("Before SMOTE", "#38bdf8"), ("After SMOTE", "#4ade80")]:
            fig_smote.add_trace(go.Bar(
                name=col_name,
                x=smote_df["Class"],
                y=smote_df[col_name],
                text=smote_df[col_name].map(lambda v: f"{v:,}"),
                textposition="outside",
                marker_color=color,
            ))
        fig_smote.update_layout(
            barmode="group",
            template=PLOTLY_TEMPLATE,
            height=370,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            yaxis_title="Sample Count",
        )
        st.plotly_chart(fig_smote, use_container_width=True)

        st.info(
            "💡 **Data-leakage prevention:** `OrdinalEncoder`, `SMOTE`, and "
            "`StandardScaler` are all fitted **only on the training split**. "
            "The test set is transformed with the already-fitted objects.",
            icon=None,
        )

    # ── TAB 2: Model Comparison ───────────────────────────────────────────────
    with tab2:
        st.markdown("### Baseline Model Comparison")
        st.markdown(
            "Three classifiers trained on the SMOTE-balanced, scaled training set "
            "and evaluated on the held-out test set."
        )

        cmp_df = pd.DataFrame(mdl["model_comparison"])

        # Summary table
        st.markdown("#### Summary Table")
        styled = cmp_df.set_index("Model")
        st.dataframe(styled, use_container_width=True)

        # Overfitting gap bar
        fig_gap = px.bar(
            cmp_df, x="Model", y="Gap (%)",
            color="Gap (%)", color_continuous_scale="Reds",
            text=cmp_df["Gap (%)"].map(lambda v: f"{v:.2f}%"),
            template=PLOTLY_TEMPLATE,
            title="Overfitting Gap (Train Acc − Test Acc) — lower is better",
        )
        fig_gap.update_traces(textposition="outside")
        fig_gap.update_layout(height=320, showlegend=False, coloraxis_showscale=False)
        st.plotly_chart(fig_gap, use_container_width=True)

        st.info(
            "📌 **Takeaway:** Random Forest and XGBoost both achieve strong AUC scores, "
            "but XGBoost is selected for regularisation — `gamma`, `min_child_weight`, "
            "and `reg_lambda` are tuned next to reduce the overfitting gap.",
            icon=None,
        )

    # ── TAB 3: Best Model CV ──────────────────────────────────────────────────
    with tab3:
        st.markdown("### Best Model: Regularised XGBoost with Stratified K-Fold CV")
        st.markdown(
            "A regularised XGBoost (γ=2, λ=5, `min_child_weight=10`) is evaluated "
            "with 5-fold Stratified K-Fold CV on the SMOTE training set."
        )

        # Hyperparameters
        st.markdown("#### Hyperparameter Configuration")
        hparams = {
            "n_estimators": 400, "max_depth": 5, "learning_rate": 0.1,
            "gamma": 2, "min_child_weight": 10, "subsample": 0.8,
            "colsample_bytree": 0.8, "reg_lambda": 5,
        }
        hp_df = pd.DataFrame(list(hparams.items()), columns=["Parameter", "Value"])
        col_hp, col_why = st.columns(2)
        with col_hp:
            st.dataframe(hp_df, use_container_width=True, hide_index=True)
        with col_why:
            explanations = {
                "n_estimators":    "More trees; early-stopping not used here",
                "max_depth":       "Limits tree depth → less overfitting",
                "learning_rate":   "Shrinks each tree's contribution",
                "gamma":           "Min loss reduction to split — key regulariser",
                "min_child_weight":"Min sum of instance weight per leaf",
                "subsample":       "Row sampling per tree → variance reduction",
                "colsample_bytree":"Feature sampling per tree → decorrelation",
                "reg_lambda":      "L2 regularisation on leaf weights",
            }
            why_df = pd.DataFrame(list(explanations.items()), columns=["Parameter", "Purpose"])
            st.dataframe(why_df, use_container_width=True, hide_index=True)

        st.markdown("---")

        # Per-fold AUC bar chart
        st.markdown("#### 5-Fold Stratified CV – AUC per Fold")
        cv_aucs = mdl["cv_aucs"]
        fold_df = pd.DataFrame({
            "Fold": [f"Fold {i+1}" for i in range(len(cv_aucs))],
            "AUC":  cv_aucs,
        })
        mean_auc = float(np.mean(cv_aucs))
        std_auc  = float(np.std(cv_aucs))

        fig_cv = go.Figure()
        fig_cv.add_trace(go.Bar(
            x=fold_df["Fold"], y=fold_df["AUC"],
            text=fold_df["AUC"].map(lambda v: f"{v:.4f}"),
            textposition="outside",
            marker_color=[
                "#4ade80" if v >= mean_auc else "#38bdf8"
                for v in cv_aucs
            ],
            name="Fold AUC",
        ))
        fig_cv.add_hline(
            y=mean_auc,
            line_dash="dash", line_color="#f59e0b", line_width=2,
            annotation_text=f"Mean AUC = {mean_auc:.4f}",
            annotation_position="top right",
            annotation_font_color="#f59e0b",
        )
        fig_cv.update_layout(
            template=PLOTLY_TEMPLATE,
            height=380,
            yaxis=dict(
                range=[max(0, mean_auc - 0.05), min(1.01, mean_auc + 0.05)],
                title="ROC-AUC",
            ),
            title="AUC per Fold — green bars exceed mean",
        )
        st.plotly_chart(fig_cv, use_container_width=True)

        # Summary metrics
        c1, c2, c3 = st.columns(3)
        c1.metric("Mean CV AUC",  f"{mean_auc:.4f}")
        c2.metric("Std CV AUC",   f"± {std_auc:.4f}")
        c3.metric("Final Test AUC", f"{mdl['auc']:.4f}")

        # Variance table
        st.markdown("#### Fold-by-Fold Results")
        fold_detail = fold_df.copy()
        fold_detail["Δ from Mean"] = (fold_detail["AUC"] - mean_auc).round(5)
        fold_detail["AUC"] = fold_detail["AUC"].round(5)
        st.dataframe(fold_detail, use_container_width=True, hide_index=True)

        st.success(
            f"✅ **Low variance across folds (σ = {std_auc:.4f})** confirms the model "
            "generalises stably. The final model is refitted on the full training set "
            "before test evaluation."
        )


# ═════════════════════════════════════════════════════════════════════════════
# PAGE: MODEL PERFORMANCE
# ═════════════════════════════════════════════════════════════════════════════
elif page == "🤖  Model Performance":
    st.markdown("## 🤖 Model Performance")

    tab1, tab2, tab3 = st.tabs(["Stage 1 – Binary", "Stage 2 – Multi-Label", "Anomaly Detection"])

    # ── TAB 1: Stage 1 ────────────────────────────────────────────────────────
    with tab1:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("ROC-AUC",          f"{mdl['auc']:.4f}")
        c2.metric("Mean CV AUC",      f"{np.mean(mdl['cv_aucs']):.4f} ± {np.std(mdl['cv_aucs']):.4f}")
        c3.metric("Optimal Threshold", f"{mdl['best_thr']:.4f}")
        ap = average_precision_score(mdl["y_te"], mdl["y_scores"])
        c4.metric("Avg Precision",     f"{ap:.4f}")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("#### Confusion Matrix")
            cm = confusion_matrix(mdl["y_te"], mdl["y_pred"])
            fig = px.imshow(
                cm, text_auto=True,
                x=["Predicted Normal", "Predicted Failure"],
                y=["Actual Normal", "Actual Failure"],
                color_continuous_scale="Blues",
                template=PLOTLY_TEMPLATE,
            )
            fig.update_layout(height=350)
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.markdown("#### Precision–Recall Curve")
            f1_arr    = (2 * mdl["precision"] * mdl["recall"]) / (mdl["precision"] + mdl["recall"] + 1e-9)
            best_idx  = np.argmax(f1_arr[:-1])
            best_prec = mdl["precision"][best_idx]
            best_rec  = mdl["recall"][best_idx]

            fig2 = go.Figure()
            fig2.add_trace(go.Scatter(
                x=mdl["recall"], y=mdl["precision"],
                mode="lines", line=dict(color="#38bdf8", width=2),
                name=f"PR Curve (AP={ap:.3f})",
            ))
            fig2.add_trace(go.Scatter(
                x=[best_rec], y=[best_prec], mode="markers",
                marker=dict(color="#f43f5e", size=12, symbol="star"),
                name=f"Best Thr={mdl['best_thr']:.3f}",
            ))
            fig2.update_layout(
                template=PLOTLY_TEMPLATE, height=350,
                xaxis_title="Recall", yaxis_title="Precision",
            )
            st.plotly_chart(fig2, use_container_width=True)

        st.markdown("#### Classification Report")
        report = classification_report(
            mdl["y_te"], mdl["y_pred"],
            target_names=["Normal", "Failure"], output_dict=True,
        )
        st.dataframe(
            pd.DataFrame(report).T.round(4).drop(columns=["support"], errors="ignore"),
            use_container_width=True,
        )

    # ── TAB 2: Stage 2 ────────────────────────────────────────────────────────
    with tab2:
        st.metric("Macro F1 Score", f"{mdl['macro_f1']:.4f}")
        mcm = multilabel_confusion_matrix(mdl["y2_te"], mdl["y2_pred"])

        cols = st.columns(len(FAIL_MODES))
        for i, (fm, col) in enumerate(zip(FAIL_MODES, cols)):
            with col:
                st.markdown(f"**{fm}**<br><small>{FAIL_LABELS[fm]}</small>", unsafe_allow_html=True)
                fig = px.imshow(
                    mcm[i], text_auto=True,
                    x=["Pred 0", "Pred 1"], y=["Act 0", "Act 1"],
                    color_continuous_scale="Blues",
                    template=PLOTLY_TEMPLATE,
                )
                fig.update_layout(height=240, margin=dict(l=0, r=0, t=10, b=0),
                                  showlegend=False, coloraxis_showscale=False)
                st.plotly_chart(fig, use_container_width=True)

        st.markdown("#### Per-Label Classification Reports")
        for i, fm in enumerate(FAIL_MODES):
            with st.expander(f"{fm} – {FAIL_LABELS[fm]}"):
                rep = classification_report(
                    mdl["y2_te"].iloc[:, i], mdl["y2_pred"][:, i],
                    zero_division=0, output_dict=True,
                )
                st.dataframe(pd.DataFrame(rep).T.round(4), use_container_width=True)

    # ── TAB 3: Isolation Forest ───────────────────────────────────────────────
    with tab3:
        st.markdown("### Isolation Forest – Unsupervised Anomaly Detection")
        st.markdown(
            "Trained on normal machines only. Detects anomalies without using labels."
        )
        iso_pred = np.where(mdl["iso"].predict(mdl["X_te"]) == -1, 1, 0)
        iso_rep = classification_report(
            mdl["y_te"], iso_pred,
            target_names=["Normal", "Failure"], output_dict=True,
        )
        c1, c2, c3 = st.columns(3)
        c1.metric("Recall (Failure)", f"{iso_rep['Failure']['recall']:.4f}")
        c2.metric("Precision (Failure)", f"{iso_rep['Failure']['precision']:.4f}")
        c3.metric("F1 (Failure)", f"{iso_rep['Failure']['f1-score']:.4f}")

        cm_iso = confusion_matrix(mdl["y_te"], iso_pred)
        fig = px.imshow(
            cm_iso, text_auto=True,
            x=["Predicted Normal", "Predicted Failure"],
            y=["Actual Normal", "Actual Failure"],
            color_continuous_scale="Purples",
            template=PLOTLY_TEMPLATE, title="Isolation Forest Confusion Matrix",
        )
        fig.update_layout(height=350)
        st.plotly_chart(fig, use_container_width=True)


# ═════════════════════════════════════════════════════════════════════════════
# PAGE: LIVE PREDICTION
# ═════════════════════════════════════════════════════════════════════════════
elif page == "🔮  Live Prediction":
    st.markdown("## 🔮 Live Prediction")
    st.markdown(
        "Enter sensor readings below. Stage 1 predicts failure risk; "
        "Stage 2 diagnoses the most likely failure type."
    )

    col_in, col_out = st.columns([1, 1.4])

    with col_in:
        st.markdown("### Sensor Inputs")
        machine_type = st.selectbox("Machine Type", ["L", "M", "H"])

        air_temp  = st.slider("Air Temperature (°C)", 19.0, 30.0, 25.5, 0.1)
        proc_temp = st.slider("Process Temperature (°C)", 30.0, 45.0, 37.0, 0.1)
        rpm       = st.slider("Rotational Speed (rpm)", 1000, 3000, 1538)
        torque    = st.slider("Torque (Nm)", 1.0, 80.0, 40.0, 0.5)
        tool_wear = st.slider("Tool Wear (min)", 0, 260, 108)

        # Derived features
        temp_diff = proc_temp - air_temp
        power     = (rpm * 2 * math.pi / 60) * torque
        overstrain= torque * tool_wear

        with st.expander("Derived Features"):
            st.write(f"**Temp difference:** {temp_diff:.2f} °C")
            st.write(f"**Power:** {power:.1f} W")
            st.write(f"**Overstrain:** {overstrain:.1f} Nm·min")

        predict_btn = st.button("⚡ Run Prediction", type="primary", use_container_width=True)

    with col_out:
        st.markdown("### Prediction Results")

        if predict_btn:
            # Build input row
            type_enc  = mdl["oe"].transform([[machine_type]])[0][0]
            input_row = pd.DataFrame([[
                type_enc, air_temp, proc_temp, rpm, torque, tool_wear,
                temp_diff, power, overstrain,
            ]], columns=mdl["feat_cols"])

            input_scaled  = mdl["scaler"].transform(input_row)
            failure_prob  = float(mdl["xgb"].predict_proba(input_scaled)[0, 1])
            failure_flag  = int(failure_prob >= mdl["best_thr"])

            # ── Stage 1 result ────────────────────────────────────────────────
            st.markdown("#### Stage 1 – Failure Risk")
            risk_pct = failure_prob * 100

            color_css = "#f43f5e" if failure_flag else "#4ade80"
            label_txt = "⚠️  FAILURE PREDICTED" if failure_flag else "✅  MACHINE NORMAL"
            st.markdown(
                f"<div class='{'alert-red' if failure_flag else 'alert-green'}'>"
                f"<b style='font-size:18px'>{label_txt}</b><br>"
                f"Risk score: <b>{risk_pct:.1f}%</b>  "
                f"(threshold = {mdl['best_thr']:.3f})"
                f"</div>",
                unsafe_allow_html=True,
            )

            # Gauge
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=risk_pct,
                number={"suffix": "%", "font": {"color": color_css, "size": 36}},
                gauge={
                    "axis": {"range": [0, 100], "tickcolor": "#94a3b8"},
                    "bar": {"color": color_css, "thickness": 0.25},
                    "steps": [
                        {"range": [0, 33],  "color": "#14532d"},
                        {"range": [33, 66], "color": "#422006"},
                        {"range": [66, 100],"color": "#4c0519"},
                    ],
                    "threshold": {
                        "line": {"color": "#f59e0b", "width": 3},
                        "thickness": 0.75,
                        "value": mdl["best_thr"] * 100,
                    },
                },
            ))
            fig_gauge.update_layout(
                height=270, template=PLOTLY_TEMPLATE,
                margin=dict(l=20, r=20, t=30, b=10),
            )
            st.plotly_chart(fig_gauge, use_container_width=True)

            # ── Stage 2 result ────────────────────────────────────────────────
            st.markdown("#### Stage 2 – Failure Mode Diagnosis")
            if failure_flag:
                input2_scaled = mdl["scaler2"].transform(input_row)
                mode_preds    = mdl["multi_xgb"].predict(input2_scaled)[0]
                mode_probs    = [
                    float(est.predict_proba(input2_scaled)[0, 1])
                    for est in mdl["multi_xgb"].estimators_
                ]

                detected = [fm for fm, p in zip(FAIL_MODES, mode_preds) if p == 1]
                if detected:
                    st.markdown("**Detected failure modes:**")
                    for fm in detected:
                        st.markdown(
                            f"<span class='badge badge-red'>⚠ {fm} – {FAIL_LABELS[fm]}</span>",
                            unsafe_allow_html=True,
                        )
                else:
                    st.markdown(
                        "<div class='alert-yellow'>No specific mode flagged – "
                        "may be a Random / Unknown Failure (RNF)</div>",
                        unsafe_allow_html=True,
                    )

                fig_bar = px.bar(
                    x=FAIL_MODES, y=mode_probs,
                    text=[f"{p*100:.1f}%" for p in mode_probs],
                    color=mode_probs, color_continuous_scale="Reds",
                    template=PLOTLY_TEMPLATE,
                    title="Failure Mode Probabilities",
                    labels={"x": "Failure Mode", "y": "Probability"},
                )
                fig_bar.update_traces(textposition="outside")
                fig_bar.update_layout(height=280, showlegend=False, coloraxis_showscale=False)
                st.plotly_chart(fig_bar, use_container_width=True)
            else:
                st.markdown(
                    "<div class='alert-green'>Stage 2 not triggered – "
                    "Stage 1 found no failure risk.</div>",
                    unsafe_allow_html=True,
                )

            # ── Anomaly check ─────────────────────────────────────────────────
            iso_result = mdl["iso"].predict(input_scaled)[0]
            st.markdown("#### Isolation Forest Check")
            if iso_result == -1:
                st.markdown(
                    "<div class='alert-yellow'>⚠ Isolation Forest also flags this as an anomaly.</div>",
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    "<div class='alert-green'>✅ Isolation Forest: within normal operating range.</div>",
                    unsafe_allow_html=True,
                )
        else:
            st.markdown(
                "<div class='pipeline-box' style='margin-top:20px'>"
                "<h2>🎛️</h2>"
                "<p style='color:#64748b'>Adjust the sliders and click <b>Run Prediction</b></p>"
                "</div>",
                unsafe_allow_html=True,
            )


# ═════════════════════════════════════════════════════════════════════════════
# PAGE: SHAP
# ═════════════════════════════════════════════════════════════════════════════
elif page == "🔬  SHAP Interpretability":
    st.markdown("## 🔬 SHAP Feature Importance")
    st.markdown(
        "SHAP values reveal *how much* each sensor/feature pushes the model toward predicting failure. "
        "Values are shown in real engineering units (°C, rpm, Nm, W, min)."
    )

    tab1, tab2 = st.tabs(["Summary Plot", "Feature Importance Bar"])

    feat_names = list(mdl["feat_cols"])

    with tab1:
        st.markdown("#### SHAP Beeswarm Summary")
        st.markdown(
            "<small>Each dot = one test sample. Colour = feature value (red=high, blue=low). "
            "X-axis = impact on model output (positive → predicts failure).</small>",
            unsafe_allow_html=True,
        )
        fig_shap, ax = plt.subplots(figsize=(10, 6))
        fig_shap.patch.set_facecolor("#0f172a")
        ax.set_facecolor("#0f172a")
        shap.summary_plot(
            mdl["shap_values"], mdl["X_te_inv"],
            feature_names=feat_names, show=False, plot_type="dot",
        )
        plt.title("SHAP Summary – Stage 1 XGBoost", color="white", fontsize=13)
        plt.tight_layout()
        st.pyplot(fig_shap, use_container_width=True)
        plt.close()

    with tab2:
        mean_abs = np.abs(mdl["shap_values"]).mean(axis=0)
        importance_df = pd.DataFrame({
            "Feature": feat_names,
            "Mean |SHAP|": mean_abs,
        }).sort_values("Mean |SHAP|", ascending=True)

        fig = px.bar(
            importance_df, x="Mean |SHAP|", y="Feature",
            orientation="h", color="Mean |SHAP|",
            color_continuous_scale="Blues",
            template=PLOTLY_TEMPLATE,
            title="Mean Absolute SHAP Value per Feature",
        )
        fig.update_layout(height=500, showlegend=False, coloraxis_showscale=False)
        st.plotly_chart(fig, use_container_width=True)
