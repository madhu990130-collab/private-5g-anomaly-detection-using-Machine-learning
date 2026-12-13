from __future__ import annotations
import os
import re
import subprocess
import sys
import time
from typing import Any

APP_DIR = os.path.dirname(os.path.abspath(__file__))
REQUIRED_PACKAGES = [
    "streamlit>=1.36.0",
    "pandas>=2.2.0",
    "numpy>=1.26.0",
    "scikit-learn>=1.5.0",
    "matplotlib>=3.9.0",
    "plotly>=5.22.0",
]


def _ensure_dependencies_and_venv() -> None:
    missing: list[str] = []
    for mod_name in ("streamlit", "pandas", "numpy", "sklearn", "matplotlib", "plotly"):
        try:
            __import__(mod_name)
        except ImportError:
            missing.append(mod_name)

    if not missing:
        return

    venv_candidates = [
        os.path.join(APP_DIR, ".venv", "Scripts", "python.exe"),
        os.path.join(APP_DIR, ".venv", "bin", "python"),
        os.path.join(APP_DIR, "venv", "Scripts", "python.exe"),
        os.path.join(APP_DIR, "venv", "bin", "python"),
    ]
    for candidate in venv_candidates:
        if os.path.exists(candidate) and os.path.abspath(candidate) != os.path.abspath(sys.executable):
            raise SystemExit(subprocess.call([candidate, os.path.abspath(__file__), *sys.argv[1:]]))

    print("\n[Setup Required] Missing Python libraries:", ", ".join(missing))
    if sys.stdin and sys.stdin.isatty():
        answer = input("Install required packages automatically now? [Y/n]: ").strip().lower()
        if answer in ("", "y", "yes"):
            try:
                subprocess.check_call([sys.executable, "-m", "pip", "install", *REQUIRED_PACKAGES])
                print("\nPackages installed successfully. Launching website...\n")
                return
            except Exception as exc:
                print(f"\nAutomatic installation failed: {exc}")

    print("Run this command manually once:")
    print("  pip install streamlit pandas numpy scikit-learn matplotlib plotly")
    if os.name == "nt" and sys.stdin and sys.stdin.isatty():
        input("Press Enter to exit...")
    raise SystemExit(1)


if __name__ == "__main__":
    _ensure_dependencies_and_venv()

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def generate_sample_5g_dataframe(n_rows: int = 320, seed: int = 42, labelled: bool = True) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n_anom = max(12, int(round(n_rows * 0.125)))
    n_norm = n_rows - n_anom

    slices = rng.choice(["eMBB", "URLLC", "mMTC"], size=n_rows, p=[0.48, 0.30, 0.22])
    protocols = rng.choice(["NGAP", "PFCP", "GTP-U", "HTTP3", "SIP"], size=n_rows, p=[0.22, 0.20, 0.30, 0.18, 0.10])

    throughput = np.concatenate([
        rng.normal(148.0, 28.0, n_norm).clip(20, 320),
        rng.normal(385.0, 55.0, n_anom).clip(240, 580),
    ])
    latency = np.concatenate([
        rng.normal(8.2, 2.5, n_norm).clip(1.5, 22.0),
        rng.normal(46.0, 11.0, n_anom).clip(24.0, 95.0),
    ])
    jitter = np.concatenate([
        rng.normal(1.6, 0.6, n_norm).clip(0.2, 5.0),
        rng.normal(13.5, 4.0, n_anom).clip(6.0, 30.0),
    ])
    packet_loss = np.concatenate([
        rng.exponential(0.18, n_norm).clip(0.0, 1.5),
        rng.normal(5.8, 1.8, n_anom).clip(2.2, 14.0),
    ])
    rsrp = np.concatenate([
        rng.normal(-82.0, 5.5, n_norm).clip(-100, -60),
        rng.normal(-106.0, 6.0, n_anom).clip(-125, -90),
    ])
    sinr = np.concatenate([
        rng.normal(21.5, 3.8, n_norm).clip(8, 35),
        rng.normal(4.2, 2.5, n_anom).clip(-5, 11),
    ])
    prb_util = np.concatenate([
        rng.normal(48.0, 12.0, n_norm).clip(12, 82),
        rng.normal(91.0, 5.5, n_anom).clip(78, 100),
    ])
    active_ues = np.concatenate([
        rng.integers(14, 70, n_norm),
        rng.integers(115, 210, n_anom),
    ])
    retrans_rate = np.concatenate([
        rng.exponential(0.8, n_norm).clip(0.0, 3.5),
        rng.normal(13.8, 3.5, n_anom).clip(6.0, 28.0),
    ])
    signaling_bursts = np.concatenate([
        rng.integers(2, 16, n_norm),
        rng.integers(48, 115, n_anom),
    ])
    labels = np.array(["Normal"] * n_norm + ["Anomaly"] * n_anom)

    idx = rng.permutation(n_rows)
    df = pd.DataFrame(
        {
            "flow_id": [f"5G-FLOW-{1001 + i}" for i in range(n_rows)],
            "network_slice": slices[idx],
            "protocol": protocols[idx],
            "throughput_mbps": np.round(throughput[idx], 2),
            "latency_ms": np.round(latency[idx], 2),
            "jitter_ms": np.round(jitter[idx], 2),
            "packet_loss_pct": np.round(packet_loss[idx], 3),
            "rsrp_dbm": np.round(rsrp[idx], 1),
            "sinr_db": np.round(sinr[idx], 1),
            "prb_utilization_pct": np.round(prb_util[idx], 1),
            "active_ues": active_ues[idx],
            "retransmission_rate": np.round(retrans_rate[idx], 2),
            "signaling_bursts": signaling_bursts[idx],
        }
    )

    for col in ("latency_ms", "sinr_db", "packet_loss_pct"):
        miss_idx = rng.choice(n_rows, size=3, replace=False)
        df.loc[miss_idx, col] = np.nan

    if labelled:
        df["label"] = labels[idx]
    return df


IDENTIFIER_PATTERN = re.compile(
    r"^(id|index|row_id|flow_id|session_id|ue_id|device_id|imsi|supi|src_ip|dst_ip|source_ip|dest_ip|mac|src_mac|dst_mac|timestamp|time|datetime|date)$",
    re.IGNORECASE,
)
TARGET_PRIORITY_PATTERN = re.compile(
    r"^(label|is_anomaly|anomaly|attack|attack_cat|class|target|status|traffic_type|category|y)$",
    re.IGNORECASE,
)


def load_csv_dataset(uploaded_file: Any) -> pd.DataFrame:
    if uploaded_file is None:
        raise ValueError("No file provided.")
    file_name = getattr(uploaded_file, "name", "")
    if not str(file_name).lower().endswith(".csv"):
        raise ValueError(f"Invalid file format '{file_name}'. Please upload a .csv file.")
    try:
        df = pd.read_csv(
            uploaded_file,
            na_values=["", "NA", "N/A", "nan", "NaN", "null", "None", "?"],
            keep_default_na=True,
        )
    except Exception as exc:
        raise ValueError(f"Failed to parse CSV file: {exc}") from exc

    if df.empty or len(df) < 10:
        raise ValueError("Dataset must contain at least 10 rows.")
    if df.shape[1] < 2:
        raise ValueError("Dataset must contain at least 2 columns.")
    df.columns = [str(col).strip() for col in df.columns]
    return df


def infer_identifier_columns(df: pd.DataFrame) -> list[str]:
    identifiers: list[str] = []
    n_rows = len(df)
    for col in df.columns:
        if IDENTIFIER_PATTERN.match(col):
            identifiers.append(col)
            continue
        series = df[col].dropna()
        if series.empty:
            continue
        if pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
            if n_rows > 25 and series.nunique() / max(1, len(series)) > 0.85:
                identifiers.append(col)
        elif pd.api.types.is_integer_dtype(series):
            if n_rows > 25 and series.nunique() == len(series) and "id" in col.lower():
                identifiers.append(col)
    return identifiers


def detect_candidate_target_columns(df: pd.DataFrame) -> list[str]:
    identifiers = set(infer_identifier_columns(df))
    candidates: list[str] = []
    for col in df.columns:
        if col in identifiers:
            continue
        series = df[col].dropna()
        n_unique = series.nunique()
        if n_unique < 2 or n_unique > 10:
            continue
        if pd.api.types.is_float_dtype(series):
            if not np.all(np.equal(np.mod(series.to_numpy(), 1), 0)):
                continue
        candidates.append(col)

    candidates.sort(
        key=lambda c: (0 if TARGET_PRIORITY_PATTERN.match(c) else 1, df[c].nunique(dropna=True))
    )
    return candidates


def detect_recommended_target_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in detect_candidate_target_columns(df) if TARGET_PRIORITY_PATTERN.match(c)]


def detect_default_anomaly_class(series: pd.Series) -> str:
    counts = series.dropna().astype(str).value_counts()
    if counts.empty:
        return "Anomaly"
    anomaly_pattern = re.compile(
        r"^(1|anomaly|anomalous|attack|malicious|abnormal|intrusion|fault|yes|true)$",
        re.IGNORECASE,
    )
    for val in counts.index:
        if anomaly_pattern.match(val.strip()):
            return str(val)
    return str(counts.index[-1])


def get_dataset_profile(df: pd.DataFrame) -> pd.DataFrame:
    identifiers = set(infer_identifier_columns(df))
    records = []
    n_rows = len(df)
    for col in df.columns:
        missing = int(df[col].isna().sum())
        role = (
            "Identifier"
            if col in identifiers
            else ("Numeric" if pd.api.types.is_numeric_dtype(df[col]) else "Categorical")
        )
        records.append(
            {
                "Column Name": col,
                "Data Type": str(df[col].dtype),
                "Inferred Role": role,
                "Missing Count": missing,
                "Missing (%)": round((missing / max(1, n_rows)) * 100, 2),
                "Unique Values": int(df[col].nunique(dropna=True)),
            }
        )
    return pd.DataFrame(records)


def build_preprocessor(
    df: pd.DataFrame, excluded_columns: list[str] | None = None
) -> tuple[ColumnTransformer, list[str]]:
    excluded = set(excluded_columns or [])
    candidate_cols = [c for c in df.columns if c not in excluded]
    numeric_cols = [c for c in candidate_cols if pd.api.types.is_numeric_dtype(df[c])]
    categorical_cols = [c for c in candidate_cols if c not in numeric_cols]
    selected_features = numeric_cols + categorical_cols

    if not selected_features:
        raise ValueError("No valid feature columns remain after excluding identifier/target columns.")

    transformers = []
    if numeric_cols:
        num_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("num", num_pipe, numeric_cols))
    if categorical_cols:
        cat_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("cat", cat_pipe, categorical_cols))

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    return preprocessor, selected_features


def run_isolation_forest(
    df: pd.DataFrame,
    contamination: float = 0.10,
    n_estimators: int = 100,
    random_state: int = 42,
    excluded_columns: list[str] | None = None,
) -> dict[str, Any]:
    start = time.perf_counter()
    auto_ids = infer_identifier_columns(df)
    all_excluded = list(dict.fromkeys(auto_ids + (excluded_columns or [])))

    preprocessor, features_used = build_preprocessor(df, excluded_columns=all_excluded)
    X_processed = preprocessor.fit_transform(df[features_used])

    model = IsolationForest(
        n_estimators=n_estimators,
        contamination=float(contamination),
        random_state=random_state,
        n_jobs=-1,
    )
    raw_preds = model.fit_predict(X_processed)
    anomaly_scores = -model.decision_function(X_processed)
    pred_labels = np.where(raw_preds == -1, "Anomaly", "Normal")
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    results_df = df.copy()
    results_df["Predicted_Class"] = pred_labels
    results_df["Anomaly_Score"] = np.round(anomaly_scores, 4)

    normal_count = int(np.sum(pred_labels == "Normal"))
    anomaly_count = int(np.sum(pred_labels == "Anomaly"))
    total_records = len(results_df)

    return {
        "algorithm_key": "isolation_forest",
        "algorithm_name": "Isolation Forest",
        "total_records": total_records,
        "normal_count": normal_count,
        "anomaly_count": anomaly_count,
        "anomaly_percentage": (anomaly_count / max(1, total_records)) * 100.0,
        "execution_time_ms": elapsed_ms,
        "features_used": features_used,
        "excluded_columns": all_excluded,
        "results_df": results_df,
    }


def run_random_forest(
    df: pd.DataFrame,
    target_column: str,
    anomaly_class_value: str,
    test_size: float = 0.25,
    n_estimators: int = 100,
    random_state: int = 42,
    excluded_columns: list[str] | None = None,
) -> dict[str, Any]:
    candidates = detect_candidate_target_columns(df)
    if not target_column or target_column not in candidates:
        raise ValueError(
            "Random Forest requires a labelled dataset with a suitable categorical or binary target column."
        )

    labelled_df = df[df[target_column].notna()].copy()
    if len(labelled_df) < 10 or labelled_df[target_column].nunique() < 2:
        raise ValueError(
            f"Target column '{target_column}' must have at least 10 labelled rows and 2 distinct classes."
        )

    start = time.perf_counter()
    auto_ids = infer_identifier_columns(labelled_df)
    all_excluded = list(dict.fromkeys(auto_ids + [target_column] + (excluded_columns or [])))

    y_binary = (labelled_df[target_column].astype(str) == str(anomaly_class_value)).astype(int)
    X_raw = labelled_df.drop(columns=[target_column])

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_raw,
        y_binary,
        test_size=float(test_size),
        random_state=random_state,
        stratify=y_binary if y_binary.value_counts().min() >= 2 else None,
    )

    preprocessor, features_used = build_preprocessor(X_train_raw, excluded_columns=all_excluded)
    X_train = preprocessor.fit_transform(X_train_raw[features_used])
    X_test = preprocessor.transform(X_test_raw[features_used])

    clf = RandomForestClassifier(
        n_estimators=n_estimators,
        random_state=random_state,
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)

    y_test_pred = clf.predict(X_test)
    y_test_prob = clf.predict_proba(X_test)[:, 1]
    y_train_pred = clf.predict(X_train)
    y_train_prob = clf.predict_proba(X_train)[:, 1]
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    metrics = {
        "accuracy": float(accuracy_score(y_test, y_test_pred)),
        "precision": float(precision_score(y_test, y_test_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_test_pred, zero_division=0)),
        "f1_score": float(f1_score(y_test, y_test_pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_test, y_test_pred, labels=[0, 1]),
    }

    encoded_names = preprocessor.get_feature_names_out()
    col_importance: dict[str, float] = {}
    for enc_name, imp in zip(encoded_names, clf.feature_importances_):
        clean_name = enc_name.split("__", 1)[-1]
        base_col = clean_name
        for orig_col in features_used:
            if clean_name == orig_col or clean_name.startswith(f"{orig_col}_"):
                base_col = orig_col
                break
        col_importance[base_col] = col_importance.get(base_col, 0.0) + float(imp)

    fi_df = (
        pd.DataFrame([{"Feature": k, "Importance": v} for k, v in col_importance.items()])
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )

    results_df = labelled_df.copy()
    results_df["Evaluation_Split"] = "Train"
    results_df.loc[X_test_raw.index, "Evaluation_Split"] = "Test"
    results_df.loc[X_train_raw.index, "Predicted_Class"] = np.where(y_train_pred == 1, "Anomaly", "Normal")
    results_df.loc[X_test_raw.index, "Predicted_Class"] = np.where(y_test_pred == 1, "Anomaly", "Normal")
    results_df.loc[X_train_raw.index, "Anomaly_Score"] = np.round(y_train_prob, 4)
    results_df.loc[X_test_raw.index, "Anomaly_Score"] = np.round(y_test_prob, 4)

    normal_count = int((results_df["Predicted_Class"] == "Normal").sum())
    anomaly_count = int((results_df["Predicted_Class"] == "Anomaly").sum())
    total_records = len(results_df)

    return {
        "algorithm_key": "random_forest",
        "algorithm_name": "Random Forest",
        "total_records": total_records,
        "normal_count": normal_count,
        "anomaly_count": anomaly_count,
        "anomaly_percentage": (anomaly_count / max(1, total_records)) * 100.0,
        "execution_time_ms": elapsed_ms,
        "features_used": features_used,
        "excluded_columns": all_excluded,
        "target_column": target_column,
        "anomaly_class_value": anomaly_class_value,
        "train_count": len(X_train_raw),
        "test_count": len(X_test_raw),
        "test_indices": X_test_raw.index,
        "y_test": y_test,
        "y_test_pred": y_test_pred,
        "metrics": metrics,
        "feature_importance_df": fi_df,
        "results_df": results_df,
    }


def compare_algorithms(
    df: pd.DataFrame,
    contamination: float = 0.10,
    if_estimators: int = 100,
    target_column: str | None = None,
    anomaly_class_value: str | None = None,
    test_size: float = 0.25,
    rf_estimators: int = 100,
    random_state: int = 42,
) -> dict[str, Any]:
    if_excluded = [target_column] if target_column else []
    if_res = run_isolation_forest(
        df,
        contamination=contamination,
        n_estimators=if_estimators,
        random_state=random_state,
        excluded_columns=if_excluded,
    )

    candidates = detect_candidate_target_columns(df)
    if not target_column or target_column not in candidates or not anomaly_class_value:
        return {
            "isolation_forest": if_res,
            "rf_available": False,
            "has_ground_truth": False,
            "reason": (
                "No suitable labelled target column detected. Random Forest requires "
                "labelled records and cannot train without ground-truth labels."
            ),
        }

    rf_res = run_random_forest(
        df,
        target_column=target_column,
        anomaly_class_value=anomaly_class_value,
        test_size=test_size,
        n_estimators=rf_estimators,
        random_state=random_state,
    )

    test_idx = rf_res["test_indices"]
    y_true = rf_res["y_test"].to_numpy()
    if_test_preds = (if_res["results_df"].loc[test_idx, "Predicted_Class"] == "Anomaly").astype(int).to_numpy()
    rf_test_preds = rf_res["y_test_pred"]

    if_test_metrics = {
        "accuracy": float(accuracy_score(y_true, if_test_preds)),
        "precision": float(precision_score(y_true, if_test_preds, zero_division=0)),
        "recall": float(recall_score(y_true, if_test_preds, zero_division=0)),
        "f1_score": float(f1_score(y_true, if_test_preds, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, if_test_preds, labels=[0, 1]),
    }

    both_normal = int(np.sum((if_test_preds == 0) & (rf_test_preds == 0)))
    both_anomaly = int(np.sum((if_test_preds == 1) & (rf_test_preds == 1)))
    only_if = int(np.sum((if_test_preds == 1) & (rf_test_preds == 0)))
    only_rf = int(np.sum((if_test_preds == 0) & (rf_test_preds == 1)))
    total_eval = len(y_true)
    agreement_pct = ((both_normal + both_anomaly) / max(1, total_eval)) * 100.0

    return {
        "isolation_forest": if_res,
        "random_forest": rf_res,
        "rf_available": True,
        "has_ground_truth": True,
        "evaluated_count": total_eval,
        "if_eval_normal": int(np.sum(if_test_preds == 0)),
        "if_eval_anomaly": int(np.sum(if_test_preds == 1)),
        "rf_eval_normal": int(np.sum(rf_test_preds == 0)),
        "rf_eval_anomaly": int(np.sum(rf_test_preds == 1)),
        "if_test_metrics": if_test_metrics,
        "rf_test_metrics": rf_res["metrics"],
        "agreement": {
            "both_normal": both_normal,
            "both_anomaly": both_anomaly,
            "only_if_anomaly": only_if,
            "only_rf_anomaly": only_rf,
            "agreement_pct": agreement_pct,
        },
    }


def plot_class_distribution_pie(normal_count: int, anomaly_count: int, title: str) -> go.Figure:
    fig = px.pie(
        names=["Normal", "Anomaly"],
        values=[normal_count, anomaly_count],
        hole=0.45,
        color=["Normal", "Anomaly"],
        color_discrete_map={"Normal": "#16A34A", "Anomaly": "#DC2626"},
        title=title,
    )
    fig.update_layout(
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(color="#0F172A"),
        margin=dict(t=48, b=16, l=16, r=16),
        height=340,
    )
    return fig


def plot_feature_importance_bar(fi_df: pd.DataFrame, title: str) -> go.Figure:
    top_df = fi_df.head(10).sort_values("Importance", ascending=True)
    fig = px.bar(
        top_df,
        x="Importance",
        y="Feature",
        orientation="h",
        title=title,
        color="Feature",
        color_discrete_sequence=[
            "#2563EB", "#0891B2", "#0D9488", "#16A34A",
            "#4F46E5", "#7C3AED", "#D97706", "#E11D48",
        ],
    )
    fig.update_layout(
        showlegend=False,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(color="#0F172A"),
        margin=dict(t=48, b=24, l=16, r=16),
        height=340,
    )
    return fig


def plot_comparison_counts_bar(if_normal: int, if_anomaly: int, rf_normal: int, rf_anomaly: int) -> go.Figure:
    fig = go.Figure(
        data=[
            go.Bar(name="Isolation Forest", x=["Normal", "Anomaly"], y=[if_normal, if_anomaly], marker_color="#2563EB"),
            go.Bar(name="Random Forest", x=["Normal", "Anomaly"], y=[rf_normal, rf_anomaly], marker_color="#0D9488"),
        ]
    )
    fig.update_layout(
        barmode="group",
        title="Normal vs Anomaly Predictions",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(color="#0F172A"),
        height=360,
        margin=dict(t=48, b=24, l=24, r=24),
    )
    return fig


def plot_metrics_comparison_bar(if_metrics: dict, rf_metrics: dict) -> go.Figure:
    metric_names = ["Accuracy", "Precision", "Recall", "F1-Score"]
    if_vals = [if_metrics["accuracy"] * 100, if_metrics["precision"] * 100, if_metrics["recall"] * 100, if_metrics["f1_score"] * 100]
    rf_vals = [rf_metrics["accuracy"] * 100, rf_metrics["precision"] * 100, rf_metrics["recall"] * 100, rf_metrics["f1_score"] * 100]
    fig = go.Figure(
        data=[
            go.Bar(name="Isolation Forest", x=metric_names, y=if_vals, marker_color="#2563EB"),
            go.Bar(name="Random Forest", x=metric_names, y=rf_vals, marker_color="#7C3AED"),
        ]
    )
    fig.update_layout(
        barmode="group",
        yaxis_title="Score (%)",
        yaxis_range=[0, 105],
        title="Classification Performance Comparison (%)",
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(color="#0F172A"),
        height=360,
        margin=dict(t=48, b=24, l=24, r=24),
    )
    return fig


def plot_confusion_matrix_mpl(cm: np.ndarray, title: str):
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], labels=["Normal", "Anomaly"])
    ax.set_yticks([0, 1], labels=["Normal", "Anomaly"])
    ax.set_xlabel("Predicted Label", color="#0F172A")
    ax.set_ylabel("Actual Label", color="#0F172A")
    ax.set_title(title, fontsize=11, pad=10, color="#0F172A")
    ax.tick_params(colors="#0F172A")
    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.5
    for i in range(2):
        for j in range(2):
            color = "white" if cm[i, j] > thresh else "#0F172A"
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=color, fontsize=12, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.yaxis.set_tick_params(color="#0F172A")
    plt.setp(cbar.ax.get_yticklabels(), color="#0F172A")
    fig.tight_layout()
    return fig


def _running_inside_streamlit() -> bool:
    try:
        from streamlit.runtime import exists
        return bool(exists())
    except Exception:
        return False


def apply_light_theme_css() -> None:
    st.markdown(
        """
        <style>
        .stApp,
        [data-testid="stAppViewContainer"],
        [data-testid="stMain"] {
            background: linear-gradient(160deg, #EEF2FF 0%, #F8FAFC 48%, #ECFEFF 100%) !important;
            color: #0F172A !important;
        }
        [data-testid="stAppViewContainer"] {
            border-top: 5px solid #1D4ED8 !important;
        }
        [data-testid="stAppViewContainer"] p,
        [data-testid="stAppViewContainer"] span,
        [data-testid="stAppViewContainer"] label,
        [data-testid="stAppViewContainer"] li {
            color: #0F172A;
        }
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #1E293B 0%, #0F172A 100%) !important;
            border-right: 2px solid #334155 !important;
            min-width: 240px !important;
        }
        section[data-testid="stSidebar"] * {
            color: #F8FAFC !important;
        }
        section[data-testid="stSidebar"] [data-baseweb="radio"] label {
            background-color: rgba(255, 255, 255, 0.08);
            border: 1px solid rgba(148, 163, 184, 0.35);
            border-radius: 8px;
            padding: 6px 10px;
            margin-bottom: 4px;
        }
        section[data-testid="stSidebar"] [data-baseweb="radio"] label:hover {
            background-color: rgba(59, 130, 246, 0.32);
            border-color: #60A5FA;
        }
        div[data-testid="stMetric"] {
            background: linear-gradient(135deg, #FFFFFF 0%, #F0F9FF 100%) !important;
            border: 1.5px solid #38BDF8 !important;
            border-left: 5px solid #0284C7 !important;
            border-radius: 12px !important;
            padding: 14px 16px !important;
            box-shadow: 0 3px 10px rgba(2, 132, 199, 0.12) !important;
        }
        div[data-testid="stMetric"] label,
        div[data-testid="stMetric"] [data-testid="stMetricLabel"] {
            color: #0369A1 !important;
            font-weight: 700 !important;
        }
        div[data-testid="stMetric"] div[data-testid="stMetricValue"],
        div[data-testid="stMetric"] [data-testid="stMetricValue"] {
            color: #0F172A !important;
            font-weight: 800 !important;
        }
        .main-heading-box {
            background: linear-gradient(90deg, #0F172A 0%, #1E3A8A 50%, #065F46 100%) !important;
            border: 2px solid #38BDF8 !important;
            border-radius: 14px !important;
            padding: 22px 28px !important;
            margin-bottom: 22px !important;
            box-shadow: 0 8px 22px rgba(15, 23, 42, 0.25) !important;
        }
        .main-heading-box,
        .main-heading-box h1,
        .main-heading-box * {
            color: #FFFFFF !important;
        }
        .main-heading-box h1 {
            font-size: 1.7rem !important;
            font-weight: 900 !important;
            line-height: 1.25 !important;
            margin: 0 !important;
            letter-spacing: 0.5px !important;
            text-shadow: 0 2px 6px rgba(0, 0, 0, 0.65) !important;
        }
        h1, h2, h3, h4 {
            color: #1E3A8A !important;
            font-weight: 700 !important;
        }
        div[data-testid="stDataFrame"], div[data-testid="stTable"] {
            background-color: #FFFFFF !important;
            border: 1.5px solid #64748B !important;
            border-radius: 10px !important;
            padding: 4px !important;
            box-shadow: 0 2px 8px rgba(15, 23, 42, 0.08) !important;
        }
        div[data-testid="stDataFrame"] *, div[data-testid="stTable"] * {
            color: #0F172A !important;
        }
        div.stButton > button,
        div[data-testid="stDownloadButton"] > button {
            background: linear-gradient(180deg, #FFFFFF 0%, #EFF6FF 100%) !important;
            border: 1.5px solid #2563EB !important;
            color: #0F172A !important;
            font-weight: 700 !important;
            border-radius: 8px !important;
            box-shadow: 0 2px 6px rgba(37, 99, 235, 0.14) !important;
        }
        div.stButton > button *,
        div[data-testid="stDownloadButton"] > button * {
            color: #0F172A !important;
        }
        div.stButton > button:hover,
        div[data-testid="stDownloadButton"] > button:hover {
            background: #DBEAFE !important;
            color: #0F172A !important;
        }
        div.stButton > button[kind="primary"],
        div[data-testid="stDownloadButton"] > button[kind="primary"] {
            background: linear-gradient(90deg, #1D4ED8 0%, #2563EB 100%) !important;
            border: 1px solid #1E40AF !important;
            color: #FFFFFF !important;
            box-shadow: 0 2px 6px rgba(37, 99, 235, 0.28) !important;
        }
        div.stButton > button[kind="primary"] *,
        div[data-testid="stDownloadButton"] > button[kind="primary"] * {
            color: #FFFFFF !important;
        }
        div.stButton > button[kind="primary"]:hover,
        div[data-testid="stDownloadButton"] > button[kind="primary"]:hover {
            background: linear-gradient(90deg, #1E40AF 0%, #1D4ED8 100%) !important;
            color: #FFFFFF !important;
        }
        div[data-testid="stFileUploader"] {
            background-color: #FFFFFF !important;
            border-radius: 12px !important;
        }
        div[data-testid="stFileUploader"] section,
        div[data-testid="stFileUploader"] [data-testid="stFileUploaderDropzone"] {
            background-color: #FFFFFF !important;
            border: 2px dashed #0284C7 !important;
            border-radius: 12px !important;
            color: #0F172A !important;
        }
        div[data-testid="stFileUploader"] section *,
        div[data-testid="stFileUploader"] [data-testid="stFileUploaderDropzone"] * {
            color: #0F172A !important;
        }
        div[data-testid="stFileUploader"] button,
        div[data-testid="stFileUploader"] [data-testid="stBaseButton-secondary"] {
            background-color: #EFF6FF !important;
            background: #EFF6FF !important;
            color: #0F172A !important;
            border: 1.5px solid #0284C7 !important;
            font-weight: 700 !important;
        }
        div[data-testid="stFileUploader"] button * {
            color: #0F172A !important;
        }
        div[data-testid="stSelectbox"] div[data-baseweb="select"] > div {
            background-color: #FFFFFF !important;
            color: #0F172A !important;
            border-color: #94A3B8 !important;
        }
        div[data-testid="stSelectbox"] div[data-baseweb="select"] * {
            color: #0F172A !important;
        }
        [data-testid="stAlert"],
        [data-testid="stAlertContainer"],
        [data-testid="stNotification"],
        .stAlert,
        div[role="alert"] {
            background-color: #FFFBEB !important;
            background: #FFFBEB !important;
            border: 2px solid #F59E0B !important;
            border-left: 6px solid #D97706 !important;
            border-radius: 10px !important;
            opacity: 1 !important;
            box-shadow: 0 3px 10px rgba(15, 23, 42, 0.12) !important;
        }
        [data-testid="stAlert"] *,
        [data-testid="stAlertContainer"] *,
        [data-testid="stNotification"] *,
        .stAlert *,
        div[role="alert"] * {
            color: #0F172A !important;
            font-weight: 700 !important;
            opacity: 1 !important;
        }
        div[data-baseweb="select"] > div {
            background-color: #FFFFFF !important;
            background: #FFFFFF !important;
            color: #0F172A !important;
            border: 1.5px solid #64748B !important;
        }
        div[data-baseweb="select"] * {
            color: #0F172A !important;
        }
        ul[data-baseweb="menu"], div[data-baseweb="popover"] ul, div[data-baseweb="popover"] li {
            background-color: #FFFFFF !important;
            color: #0F172A !important;
        }
        div[data-testid="stHeader"] {
            background-color: #F8FAFC !important;
            color: #0F172A !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_dashboard() -> None:
    st.set_page_config(
        page_title="ANOMALY DETECTION IN PRIVATE 5G NETWORK USING MACHINE LEARNING",
        page_icon="📡",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    apply_light_theme_css()

    for key, default in {
        "dataset": None,
        "filename": None,
        "selected_algo": "isolation_forest",
        "last_result": None,
        "comparison": None,
        "active_section": "Home",
    }.items():
        if key not in st.session_state:
            st.session_state[key] = default

    with st.sidebar:
        nav_options = [
            "Home",
            "Load Dataset",
            "View Dataset",
            "Algorithm Selection",
            "Results",
            "Algorithm Comparison",
            "About Project",
        ]
        st.session_state["active_section"] = st.radio(
            "Navigation",
            options=nav_options,
            index=nav_options.index(st.session_state["active_section"]),
        )

        st.divider()
        if st.session_state["dataset"] is not None:
            df_side = st.session_state["dataset"]
            st.caption(f"Active File: {st.session_state['filename']}")
            st.caption(f"Shape: {df_side.shape[0]:,} rows x {df_side.shape[1]} cols")
        else:
            st.caption("Active File: None uploaded")

    st.markdown(
        """
        <div class="main-heading-box">
            <h1>ANOMALY DETECTION IN PRIVATE 5G NETWORK USING MACHINE LEARNING</h1>
        </div>
        """,
        unsafe_allow_html=True,
    )

    section = st.session_state["active_section"]

    if section == "Home":
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Loaded Dataset", st.session_state["filename"] or "None")
        with col2:
            df_cur = st.session_state["dataset"]
            st.metric("Records", f"{len(df_cur):,}" if df_cur is not None else "0")
        with col3:
            res_cur = st.session_state["last_result"]
            st.metric("Last Model", res_cur["algorithm_name"] if res_cur else "Not Run")
        with col4:
            st.metric("Anomalies Detected", f"{res_cur['anomaly_count']:,}" if res_cur else "—")

        st.subheader("Quick Actions")
        b1, b2, b3, b4 = st.columns(4)
        if b1.button("LOAD DATASET", use_container_width=True, type="primary"):
            st.session_state["active_section"] = "Load Dataset"
            st.rerun()
        if b2.button("VIEW DATASET", use_container_width=True):
            st.session_state["active_section"] = "View Dataset"
            st.rerun()
        if b3.button("VIEW RESULTS", use_container_width=True):
            st.session_state["active_section"] = "Results"
            st.rerun()
        if b4.button("COMPARE ALGORITHMS", use_container_width=True):
            st.session_state["active_section"] = "Algorithm Comparison"
            st.rerun()

    elif section == "Load Dataset":
        st.header("LOAD DATASET")
        uploaded_file = st.file_uploader("Upload Private 5G Network Traffic Dataset (.csv)", type=["csv"])

        if st.button("LOAD DATASET", type="primary"):
            if uploaded_file is None:
                st.error("Please select a .csv file first using the file uploader above.")
            else:
                try:
                    df = load_csv_dataset(uploaded_file)
                    st.session_state["dataset"] = df
                    st.session_state["filename"] = uploaded_file.name
                    st.session_state["last_result"] = None
                    st.session_state["comparison"] = None
                    st.success(f"Successfully uploaded '{uploaded_file.name}' ({df.shape[0]:,} rows, {df.shape[1]} columns).")
                except ValueError as err:
                    st.error(str(err))

        st.subheader("Sample Private 5G Datasets")
        s1, s2 = st.columns(2)
        sample_labelled = generate_sample_5g_dataframe(labelled=True)
        sample_unlabelled = generate_sample_5g_dataframe(labelled=False)

        with s1:
            if st.button("Load Sample Labelled 5G Dataset", use_container_width=True):
                st.session_state["dataset"] = sample_labelled
                st.session_state["filename"] = "private_5g_traffic_labelled.csv"
                st.session_state["last_result"] = None
                st.session_state["comparison"] = None
                st.success(f"Loaded sample labelled dataset ({len(sample_labelled):,} rows).")
            st.download_button(
                "Download Sample Labelled 5G CSV",
                data=sample_labelled.to_csv(index=False).encode("utf-8"),
                file_name="private_5g_traffic_labelled.csv",
                mime="text/csv",
                use_container_width=True,
            )

        with s2:
            if st.button("Load Sample Unlabelled 5G Dataset", use_container_width=True):
                st.session_state["dataset"] = sample_unlabelled
                st.session_state["filename"] = "private_5g_traffic_unlabelled.csv"
                st.session_state["last_result"] = None
                st.session_state["comparison"] = None
                st.success(f"Loaded sample unlabelled dataset ({len(sample_unlabelled):,} rows).")
            st.download_button(
                "Download Sample Unlabelled 5G CSV",
                data=sample_unlabelled.to_csv(index=False).encode("utf-8"),
                file_name="private_5g_traffic_unlabelled.csv",
                mime="text/csv",
                use_container_width=True,
            )

    elif section == "View Dataset":
        st.header("VIEW DATASET")
        if st.button("VIEW DATASET", type="primary"):
            if st.session_state["dataset"] is None:
                st.warning("No dataset uploaded yet. Please go to Load Dataset first.")

        df = st.session_state["dataset"]
        if df is None:
            st.info("Upload a CSV dataset in the 'Load Dataset' section to inspect its contents.")
        else:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Dataset File", st.session_state["filename"])
            c2.metric("Total Rows", f"{df.shape[0]:,}")
            c3.metric("Total Columns", f"{df.shape[1]:,}")
            c4.metric("Total Missing Cells", f"{int(df.isna().sum().sum()):,}")

            st.subheader("First Five Records")
            st.dataframe(df.head(5), use_container_width=True)

            st.subheader("Column Names, Data Types & Missing Values")
            st.dataframe(get_dataset_profile(df), use_container_width=True)

            st.subheader("Dataset Statistical Summary")
            st.dataframe(df.describe(include="all").transpose(), use_container_width=True)

            st.subheader("Interactive Full Dataset Table")
            st.dataframe(df, use_container_width=True, height=400)

    elif section == "Algorithm Selection":
        st.header("Algorithm Selection")
        df = st.session_state["dataset"]
        if df is None:
            st.warning("No dataset uploaded. Please upload a CSV file in Load Dataset first.")

        col_if, col_rf = st.columns(2)
        with col_if:
            if st.button(
                "Isolation Forest",
                use_container_width=True,
                type="primary" if st.session_state["selected_algo"] == "isolation_forest" else "secondary",
            ):
                st.session_state["selected_algo"] = "isolation_forest"
        with col_rf:
            if st.button(
                "Random Forest",
                use_container_width=True,
                type="primary" if st.session_state["selected_algo"] == "random_forest" else "secondary",
            ):
                st.session_state["selected_algo"] = "random_forest"

        selected = st.session_state["selected_algo"]
        st.divider()

        contamination, n_estimators_if = 0.10, 100
        target_col, anomaly_class, test_size, n_estimators_rf = None, None, 0.25, 100

        if selected == "isolation_forest":
            st.subheader("Isolation Forest Configuration")
            contamination = st.slider("Contamination Rate", 0.01, 0.50, 0.10, 0.01)
            n_estimators_if = st.selectbox("Number of Trees", [50, 100, 150, 200], index=1)
        else:
            st.subheader("Random Forest Configuration")
            if df is not None:
                candidates = detect_candidate_target_columns(df)
                recommended = detect_recommended_target_columns(df)
                if not recommended:
                    st.error(
                        "Labelled data is required for Random Forest. No standard target label "
                        "column (e.g., label, anomaly, class, target) was detected in the uploaded CSV."
                    )
                if candidates:
                    select_options = ["-- Select Label Column --"] + candidates
                    default_opt_idx = select_options.index(recommended[0]) if recommended else 0
                    chosen_col = st.selectbox("Target Label Column", select_options, index=default_opt_idx)
                    if chosen_col != "-- Select Label Column --":
                        target_col = chosen_col
                        unique_classes = [str(v) for v in df[target_col].dropna().unique()]
                        default_anom = detect_default_anomaly_class(df[target_col])
                        default_idx = unique_classes.index(default_anom) if default_anom in unique_classes else 0
                        anomaly_class = st.selectbox("Positive (Anomaly) Class Value", unique_classes, index=default_idx)
                        test_size = st.slider("Test Split Ratio", 0.15, 0.40, 0.25, 0.05)
                        n_estimators_rf = st.selectbox("Number of Trees", [50, 100, 150], index=1)

        b_apply, b_res, b_comp = st.columns(3)
        algo_label = "Isolation Forest" if selected == "isolation_forest" else "Random Forest"
        if b_apply.button("APPLY ALGORITHM", type="primary", use_container_width=True):
            if df is None:
                st.error("Cannot apply algorithm: No CSV dataset has been uploaded.")
            else:
                with st.spinner(f"Executing {algo_label}..."):
                    try:
                        if selected == "isolation_forest":
                            res = run_isolation_forest(df, contamination=contamination, n_estimators=n_estimators_if)
                        else:
                            if not target_col or not anomaly_class:
                                raise ValueError("Labelled data is required for Random Forest. No valid target label column selected.")
                            res = run_random_forest(df, target_column=target_col, anomaly_class_value=anomaly_class, test_size=test_size, n_estimators=n_estimators_rf)
                        st.session_state["last_result"] = res
                        st.success(f"{res['algorithm_name']} completed in {res['execution_time_ms']:.1f} ms. Detected {res['anomaly_count']:,} anomalies ({res['anomaly_percentage']:.2f}%).")
                    except ValueError as err:
                        st.error(str(err))

        if b_res.button("VIEW RESULTS", use_container_width=True):
            st.session_state["active_section"] = "Results"
            st.rerun()
        if b_comp.button("COMPARE ALGORITHMS", use_container_width=True):
            st.session_state["active_section"] = "Algorithm Comparison"
            st.rerun()

    elif section == "Results":
        st.header("VIEW RESULTS")
        res = st.session_state["last_result"]
        if res is None:
            st.info("No results generated yet. Select an algorithm and click APPLY ALGORITHM.")
        else:
            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("Total Records", f"{res['total_records']:,}")
            c2.metric("Normal Records", f"{res['normal_count']:,}")
            c3.metric("Anomalous Records", f"{res['anomaly_count']:,}")
            c4.metric("Anomaly (%)", f"{res['anomaly_percentage']:.2f}%")
            c5.metric("Execution Time", f"{res['execution_time_ms']:.1f} ms")

            ch1, ch2 = st.columns(2)
            with ch1:
                st.plotly_chart(plot_class_distribution_pie(res["normal_count"], res["anomaly_count"], f"{res['algorithm_name']} Distribution"), use_container_width=True)
            with ch2:
                if res["algorithm_key"] == "random_forest":
                    st.plotly_chart(plot_feature_importance_bar(res["feature_importance_df"], "Random Forest Feature Importance"), use_container_width=True)
                else:
                    fig_hist = px.histogram(res["results_df"], x="Anomaly_Score", color="Predicted_Class", color_discrete_map={"Normal": "#16A34A", "Anomaly": "#DC2626"}, title="Isolation Forest Anomaly Score Distribution")
                    fig_hist.update_layout(paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF", font=dict(color="#0F172A"))
                    st.plotly_chart(fig_hist, use_container_width=True)

            if res["algorithm_key"] == "random_forest":
                m = res["metrics"]
                st.subheader(f"Held-Out Test Split Metrics ({res['test_count']} records)")
                mc1, mc2, mc3, mc4 = st.columns(4)
                mc1.metric("Accuracy", f"{m['accuracy'] * 100:.2f}%")
                mc2.metric("Precision", f"{m['precision'] * 100:.2f}%")
                mc3.metric("Recall", f"{m['recall'] * 100:.2f}%")
                mc4.metric("F1-Score", f"{m['f1_score'] * 100:.2f}%")
                st.pyplot(plot_confusion_matrix_mpl(m["confusion_matrix"], "Random Forest Confusion Matrix"))

            st.subheader("Interactive Results Table")
            filter_opt = st.radio("Filter Class", ["All", "Normal", "Anomaly"], horizontal=True)
            out_df = res["results_df"]
            if filter_opt != "All":
                out_df = out_df[out_df["Predicted_Class"] == filter_opt]

            st.dataframe(out_df, use_container_width=True, height=380)
            st.download_button(
                "Download Results CSV",
                data=res["results_df"].to_csv(index=False).encode("utf-8"),
                file_name=f"5g_anomaly_results_{res['algorithm_key']}.csv",
                mime="text/csv",
                type="primary",
            )

    elif section == "Algorithm Comparison":
        st.header("COMPARE ALGORITHMS")
        df = st.session_state["dataset"]
        if df is None:
            st.warning("Upload a CSV dataset first to compare Isolation Forest and Random Forest.")
        else:
            candidates = detect_candidate_target_columns(df)
            recommended = detect_recommended_target_columns(df)
            c1, c2 = st.columns(2)
            contamination_cmp = c1.slider("Isolation Forest Contamination", 0.01, 0.50, 0.10, 0.01)
            cmp_options = ["None (Unlabelled)"] + candidates
            cmp_default_idx = cmp_options.index(recommended[0]) if recommended else 0
            target_cmp = c2.selectbox("Label Column (for Random Forest & Ground-Truth Metrics)", options=cmp_options, index=cmp_default_idx)

            selected_target = None if target_cmp == "None (Unlabelled)" else target_cmp
            anom_val = detect_default_anomaly_class(df[selected_target]) if selected_target is not None else None

            if st.button("COMPARE ALGORITHMS", type="primary"):
                with st.spinner("Running Isolation Forest and Random Forest..."):
                    st.session_state["comparison"] = compare_algorithms(df, contamination=contamination_cmp, target_column=selected_target, anomaly_class_value=anom_val)

            comp = st.session_state["comparison"]
            if comp is not None:
                if not comp["rf_available"]:
                    st.warning(comp["reason"])
                    if_res = comp["isolation_forest"]
                    st.table(pd.DataFrame([{"Algorithm": "Isolation Forest", "Normal": if_res["normal_count"], "Anomalies": if_res["anomaly_count"], "Anomaly (%)": f"{if_res['anomaly_percentage']:.2f}%", "Execution Time (ms)": f"{if_res['execution_time_ms']:.1f}"}]))
                    st.plotly_chart(plot_class_distribution_pie(if_res["normal_count"], if_res["anomaly_count"], "Isolation Forest Distribution"), use_container_width=True)
                else:
                    if_res, rf_res, ag = comp["isolation_forest"], comp["random_forest"], comp["agreement"]
                    summary_rows = [
                        {"Metric": "Evaluated Test Records", "Isolation Forest": comp["evaluated_count"], "Random Forest": comp["evaluated_count"]},
                        {"Metric": "Normal Records", "Isolation Forest": comp["if_eval_normal"], "Random Forest": comp["rf_eval_normal"]},
                        {"Metric": "Anomalies Detected", "Isolation Forest": comp["if_eval_anomaly"], "Random Forest": comp["rf_eval_anomaly"]},
                        {"Metric": "Execution Time (ms)", "Isolation Forest": f"{if_res['execution_time_ms']:.1f}", "Random Forest": f"{rf_res['execution_time_ms']:.1f}"},
                        {"Metric": "Accuracy", "Isolation Forest": f"{comp['if_test_metrics']['accuracy']*100:.2f}%", "Random Forest": f"{comp['rf_test_metrics']['accuracy']*100:.2f}%"},
                        {"Metric": "Precision", "Isolation Forest": f"{comp['if_test_metrics']['precision']*100:.2f}%", "Random Forest": f"{comp['rf_test_metrics']['precision']*100:.2f}%"},
                        {"Metric": "Recall", "Isolation Forest": f"{comp['if_test_metrics']['recall']*100:.2f}%", "Random Forest": f"{comp['rf_test_metrics']['recall']*100:.2f}%"},
                        {"Metric": "F1-Score", "Isolation Forest": f"{comp['if_test_metrics']['f1_score']*100:.2f}%", "Random Forest": f"{comp['rf_test_metrics']['f1_score']*100:.2f}%"},
                    ]
                    st.table(pd.DataFrame(summary_rows))
                    st.subheader(f"Prediction Agreement Rate: {ag['agreement_pct']:.1f}%")
                    g1, g2 = st.columns(2)
                    g1.plotly_chart(plot_comparison_counts_bar(comp["if_eval_normal"], comp["if_eval_anomaly"], comp["rf_eval_normal"], comp["rf_eval_anomaly"]), use_container_width=True)
                    g2.plotly_chart(plot_metrics_comparison_bar(comp["if_test_metrics"], comp["rf_test_metrics"]), use_container_width=True)

                    g3, g4 = st.columns(2)
                    g3.plotly_chart(plot_feature_importance_bar(rf_res["feature_importance_df"], "Random Forest Feature Importance"), use_container_width=True)
                    fig_agree = px.pie(
                        names=["Both Normal", "Both Anomaly", "Only Isolation Forest Anomaly", "Only Random Forest Anomaly"],
                        values=[ag["both_normal"], ag["both_anomaly"], ag["only_if_anomaly"], ag["only_rf_anomaly"]],
                        hole=0.45,
                        color_discrete_sequence=["#16A34A", "#2563EB", "#D97706", "#7C3AED"],
                        title="Agreement vs Disagreement Breakdown",
                    )
                    fig_agree.update_layout(paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF", font=dict(color="#0F172A"))
                    g4.plotly_chart(fig_agree, use_container_width=True)

                    cm1, cm2 = st.columns(2)
                    cm1.pyplot(plot_confusion_matrix_mpl(comp["if_test_metrics"]["confusion_matrix"], "Isolation Forest Confusion Matrix"))
                    cm2.pyplot(plot_confusion_matrix_mpl(comp["rf_test_metrics"]["confusion_matrix"], "Random Forest Confusion Matrix"))

    else:
        st.header("About Project")
        st.markdown(
            """
            # ANOMALY DETECTION IN PRIVATE 5G NETWORK USING MACHINE LEARNING

            - **Isolation Forest**: Unsupervised anomaly detector based on random binary partitioning.
            - **Random Forest**: Supervised ensemble classifier using Gini impurity reduction and leak-free train/test splitting.
            """
        )


if __name__ == "__main__":
    if _running_inside_streamlit():
        render_dashboard()
    else:
        from streamlit.web import cli as stcli

        sys.argv = [
            "streamlit",
            "run",
            os.path.abspath(__file__),
            "--server.headless=false",
            "--browser.gatherUsageStats=false",
        ]
        raise SystemExit(stcli.main() or 0)
else:
    render_dashboard()
