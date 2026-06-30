"""
Dataset profiling — pure pandas, no LLM, no raw rows leave the process.

Ports ``report_generator.generate_compact_report`` into the new package and
adds deterministic ID-column detection and task-type inference, returning a
typed :class:`DatasetProfile`.
"""
from __future__ import annotations

from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
from pandas.api import types as pdt

from .schemas import DatasetProfile, TaskType


def read_csv_resilient(path: str | Path) -> pd.DataFrame:
    """Read a CSV trying UTF-8 then latin-1 (mirrors the rest of the pipeline)."""
    try:
        return pd.read_csv(path, encoding="utf-8")
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="latin-1")


def detect_id_columns(df: pd.DataFrame, target: str) -> List[str]:
    """Columns that look like identifiers (name hint or fully unique numeric)."""
    n = len(df)
    ids: List[str] = []
    for col in df.columns:
        if col == target:
            continue
        name = col.lower()
        if any(tok in name for tok in ("id", "index", "uuid", "guid")):
            ids.append(col)
            continue
        c = df[col]
        if pdt.is_numeric_dtype(c) and n > 0 and c.nunique(dropna=True) == n:
            ids.append(col)
    return ids


def generate_compact_report(df: pd.DataFrame, target: str) -> dict:
    """Compact EDA report safe to send to an LLM (no raw rows)."""
    report: dict = {}
    n_rows, n_cols = df.shape
    report["dataset_overview"] = {
        "rows": int(n_rows),
        "columns": int(n_cols),
        "target_column": target,
        "target_type": str(df[target].dtype),
        "dataset_size_flag": "small" if n_rows < 1000 else "medium" if n_rows < 10000 else "large",
    }

    tgt = df[target]
    flags: List[str] = []
    if tgt.dtype == "object" or tgt.dtype.name == "category":
        vc = tgt.value_counts(normalize=True).round(3).to_dict()
        imbalance = max(vc.values()) if len(vc) > 1 else 1.0
        report["target_analysis"] = {
            "type": "categorical",
            "unique_classes": int(tgt.nunique()),
            "top_classes": dict(list(vc.items())[:5]),
            "class_imbalance_ratio": imbalance,
            "missing_percent": float(tgt.isna().mean().round(3)),
        }
        if imbalance > 0.7:
            flags.append("target_imbalanced")
    else:
        skew = float(tgt.skew().round(3)) if tgt.count() else 0.0
        report["target_analysis"] = {
            "type": "numeric",
            "min": float(tgt.min()), "max": float(tgt.max()),
            "mean": float(tgt.mean()), "std": float(tgt.std()),
            "missing_percent": float(tgt.isna().mean().round(3)),
            "skew": skew,
        }
        if abs(skew) > 1:
            flags.append("target_skewed")

    col_summary: dict = {}
    numeric_skewed: List[str] = []
    numeric_outliers: List[str] = []
    cat_features: List[str] = []
    for col in df.columns:
        if col == target:
            continue
        c = df[col]
        info = {"dtype": str(c.dtype), "missing_percent": float(c.isna().mean().round(3))}
        if pdt.is_bool_dtype(c):
            info.update({"unique_values": int(c.nunique()),
                         "top_categories": c.value_counts(normalize=True).round(3).head(3).to_dict()})
            cat_features.append(col)
        elif pdt.is_numeric_dtype(c):
            if c.count():
                q1, q3 = c.quantile(0.25), c.quantile(0.75)
                iqr = q3 - q1
                outlier_frac = float(((c < q1 - 1.5 * iqr) | (c > q3 + 1.5 * iqr)).mean().round(3))
                skew_val = float(c.skew().round(3))
                info.update({"mean": float(c.mean()), "std": float(c.std()),
                             "skew": skew_val, "outlier_fraction": outlier_frac})
                if abs(skew_val) > 1:
                    numeric_skewed.append(col)
                if outlier_frac > 0.05:
                    numeric_outliers.append(col)
        elif c.dtype == "object" or c.dtype.name == "category":
            info.update({"unique_values": int(c.nunique()),
                         "top_categories": c.value_counts(normalize=True).round(3).head(3).to_dict()})
            cat_features.append(col)
        elif pdt.is_datetime64_any_dtype(c):
            info.update({"min_date": str(c.min()) if c.count() else None,
                         "max_date": str(c.max()) if c.count() else None})
        col_summary[col] = info
    report["columns"] = col_summary

    corr: dict = {}
    for col in df.select_dtypes(include=[np.number]).columns:
        if col == target:
            continue
        try:
            corr[col] = float(df[[col, target]].corr().iloc[0, 1])
        except Exception:
            pass
    if corr:
        corr = dict(sorted(corr.items(), key=lambda x: abs(x[1]), reverse=True)[:5])
    report["top_correlated_with_target"] = corr

    issues: List[str] = []
    high_missing = df.columns[df.isna().mean() > 0.3].tolist()
    if high_missing:
        issues.append(f"Columns with very high missing values: {high_missing}")
        flags.append("high_missing_columns")
    high_card = [c for c in cat_features if df[c].nunique() > 30]
    if high_card:
        issues.append(f"High-cardinality categorical columns: {high_card}")
        flags.append("high_cardinality_categorical")
    if numeric_skewed:
        issues.append(f"Highly skewed numeric columns: {numeric_skewed}")
        flags.append("numeric_skewed_features")
    if numeric_outliers:
        issues.append(f"Numeric columns with high outlier fraction: {numeric_outliers}")
        flags.append("numeric_outlier_features")
    if len(cat_features) / max(1, n_cols - 1) > 0.5:
        flags.append("many_categorical_features")

    report["high_level_flags"] = issues
    report["llm_flags"] = flags
    report["id_columns"] = detect_id_columns(df, target)
    return report


def infer_task_type(df: pd.DataFrame, target: str, report: dict) -> TaskType:
    """Infer regression vs classification from the target.

    Forecasting is not auto-detected here (too ambiguous from schema alone) —
    it is set from the dataset context / clarification answers when relevant.
    """
    ta = report.get("target_analysis", {})
    if ta.get("type") == "categorical":
        return TaskType.classification
    tgt = df[target]
    if pdt.is_integer_dtype(tgt) and tgt.nunique(dropna=True) <= 20:
        return TaskType.classification
    return TaskType.regression


def build_profile(dataset_path: str | Path, target: str) -> DatasetProfile:
    """Profile a CSV into a typed :class:`DatasetProfile`."""
    df = read_csv_resilient(dataset_path)
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found in {dataset_path}")
    report = generate_compact_report(df, target)
    task_type = infer_task_type(df, target, report)
    report["task_type"] = task_type.value  # keep legacy key for downstream prompts
    overview = report["dataset_overview"]
    return DatasetProfile(
        rows=overview["rows"],
        columns=overview["columns"],
        target_column=target,
        target_type=overview["target_type"],
        inferred_task_type=task_type,
        llm_flags=report.get("llm_flags", []),
        high_level_flags=report.get("high_level_flags", []),
        raw=report,
    )
