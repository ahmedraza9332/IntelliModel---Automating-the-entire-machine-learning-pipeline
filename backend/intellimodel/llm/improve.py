"""
Improvement feasibility, steps generation, and metric comparison.

Ports improvement_steps_generator's deterministic ceiling checks and the
LLM improvement-advisor prompt, adapted to ``DatasetProfile`` / ``ModelMetrics``.
"""
from __future__ import annotations

import json
from typing import Dict, List, Optional

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from ..config import create_chat_llm, TEMPERATURE_RECOMMEND
from ..schemas import (
    DatasetProfile,
    HIGHER_IS_BETTER,
    ModelMetrics,
    TASK_METRIC_KEYS,
    TaskType,
)

MIN_IMPROVEMENT_THRESHOLD = 0.01  # 1% relative change is "meaningful"


def check_feasibility(profile: DatasetProfile, metrics: ModelMetrics, task_type: TaskType) -> dict:
    """Return {feasible, reasons, warnings}. ``feasible=False`` only when improvement is truly pointless.

    Hard blockers (reasons → feasible=False):
      - Dataset too small to tune reliably (< 500 rows)
      - Model already near-perfect on its primary metric

    Everything else (weak correlations, missing values, skew, imbalance) goes to
    *warnings* only — these are informational context for the improvement prompt,
    not reasons to skip tuning entirely. Tree-based models in particular handle
    weak linear correlations and missing values well via non-linear splits.
    """
    report = profile.raw or {}
    reasons: List[str] = []
    warnings: List[str] = []

    # ── Hard blocker: dataset too small ───────────────────────────────────────
    rows = report.get("dataset_overview", {}).get("rows")
    if rows is not None and rows < 500:
        reasons.append(f"The dataset is too small ({rows} rows) for reliable improvement.")

    # ── Informational warnings (never block tuning) ───────────────────────────
    corr = report.get("top_correlated_with_target", {})
    if corr:
        max_corr = max((abs(v) for v in corr.values() if isinstance(v, (int, float))), default=0.0)
        if max_corr < 0.2:
            warnings.append(
                f"Weak linear feature-target correlation (max |r|={round(max_corr, 3)}). "
                "Tree-based models can still improve via non-linear splits and hyperparameter tuning."
            )
        elif max_corr < 0.4:
            warnings.append(f"Moderate feature-target correlation (max |r|={round(max_corr, 3)}); tuning should help.")

    high_missing = [c for c, info in report.get("columns", {}).items()
                    if isinstance(info, dict) and info.get("missing_percent", 0) > 0.3]
    if high_missing:
        warnings.append(
            f"Columns {high_missing} have >30% missing values after preprocessing. "
            "Consider dropping them or using an imputation-aware estimator."
        )

    ta = report.get("target_analysis", {})
    skew = ta.get("skew")
    if skew is not None and abs(skew) > 2:
        warnings.append(
            f"Target is highly skewed (skew={round(skew, 3)}). "
            "A log/sqrt transform on the target before training could significantly reduce RMSE and MAPE."
        )

    imbalance = ta.get("class_imbalance_ratio")
    if imbalance is not None:
        try:
            if float(imbalance) > 0.85:
                warnings.append(
                    f"Severe class imbalance (dominant class={round(float(imbalance)*100, 1)}%). "
                    "Use class_weight='balanced' or SMOTE to improve minority-class recall."
                )
        except (TypeError, ValueError):
            pass

    # ── Hard blocker: already near-perfect ────────────────────────────────────
    if task_type == TaskType.regression and metrics.r2 is not None:
        if metrics.r2 >= 0.97:
            reasons.append(f"Model already achieves R²={round(metrics.r2, 4)} (near-perfect; no meaningful headroom).")
        elif metrics.r2 >= 0.92:
            warnings.append(f"R²={round(metrics.r2, 4)} already very high; only marginal gains expected from tuning.")

    if task_type == TaskType.classification:
        for label, val in (("F1", metrics.f1), ("Accuracy", metrics.accuracy)):
            if val is None:
                continue
            if val >= 0.97:
                reasons.append(f"Model already achieves {label}={round(val, 4)} (near-perfect; no meaningful headroom).")
            elif val >= 0.93:
                warnings.append(f"{label}={round(val, 4)} already very high; only marginal gains expected.")

    if task_type == TaskType.forecasting and metrics.mape is not None:
        if metrics.mape < 3.0:
            reasons.append(f"Model already achieves MAPE={round(metrics.mape, 2)}% (excellent; no meaningful headroom).")
        elif metrics.mape < 8.0:
            warnings.append(f"MAPE={round(metrics.mape, 2)}% already low; marginal gains only.")

    return {"feasible": len(reasons) == 0, "reasons": reasons, "warnings": warnings}


def compare_metrics(baseline: ModelMetrics, improved: ModelMetrics, task_type: TaskType) -> dict:
    """Task-aware comparison; returns {improved, regressed, mixed, no_change, delta}."""
    keys = TASK_METRIC_KEYS.get(task_type, TASK_METRIC_KEYS[TaskType.regression])
    base = baseline.model_dump()
    imp = improved.model_dump()
    delta: Dict[str, float] = {}
    improved_count = regressed_count = 0

    for key in keys:
        b, n = base.get(key), imp.get(key)
        if not isinstance(b, (int, float)) or not isinstance(n, (int, float)):
            continue
        diff = n - b
        delta[key] = round(diff, 6)
        relative = abs(diff) / abs(b) if b else abs(diff)
        if relative < MIN_IMPROVEMENT_THRESHOLD:
            continue
        higher_better = key in HIGHER_IS_BETTER
        is_improvement = (diff > 0) if higher_better else (diff < 0)
        if is_improvement:
            improved_count += 1
        else:
            regressed_count += 1

    total = improved_count + regressed_count
    return {
        "improved": improved_count > 0 and regressed_count == 0,
        "regressed": regressed_count > 0 and improved_count == 0,
        "mixed": improved_count > 0 and regressed_count > 0,
        "no_change": total == 0,
        "delta": delta,
    }


_STEPS_TEMPLATE = """
You are a precise ML code advisor. Your job is to improve held-out validation
metrics via hyperparameter tuning for the SAME model type.

- Model Name: {model_name}
- Baseline validation metrics (20% held-out): {metrics}
- Task type: {task_type}
- Warnings from feasibility check: {warnings}
- Validation code:
{validation_code}
- Dataset report:
{dataset_report}
- Dataset context:
{dataset_context}

PRIMARY GOAL — Hyperparameter tuning (always do this):
  Use RandomizedSearchCV or GridSearchCV on the SAME model. Try at least 3-5
  parameter combinations. Use 5-fold CV. Common parameters to tune:
  - Tree models: n_estimators, max_depth, min_samples_leaf, max_features
  - Gradient boosting: learning_rate, n_estimators, subsample, max_depth
  - SVM: C, gamma, kernel
  - Linear: alpha, l1_ratio

SECONDARY — Address warnings from feasibility check:
  If warnings mention target skew → add np.log1p(y) transform (and np.expm1 on predictions).
  If warnings mention class imbalance → add class_weight='balanced'.
  If warnings mention high missing columns → drop those specific columns before fitting.
  If warnings mention weak correlation → increase model complexity slightly (more trees, deeper).

STRICT RULES:
  - Do NOT change the model type (e.g. Random Forest stays Random Forest).
  - Do NOT add new data sources or external features.
  - Every step must plausibly improve HELD-OUT metrics, not just training fit.
  - Keep it simple: prefer fewer, high-confidence changes over many speculative ones.
  - Regression goal: reduce MAE/RMSE, raise R².
  - Classification goal: raise F1/ROC-AUC.
  - Forecasting goal: reduce MAE/RMSE/MAPE.

Return a concise NUMBERED list of steps only (max 5 steps).
"""


def get_improvement_steps(
    model_name: str,
    metrics: ModelMetrics,
    validation_code: str,
    profile: DatasetProfile,
    dataset_context: str,
    task_type: TaskType,
    *,
    model: Optional[str] = None,
    warnings: Optional[List[str]] = None,
) -> str:
    llm = create_chat_llm(temperature=TEMPERATURE_RECOMMEND, **({"model": model} if model else {}))
    prompt = ChatPromptTemplate.from_template(_STEPS_TEMPLATE)
    chain = prompt | llm | StrOutputParser()
    warnings_text = "\n".join(f"- {w}" for w in (warnings or [])) or "None"
    return chain.invoke({
        "model_name": model_name,
        "metrics": json.dumps(metrics.model_dump(exclude_none=True), indent=2),
        "task_type": task_type.value,
        "warnings": warnings_text,
        "validation_code": validation_code,
        "dataset_report": json.dumps(profile.raw, indent=2, default=str),
        "dataset_context": dataset_context or "(none)",
    })
