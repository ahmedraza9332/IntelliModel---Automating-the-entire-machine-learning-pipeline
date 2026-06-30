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
    """Return {feasible, reasons, warnings}. ``feasible=False`` => already-good / capped."""
    report = profile.raw or {}
    reasons: List[str] = []
    warnings: List[str] = []

    rows = report.get("dataset_overview", {}).get("rows")
    if rows is not None and rows < 500:
        reasons.append(f"The dataset is too small ({rows} rows) for reliable improvement.")

    corr = report.get("top_correlated_with_target", {})
    if corr:
        max_corr = max((abs(v) for v in corr.values() if isinstance(v, (int, float))), default=0.0)
        if max_corr < 0.2:
            reasons.append(f"All features weakly correlate with the target (max |r|={round(max_corr,3)}).")
        elif max_corr < 0.4:
            warnings.append(f"Low feature-target correlation (max |r|={round(max_corr,3)}); limited upside.")

    high_missing = [c for c, info in report.get("columns", {}).items()
                    if isinstance(info, dict) and info.get("missing_percent", 0) > 0.3]
    if high_missing:
        reasons.append(f"Columns {high_missing} have >30% missing values.")

    ta = report.get("target_analysis", {})
    skew = ta.get("skew")
    if skew is not None and abs(skew) > 2 and "target_skewed" in report.get("llm_flags", []):
        warnings.append(f"Target highly skewed (skew={round(skew,3)}); a target transform would help.")

    # Already-excellent ceilings (task-aware).
    if task_type == TaskType.regression and metrics.r2 is not None:
        if metrics.r2 >= 0.97:
            reasons.append(f"Model already achieves R²={round(metrics.r2,4)} (near-perfect).")
        elif metrics.r2 >= 0.92:
            warnings.append(f"R²={round(metrics.r2,4)} already very high; marginal gains only.")
    if task_type == TaskType.classification:
        for label, val in (("F1", metrics.f1), ("Accuracy", metrics.accuracy)):
            if val is None:
                continue
            if val >= 0.97:
                reasons.append(f"Model already achieves {label}={round(val,4)} (near-perfect).")
            elif val >= 0.93:
                warnings.append(f"{label}={round(val,4)} already very high; marginal gains only.")
    if task_type == TaskType.forecasting and metrics.mape is not None:
        if metrics.mape < 3.0:
            reasons.append(f"Model already achieves MAPE={round(metrics.mape,2)}% (excellent).")
        elif metrics.mape < 8.0:
            warnings.append(f"MAPE={round(metrics.mape,2)}% already low; marginal gains only.")

    imbalance = ta.get("class_imbalance_ratio")
    if imbalance is not None:
        try:
            if float(imbalance) > 0.85:
                warnings.append(f"Severe class imbalance (dominant={round(float(imbalance)*100,1)}%).")
        except (TypeError, ValueError):
            pass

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
You are a precise ML code advisor. Recommend improvements to enhance the
held-out validation metrics for the given model, based strictly on the inputs.

- Model Name: {model_name}
- Baseline validation metrics (20% held-out): {metrics}
- Task type: {task_type}
- Validation code:
{validation_code}
- Dataset report:
{dataset_report}
- Dataset context:
{dataset_context}

RULES:
- Only actionable steps (feature engineering, hyperparameter tuning within the
  same model type, cross-validation, class_weight/SMOTE for imbalance).
- Every step must plausibly improve HELD-OUT metrics, not just training fit.
- Do NOT change the model type. Do NOT increase complexity if rows < 1000.
- Regression: reduce MAE/RMSE, raise R2. Classification: focus on F1/ROC-AUC.
  Forecasting: reduce MAE/RMSE/MAPE.
Return a concise NUMBERED list of steps only.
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
) -> str:
    llm = create_chat_llm(temperature=TEMPERATURE_RECOMMEND, **({"model": model} if model else {}))
    prompt = ChatPromptTemplate.from_template(_STEPS_TEMPLATE)
    chain = prompt | llm | StrOutputParser()
    return chain.invoke({
        "model_name": model_name,
        "metrics": json.dumps(metrics.model_dump(exclude_none=True), indent=2),
        "task_type": task_type.value,
        "validation_code": validation_code,
        "dataset_report": json.dumps(profile.raw, indent=2, default=str),
        "dataset_context": dataset_context or "(none)",
    })
