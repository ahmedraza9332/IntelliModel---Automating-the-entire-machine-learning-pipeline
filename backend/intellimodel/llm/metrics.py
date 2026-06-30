"""
Metrics emission + parsing.

The legacy pipeline told the LLM to ``print("MAE: <value>")`` and then scraped
stdout with per-label regexes — silently storing partial/empty results when a
label was missing or formatted differently.

The new contract: generated validation/training scripts print ONE
machine-readable line::

    INTELLIMODEL_METRICS_JSON: {"r2": 0.91, "rmse": 12.3, ...}

``parse_metrics`` reads that line and validates it into ``ModelMetrics``. A
regex fallback is kept only so that older generated scripts still parse.
"""
from __future__ import annotations

import json
import re
from typing import Optional

from ..schemas import ModelMetrics, TaskType, TASK_METRIC_KEYS

METRICS_MARKER = "INTELLIMODEL_METRICS_JSON:"

# Canonical metric label -> ModelMetrics field name (lower-case canonical keys).
_CANON = {
    "mae": "mae", "mse": "mse", "rmse": "rmse", "r2": "r2", "mape": "mape",
    "accuracy": "accuracy", "precision": "precision", "recall": "recall",
    "f1": "f1", "roc_auc": "roc_auc",
    "train_mae": "train_mae", "train_r2": "train_r2", "train_accuracy": "train_accuracy",
    "overfitting_detected": "overfitting_detected",
}

_LEGACY_PATTERNS = {
    "mae": r"\bMAE\s*[:\s]+([0-9eE+\-.]+)",
    "mse": r"\bMSE\s*[:\s]+([0-9eE+\-.]+)",
    "rmse": r"\bRMSE\s*[:\s]+([0-9eE+\-.]+)",
    "r2": r"\bR2\s*[:\s]+([0-9eE+\-.]+)",
    "mape": r"\bMAPE\s*[:\s]+([0-9eE+\-.]+)",
    "accuracy": r"\bAccuracy\s*[:\s]+([0-9eE+\-.]+)",
    "precision": r"\bPrecision\s*[:\s]+([0-9eE+\-.]+)",
    "recall": r"\bRecall\s*[:\s]+([0-9eE+\-.]+)",
    "f1": r"\bF1\s*[:\s]+([0-9eE+\-.]+)",
    "roc_auc": r"\bROC_AUC\s*[:\s]+([0-9eE+\-.]+)",
}


def metrics_emit_instructions(task_type: TaskType | str) -> str:
    """Return prompt text instructing generated code to emit the metrics line.

    Injected into validation/training code-generation prompts so the script
    prints exactly the JSON line ``parse_metrics`` expects.
    """
    tt = TaskType(task_type) if not isinstance(task_type, TaskType) else task_type
    keys = TASK_METRIC_KEYS.get(tt, [])
    keys_with_train = keys + ["train_" + keys[0]] if keys else []
    return (
        "After evaluating on the held-out split, compute these metrics: "
        f"{', '.join(keys)} (plus train-set counterparts where sensible to detect "
        "overfitting). Then print EXACTLY ONE line, nothing else on it:\n"
        f'  print("{METRICS_MARKER} " + json.dumps(metrics_dict))\n'
        "where metrics_dict is a flat dict with lower-case keys "
        f"({', '.join(keys_with_train)}, overfitting_detected). "
        "Use `import json` at the top. Do not wrap values in strings."
    )


def _coerce(value) -> Optional[float | bool]:
    if isinstance(value, bool):
        return value
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def parse_metrics(stdout: str, task_type: TaskType | str | None = None) -> ModelMetrics:
    """Parse metrics from script stdout. Prefers the JSON marker line.

    Returns a ``ModelMetrics`` (possibly empty if nothing parseable was found).
    """
    if not stdout:
        return ModelMetrics()

    # 1) Preferred: the machine-readable marker line (last occurrence wins).
    marker_idx = stdout.rfind(METRICS_MARKER)
    if marker_idx != -1:
        tail = stdout[marker_idx + len(METRICS_MARKER):].lstrip()
        line = tail.splitlines()[0] if tail else ""
        try:
            raw = json.loads(line)
            if isinstance(raw, dict):
                cleaned = {}
                for k, v in raw.items():
                    field = _CANON.get(str(k).lower())
                    if not field:
                        continue
                    if field == "overfitting_detected":
                        cleaned[field] = bool(v)
                    else:
                        c = _coerce(v)
                        if c is not None:
                            cleaned[field] = c
                return ModelMetrics(**cleaned)
        except (json.JSONDecodeError, ValueError):
            pass  # fall through to regex

    # 2) Fallback: legacy label scraping (only metrics for the task type).
    keys = TASK_METRIC_KEYS.get(TaskType(task_type), list(_LEGACY_PATTERNS)) \
        if task_type else list(_LEGACY_PATTERNS)
    found = {}
    for key in keys:
        pat = _LEGACY_PATTERNS.get(key)
        if not pat:
            continue
        m = re.search(pat, stdout, re.IGNORECASE)
        if m:
            c = _coerce(m.group(1))
            if c is not None:
                found[key] = c
    return ModelMetrics(**found)
