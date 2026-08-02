"""
Incremental model retraining — combine old processed data with new data,
retrain the same model type, and swap the artifact only if metrics improve.

Flow:
  1. Load pipeline state (plan, processed CSV, validation code, artifact path)
  2. Preprocess new CSV using the existing plan
  3. Schema-align and combine with old processed data
  4. Run validation code on combined data → new metrics
  5. If primary metric improved: full retrain on combined data → new .pkl
  6. Backup old .pkl, overwrite in-place so existing endpoint still works
"""
from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import pandas as pd

from .config import create_chat_llm, job_dir
from .llm import (
    append_pkl_save,
    compare_metrics,
    convert_to_full_training_code,
    generate_preprocessing_code,
    parse_metrics,
)
from .runtime import load_state
from .schemas import ModelMetrics, TaskType
from .utils.executor import execute_python_with_self_heal, make_llm_fixer


def _model_token(name: str) -> str:
    return name.strip().lower().replace(" ", "_").replace("-", "_")


def _replace_path(code: str, old: str, new: str) -> Tuple[str, bool]:
    """Replace old CSV path with new in generated Python code.

    Tries three forms: as-is, forward-slash normalised, double-escaped.
    Returns (new_code, was_found).
    """
    replaced = False
    # Form 1: exact
    if old in code:
        code = code.replace(old, new)
        replaced = True
    # Form 2: forward slashes
    old_f = old.replace("\\", "/")
    new_f = new.replace("\\", "/")
    if old_f in code:
        code = code.replace(old_f, new_f)
        replaced = True
    # Form 3: double-escaped (inside a Python string literal)
    old_e = old.replace("\\", "\\\\")
    new_e = new.replace("\\", "\\\\")
    if old_e in code:
        code = code.replace(old_e, new_e)
        replaced = True
    return code, replaced


def _primary_improved(old: ModelMetrics, new: ModelMetrics, tt: TaskType) -> bool:
    """Return True if the task's primary metric meaningfully improved."""
    if tt == TaskType.regression:
        if old.r2 is not None and new.r2 is not None:
            return new.r2 > old.r2 + 0.003          # +0.3 pp R²
    elif tt == TaskType.classification:
        if old.f1 is not None and new.f1 is not None:
            return new.f1 > old.f1 + 0.003
    elif tt == TaskType.forecasting:
        if old.mape is not None and new.mape is not None:
            return new.mape < old.mape - 0.3         # −0.3 pp MAPE
    return False


def retrain_with_new_data(
    job_id: str,
    new_csv_bytes: bytes,
    new_csv_name: str,
) -> Dict[str, Any]:
    """Core retraining routine — called from a background thread in api.py.

    Returns a dict with keys:
      improved        bool
      old_metrics     dict
      new_metrics     dict
      delta           dict  (metric → change)
      message         str
      new_artifact_path  str | None
      error           str | None   (only on hard failures)
    """
    # ── 1. Load pipeline state ────────────────────────────────────────────────
    try:
        state = load_state(job_id)
    except KeyError as exc:
        return {"error": str(exc)}

    if not state.artifact_path:
        return {"error": "No trained model found. Train the model first."}
    if not state.plan:
        return {"error": "No preprocessing plan found for this job."}
    if not state.processed_csv_path:
        return {"error": "No processed dataset found for this job."}
    if not state.chosen_model or state.chosen_model not in (state.validation or {}):
        return {"error": "No validated model found for this job."}
    if not Path(state.artifact_path).exists():
        return {"error": f"Model artifact not found at {state.artifact_path}."}

    tt = state.task_type or TaskType.regression
    vr = state.validation[state.chosen_model]
    old_metrics: ModelMetrics = vr.metrics

    workdir = job_dir(job_id) / "retrain"
    workdir.mkdir(parents=True, exist_ok=True)

    # ── 2. Save and preprocess new CSV ────────────────────────────────────────
    new_csv_path = workdir / new_csv_name
    new_csv_path.write_bytes(new_csv_bytes)

    code = generate_preprocessing_code(state.plan, str(new_csv_path))
    fixer = make_llm_fixer(
        create_chat_llm(),
        extra_context=(
            "This script preprocesses a CSV and must save processed_output.csv "
            "next to the script, keeping the target column."
        ),
    )
    pre_result = execute_python_with_self_heal(
        code,
        workdir=workdir / "new_preprocessing",
        script_name="retrain_preprocessing.py",
        fixer=fixer,
    )
    if not pre_result.success:
        return {"error": f"Failed to preprocess new data: {pre_result.error}"}

    new_processed = workdir / "new_preprocessing" / "processed_output.csv"
    if not new_processed.exists():
        return {"error": "Preprocessing of new data did not produce processed_output.csv."}

    # ── 3. Schema-align and combine old + new processed data ─────────────────
    try:
        old_df = pd.read_csv(state.processed_csv_path)
        new_df = pd.read_csv(str(new_processed))
    except Exception as exc:
        return {"error": f"Failed to read processed CSVs: {exc}"}

    # Align to common columns (prefer old schema as ground truth)
    common_cols = [c for c in old_df.columns if c in new_df.columns]
    if not common_cols:
        return {"error": "No common columns between old and new processed data. Schema mismatch too large."}

    missing = set(old_df.columns) - set(new_df.columns)
    if missing:
        # Drop missing columns from old so concat is consistent
        old_df = old_df[common_cols]

    new_df_aligned = new_df[common_cols]
    combined_df = pd.concat([old_df, new_df_aligned], ignore_index=True)
    combined_path = workdir / "combined.csv"
    combined_df.to_csv(str(combined_path), index=False)

    # ── 4. Run validation code on combined data to get new metrics ───────────
    val_code_path = vr.code_path
    if not val_code_path or not Path(val_code_path).exists():
        return {"error": "Validation code not found. Cannot measure new metrics."}

    val_code = Path(val_code_path).read_text(encoding="utf-8")
    val_code, found = _replace_path(val_code, state.processed_csv_path, str(combined_path))
    if not found:
        return {"error": "Could not locate old CSV path in validation code. Cannot proceed."}

    val_result = execute_python_with_self_heal(
        val_code,
        workdir=workdir / "validation",
        script_name="retrain_val.py",
        fixer=make_llm_fixer(
            create_chat_llm(),
            extra_context="ML validation script; must print INTELLIMODEL_METRICS_JSON line.",
        ),
    )
    new_metrics: ModelMetrics = (
        parse_metrics(val_result.stdout, tt) if val_result.success else ModelMetrics()
    )

    # ── 5. Compare metrics ────────────────────────────────────────────────────
    cmp = compare_metrics(old_metrics, new_metrics, tt)
    is_improved = bool(cmp["improved"]) or _primary_improved(old_metrics, new_metrics, tt)

    base_result: Dict[str, Any] = {
        "improved": is_improved,
        "old_metrics": old_metrics.model_dump(exclude_none=True),
        "new_metrics": new_metrics.model_dump(exclude_none=True),
        "delta": cmp.get("delta", {}),
        "new_artifact_path": None,
        "error": None,
    }

    if not is_improved:
        delta_str = (
            ", ".join(f"{k}: {v:+.4f}" for k, v in cmp.get("delta", {}).items() if v)
        ) or "no meaningful change"
        base_result["message"] = (
            f"New data did not improve metrics ({delta_str}). "
            "Keeping the original model."
        )
        return base_result

    if not val_result.success:
        base_result["improved"] = False
        base_result["message"] = (
            f"Validation run failed on combined data: {val_result.error}. "
            "Keeping the original model."
        )
        return base_result

    # ── 6. Full retrain on combined data ─────────────────────────────────────
    imp = state.improvement
    use_improved = bool(
        imp
        and imp.model_name == state.chosen_model
        and imp.improved_code_path
        and imp.metrics_improved
    )
    base_path = (imp.improved_code_path if use_improved else vr.code_path)
    if not base_path or not Path(base_path).exists():
        base_result["improved"] = False
        base_result["message"] = "Metrics improved but training code not found. Keeping original model."
        return base_result

    train_code = Path(base_path).read_text(encoding="utf-8")
    train_code, _ = _replace_path(train_code, state.processed_csv_path, str(combined_path))

    full_code = convert_to_full_training_code(train_code)
    tok = _model_token(state.chosen_model)
    pkl_name = f"{tok}_retrain.pkl"
    full_code = append_pkl_save(full_code, state.chosen_model, pkl_name)

    train_result = execute_python_with_self_heal(
        full_code,
        workdir=workdir / "training",
        script_name=f"{tok}_retrain_full.py",
        fixer=make_llm_fixer(
            create_chat_llm(),
            extra_context="Full-dataset training script; must save the model with joblib and print 'MODEL SAVED:'.",
        ),
    )
    if not train_result.success:
        base_result["improved"] = False
        base_result["message"] = f"Metrics improved but full training failed: {train_result.error}"
        return base_result

    pkl_path = workdir / "training" / pkl_name
    if not pkl_path.exists():
        pkls = sorted((workdir / "training").glob("*.pkl"), key=lambda p: p.stat().st_mtime)
        pkl_path = pkls[-1] if pkls else None
    if not pkl_path:
        base_result["improved"] = False
        base_result["message"] = "Training ran but no .pkl artifact was produced."
        return base_result

    # ── 7. Backup old model, install new one in-place ────────────────────────
    old_artifact = Path(state.artifact_path)
    if old_artifact.exists():
        shutil.copy2(str(old_artifact), str(old_artifact) + ".bak")
    shutil.copy2(str(pkl_path), str(old_artifact))

    delta_str = ", ".join(
        f"{k}: {v:+.4f}" for k, v in cmp.get("delta", {}).items() if v
    ) or "primary metric improved"
    base_result["new_artifact_path"] = str(old_artifact)
    base_result["message"] = (
        f"Model retrained with new data and updated successfully. "
        f"Changes: {delta_str}."
    )
    return base_result
