"""
LangGraph node functions for the IntelliModel pipeline.

Two kinds of nodes:
  * **compute nodes** (profile, clarify_ask, node_plan, node_execute_preprocess,
    recommend, validate, improve, train, register) — do the heavy work; return
    field updates.
  * **gate nodes** (gate_clarify, gate_plan_review, gate_select, gate_review,
    gate_confirm, gate_deploy) — the human-in-the-loop decision points. Each
    calls ``interrupt()`` ONLY when the relevant decision is not already present
    in state, so the same graph runs interactively (UI/agent answers) or
    programmatically (decisions pre-seeded — used by tests/automation).

Keeping interrupts in tiny gate nodes (not inside compute nodes) means resuming
never re-runs an expensive LLM/training step.
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

from langgraph.types import interrupt

from .config import create_chat_llm, job_dir
from .llm import (
    append_pkl_save,
    check_feasibility,
    compare_metrics,
    convert_to_full_training_code,
    diagnose_validation_quality,
    generate_clarifying_questions,
    generate_improved_code,
    generate_preprocessing_code,
    generate_preprocessing_plan,
    generate_validation_code,
    get_improvement_steps,
    parse_metrics,
    recommend_models,
)
from .profiling import build_profile
from .schemas import (
    HIGHER_IS_BETTER,
    TASK_PRIMARY_METRIC,
    ClarificationRound,
    ImprovementResult,
    IntelliModelState,
    ModelMetrics,
    SanityCheckResult,
    Stage,
    TaskType,
    ValidationResult,
)
from .utils.executor import execute_python_with_self_heal, make_llm_fixer


def _model_token(name: str) -> str:
    return name.strip().lower().replace(" ", "_").replace("-", "_")


def _build_context(goal: str, clarifications: List[ClarificationRound]) -> str:
    parts = [goal or ""]
    for rnd in clarifications:
        for q, a in (rnd.answers or {}).items():
            if a:
                parts.append(f"Q: {q}\nA: {a}")
    return "\n\n".join(p for p in parts if p).strip()


def _best_model(state: IntelliModelState) -> Optional[str]:
    if not state.validation:
        return None
    tt = state.task_type or TaskType.regression
    best_name, best_score = None, None
    for name, vr in state.validation.items():
        val = vr.metrics.primary(tt)
        if val is None:
            continue
        score = val if TASK_PRIMARY_METRIC.get(tt) in HIGHER_IS_BETTER else -val
        if best_score is None or score > best_score:
            best_name, best_score = name, score
    return best_name or next(iter(state.validation))


# ===========================================================================
# Compute nodes
# ===========================================================================
def node_profile(state: IntelliModelState) -> dict:
    profile = build_profile(state.dataset_path, state.target_column)
    return {
        "profile": profile,
        "task_type": profile.inferred_task_type,
        "dataset_name": Path(state.dataset_path).stem,
        "stage": Stage.profiled,
        "history": state.history + [
            {"node": "profile", "message": f"{profile.rows}x{profile.columns}, task={profile.inferred_task_type.value}"}
        ],
    }


def node_clarify_ask(state: IntelliModelState) -> dict:
    """Generate clarifying questions (no interrupt here — the gate waits)."""
    if any(r.answers for r in state.clarifications):
        return {}  # already answered (resumed / pre-seeded)
    questions = generate_clarifying_questions(
        state.profile, state.target_column, state.goal, max_questions=3
    )
    if not questions:
        return {}
    return {"clarifications": state.clarifications + [ClarificationRound(questions=questions, answers={})]}


def node_plan(state: IntelliModelState) -> dict:
    """Generate the preprocessing plan (no code execution — shows plan to user for review)."""
    plan = generate_preprocessing_plan(
        state.profile, state.target_column, state.task_type or TaskType.regression,
        feedback=state.plan_feedback or None,
    )
    return {
        "plan": plan,
        "plan_approved": False,
        "stage": Stage.planned,
    }


def node_execute_preprocess(state: IntelliModelState) -> dict:
    """Execute the approved preprocessing plan (generates + runs code)."""
    workdir = job_dir(state.job_id) / "preprocessing"
    plan = state.plan
    if not plan:
        return {"stage": Stage.error, "error": "No preprocessing plan found — cannot execute."}
    code = generate_preprocessing_code(plan, state.dataset_path)
    fixer = make_llm_fixer(
        create_chat_llm(),
        extra_context="This script preprocesses a CSV and must save processed_output.csv "
                      "next to the script, keeping the target column.",
    )
    name = state.dataset_name or "dataset"
    result = execute_python_with_self_heal(
        code, workdir=workdir, script_name=f"{name}_preprocessing.py", fixer=fixer
    )
    if not result.success:
        return {"stage": Stage.error, "error": f"Preprocessing failed: {result.error}"}
    processed = workdir / "processed_output.csv"
    if not processed.exists():
        return {"stage": Stage.error, "error": "Preprocessing ran but processed_output.csv was not produced."}
    return {
        "preprocessing_code_path": str(result.code_path),
        "processed_csv_path": str(processed.resolve()),
        "stage": Stage.preprocessed,
    }


def node_recommend(state: IntelliModelState) -> dict:
    context = state.enriched_context or state.goal
    recs = recommend_models(
        state.profile, context, state.target_column,
        n=3, exclude=state.validation_history or None,
    )
    return {
        "recommendations": recs.models,
        "task_type": recs.task_type or state.task_type,
        "stage": Stage.recommended,
    }


def node_validate(state: IntelliModelState) -> dict:
    workdir = job_dir(state.job_id) / "validation"
    tt = state.task_type or TaskType.regression
    selected = state.selected_for_validation or [r.name for r in state.recommendations]
    id_columns: List[str] = (state.profile.raw or {}).get("id_columns", []) if state.profile else []
    context = state.enriched_context or state.goal
    report = state.profile.raw if state.profile else {}

    validation: Dict[str, ValidationResult] = dict(state.validation)
    fixer = make_llm_fixer(
        create_chat_llm(),
        extra_context="This is an ML validation script that must print the "
                      "INTELLIMODEL_METRICS_JSON line and FEATURE_COLUMNS line.",
    )
    for model_name in selected:
        code = generate_validation_code(
            model_name, tt, state.processed_csv_path, context, report, id_columns=id_columns
        )
        result = execute_python_with_self_heal(
            code, workdir=workdir, script_name=f"{_model_token(model_name)}_test.py", fixer=fixer
        )
        metrics = parse_metrics(result.stdout, tt) if result.success else ModelMetrics()
        validation[model_name] = ValidationResult(
            model_name=model_name, task_type=tt, metrics=metrics,
            code_path=str(result.code_path) if result.code_path else None,
            overfitting_detected=metrics.overfitting_detected,
        )
    return {
        "validation": validation,
        "selected_for_validation": selected,
        "validation_history": list({*state.validation_history, *selected}),
        "stage": Stage.validated,
    }


def node_improve(state: IntelliModelState) -> dict:
    workdir = job_dir(state.job_id) / "improvement"
    tt = state.task_type or TaskType.regression
    model_name = state.chosen_model or _best_model(state)
    if not model_name or model_name not in state.validation:
        return {"stage": Stage.error, "error": "No validated model available to improve."}

    vr = state.validation[model_name]
    feas = check_feasibility(state.profile, vr.metrics, tt)
    if not feas["feasible"]:
        return {
            "improvement": ImprovementResult(
                model_name=model_name, steps="\n".join(feas["reasons"]),
                baseline_metrics=vr.metrics, improved_metrics=vr.metrics,
                metrics_improved=False, skipped_already_good=True,
            ),
            "stage": Stage.improved,
        }

    base_code = Path(vr.code_path).read_text(encoding="utf-8") if vr.code_path else ""
    steps = get_improvement_steps(
        model_name, vr.metrics, base_code, state.profile,
        state.enriched_context or state.goal, tt,
        warnings=feas.get("warnings") or [],
    )
    improved_code = generate_improved_code(base_code, steps, tt)
    fixer = make_llm_fixer(
        create_chat_llm(),
        extra_context="Improved ML validation script; must print INTELLIMODEL_METRICS_JSON.",
    )
    result = execute_python_with_self_heal(
        improved_code, workdir=workdir,
        script_name=f"{_model_token(model_name)}_improved.py", fixer=fixer,
    )
    improved_metrics = parse_metrics(result.stdout, tt) if result.success else ModelMetrics()
    cmp = compare_metrics(vr.metrics, improved_metrics, tt)
    return {
        "improvement": ImprovementResult(
            model_name=model_name, steps=steps,
            baseline_metrics=vr.metrics,
            improved_metrics=improved_metrics if result.success else vr.metrics,
            metrics_improved=bool(cmp["improved"]),
            improved_code_path=str(result.code_path) if result.code_path else None,
            run_succeeded=result.success, run_error=result.error,
            regeneration_count=(state.improvement.regeneration_count + 1) if state.improvement else 1,
        ),
        "stage": Stage.improved,
    }


def node_train(state: IntelliModelState) -> dict:
    workdir = job_dir(state.job_id) / "training"
    model_name = state.chosen_model or _best_model(state)
    if not model_name or model_name not in state.validation:
        return {"stage": Stage.error, "error": "No model chosen for full training."}

    imp = state.improvement
    use_improved = bool(
        imp and imp.model_name == model_name and imp.improved_code_path
        and (state.improvement_accepted is True
             or (state.improvement_accepted is None and imp.metrics_improved))
    )
    base_path = imp.improved_code_path if use_improved else state.validation[model_name].code_path
    if not base_path or not Path(base_path).exists():
        return {"stage": Stage.error, "error": f"No base code found to train {model_name}."}

    validation_code = Path(base_path).read_text(encoding="utf-8")
    full_code = convert_to_full_training_code(validation_code)
    pkl_name = f"{_model_token(model_name)}_full.pkl"
    full_code = append_pkl_save(full_code, model_name, pkl_name)
    fixer = make_llm_fixer(
        create_chat_llm(),
        extra_context="Full-dataset training script; must save the model with joblib and print 'MODEL SAVED:'.",
    )
    result = execute_python_with_self_heal(
        full_code, workdir=workdir,
        script_name=f"{_model_token(model_name)}_full.py", fixer=fixer,
    )
    if not result.success:
        return {"stage": Stage.error, "error": f"Full training failed: {result.error}"}
    pkl_path = workdir / pkl_name
    if not pkl_path.exists():
        pkls = sorted(workdir.glob("*.pkl"), key=lambda p: p.stat().st_mtime)
        pkl_path = pkls[-1] if pkls else None
    if not pkl_path:
        return {"stage": Stage.error, "error": "Training ran but no .pkl artifact was produced."}
    return {"chosen_model": model_name, "artifact_path": str(pkl_path.resolve()), "stage": Stage.trained}


def _build_fix_instructions(result: SanityCheckResult) -> str:
    """Convert SanityCheckResult issues into a plan_feedback string for node_plan."""
    lines = [
        "CRITICAL FIXES REQUIRED based on post-validation quality check.",
        "Address ALL of the following before proceeding:\n",
    ]
    for issue in result.issues:
        if issue.severity in ("high", "medium"):
            lines.append(f"• [{issue.severity.upper()}] {issue.category.replace('_', ' ').title()}")
            lines.append(f"  Fix: {issue.suggested_fix}\n")
    lines.append(
        "Do NOT add new features. Focus ONLY on fixing the issues above. "
        "Keep all other preprocessing steps unchanged."
    )
    return "\n".join(lines)


def node_sanity_check(state: IntelliModelState) -> dict:
    """Analyze validation metrics + code for leakage / scale-mismatch / overfitting."""
    model_name = state.chosen_model or _best_model(state)
    if not model_name or model_name not in (state.validation or {}):
        return {"sanity_result": None, "sanity_accepted": None, "stage": Stage.sanity_checked}

    vr = state.validation[model_name]
    tt = state.task_type or TaskType.regression

    preprocessing_code = ""
    if state.preprocessing_code_path:
        p = Path(state.preprocessing_code_path)
        if p.exists():
            preprocessing_code = p.read_text(encoding="utf-8", errors="replace")

    validation_code = ""
    if vr.code_path:
        p = Path(vr.code_path)
        if p.exists():
            validation_code = p.read_text(encoding="utf-8", errors="replace")

    result = diagnose_validation_quality(
        vr.metrics, tt, preprocessing_code, validation_code,
        model_name, profile=state.profile,
    )
    # Always reset sanity_accepted so gate can interrupt again after a fix cycle
    return {"sanity_result": result, "sanity_accepted": None, "stage": Stage.sanity_checked}


def gate_sanity_review(state: IntelliModelState) -> dict:
    """HITL gate: show quality issues to user if found.

    If no issues → pass through silently to gate_review.
    If issues → interrupt; user can 'continue' or 'fix' (routes back to node_plan).
    """
    if not state.sanity_result or not state.sanity_result.has_issues:
        return {}

    # Already decided (e.g. resumed from checkpoint)
    if state.sanity_accepted is not None:
        return {}

    decision = interrupt({
        "type": "sanity_review",
        "sanity": state.sanity_result.model_dump(),
    })

    if isinstance(decision, dict):
        want_fix = bool(decision.get("fix", False))
    else:
        want_fix = str(decision).lower() in ("fix", "yes", "true")

    if want_fix:
        fix_feedback = _build_fix_instructions(state.sanity_result)
        return {
            "sanity_accepted": False,
            "plan_feedback": fix_feedback,
            "plan_approved": False,
            "sanity_result": None,
            # Reset validation so it re-runs against the fixed preprocessing
            "validation": {},
            "selected_for_validation": [],
            "review_action": None,
            "improvement_accepted": None,
            "improvement": None,
        }
    return {"sanity_accepted": True}


def node_register(state: IntelliModelState) -> dict:
    """Mark the artifact deployable. (Catalog/transform-cache: Phase 5.)"""
    return {
        "deployment_ready": bool(state.artifact_path),
        "stage": Stage.deployed,
        "history": state.history + [{"node": "register", "message": f"artifact={state.artifact_path}"}],
    }


def node_reset_selection(state: IntelliModelState) -> dict:
    """Clear per-round selection/decision so a re-recommend loop asks afresh."""
    return {"selected_for_validation": [], "review_action": None}


# ===========================================================================
# Gate nodes (human-in-the-loop). interrupt() only when the decision is missing.
# ===========================================================================
def gate_plan_review(state: IntelliModelState) -> dict:
    """HITL gate: show preprocessing plan to user.

    User can either approve (proceed to execution) or send feedback (re-generate).
    Loops back to ``node_plan`` when feedback is given.
    """
    if state.plan_approved:
        return {}
    decision = interrupt({
        "type": "plan_review",
        "plan": state.plan.model_dump() if state.plan else None,
    })
    if isinstance(decision, dict):
        feedback = (decision.get("feedback") or "").strip() or None
        approved = bool(decision.get("approved", False))
    else:
        approved = str(decision).lower() in ("approve", "approved", "yes", "true")
        feedback = None

    if approved:
        return {"plan_approved": True, "plan_feedback": None}
    return {"plan_approved": False, "plan_feedback": feedback}


def gate_clarify(state: IntelliModelState) -> dict:
    rnd = state.clarifications[-1] if state.clarifications else None
    if rnd and rnd.questions and not rnd.answers:
        answers = interrupt({
            "type": "clarify",
            "questions": [q.model_dump() for q in rnd.questions],
        }) or {}
        new_rnd = rnd.model_copy(update={"answers": dict(answers)})
        clar = state.clarifications[:-1] + [new_rnd]
    else:
        clar = state.clarifications
    return {"clarifications": clar, "enriched_context": _build_context(state.goal, clar), "stage": Stage.clarified}


def gate_select(state: IntelliModelState) -> dict:
    if state.selected_for_validation:
        return {}
    selected = interrupt({
        "type": "model_selection",
        "recommendations": [r.model_dump() for r in state.recommendations],
    })
    if not selected:
        selected = [r.name for r in state.recommendations]
    return {"selected_for_validation": list(selected)}


def gate_review(state: IntelliModelState) -> dict:
    if state.review_action:
        return {}
    decision = interrupt({
        "type": "validation_review",
        "validation": {k: vr.model_dump() for k, vr in state.validation.items()},
    })
    action = decision.get("action") if isinstance(decision, dict) else str(decision)
    model = decision.get("model") if isinstance(decision, dict) else None
    updates: dict = {"review_action": action}
    if action in ("train", "improve") and model:
        updates["chosen_model"] = model
    if action == "improve":
        updates["wants_improvement"] = True
    return updates


def gate_confirm(state: IntelliModelState) -> dict:
    if state.improvement_accepted is not None:
        return {}
    decision = interrupt({
        "type": "improvement_confirm",
        "improvement": state.improvement.model_dump() if state.improvement else None,
    })
    accepted = decision.get("accept") if isinstance(decision, dict) else (str(decision).lower() in ("accept", "true", "yes"))
    return {"improvement_accepted": bool(accepted)}


def gate_deploy(state: IntelliModelState) -> dict:
    if state.deploy_decision is not None:
        return {}
    decision = interrupt({"type": "deploy", "artifact_path": state.artifact_path})
    val = decision.get("deploy") if isinstance(decision, dict) else (str(decision).lower() in ("true", "yes", "deploy"))
    return {"deploy_decision": bool(val)}
