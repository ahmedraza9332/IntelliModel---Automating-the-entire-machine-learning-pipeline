"""
Typed schemas for the IntelliModel pipeline.

``IntelliModelState`` is the single object that flows through the LangGraph
pipeline and is persisted by the checkpointer. It replaces the four legacy
JSON memory files (master_memory.json, workflow_memory.json,
orchestrator_memory.json, improvement_memory.json).

All LLM boundaries use the smaller models here via ``with_structured_output``,
so there is no more regex/stdout scraping of model responses.
"""
from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field


# ===========================================================================
# Enums
# ===========================================================================
class TaskType(str, Enum):
    regression = "regression"
    classification = "classification"
    forecasting = "forecasting"


class Stage(str, Enum):
    """Coarse pipeline stage — also the set of points the user can rewind to."""
    uploaded = "uploaded"
    profiled = "profiled"
    clarified = "clarified"
    planned = "planned"
    preprocessed = "preprocessed"
    recommended = "recommended"
    validated = "validated"
    sanity_checked = "sanity_checked"
    improved = "improved"
    trained = "trained"
    deployed = "deployed"
    error = "error"


# Metrics that matter per task type, larger-is-better flag, and the primary
# metric used for "good enough" / ranking decisions. Single source of truth
# (replaces the scattered TASK_METRICS / _TASK_METRIC_KEYS dicts).
TASK_METRIC_KEYS: Dict[TaskType, List[str]] = {
    TaskType.regression: ["mae", "mse", "rmse", "r2", "mape"],
    TaskType.classification: ["accuracy", "precision", "recall", "f1", "roc_auc"],
    TaskType.forecasting: ["mae", "rmse", "mape", "r2"],
}
TASK_PRIMARY_METRIC: Dict[TaskType, str] = {
    TaskType.regression: "r2",
    TaskType.classification: "f1",
    TaskType.forecasting: "mae",
}
# Metrics where a higher value is better (used for ranking / improvement deltas).
HIGHER_IS_BETTER = {"r2", "accuracy", "precision", "recall", "f1", "roc_auc"}


# ===========================================================================
# Dataset profiling + clarification
# ===========================================================================
class DatasetProfile(BaseModel):
    """Compact, LLM-safe dataset metadata. Never contains raw rows.

    ``raw`` holds the full report dict produced by the profiler
    (report_generator.generate_compact_report) for backward compatibility and
    for passing verbatim to prompts; the typed fields are convenience accessors.
    """
    model_config = ConfigDict(extra="allow")

    rows: int
    columns: int
    target_column: str
    target_type: Optional[str] = None
    inferred_task_type: Optional[TaskType] = None
    llm_flags: List[str] = Field(default_factory=list)
    high_level_flags: List[str] = Field(default_factory=list)
    raw: Dict[str, Any] = Field(default_factory=dict)


class ClarificationQuestion(BaseModel):
    """One clarifying question the LLM asks the user about the dataset.

    Mirrors the assistant's own question/options UX: a question, a short header
    chip, 2-4 suggested options, and whether free-text is allowed.
    """
    header: str = Field(..., description="Short label/chip, e.g. 'Time granularity'")
    question: str
    options: List[str] = Field(default_factory=list, description="2-4 suggested answers")
    allow_free_text: bool = True


class ClarificationRound(BaseModel):
    """A batch of clarifying questions and the user's answers."""
    questions: List[ClarificationQuestion] = Field(default_factory=list)
    answers: Dict[str, str] = Field(default_factory=dict, description="question -> answer")


# ===========================================================================
# Preprocessing
# ===========================================================================
class PreprocessStep(BaseModel):
    step: int
    action: str
    columns: List[str] = Field(default_factory=list)
    reason: str = ""


class PreprocessingPlan(BaseModel):
    preprocessing_steps: List[PreprocessStep] = Field(default_factory=list)


# ===========================================================================
# Model recommendation + metrics
# ===========================================================================
class ModelRec(BaseModel):
    """A single recommended model. Replaces the regex-parsed 'Model N:' text."""
    name: str = Field(..., description="Human-readable model name, e.g. 'Random Forest Regressor'")
    reason: str = Field(..., description="Why this model fits, grounded in the report/context")
    hyperparameters: Dict[str, Any] = Field(default_factory=dict)


class Recommendations(BaseModel):
    """Structured-output container for the recommender chain."""
    task_type: TaskType
    models: List[ModelRec] = Field(default_factory=list)


class ModelMetrics(BaseModel):
    """Validation/training metrics. Unknown keys are preserved via extra='allow'.

    Field names are lower-cased canonical metric keys. ``train_*`` fields and
    ``overfitting_detected`` support the overfitting check.
    """
    model_config = ConfigDict(extra="allow")

    mae: Optional[float] = None
    mse: Optional[float] = None
    rmse: Optional[float] = None
    r2: Optional[float] = None
    mape: Optional[float] = None
    accuracy: Optional[float] = None
    precision: Optional[float] = None
    recall: Optional[float] = None
    f1: Optional[float] = None
    roc_auc: Optional[float] = None
    train_mae: Optional[float] = None
    train_r2: Optional[float] = None
    train_accuracy: Optional[float] = None
    overfitting_detected: Optional[bool] = None

    def primary(self, task_type: TaskType) -> Optional[float]:
        """Return the primary metric value for the given task type, if present."""
        key = TASK_PRIMARY_METRIC.get(task_type)
        return getattr(self, key, None) if key else None


class ValidationResult(BaseModel):
    model_name: str
    task_type: Optional[TaskType] = None
    metrics: ModelMetrics = Field(default_factory=ModelMetrics)
    code_path: Optional[str] = None
    overfitting_detected: Optional[bool] = None


# ===========================================================================
# Sanity check (post-validation quality gate)
# ===========================================================================
class SanityIssue(BaseModel):
    """A single detected quality problem (leakage, scale mismatch, overfitting)."""
    category: str          # e.g. "target_encoding_leakage", "scale_mismatch", "overfitting"
    severity: str          # "high" | "medium" | "low"
    description: str       # plain-English description for the user
    evidence: str          # what in the metrics / code points to this
    suggested_fix: str     # concrete action to take in the preprocessing plan


class SanityCheckResult(BaseModel):
    has_issues: bool
    overall_severity: str  # "high" | "medium" | "low" | "none"
    issues: List[SanityIssue] = Field(default_factory=list)
    summary: str = ""


# ===========================================================================
# Improvement
# ===========================================================================
class ImprovementResult(BaseModel):
    model_name: str
    steps: str = ""
    baseline_metrics: ModelMetrics = Field(default_factory=ModelMetrics)
    improved_metrics: ModelMetrics = Field(default_factory=ModelMetrics)
    metrics_improved: bool = False
    regeneration_count: int = 0
    improved_code_path: Optional[str] = None
    run_succeeded: Optional[bool] = None
    run_error: Optional[str] = None
    halted: bool = False
    halt_reason: Optional[str] = None
    skipped_already_good: bool = False


# ===========================================================================
# Master pipeline state
# ===========================================================================
class IntelliModelState(BaseModel):
    """The complete state for one pipeline run (one job).

    This is the LangGraph state and the checkpointer payload. Every node reads
    and returns a partial of this object; nothing is passed via files on disk.
    """
    model_config = ConfigDict(use_enum_values=False)

    # --- identity / inputs ---
    job_id: str
    dataset_path: str
    target_column: str
    goal: str = ""
    dataset_name: Optional[str] = None

    # --- profiling / clarification ---
    profile: Optional[DatasetProfile] = None
    task_type: Optional[TaskType] = None
    clarifications: List[ClarificationRound] = Field(default_factory=list)
    enriched_context: Optional[str] = None

    # --- preprocessing ---
    plan: Optional[PreprocessingPlan] = None
    plan_approved: bool = False
    plan_feedback: Optional[str] = None
    preprocessing_code_path: Optional[str] = None
    processed_csv_path: Optional[str] = None

    # --- recommendation / validation ---
    recommendations: List[ModelRec] = Field(default_factory=list)
    selected_for_validation: List[str] = Field(default_factory=list)
    validation: Dict[str, ValidationResult] = Field(default_factory=dict)
    # Models already validated in previous rounds — excluded on re-recommend.
    validation_history: List[str] = Field(default_factory=list)

    # --- improvement / training / deployment ---
    chosen_model: Optional[str] = None
    # Control flag: whether the user opted into an improvement pass after validation.
    # Drives routing in the graph; set via the HITL validation-review decision.
    wants_improvement: bool = False
    improvement: Optional[ImprovementResult] = None

    # --- sanity check (post-validation quality gate) ---
    sanity_result: Optional[SanityCheckResult] = None
    sanity_accepted: Optional[bool] = None   # None=pending | True=continue | False=fix

    # --- HITL decisions (written by gate nodes when the user/agent resumes) ---
    # After validation review: "train" | "improve" | "rerecommend".
    review_action: Optional[str] = None
    # After an improvement pass: did the user accept the improved model?
    improvement_accepted: Optional[bool] = None
    # After training: should the artifact be marked deployable?
    deploy_decision: Optional[bool] = None
    artifact_path: Optional[str] = None
    transform_path: Optional[str] = None  # serialized preprocessing transform for fast predict
    deployment_ready: bool = False

    # --- control / audit ---
    stage: Stage = Stage.uploaded
    error: Optional[str] = None
    history: List[Dict[str, str]] = Field(default_factory=list)

    def note(self, node: str, message: str) -> None:
        """Append an audit-trail entry (kept small — not for full logs)."""
        self.history.append({"node": node, "message": message})
