"""
Structured LLM boundaries for IntelliModel.

Every place where the legacy code parsed model output with regex or scraped
stdout is replaced here by ``with_structured_output`` against a Pydantic model
(recommendations, preprocessing plan, clarifying questions) or by a single
machine-readable metrics line (metrics).
"""

from .recommend import recommend_models
from .plan import generate_preprocessing_plan
from .clarify import generate_clarifying_questions
from .metrics import parse_metrics, metrics_emit_instructions, METRICS_MARKER
from .codegen import (
    generate_preprocessing_code,
    generate_validation_code,
    convert_to_full_training_code,
    append_pkl_save,
    generate_improved_code,
)
from .improve import (
    check_feasibility,
    compare_metrics,
    get_improvement_steps,
)
from .sanity import diagnose_validation_quality

__all__ = [
    "recommend_models",
    "generate_preprocessing_plan",
    "generate_clarifying_questions",
    "parse_metrics",
    "metrics_emit_instructions",
    "METRICS_MARKER",
    "generate_preprocessing_code",
    "generate_validation_code",
    "convert_to_full_training_code",
    "append_pkl_save",
    "generate_improved_code",
    "check_feasibility",
    "compare_metrics",
    "get_improvement_steps",
    "diagnose_validation_quality",
]
