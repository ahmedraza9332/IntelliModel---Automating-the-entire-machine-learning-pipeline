"""
Preprocessing-plan generation via structured output.

Replaces the ``preprocessing_steps`` chain + the regex JSON extraction
(``re.search(r'\\{.*\\}', response)``) in the legacy preprocessing workflow.
The LLM returns a validated ``PreprocessingPlan`` object directly.
"""
from __future__ import annotations

import json
from typing import Optional

from langchain_core.prompts import ChatPromptTemplate

from ..config import create_chat_llm
from ..schemas import DatasetProfile, PreprocessingPlan, TaskType

_SYSTEM = (
    "You are a meticulous data preprocessing expert. You only see dataset "
    "metadata — never raw rows. Produce a concrete, ordered preprocessing plan "
    "as a list of steps. Each step has an integer 'step', an 'action', the "
    "'columns' it applies to (use ['all'] for whole-dataset operations), and a "
    "short 'reason'."
)

_HUMAN = (
    "Dataset metadata (JSON):\n{metadata}\n\n"
    "Target column: {target}\n"
    "Task type: {task_type}\n\n"
    "Rules:\n"
    "- Handle duplicates (check and remove if present).\n"
    "- Drop ID-like / high-cardinality non-predictive columns.\n"
    "- Handle datetime columns (extract features or drop).\n"
    "- Encode categorical text appropriately; drop or target-encode very high "
    "cardinality.\n"
    "- Ensure the target column has no nulls and a correct dtype.\n"
    "- Flag/handle class imbalance for classification.\n"
    "Return the plan."
)


def generate_preprocessing_plan(
    profile: DatasetProfile,
    target: str,
    task_type: TaskType | str,
    *,
    model: Optional[str] = None,
) -> PreprocessingPlan:
    """Return a structured, validated preprocessing plan."""
    llm = create_chat_llm(**({"model": model} if model else {}))
    structured = llm.with_structured_output(PreprocessingPlan)

    prompt = ChatPromptTemplate.from_messages([("system", _SYSTEM), ("human", _HUMAN)])
    chain = prompt | structured

    tt = task_type.value if isinstance(task_type, TaskType) else str(task_type)
    metadata = json.dumps(profile.raw or profile.model_dump(exclude={"raw"}), indent=2, default=str)
    return chain.invoke({"metadata": metadata, "target": target, "task_type": tt})
