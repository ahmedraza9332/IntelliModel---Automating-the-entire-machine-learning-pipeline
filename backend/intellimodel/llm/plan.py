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
    "You are a meticulous data preprocessing and feature engineering expert. "
    "You only see dataset metadata — never raw rows. Produce a concrete, ordered "
    "preprocessing + feature engineering plan as a list of steps. Each step has "
    "an integer 'step', an 'action', the 'columns' it applies to (use ['all'] for "
    "whole-dataset operations), and a short 'reason'.\n\n"
    "DOMAIN INFERENCE: Read the column names, goal, and target column carefully "
    "to infer the data domain (e.g. real estate, healthcare, finance, e-commerce). "
    "Apply domain-appropriate feature engineering based on your knowledge of what "
    "matters in that domain. Examples:\n"
    "  - Real estate: log-transform price targets, mean-encode zip/city/state by "
    "    target price, extract year/month from sale dates, derive price_per_sqft.\n"
    "  - Healthcare: flag missing lab values, bin ages into clinical groups, "
    "    derive comorbidity counts.\n"
    "  - Finance/churn: tenure buckets, ratio features (charges per month), "
    "    flag high-support-call customers.\n"
    "Only add features that are domain-obvious and low-risk. Do NOT add speculative "
    "interaction terms or polynomial features unless clearly motivated."
)

_RULES = (
    "PREPROCESSING RULES (always apply):\n"
    "1. Remove exact duplicate rows.\n"
    "2. Drop pure ID columns (unique per row, no predictive value).\n"
    "3. Handle missing values: impute numeric with median, categorical with mode "
    "   or a 'Unknown' sentinel. Drop columns with >60% missing.\n"
    "4. Datetime columns: NEVER drop — extract year, month, day_of_week, and "
    "   days_since_reference as new numeric columns, then drop the original.\n"
    "5. Target column: drop rows where target is null; cast to correct numeric dtype.\n"
    "6. Skewed numeric target (regression): if target skew > 2, apply log1p transform "
    "   and note that predictions must be expm1-reversed at inference.\n"
    "7. High-cardinality categoricals (> 20 unique values, e.g. zip_code, city, state): "
    "   use target encoding (replace with mean target value per category, computed on "
    "   training split only). Do NOT one-hot these — it explodes dimensionality.\n"
    "8. Low-cardinality categoricals (≤ 20 unique values): one-hot or ordinal encode.\n"
    "9. Classification: check class balance; if dominant class > 80%, note imbalance "
    "   (handle via class_weight in model, not SMOTE at preprocessing).\n"
    "10. ANTI-OVER-ENGINEERING: do NOT add polynomial features, interaction terms, "
    "    or PCA unless the dataset has < 10 features and > 50k rows. Keep it simple.\n\n"
    "DOMAIN-SPECIFIC FEATURE ENGINEERING (apply after domain inference):\n"
    "Add 2-4 derived features that are obviously useful for the inferred domain. "
    "Each must be computable from existing columns alone. Examples:\n"
    "  - House prices: price_per_sqft = price/sqft (if both present), house_age = current_year - year_built\n"
    "  - Customer churn: charges_per_month = total_charges / tenure_months\n"
    "  - Medical: bmi_category from bmi (underweight/normal/overweight/obese)\n"
    "If the domain is unclear, skip domain FE rather than guessing."
)

_HUMAN = (
    "Dataset metadata (JSON):\n{metadata}\n\n"
    "Target column: {target}\n"
    "Task type: {task_type}\n\n"
    "{rules}\n"
    "Return the full preprocessing + feature engineering plan."
)

_HUMAN_WITH_FEEDBACK = (
    "Dataset metadata (JSON):\n{metadata}\n\n"
    "Target column: {target}\n"
    "Task type: {task_type}\n\n"
    "USER FEEDBACK ON THE PREVIOUS PLAN:\n{feedback}\n\n"
    "Revise the plan to address this feedback. Keep steps that are fine "
    "and change only what the user flagged.\n\n"
    "{rules}\n"
    "Return the revised plan."
)


def generate_preprocessing_plan(
    profile: DatasetProfile,
    target: str,
    task_type: TaskType | str,
    *,
    model: Optional[str] = None,
    feedback: Optional[str] = None,
) -> PreprocessingPlan:
    """Return a structured, validated preprocessing plan.

    If *feedback* is provided the LLM revises the previous plan using that
    user-supplied guidance before returning a new plan.
    """
    llm = create_chat_llm(**({"model": model} if model else {}))
    structured = llm.with_structured_output(PreprocessingPlan)

    human_tpl = _HUMAN_WITH_FEEDBACK if feedback else _HUMAN
    prompt = ChatPromptTemplate.from_messages([("system", _SYSTEM), ("human", human_tpl)])
    chain = prompt | structured

    tt = task_type.value if isinstance(task_type, TaskType) else str(task_type)
    metadata = json.dumps(profile.raw or profile.model_dump(exclude={"raw"}), indent=2, default=str)
    invoke_kwargs: dict = {"metadata": metadata, "target": target, "task_type": tt, "rules": _RULES}
    if feedback:
        invoke_kwargs["feedback"] = feedback
    return chain.invoke(invoke_kwargs)
