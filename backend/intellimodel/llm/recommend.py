"""
Model recommendation via structured output.

Replaces ``model_recommender.recommend_models`` + the regex
``parse_model_names`` + the 3-layer fallback parser in
``llm_orchestrator_workflow_agent``. The LLM now returns a validated
``Recommendations`` object directly.
"""
from __future__ import annotations

import json
from typing import List, Optional

from langchain_core.prompts import ChatPromptTemplate

from ..config import create_chat_llm, TEMPERATURE_RECOMMEND
from ..schemas import DatasetProfile, Recommendations

_SYSTEM = (
    "You are an ML model selector. Base all reasoning ONLY on the dataset "
    "context and the dataset report; do not invent facts. First infer whether "
    "the task is regression, classification, or forecasting, then recommend "
    "scikit-learn-compatible models appropriate for that task. Prefer simple, "
    "well-supported model names (e.g. 'Random Forest Regressor'). Your reasons "
    "are read by NON-TECHNICAL users who want clear, specific explanations."
)

_HUMAN = (
    "Target column: {target}\n\n"
    "Dataset context:\n{context}\n\n"
    "Dataset report (JSON):\n{report}\n\n"
    "{exclusions}"
    "Recommend exactly {n} models suitable for this dataset.\n\n"
    "For each model, write the 'reason' field as a DETAILED, PLAIN-ENGLISH explanation "
    "of 5-7 sentences aimed at a non-technical user. Cover ALL of the following:\n"
    "1. What this model IS — use a real-world analogy (e.g. 'like asking hundreds of "
    "experts and taking their majority vote').\n"
    "2. Why it fits THIS specific dataset — reference actual properties from the report "
    "(row count, column count, missing values, class balance, feature types).\n"
    "3. What advantages it offers for this goal — e.g. handles outliers, works with "
    "mixed feature types, good with limited data.\n"
    "4. One honest trade-off or limitation.\n"
    "5. What result to expect — e.g. strong performance expected because data is clean, "
    "or moderate because few rows are available.\n"
    "Never use jargon without immediately defining it. Never repeat generic phrases "
    "that apply to every model — be specific to THIS dataset and goal.\n\n"
    "Optionally include starting hyperparameters."
)


def recommend_models(
    profile: DatasetProfile,
    context: str,
    target: str,
    *,
    n: int = 3,
    exclude: Optional[List[str]] = None,
    model: Optional[str] = None,
) -> Recommendations:
    """Return structured model recommendations.

    Args:
        profile: the dataset profile (its ``raw`` report is sent to the LLM).
        context: enriched dataset context (goal + clarification answers).
        target: target column name.
        n: number of models to recommend.
        exclude: model names to avoid (already-validated models on re-recommend).
        model: optional LLM model override.
    """
    llm = create_chat_llm(temperature=TEMPERATURE_RECOMMEND, **({"model": model} if model else {}))
    structured = llm.with_structured_output(Recommendations)

    exclusions = ""
    if exclude:
        exclusions = (
            "Do NOT recommend any of these already-evaluated models: "
            f"{', '.join(exclude)}.\n\n"
        )

    prompt = ChatPromptTemplate.from_messages([("system", _SYSTEM), ("human", _HUMAN)])
    chain = prompt | structured

    report_str = json.dumps(profile.raw or profile.model_dump(exclude={"raw"}), indent=2, default=str)
    result = chain.invoke({
        "target": target,
        "context": context or "(none provided)",
        "report": report_str,
        "exclusions": exclusions,
        "n": n,
    })
    return result  # already a validated Recommendations
