"""
Dataset-context clarification questions via structured output.

This powers the new ``clarify`` node: after profiling, the LLM inspects the
dataset metadata + the user's initial goal and asks targeted questions to
maximise context quality before preprocessing/recommendation — mirroring the
assistant's own question/options UX.
"""
from __future__ import annotations

import json
from typing import List, Optional

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from ..config import create_chat_llm, TEMPERATURE_RECOMMEND
from ..schemas import ClarificationQuestion, DatasetProfile


class _ClarificationQuestions(BaseModel):
    """Structured-output container (with_structured_output needs a single model)."""
    questions: List[ClarificationQuestion] = Field(default_factory=list)


_SYSTEM = (
    "You are a senior data scientist scoping a modeling task. Given dataset "
    "metadata and the user's stated goal, ask the FEWEST high-value clarifying "
    "questions whose answers would most improve preprocessing and model choice "
    "(e.g. time granularity for forecasting, whether an ID-like column is a "
    "feature, the real prediction objective, leakage risks, class definitions). "
    "Only ask what the metadata does not already make obvious. For each question "
    "provide a short header chip, the question, and 2-4 concrete suggested "
    "options. Ask at most {max_q} questions; ask none if the context is already "
    "sufficient."
)

_HUMAN = (
    "Target column: {target}\n\n"
    "User's goal/context:\n{goal}\n\n"
    "Dataset metadata (JSON):\n{metadata}\n\n"
    "Produce the clarifying questions."
)


def generate_clarifying_questions(
    profile: DatasetProfile,
    target: str,
    goal: str,
    *,
    max_questions: int = 3,
    model: Optional[str] = None,
) -> List[ClarificationQuestion]:
    """Return a (possibly empty) list of clarifying questions for the user."""
    llm = create_chat_llm(temperature=TEMPERATURE_RECOMMEND, **({"model": model} if model else {}))
    structured = llm.with_structured_output(_ClarificationQuestions)

    prompt = ChatPromptTemplate.from_messages([("system", _SYSTEM), ("human", _HUMAN)])
    chain = prompt | structured

    metadata = json.dumps(profile.raw or profile.model_dump(exclude={"raw"}), indent=2, default=str)
    result = chain.invoke({
        "target": target,
        "goal": goal or "(none provided)",
        "metadata": metadata,
        "max_q": max_questions,
    })
    return (result.questions or [])[:max_questions]
