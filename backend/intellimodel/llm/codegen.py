"""
Code-generation chains.

Ports the legacy code-gen prompts (preprocessing_code_generator, model_vc_gen,
generate_full_training_code, improved_code_gen) into one module. All return
cleaned, ready-to-run Python via ``clean_generated_code``. Validation/improved
code now emits the machine-readable metrics line (see ``llm.metrics``) instead
of free-form ``MAE: x`` prints.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate

from ..config import create_chat_llm
from ..schemas import PreprocessingPlan, TaskType
from ..utils.code import clean_generated_code
from .metrics import metrics_emit_instructions


# ---------------------------------------------------------------------------
# Preprocessing code
# ---------------------------------------------------------------------------
_PREPROCESS_SYSTEM = (
    "You are an expert Python ML engineer. Write ONLY valid, production-ready "
    "Python code. Strictly follow the preprocessing steps in the JSON; do not "
    "invent steps or change their order. Use pandas, numpy, and scikit-learn "
    "only. CRITICAL: the target column MUST be preserved and included in the "
    "final saved CSV together with the processed features — never drop it."
)

_PREPROCESS_USER = (
    "Here is the preprocessing plan (JSON):\n\n{plan_json}\n\n"
    "Generate Python code that:\n"
    "- Loads the dataset from this absolute path: '{dataset_full_path}'. "
    "Use encoding='utf-8', falling back to 'latin-1' on UnicodeDecodeError.\n"
    "- Drops ID-like columns (name contains id/index, or numeric with n_unique == len(df)), "
    "but NEVER the target column.\n"
    "- Drops duplicate rows before transformations.\n"
    "- Parses date-like string columns with pd.to_datetime(errors='coerce') and extracts "
    "year/month/day/dayofweek/quarter plus cyclical sin/cos for month and dayofweek, then "
    "drops the original string date column. Do NOT treat low-cardinality year-like integers as dates.\n"
    "- Drops free-text string columns (unique ratio > 0.5) unless they are the target.\n"
    "- Applies the plan steps in the exact order given.\n"
    "- Saves output to 'processed_output.csv' in the SAME FOLDER AS THE SCRIPT "
    "(use Path(__file__).parent / 'processed_output.csv').\n"
    "- The saved CSV includes BOTH processed features AND the untransformed target (target appears exactly once), "
    "with the same row count (after dedup) and original row order. Do NOT drop rows for outliers — clip/Winsorize instead.\n"
    "- Does NOT change column names except for newly extracted date features.\n"
    "Return ONLY pure Python code, no markdown, no explanations."
)


def generate_preprocessing_code(
    plan: PreprocessingPlan,
    dataset_path: str | Path,
    *,
    model: Optional[str] = None,
) -> str:
    llm = create_chat_llm(**({"model": model} if model else {}))
    prompt = ChatPromptTemplate.from_messages([("system", _PREPROCESS_SYSTEM), ("user", _PREPROCESS_USER)])
    chain = prompt | llm | StrOutputParser()
    raw = chain.invoke({
        "plan_json": plan.model_dump_json(indent=2),
        "dataset_full_path": str(Path(dataset_path).resolve()),
    })
    return clean_generated_code(raw)


# ---------------------------------------------------------------------------
# Validation / testing code
# ---------------------------------------------------------------------------
_VALIDATION_TEMPLATE = """
You are an ML testing code generator.
Base everything ONLY on the dataset context, dataset report, and the recommended ML model below.
Do NOT invent columns or metadata.

Task type: {task_type}

Write Python code that:
- Imports json at the top.
- Loads the cleaned dataset from the exact path: {dataset_file}
- Drops any columns listed in id_columns (likely identifier/leakage columns): {id_columns}
- Splits into train/test (80/20). For forecasting use the FIRST 80% rows as train (no shuffle).
- Encodes categorical columns if needed (based on the report).
- Trains this model: {model}
- Evaluates on BOTH the train split and the test split.
- {metric_instructions}
- Also print the trained feature column names exactly as:
  FEATURE_COLUMNS: <json_list_of_column_names>
  (this lets the inference endpoint know the exact column order).

STRICT RULES:
- OUTPUT ONLY PYTHON CODE. No comments, no markdown, no explanations.
- Use the exact absolute path provided in pd.read_csv().

Dataset Context:
{context}

Dataset Report:
{report}
"""


def generate_validation_code(
    model_name: str,
    task_type: TaskType | str,
    dataset_file: str | Path,
    context: str,
    report: str | dict,
    *,
    id_columns: Optional[List[str]] = None,
    model: Optional[str] = None,
) -> str:
    llm = create_chat_llm(temperature=0.1, **({"model": model} if model else {}))
    prompt = ChatPromptTemplate.from_template(_VALIDATION_TEMPLATE)
    chain = prompt | llm | StrOutputParser()
    report_str = report if isinstance(report, str) else json.dumps(report, indent=2, default=str)
    raw = chain.invoke({
        "model": model_name,
        "context": context,
        "report": report_str,
        "dataset_file": str(Path(dataset_file).resolve()),
        "task_type": task_type.value if isinstance(task_type, TaskType) else str(task_type),
        "metric_instructions": metrics_emit_instructions(task_type),
        "id_columns": json.dumps(id_columns or []),
    })
    return clean_generated_code(raw)


# ---------------------------------------------------------------------------
# Full-dataset training conversion
# ---------------------------------------------------------------------------
_FULL_TRAIN_TEMPLATE = """
You are an expert ML code refactorer.

Convert the following VALIDATION TESTING code into FULL DATASET TRAINING code.

STRICT RULES:
- Remove train/test split and any evaluation/metric printing.
- Train the model on the FULL dataset only.
- Do NOT change the model type, hyperparameters, or imports.
- Do NOT add preprocessing (no get_dummies/encoding/scaling/column drops) — the CSV is already preprocessed.
- Use exactly: X = df.drop(columns=[target_column]); y = df[target_column]
- Keep the variable holding the fitted estimator named `model`.

Return ONLY the final Python code.

Code:
{code}
"""


def convert_to_full_training_code(
    validation_code: str,
    *,
    model: Optional[str] = None,
) -> str:
    llm = create_chat_llm(temperature=0.1, **({"model": model} if model else {}))
    prompt = ChatPromptTemplate.from_template(_FULL_TRAIN_TEMPLATE)
    chain = prompt | llm | StrOutputParser()
    return clean_generated_code(chain.invoke({"code": validation_code}))


def append_pkl_save(code: str, model_name: str, pkl_filename: str) -> str:
    """Append a joblib.dump block saving the fitted ``model`` to ``pkl_filename``."""
    block = f'''
# --- persist trained model (appended by IntelliModel) ---
import joblib
from pathlib import Path as _Path
_out_path = _Path(__file__).resolve().parent / "{pkl_filename}"
joblib.dump(model, _out_path)
print(f"MODEL SAVED: {{_out_path}}")
'''
    return code.rstrip() + "\n" + block.strip() + "\n"


# ---------------------------------------------------------------------------
# Improved validation code
# ---------------------------------------------------------------------------
_IMPROVED_TEMPLATE = """
You are an expert ML engineer. Improve the following VALIDATION code by applying
the improvement steps below. Keep the SAME model type and the SAME train/test
evaluation protocol so the result is comparable to the baseline.

Improvement steps:
{steps}

Task type: {task_type}

Requirements for the improved script:
- Keep loading the same dataset and the same 80/20 (or time-based) split.
- Apply the improvement steps (feature engineering / hyperparameter tuning within
  the same model family / cross-validation as advised).
- {metric_instructions}
- Also print FEATURE_COLUMNS: <json_list_of_column_names>.

OUTPUT ONLY PYTHON CODE. No markdown, no explanations.

Baseline validation code:
{code}
"""


def generate_improved_code(
    validation_code: str,
    steps: str,
    task_type: TaskType | str,
    *,
    model: Optional[str] = None,
) -> str:
    llm = create_chat_llm(temperature=0.1, **({"model": model} if model else {}))
    prompt = ChatPromptTemplate.from_template(_IMPROVED_TEMPLATE)
    chain = prompt | llm | StrOutputParser()
    raw = chain.invoke({
        "steps": steps,
        "task_type": task_type.value if isinstance(task_type, TaskType) else str(task_type),
        "metric_instructions": metrics_emit_instructions(task_type),
        "code": validation_code,
    })
    return clean_generated_code(raw)
