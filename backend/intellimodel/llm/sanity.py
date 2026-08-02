"""
Post-validation sanity check.

Combines fast rule-based heuristics with an LLM code-review pass to detect
common ML quality problems before the user proceeds to training:

  1. target_encoding_leakage  — encoding computed on full dataset (before split)
  2. scale_mismatch           — log-transformed target, metrics on wrong scale
  3. near_perfect_suspicious  — R²/F1 ≥ 0.97 with no obvious domain reason
  4. train_test_leakage       — any target-derived feature uses all rows
  5. overfitting              — train metric >> test metric gap

Only triggers the LLM call when at least one rule fires (cheap fast path for
clean runs).
"""
from __future__ import annotations

import json
from typing import List, Optional

from langchain_core.prompts import ChatPromptTemplate

from ..config import create_chat_llm
from ..schemas import (
    DatasetProfile,
    ModelMetrics,
    SanityCheckResult,
    SanityIssue,
    TaskType,
)

# ---------------------------------------------------------------------------
# Rule-based fast checks
# ---------------------------------------------------------------------------

def _rule_checks(metrics: ModelMetrics, tt: TaskType) -> List[SanityIssue]:
    issues: List[SanityIssue] = []

    r2 = metrics.r2
    mape = metrics.mape
    f1 = metrics.f1
    accuracy = metrics.accuracy
    train_r2 = metrics.train_r2
    train_acc = metrics.train_accuracy

    # ── Regression ──────────────────────────────────────────────────────────
    if tt == TaskType.regression:
        if r2 is not None and r2 >= 0.97:
            issues.append(SanityIssue(
                category="near_perfect_suspicious",
                severity="high",
                description=f"R² = {r2:.4f} is suspiciously near-perfect for a real-world dataset.",
                evidence=f"R² jumped to {r2:.4f}. On real-world housing/tabular data this almost never happens without data leakage.",
                suggested_fix=(
                    "Verify target encoding is computed ONLY on training rows, not the full dataset. "
                    "Also verify the target column is not indirectly present as another feature."
                ),
            ))

        if r2 is not None and mape is not None and r2 > 0.90 and mape > 0.40:
            issues.append(SanityIssue(
                category="scale_mismatch",
                severity="high",
                description=f"R² = {r2:.4f} is very high but MAPE = {mape:.4f} ({mape*100:.1f}%) is very bad — these two metrics are on different scales.",
                evidence=(
                    "R² near 1.0 and MAPE > 40% cannot coexist unless: (a) R² is computed on "
                    "log-transformed target values while MAPE is computed on original scale, or "
                    "(b) there is data leakage inflating R² while MAPE reflects true error."
                ),
                suggested_fix=(
                    "If log1p was applied to the target: ensure ALL metrics (MAE, RMSE, MAPE, R²) "
                    "are computed AFTER applying np.expm1() to both predictions and actuals. "
                    "Never mix log-scale predictions with original-scale targets in metric calls."
                ),
            ))

        if train_r2 is not None and r2 is not None and (train_r2 - r2) > 0.15:
            issues.append(SanityIssue(
                category="overfitting",
                severity="medium",
                description=f"Train R² = {train_r2:.4f} vs test R² = {r2:.4f} — gap of {train_r2 - r2:.4f} suggests overfitting.",
                evidence=f"Train-test R² gap > 0.15 is a classic overfitting signal.",
                suggested_fix=(
                    "Add regularisation (reduce max_depth, increase min_samples_leaf for trees; "
                    "increase alpha for linear models). Consider cross-validation instead of a "
                    "single train/test split to get a more stable estimate."
                ),
            ))

    # ── Classification ───────────────────────────────────────────────────────
    elif tt == TaskType.classification:
        for label, val in [("F1", f1), ("Accuracy", accuracy)]:
            if val is not None and val >= 0.98:
                issues.append(SanityIssue(
                    category="near_perfect_suspicious",
                    severity="high",
                    description=f"{label} = {val:.4f} is suspiciously near-perfect.",
                    evidence=f"{label} ≥ 0.98 on a real-world dataset almost always indicates leakage or a trivial dataset.",
                    suggested_fix=(
                        "Check that no target-derived features (encoded labels, target means) "
                        "were computed on the full dataset. Ensure the target column was not "
                        "included as a feature. Verify the train/test split precedes all feature engineering."
                    ),
                ))
                break

        if train_acc is not None and accuracy is not None and (train_acc - accuracy) > 0.10:
            issues.append(SanityIssue(
                category="overfitting",
                severity="medium",
                description=f"Train accuracy = {train_acc:.4f} vs test accuracy = {accuracy:.4f} — gap suggests overfitting.",
                evidence="Train-test accuracy gap > 0.10.",
                suggested_fix="Add class_weight='balanced', reduce model complexity, or use cross-validation.",
            ))

    return issues


def _is_suspicious(metrics: ModelMetrics, tt: TaskType) -> bool:
    """Quick check — should we bother calling the LLM?"""
    if tt == TaskType.regression:
        if metrics.r2 is not None and metrics.r2 >= 0.90:
            return True
        if metrics.r2 is not None and metrics.mape is not None and metrics.r2 > 0.7 and metrics.mape > 0.50:
            return True
    elif tt == TaskType.classification:
        if metrics.f1 is not None and metrics.f1 >= 0.95:
            return True
        if metrics.accuracy is not None and metrics.accuracy >= 0.95:
            return True
    return False


# ---------------------------------------------------------------------------
# LLM code-review pass
# ---------------------------------------------------------------------------

_SYSTEM = (
    "You are a senior ML engineer reviewing preprocessing and validation code "
    "for data-quality problems. Be specific and concise. Only report REAL issues "
    "with clear evidence from the code — do not invent problems."
)

_HUMAN = """\
Validation metrics for {model_name} ({task_type}):
{metrics_json}

--- PREPROCESSING CODE ---
{preprocessing_code}

--- VALIDATION CODE ---
{validation_code}

Identify data-quality issues in this code that explain suspicious metrics.
Focus on:
1. target_encoding_leakage — target encoding / mean-encoding computed on the FULL dataframe
   (before train/test split), e.g. df.groupby(col)[target].transform('mean') applied to all rows.
2. scale_mismatch — log1p applied to the target but metrics (MAE, MAPE, RMSE) computed on
   log-scale predictions instead of reverting with np.expm1().
3. train_test_leakage — any feature that directly or indirectly encodes the test target.
4. overfitting — model complexity too high, no regularisation, or tiny test set.

Return JSON only — a list of issue objects with these exact keys:
  category, severity ("high"/"medium"/"low"), description, evidence, suggested_fix

If no issues found, return [].
Example: [{{"category": "target_encoding_leakage", "severity": "high", ...}}]
"""


def _llm_code_review(
    metrics: ModelMetrics,
    tt: TaskType,
    preprocessing_code: str,
    validation_code: str,
    model_name: str,
) -> List[SanityIssue]:
    if not preprocessing_code.strip() and not validation_code.strip():
        return []

    llm = create_chat_llm()
    prompt = ChatPromptTemplate.from_messages([("system", _SYSTEM), ("human", _HUMAN)])
    chain = prompt | llm

    try:
        response = chain.invoke({
            "model_name": model_name,
            "task_type": tt.value,
            "metrics_json": json.dumps(metrics.model_dump(exclude_none=True), indent=2),
            "preprocessing_code": preprocessing_code[:6000],   # cap to avoid huge tokens
            "validation_code": validation_code[:4000],
        })
        raw = response.content if hasattr(response, "content") else str(response)

        # Extract JSON list from the response
        import re
        m = re.search(r"\[.*\]", raw, re.DOTALL)
        if not m:
            return []
        data = json.loads(m.group(0))
        issues = []
        for item in (data or []):
            if not isinstance(item, dict):
                continue
            issues.append(SanityIssue(
                category=str(item.get("category", "unknown")),
                severity=str(item.get("severity", "medium")),
                description=str(item.get("description", "")),
                evidence=str(item.get("evidence", "")),
                suggested_fix=str(item.get("suggested_fix", "")),
            ))
        return issues
    except Exception:
        return []


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def diagnose_validation_quality(
    metrics: ModelMetrics,
    task_type: TaskType,
    preprocessing_code: str,
    validation_code: str,
    model_name: str,
    profile: Optional[DatasetProfile] = None,
) -> SanityCheckResult:
    """Return a SanityCheckResult for the given validation metrics and code.

    Fast rule-based checks always run; the LLM code-review pass runs only when
    metrics look suspicious (reduces cost for normal, clean runs).
    """
    issues = _rule_checks(metrics, task_type)

    if _is_suspicious(metrics, task_type):
        llm_issues = _llm_code_review(
            metrics, task_type, preprocessing_code, validation_code, model_name
        )
        # Merge: avoid duplicate categories
        existing_cats = {i.category for i in issues}
        for li in llm_issues:
            if li.category not in existing_cats:
                issues.append(li)
                existing_cats.add(li.category)

    if not issues:
        return SanityCheckResult(
            has_issues=False,
            overall_severity="none",
            issues=[],
            summary="No quality issues detected. Metrics look consistent and the code appears clean.",
        )

    sev_rank = {"high": 3, "medium": 2, "low": 1}
    issues.sort(key=lambda x: sev_rank.get(x.severity, 0), reverse=True)
    top_sev = issues[0].severity

    cats = ", ".join(dict.fromkeys(i.category.replace("_", " ") for i in issues))
    summary = (
        f"{len(issues)} issue(s) detected ({top_sev} severity): {cats}. "
        "Review the details below before proceeding — these problems likely explain the unusual metrics."
    )

    return SanityCheckResult(
        has_issues=True,
        overall_severity=top_sev,
        issues=issues,
        summary=summary,
    )
