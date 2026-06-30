"""
Central configuration for the IntelliModel backend.

This is the single source of truth for:
  * the Anthropic LLM factory (``create_chat_llm``)
  * model / endpoint defaults (env-overridable)
  * canonical filesystem paths

It replaces the old ``backend/llm_config.py``. The legacy module still exists
for the not-yet-migrated agents; once Phase 3 lands, those imports move here.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Final

from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
# backend/intellimodel/config.py -> parents[1] == backend/
BACKEND_DIR: Final[Path] = Path(__file__).resolve().parents[1]
PROJECT_ROOT: Final[Path] = BACKEND_DIR.parent
RUNS_DIR: Final[Path] = BACKEND_DIR / "runs"
DATA_DIR: Final[Path] = BACKEND_DIR / "data"

# Load env from project root and backend/ (root takes priority for shared keys,
# but we load backend last so a backend-local .env can override during dev).
load_dotenv(PROJECT_ROOT / ".env")
load_dotenv(BACKEND_DIR / ".env")

# ---------------------------------------------------------------------------
# LLM configuration
# ---------------------------------------------------------------------------
# NOTE: the concrete model is driven by the CLAUDE_MODEL env var so it can be
# upgraded without code changes. The default mirrors the legacy config.
DEFAULT_LLM_MODEL: Final[str] = os.getenv("CLAUDE_MODEL", "claude-3-5-sonnet-latest")
DEFAULT_LLM_ENDPOINT: Final[str] = os.getenv("CLAUDE_BASE_URL", "https://api.anthropic.com")

# Default per-call temperatures. Code generation wants determinism; the
# recommender benefits from a little diversity (matches the legacy 0.2).
TEMPERATURE_DETERMINISTIC: Final[float] = 0.0
TEMPERATURE_RECOMMEND: Final[float] = 0.2


def create_chat_llm(
    model: str = DEFAULT_LLM_MODEL,
    endpoint: str = DEFAULT_LLM_ENDPOINT,
    temperature: float = TEMPERATURE_DETERMINISTIC,
) -> ChatAnthropic:
    """Return a configured ``ChatAnthropic`` instance.

    ``ANTHROPIC_API_KEY`` is read from the environment by LangChain. The
    ``endpoint`` argument is preserved for compatibility with legacy call sites
    and is passed through as ``base_url`` when set.
    """
    kwargs: dict = {"model": model, "temperature": temperature}
    if endpoint:
        kwargs["base_url"] = endpoint
    return ChatAnthropic(**kwargs)


def job_dir(job_id: str) -> Path:
    """Return (creating if needed) the per-job working directory with stage subdirs.

    All run state for a job is isolated under ``runs/{job_id}/`` — there are no
    shared agent-level working directories in the new architecture.
    """
    base = RUNS_DIR / job_id
    for sub in ("preprocessing", "validation", "training", "improvement", "deployment"):
        (base / sub).mkdir(parents=True, exist_ok=True)
    return base
