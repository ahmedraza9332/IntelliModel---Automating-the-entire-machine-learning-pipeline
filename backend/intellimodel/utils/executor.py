"""
Unified self-healing Python executor.

This single implementation replaces the four near-duplicate "generate code ->
run -> on error ask the LLM to fix -> retry" loops in the legacy runners
(run_preprocessing_with_llm, run_validation_code_with_llm,
run_full_training_code_with_llm, improved_code_runner).

Design improvements over the legacy versions:
  * Each fix attempt is written to a NEW versioned file (``*_fix1.py`` …) so
    the original generated code and every repair are preserved as an audit
    trail — the legacy code overwrote the file in place.
  * A real subprocess ``timeout`` (the legacy code only had an API-level
    30-minute guard).
  * ``stdin`` is wired to DEVNULL so generated scripts that accidentally call
    ``input()`` fail fast instead of hanging.
  * Output can be streamed live via the ``on_log`` callback.
"""
from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional

from .code import clean_generated_code

# A fixer takes (current_code, error_text) and returns repaired code.
FixFn = Callable[[str, str], str]

DEFAULT_TIMEOUT_SECONDS = 600

# Substrings that mark an env var as a secret. LLM-generated code is untrusted,
# so we never expose these to the subprocess — a prompt-injected script must not
# be able to read the Anthropic key, Google OAuth client id, DB paths, etc. and
# exfiltrate them. Matching is case-insensitive substring on the var NAME.
_SECRET_ENV_MARKERS = (
    "KEY", "SECRET", "TOKEN", "PASSWORD", "PASSWD", "CREDENTIAL",
    "ANTHROPIC", "OPENAI", "GOOGLE_OAUTH", "AWS_", "AZURE", "SQLITE_PATH",
    "MASTER_MEMORY", "SESSION", "COOKIE",
)


def safe_subprocess_env(overrides: Optional[dict] = None) -> dict:
    """Return an environment for running untrusted generated code.

    Starts from the current process environment (so Python, PATH, and OS
    essentials still work) but strips any variable whose name looks like a
    secret. Callers may pass ``overrides`` to add back specific vars a script
    legitimately needs.
    """
    env = {
        k: v
        for k, v in os.environ.items()
        if not any(marker in k.upper() for marker in _SECRET_ENV_MARKERS)
    }
    if overrides:
        env.update(overrides)
    return env


@dataclass
class ExecutionResult:
    success: bool
    stdout: str = ""
    stderr: str = ""
    code_path: Optional[Path] = None      # the last script that was executed
    attempts: int = 0                     # total runs performed
    error: Optional[str] = None           # final error text if not successful
    attempt_paths: List[Path] = field(default_factory=list)  # every version written

    @property
    def combined_output(self) -> str:
        return f"{self.stdout}\n{self.stderr}".strip()


def _versioned_path(workdir: Path, script_name: str, attempt: int) -> Path:
    """attempt 0 -> script_name; attempt n>0 -> '{stem}_fix{n}{suffix}'."""
    p = Path(script_name)
    if attempt == 0:
        return workdir / p.name
    return workdir / f"{p.stem}_fix{attempt}{p.suffix}"


def _run_once(
    code: str,
    path: Path,
    *,
    timeout: int,
    env: Optional[dict],
    on_log: Optional[Callable[[str], None]],
) -> subprocess.CompletedProcess | subprocess.TimeoutExpired:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(code, encoding="utf-8")
    if on_log:
        on_log(f"[exec] running {path.name}\n")
    # Untrusted generated code: never inherit the raw parent environment (which
    # holds API keys). Use a secret-scrubbed copy unless the caller supplied one.
    run_env = env if env is not None else safe_subprocess_env()
    try:
        return subprocess.run(
            [sys.executable, str(path)],
            cwd=str(path.parent),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=run_env,
        )
    except subprocess.TimeoutExpired as exc:
        return exc


def execute_python_with_self_heal(
    code: str,
    *,
    workdir: Path,
    script_name: str,
    fixer: Optional[FixFn] = None,
    max_retries: int = 3,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
    env: Optional[dict] = None,
    on_log: Optional[Callable[[str], None]] = None,
) -> ExecutionResult:
    """Write ``code`` to ``workdir/script_name`` and run it, self-healing on error.

    Args:
        code: the Python source to execute (fences/non-printables are cleaned).
        workdir: directory to run in (becomes the script's cwd).
        script_name: base file name for the script (e.g. ``"Housing_test.py"``).
        fixer: optional callable to repair code on failure. If ``None``, no
            self-heal happens and a single attempt is made.
        max_retries: number of *repair* attempts after the initial run.
        timeout: per-attempt subprocess timeout in seconds.
        env: optional environment override passed to the subprocess.
        on_log: optional sink for live log lines.

    Returns:
        ExecutionResult with the final outcome and the full list of versions.
    """
    result = ExecutionResult(success=False)
    current_code = clean_generated_code(code)

    for attempt in range(max_retries + 1):
        path = _versioned_path(workdir, script_name, attempt)
        result.attempt_paths.append(path)
        result.code_path = path
        result.attempts = attempt + 1

        completed = _run_once(
            current_code, path, timeout=timeout, env=env, on_log=on_log
        )

        if isinstance(completed, subprocess.TimeoutExpired):
            err = f"Execution timed out after {timeout}s."
            result.stdout = completed.stdout or "" if isinstance(completed.stdout, str) else ""
            result.stderr = err
            result.error = err
        else:
            result.stdout = completed.stdout or ""
            result.stderr = completed.stderr or ""
            if on_log:
                if result.stdout:
                    on_log(result.stdout)
                if result.stderr:
                    on_log(result.stderr)
            if completed.returncode == 0:
                result.success = True
                result.error = None
                return result
            result.error = result.stderr or f"Exited with code {completed.returncode}."

        # Failed. Try to repair if we have a fixer and attempts remain.
        if fixer is None or attempt >= max_retries:
            break
        if on_log:
            on_log(f"[exec] attempt {attempt + 1} failed; requesting LLM fix…\n")
        try:
            current_code = clean_generated_code(fixer(current_code, result.error or ""))
        except Exception as fix_exc:  # fixer itself failed — stop, report cause
            result.error = f"Self-heal fixer failed: {fix_exc}"
            break

    return result


def make_llm_fixer(llm, extra_context: str = "") -> FixFn:
    """Build a :data:`FixFn` backed by an LLM debugging prompt.

    Consolidates the identical FIX_PROMPT chains scattered across the legacy
    runners into one place.
    """
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.prompts import ChatPromptTemplate

    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are an expert Python debugger. Fix the provided code so it runs "
            "without errors. Preserve the original intent, model type, and printed "
            "output format. Return ONLY the corrected Python code — no explanations, "
            "no markdown fences.",
        ),
        (
            "human",
            "The following Python code failed.\n\n"
            "ERROR:\n{error}\n\n"
            "{extra_context}\n\n"
            "CODE:\n{code}\n\n"
            "Return ONLY the corrected Python code.",
        ),
    ])
    chain = prompt | llm | StrOutputParser()

    def _fix(code: str, error: str) -> str:
        return chain.invoke({
            "error": error,
            "code": code,
            "extra_context": extra_context or "",
        })

    return _fix
