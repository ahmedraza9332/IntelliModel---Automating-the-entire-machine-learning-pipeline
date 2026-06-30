"""
Code-string cleaning helpers.

A single implementation of fence-stripping and non-printable sanitisation,
replacing the four subtly-different copies that lived in the legacy runners
(model_vc_gen, run_validation_code_with_llm, run_full_training_code_with_llm,
improved_code_gen, preprocessing_code_generator).
"""
from __future__ import annotations

import re

# Matches an opening fence with an optional language tag (```python, ```py, ```)
# at the very start of (a stripped) block, and the trailing fence.
_OPENING_FENCE = re.compile(r"^\s*```[a-zA-Z0-9_+-]*\s*\n")
_TRAILING_FENCE = re.compile(r"\n?```\s*$")
# Fallback: a fenced block anywhere in the text.
_FENCED_BLOCK = re.compile(r"```[a-zA-Z0-9_+-]*\s*\n(.*?)\n?```", re.DOTALL)


def strip_code_fences(text: str) -> str:
    """Return executable code with any Markdown code fences removed.

    Handles the common LLM responses:
      * a single fenced block (```python ... ```)
      * fences with no language tag
      * leading prose followed by a fenced block
      * already-clean code (returned unchanged apart from trimming)
    """
    if not text:
        return ""
    s = text.strip()

    # If the whole thing is one fenced block, strip the opening + trailing fence.
    if s.startswith("```"):
        s = _OPENING_FENCE.sub("", s, count=1)
        s = _TRAILING_FENCE.sub("", s)
        return s.strip()

    # Otherwise, if there's a fenced block embedded in prose, extract the first.
    m = _FENCED_BLOCK.search(s)
    if m:
        return m.group(1).strip()

    return s


def sanitize_non_printable(text: str) -> str:
    """Drop characters that break ``exec``/file writes while preserving code.

    Keeps tab/newline/carriage-return and all printable Unicode; removes other
    C0/C1 control characters and the BOM that occasionally prefixes LLM output.
    """
    if not text:
        return ""
    text = text.lstrip("﻿")  # strip BOM if present
    return "".join(
        ch for ch in text
        if ch in "\t\n\r" or (ord(ch) >= 32 and ord(ch) != 127)
    )


def clean_generated_code(text: str) -> str:
    """Full pipeline: strip fences then sanitise. The canonical entry point."""
    return sanitize_non_printable(strip_code_fences(text))
