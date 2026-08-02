"""
Prediction service — the single shared predict path.

Used by the REST API, the MCP server, and the standalone deployment server.
A :class:`Predictor` is bound to one job and loads:
  * the trained ``.pkl`` artifact,
  * the processed-feature schema (from the job's processed CSV), and
  * the generated preprocessing code (for raw-input prediction).

Two entry points:
  * :meth:`predict_processed` — fast path; caller already has processed features.
  * :meth:`predict_raw`       — accepts original column values and runs them
    through the same preprocessing the model was trained on (sentinel-column
    trick, ported from the legacy deployment server).

Predictors are cached per job (invalidated when the artifact's mtime changes),
so repeated calls — including from MCP agents — reuse the loaded model.
"""
from __future__ import annotations

import re
import subprocess
import sys
import tempfile
from pathlib import Path
from threading import Lock
from typing import Any, Dict, List, Optional

import joblib
import pandas as pd

from .schemas import IntelliModelState, TaskType

SENTINEL_COL = "__inference_marker__"
SENTINEL_VAL = "__USER_INPUT_ROW__"


def _read_csv_resilient(path: str | Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path, encoding="utf-8")
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="latin-1")


class Predictor:
    def __init__(self, state: IntelliModelState):
        if not state.artifact_path or not Path(state.artifact_path).exists():
            raise FileNotFoundError(f"No trained artifact for job '{state.job_id}'.")
        if not state.processed_csv_path or not Path(state.processed_csv_path).exists():
            raise FileNotFoundError(f"Processed CSV missing for job '{state.job_id}'.")
        self.job_id = state.job_id
        self.target_column = state.target_column
        self.task_type: Optional[TaskType] = state.task_type
        self.artifact_path = Path(state.artifact_path)
        self.processed_csv_path = Path(state.processed_csv_path)
        self.dataset_path = Path(state.dataset_path) if state.dataset_path else None
        self.preprocessing_code_path = (
            Path(state.preprocessing_code_path) if state.preprocessing_code_path else None
        )
        self._model = joblib.load(self.artifact_path)
        # Feature schema = processed columns minus the target, in order.
        header = list(pd.read_csv(self.processed_csv_path, nrows=0).columns)
        self._feature_names = [c for c in header if c != self.target_column]

    # -- schema -------------------------------------------------------------
    def feature_names(self) -> List[str]:
        return list(self._feature_names)

    def raw_feature_names(self) -> List[str]:
        if not self.dataset_path or not self.dataset_path.exists():
            return []
        cols = list(pd.read_csv(self.dataset_path, nrows=0).columns)
        return [c for c in cols if c != self.target_column]

    # -- prediction ---------------------------------------------------------
    def _finalize(self, value: Any) -> Any:
        try:
            return float(value)
        except (TypeError, ValueError):
            return str(value)

    def predict_processed(self, row: Dict[str, Any]) -> Any:
        """Predict from already-processed feature values (fast path)."""
        missing = [c for c in self._feature_names if c not in row]
        if missing:
            raise ValueError(f"Missing processed features: {missing}")
        X = pd.DataFrame([{c: row[c] for c in self._feature_names}])[self._feature_names]
        return self._finalize(self._model.predict(X)[0])

    def predict_raw(self, raw_row: Dict[str, Any]) -> Any:
        """Predict from original column values (runs the training preprocessing)."""
        # Normalise categorical inputs: strip whitespace + title-case so user
        # entries like "one year" match training values like "One Year".
        normalised: Dict[str, Any] = {}
        if self.dataset_path and self.dataset_path.exists():
            orig_dtypes = _read_csv_resilient(self.dataset_path).dtypes
            for k, v in raw_row.items():
                if k in orig_dtypes and orig_dtypes[k] == object and isinstance(v, str):
                    normalised[k] = v.strip().title()
                else:
                    normalised[k] = v
        else:
            normalised = dict(raw_row)

        processed = self._run_preprocessing_on_raw(normalised)
        # Pass a DataFrame (not .values) so feature names are preserved.
        return self._finalize(self._model.predict(processed[self._feature_names])[0])

    # -- raw transform (sentinel trick) ------------------------------------
    def _run_preprocessing_on_raw(self, raw_row: Dict[str, Any]) -> pd.DataFrame:
        if not self.preprocessing_code_path or not self.preprocessing_code_path.exists():
            raise RuntimeError("Preprocessing code not available for raw prediction.")
        if not self.dataset_path or not self.dataset_path.exists():
            raise RuntimeError("Original training dataset not available for raw prediction.")

        original_df = _read_csv_resilient(self.dataset_path)
        if self.target_column not in original_df.columns:
            raise RuntimeError(f"Target '{self.target_column}' missing from training data.")

        target_series = original_df[self.target_column]
        if pd.api.types.is_numeric_dtype(target_series):
            placeholder = float(target_series.median())
        else:
            placeholder = target_series.mode(dropna=True).iloc[0]

        appended: Dict[str, Any] = {}
        for col in original_df.columns:
            if col == self.target_column:
                appended[col] = placeholder
                continue
            if col not in raw_row:
                raise RuntimeError(f"Raw input missing required feature: '{col}'")
            val = raw_row[col]
            dt = original_df[col].dtype
            try:
                if pd.api.types.is_integer_dtype(dt):
                    appended[col] = int(float(val))
                elif pd.api.types.is_float_dtype(dt):
                    appended[col] = float(val)
                elif pd.api.types.is_bool_dtype(dt):
                    appended[col] = val if isinstance(val, bool) else str(val).lower() in ("1", "true", "yes")
                else:
                    appended[col] = val
            except (TypeError, ValueError):
                appended[col] = val

        original_df[SENTINEL_COL] = ""
        appended[SENTINEL_COL] = SENTINEL_VAL
        combined = pd.concat(
            [original_df, pd.DataFrame([appended], columns=original_df.columns)],
            ignore_index=True,
        )

        tmp_dir = Path(tempfile.mkdtemp(prefix="intellimodel_pred_"))
        try:
            input_csv = tmp_dir / "input.csv"
            combined.to_csv(input_csv, index=False, encoding="utf-8")
            patched = _patch_preprocessing_code(
                self.preprocessing_code_path.read_text(encoding="utf-8"), str(input_csv)
            )
            script = tmp_dir / "preprocess.py"
            script.write_text(patched, encoding="utf-8")
            from .utils.executor import safe_subprocess_env
            result = subprocess.run(
                [sys.executable, str(script)],
                capture_output=True, text=True, timeout=120, cwd=str(tmp_dir),
                stdin=subprocess.DEVNULL, env=safe_subprocess_env(),
            )
            if result.returncode != 0:
                raise RuntimeError(f"Preprocessing failed:\n{result.stderr[-2000:]}")
            out_csv = tmp_dir / "processed_output.csv"
            if not out_csv.exists():
                raise FileNotFoundError("Preprocessing did not produce processed_output.csv.")
            df_out = pd.read_csv(out_csv, encoding="utf-8")

            if SENTINEL_COL in df_out.columns:
                rows = df_out[df_out[SENTINEL_COL] == SENTINEL_VAL]
                if rows.empty:
                    raise RuntimeError("Preprocessing dropped the inference row (sentinel lost).")
                user = rows.iloc[[0]].drop(columns=[SENTINEL_COL])
            else:
                if len(df_out) == 0:
                    raise RuntimeError("Preprocessing produced an empty output.")
                user = df_out.iloc[[-1]].copy()

            if self.target_column in user.columns:
                user = user.drop(columns=[self.target_column])
            for col in self._feature_names:
                if col not in user.columns:
                    user[col] = 0

            # Fill any NaN that preprocessing left (e.g. unseen category in
            # get_dummies) with the column mean from the processed training data.
            if user.isnull().any().any():
                train_means = pd.read_csv(self.processed_csv_path, encoding="utf-8").drop(
                    columns=[self.target_column], errors="ignore"
                ).mean(numeric_only=True)
                user = user.fillna(train_means).fillna(0)

            return user[self._feature_names]
        finally:
            import shutil
            shutil.rmtree(tmp_dir, ignore_errors=True)


def _patch_preprocessing_code(original_code: str, input_csv_path: str) -> str:
    """Patch generated preprocessing code for single-row inference.

    Ported from the legacy deployment server: redirect the first read_csv to the
    combined CSV, protect the sentinel row through drop_duplicates, neutralise
    uniqueness assertions, and ensure the sentinel column survives to the output.
    """
    safe_input = input_csv_path.replace("\\", "\\\\")
    patched = re.sub(
        r"pd\.read_csv\([\s\S]*?\)",
        f"pd.read_csv(r'{safe_input}', encoding='utf-8')",
        original_code, count=1,
    )

    patched = (
        f"# --- IntelliModel inference: sentinel init ---\n"
        f"_inference_sentinel_col = {SENTINEL_COL!r}\n"
        f"_inference_sentinel_vals = None\n"
    ) + patched

    capture = (
        f"\nif _inference_sentinel_col in df.columns:\n"
        f"    _inference_sentinel_vals = df[_inference_sentinel_col].copy()\n"
    )
    pos = patched.find("pd.read_csv(r'")
    if pos != -1:
        scan = pos
        inject = None
        while scan < len(patched):
            nl = patched.find("\n", scan)
            if nl == -1:
                inject = len(patched); break
            start = nl + 1
            nxt = patched.find("\n", start)
            if nxt == -1:
                nxt = len(patched)
            line = patched[start:nxt]
            s = line.strip()
            if not s or s.startswith("#"):
                scan = start; continue
            if line and line[0] not in " \t":
                if re.match(r"^(except|else|finally)\b", line):
                    scan = start; continue
                inject = start; break
            scan = start
        if inject is not None:
            patched = patched[:inject] + capture + patched[inject:]

    # Fix: isocalendar() returns nullable UInt32 — .astype(int) crashes on NaT rows.
    # Replace .week/.day/.month/.year.astype(int) with a NaN-safe version.
    patched = re.sub(
        r"\.(week|day|month|year|hour|minute|second|dayofweek|dayofyear|quarter)\s*\.\s*astype\s*\(\s*int\s*\)",
        r".\1.astype(float).fillna(0).astype(int)",
        patched,
    )
    # Same pattern but via isocalendar() — returns a DataFrame, .week is already nullable int.
    patched = re.sub(
        r"\.isocalendar\(\)\s*\.\s*(week|day|year)\s*\.\s*astype\s*\(\s*int\s*\)",
        r".isocalendar().\1.astype(float).fillna(0).astype(int)",
        patched,
    )

    patched = re.sub(
        r"(df)\s*=\s*\1\.drop_duplicates\(\s*\)",
        r"\1 = \1.drop_duplicates(subset=[c for c in \1.columns if c != " + repr(SENTINEL_COL) + "])",
        patched,
    )
    patched = re.sub(
        r"(df)\.drop_duplicates\(\s*inplace\s*=\s*True\s*\)",
        r"\1.drop_duplicates(subset=[c for c in \1.columns if c != " + repr(SENTINEL_COL) + "], inplace=True)",
        patched,
    )
    patched = re.sub(
        r"^\s*assert\b[^\n]*(?:nunique|unique\(\))[^\n]*(?:==|!=)[^\n]*(?:len\s*\(|nunique|shape)[^\n]*\n",
        "    pass  # inference: uniqueness assertion skipped\n",
        patched, flags=re.MULTILINE,
    )

    m = re.search(r"(\w+)\s*\.to_csv\(", patched)
    if m:
        save_var = m.group(1)
        reattach = (
            f"\nif _inference_sentinel_vals is not None:\n"
            f"    try:\n"
            f"        {save_var}[{SENTINEL_COL!r}] = ''\n"
            f"        if len({save_var}) > 0:\n"
            f"            {save_var}.iloc[-1, {save_var}.columns.get_loc({SENTINEL_COL!r})] = {SENTINEL_VAL!r}\n"
            f"    except Exception:\n"
            f"        pass\n"
        )
        line_start = patched.rfind("\n", 0, m.start()) + 1
        patched = patched[:line_start] + reattach + patched[line_start:]

    return patched


# ---------------------------------------------------------------------------
# Per-job predictor cache
# ---------------------------------------------------------------------------
_cache: Dict[str, tuple[float, Predictor]] = {}
_cache_lock = Lock()


def get_predictor(state: IntelliModelState) -> Predictor:
    """Return a cached Predictor for the job, rebuilding if the artifact changed."""
    key = state.job_id
    mtime = Path(state.artifact_path).stat().st_mtime if state.artifact_path and Path(state.artifact_path).exists() else 0.0
    with _cache_lock:
        cached = _cache.get(key)
        if cached and cached[0] == mtime:
            return cached[1]
        predictor = Predictor(state)
        _cache[key] = (mtime, predictor)
        return predictor
