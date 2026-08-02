"""SQLite schema and helpers for users and sessions."""

from __future__ import annotations

import hashlib
import os
import secrets
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

# api_server.py lives in backend/; keep DB under backend/data/
_BACKEND_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_DB = _BACKEND_ROOT / "data" / "intellimodel_users.db"


def db_path() -> Path:
    raw = os.environ.get("INTELLIMODEL_SQLITE_PATH", "").strip()
    return Path(raw) if raw else _DEFAULT_DB


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(dt: datetime) -> str:
    return dt.replace(microsecond=0).isoformat().replace("+00:00", "Z")


def get_connection() -> sqlite3.Connection:
    path = db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            google_sub TEXT NOT NULL UNIQUE,
            email TEXT,
            email_verified INTEGER NOT NULL DEFAULT 0,
            name TEXT,
            picture_url TEXT,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS sessions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            token_hash TEXT NOT NULL UNIQUE,
            expires_at TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users(id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS user_jobs (
            job_id        TEXT PRIMARY KEY,
            user_id       INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
            dataset_name  TEXT,
            target_column TEXT,
            goal          TEXT,
            task_type     TEXT,
            stage         TEXT NOT NULL DEFAULT 'uploaded',
            model_name    TEXT,
            metrics_json  TEXT,
            artifact_path TEXT,
            created_at    TEXT NOT NULL,
            trained_at    TEXT,
            update_count  INTEGER NOT NULL DEFAULT 0,
            last_retrained_at TEXT
        );

        CREATE INDEX IF NOT EXISTS idx_sessions_token_hash ON sessions(token_hash);
        CREATE INDEX IF NOT EXISTS idx_sessions_user_id    ON sessions(user_id);
        CREATE INDEX IF NOT EXISTS idx_user_jobs_user_id   ON user_jobs(user_id);
        """
    )
    conn.commit()
    # Migration: add columns for databases created before this schema version.
    for col_def in ("update_count INTEGER NOT NULL DEFAULT 0", "last_retrained_at TEXT"):
        try:
            conn.execute(f"ALTER TABLE user_jobs ADD COLUMN {col_def}")
            conn.commit()
        except Exception:
            pass  # column already exists — ignore


@dataclass
class UserRecord:
    id: int
    google_sub: str
    email: Optional[str]
    email_verified: bool
    name: Optional[str]
    picture_url: Optional[str]
    created_at: str
    updated_at: str

    def public_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "email": self.email,
            "email_verified": self.email_verified,
            "name": self.name,
            "picture_url": self.picture_url,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


def _row_to_user(row: sqlite3.Row) -> UserRecord:
    return UserRecord(
        id=row["id"],
        google_sub=row["google_sub"],
        email=row["email"],
        email_verified=bool(row["email_verified"]),
        name=row["name"],
        picture_url=row["picture_url"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def upsert_user_from_google(
    conn: sqlite3.Connection,
    *,
    google_sub: str,
    email: Optional[str],
    email_verified: bool,
    name: Optional[str],
    picture_url: Optional[str],
) -> UserRecord:
    now = _iso(_utc_now())
    cur = conn.execute("SELECT * FROM users WHERE google_sub = ?", (google_sub,))
    row = cur.fetchone()
    if row:
        uid = int(row["id"])
        conn.execute(
            """
            UPDATE users SET
                email = ?,
                email_verified = ?,
                name = ?,
                picture_url = ?,
                updated_at = ?
            WHERE id = ?
            """,
            (
                email,
                1 if email_verified else 0,
                name,
                picture_url,
                now,
                uid,
            ),
        )
        conn.commit()
        cur2 = conn.execute("SELECT * FROM users WHERE id = ?", (uid,))
        row2 = cur2.fetchone()
        if row2 is None:
            raise RuntimeError(f"User id {uid} missing after update")
        return _row_to_user(row2)

    conn.execute(
        """
        INSERT INTO users (
            google_sub, email, email_verified, name, picture_url, created_at, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        (
            google_sub,
            email,
            1 if email_verified else 0,
            name,
            picture_url,
            now,
            now,
        ),
    )
    conn.commit()
    cur3 = conn.execute("SELECT * FROM users WHERE google_sub = ?", (google_sub,))
    return _row_to_user(cur3.fetchone())


def _hash_token(raw: str) -> str:
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def create_session(
    conn: sqlite3.Connection,
    user_id: int,
    *,
    max_age_days: int = 30,
) -> str:
    raw = secrets.token_urlsafe(48)
    token_hash = _hash_token(raw)
    now = _utc_now()
    expires = now + timedelta(days=max_age_days)
    conn.execute(
        """
        INSERT INTO sessions (user_id, token_hash, expires_at, created_at)
        VALUES (?, ?, ?, ?)
        """,
        (user_id, token_hash, _iso(expires), _iso(now)),
    )
    conn.commit()
    return raw


def delete_session_by_raw_token(conn: sqlite3.Connection, raw_token: str) -> None:
    th = _hash_token(raw_token)
    conn.execute("DELETE FROM sessions WHERE token_hash = ?", (th,))
    conn.commit()


def get_user_for_session_token(
    conn: sqlite3.Connection, raw_token: str
) -> Optional[UserRecord]:
    th = _hash_token(raw_token)
    now_s = _iso(_utc_now())
    conn.execute("DELETE FROM sessions WHERE expires_at < ?", (now_s,))
    conn.commit()

    cur = conn.execute(
        """
        SELECT u.* FROM users u
        INNER JOIN sessions s ON s.user_id = u.id
        WHERE s.token_hash = ? AND s.expires_at >= ?
        """,
        (th, now_s),
    )
    row = cur.fetchone()
    if not row:
        return None
    return _row_to_user(row)


# ---------------------------------------------------------------------------
# User job history
# ---------------------------------------------------------------------------

@dataclass
class UserJobRecord:
    job_id: str
    user_id: int
    dataset_name: Optional[str]
    target_column: Optional[str]
    goal: Optional[str]
    task_type: Optional[str]
    stage: str
    model_name: Optional[str]
    metrics_json: Optional[str]   # JSON string — caller parses
    artifact_path: Optional[str]
    created_at: str
    trained_at: Optional[str]
    update_count: int = 0
    last_retrained_at: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        import json as _json
        return {
            "job_id": self.job_id,
            "dataset_name": self.dataset_name,
            "target_column": self.target_column,
            "goal": self.goal,
            "task_type": self.task_type,
            "stage": self.stage,
            "model_name": self.model_name,
            "metrics": _json.loads(self.metrics_json) if self.metrics_json else None,
            "artifact_path": self.artifact_path,
            "created_at": self.created_at,
            "trained_at": self.trained_at,
            "update_count": self.update_count,
            "last_retrained_at": self.last_retrained_at,
        }


def _row_to_job(row: sqlite3.Row) -> UserJobRecord:
    keys = row.keys()
    return UserJobRecord(
        job_id=row["job_id"],
        user_id=int(row["user_id"]),
        dataset_name=row["dataset_name"],
        target_column=row["target_column"],
        goal=row["goal"],
        task_type=row["task_type"],
        stage=row["stage"],
        model_name=row["model_name"],
        metrics_json=row["metrics_json"],
        artifact_path=row["artifact_path"],
        created_at=row["created_at"],
        trained_at=row["trained_at"],
        update_count=int(row["update_count"]) if "update_count" in keys and row["update_count"] is not None else 0,
        last_retrained_at=row["last_retrained_at"] if "last_retrained_at" in keys else None,
    )


def upsert_user_job(
    conn: sqlite3.Connection,
    *,
    job_id: str,
    user_id: int,
    dataset_name: Optional[str] = None,
    target_column: Optional[str] = None,
    goal: Optional[str] = None,
    task_type: Optional[str] = None,
    stage: str = "uploaded",
    model_name: Optional[str] = None,
    metrics_json: Optional[str] = None,
    artifact_path: Optional[str] = None,
    trained_at: Optional[str] = None,
) -> None:
    """Insert or update a job record. Only non-None kwargs overwrite existing values."""
    now = _iso(_utc_now())
    existing = conn.execute(
        "SELECT * FROM user_jobs WHERE job_id = ?", (job_id,)
    ).fetchone()

    if existing is None:
        conn.execute(
            """
            INSERT INTO user_jobs
              (job_id, user_id, dataset_name, target_column, goal, task_type,
               stage, model_name, metrics_json, artifact_path, created_at, trained_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                job_id, user_id, dataset_name, target_column, goal, task_type,
                stage, model_name, metrics_json, artifact_path, now, trained_at,
            ),
        )
    else:
        # Merge: keep existing values for fields that are not being updated.
        conn.execute(
            """
            UPDATE user_jobs SET
                dataset_name  = COALESCE(?, dataset_name),
                target_column = COALESCE(?, target_column),
                goal          = COALESCE(?, goal),
                task_type     = COALESCE(?, task_type),
                stage         = ?,
                model_name    = COALESCE(?, model_name),
                metrics_json  = COALESCE(?, metrics_json),
                artifact_path = COALESCE(?, artifact_path),
                trained_at    = COALESCE(?, trained_at)
            WHERE job_id = ?
            """,
            (
                dataset_name, target_column, goal, task_type,
                stage,
                model_name, metrics_json, artifact_path, trained_at,
                job_id,
            ),
        )
    conn.commit()


def record_retrain(
    conn: sqlite3.Connection,
    *,
    job_id: str,
    metrics_json: Optional[str] = None,
    artifact_path: Optional[str] = None,
) -> None:
    """Increment update_count and set last_retrained_at after a successful retrain."""
    now = _iso(_utc_now())
    conn.execute(
        """
        UPDATE user_jobs SET
            update_count      = update_count + 1,
            last_retrained_at = ?,
            metrics_json      = COALESCE(?, metrics_json),
            artifact_path     = COALESCE(?, artifact_path)
        WHERE job_id = ?
        """,
        (now, metrics_json, artifact_path, job_id),
    )
    conn.commit()


def get_user_jobs(
    conn: sqlite3.Connection, user_id: int
) -> list[UserJobRecord]:
    """Return all jobs for a user, newest first."""
    cur = conn.execute(
        "SELECT * FROM user_jobs WHERE user_id = ? ORDER BY created_at DESC",
        (user_id,),
    )
    return [_row_to_job(r) for r in cur.fetchall()]


def get_user_job(
    conn: sqlite3.Connection, job_id: str, user_id: int
) -> Optional[UserJobRecord]:
    """Return a single job owned by the user, or None."""
    cur = conn.execute(
        "SELECT * FROM user_jobs WHERE job_id = ? AND user_id = ?",
        (job_id, user_id),
    )
    row = cur.fetchone()
    return _row_to_job(row) if row else None
