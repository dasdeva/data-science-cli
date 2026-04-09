"""Append-only JSONL session logs under ~/.ds-cli/sessions/."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path


def sessions_dir() -> Path:
    """Prefer ~/.ds-cli/sessions; fall back to ./.ds-cli/sessions if home is not writable."""
    candidates = [
        Path.home() / ".ds-cli" / "sessions",
        Path.cwd() / ".ds-cli" / "sessions",
    ]
    last_err: OSError | None = None
    for d in candidates:
        try:
            d.mkdir(parents=True, exist_ok=True)
            return d
        except OSError as e:
            last_err = e
    raise last_err if last_err else RuntimeError("Could not create sessions directory")


def new_session_log_path() -> Path:
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return sessions_dir() / f"session_{ts}.jsonl"


class SessionLogWriter:
    """Append JSON lines to a session file."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path or new_session_log_path()

    def append(self, record: dict) -> None:
        line = json.dumps(record, default=str)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
