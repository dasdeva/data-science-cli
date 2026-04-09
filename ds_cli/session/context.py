"""In-memory session: DataFrame, schema, summary stats, roles, chat history."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd


@dataclass
class SessionContext:
    """Holds loaded data and metadata (never sent as raw rows to external APIs)."""

    data_path: Path | None = None
    df: pd.DataFrame | None = None
    schema: dict[str, str] = field(default_factory=dict)
    summary_stats: dict[str, Any] = field(default_factory=dict)
    roles: dict[str, Any] = field(default_factory=dict)
    chat_history: list[dict[str, Any]] = field(default_factory=list)

    def clear_data(self) -> None:
        self.data_path = None
        self.df = None
        self.schema = {}
        self.summary_stats = {}
        self.roles = {}

    def set_data(self, path: Path, df: pd.DataFrame) -> None:
        self.data_path = path.resolve()
        self.df = df
        self.schema = {str(c): str(df[c].dtype) for c in df.columns}
        self.summary_stats = {}

    def require_df(self) -> pd.DataFrame:
        if self.df is None or self.df.empty:
            raise RuntimeError("No data loaded. Run: load <filepath>")
        return self.df

    def metadata_for_router(self) -> dict[str, Any]:
        """Metadata only — safe to send to Claude."""
        out: dict[str, Any] = {
            "columns": list(self.schema.keys()) if self.schema else [],
            "dtypes": dict(self.schema),
            "roles": dict(self.roles),
            "shape": None,
            "summary_stats": self.summary_stats,
        }
        if self.df is not None:
            out["shape"] = [int(self.df.shape[0]), int(self.df.shape[1])]
        return out

    def grounded_schema(self) -> str:
        """Rich column schema for grounding LLM code generation — no raw data."""
        if self.df is None:
            return "(no data loaded)"
        lines: list[str] = [f"Shape: {self.df.shape[0]} rows × {self.df.shape[1]} columns"]
        lines.append("Columns (use ONLY these exact names, spelling, and spaces):")
        for col in self.df.columns:
            s = self.df[col]
            dtype = str(s.dtype)
            n_unique = int(s.nunique())
            if s.dtype.kind in ("O", "S", "U") or n_unique <= 20:
                top = s.value_counts(dropna=False).head(10).to_dict()
                vals = ", ".join(f"{k!r}: {v}" for k, v in top.items())
                lines.append(f"  - {col!r}: {dtype}, {n_unique} unique values [{vals}]")
            elif s.dtype.kind in ("i", "u", "f"):
                lo, hi, mean = s.min(), s.max(), s.mean()
                lines.append(f"  - {col!r}: {dtype}, range [{lo:.4g}, {hi:.4g}], mean {mean:.4g}")
            else:
                lines.append(f"  - {col!r}: {dtype}, {n_unique} unique values")
        return "\n".join(lines)

    def append_history(self, role: str, content: str) -> None:
        self.chat_history.append({"role": role, "content": content})

    def format_history(self, limit: int = 50) -> str:
        lines: list[str] = []
        for entry in self.chat_history[-limit:]:
            lines.append(f"[{entry['role']}] {entry['content']}")
        return "\n".join(lines) if lines else "(empty)"
