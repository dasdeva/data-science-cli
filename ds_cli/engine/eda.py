"""EDA profiling: shape, dtypes, nulls, numeric summary, bounded correlation."""

from __future__ import annotations

import numpy as np
import pandas as pd

_MAX_CORR_COLS = 25


def column_profile(df: pd.DataFrame, column: str) -> dict:
    """Return a focused profile for a single column."""
    if column not in df.columns:
        return {"error": f"Column '{column}' not found. Available: {list(df.columns)}"}
    s = df[column]
    result: dict = {
        "column": column,
        "dtype": str(s.dtype),
        "null_count": int(s.isna().sum()),
        "null_pct": round(float(s.isna().mean() * 100), 2),
        "n_unique": int(s.nunique()),
    }
    if s.dtype.kind in ("O", "S", "U") or s.nunique() <= 30:
        vc = s.value_counts(dropna=False)
        result["value_counts"] = {str(k): int(v) for k, v in vc.items()}
    if s.dtype.kind in ("i", "u", "f"):
        desc = s.describe(percentiles=[0.25, 0.5, 0.75])
        result["stats"] = {k: round(float(v), 4) for k, v in desc.items()}
    return result


def profile(df: pd.DataFrame) -> dict:
    """Return structured summary for display and router metadata."""
    n, p = df.shape
    null_pct = (df.isna().mean() * 100).round(2).to_dict()
    numeric = df.select_dtypes(include=[np.number])
    num_summary = None
    if not numeric.empty:
        desc = numeric.describe(percentiles=[0.25, 0.5, 0.75]).T
        num_summary = desc.round(4).to_dict("index")

    corr = None
    if numeric.shape[1] >= 2:
        cols = list(numeric.columns)[:_MAX_CORR_COLS]
        sub = numeric[cols].dropna()
        if len(sub) > 1:
            c = sub.corr().round(4)
            corr = c.to_dict()

    return {
        "shape": [int(n), int(p)],
        "dtypes": {str(c): str(df[c].dtype) for c in df.columns},
        "null_pct": {str(k): float(v) for k, v in null_pct.items()},
        "numeric_summary": num_summary,
        "correlation": corr,
    }
