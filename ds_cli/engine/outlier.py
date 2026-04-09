"""Outlier detection: IQR, Z-score, IsolationForest."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest


def run(
    df: pd.DataFrame,
    method: str,
    params: dict[str, Any],
) -> dict[str, Any]:
    method = (method or "iqr").lower().strip()
    cols = params.get("columns")
    if cols:
        use = [c for c in cols if c in df.columns]
    else:
        num = df.select_dtypes(include=[np.number])
        use = list(num.columns)[:20]
    if not use:
        return {"error": "No numeric columns for outlier detection.", "method": method}

    if method == "iqr":
        return _iqr(df, use, params)
    if method in ("zscore", "z_score", "z"):
        return _zscore(df, use, params)
    if method in ("isolation_forest", "iforest", "isolation"):
        return _isolation_forest(df, use, params)
    return {"error": f"Unknown outlier method: {method}", "method": method}


def _iqr(df: pd.DataFrame, cols: list[str], params: dict[str, Any]) -> dict[str, Any]:
    k = float(params.get("iqr_factor", 1.5))
    flags = pd.Series(False, index=df.index)
    details: list[dict[str, Any]] = []
    for c in cols:
        s = pd.to_numeric(df[c], errors="coerce")
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        lo, hi = q1 - k * iqr, q3 + k * iqr
        col_flag = (s < lo) | (s > hi)
        flags = flags | col_flag.fillna(False)
        details.append({"column": c, "q1": float(q1), "q3": float(q3), "iqr": float(iqr), "lo": float(lo), "hi": float(hi)})
    idx = df.index[flags]
    return {
        "method": "iqr",
        "n_flagged": int(flags.sum()),
        "flagged_index_sample": [int(i) if isinstance(i, (int, np.integer)) else str(i) for i in idx[:50]],
        "per_column": details,
        "plot": {"kind": "scatter_matrix_hint", "columns": cols[:5]},
    }


def _zscore(df: pd.DataFrame, cols: list[str], params: dict[str, Any]) -> dict[str, Any]:
    thresh = float(params.get("z_threshold", 3.0))
    flags = pd.Series(False, index=df.index)
    for c in cols:
        s = pd.to_numeric(df[c], errors="coerce")
        z = (s - s.mean()) / (s.std(ddof=0) or 1.0)
        flags = flags | z.abs().gt(thresh).fillna(False)
    idx = df.index[flags]
    return {
        "method": "zscore",
        "z_threshold": thresh,
        "n_flagged": int(flags.sum()),
        "flagged_index_sample": [int(i) if isinstance(i, (int, np.integer)) else str(i) for i in idx[:50]],
        "plot": {"kind": "histogram_hint", "columns": cols[:5]},
    }


def _isolation_forest(df: pd.DataFrame, cols: list[str], params: dict[str, Any]) -> dict[str, Any]:
    X = df[cols].apply(pd.to_numeric, errors="coerce").dropna()
    if len(X) < 5:
        return {"error": "Not enough rows for IsolationForest.", "method": "isolation_forest"}
    rng = int(params.get("random_state", 42))
    contam = params.get("contamination", "auto")
    if contam != "auto":
        contam = float(contam)
    clf = IsolationForest(random_state=rng, contamination=contam, n_estimators=min(100, max(10, len(cols) * 5)))
    pred = clf.fit_predict(X)
    scores = clf.decision_function(X)
    neg = pred == -1
    return {
        "method": "isolation_forest",
        "n_flagged": int(neg.sum()),
        "scores_sample": [float(x) for x in scores[:20]],
        "flagged_positions_sample": [int(i) for i in np.where(neg)[0][:50]],
        "columns_used": cols,
    }
