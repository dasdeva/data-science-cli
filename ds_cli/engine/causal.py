"""Causal: DiD, RDD (local linear), IV/2SLS (linearmodels)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from linearmodels.iv import IV2SLS


def run(df: pd.DataFrame, method: str, params: dict[str, Any]) -> dict[str, Any]:
    method = (method or "did").lower().strip()
    if method in ("did", "diff_in_diff"):
        return _did(df, params)
    if method in ("rdd", "regression_discontinuity"):
        return _rdd(df, params)
    if method in ("iv", "2sls", "two_stage"):
        return _iv2sls(df, params)
    return {"error": f"Unknown causal method: {method}", "method": method}


def _did(df: pd.DataFrame, params: dict[str, Any]) -> dict[str, Any]:
    outcome = params.get("outcome") or params.get("y")
    treatment = params.get("treatment")
    post = params.get("post") or params.get("time_var")
    controls = params.get("controls") or []
    if isinstance(controls, str):
        controls = [controls]
    for c in (outcome, treatment, post):
        if not c or c not in df.columns:
            return {"error": "DiD requires outcome, treatment, and post (or time_var) in columns.", "method": "did"}
    use_cols = [outcome, treatment, post] + [x for x in controls if x in df.columns]
    d = df[use_cols].copy()
    for col in use_cols:
        d[col] = pd.to_numeric(d[col], errors="coerce")
    d = d.dropna()
    if len(d) < 10:
        return {"error": "Not enough rows for DiD after dropna.", "method": "did"}

    y = d[outcome].values
    t = d[treatment].values
    p = d[post].values
    X_list = [np.ones(len(d)), t, p, t * p]
    names = ["const", treatment, post, f"{treatment}:{post}"]
    if controls:
        for c in controls:
            if c in d.columns:
                X_list.append(d[c].values)
                names.append(c)
    X = np.column_stack(X_list)
    model = sm.OLS(y, X).fit()
    coef = dict(zip(names, model.params.tolist()))
    return {
        "method": "did",
        "n_obs": int(model.nobs),
        "r_squared": float(model.rsquared),
        "coefficients": coef,
        "did_effect": float(model.params[names.index(f"{treatment}:{post}")]) if f"{treatment}:{post}" in names else None,
    }


def _rdd(df: pd.DataFrame, params: dict[str, Any]) -> dict[str, Any]:
    outcome = params.get("outcome")
    running = params.get("running_var") or params.get("running")
    cutoff = float(params.get("cutoff", 0.0))
    bandwidth = params.get("bandwidth")
    if not outcome or not running or outcome not in df.columns or running not in df.columns:
        return {"error": "RDD requires outcome and running_var columns.", "method": "rdd"}
    d = df[[outcome, running]].apply(pd.to_numeric, errors="coerce").dropna()
    if len(d) < 20:
        return {"error": "Not enough rows for RDD.", "method": "rdd"}
    r = d[running].values - cutoff
    y = d[outcome].values
    if bandwidth is None:
        h = float(np.std(r) * 1.5)
        h = max(h, 1e-6)
    else:
        h = float(bandwidth)
    mask = np.abs(r) <= h
    if mask.sum() < 10:
        return {"error": "Bandwidth too small for RDD.", "method": "rdd"}
    r_w = r[mask]
    y_w = y[mask]
    t = (r_w >= 0).astype(float)
    X = np.column_stack([np.ones(len(r_w)), r_w, t, t * r_w])
    model = sm.OLS(y_w, X).fit()
    return {
        "method": "rdd",
        "cutoff": cutoff,
        "bandwidth": h,
        "n_obs_window": int(mask.sum()),
        "coefficients": {
            "const": float(model.params[0]),
            "running": float(model.params[1]),
            "above_cutoff": float(model.params[2]),
            "interaction": float(model.params[3]),
        },
        "r_squared": float(model.rsquared),
    }


def _iv2sls(df: pd.DataFrame, params: dict[str, Any]) -> dict[str, Any]:
    outcome = params.get("outcome")
    endogenous = params.get("endogenous") or params.get("treatment")
    instruments = params.get("instruments") or params.get("iv")
    exog = params.get("controls") or params.get("exog") or []
    if isinstance(exog, str):
        exog = [exog]
    if isinstance(instruments, str):
        instruments = [instruments]
    if not outcome or not endogenous or not instruments:
        return {"error": "IV requires outcome, endogenous, and instruments.", "method": "iv"}
    cols = [outcome, endogenous] + [c for c in exog if c in df.columns] + [c for c in instruments if c in df.columns]
    cols = list(dict.fromkeys(cols))
    d = df[cols].apply(pd.to_numeric, errors="coerce").dropna()
    if len(d) < 20:
        return {"error": "Not enough rows for IV.", "method": "iv"}
    y = d[outcome]
    x_end = d[[endogenous]]
    z = d[list(instruments)]
    ex = d[[c for c in exog if c in d.columns]]
    if ex.empty:
        from pandas import DataFrame

        ex_part = DataFrame(np.ones(len(d)), columns=["const"])
    else:
        ex_part = sm.add_constant(ex)
    mod = IV2SLS(y, ex_part, x_end, z)
    res = mod.fit(cov_type="robust")
    return {
        "method": "iv",
        "n_obs": int(res.nobs),
        "coefficients": dict(zip(res.params.index.tolist(), res.params.values.tolist())),
        "rsquared": float(res.rsquared) if hasattr(res, "rsquared") else None,
    }
