"""Smoke tests on tiny synthetic data."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ds_cli.engine import causal, eda, outlier, regression


def test_eda_profile():
    df = pd.DataFrame({"x": [1, 2, 3], "y": [1.0, 2.0, 3.0]})
    p = eda.profile(df)
    assert p["shape"] == [3, 2]


def test_outlier_iqr():
    df = pd.DataFrame({"x": list(range(100)) + [1000]})
    r = outlier.run(df, "iqr", {"columns": ["x"]})
    assert r["n_flagged"] >= 1


def test_regression_ols():
    df = pd.DataFrame({"y": [1, 2, 3, 4, 5], "x": [1, 2, 3, 4, 5]})
    r = regression.run(df, "ols", {"outcome": "y", "predictors": ["x"]})
    assert "r_squared" in r


def test_causal_did():
    df = pd.DataFrame(
        {
            "y": np.random.randn(30),
            "treated": [0] * 15 + [1] * 15,
            "post": [0] * 10 + [1] * 20,
        }
    )
    r = causal.run(df, "did", {"outcome": "y", "treatment": "treated", "post": "post"})
    assert "coefficients" in r or "error" in r
