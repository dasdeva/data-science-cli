"""End-to-end test: simulated housing data scientist chat flow.

Calls engine functions directly — no subprocess, no Claude API, no API key needed.

Two fixtures:
  housing_df       — actual housing.csv from disk (USA housing prices, 10k rows)
  housing_df_cat   — synthetic California-style data (tests OHE + null imputation paths)
"""
from __future__ import annotations

from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ds_cli.engine import eda, outlier, regression
from ds_cli.output import tables
from ds_cli.session.context import SessionContext
from rich.console import Console


# ──────────────────────────────────────────────
# FIXTURES
# ──────────────────────────────────────────────

HOUSING_CSV = Path(__file__).parent.parent / "housing.csv"
HOUSING_NUMERIC_PREDICTORS = [
    "Avg. Area Income",
    "Avg. Area House Age",
    "Avg. Area Number of Rooms",
    "Avg. Area Number of Bedrooms",
    "Area Population",
]
HOUSING_TARGET = "Price"


@pytest.fixture(scope="module")
def housing_df() -> pd.DataFrame:
    """Actual housing.csv — USA housing price dataset."""
    return pd.read_csv(HOUSING_CSV)


@pytest.fixture(scope="module")
def housing_ctx(housing_df, tmp_path_factory) -> SessionContext:
    tmp = tmp_path_factory.mktemp("data")
    p = tmp / "housing.csv"
    housing_df.to_csv(p, index=False)
    ctx = SessionContext()
    ctx.set_data(p, housing_df)
    return ctx


@pytest.fixture(scope="module")
def housing_df_cat() -> pd.DataFrame:
    """Synthetic California-style data — exercises OHE + null imputation."""
    rng = np.random.default_rng(42)
    n = 2000
    median_income = rng.uniform(0.5, 15.0, n)
    median_house_value = (
        median_income * 30_000
        + rng.uniform(32, 42, n) * -8_000
        + rng.normal(0, 20_000, n)
    ).clip(15_000, 500_001)

    bedrooms = rng.integers(20, 2000, n).astype(float)
    bedrooms[rng.random(n) < 0.01] = np.nan  # inject ~1% NaNs

    return pd.DataFrame({
        "longitude":           rng.uniform(-124.0, -114.0, n),
        "latitude":            rng.uniform(32.0, 42.0, n),
        "housing_median_age":  rng.integers(1, 52, n).astype(float),
        "total_rooms":         rng.integers(100, 10_000, n).astype(float),
        "total_bedrooms":      bedrooms,
        "population":          rng.integers(50, 5_000, n).astype(float),
        "households":          rng.integers(20, 2_000, n).astype(float),
        "median_income":       median_income,
        "median_house_value":  median_house_value,
        "ocean_proximity":     rng.choice(
            ["INLAND", "NEAR BAY", "<1H OCEAN", "NEAR OCEAN", "ISLAND"], n
        ),
    })


# ──────────────────────────────────────────────
# STEP 1: EDA (actual housing.csv)
# ──────────────────────────────────────────────

def test_eda_profile_shape(housing_df):
    prof = eda.profile(housing_df)
    assert prof["shape"][0] == len(housing_df)
    assert prof["shape"][1] == len(housing_df.columns)


def test_eda_profile_has_numeric_summary(housing_df):
    prof = eda.profile(housing_df)
    assert "numeric_summary" in prof
    assert prof["numeric_summary"] is not None
    assert HOUSING_TARGET in prof["numeric_summary"]


def test_eda_profile_no_nulls(housing_df):
    prof = eda.profile(housing_df)
    for col, pct in prof["null_pct"].items():
        assert pct == 0.0, f"{col} has unexpected nulls"


def test_eda_column_profile_income(housing_df):
    cp = eda.column_profile(housing_df, "Avg. Area Income")
    assert cp["column"] == "Avg. Area Income"
    assert "stats" in cp
    assert cp["null_count"] == 0
    assert cp["n_unique"] > 100


def test_eda_column_profile_missing_col(housing_df):
    cp = eda.column_profile(housing_df, "nonexistent_col")
    assert "error" in cp


def test_session_grounded_schema_has_all_columns(housing_ctx, housing_df):
    schema = housing_ctx.grounded_schema()
    for col in housing_df.columns:
        assert col in schema, f"Column {col!r} missing from grounded_schema"


def test_session_metadata_no_raw_data(housing_ctx, housing_df):
    meta = housing_ctx.metadata_for_router()
    assert set(meta["columns"]) == set(housing_df.columns)
    assert meta["shape"] == [len(housing_df), len(housing_df.columns)]
    assert "rows" not in meta
    assert "data" not in meta


# ──────────────────────────────────────────────
# STEP 2: Outlier detection
# ──────────────────────────────────────────────

def test_outlier_iqr_income(housing_df):
    result = outlier.run(housing_df, "iqr", {"columns": ["Avg. Area Income"]})
    assert result.get("method") == "iqr"
    assert "n_flagged" in result
    assert result["n_flagged"] >= 0


def test_outlier_zscore_multi_col(housing_df):
    result = outlier.run(housing_df, "zscore", {"columns": ["Avg. Area Income", "Area Population"]})
    assert result.get("method") == "zscore"
    assert "n_flagged" in result


# ──────────────────────────────────────────────
# STEP 3: Model comparison (actual housing.csv)
# ──────────────────────────────────────────────

@pytest.fixture(scope="module")
def compare_result(housing_df):
    return regression.run(
        housing_df, "compare_models",
        {"outcome": HOUSING_TARGET, "predictors": HOUSING_NUMERIC_PREDICTORS},
    )


def test_compare_models_no_error(compare_result):
    assert "error" not in compare_result, compare_result.get("error")


def test_compare_models_structure(compare_result):
    for key in ("method", "n_obs", "n_features", "feature_names",
                "model_comparison", "best_model", "best_cv_r2"):
        assert key in compare_result, f"Missing key: {key}"
    assert compare_result["method"] == "compare_models"


def test_compare_models_count(compare_result):
    assert len(compare_result["model_comparison"]) >= 10


def test_compare_models_sorted(compare_result):
    scores = [m["cv_r2"] for m in compare_result["model_comparison"] if m.get("cv_r2") is not None]
    assert scores == sorted(scores, reverse=True)


def test_compare_models_high_r2(compare_result):
    assert compare_result["best_cv_r2"] > 0.8, (
        f"Expected CV R² > 0.8, got {compare_result['best_cv_r2']:.4f}. "
        "USA housing data has very strong linear signal."
    )


def test_compare_models_per_model_keys(compare_result):
    required = {"model", "cv_r2", "cv_r2_std", "test_r2", "test_rmse", "test_mae"}
    for m in compare_result["model_comparison"]:
        assert required.issubset(m.keys()), f"Missing keys in {m.get('model')}: {required - m.keys()}"


def test_compare_models_explicit_predictors(housing_df):
    result = regression.run(
        housing_df, "compare_models",
        {"outcome": HOUSING_TARGET, "predictors": ["Avg. Area Income", "Area Population"]},
    )
    assert result["n_features"] == 2
    assert "Avg. Area Income" in result["feature_names"]


# ──────────────────────────────────────────────
# STEP 4: OHE + null imputation (synthetic data)
# ──────────────────────────────────────────────

def test_compare_models_ohe_expansion(housing_df_cat):
    result = regression.run(
        housing_df_cat, "compare_models", {"outcome": "median_house_value"}
    )
    assert "error" not in result
    ohe_cols = [f for f in result["feature_names"] if f.startswith("ocean_proximity_")]
    assert len(ohe_cols) >= 1, f"Expected OHE cols, got: {result['feature_names']}"


def test_compare_models_null_imputation(housing_df_cat):
    df = housing_df_cat.copy()
    df.loc[:20, "total_bedrooms"] = np.nan  # guarantee NaNs
    result = regression.run(df, "compare_models", {"outcome": "median_house_value"})
    assert "error" not in result, "NaN imputation should handle total_bedrooms NaNs"


# ──────────────────────────────────────────────
# STEP 5: Feature importance
# ──────────────────────────────────────────────

@pytest.fixture(scope="module")
def importance_result(housing_df):
    return regression.run(
        housing_df, "feature_importance",
        {"outcome": HOUSING_TARGET, "predictors": HOUSING_NUMERIC_PREDICTORS},
    )


def test_feature_importance_no_error(importance_result):
    assert "error" not in importance_result, importance_result.get("error")


def test_feature_importance_structure(importance_result):
    for key in ("method", "model_used", "n_obs", "feature_importance"):
        assert key in importance_result


def test_feature_importance_sorted(importance_result):
    values = list(importance_result["feature_importance"].values())
    assert values == sorted(values, reverse=True)


def test_feature_importance_top_feature(importance_result):
    top3 = list(importance_result["feature_importance"].keys())[:3]
    assert "Avg. Area Income" in top3, (
        f"Expected Avg. Area Income in top-3, got: {top3}"
    )


def test_feature_importance_model_used(importance_result):
    assert importance_result["model_used"] in {"XGBoost", "ExtraTrees", "RandomForest"}


def test_feature_importance_synthetic_median_income(housing_df_cat):
    result = regression.run(
        housing_df_cat, "feature_importance", {"outcome": "median_house_value"}
    )
    assert "error" not in result
    top3 = list(result["feature_importance"].keys())[:3]
    assert "median_income" in top3, f"Expected median_income in top-3, got: {top3}"


# ──────────────────────────────────────────────
# STEP 6: Backward compatibility
# ──────────────────────────────────────────────

def test_ols_still_works(housing_df):
    result = regression.run(
        housing_df[["Avg. Area Income", "Area Population", "Price"]].dropna(),
        "ols", {"outcome": "Price"},
    )
    assert "error" not in result
    assert "r_squared" in result
    assert result["method"] == "ols"


def test_ridge_still_works(housing_df):
    result = regression.run(
        housing_df[["Avg. Area Income", "Area Population", "Price"]].dropna(),
        "ridge", {"outcome": "Price"},
    )
    assert "error" not in result
    assert "coefficients" in result


def test_lasso_still_works(housing_df):
    result = regression.run(
        housing_df[["Avg. Area Income", "Area Population", "Price"]].dropna(),
        "lasso", {"outcome": "Price"},
    )
    assert "error" not in result
    assert "coefficients" in result


def test_unknown_method_returns_error():
    df = pd.DataFrame({"y": range(10), "x": range(10)})
    result = regression.run(df, "unknown_method", {"outcome": "y"})
    assert "error" in result


def test_missing_outcome_returns_error(housing_df):
    result = regression.run(housing_df, "compare_models", {})
    assert "error" in result


# ──────────────────────────────────────────────
# STEP 7: Tables rendering (no crash checks)
# ──────────────────────────────────────────────

def _render(result: dict, intent: str = "regression") -> str:
    buf = StringIO()
    c = Console(file=buf, highlight=False, markup=False)
    tables.print_result(intent, result, c)
    return buf.getvalue()


def test_print_model_comparison_renders(compare_result):
    output = _render(compare_result)
    assert "Model" in output or "Rank" in output
    assert compare_result["best_model"] in output


def test_print_feature_importance_renders(importance_result):
    output = _render(importance_result)
    assert "Avg. Area Income" in output


def test_print_model_comparison_no_crash_synthetic(housing_df_cat):
    result = regression.run(housing_df_cat, "compare_models", {"outcome": "median_house_value"})
    output = _render(result)
    assert len(output) > 10


def test_print_feature_importance_no_crash_synthetic(housing_df_cat):
    result = regression.run(housing_df_cat, "feature_importance", {"outcome": "median_house_value"})
    output = _render(result)
    assert "median_income" in output
