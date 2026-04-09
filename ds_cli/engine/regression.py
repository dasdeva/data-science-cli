"""Regression: OLS (statsmodels), Ridge/Lasso (sklearn), local linear (KernelRidge),
compare_models (multi-algorithm benchmark), feature_importance (tree-based)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor


def _preprocess(
    df: pd.DataFrame,
    target: str,
    feature_cols: list[str],
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Return (X_array, y_array, feature_names) — nulls imputed, categoricals OHE-encoded."""
    sub = df[[target] + feature_cols].copy()
    sub = sub[sub[target].notna()]
    y = sub[target].values.astype(float)

    num_cols = [c for c in feature_cols if sub[c].dtype.kind in "iuf"]
    cat_cols = [c for c in feature_cols if c not in num_cols]

    # Numeric: median impute
    X_num = sub[num_cols].copy() if num_cols else pd.DataFrame(index=sub.index)
    for col in num_cols:
        X_num[col] = X_num[col].fillna(X_num[col].median())

    # Categorical: drop-first OHE
    if cat_cols:
        from sklearn.preprocessing import OneHotEncoder
        enc = OneHotEncoder(sparse_output=False, handle_unknown="ignore", drop="first")
        X_cat_arr = enc.fit_transform(sub[cat_cols].astype(str))
        ohe_names = [
            f"{col}_{cat}"
            for col, cats in zip(cat_cols, enc.categories_)
            for cat in cats[1:]
        ]
        X = np.hstack([X_num.values, X_cat_arr])
        feature_names = num_cols + ohe_names
    else:
        X = X_num.values
        feature_names = num_cols

    return X.astype(float), y, feature_names


def run(df: pd.DataFrame, method: str, params: dict[str, Any]) -> dict[str, Any]:
    method = (method or "ols").lower().strip()
    outcome = params.get("outcome") or params.get("y")
    if not outcome or outcome not in df.columns:
        return {"error": "Missing or invalid outcome column.", "method": method}
    predictors = params.get("predictors") or params.get("X") or params.get("controls")
    if predictors is None:
        predictors = [c for c in df.columns if c != outcome]
    predictors = [c for c in predictors if c in df.columns and c != outcome]
    if not predictors:
        return {"error": "No predictor columns.", "method": method}

    # Dispatch before numeric coercion — these call _preprocess internally
    if method == "compare_models":
        return _compare_models(df, outcome, predictors)
    if method == "feature_importance":
        return _feature_importance(df, outcome, predictors)

    # Existing linear methods: numeric coercion + dropna
    d = df[[outcome] + predictors].apply(pd.to_numeric, errors="coerce").dropna()
    if len(d) < 5:
        return {"error": "Not enough complete rows for regression.", "method": method}

    y = d[outcome].values
    X = d[predictors].values

    if method in ("ols", "linear"):
        return _ols(y, X, outcome, predictors, d)
    if method == "ridge":
        return _ridge(y, X, outcome, predictors, float(params.get("alpha", 1.0)))
    if method in ("lasso",):
        return _lasso(y, X, outcome, predictors, float(params.get("alpha", 0.1)))
    if method in ("local_linear", "kernel_ridge", "local"):
        return _kernel_ridge(y, X, outcome, predictors, params)
    return {"error": f"Unknown regression method: {method}", "method": method}


def _compare_models(
    df: pd.DataFrame,
    outcome: str,
    feature_cols: list[str],
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, Any]:
    X, y, feature_names = _preprocess(df, outcome, feature_cols)
    if len(y) < 10:
        return {"error": "Not enough rows for model comparison.", "method": "compare_models"}

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    models: dict[str, Any] = {
        "LinearRegression": LinearRegression(),
        "Ridge": Ridge(),
        "Lasso": Lasso(max_iter=5000),
        "ElasticNet": ElasticNet(max_iter=5000),
        "DecisionTree": DecisionTreeRegressor(random_state=random_state),
        "RandomForest": RandomForestRegressor(n_estimators=100, random_state=random_state, n_jobs=-1),
        "ExtraTrees": ExtraTreesRegressor(n_estimators=100, random_state=random_state, n_jobs=-1),
        "GradientBoosting": GradientBoostingRegressor(random_state=random_state),
        "HistGradientBoosting": HistGradientBoostingRegressor(random_state=random_state),
        "KNN": KNeighborsRegressor(),
    }
    try:
        from xgboost import XGBRegressor
        models["XGBoost"] = XGBRegressor(
            random_state=random_state, tree_method="hist", verbosity=0
        )
    except ImportError:
        pass

    results = []
    for name, model in models.items():
        try:
            cv_scores = cross_val_score(model, X_train, y_train, cv=3, scoring="r2", n_jobs=-1)
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            results.append({
                "model": name,
                "cv_r2": round(float(np.mean(cv_scores)), 4),
                "cv_r2_std": round(float(np.std(cv_scores)), 4),
                "test_r2": round(float(r2_score(y_test, y_pred)), 4),
                "test_rmse": round(float(np.sqrt(mean_squared_error(y_test, y_pred))), 2),
                "test_mae": round(float(mean_absolute_error(y_test, y_pred)), 2),
            })
        except Exception as e:
            results.append({"model": name, "cv_r2": None, "cv_r2_std": None,
                            "test_r2": None, "test_rmse": None, "test_mae": None,
                            "error": str(e)})

    results.sort(key=lambda x: (x.get("cv_r2") or -999), reverse=True)
    best = results[0]
    return {
        "method": "compare_models",
        "n_obs": int(len(y)),
        "n_features": len(feature_names),
        "feature_names": feature_names,
        "model_comparison": results,
        "best_model": best["model"],
        "best_cv_r2": best.get("cv_r2"),
    }


def _feature_importance(
    df: pd.DataFrame,
    outcome: str,
    feature_cols: list[str],
    random_state: int = 42,
) -> dict[str, Any]:
    X, y, feature_names = _preprocess(df, outcome, feature_cols)
    if len(y) < 10:
        return {"error": "Not enough rows.", "method": "feature_importance"}

    try:
        from xgboost import XGBRegressor
        model: Any = XGBRegressor(
            n_estimators=100, random_state=random_state, tree_method="hist", verbosity=0
        )
        model_name = "XGBoost"
    except ImportError:
        model = ExtraTreesRegressor(n_estimators=100, random_state=random_state, n_jobs=-1)
        model_name = "ExtraTrees"

    model.fit(X, y)
    pairs = sorted(
        zip(feature_names, model.feature_importances_),
        key=lambda x: x[1],
        reverse=True,
    )
    return {
        "method": "feature_importance",
        "model_used": model_name,
        "n_obs": int(len(y)),
        "feature_importance": {name: round(float(imp), 6) for name, imp in pairs},
    }


def _ols(y: np.ndarray, X: np.ndarray, outcome: str, predictors: list[str], d: pd.DataFrame) -> dict[str, Any]:
    Xc = sm.add_constant(X)
    model = sm.OLS(y, Xc).fit()
    coef = dict(zip(["const"] + predictors, model.params.tolist()))
    return {
        "method": "ols",
        "n_obs": int(model.nobs),
        "r_squared": float(model.rsquared),
        "adj_r_squared": float(model.rsquared_adj),
        "coefficients": coef,
        "pvalues": dict(zip(["const"] + predictors, model.pvalues.tolist())),
    }


def _ridge(y: np.ndarray, X: np.ndarray, outcome: str, predictors: list[str], alpha: float) -> dict[str, Any]:
    sc = StandardScaler()
    Xs = sc.fit_transform(X)
    m = Ridge(alpha=alpha)
    m.fit(Xs, y)
    coef = dict(zip(predictors, m.coef_.tolist()))
    return {"method": "ridge", "alpha": alpha, "n_obs": len(y), "coefficients": coef, "intercept": float(m.intercept_)}


def _lasso(y: np.ndarray, X: np.ndarray, outcome: str, predictors: list[str], alpha: float) -> dict[str, Any]:
    sc = StandardScaler()
    Xs = sc.fit_transform(X)
    m = Lasso(alpha=alpha, max_iter=5000)
    m.fit(Xs, y)
    coef = dict(zip(predictors, m.coef_.tolist()))
    return {"method": "lasso", "alpha": alpha, "n_obs": len(y), "coefficients": coef, "intercept": float(m.intercept_)}


def _kernel_ridge(
    y: np.ndarray,
    X: np.ndarray,
    outcome: str,
    predictors: list[str],
    params: dict[str, Any],
) -> dict[str, Any]:
    alpha = float(params.get("alpha", 1.0))
    gamma = params.get("gamma")
    if gamma is None:
        gamma = 1.0 / max(X.shape[1], 1)
    else:
        gamma = float(gamma)
    sc = StandardScaler()
    Xs = sc.fit_transform(X)
    m = KernelRidge(kernel="rbf", alpha=alpha, gamma=gamma)
    m.fit(Xs, y)
    pred = m.predict(Xs)
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 0.0
    return {
        "method": "local_linear",
        "note": "Kernel Ridge (RBF) as smooth nonparametric regression.",
        "n_obs": len(y),
        "r_squared": r2,
        "alpha": alpha,
        "gamma": gamma,
        "predictors": predictors,
    }
