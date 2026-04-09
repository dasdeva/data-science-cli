"""Rich tables for engine results."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from rich.console import Console
from rich.table import Table


def print_eda_summary(profile: dict[str, Any], console: Console | None = None) -> None:
    c = console or Console()
    shape = profile.get("shape", [])
    c.print(f"[bold]Shape[/bold]: {shape[0]} rows × {shape[1]} columns")
    dt = Table(title="Dtypes & null %")
    dt.add_column("Column")
    dt.add_column("dtype")
    dt.add_column("null %")
    dtypes = profile.get("dtypes", {})
    nulls = profile.get("null_pct", {})
    for col in dtypes:
        dt.add_row(str(col), str(dtypes[col]), str(nulls.get(col, 0)))
    c.print(dt)

    num_summary = profile.get("numeric_summary")
    if isinstance(num_summary, dict) and num_summary:
        cols = list(next(iter(num_summary.values())).keys())
        ns = Table(title="Numeric summary")
        ns.add_column("column")
        for col in cols:
            ns.add_column(col, justify="right")
        for col_name, stats in num_summary.items():
            ns.add_row(str(col_name), *[str(stats.get(k, "")) for k in cols])
        c.print(ns)

    corr = profile.get("correlation")
    if isinstance(corr, dict) and corr:
        corr_cols = list(corr.keys())
        ct = Table(title="Correlation")
        ct.add_column("")
        for col in corr_cols:
            ct.add_column(col, justify="right")
        for row_col in corr_cols:
            row_vals = corr.get(row_col, {})
            ct.add_row(row_col, *[f"{row_vals.get(c, ''):.3f}" if isinstance(row_vals.get(c), float) else "" for c in corr_cols])
        c.print(ct)


def print_column_profile(data: dict[str, Any], console: Console | None = None) -> None:
    c = console or Console()
    col = data.get("column", "column")
    c.print(f"\n[bold]{col}[/bold]  dtype=[cyan]{data.get('dtype')}[/cyan]  "
            f"unique=[yellow]{data.get('n_unique')}[/yellow]  "
            f"null=[{'red' if data.get('null_count') else 'green'}]{data.get('null_count')}[/{'red' if data.get('null_count') else 'green'}] "
            f"({data.get('null_pct')}%)")

    stats = data.get("stats")
    if isinstance(stats, dict):
        st = Table(title="Statistics", show_header=True)
        st.add_column("stat")
        st.add_column("value", justify="right")
        for k, v in stats.items():
            st.add_row(str(k), str(v))
        c.print(st)

    vc = data.get("value_counts")
    if isinstance(vc, dict):
        vt = Table(title=f"Value counts  (n_unique={data.get('n_unique')})")
        vt.add_column("value")
        vt.add_column("count", justify="right")
        for k, v in list(vc.items())[:30]:
            vt.add_row(str(k), str(v))
        if len(vc) > 30:
            c.print(f"  [dim]… {len(vc) - 30} more values[/dim]")
        c.print(vt)


def _print_model_comparison(data: dict[str, Any], c: Console) -> None:
    c.print(
        f"[bold]Model Comparison[/bold]  "
        f"n_obs={data['n_obs']}  n_features={data['n_features']}"
    )
    t = Table(title="Model Ranking (sorted by CV R²)")
    for col_name, justify in [
        ("Rank", "right"), ("Model", "left"), ("CV R²", "right"), ("± std", "right"),
        ("Test R²", "right"), ("RMSE", "right"), ("MAE", "right"),
    ]:
        t.add_column(col_name, justify=justify)
    for i, m in enumerate(data["model_comparison"], 1):
        name = f"[bold green]{m['model']}[/bold green]" if i == 1 else m["model"]
        if m.get("cv_r2") is None:
            t.add_row(str(i), name, "[red]err[/red]", "", "", "", "")
        else:
            t.add_row(
                str(i), name,
                f"{m['cv_r2']:.4f}", f"{m.get('cv_r2_std', 0):.4f}",
                f"{m.get('test_r2', 0):.4f}",
                f"{m.get('test_rmse', 0):.1f}",
                f"{m.get('test_mae', 0):.1f}",
            )
    c.print(t)
    c.print(f"[green]Best: {data['best_model']} (CV R² = {data['best_cv_r2']:.4f})[/green]")


def _print_feature_importance(data: dict[str, Any], c: Console) -> None:
    c.print(
        f"[bold]Feature Importance[/bold]  "
        f"model={data['model_used']}  n_obs={data['n_obs']}"
    )
    fi = data["feature_importance"]
    max_imp = max(fi.values()) if fi else 1.0
    t = Table(title="Feature Importance")
    t.add_column("Rank", justify="right")
    t.add_column("Feature")
    t.add_column("Importance", justify="right")
    t.add_column("Bar")
    for rank, (feat, imp) in enumerate(list(fi.items())[:20], 1):
        bar_len = int(imp / max_imp * 30)
        t.add_row(str(rank), feat, f"{imp:.6f}", "█" * bar_len)
    if len(fi) > 20:
        c.print(f"[dim]… {len(fi) - 20} more features[/dim]")
    c.print(t)


def print_result(intent: str, data: dict[str, Any], console: Console | None = None) -> None:
    c = console or Console()
    if "error" in data:
        c.print(f"[red]{data['error']}[/red]")
        return

    if "model_comparison" in data:
        _print_model_comparison(data, c)
        return
    if "feature_importance" in data:
        _print_feature_importance(data, c)
        return

    if intent == "eda":
        if "shape" in data:
            print_eda_summary(data, c)
            return
        if "value_counts" in data or "n_unique" in data:
            print_column_profile(data, c)
            return

    # Regression: coefficients table
    coef = data.get("coefficients")
    _print_generic(data, c)
    if isinstance(coef, dict):
        ct = Table(title="Coefficients")
        ct.add_column("feature")
        ct.add_column("coefficient", justify="right")
        for kk, vv in list(coef.items())[:40]:
            ct.add_row(str(kk), str(vv))
        c.print(ct)


def print_analyst_result(result: Any, code: str, console: Console | None = None) -> None:
    """Render whatever the analyst code produced."""
    c = console or Console()
    c.print(f"[dim]$ {code}[/dim]")

    if result is None:
        c.print("[yellow](no result)[/yellow]")
        return

    # Scalar
    if isinstance(result, (int, float, np.integer, np.floating, bool)):
        c.print(f"\n  [bold cyan]{result}[/bold cyan]\n")
        return

    if isinstance(result, str):
        c.print(f"\n  {result}\n")
        return

    # pandas Series
    if isinstance(result, pd.Series):
        t = Table(title=result.name or "result")
        t.add_column(str(result.index.name or "index"))
        t.add_column("value", justify="right")
        for idx, val in result.items():
            t.add_row(str(idx), _fmt(val))
        c.print(t)
        return

    # pandas DataFrame
    if isinstance(result, pd.DataFrame):
        t = Table(title="result")
        t.add_column(str(result.index.name or ""))
        for col in result.columns:
            t.add_column(str(col), justify="right")
        for idx, row in result.iterrows():
            t.add_row(str(idx), *[_fmt(v) for v in row])
        c.print(t)
        return

    # dict
    if isinstance(result, dict):
        t = Table()
        t.add_column("key")
        t.add_column("value", justify="right")
        for k, v in result.items():
            t.add_row(str(k), _fmt(v))
        c.print(t)
        return

    # fallback
    c.print(result)


def _fmt(v: Any) -> str:
    if isinstance(v, (float, np.floating)):
        return f"{v:.4g}"
    return str(v)


def _print_generic(data: dict[str, Any], c: Console) -> None:
    skip = {"coefficients", "per_column", "numeric_summary", "correlation", "plot",
            "model_comparison", "feature_importance", "feature_names"}
    t = Table(show_header=True)
    t.add_column("Key")
    t.add_column("Value")
    for k, v in data.items():
        if k in skip:
            continue
        s = str(v)
        if len(s) > 120:
            s = s[:117] + "..."
        t.add_row(str(k), s)
    c.print(t)
