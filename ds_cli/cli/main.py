"""Typer entry: `ds load`, `ds chat`."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import typer
from dotenv import load_dotenv
from rich.console import Console

from ds_cli.codegen import analyst
from ds_cli.codegen.emitter import emit
from ds_cli.engine import causal, eda, outlier, regression
from ds_cli.output import tables
from ds_cli.session.context import SessionContext
from ds_cli.session.log import SessionLogWriter

from . import router, wizard

load_dotenv()

app = typer.Typer(help="ds-cli: local data science CLI (metadata-only routing to Claude).")
console = Console()
_CTX = SessionContext()
_LOG: SessionLogWriter | None = None


def _ensure_log() -> SessionLogWriter:
    global _LOG
    if _LOG is None:
        _LOG = SessionLogWriter()
    return _LOG


def _read_table(path: Path) -> pd.DataFrame:
    suf = path.suffix.lower()
    if suf in (".parquet", ".pq"):
        return pd.read_parquet(path)
    return pd.read_csv(path)


@app.command("load")
def load_cmd(filepath: Path) -> None:
    """Load CSV or Parquet, run EDA profiling, update session."""
    df = _read_table(filepath)
    _CTX.set_data(filepath, df)
    prof = eda.profile(df)
    _CTX.summary_stats = prof
    console.print("[green]Loaded[/green]", filepath.resolve(), "shape", prof["shape"])
    tables.print_eda_summary(prof, console)
    _ensure_log().append({"event": "load", "path": str(filepath.resolve()), "shape": prof["shape"]})


def _dispatch(intent: str, method: str, params: dict[str, Any]) -> dict[str, Any]:
    df = _CTX.require_df()
    intent = intent.lower()
    if intent == "eda":
        col = params.get("column")
        if col:
            return eda.column_profile(df, str(col))
        return eda.profile(df)
    if intent == "outlier":
        return outlier.run(df, method, params)
    if intent == "regression":
        return regression.run(df, method, params)
    if intent == "causal":
        return causal.run(df, method, params)
    return {"error": f"Unknown intent: {intent}"}


def _plan_summary(plan: dict[str, Any]) -> str:
    return (
        f"intent={plan.get('intent')}, method={plan.get('method')}, "
        f"params={plan.get('params')}, confidence={plan.get('confidence')}"
    )


@app.command("chat")
def chat_cmd() -> None:
    """Interactive REPL: route with Claude, run engines locally."""
    global _LOG
    _LOG = SessionLogWriter()
    console.print("ds-cli chat. Commands: help, history, load <path>, exit / quit")
    if _LOG.path:
        console.print("Session log:", _LOG.path)

    while True:
        try:
            line = input("[ds] > ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print()
            break
        if not line:
            continue
        low = line.lower()
        if low in ("exit", "quit"):
            break
        if low == "help":
            console.print(
                "Ask for EDA, outliers (IQR/Z-score/isolation), "
                "regression (OLS/Ridge/Lasso/local linear), or causal (DiD/RDD/IV). "
                "Special: load <path>, history, exit."
            )
            continue
        if low == "history":
            console.print(_CTX.format_history())
            continue
        if low.startswith("load "):
            path = Path(line[5:].strip())
            try:
                df = _read_table(path)
                _CTX.set_data(path, df)
                prof = eda.profile(df)
                _CTX.summary_stats = prof
                tables.print_eda_summary(prof, console)
                _CTX.append_history("user", line)
                _CTX.append_history("assistant", f"Loaded {path} shape {prof['shape']}")
            except Exception as e:
                console.print(f"[red]{e}[/red]")
            continue

        if _CTX.df is None:
            console.print("[red]No data loaded. Use: load <filepath>[/red]")
            continue

        _CTX.append_history("user", line)
        meta = _CTX.metadata_for_router()
        plan = router.route(line, meta)
        _ensure_log().append({"event": "router", "plan": plan})

        if plan.get("missing") == ["ANTHROPIC_API_KEY"] or plan.get("error") == "ANTHROPIC_API_KEY not set":
            console.print("[red]Set ANTHROPIC_API_KEY in .env or environment.[/red]")
            continue

        if plan.get("clarification_needed") or (plan.get("missing") and len(plan["missing"]) > 0):
            console.print("[yellow]Need clarification[/yellow]")
            plan = wizard.run_wizard(plan, _CTX)

        console.print(_plan_summary(plan))
        ans = input("Proceed? [y/n]: ").strip().lower()
        if ans != "y":
            _CTX.append_history("assistant", "Cancelled.")
            continue

        intent = str(plan.get("intent") or "eda")
        method = str(plan.get("method") or "")
        params = dict(plan.get("params") or {})

        code: str | None = None
        if intent not in analyst.ENGINE_INTENTS:
            # EDA / ad-hoc — let the LLM generate targeted pandas code
            try:
                schema = _CTX.grounded_schema()
                code = analyst.generate_code(line, schema, plan)
                df = _CTX.require_df()
                result = analyst.execute(code, df)
                tables.print_analyst_result(result, code, console)
            except Exception as e:
                console.print(f"[red]Codegen error ({e}), falling back to engine[/red]")
                result = _dispatch(intent, method, params)
                tables.print_result(intent, result, console)
        else:
            # Regression / outlier / causal — use validated engine implementations
            result = _dispatch(intent, method, params)
            tables.print_result(intent, result, console)
            try:
                script_path = emit(intent, method, params, _CTX.data_path or Path("."))
                console.print("[green]Reproducible script:[/green]", script_path)
            except Exception as e:
                console.print(f"[red]Codegen failed: {e}[/red]")

        _ensure_log().append({"event": "turn", "user": line, "plan": plan, "code": code})
        _CTX.append_history("assistant", _plan_summary(plan) + " -> done")



if __name__ == "__main__":
    app()
