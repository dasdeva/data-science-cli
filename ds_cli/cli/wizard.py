"""Interactive wizard for missing router params."""

from __future__ import annotations

from typing import Any

from ds_cli.session.context import SessionContext

QUESTIONS = {
    "outcome": "Which column is the outcome (y)?",
    "y": "Which column is the outcome (y)?",
    "treatment": "Which column is treatment?",
    "post": "Which column indicates post-period (0/1) or time?",
    "time_var": "Which column is time or post indicator?",
    "running_var": "Which column is the running variable?",
    "running": "Which column is the running variable?",
    "cutoff": "What is the RDD cutoff? (number, default 0)",
    "instruments": "Which column(s) are instruments? (comma-separated)",
    "iv": "Which column(s) are instruments? (comma-separated)",
    "endogenous": "Which column is endogenous?",
    "controls": "Which columns are controls? (comma-separated, or blank)",
    "predictors": "Which columns are predictors? (comma-separated)",
    "columns": "Which columns to use? (comma-separated)",
    "post_period": "Which column is post-period?",
    "bandwidth": "RDD bandwidth (number, or blank for auto)",
    "intent": "What analysis? (eda / outlier / regression / causal)",
    "ANTHROPIC_API_KEY": "Set ANTHROPIC_API_KEY in .env or environment, then restart.",
}


def run_wizard(
    plan: dict[str, Any],
    ctx: SessionContext,
    input_fn=input,
) -> dict[str, Any]:
    """Fill missing params interactively; return updated plan."""
    cols = list(ctx.schema.keys())
    missing = list(plan.get("missing") or [])
    params = dict(plan.get("params") or {})

    for key in missing:
        q = QUESTIONS.get(key, f"Value for {key}?")
        print(q)
        if cols:
            print("Columns:", ", ".join(cols[:40]) + ("..." if len(cols) > 40 else ""))
        ans = input_fn("> ").strip()
        if not ans and key == "cutoff":
            params["cutoff"] = 0.0
            continue
        if key in ("controls", "predictors", "columns", "instruments", "iv") and "," in ans:
            params[key] = [x.strip() for x in ans.split(",") if x.strip()]
        elif key in ("controls", "predictors", "columns", "instruments", "iv"):
            params[key] = [ans] if ans else []
        elif key == "cutoff" or key == "bandwidth":
            try:
                params[key] = float(ans) if ans else None
            except ValueError:
                params[key] = ans
        else:
            params[key] = ans

    plan["params"] = params
    plan["missing"] = []
    plan["clarification_needed"] = False
    return plan
