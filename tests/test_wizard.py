"""Wizard merges missing keys."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ds_cli.cli import wizard
from ds_cli.session.context import SessionContext


def test_wizard_fills_outcome():
    ctx = SessionContext()
    ctx.set_data(Path("dummy.csv"), pd.DataFrame({"a": [1, 2], "b": [3, 4]}))
    plan = {
        "intent": "regression",
        "method": "ols",
        "params": {},
        "missing": ["outcome"],
        "clarification_needed": True,
    }
    out = wizard.run_wizard(plan, ctx, input_fn=lambda _: "a")
    assert out["params"]["outcome"] == "a"
    assert out["missing"] == []
