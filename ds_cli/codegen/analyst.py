"""LLM-powered code generator for EDA and ad-hoc queries."""

from __future__ import annotations

import os
import re
from typing import Any

import numpy as np
import pandas as pd
from anthropic import Anthropic

MODEL = "claude-sonnet-4-20250514"

# Intents that should go to the validated engine, not codegen.
ENGINE_INTENTS = {"regression", "outlier", "causal"}

_FORBIDDEN = re.compile(
    r"\b(import|open|exec|eval|compile|__import__|subprocess|shutil|os\.)\b"
)
_FORBIDDEN_CALLS = re.compile(r"\.(fit|transform)\s*\(")

_SYSTEM = """You are a data analyst writing short, precise pandas code.

STRICT RULES — violating any of these makes the code unusable:
1. The DataFrame is already loaded as `df`. Do NOT load files or use pd.read_csv.
2. Only use `pd` (pandas) and `np` (numpy). No other imports.
3. Assign the final answer to a variable named `result`. Nothing else matters.
4. ONLY use column names that appear verbatim in the schema below — exact spelling, spaces, case.
5. Write read-only code. Do NOT mutate `df` (no df.drop(inplace=True), no df['new_col'] = ...).
6. Keep it to 1–5 lines. If the question needs a trained model or causal inference, write: result = "Use a regression or causal analysis for this."
7. No markdown fences, no comments, no explanation — only executable Python.

Scope of what you can compute:
- Counts, value counts, group sizes, nunique
- Aggregations: mean, median, std, min, max, quantile, sum
- groupby + agg
- Filtering and boolean masks
- .describe(), .corr(), .cov()
- String operations on object columns
- pd.crosstab, pd.pivot_table
- Statistical properties: .skew(), .kurt(), .corr() between two series
  Example "what is the skewness of Avg. Area Income": result = df['Avg. Area Income'].skew()
  Example "correlations with Price": result = df.corr()['Price'].sort_values(ascending=False)

What NOT to do:
- Do NOT train models (no sklearn.fit, no statsmodels)
- Do NOT answer questions about causality, regression coefficients, or outlier detection — those use a separate engine
- Do NOT hallucinate column names

The DataFrame schema is injected into each user message. Read it carefully before writing code.
"""


def generate_code(question: str, grounded_schema: str, plan: dict[str, Any]) -> str:
    """Ask Claude to write pandas code that answers `question`."""
    cli = Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    payload = (
        f"Question: {question}\n\n"
        f"{grounded_schema}\n\n"
        f"Router plan (for context): intent={plan.get('intent')}, "
        f"method={plan.get('method')}, params={plan.get('params')}\n\n"
        f"Write the Python code now:"
    )
    msg = cli.messages.create(
        model=MODEL,
        max_tokens=256,
        system=_SYSTEM,
        messages=[{"role": "user", "content": payload}],
    )
    code = msg.content[0].text.strip()
    # Strip markdown fences if the model ignores the instructions
    code = re.sub(r"^```(?:python)?\n?|^```\n?|```\s*$", "", code, flags=re.MULTILINE).strip()
    return code


def execute(code: str, df: pd.DataFrame) -> Any:
    """Run generated code in a restricted namespace; return `result`."""
    if _FORBIDDEN.search(code) or _FORBIDDEN_CALLS.search(code):
        raise ValueError(f"Generated code contains a forbidden pattern:\n{code}")
    ns: dict[str, Any] = {"df": df, "pd": pd, "np": np}
    exec(compile(code, "<analyst>", "exec"), ns)  # noqa: S102
    if "result" not in ns:
        raise ValueError("Generated code did not assign to `result`")
    return ns["result"]
