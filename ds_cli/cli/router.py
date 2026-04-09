"""Claude-powered intent router: metadata only, JSON plan."""

from __future__ import annotations

import json
import os
import re
from typing import Any

from anthropic import Anthropic

MODEL = "claude-sonnet-4-20250514"

SYSTEM_PROMPT = """You are an intent classifier for a local data science CLI.

Valid intents (exactly one per response): eda, outlier, regression, causal.

Valid methods by intent:
- eda: profile, column_profile
- outlier: iqr, zscore, isolation_forest
- regression: ols, linear, ridge, lasso, local_linear, compare_models, feature_importance
- causal: did, rdd, iv

Return ONLY valid JSON, no markdown fences, no prose. Schema:
{
  "intent": "<eda|outlier|regression|causal>",
  "method": "<method from list above>",
  "params": { ... column names and options as strings/lists ... },
  "confidence": <float 0-1>,
  "missing": ["<params still needed>"],
  "clarification_needed": <true|false>
}

Rules:
- Only use column names from the provided session metadata.
- If confidence < 0.75 OR missing is non-empty, set clarification_needed to true.
- Never request raw data rows; only column names and method choices.
- For regression params: use "outcome" for target column, "predictors" for feature list.
- If the user doesn't specify predictors, omit "predictors" from params.

Routing examples (apply the same reasoning to any dataset):
- "compare models", "which algorithm is best", "try all models", "model comparison" → regression, compare_models, params={"outcome": "<target>"}
- "feature importance", "which features matter", "what drives <target>", "most important variables" → regression, feature_importance, params={"outcome": "<target>"}
- "predict <target>" or "run regression" → regression, ols, params={"outcome": "<target>"}
- "missing values", "any nulls", "null check" → eda, profile
- "distribution of <col>", "show <col>" → eda, column_profile, params={"column": "<col>"}
- "outliers in <col>" → outlier, iqr, params={"columns": ["<col>"]}
- "correlation with <target>", "what correlates" → eda, profile
"""


def _extract_json(text: str) -> str:
    text = text.strip()
    m = re.search(r"\{[\s\S]*\}\s*$", text)
    if m:
        return m.group(0)
    return text


def route(user_text: str, session_metadata: dict[str, Any], client: Anthropic | None = None) -> dict[str, Any]:
    """Call Claude; return plan dict. On failure, return clarification_needed plan."""
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        return {
            "intent": "eda",
            "method": "profile",
            "params": {},
            "confidence": 0.0,
            "missing": ["ANTHROPIC_API_KEY"],
            "clarification_needed": True,
            "error": "ANTHROPIC_API_KEY not set",
        }

    cli = client or Anthropic(api_key=api_key)
    user_payload = json.dumps(
        {"user_message": user_text, "session": session_metadata},
        default=str,
    )

    def call(system_add: str = "") -> str:
        msg = cli.messages.create(
            model=MODEL,
            max_tokens=1024,
            system=SYSTEM_PROMPT + system_add,
            messages=[{"role": "user", "content": user_payload}],
        )
        block = msg.content[0]
        if block.type != "text":
            return ""
        return block.text

    raw = call()
    plan = _parse_plan(raw)
    if plan is None:
        raw2 = call("\nRespond with ONLY minified JSON matching the schema. No other text.")
        plan = _parse_plan(raw2)
    if plan is None:
        return {
            "intent": "eda",
            "method": "profile",
            "params": {},
            "confidence": 0.0,
            "missing": ["intent"],
            "clarification_needed": True,
            "error": "Could not parse JSON from model",
        }

    conf = float(plan.get("confidence") or 0.0)
    missing = plan.get("missing") or []
    if not isinstance(missing, list):
        missing = []
    need = conf < 0.75 or len(missing) > 0
    plan["clarification_needed"] = bool(plan.get("clarification_needed")) or need
    plan["missing"] = missing
    plan["confidence"] = conf
    return plan


def _parse_plan(raw: str) -> dict[str, Any] | None:
    try:
        js = _extract_json(raw)
        return json.loads(js)
    except json.JSONDecodeError:
        return None
