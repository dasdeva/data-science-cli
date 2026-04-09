"""Router JSON parsing and mocked API."""

from __future__ import annotations

import json
import os
from unittest.mock import MagicMock

from ds_cli.cli import router


def test_parse_plan_valid():
    raw = json.dumps(
        {
            "intent": "eda",
            "method": "profile",
            "params": {},
            "confidence": 0.9,
            "missing": [],
            "clarification_needed": False,
        }
    )
    plan = router._parse_plan(raw)
    assert plan is not None
    assert plan["intent"] == "eda"


def test_parse_plan_invalid():
    assert router._parse_plan("not json") is None


def test_route_with_mock_client(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")

    class FakeBlock:
        type = "text"
        text = json.dumps(
            {
                "intent": "regression",
                "method": "ols",
                "params": {"outcome": "y", "predictors": ["x"]},
                "confidence": 0.9,
                "missing": [],
                "clarification_needed": False,
            }
        )

    class FakeMsg:
        content = [FakeBlock()]

    fake = MagicMock()
    fake.messages.create.return_value = FakeMsg()

    plan = router.route("run ols", {"columns": ["y", "x"]}, client=fake)
    assert plan["intent"] == "regression"
    assert plan["confidence"] == 0.9


def test_route_no_api_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    plan = router.route("hello", {})
    assert plan.get("clarification_needed") is True
    assert "ANTHROPIC_API_KEY" in (plan.get("missing") or [])
