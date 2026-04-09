"""Render reproducible standalone .py scripts from Jinja2 templates."""

from __future__ import annotations

import base64
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader, select_autoescape


def _templates_dir() -> Path:
    return Path(__file__).resolve().parent / "templates"


def emit(
    intent: str,
    method: str,
    params: dict[str, Any],
    data_path: Path,
    out_dir: Path | None = None,
) -> Path:
    """Write a standalone script; return path."""
    intent = intent.lower()
    name = {"eda": "eda", "outlier": "outlier", "regression": "regression", "causal": "causal"}.get(
        intent, "eda"
    )
    env = Environment(
        loader=FileSystemLoader(str(_templates_dir())),
        autoescape=select_autoescape(enabled_extensions=()),
        trim_blocks=True,
        lstrip_blocks=True,
    )
    tpl = env.get_template(f"{name}.py.j2")
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = out_dir or Path.cwd() / "ds_cli_outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"repro_{intent}_{ts}.py"
    payload = json.dumps(params, default=str).encode("utf-8")
    b64 = base64.b64encode(payload).decode("ascii")
    body = tpl.render(
        method=method,
        params_b64=b64,
        data_path=str(data_path.resolve()),
        generated_at=ts,
    )
    out_path.write_text(body, encoding="utf-8")
    return out_path
