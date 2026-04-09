"""Codegen emitter writes a file."""

from __future__ import annotations

from pathlib import Path

from ds_cli.codegen.emitter import emit


def test_emit_eda(tmp_path):
    p = emit("eda", "profile", {}, Path("/tmp/does_not_matter.csv"), out_dir=tmp_path)
    assert p.exists()
    text = p.read_text()
    assert "read_csv" in text or "read_parquet" in text
