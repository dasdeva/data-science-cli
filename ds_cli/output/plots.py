"""Matplotlib static and Plotly interactive (saved to disk)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go


def save_histogram(
    series: pd.Series,
    path: Path,
    title: str = "Histogram",
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 4))
    s = pd.to_numeric(series, errors="coerce").dropna()
    ax.hist(s, bins=min(30, max(10, len(s) // 10)), edgecolor="black", alpha=0.7)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def save_scatter(
    x: pd.Series,
    y: pd.Series,
    path: Path,
    title: str = "Scatter",
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    d = pd.DataFrame({"x": x, "y": y}).apply(pd.to_numeric, errors="coerce").dropna()
    if len(d) > 2000:
        d = d.sample(2000, random_state=42)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(d["x"], d["y"], alpha=0.5, s=8)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def save_plotly_scatter(
    x: pd.Series,
    y: pd.Series,
    path: Path,
    title: str = "Interactive scatter",
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    d = pd.DataFrame({"x": x, "y": y}).apply(pd.to_numeric, errors="coerce").dropna()
    if len(d) > 3000:
        d = d.sample(3000, random_state=42)
    fig = go.Figure(data=go.Scatter(x=d["x"], y=d["y"], mode="markers", marker=dict(size=5, opacity=0.5)))
    fig.update_layout(title=title)
    fig.write_html(str(path))
    return path
