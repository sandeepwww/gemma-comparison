"""
Build BEIR / retrieval metric dashboards: HTML from template + Chart.js payloads.
"""

from __future__ import annotations

import html
import json
import logging
import os
from typing import Any

logger = logging.getLogger(__name__)

# Metrics preferred for the dashboard (order preserved; must exist in all runs).
CHART_METRIC_PREFERENCE: tuple[str, ...] = (
    "NDCG@10",
    "NDCG@100",
    "Recall@10",
    "Recall@100",
    "MRR@10",
    "MAP@10",
)

_DEFAULT_TEMPLATE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "templates",
    "metrics_dashboard.html",
)


def _html_escape(s: str) -> str:
    return html.escape(s, quote=True)


def _json_for_script(obj: Any) -> str:
    """Embed JSON inside <script>; avoid breaking out via </script> in strings."""
    return json.dumps(obj).replace("<", "\\u003c")


def select_chart_metrics(
    runs: dict[str, dict[str, float]],
    run_keys: list[str],
    preference: tuple[str, ...] = CHART_METRIC_PREFERENCE,
) -> list[str]:
    """Intersection of metric names across runs, ordered by `preference`."""
    if not run_keys:
        return []
    common: set[str] = set(runs[run_keys[0]].keys())
    for k in run_keys[1:]:
        common &= set(runs[k].keys())
    ordered = [m for m in preference if m in common]
    if ordered:
        return ordered
    return sorted(common)[:8]


def build_chart_datasets(
    runs: dict[str, dict[str, float]],
    run_order: list[tuple[str, str]],
    chart_metrics: list[str],
    palette: tuple[str, ...] = ("#2d6a4f", "#1d3557", "#bc6c25"),
) -> list[dict[str, Any]]:
    datasets = []
    for i, (key, label) in enumerate(run_order):
        metrics = runs.get(key, {})
        datasets.append(
            {
                "label": label,
                "data": [round(metrics.get(metric, 0.0), 5) for metric in chart_metrics],
                "backgroundColor": palette[i % len(palette)],
            }
        )
    return datasets


def render_metrics_dashboard_html(
    runs: dict[str, dict[str, float]],
    run_order: list[tuple[str, str]],
    chart_metrics: list[str],
    title: str,
    template_path: str | None = None,
) -> str:
    """Fill the HTML template; returns final document as a string."""
    path = template_path or _DEFAULT_TEMPLATE
    with open(path, encoding="utf-8") as f:
        tpl = f.read()

    thead_cells = "".join(f"<th>{_html_escape(m)}</th>" for m in chart_metrics)
    tbody_rows: list[str] = []
    for key, lab in run_order:
        m = runs.get(key, {})
        cells = "".join(f"<td>{m.get(metric, 0.0):.5f}</td>" for metric in chart_metrics)
        tbody_rows.append(f"<tr><td>{_html_escape(lab)}</td>{cells}</tr>")
    tbody_html = "\n          ".join(tbody_rows)

    datasets = build_chart_datasets(runs, run_order, chart_metrics)

    esc_title = _html_escape(title)
    return (
        tpl.replace("__HTML_TITLE__", esc_title)
        .replace("__SUBTITLE__", esc_title)
        .replace("__THEAD_CELLS__", thead_cells)
        .replace("__TBODY_ROWS__", tbody_html)
        .replace("__CHART_LABELS_JSON__", _json_for_script(chart_metrics))
        .replace("__CHART_DATASETS_JSON__", _json_for_script(datasets))
    )


def write_metrics_dashboard_html(
    output_path: str,
    runs: dict[str, dict[str, float]],
    run_order: list[tuple[str, str]],
    chart_metrics: list[str],
    title: str,
    template_path: str | None = None,
) -> None:
    """Write the dashboard HTML next to (or at) `output_path`."""
    html_out = render_metrics_dashboard_html(
        runs, run_order, chart_metrics, title, template_path=template_path
    )
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html_out)
    logger.info("Wrote %s", output_path)
