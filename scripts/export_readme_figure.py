#!/usr/bin/env python3
"""
Build PNG (and SVG) figures for the README from a run_beir_context_mismatch JSON export.

  python scripts/export_readme_figure.py --input-json docs/examples/sample_full_results.json

Or after a real benchmark:

  python scripts/export_readme_figure.py --input-json full_results.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any

# Matplotlib imported lazily in main() for clearer --help without the extra dep.

BAR_METRICS = ("NDCG@10", "Recall@100", "MRR@10")
NDCG_KS = (1, 3, 5, 10, 100, 1000)
PALETTE = ("#2d6a4f", "#1d3557", "#bc6c25")
BG = "#0f1419"
FG = "#e8eef4"
MUTED = "#8b9cb3"


def load_payload(path: str) -> tuple[dict[str, dict[str, float]], list[tuple[str, str]]]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    runs = data["runs"]
    order_raw = data.get("run_order")
    if order_raw:
        run_order = [(item["key"], item["label"]) for item in order_raw]
    else:
        run_order = [(k, k) for k in runs]
    return runs, run_order


def plot_grouped_bar(
    runs: dict[str, dict[str, float]],
    run_order: list[tuple[str, str]],
    out_png: str,
    out_svg: str | None,
    title: str,
) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    n_metrics = len(BAR_METRICS)
    n_runs = len(run_order)
    x = np.arange(n_metrics, dtype=float)
    width = min(0.22, 0.7 / max(n_runs, 1))

    fig, ax = plt.subplots(figsize=(10, 4.8), facecolor=BG)
    ax.set_facecolor(BG)

    for i, (key, label) in enumerate(run_order):
        m = runs[key]
        vals = [float(m.get(metric, 0.0)) for metric in BAR_METRICS]
        offset = width * (i - (n_runs - 1) / 2)
        ax.bar(
            x + offset,
            vals,
            width,
            label=label,
            color=PALETTE[i % len(PALETTE)],
            edgecolor="#1a2332",
            linewidth=0.5,
        )

    ax.set_ylabel("Score", color=MUTED)
    ax.set_xlabel("")
    ax.set_title(title, color=FG, fontsize=13, pad=12)
    ax.set_xticks(x)
    ax.set_xticklabels(BAR_METRICS, color=MUTED)
    ax.set_ylim(0, 1.05)
    ax.tick_params(colors=MUTED)
    ax.grid(axis="y", color="#2a3544", linestyle="-", linewidth=0.6, alpha=0.7)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        ncol=min(3, n_runs),
        frameon=False,
        labelcolor=FG,
        fontsize=9,
    )
    for spine in ax.spines.values():
        spine.set_color("#2a3544")
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.22)
    fig.savefig(out_png, dpi=160, facecolor=BG, edgecolor="none")
    if out_svg:
        fig.savefig(out_svg, facecolor=BG, edgecolor="none")
    plt.close(fig)


def plot_ndcg_curves(
    runs: dict[str, dict[str, float]],
    run_order: list[tuple[str, str]],
    out_png: str,
    out_svg: str | None,
    title: str,
) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 4.2), facecolor=BG)
    ax.set_facecolor(BG)
    x_labels = [f"@{k}" for k in NDCG_KS]

    for i, (key, label) in enumerate(run_order):
        m = runs[key]
        ys = [float(m.get(f"NDCG@{k}", 0.0)) for k in NDCG_KS]
        if not any(ys):
            continue
        ax.plot(
            range(len(NDCG_KS)),
            ys,
            marker="o",
            markersize=5,
            linewidth=2,
            label=label,
            color=PALETTE[i % len(PALETTE)],
        )

    ax.set_xticks(range(len(NDCG_KS)))
    ax.set_xticklabels(x_labels, color=MUTED)
    ax.set_ylabel("NDCG", color=MUTED)
    ax.set_title(title, color=FG, fontsize=13, pad=10)
    ax.set_ylim(0.5, 0.85)
    ax.tick_params(colors=MUTED)
    ax.grid(axis="both", color="#2a3544", linestyle="-", linewidth=0.5, alpha=0.6)
    ax.legend(loc="lower right", frameon=False, labelcolor=FG, fontsize=9)
    for spine in ax.spines.values():
        spine.set_color("#2a3544")
    fig.tight_layout()
    fig.savefig(out_png, dpi=160, facecolor=BG, edgecolor="none")
    if out_svg:
        fig.savefig(out_svg, facecolor=BG, edgecolor="none")
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-json",
        default="docs/examples/sample_full_results.json",
        help="Output from run_beir_context_mismatch.py (--output_json)",
    )
    parser.add_argument(
        "--out-dir",
        default="readme-assets",
        help="Directory for benchmark-top-metrics.* and benchmark-ndcg-by-k.*",
    )
    parser.add_argument(
        "--no-svg",
        action="store_true",
        help="Only write PNG files",
    )
    parser.add_argument(
        "--title-prefix",
        default="SciFact (full test) — EmbeddingGemma-300m",
        help="Chart title prefix (dataset + model)",
    )
    args = parser.parse_args()

    try:
        import matplotlib  # noqa: F401
    except ImportError:
        print("matplotlib is required. Install with: pip install -r requirements-figures.txt", file=sys.stderr)
        return 1

    runs, run_order = load_payload(args.input_json)
    os.makedirs(args.out_dir, exist_ok=True)

    ds = None
    with open(args.input_json, encoding="utf-8") as f:
        cfg = json.load(f).get("config") or {}
        ds = cfg.get("dataset", "dataset")

    title_bar = f"{args.title_prefix}\nTop retrieval metrics by configuration"
    title_line = f"{args.title_prefix}\nNDCG vs cutoff k"

    svg_bar = None if args.no_svg else os.path.join(args.out_dir, "benchmark-top-metrics.svg")
    svg_line = None if args.no_svg else os.path.join(args.out_dir, "benchmark-ndcg-by-k.svg")

    plot_grouped_bar(
        runs,
        run_order,
        os.path.join(args.out_dir, "benchmark-top-metrics.png"),
        svg_bar,
        title_bar,
    )
    plot_ndcg_curves(
        runs,
        run_order,
        os.path.join(args.out_dir, "benchmark-ndcg-by-k.png"),
        svg_line,
        title_line,
    )

    print(f"Wrote figures to {args.out_dir}/ (from {args.input_json}, dataset={ds})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
