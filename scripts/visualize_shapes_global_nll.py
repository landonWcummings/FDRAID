#!/usr/bin/env python3
"""
Visualize geometries after *global* normalization of per-token NLL.

We estimate global mean/std of NLL across many per-token samples drawn from a
train subset of RAID rows (flatten all token NLL values together), then for
each displayed example replace:

    nll_t -> (nll_t - global_mean) / global_std

and build the same three geometries used elsewhere, but on this globally
scaled surprisal series.
"""
from __future__ import annotations

import html
import json
import os
from io import BytesIO
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np

from src.evaluator import load_data
from src.fractal_analysis import (
    box_counting_dimension,
    fractal_feature_dict,
    higuchi_fractal_dimension,
    nll_to_angle_walk,
    nll_to_graph_points,
    nll_to_weighted_walk,
)
from src.perplexity_llm import PerplexityClient


OUT_PATH = Path("results/global_nll_shape_examples.html")


def _fig_to_base64(fig) -> str:
    import base64

    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def _balanced_pool(rows: List[Dict[str, object]], per_class: int, seed: int):
    rng = np.random.default_rng(seed)
    humans = [r for r in rows if r["is_human"]]
    ais = [r for r in rows if not r["is_human"]]
    rng.shuffle(humans)
    rng.shuffle(ais)
    sampled = humans[:per_class] + ais[:per_class]
    rng.shuffle(sampled)
    return sampled


def _global_nll_stats(train_rows: List[Dict[str, object]], client: PerplexityClient) -> Tuple[float, float]:
    all_nlls: List[float] = []
    for row in train_rows:
        scores = client.get_token_scores(str(row["text"]))
        all_nlls.extend(scores["nlls"])
    arr = np.asarray(all_nlls, dtype=float)
    if arr.size == 0:
        return 0.0, 1.0
    mean = float(np.mean(arr))
    std = float(np.std(arr))
    if std < 1e-9:
        std = 1.0
    return mean, std


def _global_normalize_nlls(nlls: List[float], mean: float, std: float) -> List[float]:
    return [float((n - mean) / std) for n in nlls]


def _plot_example(row, nlls_global: List[float]):
    graph_points = nll_to_graph_points(nlls_global, within_doc_normalize=False)
    weighted_walk = nll_to_weighted_walk(nlls_global)
    angle_walk = nll_to_angle_walk(nlls_global)
    features = fractal_feature_dict(nlls_global, graph_within_doc_normalize=False)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    label = "Human" if row["is_human"] else "AI"
    title = f"{label} | {row.get('domain') or 'unknown domain'} | {row.get('model') or 'unknown model'}"
    fig.suptitle(title + " | global NLL z-score", fontsize=12)

    axes[0].plot(graph_points[:, 0], graph_points[:, 1], linewidth=1.4)
    axes[0].set_title(
        "Token Surprisal Graph (global z on NLL)\n"
        f"Higuchi FD={features['fd_higuchi_nll']:.3f}, Box FD={features['fd_box_graph']:.3f}"
    )
    axes[0].set_xlabel("Token Index")
    axes[0].set_ylabel("Global z Score")
    axes[0].grid(alpha=0.25)

    axes[1].plot(weighted_walk, linewidth=1.4, color="#7a3db8")
    weighted_fd = higuchi_fractal_dimension(weighted_walk)
    axes[1].set_title(f"Weighted Walk\nHiguchi FD={weighted_fd:.3f}")
    axes[1].set_xlabel("Token Index")
    axes[1].set_ylabel("Cumulative Value")
    axes[1].grid(alpha=0.25)

    axes[2].plot(angle_walk[:, 0], angle_walk[:, 1], linewidth=1.4, color="#0c7c59")
    angle_fd = box_counting_dimension(angle_walk)
    axes[2].scatter(angle_walk[0, 0], angle_walk[0, 1], s=18, color="green", label="start")
    axes[2].scatter(angle_walk[-1, 0], angle_walk[-1, 1], s=18, color="red", label="end")
    axes[2].set_title(f"Angle Walk Shape\nBox FD={angle_fd:.3f}")
    axes[2].set_xlabel("x")
    axes[2].set_ylabel("y")
    axes[2].axis("equal")
    axes[2].grid(alpha=0.25)
    axes[2].legend(fontsize=8)

    fig.tight_layout()
    return _fig_to_base64(fig), features


def main() -> int:
    seed = int(os.environ.get("EVAL_SEED", "42"))
    train_per_class = int(os.environ.get("GLOBAL_SHAPE_TRAIN_PER_CLASS", "400"))
    show_count = int(os.environ.get("GLOBAL_SHAPE_EXAMPLES", "5"))

    rows = load_data()
    train_pool = _balanced_pool(rows, train_per_class, seed)

    client = PerplexityClient()
    g_mean, g_std = _global_nll_stats(train_pool, client)

    # Pick display examples from the remaining data (avoid reusing train rows)
    train_ids = {row.get("id") for row in train_pool}
    remaining = [r for r in rows if r.get("id") not in train_ids]
    rng = np.random.default_rng(seed + 1)
    humans = [r for r in remaining if r["is_human"]]
    ais = [r for r in remaining if not r["is_human"]]
    rng.shuffle(humans)
    rng.shuffle(ais)
    examples = humans[:3] + ais[: max(0, show_count - 3)]
    examples = examples[:show_count]

    cards = []
    for idx, row in enumerate(examples, start=1):
        scores = client.get_token_scores(str(row["text"]))
        nlls_global = _global_normalize_nlls(scores["nlls"], g_mean, g_std)
        img, features = _plot_example(row, nlls_global)
        text = html.escape(str(row["text"])[:600])
        label = "Human" if row["is_human"] else "AI"
        dims = html.escape(
            ", ".join(
                [
                    f"Higuchi NLL={features['fd_higuchi_nll']:.3f}",
                    f"Higuchi walk={features['fd_higuchi_weighted_walk']:.3f}",
                    f"Katz NLL={features['fd_katz_nll']:.3f}",
                    f"Box angle={features['fd_box_angle_walk']:.3f}",
                    f"Hurst={features['hurst_nll']:.3f}",
                ]
            )
        )
        cards.append(
            f"""
            <section class="card">
              <h2>Example {idx}: {label}</h2>
              <p class="meta">domain={html.escape(str(row.get('domain')))} |
                 model={html.escape(str(row.get('model')))} |
                 attack={html.escape(str(row.get('attack')))}</p>
              <p class="stats">global NLL: mean={g_mean:.4f} std={g_std:.4f} |
                 train rows={len(train_pool)} (balanced)</p>
              <p class="dims">{dims}</p>
              <img src="data:image/png;base64,{img}" />
              <details><summary>Text preview</summary><p>{text}</p></details>
            </section>
            """
        )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(
        f"""
        <!doctype html>
        <html>
        <head>
          <meta charset="utf-8" />
          <title>Global NLL Normalization Shape Examples</title>
          <style>
            body {{ font-family: -apple-system, BlinkMacSystemFont, sans-serif; margin: 32px; background: #f6f6f6; color: #222; }}
            h1 {{ margin-bottom: 8px; }}
            .intro {{ color: #555; max-width: 980px; }}
            .card {{ background: white; border-radius: 12px; padding: 20px; margin: 24px 0; box-shadow: 0 2px 12px rgba(0,0,0,0.08); }}
            .meta, .dims, .stats {{ color: #555; }}
            .dims {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
            img {{ width: 100%; border: 1px solid #ddd; border-radius: 8px; }}
            details {{ margin-top: 12px; }}
          </style>
        </head>
        <body>
          <h1>Global NLL Normalization Shape Examples</h1>
          <p class="intro">
            Step 1: sample a balanced training pool from RAID and compute a single global
            mean and standard deviation over <em>all token NLL values</em> in that pool.
            Step 2: for each displayed document, replace every token NLL with a global z-score.
            Step 3: build the surprisal graph, weighted walk, and angle walk from that
            globally scaled series (then fractal summaries are computed on those shapes).
          </p>
          {''.join(cards)}
        </body>
        </html>
        """,
        encoding="utf-8",
    )
    print(OUT_PATH)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
