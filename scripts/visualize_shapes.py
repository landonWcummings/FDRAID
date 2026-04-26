#!/usr/bin/env python3
from __future__ import annotations

import base64
import html
import os
from io import BytesIO
from pathlib import Path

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


OUT_PATH = Path("results/five_shape_examples.html")


def _fig_to_base64(fig) -> str:
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def _pick_examples(count: int):
    rows = load_data()
    humans = [row for row in rows if row["is_human"]]
    ais = [row for row in rows if not row["is_human"]]

    examples = []
    for row in humans[:3]:
        examples.append(row)
    for row in ais[: max(0, count - len(examples))]:
        examples.append(row)
    return examples[:count]


def _plot_example(row, nlls):
    graph_points = nll_to_graph_points(nlls)
    weighted_walk = nll_to_weighted_walk(nlls)
    angle_walk = nll_to_angle_walk(nlls)
    features = fractal_feature_dict(nlls)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    label = "Human" if row["is_human"] else "AI"
    title = f"{label} | {row.get('domain') or 'unknown domain'} | {row.get('model') or 'unknown model'}"
    fig.suptitle(title, fontsize=12)

    axes[0].plot(graph_points[:, 0], graph_points[:, 1], linewidth=1.4)
    axes[0].set_title(
        "Token Surprisal Graph\n"
        f"Higuchi FD={features['fd_higuchi_nll']:.3f}, Box FD={features['fd_box_graph']:.3f}"
    )
    axes[0].set_xlabel("Token Index")
    axes[0].set_ylabel("Normalized Surprisal")
    axes[0].grid(alpha=0.25)

    axes[1].plot(weighted_walk, linewidth=1.4, color="#7a3db8")
    weighted_fd = higuchi_fractal_dimension(weighted_walk)
    axes[1].set_title(f"Weighted Walk\nHiguchi FD={weighted_fd:.3f}")
    axes[1].set_xlabel("Token Index")
    axes[1].set_ylabel("Cumulative Step")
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
    count = int(os.environ.get("SHAPE_EXAMPLES", "5"))
    client = PerplexityClient()
    examples = _pick_examples(count)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    cards = []
    for idx, row in enumerate(examples, start=1):
        scores = client.get_token_scores(row["text"])
        nlls = scores["nlls"]
        img, features = _plot_example(row, nlls)
        text = html.escape(row["text"][:600])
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
              <p class="dims">{dims}</p>
              <img src="data:image/png;base64,{img}" />
              <details><summary>Text preview</summary><p>{text}</p></details>
            </section>
            """
        )

    OUT_PATH.write_text(
        f"""
        <!doctype html>
        <html>
        <head>
          <meta charset="utf-8" />
          <title>Fractal Detector Shape Examples</title>
          <style>
            body {{ font-family: -apple-system, BlinkMacSystemFont, sans-serif; margin: 32px; background: #f6f6f6; color: #222; }}
            h1 {{ margin-bottom: 8px; }}
            .intro {{ color: #555; max-width: 980px; }}
            .card {{ background: white; border-radius: 12px; padding: 20px; margin: 24px 0; box-shadow: 0 2px 12px rgba(0,0,0,0.08); }}
            .meta, .dims {{ color: #555; }}
            .dims {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }}
            img {{ width: 100%; border: 1px solid #ddd; border-radius: 8px; }}
            details {{ margin-top: 12px; }}
          </style>
        </head>
        <body>
          <h1>Fractal Detector Shape Examples</h1>
          <p class="intro">
            Each example shows three shapes derived from GPT-2 token surprisal:
            the normalized surprisal graph, a bounded weighted walk, and the 2D angle walk.
            Fractal dimensions are overlaid in the plot titles and summarized above each image.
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
