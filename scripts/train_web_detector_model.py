#!/usr/bin/env python3
"""
Train and export the logistic model used by the local web demo.

Default: balanced 6000 train rows from data/raid_sample.jsonl, seed 42,
GPT2_MAX_TOKENS=1024, features = baseline stats + median_p + fd_box_angle_walk.

Writes web/detector_bundle.json containing:
  - logistic model weights
  - feature order
  - decision threshold (default 0.5)
  - global NLL mean/std computed on train token stream (for plotting global z)
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List

import numpy as np

from src.classifier import metrics_at_threshold, train_logistic_regression
from src.demo_features import combined_baseline_medianp_boxfd_angle
from src.features import vectorize_feature_dicts
from src.perplexity_llm import PerplexityClient


DATA_PATH = Path("data/raid_sample.jsonl")
OUT_PATH = Path(os.environ.get("WEB_DETECTOR_BUNDLE", "web/detector_bundle.json"))


def load_rows() -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    with DATA_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def balanced_train_rows(rows: List[Dict[str, object]], train_n: int, seed: int):
    if train_n % 2:
        raise ValueError("train_n must be even for a balanced split.")
    per_class = train_n // 2
    rng = np.random.default_rng(seed)
    humans = [r for r in rows if r["is_human"]]
    ais = [r for r in rows if not r["is_human"]]
    rng.shuffle(humans)
    rng.shuffle(ais)
    if len(humans) < per_class or len(ais) < per_class:
        raise ValueError("Not enough rows for requested train_n.")
    train = humans[:per_class] + ais[:per_class]
    rng.shuffle(train)
    return train


def main() -> int:
    seed = int(os.environ.get("EVAL_SEED", "42"))
    train_n = int(os.environ.get("WEB_TRAIN_N", "6000"))

    rows = load_rows()
    train_rows = balanced_train_rows(rows, train_n, seed)
    client = PerplexityClient()

    feats: List[Dict[str, float]] = []
    labels: List[int] = []
    all_nlls: List[float] = []

    for idx, row in enumerate(train_rows, start=1):
        if idx == 1 or idx % 200 == 0:
            print(f"[train] {idx}/{len(train_rows)}", flush=True)
        scores = client.get_token_scores(str(row["text"]))
        all_nlls.extend(scores.get("nlls", []))
        feats.append(combined_baseline_medianp_boxfd_angle(scores))
        labels.append(0 if row["is_human"] else 1)

    arr = np.asarray(all_nlls, dtype=float)
    nll_mean = float(np.mean(arr)) if arr.size else 0.0
    nll_std = float(np.std(arr)) if arr.size else 1.0
    if nll_std < 1e-9:
        nll_std = 1.0

    x_train, names = vectorize_feature_dicts(feats)
    model = train_logistic_regression(
        x_train,
        labels,
        learning_rate=0.05,
        epochs=2500,
        l2=0.02,
        feature_names=names,
    )

    train_scores = model.predict_proba(x_train)
    threshold = float(os.environ.get("WEB_THRESHOLD", "0.5"))
    train_metrics = metrics_at_threshold(train_scores, labels, threshold)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "meta": {
            "seed": seed,
            "train_n": len(train_rows),
            "gpt2_model": client.model_name,
            "gpt2_max_tokens": client.max_tokens,
            "threshold": threshold,
            "train_accuracy_at_threshold": train_metrics["accuracy"],
        },
        "nll_global": {"mean": nll_mean, "std": nll_std},
        "model": model.to_dict(),
    }
    OUT_PATH.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
