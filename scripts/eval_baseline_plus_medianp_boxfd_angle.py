#!/usr/bin/env python3
"""
Evaluate baseline GPT-2 token statistics paired with:
  - median_p = exp(-median(NLL))
  - fd_box_angle_walk = box-counting dimension of the angle walk built from NLLs

Split: balanced 6000 train / 1200 test (seed 42 by default).
Classifier: logistic regression on z-scored features fit on train only.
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


def load_rows() -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    with DATA_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def _balanced_pool(rows: List[Dict[str, object]], per_class: int, seed: int):
    rng = np.random.default_rng(seed)
    humans = [r for r in rows if r["is_human"]]
    ais = [r for r in rows if not r["is_human"]]
    rng.shuffle(humans)
    rng.shuffle(ais)
    if len(humans) < per_class or len(ais) < per_class:
        raise ValueError(
            f"Need at least {per_class} human and {per_class} AI rows; "
            f"have {len(humans)} and {len(ais)}."
        )
    pool = humans[:per_class] + ais[:per_class]
    rng.shuffle(pool)
    return pool


def _split_exact_balanced(pool: List[Dict[str, object]], train_n: int, test_n: int):
    if train_n % 2 or test_n % 2:
        raise ValueError("train_n and test_n must be even for balanced human/AI splits.")
    train_per_class = train_n // 2
    test_per_class = test_n // 2
    humans = [r for r in pool if r["is_human"]]
    ais = [r for r in pool if not r["is_human"]]
    if len(humans) < train_per_class + test_per_class or len(ais) < train_per_class + test_per_class:
        raise ValueError("Pool is too small for requested split sizes.")
    train = humans[:train_per_class] + ais[:train_per_class]
    test = (
        humans[train_per_class : train_per_class + test_per_class]
        + ais[train_per_class : train_per_class + test_per_class]
    )
    return train, test


def main() -> int:
    seed = int(os.environ.get("EVAL_SEED", "42"))
    train_n = int(os.environ.get("FINAL_TRAIN_N", "6000"))
    test_n = int(os.environ.get("FINAL_TEST_N", "1200"))
    pool_per_class = (train_n + test_n) // 2

    rows = load_rows()
    pool = _balanced_pool(rows, pool_per_class, seed)
    train_rows, test_rows = _split_exact_balanced(pool, train_n, test_n)

    client = PerplexityClient()

    train_feats: List[Dict[str, float]] = []
    train_labels: List[int] = []
    for idx, row in enumerate(train_rows, start=1):
        if idx == 1 or idx % 200 == 0:
            print(f"[train] {idx}/{len(train_rows)}", flush=True)
        scores = client.get_token_scores(str(row["text"]))
        train_feats.append(combined_baseline_medianp_boxfd_angle(scores))
        train_labels.append(0 if row["is_human"] else 1)

    x_train, names = vectorize_feature_dicts(train_feats)
    model = train_logistic_regression(
        x_train,
        train_labels,
        learning_rate=0.05,
        epochs=2500,
        l2=0.02,
        feature_names=names,
    )

    test_feats: List[Dict[str, float]] = []
    test_labels: List[int] = []
    for idx, row in enumerate(test_rows, start=1):
        if idx == 1 or idx % 200 == 0:
            print(f"[test] {idx}/{len(test_rows)}", flush=True)
        scores = client.get_token_scores(str(row["text"]))
        test_feats.append(combined_baseline_medianp_boxfd_angle(scores))
        test_labels.append(0 if row["is_human"] else 1)

    x_test, _ = vectorize_feature_dicts(test_feats, names)
    test_scores = model.predict_proba(x_test)
    metrics = metrics_at_threshold(test_scores, test_labels, 0.5)

    out = Path(
        os.environ.get(
            "FINAL_METRICS_PATH",
            "results/metrics_baseline_plus_medianp_boxfd_angle_6000_1200_1024.txt",
        )
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        "\n".join(
            [
                "--- Evaluation (baseline stats + median_p + fd_box_angle_walk) ---",
                f"GPT-2 model: {client.model_name}",
                f"GPT2_MAX_TOKENS: {client.max_tokens}",
                f"Seed: {seed}",
                f"Train: n={len(train_rows)}",
                f"Test:  n={len(test_rows)}",
                f"Feature count: {len(names)}",
                "",
                f"Test accuracy @0.5: {metrics['accuracy']:.6f}",
                f"precision: {metrics['precision']:.6f}",
                f"recall:    {metrics['recall']:.6f}",
                f"fpr:       {metrics['fpr']:.6f}",
                f"tp/tn/fp/fn: {int(metrics['tp'])}/{int(metrics['tn'])}/{int(metrics['fp'])}/{int(metrics['fn'])}",
                "",
            ]
        ),
        encoding="utf-8",
    )

    print(out.read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
