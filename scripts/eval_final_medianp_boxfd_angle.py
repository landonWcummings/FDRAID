#!/usr/bin/env python3
"""
Final evaluation: train/test split with ONLY two features (no baseline bundle):

  - median_p = exp(-median(per-token NLL))
  - fd_box_angle_walk = box-counting dimension of the 2D angle walk built from NLLs

We z-score both features using mean/std from the TRAIN split only, then train a
small logistic regression and report test accuracy at threshold 0.5.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from src.classifier import metrics_at_threshold, train_logistic_regression
from src.fractal_analysis import fractal_feature_dict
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


def _median_p_from_nlls(nlls: List[float]) -> float:
    if not nlls:
        return 0.0
    med = float(np.median(np.asarray(nlls, dtype=float)))
    return float(math.exp(-med))


def _box_fd_angle_walk(nlls: List[float]) -> float:
    return float(fractal_feature_dict(nlls)["fd_box_angle_walk"])


def _features_for_text(client: PerplexityClient, text: str) -> Tuple[float, float]:
    scores = client.get_token_scores(text)
    nlls = scores["nlls"]
    median_p = _median_p_from_nlls(nlls)
    box_fd = _box_fd_angle_walk(nlls)
    return median_p, box_fd


def _zscore(values: np.ndarray, mean: float, std: float) -> np.ndarray:
    if std < 1e-12:
        return values - mean
    return (values - mean) / std


def main() -> int:
    seed = int(os.environ.get("EVAL_SEED", "42"))
    train_n = int(os.environ.get("FINAL_TRAIN_N", "6000"))
    test_n = int(os.environ.get("FINAL_TEST_N", "1200"))
    pool_per_class = (train_n + test_n) // 2

    rows = load_rows()
    pool = _balanced_pool(rows, pool_per_class, seed)
    train_rows, test_rows = _split_exact_balanced(pool, train_n, test_n)

    client = PerplexityClient()

    train_mp: List[float] = []
    train_fd: List[float] = []
    train_labels: List[int] = []
    for idx, row in enumerate(train_rows, start=1):
        if idx == 1 or idx % 200 == 0:
            print(f"[train] {idx}/{len(train_rows)}", flush=True)
        mp, fd = _features_for_text(client, str(row["text"]))
        train_mp.append(mp)
        train_fd.append(fd)
        train_labels.append(0 if row["is_human"] else 1)

    mp_mean = float(np.mean(train_mp))
    mp_std = float(np.std(train_mp))
    fd_mean = float(np.mean(train_fd))
    fd_std = float(np.std(train_fd))

    def build_matrix(mps: List[float], fds: List[float]) -> np.ndarray:
        z_mp = _zscore(np.asarray(mps, dtype=float), mp_mean, mp_std)
        z_fd = _zscore(np.asarray(fds, dtype=float), fd_mean, fd_std)
        return np.column_stack([z_mp, z_fd])

    x_train = build_matrix(train_mp, train_fd)
    y_train = train_labels

    model = train_logistic_regression(
        x_train,
        y_train,
        learning_rate=0.1,
        epochs=4000,
        l2=0.05,
        feature_names=["z_median_p", "z_fd_box_angle_walk"],
    )

    test_mp: List[float] = []
    test_fd: List[float] = []
    test_labels: List[int] = []
    for idx, row in enumerate(test_rows, start=1):
        if idx == 1 or idx % 200 == 0:
            print(f"[test] {idx}/{len(test_rows)}", flush=True)
        mp, fd = _features_for_text(client, str(row["text"]))
        test_mp.append(mp)
        test_fd.append(fd)
        test_labels.append(0 if row["is_human"] else 1)

    x_test = build_matrix(test_mp, test_fd)
    test_scores = model.predict_proba(x_test)
    metrics = metrics_at_threshold(test_scores, test_labels, 0.5)

    out_metrics = Path(os.environ.get("FINAL_METRICS_PATH", "results/metrics_final_medianp_boxfd_angle_6000_1200.txt"))
    out_metrics.parent.mkdir(parents=True, exist_ok=True)
    out_metrics.write_text(
        "\n".join(
            [
                "--- Final Evaluation (median_p + box FD angle walk only) ---",
                f"GPT-2 model: {client.model_name}",
                f"GPT2_MAX_TOKENS: {client.max_tokens}",
                f"Seed: {seed}",
                f"Train: n={len(train_rows)} (balanced)",
                f"Test:  n={len(test_rows)} (balanced)",
                "",
                "Features:",
                "- median_p = exp(-median(NLL))",
                "- fd_box_angle_walk = box_counting_dimension(nll_to_angle_walk(NLL))",
                "",
                "Normalization:",
                "- z-score median_p using train mean/std",
                "- z-score fd_box_angle_walk using train mean/std",
                "",
                "Classifier:",
                "- logistic regression (src/classifier.py)",
                "",
                f"Train stats: median_p mean/std = {mp_mean:.6f} / {mp_std:.6f}",
                f"Train stats: box_fd mean/std = {fd_mean:.6f} / {fd_std:.6f}",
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

    print(out_metrics.read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
