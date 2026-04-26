#!/usr/bin/env python3
"""
Evaluate a minimal detector using only:
  - Higuchi fractal dimension of the weighted surprisal walk (FD)
  - median per-token probability p = exp(-median(NLL))

Global z-score normalization is fit on the TRAIN split only (mean/std over samples),
then applied to train and test before logistic regression.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from src.classifier import metrics_at_threshold, train_logistic_regression
from src.fractal_analysis import get_text_fd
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


def _split_head(pool: List[Dict[str, object]], train_n: int):
    if train_n >= len(pool):
        raise ValueError("train_n must be smaller than pool size")
    train = pool[:train_n]
    test = pool[train_n:]
    return train, test


def _median_p_from_nlls(nlls: List[float]) -> float:
    if not nlls:
        return 0.0
    med = float(np.median(np.asarray(nlls, dtype=float)))
    return float(math.exp(-med))


def _features_for_text(client: PerplexityClient, text: str) -> Tuple[float, float]:
    scores = client.get_token_scores(text)
    nlls = scores["nlls"]
    fd = float(get_text_fd("", nlls=nlls))
    median_p = _median_p_from_nlls(nlls)
    return fd, median_p


def _zscore(values: np.ndarray, mean: float, std: float) -> np.ndarray:
    if std < 1e-12:
        return values - mean
    return (values - mean) / std


def main() -> int:
    seed = int(os.environ.get("EVAL_SEED", "42"))
    train_n = int(os.environ.get("GLOBAL_NORM_TRAIN", "1000"))
    test_n = int(os.environ.get("GLOBAL_NORM_TEST", "200"))
    pool_per_class = (train_n + test_n) // 2

    rows = load_rows()
    pool = _balanced_pool(rows, pool_per_class, seed)
    train_rows, test_rows = _split_head(pool, train_n)

    client = PerplexityClient()

    train_fd: List[float] = []
    train_mp: List[float] = []
    train_labels: List[int] = []
    for row in train_rows:
        fd, mp = _features_for_text(client, str(row["text"]))
        train_fd.append(fd)
        train_mp.append(mp)
        train_labels.append(0 if row["is_human"] else 1)

    fd_mean = float(np.mean(train_fd))
    fd_std = float(np.std(train_fd))
    mp_mean = float(np.mean(train_mp))
    mp_std = float(np.std(train_mp))

    def build_matrix(fds: List[float], mps: List[float]) -> np.ndarray:
        z_fd = _zscore(np.asarray(fds, dtype=float), fd_mean, fd_std)
        z_mp = _zscore(np.asarray(mps, dtype=float), mp_mean, mp_std)
        return np.column_stack([z_fd, z_mp])

    x_train = build_matrix(train_fd, train_mp)
    y_train = train_labels

    model = train_logistic_regression(
        x_train,
        y_train,
        learning_rate=0.1,
        epochs=2500,
        l2=0.05,
        feature_names=["z_fd", "z_median_p"],
    )

    test_fd: List[float] = []
    test_mp: List[float] = []
    test_labels: List[int] = []
    for row in test_rows:
        fd, mp = _features_for_text(client, str(row["text"]))
        test_fd.append(fd)
        test_mp.append(mp)
        test_labels.append(0 if row["is_human"] else 1)

    x_test = build_matrix(test_fd, test_mp)
    test_scores = model.predict_proba(x_test)
    metrics = metrics_at_threshold(test_scores, test_labels, 0.5)

    print(f"Train: n={len(train_rows)} (global norm fit on this set)")
    print(f"Test:  n={len(test_rows)}")
    print(f"FD train mean/std: {fd_mean:.6f} / {fd_std:.6f}")
    print(f"median_p train mean/std: {mp_mean:.6f} / {mp_std:.6f}")
    print(f"Accuracy @0.5: {metrics['accuracy']:.4f}")
    print(
        f"precision={metrics['precision']:.4f} recall={metrics['recall']:.4f} "
        f"fpr={metrics['fpr']:.4f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
