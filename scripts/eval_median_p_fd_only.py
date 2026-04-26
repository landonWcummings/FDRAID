#!/usr/bin/env python3
"""
Train a detector using **only**:
  - median per-token softmax probability under GPT-2 (median_p)
  - fractal-dimension style scalars derived from the GPT-2 NLL sequence (FD features)

No baseline LM statistics (no mean/std NLL summaries, perplexity, burstiness,
rank bins, entropy, token_count, etc.).

Procedure:
  1) Balanced pool sample, fixed split 1000 train / 200 test (same helper pattern
     as other scripts: 500+500 train, 100+100 test).
  2) On TRAIN only: try several tiny logistic-regression hyperparameters and
     optional tiny nonlinear lifts (still only functions of median_p + FD vector).
  3) Pick hyperparams by TRAIN accuracy (no test peeking).
  4) Report TEST accuracy.

Env:
  EVAL_SEED=42
  EVAL_TRAIN_SIZE=1000
  EVAL_TEST_SIZE=200
  GPT2_MAX_TOKENS=256
  GPT2_TOKEN_STATS=0
  MEDIAN_FD_METRICS=results/metrics_median_fd_only.txt
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from src.classifier import train_logistic_regression
from src.evaluator import DATA_PATH
from src.fractal_analysis import fractal_feature_dict
from src.perplexity_llm import PerplexityClient


FD_KEYS = [
    "fd_higuchi_nll",
    "fd_higuchi_weighted_walk",
    "fd_katz_nll",
    "fd_katz_weighted_walk",
    "fd_box_graph",
    "fd_box_angle_walk",
    "hurst_nll",
    "roughness_slope",
]


def _load_jsonl(path: Path) -> List[Dict]:
    rows: List[Dict] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def _sample_balanced(rows: List[Dict], per_class: int, seed: int) -> List[Dict]:
    rng = np.random.default_rng(seed)
    humans = [r for r in rows if r["is_human"]]
    ais = [r for r in rows if not r["is_human"]]
    rng.shuffle(humans)
    rng.shuffle(ais)
    if len(humans) < per_class or len(ais) < per_class:
        raise ValueError(
            f"Need at least {per_class} human and {per_class} AI rows; "
            f"have {len(humans)} human, {len(ais)} AI."
        )
    out = humans[:per_class] + ais[:per_class]
    rng.shuffle(out)
    return out


def _split_balanced(rows: List[Dict], train_size: int, test_size: int, seed: int):
    if train_size % 2 or test_size % 2:
        raise ValueError("train_size and test_size must be even for balanced classes.")
    per_train = train_size // 2
    per_test = test_size // 2
    rng = np.random.default_rng(seed)
    humans = [r for r in rows if r["is_human"]]
    ais = [r for r in rows if not r["is_human"]]
    rng.shuffle(humans)
    rng.shuffle(ais)
    need = per_train + per_test
    if len(humans) < need or len(ais) < need:
        raise ValueError(
            f"Need at least {need} per class for split {train_size}/{test_size}; "
            f"have {len(humans)} human, {len(ais)} AI."
        )
    train = humans[:per_train] + ais[:per_train]
    test = humans[per_train : per_train + per_test] + ais[per_train : per_train + per_test]
    rng.shuffle(train)
    rng.shuffle(test)
    return train, test


def median_softmax_prob(nlls: List[float]) -> float:
    if not nlls:
        return float("nan")
    probs = np.exp(-np.asarray(nlls, dtype=float))
    probs = np.clip(probs, 1e-30, 1.0)
    return float(np.median(probs))


def build_feature_matrix(rows: List[Dict], client: PerplexityClient) -> Tuple[np.ndarray, List[str]]:
    fd_vecs = []
    medians = []
    for row in rows:
        scores = client.get_token_scores(str(row["text"]))
        nlls = scores["nlls"]
        medians.append(median_softmax_prob(nlls))
        fd = fractal_feature_dict(nlls)
        fd_vecs.append([float(fd[k]) for k in FD_KEYS])
    x_fd = np.asarray(fd_vecs, dtype=float)
    m = np.asarray(medians, dtype=float).reshape(-1, 1)

    # Nonlinear lifts that still only use (median_p, FD)
    # logit(median_p) helps when probabilities are skewed in (0,1)
    eps = 1e-9
    logit_m = np.log(np.clip(m, eps, 1.0 - eps) / np.clip(1.0 - m, eps, 1.0 - eps))

    parts = [
        ("median_p", m),
        ("logit_median_p", logit_m),
    ]
    for j, name in enumerate(FD_KEYS):
        col = x_fd[:, j : j + 1]
        parts.append((name, col))
        parts.append((f"{name}_sq", col**2))
        parts.append((f"median_x_{name}", m * col))

    names = [p[0] for p in parts]
    x = np.concatenate([p[1] for p in parts], axis=1)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    return x, names


def accuracy_from_proba(proba: np.ndarray, y: np.ndarray, thr: float = 0.5) -> float:
    pred = (proba >= thr).astype(int)
    return float(np.mean(pred == y))


def main() -> int:
    seed = int(os.environ.get("EVAL_SEED", "42"))
    train_size = int(os.environ.get("EVAL_TRAIN_SIZE", "1000"))
    test_size = int(os.environ.get("EVAL_TEST_SIZE", "200"))
    metrics_path = Path(os.environ.get("MEDIAN_FD_METRICS", "results/metrics_median_fd_only.txt"))

    pool_size = train_size + test_size
    all_rows = _load_jsonl(DATA_PATH)
    pool = _sample_balanced(all_rows, pool_size // 2, seed)
    train_rows, test_rows = _split_balanced(pool, train_size, test_size, seed)

    client = PerplexityClient()
    x_train, feature_names = build_feature_matrix(train_rows, client)
    y_train = np.asarray([0 if r["is_human"] else 1 for r in train_rows], dtype=int)
    x_test, _ = build_feature_matrix(test_rows, client)
    y_test = np.asarray([0 if r["is_human"] else 1 for r in test_rows], dtype=int)

    best = (-1.0, None, None)  # train_acc, hparams tuple, model
    for lr in (0.03, 0.06, 0.12):
        for epochs in (800, 2000, 4000):
            for l2 in (0.005, 0.02, 0.08):
                model = train_logistic_regression(
                    x_train,
                    y_train,
                    learning_rate=lr,
                    epochs=epochs,
                    l2=l2,
                    feature_names=feature_names,
                )
                proba = model.predict_proba(x_train)
                acc = accuracy_from_proba(proba, y_train, 0.5)
                if acc > best[0]:
                    best = (acc, (lr, epochs, l2), model)

    train_acc, hparams, model = best
    assert model is not None and hparams is not None
    test_proba = model.predict_proba(x_test)
    test_acc = accuracy_from_proba(test_proba, y_test, 0.5)

    lines = [
        "--- median_p + FD-only logistic (no baseline stats) ---",
        f"Model: {client.model_name}, max_tokens={client.max_tokens}, token_stats={client.compute_token_stats}",
        f"Seed: {seed}, train={train_size}, test={test_size}",
        f"Feature blocks: median_p, logit(median_p), each FD scalar + square + median_p*FD ({len(FD_KEYS)} FDs)",
        f"Chosen hparams (train-only): lr={hparams[0]}, epochs={hparams[1]}, l2={hparams[2]}",
        f"Train accuracy: {train_acc:.4f}",
        f"Test accuracy: {test_acc:.4f}",
        "",
        "Top |weights| (standardized space):",
    ]
    w = np.asarray(model.weights, dtype=float)
    order = np.argsort(-np.abs(w))[:12]
    for idx in order:
        lines.append(f"  {model.feature_names[idx]}: {w[idx]:+.4f}")
    lines.append(f"  bias: {model.bias:+.4f}")

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nWrote {metrics_path}")
    return 0 if test_acc > 0.8 else 1


if __name__ == "__main__":
    raise SystemExit(main())
