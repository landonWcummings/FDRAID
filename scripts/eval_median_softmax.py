#!/usr/bin/env python3
"""
Evaluate predictive power of **median per-token softmax probability** under GPT-2.

For each document, GPT-2 gives p_t = P(token_t | prior) for each predicted position
(same as existing PerplexityClient: length = num_tokens - 1 after BPE).

Feature: median_p = median(exp(-NLL_t)) = median(p_t) over those positions.

Classifier: single threshold on median_p learned on TRAIN (grid over unique values +
 midpoints). Label AI if median_p >= threshold when AI median is higher on train,
 else AI if median_p <= threshold.

Env:
  EVAL_SEED=42
  EVAL_TRAIN_SIZE=1000
  EVAL_TEST_SIZE=200
  GPT2_MAX_TOKENS=768
  GPT2_TOKEN_STATS=0   # recommended: faster, only need token log-probs
  MEDIAN_SOFTMAX_METRICS=results/metrics_median_softmax.txt
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from src.evaluator import DATA_PATH
from src.perplexity_llm import PerplexityClient


def _load_jsonl(path: Path) -> List[Dict]:
    rows = []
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


def _best_threshold(
    values: np.ndarray, labels: np.ndarray
) -> Tuple[float, bool, float]:
    """
    labels: 0 human, 1 AI
    Returns (threshold, ai_if_higher, train_accuracy)
    """
    human_vals = values[labels == 0]
    ai_vals = values[labels == 1]
    if human_vals.size == 0 or ai_vals.size == 0:
        return 0.5, True, 0.0

    ai_higher = float(np.median(ai_vals)) >= float(np.median(human_vals))
    candidates = np.unique(np.concatenate([values, (values[:-1] + values[1:]) / 2.0]))
    best_thr = float(candidates[0])
    best_acc = -1.0
    for thr in candidates:
        if ai_higher:
            pred = (values >= thr).astype(int)
        else:
            pred = (values <= thr).astype(int)
        acc = float(np.mean(pred == labels))
        if acc > best_acc or (acc == best_acc and thr < best_thr):
            best_acc = acc
            best_thr = float(thr)
    return best_thr, ai_higher, best_acc


def _accuracy(values: np.ndarray, labels: np.ndarray, thr: float, ai_if_higher: bool) -> float:
    if ai_if_higher:
        pred = (values >= thr).astype(int)
    else:
        pred = (values <= thr).astype(int)
    return float(np.mean(pred == labels))


def main() -> int:
    seed = int(os.environ.get("EVAL_SEED", "42"))
    train_size = int(os.environ.get("EVAL_TRAIN_SIZE", "1000"))
    test_size = int(os.environ.get("EVAL_TEST_SIZE", "200"))
    pool_size = train_size + test_size
    metrics_path = Path(os.environ.get("MEDIAN_SOFTMAX_METRICS", "results/metrics_median_softmax.txt"))

    all_rows = _load_jsonl(DATA_PATH)
    pool = _sample_balanced(all_rows, pool_size // 2, seed)
    train_rows, test_rows = _split_balanced(pool, train_size, test_size, seed)

    client = PerplexityClient()
    train_vals = []
    train_labels = []
    for idx, row in enumerate(train_rows):
        scores = client.get_token_scores(str(row["text"]))
        train_vals.append(median_softmax_prob(scores["nlls"]))
        train_labels.append(0 if row["is_human"] else 1)

    test_vals = []
    test_labels = []
    for idx, row in enumerate(test_rows):
        scores = client.get_token_scores(str(row["text"]))
        test_vals.append(median_softmax_prob(scores["nlls"]))
        test_labels.append(0 if row["is_human"] else 1)

    v_train = np.asarray(train_vals, dtype=float)
    y_train = np.asarray(train_labels, dtype=int)
    v_test = np.asarray(test_vals, dtype=float)
    y_test = np.asarray(test_labels, dtype=int)

    if np.any(np.isnan(v_train)) or np.any(np.isnan(v_test)):
        raise RuntimeError("Some documents produced empty token scores; check text length / tokenizer.")

    thr, ai_higher, train_acc = _best_threshold(v_train, y_train)
    test_acc = _accuracy(v_test, y_test, thr, ai_higher)

    human_med_train = float(np.median(v_train[y_train == 0]))
    ai_med_train = float(np.median(v_train[y_train == 1]))
    human_med_test = float(np.median(v_test[y_test == 0]))
    ai_med_test = float(np.median(v_test[y_test == 1]))

    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "--- Median softmax probability (GPT-2) ---",
        f"Model: {client.model_name}",
        f"max_tokens: {client.max_tokens}",
        f"Seed: {seed}",
        f"Train size: {train_size} (human median_p={human_med_train:.6f}, AI median_p={ai_med_train:.6f})",
        f"Test size: {test_size} (human median_p={human_med_test:.6f}, AI median_p={ai_med_test:.6f})",
        f"Rule: predict AI if median_p {'>=' if ai_higher else '<='} {thr:.8f}",
        f"Train accuracy (threshold fit on train): {train_acc:.4f}",
        f"Test accuracy: {test_acc:.4f}",
        "",
    ]
    metrics_path.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"Wrote {metrics_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
