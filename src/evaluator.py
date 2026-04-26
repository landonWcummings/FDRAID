from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np

from src.classifier import metrics_at_threshold, threshold_at_fpr, train_logistic_regression
from src.features import extract_feature_dict, vectorize_feature_dicts
from src.perplexity_llm import PerplexityClient


DATA_PATH = Path("data/raid_sample.jsonl")
THRESHOLD_PATH = Path(os.environ.get("EVAL_THRESHOLD_PATH", "results/threshold.json"))
METRICS_PATH = Path(os.environ.get("EVAL_METRICS_PATH", "results/metrics_run.txt"))
FEATURES_PATH = Path("results/features_cache.jsonl")
FEATURE_VERSION = "v2"


def load_data():
    data = []
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Data file {DATA_PATH} not found. Please run download_raid_sample.py first.")

    with open(DATA_PATH, "r", encoding="utf-8") as f:
        for line in f:
            data.append(json.loads(line))
    return data


def _row_id(row: Dict[str, object], index: int) -> str:
    return str(row.get("id") or f"row-{index}")


def _feature_cache_key(row_id: str, ppl_client: PerplexityClient) -> str:
    token_stats = "stats" if ppl_client.compute_token_stats else "nll"
    return f"{FEATURE_VERSION}:{ppl_client.model_name}:{ppl_client.max_tokens}:{token_stats}:{row_id}"


def _sample_balanced(data: List[Dict[str, object]], per_class: int, seed: int):
    rng = np.random.default_rng(seed)
    humans = [row for row in data if row["is_human"]]
    ais = [row for row in data if not row["is_human"]]
    rng.shuffle(humans)
    rng.shuffle(ais)
    sampled = humans[:per_class] + ais[:per_class]
    rng.shuffle(sampled)
    return sampled


def _split_rows(rows: List[Dict[str, object]], seed: int):
    rng = np.random.default_rng(seed)
    humans = [row for row in rows if row["is_human"]]
    ais = [row for row in rows if not row["is_human"]]
    train = humans[: int(len(humans) * 0.8)] + ais[: int(len(ais) * 0.8)]
    test = humans[int(len(humans) * 0.8) :] + ais[int(len(ais) * 0.8) :]
    rng.shuffle(train)
    rng.shuffle(test)
    return train, test


def _split_exact_balanced(data: List[Dict[str, object]], train_size: int, test_size: int, seed: int):
    if train_size % 2 or test_size % 2:
        raise ValueError("Exact train/test sizes must be even for balanced human/AI splits.")

    rng = np.random.default_rng(seed)
    humans = [row for row in data if row["is_human"]]
    ais = [row for row in data if not row["is_human"]]
    rng.shuffle(humans)
    rng.shuffle(ais)

    train_per_class = train_size // 2
    test_per_class = test_size // 2
    needed_per_class = train_per_class + test_per_class
    if len(humans) < needed_per_class or len(ais) < needed_per_class:
        raise ValueError(
            "Not enough balanced RAID rows for requested split: "
            f"need {needed_per_class} human and {needed_per_class} AI, "
            f"have {len(humans)} human and {len(ais)} AI."
        )

    train = humans[:train_per_class] + ais[:train_per_class]
    test = (
        humans[train_per_class : train_per_class + test_per_class]
        + ais[train_per_class : train_per_class + test_per_class]
    )
    rng.shuffle(train)
    rng.shuffle(test)
    return train, test


def _feature_cache_load() -> Dict[str, Dict[str, float]]:
    cache: Dict[str, Dict[str, float]] = {}
    if not FEATURES_PATH.exists():
        return cache
    with FEATURES_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            try:
                row = json.loads(line)
                if "cache_key" not in row:
                    continue
                cache[str(row["cache_key"])] = row["features"]
            except (KeyError, json.JSONDecodeError):
                continue
    return cache


def _feature_cache_append(cache_key: str, row_id: str, features: Dict[str, float]):
    FEATURES_PATH.parent.mkdir(parents=True, exist_ok=True)
    with FEATURES_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"cache_key": cache_key, "id": row_id, "features": features}) + "\n")


def _extract_features(rows: List[Dict[str, object]], ppl_client: PerplexityClient):
    cache = _feature_cache_load()
    feature_rows = []
    for idx, row in enumerate(rows):
        if idx and idx % 100 == 0:
            print(f"Extracted features for {idx}/{len(rows)} rows")
        row_id = _row_id(row, idx)
        cache_key = _feature_cache_key(row_id, ppl_client)
        features = cache.get(cache_key)
        if features is None:
            scores = ppl_client.get_token_scores(str(row["text"]))
            features = extract_feature_dict(scores, include_fractal=True)
            _feature_cache_append(cache_key, row_id, features)
        feature_rows.append(features)
    return feature_rows


def _select_features(feature_names: List[str], mode: str) -> List[str]:
    fractal_prefixes = ("fd_", "hurst_", "roughness_")
    if mode == "fractal":
        return [name for name in feature_names if name.startswith(fractal_prefixes)]
    if mode == "baseline":
        return [name for name in feature_names if not name.startswith(fractal_prefixes)]
    return feature_names


def _fit_and_score(train_features, train_labels, test_features, test_labels, mode: str):
    _, all_names = vectorize_feature_dicts(train_features + test_features)
    names = _select_features(all_names, mode)
    x_train, names = vectorize_feature_dicts(train_features, names)
    x_test, _ = vectorize_feature_dicts(test_features, names)
    model = train_logistic_regression(x_train, train_labels, feature_names=names)
    train_scores = model.predict_proba(x_train)
    test_scores = model.predict_proba(x_test)
    thresholds = {
        "0.50": 0.5,
        "fpr_1pct": threshold_at_fpr(train_scores, train_labels, 0.01),
        "fpr_5pct": threshold_at_fpr(train_scores, train_labels, 0.05),
    }
    metrics = {key: metrics_at_threshold(test_scores, test_labels, value) for key, value in thresholds.items()}
    return model, thresholds, metrics, test_scores


def _group_report(rows: List[Dict[str, object]], scores: Iterable[float], labels: Iterable[int], threshold: float):
    buckets: Dict[Tuple[str, str], List[int]] = {}
    score_arr = list(scores)
    label_arr = list(labels)
    for idx, row in enumerate(rows):
        for field in ("domain", "model", "attack", "decoding", "decoding_strategy"):
            value = row.get(field)
            if value:
                buckets.setdefault((field, str(value)), []).append(idx)

    lines = []
    for (field, value), indexes in sorted(buckets.items()):
        if len(indexes) < 2:
            continue
        subset_scores = [score_arr[i] for i in indexes]
        subset_labels = [label_arr[i] for i in indexes]
        metrics = metrics_at_threshold(subset_scores, subset_labels, threshold)
        lines.append(
            f"{field}={value}: n={len(indexes)} acc={metrics['accuracy']:.3f} "
            f"fpr={metrics['fpr']:.3f} recall={metrics['recall']:.3f}"
        )
    return lines


def evaluate():
    ppl_client = PerplexityClient()
    data = load_data()
    seed = int(os.environ.get("EVAL_SEED", "42"))
    explicit_train_size = os.environ.get("EVAL_TRAIN_SIZE")
    explicit_test_size = os.environ.get("EVAL_TEST_SIZE")
    if explicit_train_size and explicit_test_size:
        train_set, test_set = _split_exact_balanced(data, int(explicit_train_size), int(explicit_test_size), seed)
        subset_size = len(train_set) + len(test_set)
        split_description = f"exact train/test: {len(train_set)}/{len(test_set)}"
    else:
        subset_size = int(os.environ.get("EVAL_SUBSET_SIZE", "80"))
        sampled_data = _sample_balanced(data, subset_size, seed)
        train_set, test_set = _split_rows(sampled_data, seed)
        split_description = f"per-class sample size: {subset_size}"
    print(f"Evaluating {split_description} (Train: {len(train_set)}, Test: {len(test_set)})")

    train_features = _extract_features(train_set, ppl_client)
    test_features = _extract_features(test_set, ppl_client)
    train_labels = [0 if row["is_human"] else 1 for row in train_set]
    test_labels = [0 if row["is_human"] else 1 for row in test_set]

    results = {}
    scores_by_mode = {}
    for mode in ("baseline", "fractal", "combined"):
        model, thresholds, metrics, test_scores = _fit_and_score(
            train_features,
            train_labels,
            test_features,
            test_labels,
            mode,
        )
        results[mode] = {"model": model, "thresholds": thresholds, "metrics": metrics}
        scores_by_mode[mode] = test_scores
        print(f"{mode.title()} @ 0.50 accuracy: {metrics['0.50']['accuracy']:.2%}")

    combined = results["combined"]
    primary_threshold = combined["thresholds"]["fpr_5pct"]
    grouped_lines = _group_report(test_set, scores_by_mode["combined"], test_labels, primary_threshold)

    THRESHOLD_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "label": "probability_ai",
        "primary_threshold": float(primary_threshold),
        "target_fpr_thresholds": {key: float(value) for key, value in combined["thresholds"].items()},
        "model": combined["model"].to_dict(),
        "feature_modes": {
            mode: {
                "thresholds": {key: float(value) for key, value in result["thresholds"].items()},
                "metrics": result["metrics"],
            }
            for mode, result in results.items()
        },
    }
    with THRESHOLD_PATH.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    with METRICS_PATH.open("w", encoding="utf-8") as f:
        f.write("--- Evaluation Metrics ---\n")
        f.write(f"GPT-2 model: {ppl_client.model_name}\n")
        f.write(f"Seed: {seed}\n")
        f.write(f"Split: {split_description}\n")
        f.write(f"Train size: {len(train_set)}\n")
        f.write(f"Test size: {len(test_set)}\n\n")
        for mode, result in results.items():
            f.write(f"[{mode}]\n")
            for threshold_name, metrics in result["metrics"].items():
                threshold = result["thresholds"][threshold_name]
                f.write(
                    f"{threshold_name}: threshold={threshold:.6f} "
                    f"accuracy={metrics['accuracy']:.4f} precision={metrics['precision']:.4f} "
                    f"recall={metrics['recall']:.4f} fpr={metrics['fpr']:.4f} "
                    f"tp={int(metrics['tp'])} tn={int(metrics['tn'])} "
                    f"fp={int(metrics['fp'])} fn={int(metrics['fn'])}\n"
                )
            f.write("\n")
        f.write("[combined by group @ fpr_5pct]\n")
        for line in grouped_lines:
            f.write(line + "\n")

    return payload


if __name__ == "__main__":
    evaluate()
