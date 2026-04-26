from __future__ import annotations

import math
from typing import Dict, Iterable, List, Sequence

import numpy as np

from src.fractal_analysis import fractal_feature_dict


EPS = 1e-9


def _arr(values: Iterable[float]) -> np.ndarray:
    arr = np.asarray(list(values), dtype=float)
    if arr.size == 0:
        return np.array([0.0], dtype=float)
    return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


def _safe_stat(prefix: str, values: Sequence[float]) -> Dict[str, float]:
    arr = _arr(values)
    q25, q50, q75, q90, q95 = np.percentile(arr, [25, 50, 75, 90, 95])
    diffs = np.diff(arr) if arr.size > 1 else np.array([0.0])
    return {
        f"{prefix}_mean": float(np.mean(arr)),
        f"{prefix}_std": float(np.std(arr)),
        f"{prefix}_min": float(np.min(arr)),
        f"{prefix}_max": float(np.max(arr)),
        f"{prefix}_q25": float(q25),
        f"{prefix}_median": float(q50),
        f"{prefix}_q75": float(q75),
        f"{prefix}_q90": float(q90),
        f"{prefix}_q95": float(q95),
        f"{prefix}_iqr": float(q75 - q25),
        f"{prefix}_diff_mean_abs": float(np.mean(np.abs(diffs))),
        f"{prefix}_diff_std": float(np.std(diffs)),
    }


def baseline_feature_dict(scores: Dict[str, List[float]]) -> Dict[str, float]:
    nlls = scores.get("nlls", [])
    arr = _arr(nlls)
    features = _safe_stat("nll", arr.tolist())
    features["token_count"] = float(len(nlls))
    features["perplexity"] = float(math.exp(min(float(np.mean(arr)), 50.0)))
    features["burstiness"] = float(np.var(arr) / (float(np.mean(arr)) + EPS))
    features["high_surprise_frac"] = float(np.mean(arr > np.percentile(arr, 90))) if arr.size > 1 else 0.0

    ranks = scores.get("ranks") or []
    if ranks:
        rank_arr = _arr(ranks)
        features.update(_safe_stat("rank", rank_arr.tolist()))
        features["rank_top_10_frac"] = float(np.mean(rank_arr <= 10))
        features["rank_top_100_frac"] = float(np.mean(rank_arr <= 100))
        features["rank_top_1000_frac"] = float(np.mean(rank_arr <= 1000))
        features["rank_over_1000_frac"] = float(np.mean(rank_arr > 1000))
    else:
        features.update(
            {
                "rank_mean": 0.0,
                "rank_std": 0.0,
                "rank_top_10_frac": 0.0,
                "rank_top_100_frac": 0.0,
                "rank_top_1000_frac": 0.0,
                "rank_over_1000_frac": 0.0,
            }
        )

    entropies = scores.get("entropies") or []
    if entropies:
        features.update(_safe_stat("entropy", entropies))
    else:
        features.update({"entropy_mean": 0.0, "entropy_std": 0.0})
    return features


def extract_feature_dict(scores: Dict[str, List[float]], include_fractal: bool = True) -> Dict[str, float]:
    features = baseline_feature_dict(scores)
    if include_fractal:
        features.update(fractal_feature_dict(scores.get("nlls", [])))
    return features


def vectorize_feature_dicts(rows: Sequence[Dict[str, float]], feature_names: Sequence[str] | None = None):
    if feature_names is None:
        feature_names = sorted({key for row in rows for key in row})
    matrix = np.asarray([[float(row.get(name, 0.0)) for name in feature_names] for row in rows], dtype=float)
    matrix = np.nan_to_num(matrix, nan=0.0, posinf=0.0, neginf=0.0)
    return matrix, list(feature_names)
