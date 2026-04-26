from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List

import numpy as np


@dataclass
class LogisticModel:
    feature_names: List[str]
    mean: List[float]
    scale: List[float]
    weights: List[float]
    bias: float

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        mean = np.asarray(self.mean, dtype=float)
        scale = np.asarray(self.scale, dtype=float)
        weights = np.asarray(self.weights, dtype=float)
        z = (x - mean) / scale
        logits = z @ weights + self.bias
        return 1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))

    def to_dict(self) -> Dict[str, object]:
        return {
            "feature_names": self.feature_names,
            "mean": self.mean,
            "scale": self.scale,
            "weights": self.weights,
            "bias": self.bias,
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, object]) -> "LogisticModel":
        return cls(
            feature_names=list(payload["feature_names"]),
            mean=[float(x) for x in payload["mean"]],
            scale=[float(x) for x in payload["scale"]],
            weights=[float(x) for x in payload["weights"]],
            bias=float(payload["bias"]),
        )


def train_logistic_regression(
    x: np.ndarray,
    y: Iterable[int],
    learning_rate: float = 0.05,
    epochs: int = 1200,
    l2: float = 0.02,
    feature_names: List[str] | None = None,
) -> LogisticModel:
    labels = np.asarray(list(y), dtype=float)
    if x.ndim != 2 or x.shape[0] != labels.size:
        raise ValueError("x and y have incompatible shapes")

    mean = np.mean(x, axis=0)
    scale = np.std(x, axis=0)
    scale[scale < 1e-9] = 1.0
    z = (x - mean) / scale
    weights = np.zeros(z.shape[1], dtype=float)
    bias = 0.0

    for _ in range(epochs):
        logits = np.clip(z @ weights + bias, -40.0, 40.0)
        probs = 1.0 / (1.0 + np.exp(-logits))
        error = probs - labels
        grad_w = (z.T @ error) / labels.size + l2 * weights
        grad_b = float(np.mean(error))
        weights -= learning_rate * grad_w
        bias -= learning_rate * grad_b

    return LogisticModel(
        feature_names=feature_names or [f"feature_{idx}" for idx in range(x.shape[1])],
        mean=mean.astype(float).tolist(),
        scale=scale.astype(float).tolist(),
        weights=weights.astype(float).tolist(),
        bias=float(bias),
    )


def threshold_at_fpr(scores: Iterable[float], labels: Iterable[int], target_fpr: float) -> float:
    score_arr = np.asarray(list(scores), dtype=float)
    label_arr = np.asarray(list(labels), dtype=int)
    human_scores = score_arr[label_arr == 0]
    if human_scores.size == 0:
        return 0.5
    return float(np.quantile(human_scores, 1.0 - target_fpr, method="higher"))


def metrics_at_threshold(scores: Iterable[float], labels: Iterable[int], threshold: float) -> Dict[str, float]:
    score_arr = np.asarray(list(scores), dtype=float)
    label_arr = np.asarray(list(labels), dtype=int)
    pred = (score_arr >= threshold).astype(int)
    tp = int(np.sum((pred == 1) & (label_arr == 1)))
    tn = int(np.sum((pred == 0) & (label_arr == 0)))
    fp = int(np.sum((pred == 1) & (label_arr == 0)))
    fn = int(np.sum((pred == 0) & (label_arr == 1)))
    total = max(1, label_arr.size)
    return {
        "accuracy": float((tp + tn) / total),
        "precision": float(tp / max(1, tp + fp)),
        "recall": float(tp / max(1, tp + fn)),
        "fpr": float(fp / max(1, fp + tn)),
        "tp": float(tp),
        "tn": float(tn),
        "fp": float(fp),
        "fn": float(fn),
    }
