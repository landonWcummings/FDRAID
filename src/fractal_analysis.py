from __future__ import annotations

import math
from typing import Dict, Iterable, Tuple

import numpy as np


EPS = 1e-9


def _as_array(values: Iterable[float]) -> np.ndarray:
    arr = np.asarray(list(values), dtype=float)
    if arr.size == 0:
        return np.array([0.0], dtype=float)
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    return arr


def robust_zscore(values: Iterable[float]) -> np.ndarray:
    """Median/MAD normalization is less sensitive to rare GPT-2 token spikes."""
    arr = _as_array(values)
    median = float(np.median(arr))
    mad = float(np.median(np.abs(arr - median)))
    if mad < EPS:
        std = float(np.std(arr))
        return (arr - float(np.mean(arr))) / (std + EPS)
    return (arr - median) / (1.4826 * mad + EPS)


def nll_to_weighted_walk(nlls: list) -> np.ndarray:
    """
    Convert per-token NLL into a bounded 1D walk.

    The earlier prototype used exp(NLL), which lets one rare token dominate the
    whole curve. This version keeps the same monotone intent while using tanh on
    robustly-normalized surprise so the path remains numerically stable.
    """
    arr = _as_array(nlls)
    if arr.size < 2:
        return arr.copy()

    z = robust_zscore(arr)
    diffs = np.diff(arr, prepend=arr[0])
    weights = 1.0 + np.tanh(np.clip(z, -4.0, 4.0))
    return np.cumsum(diffs * weights)


def nll_to_angle_walk(nlls: list, max_turn: float = math.pi * 0.85) -> np.ndarray:
    """Map surprise deltas to turn angles and return an x/y random-walk path."""
    arr = _as_array(nlls)
    if arr.size == 1:
        return np.column_stack(([0.0], [0.0]))

    dz = robust_zscore(np.diff(arr, prepend=arr[0]))
    turns = np.tanh(np.clip(dz, -4.0, 4.0)) * max_turn
    headings = np.cumsum(turns)
    lengths = 1.0 + 0.25 * np.tanh(np.clip(robust_zscore(arr), -4.0, 4.0))
    x = np.cumsum(np.cos(headings) * lengths)
    y = np.cumsum(np.sin(headings) * lengths)
    return np.column_stack((x, y))


def nll_to_graph_points(nlls: list, within_doc_normalize: bool = True) -> np.ndarray:
    """Return points for the graph x=token index, y=surprisal for plotting.

    By default y is a within-document robust z-score of the provided series.
    Set ``within_doc_normalize=False`` to plot the raw per-token values passed in
    (for example, after a corpus-level global z-score has already been applied).
    """
    arr = _as_array(nlls)
    y = robust_zscore(arr) if within_doc_normalize else arr
    x = np.arange(y.size, dtype=float)
    return np.column_stack((x, y))

def text_to_series(text: str) -> np.ndarray:
    """
    DEPRECATED: Use nll_to_weighted_walk with LLM output instead.
    Kept for backward compatibility in visualizer if needed, 
    but now defaults to a simple ASCII walk.
    """
    if not text:
        return np.array([0.0])
    values = np.array([ord(c) for c in text], dtype=float)
    centered = values - np.mean(values)
    return np.cumsum(centered)


def higuchi_fractal_dimension(X: np.ndarray, k_max: int = 10) -> float:
    """
    Estimates the fractal dimension of a 1D time series using Higuchi's method.
    """
    X = _as_array(X)
    N = len(X)
    if N < 2:
        return 0.0

    k_max = max(2, min(k_max, max(2, N // 2)))
    lk_values = []
    for k in range(1, k_max + 1):
        l_m_k = []
        for m in range(k):
            indices = np.arange(m, N, k)
            if len(indices) < 2:
                continue
            length = np.sum(np.abs(np.diff(X[indices])))
            normalized_length = length * (N - 1) / (k * (len(indices) - 1))
            l_m_k.append(normalized_length)
            
        if l_m_k:
            lk_values.append(np.mean(l_m_k))
        else:
            lk_values.append(1e-9)

    x = np.log(1.0 / np.arange(1, len(lk_values) + 1))
    y = np.log(np.array(lk_values) + 1e-9)
    
    if len(x) < 2:
        return 0.0
    
    slope, _ = np.polyfit(x, y, 1)
    return float(slope)


def katz_fractal_dimension(series: Iterable[float]) -> float:
    arr = _as_array(series)
    n = arr.size
    if n < 3:
        return 0.0

    distances = np.abs(np.diff(arr))
    path_length = float(np.sum(distances))
    diameter = float(np.max(np.abs(arr - arr[0])))
    if path_length < EPS or diameter < EPS:
        return 0.0
    return float(math.log10(n) / (math.log10(diameter / path_length + EPS) + math.log10(n)))


def box_counting_dimension(points: np.ndarray, num_scales: int = 8) -> float:
    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2 or pts.shape[0] < 4:
        return 0.0

    mins = pts.min(axis=0)
    spans = pts.max(axis=0) - mins
    valid = spans > EPS
    if not np.any(valid):
        return 0.0
    pts = (pts[:, valid] - mins[valid]) / spans[valid]

    max_power = max(2, min(num_scales + 1, int(math.log2(max(pts.shape[0], 4)))))
    box_sizes = 1.0 / (2 ** np.arange(1, max_power + 1))
    counts = []
    used_sizes = []
    for size in box_sizes:
        cells = np.floor(pts / size).astype(int)
        count = len({tuple(row) for row in cells})
        if count > 1:
            counts.append(count)
            used_sizes.append(size)

    if len(counts) < 2:
        return 0.0
    slope, _ = np.polyfit(np.log(1.0 / np.asarray(used_sizes)), np.log(counts), 1)
    return float(slope)


def hurst_exponent(series: Iterable[float]) -> float:
    arr = _as_array(series)
    n = arr.size
    if n < 16:
        return 0.5

    max_power = int(math.log2(n))
    scales = np.array([2**p for p in range(3, max_power)])
    fluctuations = []
    used_scales = []
    for scale in scales:
        if scale >= n:
            continue
        chunks = n // scale
        if chunks < 2:
            continue
        reshaped = arr[: chunks * scale].reshape(chunks, scale)
        rms = []
        x = np.arange(scale, dtype=float)
        for chunk in reshaped:
            slope, intercept = np.polyfit(x, chunk, 1)
            detrended = chunk - (slope * x + intercept)
            rms.append(float(np.sqrt(np.mean(detrended**2))))
        mean_rms = float(np.mean(rms))
        if mean_rms > EPS:
            fluctuations.append(mean_rms)
            used_scales.append(scale)

    if len(fluctuations) < 2:
        return 0.5
    slope, _ = np.polyfit(np.log(used_scales), np.log(fluctuations), 1)
    return float(slope)


def multiscale_roughness_slope(series: Iterable[float]) -> float:
    arr = _as_array(series)
    if arr.size < 8:
        return 0.0

    windows = [w for w in (2, 4, 8, 16, 32) if w < arr.size // 2]
    if len(windows) < 2:
        return 0.0
    roughness = []
    used_windows = []
    for window in windows:
        kernel = np.ones(window) / window
        smooth = np.convolve(arr, kernel, mode="valid")
        if smooth.size > 1:
            roughness.append(float(np.std(np.diff(smooth))))
            used_windows.append(window)
    if len(roughness) < 2 or max(roughness) < EPS:
        return 0.0
    slope, _ = np.polyfit(np.log(used_windows), np.log(np.asarray(roughness) + EPS), 1)
    return float(slope)


def fractal_feature_dict(nlls: list, graph_within_doc_normalize: bool = True) -> Dict[str, float]:
    """Extract multiple finite-sequence fractal/roughness estimates."""
    arr = _as_array(nlls)
    weighted_walk = nll_to_weighted_walk(arr.tolist())
    angle_walk = nll_to_angle_walk(arr.tolist())
    graph_points = nll_to_graph_points(arr.tolist(), within_doc_normalize=graph_within_doc_normalize)
    return {
        "fd_higuchi_nll": higuchi_fractal_dimension(arr),
        "fd_higuchi_weighted_walk": higuchi_fractal_dimension(weighted_walk),
        "fd_katz_nll": katz_fractal_dimension(arr),
        "fd_katz_weighted_walk": katz_fractal_dimension(weighted_walk),
        "fd_box_graph": box_counting_dimension(graph_points),
        "fd_box_angle_walk": box_counting_dimension(angle_walk),
        "hurst_nll": hurst_exponent(arr),
        "roughness_slope": multiscale_roughness_slope(arr),
    }

def get_text_fd(text: str, nlls: list = None) -> float:
    """Helper to go from text (and optionally NLLs) directly to FD."""
    if nlls is not None:
        series = nll_to_weighted_walk(nlls)
    else:
        series = text_to_series(text)
    return higuchi_fractal_dimension(series)
