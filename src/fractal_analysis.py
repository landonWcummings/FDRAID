import numpy as np

def nll_to_weighted_walk(nlls: list) -> np.ndarray:
    """
    Converts a sequence of Negative Log Likelihoods (NLL) into a 1D numeric series.
    
    Formula:
    1. Calculate incremental change: delta_i = NLL_i - NLL_{i-1}
    2. Apply monotone amplitude weight: w_i = exp(NLL_i)
       This ensures that high surprise (high PPL/NLL) creates larger swings in the walk,
       which typically increases the Fractal Dimension.
    3. Compute cumulative sum of weighted changes.
    
    Args:
        nlls: List of NLL values per token.
    """
    if not nlls:
        return np.array([0.0])
    
    nlls_arr = np.array(nlls, dtype=float)
    
    # 1. Incremental change (delta PPL/NLL)
    diffs = np.diff(nlls_arr, prepend=0)
    
    # 2. Monotone scaling: higher NLL -> higher weight
    weights = np.exp(nlls_arr)
    
    # Weighted steps
    weighted_steps = diffs * weights
    
    # 3. Cumulative sum (the 'walk')
    series = np.cumsum(weighted_steps)
    return series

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
    N = len(X)
    if N < 2:
        return 0.0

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

    x = np.log(1.0 / np.arange(1, k_max + 1))
    y = np.log(np.array(lk_values) + 1e-9)
    
    if len(x) < 2:
        return 0.0
    
    slope, _ = np.polyfit(x, y, 1)
    return slope

def get_text_fd(text: str, nlls: list = None) -> float:
    """Helper to go from text (and optionally NLLs) directly to FD."""
    if nlls is not None:
        series = nll_to_weighted_walk(nlls)
    else:
        series = text_to_series(text)
    return higuchi_fractal_dimension(series)
