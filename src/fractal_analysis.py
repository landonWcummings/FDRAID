import numpy as np

def text_to_series(text: str) -> np.ndarray:
    """
    Converts a paragraph into a 1D numeric series.
    Mapping: Cumulative sum of (character ASCII value - mean ASCII value).
    This creates a 'random walk' where the trajectory reflects the 
    structural patterns of the text.
    """
    if not text:
        return np.array([0.0])
    
    # Convert characters to their integer values
    values = np.array([ord(c) for c in text], dtype=float)
    
    # Center the data by subtracting the mean to remove DC offset
    centered = values - np.mean(values)
    
    # Create a cumulative sum (the 'walk')
    series = np.cumsum(centered)
    return series

def higuchi_fractal_dimension(X: np.ndarray, k_max: int = 10) -> float:
    """
    Estimates the fractal dimension of a 1D time series using Higuchi's method.
    
    Args:
        X: The input numeric series.
        k_max: Maximum window size for calculating length.
        
    Returns:
        The estimated fractal dimension (slope of log(L(k)) vs log(1/k)).
    """
    N = len(X)
    if N < 2:
        return 0.0

    lk_values = []
    for k in range(1, k_max + 1):
        l_m_k = []
        for m in range(k):
            # Calculate the length of the curve for this window and offset
            indices = np.arange(m, N, k)
            if len(indices) < 2:
                continue
            
            diffs = np.abs(np.diff(X[indices]))
            # Standard Higuchi normalization: L_m(k) = (sum |...|) / ((N-m)/k * k)
            # Simplified for slope estimation:
            l_m_k.append(np.sum(diffs) / (k * (len(indices)-1)))
            
        if l_m_k:
            lk_values.append(np.mean(l_m_k))
        else:
            lk_values.append(0.0)

    # We want the slope of log(L(k)) vs log(1/k)
    x = np.log(1.0 / np.arange(1, k_max + 1))
    y = np.log(np.array(lk_values) + 1e-9) # Avoid log(0)
    
    # Linear regression to find the slope (Fractal Dimension)
    if len(x) < 2:
        return 0.0
    
    slope, _ = np.polyfit(x, y, 1)
    return slope

def get_text_fd(text: str) -> float:
    """Helper to go from text directly to FD."""
    series = text_to_series(text)
    return higuchi_fractal_dimension(series)
