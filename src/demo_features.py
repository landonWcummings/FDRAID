from __future__ import annotations

import math
from typing import Dict, List

import numpy as np

from src.features import baseline_feature_dict
from src.fractal_analysis import fractal_feature_dict


def median_p_from_nlls(nlls: List[float]) -> float:
    if not nlls:
        return 0.0
    med = float(np.median(np.asarray(nlls, dtype=float)))
    return float(math.exp(-med))


def combined_baseline_medianp_boxfd_angle(scores: Dict[str, List[float]]) -> Dict[str, float]:
    feats = baseline_feature_dict(scores)
    nlls = scores.get("nlls", [])
    feats["median_p_exp_neg_median_nll"] = median_p_from_nlls(nlls)
    feats["fd_box_angle_walk"] = float(fractal_feature_dict(nlls)["fd_box_angle_walk"])
    return feats
