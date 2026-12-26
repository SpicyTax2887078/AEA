"""Normalized semantic–spectral disagreement."""

import numpy as np
from scipy.spatial.distance import jensenshannon


def distribution(values) -> np.ndarray:
    values = np.nan_to_num(np.asarray(values, dtype=float), nan=0., posinf=0., neginf=0.)
    values = np.maximum(values, 0.)
    return values/values.sum() if values.sum() else np.full(values.shape, 1/len(values))


def semantic_spectral_conflict(semantic_probs, spectral_probs, metric="js") -> float:
    left, right = distribution(semantic_probs), distribution(spectral_probs)
    if left.shape != right.shape:
        raise ValueError("Hypothesis distributions must use the same support")
    if metric == "l1":
        return float(np.abs(left-right).sum()/2)
    if metric != "js":
        raise ValueError("Expected js or l1")
    return float(np.clip(jensenshannon(left, right, base=2.)**2, 0., 1.))
