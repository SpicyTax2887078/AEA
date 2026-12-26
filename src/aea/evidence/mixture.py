"""Constrained nonnegative linear mixing with diagnostic residuals."""

import numpy as np
from scipy.optimize import nnls


def test_mixture(spectrum: np.ndarray, endmembers: dict[str, np.ndarray], threshold=.12) -> dict:
    if len(endmembers) < 2:
        return {"available": False, "reason": "At least two known or background endmembers are required"}
    names = list(endmembers)
    signatures = np.stack(list(endmembers.values()), axis=1)
    strength = max(float(np.linalg.norm(signatures)), .001)*20
    weights, _ = nnls(np.vstack((signatures, np.full((1, len(names)), strength))),
                      np.append(spectrum, strength), maxiter=20*len(names))
    if weights.sum():
        weights /= weights.sum()
    reconstructed = signatures@weights
    scale = max(np.linalg.norm(spectrum), 1e-8)
    residual = float(np.linalg.norm(spectrum-reconstructed)/scale)
    pure_residual = float(np.linalg.norm(signatures-spectrum[:, None], axis=0).min()/scale)
    return {"available": True, "weights": dict(zip(names, map(float, weights))),
            "residual": residual, "pure_residual": pure_residual,
            "explained": bool(residual <= threshold and pure_residual-residual >= .025 and np.sum(weights > .10) >= 2)}
