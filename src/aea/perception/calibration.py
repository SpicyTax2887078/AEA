"""Automatic known/unknown threshold calibration.

Two lightweight adaptations are implemented on the HSI novelty score:

* EVT (ViSTA-RS-inspired): fit a Weibull tail to the known-class
  reconstruction residual distribution and derive a rejection threshold.
* PRISM-inspired separation: fit a two-component Gaussian mixture to the
  unlabeled-pool novelty scores and place the threshold at the posterior
  decision boundary between the known-like and unknown-like components.
  The original PRISM HCS uses high-frequency image components; here the
  spectral-spatial region embedding and its reconstruction novelty score
  already play the role of the density score.
"""

from dataclasses import replace
import logging

import numpy as np
from scipy.stats import weibull_min
from sklearn.mixture import GaussianMixture

LOGGER = logging.getLogger(__name__)


def evt_threshold(errors, tail_quantile: float = 0.9, significance: float = 0.05) -> tuple[float, dict]:
    """Fit a Weibull tail to known reconstruction errors and return a threshold.

    The known-class errors are observed samples; a new sample is rejected as
    unknown when its upper-tail probability is below ``significance``.
    """
    values = np.asarray(errors, dtype=float).ravel()
    values = values[np.isfinite(values) & (values >= 0)]
    if len(values) == 0:
        raise ValueError("No finite non-negative reconstruction errors for EVT calibration")
    tail_quantile = float(np.clip(tail_quantile, 0.05, 0.99))
    significance = float(np.clip(significance, 1e-6, 0.49))
    tail_fraction = max(1.0 - tail_quantile, 1e-6)
    fallback = float(np.quantile(values, 1.0 - significance))
    info = {
        "method": "evt",
        "tail_quantile": tail_quantile,
        "significance": significance,
        "n_known": int(len(values)),
        "fallback_quantile": fallback,
    }
    try:
        cutoff = float(np.quantile(values, tail_quantile))
        tail = values[values >= cutoff]
        if len(tail) < 4:
            tail = values
        shape, loc, scale = weibull_min.fit(tail, floc=0.0)
        # The tail contains fraction tail_fraction of the full distribution.
        # A total false-rejection rate of significance corresponds to the
        # (1 - significance / tail_fraction) quantile of the fitted tail.
        q = 1.0 - significance / tail_fraction
        if not (0.0 < q < 1.0):
            q = 1.0 - significance
        threshold = float(weibull_min.ppf(q, shape, loc=loc, scale=scale))
        if not np.isfinite(threshold) or threshold <= 0:
            raise ValueError("Non-finite Weibull threshold")
        # Guard against extreme extrapolation from tiny tail samples.
        upper = max(float(np.max(values)) * 5.0, fallback * 5.0, 1e-6)
        threshold = float(np.clip(threshold, fallback * 0.5, upper))
        info.update({"shape": float(shape), "loc": float(loc), "scale": float(scale),
                     "tail_size": int(len(tail)), "raw_threshold": threshold})
        return threshold, info
    except Exception as error:  # pragma: no cover - numerical fallback
        LOGGER.warning("EVT fit failed (%s); using empirical quantile", error)
        info.update({"error": str(error), "tail_size": 0})
        return fallback, info


def prism_gmm_threshold(scores, seed: int = 42, min_pool: int = 20,
                        min_component_weight: float = 0.05,
                        min_gap: float = 0.05) -> tuple[float | None, dict]:
    """PRISM-inspired two-component GMM separation on pool novelty scores.

    Novelty is oriented so that higher scores are unknown-like. Component means
    are ordered, and the threshold is the point where the posterior of the
    lower-mean (known-like) component crosses 0.5.
    """
    values = np.asarray(scores, dtype=float).ravel()
    values = values[np.isfinite(values)]
    info = {"method": "prism_gmm", "n_pool": int(len(values))}
    if len(values) < max(4, int(min_pool)) or float(np.std(values)) < 1e-6:
        info["fallback_reason"] = "too few or constant pool scores"
        return None, info
    try:
        model = GaussianMixture(n_components=2, covariance_type="full", n_init=5,
                                random_state=seed, reg_covar=1e-4).fit(values[:, None])
        means = model.means_.ravel()
        weights = model.weights_.ravel()
        order = np.argsort(means)
        known, unknown = int(order[0]), int(order[1])
        gap = float(means[unknown] - means[known])
        info.update({"means": [float(x) for x in means], "weights": [float(x) for x in weights],
                     "known_component": known, "unknown_component": unknown, "gap": gap})
        if min(weights) < min_component_weight or gap < min_gap:
            info["fallback_reason"] = "components too unbalanced or not separated"
            return None, info
        grid = np.linspace(means[known], means[unknown], 1024)
        posterior_known = model.predict_proba(grid[:, None])[:, known]
        below = np.flatnonzero(posterior_known < 0.5)
        if len(below):
            threshold = float(grid[below[0]])
        else:
            threshold = float(0.5 * (means[known] + means[unknown]))
        threshold = float(np.clip(threshold, 0.0, 1.0))
        info["threshold"] = threshold
        return threshold, info
    except Exception as error:  # pragma: no cover - numerical fallback
        LOGGER.warning("PRISM GMM fit failed (%s)", error)
        info.update({"fallback_reason": str(error)})
        return None, info


def calibrate_threshold(model_config, reconstruction, known_features, known_labels,
                        pool_novelty, seed: int = 42):
    """Return (threshold, info) according to ``model_config.unknown_separation``.

    Modes:
    - ``fixed``: use configured ``unknown_threshold``;
    - ``evt``: ViSTA-RS-style Weibull tail on known reconstruction errors;
    - ``prism``: PRISM-style two-component GMM on unlabeled pool novelty;
    - ``auto``: try PRISM GMM, fall back to EVT, then fixed.
    """
    mode = str(getattr(model_config, "unknown_separation", "auto")).lower()
    fixed = float(model_config.unknown_threshold)
    info = {"requested_mode": mode, "fixed_threshold": fixed, "seed": int(seed),
            "applied": False, "threshold": fixed}
    if mode == "fixed":
        info.update({"selected_mode": "fixed"})
        return fixed, info

    def _evt():
        raw_errors = reconstruction.errors(known_features).min(1)
        raw_threshold, detail = evt_threshold(
            raw_errors,
            tail_quantile=getattr(model_config, "evt_tail_quantile", 0.9),
            significance=getattr(model_config, "evt_significance", 0.05),
        )
        scale = float(getattr(reconstruction, "scale", 0.0))
        # Reconstruction.score = error / (error + scale); express the EVT
        # threshold in the same novelty scale used by the environment.
        threshold = raw_threshold / (raw_threshold + scale) if (raw_threshold + scale) > 0 else fixed
        info["evt"] = {**detail, "raw_threshold": raw_threshold, "scale": scale,
                       "novelty_threshold": float(threshold)}
        return float(threshold)

    def _gmm():
        threshold, detail = prism_gmm_threshold(
            pool_novelty, seed=seed,
            min_pool=getattr(model_config, "gmm_min_pool", 20),
            min_component_weight=getattr(model_config, "gmm_min_component_weight", 0.05),
            min_gap=getattr(model_config, "gmm_min_gap", 0.05),
        )
        info["prism"] = detail
        return threshold

    if mode in {"prism", "gmm", "auto"}:
        threshold = _gmm()
        if threshold is not None:
            info.update({"selected_mode": "prism_gmm", "threshold": float(threshold),
                         "applied": True})
            return float(threshold), info
        if mode != "auto":
            info["fallback_reason"] = info.get("prism", {}).get("fallback_reason", "prism failed")

    if mode in {"evt", "auto", "prism", "gmm"}:
        try:
            threshold = _evt()
            info.update({"selected_mode": "evt", "threshold": float(threshold), "applied": True})
            return float(threshold), info
        except Exception as error:
            info["evt_error"] = str(error)

    info.update({"selected_mode": "fixed", "threshold": fixed, "applied": False})
    return fixed, info
