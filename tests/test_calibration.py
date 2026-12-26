import numpy as np

from aea.config import ModelConfig
from aea.perception.calibration import calibrate_threshold, evt_threshold, prism_gmm_threshold


class _DummyReconstruction:
    scale = 0.25

    def errors(self, features):
        # Known-class errors grow with the feature value.
        return np.mean(np.asarray(features, dtype=float), axis=1, keepdims=True) * 0.5


def test_evt_threshold_separates_known_tail():
    rng = np.random.default_rng(0)
    known_errors = np.abs(rng.normal(0.2, 0.03, 500))
    threshold, info = evt_threshold(known_errors, tail_quantile=0.9, significance=0.05)
    assert np.isfinite(threshold)
    assert threshold > np.median(known_errors)
    assert info["method"] == "evt"
    # An unknown error clearly outside the known tail should be rejected.
    assert 1.0 > threshold


def test_prism_gmm_separates_bimodal_pool():
    rng = np.random.default_rng(1)
    pool = np.concatenate([rng.normal(0.25, 0.025, 200), rng.normal(0.72, 0.035, 180)])
    threshold, info = prism_gmm_threshold(pool, seed=42, min_pool=20)
    assert threshold is not None
    assert 0.3 < threshold < 0.7
    assert info["method"] == "prism_gmm"


def test_calibrate_threshold_modes():
    rng = np.random.default_rng(2)
    features = rng.normal(0.2, 0.03, (120, 4))
    labels = np.repeat([0, 1, 2], 40)
    rec = _DummyReconstruction()
    pool = np.concatenate([rng.normal(0.25, 0.02, 80), rng.normal(0.75, 0.03, 80)])

    evt_model = ModelConfig(unknown_separation="evt", unknown_threshold=0.53)
    threshold, info = calibrate_threshold(evt_model, rec, features, labels, pool, seed=42)
    assert info["selected_mode"] == "evt" and info["applied"]
    assert 0 < threshold < 1

    gmm_model = ModelConfig(unknown_separation="prism", unknown_threshold=0.53)
    threshold, info = calibrate_threshold(gmm_model, rec, features, labels, pool, seed=42)
    assert info["selected_mode"] == "prism_gmm" and info["applied"]

    fixed_model = ModelConfig(unknown_separation="fixed", unknown_threshold=0.53)
    threshold, info = calibrate_threshold(fixed_model, rec, features, labels, pool, seed=42)
    assert info["selected_mode"] == "fixed" and threshold == 0.53

    # Too few pool samples should fall back safely.
    auto_model = ModelConfig(unknown_separation="auto", unknown_threshold=0.53)
    threshold, info = calibrate_threshold(auto_model, rec, features, labels, np.array([0.2]), seed=42)
    assert info["selected_mode"] == "evt"
