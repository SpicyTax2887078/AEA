"""Restricted condition compatibility tests, with explicit factor provenance."""

import numpy as np

RANGES = {"illumination": (-.28, .28), "baseline": (-.06, .06),
          "red_edge": (-8., 8.), "water": (-.14, .14), "sensor": (-5., 5.)}


def apply_factor(spectrum: np.ndarray, wavelengths, factor: str, amount: float) -> np.ndarray:
    if factor == "illumination":
        return spectrum*(1+amount)
    if factor == "baseline":
        return spectrum + amount*np.maximum(np.max(np.abs(spectrum), axis=-1, keepdims=True), 1e-8)
    if wavelengths is None:
        raise ValueError(f"{factor} requires measured wavelengths")
    wave = np.asarray(wavelengths)
    if factor == "water":
        return spectrum*(1+amount*np.exp(-.5*((wave-970)/18)**2))
    width = np.exp(-.5*((wave-720)/45)**2) if factor == "red_edge" else 1.
    return np.interp(wave-amount*width, wave, spectrum)


class ConditionModel:
    def __init__(self, references: dict[int, np.ndarray], wavelengths, training: dict[int, list[np.ndarray]]):
        self.references, self.wavelengths = references, wavelengths
        errors = [np.linalg.norm(spectrum-references[label])/max(np.linalg.norm(spectrum), 1e-8)
                  for label, values in training.items() for spectrum in values]
        self.threshold = float(np.clip(np.quantile(errors, .8), .04, .12)) if errors else .08

    def supported_factors(self) -> tuple[str, ...]:
        supported = ["illumination", "baseline"]
        if self.wavelengths is not None:
            supported.append("sensor")
            if self.wavelengths[0] <= 690 and self.wavelengths[-1] >= 760:
                supported.append("red_edge")
            if self.wavelengths[0] <= 950 and self.wavelengths[-1] >= 975:
                supported.append("water")
        return tuple(supported)

    def test(self, spectrum: np.ndarray, label: int, factor: str) -> dict:
        if label not in self.references or factor not in self.supported_factors():
            return {"available": False, "reason": "Factor or known reference unsupported by current evidence"}
        reference = self.references[label]
        scale = max(np.linalg.norm(spectrum), 1e-8)
        original = float(np.linalg.norm(spectrum-reference)/scale)
        candidates = [(float(value), apply_factor(reference, self.wavelengths, factor, value))
                      for value in np.linspace(*RANGES[factor], 25)]
        value, estimate = min(candidates, key=lambda pair: np.linalg.norm(spectrum-pair[1]))
        residual = float(np.linalg.norm(spectrum-estimate)/scale)
        return {"available": True, "factor": factor, "amount": value, "class_id": int(label),
                "transformed": estimate.tolist(), "residual": residual, "baseline_residual": original,
                "threshold": self.threshold, "provenance": "bounded analytic transform; calibrated on known anchors",
                "explained": residual <= self.threshold and original-residual >= .025}
