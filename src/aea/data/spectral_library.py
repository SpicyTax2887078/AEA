"""Local reference matching with wavelength support and provenance."""

import json
import re
from pathlib import Path

import numpy as np


def compare(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    denominator = np.linalg.norm(a)*np.linalg.norm(b)
    centered_a, centered_b = a-a.mean(), b-b.mean()
    denom_corr = np.linalg.norm(centered_a)*np.linalg.norm(centered_b)
    return {"sam": float(np.arccos(np.clip(a@b/denominator, -1, 1))) if denominator else float(np.pi/2),
            "euclidean": float(np.linalg.norm(a-b)),
            "correlation": float(np.clip(centered_a@centered_b/denom_corr, -1, 1)) if denom_corr else 0.}


def _read_ascii(path: Path):
    pairs, single = [], []
    for line in path.read_text(errors="replace").splitlines():
        try:
            columns = [float(x) for x in re.split(r"[,;\s]+", line.strip())]
        except ValueError:
            continue
        if len(columns) >= 2:
            pairs.append(columns[:2])
        elif columns:
            single.append(columns[0])
    return np.asarray(pairs), np.asarray(single)


class SpectralLibrary:
    def __init__(self, root: str, wavelengths: np.ndarray | None):
        self.wavelengths = wavelengths
        self.entries = []
        self.errors = []
        folder = Path(root)
        if not folder.is_dir() or wavelengths is None:
            return
        manifest = folder/"manifest.json"
        if manifest.exists():
            rows = json.loads(manifest.read_text(encoding="utf-8"))
            if not isinstance(rows, list):
                raise ValueError("Spectral library manifest must be a list")
        else:
            rows = [{"path": str(file.relative_to(folder)), "name": file.stem, "source": file.parent.name}
                    for file in sorted(folder.rglob("*")) if file.is_file() and file.suffix.lower() in {".txt", ".csv", ".asc", ".spectrum"}]
        for row in rows:
            path = folder/row["path"]
            try:
                pairs, values = _read_ascii(path)
                if len(pairs):
                    wave, spectrum = pairs.T
                elif row.get("wavelength_file"):
                    _, wave = _read_ascii(folder/row["wavelength_file"])
                    spectrum = values
                else:
                    continue
                if len(wave) != len(spectrum) or not len(wave):
                    raise ValueError("Invalid spectrum/wavelength pair")
                if np.median(wave) < 25:
                    wave = wave*1000
                if row.get("reflectance_unit") == "percent":
                    spectrum = spectrum/100
                valid = np.isfinite(wave) & np.isfinite(spectrum) & (wave > 0) & (spectrum >= 0)
                wave, index = np.unique(wave[valid], return_index=True)
                spectrum = spectrum[valid][index]
                if len(wave) < 3:
                    continue
                target = (wavelengths >= wave[0]) & (wavelengths <= wave[-1])
                if target.sum() >= 3 and target.mean() >= .7:
                    self.entries.append((row.get("name", path.stem), row.get("source", str(path.parent)),
                                         target, np.interp(wavelengths[target], wave, spectrum)))
            except (OSError, ValueError) as error:
                self.errors.append(f"{path}: {error}")
        self.available = bool(self.entries)

    def search(self, spectrum: np.ndarray, top_k=3) -> dict:
        if not self.entries:
            return {"available": False, "reason": "No compatible local reference spectra or sensor wavelengths",
                    "read_errors": self.errors[:3]}
        matches = [{"name": str(name), "source": str(source), "coverage": float(target.mean()),
                    **compare(spectrum[target], ref)} for name, source, target, ref in self.entries]
        matches.sort(key=lambda match: (match["sam"], -match["coverage"], match["euclidean"]))
        return {"available": True, "matches": matches[:top_k]}
