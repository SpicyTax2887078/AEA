"""Uniform tool results; no evaluation labels enter this module."""

from dataclasses import dataclass, field

import numpy as np
from PIL import Image

from aea.data.dataset import Scene
from aea.data.spectral_library import SpectralLibrary, compare
from .counterfactual import ConditionModel
from .knowledge import KnowledgeBase
from .mixture import test_mixture


@dataclass
class ToolResult:
    tool: str
    region_id: int | None
    text: str = ""
    structured: dict = field(default_factory=dict)
    images: list = field(default_factory=list)
    cost: float = 0.
    available: bool = True
    error: str | None = None

    def serializable(self) -> dict:
        return {"tool": self.tool, "region_id": self.region_id, "text": self.text,
                "structured": self.structured, "images": [image.size for image in self.images],
                "cost": self.cost, "available": self.available, "error": self.error}


def _index(x, y):
    return float((x-y)/(abs(x)+abs(y)+1e-10))


def analyze_bands(spectrum, wave):
    coordinates = wave if wave is not None else np.arange(len(spectrum), dtype=float)
    gradient = np.gradient(spectrum, coordinates) if len(spectrum) > 1 else np.zeros(len(spectrum))
    result = {"derivative": gradient.tolist(), "index_units": "nm" if wave is not None else "band",
              "red_edge_nm": None, "red_edge_slope": None, "ndvi": None, "ndwi": None,
              "ndwi_variant": "green–NIR (McFeeters)"}
    if len(spectrum) >= 2:
        upper = []
        for i in range(len(spectrum)):
            while len(upper) >= 2:
                a,b = upper[-2:]
                slope_ab = (spectrum[b]-spectrum[a])/(coordinates[b]-coordinates[a])
                slope_bi = (spectrum[i]-spectrum[b])/(coordinates[i]-coordinates[b])
                if slope_ab > slope_bi:
                    break
                upper.pop()
            upper.append(i)
        high = np.interp(coordinates,coordinates[upper],spectrum[upper])
        continuum = np.divide(spectrum, high, out=np.zeros_like(spectrum), where=np.abs(high) > 1e-9)
        result["continuum_removed"] = continuum.tolist()
    if wave is None:
        return result
    red = np.flatnonzero((wave >= 680) & (wave <= 750))
    if len(red) >= 3:
        i = red[gradient[red].argmax()]
        result.update(red_edge_nm=float(wave[i]), red_edge_slope=float(gradient[i]))
    centers = [int(np.argmin(abs(wave-nm))) for nm in (560, 670, 800)]
    if all(abs(wave[i]-nm) <= 20 for i, nm in zip(centers, (560, 670, 800))):
        green, red, near = (spectrum[i] for i in centers)
        result.update(ndvi=_index(near, red), ndwi=_index(green, near))
    return result


class EvidenceTools:
    def __init__(self, scene: Scene, ids: list[int], features: dict, references: dict, samples: dict,
                 library: SpectralLibrary, knowledge: KnowledgeBase, cost: float):
        self.scene, self.regions = scene, {i: scene.regions[i] for i in ids}
        self.features, self.references = features, references
        self.library, self.knowledge, self.cost = library, knowledge, cost
        self.conditions = ConditionModel(references, scene.wavelengths, samples)
        self.centroids = np.array([r.centroid for r in self.regions.values()])
        self.embed = np.stack([features[i] for i in self.regions])
        self.ids = np.asarray(list(self.regions))
        self.positions = {i: pos for pos, i in enumerate(self.ids)}
        self.endmembers = {f"known:{int(k)}": spec for k, spec in references.items()}
        # Candidate background from low-NDVI pool spectra. These have no semantic labels.
        if scene.wavelengths is not None and len(ids) > 5:
            wave = scene.wavelengths
            red, nir = (int(np.argmin(abs(wave-nm))) for nm in (670, 800))
            if abs(wave[red]-670) <= 20 and abs(wave[nir]-800) <= 20:
                candidates = sorted(self.regions.values(), key=lambda r: _index(r.spectrum[nir], r.spectrum[red]))
                self.endmembers["background:low_ndvi_proxy"] = np.median(
                    [r.spectrum for r in candidates[:max(3, len(candidates)//12)]], axis=0)
        self.registry = {name: getattr(self, name) for name in (
            "inspect_region", "extract_spectrum", "analyze_bands", "search_spectral_library",
            "compare_spectra", "test_mixture", "test_counterfactual", "retrieve_knowledge", "inspect_neighbors")}

    def execute(self, name, region_id, **params):
        if region_id not in self.regions or name not in self.registry:
            return ToolResult(name, region_id, available=False, error="Action outside the evidence registry")
        try:
            result = self.registry[name](region_id, **params)
        except (KeyError, ValueError, TypeError) as error:
            return ToolResult(name, region_id, cost=self.cost, available=False, error=str(error))
        result.cost = self.cost
        return result

    def _images(self, region_id):
        region = self.regions[region_id]
        y0, x0, y1, x1 = region.bbox
        patch = self.scene.cube[y0:y1, x0:x1]
        mask = np.zeros(patch.shape[:2], dtype=bool)
        yy, xx = np.unravel_index(region.indices, self.scene.cube.shape[:2])
        mask[yy-y0, xx-x0] = True
        wave = self.scene.wavelengths
        images, descriptions = [], []
        for label, centers, fractions in [("visible", (650, 550, 470), (.3,.2,.1)),
                                          ("false_color", (830, 670, 550), (.85,.33,.22))]:
            bands = [int(np.argmin(abs(wave-nm))) for nm in centers] if wave is not None else [round(f*(patch.shape[2]-1)) for f in fractions]
            pixels = patch[..., bands]
            low, high = np.quantile(pixels[mask], [.02, .98], axis=0)
            image = ((np.clip((pixels-low)/np.maximum(high-low, 1e-8), 0, 1))*255).astype(np.uint8)
            image[~mask] = 0
            images.append(Image.fromarray(image).resize((84, 84), Image.Resampling.NEAREST))
            descriptions.append({"kind": label if wave is not None else f"{label}_band_index_proxy",
                                 "bands": bands, "wavelength_nm": wave[bands].tolist() if wave is not None else None,
                                 "stretch": "per-region 2nd–98th percentiles"})
        return images, descriptions

    def inspect_region(self, i):
        region = self.regions[i]
        images, descriptions = self._images(i)
        return ToolResult("inspect_region", i, structured={"area": region.area, "centroid": region.centroid,
                          "bbox": region.bbox, "composites": descriptions,
                          "neighbors": self.inspect_neighbors(i).structured}, images=images)

    def extract_spectrum(self, i):
        region = self.regions[i]
        wave = self.scene.wavelengths
        return ToolResult("extract_spectrum", i, structured={"mean": region.spectrum.tolist(),
                          "std": region.std.tolist(), "quantiles_10_50_90": region.quantiles.tolist(),
                          "wavelength_nm": wave.tolist() if wave is not None else None})

    def analyze_bands(self, i):
        return ToolResult("analyze_bands", i, structured=analyze_bands(self.regions[i].spectrum, self.scene.wavelengths))

    def search_spectral_library(self, i):
        result = self.library.search(self.regions[i].spectrum)
        return ToolResult("search_spectral_library", i, structured=result,
                          available=result["available"], error=result.get("reason"))

    def compare_spectra(self, i, other):
        a, b = self.regions[i].spectrum, self.regions[other].spectrum
        peak = int(np.argmax(abs(a-b)))
        wave = self.scene.wavelengths
        return ToolResult("compare_spectra", i, structured={**compare(a,b), "other": other, "peak_band": peak,
                          "peak_nm": float(wave[peak]) if wave is not None else None})

    def test_mixture(self, i, class_ids=()):
        if class_ids:
            keys = [f"known:{label}" for label in class_ids]
            if len(set(keys)) < 2 or any(key not in self.endmembers for key in keys):
                return ToolResult("test_mixture", i, available=False, error="Invalid mixture endmembers")
            endmembers = {key: self.endmembers[key] for key in keys}
        else:
            endmembers = self.endmembers
        obs = test_mixture(self.regions[i].spectrum, endmembers)
        return ToolResult("test_mixture", i, structured=obs, available=obs["available"], error=obs.get("reason"))

    def test_counterfactual(self, i, class_id, factor="illumination"):
        obs = self.conditions.test(self.regions[i].spectrum, class_id, factor)
        return ToolResult("test_counterfactual", i, structured=obs, available=obs["available"], error=obs.get("reason"))

    def retrieve_knowledge(self, i, query="illumination mixing"):
        results = self.knowledge.search(query)
        return ToolResult("retrieve_knowledge", i, structured={"matches": results}, available=bool(results),
                          error=None if results else "No matching local knowledge entries")

    def inspect_neighbors(self, i):
        loc = self.positions[i]
        spatial = np.linalg.norm(self.centroids-self.centroids[loc], axis=1)
        embedding = np.linalg.norm(self.embed-self.embed[loc], axis=1)
        spatial[loc] = embedding[loc] = np.inf
        k = min(4,len(self.ids)-1)
        return ToolResult("inspect_neighbors", i, structured={"spatial": self.ids[np.argsort(spatial)[:k]].tolist(),
                          "embedding": self.ids[np.argsort(embedding)[:k]].tolist()})
