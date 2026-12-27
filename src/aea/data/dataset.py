"""Dataset assembly and explicit separation of query, training and evaluation labels."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from aea.config import SplitConfig
from .envi import read_envi
from .mat import read_mat
from .regions import Region, segment


@dataclass
class Scene:
    cube: np.ndarray
    wavelengths: np.ndarray | None
    regions: list[Region]


@dataclass
class Dataset:
    scene: Scene
    known_labeled: dict[int, int]
    unlabeled_pool: list[int]
    test: list[int]
    oracle_truth: dict[int, int]
    test_truth: dict[int, int]
    diagnostic_tags: dict[int, str]
    known_classes: frozenset[int]

    @property
    def training_ids(self) -> list[int]:
        return sorted([*self.known_labeled, *self.unlabeled_pool])


def synthetic(seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Create a spatially stratified engineering fixture with explicit nuisance truth."""
    rng = np.random.default_rng(seed)
    wave = np.linspace(402, 996, 32)
    t = (wave-wave[0])/(wave[-1]-wave[0])
    refs = np.array([.16 + .09*np.sin((i+1)*np.pi*t+.3*i) + .2*t
                     + .10*np.exp(-((t-.16-.11*i)/.14)**2) for i in range(5)])
    cube = np.zeros((48, 60, len(wave)), np.float32)
    labels = np.zeros(cube.shape[:2], int)
    tags = np.full(labels.shape, "natural", dtype="<U12")
    soil = .10 + .22*t
    for iy in range(8):
        for ix in range(10):
            k = (ix + 2*iy) % 5
            patch = refs[k].copy()
            tag = "natural"
            if k < 3 and (ix + iy) % 4 == 0:
                patch = patch*.73
                tag = "shift"
            elif k < 3 and (ix+2*iy) % 4 == 1:
                patch = patch*.68 + soil*.32
                tag = "mixture"
            ys, xs = slice(iy*6, iy*6+6), slice(ix*6, ix*6+6)
            cube[ys, xs] = patch + rng.normal(0, .009, (6, 6, len(wave)))
            labels[ys, xs], tags[ys, xs] = k+1, tag
    return cube, labels, wave, tags


def load_dataset(config: SplitConfig, seed: int) -> Dataset:
    effective_seed = seed if config.seed is None else config.seed
    root = Path(config.root).expanduser()
    if config.name == "synthetic":
        cube, truth, wavelengths, tags = synthetic(seed)
    elif config.name == "honghu":
        cube, wavelengths = read_envi(root/config.cube)
        truth, _ = read_envi(root/config.gt, labels=True)
        tags = None
    else:
        cube, truth = read_mat(root/config.cube, root/config.gt)
        wavelengths = None
        tags = None
    if config.wavelengths_nm is not None:
        wavelengths = np.array(config.wavelengths_nm)
    if wavelengths is not None and (len(wavelengths) != cube.shape[-1] or not np.all(np.diff(wavelengths) > 0)):
        raise ValueError("Wavelength metadata must match bands and be strictly increasing")
    if cube.shape[:2] != truth.shape or not np.isfinite(cube).all():
        raise ValueError("Invalid cube, mismatched ground truth, or nonfinite pixels")
    rng = np.random.default_rng(effective_seed)
    scene = Scene(cube, wavelengths, segment(cube, config.block_size, config.region_size, config.region_method))
    blocks = rng.permutation(sorted({region.block for region in scene.regions}))
    if len(blocks) < 2:
        raise ValueError("At least two spatial blocks are required")
    cut = min(len(blocks)-1, max(1, round(len(blocks)*config.unlabeled_ratio)))
    train_blocks = set(blocks[:cut])
    allowed = set(config.known_classes + config.unknown_classes)
    flat = truth.ravel()
    mode = {}
    for region in scene.regions:
        pixels = flat[region.indices]
        positive = pixels[pixels > 0]
        if len(positive):
            ids, counts = np.unique(positive, return_counts=True)
            if int(ids[counts.argmax()]) in allowed:
                mode[region.id] = int(ids[counts.argmax()])
    known_labeled = {}
    train_regions = [region for region in scene.regions if region.block in train_blocks]
    for label in config.known_classes:
        candidates = [region.id for region in train_regions if mode.get(region.id) == label]
        if not candidates:
            raise ValueError(f"No training region for known class {label}; choose a different spatial seed/grid")
        if tags is not None:
            pristine = [i for i in candidates if tags.ravel()[scene.regions[i].indices[0]] == "natural"]
            candidates = pristine or candidates
        for region_id in rng.permutation(candidates)[:config.labeled_per_class]:
            known_labeled[int(region_id)] = label
    pool = [region.id for region in train_regions if region.id not in known_labeled]
    if config.max_pool is not None and len(pool) > config.max_pool:
        pool = sorted(map(int, rng.choice(pool, config.max_pool, replace=False)))
    test = [region.id for region in scene.regions if region.block not in train_blocks and region.id in mode]
    if not test or not pool:
        raise ValueError("Empty holdout or unlabeled pool")
    diagnostic = {}
    if tags is not None:
        diagnostic = {i: str(tags.ravel()[scene.regions[i].indices[0]]) for i in test}
    elif config.diagnostic_shift or config.diagnostic_mixture:
        from aea.evidence.counterfactual import apply_factor
        if config.region_method != "grid":
            raise ValueError("Controlled perturbation requires fixed grid segmentation")
        patched = cube.copy()
        references = {}
        if config.diagnostic_mixture:
            for label in config.known_classes:
                spectra = [scene.regions[i].spectrum for i, value in known_labeled.items() if value == label]
                references[label] = np.mean(spectra, axis=0)
            if len(references) < 2:
                raise ValueError("Controlled mixture requires at least two known classes")
        known_test = [i for i in test if mode[i] in config.known_classes]
        for offset, i in enumerate(known_test):
            region = scene.regions[i]
            yy, xx = np.unravel_index(region.indices, truth.shape)
            if config.diagnostic_mixture and (not config.diagnostic_shift or offset % 2 == 1):
                alternatives = sorted(set(references) - {mode[i]})
                other = alternatives[offset % len(alternatives)]
                patched[yy, xx] = .68 * cube[yy, xx] + .32 * references[other]
                diagnostic[i] = "mixture"
            else:
                factor = ("illumination", "baseline")[i % 2]
                patched[yy, xx] = apply_factor(cube[yy, xx], wavelengths, factor, (-.23, -.04)[i % 2])
                diagnostic[i] = "shift"
        scene = Scene(patched, wavelengths, segment(patched, config.block_size, config.region_size, config.region_method))
    return Dataset(scene, known_labeled, pool, test, {i: mode[i] for i in pool if i in mode},
                   {i: mode[i] for i in test}, diagnostic, frozenset(config.known_classes))
