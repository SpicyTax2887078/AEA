"""Truth-free, block-local grid and SLIC segmentation."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Region:
    id: int
    block: int
    indices: np.ndarray
    bbox: tuple[int, int, int, int]
    centroid: tuple[float, float]
    spectrum: np.ndarray
    std: np.ndarray
    quantiles: np.ndarray

    @property
    def area(self) -> int:
        return len(self.indices)


def segment(cube: np.ndarray, block_size: int, size: int, method: str) -> list[Region]:
    height, width, _ = cube.shape
    regions = []
    block = 0
    for y in range(0, height, block_size):
        for x in range(0, width, block_size):
            patch = cube[y:y+block_size, x:x+block_size]
            h, w = patch.shape[:2]
            yy, xx = np.indices((h, w))
            if method == "slic":
                from skimage.segmentation import slic
                channels = np.linspace(0, cube.shape[2]-1, 3).astype(int)
                labels = slic(patch[..., channels], n_segments=max(1, round(h*w/(size*size))),
                              compactness=8, start_label=0, convert2lab=False, channel_axis=-1)
            else:
                labels = (yy//size) * ((w+size-1)//size) + xx//size
            for label in np.unique(labels):
                mask = labels == label
                ry, rx = yy[mask]+y, xx[mask]+x
                pixels = cube[ry, rx]
                regions.append(Region(len(regions), block, ry*width+rx,
                                      (int(ry.min()), int(rx.min()), int(ry.max()+1), int(rx.max()+1)),
                                      (float(ry.mean()), float(rx.mean())), pixels.mean(0), pixels.std(0),
                                      np.quantile(pixels, [.1, .5, .9], axis=0)))
            block += 1
    return regions
