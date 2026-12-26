"""Read MATLAB v5 and optional HDF5 v7.3 hyperspectral arrays."""

from pathlib import Path

import numpy as np
from scipy.io import loadmat


def read_array(path: str | Path, dimensions: int) -> np.ndarray:
    path = Path(path)
    try:
        values = loadmat(path)
    except NotImplementedError:
        import h5py
        with h5py.File(path) as handle:
            values = {key: node[...].T for key, node in handle.items() if isinstance(node, h5py.Dataset)}
    matches = [(key, value) for key, value in values.items()
               if not key.startswith(("_", "#")) and isinstance(value, np.ndarray)
               and value.ndim == dimensions and np.issubdtype(value.dtype, np.number)]
    if not matches:
        raise ValueError(f"No {dimensions}D numeric array found in {path}")
    matches.sort(key=lambda entry: (entry[0].casefold() == path.stem.casefold(), entry[1].size), reverse=True)
    if len(matches) > 1 and matches[0][0].casefold() != path.stem.casefold() and matches[0][1].size == matches[1][1].size:
        raise ValueError(f"Ambiguous MATLAB array in {path}")
    return matches[0][1]


def read_mat(cube: str | Path, gt: str | Path) -> tuple[np.ndarray, np.ndarray]:
    image, labels = read_array(cube, 3), read_array(gt, 2)
    if image.shape[:2] != labels.shape or not np.isfinite(labels).all() or np.any(labels != np.floor(labels)):
        raise ValueError("Invalid or mismatched MATLAB ground truth")
    return image.astype(np.float32), labels.astype(np.int64)
