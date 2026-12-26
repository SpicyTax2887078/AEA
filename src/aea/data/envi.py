"""Read ENVI headers and BSQ, BIL or BIP rasters."""

import re
from pathlib import Path

import numpy as np

DTYPES = {1: "u1", 2: "i2", 3: "i4", 4: "f4", 5: "f8", 12: "u2", 13: "u4", 14: "i8", 15: "u8"}


def parse_header(path: str | Path) -> dict[str, str]:
    text = Path(path).read_text(encoding="utf-8-sig")
    pattern = r"^\s*([^=;\r\n]+?)\s*=\s*(\{[^}]*\}|[^\r\n]*)"
    return {key.strip().lower(): value.strip() for key, value in re.findall(pattern, text, re.M)}


def read_envi(path: str | Path, header: str | Path | None = None,
              *, labels: bool = False) -> tuple[np.ndarray, np.ndarray | None]:
    path = Path(path)
    meta = parse_header(header or path.with_suffix(".hdr"))
    h, w, b = (int(meta[key]) for key in ("lines", "samples", "bands"))
    byte_order = int(meta.get("byte order", 0))
    if byte_order not in (0, 1) or min(h, w, b) < 1:
        raise ValueError(f"Invalid raster metadata: {path}")
    dtype = np.dtype(DTYPES[int(meta["data type"])]).newbyteorder(">" if byte_order else "<")
    raw = np.memmap(path, dtype=dtype, mode="r", offset=int(meta.get("header offset", 0)), shape=(h*w*b,))
    layout = meta.get("interleave", "bsq").lower()
    if layout == "bsq":
        cube = raw.reshape(b, h, w).transpose(1, 2, 0)
    elif layout == "bil":
        cube = raw.reshape(h, b, w).transpose(0, 2, 1)
    elif layout == "bip":
        cube = raw.reshape(h, w, b)
    else:
        raise ValueError(f"Unsupported ENVI interleave: {layout}")
    if labels:
        if b != 1 or not np.isfinite(cube).all() or np.any(cube != np.floor(cube)):
            raise ValueError(f"Expected a single integer-valued label band: {path}")
        return cube[..., 0].astype(np.int64), None
    wave = None
    if "wavelength" in meta:
        tokens = re.split(r"[,\s]+", meta["wavelength"].strip("{} \n\r\t"))
        wave = np.array([float(token) for token in tokens if token])
        if len(wave) != b or not np.all(np.diff(wave) > 0):
            raise ValueError("Wavelength metadata must match bands and be strictly increasing")
        units = meta.get("wavelength units", "").lower().strip("{}")
        if units in {"micrometers", "microns", "um", "µm", "μm"} or (not units and wave[-1] < 10):
            wave *= 1000
    return cube.astype(np.float32, copy=False), wave
