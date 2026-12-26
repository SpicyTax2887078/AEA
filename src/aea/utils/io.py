"""JSON serialization for runs and artifacts."""

import json
from dataclasses import asdict, is_dataclass
from pathlib import Path

import numpy as np


def convert(value):
    if isinstance(value,np.ndarray):
        return value.tolist()
    if isinstance(value,np.generic):
        return value.item()
    if isinstance(value,Path):
        return str(value)
    if isinstance(value,(set,frozenset)):
        return sorted(value)
    if is_dataclass(value):
        return asdict(value)
    raise TypeError(f"Unsupported artifact value {type(value)}")


def json_text(obj, **options):
    return json.dumps(obj, default=convert, ensure_ascii=False, allow_nan=False, **options)


def write_json(path, obj):
    Path(path).write_text(json_text(obj,indent=2)+"\n",encoding="utf-8")
