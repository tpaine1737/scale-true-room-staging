"""Small I/O helpers: images, JSON with numpy, YAML, hashing, disk cache."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[3]
CACHE_DIR = REPO_ROOT / ".cache"


def load_rgb(path: str | Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"))


def save_rgb(arr: np.ndarray, path: str | Path, quality: int = 95) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.fromarray(np.asarray(arr, dtype=np.uint8))
    if path.suffix.lower() in {".jpg", ".jpeg"}:
        im.save(path, quality=quality)
    else:
        im.save(path)


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def array_sha256(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes() + str(arr.shape).encode()).hexdigest()


def _to_jsonable(o: Any) -> Any:
    if dataclasses.is_dataclass(o) and not isinstance(o, type):
        return {k: _to_jsonable(v) for k, v in dataclasses.asdict(o).items()}
    if isinstance(o, dict):
        return {str(k): _to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_to_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return _to_jsonable(o.tolist())
    if isinstance(o, (np.floating,)):
        o = float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, float):
        if not np.isfinite(o):
            return None
        return round(o, 6)
    if isinstance(o, Path):
        return str(o)
    return o


def dump_json(obj: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_to_jsonable(obj), indent=2) + "\n")


def load_yaml(path: str | Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f) or {}


def cached_array(key: str, compute: Callable[[], np.ndarray], namespace: str) -> np.ndarray:
    """Cache a numpy array on disk under .cache/<namespace>/<key>.npy."""
    p = CACHE_DIR / namespace / f"{key}.npy"
    if p.exists():
        return np.load(p)
    arr = compute()
    p.parent.mkdir(parents=True, exist_ok=True)
    np.save(p, arr)
    return arr


def cached_npz(key: str, compute: Callable[[], dict[str, np.ndarray]], namespace: str) -> dict:
    """Cache a dict of arrays on disk under .cache/<namespace>/<key>.npz."""
    p = CACHE_DIR / namespace / f"{key}.npz"
    if p.exists():
        with np.load(p) as z:
            return {k: z[k] for k in z.files}
    out = compute()
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, **out)
    return out
