"""The generation interface: generate_edit(image, mask, prompt, refs) -> EditResult.

Backends are swappable (Codex built-in image_gen = GPT Image 2, a deterministic mock for
tests). Every call is cached on disk by a hash of everything that defines it, so re-runs
and report rebuilds cost nothing, and every call is logged with backend, model, timing
and usage.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np
from PIL import Image

from scaletrue.core.io import CACHE_DIR, array_sha256


@dataclass
class Ref:
    image: np.ndarray
    role: str  # e.g. "placement guide", "product reference"


@dataclass
class EditResult:
    image: np.ndarray  # raw backend output, resized to the input size
    backend: str
    model: str
    seconds: float
    cache_hit: bool
    key: str
    usage: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)
    raw_size: tuple[int, int] = (0, 0)


class Backend(Protocol):
    name: str
    model: str

    def run(
        self, image: np.ndarray, mask: np.ndarray | None, prompt: str, refs: list[Ref], workdir: Path
    ) -> tuple[np.ndarray, dict]: ...


def _key(backend: Backend, image, mask, prompt, refs, salt: str) -> str:
    h = hashlib.sha256()
    for part in (
        backend.name,
        backend.model,
        array_sha256(image),
        array_sha256(mask.astype(np.uint8)) if mask is not None else "nomask",
        prompt,
        salt,
    ):
        h.update(str(part).encode())
    for r in refs:
        h.update(array_sha256(r.image).encode())
        h.update(r.role.encode())
    return h.hexdigest()[:24]


def generate_edit(
    image: np.ndarray, mask: np.ndarray | None, prompt: str, refs: list[Ref], backend: Backend, salt: str = ""
) -> EditResult:
    """Run (or load from cache) one edit. `salt` distinguishes intentional re-samples
    (e.g. retry attempts) of an otherwise identical request."""
    key = _key(backend, image, mask, prompt, refs, salt)
    d = CACHE_DIR / "gen" / backend.name / key
    out_png, meta_json = d / "output.png", d / "meta.json"
    if out_png.exists() and meta_json.exists():
        meta = json.loads(meta_json.read_text())
        img = np.asarray(Image.open(out_png).convert("RGB"))
        return EditResult(
            image=_fit(img, image.shape),
            backend=backend.name,
            model=meta["model"],
            seconds=meta["seconds"],
            cache_hit=True,
            key=key,
            usage=meta.get("usage", {}),
            meta=meta.get("meta", {}),
            raw_size=tuple(meta.get("raw_size", img.shape[1::-1])),
        )
    d.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    img, meta = backend.run(image, mask, prompt, refs, d)
    sec = time.time() - t0
    Image.fromarray(img).save(out_png)
    rec = {
        "model": backend.model,
        "seconds": sec,
        "usage": meta.pop("usage", {}),
        "meta": meta,
        "raw_size": [img.shape[1], img.shape[0]],
        "prompt": prompt,
        "backend": backend.name,
    }
    meta_json.write_text(json.dumps(rec, indent=2))
    return EditResult(
        image=_fit(img, image.shape),
        backend=backend.name,
        model=backend.model,
        seconds=sec,
        cache_hit=False,
        key=key,
        usage=rec["usage"],
        meta=meta,
        raw_size=(img.shape[1], img.shape[0]),
    )


def _fit(img: np.ndarray, shape: tuple) -> np.ndarray:
    H, W = shape[:2]
    if img.shape[:2] == (H, W):
        return img
    return np.asarray(Image.fromarray(img).resize((W, H), Image.LANCZOS))
