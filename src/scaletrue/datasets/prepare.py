"""Build data/rooms/<room_id>/ from configs/rooms.yaml (download, render or crop/resize)."""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from scaletrue.core.geometry import camera_rotation, pitch_roll_from_up, up_from_rotation
from scaletrue.core.io import REPO_ROOT, file_sha256, load_yaml
from scaletrue.datasets.equirect import render_perspective

DOWNLOADS = REPO_ROOT / "data" / "_downloads"
ROOMS = REPO_ROOT / "data" / "rooms"


def _download(url: str, dest: Path, md5: str | None = None) -> Path:
    if not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(url, headers={"User-Agent": "scaletrue-dataset-prep"})
        with urllib.request.urlopen(req) as r, open(dest, "wb") as f:
            f.write(r.read())
    if md5:
        got = hashlib.md5(dest.read_bytes()).hexdigest()
        if got != md5:
            raise RuntimeError(f"md5 mismatch for {dest}: {got} != {md5}")
    return dest


def _center_crop_to_aspect(im: Image.Image, aspect: float) -> Image.Image:
    w, h = im.size
    if w / h > aspect:
        nw = round(h * aspect)
        x0 = (w - nw) // 2
        return im.crop((x0, 0, x0 + nw, h))
    nh = round(w / aspect)
    y0 = (h - nh) // 2
    return im.crop((0, y0, w, y0 + nh))


def prepare_room(room_id: str, spec: dict, size: tuple[int, int]) -> Path:
    out_dir = ROOMS / room_id
    out_dir.mkdir(parents=True, exist_ok=True)
    W, H = size
    src = spec["source"]
    meta: dict = {
        "room_id": room_id,
        "source": src,
        "room_type": spec.get("room_type"),
        "region": spec.get("region"),
        "priors": spec.get("priors", {}),
        "image_size": [W, H],
    }
    if spec["kind"] == "equirect_view":
        raw = _download(src["file_url"], DOWNLOADS / room_id / "pano.jpg", src.get("md5"))
        pano = np.asarray(Image.open(raw).convert("RGB"))
        r = spec["render"]
        img, K = render_perspective(
            pano, W, H, r["hfov_deg"], r["yaw_deg"], r["pitch_deg"], r.get("roll_deg", 0.0)
        )
        R = camera_rotation(r["yaw_deg"], r["pitch_deg"], r.get("roll_deg", 0.0))
        pitch, roll = pitch_roll_from_up(up_from_rotation(R))
        meta["render"] = r
        meta["ground_truth"] = {
            "f_px": round(float(K[0, 0]), 4),
            "cx": float(K[0, 2]),
            "cy": float(K[1, 2]),
            "hfov_deg": r["hfov_deg"],
            "pitch_deg": round(pitch, 6),
            "roll_deg": round(roll, 6),
            "note": "exact by construction (pinhole view rendered from a levelled panorama)",
        }
        Image.fromarray(img).save(out_dir / "image.jpg", quality=95)
    elif spec["kind"] == "photo":
        raw = _download(src["file_url"], DOWNLOADS / room_id / "original.jpg", src.get("md5"))
        im = Image.open(raw).convert("RGB")
        meta["original_size"] = list(im.size)
        im = _center_crop_to_aspect(im, W / H).resize((W, H), Image.LANCZOS)
        im.save(out_dir / "image.jpg", quality=95)
        meta["ground_truth"] = None
    else:
        raise ValueError(spec["kind"])
    meta["image_sha256"] = file_sha256(out_dir / "image.jpg")
    (out_dir / "room.yaml").write_text(yaml.safe_dump(meta, sort_keys=False, allow_unicode=True))
    return out_dir


def prepare_all(
    config_path: Path = REPO_ROOT / "configs" / "rooms.yaml", only: list[str] | None = None
) -> list[Path]:
    cfg = load_yaml(config_path)
    size = tuple(cfg["working_size"])
    out = []
    for room_id, spec in cfg["rooms"].items():
        if only and room_id not in only:
            continue
        out.append(prepare_room(room_id, spec, size))
    return out
