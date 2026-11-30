"""Load a measured scene (scene.json + masks + depth) for the downstream stages."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from scaletrue.core.io import REPO_ROOT, load_rgb


@dataclass
class Scene:
    room_id: str
    rgb: np.ndarray
    K: np.ndarray
    up: np.ndarray
    d1: np.ndarray  # Manhattan horizontal axes (camera frame)
    d2: np.ndarray
    h: float  # camera height (m)
    h_sigma: float
    samples: list[dict]  # Monte-Carlo cameras {f, cx, cy, up}
    groups: dict[str, np.ndarray]
    depth: np.ndarray  # metric depth aligned to the fused scale (m)
    light: dict
    data: dict = field(repr=False, default_factory=dict)

    @property
    def size(self) -> tuple[int, int]:
        return self.rgb.shape[1], self.rgb.shape[0]

    @property
    def floor_origin(self) -> np.ndarray:
        """Point on the floor directly below the camera (camera frame)."""
        return -self.h * self.up

    def to_floor(self, X: np.ndarray) -> np.ndarray:
        """Camera-frame floor points (N,3) -> floor coordinates (N,2) along (d1, d2)."""
        D = np.atleast_2d(X) - self.floor_origin
        return np.stack([D @ self.d1, D @ self.d2], axis=1)

    def from_floor(self, st: np.ndarray) -> np.ndarray:
        st = np.atleast_2d(st)
        return self.floor_origin + st[:, :1] * self.d1 + st[:, 1:2] * self.d2


def load_scene(room_id: str, runs_dir: Path = REPO_ROOT / "runs" / "scene") -> Scene:
    d = runs_dir / room_id
    js = json.loads((d / "scene.json").read_text())
    rgb = load_rgb(REPO_ROOT / js["image"])
    with np.load(d / "masks.npz") as z:
        groups = {k: z[k].astype(bool) for k in z.files if k != "labels"}
    raw = np.load(d / "depth.npy").astype(np.float32)
    dc = js["scale"]["metric_depth_check"]
    h = js["floor_plane"]["camera_height_m"]
    # depth.npy is the raw network output; apply the canonical-focal correction and then
    # align it to the fused camera height so every stage shares one metric scale.
    depth = raw * dc["focal_correction_factor"] * (h / dc["h_along_vp_up_m"])
    cam = js["camera"]
    up = np.array(cam["up"])
    d1 = np.array(cam["manhattan_d1"])
    d1 = d1 - (d1 @ up) * up
    d1 /= np.linalg.norm(d1)
    d2 = np.cross(up, d1)
    return Scene(
        room_id=room_id,
        rgb=rgb,
        K=np.array(cam["K"]),
        up=up,
        d1=d1,
        d2=d2,
        h=h,
        h_sigma=js["floor_plane"]["camera_height_sigma_m"],
        samples=cam.get("samples", []),
        groups=groups,
        depth=depth,
        light=js["light"],
        data=js,
    )
