"""Render perspective views from equirectangular panoramas with exactly known intrinsics.

Poly Haven indoor HDRIs (CC0) are levelled 360-degree captures. Rendering a pinhole view
from them gives a real photograph of a real room whose focal length, pitch and roll are
known by construction, which is ground truth for the camera-estimation code.
"""

from __future__ import annotations

import cv2
import numpy as np

from scaletrue.core.geometry import K_matrix, camera_rotation


def render_perspective(
    pano: np.ndarray,
    width: int,
    height: int,
    hfov_deg: float,
    yaw_deg: float,
    pitch_deg: float,
    roll_deg: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Returns (image, K). Equirect convention: u grows with longitude (turning right),
    v = 0 is straight up; image centre column is yaw 0."""
    f = (width / 2) / np.tan(np.radians(hfov_deg) / 2)
    K = K_matrix(f, width / 2, height / 2)
    uu, vv = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
    rays = np.stack([(uu - K[0, 2]) / f, (vv - K[1, 2]) / f, np.ones_like(uu)], axis=-1)
    R = camera_rotation(yaw_deg, pitch_deg, roll_deg)
    d = rays @ R.T
    d /= np.linalg.norm(d, axis=-1, keepdims=True)
    lon = np.arctan2(d[..., 0], d[..., 2])
    lat = np.arcsin(np.clip(-d[..., 1], -1, 1))
    H, W = pano.shape[:2]
    map_x = ((lon / (2 * np.pi) + 0.5) * W - 0.5).astype(np.float32)
    map_y = ((0.5 - lat / np.pi) * H - 0.5).astype(np.float32)
    # Supersample-free but anti-aliased enough at 8k -> 1.5k: pre-blur the panorama slightly.
    scale = (W / (2 * np.pi)) / f  # pano pixels per output pixel at the centre
    src = pano
    if scale > 1.5:
        k = int(round(scale)) | 1
        src = cv2.GaussianBlur(pano, (k, k), scale / 3)
    out = cv2.remap(src, map_x, map_y, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_WRAP)
    # Note: cv2.remap uses pixel-centre coordinates, the -0.5 above converts from corner origin.
    return out, K
