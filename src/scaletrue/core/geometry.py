"""Pinhole-camera geometry primitives.

Conventions (used everywhere in the repo):
  * Camera frame: x right, y down, z forward (OpenCV).
  * Pixel coordinates: (u, v) with origin at the top-left pixel corner.
  * `up` is the world up direction expressed in the camera frame (unit vector).
  * The floor is the plane {X : up . X = -h}, where h > 0 is the camera height above
    the floor. Every metric quantity in a scene reduces to h once the plane orientation
    is known, which is why scale estimation in this repo is "estimate h".
"""

from __future__ import annotations

import numpy as np


def K_matrix(f: float, cx: float, cy: float) -> np.ndarray:
    return np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]])


def backproject(pix: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Pixels (N,2) -> rays (N,3) with z = 1 (not normalised)."""
    pix = np.atleast_2d(np.asarray(pix, dtype=float))
    f, cx, cy = K[0, 0], K[0, 2], K[1, 2]
    return np.stack([(pix[:, 0] - cx) / f, (pix[:, 1] - cy) / f, np.ones(len(pix))], axis=1)


def project(X: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Camera-frame points (N,3) -> pixels (N,2). Points behind the camera give NaN."""
    X = np.atleast_2d(np.asarray(X, dtype=float))
    z = X[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = K[0, 0] * X[:, 0] / z + K[0, 2]
        v = K[1, 1] * X[:, 1] / z + K[1, 2]
    out = np.stack([u, v], axis=1)
    out[z <= 1e-9] = np.nan
    return out


def ray_floor(rays: np.ndarray, up: np.ndarray, h: float) -> np.ndarray:
    """Intersect rays (N,3) from the camera centre with the floor {up.X = -h}.

    Rays that do not hit the floor in front of the camera return NaN.
    """
    rays = np.atleast_2d(rays)
    denom = rays @ up
    with np.errstate(divide="ignore", invalid="ignore"):
        t = -h / denom
    X = rays * t[:, None]
    bad = (denom >= -1e-9) | (t <= 0)
    X[bad] = np.nan
    return X


def pixel_to_floor(pix: np.ndarray, K: np.ndarray, up: np.ndarray, h: float) -> np.ndarray:
    return ray_floor(backproject(pix, K), up, h)


def vertical_height(
    p_bottom: np.ndarray, p_top: np.ndarray, K: np.ndarray, up: np.ndarray, h: float = 1.0
) -> float:
    """Height of a vertical segment standing on the floor (single-view metrology).

    p_bottom is the image of the floor contact point, p_top the image of a point
    vertically above it. Returns the height in the same unit as h (with h = 1 it is the
    ratio height / camera_height). Solved as the closest approach between the 3D
    vertical line through the floor point and the ray through p_top.
    """
    Xb = pixel_to_floor(np.asarray(p_bottom, float)[None], K, up, h)[0]
    if not np.all(np.isfinite(Xb)):
        return float("nan")
    rt = backproject(np.asarray(p_top, float)[None], K)[0]
    A = np.stack([up, -rt], axis=1)  # [H, lambda]
    sol, *_ = np.linalg.lstsq(A, -Xb, rcond=None)
    return float(sol[0])


def fit_plane_ransac(
    P: np.ndarray, thresh: float, iters: int = 500, rng: np.random.Generator | None = None
) -> tuple[np.ndarray, float, np.ndarray]:
    """RANSAC plane fit n.X + d = 0 (|n| = 1). Returns (n, d, inlier_mask), refined by SVD."""
    rng = rng or np.random.default_rng(0)
    P = P[np.all(np.isfinite(P), axis=1)]
    best_inl = None
    n_pts = len(P)
    if n_pts < 3:
        raise ValueError("need at least 3 points")
    for _ in range(iters):
        idx = rng.choice(n_pts, 3, replace=False)
        a, b, c = P[idx]
        n = np.cross(b - a, c - a)
        nn = np.linalg.norm(n)
        if nn < 1e-12:
            continue
        n = n / nn
        d = -n @ a
        inl = np.abs(P @ n + d) < thresh
        if best_inl is None or inl.sum() > best_inl.sum():
            best_inl = inl
    Q = P[best_inl]
    c = Q.mean(axis=0)
    _, _, vt = np.linalg.svd(Q - c, full_matrices=False)
    n = vt[-1]
    d = -n @ c
    inl = np.abs(P @ n + d) < thresh
    return n, float(d), inl


def pitch_roll_from_up(up: np.ndarray) -> tuple[float, float]:
    """Camera pitch (positive = looking up) and roll in degrees, from `up` in camera frame."""
    up = up / np.linalg.norm(up)
    pitch = np.degrees(np.arcsin(np.clip(up[2], -1, 1)))
    roll = np.degrees(np.arctan2(-up[0], -up[1]))
    return float(pitch), float(roll)


def rot_x(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_y(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_z(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def camera_rotation(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    """World-from-camera rotation. World frame: x right, y down, z forward at yaw = 0.

    pitch > 0 looks up, yaw > 0 turns right, roll rotates about the optical axis.
    """
    return rot_y(np.radians(yaw_deg)) @ rot_x(np.radians(pitch_deg)) @ rot_z(np.radians(roll_deg))


def up_from_rotation(R_wc: np.ndarray) -> np.ndarray:
    return R_wc.T @ np.array([0.0, -1.0, 0.0])


def floor_basis(up: np.ndarray, forward_hint: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Two orthonormal in-plane axes (a, b) for the floor; b points away from the camera."""
    fwd = np.array([0.0, 0.0, 1.0]) if forward_hint is None else forward_hint
    b = fwd - (fwd @ up) * up
    b /= np.linalg.norm(b)
    a = np.cross(b, up)  # right-handed: a ~ camera right
    a /= np.linalg.norm(a)
    if a[0] < 0:
        a = -a
    return a, b
