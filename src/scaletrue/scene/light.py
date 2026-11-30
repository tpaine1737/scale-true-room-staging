"""Coarse light-direction estimate for prompt conditioning and the shadow check.

Two independent cues, both expressed as an azimuth in the floor plane
(0 deg = straight ahead of the camera, +90 = camera right, +-180 = behind the camera):
  1. Window cue: luminance-weighted centroid of bright window / sheer-curtain pixels.
  2. Floor-shading cue: direction in which the floor gets brighter (robust linear fit of
     log-luminance over floor-plane coordinates). Works when the window is out of frame.
Direct-sun patches (floor much brighter than its median) indicate hard shadows.
The estimate is deliberately coarse and carries a confidence label.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from scaletrue.core.geometry import backproject, ray_floor


@dataclass
class LightEstimate:
    azimuth_deg: float | None
    elevation_deg: float | None
    source: str
    confidence: str
    window_azimuth_deg: float | None
    floor_gradient_azimuth_deg: float | None
    floor_gradient_strength: float
    sun_patch_floor_frac: float
    hard_shadows: bool
    shadow_azimuth_deg: float | None
    description: str
    window_centroid_px: list[float] | None = None


def _linear_luminance(rgb: np.ndarray) -> np.ndarray:
    x = rgb.astype(np.float32) / 255.0
    x = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    return 0.2126 * x[..., 0] + 0.7152 * x[..., 1] + 0.0722 * x[..., 2]


def _floor_frame(up: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    fwd = np.array([0.0, 0.0, 1.0]) - up[2] * up
    fwd /= np.linalg.norm(fwd)
    right = np.array([1.0, 0.0, 0.0]) - up[0] * up
    right -= (right @ fwd) * fwd
    right /= np.linalg.norm(right)
    return right, fwd


def _azimuth(v: np.ndarray, up: np.ndarray) -> float:
    right, fwd = _floor_frame(up)
    return float(np.degrees(np.arctan2(v @ right, v @ fwd)))


def _side_words(az: float) -> str:
    a = (az + 180) % 360 - 180
    lr = "right" if a > 0 else "left"
    if abs(a) < 25:
        return "in front of the camera (scene is back-lit)"
    if abs(a) > 155:
        return "behind the camera (scene is front-lit)"
    fb = "front-" if abs(a) < 70 else ("" if abs(a) < 110 else "rear-")
    return f"the {fb}{lr} of the frame"


def estimate_light(
    rgb: np.ndarray, groups: dict[str, np.ndarray], K: np.ndarray, up: np.ndarray
) -> LightEstimate:
    Y = _linear_luminance(rgb)
    _H, _W = Y.shape
    # 1) window cue
    bright = Y > np.percentile(Y, 90)
    win = groups["window"] | (groups.get("curtain", np.zeros_like(bright)) & bright)
    win_az = win_el = None
    win_c = None
    if win.mean() > 0.005:
        vs, us = np.nonzero(win)
        wts = Y[vs, us]
        c = np.array([np.average(us, weights=wts), np.average(vs, weights=wts)])
        r = backproject(c[None], K)[0]
        r /= np.linalg.norm(r)
        win_az = _azimuth(r, up)
        win_el = float(np.degrees(np.arcsin(r @ up)))
        win_c = c.tolist()
    # 2) floor shading gradient + sun patches
    fm = cv2.erode(groups["floor"].astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    grad_az, strength, sun_frac = None, 0.0, 0.0
    if fm.sum() > 2000:
        vs, us = np.nonzero(fm)
        Xf = ray_floor(backproject(np.c_[us, vs].astype(float), K), up, 1.0)
        ok = np.all(np.isfinite(Xf), axis=1) & (np.linalg.norm(Xf, axis=1) < 15)
        vs, us, Xf = vs[ok], us[ok], Xf[ok]
        yl = Y[vs, us]
        med = np.median(yl)
        sun = yl > 2.5 * med
        sun_frac = float(sun.mean())
        right, fwd = _floor_frame(up)
        A = np.c_[np.ones(len(Xf)), Xf @ right, Xf @ fwd]
        ly = np.log(np.maximum(yl, 1e-4))
        keep = ~sun
        coef = np.zeros(3)
        for _ in range(3):  # iteratively reweighted (Huber-ish) least squares
            coef, *_ = np.linalg.lstsq(A[keep], ly[keep], rcond=None)
            res = ly - A @ coef
            keep = (~sun) & (np.abs(res) < 2.5 * 1.4826 * np.median(np.abs(res[~sun])) + 1e-6)
        g = coef[1:]
        strength = float(np.linalg.norm(g))  # log-luminance change per camera-height unit
        if strength > 0.05:
            grad_az = float(np.degrees(np.arctan2(g[0], g[1])))
    # combine
    if win_az is not None:
        az, el, src = win_az, win_el, "window"
        if grad_az is not None:
            diff = abs((win_az - grad_az + 180) % 360 - 180)
            conf = "high" if diff < 45 else "medium"
        else:
            conf = "medium"
    elif grad_az is not None:
        az, el, src = grad_az, None, "floor_gradient"
        conf = "medium" if strength > 0.2 else "low"
    else:
        az, el, src, conf = None, None, "none", "low"
    hard = sun_frac > 0.01
    shadow_az = None if az is None else float((az + 180 + 180) % 360 - 180)
    if az is None:
        desc = "Soft, diffuse ambient light with no clear dominant direction."
    else:
        kind = "daylight from a window" if src == "window" else "the dominant light"
        desc = f"Main light: {kind} at {_side_words(az)} (azimuth {az:+.0f} deg). "
        desc += "Direct sun patches on the floor: hard-edged cast shadows. " if hard else "Soft shadows. "
        desc += f"Shadows fall toward {_side_words(shadow_az)}."
    return LightEstimate(
        azimuth_deg=az,
        elevation_deg=el,
        source=src,
        confidence=conf,
        window_azimuth_deg=win_az,
        floor_gradient_azimuth_deg=grad_az,
        floor_gradient_strength=strength,
        sun_patch_floor_frac=sun_frac,
        hard_shadows=hard,
        shadow_azimuth_deg=shadow_az,
        description=desc,
        window_centroid_px=win_c,
    )
