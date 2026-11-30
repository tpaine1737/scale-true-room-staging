"""Guide images and compositing of generated edits back onto the original photo.

GPT Image re-renders the whole frame, so outside the edit the output drifts slightly
(sub-pixel shifts, colour/exposure, texture). We
  1. align the output to the original (ECC affine, estimated outside the edit zone),
  2. match colour (per-channel linear fit outside the edit zone),
  3. composite with a feathered mask = planned edit mask UNION the pixels that actually
     changed inside a generous zone around it.
Step 3 matters for honesty: compositing with the planned mask alone would clip an
oversized object to the planned size and make the scale look right by construction.
Drift before compositing is recorded as a metric ("rest of the room unchanged").
"""

from __future__ import annotations

import cv2
import numpy as np

from scaletrue.planning.project import BOX_EDGES

GUIDE_COLOR = (255, 0, 255)


def guide_image(rgb: np.ndarray, plan: dict) -> np.ndarray:
    """The room photo with the planned box as a magenta wireframe (no text)."""
    out = rgb.copy()
    g = plan["geometry"]
    P = np.array(g["corners_px"])
    flat = plan["product"]["placement"] == "flat"
    if flat:
        layer = out.copy()
        cv2.fillConvexPoly(layer, np.round(P[:4]).astype(np.int32), GUIDE_COLOR)
        out = cv2.addWeighted(layer, 0.25, out, 0.75, 0)
    for (a, b), hid in zip(BOX_EDGES, g["hidden_edges"], strict=True):
        if flat and (a >= 4 or b >= 4):
            continue
        cv2.line(
            out,
            tuple(np.round(P[a]).astype(int)),
            tuple(np.round(P[b]).astype(int)),
            GUIDE_COLOR,
            2 if hid else 4,
            cv2.LINE_AA,
        )
    return out


def _align(
    orig: np.ndarray, gen: np.ndarray, outside: np.ndarray, scale: float = 0.25
) -> tuple[np.ndarray, dict]:
    small = lambda x: cv2.resize(x, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)  # noqa: E731
    a = small(cv2.cvtColor(orig, cv2.COLOR_RGB2GRAY)).astype(np.float32) / 255
    b = small(cv2.cvtColor(gen, cv2.COLOR_RGB2GRAY)).astype(np.float32) / 255
    m = small(outside.astype(np.uint8))
    warp = np.eye(2, 3, dtype=np.float32)
    try:
        cc, warp = cv2.findTransformECC(
            a, b, warp, cv2.MOTION_AFFINE, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6), m, 5
        )
    except cv2.error:
        return gen, {"aligned": False, "ecc": None, "shift_px": 0.0}
    warp[:, 2] /= scale
    H, W = orig.shape[:2]
    out = cv2.warpAffine(
        gen, warp, (W, H), flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT
    )
    shift = float(np.hypot(*warp[:, 2]))
    scale_dev = float(np.abs(warp[:, :2] - np.eye(2)).max())
    return out, {
        "aligned": True,
        "ecc": float(cc),
        "shift_px": shift,
        "linear_dev": scale_dev,
        "warp": warp.tolist(),
    }


def _color_match(orig: np.ndarray, gen: np.ndarray, outside: np.ndarray) -> tuple[np.ndarray, list]:
    out = gen.astype(np.float32).copy()
    coefs = []
    for c in range(3):
        x = gen[..., c][outside].astype(np.float32)
        y = orig[..., c][outside].astype(np.float32)
        if len(x) > 1000:
            idx = np.linspace(0, len(x) - 1, 200000).astype(int)
            x, y = x[idx], y[idx]
        A = np.c_[x, np.ones_like(x)]
        (g, o), *_ = np.linalg.lstsq(A, y, rcond=None)
        coefs.append([float(g), float(o)])
        out[..., c] = out[..., c] * g + o
    return np.clip(out, 0, 255).astype(np.uint8), coefs


def composite(
    orig: np.ndarray,
    gen: np.ndarray,
    edit_mask: np.ndarray | None,
    zone_frac: float = 0.12,
    change_thresh: float = 28.0,
    feather_px: int = 4,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Returns (composited image, final alpha mask, info). With edit_mask=None (variant A)
    the whole frame is the zone: nothing is composited back, only drift is measured."""
    H, W = orig.shape[:2]
    diff_raw = np.abs(gen.astype(np.int16) - orig.astype(np.int16)).max(-1)
    if edit_mask is None or not edit_mask.any():
        return gen, np.ones((H, W), bool), {"mode": "none", "mean_abs_diff_raw": float(diff_raw.mean())}
    ys, xs = np.nonzero(edit_mask)
    extent = max(np.ptp(ys), np.ptp(xs), 1)
    r = max(8, int(zone_frac * extent))
    zone = cv2.dilate(
        edit_mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    )
    zone = zone.astype(bool)
    outside = ~zone
    aligned, ainfo = _align(orig, gen, outside)
    matched, coefs = _color_match(orig, aligned, outside)
    diff = np.abs(matched.astype(np.int16) - orig.astype(np.int16)).max(-1).astype(np.float32)
    diff_b = cv2.GaussianBlur(diff, (0, 0), 2.0)
    changed = (diff_b > change_thresh) & zone
    changed = cv2.morphologyEx(changed.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    # keep only changed blobs connected to the planned edit region
    union = (changed > 0) | edit_mask
    _, lab = cv2.connectedComponents(union.astype(np.uint8))
    keep = np.isin(lab, np.unique(lab[edit_mask])) & (lab > 0)
    keep = cv2.morphologyEx(keep.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)).astype(bool)
    alpha = cv2.GaussianBlur(
        cv2.dilate(keep.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32), (0, 0), feather_px
    )[..., None]
    out = (alpha * matched + (1 - alpha) * orig).astype(np.uint8)
    info = {
        "mode": "planned_mask_union_changed",
        "alignment": ainfo,
        "color_fit_gain_offset": coefs,
        "drift_outside_zone_mean_abs_raw": float(diff_raw[outside].mean()),
        "drift_outside_zone_mean_abs_after_align_color": float(diff[outside].mean()),
        "changed_outside_zone_frac": float((diff_b[outside] > change_thresh).mean()),
        "edit_mask_px": int(edit_mask.sum()),
        "composite_mask_px": int(keep.sum()),
        "composite_beyond_plan_px": int((keep & ~edit_mask).sum()),
        "zone_radius_px": r,
    }
    return out, keep, info
