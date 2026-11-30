"""Measure vertical references (doors, wall height) in units of camera height.

Every measurement here is a ratio H / h (object height over camera height), obtained by
single-view metrology from a floor contact point and a point vertically above it. A
known real-world size for the object then turns the ratio into a camera-height estimate,
i.e. a metric scale. Lines are traced through the vertical vanishing point so that
"vertically above" is exact in perspective.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from scaletrue.core.geometry import pixel_to_floor, vertical_height


@dataclass
class VerticalMeasurement:
    kind: str  # "door" or "wall_height"
    label: str
    ratio: float  # H / camera height
    ratio_sigma: float
    n_lines: int
    bottom_px: list[float]  # representative (central) line endpoints, for drawing
    top_px: list[float]
    lines: list[list[list[float]]] = field(default_factory=list)  # all accepted [bottom, top]
    extra: dict = field(default_factory=dict)


def _vertical_dir(q: np.ndarray, vp: np.ndarray) -> np.ndarray:
    """Unit image direction at q pointing *down* along the vertical through q."""
    if abs(vp[2]) > 1e-9:
        d = vp[:2] / vp[2] - q
    else:
        d = vp[:2].copy()
    d /= np.linalg.norm(d)
    return d if d[1] > 0 else -d


def _trace(q: np.ndarray, vp: np.ndarray, W: int, H: int) -> np.ndarray:
    d = _vertical_dir(q, vp)
    L = int(np.hypot(W, H))
    t = np.arange(-L, L, 1.0)
    pts = q[None] + t[:, None] * d[None]
    ok = (pts[:, 0] >= 0) & (pts[:, 0] <= W - 1) & (pts[:, 1] >= 0) & (pts[:, 1] <= H - 1)
    return pts[ok]


def _sample(mask: np.ndarray, pts: np.ndarray) -> np.ndarray:
    ij = np.round(pts).astype(int)
    return mask[ij[:, 1], ij[:, 0]]


def _ratio_with_sigma(pb, pt, K, up, d_down, px_sigma=2.0):
    r = vertical_height(pb, pt, K, up, 1.0)
    db = (
        vertical_height(pb + px_sigma * d_down, pt, K, up, 1.0)
        - vertical_height(pb - px_sigma * d_down, pt, K, up, 1.0)
    ) / 2
    dt = (
        vertical_height(pb, pt + px_sigma * d_down, K, up, 1.0)
        - vertical_height(pb, pt - px_sigma * d_down, K, up, 1.0)
    ) / 2
    return r, float(np.hypot(db, dt))


def camera_sigma(lines_px: list, samples: list[dict]) -> float:
    """Std of the median ratio over Monte-Carlo camera samples (focal, horizon, up)."""
    if not samples:
        return 0.0
    pick = [lines_px[0], lines_px[len(lines_px) // 2], lines_px[-1]]
    vals = []
    for smp in samples:
        Kb = np.array([[smp["f"], 0, smp["cx"]], [0, smp["f"], smp["cy"]], [0, 0, 1.0]])
        ub = np.array(smp["up"])
        r = [vertical_height(np.array(pb), np.array(pt), Kb, ub, 1.0) for pb, pt in pick]
        vals.append(np.nanmedian(r))
    vals = np.array(vals)
    vals = vals[np.isfinite(vals)]
    return float(np.std(vals)) if len(vals) > 2 else 0.0


def measure_doors(
    door_mask: np.ndarray,
    floor_mask: np.ndarray,
    K: np.ndarray,
    up: np.ndarray,
    vp_vertical: np.ndarray,
    min_area_frac: float = 0.004,
    n_lines: int = 9,
    refine=None,
    cam_samples: list[dict] | None = None,
) -> tuple[list[VerticalMeasurement], list[dict]]:
    """Returns (accepted door measurements, rejection log).

    `refine(bbox_xyxy, center_xy) -> (mask, score)` optionally replaces each semantic
    door component by a crisper instance mask (SAM 2 box prompt). The refined mask is kept
    only if it agrees with the semantic component (IoU > 0.6); otherwise the component is
    used and the disagreement is logged."""
    H, W = door_mask.shape
    m = cv2.morphologyEx(door_mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, stats, cent = cv2.connectedComponentsWithStats(m)
    accepted, rejected = [], []
    for k in range(1, n):
        if stats[k, cv2.CC_STAT_AREA] < min_area_frac * H * W:
            continue
        comp = lab == k
        refine_log = None
        if refine is not None:
            x, y, w, h = stats[k, :4]
            rm, score = refine([x, y, x + w, y + h], [float(cent[k][0]), float(cent[k][1])])
            near = cv2.dilate(comp.astype(np.uint8), np.ones((41, 41), np.uint8)).astype(bool)
            rm = rm & near
            iou = float((rm & comp).sum() / max((rm | comp).sum(), 1))
            refine_log = {
                "method": "sam2_box",
                "sam_score": score,
                "iou_with_semantic": iou,
                "used": iou > 0.6,
            }
            if iou > 0.6:
                comp = rm
        ys, _xs = np.nonzero(comp)
        y_mid = int(np.median(ys))
        row = np.nonzero(comp[y_mid])[0]
        x0, x1 = row.min(), row.max()
        results, lines_px, reasons = [], [], []
        for frac in np.linspace(0.2, 0.8, n_lines):
            q = np.array([x0 + frac * (x1 - x0), y_mid], float)
            pts = _trace(q, vp_vertical, W, H)
            inside = _sample(comp, pts)
            iq = int(np.argmin(np.linalg.norm(pts - q, axis=1)))
            if not inside[iq]:
                reasons.append("sample point outside mask")
                continue
            i0 = iq
            while i0 > 0 and inside[i0 - 1]:
                i0 -= 1
            i1 = iq
            while i1 < len(pts) - 1 and inside[i1 + 1]:
                i1 += 1
            pt, pb = pts[i0], pts[i1]
            if i0 == 0 or pt[1] < 3:
                reasons.append("top touches image border")
                continue
            below = _sample(floor_mask, pts[i1 + 2 : i1 + 16])
            if len(below) < 8 or below.mean() < 0.5:
                reasons.append("bottom not on visible floor (occluded or cut)")
                continue
            d_down = _vertical_dir(q, vp_vertical)
            r, rs = _ratio_with_sigma(pb, pt, K, up, d_down)
            if not np.isfinite(r) or r <= 0:
                reasons.append("degenerate geometry")
                continue
            results.append((r, rs))
            lines_px.append([pb.tolist(), pt.tolist()])
        label = f"door_{len(accepted) + 1}"
        if len(results) < 3:
            rejected.append(
                {
                    "component": int(k),
                    "bbox": stats[k, :4].tolist(),
                    "reasons": sorted(set(reasons)),
                    "n_ok": len(results),
                }
            )
            continue
        rs = np.array(results)
        med = float(np.median(rs[:, 0]))
        mad_sigma = 1.4826 * float(np.median(np.abs(rs[:, 0] - med)))
        sigma_img = float(max(np.median(rs[:, 1]), mad_sigma))
        sigma_cam = camera_sigma(lines_px, cam_samples or [])
        sigma = float(np.hypot(sigma_img, sigma_cam))
        c = len(lines_px) // 2
        # door width at the floor (in camera-height units), as a sanity check of the mask
        bl, br = np.array(lines_px[0][0]), np.array(lines_px[-1][0])
        Xl, Xr = pixel_to_floor(np.stack([bl, br]), K, up, 1.0)
        sampled_w = float(np.linalg.norm(Xr - Xl)) / 0.6  # lines span 20..80% of the width
        accepted.append(
            VerticalMeasurement(
                kind="door",
                label=label,
                ratio=med,
                ratio_sigma=sigma,
                n_lines=len(results),
                bottom_px=lines_px[c][0],
                top_px=lines_px[c][1],
                lines=lines_px,
                extra={
                    "component_bbox": stats[k, :4].tolist(),
                    "line_ratios": rs[:, 0].tolist(),
                    "width_ratio": sampled_w,
                    "aspect_h_over_w": med / sampled_w,
                    "refine": refine_log,
                    "ratio_sigma_image": sigma_img,
                    "ratio_sigma_camera": sigma_cam,
                },
            )
        )
    return accepted, rejected


def measure_wall_height(
    groups: dict[str, np.ndarray],
    K: np.ndarray,
    up: np.ndarray,
    vp_vertical: np.ndarray,
    n_samples: int = 60,
    max_gap_px: int = 14,
    cam_samples: list[dict] | None = None,
) -> tuple[VerticalMeasurement | None, dict]:
    """Floor-to-ceiling height along vertical lines that see ceiling -> wall -> floor
    directly (no furniture in between). Returns (measurement or None, log)."""
    H, W = groups["wall"].shape
    code = np.full((H, W), 0, np.uint8)  # 0 other, 1 ceiling, 2 wall, 3 floor
    code[groups["ceiling"]] = 1
    code[groups["wall"]] = 2
    code[groups["floor"]] = 3
    results, lines_px = [], []
    for x in np.linspace(0.03 * W, 0.97 * W, n_samples):
        q = np.array([x, H / 2])
        pts = _trace(q, vp_vertical, W, H)
        c = _sample(code, pts)
        # run-length encode
        change = np.nonzero(np.diff(c))[0] + 1
        starts = np.r_[0, change]
        ends = np.r_[change, len(c)] - 1
        vals = c[starts]
        runs = [(v, s, e) for v, s, e in zip(vals, starts, ends, strict=False)]
        # find ceiling-run, then wall-run (allow short "other" gaps), then floor-run
        for i in range(len(runs)):
            if runs[i][0] != 1:
                continue
            j = i + 1
            if j < len(runs) and runs[j][0] == 0 and runs[j][2] - runs[j][1] < max_gap_px:
                j += 1
            if j >= len(runs) or runs[j][0] != 2 or runs[j][2] - runs[j][1] < 20:
                continue
            k = j + 1
            if k < len(runs) and runs[k][0] == 0 and runs[k][2] - runs[k][1] < max_gap_px:
                k += 1
            if k >= len(runs) or runs[k][0] != 3:
                continue
            pt, pb = pts[runs[j][1]], pts[runs[j][2]]
            d_down = _vertical_dir(q, vp_vertical)
            r, rs = _ratio_with_sigma(pb, pt, K, up, d_down, px_sigma=3.0)
            if np.isfinite(r) and r > 0:
                results.append((r, rs))
                lines_px.append([pb.tolist(), pt.tolist()])
            break
    log = {"n_lines_tried": n_samples, "n_lines_ok": len(results)}
    if len(results) < 5:
        log["reason"] = "fewer than 5 unobstructed ceiling-wall-floor lines"
        return None, log
    rs = np.array(results)
    med = float(np.median(rs[:, 0]))
    mad_sigma = 1.4826 * float(np.median(np.abs(rs[:, 0] - med)))
    sigma_img = float(max(np.median(rs[:, 1]), mad_sigma))
    sigma_cam = camera_sigma(lines_px, cam_samples or [])
    sigma = float(np.hypot(sigma_img, sigma_cam))
    c = len(lines_px) // 2
    return VerticalMeasurement(
        kind="wall_height",
        label="ceiling",
        ratio=med,
        ratio_sigma=sigma,
        n_lines=len(results),
        bottom_px=lines_px[c][0],
        top_px=lines_px[c][1],
        lines=lines_px,
        extra={
            "line_ratios": rs[:, 0].tolist(),
            "ratio_sigma_image": sigma_img,
            "ratio_sigma_camera": sigma_cam,
        },
    ), log
