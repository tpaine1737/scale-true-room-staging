"""Metric scale = camera height above the floor, estimated from independent sources.

Each source yields h_i +- sigma_i (metres):
  * door_k        : known door height / measured ratio (single-view metrology)
  * wall_height   : assumed ceiling height / measured ratio
  * metric_depth  : Depth Anything V2 metric depth of the floor (model's own scale)
Sources are fused by inverse-variance weighting. If they disagree more than their sigmas
allow (chi^2 test), the fused sigma is inflated by the Birge ratio sqrt(chi2/dof) rather
than hidden. Leave-one-out predictions report how well the other sources predict each one.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import stats

from scaletrue.core.geometry import backproject, fit_plane_ransac


@dataclass
class ScaleSource:
    name: str
    kind: str  # "reference" | "metric_depth"
    h_m: float
    sigma_m: float
    ratio: float | None = None  # measured H/h for references
    ratio_sigma: float | None = None
    assumed_size_m: float | None = None
    assumed_size_sigma_m: float | None = None
    note: str = ""


@dataclass
class FusedScale:
    h_m: float
    sigma_m: float
    sigma_m_raw: float
    chi2: float
    dof: int
    p_value: float
    consistent: bool
    used: list[str]
    leave_one_out: list[dict] = field(default_factory=list)


def source_from_reference(
    name: str, ratio: float, ratio_sigma: float, size_m: float, size_sigma_m: float, note: str = ""
) -> ScaleSource:
    h = size_m / ratio
    rel = np.hypot(size_sigma_m / size_m, ratio_sigma / ratio)
    return ScaleSource(
        name=name,
        kind="reference",
        h_m=h,
        sigma_m=h * rel,
        ratio=ratio,
        ratio_sigma=ratio_sigma,
        assumed_size_m=size_m,
        assumed_size_sigma_m=size_sigma_m,
        note=note,
    )


def source_from_depth(
    depth: np.ndarray,
    floor_mask: np.ndarray,
    K: np.ndarray,
    up: np.ndarray,
    rel_sigma: float = 0.15,
    canonical_hfov_deg: float | None = 60.0,
    f_rel_sigma: float = 0.0,
    max_pts: int = 20000,
    rng: np.random.Generator | None = None,
) -> tuple[ScaleSource, dict]:
    """Camera height from the metric depth of floor pixels.

    Canonical-camera correction: a monocular metric-depth network infers distance from
    apparent size, so it implicitly assumes the focal length (relative to image width) of
    its training camera. Depth Anything V2 metric-indoor was fine-tuned on Hypersim, which
    is rendered at a 60 deg horizontal FOV. A wider real lens makes everything look smaller
    and the predicted depth too large by (f_train / W) / (f_est / W). We undo this using
    the focal length estimated from vanishing points (as in Metric3D's canonical camera).

    h = median over floor inliers of (-up . X). The plane orientation from depth alone is
    also fitted and compared to the vanishing-point orientation (a consistency check that
    is independent of scale).
    """
    rng = rng or np.random.default_rng(0)
    import cv2

    fm = cv2.erode(floor_mask.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
    vs, us = np.nonzero(fm)
    if len(us) < 500:
        raise RuntimeError("too few floor pixels for a depth plane")
    sel = rng.choice(len(us), min(max_pts, len(us)), replace=False)
    pix = np.c_[us[sel], vs[sel]].astype(float)
    W = depth.shape[1]
    if canonical_hfov_deg:
        f_canon_rel = 0.5 / np.tan(np.radians(canonical_hfov_deg) / 2)
        k = (K[0, 0] / W) / f_canon_rel
    else:
        k = 1.0
    X = backproject(pix, K) * (k * depth[vs[sel], us[sel]])[:, None]
    n, d, inl = fit_plane_ransac(X, thresh=0.02 * np.median(X[:, 2]), rng=rng)
    if n @ up < 0:
        n, d = -n, -d
    angle = float(np.degrees(np.arccos(np.clip(n @ up, -1, 1))))
    h_vp_normal = float(np.median(-(X[inl] @ up)))
    diag = {
        "canonical_hfov_deg": canonical_hfov_deg,
        "focal_correction_factor": float(k),
        "h_uncorrected_m": h_vp_normal / k,
        "depth_plane_normal": n.tolist(),
        "depth_plane_offset_m": d,
        "angle_to_vp_up_deg": angle,
        "inlier_frac": float(inl.mean()),
        "h_from_depth_plane_m": float(abs(d)),
        "h_along_vp_up_m": h_vp_normal,
        "n_points": len(X),
    }
    tot = float(np.hypot(rel_sigma, f_rel_sigma))
    src = ScaleSource(
        name="metric_depth",
        kind="metric_depth",
        h_m=h_vp_normal,
        sigma_m=tot * h_vp_normal,
        note=(
            f"Depth Anything V2 metric-indoor, canonical-focal corrected (x{k:.3f}); "
            f"sigma = {rel_sigma:.0%} assumed (+) focal uncertainty"
        ),
    )
    return src, diag


def fuse(sources: list[ScaleSource]) -> FusedScale:
    if not sources:
        raise ValueError("no scale sources")
    h = np.array([s.h_m for s in sources])
    s = np.array([s.sigma_m for s in sources])
    w = 1 / s**2
    mean = float((w * h).sum() / w.sum())
    sig = float(w.sum() ** -0.5)
    chi2 = float((((h - mean) / s) ** 2).sum())
    dof = len(sources) - 1
    p = float(stats.chi2.sf(chi2, dof)) if dof > 0 else 1.0
    inflate = max(1.0, np.sqrt(chi2 / dof)) if dof > 0 else 1.0
    fused = FusedScale(
        h_m=mean,
        sigma_m=sig * inflate,
        sigma_m_raw=sig,
        chi2=chi2,
        dof=dof,
        p_value=p,
        consistent=p > 0.05,
        used=[x.name for x in sources],
    )
    if len(sources) > 1:
        for i, src in enumerate(sources):
            rest = [x for j, x in enumerate(sources) if j != i]
            hw = np.array([1 / x.sigma_m**2 for x in rest])
            h_rest = float((hw * np.array([x.h_m for x in rest])).sum() / hw.sum())
            entry = {
                "held_out": src.name,
                "h_from_others_m": h_rest,
                "h_held_out_m": src.h_m,
                "h_error_pct": 100 * (src.h_m / h_rest - 1),
            }
            if src.kind == "reference":
                pred = src.ratio * h_rest
                entry.update(
                    {
                        "predicted_size_m": pred,
                        "assumed_size_m": src.assumed_size_m,
                        "size_error_pct": 100 * (pred / src.assumed_size_m - 1),
                    }
                )
            fused.leave_one_out.append(entry)
    return fused
