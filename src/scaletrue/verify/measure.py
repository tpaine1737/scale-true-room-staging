"""Geometric check: measure the placed object in the output image with the same camera
and scale model, and compare with the product's real dimensions.

1. Locate: SAM 2 box prompt around the object (planned box for B/C; the largest changed
   region for the prompt-only baseline A), restricted to pixels that actually changed.
2. Measure upright products by single-view metrology along vertical lines (through the
   vertical vanishing point) that start at a floor contact: for boxes, lines in the outer
   bands of the silhouette, which run along the box's vertical corner edges; for round
   products, all lines through the base. Flat products (rugs) are back-projected onto the
   floor plane and measured along their two axes.
3. Pass if the primary dimension is within the tolerance. The camera/scale uncertainty
   (Monte Carlo from the scene step) is reported next to every measurement.
"""

from __future__ import annotations

import cv2
import numpy as np

from scaletrue.core.geometry import backproject, ray_floor, vertical_height
from scaletrue.generation.composite import _align, _color_match
from scaletrue.planning.product import Product
from scaletrue.scene import models
from scaletrue.scene.load import Scene
from scaletrue.scene.references import _sample, _trace

TOLERANCE = 0.07


def changed_region(orig: np.ndarray, out: np.ndarray, thresh: float = 22.0) -> np.ndarray:
    """Pixels that differ from the original after global alignment + colour matching."""
    full = np.ones(orig.shape[:2], bool)
    aligned, _ = _align(orig, out, full)
    matched, _ = _color_match(orig, aligned, full)
    d = np.abs(matched.astype(np.int16) - orig.astype(np.int16)).max(-1).astype(np.float32)
    ch = cv2.GaussianBlur(d, (0, 0), 2.0) > thresh
    return cv2.morphologyEx(ch.astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8)).astype(bool)


CATEGORY_CLASSES = {
    "sofa": ["sofa"],
    "armchair": ["armchair", "chair", "swivel chair", "seat", "sofa"],
    "lamp": ["lamp"],
    "plant": ["plant", "flower", "pot"],
    "bookshelf": ["bookcase", "shelf", "cabinet"],
    "rug": ["rug"],
}


def _new_class_pixels(orig: np.ndarray, out: np.ndarray, category: str) -> np.ndarray:
    """Pixels the segmenter labels as the product's class in the output but not before."""
    names = models.ade_names()
    ids = [i for i, n in names.items() if n in CATEGORY_CLASSES.get(category, [])]
    lo, la = models.semantic_labels(orig), models.semantic_labels(out)
    return np.isin(la, ids) & ~np.isin(lo, ids)


def locate(
    orig: np.ndarray, out: np.ndarray, scene: Scene, plan: dict | None, category: str = ""
) -> tuple[np.ndarray, dict]:
    H, W = orig.shape[:2]
    ch = changed_region(orig, out)
    how = "planned box"
    if plan is not None:
        x0, y0, x1, y1 = plan["geometry"]["silhouette_bbox_px"]
    else:
        # prompt-only: the whole frame is re-rendered (floor reflections etc. change), so
        # find the product by its class: pixels newly labelled as that class
        seed = _new_class_pixels(orig, out, category)
        seed = cv2.morphologyEx(seed.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(seed)
        if n > 1:
            k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
            x, y, w, h, _ = st[k]
            x0, y0, x1, y1 = x, y, x + w, y + h
            ch = ch | (lab == k)
            how = "new pixels of the product class (Mask2Former) + SAM 2"
        else:
            return np.zeros((H, W), bool), {"found": False, "how": "product class not found in the output"}
    pad = 0.2 * max(x1 - x0, y1 - y0)
    box = [max(0, x0 - pad), max(0, y0 - pad), min(W - 1, x1 + pad), min(H - 1, y1 + pad)]
    pts = [[0.5 * (x0 + x1), 0.5 * (y0 + y1)]]
    sam, score = models.sam_box_mask(out, box, pts)
    near = cv2.dilate(ch.astype(np.uint8), np.ones((15, 15), np.uint8)).astype(bool)
    m = sam & near
    n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8))
    if n > 1:
        keep = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        big = st[keep, cv2.CC_STAT_AREA]
        m = np.isin(lab, [k for k in range(1, n) if st[k, cv2.CC_STAT_AREA] > 0.15 * big])
    return m, {
        "found": bool(m.any()),
        "how": how,
        "sam_score": score,
        "box": box,
        "changed_px": int(ch.sum()),
        "mask_px": int(m.sum()),
    }


def _lines(mask: np.ndarray, scene: Scene, step: int = 3) -> list[tuple[float, np.ndarray, np.ndarray]]:
    """(x position, bottom px, top px) for vertical lines through the object that end on
    the floor."""
    H, W = mask.shape
    vp = np.array(scene.data["camera"]["vp_vertical_h"])
    ys, xs = np.nonzero(mask)
    ymid = float(np.median(ys))
    floor = cv2.dilate(scene.groups["floor"].astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    out = []
    for x in range(int(xs.min()), int(xs.max()) + 1, step):
        q = np.array([x, ymid], float)
        pts = _trace(q, vp, W, H)
        ins = _sample(mask, pts)
        if not ins.any():
            continue
        idx = np.nonzero(ins)[0]
        i0, i1 = idx[0], idx[-1]
        below = _sample(floor, pts[i1 + 1 : i1 + 14])
        if len(below) < 4 or below.mean() < 0.5:
            continue
        out.append((float(x), pts[i1], pts[i0]))
    return out


def depth_heights(orig: np.ndarray, out: np.ndarray, mask: np.ndarray, scene: Scene) -> tuple[float, dict]:
    """Height of the object's highest point above the floor from metric depth of the
    output image, aligned to the scene's scale on pixels that did not change. Height is
    insensitive to depth error for near-horizontal rays (error ~ depth error x sin of the
    ray's angle below the horizon)."""
    raw = models.metric_depth(out)
    dc = scene.data["scale"]["metric_depth_check"]
    d = raw * dc["focal_correction_factor"]
    ch = cv2.dilate(changed_region(orig, out).astype(np.uint8), np.ones((31, 31), np.uint8)).astype(bool)
    ref = (scene.groups["floor"] | scene.groups["wall"]) & ~ch
    ratio = float(np.median(scene.depth[ref] / np.maximum(d[ref], 1e-3)))
    d = d * ratio
    m = cv2.erode(mask.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    vs, us = np.nonzero(m)
    X = backproject(np.c_[us, vs].astype(float), scene.K) * d[vs, us][:, None]
    hh = X @ scene.up + scene.h
    return float(np.percentile(hh, 98)), {
        "depth_scale_ratio": ratio,
        "n_px": int(len(hh)),
        "p90": float(np.percentile(hh, 90)),
    }


def measure(
    orig: np.ndarray,
    out: np.ndarray,
    scene: Scene,
    product: Product,
    plan: dict | None,
    rel_sigma_cam: float | None = None,
) -> dict:
    mask, loc = locate(orig, out, scene, plan, product.category)
    res: dict = {"locate": loc, "product": product.id, "real_cm": product.dims_cm(), "tolerance": TOLERANCE}
    if not loc["found"]:
        res.update({"status": "not_found", "pass": False, "reason": "object not found in the output"})
        return res, mask, []
    K, up, h = scene.K, scene.up, scene.h
    drawn = []
    if product.is_flat:
        vs, us = np.nonzero(mask)
        X = ray_floor(backproject(np.c_[us, vs].astype(float), K), up, h)
        X = X[np.all(np.isfinite(X), 1)]
        st = scene.to_floor(X)
        ax = np.array(plan["pose"]["x_axis"]) if plan else scene.d1
        az = np.array(plan["pose"]["z_axis_front"]) if plan else scene.d2
        a = np.array([ax @ scene.d1, ax @ scene.d2])
        b = np.array([az @ scene.d1, az @ scene.d2])
        e1 = np.ptp(np.percentile(st @ a, [1, 99]))
        e2 = np.ptp(np.percentile(st @ b, [1, 99]))
        L, S = max(e1, e2), min(e1, e2)
        real_L, real_S = max(product.width_m, product.depth_m), min(product.width_m, product.depth_m)
        errs = {"length": L / real_L - 1, "width": S / real_S - 1}
        res["measured_cm"] = {"length": 100 * L, "width": 100 * S}
        primary = max(errs.values(), key=abs)
        res["errors_pct"] = {k: 100 * v for k, v in errs.items()}
        res["primary"] = "footprint (worst of length / width)"
    else:
        lines = _lines(mask, scene)
        if len(lines) < 3 and product.category == "lamp":
            res.update({"status": "no_contact", "pass": False, "reason": "no floor contact found"})
            return res, mask, []
        res["floor_contact_lines"] = len(lines)
        xs = np.array([x for x, _, _ in lines], float)
        hs = np.array([vertical_height(pb, pt, K, up, h) for _, pb, pt in lines], float)
        ok = np.isfinite(hs) & (hs > 0)
        xs, hs = xs[ok], hs[ok]
        lines = [ln for ln, k in zip(lines, ok, strict=True) if k]
        if len(xs) == 0:  # no visible floor contact: depth-based height still works
            sel = np.zeros(0, bool)
        elif product.is_round:
            sel = np.ones(len(xs), bool)
        else:  # outer bands follow the box's vertical corner edges
            lo, hi = np.percentile(xs, [10, 90])
            sel = (xs <= lo) | (xs >= hi)
        H_lines = float(np.median(hs[sel])) if sel.any() else float("nan")
        H_depth, dinfo = depth_heights(orig, out, mask, scene)
        # lines along a vertical edge are exact for poles/columns (lamps); boxes with arms
        # (sofas, chairs) and irregular tops (plants) use the depth-based top height
        Hm = H_lines if product.category == "lamp" else H_depth
        drawn = [ln for ln, s in zip(lines, sel, strict=True) if s]
        # width from floor contacts projected on the product's width axis
        pb = np.array([ln[1] for ln in lines]).reshape(-1, 2)
        X = ray_floor(backproject(pb, K), up, h) if len(pb) else np.zeros((0, 3))
        X = X[np.all(np.isfinite(X), 1)]
        ax = np.array(plan["pose"]["x_axis"]) if plan else scene.d1
        wv = X @ ax
        Wm = float(np.ptp(np.percentile(wv, [2, 98]))) if len(wv) > 3 else float("nan")
        res["measured_cm"] = {"height": 100 * Hm, "base_width_along_axis": 100 * Wm}
        res["height_methods_cm"] = {
            "vertical_lines": 100 * H_lines,
            "depth_top": 100 * H_depth,
            "used": "vertical_lines" if product.category == "lamp" else "depth_top",
        }
        res["depth_info"] = dinfo
        both = np.isfinite(H_lines) and np.isfinite(H_depth)
        if product.category in ("lamp", "bookshelf", "plant") and both:
            gap = abs(H_lines - H_depth) / max(H_lines, H_depth)
            res["height_methods_disagreement_pct"] = 100 * gap
            if gap > 0.25:  # the two independent methods must agree for these shapes
                res.update(
                    {
                        "status": "unreliable",
                        "pass": False,
                        "primary_error_pct": None,
                        "reason": f"not measurable: height methods disagree ({100 * H_lines:.0f} vs "
                        f"{100 * H_depth:.0f} cm), object only partly segmented",
                    }
                )
                return res, mask, drawn
        errs = {"height": Hm / product.height_m - 1}
        res["errors_pct"] = {"height": 100 * errs["height"]}
        primary = errs["height"]
        res["primary"] = "height"
        res["n_lines"] = int(sel.sum())
        res["line_spread_pct"] = float(100 * np.std(hs[sel]) / max(Hm, 1e-9))
    res["primary_error_pct"] = 100 * primary
    res["measurement_rel_sigma_pct"] = None if rel_sigma_cam is None else 100 * rel_sigma_cam
    res["pass"] = bool(abs(primary) <= TOLERANCE)
    res["status"] = "pass" if res["pass"] else "fail"
    if not res["pass"]:
        res["reason"] = (
            f"{res['primary']} {'too large' if primary > 0 else 'too small'} by {100 * abs(primary):.0f}%"
        )
    if rel_sigma_cam is not None and rel_sigma_cam > TOLERANCE:
        res["note"] = "camera/scale uncertainty exceeds the tolerance: verdict inconclusive"
    return res, mask, drawn
