"""Placement planning: product + floor point -> 3D pose, image masks and acceptance checks.

Everything here is geometry on the measured scene; no generative model is involved.
A plan is rejected (with a reason) when the footprint leaves the visible free floor,
collides with furniture, goes behind a wall, blocks a door, is cut by the image border,
or would be too small to verify. Placements that are allowed but risky (window covered,
partly occluded, far from a wall) carry warnings.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import cv2
import numpy as np

from scaletrue.core.geometry import backproject, project, ray_floor
from scaletrue.planning.floormap import FloorMap, Wall
from scaletrue.planning.product import Product
from scaletrue.planning.project import (
    Pose,
    bbox_corners,
    hidden_edges,
    shadow_region,
    silhouette,
    vertical_extent_px,
)
from scaletrue.scene.light import _floor_frame
from scaletrue.scene.load import Scene

DEFAULTS = {
    "wall_gap_m": 0.02,  # gap between product back and wall (baseboard)
    "max_wall_distance_m": 1.5,  # anchor must be this close to a wall for against_wall
    "footprint_erode_m": 0.04,  # tolerance for label noise at footprint edges
    "max_nonfree_frac": 0.01,
    "frame_margin_px": 3,
    "min_target_frac": 0.08,  # target height (or rug extent) >= 8% of image height
    "door_block_frac": 0.15,  # visual-only overlap above this -> warning
    "door_clearance_m": 0.60,  # footprint closer than this to a door's base -> blocks it
    "window_block_frac": 0.40,
    "occlusion_warn_frac": 0.30,
    "occlusion_reject_frac": 0.60,
    "edit_margin_frac": 0.03,  # mask dilation relative to target height (min 6 px)
    "shadow_elevation_deg": 40.0,  # assumed sun elevation for hard shadows
    "max_nudge_m": 0.40,
    "occlusion_tol_m": 0.15,  # scene must be this much closer than the product to occlude it
    "occlusion_tol_rel": 0.08,  # free products overlapping a wall by up to this are pushed out
}


@dataclass
class PlacementRequest:
    product_id: str
    anchor_px: tuple[float, float] | None = None
    against_wall: bool | None = None  # default: product.placement == "against_wall"
    axis: str = "auto"  # width along "d1", "d2" or "auto" (front faces the camera)
    label: str = ""


@dataclass
class PlacementPlan:
    room_id: str
    request: dict
    product: dict
    accepted: bool
    reasons: list[str]
    warnings: list[str]
    pose: dict = field(default_factory=dict)
    geometry: dict = field(default_factory=dict)
    target: dict = field(default_factory=dict)
    checks: dict = field(default_factory=dict)
    wall: dict | None = None
    masks: dict = field(default_factory=dict, repr=False)  # not serialised


def _horiz(v: np.ndarray, up: np.ndarray) -> np.ndarray:
    v = v - (v @ up) * up
    return v / np.linalg.norm(v)


def _pick_wall(scene: Scene, fmap: FloorMap, st: np.ndarray, max_dist: float) -> tuple[Wall, float] | None:
    best = None
    for w in fmap.walls:
        coord, along = (st[0], st[1]) if w.axis == "s" else (st[1], st[0])
        dist = (coord - w.offset) * w.room_side  # > 0 when the anchor is on the room side
        if dist < -0.05 or dist > max_dist or not (w.lo - 0.3 <= along <= w.hi + 0.3):
            continue
        if best is None or dist < best[1]:
            best = (w, float(dist))
    return best


def door_bases(scene: Scene) -> list[tuple[int, np.ndarray | None, np.ndarray]]:
    """Per door: floor coordinates of its visible floor-contact points (None if hidden)."""
    door = scene.groups["door"]
    W, H = scene.size
    out = []
    if not door.any():
        return out
    n_d, lab = cv2.connectedComponents(door.astype(np.uint8))
    floor = cv2.dilate(scene.groups["floor"].astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    for k in range(1, n_d):
        dm = lab == k
        if dm.sum() < 0.002 * W * H:
            continue
        cols = np.nonzero(dm.any(0))[0]
        rows = np.array([np.nonzero(dm[:, u])[0].max() for u in cols])
        touch = floor[np.clip(rows + 3, 0, H - 1), cols]
        if touch.sum() < 5:
            out.append((k, None, dm))
            continue
        pix = np.c_[cols[touch], rows[touch]].astype(float)
        X = ray_floor(backproject(pix, scene.K), scene.up, scene.h)
        X = X[np.all(np.isfinite(X), 1)]
        out.append((k, scene.to_floor(X) if len(X) else None, dm))
    return out


def _poly_point_distance(poly: np.ndarray, pts: np.ndarray) -> float:
    """Min distance from points to a convex polygon (0 if any point is inside)."""
    P = np.asarray(poly)
    c = P.mean(0)
    order = np.argsort(np.arctan2(P[:, 1] - c[1], P[:, 0] - c[0]))
    P = P[order]
    best = np.inf
    inside = np.ones(len(pts), bool)
    for i in range(len(P)):
        a, b = P[i], P[(i + 1) % len(P)]
        e = b - a
        t = np.clip(((pts - a) @ e) / (e @ e), 0, 1)
        d = np.linalg.norm(pts - (a + t[:, None] * e), axis=1)
        best = min(best, float(d.min()))
        inside &= (e[0] * (pts[:, 1] - a[1]) - e[1] * (pts[:, 0] - a[0])) >= 0
    return 0.0 if inside.any() else best


def _nudge_from_walls(
    scene: Scene,
    fmap: FloorMap,
    product: Product,
    center: np.ndarray,
    x: np.ndarray,
    z: np.ndarray,
    c: dict,
    warnings: list[str],
) -> np.ndarray:
    """Push a free-standing product out of a wall it penetrates by a few centimetres
    (an imprecise click), instead of rejecting it. Larger overlaps are left to the
    collision check."""
    for _ in range(2):
        fp = scene.to_floor(bbox_corners(product, Pose(center, x, z, scene.up))[:4])
        moved = False
        for w in fmap.walls:
            coord = fp[:, 0] if w.axis == "s" else fp[:, 1]
            along = fp[:, 1] if w.axis == "s" else fp[:, 0]
            if along.max() < w.lo or along.min() > w.hi:
                continue
            pen = float(np.max((w.offset - coord) * w.room_side)) + c["wall_gap_m"]
            ctr = (scene.to_floor(center)[0][0 if w.axis == "s" else 1] - w.offset) * w.room_side
            if 0.005 < pen <= c["max_nudge_m"] and ctr > 0:
                normal = scene.d1 if w.axis == "s" else scene.d2
                center = center + pen * w.room_side * normal
                warnings.append(f"nudged {100 * pen:.0f} cm away from a wall")
                moved = True
        if not moved:
            break
    return center


def _axes_facing_camera(scene: Scene, X: np.ndarray, axis: str) -> tuple[np.ndarray, np.ndarray]:
    """(x_axis, z_axis) with z (the product front) pointing toward the camera."""
    view = _horiz(X, scene.up)  # camera -> object, horizontal
    if axis == "d1":
        cands = [scene.d2, -scene.d2]
    elif axis == "d2":
        cands = [scene.d1, -scene.d1]
    else:
        cands = [scene.d1, -scene.d1, scene.d2, -scene.d2]
    z = max(cands, key=lambda c: c @ -view)
    x = np.cross(scene.up, z)
    return x / np.linalg.norm(x), z


def _target_sigma_px(
    scene: Scene,
    product: Product,
    center_px: np.ndarray,
    n_max: int = 60,
    axes: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict:
    """Monte Carlo over camera samples (focal, horizon, up) and camera height: how
    uncertain is the target size in pixels at this image position? Upright products:
    floor-to-top height; flat products: the longer projected footprint extent."""
    if not scene.samples:
        return {"height_px_sigma": None, "n": 0}
    rng = np.random.default_rng(0)
    hs = []
    for smp in scene.samples[:n_max]:
        Kb = np.array([[smp["f"], 0, smp["cx"]], [0, smp["f"], smp["cy"]], [0, 0, 1.0]])
        ub = np.array(smp["up"])
        hb = float(rng.normal(scene.h, scene.h_sigma))
        Xb = ray_floor(backproject(center_px[None], Kb), ub, hb)[0]
        if not np.all(np.isfinite(Xb)):
            continue
        if product.is_flat and axes is not None:
            xa, za = (a - (a @ ub) * ub for a in axes)
            ring = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * [product.width_m / 2, product.depth_m / 2]
            fp = project(Xb + ring[:, :1] * xa + ring[:, 1:] * za, Kb)
            hs.append(max(np.ptp(fp[:, 0]), np.ptp(fp[:, 1])))
        else:
            pb, pt = project(np.stack([Xb, Xb + product.height_m * ub]), Kb)
            hs.append(np.linalg.norm(pt - pb))
    hs = np.array(hs)
    return {
        "height_px_sigma": float(np.std(hs)) if len(hs) > 2 else None,
        "height_px_mc_mean": float(np.mean(hs)) if len(hs) else None,
        "n": int(len(hs)),
    }


def plan_placement(
    scene: Scene,
    fmap: FloorMap,
    product: Product,
    req: PlacementRequest,
    cfg: dict | None = None,
    with_uncertainty: bool = True,
    with_masks: bool = True,
) -> PlacementPlan:
    c = {**DEFAULTS, **(cfg or {})}
    W, H = scene.size
    reasons: list[str] = []
    warnings: list[str] = []
    against = req.against_wall if req.against_wall is not None else product.placement == "against_wall"
    plan = PlacementPlan(
        room_id=scene.room_id,
        request={**req.__dict__, "against_wall": against},
        product={
            "id": product.id,
            "name": product.name,
            "dims_cm": product.dims_cm(),
            "placement": product.placement,
        },
        accepted=False,
        reasons=reasons,
        warnings=warnings,
    )
    if req.anchor_px is None:
        reasons.append("no anchor point given")
        return plan
    anchor = np.asarray(req.anchor_px, float)
    X = ray_floor(backproject(anchor[None], scene.K), scene.up, scene.h)[0]
    if not np.all(np.isfinite(X)):
        reasons.append("anchor is above the horizon (not on the floor plane)")
        return plan
    ai, aj = int(np.clip(anchor[1], 0, H - 1)), int(np.clip(anchor[0], 0, W - 1))
    near = scene.groups["floor"][max(ai - 6, 0) : ai + 7, max(aj - 6, 0) : aj + 7]
    if not near.any():
        what = next(
            (
                g
                for g in ("wall", "door", "window", "furniture", "ceiling", "curtain")
                if g in scene.groups and scene.groups[g][ai, aj]
            ),
            "a non-floor object",
        )
        reasons.append(f"anchor pixel is on {what}, not on the floor")
        return plan
    st = scene.to_floor(X)[0]

    # --- orientation and (for against-wall products) wall snapping -----------------------
    if against:
        found = _pick_wall(scene, fmap, st, c["max_wall_distance_m"])
        if found is None:
            reasons.append(f"no wall within {c['max_wall_distance_m']:.1f} m of the anchor")
            return plan
        wall, dist = found
        normal = scene.d1 if wall.axis == "s" else scene.d2  # wall normal (floor axis)
        z = wall.room_side * normal  # product front points into the room
        x = np.cross(scene.up, z)
        x /= np.linalg.norm(x)
        along = st[1] if wall.axis == "s" else st[0]
        half = product.width_m / 2
        lo, hi = wall.lo + half, wall.hi - half
        shift = 0.0
        if lo > hi:
            reasons.append(f"wall segment ({100 * (wall.hi - wall.lo):.0f} cm) shorter than the product")
        elif not (lo <= along <= hi):
            new = float(np.clip(along, lo, hi))
            shift = new - along
            along = new
            warnings.append(f"shifted {100 * abs(shift):.0f} cm along the wall to fit its visible extent")
        back = wall.offset + wall.room_side * c["wall_gap_m"]
        perp = back + wall.room_side * product.depth_m / 2
        st_c = np.array([perp, along]) if wall.axis == "s" else np.array([along, perp])
        center = scene.from_floor(st_c)[0]
        plan.wall = {
            "axis": wall.axis,
            "offset_m": wall.offset,
            "extent_m": [wall.lo, wall.hi],
            "room_side": wall.room_side,
            "anchor_distance_m": dist,
            "gap_m": c["wall_gap_m"],
            "shift_along_m": shift,
        }
    else:
        center = X
        x, z = _axes_facing_camera(scene, X, req.axis)
        center = _nudge_from_walls(scene, fmap, product, center, x, z, c, warnings)
    pose = Pose(center=center, x_axis=x, z_axis=z, up=scene.up)
    corners = bbox_corners(product, pose)
    fp_st = scene.to_floor(corners[:4])
    center_px = project(center[None], scene.K)[0]
    view = _horiz(center, scene.up)
    yaw_to_camera = float(np.degrees(np.arccos(np.clip(z @ -view, -1, 1))))
    plan.pose = {
        "center_cam_m": center.tolist(),
        "center_floor_st_m": scene.to_floor(center)[0].tolist(),
        "center_px": center_px.tolist(),
        "x_axis": x.tolist(),
        "z_axis_front": z.tolist(),
        "distance_m": float(np.linalg.norm(center - scene.floor_origin)),
        "depth_z_m": float(center[2]),
        "front_vs_camera_deg": yaw_to_camera,
    }

    # --- projection ----------------------------------------------------------------------
    if corners[:, 2].min() < 0.3:
        reasons.append("product would be behind or too close to the camera")
        return plan
    sil = silhouette(product, pose, scene.K, (W, H))
    uv = sil["uv"]
    corners_px = project(corners, scene.K)
    target = vertical_extent_px(product, pose, scene.K)
    x0, y0 = uv.min(0)
    x1, y1 = uv.max(0)
    plan.geometry = {
        "corners_cam_m": corners.tolist(),
        "corners_px": corners_px.tolist(),
        "hidden_edges": hidden_edges(corners, pose),
        "footprint_floor_st_m": fp_st.tolist(),
        "footprint_px": corners_px[:4].tolist(),
        "silhouette_bbox_px": [float(x0), float(y0), float(x1), float(y1)],
        "silhouette_area_px": int(sil["mask"].sum()),
    }
    if product.is_flat:
        fp = corners_px[:4]
        target = {**target, "footprint_extent_px": float(max(np.ptp(fp[:, 0]), np.ptp(fp[:, 1])))}
    plan.target = target

    # --- checks --------------------------------------------------------------------------
    m = c["frame_margin_px"]
    cut = [
        side
        for side, bad in (
            ("left", x0 < m),
            ("top", y0 < m),
            ("right", x1 > W - 1 - m),
            ("bottom", y1 > H - 1 - m),
        )
        if bad
    ]
    if cut:
        reasons.append("cut by the image border (" + ", ".join(cut) + ")")
    fs = fmap.polygon_status(fp_st, erode_m=c["footprint_erode_m"])
    n = max(fs["cells"], 1)
    nonfree = {k: v / n for k, v in fs["counts"].items() if k != "free floor" and v > 0}
    if product.is_flat and "furniture/object" in nonfree:  # rugs may go under furniture
        under = nonfree.pop("furniture/object")
        plan.checks["under_furniture_frac"] = float(under)
        if under > 0.02:
            warnings.append(f"{100 * under:.0f}% of the rug lies under existing furniture")
    plan.checks["footprint_cells"] = fs
    plan.checks["footprint_nonfree_frac"] = float(sum(nonfree.values()))
    if fs["off_map"] or sum(nonfree.values()) > c["max_nonfree_frac"]:
        if fs["off_map"]:
            reasons.append("footprint extends beyond the visible floor")
        for k, v in sorted(nonfree.items(), key=lambda kv: -kv[1]):
            if v > c["max_nonfree_frac"] / 2:
                msg = {
                    "furniture/object": "collides with existing furniture/object",
                    "behind a wall": "goes through a wall (off the floor plane)",
                    "not visible": "extends beyond the visible floor",
                }[k]
                reasons.append(f"{msg} ({100 * v:.0f}% of footprint)")
    obj = sil["mask"]
    if not product.is_flat:
        doors = door_bases(scene)
        plan.checks["doors"] = []
        for k, base_st, dm in doors:
            vis = float((dm & obj).sum() / dm.sum())
            if base_st is None:  # door bottom not visible: fall back to image overlap
                plan.checks["doors"].append({"door": k, "covered_frac": vis, "clearance_m": None})
                if vis > 0.5:
                    warnings.append(f"covers {100 * vis:.0f}% of a door whose base is not visible")
                continue
            clear = _poly_point_distance(fp_st, base_st)
            plan.checks["doors"].append({"door": k, "covered_frac": vis, "clearance_m": clear})
            if clear < c["door_clearance_m"] and vis > 0.05:
                reasons.append(f"blocks a door ({100 * clear:.0f} cm from it, {100 * vis:.0f}% covered)")
            elif vis > c["door_block_frac"]:
                warnings.append(
                    f"hides {100 * vis:.0f}% of a door in the photo ({clear:.1f} m in front of it)"
                )
        win = scene.groups["window"]
        if win.any() and product.height_m > 1.1:
            wf = (win & obj).sum() / win.sum()
            plan.checks["window_covered_frac"] = float(wf)
            if wf > c["window_block_frac"]:
                warnings.append(f"covers {100 * wf:.0f}% of the window")
    th = target.get("footprint_extent_px", target["height_px"])
    plan.checks["target_frac_of_image"] = float(th / H)
    if th < c["min_target_frac"] * H:
        reasons.append(f"too small to verify ({th:.0f} px)")
    # occlusion by things in front: scene depth (aligned metric depth) closer than the
    # product surface at that pixel, with a tolerance for monocular depth error
    pd = np.where(obj, sil["depth"], 0.0)
    tol = np.maximum(c["occlusion_tol_m"], c["occlusion_tol_rel"] * pd)
    occluded = obj & (scene.depth < pd - tol)
    occ = float(occluded.sum() / max(obj.sum(), 1))
    plan.checks["occluded_frac"] = occ
    if occ > c["occlusion_reject_frac"]:
        reasons.append(f"mostly hidden behind other objects ({100 * occ:.0f}%)")
    elif occ > c["occlusion_warn_frac"]:
        warnings.append(f"{100 * occ:.0f}% occluded by objects in front")

    plan.accepted = not reasons
    if with_uncertainty:
        mc = _target_sigma_px(scene, product, center_px, axes=(x, z))
        if product.is_flat:
            mc = {"footprint_extent_px_sigma": mc["height_px_sigma"], "n": mc["n"]}
        plan.target.update(mc)
    if with_masks:
        visible = obj & ~occluded
        right, fwd = _floor_frame(scene.up)
        shadow = shadow_region(
            product,
            pose,
            scene.K,
            (W, H),
            scene.light.get("shadow_azimuth_deg"),
            right,
            fwd,
            bool(scene.light.get("hard_shadows")),
            elevation_deg=c["shadow_elevation_deg"],
        )
        shadow &= (scene.groups["floor"] | visible) & ~(obj & ~visible)  # never paint over occluders
        r = max(6, int(round(c["edit_margin_frac"] * th)))
        edit = cv2.dilate(
            visible.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
        )
        edit = edit.astype(bool) | shadow
        plan.masks = {"object": obj, "visible": visible, "shadow": shadow, "edit": edit}
        plan.checks["edit_mask_frac_of_image"] = float(edit.mean())
        plan.checks["edit_margin_px"] = r
        plan.checks["shadow_assumption"] = (
            f"hard light: footprint swept {c['shadow_elevation_deg']:.0f} deg sun elevation (assumed)"
            if scene.light.get("hard_shadows")
            else "soft light: contact-shadow band only"
        )
    return plan


def auto_place(
    scene: Scene,
    fmap: FloorMap,
    product: Product,
    cfg: dict | None = None,
    step_m: float = 0.10,
    prefer_height_frac: float = 0.38,
) -> tuple[PlacementPlan | None, dict]:
    """Search placements over the free floor (or along walls) and return the best valid one
    plus a log of how many candidates were rejected and why."""
    W = scene.size[0]
    against = product.placement == "against_wall"
    anchors = []
    if against:
        for w in fmap.walls:
            for along in np.arange(w.lo + product.width_m / 2, w.hi - product.width_m / 2 + 1e-9, step_m):
                perp = w.offset + w.room_side * (product.depth_m / 2 + 0.05)
                st = np.array([perp, along]) if w.axis == "s" else np.array([along, perp])
                anchors.append(st)
    else:
        S, T = fmap.centers()
        k = max(1, int(round(step_m / fmap.cell)))
        free = fmap.grid[::k, ::k] == 0
        anchors = list(np.stack([S[::k, ::k][free], T[::k, ::k][free]], 1))
    reasons = Counter()
    n_ok = 0
    best, best_score = None, -np.inf
    for st in anchors:
        px = project(scene.from_floor(st), scene.K)[0]
        if not np.all(np.isfinite(px)):
            continue
        req = PlacementRequest(product.id, (float(px[0]), float(px[1])), label="auto")
        p = plan_placement(scene, fmap, product, req, cfg, with_uncertainty=False, with_masks=False)
        if not p.accepted:
            for r in p.reasons:
                reasons[r.split(" (")[0]] += 1
            continue
        n_ok += 1
        th = p.checks["target_frac_of_image"]
        cx = p.pose["center_px"][0] / W
        score = (
            -abs(th - prefer_height_frac)
            - 0.5 * abs(cx - 0.5)
            - 0.1 * len(p.warnings)
            - p.checks.get("occluded_frac", 0.0)
            - 0.5 * p.checks.get("under_furniture_frac", 0.0)
        )
        if score > best_score:
            best, best_score, best_req = p, score, req
    if best is not None:  # re-plan the winning request (same anchor) with uncertainty
        best = plan_placement(scene, fmap, product, best_req, cfg)
    log = {"n_candidates": len(anchors), "n_accepted": n_ok, "rejection_reasons": dict(reasons.most_common())}
    return best, log
