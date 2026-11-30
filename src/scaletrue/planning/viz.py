"""Plan overlays: the planned box in the photo, and a top-down floor map."""

from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from scaletrue.core.draw import text_box  # noqa: E402
from scaletrue.planning.floormap import FREE, OCCUPIED, OUTSIDE, UNKNOWN, FloorMap  # noqa: E402
from scaletrue.planning.placement import PlacementPlan  # noqa: E402
from scaletrue.planning.project import BOX_EDGES  # noqa: E402
from scaletrue.scene.load import Scene  # noqa: E402

OK_COLOR = (60, 220, 120)
BAD_COLOR = (240, 70, 60)
EDIT_COLOR = (80, 150, 255)


def _dashed(img, p, q, color, th=1, dash=8):
    p, q = np.asarray(p, float), np.asarray(q, float)
    n = int(np.linalg.norm(q - p) / dash)
    for k in range(0, max(n, 1), 2):
        a = p + (q - p) * k / max(n, 1)
        b = p + (q - p) * min(k + 1, n) / max(n, 1)
        cv2.line(img, tuple(np.round(a).astype(int)), tuple(np.round(b).astype(int)), color, th, cv2.LINE_AA)


def draw_plan(scene: Scene, plan: PlacementPlan, show_edit_mask: bool = True) -> np.ndarray:
    out = scene.rgb.copy()
    col = OK_COLOR if plan.accepted else BAD_COLOR
    if plan.masks:
        if show_edit_mask:
            e = plan.masks["edit"] & ~plan.masks["visible"]
            out[e] = (0.6 * out[e] + 0.4 * np.array(EDIT_COLOR)).astype(np.uint8)
        v = plan.masks["visible"]
        out[v] = (0.55 * out[v] + 0.45 * np.array(col)).astype(np.uint8)
    g = plan.geometry
    if g:
        P = np.array(g["corners_px"])
        fp = np.round(P[:4]).astype(np.int32)
        layer = out.copy()
        cv2.fillConvexPoly(layer, cv2.convexHull(fp), col)
        out = cv2.addWeighted(layer, 0.25, out, 0.75, 0)
        for (a, b), hid in zip(BOX_EDGES, g["hidden_edges"], strict=True):
            if hid:
                _dashed(out, P[a], P[b], (255, 255, 255), 1)
            else:
                cv2.line(
                    out,
                    tuple(np.round(P[a]).astype(int)),
                    tuple(np.round(P[b]).astype(int)),
                    (20, 20, 20),
                    5,
                    cv2.LINE_AA,
                )
                cv2.line(
                    out,
                    tuple(np.round(P[a]).astype(int)),
                    tuple(np.round(P[b]).astype(int)),
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )
        d = plan.product["dims_cm"]
        hid = g["hidden_edges"]
        # label the visible front-bottom edge (width), a visible bottom side edge (depth)
        # and the more visible front vertical edge (height)
        labels = [
            ((2, 3), f"{d['width']:.0f} cm"),
            ((1, 2) if not hid[1] else (3, 0), f"{d['depth']:.0f} cm"),
        ]
        if d["height"] > 5:
            vert = (2, 6) if not hid[10] else (3, 7)
            labels.append((vert, f"{d['height']:.0f} cm"))
        for (a, b), t in labels:
            m = 0.5 * (P[a] + P[b])
            out = text_box(out, (m[0] + 6, m[1] + 6), t, size=20, bold=True)
    t = plan.target
    lines = [
        f"{plan.product['name']}  {plan.product['dims_cm']['width']:.0f} x "
        f"{plan.product['dims_cm']['depth']:.0f} x {plan.product['dims_cm']['height']:.0f} cm"
    ]
    if plan.pose:
        lines.append(
            f"distance {plan.pose['distance_m']:.2f} m, front {plan.pose['front_vs_camera_deg']:.0f} deg "
            "from the camera direction"
        )
    if t.get("footprint_extent_px"):
        sig = t.get("footprint_extent_px_sigma")
        lines.append(
            f"target extent {t['footprint_extent_px']:.0f} px"
            + (f" +- {sig:.0f} px (camera MC)" if sig else "")
        )
    elif t.get("height_px"):
        sig = t.get("height_px_sigma")
        lines.append(
            f"target height {t['height_px']:.0f} px" + (f" +- {sig:.0f} px (camera MC)" if sig else "")
        )
    if plan.checks.get("occluded_frac", 0) > 0.01:
        occ = 100 * plan.checks["occluded_frac"]
        lines.append(f"occluded by objects in front: {occ:.0f}% (excluded from the mask)")
    lines.append("ACCEPTED" if plan.accepted else "REJECTED: " + "; ".join(plan.reasons))
    lines += [f"warning: {w}" for w in plan.warnings]
    out = text_box(out, (12, 12), "\n".join(lines), size=20)
    return out


def draw_topdown(
    scene: Scene, fmap: FloorMap, plans: list[PlacementPlan], path: Path, title: str = ""
) -> None:
    """Top-down map in a camera-aligned frame: camera at the origin looking up the page,
    image-left on the left. Cells are drawn in room-axis coordinates and rotated."""
    from matplotlib.transforms import Affine2D

    from scaletrue.scene.light import _floor_frame

    right, fwd = _floor_frame(scene.up)
    A = np.array([[scene.d1 @ right, scene.d2 @ right], [scene.d1 @ fwd, scene.d2 @ fwd]])

    def tf(st):
        return np.atleast_2d(st) @ A.T

    colors = {
        FREE: (0.93, 0.90, 0.82),
        OCCUPIED: (0.95, 0.65, 0.35),
        OUTSIDE: (0.35, 0.35, 0.38),
        UNKNOWN: (1, 1, 1, 0),
    }
    img = np.zeros((*fmap.grid.shape, 4))
    for k, c in colors.items():
        img[fmap.grid == k] = (*c[:3], c[3] if len(c) == 4 else 1)
    ext = [
        fmap.s0,
        fmap.s0 + fmap.grid.shape[1] * fmap.cell,
        fmap.t0,
        fmap.t0 + fmap.grid.shape[0] * fmap.cell,
    ]
    fig, ax = plt.subplots(figsize=(7, 7), dpi=130)
    M = Affine2D(np.array([[A[0, 0], A[0, 1], 0], [A[1, 0], A[1, 1], 0], [0, 0, 1]]))
    ax.imshow(img, origin="lower", extent=ext, interpolation="nearest", transform=M + ax.transData)
    for w in fmap.walls:
        seg = [[w.offset, w.lo], [w.offset, w.hi]] if w.axis == "s" else [[w.lo, w.offset], [w.hi, w.offset]]
        ax.plot(*tf(seg).T, color="#1f4e9a", lw=3)
    W, H = scene.size
    for u in (0, W):
        r = np.linalg.inv(scene.K) @ np.array([u, H / 2, 1.0])
        r = r - (r @ scene.up) * scene.up
        r /= np.linalg.norm(r)
        ax.plot([0, 10 * r @ right], [0, 10 * r @ fwd], color="k", lw=1, ls="--")
    ax.plot(0, 0, marker="^", color="k", ms=10)
    for p in plans:
        if not p.geometry:
            continue
        fp = tf(np.array(p.geometry["footprint_floor_st_m"]))
        c = "#2e9e5b" if p.accepted else "#d64534"
        ax.fill(fp[:, 0], fp[:, 1], color=c, alpha=0.55)
        ax.plot(*np.vstack([fp, fp[:1]]).T, color=c, lw=2)
        ax.text(*fp.mean(0), p.request.get("label") or p.product["id"], ha="center", va="center", fontsize=7)
    corners = tf(np.array([[ext[0], ext[2]], [ext[1], ext[2]], [ext[1], ext[3]], [ext[0], ext[3]]]))
    ax.set_xlim(corners[:, 0].min(), corners[:, 0].max())
    ax.set_ylim(min(corners[:, 1].min(), -0.3), corners[:, 1].max())
    ax.set_xlabel("camera right (m)")
    ax.set_ylabel("camera forward (m)")
    ax.set_title(
        title or f"{scene.room_id}: free floor (beige), objects (orange), behind walls (grey), walls (blue)",
        fontsize=8,
    )
    ax.set_aspect("equal")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
