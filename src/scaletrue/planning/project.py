"""Product geometry in the camera frame and its projection into the image.

A product is placed by a `Pose`: footprint centre on the floor plus two horizontal unit
axes (x = width direction, z = depth direction, pointing from the back to the front).
Every part (box or cylinder) becomes a prism; its silhouette is the convex hull of its
projected vertices, and the product silhouette is the union over parts. Perspective
foreshortening is therefore exact for the modelled shape, not approximated by a 2D box.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from scaletrue.core.geometry import project
from scaletrue.planning.product import Part, Product

BOX_EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
# faces as (vertex indices, local outward normal in (x, z, up) coordinates)
BOX_FACES = [
    ((0, 1, 2, 3), (0, 0, -1)),  # bottom
    ((4, 5, 6, 7), (0, 0, 1)),  # top
    ((0, 1, 5, 4), (0, -1, 0)),  # back  (z = -d/2)
    ((2, 3, 7, 6), (0, 1, 0)),  # front (z = +d/2)
    ((1, 2, 6, 5), (1, 0, 0)),  # right (x = +w/2)
    ((3, 0, 4, 7), (-1, 0, 0)),  # left  (x = -w/2)
]


@dataclass
class Pose:
    center: np.ndarray  # footprint centre on the floor (camera frame, metres)
    x_axis: np.ndarray  # width direction (unit, horizontal)
    z_axis: np.ndarray  # depth direction, back -> front (unit, horizontal)
    up: np.ndarray

    def local_to_cam(self, xzu: np.ndarray) -> np.ndarray:
        xzu = np.atleast_2d(xzu)
        return self.center + xzu[:, :1] * self.x_axis + xzu[:, 1:2] * self.z_axis + xzu[:, 2:3] * self.up


def part_vertices(part: Part, pose: Pose, n_circle: int = 32) -> np.ndarray:
    """(2N, 3) camera-frame vertices: bottom ring then top ring."""
    if part.shape == "box":
        w, d = part.width_m / 2, part.depth_m / 2
        ring = np.array([[-w, -d], [w, -d], [w, d], [-w, d]])
    else:
        a = np.linspace(0, 2 * np.pi, n_circle, endpoint=False)
        ring = np.stack([part.width_m / 2 * np.cos(a), part.depth_m / 2 * np.sin(a)], 1)
    bot = np.c_[ring, np.full(len(ring), part.z0_m)]
    top = np.c_[ring, np.full(len(ring), part.z0_m + part.height_m)]
    return pose.local_to_cam(np.vstack([bot, top]))


def bbox_corners(product: Product, pose: Pose) -> np.ndarray:
    """8 corners of the overall bounding box (W x D x H): 0-3 bottom, 4-7 top,
    order back-left, back-right, front-right, front-left."""
    w, d, h = product.width_m / 2, product.depth_m / 2, product.height_m
    ring = np.array([[-w, -d], [w, -d], [w, d], [-w, d]])
    return pose.local_to_cam(np.vstack([np.c_[ring, np.zeros(4)], np.c_[ring, np.full(4, h)]]))


def footprint(product: Product, pose: Pose) -> np.ndarray:
    return bbox_corners(product, pose)[:4]


def _part_depth(part: Part, pose: Pose, K: np.ndarray, pix: np.ndarray) -> np.ndarray:
    """Per-pixel z-depth of the part surface seen through pixels `pix` (N,2) by ray-box
    (slab) intersection in the part's local frame. Cylinders use their bounding box, which
    is accurate enough for an occlusion test. Misses return +inf."""
    R = np.stack([pose.x_axis, pose.z_axis, pose.up], 1)  # local -> camera
    c = pose.center + part.z0_m * pose.up
    rays = np.c_[(pix[:, 0] - K[0, 2]) / K[0, 0], (pix[:, 1] - K[1, 2]) / K[1, 1], np.ones(len(pix))]
    o = R.T @ (-c)
    d = rays @ R  # = (R^T r) per row
    lo = np.array([-part.width_m / 2, -part.depth_m / 2, 0.0])
    hi = np.array([part.width_m / 2, part.depth_m / 2, part.height_m])
    with np.errstate(divide="ignore", invalid="ignore"):
        t1, t2 = (lo - o) / d, (hi - o) / d
    tn = np.nanmax(np.minimum(t1, t2), 1)
    tf = np.nanmin(np.maximum(t1, t2), 1)
    hit = (tn <= tf) & (tf > 0)
    return np.where(hit, np.maximum(tn, 0), np.inf)  # rays have z = 1, so t is z-depth


def silhouette(product: Product, pose: Pose, K: np.ndarray, size: tuple[int, int]) -> dict:
    """Union-of-hulls mask, per-pixel product depth (for occlusion) and projected vertices.
    size = (W, H)."""
    W, H = size
    mask = np.zeros((H, W), bool)
    depth = np.full((H, W), np.inf, np.float32)
    all_uv = []
    behind = False
    for part in product.parts:
        X = part_vertices(part, pose)
        if np.any(X[:, 2] < 0.05):
            behind = True
            continue
        uv = project(X, K)
        all_uv.append(uv)
        hull = cv2.convexHull(np.round(uv).astype(np.int32))
        pm = np.zeros((H, W), np.uint8)
        cv2.fillConvexPoly(pm, hull, 1, lineType=cv2.LINE_8)
        pm = pm.astype(bool)
        vs, us = np.nonzero(pm)
        z = _part_depth(part, pose, K, np.c_[us, vs].astype(float))
        z = np.where(np.isfinite(z), z, X[:, 2].min())  # hull edge pixels that just miss
        depth[vs, us] = np.minimum(depth[vs, us], z)
        mask |= pm
    uv = np.vstack(all_uv) if all_uv else np.zeros((0, 2))
    return {"mask": mask, "depth": depth, "uv": uv, "behind_camera": behind}


def hidden_edges(corners: np.ndarray, pose: Pose) -> list[bool]:
    """Per BOX_EDGES entry: True if both adjacent faces face away from the camera."""
    back = []
    for idx, (nx, nz, nu) in BOX_FACES:
        n = nx * pose.x_axis + nz * pose.z_axis + nu * pose.up
        c = corners[list(idx)].mean(0)
        back.append(n @ c > 0)  # camera at origin: visible if n . (c - 0) < 0
    out = []
    for a, b in BOX_EDGES:
        faces = [i for i, (idx, _) in enumerate(BOX_FACES) if a in idx and b in idx]
        out.append(all(back[i] for i in faces))
    return out


def vertical_extent_px(product: Product, pose: Pose, K: np.ndarray) -> dict:
    """Projected floor-to-top segment through the footprint centre: the 'target height'
    in pixels the generated object should match at this position."""
    base = pose.center
    top = pose.center + product.height_m * pose.up
    pb, pt = project(np.stack([base, top]), K)
    return {"base_px": pb.tolist(), "top_px": pt.tolist(), "height_px": float(np.linalg.norm(pt - pb))}


def shadow_region(
    product: Product,
    pose: Pose,
    K: np.ndarray,
    size: tuple[int, int],
    shadow_azimuth_deg: float | None,
    floor_right: np.ndarray,
    floor_fwd: np.ndarray,
    hard: bool,
    elevation_deg: float = 40.0,
    contact_margin_m: float = 0.12,
) -> np.ndarray:
    """Floor region where the product's shadow is expected (included in the edit mask so
    the editor may paint it). Soft light: a contact-shadow band around the footprint.
    Hard light: plus the footprint swept along the shadow direction (assumed sun
    elevation, stated in the plan)."""
    W, H = size
    w = product.width_m / 2 + contact_margin_m
    d = product.depth_m / 2 + contact_margin_m
    ring = np.array([[-w, -d], [w, -d], [w, d], [-w, d]])
    pts = [pose.local_to_cam(np.c_[ring, np.zeros(4)])]
    if hard and shadow_azimuth_deg is not None:
        a = np.radians(shadow_azimuth_deg)
        sdir = np.cos(a) * floor_fwd + np.sin(a) * floor_right
        length = min(product.height_m / np.tan(np.radians(elevation_deg)), 3.0)
        pts.append(pts[0] + length * sdir)
    P = np.vstack(pts)
    P = P[P[:, 2] > 0.05]
    m = np.zeros((H, W), np.uint8)
    if len(P) >= 3:
        cv2.fillConvexPoly(m, cv2.convexHull(np.round(project(P, K)).astype(np.int32)), 1)
    return m.astype(bool)
