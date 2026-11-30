"""Top-down free-space map of the visible floor, in metres.

Floor coordinates (s, t) run along the room's Manhattan axes (d1, d2) from the point on
the floor below the camera. Each grid cell centre is projected into the image and
classified by the semantic label it lands on:

  FREE      the floor itself is visible there
  OCCUPIED  furniture / any non-floor object is seen there (it stands on, or hides, it)
  OUTSIDE   a wall, door or window is seen there: the cell lies behind a wall
  UNKNOWN   outside the image or not visible

Placements must sit on FREE cells only. Walls are the FREE/OUTSIDE boundaries, fitted as
axis-aligned lines so that 'against the wall' products can be snapped to them.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from scaletrue.core.geometry import backproject, project, ray_floor

FREE, OCCUPIED, OUTSIDE, UNKNOWN = 0, 1, 2, 3
STATUS_NAMES = {
    FREE: "free floor",
    OCCUPIED: "furniture/object",
    OUTSIDE: "behind a wall",
    UNKNOWN: "not visible",
}


@dataclass
class Wall:
    axis: str  # "s" -> wall is the line s = offset (runs along t); "t" -> t = offset
    offset: float  # metres, position of the wall surface
    lo: float  # extent along the wall
    hi: float
    room_side: int  # +1 if the free floor is at larger coordinate than the wall, else -1
    support_m: float  # length of boundary that supports this wall


@dataclass
class FloorMap:
    s0: float
    t0: float
    cell: float
    grid: np.ndarray  # (n_t, n_s) uint8 status
    walls: list[Wall] = field(default_factory=list)

    def index(self, st: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        st = np.atleast_2d(st)
        j = np.floor((st[:, 0] - self.s0) / self.cell).astype(int)
        i = np.floor((st[:, 1] - self.t0) / self.cell).astype(int)
        return i, j

    def centers(self) -> tuple[np.ndarray, np.ndarray]:
        nt, ns = self.grid.shape
        s = self.s0 + (np.arange(ns) + 0.5) * self.cell
        t = self.t0 + (np.arange(nt) + 0.5) * self.cell
        return np.meshgrid(s, t)

    def polygon_status(self, poly_st: np.ndarray, erode_m: float = 0.0) -> dict:
        """Status counts of the cells covered by a convex polygon (floor coords).

        erode_m shrinks the polygon (each edge moved inwards), which makes the check
        robust to label noise at object and wall boundaries."""
        poly = np.asarray(poly_st, float)
        if erode_m > 0:
            poly = offset_convex(poly, -erode_m)
        # grid index space: cell (i, j) has its centre at integer (j, i)
        pix = np.stack(
            [(poly[:, 0] - self.s0) / self.cell - 0.5, (poly[:, 1] - self.t0) / self.cell - 0.5], 1
        )
        m = np.zeros(self.grid.shape, np.uint8)
        cv2.fillConvexPoly(m, np.round(pix * 16).astype(np.int32), 1, shift=4)
        nt, ns = self.grid.shape
        inside = m.astype(bool)
        off_map = bool(
            pix[:, 0].min() < 0 or pix[:, 1].min() < 0 or pix[:, 0].max() > ns - 1 or pix[:, 1].max() > nt - 1
        )
        counts = {name: int((self.grid[inside] == k).sum()) for k, name in STATUS_NAMES.items()}
        return {"cells": int(inside.sum()), "counts": counts, "off_map": off_map}


def offset_convex(poly: np.ndarray, d: float) -> np.ndarray:
    """Offset a convex polygon's edges by d (d < 0 shrinks). Vertices in any order."""
    c = poly.mean(0)
    ang = np.arctan2(poly[:, 1] - c[1], poly[:, 0] - c[0])
    P = poly[np.argsort(ang)]  # counter-clockwise
    n = len(P)
    lines = []
    for k in range(n):
        a, b = P[k], P[(k + 1) % n]
        e = b - a
        nrm = np.array([e[1], -e[0]]) / np.linalg.norm(e)  # outward for CCW
        lines.append((nrm, nrm @ a + d))
    out = []
    for k in range(n):
        (n1, c1), (n2, c2) = lines[k - 1], lines[k]
        A = np.stack([n1, n2])
        out.append(np.linalg.solve(A, [c1, c2]))
    out = np.array(out)
    if d < 0 and np.any(np.isnan(out)):
        return c[None].repeat(n, 0)
    return out


def build_floor_map(
    K: np.ndarray,
    up: np.ndarray,
    h: float,
    d1: np.ndarray,
    d2: np.ndarray,
    groups: dict[str, np.ndarray],
    cell: float = 0.02,
    max_range: float = 12.0,
    min_wall_len: float = 0.4,
) -> FloorMap:
    H, W = groups["floor"].shape
    O = -h * up
    # extent from back-projected floor pixels
    vs, us = np.nonzero(groups["floor"])
    sel = np.linspace(0, len(us) - 1, min(len(us), 50000)).astype(int)
    Xf = ray_floor(backproject(np.c_[us[sel], vs[sel]].astype(float), K), up, h)
    ok = np.all(np.isfinite(Xf), 1) & (np.linalg.norm(Xf, axis=1) < max_range)
    st = np.stack([(Xf[ok] - O) @ d1, (Xf[ok] - O) @ d2], 1)
    lo = np.percentile(st, 0.2, axis=0) - 1.0
    hi = np.percentile(st, 99.8, axis=0) + 1.0
    s0, t0 = float(lo[0]), float(lo[1])
    ns = int(np.ceil((hi[0] - lo[0]) / cell))
    nt = int(np.ceil((hi[1] - lo[1]) / cell))
    fm = FloorMap(s0, t0, cell, np.full((nt, ns), UNKNOWN, np.uint8))

    S, T = fm.centers()
    X = O + S[..., None] * d1 + T[..., None] * d2
    uv = project(X.reshape(-1, 3), K).reshape(nt, ns, 2)
    z = X[..., 2]
    vis = (z > 0.1) & np.all(np.isfinite(uv), -1)
    vis &= (uv[..., 0] >= 0) & (uv[..., 0] <= W - 1) & (uv[..., 1] >= 0) & (uv[..., 1] <= H - 1)
    uv = np.nan_to_num(uv, nan=-1.0, posinf=-1.0, neginf=-1.0)
    ui = np.clip(np.round(uv[..., 0]), 0, W - 1).astype(int)
    vi = np.clip(np.round(uv[..., 1]), 0, H - 1).astype(int)
    floor = groups["floor"][vi, ui]
    wallish = (
        groups["wall"] | groups["door"] | groups["window"] | groups.get("curtain", groups["wall"] & False)
    )[vi, ui]
    ceiling = groups["ceiling"][vi, ui]
    g = np.full((nt, ns), UNKNOWN, np.uint8)
    g[vis & floor] = FREE
    g[vis & wallish] = OUTSIDE
    g[vis & ~floor & ~wallish & ~ceiling] = OCCUPIED
    # remove isolated label noise: tiny FREE specks and tiny holes in FREE regions
    free = (g == FREE).astype(np.uint8)
    free = cv2.morphologyEx(free, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    g[(g == FREE) & (free == 0)] = OCCUPIED
    fm.grid = g
    fm.walls = detect_walls(fm, min_wall_len)
    return fm


def detect_walls(
    fm: FloorMap,
    min_len: float = 0.4,
    max_gap: float = 0.3,
    reach_m: float = 0.12,
    merge_offset_m: float = 0.10,
    merge_gap_m: float = 1.5,
) -> list[Wall]:
    """Axis-aligned wall lines from FREE -> OUTSIDE transitions.

    A transition may pass through up to `reach_m` of non-floor cells (baseboards, floor
    vents, door thresholds, label noise) before reaching OUTSIDE; the wall surface is put
    at the first OUTSIDE cell. Collinear segments (same side, offsets within
    `merge_offset_m`, gaps below `merge_gap_m`) are merged: a wall interrupted by a vent
    or a piece of furniture is still one wall."""
    g = fm.grid
    walls: list[Wall] = []
    S, T = fm.centers()
    reach = max(1, int(round(reach_m / fm.cell)))
    for axis in ("s", "t"):
        ax = 1 if axis == "s" else 0
        for side in (+1, -1):
            blocked = np.zeros(g.shape, bool)  # a FREE or OUTSIDE cell seen before step k
            found = np.zeros(g.shape, bool)
            coord_all, along_all = [], []
            for k in range(1, reach + 1):
                nb = np.roll(g, -side * k, axis=ax)
                if axis == "s":
                    valid = (np.arange(g.shape[1]) + side * k >= 0) & (
                        np.arange(g.shape[1]) + side * k < g.shape[1]
                    )
                    valid = np.broadcast_to(valid[None, :], g.shape)
                else:
                    valid = (np.arange(g.shape[0]) + side * k >= 0) & (
                        np.arange(g.shape[0]) + side * k < g.shape[0]
                    )
                    valid = np.broadcast_to(valid[:, None], g.shape)
                hit = (g == FREE) & (nb == OUTSIDE) & ~blocked & ~found & valid
                if hit.any():
                    off = side * (k - 0.5) * fm.cell
                    if axis == "s":
                        coord_all.append(S[hit] + off)
                        along_all.append(T[hit])
                    else:
                        coord_all.append(T[hit] + off)
                        along_all.append(S[hit])
                found |= hit
                blocked |= (nb == FREE) | (nb == OUTSIDE)
            if not coord_all:
                continue
            coord, along = np.concatenate(coord_all), np.concatenate(along_all)
            bins = np.arange(coord.min() - fm.cell, coord.max() + 2 * fm.cell, fm.cell)
            hist, edges = np.histogram(coord, bins)
            used = np.zeros(len(coord), bool)
            for kk in np.argsort(-hist):
                if hist[kk] * fm.cell < min_len / 4:
                    break
                c = 0.5 * (edges[kk] + edges[kk + 1])
                sel = (np.abs(coord - c) <= 1.5 * fm.cell) & ~used
                if sel.sum() * fm.cell < min_len / 4:
                    continue
                used |= sel
                a = np.sort(along[sel])
                cuts = np.nonzero(np.diff(a) > max_gap)[0]
                for run in np.split(a, cuts + 1):
                    walls.append(
                        Wall(
                            axis=axis,
                            offset=float(np.median(coord[sel])),
                            lo=float(run[0] - fm.cell / 2),
                            hi=float(run[-1] + fm.cell / 2),
                            room_side=-side,
                            support_m=float(len(run) * fm.cell),
                        )
                    )
    # merge collinear pieces, strongest first
    merged: list[Wall] = []
    for w in sorted(walls, key=lambda w: -w.support_m):
        dup = next(
            (
                m
                for m in merged
                if m.axis == w.axis
                and m.room_side == w.room_side
                and abs(m.offset - w.offset) < merge_offset_m
                and w.lo < m.hi + merge_gap_m
                and w.hi > m.lo - merge_gap_m
            ),
            None,
        )
        if dup:
            tot = dup.support_m + w.support_m
            dup.offset = (dup.offset * dup.support_m + w.offset * w.support_m) / tot
            dup.lo, dup.hi = min(dup.lo, w.lo), max(dup.hi, w.hi)
            dup.support_m = tot
        else:
            merged.append(w)
    return [w for w in merged if w.support_m >= min_len]
