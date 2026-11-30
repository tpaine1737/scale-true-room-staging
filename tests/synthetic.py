"""Synthetic rooms with known camera for exact-recovery tests."""

from __future__ import annotations

import numpy as np

from scaletrue.core.geometry import K_matrix, camera_rotation, project
from scaletrue.scene.vanishing import Segments


def make_room_segments(
    W=1536,
    H=1024,
    hfov=80.0,
    pitch=-10.0,
    roll=1.0,
    room_yaw=25.0,
    cam_h=1.4,
    n_clutter=60,
    noise_px=0.4,
    seed=0,
    cy_offset=0.0,
):
    """Project the edges of a box-shaped room plus wall/floor details.

    World frame: x right, y down, z forward. Camera at origin, floor at y = cam_h.
    """
    rng = np.random.default_rng(seed)
    f = (W / 2) / np.tan(np.radians(hfov) / 2)
    K = K_matrix(f, W / 2, H / 2 + cy_offset)
    R_wc = camera_rotation(0.0, pitch, roll)
    a = np.radians(room_yaw)
    ex = np.array([np.cos(a), 0, -np.sin(a)])  # room axis 1 (horizontal)
    ez = np.array([np.sin(a), 0, np.cos(a)])  # room axis 2 (horizontal)
    ey = np.array([0, 1.0, 0])  # down
    ceil = cam_h - 2.5
    xs, zs = (-2.5, 3.0), (-1.0, 5.0)

    def P(x, y, z):
        return x * ex + y * ey + z * ez

    segs3d = []
    corners = [(x, z) for x in xs for z in zs]
    for x, z in corners:  # vertical wall corners
        segs3d.append((P(x, cam_h, z), P(x, ceil, z)))
    for y in (cam_h, ceil):  # floor and ceiling outlines
        segs3d += [
            (P(xs[0], y, zs[1]), P(xs[1], y, zs[1])),
            (P(xs[0], y, zs[0]), P(xs[0], y, zs[1])),
            (P(xs[1], y, zs[0]), P(xs[1], y, zs[1])),
        ]
    for _ in range(40):  # vertical details on the back and side walls (door frames, ...)
        z = zs[1]
        x = rng.uniform(*xs)
        y0, y1 = sorted(rng.uniform(ceil, cam_h, 2))
        segs3d.append((P(x, y0, z), P(x, y1, z)))
        zz = rng.uniform(*zs)
        segs3d.append((P(xs[1], y0, zz), P(xs[1], y1, zz)))
    for _ in range(40):  # horizontal details along both axes
        y = rng.uniform(ceil, cam_h)
        x0, x1 = sorted(rng.uniform(*xs, 2))
        segs3d.append((P(x0, y, zs[1]), P(x1, y, zs[1])))
        z0, z1 = sorted(rng.uniform(*zs, 2))
        segs3d.append((P(xs[1], y, z0), P(xs[1], y, z1)))
    for k in np.linspace(xs[0], xs[1], 18):  # floorboards along axis 2
        segs3d.append((P(k, cam_h, zs[0]), P(k, cam_h, zs[1])))

    p1s, p2s = [], []
    for A, B in segs3d:
        t = np.linspace(0, 1, 200)[:, None]
        Xw = A + t * (B - A)
        Xc = Xw @ R_wc  # = (R_wc^T Xw^T)^T
        ok = Xc[:, 2] > 0.2
        uv = project(Xc, K)
        ok &= (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
        if ok.sum() < 10:
            continue
        idx = np.where(ok)[0]
        q1, q2 = uv[idx[0]], uv[idx[-1]]
        if np.linalg.norm(q2 - q1) < 25:
            continue
        p1s.append(q1 + rng.normal(0, noise_px, 2))
        p2s.append(q2 + rng.normal(0, noise_px, 2))
    for _ in range(n_clutter):  # random clutter segments
        q1 = rng.uniform([0, 0], [W, H])
        ang = rng.uniform(0, np.pi)
        q2 = q1 + rng.uniform(25, 120) * np.array([np.cos(ang), np.sin(ang)])
        p1s.append(q1)
        p2s.append(q2)
    seg = Segments(np.array(p1s), np.array(p2s))
    up_true = R_wc.T @ np.array([0, -1.0, 0])
    return seg, dict(K=K, f=f, R_wc=R_wc, up=up_true, cam_h=cam_h, pitch=pitch, roll=roll)


def make_synthetic_scene(
    W=768,
    H=512,
    hfov=80.0,
    pitch=-12.0,
    roll=0.5,
    room_yaw=20.0,
    cam_h=1.4,
    room_s=(-2.5, 3.0),
    room_t=(-1.0, 5.0),
    obstacle=((-1.6, -1.0), (2.0, 2.6), 0.3),
    door=((-2.3, -1.45), 2.03),
):
    """Ray-cast a box room into a fully labelled Scene with exact geometry.

    Room coordinates: s along axis ex, t along axis ez (both horizontal), camera above
    (s, t) = (0, 0). Labels: floor, wall, ceiling, door (on the back wall t = room_t[1]),
    furniture (an axis-aligned obstacle box)."""
    from scaletrue.scene.load import Scene

    f = (W / 2) / np.tan(np.radians(hfov) / 2)
    K = K_matrix(f, W / 2, H / 2)
    R = camera_rotation(0.0, pitch, roll)
    a = np.radians(room_yaw)
    ex = np.array([np.cos(a), 0, -np.sin(a)])
    ez = np.array([np.sin(a), 0, np.cos(a)])
    uu, vv = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    dc = np.stack([(uu - W / 2) / f, (vv - H / 2) / f, np.ones_like(uu)], -1)  # z = 1
    dw = dc @ R.T
    ds, dt, dy = dw @ ex, dw @ ez, dw[..., 1]
    inf = np.full(uu.shape, np.inf)
    lam = {}
    with np.errstate(divide="ignore", invalid="ignore"):
        lam["floor"] = np.where(dy > 0, cam_h / dy, inf)
        lam["ceiling"] = np.where(dy < 0, (cam_h - 2.5) / dy, inf)
        for name, (num, den) in {
            "ws0": (room_s[0], ds),
            "ws1": (room_s[1], ds),
            "wt0": (room_t[0], dt),
            "wt1": (room_t[1], dt),
        }.items():
            lam[name] = np.where(num / den > 0, num / den, inf)
        # obstacle slab test (s, t, y)
        (s0, s1), (t0, t1), oh = obstacle
        lo = np.stack(
            [
                np.minimum(s0 / ds, s1 / ds),
                np.minimum(t0 / dt, t1 / dt),
                np.minimum((cam_h - oh) / dy, cam_h / dy),
            ]
        )
        hi = np.stack(
            [
                np.maximum(s0 / ds, s1 / ds),
                np.maximum(t0 / dt, t1 / dt),
                np.maximum((cam_h - oh) / dy, cam_h / dy),
            ]
        )
        tn, tf = np.nanmax(lo, 0), np.nanmin(hi, 0)
        lam["furniture"] = np.where((tn <= tf) & (tn > 0), tn, inf)
    names = list(lam)
    stack = np.stack([lam[n] for n in names])
    k = np.argmin(stack, 0)
    depth = np.min(stack, 0).astype(np.float32)
    lab = np.array(names)[k]
    hit_s, hit_y = ds * depth, dy * depth
    wall = np.isin(lab, ["ws0", "ws1", "wt0", "wt1"])
    is_door = (lab == "wt1") & (hit_s > door[0][0]) & (hit_s < door[0][1]) & (hit_y > cam_h - door[1])
    false = np.zeros((H, W), bool)
    groups = {
        "floor": lab == "floor",
        "wall": wall & ~is_door,
        "ceiling": lab == "ceiling",
        "door": is_door,
        "window": false.copy(),
        "curtain": false.copy(),
        "person": false.copy(),
        "furniture": lab == "furniture",
    }
    up = R.T @ np.array([0, -1.0, 0])
    scene = Scene(
        room_id="synthetic",
        rgb=np.full((H, W, 3), 128, np.uint8),
        K=K,
        up=up,
        d1=R.T @ ex,
        d2=R.T @ ez,
        h=cam_h,
        h_sigma=0.0,
        samples=[],
        groups=groups,
        depth=depth,
        light={"shadow_azimuth_deg": None, "hard_shadows": False},
    )
    truth = dict(room_s=room_s, room_t=room_t, obstacle=obstacle, door=door, R=R, ex=ex, ez=ez)
    return scene, truth
