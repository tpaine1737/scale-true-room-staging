"""Overlays that make the scene measurement checkable by eye."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from scaletrue.core.draw import (
    arrow,
    blend_mask,
    colorize_depth,
    draw_polyline_3d,
    hstack_pad,
    text_box,
    vstack_pad,
)
from scaletrue.core.geometry import backproject, project, ray_floor
from scaletrue.core.io import save_rgb
from scaletrue.scene.light import _floor_frame
from scaletrue.scene.vanishing import horizon_line

FAMILY_COLORS = {0: (230, 60, 60), 1: (60, 200, 90), 2: (70, 130, 255), -1: (150, 150, 150)}
GROUP_COLORS = {
    "floor": (255, 170, 40),
    "wall": (90, 160, 255),
    "ceiling": (190, 120, 255),
    "door": (255, 60, 60),
    "window": (60, 230, 230),
    "curtain": (120, 230, 160),
    "furniture": (255, 230, 60),
    "person": (255, 0, 255),
}


def _dim(img: np.ndarray, k: float = 0.55) -> np.ndarray:
    return (img.astype(np.float32) * k + 255 * (1 - k) * 0.15).astype(np.uint8)


def overlay_lines(rgb, scene, seg, family) -> np.ndarray:
    out = _dim(rgb)
    for i in range(len(seg)):
        c = FAMILY_COLORS[int(family[i])]
        th = 1 if family[i] == -1 else 2
        cv2.line(
            out,
            tuple(np.round(seg.p1[i]).astype(int)),
            tuple(np.round(seg.p2[i]).astype(int)),
            c,
            th,
            cv2.LINE_AA,
        )
    K = np.array(scene["camera"]["K"])
    up = np.array(scene["camera"]["up"])
    l = horizon_line(K, up)
    _H, W = rgb.shape[:2]
    if abs(l[1]) > 1e-9:
        y0, y1 = -l[2] / l[1], -(l[2] + l[0] * W) / l[1]
        cv2.line(out, (0, int(round(y0))), (W, int(round(y1))), (255, 220, 0), 2, cv2.LINE_AA)
    c = scene["camera"]
    txt = (
        f"f = {c['f_px']:.0f} +- {c['f_sigma_px']:.0f} px  (HFOV {c['hfov_deg']:.1f} deg, {c['f_source']})\n"
        f"pitch {c['pitch_deg']:+.2f} deg   roll {c['roll_deg']:+.2f} deg\n"
        f"red: vertical   green/blue: horizontal families   yellow: horizon"
    )
    g = scene.get("ground_truth_check")
    if g:
        txt += (
            f"\nground truth: HFOV {g['hfov_true_deg']:.1f}, pitch {g['pitch_true_deg']:+.2f}, "
            f"roll {g['roll_true_deg']:+.2f}"
        )
    return text_box(out, (12, 12), txt, size=20)


def overlay_segmentation(rgb, groups) -> np.ndarray:
    out = rgb.copy()
    for g, col in GROUP_COLORS.items():
        if g in groups and groups[g].any():
            out = blend_mask(out, groups[g], col, 0.5)
    present = [g for g in GROUP_COLORS if g in groups and groups[g].mean() > 0.001]
    return text_box(out, (12, 12), "segmentation (Mask2Former ADE20K): " + ", ".join(present), size=20)


def overlay_depth(depth, scene) -> np.ndarray:
    out = colorize_depth(depth)
    dc = scene["scale"]["metric_depth_check"]
    txt = (
        f"metric depth (Depth Anything V2 indoor): {np.percentile(depth, 1):.2f} - "
        f"{np.percentile(depth, 99):.2f} m\n"
        f"floor plane from depth vs vanishing points: {dc['angle_to_vp_up_deg']:.1f} deg apart\n"
        f"camera height implied by depth: {dc['h_along_vp_up_m']:.2f} m"
    )
    return text_box(out, (12, 12), txt, size=20)


def overlay_metric(rgb, scene, groups) -> np.ndarray:
    _H, _W = rgb.shape[:2]
    K = np.array(scene["camera"]["K"])
    up = np.array(scene["camera"]["up"])
    d1 = np.array(scene["camera"]["manhattan_d1"])
    d2 = np.array(scene["camera"]["manhattan_d2"])
    h = scene["floor_plane"]["camera_height_m"]
    hs = scene["floor_plane"]["camera_height_sigma_m"]
    out = rgb.copy()
    # 50 cm floor grid aligned with the room axes, drawn only on floor pixels
    layer = np.zeros_like(out)
    O = -h * up
    span = np.linspace(-12, 12, 600)
    for k in np.arange(-12, 12.01, 0.5):
        draw_polyline_3d(layer, O + k * d1 + span[:, None] * d2, K, (255, 255, 255), 2)
        draw_polyline_3d(layer, O + k * d2 + span[:, None] * d1, K, (255, 255, 255), 2)
    fm = cv2.dilate(groups["floor"].astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    lm = (layer.sum(-1) > 0) & fm
    out[lm] = (0.35 * out[lm] + 0.65 * np.array([255, 255, 255])).astype(np.uint8)

    # 1 m vertical poles at a few floor points
    vs, us = np.nonzero(cv2.erode(groups["floor"].astype(np.uint8), np.ones((25, 25), np.uint8)))
    poles = []
    if len(us):
        order = np.argsort(us)
        for q in (0.15, 0.5, 0.85):
            i = order[int(q * (len(order) - 1))]
            sel = np.abs(us - us[i]) < 10
            v = np.percentile(vs[sel], 30)
            Xb = ray_floor(backproject(np.array([[us[i], v]], float), K), up, h)[0]
            if np.all(np.isfinite(Xb)):
                pb, pt = project(np.stack([Xb, Xb + 1.0 * up]), K)
                cv2.line(
                    out,
                    tuple(np.round(pb).astype(int)),
                    tuple(np.round(pt).astype(int)),
                    (255, 220, 0),
                    5,
                    cv2.LINE_AA,
                )
                cv2.circle(out, tuple(np.round(pb).astype(int)), 6, (255, 220, 0), -1, cv2.LINE_AA)
                poles.append(pt)
    # door / wall measurements
    for ref in scene["scale"]["references"]:
        col = (255, 80, 80) if ref["kind"] == "door" else (200, 120, 255)
        for pb, pt in ref["lines"]:
            cv2.line(
                out, tuple(np.round(pb).astype(int)), tuple(np.round(pt).astype(int)), col, 1, cv2.LINE_AA
            )
        pb, pt = np.array(ref["bottom_px"]), np.array(ref["top_px"])
        cv2.line(out, tuple(np.round(pb).astype(int)), tuple(np.round(pt).astype(int)), col, 4, cv2.LINE_AA)
    # light: shadow direction arrow on the floor
    li = scene["light"]
    if li["shadow_azimuth_deg"] is not None and len(us):
        right, fwd = _floor_frame(up)
        a = np.radians(li["shadow_azimuth_deg"])
        sdir = np.cos(a) * fwd + np.sin(a) * right
        cu, cv = np.median(us), np.percentile(vs, 25)
        X0 = ray_floor(backproject(np.array([[cu, cv]], float), K), up, h)[0]
        if np.all(np.isfinite(X0)):
            p0, p1 = project(np.stack([X0, X0 + 0.6 * sdir]), K)
            if np.all(np.isfinite(p1)):
                arrow(out, p0, p1, (40, 40, 40), 7)
                arrow(out, p0, p1, (255, 255, 255), 3)
    for pt in poles:
        out = text_box(out, (pt[0] + 6, pt[1] - 4), "1 m", size=18, anchor="ld")
    sizes = scene["scale"]["measured_sizes_with_fused_scale_cm"]
    loo = {e["held_out"]: e for e in scene["scale"]["fused"]["leave_one_out"]}
    for ref in scene["scale"]["references"]:
        lab = ref["label"] if ref["kind"] == "door" else "wall_height"
        e = loo.get(lab)
        t = f"{lab}: {sizes[lab]:.0f} cm"
        if e and e.get("predicted_size_m"):
            t += f"\n(from other sources: {100 * e['predicted_size_m']:.0f} cm)"
        pt = np.array(ref["top_px"])
        out = text_box(out, (pt[0] + 8, pt[1] + 8), t, size=17)
    fz = scene["scale"]["fused"]
    txt = (
        f"camera height {h:.2f} +- {hs:.2f} m  (fused from {len(fz['used'])} sources, "
        f"{'consistent' if fz['consistent'] else 'INCONSISTENT'}, p={fz['p_value']:.2f})\n"
        f"white grid: 50 cm on the floor   yellow poles: 1 m   arrow: expected shadow direction"
    )
    return text_box(out, (12, 12), txt, size=20)


def render_overlays(rgb, scene, seg, family, depth, groups, out_dir: Path) -> None:
    a = overlay_lines(rgb, scene, seg, family)
    b = overlay_depth(depth, scene)
    c = overlay_segmentation(rgb, groups)
    d = overlay_metric(rgb, scene, groups)
    save_rgb(a, out_dir / "overlay_camera.jpg")
    save_rgb(b, out_dir / "overlay_depth.jpg")
    save_rgb(c, out_dir / "overlay_segmentation.jpg")
    save_rgb(d, out_dir / "overlay_metric.jpg")
    half = lambda x: cv2.resize(x, (x.shape[1] // 2, x.shape[0] // 2), interpolation=cv2.INTER_AREA)
    grid = vstack_pad([hstack_pad([half(a), half(b)]), hstack_pad([half(c), half(d)])])
    save_rgb(grid, out_dir / "summary.jpg", quality=90)
