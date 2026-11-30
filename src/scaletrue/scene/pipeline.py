"""Scene measurement: one room photo in, one scene.json (camera, floor, scale, light) out.

No generative model is involved. Every number written here is either measured from the
image or an explicitly named prior (door height, ceiling height, FOV prior).
"""

from __future__ import annotations

import time
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from scaletrue.core.geometry import pitch_roll_from_up
from scaletrue.core.io import REPO_ROOT, dump_json, file_sha256, load_rgb, load_yaml
from scaletrue.scene import models
from scaletrue.scene.light import estimate_light
from scaletrue.scene.references import measure_doors, measure_wall_height
from scaletrue.scene.scale import fuse, source_from_depth, source_from_reference
from scaletrue.scene.vanishing import detect_segments, estimate_camera

DEFAULT_CFG = REPO_ROOT / "configs" / "pipeline.yaml"


def measure_scene(
    room_dir: str | Path, out_dir: str | Path | None = None, cfg_path: str | Path = DEFAULT_CFG
) -> dict:
    t0 = time.time()
    room_dir = Path(room_dir).resolve()
    room = load_yaml(room_dir / "room.yaml")
    cfg = load_yaml(cfg_path)["scene"]
    room_id = room["room_id"]
    out_dir = Path(out_dir or REPO_ROOT / "runs" / "scene" / room_id)
    out_dir.mkdir(parents=True, exist_ok=True)
    rgb = load_rgb(room_dir / "image.jpg")
    H, W = rgb.shape[:2]

    # --- perception models ---------------------------------------------------------------
    depth = models.metric_depth(rgb)
    labels = models.semantic_labels(rgb)
    groups = models.group_masks(labels)

    # --- camera from vanishing points (rigid structure only) -----------------------------
    # Line filtering was benchmarked on 28 ground-truth views (runs/camera_benchmark):
    # keeping all segments beat removing curtains / window interiors, so only people are
    # removed (they should not appear in inputs at all).
    seg_all = detect_segments(rgb, cfg["lsd_min_len_frac"])
    person = cv2.dilate(groups["person"].astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    mid = np.round(seg_all.mid).astype(int)
    mid[:, 0] = np.clip(mid[:, 0], 0, W - 1)
    mid[:, 1] = np.clip(mid[:, 1], 0, H - 1)
    excluded = person[mid[:, 1], mid[:, 0]]
    seg = seg_all.subset(~excluded)
    pr = cfg["fov_prior_deg"]
    cam = estimate_camera(
        seg,
        (W, H),
        prior_hfov_deg=(pr["mean"], pr["sigma"]),
        sigma_deg=cfg["vp_sigma_deg"],
        n_boot=cfg["vp_bootstrap"],
        f_sigma_floor_rel=cfg["vp_f_sigma_floor_rel"],
        level_pitch_deg=cfg["level_pitch_deg"],
    )
    cam.diagnostics["segments_excluded_person"] = int(excluded.sum())
    K = cam.K
    up = cam.up
    pitch, roll = pitch_roll_from_up(up)

    # --- references ----------------------------------------------------------------------
    priors = room.get("priors", {})
    refine = None
    if cfg.get("door_refine_sam", True):
        refine = lambda box, pt: models.sam_box_mask(rgb, box, [pt])
    doors, door_rejects = measure_doors(
        groups["door"], groups["floor"], K, up, cam.vp_vertical, refine=refine, cam_samples=cam.samples
    )
    wall, wall_log = measure_wall_height(groups, K, up, cam.vp_vertical, cam_samples=cam.samples)

    sources = []
    if "door_height_cm" in priors:
        p = priors["door_height_cm"]
        for d in doors:
            sources.append(
                source_from_reference(
                    d.label, d.ratio, d.ratio_sigma, p["mean"] / 100, p["sigma"] / 100, p.get("note", "")
                )
            )
    if wall is not None and "ceiling_height_cm" in priors:
        p = priors["ceiling_height_cm"]
        sources.append(
            source_from_reference(
                "wall_height",
                wall.ratio,
                wall.ratio_sigma,
                p["mean"] / 100,
                p["sigma"] / 100,
                p.get("note", ""),
            )
        )
    depth_src, depth_diag = source_from_depth(
        depth,
        groups["floor"],
        K,
        up,
        rel_sigma=cfg["metric_depth_rel_sigma"],
        canonical_hfov_deg=cfg["metric_depth_canonical_hfov_deg"],
        f_rel_sigma=cam.f_sigma / cam.f,
    )
    sources.append(depth_src)
    fused = fuse(sources)
    h = fused.h_m

    # --- light ---------------------------------------------------------------------------
    light = estimate_light(rgb, groups, K, up)

    # --- ground truth comparison (only for rendered views) --------------------------------
    gt = room.get("ground_truth")
    gt_cmp = None
    if gt:
        gt_cmp = {
            "f_px_true": gt["f_px"],
            "f_px_est": cam.f,
            "f_error_pct": 100 * (cam.f / gt["f_px"] - 1),
            "f_error_in_sigmas": (cam.f - gt["f_px"]) / cam.f_sigma,
            "hfov_true_deg": gt["hfov_deg"],
            "hfov_est_deg": float(2 * np.degrees(np.arctan(W / 2 / cam.f))),
            "pitch_true_deg": gt["pitch_deg"],
            "pitch_est_deg": pitch,
            "pitch_error_deg": pitch - gt["pitch_deg"],
            "roll_true_deg": gt["roll_deg"],
            "roll_est_deg": roll,
            "roll_error_deg": roll - gt["roll_deg"],
        }

    mask_frac = {k: float(v.mean()) for k, v in groups.items()}
    result = {
        "room_id": room_id,
        "image": str((room_dir / "image.jpg").relative_to(REPO_ROOT)),
        "image_sha256": file_sha256(room_dir / "image.jpg"),
        "image_size": [W, H],
        "models": models.model_versions(),
        "camera": {
            "K": K.tolist(),
            "f_px": cam.f,
            "f_sigma_px": cam.f_sigma,
            "f_source": cam.f_source,
            "hfov_deg": float(2 * np.degrees(np.arctan(W / 2 / cam.f))),
            "principal_point": [cam.cx, cam.cy],
            "principal_point_note": "assumed image centre",
            "up": up.tolist(),
            "manhattan_d1": cam.d1.tolist(),
            "manhattan_d2": cam.d2.tolist(),
            "pitch_deg": pitch,
            "roll_deg": roll,
            "vp_vertical_h": cam.vp_vertical.tolist(),
            "vp_h1_h": cam.vp_h1.tolist(),
            "vp_h2_h": cam.vp_h2.tolist(),
            "diagnostics": cam.diagnostics,
            "samples": cam.samples,
            "score_profile": cam.score_profile,
        },
        "floor_plane": {
            "normal_cam": up.tolist(),
            "camera_height_m": h,
            "camera_height_sigma_m": fused.sigma_m,
            "definition": "floor = {X : up . X = -camera_height} in camera frame (x right, y down, z fwd)",
        },
        "scale": {
            "sources": [asdict(s) for s in sources],
            "fused": asdict(fused),
            "metric_depth_check": depth_diag,
            "references": [asdict(d) for d in doors] + ([asdict(wall)] if wall else []),
            "door_rejections": door_rejects,
            "wall_height_log": wall_log,
            "measured_sizes_with_fused_scale_cm": {
                **{d.label: 100 * d.ratio * h for d in doors},
                **({"wall_height": 100 * wall.ratio * h} if wall else {}),
            },
        },
        "light": asdict(light),
        "segmentation": {"group_fractions": mask_frac, "person_detected": mask_frac["person"] > 0.002},
        "ground_truth_check": gt_cmp,
        "runtime_s": time.time() - t0,
    }
    dump_json(result, out_dir / "scene.json")
    np.savez_compressed(out_dir / "masks.npz", **{k: v for k, v in groups.items()}, labels=labels)
    np.save(out_dir / "depth.npy", depth.astype(np.float16))

    from scaletrue.scene.viz import render_overlays

    render_overlays(rgb, result, seg, cam.family, depth, groups, out_dir)
    return result


def camera_from_scene(scene: dict) -> tuple[np.ndarray, np.ndarray, float]:
    """(K, up, camera_height_m) from a scene.json dict."""
    c = scene["camera"]
    return (np.array(c["K"]), np.array(c["up"]), scene["floor_plane"]["camera_height_m"])
