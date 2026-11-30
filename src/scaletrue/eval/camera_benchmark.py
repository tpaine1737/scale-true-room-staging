"""Camera-estimation benchmark on real rooms with exact ground truth.

Pinhole views are rendered from levelled CC0 interior panoramas (Poly Haven) with random
yaw / pitch / roll / field of view, so focal length, pitch and roll are known exactly.
The benchmark compares line-filtering variants and checks whether the reported focal
uncertainty is honest (fraction of views with |error| < 2 sigma).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from scaletrue.core.geometry import camera_rotation, pitch_roll_from_up, up_from_rotation
from scaletrue.core.io import REPO_ROOT, dump_json, load_yaml, save_rgb
from scaletrue.datasets.equirect import render_perspective
from scaletrue.scene import models
from scaletrue.scene.vanishing import detect_segments, estimate_camera

OUT = REPO_ROOT / "runs" / "camera_benchmark"


def line_filter(seg, groups, W, H, variant: str) -> np.ndarray:
    """Boolean keep-mask over segments for a filtering variant."""
    mid = np.round(seg.mid).astype(int)
    mid[:, 0] = np.clip(mid[:, 0], 0, W - 1)
    mid[:, 1] = np.clip(mid[:, 1], 0, H - 1)
    keep = np.ones(len(seg), bool)
    if variant in ("no_window_interior", "no_curtain_no_window"):
        win = cv2.erode(groups["window"].astype(np.uint8), np.ones((25, 25), np.uint8)).astype(bool)
        keep &= ~win[mid[:, 1], mid[:, 0]]
    if variant == "no_curtain_no_window":
        nr = cv2.dilate(
            (groups["curtain"] | groups["person"]).astype(np.uint8), np.ones((9, 9), np.uint8)
        ).astype(bool)
        keep &= ~nr[mid[:, 1], mid[:, 0]]
    if variant == "no_person":
        nr = cv2.dilate(groups["person"].astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
        keep &= ~nr[mid[:, 1], mid[:, 0]]
    return keep


def run(cfg_path: Path = REPO_ROOT / "configs" / "camera_benchmark.yaml") -> dict:
    cfg = load_yaml(cfg_path)
    scfg = load_yaml(REPO_ROOT / "configs" / "pipeline.yaml")["scene"]
    rng = np.random.default_rng(cfg["seed"])
    W, H = cfg["size"]
    rows = []
    (OUT / "views").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for pano_id in cfg["panoramas"]:
        pano = np.asarray(
            Image.open(REPO_ROOT / "data/_downloads/polyhaven" / f"{pano_id}.jpg").convert("RGB")
        )
        for k in range(cfg["views_per_panorama"]):
            r = cfg["ranges"]
            view = dict(
                yaw=float(rng.uniform(0, 360)),
                pitch=float(rng.uniform(*r["pitch"])),
                roll=float(rng.uniform(*r["roll"])),
                hfov=float(rng.uniform(*r["hfov"])),
            )
            img, K = render_perspective(pano, W, H, view["hfov"], view["yaw"], view["pitch"], view["roll"])
            vid = f"{pano_id}_{k}"
            small = cv2.resize(img, (W // 2, H // 2), interpolation=cv2.INTER_AREA)
            save_rgb(small, OUT / "views" / f"{vid}.jpg", quality=85)
            gp, gr = pitch_roll_from_up(
                up_from_rotation(camera_rotation(view["yaw"], view["pitch"], view["roll"]))
            )
            groups = models.group_masks(models.semantic_labels(img))
            seg = detect_segments(img, scfg["lsd_min_len_frac"])
            for variant in cfg["variants"]:
                keep = line_filter(seg, groups, W, H, variant)
                row = {
                    "view": vid,
                    "panorama": pano_id,
                    "variant": variant,
                    **view,
                    "f_true": float(K[0, 0]),
                    "pitch_true": gp,
                    "roll_true": gr,
                    "n_segments": int(keep.sum()),
                }
                try:
                    cam = estimate_camera(
                        seg.subset(keep),
                        (W, H),
                        prior_hfov_deg=(scfg["fov_prior_deg"]["mean"], scfg["fov_prior_deg"]["sigma"]),
                        sigma_deg=scfg["vp_sigma_deg"],
                        n_boot=cfg["n_boot"],
                        f_sigma_floor_rel=scfg["vp_f_sigma_floor_rel"],
                        level_pitch_deg=scfg["level_pitch_deg"],
                    )
                    p, rr = pitch_roll_from_up(cam.up)
                    row.update(
                        {
                            "ok": True,
                            "f_est": cam.f,
                            "f_sigma": cam.f_sigma,
                            "f_source": cam.f_source,
                            "f_err_pct": 100 * (cam.f / K[0, 0] - 1),
                            "f_z": (cam.f - K[0, 0]) / cam.f_sigma,
                            "pitch_err": p - gp,
                            "roll_err": rr - gr,
                            "cy_err_px": cam.cy - K[1, 2],
                            "level_mode": cam.diagnostics["level_image"],
                        }
                    )
                except Exception as e:  # report, never hide
                    row.update({"ok": False, "error": repr(e)})
                rows.append(row)
                print(
                    f"[{time.time() - t0:6.0f}s] {vid:28s} {variant:22s} "
                    + (
                        f"f_err {row['f_err_pct']:+6.1f}%  z {row['f_z']:+5.1f}  "
                        f"pitch {row['pitch_err']:+5.2f}  roll {row['roll_err']:+5.2f}  {row['f_source']}"
                        if row.get("ok")
                        else f"FAILED {row.get('error')}"
                    ),
                    flush=True,
                )
    summary = summarize(rows, cfg["variants"])
    dump_json({"config": cfg, "rows": rows, "summary": summary}, OUT / "results.json")
    (OUT / "summary.md").write_text(to_markdown(summary))
    return summary


def summarize(rows: list[dict], variants: list[str]) -> dict:
    out = {}
    for v in variants:
        rs = [r for r in rows if r["variant"] == v]
        ok = [r for r in rs if r.get("ok")]
        fe = np.abs([r["f_err_pct"] for r in ok])
        z = np.abs([r["f_z"] for r in ok])
        pe = np.abs([r["pitch_err"] for r in ok])
        re = np.abs([r["roll_err"] for r in ok])
        out[v] = {
            "n_views": len(rs),
            "n_ok": len(ok),
            "f_abs_err_pct_median": float(np.median(fe)) if len(ok) else None,
            "f_abs_err_pct_p90": float(np.percentile(fe, 90)) if len(ok) else None,
            "f_abs_err_pct_max": float(fe.max()) if len(ok) else None,
            "f_within_2sigma_frac": float((z < 2).mean()) if len(ok) else None,
            "pitch_abs_err_deg_median": float(np.median(pe)) if len(ok) else None,
            "pitch_abs_err_deg_max": float(pe.max()) if len(ok) else None,
            "roll_abs_err_deg_median": float(np.median(re)) if len(ok) else None,
            "roll_abs_err_deg_max": float(re.max()) if len(ok) else None,
            "f_source_counts": {
                s: sum(r["f_source"] == s for r in ok) for s in sorted({r["f_source"] for r in ok})
            },
        }
    return out


def to_markdown(summary: dict) -> str:
    lines = [
        "| variant | views ok | focal err median | focal err p90 | focal err max | "
        "within 2 sigma | pitch err median / max | roll err median / max |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for v, s in summary.items():
        if not s["n_ok"]:
            lines.append(f"| {v} | 0/{s['n_views']} | | | | | | |")
            continue
        lines.append(
            f"| {v} | {s['n_ok']}/{s['n_views']} | {s['f_abs_err_pct_median']:.1f}% | "
            f"{s['f_abs_err_pct_p90']:.1f}% | {s['f_abs_err_pct_max']:.1f}% | "
            f"{100 * s['f_within_2sigma_frac']:.0f}% | "
            f"{s['pitch_abs_err_deg_median']:.2f} / {s['pitch_abs_err_deg_max']:.2f} deg | "
            f"{s['roll_abs_err_deg_median']:.2f} / {s['roll_abs_err_deg_max']:.2f} deg |"
        )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
