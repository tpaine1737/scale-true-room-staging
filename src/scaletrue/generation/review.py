"""Review sheet: original | guide | output with the planned box overlaid (thin lines)."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from scaletrue.core.draw import hstack_pad, text_box, vstack_pad
from scaletrue.core.io import REPO_ROOT, load_rgb, save_rgb
from scaletrue.planning.project import BOX_EDGES


def plan_wire(img: np.ndarray, plan: dict, color=(255, 0, 255), th: int = 2) -> np.ndarray:
    out = img.copy()
    P = np.array(plan["geometry"]["corners_px"])
    flat = plan["product"]["placement"] == "flat"
    for (a, b), hid in zip(BOX_EDGES, plan["geometry"]["hidden_edges"], strict=True):
        if hid or (flat and (a >= 4 or b >= 4)):
            continue
        cv2.line(
            out, tuple(np.round(P[a]).astype(int)), tuple(np.round(P[b]).astype(int)), color, th, cv2.LINE_AA
        )
    return out


def review_sheet(variant: str = "B", attempt: int = 1, out: Path | None = None, width: int = 640) -> Path:
    rows = []
    for req in sorted((REPO_ROOT / "runs" / "gen").glob(f"*/*/{variant}/attempt_{attempt}/request.json")):
        rec = json.loads(req.read_text())
        d = req.parent
        plan = json.loads((REPO_ROOT / rec["plan"] / "plan.json").read_text())
        orig = load_rgb(REPO_ROOT / "data" / "rooms" / rec["room_id"] / "image.jpg")
        outp = load_rgb(d / "output.png")
        guide = load_rgb(d / "guide.png") if (d / "guide.png").exists() else orig
        s = width / orig.shape[1]

        def rs(x: np.ndarray, s: float = s) -> np.ndarray:
            return cv2.resize(x, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)

        a = text_box(rs(orig), (8, 8), f"{rec['room_id']} / {rec['case']}", size=15)
        b = text_box(rs(guide), (8, 8), "guide sent to the model", size=15)
        c = text_box(
            rs(plan_wire(outp, plan, th=3)), (8, 8), f"output ({rec['seconds']:.0f}s) + planned box", size=15
        )
        rows.append(hstack_pad([a, b, c]))
    out = out or REPO_ROOT / "runs" / "gen" / f"review_{variant}_attempt{attempt}.jpg"
    save_rgb(vstack_pad(rows), out, quality=85)
    return out


def summarize_runs(variant: str = "B", attempt: int = 1) -> dict:
    """Aggregate request.json records into runs/gen/summary_<variant>.json."""
    from scaletrue.core.io import dump_json

    rows = []
    for req in sorted((REPO_ROOT / "runs" / "gen").glob(f"*/*/{variant}/attempt_{attempt}/request.json")):
        r = json.loads(req.read_text())
        c = r["composite"]
        u = r.get("usage", {})
        rows.append(
            {
                "room": r["room_id"],
                "case": r["case"],
                "product": r["product"]["id"],
                "seconds": round(r["seconds"], 1),
                "input_tokens": u.get("input_tokens"),
                "output_tokens": u.get("output_tokens"),
                "drift_raw": round(c.get("drift_outside_zone_mean_abs_raw", float("nan")), 2),
                "drift_aligned": round(
                    c.get("drift_outside_zone_mean_abs_after_align_color", float("nan")), 2
                ),
                "composite_beyond_plan_px": c.get("composite_beyond_plan_px"),
                "edit_mask_px": c.get("edit_mask_px"),
            }
        )
    secs = [x["seconds"] for x in rows]
    summary = {
        "variant": variant,
        "attempt": attempt,
        "n": len(rows),
        "seconds_mean": float(np.mean(secs)) if secs else None,
        "seconds_total": float(np.sum(secs)) if secs else None,
        "rows": rows,
    }
    dump_json(summary, REPO_ROOT / "runs" / "gen" / f"summary_{variant}.json")
    return summary
