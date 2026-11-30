"""Run placement plans from a YAML file and write plan.json, masks and overlays."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import numpy as np
from PIL import Image

from scaletrue.core.io import REPO_ROOT, dump_json, load_yaml, save_rgb
from scaletrue.planning.floormap import build_floor_map
from scaletrue.planning.placement import PlacementPlan, PlacementRequest, auto_place, plan_placement
from scaletrue.planning.product import load_products
from scaletrue.planning.viz import draw_plan, draw_topdown
from scaletrue.scene.load import load_scene

OUT = REPO_ROOT / "runs" / "plan"


def floor_to_pixel(scene, right_m: float, forward_m: float) -> tuple[float, float]:
    """Camera-aligned floor coordinates (metres right / forward of the point below the
    camera) -> image pixel."""
    from scaletrue.core.geometry import project
    from scaletrue.scene.light import _floor_frame

    r, f = _floor_frame(scene.up)
    u, v = project((scene.floor_origin + right_m * r + forward_m * f)[None], scene.K)[0]
    return float(u), float(v)


def save_plan(scene, plan: PlacementPlan, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    d = asdict(plan)
    d.pop("masks")
    dump_json(d, out_dir / "plan.json")
    for k, m in plan.masks.items():
        Image.fromarray((m * 255).astype(np.uint8)).save(out_dir / f"mask_{k}.png")
    save_rgb(draw_plan(scene, plan), out_dir / "overlay.jpg", quality=92)


def run_plan_file(path: str | Path) -> list[dict]:
    cfg = load_yaml(path)
    products = load_products()
    rows = []
    for room_id, reqs in cfg["rooms"].items():
        scene = load_scene(room_id)
        fmap = build_floor_map(scene.K, scene.up, scene.h, scene.d1, scene.d2, scene.groups)
        plans = []
        for r in reqs:
            product = products[r["product"]]
            label = r["label"]
            if r.get("at") == "auto":
                plan, log = auto_place(scene, fmap, product)
                if plan is None:
                    rows.append(
                        {
                            "room": room_id,
                            "label": label,
                            "product": product.id,
                            "accepted": False,
                            "expected": r.get("expect", "accept"),
                            "reasons": ["auto placement found no valid position"],
                            "auto_log": log,
                        }
                    )
                    continue
                plan.request["label"] = label
                plan.checks["auto_search"] = log
            else:
                at = r["at"] if "at" in r else floor_to_pixel(scene, *r["at_floor"])
                req = PlacementRequest(
                    product.id,
                    tuple(float(v) for v in at),
                    r.get("against_wall"),
                    r.get("axis", "auto"),
                    label,
                )
                plan = plan_placement(scene, fmap, product, req)
            plan.checks["expected"] = r.get("expect", "accept")
            save_plan(scene, plan, OUT / room_id / label)
            plans.append(plan)
            rows.append(
                {
                    "room": room_id,
                    "label": label,
                    "product": product.id,
                    "accepted": plan.accepted,
                    "expected": r.get("expect", "accept"),
                    "reasons": plan.reasons,
                    "warnings": plan.warnings,
                    "target_px": plan.target.get("footprint_extent_px", plan.target.get("height_px")),
                    "target_sigma_px": plan.target.get(
                        "footprint_extent_px_sigma", plan.target.get("height_px_sigma")
                    ),
                    "distance_m": plan.pose.get("distance_m"),
                }
            )
        draw_topdown(scene, fmap, plans, OUT / room_id / "topdown.png")
        dump_json(
            {
                "walls": [asdict(w) for w in fmap.walls],
                "cell_m": fmap.cell,
                "free_area_m2": float((fmap.grid == 0).sum() * fmap.cell**2),
            },
            OUT / room_id / "floormap.json",
        )
    dump_json(rows, OUT / "summary.json")
    return rows
