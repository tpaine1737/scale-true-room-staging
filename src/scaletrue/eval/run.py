"""A/B/C evaluation over the eval set.

A: prompt-only baseline (product size in words, location in words, no geometry).
B: guided generation (planned box in a guide image + planned mask + measured light).
C: B + verification loop: measure, and if the geometric check fails, re-generate with a
   corrective prompt (up to max_attempts). C's first attempt IS B's (same cached call).
Everything is measured with the same code (verify/measure.py) and written to runs/eval/.
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from scaletrue.core.draw import text_box
from scaletrue.core.io import REPO_ROOT, dump_json, load_rgb, load_yaml, save_rgb
from scaletrue.generation.prompts import guided_prompt
from scaletrue.generation.run import OUT as GEN_OUT
from scaletrue.generation.run import generate_case
from scaletrue.planning.product import load_products
from scaletrue.scene.load import load_scene
from scaletrue.verify.measure import TOLERANCE, measure

OUT = REPO_ROOT / "runs" / "eval"


def _rel_sigma(plan: dict) -> float:
    t = plan["target"]
    s = t.get("footprint_extent_px_sigma") or t.get("height_px_sigma")
    v = t.get("footprint_extent_px") or t.get("height_px")
    return float(s / v) if s and v else float("nan")


def correction(product, res: dict) -> str:
    err = res.get("primary_error_pct", 0.0)
    meas = res.get("measured_cm", {})
    real = res["real_cm"]
    words = "too small" if err < 0 else "too large"
    if product.is_flat:
        got = f"{meas.get('length', 0):.0f} x {meas.get('width', 0):.0f} cm"
        want = f"{max(real['width'], real['depth']):.0f} x {min(real['width'], real['depth']):.0f} cm"
    else:
        got, want = f"{meas.get('height', 0):.0f} cm tall", f"{real['height']:.0f} cm tall"
    return (
        f"\nCorrection from the measurement of the previous attempt: the {product.name} came out "
        f"{abs(err):.0f}% {words} ({got} instead of {want}). Make it exactly fill the magenta box: "
        f"its bottom on the floor at the box's bottom face and its top exactly at the box's top face. "
        f"Do not make it {'smaller' if err < 0 else 'larger'} than the box."
    )


def overlay(orig_out: np.ndarray, mask: np.ndarray, lines: list, res: dict, title: str) -> np.ndarray:
    img = orig_out.copy()
    edge = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).astype(bool)
    img[edge] = (0, 255, 255)
    for _, pb, pt in lines[:: max(1, len(lines) // 8)]:
        if np.allclose(pb, pt):
            continue
        cv2.line(
            img,
            tuple(np.round(pb).astype(int)),
            tuple(np.round(pt).astype(int)),
            (255, 230, 0),
            2,
            cv2.LINE_AA,
        )
    m = res.get("measured_cm", {})
    r = res["real_cm"]
    if "height" in m:
        dims = f"height {m['height']:.0f} cm (real {r['height']:.0f})"
    elif "length" in m:
        dims = f"{m['length']:.0f} x {m['width']:.0f} cm (real {max(r['width'], r['depth']):.0f} x {min(r['width'], r['depth']):.0f})"
    else:
        dims = "not measured"
    err = res.get("primary_error_pct")
    verdict = "PASS" if res.get("pass") else "FAIL"
    txt = f"{title}\n{dims}" + (f"  {err:+.1f}%" if err is not None else "") + f"  {verdict}"
    if res.get("reason"):
        txt += f"\n{res['reason']}"
    return text_box(img, (12, 12), txt, size=22)


def _measure_dir(scene, product, plan, d: Path, title: str, use_plan: bool) -> dict:
    out = load_rgb(d / "output.png")
    res, mask, lines = measure(scene.rgb, out, scene, product, plan if use_plan else None, _rel_sigma(plan))
    if not use_plan:  # baseline A: measure its own object (no planned axes for rugs)
        pass
    rec = json.loads((d / "request.json").read_text())
    res["seconds"] = rec["seconds"]
    res["usage"] = rec.get("usage", {})
    res["drift_raw"] = rec["composite"].get(
        "drift_outside_zone_mean_abs_raw", rec["composite"].get("mean_abs_diff_raw")
    )
    dump_json(res, d / "measure.json")
    save_rgb(overlay(out, mask, lines, res, title), d / "measure_overlay.jpg", quality=90)
    return res


def run_case(case: dict, max_attempts: int, parallel_inner: bool = True) -> dict:
    room, label = case["room"], case["plan"]
    products = load_products()
    plan = json.loads((REPO_ROOT / "runs" / "plan" / room / label / "plan.json").read_text())
    product = products[plan["product"]["id"]]
    scene = load_scene(room)
    t0 = time.time()
    result = {"room": room, "case": label, "product": product.id, "real_cm": product.dims_cm()}

    def do_A():
        generate_case(room, label, "A", location=case["location"])
        return _measure_dir(
            scene, product, plan, GEN_OUT / room / label / "A" / "attempt_1", "A: prompt only", False
        )

    with ThreadPoolExecutor(max_workers=2 if parallel_inner else 1) as ex:
        fa = ex.submit(do_A)
        # B == C attempt 1
        generate_case(room, label, "B")
        b = _measure_dir(
            scene, product, plan, GEN_OUT / room / label / "B" / "attempt_1", "B: guided, attempt 1", True
        )
        attempts = [
            {
                "attempt": 1,
                "dir": str((GEN_OUT / room / label / "B" / "attempt_1").relative_to(REPO_ROOT)),
                **b,
            }
        ]
        cur = b
        k = 1
        scene_json = scene.data
        room_type = load_yaml(REPO_ROOT / "data" / "rooms" / room / "room.yaml")["room_type"]
        base_prompt = guided_prompt(product, scene_json, room_type)
        while not cur.get("pass") and cur.get("status") not in ("not_found",) and k < max_attempts:
            k += 1
            prompt = base_prompt + correction(product, cur)
            generate_case(room, label, "C", attempt=k, prompt_override=prompt)
            d = GEN_OUT / room / label / "C" / f"attempt_{k}"
            cur = _measure_dir(scene, product, plan, d, f"C: verification loop, attempt {k}", True)
            attempts.append({"attempt": k, "dir": str(d.relative_to(REPO_ROOT)), **cur})
        a = fa.result()
    best = next((x for x in attempts if x.get("pass")), None)
    if best is None:  # no pass: keep the attempt with the smallest error
        best = min(attempts, key=lambda x: abs(x.get("primary_error_pct", 1e9)))
    result.update(
        {
            "A": a,
            "B": b,
            "C": {**best, "attempts_used": len(attempts), "accepted": bool(best.get("pass"))},
            "C_attempts": attempts,
            "wall_seconds": time.time() - t0,
        }
    )
    dump_json(result, OUT / room / label / "result.json")
    return result


def run_eval(cfg_path: Path = REPO_ROOT / "configs" / "eval_cases.yaml", parallel: int = 3) -> dict:
    cfg = load_yaml(cfg_path)
    from scaletrue.scene import models

    # warm up in the main thread: transformers' lazy imports are not thread-safe
    models.ade_names()
    models._depth_model()
    models._seg_model()
    models._sam_model()
    with ThreadPoolExecutor(max_workers=parallel) as ex:
        results = list(ex.map(lambda c: run_case(c, cfg["max_attempts"]), cfg["cases"]))
    summary = summarize(results)
    dump_json({"summary": summary, "cases": results}, OUT / "results.json")
    return summary


def summarize(results: list[dict]) -> dict:
    out = {}
    for v in ("A", "B", "C"):
        rs = [r[v] for r in results]
        errs = np.array([abs(x["primary_error_pct"]) for x in rs if x.get("primary_error_pct") is not None])
        found = [x for x in rs if x.get("primary_error_pct") is not None]
        secs = []
        for r in results:
            if v == "C":
                secs.append(sum(a["seconds"] for a in r["C_attempts"]))
            else:
                secs.append(r[v]["seconds"])
        n_pass = sum(bool(x.get("pass")) for x in rs)
        out[v] = {
            "n_cases": len(rs),
            "n_measured": len(found),
            "scale_error_abs_mean_pct": float(errs.mean()) if len(errs) else None,
            "scale_error_abs_median_pct": float(np.median(errs)) if len(errs) else None,
            "scale_error_abs_max_pct": float(errs.max()) if len(errs) else None,
            "geometric_pass_rate": n_pass / len(rs),
            "generation_calls": sum(len(r["C_attempts"]) for r in results) if v == "C" else len(rs),
            "seconds_total": float(np.sum(secs)),
            "seconds_per_accepted_image": float(np.sum(secs) / n_pass) if n_pass else None,
        }
    out["tolerance_pct"] = 100 * TOLERANCE
    return out
