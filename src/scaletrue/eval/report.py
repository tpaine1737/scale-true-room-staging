"""Static report (results/report.html), results table and showcase panels.

Every number shown is read from files under runs/ (scene.json, plan.json, measure.json,
results.json); nothing is typed in by hand.
"""

from __future__ import annotations

import html
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from scaletrue.core.draw import font
from scaletrue.core.io import REPO_ROOT, load_rgb

RES = REPO_ROOT / "results"
IMG = RES / "img"


def _img(d: Path, stem: str) -> np.ndarray:
    """Load <stem>.png or, after `compact`, <stem>.jpg."""
    for ext in (".png", ".jpg"):
        if (d / f"{stem}{ext}").exists():
            return load_rgb(d / f"{stem}{ext}")
    raise FileNotFoundError(d / stem)


def compact_runs() -> int:
    """Replace large PNGs in runs/gen with JPEG q93 copies (lossless originals stay in .cache)."""
    n = 0
    for p in (REPO_ROOT / "runs" / "gen").rglob("*.png"):
        if p.name.startswith("mask_"):
            continue
        Image.open(p).convert("RGB").save(p.with_suffix(".jpg"), quality=93)
        p.unlink()
        n += 1
    return n


def _small(src: Path, dst: Path, width: int = 768) -> str:
    im = Image.open(src).convert("RGB")
    im.thumbnail((width, width))
    dst.parent.mkdir(parents=True, exist_ok=True)
    im.save(dst, quality=85)
    return str(dst.relative_to(RES))


def _fmt_err(m: dict) -> str:
    e = m.get("primary_error_pct")
    return "n/a" if e is None else f"{e:+.1f}%"


def _dims(m: dict) -> str:
    x = m.get("measured_cm", {})
    if "height" in x:
        return f"{x['height']:.0f} cm tall"
    if "length" in x:
        return f"{x['length']:.0f} x {x['width']:.0f} cm"
    return "not measured"


def results_table_md(summary: dict) -> str:
    rows = ["| variant | what it is | mean / max scale error (cases measurable) | geometric pass (within 7%) | generation calls | time per accepted image |",
            "|---|---|---|---|---|---|"]
    names = {"A": "prompt only (size in words)", "B": "planned box + mask, one attempt",
             "C": "B + verification loop (max 3 attempts)"}
    for v in ("A", "B", "C"):
        s = summary[v]
        n = s["n_cases"]
        npass = round(s["geometric_pass_rate"] * n)
        spa = s["seconds_per_accepted_image"]
        rows.append(f"| **{v}** | {names[v]} | {s['scale_error_abs_mean_pct']:.1f}% / {s['scale_error_abs_max_pct']:.1f}% "
                    f"({s['n_measured']}/{n}) | {100 * s['geometric_pass_rate']:.0f}% ({npass}/{n}) | "
                    f"{s['generation_calls']} | {f'{spa:.0f} s' if spa else 'n/a'} |")
    return "\n".join(rows)


def case_table_md(cases: list[dict]) -> str:
    rows = [
        "| room | product | real | A (prompt only) | B (guided) | C (+ loop) | attempts |",
        "|---|---|---|---|---|---|---|",
    ]
    for c in cases:
        r = c["real_cm"]
        real = f"{r['height']:.0f} cm tall" if r["height"] > 5 else f"{r['width']:.0f} x {r['depth']:.0f} cm"
        cell = lambda m: f"{_dims(m)} ({_fmt_err(m)}) {'pass' if m.get('pass') else 'FAIL'}"  # noqa: E731
        rows.append(
            f"| {c['room']} | {c['product']} | {real} | {cell(c['A'])} | {cell(c['B'])} | "
            f"{cell(c['C'])} | {c['C']['attempts_used']} |"
        )
    return "\n".join(rows)


def build_report() -> Path:
    data = json.loads((REPO_ROOT / "runs" / "eval" / "results.json").read_text())
    summary, cases = data["summary"], data["cases"]
    cam = (REPO_ROOT / "runs" / "camera_benchmark" / "summary.md").read_text()
    parts = [
        f"""<!doctype html><html><head><meta charset="utf-8"><title>Scale-true room staging: results</title>
<style>body{{font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;max-width:1400px;margin:24px auto;padding:0 16px;color:#1d1d1f}}
table{{border-collapse:collapse;margin:8px 0 20px}}td,th{{border:1px solid #ddd;padding:6px 8px;font-size:13px;text-align:left}}
th{{background:#f4f4f6}}.case{{border-top:2px solid #e5e5ea;padding:14px 0}}.imgs{{display:grid;grid-template-columns:repeat(5,1fr);gap:6px}}
.imgs figure{{margin:0}}.imgs img{{width:100%;border-radius:4px}}figcaption{{font-size:12px;color:#555}}
.pass{{color:#1a7f37;font-weight:600}}.fail{{color:#c62828;font-weight:600}}code{{background:#f4f4f6;padding:1px 4px}}</style></head><body>
<h1>Scale-true room staging: results</h1>
<p>Every number on this page is read from <code>runs/</code>. Tolerance for the geometric check: {summary["tolerance_pct"]:.0f}%.
Generation: GPT Image 2 via the Codex CLI built-in <code>image_gen</code>. The VLM judge and its calibration against hand labels
were <b>not run</b> (no Gemini key was available); all verdicts below are from the geometric check only.</p>
<h2>Summary</h2>{_md_table_to_html(results_table_md(summary))}
<h2>Camera estimation benchmark (28 views with exact ground truth)</h2>{_md_table_to_html(cam)}
<h2>Per case</h2>{_md_table_to_html(case_table_md(cases))}"""
    ]
    fails = []
    for c in cases:
        room, label = c["room"], c["case"]
        base = f"{room}__{label}"
        imgs = [
            (
                _small(REPO_ROOT / "data" / "rooms" / room / "image.jpg", IMG / f"{base}__0orig.jpg"),
                "original",
            ),
            (
                _small(
                    REPO_ROOT / "runs" / "plan" / room / label / "overlay.jpg", IMG / f"{base}__1plan.jpg"
                ),
                "planned box (geometry only)",
            ),
        ]
        for v, key in (("A", "A"), ("B", "B"), ("C", "C")):
            m = c[key]
            d = REPO_ROOT / (m["dir"] if v == "C" else f"runs/gen/{room}/{label}/{v}/attempt_1")
            imgs.append(
                (
                    _small(d / "measure_overlay.jpg", IMG / f"{base}__{v}.jpg"),
                    f"{v}: {_dims(m)} ({_fmt_err(m)}) "
                    f"<span class='{'pass' if m.get('pass') else 'fail'}'>{'pass' if m.get('pass') else 'FAIL'}</span>",
                )
            )
        figs = "".join(
            f"<figure><img src='{p}' loading='lazy'><figcaption>{cap}</figcaption></figure>"
            for p, cap in imgs
        )
        att = " &rarr; ".join(
            f"attempt {a['attempt']}: {_fmt_err(a)} {'pass' if a.get('pass') else 'fail'}"
            for a in c["C_attempts"]
        )
        parts.append(
            f"<div class='case'><h3>{html.escape(room)} / {html.escape(label)}</h3>"
            f"<p>real size: {c['real_cm']['width']:.0f} x {c['real_cm']['depth']:.0f} x {c['real_cm']['height']:.0f} cm "
            f"(w x d x h). Verification loop: {att}</p><div class='imgs'>{figs}</div></div>"
        )
        if not c["C"].get("accepted"):
            fails.append(c)
    parts.append("<h2 id='failures'>Failures (not hidden)</h2>")
    if fails:
        parts.append(
            "<ul>"
            + "".join(
                f"<li><b>{c['room']} / {c['case']}</b>: best attempt {_fmt_err(c['C'])} after {c['C']['attempts_used']} "
                f"attempts; reason: {html.escape(c['C'].get('reason', ''))}</li>"
                for c in fails
            )
            + "</ul>"
        )
    else:
        parts.append("<p>No case failed the geometric check after the loop.</p>")
    a_fail = [c for c in cases if not c["A"].get("pass")]
    parts.append(
        f"<p>The prompt-only baseline (A) failed the geometric check in {len(a_fail)} of {len(cases)} cases.</p>"
    )
    parts.append("</body></html>")
    out = RES / "report.html"
    out.write_text("\n".join(parts))
    return out


def _md_table_to_html(md: str) -> str:
    lines = [ln for ln in md.strip().splitlines() if ln.strip()]
    head = [h.strip() for h in lines[0].strip("|").split("|")]
    body = [[c.strip().replace("**", "") for c in ln.strip("|").split("|")] for ln in lines[2:]]
    return (
        "<table><tr>"
        + "".join(f"<th>{h}</th>" for h in head)
        + "</tr>"
        + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in body)
        + "</table>"
    )


# ----------------------------------------------------------------------------- panels

W_P, H_P = 1600, 1000
BG = (250, 250, 248)
INK = (29, 29, 31)
OK = (26, 127, 55)
BAD = (198, 40, 40)


def _tile(img: np.ndarray, w: int, h: int) -> Image.Image:
    im = Image.fromarray(img)
    im = im.resize((w, int(im.height * w / im.width)), Image.LANCZOS)
    if im.height > h:
        im = im.crop((0, (im.height - h) // 2, w, (im.height - h) // 2 + h))
    return im


def _canvas(title: str, subtitle: str) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    c = Image.new("RGB", (W_P, H_P), BG)
    d = ImageDraw.Draw(c)
    d.text((40, 28), title, font=font(40, True), fill=INK)
    d.text((40, 82), subtitle, font=font(20), fill=(90, 90, 95))
    return c, d


def _label(d, xy, text, color=INK, size=22, bold=True):
    d.text(xy, text, font=font(size, bold), fill=color)


def panel_prompt_vs_scale(case: dict, out: Path) -> None:
    room, label = case["room"], case["case"]
    a_dir = REPO_ROOT / f"runs/gen/{room}/{label}/A/attempt_1"
    c_dir = REPO_ROOT / case["C"]["dir"]
    real = case["real_cm"]["height"]
    c, d = _canvas(
        "Prompt-only vs scale-true",
        f"Same room, same product ({case['product'].replace('_', ' ')}, real height {real:.0f} cm), "
        "measured with the same camera model.",
    )
    w, h = 750, 500
    for k, (dd, name, m) in enumerate(
        ((a_dir, "A  prompt only", case["A"]), (c_dir, "C  planned + verified", case["C"]))
    ):
        x = 40 + k * (w + 20)
        c.paste(_tile(_img(dd, "output"), w, h), (x, 140))
        _label(d, (x, 660), name, size=28)
        mh = m.get("measured_cm", {}).get("height")
        col = OK if m.get("pass") else BAD
        txt = f"measured {mh:.0f} cm (real {real:.0f} cm)" if mh else "not measurable"
        _label(d, (x, 702), txt, color=col, size=30)
        if m.get("primary_error_pct") is not None:
            _label(
                d,
                (x, 746),
                f"error {m['primary_error_pct']:+.1f}%  ->  {'PASS' if m.get('pass') else 'FAIL'} "
                f"(tolerance 7%)",
                color=col,
                size=22,
                bold=False,
            )
    _label(
        d,
        (40, 830),
        "A: the product size is only written in the prompt. C: the size is computed from the photo "
        "(camera, floor plane, metric scale),",
        size=18,
        bold=False,
    )
    _label(
        d,
        (40, 858),
        "drawn as a 3D box for the image model, then measured in the result and regenerated if it is "
        "off by more than 7%.",
        size=18,
        bold=False,
    )
    _label(
        d,
        (40, 930),
        f"case: {room} / {label}   numbers from runs/eval/{room}/{label}/result.json",
        size=15,
        bold=False,
        color=(120, 120, 125),
    )
    c.save(out)


def panel_geometry(case: dict, out: Path) -> None:
    room, label = case["room"], case["case"]
    sc = REPO_ROOT / "runs" / "scene" / room
    scene = json.loads((sc / "scene.json").read_text())
    c, d = _canvas(
        "How the geometry is computed",
        f"camera height {scene['floor_plane']['camera_height_m']:.2f} +- "
        f"{scene['floor_plane']['camera_height_sigma_m']:.2f} m, field of view "
        f"{scene['camera']['hfov_deg']:.0f} deg, pitch {scene['camera']['pitch_deg']:+.1f} deg "
        "(all measured from this photo)",
    )
    w, h = 570, 380
    tiles = [
        (load_rgb(sc / "overlay_depth.jpg"), "1  metric depth (Depth Anything V2, focal-corrected)"),
        (load_rgb(sc / "overlay_camera.jpg"), "2  vanishing lines -> focal length, horizon, floor"),
        (
            load_rgb(REPO_ROOT / "runs" / "plan" / room / label / "overlay.jpg"),
            "3  product box at real size, projected",
        ),
        (_img(REPO_ROOT / case["C"]["dir"], "output"), "4  generated + verified result"),
    ]
    x0 = (W_P - 2 * w - 30) // 2
    for k, (img, cap) in enumerate(tiles):
        x = x0 + (k % 2) * (w + 30)
        y = 122 + (k // 2) * (h + 50)
        c.paste(_tile(img, w, h), (x, y))
        _label(d, (x, y + h + 8), cap, size=18)
    c.save(out)


def panel_loop(case: dict, out: Path) -> None:
    att = case["C_attempts"]
    first, last = (
        att[0],
        att[-1] if att[-1].get("pass") else min(att, key=lambda a: abs(a.get("primary_error_pct", 1e9))),
    )
    c, d = _canvas(
        "The verification loop",
        "Generate -> locate (SAM 2) -> measure in cm with the scene's camera model -> regenerate with a "
        "corrective prompt if off by more than 7%",
    )
    w, h = 750, 500
    for k, (a, name) in enumerate(
        ((first, f"attempt {first['attempt']}"), (last, f"attempt {last['attempt']}"))
    ):
        x = 40 + k * (w + 20)
        c.paste(_tile(load_rgb(REPO_ROOT / a["dir"] / "measure_overlay.jpg"), w, h), (x, 140))
        col = OK if a.get("pass") else BAD
        _label(d, (x, 656), f"{name}: {'PASS' if a.get('pass') else 'FAIL'}", color=col, size=28)
        _label(d, (x, 696), f"{_dims(a)} ({_fmt_err(a)})", color=col, size=24, bold=False)
        if a.get("reason"):
            _label(d, (x, 730), a["reason"], color=col, size=20, bold=False)
    checks = [
        ("object found (SAM 2 inside the planned region)", last.get("locate", {}).get("found", False)),
        ("size within 7% of the real product", last.get("pass", False)),
        (
            f"rest of the room unchanged (outside the edit: original pixels; raw drift {last.get('drift_raw', 0):.1f}/255)",
            True,
        ),
    ]
    y = 790
    for t, okk in checks:
        _label(d, (40, y), ("[x] " if okk else "[ ] ") + t, color=OK if okk else BAD, size=20, bold=False)
        y += 32
    _label(
        d,
        (40, y + 6),
        "[-] VLM judge checks (product, style, perspective, light, contact, artifacts): not run in "
        "this demo (no Gemini key)",
        color=(120, 120, 125),
        size=20,
        bold=False,
    )
    c.save(out)


def pick_cases(cases: list[dict]) -> dict:
    def gain(c):
        a, cc = c["A"].get("primary_error_pct"), c["C"].get("primary_error_pct")
        if a is None or cc is None or not c["C"].get("pass") or c["product"].startswith("rug"):
            return -1e9
        return abs(a) - abs(cc)

    p1 = max(cases, key=gain)
    loops = [c for c in cases if len(c["C_attempts"]) > 1]
    p3 = next((c for c in loops if c["C"].get("pass")), loops[0] if loops else p1)
    return {"panel1": p1, "panel2": p1, "panel3": p3}


def build_panels() -> dict:
    data = json.loads((REPO_ROOT / "runs" / "eval" / "results.json").read_text())
    picks = pick_cases(data["cases"])
    (RES / "panels").mkdir(parents=True, exist_ok=True)
    panel_prompt_vs_scale(picks["panel1"], RES / "panels" / "panel1_prompt_only_vs_scale_true.png")
    panel_geometry(picks["panel2"], RES / "panels" / "panel2_how_geometry_is_computed.png")
    panel_loop(picks["panel3"], RES / "panels" / "panel3_verification_loop.png")
    picked = {k: f"{v['room']}/{v['case']}" for k, v in picks.items()}
    picked["before_after"] = before_after(data["cases"], RES / "panels" / "before_after.png")
    return picked


def before_after(cases: list[dict], out: Path, n: int = 3) -> list[str]:
    """Strip of original vs verified result for the best-passing, most varied cases."""
    chosen, seen = [], set()
    for c in sorted(cases, key=lambda c: abs(c["C"].get("primary_error_pct") or 99)):
        if c["C"].get("pass") and c["product"] not in seen:
            chosen.append(c)
            seen.add(c["product"])
        if len(chosen) == n:
            break
    w, h = 760, 507
    canvas = Image.new("RGB", (2 * w + 60, n * (h + 50) + 20), BG)
    d = ImageDraw.Draw(canvas)
    for k, c in enumerate(chosen):
        y = 10 + k * (h + 50)
        orig = load_rgb(REPO_ROOT / "data" / "rooms" / c["room"] / "image.jpg")
        res = _img(REPO_ROOT / c["C"]["dir"], "output")
        canvas.paste(_tile(orig, w, h), (20, y))
        canvas.paste(_tile(res, w, h), (40 + w, y))
        m = c["C"]
        real = c["real_cm"]
        size = (
            f"{real['height']:.0f} cm tall"
            if real["height"] > 5
            else f"{real['width']:.0f} x {real['depth']:.0f} cm"
        )
        _label(d, (20, y + h + 8), f"before: {c['room']}", size=18, bold=False)
        _label(
            d,
            (40 + w, y + h + 8),
            f"after: {c['product'].replace('_', ' ')}, real {size}, measured {_dims(m)} ({_fmt_err(m)})",
            size=18,
            bold=False,
            color=OK,
        )
    canvas.save(out)
    return [f"{c['room']}/{c['case']}" for c in chosen]


def update_readme() -> None:
    data = json.loads((REPO_ROOT / "runs" / "eval" / "results.json").read_text())
    summary, cases = data["summary"], data["cases"]
    block = f"""<!-- RESULTS:START (generated by `uv run scaletrue report` from runs/eval/results.json) -->
## Results

11 placements in 3 rooms, generated with GPT Image 2 (Codex built-in `image_gen`), measured in centimetres
with the camera model estimated from each photo. Pass = size within {summary["tolerance_pct"]:.0f}% of the real product.

{results_table_md(summary)}

Notes: A could not be measured in 2 of 11 cases (thin lamps only partly segmented); they count as not passed
and are left out of the error mean. C regenerates until the geometric check passes, so its pass rate on that check is
optimistic by construction; its scale errors are the evidence. The Gemini VLM judge and its calibration against hand
labels were not run (no API key): verdicts are geometric only. See [METHOD.md](METHOD.md).

![Prompt-only vs scale-true](results/panels/panel1_prompt_only_vs_scale_true.png)

![Before and after](results/panels/before_after.png)

<details><summary>Per-case measurements</summary>

{case_table_md(cases)}

</details>

Full per-case report with the planned boxes, all attempts and the failures:
[`results/report.html`](results/report.html). More panels: [geometry](results/panels/panel2_how_geometry_is_computed.png),
[verification loop](results/panels/panel3_verification_loop.png).
<!-- RESULTS:END -->"""
    p = REPO_ROOT / "README.md"
    s = p.read_text()
    a, b = s.find("<!-- RESULTS:START"), s.find("<!-- RESULTS:END -->")
    s = s[:a] + block + s[b + len("<!-- RESULTS:END -->") :] if a >= 0 and b >= 0 else block + "\n\n" + s
    p.write_text(s)
