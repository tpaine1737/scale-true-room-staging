"""Command line entry points. Each pipeline stage runs on its own."""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console
from rich.table import Table

app = typer.Typer(add_completion=False, no_args_is_help=True)
console = Console()


@app.command("prepare-rooms")
def prepare_rooms(only: list[str] = typer.Option(None, help="room ids to (re)build")) -> None:
    """Download / render the room images listed in configs/rooms.yaml."""
    from scaletrue.datasets.prepare import prepare_all

    for p in prepare_all(only=only):
        console.print(f"[green]ok[/] {p}")


@app.command("scene")
def scene(room_dirs: list[Path]) -> None:
    """Measure camera, floor plane, metric scale and light for one or more rooms."""
    from scaletrue.scene.pipeline import measure_scene

    for rd in room_dirs:
        r = measure_scene(rd)
        _print_scene(r)


def _print_scene(r: dict) -> None:
    c, fz = r["camera"], r["scale"]["fused"]
    t = Table(title=f"scene: {r['room_id']}", show_lines=False)
    t.add_column("quantity")
    t.add_column("value")
    t.add_row(
        "focal / HFOV",
        f"{c['f_px']:.0f} +- {c['f_sigma_px']:.0f} px / {c['hfov_deg']:.1f} deg ({c['f_source']})",
    )
    t.add_row("pitch / roll", f"{c['pitch_deg']:+.2f} / {c['roll_deg']:+.2f} deg")
    t.add_row(
        "camera height",
        f"{r['floor_plane']['camera_height_m']:.3f} +- {r['floor_plane']['camera_height_sigma_m']:.3f} m",
    )
    for s in r["scale"]["sources"]:
        t.add_row(f"  source {s['name']}", f"{s['h_m']:.3f} +- {s['sigma_m']:.3f} m")
    t.add_row("consistency", f"chi2={fz['chi2']:.2f} dof={fz['dof']} p={fz['p_value']:.2f}")
    for e in fz["leave_one_out"]:
        if e.get("predicted_size_m"):
            t.add_row(
                f"  LOO {e['held_out']}",
                f"{100 * e['predicted_size_m']:.1f} cm vs assumed "
                f"{100 * e['assumed_size_m']:.1f} cm ({e['size_error_pct']:+.1f}%)",
            )
        else:
            t.add_row(
                f"  LOO {e['held_out']}",
                f"h {e['h_held_out_m']:.3f} vs others {e['h_from_others_m']:.3f} m "
                f"({e['h_error_pct']:+.1f}%)",
            )
    dc = r["scale"]["metric_depth_check"]
    t.add_row("depth-plane vs VP normal", f"{dc['angle_to_vp_up_deg']:.2f} deg")
    li = r["light"]
    t.add_row(
        "light", f"{li['source']} az={li['azimuth_deg']} conf={li['confidence']} hard={li['hard_shadows']}"
    )
    g = r.get("ground_truth_check")
    if g:
        t.add_row("GT focal error", f"{g['f_error_pct']:+.2f}% ({g['f_error_in_sigmas']:+.1f} sigma)")
        t.add_row("GT pitch / roll error", f"{g['pitch_error_deg']:+.2f} / {g['roll_error_deg']:+.2f} deg")
    t.add_row("person detected", str(r["segmentation"]["person_detected"]))
    console.print(t)


@app.command("plan")
def plan(plan_file: Path = typer.Argument(Path("configs/plan_demo.yaml"))) -> None:
    """Plan product placements (geometry only) from a YAML file of requests."""
    from scaletrue.planning.run import run_plan_file

    rows = run_plan_file(plan_file)
    t = Table(title=f"placement plans ({plan_file})")
    for col in ("room", "label", "result", "expected", "target px", "reasons / warnings"):
        t.add_column(col)
    for r in rows:
        res = "[green]accepted[/]" if r["accepted"] else "[red]rejected[/]"
        tp = r.get("target_px")
        sg = r.get("target_sigma_px")
        t.add_row(
            r["room"],
            r["label"],
            res,
            r.get("expected", ""),
            f"{tp:.0f} +- {sg:.0f}" if tp and sg else "",
            "; ".join(r.get("reasons", []) + [f"(w) {w}" for w in r.get("warnings", [])]),
        )
    console.print(t)


@app.command("generate")
def generate(
    cases: list[str] = typer.Argument(..., help="room_id/plan_label, or 'accepted' for all accepted plans"),
    variant: str = typer.Option("B", help="A = plain prompt, B = guided (planned box + mask)"),
    backend: str = typer.Option("codex", help="codex | mock"),
    parallel: int = typer.Option(3, help="concurrent backend calls"),
) -> None:
    """Generate planned placements (Codex built-in image_gen = GPT Image 2 by default)."""
    import json
    from concurrent.futures import ThreadPoolExecutor, as_completed

    from scaletrue.core.io import REPO_ROOT
    from scaletrue.generation.run import generate_case

    todo = []
    for c in cases:
        if c == "accepted":
            rows = json.loads((REPO_ROOT / "runs" / "plan" / "summary.json").read_text())
            todo += [(r["room"], r["label"]) for r in rows if r["accepted"]]
        else:
            todo.append(tuple(c.split("/", 1)))
    with ThreadPoolExecutor(max_workers=parallel) as ex:
        futs = {ex.submit(generate_case, r, lab, variant, backend): (r, lab) for r, lab in todo}
        for f in as_completed(futs):
            r, lab = futs[f]
            try:
                rec = f.result()
                ci = rec["composite"]
                console.print(
                    f"[green]ok[/] {r}/{lab} {variant}: {rec['seconds']:.0f}s "
                    f"{'(cache)' if rec['cache_hit'] else ''} drift raw "
                    f"{ci.get('drift_outside_zone_mean_abs_raw', 0):.1f} -> "
                    f"{ci.get('drift_outside_zone_mean_abs_after_align_color', 0):.1f}, "
                    f"beyond plan {ci.get('composite_beyond_plan_px', 0)} px"
                )
            except Exception as e:  # noqa: BLE001
                console.print(f"[red]failed[/] {r}/{lab}: {e!r}")


@app.command("eval")
def eval_cmd(parallel: int = typer.Option(2, help="cases in parallel (each runs A next to B/C)")) -> None:
    """Run the A/B/C evaluation (configs/eval_cases.yaml) and print the summary."""
    import json

    from scaletrue.eval.run import run_eval

    console.print_json(json.dumps(run_eval(parallel=parallel)))


@app.command("report")
def report_cmd() -> None:
    """Build results/report.html, the panels and the README results block from runs/."""
    from scaletrue.eval.report import build_panels, build_report, update_readme

    console.print(f"report: {build_report()}")
    console.print(f"panels: {build_panels()}")
    update_readme()
    console.print("README results block updated")


@app.command("compact")
def compact_cmd() -> None:
    """Store generation images in runs/ as JPEG q93 (keeps the repo small)."""
    from scaletrue.eval.report import compact_runs

    console.print(f"converted {compact_runs()} PNGs to JPEG")


if __name__ == "__main__":
    app()
