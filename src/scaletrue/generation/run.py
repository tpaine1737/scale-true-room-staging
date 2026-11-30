"""Generate a planned placement and log everything under runs/gen/<room>/<case>/<variant>/."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from PIL import Image

from scaletrue.core.io import REPO_ROOT, dump_json, load_rgb, load_yaml
from scaletrue.generation.base import Ref, generate_edit
from scaletrue.generation.composite import composite, guide_image
from scaletrue.generation.prompts import TEMPLATE_VERSION, guided_prompt, plain_prompt
from scaletrue.planning.product import load_products

OUT = REPO_ROOT / "runs" / "gen"


def get_backend(name: str):
    if name == "codex":
        from scaletrue.generation.codex_backend import CodexImageGen

        return CodexImageGen()
    if name == "mock":
        from scaletrue.generation.mock_backend import MockBackend

        return MockBackend()
    raise ValueError(name)


def generate_case(
    room_id: str,
    label: str,
    variant: str = "B",
    backend: str = "codex",
    attempt: int = 1,
    prompt_override: str | None = None,
    location: str | None = None,
    plan_dir: Path | None = None,
) -> dict:
    """variant "A": plain prompt (no guide, no mask); "B"/"C": guide image + planned mask."""
    plan_dir = plan_dir or REPO_ROOT / "runs" / "plan" / room_id / label
    plan = json.loads((plan_dir / "plan.json").read_text())
    scene_json = json.loads((REPO_ROOT / "runs" / "scene" / room_id / "scene.json").read_text())
    room = load_yaml(REPO_ROOT / "data" / "rooms" / room_id / "room.yaml")
    product = load_products()[plan["product"]["id"]]
    rgb = load_rgb(REPO_ROOT / "data" / "rooms" / room_id / "image.jpg")
    out_dir = OUT / room_id / label / variant / f"attempt_{attempt}"
    out_dir.mkdir(parents=True, exist_ok=True)
    be = get_backend(backend)
    if variant == "A":
        prompt = prompt_override or plain_prompt(product, room["room_type"], location or "in the room")
        refs, mask = [], None
    else:
        prompt = prompt_override or guided_prompt(product, scene_json, room["room_type"])
        guide = guide_image(rgb, plan)
        refs = [Ref(guide, "placement guide")]
        mask = np.asarray(Image.open(plan_dir / "mask_edit.png")) > 0
        Image.fromarray(guide).save(out_dir / "guide.png")
    res = generate_edit(rgb, mask, prompt, refs, be, salt=f"{variant}:{attempt}")
    comp, alpha, cinfo = composite(rgb, res.image, mask)
    (out_dir / "prompt.txt").write_text(prompt + "\n")
    Image.fromarray(res.image).save(out_dir / "raw.png")
    Image.fromarray(comp).save(out_dir / "output.png")
    Image.fromarray((alpha * 255).astype(np.uint8)).save(out_dir / "mask_composite.png")
    rec = {
        "room_id": room_id,
        "case": label,
        "variant": variant,
        "attempt": attempt,
        "product": plan["product"],
        "plan": str(plan_dir.relative_to(REPO_ROOT)),
        "backend": res.backend,
        "model": res.model,
        "template_version": TEMPLATE_VERSION,
        "cache_key": res.key,
        "cache_hit": res.cache_hit,
        "seconds": res.seconds,
        "usage": res.usage,
        "backend_meta": res.meta,
        "raw_size": list(res.raw_size),
        "composite": cinfo,
        "cost_usd": None,
        "cost_note": "Codex sign-in (subscription); no per-call price is returned",
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    dump_json(rec, out_dir / "request.json")
    return rec
