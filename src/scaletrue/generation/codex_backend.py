"""Codex CLI backend: the built-in `image_gen` tool (GPT Image 2) driven by `codex exec`.

The built-in tool edits attached images but takes no explicit mask, so the mask is
communicated through a guide image (planned wireframe drawn into the photo) and enforced
afterwards by compositing (see composite.py). Runs on the user's Codex sign-in: there is
no per-call price in the response, so usage tokens and wall time are logged instead.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

from scaletrue.generation.base import Ref

CODEX_HOME = Path(os.environ.get("CODEX_HOME", Path.home() / ".codex"))

WRAPPER = """Use the built-in image_gen tool exactly once to edit an image. Do not write, read or run any code
and do not open any files: everything you need is in this message and the attached images.

{prompt}

When the image is saved, reply with only the absolute path of the generated image file."""


def _codex_version() -> str:
    try:
        return subprocess.run(
            ["codex", "--version"], capture_output=True, text=True, timeout=30
        ).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


class CodexImageGen:
    name = "codex_image_gen"
    model = "gpt-image-2 (Codex built-in image_gen)"

    def __init__(self, reasoning_effort: str = "low", timeout_s: int = 900):
        self.reasoning_effort = reasoning_effort
        self.timeout_s = timeout_s
        self.version = _codex_version()

    def run(
        self, image: np.ndarray, mask: np.ndarray | None, prompt: str, refs: list[Ref], workdir: Path
    ) -> tuple[np.ndarray, dict]:
        workdir.mkdir(parents=True, exist_ok=True)
        paths = [workdir / "image_1_edit_target.png"]
        Image.fromarray(image).save(paths[0])
        for k, r in enumerate(refs, start=2):
            p = workdir / f"image_{k}_{re.sub('[^a-z]+', '_', r.role.lower())[:30]}.png"
            Image.fromarray(r.image).save(p)
            paths.append(p)
        text = WRAPPER.format(prompt=prompt)
        (workdir / "codex_prompt.txt").write_text(text)
        cmd = [
            "codex",
            "exec",
            "--json",
            "--skip-git-repo-check",
            "-s",
            "read-only",
            "-C",
            str(workdir),
            "-c",
            f'model_reasoning_effort="{self.reasoning_effort}"',
        ]
        for p in paths:
            cmd += ["-i", str(p)]
        cmd += ["-"]
        proc = subprocess.run(cmd, input=text, capture_output=True, text=True, timeout=self.timeout_s)
        (workdir / "codex_events.jsonl").write_text(proc.stdout)
        thread_id, final_msg, usage, errors = None, "", {}, []
        for line in proc.stdout.splitlines():
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                continue
            t = e.get("type")
            if t == "thread.started":
                thread_id = e.get("thread_id")
            elif t == "item.completed" and e.get("item", {}).get("type") == "agent_message":
                final_msg = e["item"].get("text", "")
            elif t == "turn.completed":
                usage = e.get("usage", {})
            elif t in ("error", "turn.failed"):
                errors.append(e)
        out = None
        m = re.search(r"(/\S+\.png)", final_msg)
        if m and Path(m.group(1)).exists():
            out = Path(m.group(1))
        elif thread_id and (CODEX_HOME / "generated_images" / thread_id).exists():
            cands = sorted((CODEX_HOME / "generated_images" / thread_id).glob("*.png"), key=os.path.getmtime)
            out = cands[-1] if cands else None
        if out is None:
            raise RuntimeError(
                f"codex produced no image (exit {proc.returncode}): {errors or proc.stderr[-800:]}"
            )
        img = np.asarray(Image.open(out).convert("RGB"))
        return img, {
            "usage": usage,
            "thread_id": thread_id,
            "codex_output": "$CODEX_HOME/" + str(out.relative_to(CODEX_HOME))
            if out.is_relative_to(CODEX_HOME)
            else out.name,
            "codex_cli": self.version,
            "orchestrator_reasoning_effort": self.reasoning_effort,
            "n_inputs": len(paths),
        }
