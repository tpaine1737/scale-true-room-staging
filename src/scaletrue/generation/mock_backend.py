"""Deterministic offline backend for tests: paints the masked region with a flat colour
(optionally a scaled version of it), so the whole loop can run without any API."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from scaletrue.generation.base import Ref


class MockBackend:
    name = "mock"
    model = "mock-fill"

    def __init__(self, scale: float = 1.0, color=(120, 110, 100)):
        self.scale = scale  # >1 draws the object too large, <1 too small (to test the loop)
        self.color = color

    def run(
        self, image: np.ndarray, mask: np.ndarray | None, prompt: str, refs: list[Ref], workdir: Path
    ) -> tuple[np.ndarray, dict]:
        out = image.copy()
        if mask is None or not mask.any():
            return out, {"usage": {}}
        m = mask.astype(np.uint8)
        if self.scale != 1.0:  # scale about the mask's bottom-centre (its floor contact)
            ys, xs = np.nonzero(m)
            cx, by = xs.mean(), ys.max()
            A = np.array([[self.scale, 0, cx * (1 - self.scale)], [0, self.scale, by * (1 - self.scale)]])
            m = cv2.warpAffine(m, A, (m.shape[1], m.shape[0]), flags=cv2.INTER_NEAREST)
        out[m > 0] = self.color
        return out, {"usage": {}}
