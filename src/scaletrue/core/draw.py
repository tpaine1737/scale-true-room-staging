"""Drawing helpers shared by overlays, the report and the showcase panels."""

from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from scaletrue.core.geometry import project


@lru_cache(maxsize=8)
def font(size: int = 18, bold: bool = False) -> ImageFont.FreeTypeFont:
    from matplotlib import font_manager

    path = font_manager.findfont(
        font_manager.FontProperties(family="DejaVu Sans", weight="bold" if bold else "normal")
    )
    return ImageFont.truetype(path, size)


def text_box(
    img: np.ndarray,
    xy: tuple[float, float],
    text: str,
    size: int = 18,
    fg=(255, 255, 255),
    bg=(0, 0, 0),
    alpha: float = 0.65,
    bold: bool = False,
    anchor: str = "la",
) -> np.ndarray:
    """Draw text with a translucent background box. Returns a new array."""
    im = Image.fromarray(img).convert("RGBA")
    overlay = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    f = font(size, bold)
    box = d.multiline_textbbox(xy, text, font=f, anchor=anchor, spacing=4)
    pad = 5
    d.rectangle([box[0] - pad, box[1] - pad, box[2] + pad, box[3] + pad], fill=(*bg, int(255 * alpha)))
    d.multiline_text(xy, text, font=f, fill=(*fg, 255), anchor=anchor, spacing=4)
    return np.asarray(Image.alpha_composite(im, overlay).convert("RGB"))


def draw_polyline_3d(
    layer: np.ndarray, X: np.ndarray, K: np.ndarray, color, thickness=2, min_z: float = 0.05
) -> None:
    """Draw a 3D polyline (camera frame) into `layer` in place, clipped to z > min_z."""
    H, W = layer.shape[:2]
    uv = project(X, K)
    ok = (X[:, 2] > min_z) & np.all(np.isfinite(uv), axis=1)
    for i in range(len(X) - 1):
        if not (ok[i] and ok[i + 1]):
            continue
        p, q = uv[i], uv[i + 1]
        if max(abs(p).max(), abs(q).max()) > 1e5:
            continue
        r, a, b = cv2.clipLine((0, 0, W, H), tuple(np.round(p).astype(int)), tuple(np.round(q).astype(int)))
        if r:
            cv2.line(layer, a, b, color, thickness, cv2.LINE_AA)


def blend_mask(img: np.ndarray, mask: np.ndarray, color, alpha: float = 0.45) -> np.ndarray:
    out = img.astype(np.float32).copy()
    c = np.array(color, np.float32)
    out[mask] = (1 - alpha) * out[mask] + alpha * c
    return out.astype(np.uint8)


def arrow(img: np.ndarray, p, q, color, thickness=3) -> None:
    cv2.arrowedLine(
        img,
        tuple(np.round(p).astype(int)),
        tuple(np.round(q).astype(int)),
        color,
        thickness,
        cv2.LINE_AA,
        tipLength=0.18,
    )


def colorize_depth(depth: np.ndarray) -> np.ndarray:
    d = depth.astype(np.float32)
    lo, hi = np.percentile(d, 1), np.percentile(d, 99)
    x = np.clip((d - lo) / max(hi - lo, 1e-6), 0, 1)
    x = (255 * (1 - x)).astype(np.uint8)  # near = warm
    return cv2.cvtColor(cv2.applyColorMap(x, cv2.COLORMAP_TURBO), cv2.COLOR_BGR2RGB)


def hstack_pad(images: list[np.ndarray], gap: int = 8, bg=255) -> np.ndarray:
    h = max(i.shape[0] for i in images)
    parts = []
    for k, im in enumerate(images):
        if im.shape[0] < h:
            im = np.pad(im, ((0, h - im.shape[0]), (0, 0), (0, 0)), constant_values=bg)
        parts.append(im)
        if k < len(images) - 1:
            parts.append(np.full((h, gap, 3), bg, np.uint8))
    return np.concatenate(parts, axis=1)


def vstack_pad(images: list[np.ndarray], gap: int = 8, bg=255) -> np.ndarray:
    w = max(i.shape[1] for i in images)
    parts = []
    for k, im in enumerate(images):
        if im.shape[1] < w:
            im = np.pad(im, ((0, 0), (0, w - im.shape[1]), (0, 0)), constant_values=bg)
        parts.append(im)
        if k < len(images) - 1:
            parts.append(np.full((gap, w, 3), bg, np.uint8))
    return np.concatenate(parts, axis=0)
