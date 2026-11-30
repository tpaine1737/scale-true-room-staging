"""Thin, cached wrappers around the perception models (no generative model here).

* Depth Anything V2 Metric-Indoor (Small, Apache-2.0): per-pixel metric depth in metres.
* Mask2Former Swin-L ADE20K: semantic labels (floor, wall, ceiling, door, window, ...).

Outputs are cached in .cache/ keyed by (model id, image hash) so re-running the scene
step is free and deterministic.
"""

from __future__ import annotations

import os
import threading
from functools import lru_cache

import numpy as np

from scaletrue.core.io import array_sha256, cached_array, cached_npz

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
_LOCK = threading.RLock()  # one model call at a time (MPS is not thread-safe)

DEPTH_MODEL = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"
SEG_MODEL = "facebook/mask2former-swin-large-ade-semantic"
SAM_MODEL = "facebook/sam2.1-hiera-base-plus"

# ADE20K class names grouped into what the pipeline needs.
GROUPS = {
    "floor": ["floor", "rug"],
    "wall": ["wall"],
    "ceiling": ["ceiling"],
    "door": ["door", "screen door"],
    "window": ["windowpane"],
    "curtain": ["curtain"],
    "person": ["person"],
    "furniture": [
        "bed",
        "cabinet",
        "table",
        "chair",
        "sofa",
        "shelf",
        "armchair",
        "seat",
        "desk",
        "wardrobe",
        "chest of drawers",
        "bookcase",
        "coffee table",
        "ottoman",
        "bench",
        "stool",
        "plant",
        "lamp",
        "box",
        "television receiver",
        "counter",
        "kitchen island",
        "refrigerator",
        "stove",
        "sink",
        "bathtub",
        "toilet",
        "radiator",
        "fireplace",
        "buffet",
        "cradle",
        "swivel chair",
        "basket",
        "vase",
        "pool table",
    ],
}


def _device():
    import torch

    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@lru_cache(maxsize=1)
def _depth_model():
    import torch
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    proc = AutoImageProcessor.from_pretrained(DEPTH_MODEL)
    model = AutoModelForDepthEstimation.from_pretrained(DEPTH_MODEL).eval().to(_device())
    torch.set_grad_enabled(False)
    return proc, model


@lru_cache(maxsize=1)
def _seg_model():
    import torch
    from transformers import AutoImageProcessor, Mask2FormerForUniversalSegmentation

    proc = AutoImageProcessor.from_pretrained(SEG_MODEL)
    model = Mask2FormerForUniversalSegmentation.from_pretrained(SEG_MODEL).eval().to(_device())
    torch.set_grad_enabled(False)
    return proc, model


@lru_cache(maxsize=1)
def _sam_model():
    import torch
    from transformers import Sam2Model, Sam2Processor

    proc = Sam2Processor.from_pretrained(SAM_MODEL)
    model = Sam2Model.from_pretrained(SAM_MODEL).eval().to(_device())
    torch.set_grad_enabled(False)
    return proc, model


def sam_box_mask(
    rgb: np.ndarray, box_xyxy: list[float], points: list[list[float]] | None = None
) -> tuple[np.ndarray, float]:
    """SAM 2 mask for a box prompt (+ optional positive points). Returns (mask, iou_score).

    Cached on disk by (image hash, prompt)."""
    import hashlib
    import json

    from PIL import Image

    key = hashlib.sha256(
        (array_sha256(rgb) + json.dumps([np.round(box_xyxy, 1).tolist(), points])).encode()
    ).hexdigest()

    def run():
        import torch

        proc, model = _sam_model()
        kw = {"input_boxes": [[list(map(float, box_xyxy))]]}
        if points:
            kw["input_points"] = [[[list(map(float, p)) for p in points]]]
            kw["input_labels"] = [[[1] * len(points)]]
        inputs = proc(images=Image.fromarray(rgb), return_tensors="pt", **kw).to(model.device)
        with torch.inference_mode():
            out = model(**inputs, multimask_output=False)
        masks = proc.post_process_masks(out.pred_masks.cpu(), inputs["original_sizes"])[0]
        return {
            "mask": masks.reshape(-1, *rgb.shape[:2])[0].numpy().astype(bool),
            "iou": np.float32(torch.as_tensor(out.iou_scores).reshape(-1)[0].item()),
        }

    with _LOCK:
        r = cached_npz(key, run, namespace="sam_" + SAM_MODEL.split("/")[-1])
    return r["mask"].astype(bool), float(r["iou"])


def metric_depth(rgb: np.ndarray) -> np.ndarray:
    """(H,W) float32 depth in metres (planar z-depth)."""
    from PIL import Image

    def run():
        import torch

        proc, model = _depth_model()
        inputs = proc(images=Image.fromarray(rgb), return_tensors="pt").to(model.device)
        with torch.inference_mode():
            out = model(**inputs)
        res = proc.post_process_depth_estimation(out, target_sizes=[rgb.shape[:2]])
        return res[0]["predicted_depth"].float().cpu().numpy().astype(np.float32)

    with _LOCK:
        return cached_array(array_sha256(rgb), run, namespace="depth_" + DEPTH_MODEL.split("/")[-1])


def semantic_labels(rgb: np.ndarray) -> np.ndarray:
    """(H,W) int16 ADE20K label map."""
    from PIL import Image

    def run():
        import torch

        proc, model = _seg_model()
        inputs = proc(images=Image.fromarray(rgb), return_tensors="pt").to(model.device)
        with torch.inference_mode():
            out = model(**inputs)
        lab = proc.post_process_semantic_segmentation(out, target_sizes=[rgb.shape[:2]])[0]
        return lab.cpu().numpy().astype(np.int16)

    with _LOCK:
        return cached_array(array_sha256(rgb), run, namespace="seg_" + SEG_MODEL.split("/")[-1])


@lru_cache(maxsize=1)
def ade_names() -> dict[int, str]:
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(SEG_MODEL)
    return {int(k): v.strip() for k, v in cfg.id2label.items()}


def group_masks(labels: np.ndarray) -> dict[str, np.ndarray]:
    names = ade_names()
    inv: dict[str, list[int]] = {}
    for i, n in names.items():
        inv.setdefault(n, []).append(i)
    out = {}
    for g, cls in GROUPS.items():
        ids = [i for c in cls for i in inv.get(c, [])]
        out[g] = np.isin(labels, ids)
    return out


def model_versions() -> dict[str, str]:
    import torch
    import transformers

    return {
        "depth": DEPTH_MODEL,
        "segmentation": SEG_MODEL,
        "sam": SAM_MODEL,
        "transformers": transformers.__version__,
        "torch": torch.__version__,
    }
