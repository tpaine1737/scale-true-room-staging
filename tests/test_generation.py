import numpy as np
import pytest

from scaletrue.generation.base import generate_edit
from scaletrue.generation.composite import composite
from scaletrue.generation.mock_backend import MockBackend


def _room(H=240, W=360, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.integers(40, 200, (H // 8, W // 8, 3)).astype(np.uint8)
    import cv2

    return cv2.resize(base, (W, H), interpolation=cv2.INTER_CUBIC)


def test_composite_restores_outside_and_keeps_oversized_object():
    orig = _room()
    H, W = orig.shape[:2]
    plan = np.zeros((H, W), bool)
    plan[100:160, 150:210] = True
    # generated frame: global exposure change + an object larger than planned
    gen = np.clip(orig.astype(np.float32) * 1.08 + 5, 0, 255).astype(np.uint8)
    gen[92:168, 142:218] = (30, 30, 30)
    out, _, info = composite(orig, gen, plan)
    far = np.ones((H, W), bool)
    far[60:200, 110:250] = False
    assert np.abs(out[far].astype(int) - orig[far].astype(int)).max() == 0  # untouched far away
    assert info["drift_outside_zone_mean_abs_after_align_color"] < 1.5  # exposure change undone
    assert out[95:100, 155:205].max() < 60  # the part of the object beyond the plan is kept (dark)
    assert info["composite_beyond_plan_px"] > 0


def test_generate_edit_caches(tmp_path, monkeypatch):
    monkeypatch.setattr("scaletrue.generation.base.CACHE_DIR", tmp_path)
    img = _room()
    mask = np.zeros(img.shape[:2], bool)
    mask[50:80, 60:90] = True
    r1 = generate_edit(img, mask, "p", [], MockBackend())
    r2 = generate_edit(img, mask, "p", [], MockBackend())
    assert not r1.cache_hit and r2.cache_hit and r1.key == r2.key
    r3 = generate_edit(img, mask, "p", [], MockBackend(), salt="retry")
    assert r3.key != r1.key
    assert (r1.image[mask] == (120, 110, 100)).all()


@pytest.mark.parametrize("scale", [0.8, 1.25])
def test_mock_scaled_object(scale):
    img = _room()
    mask = np.zeros(img.shape[:2], bool)
    mask[100:160, 150:210] = True
    out, _ = MockBackend(scale=scale).run(img, mask, "", [], None)
    painted = (out == (120, 110, 100)).all(-1)
    ys = np.nonzero(painted.any(1))[0]
    assert np.ptp(ys) + 1 == pytest.approx(60 * scale, abs=2)
