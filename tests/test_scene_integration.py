"""End-to-end scene measurement on a rendered view with exact ground truth.

Runs the real perception models (cached after the first run), so it is marked slow:
    uv run pytest -m slow
"""

import pytest

from scaletrue.core.io import REPO_ROOT

pytestmark = pytest.mark.slow


def test_lebombo_scene_within_reported_uncertainty(tmp_path):
    from scaletrue.scene.pipeline import measure_scene

    room = REPO_ROOT / "data" / "rooms" / "lebombo_door"
    if not (room / "image.jpg").exists():
        pytest.skip("run `scaletrue prepare-rooms` first")
    r = measure_scene(room, out_dir=tmp_path)
    g = r["ground_truth_check"]
    # the reported focal sigma must cover the true error at 3 sigma
    assert abs(g["f_error_in_sigmas"]) < 3
    assert abs(g["pitch_error_deg"]) < 2.0
    assert abs(g["roll_error_deg"]) < 1.0
    assert not r["segmentation"]["person_detected"]
    assert r["scale"]["fused"]["consistent"]
