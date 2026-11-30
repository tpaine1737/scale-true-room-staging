import numpy as np
import pytest
from synthetic import make_room_segments

from scaletrue.core.geometry import pitch_roll_from_up
from scaletrue.scene.vanishing import estimate_camera


@pytest.mark.parametrize(
    "hfov,pitch,roll,room_yaw",
    [(80, -10, 1.0, 25), (60, -5, -2.0, 35), (95, -15, 0.5, 20), (70, 3, 0.0, 40)],
)
def test_recovers_focal_pitch_roll(hfov, pitch, roll, room_yaw):
    seg, gt = make_room_segments(hfov=hfov, pitch=pitch, roll=roll, room_yaw=room_yaw)
    cam = estimate_camera(seg, (1536, 1024), n_boot=8)
    p, r = pitch_roll_from_up(cam.up)
    assert cam.f_source == "vanishing_points"
    assert cam.f == pytest.approx(gt["f"], rel=0.03)
    assert p == pytest.approx(pitch, abs=0.5)
    assert r == pytest.approx(roll, abs=0.5)
    assert np.degrees(np.arccos(np.clip(cam.up @ gt["up"], -1, 1))) < 0.5


@pytest.mark.parametrize("cy_offset,hfov", [(70.0, 95.0), (-50.0, 75.0), (0.0, 85.0)])
def test_level_image_recovers_principal_point_row(cy_offset, hfov):
    """Upright-corrected photos: verticals parallel, horizon not at the image centre."""
    seg, gt = make_room_segments(hfov=hfov, pitch=0.0, roll=0.0, room_yaw=30, cy_offset=cy_offset)
    cam = estimate_camera(seg, (1536, 1024), n_boot=5)
    assert cam.diagnostics["level_image"]
    assert cam.cy == pytest.approx(512 + cy_offset, abs=6)
    assert cam.f == pytest.approx(gt["f"], rel=0.03)
