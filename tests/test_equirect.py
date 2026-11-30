import numpy as np
import pytest

from scaletrue.datasets.equirect import render_perspective


def test_horizon_lands_where_pitch_says():
    """A panorama whose upper half is white: in a view pitched down by p the horizon must
    appear at v = cy - f * tan(p) (above the image centre)."""
    pano = np.zeros((1024, 2048, 3), np.uint8)
    pano[:512] = 255
    pitch = -11.0
    img, K = render_perspective(pano, 600, 400, 80, yaw_deg=0, pitch_deg=pitch)
    col = img[:, 300, 0].astype(float)
    v_edge = np.argmax(col < 128)  # first dark row from top
    v_expected = K[1, 2] - K[1, 1] * np.tan(np.radians(-pitch))
    assert v_edge == pytest.approx(v_expected, abs=2)


def test_turning_right_moves_content_left():
    pano = np.zeros((512, 1024, 3), np.uint8)
    pano[:, 512 + 40 : 512 + 60] = 255  # a bright stripe slightly right of yaw 0
    img0, _ = render_perspective(pano, 400, 300, 60, 0, 0)
    img1, _ = render_perspective(pano, 400, 300, 60, 10, 0)
    x0 = np.mean(np.where(img0[150, :, 0] > 128))
    x1 = np.mean(np.where(img1[150, :, 0] > 128))
    assert x0 > 200 and x1 < x0
