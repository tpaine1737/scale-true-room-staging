import numpy as np
import pytest

from scaletrue.core.geometry import (
    K_matrix,
    backproject,
    camera_rotation,
    fit_plane_ransac,
    pitch_roll_from_up,
    pixel_to_floor,
    project,
    up_from_rotation,
    vertical_height,
)


def test_project_backproject_roundtrip():
    K = K_matrix(900, 768, 512)
    X = np.array([[0.3, -0.2, 2.0], [-1.0, 0.5, 4.0]])
    uv = project(X, K)
    r = backproject(uv, K)
    assert np.allclose(r * X[:, 2:3], X)


@pytest.mark.parametrize("pitch,roll", [(-11, 1.0), (0, 0), (8, -3), (-25, 2)])
def test_pitch_roll_convention(pitch, roll):
    up = up_from_rotation(camera_rotation(37, pitch, roll))
    p, r = pitch_roll_from_up(up)
    assert p == pytest.approx(pitch, abs=1e-9)
    assert r == pytest.approx(roll, abs=1e-9)


def test_vertical_height_exact():
    K = K_matrix(800, 768, 512)
    R = camera_rotation(10, -12, 1.5)
    up = up_from_rotation(R)
    h = 1.37
    # door at world (x=0.8, z=3.1) standing on the floor (world y = +h), 2.032 m tall
    base_w = np.array([0.8, h, 3.1])
    top_w = base_w + np.array([0, -2.032, 0])
    pb, pt = project((R.T @ base_w)[None], K)[0], project((R.T @ top_w)[None], K)[0]
    assert vertical_height(pb, pt, K, up, h=h) == pytest.approx(2.032, rel=1e-9)
    # with h = 1 the result is the ratio to camera height
    assert vertical_height(pb, pt, K, up, h=1.0) == pytest.approx(2.032 / h, rel=1e-9)
    # floor point reconstruction
    Xb = pixel_to_floor(pb[None], K, up, h)[0]
    assert np.allclose(Xb, R.T @ base_w)


def test_plane_ransac():
    rng = np.random.default_rng(1)
    n = np.array([0.1, -0.98, 0.15])
    n /= np.linalg.norm(n)
    P = rng.uniform(-3, 3, (2000, 3))
    P -= ((P @ n) + 1.4)[:, None] * n  # project onto plane n.X = -1.4
    P += rng.normal(0, 0.01, P.shape)
    P[:300] += rng.uniform(-1, 1, (300, 3))  # outliers
    nn, d, _inl = fit_plane_ransac(P, thresh=0.03)
    if nn @ n < 0:
        nn, d = -nn, -d
    assert np.degrees(np.arccos(nn @ n)) < 0.5
    assert d == pytest.approx(1.4, abs=0.01)
