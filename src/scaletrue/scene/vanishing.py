"""Line segments -> vanishing points -> focal length, camera up vector, Manhattan frame.

Method
1. LSD line segments (OpenCV).
2. Vertical vanishing point: length-weighted RANSAC over near-vertical segments, refined
   by weighted least squares. This needs no intrinsics.
3. Focal length + horizontal Manhattan directions: for every candidate focal length f the
   vertical VP gives the up vector u(f). We rotate an orthogonal pair of horizontal
   directions (d1, d2) about u and score how well all segments' interpretation planes
   contain one of {u, d1, d2}. With the wrong f the three families cannot be mutually
   orthogonal at once, so the score peaks at the right f. The principal point is assumed
   to be the image centre and pixels square (true for unmodified photos).
4. Uncertainty: bootstrap over segments gives sigma_f. A weak or one-point-perspective
   view (flat score profile) is fused with a field-of-view prior instead of trusted.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

DEG = np.pi / 180


@dataclass
class Segments:
    p1: np.ndarray  # (N,2) pixels
    p2: np.ndarray  # (N,2)

    @property
    def length(self) -> np.ndarray:
        return np.linalg.norm(self.p2 - self.p1, axis=1)

    @property
    def mid(self) -> np.ndarray:
        return 0.5 * (self.p1 + self.p2)

    def __len__(self) -> int:
        return len(self.p1)

    def subset(self, m: np.ndarray) -> Segments:
        return Segments(self.p1[m], self.p2[m])


@dataclass
class CameraEstimate:
    f: float
    f_sigma: float
    f_source: str  # "vanishing_points", "vp+prior", "prior"
    cx: float
    cy: float
    up: np.ndarray  # world up in camera frame
    d1: np.ndarray  # horizontal Manhattan direction 1 (camera frame)
    d2: np.ndarray  # horizontal Manhattan direction 2
    vp_vertical: np.ndarray  # homogeneous pixel coords (may be at infinity)
    vp_h1: np.ndarray
    vp_h2: np.ndarray
    family: np.ndarray  # per segment: 0 vertical, 1 d1, 2 d2, -1 none
    samples: list = field(default_factory=list)  # bootstrap cameras {f, cx, cy, up}
    score_profile: dict = field(default_factory=dict)  # f grid -> normalised score
    diagnostics: dict = field(default_factory=dict)

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.f, 0, self.cx], [0, self.f, self.cy], [0, 0, 1.0]])


def detect_segments(rgb: np.ndarray, min_len_frac: float = 0.015) -> Segments:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    lsd = cv2.createLineSegmentDetector(cv2.LSD_REFINE_STD)
    lines = lsd.detect(gray)[0]
    if lines is None:
        return Segments(np.zeros((0, 2)), np.zeros((0, 2)))
    lines = lines.reshape(-1, 4).astype(float)
    seg = Segments(lines[:, :2], lines[:, 2:])
    diag = np.hypot(*rgb.shape[:2])
    return seg.subset(seg.length >= min_len_frac * diag)


# ----------------------------------------------------------------------------- vertical VP


def _homog_lines(seg: Segments, c: np.ndarray, s: float) -> np.ndarray:
    a = np.c_[(seg.p1 - c) / s, np.ones(len(seg))]
    b = np.c_[(seg.p2 - c) / s, np.ones(len(seg))]
    L = np.cross(a, b)
    return L / np.linalg.norm(L[:, :2], axis=1, keepdims=True)


def _vp_angles(seg: Segments, v: np.ndarray, c: np.ndarray, s: float) -> np.ndarray:
    """Angle (rad) between each segment and the line from its midpoint to VP v (normalised
    homogeneous coords, may be at infinity)."""
    m = (seg.mid - c) / s
    q = np.c_[v[0] - v[2] * m[:, 0], v[1] - v[2] * m[:, 1]]
    t = seg.p2 - seg.p1
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    qn = np.linalg.norm(q, axis=1)
    cos = np.abs((q * t).sum(1)) / np.maximum(qn, 1e-12)
    return np.arccos(np.clip(cos, 0, 1))


def _refine_vp(L: np.ndarray, w: np.ndarray) -> np.ndarray:
    M = (L * w[:, None]).T @ L
    _, vecs = np.linalg.eigh(M)
    v = vecs[:, 0]
    return v / np.linalg.norm(v)


def vertical_vp(
    seg: Segments,
    size: tuple[int, int],
    max_tilt_deg: float = 25.0,
    thresh_deg: float = 1.5,
    iters: int = 1500,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Returns (v in normalised homogeneous coords, inlier mask over all segments)."""
    rng = rng or np.random.default_rng(0)
    W, H = size
    c = np.array([W / 2, H / 2])
    s = max(W, H) / 2
    d = seg.p2 - seg.p1
    tilt = np.degrees(np.arctan2(np.abs(d[:, 0]), np.abs(d[:, 1])))
    cand = np.where(tilt < max_tilt_deg)[0]
    if len(cand) < 4:
        raise RuntimeError("not enough near-vertical segments for a vertical vanishing point")
    L = _homog_lines(seg, c, s)
    w = seg.length
    p = w[cand] / w[cand].sum()
    best_score, best_v = -1.0, None
    sub = seg.subset(cand)
    for _ in range(iters):
        i, j = rng.choice(cand, 2, replace=False, p=p)
        v = np.cross(L[i], L[j])
        n = np.linalg.norm(v)
        if n < 1e-12:
            continue
        v /= n
        inl = _vp_angles(sub, v, c, s) < thresh_deg * DEG
        score = w[cand][inl].sum()
        if score > best_score:
            best_score, best_v = score, v
    for _ in range(3):  # refine + re-collect inliers
        inl_c = _vp_angles(sub, best_v, c, s) < thresh_deg * DEG
        best_v = _refine_vp(L[cand][inl_c], w[cand][inl_c])
    inl = np.zeros(len(seg), bool)
    inl[cand[_vp_angles(sub, best_v, c, s) < thresh_deg * DEG]] = True
    return best_v, inl


# ----------------------------------------------------------------- focal + Manhattan frame


def _interp_normals(seg: Segments, c: np.ndarray, f: float) -> np.ndarray:
    a = np.c_[(seg.p1 - c) / f, np.ones(len(seg))]
    b = np.c_[(seg.p2 - c) / f, np.ones(len(seg))]
    N = np.cross(a, b)
    return N / np.linalg.norm(N, axis=1, keepdims=True)


def _up_from_vp(v: np.ndarray, s: float, f: float) -> np.ndarray:
    u = np.array([v[0] * s / f, v[1] * s / f, v[2]])
    u /= np.linalg.norm(u)
    return -u if u[1] > 0 else u


def _horizontal_basis(u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    e1 = np.cross(u, [0.0, 0.0, 1.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(u, e1)
    return e1, e2


def _score_for_f(N, w, u, phis, sigma):
    """Best Manhattan score over rotation angles phi for fixed up u. Returns (score, phi)."""
    e1, e2 = _horizontal_basis(u)
    D1 = np.cos(phis)[:, None] * e1 + np.sin(phis)[:, None] * e2  # (m,3)
    D2 = -np.sin(phis)[:, None] * e1 + np.cos(phis)[:, None] * e2
    a1 = np.arcsin(np.clip(np.abs(N @ D1.T), 0, 1))  # (n,m)
    a2 = np.arcsin(np.clip(np.abs(N @ D2.T), 0, 1))
    au = np.arcsin(np.clip(np.abs(N @ u), 0, 1))[:, None]
    g = np.exp(-0.5 * (np.minimum(np.minimum(a1, a2), au) / sigma) ** 2)
    sc = (w[:, None] * g).sum(0)
    k = int(np.argmax(sc))
    return float(sc[k]), float(phis[k])


def _shift_vp(v: np.ndarray, delta: np.ndarray) -> np.ndarray:
    """Re-express a normalised homogeneous VP relative to a principal point moved by
    -delta (delta = (c_old - c_new) / s)."""
    return np.array([v[0] + v[2] * delta[0], v[1] + v[2] * delta[1], v[2]])


def estimate_camera(
    seg: Segments,
    size: tuple[int, int],
    hfov_range_deg: tuple[float, float] = (35.0, 115.0),
    prior_hfov_deg: tuple[float, float] = (70.0, 15.0),
    sigma_deg: float = 1.0,
    n_boot: int = 30,
    f_sigma_floor_rel: float = 0.0,
    level_pitch_deg: float = 1.5,
    cy_search_frac: float = 0.3,
    rng: np.random.Generator | None = None,
) -> CameraEstimate:
    """See module docstring. If the image is level (vertical VP at infinity: verticals are
    parallel, typical of tripod or 'upright-corrected' real-estate photos) the principal
    point row cy is searched jointly with f: in a level image the horizon row equals cy and
    is observable from the horizontal vanishing points, whereas assuming the image centre
    would bias both f and every height measurement."""
    rng = rng or np.random.default_rng(0)
    W, H = size
    c0 = np.array([W / 2, H / 2])
    s = max(W, H) / 2
    v_vert, vert_inl = vertical_vp(seg, size, rng=rng)

    f_prior = (W / 2) / np.tan(np.radians(prior_hfov_deg[0]) / 2)
    f_lo = (W / 2) / np.tan(np.radians(prior_hfov_deg[0] + prior_hfov_deg[1]) / 2)
    f_hi = (W / 2) / np.tan(np.radians(max(prior_hfov_deg[0] - prior_hfov_deg[1], 5)) / 2)
    f_prior_sigma = 0.5 * (f_hi - f_lo)

    pitch0 = np.degrees(np.arcsin(abs(_up_from_vp(v_vert, s, f_prior)[2])))
    level = pitch0 < level_pitch_deg
    if level:
        cys = c0[1] + np.arange(-cy_search_frac, cy_search_frac + 1e-9, 0.01) * H
    else:
        cys = np.array([c0[1]])

    sigma = sigma_deg * DEG
    w = seg.length
    phis_coarse = np.arange(0, 90, 1.0 if level else 0.5) * DEG

    def grid(idx, cys_, hfovs_, v_vert_=None):
        v_vert_ = v_vert if v_vert_ is None else v_vert_
        f_grid_ = (W / 2) / np.tan(np.radians(hfovs_) / 2)
        out = np.empty((len(cys_), len(f_grid_)))
        sub = seg.subset(idx)
        for i, cy in enumerate(cys_):
            c = np.array([c0[0], cy])
            v = _shift_vp(v_vert_, (c0 - c) / s)
            for k, f in enumerate(f_grid_):
                N = _interp_normals(sub, c, f)
                out[i, k], _ = _score_for_f(N, w[idx], _up_from_vp(v, s, f), phis_coarse, sigma)
        return out

    all_idx = np.arange(len(seg))
    hfovs = np.arange(hfov_range_deg[0], hfov_range_deg[1] + 1e-9, 1.0 if level else 0.5)
    G = grid(all_idx, cys, hfovs)
    i_best, k_best = np.unravel_index(int(np.argmax(G)), G.shape)
    # an optimum at (or within 3 deg of) the search boundary is not a peak: the score is
    # still rising, typical of degenerate line configurations (e.g. floorboards only)
    at_edge = bool(hfovs[k_best] <= hfov_range_deg[0] + 3 or hfovs[k_best] >= hfov_range_deg[1] - 3)
    if level:  # refine locally on a finer grid
        cys_f = cys[i_best] + np.arange(-12, 12.1, 2.0)
        hf_f = np.clip(hfovs[k_best] + np.arange(-3, 3.01, 0.25), *hfov_range_deg)
        Gf = grid(all_idx, cys_f, hf_f)
        i2, k2 = np.unravel_index(int(np.argmax(Gf)), Gf.shape)
        cy_best, hfov_best = float(cys_f[i2]), float(hf_f[k2])
        boot_cys = cy_best + np.arange(-20, 20.1, 2.0)
        boot_hf = np.clip(hfov_best + np.arange(-4, 4.01, 0.5), *hfov_range_deg)
    else:
        cy_best, hfov_best = float(cys[0]), float(hfovs[k_best])
        boot_cys, boot_hf = cys, hfovs
    prof = G[i_best] / G[i_best].max()

    boots_f, boots_cy, boots_v = [], [], []
    for _ in range(n_boot):
        # resample segments and re-estimate the vertical VP too: its uncertainty is often
        # the dominant term for f (it sits far outside the image when pitch is small)
        idx = rng.choice(all_idx, len(all_idx), replace=True)
        try:
            v_b, _ = vertical_vp(seg.subset(idx), size, iters=400, rng=rng)
        except RuntimeError:
            continue
        Gb = grid(idx, boot_cys, boot_hf, v_b)
        ib, kb = np.unravel_index(int(np.argmax(Gb)), Gb.shape)
        boots_f.append((W / 2) / np.tan(np.radians(boot_hf[kb]) / 2))
        boots_cy.append(boot_cys[ib])
        boots_v.append(v_b)
    boots_f, boots_cy = np.array(boots_f), np.array(boots_cy)
    f_vp = float((W / 2) / np.tan(np.radians(hfov_best) / 2))
    f_vp_sigma_boot = float(np.std(boots_f)) if len(boots_f) > 2 else float("inf")
    f_vp_sigma = float(max(f_vp_sigma_boot, 0.005 * f_vp, f_sigma_floor_rel * f_vp))
    cy_sigma = float(np.std(boots_cy)) if level else 0.0

    if at_edge or f_vp_sigma / f_vp > 0.2:
        f, f_sigma, f_source = f_prior, f_prior_sigma, "prior"
    elif f_vp_sigma_boot / f_vp > 0.05:
        wv, wp = 1 / f_vp_sigma**2, 1 / f_prior_sigma**2
        f = (f_vp * wv + f_prior * wp) / (wv + wp)
        f_sigma = (wv + wp) ** -0.5
        f_source = "vp+prior"
    else:
        f, f_sigma, f_source = f_vp, f_vp_sigma, "vanishing_points"

    # Final Manhattan frame at the chosen (f, cy), with a fine phi search.
    c = np.array([c0[0], cy_best])
    v_c = _shift_vp(v_vert, (c0 - c) / s)
    u = _up_from_vp(v_c, s, f)
    N = _interp_normals(seg, c, f)
    _, phi = _score_for_f(N, w, u, np.arange(0, 90, 0.05) * DEG, sigma)
    e1, e2 = _horizontal_basis(u)
    d1 = np.cos(phi) * e1 + np.sin(phi) * e2
    d2 = -np.sin(phi) * e1 + np.cos(phi) * e2
    ang = np.stack([np.arcsin(np.clip(np.abs(N @ x), 0, 1)) for x in (u, d1, d2)], 1)
    fam = np.argmin(ang, 1)
    fam[ang.min(1) > 2 * sigma_deg * DEG] = -1

    K = np.array([[f, 0, c[0]], [0, f, c[1]], [0, 0, 1.0]])

    def vp_img(d: np.ndarray) -> np.ndarray:
        p = K @ d
        return p / np.linalg.norm(p)

    # Monte-Carlo camera samples for downstream uncertainty propagation. When the focal
    # length comes (partly) from the prior, f is drawn from the final Gaussian instead.
    samples = []
    boot_std = float(np.std(boots_f)) if len(boots_f) > 1 else 0.0
    for b in range(len(boots_f)):
        if f_source == "vanishing_points":  # bootstrap spread + the missing (floor) variance
            extra = np.sqrt(max(f_sigma**2 - boot_std**2, 0.0))
            f_b = float(boots_f[b] + rng.normal(0, extra))
        else:
            f_b = float(rng.normal(f, f_sigma))
        f_b = max(f_b, 0.2 * W)
        cy_b = float(boots_cy[b]) if level else float(c[1])
        c_b = np.array([c0[0], cy_b])
        u_b = _up_from_vp(_shift_vp(boots_v[b], (c0 - c_b) / s), s, f_b)
        samples.append({"f": float(f_b), "cx": float(c0[0]), "cy": cy_b, "up": u_b.tolist()})

    return CameraEstimate(
        f=float(f),
        f_sigma=float(f_sigma),
        f_source=f_source,
        cx=float(c[0]),
        cy=float(c[1]),
        up=u,
        d1=d1,
        d2=d2,
        vp_vertical=vp_img(u),
        vp_h1=vp_img(d1),
        vp_h2=vp_img(d2),
        family=fam,
        samples=samples,
        score_profile={"hfov_deg": hfovs.tolist(), "score": prof.tolist()},
        diagnostics={
            "n_segments": len(seg),
            "n_vertical_inliers": int(vert_inl.sum()),
            "family_length_px": {k: float(w[fam == i].sum()) for i, k in enumerate(["vertical", "h1", "h2"])},
            "unassigned_length_px": float(w[fam == -1].sum()),
            "level_image": bool(level),
            "principal_point_row": float(cy_best),
            "principal_point_row_sigma": cy_sigma,
            "principal_point_row_offset_px": float(cy_best - c0[1]),
            "f_vp": f_vp,
            "f_vp_sigma_bootstrap": f_vp_sigma_boot,
            "f_sigma_floor_rel": f_sigma_floor_rel,
            "f_vp_at_grid_edge": bool(at_edge),
            "hfov_vp_deg": float(2 * np.degrees(np.arctan(W / 2 / f_vp))),
            "bootstrap_hfov_deg": [float(2 * np.degrees(np.arctan(W / 2 / b))) for b in boots_f],
            "f_prior": float(f_prior),
            "f_prior_sigma": float(f_prior_sigma),
        },
    )


def horizon_line(K: np.ndarray, up: np.ndarray) -> np.ndarray:
    """Image line (a,b,c) of the horizon: points p with (K^-1 p) . up = 0."""
    return np.linalg.inv(K).T @ up
