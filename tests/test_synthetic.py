"""The synthetic cylinder renderer (P7's ground truth) and the validation harness built on it.

Expected values come from the synthetic prototype's report and the scene's stated constants, never from
re-running the renderer's own maths.
"""
import math

import cv2
import numpy as np
import pytest

from bottle_unroll.unroll import unroll
from tools import synthetic


def tile_shifts(unrolled, reference, tile=128):
    """Per-tile phase-correlation shift (px) on the Laplacian, so shading doesn't matter ."""
    lap = lambda x: cv2.Laplacian(cv2.cvtColor(x, cv2.COLOR_BGR2GRAY).astype(np.float32), cv2.CV_32F, ksize=3)
    a, b = lap(unrolled), lap(reference)
    window = cv2.createHanningWindow((tile, tile), cv2.CV_32F)
    shifts = []
    for y in range(0, a.shape[0] - tile + 1, tile):
        for x in range(0, a.shape[1] - tile + 1, tile):
            pa, pb = a[y:y + tile, x:x + tile], b[y:y + tile, x:x + tile]
            if pb.std() < 5:
                continue
            (dx, dy), response = cv2.phaseCorrelate(pb, pa, window)
            if response > 0.1:
                shifts.append((dx, dy))
    return np.array(shifts)


def test_true_pose_unroll_returns_the_texture_to_prototype_precision():
    truth = synthetic.scene(taper_deg=0.0)
    view = synthetic.render_view(truth, 0)
    vt = truth.views[0]
    step = 1.0 / truth.texture_px_per_unit
    theta = np.arange(-math.radians(60), math.radians(60), step)       # local theta, the usable band
    h = np.arange(0, truth.label_h, step)                               # label height
    unrolled = unroll(view, vt.pose, theta[None, :], (h - vt.h_offset)[:, None])

    tex = np.concatenate([truth.texture, truth.texture[:, :2]], axis=1)
    cols = np.broadcast_to(np.mod(theta + vt.azimuth, 2 * np.pi) * truth.texture_px_per_unit - 0.5, unrolled.shape[:2])
    rows = np.broadcast_to((h * truth.texture_px_per_unit - 0.5)[:, None], unrolled.shape[:2])
    reference = cv2.remap(tex, cols.astype(np.float32), rows.astype(np.float32), cv2.INTER_LINEAR)

    shifts = tile_shifts(unrolled, reference)
    assert len(shifts) > 40
    rms = float(np.sqrt((shifts ** 2).sum(axis=1).mean()))
    assert rms < 0.3                     # prototype: 0.18-0.21 px RMS at the true pose
    assert np.abs(shifts).max() < 1.5    # prototype: max <= 1 px


def test_render_is_sample_like_and_deterministic_with_a_busy_variant():
    views, truth = synthetic.render(scale=0.25)
    again, _ = synthetic.render(scale=0.25)
    busy, _ = synthetic.render(background="busy", scale=0.25)
    assert len(views) == 4 and all(np.array_equal(a, b) for a, b in zip(views, again))
    assert views[0].shape == (512, 612, 3) and truth.f == pytest.approx(2700 * 0.25)

    # scene: dTheta 85/97/80/98 deg, 3 deg look-down, axis +12.3/-6.1/+3.3/-10.2 % of W off-centre
    assert truth.delta_theta_deg == pytest.approx((85, 97, 80, 98))
    assert [v.tilt_deg for v in truth.views] == pytest.approx([-3.0] * 4, abs=0.05)
    assert [v.axis_offset_frac_w * 100 for v in truth.views] == pytest.approx([12.3, -6.1, 3.3, -10.2], abs=0.1)

    for view, busy_view in zip(views, busy):
        hsv = cv2.cvtColor(view, cv2.COLOR_BGR2HSV)
        magenta = cv2.inRange(hsv, (140, 120, 80), (165, 255, 255)) > 0
        assert 0.002 < magenta.mean() < 0.05                        # the lid, and nothing else
        background = np.concatenate([view[:, :40], view[:, -40:]], axis=1)
        assert np.median(background) < 80                          # dark, like the real rig
        assert np.median(np.concatenate([busy_view[:, :40], busy_view[:, -40:]], axis=1)) > 60
        assert not np.array_equal(view, busy_view)
