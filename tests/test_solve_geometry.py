"""Solve Geometry's behaviour through run(): direction, the joint (f, tilt) solve's fallbacks and the checks.

Inputs are the synthetic cylinder at half scale, so the truth is exact: f = 1350 px,
dtheta = 85/97/80/98 deg, 3 deg look-down.
"""
import math

import cv2
import numpy as np
import pytest

from bottle_unroll import PipelineError, run
from tools import synthetic

SCALE = 0.5


@pytest.fixture(scope="module")
def straight():
    return synthetic.render(taper_deg=0.0, scale=SCALE)


def _solve_warnings(report):
    return [w["message"] for w in report["warnings"] if w["stage"] == "solve_geometry"]


def test_views_in_reversed_order_are_detected_and_solved_the_same(straight):
    views, truth = straight
    report = run(views[::-1]).report()
    geometry = report["geometry"]
    assert geometry["direction"] == "reversed"
    assert geometry["f_px"] == pytest.approx(truth.f, rel=0.03)
    # given order 4, 3, 2, 1: the pairs are 4->3, 3->2, 2->1 and 1->4, every step negative
    expected = [-80, -97, -85, -98]
    assert [p["dtheta_deg"] for p in geometry["pairs"]] == pytest.approx(expected, abs=0.3)
    assert geometry["loop_sum_deg"] == pytest.approx(-360, abs=0.1)
    assert not _solve_warnings(report)


def test_angle_steps_of_mixed_sign_are_an_error(straight):
    views, _ = straight
    with pytest.raises(PipelineError) as err:
        run([views[0], views[1], views[0], views[1]])      # 1->2 turns one way, 2->1 the other
    assert err.value.stage == "solve_geometry"
    assert err.value.view == 2
    assert "sign" in err.value.message


def test_fewer_than_15_inliers_on_a_non_wrap_pair_is_an_error(straight):
    views, _ = straight
    mirrored = cv2.flip(views[1], 1)                      # same bottle outline, unmatchable print
    with pytest.raises(PipelineError) as err:
        run([views[0], mirrored, views[2], views[3]])
    assert err.value.stage == "solve_geometry"
    assert err.value.view == 1
    assert err.value.value < 15


def test_a_vertical_scale_far_from_1_is_a_warning(straight):
    views, _ = straight
    height, width = views[1].shape[:2]
    taller = cv2.resize(views[1], (width, round(height * 1.1)))
    top = (taller.shape[0] - height) // 2
    report = run([views[0], taller[top:top + height], views[2], views[3]]).report()
    assert any("vertical scale" in m for m in _solve_warnings(report))
    scales = {(p["from"], p["to"]): p["s"] for p in report["geometry"]["pairs"]}
    assert scales[(1, 2)] == pytest.approx(1.1, abs=0.02)


def test_a_tilt_correction_over_5_deg_is_a_warning():
    """A 0.5 deg/side taper reads as about 4.4 deg of extra tilt, so 0.7 deg/side needs over 5 deg."""
    views, _ = synthetic.render(taper_deg=0.7, scale=SCALE)
    report = run(views).report()
    assert abs(report["geometry"]["tilt_correction_deg"]) > 5
    assert any("tilt correction" in m for m in _solve_warnings(report))


def test_a_focal_length_beyond_the_sane_bound_falls_back_with_a_warning(monkeypatch):
    """A long lens (f = 4.5 * max(W, H)) from far away: no f in [0.5, 3] * max(W, H) closes the loop."""
    monkeypatch.setattr(synthetic, "F", 4.5 * synthetic.WIDTH)
    monkeypatch.setattr(synthetic, "DISTANCE", synthetic.DISTANCE * 4.5 * synthetic.WIDTH / 2700)
    views, _ = synthetic.render(scale=SCALE)
    report = run(views).report()
    height, width = views[0].shape[:2]
    assert report["geometry"]["f_px"] == pytest.approx(1.2 * max(width, height))
    assert report["geometry"]["tilt_correction_deg"] == 0
    assert any("closes the loop" in m for m in _solve_warnings(report))
