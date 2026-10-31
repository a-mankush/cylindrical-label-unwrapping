"""Behaviour of the pipeline through its one seam, run(images) -> Result.

Expected values come from the prototype reports (find_bottle on the
sample), never from re-running the pipeline's own maths.
"""
from pathlib import Path

import cv2
import numpy as np
import pytest

from bottle_unroll import PipelineError, run

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = sorted((ROOT / "samples").glob("*.png"))

# the prototype, sample (no undistortion): silhouette x at row 1024.
PROTO_X_AT_1024 = [(757.6, 1464.4), (793.1, 1516.8), (577.5, 1258.1), (937.9, 1622.4)]


@pytest.fixture(scope="module")
def sample_views():
    return [cv2.imread(str(p)) for p in SAMPLE]


@pytest.fixture(scope="module")
def sample_result(sample_views):
    return run(sample_views)


def test_silhouettes_match_the_prototype_within_1px(sample_result):
    views = sample_result.report()["views"]
    assert len(views) == 4
    for view, (x_left, x_right) in zip(views, PROTO_X_AT_1024):
        left, right = view["silhouette"]["left"], view["silhouette"]["right"]
        assert left["a"] * 1024 + left["b"] == pytest.approx(x_left, abs=1.0)
        assert right["a"] * 1024 + right["b"] == pytest.approx(x_right, abs=1.0)


def test_label_is_a_closed_loop_with_all_4_views_placed_in_order(sample_result):
    report = sample_result.report()
    geometry = report["geometry"]
    assert geometry["topology"] == "closed loop"
    placements = [v["placement_deg"] for v in report["views"]]
    assert placements[0] == 0.0                     # cut at view 1's centre
    steps = np.diff(placements + [360.0])
    assert all(45 < step < 135 for step in steps), placements   # ~90 deg apart, order kept (A2, A3)
    # the sample's views turn by about a quarter each; the loop sums to about one turn
    loop = sum(pair["dtheta_deg"] for pair in geometry["pairs"])
    assert loop == pytest.approx(360, abs=15)
    assert [(p["from"], p["to"]) for p in geometry["pairs"]] == [(1, 2), (2, 3), (3, 4), (4, 1)]

    label = sample_result.label
    assert label.ndim == 3 and label.dtype == np.uint8
    assert label.shape[1] > 3 * label.shape[0]      # 360 deg around, the body's height down
    covered = label.reshape(-1, label.shape[1], 3).max(axis=(0, 2)) > 0
    assert covered.all()                            # every angle comes from some view


def test_fallback_focal_length_is_used_and_reported_as_a_warning(sample_result, sample_views):
    report = sample_result.report()
    height, width = sample_views[0].shape[:2]
    assert report["geometry"]["f_px"] == pytest.approx(1.2 * max(width, height))
    assert any(w["stage"] == "solve_geometry" and "focal" in w["message"] for w in report["warnings"])


def test_a_view_without_a_bottle_is_an_error_naming_the_stage_view_and_value(sample_views):
    blank = np.full_like(sample_views[1], 128)
    with pytest.raises(PipelineError) as err:
        run([sample_views[0], blank, sample_views[2], sample_views[3]])
    assert err.value.stage == "locate"
    assert err.value.view == 2
    assert err.value.value == 0          # no vertical edge runs at all


def test_debug_returns_silhouette_overlays_and_unrolled_views(sample_views):
    result = run(sample_views, debug=True)
    for i in range(1, 5):
        assert result.debug[f"silhouettes_view{i}"].shape == sample_views[i - 1].shape
        unrolled = result.debug[f"unrolled_view{i}"]
        assert unrolled.ndim == 3 and unrolled.shape[0] == result.label.shape[0]
