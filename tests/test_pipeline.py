"""Behaviour of the pipeline through its one seam, run(images) -> Result.

Expected values come from the prototype reports (find_bottle on the
sample), never from re-running the pipeline's own maths.
"""
from pathlib import Path

import cv2
import numpy as np
import pytest

from bottle_unroll import PipelineError, run
from tools import synthetic

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = sorted((ROOT / "samples").glob("*.png"))

# the prototype find_bottle on plumb.py's undistorted sample (out_undist): silhouette x at row 1024,
# and the silhouette band's rows. On the raw sample the bands were about 830-1450; undistortion
# straightens the silhouettes' ends, so the band grows.
PROTO_X_AT_1024 = [(751.7, 1465.6), (787.2, 1518.9), (558.0, 1258.1), (936.0, 1627.2)]
PROTO_BAND = [(776, 1519), (799, 1577), (758, 1501), (809, 1556)]
# plumb.py: the sample's division-model coefficient.
PROTO_K = -0.173


@pytest.fixture(scope="module")
def sample_views():
    return [cv2.imread(str(p)) for p in SAMPLE]


@pytest.fixture(scope="module")
def sample_result(sample_views):
    return run(sample_views)


def test_undistorted_silhouettes_and_bands_match_the_prototype(sample_result):
    views = sample_result.report()["views"]
    assert len(views) == 4
    for view, (x_left, x_right), (top, bottom) in zip(views, PROTO_X_AT_1024, PROTO_BAND):
        left, right = view["silhouette"]["left"], view["silhouette"]["right"]
        assert left["a"] * 1024 + left["b"] == pytest.approx(x_left, abs=1.0)
        assert right["a"] * 1024 + right["b"] == pytest.approx(x_right, abs=1.0)
        band = view["silhouette"]["band"]
        assert band[0] == pytest.approx(top, abs=30) and band[1] == pytest.approx(bottom, abs=30)


def test_plumb_line_undistortion_straightens_the_8_silhouettes(sample_result):
    """plumb.py on the sample: k = -0.173, mean silhouette RMS 0.76 -> 0.27 px, bows of 1-4.6 px before."""
    report = sample_result.report()
    distortion = report["distortion"]
    assert distortion["k"] == pytest.approx(PROTO_K, abs=0.005)
    assert report["geometry"]["k"] == distortion["k"]
    assert distortion["silhouette_rms_px_before"] == pytest.approx(0.76, abs=0.05)
    assert distortion["silhouette_rms_px_after"] == pytest.approx(0.27, abs=0.05)
    assert max(map(abs, distortion["silhouette_bow_px_before"])) > 1.0
    assert not any(w["stage"] == "locate" for w in report["warnings"])


@pytest.mark.xfail(strict=True, reason="documented limitation (docs/method.md 6, outputs/validation.md): view 3's right "
                   "silhouette bows 0.70 px over the plumb-line fit's rows and 0.97 px over the longer band re-found "
                   "on the undistorted view (same curvature, sagitta grows with the span squared)")
def test_every_silhouette_bows_less_than_0_7_px_after_undistortion(sample_result):
    """Target: every silhouette bows less than 0.7 px after undistortion, both on the rows the plumb-line fit
    used and over the silhouette band re-found on the undistorted views."""
    report = sample_result.report()
    assert max(map(abs, report["distortion"]["silhouette_bow_px_after"])) < 0.7
    for view in report["views"]:
        assert max(map(abs, view["silhouette"]["bow_px"])) < 0.7


def _distort(view, k):
    """Apply a known division-model lens: the output pixel p shows the ideal image at
    c + (p - c) / (1 + k r^2), r = |p - c| over the half-diagonal (k < 0 barrel, k > 0 pincushion)."""
    height, width = view.shape[:2]
    cx, cy = width / 2, height / 2
    y, x = np.mgrid[0:height, 0:width].astype(np.float32)
    s = 1 / (1 + k * ((x - cx) ** 2 + (y - cy) ** 2) / (cx ** 2 + cy ** 2))
    return cv2.remap(view, cx + (x - cx) * s, cy + (y - cy) * s, cv2.INTER_LINEAR)


def _locate_warnings(report):
    return [w for w in report["warnings"] if w["stage"] == "locate"]


@pytest.fixture(scope="module")
def synthetic_busy():
    """The synthetic cylinder: a distortion-free pinhole render, on the busy background."""
    return synthetic.render(taper_deg=0.0, background="busy", scale=0.5)[0]


def test_distortion_free_synthetic_render_gives_k_about_0_without_warnings():
    views, _ = synthetic.render(taper_deg=0.0, scale=0.5)
    report = run(views).report()
    assert report["distortion"]["k"] == pytest.approx(0.0, abs=0.01)    # -0.001 on the synthetic render
    assert not _locate_warnings(report)


def test_a_near_zero_estimate_with_a_flat_residual_is_reported_as_measured_without_a_warning(synthetic_busy):
    """On a straight lens the residual is flat around k = 0, so it need not drop: a minimiser result under 0.01
    is the straight lens's genuine estimate. It is reported as measured (not replaced by 0) and is no warning."""
    report = run(synthetic_busy).report()
    k = report["distortion"]["k"]
    assert k == pytest.approx(0.0, abs=0.01)
    assert k != 0.0
    assert report["geometry"]["k"] == k
    assert not _locate_warnings(report)


def test_a_known_lens_on_the_synthetic_render_is_recovered(synthetic_busy):
    report = run([_distort(v, -0.2) for v in synthetic_busy]).report()
    assert report["distortion"]["k"] == pytest.approx(-0.2, abs=0.01)
    assert report["distortion"]["silhouette_rms_px_after"] < report["distortion"]["silhouette_rms_px_before"]
    assert not _locate_warnings(report)


def test_distortion_beyond_the_search_bound_falls_back_to_k_0_with_a_warning(synthetic_busy):
    """A pincushion of k = +0.55 needs a k outside the search interval [-0.5, 0.5]."""
    report = run([_distort(v, 0.55) for v in synthetic_busy]).report()
    assert report["distortion"]["k"] == 0.0
    assert report["geometry"]["k"] == 0.0
    assert any("distortion" in w["message"] and "bound" in w["message"] for w in _locate_warnings(report))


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
    assert label.shape[1] > 2 * label.shape[0]      # 360 deg around (2 pi radii), the body (about 2.3 radii) down
    covered = label.reshape(-1, label.shape[1], 3).max(axis=(0, 2)) > 0
    assert covered.all()                            # every angle comes from some view


# The prototypes' reference on the undistorted sample: f about 2600 px, a tilt
# correction of about -1.5 deg, 70-446 inliers per pair, s within 0.25 % of 1, h residual 0.5-1.0 px and theta
# residual 2.2-2.7 px RMS, matched "within a pixel or a degree". A residual under the reference's is not a miss.
REF_F, REF_TILT_CORRECTION_DEG = 2600, -1.5
REF_MIN_INLIERS = 70
REF_S_TOL = 0.0025
REF_MAX_RESIDUAL_H_PX, REF_MAX_RESIDUAL_THETA_PX = 1.0, 2.7


def _half_fov_deg(f, width):
    """f as an angle, so "within a degree" applies to it: the horizontal half field of view."""
    return np.degrees(np.arctan(width / 2 / f))


def test_focal_length_and_tilt_correction_are_solved_from_loop_closure_and_height_drift(sample_views, sample_result):
    report = sample_result.report()
    geometry = report["geometry"]
    width = sample_views[0].shape[1]
    assert _half_fov_deg(geometry["f_px"], width) == pytest.approx(_half_fov_deg(REF_F, width), abs=1.0)
    assert geometry["tilt_correction_deg"] == pytest.approx(REF_TILT_CORRECTION_DEG, abs=0.5)
    assert geometry["loop_sum_deg"] == pytest.approx(360, abs=0.5)
    assert geometry["direction"] == "forward"
    for pair in geometry["pairs"]:
        assert pair["inliers"] >= REF_MIN_INLIERS
        assert pair["residual_h_px"] <= REF_MAX_RESIDUAL_H_PX
        assert pair["residual_theta_px"] <= REF_MAX_RESIDUAL_THETA_PX
    assert not any(w["stage"] == "solve_geometry" for w in report["warnings"])


@pytest.mark.xfail(strict=True, reason="documented limitation (docs/method.md 6, outputs/validation.md): s for 2->3 is "
                   "0.9962, 0.38 % from 1; the distance re-read after the tilt correction (needed for the tapered "
                   "P7) moves it past the reference's 0.25 %")
def test_every_vertical_scale_is_within_a_quarter_percent_of_1(sample_result):
    for pair in sample_result.report()["geometry"]["pairs"]:
        assert pair["s"] == pytest.approx(1.0, abs=REF_S_TOL), (pair["from"], pair["to"])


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
        undistorted = result.debug[f"undistorted_view{i}"]
        assert undistorted.shape == sample_views[i - 1].shape
        assert not np.array_equal(undistorted, sample_views[i - 1])     # k != 0 on the sample
        unrolled = result.debug[f"unrolled_view{i}"]
        assert unrolled.ndim == 3 and unrolled.shape[0] == result.label.shape[0]
    for a, b in ((1, 2), (2, 3), (3, 4), (4, 1)):                  # the pair matches, side by side
        matches = result.debug[f"pair_matches_{a}_{b}"]
        assert matches.ndim == 3 and matches.shape[1] > matches.shape[0]


# ---------------------------------------------------------------- loop placement
def _seam_residuals_deg(report):
    """Per pair, how far the placed angle step is from the measured one: (Theta_b - Theta_a) - dtheta."""
    sign = 1 if report["geometry"]["direction"] == "forward" else -1
    placements = [v["placement_deg"] for v in report["views"]]
    placed = np.diff(placements + [placements[0] + sign * 360.0])
    return placed - [p["dtheta_deg"] for p in report["geometry"]["pairs"]]


def test_closed_loop_spreads_the_loop_residual_evenly_over_all_four_seams(sample_result):
    """Least squares with Theta_1 + 360 = Theta_4 + dtheta_41, so 4->1 is placed like the others."""
    report = sample_result.report()
    assert report["views"][0]["placement_deg"] == 0.0           # the cut sits at view 1's centre
    residuals = _seam_residuals_deg(report)
    loop_residual = 360.0 - report["geometry"]["loop_sum_deg"]
    assert residuals == pytest.approx([loop_residual / 4] * 4, abs=1e-6)
    label = sample_result.label
    assert label.shape[1] == pytest.approx(2 * np.pi * report["geometry"]["px_per_radian"], abs=1)   # 360 deg once


def test_a_failed_last_to_first_pair_gives_an_open_strip_cropped_to_360_deg_and_a_warning(sample_views, sample_result):
    """Break 4->1 by turning upside down the part of view 1 that only view 4 also sees
    (the bottle's left side, theta < about -25 deg); 1->2 sees the right side and is untouched."""
    sil = sample_result.report()["views"][0]["silhouette"]
    y0, y1 = sil["band"]
    x_left = round(sil["left"]["a"] * (y0 + y1) / 2 + sil["left"]["b"])
    half_width = sil["half_width_px"]
    view1 = sample_views[0].copy()
    x0, x1 = x_left + 8, round(x_left + 0.6 * half_width)
    view1[y0:y1, x0:x1] = view1[y0:y1, x0:x1][::-1]

    result = run([view1] + sample_views[1:])
    report = result.report()
    assert report["geometry"]["topology"] == "open strip"
    assert any("open strip" in w["message"] for w in report["warnings"])
    residuals = _seam_residuals_deg(report)[:3]
    assert residuals == pytest.approx([0, 0, 0], abs=1e-6)          # chained 1 -> 2 -> 3 -> 4
    label = result.label
    assert label.shape[1] == pytest.approx(2 * np.pi * report["geometry"]["px_per_radian"], abs=1)
    covered = label.max(axis=(0, 2)) > 0
    assert covered.all()


# ---------------------------------------------------------------- label rows
def test_label_rows_run_over_the_whole_body_of_the_synthetic_cylinder_and_no_further():
    """Synthetic scene: the body is h_label in [-0.06, 1.65], under a narrower lid and over a plain floor (A9).

    Both ends to within 0.04 radii: where the body's rim ellipse meets a silhouette it is vertical for a few
    rows, so the silhouettes themselves can't place a sharp end of the body closer (about 6 rows at scale 0.5).
    Without the label-rows step the range missed 0.08 radii at the top and 0.17 at the bottom."""
    views, truth = synthetic.render(taper_deg=0.0, scale=0.5)
    report = run(views).report()
    top, bottom = (h + truth.views[0].h_offset for h in report["geometry"]["h_range_radii"])   # view 1 -> scene h
    body_top, body_bottom = synthetic.BODY
    assert top == pytest.approx(body_top, abs=0.04)
    assert bottom == pytest.approx(body_bottom, abs=0.04)
    assert report["geometry"]["h_range_source"] == "overlap agreement"


def test_label_rows_on_the_sample_run_from_the_lid_to_the_base_rounding(sample_result):
    """Read off view 1's undistorted image down its axis (cam_1, x = 1070-1150): the magenta lid ends at row
    712, then a plain pale band of the body; the print's top border is rows 785-800, its bottom border
    1588-1605, then a plain white band down to about 1640, where the base starts to round into its shadow
    (Reviewed by eye: both borders in, lid and base rounding out)."""
    top, bottom = sample_result.report()["views"][0]["label_rows_on_axis"]
    assert 712 <= top <= 785
    assert 1606 <= bottom <= 1650


def test_views_that_agree_on_no_common_h_range_fall_back_to_the_silhouette_band_with_a_warning():
    """Opposite vertical brightness ramps on consecutive views (+-150% of H) make every pair differ by
    more than 15% a few percent of H away from the centre row, far less than half the body; alignment and
    the silhouettes don't depend on brightness, so the run otherwise succeeds."""
    views, truth = synthetic.render(taper_deg=0.0, scale=0.5)
    rows = np.arange(views[0].shape[0], dtype=np.float32)[:, None, None]
    ramp = 1.5 * (rows - views[0].shape[0] / 2) / views[0].shape[0]
    ramped = [np.clip(v * (1 + (1 if k % 2 else -1) * ramp), 0, 255).astype(np.uint8) for k, v in enumerate(views)]
    report = run(ramped).report()
    assert report["geometry"]["h_range_source"] == "silhouette band"
    assert any("no common h range" in w["message"] for w in report["warnings"])
    top, bottom = (h + truth.views[0].h_offset for h in report["geometry"]["h_range_radii"])
    # inside the body (to the silhouettes' 0.04 radii, as above) and never empty
    assert synthetic.BODY[0] - 0.04 < top < bottom < synthetic.BODY[1] + 0.04
