"""The validation harness: perturbation cases run through run() in memory, compared under frozen tolerances."""
import cv2
import numpy as np
import pytest

from tools import synthetic, validate


def test_p7_tolerances_are_frozen_as_first_written():
    # f +-3 %, each dTheta +-0.3 deg, tilt +-0.3 deg (+-0.5 deg tapered). Never loosened.
    assert validate.P7_F_TOL_FRAC == 0.03
    assert validate.P7_DTHETA_TOL_DEG == 0.3
    assert validate.P7_TILT_TOL_DEG == 0.3
    assert validate.P7_TILT_TOL_TAPERED_DEG == 0.5


def test_p7_straight_compares_the_report_with_ground_truth():
    case = validate.p7_case(taper_deg=0.0, scale=0.5)
    checks = validate.run_case(case)
    rows = {c.quantity: c for c in checks}

    f = rows["f (px)"]
    assert f.truth == pytest.approx(1350) and f.tolerance == pytest.approx(0.03 * 1350)

    for pair, truth in zip(("1->2", "2->3", "3->4", "4->1"), (85, 97, 80, 98)):
        row = rows[f"dtheta {pair} (deg)"]
        assert row.truth == pytest.approx(truth) and row.tolerance == 0.3
        assert row.measured == pytest.approx(truth, abs=5)      # the right pair, the right sign
    for view in range(1, 5):
        row = rows[f"tilt view {view} (deg)"]
        assert row.truth == pytest.approx(-3.0, abs=0.05) and row.tolerance == 0.3
        assert row.measured == pytest.approx(-3.0, abs=3)       # look-down is negative in both

    for c in checks:
        if c.tolerance is not None:
            assert c.passed == (abs(c.measured - c.truth) <= c.tolerance)
    table = validate.markdown_table(checks)
    assert "| p7 straight | f (px) |" in table and ("FAIL" in table or "pass" in table)


def test_the_regression_reference_is_the_prototypes():
    # prototypes: f about 2600, tilt correction about -1.5 deg, k about -0.173, inliers 70-446 per pair,
    # s within 0.25 % of 1, h residual 0.5-1.0 px, theta residual 2.2-2.7 px; target: bows under 0.7 px
    ref = validate.REFERENCE
    assert (ref["f_px"], ref["tilt_correction_deg"], ref["k"]) == (2600.0, -1.5, -0.173)
    assert (ref["min_inliers"], ref["s_tol"]) == (70, 0.0025)
    assert (ref["max_residual_h_px"], ref["max_residual_theta_px"], ref["max_silhouette_bow_px"]) == (1.0, 2.7, 0.7)
    assert (validate.REGRESSION_TOL_DEG, validate.REGRESSION_TOL_PX) == (1.0, 1.0)


def test_a_one_sided_check_passes_on_its_side_of_the_bound_only():
    at_least = validate.Check("c", "inliers", 70, 73, None, limit="at least")
    at_most = validate.Check("c", "h residual", 1.0, 1.2, None, limit="at most")
    below = validate.Check("c", "bow", 0.7, 0.7, None, limit="below")
    assert (at_least.passed, at_most.passed, below.passed) == (True, False, False)
    assert "at least 70" in validate.markdown_table([at_least])


def test_p1_to_p6_tolerances_are_frozen_as_first_written():
    # (f fraction, each dTheta deg, tilt deg, label NCC floor). Never loosened.
    assert validate.TOL_EXACT == validate.Tolerance(0.005, 0.1, 0.1, 0.99)       # P1-P4
    assert validate.TOL_RESIZE == validate.Tolerance(0.02, 0.5, 0.3, 0.95)       # P5
    assert validate.TOL_CROP == validate.Tolerance(0.05, 0.5, 0.5, 0.95)         # P6
    assert validate.P3_GAIN_TOL_FRAC == 0.02
    assert validate.P3_MEAN_DELTA_E00 == 2.0


def test_label_ncc_undoes_the_theta_roll_the_resize_and_a_shifted_h_range():
    rng = np.random.default_rng(0)
    label = cv2.GaussianBlur(rng.integers(0, 255, (60, 200, 3), dtype=np.uint8), (9, 9), 2.5)
    rolled = np.roll(label, 73, axis=1)
    assert validate.label_ncc(label, rolled) == pytest.approx(1.0, abs=1e-6)
    # the label rows found a little lower: 4 rows lost at the top, 3 more at the bottom
    lower = np.concatenate([rolled[4:], cv2.GaussianBlur(rng.integers(0, 255, (3, 200, 3), dtype=np.uint8),
                                                         (3, 3), 1)])
    assert validate.label_ncc(label, lower) == pytest.approx(1.0, abs=1e-6)
    half = cv2.resize(rolled, (100, 30), interpolation=cv2.INTER_AREA)
    assert validate.label_ncc(label, half) > 0.8
    other = cv2.GaussianBlur(rng.integers(0, 255, (60, 200, 3), dtype=np.uint8), (9, 9), 2.5)
    assert validate.label_ncc(label, other) < 0.5


def test_perturbations_are_deterministic_and_transform_the_views_as_named():
    views, _ = synthetic.render(taper_deg=0.0, scale=0.25)
    assert all(v is w for v, w in zip(validate.reorder(views, validate.P1_ORDER), views[1:] + views[:1]))
    assert all(v is w for v, w in zip(validate.reorder(views, validate.P2_ORDER), views[::-1]))
    a, gains_a = validate.per_view_gains(views)
    b, gains_b = validate.per_view_gains(views)
    assert np.array_equal(gains_a, gains_b) and all(np.array_equal(x, y) for x, y in zip(a, b))
    assert gains_a.shape == (4, 3) and np.all((gains_a >= 0.8) & (gains_a <= 1.25))
    rotated = validate.hue_rotate(views[0], 120)
    lightness = lambda im: cv2.cvtColor(im, cv2.COLOR_BGR2Lab)[..., 0].astype(int)
    assert np.abs(lightness(rotated) - lightness(views[0])).mean() < 2.0     # luminance kept, hue moved
    assert np.abs(rotated.astype(int) - views[0]).mean() > 2.0
    assert validate.off_centre_crop(views[0]).shape[1] == views[0].shape[1] - round(0.15 * views[0].shape[1])


def test_start_view_rotated_on_the_synthetic_cylinder_matches_the_unperturbed_run():
    views, _ = synthetic.render(taper_deg=0.0, scale=0.5)
    case = validate.perturbation_case("p1 synthetic", lambda: views, validate.P1_ORDER, validate.TOL_EXACT)
    checks = validate.run_case(case)
    rows = {c.quantity: c for c in checks}
    assert {"f (px)", "dtheta 1->2 (deg)", "dtheta 4->1 (deg)", "tilt view 4 (deg)", "label NCC (luminance)",
            "warnings beyond the unperturbed run's"} <= set(rows)
    assert rows["dtheta 1->2 (deg)"].truth == pytest.approx(97, abs=2)  # new 1->2 is the unperturbed 2->3
    failed = [c for c in checks if c.passed is False]
    assert not failed, failed
