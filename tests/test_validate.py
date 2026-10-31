"""The validation harness: perturbation cases run through run() in memory, compared under frozen tolerances."""
import pytest

from tools import validate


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
