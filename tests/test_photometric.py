"""Photometric compositing and the fixed quality metrics, through run().

Expected values come from the photometric prototype (gain_loop_bands.py on the sample: loop product of
the middle-half corridor ratios, linear sRGB, B 0.874, G 0.955, R 0.946) and from known gains applied to
the synthetic cylinder, never from re-running the pipeline's own maths.
"""
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from bottle_unroll import run
from tools import synthetic

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = sorted((ROOT / "samples").glob("*.png"))
SEAMS = ["1->2", "2->3", "3->4", "4->1"]


@pytest.fixture(scope="module")
def sample_result():
    return run([cv2.imread(str(p)) for p in SAMPLE], debug=True, baseline=True)


def test_gain_loop_on_the_sample_has_the_expected_character_and_warns(sample_result):
    """B well off (0.874), G and R close (0.955, 0.946); |ln p| > ln 1.10 in B fires the warning."""
    photometric = sample_result.report()["photometric"]
    loop = photometric["loop_product"]
    assert abs(np.log(loop["b"])) > np.log(1.10)
    assert loop["g"] == pytest.approx(1, abs=0.06) and loop["r"] == pytest.approx(1, abs=0.06)
    assert any(w.stage == "composite" and "gain loop" in w.message for w in sample_result.warnings)
    gains = np.array([[g["b"], g["g"], g["r"]] for g in photometric["gains"]])
    assert gains.shape == (4, 3)
    assert np.log(gains).mean(axis=0) == pytest.approx([0, 0, 0], abs=1e-9)    # mean ln g = 0 per channel


def test_gains_bring_neighbouring_views_closer_in_every_corridor(sample_result):
    photometric = sample_result.report()["photometric"]
    delta_e = {d["seam"]: d for d in photometric["corridor_delta_e00"]}
    assert list(delta_e) == SEAMS
    for d in delta_e.values():
        assert d["after"] < d["before"]
    wb = photometric["wb_gains"]
    assert wb["r"] > wb["g"]           # the sample's green colour cast is pulled back toward grey


def _seam_metrics(result):
    report = result.report()
    chosen = {m["seam"]: m for m in report["metrics"]["seams"]}
    baseline = {m["seam"]: m for m in report["baseline_metrics"]["seams"]}
    return chosen, baseline


def test_every_seam_reports_the_fixed_metrics_and_the_chosen_variant_has_less_ghosting(sample_result):
    """Multi-band on a DP seam with linear gains vs the feather: HFI-SSIM higher at every seam."""
    chosen, baseline = _seam_metrics(sample_result)
    assert list(chosen) == SEAMS and list(baseline) == SEAMS
    for m in chosen.values():
        assert set(m) == {"seam", "corridor_ssim", "step_ratio", "hfi_ssim", "sharpness_retention"}
        assert 0 < m["corridor_ssim"] <= 1 and 0 < m["hfi_ssim"] <= 1
        assert m["sharpness_retention"] > 0.8          # under 0.8 means the stitch blurred the label
    for seam in SEAMS:
        assert set(baseline[seam]) == {"seam", "step_ratio", "hfi_ssim"}
        assert chosen[seam]["hfi_ssim"] > baseline[seam]["hfi_ssim"]


@pytest.mark.xfail(strict=True, reason="documented limitation (docs/method.md 3, 6): at 3->4 the chosen step ratio is 0.89 "
                   "against the baseline's 0.80; the feather averages two views over the overlap and softens the "
                   "print there, which lowers its step wherever it is measured")
def test_the_chosen_variant_has_a_lower_seam_step_ratio_than_the_baseline_at_every_seam(sample_result):
    """The chosen variant beats the baseline on seam step ratio. The step ratio: the step
    across the seam over the same step down the label columns outside every overlap."""
    chosen, baseline = _seam_metrics(sample_result)
    for seam in SEAMS:
        assert chosen[seam]["step_ratio"] < baseline[seam]["step_ratio"], seam


def test_both_reports_carry_the_photometric_figures_and_metrics(sample_result):
    report = json.loads(sample_result.to_json())
    assert {"gains", "loop_product", "corridor_delta_e00", "wb_gains"} <= set(report["photometric"])
    text = sample_result.to_text()
    for phrase in ("gains view 4", "gain loop product", "corridor dE00 4->1", "white balance gains",
                   "seam 4->1: corridor_ssim", "step_ratio", "hfi_ssim", "sharpness_retention",
                   "Baseline metrics"):
        assert phrase in text


def test_no_brightness_step_at_the_view_1_cut(sample_result):
    """The label is cut at view 1's centre: its last column must run into its first like any two neighbours."""
    lab = cv2.cvtColor(sample_result.label, cv2.COLOR_BGR2LAB).astype(float)
    column_l = lab[..., 0].mean(axis=0)
    neighbours = np.abs(np.diff(column_l))
    assert abs(column_l[0] - column_l[-1]) <= 2 * np.percentile(neighbours, 90)


def test_debug_draws_the_seams_and_the_label_before_and_after_blending(sample_result):
    shape = sample_result.label.shape
    for name in ("seam_paths", "label_before_blend", "label_after_blend"):
        assert sample_result.debug[name].shape == shape
    assert np.array_equal(sample_result.debug["label_after_blend"], sample_result.label)
    assert not np.array_equal(sample_result.debug["label_before_blend"], sample_result.label)


def _apply_gains(view, gains_bgr):
    linear = (view.astype(np.float64) / 255) ** 2.2
    return np.clip(255 * (linear * gains_bgr) ** (1 / 2.2) + 0.5, 0, 255).astype(np.uint8)


def test_known_per_view_gains_on_the_synthetic_cylinder_are_recovered_within_2_percent():
    """P3's tolerance: relative gains within 2%. The synthetic render's light is fixed in the world and Lambertian,
    so its views agree in every overlap and the gain loop closes: no composite warning."""
    applied = np.array([[1.0, 1.0, 1.0], [0.85, 1.1, 0.95], [1.15, 0.9, 1.05], [0.9, 0.95, 1.2]])
    views, _ = synthetic.render(taper_deg=0.0, scale=0.5)
    plain = run(views)
    tinted = run([_apply_gains(v, g) for v, g in zip(views, applied)])

    def gains(result):
        return np.array([[g["b"], g["g"], g["r"]] for g in result.report()["photometric"]["gains"]])

    recovered = gains(tinted) / gains(plain)            # the pipeline's gains undo the applied ones
    expected = 1 / applied
    expected /= np.exp(np.log(expected).mean(axis=0))   # mean ln g = 0
    assert recovered == pytest.approx(expected, rel=0.02)
    for result in (plain, tinted):
        assert not [w for w in result.warnings if w.stage == "composite"]
