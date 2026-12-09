"""Validation: run the pipeline on perturbations, in memory, and print a pass/fail table.

    uv run python -m tools.validate [--case NAME ...] [--scale S] [--out table.md]

docs/method.md summarises outputs/validation.md, written by `--out outputs/validation.md` (about 20 minutes).

Each case builds its 4 views in memory, deterministically (fixed seeds). It runs them through
bottle_unroll.run, the pipeline's one seam, and turns the result into checks, each a measured value
against a truth under a tolerance. The tolerances below are frozen as first written, before any run,
and are never loosened. Failures are reported, not hidden, and the exit code is 1 when any check fails.

The cases:
  regression  the sample against the prototypes' reference numbers, within a pixel or
              a degree; a residual or an inlier count better than the reference's range is no miss
  P1-P6       perturbations of the sample. The truth is the unperturbed run, transformed the same
              way: geometry with the transform undone, the label after undoing the theta-roll (and the
              resize), and no warnings beyond the unperturbed run's.
  P7          the synthetic textured cylinder against exact ground truth (the primary geometry validation)

To add a case, write a builder returning (views, truth) and a compare function turning (name, result, truth)
into checks, then register it in CASES. The runner and the table stay unchanged.
"""
from collections import Counter
from dataclasses import dataclass
from functools import cache
from pathlib import Path
import argparse
import hashlib
import math
import re
import sys
from typing import Any, Callable

import cv2
import numpy as np

from bottle_unroll import PipelineError, Result, run
from bottle_unroll.colour import ciede2000, linear_to_srgb8, srgb8_to_lab, srgb8_to_linear
from bottle_unroll.config import LUMA_BGR

from . import synthetic

SAMPLE_DIR = Path(__file__).resolve().parents[1] / "samples"


# ---------------------------------------------------------------- frozen tolerances. Never loosen these.
@dataclass(frozen=True)
class Tolerance:
    f_frac: float                    # f within +- this fraction of the truth
    dtheta_deg: float                # each Δθ within +- this
    tilt_deg: float                  # each view's tilt within +- this
    ncc_min: float                   # label NCC on luminance at least this


TOL_EXACT = Tolerance(0.005, 0.1, 0.1, 0.99)     # P1 rotated, P2 reversed, P3 gains, P4 hue
TOL_RESIZE = Tolerance(0.02, 0.5, 0.3, 0.95)     # P5: f scales with the factor
TOL_CROP = Tolerance(0.05, 0.5, 0.5, 0.95)       # P6
P3_GAIN_TOL_FRAC = 0.02              # relative per-view gains recovered within 2 % of those applied
P3_MEAN_DELTA_E00 = 2.0              # mean CIEDE2000 of the label against the unperturbed one

P7_F_TOL_FRAC = 0.03                 # f within +-3 %
P7_DTHETA_TOL_DEG = 0.3              # each Δθ within +-0.3 deg
P7_TILT_TOL_DEG = 0.3                # tilt within +-0.3 deg ...
P7_TILT_TOL_TAPERED_DEG = 0.5        # ... +-0.5 deg on the 0.5 deg/side taper, its bias reported
P7_TAPER_DEG = 0.5

REGRESSION_TOL_DEG = 1.0             # the rewrite matches the prototypes within a degree ...
REGRESSION_TOL_PX = 1.0              # ... or a pixel

# ---------------------------------------------------------------- the perturbations' fixed parameters
P1_ORDER = (1, 2, 3, 0)              # start view rotated: views (2, 3, 4, 1)
P2_ORDER = (3, 2, 1, 0)              # order reversed: views (4, 3, 2, 1)
P3_SEED = 10
P3_GAIN_RANGE = (0.8, 1.25)          # per view and channel, linear light, log-uniform
P3_CAST_BGR = (1.10, 1.0, 0.88)      # plus one global colour cast (bluish), linear light
P4_HUE_DEG = (60, 120)
P5_FACTORS = (0.5, 0.75)
P6_CROP_FRAC = 0.15                  # this much of W cropped off the left: the bottle moves 15 % of W in frame


@dataclass(frozen=True)
class Check:
    case: str
    quantity: str
    truth: float
    measured: float
    tolerance: float | None          # absolute; None = a one-sided limit, or reported only, no verdict
    note: str = ""
    limit: str = ""                  # "at least", "at most" or "below": truth is a bound, not a target

    @property
    def error(self) -> float:
        return self.measured - self.truth

    @property
    def passed(self) -> bool | None:
        if not np.isfinite(self.measured):
            return False if self.limit or self.tolerance is not None else None
        if self.limit:
            return bool({"at least": self.measured >= self.truth, "at most": self.measured <= self.truth,
                         "below": self.measured < self.truth}[self.limit])
        if self.tolerance is None:
            return None
        return bool(abs(self.error) <= self.tolerance)

    @property
    def criterion(self) -> str:
        """The tolerance as the tables print it."""
        if self.limit:
            return f"{self.limit} {self.truth:.4g}"
        return "-" if self.tolerance is None else f"±{self.tolerance:.4g}"


@dataclass(frozen=True)
class Case:
    name: str
    build: Callable[[], tuple[list[np.ndarray], Any]]      # -> (4 views in memory, truth or reference)
    compare: Callable[[str, Result, Any], list[Check]]     # (case name, result, truth) -> checks


def run_case(case: Case) -> list[Check]:
    """Build the case's views, run the pipeline on them and compare. A PipelineError is one failed check."""
    views, truth = case.build()
    try:
        result = _run(views)
    except PipelineError as err:
        return [Check(case.name, f"pipeline error at {err.stage}", 0.0, math.nan, 0.0, str(err))]
    return case.compare(case.name, result, truth)


_RUNS: dict[str, Result] = {}


def _run(views: list[np.ndarray]) -> Result:
    """run(), memoised on the views' bytes: the unperturbed sample is the truth of 8 cases and is run once."""
    key = hashlib.sha1(b"".join(np.ascontiguousarray(v).tobytes() + str(v.shape).encode() for v in views)).hexdigest()
    if key not in _RUNS:
        _RUNS[key] = run(views)
    return _RUNS[key]


@cache
def sample_views() -> tuple[np.ndarray, ...]:
    paths = sorted(SAMPLE_DIR.glob("cam_*.png"))
    return tuple(cv2.imread(str(p), cv2.IMREAD_COLOR) for p in paths)


# ---------------------------------------------------------------- the perturbations, in memory
def reorder(views: list[np.ndarray], order: tuple[int, ...]) -> list[np.ndarray]:
    """New view i is old view order[i]."""
    return [views[k] for k in order]


def per_view_gains(views: list[np.ndarray], seed: int = P3_SEED) -> tuple[list[np.ndarray], np.ndarray]:
    """Each view's channels scaled in linear light by a log-uniform gain in 0.8-1.25, then a global cast.
    Returns the views and the per-view gains (4 x B G R), the cast left out: it is common to every view."""
    rng = np.random.default_rng(seed)
    lo, hi = np.log(P3_GAIN_RANGE)
    gains = np.exp(rng.uniform(lo, hi, (len(views), 3)))
    out = [linear_to_srgb8(srgb8_to_linear(v) * (g * np.array(P3_CAST_BGR)).astype(np.float32))
           for v, g in zip(views, gains)]
    return out, gains


def hue_rotate(view: np.ndarray, deg: float) -> np.ndarray:
    """Rotate every pixel's hue by deg about the CIELab L* axis: the lightness is kept, so only colour moves."""
    lab = cv2.cvtColor(view.astype(np.float32) / 255, cv2.COLOR_BGR2Lab)
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    a, b = lab[..., 1].copy(), lab[..., 2].copy()
    lab[..., 1], lab[..., 2] = c * a - s * b, s * a + c * b
    return np.clip(cv2.cvtColor(lab, cv2.COLOR_Lab2BGR) * 255 + 0.5, 0, 255).astype(np.uint8)


def resize(view: np.ndarray, factor: float) -> np.ndarray:
    return cv2.resize(view, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)


def off_centre_crop(view: np.ndarray, frac: float = P6_CROP_FRAC) -> np.ndarray:
    """Crop frac * W off the left, so the bottle sits off the image centre the pipeline assumes."""
    return np.ascontiguousarray(view[:, round(frac * view.shape[1]):])


# ---------------------------------------------------------------- comparing labels
LABEL_MAX_SHIFT_FRAC = 0.1          # the label rows searched within +-10 % of the label height


def _luminance(label: np.ndarray) -> np.ndarray:
    """Luminance Y in linear light (Rec. 709, the pipeline's own weights), not 8-bit luma."""
    return srgb8_to_linear(label).astype(np.float64) @ np.array(LUMA_BGR)


def _ncc(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / math.sqrt((a * a).sum() * (b * b).sum()))


def _rows(a: np.ndarray, b: np.ndarray, dy: int) -> tuple[np.ndarray, np.ndarray]:
    """The rows the two share when reference row r is label row r - dy."""
    r0, r1 = max(0, dy), min(a.shape[0], b.shape[0] + dy)
    return a[r0:r1], b[r0 - dy:r1 - dy]


def align_label(reference: np.ndarray, label: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Undo what a perturbation does to the label: its scale (the label spans 360 deg, so the width ratio is the
    sampling ratio), its theta-roll (the cut sits at another view's centre) and its h range (the label rows are
    measured, so they may start a few rows apart). Returns the two labels' shared rows, registered."""
    if label.shape[1] != reference.shape[1]:
        scale = reference.shape[1] / label.shape[1]
        label = cv2.resize(label, (reference.shape[1], round(label.shape[0] * scale)), interpolation=cv2.INTER_AREA)
    a, b = _luminance(reference), _luminance(label)
    # h first, from the row profiles (the theta-roll leaves them unchanged), then theta by circular correlation
    pa, pb = np.diff(a.mean(axis=1)), np.diff(b.mean(axis=1))
    reach = max(1, int(LABEL_MAX_SHIFT_FRAC * a.shape[0]))
    dy0 = max(range(-reach, reach + 1), key=lambda dy: _ncc(*_rows(pa, pb, dy)))
    best = None
    for dy in range(dy0 - 2, dy0 + 3):
        ra, rb = _rows(a, b, dy)
        ra, rb = ra - ra.mean(), rb - rb.mean()
        corr = np.fft.irfft(np.fft.rfft(ra, axis=1) * np.conj(np.fft.rfft(rb, axis=1)), n=ra.shape[1], axis=1)
        corr = corr.sum(axis=0) / math.sqrt((ra * ra).sum() * (rb * rb).sum())
        dx = int(np.argmax(corr))
        if best is None or corr[dx] > best[0]:
            best = (corr[dx], dy, dx)
    _, dy, dx = best
    ref_rows, label_rows = _rows(reference, label, dy)
    return ref_rows, np.roll(label_rows, dx, axis=1)


def label_ncc(reference: np.ndarray, label: np.ndarray) -> float:
    """NCC of the two labels' luminance once registered (align_label)."""
    return _ncc(*(_luminance(x) for x in align_label(reference, label)))


def mean_delta_e00(reference: np.ndarray, label: np.ndarray) -> float:
    a, b = align_label(reference, label)
    return float(ciede2000(srgb8_to_lab(a), srgb8_to_lab(b)).mean())


def shared_rows_frac(reference: np.ndarray, label: np.ndarray) -> float:
    """The fraction of the reference label's rows the registered label also covers: how far the label rows moved."""
    return align_label(reference, label)[0].shape[0] / reference.shape[0]


def _warning_kinds(report: dict) -> Counter:
    """Warnings by stage and message, numbers blanked: the same warning on another view is the same kind."""
    return Counter(f"[{w['stage']}] " + re.sub(r"\d+", "#", w["message"]) for w in report["warnings"])


# ---------------------------------------------------------------- P1-P6: perturbations of the sample
@dataclass(frozen=True)
class Reference:
    """The unperturbed run and how the perturbation transformed it."""
    result: Result
    order: tuple[int, ...]
    tol: Tolerance
    f_scale: float = 1.0
    applied_gains: np.ndarray | None = None


def perturbation_case(name: str, source: Callable[[], list[np.ndarray]], order: tuple[int, ...], tol: Tolerance,
                      transform: Callable[[list[np.ndarray]], tuple[list[np.ndarray], np.ndarray | None]] | None
                      = None, f_scale: float = 1.0) -> Case:
    """source() gives the unperturbed views; they are reordered by order, then transformed. transform returns
    the views and, for a colour perturbation, the per-view gains it applied (else None)."""
    def build():
        views = list(source())
        reference = _run(views)
        perturbed, gains = (transform or (lambda vs: (vs, None)))(reorder(views, order))
        return perturbed, Reference(reference, tuple(order), tol, f_scale, gains)
    return Case(name, build, _compare_perturbed)


def _compare_perturbed(name: str, result: Result, ref: Reference) -> list[Check]:
    report, base = result.report(), ref.result.report()
    tol, order = ref.tol, ref.order
    f_truth = base["geometry"]["f_px"] * ref.f_scale
    checks = [Check(name, "f (px)", f_truth, report["geometry"]["f_px"], tol.f_frac * f_truth,
                    f"+-{tol.f_frac:.1%}" + (f", unperturbed f x {ref.f_scale:g}" if ref.f_scale != 1 else ""))]

    base_dtheta = {(p["from"] - 1, p["to"] - 1): p["dtheta_deg"] for p in base["geometry"]["pairs"]}
    measured = {(p["from"] - 1, p["to"] - 1): p["dtheta_deg"] for p in report["geometry"]["pairs"]}
    for i in range(4):
        j = (i + 1) % 4
        a, b = order[i], order[j]
        truth = base_dtheta.get((a, b), -base_dtheta.get((b, a), math.nan))   # a reversed step turns the other way
        checks.append(Check(name, f"dtheta {i + 1}->{j + 1} (deg)", truth, measured.get((i, j), math.nan),
                            tol.dtheta_deg, f"unperturbed {a + 1}->{b + 1}" if (a, b) in base_dtheta
                            else f"unperturbed {b + 1}->{a + 1}, reversed"))
    for i, view in enumerate(report["views"]):
        checks.append(Check(name, f"tilt view {i + 1} (deg)", base["views"][order[i]]["tilt_deg"], view["tilt_deg"],
                            tol.tilt_deg, f"unperturbed view {order[i] + 1}"))

    checks.append(Check(name, "label NCC (luminance)", 1.0, label_ncc(ref.result.label, result.label),
                        1 - tol.ncc_min, f"NCC >= {tol.ncc_min}, theta-roll, scale and h range registered"))
    checks.append(Check(name, "label rows shared with the unperturbed label", 1.0,
                        shared_rows_frac(ref.result.label, result.label), None, "reported only"))
    if ref.applied_gains is not None:
        checks.append(_relative_gain_check(name, report, base, order, ref.applied_gains))
        checks.append(Check(name, "label mean dE00", 0.0, mean_delta_e00(ref.result.label, result.label),
                            P3_MEAN_DELTA_E00, f"<= {P3_MEAN_DELTA_E00:g}"))
    extra = _warning_kinds(report) - _warning_kinds(base)
    checks.append(Check(name, "warnings beyond the unperturbed run's", 0.0, float(sum(extra.values())), 0.0,
                        "; ".join(extra) or "none"))
    return checks


def _relative_gain_check(name: str, report: dict, base: dict, order: tuple[int, ...], applied: np.ndarray) -> Check:
    """The recovered gains should undo the applied ones: gain_i * applied_i is the unperturbed gain of the same
    view, up to one factor per channel. Reported as the worst view and channel's ratio after that factor."""
    def bgr(ph):
        return np.array([[g["b"], g["g"], g["r"]] for g in ph["gains"]])
    recovered, unperturbed = bgr(report["photometric"]), bgr(base["photometric"])[list(order)]
    ratio = recovered * applied / unperturbed
    ratio /= np.exp(np.log(ratio).mean(axis=0))
    worst = np.unravel_index(np.argmax(np.abs(ratio - 1)), ratio.shape)
    return Check(name, "relative gains recovered (worst ratio)", 1.0, float(ratio[worst]), P3_GAIN_TOL_FRAC,
                 f"+-2 %, worst at view {worst[0] + 1} {'BGR'[worst[1]]}")


def _sample_case(name: str, order=tuple(range(4)), tol=TOL_EXACT, transform=None, f_scale=1.0) -> Case:
    return perturbation_case(name, lambda: list(sample_views()), order, tol, transform, f_scale)


def _per_view(transform_view):
    """A perturbation applying transform_view to every view alike (no gains to report)."""
    return lambda views: ([transform_view(v) for v in views], None)


# ---------------------------------------------------------------- regression: the sample against the prototypes
# The prototypes' reference numbers on the undistorted sample, plus the prototypes' per-pair and per-view values. Kept here because the prototypes stay in the
# uncommitted scratch area. Where the reference is a range of residuals or counts, a better value is no miss.
REFERENCE = dict(
    f_px=2600.0, tilt_correction_deg=-1.5, k=-0.173,
    min_inliers=70,                                   # inliers 70-446 per pair: more is no regression
    s_tol=0.0025,                                     # s within 0.25 % of 1
    max_residual_h_px=1.0,                            # h residual 0.5-1.0 px
    max_residual_theta_px=2.7,                        # theta residual 2.2-2.7 px RMS
    max_silhouette_bow_px=0.7,                        # every silhouette bows less than 0.7 px after undistortion
    dtheta_deg=(84.76, 97.36, 80.30, 96.34),
    tilt_deg=(-2.07, -3.48, -2.26, -3.06),
    silhouette_residual_px=((0.44, 0.31), (0.25, 0.20), (0.28, 0.34), (0.30, 0.35)),
)
REGRESSION_K_TOL = 0.005             # target: k about -0.173 "within a small tolerance"


def regression_case() -> Case:
    return Case("regression vs prototypes", lambda: (list(sample_views()), REFERENCE), _compare_regression)


def _compare_regression(name: str, result: Result, ref: dict) -> list[Check]:
    report = result.report()
    geometry, distortion = report["geometry"], report["distortion"]
    half_w = sample_views()[0].shape[1] / 2

    def hfov(f):                                   # f as an angle: the horizontal half field of view
        return math.degrees(math.atan(half_w / f))
    checks = [Check(name, "horizontal half FOV from f (deg)", hfov(ref["f_px"]), hfov(geometry["f_px"]),
                    REGRESSION_TOL_DEG, f"reference f {ref['f_px']:g} px, rewrite {geometry['f_px']:.0f} px"),
              Check(name, "f (px)", ref["f_px"], geometry["f_px"], None, "reported only: the reference is approximate"),
              Check(name, "tilt correction (deg)", ref["tilt_correction_deg"], geometry["tilt_correction_deg"],
                    REGRESSION_TOL_DEG),
              Check(name, "distortion k", ref["k"], distortion["k"], REGRESSION_K_TOL)]
    for pair, truth in zip(geometry["pairs"], ref["dtheta_deg"]):
        seam = f"{pair['from']}->{pair['to']}"
        checks += [Check(name, f"dtheta {seam} (deg)", truth, pair["dtheta_deg"], REGRESSION_TOL_DEG),
                   Check(name, f"inliers {seam}", ref["min_inliers"], pair["inliers"], None,
                         limit="at least", note="reference 70-446 per pair"),
                   Check(name, f"s {seam}", 1.0, pair["s"], ref["s_tol"], "within 0.25 % of 1"),
                   Check(name, f"h residual {seam} (px)", ref["max_residual_h_px"], pair["residual_h_px"], None,
                         limit="at most", note="reference 0.5-1.0 px"),
                   Check(name, f"theta residual {seam} (px)", ref["max_residual_theta_px"], pair["residual_theta_px"],
                         None, limit="at most", note="reference 2.2-2.7 px")]
    checks.append(Check(name, "max silhouette bow, plumb-line rows (px)", ref["max_silhouette_bow_px"],
                        max(map(abs, distortion["silhouette_bow_px_after"])), None, limit="below",
                        note="target"))
    for view, tilt, (left, right) in zip(report["views"], ref["tilt_deg"], ref["silhouette_residual_px"]):
        sil = view["silhouette"]
        checks.append(Check(name, f"tilt view {view['view']} (deg)", tilt, view["tilt_deg"], REGRESSION_TOL_DEG))
        for side, truth, measured in (("left", left, sil["residual_px"][0]), ("right", right, sil["residual_px"][1])):
            checks.append(Check(name, f"silhouette residual view {view['view']} {side} (px)", truth, measured,
                                REGRESSION_TOL_PX))
        checks.append(Check(name, f"max silhouette bow view {view['view']}, re-found band (px)",
                            ref["max_silhouette_bow_px"], max(map(abs, sil["bow_px"])), None, limit="below",
                            note="target"))
    return checks


# ---------------------------------------------------------------- P7: synthetic cylinder against ground truth
def p7_case(taper_deg: float = 0.0, scale: float = 1.0, background: str = "sample") -> Case:
    name = "p7 straight" if taper_deg == 0 else f"p7 tapered {taper_deg:g} deg/side"
    if background != "sample":
        name += f" ({background} background)"
    return Case(name, lambda: synthetic.render(taper_deg, background, scale), _compare_p7)


def _compare_p7(name: str, result: Result, truth: synthetic.GroundTruth) -> list[Check]:
    report = result.report()
    geometry = report["geometry"]
    checks = [Check(name, "f (px)", truth.f, geometry["f_px"], P7_F_TOL_FRAC * truth.f, "+-3 %")]
    pairs = {(p["from"], p["to"]): p for p in geometry["pairs"]}
    for k, dtheta in enumerate(truth.delta_theta_deg):
        a, b = k + 1, (k + 1) % 4 + 1
        measured = pairs[(a, b)]["dtheta_deg"] if (a, b) in pairs else math.nan
        checks.append(Check(name, f"dtheta {a}->{b} (deg)", dtheta, measured, P7_DTHETA_TOL_DEG))
    tilt_tol = P7_TILT_TOL_DEG if truth.taper_deg == 0 else P7_TILT_TOL_TAPERED_DEG
    tilts = []
    for view, vt in zip(report["views"], truth.views):
        tilts.append(Check(name, f"tilt view {view['view']} (deg)", vt.tilt_deg, view["tilt_deg"], tilt_tol))
    checks += tilts
    checks.append(Check(name, "tilt bias, mean error (deg)", 0.0, float(np.mean([c.error for c in tilts])), None,
                        "reported only"))
    checks.append(Check(name, "warnings", 0.0, float(len(report["warnings"])), None,
                        "; ".join(w["message"] for w in report["warnings"])))
    return checks


CASES: dict[str, Callable[[float], Case]] = {
    "regression": lambda scale: regression_case(),
    "p1-rotated": lambda scale: _sample_case("p1 start view rotated (2,3,4,1)", P1_ORDER),
    "p2-reversed": lambda scale: _sample_case("p2 order reversed (4,3,2,1)", P2_ORDER),
    "p3-gains": lambda scale: _sample_case("p3 per-view gains + cast", transform=per_view_gains),
    **{f"p4-hue{d}": (lambda scale, d=d: _sample_case(f"p4 hue rotated +{d} deg",
                                                      transform=_per_view(lambda v: hue_rotate(v, d))))
       for d in P4_HUE_DEG},
    **{f"p5-x{x:g}": (lambda scale, x=x: _sample_case(f"p5 resized x{x:g}", tol=TOL_RESIZE, f_scale=x,
                                                      transform=_per_view(lambda v: resize(v, x))))
       for x in P5_FACTORS},
    "p6-crop": lambda scale: _sample_case("p6 off-centre crop 15% of W", tol=TOL_CROP,
                                          transform=_per_view(off_centre_crop)),
    "p7-straight": lambda scale: p7_case(0.0, scale),
    "p7-tapered": lambda scale: p7_case(P7_TAPER_DEG, scale),
}


# ---------------------------------------------------------------- the tables
def summary_table(checks: list[Check]) -> str:
    """One row per case: its verdict and, for a failure, the failing quantities with their measured values."""
    lines = ["| Case | Checks passed | Result | Failing checks (measured vs truth, tolerance) |", "|---|---|---|---|"]
    for case in dict.fromkeys(c.case for c in checks):
        rows = [c for c in checks if c.case == case and c.passed is not None]
        failed = [c for c in rows if not c.passed]
        detail = "; ".join(f"{c.quantity}: {c.measured:.4g} vs {c.truth:.4g} ({c.criterion})" for c in failed)
        lines.append(f"| {case} | {len(rows) - len(failed)}/{len(rows)} | {'**FAIL**' if failed else 'pass'} | "
                     f"{detail or '-'} |")
    return "\n".join(lines) + "\n"


def markdown_table(checks: list[Check]) -> str:
    lines = ["| Case | Quantity | Truth | Measured | Error | Tolerance | Result |",
             "|---|---|---|---|---|---|---|"]
    for c in checks:
        tol = c.criterion + (f" ({c.note})" if c.note and c.passed is not None else "")
        verdict = {True: "pass", False: "**FAIL**", None: "info" + (f": {c.note}" if c.note else "")}[c.passed]
        lines.append(f"| {c.case} | {c.quantity} | {c.truth:.4g} | {c.measured:.4g} | {c.error:+.3g} | {tol} | {verdict} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tools.validate", description=__doc__.splitlines()[0])
    parser.add_argument("--case", action="append", choices=sorted(CASES), help="run only these cases (repeatable)")
    parser.add_argument("--scale", type=float, default=1.0, help="synthetic image scale (1.0 = sample size)")
    parser.add_argument("--out", help="also write the tables to this Markdown file")
    args = parser.parse_args(argv)

    checks = []
    for key in args.case or list(CASES):
        case = CASES[key](args.scale)
        print(f"running {case.name} ...", file=sys.stderr, flush=True)
        checks += run_case(case)
    tables = summary_table(checks) + "\n" + markdown_table(checks)
    sys.stdout.reconfigure(encoding="utf-8")      # the table's ± on a Windows console
    print(tables)
    failed = sum(c.passed is False for c in checks)
    print(f"{failed} of {sum(c.passed is not None for c in checks)} checks failed", file=sys.stderr)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(f"<!-- written by `uv run python -m tools.validate --out {args.out}`; "
                     f"tolerances frozen 2026-10-31 -->\n\n" + tables)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
