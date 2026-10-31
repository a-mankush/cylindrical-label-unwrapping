"""Validation: run the pipeline on perturbations, in memory, and print a pass/fail table.

    uv run python -m tools.validate [--case NAME ...] [--scale S] [--out table.md]

Each case builds its 4 views in memory, deterministically (fixed seeds). It runs them through
bottle_unroll.run, the pipeline's one seam, and turns the report into checks, each a measured value
against a truth under a tolerance. The tolerances below are frozen as first written, before any run,
and are never loosened. Failures are reported, not hidden, and the exit code is 1 when any check fails.

To add a perturbation (P1-P6), write a builder returning (views, truth) and a compare function turning
(report, truth) into checks, then register a Case in CASES. The runner and the table stay unchanged.
"""
from dataclasses import dataclass
import argparse
import math
import sys
from typing import Any, Callable

import numpy as np

from bottle_unroll import PipelineError, run

from . import synthetic

# ---------------------------------------------------------------- frozen tolerances. Never loosen these.
P7_F_TOL_FRAC = 0.03                 # f within +-3 %
P7_DTHETA_TOL_DEG = 0.3              # each Δθ within +-0.3 deg
P7_TILT_TOL_DEG = 0.3                # tilt within +-0.3 deg ...
P7_TILT_TOL_TAPERED_DEG = 0.5        # ... +-0.5 deg on the 0.5 deg/side taper, its bias reported
P7_TAPER_DEG = 0.5


@dataclass(frozen=True)
class Check:
    case: str
    quantity: str
    truth: float
    measured: float
    tolerance: float | None          # absolute; None = reported only, no verdict
    note: str = ""

    @property
    def error(self) -> float:
        return self.measured - self.truth

    @property
    def passed(self) -> bool | None:
        if self.tolerance is None:
            return None
        return bool(np.isfinite(self.measured) and abs(self.error) <= self.tolerance)


@dataclass(frozen=True)
class Case:
    name: str
    build: Callable[[], tuple[list[np.ndarray], Any]]      # -> (4 views in memory, truth or reference)
    compare: Callable[[str, dict, Any], list[Check]]       # (case name, report, truth) -> checks


def run_case(case: Case) -> list[Check]:
    """Build the case's views, run the pipeline on them and compare. A PipelineError is one failed check."""
    views, truth = case.build()
    try:
        result = run(views)
    except PipelineError as err:
        return [Check(case.name, f"pipeline error at {err.stage}", 0.0, math.nan, 0.0, str(err))]
    return case.compare(case.name, result.report(), truth)


# ---------------------------------------------------------------- P7: synthetic cylinder against ground truth
def p7_case(taper_deg: float = 0.0, scale: float = 1.0, background: str = "sample") -> Case:
    name = "p7 straight" if taper_deg == 0 else f"p7 tapered {taper_deg:g} deg/side"
    if background != "sample":
        name += f" ({background} background)"
    return Case(name, lambda: synthetic.render(taper_deg, background, scale), _compare_p7)


def _compare_p7(name: str, report: dict, truth: synthetic.GroundTruth) -> list[Check]:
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
    "p7-straight": lambda scale: p7_case(0.0, scale),
    "p7-tapered": lambda scale: p7_case(P7_TAPER_DEG, scale),
}


# ---------------------------------------------------------------- the table
def markdown_table(checks: list[Check]) -> str:
    lines = ["| Case | Quantity | Truth | Measured | Error | Tolerance | Result |",
             "|---|---|---|---|---|---|---|"]
    for c in checks:
        tol = "-" if c.tolerance is None else f"±{c.tolerance:.4g}" + (f" ({c.note})" if c.note else "")
        verdict = {True: "pass", False: "**FAIL**", None: "info" + (f": {c.note}" if c.note and c.tolerance is None
                                                                     else "")}[c.passed]
        lines.append(f"| {c.case} | {c.quantity} | {c.truth:.4g} | {c.measured:.4g} | {c.error:+.3g} | {tol} | {verdict} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tools.validate", description=__doc__.splitlines()[0])
    parser.add_argument("--case", action="append", choices=sorted(CASES), help="run only these cases (repeatable)")
    parser.add_argument("--scale", type=float, default=1.0, help="synthetic image scale (1.0 = sample size)")
    parser.add_argument("--out", help="also write the table to this Markdown file")
    args = parser.parse_args(argv)

    checks = []
    for key in args.case or list(CASES):
        case = CASES[key](args.scale)
        print(f"running {case.name} ...", file=sys.stderr)
        checks += run_case(case)
    table = markdown_table(checks)
    sys.stdout.reconfigure(encoding="utf-8")      # the table's ± on a Windows console
    print(table)
    failed = sum(c.passed is False for c in checks)
    print(f"{failed} of {sum(c.passed is not None for c in checks)} checks failed", file=sys.stderr)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(table)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
