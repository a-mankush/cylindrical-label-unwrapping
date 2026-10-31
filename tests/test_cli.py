"""One end-to-end run of the thin CLI on the sample, plus its error path."""
import json
from pathlib import Path
import shutil
import subprocess
import sys

import cv2
import numpy as np

from tests.test_pipeline import _distort
from tools import synthetic

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "samples"


def cli(*args):
    return subprocess.run([sys.executable, "-m", "bottle_unroll", *map(str, args)],
                          capture_output=True, text=True, encoding="utf-8", cwd=ROOT)


def test_cli_writes_label_and_reports_and_debug_figures(tmp_path):
    out = tmp_path / "out"
    proc = cli(SAMPLE, "-o", out, "--debug", "--baseline")
    assert proc.returncode == 0, proc.stderr
    label = cv2.imread(str(out / "unrolled_label.png"))
    assert label is not None and label.shape[1] > 2 * label.shape[0]
    assert cv2.imread(str(out / "baseline_label.png")) is not None
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert report["geometry"]["topology"] == "closed loop"
    text = (out / "report.txt").read_text(encoding="utf-8")
    assert "Focal length f =" in text and "tilt correction" in text
    assert "Topology: closed loop" in text and "Label h range" in text and "Placement" in text
    for w in report["warnings"]:                          # warnings also go to stderr
        assert w["message"] in proc.stderr
    for i in range(1, 5):
        assert (out / "debug" / f"silhouettes_view{i}.png").exists()
        assert (out / "debug" / f"undistorted_view{i}.png").exists()
        assert (out / "debug" / f"unrolled_view{i}.png").exists()
        assert (out / "debug" / f"label_rows_view{i}.png").exists()
    for a, b in ((1, 2), (2, 3), (3, 4), (4, 1)):
        assert (out / "debug" / f"pair_matches_{a}_{b}.png").exists()


def test_cli_exits_1_naming_stage_view_and_value_when_a_view_has_no_bottle(tmp_path):
    src = tmp_path / "in"
    src.mkdir()
    views = sorted(SAMPLE.glob("*.png"))
    for p in views:
        shutil.copy(p, src / p.name)
    blank = np.full_like(cv2.imread(str(views[2])), 128)
    cv2.imwrite(str(src / views[2].name), blank)          # view 3, in filename order
    proc = cli(src, "-o", tmp_path / "out")
    assert proc.returncode == 1
    assert "locate" in proc.stderr and "view 3" in proc.stderr and "value: 0" in proc.stderr
    assert not (tmp_path / "out" / "unrolled_label.png").exists()


def test_cli_rejects_unknown_flags(tmp_path):
    assert cli(SAMPLE, "-o", tmp_path, "--focal", "2600").returncode != 0


def test_cli_prints_the_warnings_collected_before_an_error_then_exits_1(tmp_path):
    """A lens beyond the search bound warns in Locate (k = 0); swapping views 2 and 3 then leaves
    1->2 without an overlap, an error in Solve Geometry. The Locate warning still reaches stderr, before the error."""
    views, _ = synthetic.render(taper_deg=0.0, background="busy", scale=0.5)
    src = tmp_path / "in"
    src.mkdir()
    for name, view in zip("abcd", (views[0], views[2], views[1], views[3])):
        cv2.imwrite(str(src / f"{name}.png"), _distort(view, 0.55))
    proc = cli(src, "-o", tmp_path / "out")
    assert proc.returncode == 1
    lines = proc.stderr.splitlines()
    warning = next(i for i, line in enumerate(lines) if line.startswith("warning:") and "bound" in line)
    error = next(i for i, line in enumerate(lines) if line.startswith("error:"))
    assert "[locate]" in lines[warning] and "[solve_geometry]" in lines[error]
    assert warning < error
