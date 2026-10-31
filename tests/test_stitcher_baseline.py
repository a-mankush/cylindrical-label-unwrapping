"""The cv2.Stitcher baseline (ADR 0001): a general panorama stitcher, expected to fail on the sample."""
from pathlib import Path
import subprocess
import sys

import cv2

from tools import stitcher_baseline

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "samples"


def test_stitcher_needs_more_images_on_every_pair_and_the_whole_sample_in_both_modes():
    views = [cv2.imread(str(p)) for p in sorted(SAMPLE.glob("*.png"))]
    attempts = stitcher_baseline.run(views)
    tried = {(a.mode, a.views) for a in attempts}
    assert tried == {(mode, views) for mode in ("PANORAMA", "SCANS")
                     for views in ((1, 2), (2, 3), (3, 4), (4, 1), (1, 2, 3, 4))}
    for a in attempts:
        assert a.status == "ERR_NEED_MORE_IMGS" and a.panorama_shape is None


def test_cli_records_the_failure_as_a_markdown_table(tmp_path):
    out = tmp_path / "stitcher_baseline.md"
    proc = subprocess.run([sys.executable, "-m", "tools.stitcher_baseline", str(SAMPLE), "--out", str(out)],
                          capture_output=True, text=True, encoding="utf-8", cwd=ROOT)
    assert proc.returncode == 0, proc.stderr
    table = out.read_text(encoding="utf-8")
    assert "| PANORAMA | 4->1 | ERR_NEED_MORE_IMGS | - |" in table
    assert "| SCANS | 1,2,3,4 | ERR_NEED_MORE_IMGS | - |" in table
