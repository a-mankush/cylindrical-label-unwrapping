"""Behaviour of the pipeline through its one seam, run(images) -> Result.

Expected values come from the prototype reports (find_bottle on the
sample), never from re-running the pipeline's own maths.
"""
from pathlib import Path

import cv2
import numpy as np
import pytest

from bottle_unroll import run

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
