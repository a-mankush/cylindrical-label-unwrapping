"""cv2.Stitcher baseline: a general panorama stitcher on the sample, expected to fail (ADR 0001).

    uv run python -m tools.stitcher_baseline <dir with 4 images> [--out outputs/stitcher_baseline.md]

OpenCV's Stitcher (AutoStitch: features, homographies, rotational bundle adjustment, cylindrical or affine
warp) assumes the camera rotates about its own optical centre (PANORAMA) or that the scene is a plane
(SCANS). Here the camera orbits a fixed, curved bottle, so neither model holds. Each consecutive pair, the
4->1 wrap pair and all 4 views are tried in both modes and the stitcher's status is recorded. The pipeline
does not use this script.
"""
import argparse
from dataclasses import dataclass
from pathlib import Path
import sys

import cv2
import numpy as np

MODES = (("PANORAMA", cv2.Stitcher_PANORAMA), ("SCANS", cv2.Stitcher_SCANS))
VIEW_SETS = ((1, 2), (2, 3), (3, 4), (4, 1), (1, 2, 3, 4))
STATUS = {cv2.Stitcher_OK: "OK", cv2.Stitcher_ERR_NEED_MORE_IMGS: "ERR_NEED_MORE_IMGS",
          cv2.Stitcher_ERR_HOMOGRAPHY_EST_FAIL: "ERR_HOMOGRAPHY_EST_FAIL",
          cv2.Stitcher_ERR_CAMERA_PARAMS_ADJUST_FAIL: "ERR_CAMERA_PARAMS_ADJUST_FAIL"}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


@dataclass(frozen=True)
class Attempt:
    mode: str
    views: tuple[int, ...]               # 1-based, in the order given to the stitcher
    status: str
    panorama_shape: tuple[int, ...] | None

    @property
    def name(self) -> str:
        return f"{self.views[0]}->{self.views[1]}" if len(self.views) == 2 else ",".join(map(str, self.views))


def run(views: list[np.ndarray]) -> list[Attempt]:
    """Stitch every view set of VIEW_SETS in both modes; one Attempt each."""
    attempts = []
    for mode_name, mode in MODES:
        for chosen in VIEW_SETS:
            status, pano = cv2.Stitcher_create(mode).stitch([views[i - 1] for i in chosen])
            attempts.append(Attempt(mode_name, chosen, STATUS.get(status, str(status)),
                                    None if pano is None or pano.size == 0 else tuple(pano.shape)))
    return attempts


def markdown_table(attempts: list[Attempt]) -> str:
    lines = [f"<!-- written by `uv run python -m tools.stitcher_baseline samples --out "
             f"outputs/stitcher_baseline.md`; OpenCV {cv2.__version__} -->", "",
             "| Mode | Views | Status | Panorama size |", "|---|---|---|---|"]
    for a in attempts:
        size = "-" if a.panorama_shape is None else f"{a.panorama_shape[1]} x {a.panorama_shape[0]}"
        lines.append(f"| {a.mode} | {a.name} | {a.status} | {size} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="tools.stitcher_baseline", description=__doc__.splitlines()[0])
    parser.add_argument("input_dir", type=Path, help="directory holding the 4 views (taken in filename order)")
    parser.add_argument("--out", type=Path, help="write the result table here as Markdown")
    args = parser.parse_args(argv)
    paths = sorted(p for p in args.input_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    views = [cv2.imread(str(p), cv2.IMREAD_COLOR) for p in paths]
    if len(views) != 4 or any(v is None for v in views):
        print(f"error: need 4 readable images in {args.input_dir}", file=sys.stderr)
        return 1
    table = markdown_table(run(views))
    print(table, end="")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(table, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
