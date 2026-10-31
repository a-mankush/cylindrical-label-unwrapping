"""CLI: load the views, call run(), write the outputs. Holds no pipeline logic.

    uv run python -m bottle_unroll <dir with 4 images> -o <out dir> [--debug] [--baseline]

Views are taken in filename-sorted order (A2). Exit 0 on success (warnings included), 1 on PipelineError.
"""
import argparse
from pathlib import Path
import sys

import cv2

from .errors import PipelineError
from .pipeline import run

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="bottle_unroll", description=__doc__.splitlines()[0])
    parser.add_argument("input_dir", type=Path, help="directory holding the 4 views (taken in filename order)")
    parser.add_argument("-o", "--output", type=Path, required=True, help="directory to write the outputs to")
    parser.add_argument("--debug", action="store_true", help="also write the per-stage interview figures")
    parser.add_argument("--baseline", action="store_true", help="also render and score the baseline feather variant")
    args = parser.parse_args(argv)

    paths = sorted(p for p in args.input_dir.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    images = [cv2.imread(str(p), cv2.IMREAD_COLOR) for p in paths]
    for p, img in zip(paths, images):
        if img is None:
            print(f"error: cannot read image {p}", file=sys.stderr)
            return 1
    try:
        result = run(images, debug=args.debug, baseline=args.baseline)
    except PipelineError as err:
        for w in err.warnings:
            print(f"warning: {w}", file=sys.stderr)
        print(f"error: {err}", file=sys.stderr)
        return 1

    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / "unrolled_label.png"), result.label)
    (out / "report.txt").write_text(result.to_text(), encoding="utf-8")
    (out / "report.json").write_text(result.to_json(), encoding="utf-8")
    if result.baseline_label is not None:
        cv2.imwrite(str(out / "baseline_label.png"), result.baseline_label)
    if result.debug:
        (out / "debug").mkdir(exist_ok=True)
        for name, figure in result.debug.items():
            cv2.imwrite(str(out / "debug" / f"{name}.png"), figure)
    for w in result.warnings:
        print(f"warning: {w}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
