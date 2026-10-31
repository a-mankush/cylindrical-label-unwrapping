"""Score: seam-quality metrics, measured rather than eyeballed.

    score(composite, unrolled_views, geometry) -> Metrics

Per seam, including 4->1 on a closed loop (the label P is measured against its own sources V, the unrolled views):
  1. corridor SSIM       SSIM(grey V_a, grey V_b) over the pair's corridor (Wang et al., Gaussian sigma 1.5): how
                         well the two views agree before any blending; low means misalignment, the cause of ghosting.
  2. seam step ratio     (dE00 step + gradient jump) across the seam / the same in non-seam columns. The dE00 step
                         is the CIEDE2000 difference between the mean Lab of the 3 px left and right of the seam,
                         the gradient jump the mean |dL*/dx| there; both averaged over the rows. The non-seam
                         columns are every label column outside all the overlaps, where one view alone supplies
                         the label, measured the same way down each straight column and averaged. They are the
                         same columns for the chosen and the baseline composite. ~1: the seam is no more
                         visible than the label's own content.
  3. HFI-SSIM            SSIM between high-pass P and high-pass V (I - GaussianBlur(I, 2)), in a strip +- 0.03
                         radii around the seam, V being the view each side of the seam belongs to (Qureshi et al.
                         2012): doubled edges match neither view, so ghosting drops it.
  4. sharpness retention variance of the Laplacian of P over that of V in the same strip: < 1 means blurred.
"""
from dataclasses import asdict, dataclass, field

import cv2
import numpy as np

from . import config
from .colour import ciede2000, srgb8_to_lab
from .composite import Composite
from .geometry import Geometry


@dataclass(frozen=True)
class SeamMetrics:
    """The fixed metrics for one seam."""

    seam: str                       # "a->b", 1-based views
    corridor_ssim: float
    step_ratio: float
    hfi_ssim: float
    sharpness_retention: float

    def as_dict(self, *names: str) -> dict:
        """The seam's name and the named metrics (all of them when none are named), for the reports."""
        values = asdict(self)
        return {key: value for key, value in values.items() if key == "seam" or not names or key in names}


@dataclass
class Metrics:
    seams: list[SeamMetrics] = field(default_factory=list)


def score(composite: Composite, unrolled_views: list[np.ndarray], geometry: Geometry) -> Metrics:
    label = composite.label
    grey_p = _grey(label)
    lab_p = srgb8_to_lab(label)
    greys = [_grey(v) for v in unrolled_views]
    strip = max(int(round(config.SEAM_STRIP_RADII * geometry.px_per_radian)), 1)
    reference = _non_seam_step(lab_p, composite.seams)
    seams = []
    for seam in composite.seams:
        corridor = _columns_mask(label.shape, seam.corridor)
        right = seam.b if seam.left == seam.a else seam.a
        left_side, in_strip = _sides(label.shape, seam.columns, strip)

        corridor_ssim = _ssim_map(greys[seam.a], greys[seam.b], 255.0)[corridor].mean()

        step_ratio = _step(lab_p, seam.columns) / max(reference, 1e-6)

        hp = _high_pass(grey_p)
        hfi = np.where(left_side, _hfi_map(hp, greys[seam.left]), _hfi_map(hp, greys[right]))[in_strip].mean()

        lap_p = cv2.Laplacian(grey_p, cv2.CV_64F, ksize=3)
        lap_v = np.where(left_side, cv2.Laplacian(greys[seam.left], cv2.CV_64F, ksize=3),
                         cv2.Laplacian(greys[right], cv2.CV_64F, ksize=3))
        sharpness = lap_p[in_strip].var() / max(lap_v[in_strip].var(), 1e-9)

        seams.append(SeamMetrics(seam=seam.name, corridor_ssim=float(corridor_ssim), step_ratio=float(step_ratio),
                                 hfi_ssim=float(hfi), sharpness_retention=float(sharpness)))
    return Metrics(seams=seams)


def _grey(bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float64)


def _columns_mask(shape, columns: tuple[int, int]) -> np.ndarray:
    width = shape[1]
    cols = (columns[0] + np.arange((columns[1] - columns[0]) % width + 1)) % width
    mask = np.zeros(shape[:2], bool)
    mask[:, cols] = True
    return mask


def _sides(shape, columns: np.ndarray, strip: int) -> tuple[np.ndarray, np.ndarray]:
    """Per label sample: is it left of the seam, and is it within +-strip columns of it (wrap-aware)."""
    width = shape[1]
    offset = (np.arange(width)[None, :] - columns[:, None] + width // 2) % width - width // 2
    return offset < 0, np.abs(offset + 0.5) <= strip


def _non_seam_step(lab: np.ndarray, seams) -> float:
    """The seam step measured down every straight label column outside all the overlaps, averaged."""
    rows, width = lab.shape[:2]
    in_overlap = np.zeros(width, bool)
    for seam in seams:
        in_overlap |= _columns_mask((1, width), seam.overlap)[0]
    columns = np.flatnonzero(~in_overlap)
    if not len(columns):
        return float("nan")
    return float(np.mean([_step(lab, np.full(rows, c)) for c in columns]))


def _step(lab: np.ndarray, columns: np.ndarray) -> float:
    """Mean over rows of dE00(left 3 px, right 3 px) + |dL*/dx| across the column, columns per row (wrapping)."""
    width = lab.shape[1]
    rows = np.arange(lab.shape[0])[:, None]
    k = config.STEP_BAND_PX
    left = lab[rows, (columns[:, None] - np.arange(1, k + 1)[None, :]) % width].mean(axis=1)
    right = lab[rows, (columns[:, None] + np.arange(k)[None, :]) % width].mean(axis=1)
    jump = np.abs(lab[rows[:, 0], columns % width, 0] - lab[rows[:, 0], (columns - 1) % width, 0])
    return float(ciede2000(left, right).mean() + jump.mean())


def _ssim_map(x: np.ndarray, y: np.ndarray, data_range: float) -> np.ndarray:
    """SSIM map (Wang et al. 2004): Gaussian window sigma 1.5, K1 = 0.01, K2 = 0.03."""
    def blur(img):
        return cv2.GaussianBlur(img, (0, 0), config.SSIM_SIGMA)
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    mx, my = blur(x), blur(y)
    vx, vy, cxy = blur(x * x) - mx * mx, blur(y * y) - my * my, blur(x * y) - mx * my
    return ((2 * mx * my + c1) * (2 * cxy + c2)) / ((mx * mx + my * my + c1) * (vx + vy + c2))


def _high_pass(grey: np.ndarray) -> np.ndarray:
    return grey - cv2.GaussianBlur(grey, (0, 0), config.HIGH_PASS_SIGMA)


def _hfi_map(hp_label: np.ndarray, grey_view: np.ndarray) -> np.ndarray:
    hp_view = _high_pass(grey_view)
    data_range = float(max(np.ptp(hp_label), np.ptp(hp_view), 1e-6))
    return _ssim_map(hp_label, hp_view, data_range)
