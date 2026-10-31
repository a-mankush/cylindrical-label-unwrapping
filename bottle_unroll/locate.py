"""Locate: find the bottle's silhouettes in all 4 views, without any colour prior.

    locate(views) -> Located

Method:
  1. candidates  long near-vertical edge runs, found by shearing a vertical-edge mask over a range of
                 slopes so that each line of that slope becomes a column, then taking the longest unbroken
                 run per column (greedy non-maximum suppression over slope and column).
  2. pairs       every (left, right) pair of runs in a view, scored by shared rows x overlap ratio x support.
                 A cylinder's two silhouettes span the same rows; unrelated background verticals rarely do.
  3. across      the bottle is the one object of about the same width in all 4 views (A12, A18): pick one
                 pair per view maximising sum(log score), with a log-width spread beyond 10% penalised.
  4. refine      per row, the outermost strong |gx| peak near the coarse line, parabolic sub-pixel, then a
                 robust line fit x = a*y + b. The silhouette band is the longest stretch where at least one
                 edge stays on its line (the lid step and the base rounding bend both edges at once).

Later commits add the plumb-line undistortion and the re-find on undistorted views here; callers never
see that ordering.
"""
from dataclasses import dataclass, field
import itertools
import math

import cv2
import numpy as np

from . import config as C
from .errors import PipelineError, Warning

STAGE = "locate"


@dataclass(frozen=True)
class Line:
    """Image line x = a*y + b (y is the row)."""

    a: float
    b: float

    def x(self, y):
        return self.a * y + self.b


@dataclass(frozen=True)
class Silhouette:
    """One view's two silhouette lines and the rows over which both are straight (the band)."""

    left: Line
    right: Line
    band: tuple[int, int]            # first and last row of the silhouette band
    residual_px: tuple[float, float]  # RMS of the edge points about each line

    @property
    def mid_row(self) -> float:
        return (self.band[0] + self.band[1]) / 2

    @property
    def axis_x(self) -> float:
        """x of the bottle's image axis at the band's middle row."""
        return (self.left.x(self.mid_row) + self.right.x(self.mid_row)) / 2

    @property
    def half_width(self) -> float:
        return (self.right.x(self.mid_row) - self.left.x(self.mid_row)) / 2


@dataclass
class Located:
    views: list[np.ndarray]          # undistorted views (identical to the input until undistortion lands)
    k: float                         # division-model distortion coefficient
    silhouettes: list[Silhouette]
    warnings: list[Warning] = field(default_factory=list)


def locate(views: list[np.ndarray]) -> Located:
    grays = [cv2.cvtColor(v, cv2.COLOR_BGR2GRAY) for v in views]
    blurred = [cv2.GaussianBlur(g, (0, 0), C.EDGE_BLUR_SIGMA_FRAC_W * g.shape[1]).astype(np.float32) for g in grays]
    candidates = [_candidate_runs(b) for b in blurred]
    per_view = []
    for i, (runs, g) in enumerate(zip(candidates, grays)):
        pairs = _view_pairs(runs, g.shape[1])
        if not pairs:
            raise PipelineError(STAGE, i + 1, len(runs), "no silhouette pair found (number of vertical edge runs)")
        per_view.append(pairs)
    chosen = _choose_across_views(per_view)
    silhouettes = []
    for i, (b, pair) in enumerate(zip(blurred, chosen)):
        sil = _refine(b, pair)
        height = b.shape[0]
        if sil.band[1] - sil.band[0] < C.MIN_BAND_FRAC_H * height:
            raise PipelineError(STAGE, i + 1, (sil.band[1] - sil.band[0]) / height,
                                "silhouette band shorter than 6% of the image height (fraction of H)")
        silhouettes.append(sil)
    return Located(views=list(views), k=0.0, silhouettes=silhouettes)


# ---------------------------------------------------------------- 1. candidate runs
def _candidate_runs(blurred: np.ndarray) -> list[dict]:
    """Long near-vertical edge runs, in full-resolution coordinates."""
    s = C.EDGE_SCAN_SCALE
    small = cv2.resize(blurred, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    gx = cv2.Sobel(small, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(small, cv2.CV_32F, 0, 1, ksize=3)
    edges = ((np.abs(gx) > np.percentile(np.abs(gx), C.EDGE_PERCENTILE))
             & (np.abs(gx) > C.EDGE_GX_OVER_GY * np.abs(gy))).astype(np.uint8)
    h, w = edges.shape
    slopes = np.tan(np.radians(np.arange(-C.SLOPE_MAX_DEG, C.SLOPE_MAX_DEG + 1e-9, C.SLOPE_STEP_DEG)))
    close = np.ones((max(int(round(C.RUN_CLOSE_FRAC_H * h)) | 1, 1), 1), np.uint8)
    runs = np.zeros((len(slopes), w))
    ends = np.zeros((len(slopes), w), int)
    for k, a in enumerate(slopes):
        # sheared(x, y) = edges(x + a*(y - h/2), y): a line of slope a becomes a column
        shear = np.float32([[1, a, -a * h / 2], [0, 1, 0]])
        col = cv2.warpAffine(edges, shear, (w, h), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
        col = cv2.dilate(col, np.ones((1, 3), np.uint8))
        col = cv2.morphologyEx(col, cv2.MORPH_CLOSE, close)
        runs[k], ends[k] = _longest_column_runs(col)
    out = []
    nms = max(int(round(C.NMS_HALF_WIDTH_FRAC_W * w)), 1)
    min_run = C.MIN_RUN_FRAC_H * h
    while True:
        k, c = np.unravel_index(np.argmax(runs), runs.shape)
        if runs[k, c] < min_run:
            break
        y1 = ends[k, c]
        y0 = y1 - runs[k, c] + 1
        a = slopes[k]
        x_mid = c + a * ((y0 + y1) / 2 - h / 2)   # x of the line at its mid-run row (scan resolution)
        out.append(dict(a=a, b=(x_mid - a * (y0 + y1) / 2) / s, y0=y0 / s, y1=y1 / s, support=(y1 - y0) / s))
        runs[:, max(c - nms, 0):c + nms + 1] = 0
    return out


def _longest_column_runs(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per column, the length of the longest unbroken run of ones and the row where it ends."""
    current = np.zeros(mask.shape[1])
    best = np.zeros(mask.shape[1])
    end = np.zeros(mask.shape[1], int)
    for y in range(mask.shape[0]):
        current = (current + 1) * mask[y]
        longer = current > best
        best[longer] = current[longer]
        end[longer] = y
    return best, end


# ---------------------------------------------------------------- 2. pairs within a view
def _view_pairs(runs: list[dict], width: int) -> list[dict]:
    pairs = []
    for L, R in itertools.permutations(runs, 2):
        y0, y1 = max(L["y0"], R["y0"]), min(L["y1"], R["y1"])
        if y1 <= y0:
            continue
        y_mid = (y0 + y1) / 2
        x_left, x_right = L["a"] * y_mid + L["b"], R["a"] * y_mid + R["b"]
        w = x_right - x_left
        if w < C.MIN_WIDTH_FRAC_W * width:
            continue
        if (R["a"] - L["a"]) * (y1 - y0) < -C.MAX_NARROWING * w:
            continue
        shared = y1 - y0
        union = max(L["y1"], R["y1"]) - min(L["y0"], R["y0"])
        support = min(L["support"], R["support"]) / max(L["y1"] - L["y0"], R["y1"] - R["y0"], 1)
        pairs.append(dict(L=L, R=R, w=w, x=(x_left + x_right) / 2, y0=y0, y1=y1,
                          score=shared * (shared / union) * min(support, 1.0)))
    pairs.sort(key=lambda p: -p["score"])
    distinct = []
    for p in pairs:
        if all(abs(p["x"] - q["x"]) > C.DUPLICATE_FRAC * q["w"] or abs(p["w"] - q["w"]) > C.DUPLICATE_FRAC * q["w"]
               for q in distinct):
            distinct.append(p)
        if len(distinct) == C.TOP_PAIRS_PER_VIEW:
            break
    return distinct


# ---------------------------------------------------------------- 3. one pair per view
def _choose_across_views(per_view: list[list[dict]]) -> list[dict]:
    best, best_combo, best_spread = -np.inf, None, None
    for combo in itertools.product(*per_view):
        log_w = np.log([p["w"] for p in combo])
        spread = log_w.std()
        excess = max(0.0, spread - C.WIDTH_SPREAD_FREE) / C.WIDTH_SPREAD_STEP
        score = np.log([p["score"] for p in combo]).sum() - C.WIDTH_SPREAD_PENALTY * len(combo) * excess
        if score > best:
            best, best_combo, best_spread = score, combo, spread
    if best_spread > C.WIDTH_SPREAD_FREE:
        raise PipelineError(STAGE, None, float(best_spread),
                            "no combination of silhouette pairs passes the 10% cross-view width gate (log-width spread)")
    return list(best_combo)


# ---------------------------------------------------------------- 4. refine
def _robust_line(y: np.ndarray, x: np.ndarray) -> tuple[float, float, float]:
    keep = np.ones(len(y), bool)
    for _ in range(C.ROBUST_FIT_ITERATIONS):
        a, b = np.polyfit(y[keep], x[keep], 1)
        r = x - (a * y + b)
        keep = np.abs(r) < max(C.ROBUST_FIT_SIGMAS * r[keep].std(), C.ROBUST_FIT_MIN_TOL_PX)
    return float(a), float(b), float(r[keep].std())


def _edge_points(gx: np.ndarray, rows: np.ndarray, line: dict, side: str, half_window: int) -> np.ndarray:
    """Per row, the sub-pixel x of the outermost strong |gx| peak near the coarse line (NaN if none)."""
    width = gx.shape[1]
    xs = np.full(len(rows), np.nan)
    step = 1 if side == "L" else -1
    for k, y in enumerate(rows):
        xc = int(round(line["a"] * y + line["b"]))
        lo, hi = xc - half_window, xc + half_window + 1
        if lo < 1 or hi > width - 1:
            continue
        p = np.abs(gx[y, lo:hi])
        if p.max() <= 0:
            continue
        strong = np.flatnonzero(p >= C.REFINE_PEAK_FRAC * p.max())
        i = strong[0] if side == "L" else strong[-1]          # outermost strong response
        while 0 < i < len(p) - 1 and p[i + step] > p[i]:     # climb to its peak, inward
            i += step
        d = 0.0
        if 0 < i < len(p) - 1:
            den = p[i - 1] - 2 * p[i] + p[i + 1]
            d = 0.5 * (p[i - 1] - p[i + 1]) / den if den < 0 else 0.0
        xs[k] = lo + i + d
    return xs


def _longest_true_run(good: np.ndarray) -> np.ndarray:
    """Mask of the longest run of True values."""
    n, lab = cv2.connectedComponents(good.astype(np.uint8)[:, None])[:2]
    lab = lab.ravel()
    if n < 2:
        return np.zeros_like(good)
    k = 1 + int(np.argmax([(lab == j).sum() for j in range(1, n)]))
    return lab == k


def _refine(blurred: np.ndarray, pair: dict) -> Silhouette:
    H, W = blurred.shape
    gx = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3)
    half_window = max(int(C.REFINE_HALF_WINDOW_FRAC_W * W), 4)
    L, R = pair["L"], pair["R"]
    shared0, shared1 = max(L["y0"], R["y0"]), min(L["y1"], R["y1"])
    margin = C.REFINE_ROW_MARGIN_FRAC_H * H
    rows = np.arange(int(shared0 - margin), int(shared1 + margin))
    rows = rows[(rows >= 0) & (rows < H)]
    xL = _edge_points(gx, rows, L, "L", half_window)
    xR = _edge_points(gx, rows, R, "R", half_window)
    core = (rows >= shared0) & (rows <= shared1)
    win_len = int(C.BAND_WINDOW_FRAC_H * H) | 1
    window = np.ones(win_len) / win_len

    def smooth_ok(mask):
        return np.convolve(mask.astype(float), window, "same") >= C.BAND_WINDOW_MIN_INLIERS

    def straight_run(xs):
        """Fit on the coarse rows, then iterate: longest stretch where the edge stays on its line."""
        have = ~np.isnan(xs)
        fit = core & have
        for _ in range(3):
            a, b, _ = _robust_line(rows[fit], xs[fit])
            on = have & (np.abs(xs - (a * rows + b)) < C.ON_LINE_PX)
            run = _longest_true_run(smooth_ok(on))
            fit = run & on
        return rows[run][[0, -1]], fit

    (topL, botL), fitL = straight_run(xL)
    (topR, botR), fitR = straight_run(xR)
    # The lid step and the base rounding bend both silhouettes at the same rows; a blemish breaks only one.
    aL, bL, _ = _robust_line(rows[fitL], xL[fitL])
    aR, bR, _ = _robust_line(rows[fitR], xR[fitR])
    onL = ~np.isnan(xL) & (np.abs(xL - (aL * rows + bL)) < C.ON_LINE_PX)
    onR = ~np.isnan(xR) & (np.abs(xR - (aR * rows + bR)) < C.ON_LINE_PX)
    union_margin = C.BAND_UNION_MARGIN_FRAC_H * H
    good = smooth_ok(onL | onR) & (rows >= min(topL, topR) - union_margin) & (rows <= max(botL, botR) + union_margin)
    run = _longest_true_run(good)
    if not run.any():
        return Silhouette(Line(aL, bL), Line(aR, bR), (0, 0), (math.nan, math.nan))
    y0, y1 = rows[run][[0, -1]]
    trim = int(C.BAND_TRIM * (y1 - y0))
    y0, y1 = y0 + trim, y1 - trim
    inside = (rows >= y0) & (rows <= y1)
    aL, bL, sL = _robust_line(rows[onL & inside], xL[onL & inside])
    aR, bR, sR = _robust_line(rows[onR & inside], xR[onR & inside])
    return Silhouette(Line(aL, bL), Line(aR, bR), (int(y0), int(y1)), (sL, sR))
