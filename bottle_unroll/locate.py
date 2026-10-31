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
                 silhouette stays on its line (the lid step and the base rounding bend both at once).

  5. undistort   plumb-line: a straight cylinder's silhouettes are straight lines in an
                 undistorted image, so the division-model k (camera model) that makes the 8 silhouettes
                 straightest is the lens's radial distortion. k minimises the mean squared line residual of the
                 8 silhouettes' points, by 1-D bounded minimisation. Within 0.01 of the bound, or with no drop
                 in residual, the estimate is unreliable: warn and use k = 0. The one exception is an
                 estimate under 0.01 in magnitude: a straight lens leaves the residual flat around 0, so no drop
                 is expected there, and that k is kept as measured, with no warning.
  6. re-find     steps 1-4 again on the undistorted views, so the lines, the silhouette band
                 and everything downstream live in undistorted pixels.

Callers never see that ordering: they get the undistorted views, k and the undistorted silhouettes.
"""
from dataclasses import dataclass, field
import itertools
import math

import cv2
import numpy as np

from . import config
from .camera import distort_points, undistort_points
from .errors import PipelineError, Warning
from .solvers import minimise_bounded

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
    residual_px: tuple[float, float]  # RMS of each silhouette's points about its line
    bow_px: tuple[float, float] = (math.nan, math.nan)  # quadratic bend of each silhouette over the band (sagitta)
    straight: tuple[int, int] = (0, 0)  # the band before its 3% trim: where the silhouettes leave their lines
    base_row: int = 0                # below the band, the first row where both silhouettes turn inward (else straight[1])
    end_row: int | None = None       # straight[1] when the body ends outright there (both silhouettes vanish), else None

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


@dataclass(frozen=True)
class PlumbLine:
    """How straight the 8 silhouettes (view 1 L, view 1 R, ..., view 4 R) were before and after undistortion."""

    rms_px: tuple[float, float]                # RMS line residual over all 8 silhouettes: before, after
    bow_px: tuple[list[float], list[float]]    # each silhouette's bow: before, after


@dataclass
class Located:
    views: list[np.ndarray]          # undistorted views
    k: float                         # division-model distortion coefficient (camera model)
    silhouettes: list[Silhouette]    # in undistorted pixels
    plumb_line: PlumbLine
    warnings: list[Warning] = field(default_factory=list)


def locate(views: list[np.ndarray]) -> Located:
    height, width = views[0].shape[:2]
    _, points = _find(views)
    k, plumb_line, warnings = _plumb_line(points, width, height)
    undistorted = [_undistort(v, k) for v in views] if k else list(views)
    try:
        silhouettes, _ = _find(undistorted)
    except PipelineError as err:
        raise err.after(warnings) from None
    return Located(views=undistorted, k=k, silhouettes=silhouettes, plumb_line=plumb_line, warnings=warnings)


def _find(views: list[np.ndarray]) -> tuple[list[Silhouette], list[np.ndarray]]:
    """Steps 1-4: each view's silhouette, and the 8 silhouettes' points (x, y) over the band."""
    grays = [cv2.cvtColor(v, cv2.COLOR_BGR2GRAY) for v in views]
    blurred = [cv2.GaussianBlur(g, (0, 0), config.EDGE_BLUR_SIGMA_FRAC_W * g.shape[1]).astype(np.float32) for g in grays]
    candidates = [_candidate_runs(b) for b in blurred]
    per_view = []
    for i, (runs, g) in enumerate(zip(candidates, grays)):
        pairs = _view_pairs(runs, g.shape[1])
        if not pairs:
            raise PipelineError(STAGE, i + 1, len(runs), "no silhouette pair found (number of vertical edge runs)")
        per_view.append(pairs)
    chosen = _choose_across_views(per_view)
    silhouettes, all_points = [], []
    for i, (b, pair) in enumerate(zip(blurred, chosen)):
        sil, points = _refine(b, pair)
        height = b.shape[0]
        if sil.band[1] - sil.band[0] < config.MIN_BAND_FRAC_H * height:
            raise PipelineError(STAGE, i + 1, (sil.band[1] - sil.band[0]) / height,
                                f"silhouette band shorter than {config.MIN_BAND_FRAC_H:.0%} of the image height "
                                "(fraction of H)")
        silhouettes.append(sil)
        all_points += points
    return silhouettes, all_points


# ---------------------------------------------------------------- 1. candidate runs
def _candidate_runs(blurred: np.ndarray) -> list[dict]:
    """Long near-vertical edge runs, in full-resolution coordinates."""
    s = config.EDGE_SCAN_SCALE
    small = cv2.resize(blurred, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    gx = cv2.Sobel(small, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(small, cv2.CV_32F, 0, 1, ksize=3)
    edges = ((np.abs(gx) > np.percentile(np.abs(gx), config.EDGE_PERCENTILE))
             & (np.abs(gx) > config.EDGE_GX_OVER_GY * np.abs(gy))).astype(np.uint8)
    h, w = edges.shape
    slopes = np.tan(np.radians(np.arange(-config.SLOPE_MAX_DEG, config.SLOPE_MAX_DEG + 1e-9, config.SLOPE_STEP_DEG)))
    close = np.ones((max(int(round(config.RUN_CLOSE_FRAC_H * h)) | 1, 1), 1), np.uint8)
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
    nms = max(int(round(config.NMS_HALF_WIDTH_FRAC_W * w)), 1)
    min_run = config.MIN_RUN_FRAC_H * h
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
        if w < config.MIN_WIDTH_FRAC_W * width:
            continue
        if (R["a"] - L["a"]) * (y1 - y0) < -config.MAX_NARROWING * w:
            continue
        shared = y1 - y0
        union = max(L["y1"], R["y1"]) - min(L["y0"], R["y0"])
        support = min(L["support"], R["support"]) / max(L["y1"] - L["y0"], R["y1"] - R["y0"], 1)
        pairs.append(dict(L=L, R=R, w=w, x=(x_left + x_right) / 2, y0=y0, y1=y1,
                          score=shared * (shared / union) * min(support, 1.0)))
    pairs.sort(key=lambda p: -p["score"])
    distinct = []
    for p in pairs:
        if all(abs(p["x"] - q["x"]) > config.DUPLICATE_FRAC * q["w"] or abs(p["w"] - q["w"]) > config.DUPLICATE_FRAC * q["w"]
               for q in distinct):
            distinct.append(p)
        if len(distinct) == config.TOP_PAIRS_PER_VIEW:
            break
    return distinct


# ---------------------------------------------------------------- 3. one pair per view
def _choose_across_views(per_view: list[list[dict]]) -> list[dict]:
    best, best_combo, best_spread = -np.inf, None, None
    for combo in itertools.product(*per_view):
        log_w = np.log([p["w"] for p in combo])
        spread = log_w.std()
        excess = max(0.0, spread - config.WIDTH_SPREAD_FREE) / config.WIDTH_SPREAD_STEP
        score = np.log([p["score"] for p in combo]).sum() - config.WIDTH_SPREAD_PENALTY * len(combo) * excess
        if score > best:
            best, best_combo, best_spread = score, combo, spread
    if best_spread > config.WIDTH_SPREAD_FREE:
        raise PipelineError(STAGE, None, float(best_spread),
                            f"no combination of silhouette pairs passes the {config.WIDTH_SPREAD_FREE:.0%} cross-view "
                            "width gate (log-width spread)")
    return list(best_combo)


# ---------------------------------------------------------------- 4. refine
def _robust_line(y: np.ndarray, x: np.ndarray) -> tuple[float, float, float]:
    keep = np.ones(len(y), bool)
    for _ in range(config.ROBUST_FIT_ITERATIONS):
        a, b = np.polyfit(y[keep], x[keep], 1)
        r = x - (a * y + b)
        keep = np.abs(r) < max(config.ROBUST_FIT_SIGMAS * r[keep].std(), config.ROBUST_FIT_MIN_TOL_PX)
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
        strong = np.flatnonzero(p >= config.REFINE_PEAK_FRAC * p.max())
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


def _refine(blurred: np.ndarray, pair: dict) -> tuple[Silhouette, list[np.ndarray]]:
    H, W = blurred.shape
    gx = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3)
    half_window = max(int(config.REFINE_HALF_WINDOW_FRAC_W * W), config.REFINE_MIN_HALF_WINDOW_PX)
    L, R = pair["L"], pair["R"]
    shared0, shared1 = max(L["y0"], R["y0"]), min(L["y1"], R["y1"])
    margin = config.REFINE_ROW_MARGIN_FRAC_H * H
    rows = np.arange(int(shared0 - margin), int(shared1 + margin))
    rows = rows[(rows >= 0) & (rows < H)]
    xL = _edge_points(gx, rows, L, "L", half_window)
    xR = _edge_points(gx, rows, R, "R", half_window)
    core = (rows >= shared0) & (rows <= shared1)
    win_len = int(config.BAND_WINDOW_FRAC_H * H) | 1
    window = np.ones(win_len) / win_len

    def smooth_ok(mask):
        return np.convolve(mask.astype(float), window, "same") >= config.BAND_WINDOW_MIN_INLIERS

    def straight_run(xs):
        """Fit on the coarse rows, then iterate: longest stretch where the silhouette stays on its line."""
        have = ~np.isnan(xs)
        fit = core & have
        for _ in range(config.STRAIGHT_RUN_ITERATIONS):
            if fit.sum() < 2:                             # no straight stretch at all
                return (rows[0], rows[0]), fit
            a, b, _ = _robust_line(rows[fit], xs[fit])
            on = have & (np.abs(xs - (a * rows + b)) < config.ON_LINE_PX)
            run = _longest_true_run(smooth_ok(on))
            fit = run & on
        return rows[run][[0, -1]], fit

    (topL, botL), fitL = straight_run(xL)
    (topR, botR), fitR = straight_run(xR)
    if min(fitL.sum(), fitR.sum()) < 2:
        nan_line = Line(math.nan, math.nan)
        return Silhouette(nan_line, nan_line, (0, 0), (math.nan, math.nan)), []
    # The lid step and the base rounding bend both silhouettes at the same rows; a blemish breaks only one.
    aL, bL, _ = _robust_line(rows[fitL], xL[fitL])
    aR, bR, _ = _robust_line(rows[fitR], xR[fitR])
    onL = ~np.isnan(xL) & (np.abs(xL - (aL * rows + bL)) < config.ON_LINE_PX)
    onR = ~np.isnan(xR) & (np.abs(xR - (aR * rows + bR)) < config.ON_LINE_PX)
    union_margin = config.BAND_UNION_MARGIN_FRAC_H * H
    good = smooth_ok(onL | onR) & (rows >= min(topL, topR) - union_margin) & (rows <= max(botL, botR) + union_margin)
    run = _longest_true_run(good)
    if not run.any():
        return Silhouette(Line(aL, bL), Line(aR, bR), (0, 0), (math.nan, math.nan)), []
    y0, y1 = rows[run][[0, -1]]
    straight = (int(y0), int(y1))
    # The label-rows fallback: below the band, where both silhouettes visibly turn inward at the base
    inward = (xL - (aL * rows + bL) > config.ON_LINE_PX) & (aR * rows + bR - xR > config.ON_LINE_PX)
    turned = np.flatnonzero(smooth_ok(inward) & inward & (rows > y1))
    base_row = int(rows[turned[0]]) if len(turned) else int(y1)
    # Does the body end outright where the straight run ends? Yes when both silhouettes are gone (no gradient left
    # on either line, against their strength in the band) within one band window below it: a body over a plain
    # floor. Edges that only fade, against a table, keep going, so the run's end there is just low contrast.
    strength = [_strength_on_line(gx, rows, a, b) for a, b in ((aL, bL), (aR, bR))]
    in_run = (rows >= y0) & (rows <= y1)
    lost = np.logical_and(*(s < config.EDGE_LOST_FRAC * np.median(s[in_run]) for s in strength))
    gone = np.flatnonzero(smooth_ok(lost) & lost & (rows > y1))
    end_row = int(y1) if len(gone) and rows[gone[0]] - y1 <= win_len else None
    trim = int(config.BAND_TRIM * (y1 - y0))
    y0, y1 = y0 + trim, y1 - trim
    inside = (rows >= y0) & (rows <= y1)
    if min((onL & inside).sum(), (onR & inside).sum()) < 2:     # one silhouette never straight inside the band
        return Silhouette(Line(aL, bL), Line(aR, bR), (0, 0), (math.nan, math.nan)), []
    aL, bL, sL = _robust_line(rows[onL & inside], xL[onL & inside])
    aR, bR, sR = _robust_line(rows[onR & inside], xR[onR & inside])
    points = [np.stack([xs[inside & ~np.isnan(xs)], rows[inside & ~np.isnan(xs)]], 1) for xs in (xL, xR)]
    bows = tuple(_bow(p) for p in points)
    return Silhouette(Line(aL, bL), Line(aR, bR), (int(y0), int(y1)), (sL, sR), bows, straight, base_row,
                      end_row), points


def _strength_on_line(gx: np.ndarray, rows: np.ndarray, a: float, b: float) -> np.ndarray:
    """Per row, the largest |gx| within ON_LINE_PX of the line x = a*y + b (0 off the image)."""
    reach = int(math.ceil(config.ON_LINE_PX))
    out = np.zeros(len(rows))
    for k, y in enumerate(rows):
        x = int(round(a * y + b))
        if reach <= x < gx.shape[1] - reach:
            out[k] = np.abs(gx[y, x - reach:x + reach + 1]).max()
    return out


def _bow(points: np.ndarray) -> float:
    """Sagitta of a silhouette: the quadratic coefficient of x(y) on the line's inliers, times the half-span squared."""
    x, y = points[:, 0], points[:, 1]
    a, b, sd = _robust_line(y, x)
    keep = np.abs(x - (a * y + b)) < max(config.ROBUST_FIT_SIGMAS * sd, config.ROBUST_FIT_MIN_TOL_PX)
    return float(np.polyfit(y[keep], x[keep], 2)[0] * (np.ptp(y[keep]) / 2) ** 2)


# ---------------------------------------------------------------- 5. plumb-line undistortion
def _plumb_line(points: list[np.ndarray], width: int, height: int) -> tuple[float, PlumbLine, list[Warning]]:
    """k minimising the 8 silhouettes' mean squared line residual, with how straight they were before and after."""
    def undistorted(k: float) -> list[np.ndarray]:
        return [np.stack(undistort_points(p[:, 0], p[:, 1], k, width, height), 1) for p in points]

    def cost(k: float) -> float:
        return float(np.mean([_robust_line(p[:, 1], p[:, 0])[2] ** 2 for p in undistorted(k)]))

    bound = config.DISTORTION_K_BOUND
    k = minimise_bounded(cost, -bound, bound, config.DISTORTION_K_XTOL)
    before, after = cost(0.0), cost(k)
    # A straight lens leaves the residual flat around k = 0, so it need not drop there: an estimate under
    # DISTORTION_K_NEGLIGIBLE is that lens's genuine (near-zero) estimate and is kept as measured.
    warnings = []
    if abs(k) > bound - config.DISTORTION_K_BOUND_MARGIN:
        warnings.append(Warning(STAGE, "distortion estimate hit its bound; using k = 0 (no undistortion)", k))
    elif not after < before and abs(k) >= config.DISTORTION_K_NEGLIGIBLE:
        warnings.append(Warning(STAGE, "distortion estimate does not straighten the silhouettes; "
                                       "using k = 0 (no undistortion)", k))
    if warnings:
        k, after = 0.0, before
    bows = ([_bow(p) for p in points], [_bow(p) for p in undistorted(k)])
    return k, PlumbLine((math.sqrt(before), math.sqrt(after)), bows), warnings


def _undistort(view: np.ndarray, k: float) -> np.ndarray:
    """Resample a view into undistorted pixels: each output pixel reads its distorted preimage.

    With k > 0 the frame's border pixels read from outside the view. They replicate the nearest border
    pixel instead of turning black, since a black border would be a perfect straight 'silhouette' pair.
    """
    height, width = view.shape[:2]
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float64)
    mx, my = distort_points(xx, yy, k, width, height)
    mx, my = np.nan_to_num(mx, nan=-1.0), np.nan_to_num(my, nan=-1.0)
    return cv2.remap(view, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_REPLICATE)
