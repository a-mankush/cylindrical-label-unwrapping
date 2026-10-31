"""Solve geometry: everything coupled through the focal length and the tilt correction.

    solve_geometry(located) -> Geometry

Method (ADR 0001, as amended):
  1. align      each view is unrolled about its own axis over +-80 deg (the overlaps reach past the usable
                +-60 deg) and its silhouette band. For every consecutive pair, including 4->1, SIFT +
                2-point RANSAC in unrolled space fits
                    theta_b = theta_a - dtheta,   h_b = s * h_a + dh.
                SIFT runs on CIE lightness L*, so a colour cast or a hue change moves the features least,
                and dtheta is the inliers' interquartile mean: the theta residual is a smooth warp of 1-2 px,
                not noise, and a median picks one inlier's share of it, which moves with the inlier set.
                Fewer than 15 inliers on 1->2, 2->3 or 3->4 is an error.
  2. direction  A2: the views are in order but the turning direction is not assumed. All dtheta > 0 is
                "forward" (content moves left from view to view); all dtheta < 0 is "reversed": the steps are
                kept signed and the loop closes at -360 deg. Mixed signs are an error.
  3. joint solve of (f, delta), delta being one tilt correction shared by all views (a rotation of every
                pose's axis about its e; the distance is then re-read from the silhouette width at the band's
                middle row, camera.pose_from_silhouette). The inlier matches are kept as raw pixels and
                re-mapped analytically for any (f, delta):
                    drift_k(f, delta) = slope over theta_a of the residual of the fit h_b = s*h_a + dh
                    delta*(f)         = argmin sum_k drift_k^2               (zero height drift, golden section)
                    loop(f)           = sigma * sum_k dtheta_k(f, delta*(f)) - 360 deg = 0   (loop closure)
                loop(f) is scanned over f in [0.5, 3] * max(W, H), each sign change refined by bisection, and the
                root with the least drift kept. No root: warn and fall back to f = 1.2 * max(W, H) with no tilt
                correction. Steps 1-3 run twice (the second time on the solved geometry, which matches
                over a wider band), then the pairs are aligned once more for the report.
  4. checks     s within 0.95-1.05, |sum dh| <= 2% of the unrolled height, |delta| <= 5 deg, and the print's
                horizontal lines straight in every view (the per-view tilt error that the overlaps, which only
                see the sum of two views' errors, cannot). Each failure is a warning.
  5. place      least squares over all 4 pairs with Theta_1 + sigma*360 deg = Theta_4 + dtheta_41, so the
                loop residual (angle, height drift, scale product) is spread evenly over the 4 seams; global
                height h_G = alpha_k * h + beta_k; the label is a closed loop cut at view 1's centre.
"""
from dataclasses import dataclass, field
import math

import cv2
import numpy as np

from . import config as C
from .camera import CylinderPose, pixel_to_cylinder, pose_from_silhouette, project
from .colour import srgb8_to_lab
from .errors import PipelineError, Warning
from .locate import Located
from .solvers import bisect_root, minimise_bounded
from .unroll import unroll

STAGE = "solve_geometry"
CLOSED_LOOP, OPEN_STRIP = "closed loop", "open strip"
FORWARD, REVERSED = "forward", "reversed"
OVERLAP_AGREEMENT, SILHOUETTE_BAND = "overlap agreement", "silhouette band"


@dataclass(frozen=True)
class PairAlignment:
    """View b relative to view a: theta_b = theta_a - dtheta, h_b = s * h_a + dh (radians, radii)."""

    a: int                  # 0-based view indices
    b: int
    dtheta: float
    dh: float
    s: float
    inliers: int
    matches: int
    residual_theta_px: float
    residual_h_px: float
    # the inliers, in the aligned unrolled views' pixels (for the debug figure)
    points_a: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)), repr=False, compare=False)
    points_b: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)), repr=False, compare=False)


@dataclass
class Geometry:
    f: float
    tilt_correction: float                 # radians, shared by all views
    poses: list[CylinderPose]
    pairs: list[PairAlignment]
    placements: list[float]                # Theta_k: view k's centre in label angle (radians)
    height_maps: list[tuple[float, float]]  # (alpha_k, beta_k): label h = alpha_k * h_view + beta_k
    h_range: tuple[float, float]           # label rows, in label h (radii)
    px_per_radian: float                   # output sampling: px per radian in theta and per radius in h
    direction: str = FORWARD
    line_bow_px: list[float] = field(default_factory=list)   # per view: sagitta of the print's lines over +-45 deg
    topology: str = CLOSED_LOOP
    phi_start: float = 0.0                 # label angle of the first column: view 1's centre, or the open strip's crop
    h_range_source: str = OVERLAP_AGREEMENT
    warnings: list[Warning] = field(default_factory=list)
    aligned_views: list[np.ndarray] = field(default_factory=list, repr=False)   # the unrolls the pairs were fitted on

    def label_grid(self) -> tuple[np.ndarray, np.ndarray]:
        """Label angle (columns, 360 deg from phi_start) and label height (rows)."""
        return _label_grid(self.phi_start, self.h_range, self.px_per_radian)

    def view_coords(self, k: int) -> tuple[np.ndarray, np.ndarray]:
        """View k's own (theta, h) at every label sample. On a closed loop theta is wrapped to [-pi, pi);
        on an open strip it is not, so view 4 never reaches round to view 1's side."""
        phi, h = self.label_grid()
        theta = _view_theta(phi, self.placements[k], self.topology)
        alpha, beta = self.height_maps[k]
        return np.broadcast_to(theta, (len(h), len(phi))), np.broadcast_to(((h - beta) / alpha)[:, None], (len(h), len(phi)))


def _label_grid(phi_start: float, h_range: tuple[float, float], px_per_radian: float):
    step = 1.0 / px_per_radian
    return phi_start + np.arange(0, 2 * np.pi, step), np.arange(h_range[0], h_range[1], step)


def _view_theta(phi: np.ndarray, placement: float, topology: str) -> np.ndarray:
    theta = phi[None, :] - placement
    return (theta + np.pi) % (2 * np.pi) - np.pi if topology == CLOSED_LOOP else theta


@dataclass
class _Aligned:
    pairs: list[PairAlignment]
    raw: list[tuple[np.ndarray, np.ndarray] | None]   # per pair: inlier pixels in views a and b (undistorted)
    views: list[np.ndarray]
    bands: list[tuple[float, float]]


def solve_geometry(located: Located) -> Geometry:
    views, sils = located.views, located.silhouettes
    height, width = views[0].shape[:2]
    px_per_radian = C.UNROLL_OVERSAMPLE * float(np.median([s.half_width for s in sils]))
    fallback_f = C.FALLBACK_F_FRAC * max(width, height)

    f, delta, solved = fallback_f, 0.0, False
    for _ in range(C.SOLVE_ROUNDS):
        aligned = _align_all(views, sils, f, delta, px_per_radian)
        sigma = _direction(aligned.pairs)
        joint = _solve_f_tilt(sils, aligned, sigma, width, height)
        if joint is None:
            f, delta, solved = fallback_f, 0.0, False
            break
        (f, delta), solved = joint, True
    aligned = _align_all(views, sils, f, delta, px_per_radian)
    sigma = _direction(aligned.pairs)
    poses = _poses(sils, f, delta, width, height)
    pairs = aligned.pairs

    warnings = []
    if not solved:
        warnings.append(Warning(STAGE, "no focal length in [0.5, 3] * max(W, H) closes the loop; using the fallback "
                                       "1.2 * max(W, H) px, no tilt correction", f))
    if abs(delta) > C.MAX_TILT_CORRECTION:
        warnings.append(Warning(STAGE, "tilt correction is implausibly large (deg)", math.degrees(delta)))

    wrap_failure = _wrap_pair_failure(pairs[3], sigma)
    topology = CLOSED_LOOP if wrap_failure is None else OPEN_STRIP
    placements, height_maps = _place(pairs if topology == CLOSED_LOOP else pairs[:3], sigma)
    phi_start = 0.0
    if topology == OPEN_STRIP:
        # the strip runs from view 1's usable edge to view 4's (about 385 deg on the sample); crop the middle 360
        phi_start = (placements[0] + placements[3]) / 2 - np.pi
        warnings.append(Warning(STAGE, f"the last-to-first pair fails the geometry checks ({wrap_failure[0]}); "
                                       f"the label is an open strip cropped to 360 deg", wrap_failure[1]))

    h_range, h_source, rows_warnings = _label_rows(views, sils, poses, placements, height_maps, aligned.bands,
                                                   topology, phi_start, px_per_radian)
    warnings += rows_warnings

    warnings += _pair_checks(pairs, h_range)
    line_bow = [_print_line_bow(v, px_per_radian) for v in aligned.views]
    for i, bow in enumerate(line_bow):
        if abs(bow) > C.MAX_PRINT_LINE_BOW_RADII * px_per_radian:
            warnings.append(Warning(STAGE, f"the print's horizontal lines bend in unrolled view {i + 1}, so that "
                                           f"view's tilt is off (sagitta, fraction of the radius)", bow / px_per_radian))
    return Geometry(f=f, tilt_correction=delta, poses=poses, pairs=pairs, placements=placements,
                    height_maps=height_maps, h_range=h_range, px_per_radian=px_per_radian,
                    direction=FORWARD if sigma > 0 else REVERSED, line_bow_px=line_bow,
                    topology=topology, phi_start=phi_start, h_range_source=h_source, warnings=warnings,
                    aligned_views=aligned.views)


# ---------------------------------------------------------------- 1. pairwise alignment in unrolled space
def _poses(sils, f: float, delta: float, width: int, height: int) -> list[CylinderPose]:
    """Every view's pose at (f, delta). With delta != 0 the distance is re-read from the silhouette width
    at the band's middle row (camera.pose_from_silhouette): on the synthetic tapered body, keeping the tangent
    planes' distance instead left d 0.7% short and the loop sum 4 deg short at the true f."""
    return [pose_from_silhouette(s.left, s.right, s.mid_row, f, width, height, tilt_correction=delta) for s in sils]


def _align_all(views, sils, f: float, delta: float, px_per_radian: float) -> _Aligned:
    """Unroll every view at (f, delta), align each consecutive pair, keep the inliers as raw pixels."""
    height, width = views[0].shape[:2]
    poses = _poses(sils, f, delta, width, height)
    step = 1.0 / px_per_radian
    bands = [_band_heights(p, s) for p, s in zip(poses, sils)]
    unrolled = []
    for view, pose, (h0, h1) in zip(views, poses, bands):
        reach = min(C.ALIGN_THETA, pose.visible_half_angle - C.ALIGN_SILHOUETTE_MARGIN)
        theta = np.arange(-reach, reach, step)
        h = np.arange(h0, h1, step)
        unrolled.append((unroll(view, pose, theta[None, :], h[:, None]), theta[0], h[0]))

    pairs, raw = [], []
    for k in range(4):
        a, b = k, (k + 1) % 4
        pair = _align_pair(unrolled, a, b, px_per_radian)
        if pair.inliers < C.MIN_INLIERS and k < 3:
            raise PipelineError(STAGE, k + 1, pair.inliers,
                                f"fewer than {C.MIN_INLIERS} RANSAC inliers between views {k + 1} and {k + 2}")
        pairs.append(pair)
        if pair.inliers < C.MIN_INLIERS:
            raw.append(None)
            continue
        (_, theta0_a, h0_a), (_, theta0_b, h0_b) = unrolled[a], unrolled[b]
        ua = project(poses[a], theta0_a + pair.points_a[:, 0] * step, h0_a + pair.points_a[:, 1] * step)
        ub = project(poses[b], theta0_b + pair.points_b[:, 0] * step, h0_b + pair.points_b[:, 1] * step)
        raw.append((np.stack(ua, 1), np.stack(ub, 1)))
    return _Aligned(pairs=pairs, raw=raw, views=[u[0] for u in unrolled], bands=bands)


def _band_heights(pose: CylinderPose, sil) -> tuple[float, float]:
    """h of the silhouette band's first and last rows, read on the bottle's image axis."""
    rows = np.array(sil.band, float)
    xs = (sil.left.x(rows) + sil.right.x(rows)) / 2
    _, h = pixel_to_cylinder(pose, xs, rows)
    return float(h[0]), float(h[1])


def _align_pair(unrolled, a: int, b: int, px_per_radian: float) -> PairAlignment:
    """SIFT matches between two unrolled views, then 2-point RANSAC on (dtheta, s, dh)."""
    (img_a, theta0_a, h0_a), (img_b, theta0_b, h0_b) = unrolled[a], unrolled[b]
    sift = cv2.SIFT_create()
    kp_a, des_a = sift.detectAndCompute(_lightness(img_a), None)
    kp_b, des_b = sift.detectAndCompute(_lightness(img_b), None)
    if des_a is None or des_b is None or len(kp_a) < 2 or len(kp_b) < 2:
        return PairAlignment(a, b, math.nan, math.nan, math.nan, 0, 0, math.nan, math.nan)
    knn = cv2.BFMatcher().knnMatch(des_a, des_b, k=2)
    good = [m[0] for m in knn if len(m) == 2 and m[0].distance < C.RATIO_TEST * m[1].distance]
    pa = np.float64([kp_a[m.queryIdx].pt for m in good]).reshape(-1, 2)
    pb = np.float64([kp_b[m.trainIdx].pt for m in good]).reshape(-1, 2)
    if len(pa) < 2:
        return PairAlignment(a, b, math.nan, math.nan, math.nan, len(pa), len(pa), math.nan, math.nan)

    tol = C.RANSAC_TOL_RADII * px_per_radian
    min_dh = C.RANSAC_MIN_DH_RADII * px_per_radian
    rng = np.random.default_rng(C.RANSAC_SEED)
    best = np.zeros(len(pa), bool)
    for _ in range(C.RANSAC_ITERATIONS):
        i, j = rng.choice(len(pa), 2, replace=False)
        if abs(pa[i, 1] - pa[j, 1]) < min_dh:
            continue
        s = (pb[i, 1] - pb[j, 1]) / (pa[i, 1] - pa[j, 1])
        t = pb[i, 1] - s * pa[i, 1]
        shift = (pb[i, 0] - pa[i, 0] + pb[j, 0] - pa[j, 0]) / 2
        inliers = np.hypot(pb[:, 0] - pa[:, 0] - shift, pb[:, 1] - (s * pa[:, 1] + t)) < tol
        if inliers.sum() > best.sum():
            best = inliers
    n = int(best.sum())
    if n < 2:
        return PairAlignment(a, b, math.nan, math.nan, math.nan, n, len(pa), math.nan, math.nan)

    # refit on the inliers, in (theta, h)
    ta = theta0_a + pa[best, 0] / px_per_radian
    tb = theta0_b + pb[best, 0] / px_per_radian
    ha = h0_a + pa[best, 1] / px_per_radian
    hb = h0_b + pb[best, 1] / px_per_radian
    dtheta = _midmean(ta - tb)
    s, dh = np.polyfit(ha, hb, 1)
    res_theta = ((ta - tb) - dtheta).std() * px_per_radian
    res_h = (hb - (s * ha + dh)).std() * px_per_radian
    return PairAlignment(a, b, dtheta, float(dh), float(s), n, len(pa), float(res_theta), float(res_h),
                         points_a=pa[best], points_b=pb[best])


# ---------------------------------------------------------------- 2. direction (A2)
def _direction(pairs: list[PairAlignment]) -> int:
    """+1 when every dtheta is positive, -1 when every one is negative; mixed signs are an error."""
    signs = [(p, np.sign(p.dtheta)) for p in pairs if p.inliers >= C.MIN_INLIERS and math.isfinite(p.dtheta)]
    first = signs[0][1]
    for pair, sign in signs:
        if sign != first:
            raise PipelineError(STAGE, pair.a + 1, [round(math.degrees(p.dtheta), 2) for p in pairs],
                                f"the angle steps change sign between pairs (views turn both ways), first at "
                                f"{pair.a + 1}->{pair.b + 1}; the views are not in order around the bottle (A2)")
    return int(first)


# ---------------------------------------------------------------- 3. joint (f, tilt correction) solve
def _remapped(sils, raw, f: float, delta: float, width: int, height: int):
    """Per usable pair: (dtheta, height drift) with the raw inlier pixels re-mapped at (f, delta)."""
    poses = _poses(sils, f, delta, width, height)
    out = []
    for k, match in enumerate(raw):
        if match is None:
            out.append(None)
            continue
        ta, ha = pixel_to_cylinder(poses[k], match[0][:, 0], match[0][:, 1])
        tb, hb = pixel_to_cylinder(poses[(k + 1) % 4], match[1][:, 0], match[1][:, 1])
        s, dh = np.polyfit(ha, hb, 1)
        drift = np.polyfit(ta, hb - (s * ha + dh), 1)[0]      # radii of height per radian of theta
        out.append((_midmean(ta - tb), float(drift)))
    return out


def _lightness(bgr8: np.ndarray) -> np.ndarray:
    """CIE L* as 8 bits: what SIFT matches on (independent of hue; a cast changes it less than luma)."""
    return np.clip(srgb8_to_lab(bgr8)[..., 0] * 2.55 + 0.5, 0, 255).astype(np.uint8)


def _midmean(x: np.ndarray) -> float:
    """The interquartile mean: robust like the median, but an average over the middle half of the inliers."""
    lo, hi = np.percentile(x, [25, 75])
    return float(x[(x >= lo) & (x <= hi)].mean())


def _solve_f_tilt(sils, aligned: _Aligned, sigma: int, width: int,
                  height: int) -> tuple[float, float] | None:
    """(f, delta) with zero height drift and loop closure, or None when no f in the sane bound closes the loop."""
    if aligned.raw[3] is None:
        return None                       # without 4->1 there is no loop to close

    def drift_cost(f: float, delta: float) -> float:
        return sum(r[1] ** 2 for r in _remapped(sils, aligned.raw, f, delta, width, height) if r is not None)

    def best_delta(f: float) -> float:
        return minimise_bounded(lambda d: drift_cost(f, d), -C.TILT_SEARCH, C.TILT_SEARCH, C.TILT_XTOL)

    def loop_error(f: float) -> float:
        steps = _remapped(sils, aligned.raw, f, best_delta(f), width, height)
        return sigma * sum(r[0] for r in steps) - 2 * math.pi

    # loop(f) need not be monotonic once delta follows f (a long f wants a large tilt), so scan for every
    # sign change, refine each by bisection, and keep the root whose height drift is smallest
    scan = np.geomspace(*(frac * max(width, height) for frac in C.F_BOUND_FRAC), C.F_SCAN_POINTS)
    errors = [loop_error(f) for f in scan]
    roots = [bisect_root(loop_error, lo, hi, C.F_XTOL_FRAC * max(width, height))
             for lo, hi, e_lo, e_hi in zip(scan, scan[1:], errors, errors[1:]) if e_lo * e_hi <= 0]
    solutions = [(f, best_delta(f)) for f in roots if f is not None]
    if not solutions:
        return None
    return min(solutions, key=lambda s: drift_cost(*s))


# ---------------------------------------------------------------- 5. placement
def _place(pairs: list[PairAlignment], sigma: int) -> tuple[list[float], list[tuple[float, float]]]:
    """Per view, its centre's label angle Theta_k and height map h_G = alpha_k * h + beta_k; view 1 fixed (0, 1, 0).

    A label point is at theta_k = phi - Theta_k in view k, so each pair a -> b measures Theta_b - Theta_a = dtheta.
    The 4->1 pair closes the loop one turn on: Theta_1 + sigma*360 deg - Theta_4 = dtheta_41. With 4->1 there
    are 4 equations for Theta_2..4, solved by least squares, which spreads the loop residual evenly over all
    four seams. Heights the same way: h_b = s*h_a + dh at one label point gives
        ln alpha_b - ln alpha_a = -ln s,   beta_b - beta_a = -alpha_a * dh / s,
    the scale product and height drift spread over all four seams too. Given only 1->2, 2->3 and 3->4 (an open
    strip) the 3 equations are exact: the views are chained 1 -> 2 -> 3 -> 4.
    """
    use = pairs
    rows = []
    for p in use:
        r = np.zeros(3)                       # unknowns: views 2, 3, 4
        if p.b > 0:
            r[p.b - 1] += 1
        if p.a > 0:
            r[p.a - 1] -= 1
        rows.append(r)
    M = np.array(rows)

    def solve(y) -> np.ndarray:
        return np.r_[0.0, np.linalg.lstsq(M, np.array(y, float), rcond=None)[0]]

    theta = solve([p.dtheta - (sigma * 2 * np.pi if p.b == 0 else 0.0) for p in use])
    alpha = np.exp(solve([-math.log(p.s) for p in use]))
    beta = solve([-alpha[p.a] * p.dh / p.s for p in use])
    return [float(t) for t in theta], [(float(a), float(b)) for a, b in zip(alpha, beta)]


# ---------------------------------------------------------------- 6. label rows
def _label_rows(views, sils, poses, placements, height_maps, bands, topology: str, phi_start: float,
                px_per_radian: float) -> tuple[tuple[float, float], str, list[Warning]]:
    """The label's h range: the body, from the step to the lid down to the start of the base rounding.

    The silhouette band (both edges straight, trimmed) is safely inside the body but stops short where the
    edges fade, typically against the table. So every view is unrolled over the band +- 25%, on the placed
    label grid, and each row is kept while consecutive views agree in their overlaps: the body's surface
    matches across views, the base rounding, the table and the background behind the lid don't. Per row
    and pair, the disagreement is mean|A - B| / mean((A + B)/2) over the overlap's columns (grey, the pair's
    brightness matched over the band), averaged over 0.02 radii of rows; the median over the pairs must stay
    under 15%. The kept rows are the agreeing run around the band's middle.

    A plain lid agrees with itself across views like the body does, so the top is also held below the step
    to the lid: the row where the silhouettes stop being straight lines (the band before its trim), read on
    the silhouettes themselves, in every view. Likewise a plain floor right under the body agrees across
    views, so the bottom is held above the row where both silhouettes are gone in any view.

    No agreeing run at least half the band tall is no common h range: warn and use the silhouette
    band, extended down to where both silhouettes turn inward at the base.
    """
    def to_label(k: int, rows) -> np.ndarray:
        """Label h of image rows read on view k's two silhouettes (the step and the base are seen side-on there)."""
        sil, (alpha, beta) = sils[k], height_maps[k]
        rows = np.asarray(rows, float)
        h = np.mean([pixel_to_cylinder(poses[k], line.x(rows), rows)[1] for line in (sil.left, sil.right)], axis=0)
        return alpha * h + beta

    band = (max(a * h0 + b for (a, b), (h0, _) in zip(height_maps, bands)),
            min(a * h1 + b for (a, b), (_, h1) in zip(height_maps, bands)))
    if band[1] <= band[0]:
        return bands[0], SILHOUETTE_BAND, [Warning(STAGE, "silhouette bands share no rows; using view 1's band",
                                                   band[1] - band[0])]
    fallback = (band[0], max(band[1], min(float(to_label(k, s.base_row)) for k, s in enumerate(sils))))

    margin = C.LABEL_ROWS_MARGIN * (band[1] - band[0])
    phi, h = _label_grid(phi_start, (band[0] - margin, band[1] + margin), px_per_radian)
    thetas = [_view_theta(phi, placements[k], topology)[0] for k in range(4)]
    grey = []
    for k in range(4):
        alpha, beta = height_maps[k]
        theta, hv = np.broadcast_arrays(thetas[k][None, :], ((h - beta) / alpha)[:, None])
        g = cv2.cvtColor(unroll(views[k], poses[k], theta, hv), cv2.COLOR_BGR2GRAY).astype(np.float32)
        grey.append(cv2.GaussianBlur(g, (0, 0), C.ROW_BLUR_RADII * px_per_radian))
    in_band = (h >= band[0]) & (h <= band[1])
    window = max(int(round(C.ROW_SMOOTH_RADII * px_per_radian)), 1)
    profiles = []
    for a in range(4 if topology == CLOSED_LOOP else 3):
        b = (a + 1) % 4
        cols = (np.abs(thetas[a]) < C.USABLE_THETA) & (np.abs(thetas[b]) < C.USABLE_THETA)
        if not cols.any():
            continue
        A, B = grey[a][:, cols], grey[b][:, cols]
        A = A * (B[in_band].mean() / max(A[in_band].mean(), 1e-6))
        level = np.maximum((A + B).mean(axis=1) / 2, 1.0)        # rows off the image (black) never agree
        diff = np.abs(A - B).mean(axis=1) / level
        diff[level <= 1.0] = np.inf
        profiles.append(np.convolve(diff, np.ones(window) / window, "same"))
    agree = np.median(profiles, axis=0) < C.ROW_DISAGREEMENT
    middle = int(np.argmin(np.abs(h - (band[0] + band[1]) / 2)))
    run = _run_around(agree, middle)

    step = max(float(to_label(k, s.straight[0])) for k, s in enumerate(sils))   # the step to the lid
    ends = [float(to_label(k, s.end_row)) for k, s in enumerate(sils) if s.end_row is not None]
    if run is not None:
        top, bottom = max(h[run[0]], step), min([h[run[1]]] + ends)
        if bottom - top >= C.MIN_AGREEING_FRAC * (band[1] - band[0]):
            return (float(top), float(bottom)), OVERLAP_AGREEMENT, []
    return fallback, SILHOUETTE_BAND, [Warning(
        STAGE, "consecutive views agree on no common h range; using the silhouette band, extended down to "
               "where the silhouettes turn inward at the base (radii)", fallback[1] - fallback[0])]


def _run_around(mask: np.ndarray, i: int) -> tuple[int, int] | None:
    """First and last index of the run of True in mask that contains i, or None when mask[i] is False."""
    if not mask[i]:
        return None
    off = np.flatnonzero(~mask)
    before, after = off[off < i], off[off > i]
    return (int(before[-1]) + 1 if len(before) else 0), (int(after[0]) - 1 if len(after) else len(mask) - 1)


def _wrap_pair_failure(pair: PairAlignment, sigma: int) -> tuple[str, float] | None:
    """Why the 4->1 pair can't close the loop (reason, measured value), or None when it can."""
    if pair.inliers < C.MIN_INLIERS or not math.isfinite(pair.dtheta):
        return f"fewer than {C.MIN_INLIERS} RANSAC inliers", pair.inliers
    if np.sign(pair.dtheta) != sigma:
        return "its angle step turns the other way (deg)", math.degrees(pair.dtheta)
    if abs(pair.s - 1) > C.MAX_SCALE_ERROR:
        return f"vertical scale s outside {1 - C.MAX_SCALE_ERROR:.2f}-{1 + C.MAX_SCALE_ERROR:.2f}", pair.s
    return None


# ---------------------------------------------------------------- 4. geometry checks
def _pair_checks(pairs: list[PairAlignment], h_range: tuple[float, float]) -> list[Warning]:
    warnings = []
    for p in pairs:
        if math.isfinite(p.s) and abs(p.s - 1) > C.MAX_SCALE_ERROR:
            warnings.append(Warning(STAGE, f"vertical scale s of pair {p.a + 1}->{p.b + 1} is outside "
                                           f"{1 - C.MAX_SCALE_ERROR:.2f}-{1 + C.MAX_SCALE_ERROR:.2f}", p.s))
    loop_dh = sum(p.dh for p in pairs)
    if math.isfinite(loop_dh) and abs(loop_dh) > C.MAX_LOOP_DH_FRAC * (h_range[1] - h_range[0]):
        warnings.append(Warning(STAGE, "height shifts do not sum to about 0 around the loop (fraction of the "
                                       "unrolled height)", loop_dh / (h_range[1] - h_range[0])))
    return warnings


def _print_line_bow(unrolled: np.ndarray, px_per_radian: float) -> float:
    """Sagitta (px) of the print's horizontal lines in one unrolled view, over +-45 deg of theta.

    A wrong tilt for this view shifts its rows by delta*cos(theta): straight lines bow. The overlaps can't
    see it (they see the sum of two views' errors), so it is measured inside the view. The unroll is cut
    into narrow column strips; each strip's vertical |gy| profile (the label's edges, rules and text lines)
    is cross-correlated with its neighbour's to give the height step between them. Those steps are the
    derivative of the lines' path h(theta) = q2*theta^2 + q1*theta + q0, so a robust line through
    step/dtheta against theta has slope 2*q2, and the sagitta is q2*theta_max^2. Fitting steps rather
    than the summed path keeps a gap in the print (one wrong step) from moving the whole path.
    """
    gray = cv2.cvtColor(unrolled, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gy = np.abs(cv2.Sobel(cv2.GaussianBlur(gray, (0, 0), 1.0), cv2.CV_32F, 0, 1, ksize=3))
    rows, cols = gy.shape
    width = max(int(C.BOW_STRIP_RADII * px_per_radian), 4)
    step = width / 2
    reach = max(int(C.BOW_MAX_STEP_RADII * px_per_radian), 2)
    if rows <= 4 * reach:
        return math.nan
    half = C.BOW_HALF_THETA * px_per_radian
    starts = np.arange(cols / 2 - half, cols / 2 + half - width + 1, step).astype(int)
    profiles = [gy[:, x:x + width].mean(axis=1) for x in starts]
    mids, slopes = [], []
    for x, p, q in zip(starts, profiles, profiles[1:]):
        shift = _profile_shift(p, q, reach)
        if shift is not None:
            mids.append((x + step + width / 2 - cols / 2) / px_per_radian)
            slopes.append(shift / (step / px_per_radian))
    if len(mids) < 5:
        return math.nan
    mids, slopes = np.array(mids), np.array(slopes)
    keep = np.ones(len(mids), bool)
    for _ in range(3):                                    # drop steps across gaps in the print
        line = np.polyfit(mids[keep], slopes[keep], 1)
        r = slopes - np.polyval(line, mids)
        mad = np.median(np.abs(r[keep])) + 1e-9
        keep = np.abs(r) < 3 * 1.4826 * mad
        if keep.sum() < 5:
            return math.nan
    q2 = np.polyfit(mids[keep], slopes[keep], 1)[0] / 2
    return float(q2 * C.BOW_HALF_THETA ** 2)


def _profile_shift(p: np.ndarray, q: np.ndarray, reach: int) -> float | None:
    """Sub-pixel shift s maximising the normalised correlation of p(y) with q(y + s), |s| <= reach."""
    a = p[reach:-reach] - p[reach:-reach].mean()
    n = len(a)
    scores = []
    for s in range(-reach, reach + 1):
        b = q[reach + s:reach + s + n]
        b = b - b.mean()
        scores.append(float(a @ b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
    scores = np.array(scores)
    j = int(np.argmax(scores))
    if scores[j] < C.BOW_MIN_CORRELATION or not 0 < j < len(scores) - 1:
        return None
    den = scores[j - 1] - 2 * scores[j] + scores[j + 1]
    return j - reach + (0.5 * (scores[j - 1] - scores[j + 1]) / den if den else 0.0)


