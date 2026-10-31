"""Every threshold and sanity bound in one place.

These are loose constants chosen to catch nonsense, never values fitted to the
sample. Lengths are fractions of the image (W, H) or of the bottle
radius, never pixels, so nothing depends on resolution (A7, A8).
"""
import math

# ---------------------------------------------------------------- Locate: line-pair detector
EDGE_BLUR_SIGMA_FRAC_W = 0.000613       # Gaussian blur before gradients, sigma 0.06% of W: pixel noise only, far
                                        # narrower than the silhouettes' own optical blur
EDGE_SCAN_SCALE = 0.5                   # candidate search runs at half resolution
EDGE_PERCENTILE = 97.0                  # vertical-edge pixel: |gx| above this percentile of |gx| ...
EDGE_GX_OVER_GY = 2.0                   # ... and |gx| > 2|gy| (gradient within ~27 deg of horizontal)
SLOPE_MAX_DEG = 12.0                    # shear scan over +-12 deg from vertical ...
SLOPE_STEP_DEG = 0.5                    # ... in 0.5 deg steps
RUN_CLOSE_FRAC_H = 0.00684              # vertical closing bridges gaps in a run up to 0.7% of the scan's H: a
                                        # speck or a dropped row, an order under the 6% shortest silhouette (A19)
MIN_RUN_FRAC_H = 0.06                   # a silhouette run is at least 6% of H long (A19)
NMS_HALF_WIDTH_FRAC_W = 0.0033          # greedy NMS suppresses +-0.3% of the scan's W around a run: the same line's
                                        # neighbouring slopes, an order under the 5% minimum bottle width (A18)

MIN_WIDTH_FRAC_W = 0.05                 # the bottle is at least 5% of W (A18)
MAX_NARROWING = 0.25                    # a pair never narrows by more than 25% over its shared rows
DUPLICATE_FRAC = 0.20                   # pairs within 20% in centre and width are the same object
TOP_PAIRS_PER_VIEW = 6                  # candidates per view entering the cross-view choice
WIDTH_SPREAD_FREE = 0.10                # log-width spread across views that costs nothing (A18)
WIDTH_SPREAD_STEP = 0.05                # beyond it, every further 5% ...
WIDTH_SPREAD_PENALTY = 3.0              # ... costs this much log-score per view

REFINE_HALF_WINDOW_FRAC_W = 0.00613     # per-row silhouette search +-0.6% of W around the coarse line: a few times
                                        # the half-resolution scan's error, an order under the 5% minimum bottle width
REFINE_MIN_HALF_WINDOW_PX = 4           # ... but never under 4 px: the Sobel kernel plus the parabola's 3 samples
REFINE_PEAK_FRAC = 0.4                  # outermost |gx| at least 40% of the window maximum
REFINE_ROW_MARGIN_FRAC_H = 0.15         # rows searched beyond the coarse pair's shared rows
STRAIGHT_RUN_ITERATIONS = 3             # line fit -> longest on-line stretch -> refit, this many times
ON_LINE_PX = 1.5                        # a silhouette point is on its line within 1.5 px
BAND_WINDOW_FRAC_H = 0.03               # sliding window for the straight-part test
BAND_WINDOW_MIN_INLIERS = 0.5           # >= 50% of the window's rows on the line
BAND_UNION_MARGIN_FRAC_H = 0.05         # the band stays within the silhouettes' straight runs +- this
BAND_TRIM = 0.03                        # band trimmed by 3% at each end
EDGE_LOST_FRAC = 0.1                    # below the band, a silhouette is gone where its |gx| is under 10% of the band's
MIN_BAND_FRAC_H = 0.06                  # silhouette band under 6% of H is an error

ROBUST_FIT_ITERATIONS = 5
ROBUST_FIT_SIGMAS = 2.5
ROBUST_FIT_MIN_TOL_PX = 1.0

# ---------------------------------------------------------------- Locate: plumb-line distortion
DISTORTION_K_BOUND = 0.5                # k searched in [-0.5, 0.5] (r normalised by the half-diagonal) ...
DISTORTION_K_BOUND_MARGIN = 0.01        # ... and an estimate within this of a bound is unreliable: k = 0
DISTORTION_K_XTOL = 1e-4                # minimiser's tolerance on k
DISTORTION_K_NEGLIGIBLE = 0.01          # |k| below this with no residual drop is a straight lens's genuine estimate,
                                        # kept as measured, not a failure: it moves the image corner by 1% of the
                                        # half-diagonal, a silhouette far less

# ---------------------------------------------------------------- Solve geometry
FALLBACK_F_FRAC = 1.2                   # f = 1.2 * max(W, H) when loop closure can't be solved
USABLE_THETA = math.radians(60)         # usable band of each unrolled view, +-60 deg
UNROLL_OVERSAMPLE = 1.0                 # label px per radian = this x the median silhouette half-width (px)
ALIGN_THETA = math.radians(80)          # pairs are aligned on unrolls over +-80 deg: the overlaps reach
ALIGN_SILHOUETTE_MARGIN = math.radians(2)  # past the usable +-60 deg, but stop this short of the silhouette
RATIO_TEST = 0.75                       # Lowe's ratio for SIFT matches
RANSAC_ITERATIONS = 4000
RANSAC_SEED = 0                         # deterministic runs
RANSAC_TOL_RADII = 0.01                 # inlier tolerance in unrolled space, in bottle radii
RANSAC_MIN_DH_RADII = 0.04              # two RANSAC samples must differ this much in height
MIN_INLIERS = 15                        # fewer on a non-wrap pair is an error

SOLVE_ROUNDS = 2                        # align -> solve (f, tilt) rounds before the final alignment
F_BOUND_FRAC = (0.5, 3.0)               # f searched in [0.5, 3] * max(W, H); no root there -> fallback
F_XTOL_FRAC = 1e-4                      # bisection tolerance on f, as a fraction of max(W, H)
F_SCAN_POINTS = 25                      # loop closure scanned at this many f (log-spaced) for sign changes
TILT_SEARCH = math.radians(15)          # shared tilt correction searched in +-15 deg ...
TILT_XTOL = math.radians(0.005)         # ... to this tolerance
MAX_TILT_CORRECTION = math.radians(5)   # |tilt correction| above 5 deg is a warning
MAX_SCALE_ERROR = 0.05                  # s outside 0.95-1.05 is a warning
MAX_LOOP_DH_FRAC = 0.02                 # |sum dh| above 2% of the unrolled height is a warning

# straight print lines per view (ADR 0001: catches the per-view tilt error the overlaps cannot see)
BOW_HALF_THETA = math.radians(45)       # lines followed over +-45 deg of each unroll
BOW_STRIP_RADII = 0.12                  # column strip width (strips overlap by half)
BOW_MAX_STEP_RADII = 0.06               # largest height step searched between neighbouring strips
BOW_MIN_CORRELATION = 0.3               # a step counts only if the two profiles correlate at least this well
BOW_BLUR_SIGMA_PX = 1.0                 # Gaussian blur before |gy|, in unrolled samples: pixel noise only
BOW_MIN_STRIP_PX = 4                    # floors for a tiny unroll: strip width ...
BOW_MIN_REACH_PX = 2                    # ... and step search reach
BOW_MIN_ROWS_PER_REACH = 4              # a profile shorter than 4 reaches leaves too little to correlate: no bow
BOW_MIN_STEPS = 5                       # fewer usable steps than this: no bow
BOW_FIT_ITERATIONS = 3                  # robust line through the steps: refit this many times ...
BOW_OUTLIER_MADS = 3.0                  # ... dropping steps more than 3 robust sigmas off (a gap in the print)
MAX_PRINT_LINE_BOW_RADII = 0.02         # sagitta above 2% of the radius is a warning: about 5 deg of one view's
                                        # tilt error (a 3 deg error reads 0.012 on the synthetic render)

# label rows by overlap agreement
LABEL_ROWS_MARGIN = 0.25                # the generous h range: the common silhouette band +- 25% of its height
ROW_DISAGREEMENT = 0.15                 # a row disagrees when consecutive views differ by > 15% of its brightness ...
ROW_SMOOTH_RADII = 0.02                 # ... averaged over this many radii of rows (median over the pairs)
ROW_BLUR_RADII = 0.01                   # Gaussian blur before comparing: a pixel's misregistration in fine print is
                                        # not disagreement (the tapered P7 render's text otherwise trips it)
MIN_AGREEING_FRAC = 0.5                 # an agreeing run under half the band's height is no common h range

# ---------------------------------------------------------------- Composite
FEATHER_TAU = math.radians(0.7)         # baseline soft nearest-centre feather
CLIP_HIGH = 250                         # an 8-bit value at or above this in any channel is clipped ...
CLIP_LOW = 2                            # ... and so is one at or below this (black: off the image or crushed)
CLIP_HIGH_LINEAR = (CLIP_HIGH / 255 + 0.055) ** 2.4 / 1.055 ** 2.4   # the same level in linear light
MAX_GAIN_LOOP_ERROR = 0.10              # a gain-loop product off by more than 10% in a channel warns
SHADES_OF_GRAY_P = 6                    # Minkowski norm of the white balance (Finlayson & Trezzi)
LUMA_BGR = (0.0722, 0.7152, 0.2126)     # Rec. 709 luminance weights, linear light, B G R

# ---------------------------------------------------------------- Score
SSIM_SIGMA = 1.5                        # Wang et al.'s Gaussian SSIM window
HIGH_PASS_SIGMA = 2.0                   # HFI-SSIM: I - GaussianBlur(I, sigma) (Qureshi et al.)
STEP_BAND_PX = 3                        # seam step: mean colour of 3 px on either side of the seam
SEAM_STRIP_RADII = 0.03                 # HFI-SSIM and sharpness in a strip +- this around the seam
