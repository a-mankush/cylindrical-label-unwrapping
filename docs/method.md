# Cylindrical label unwrapping: method, validation and limitations

Unwraps the printed label of a cylindrical object (a bottle, can or jar) from 4 photos taken around it into one flat, seamless 360° image. Lens distortion, focal length and camera pose are solved from the photos themselves, with no calibration target. It is developed and validated on a bottle sample and on a synthetic cylinder with exact ground truth.

The pipeline (Python package `bottle_unroll`) unrolls the label of a cylindrical bottle from a **sample** of 4 ordered **views** into one seamless **unrolled label**: the bottle's **body** flattened into a rectangle, with the angle around the axis running horizontally and the height along it running vertically. The vocabulary is defined in [GLOSSARY.md](../GLOSSARY.md).

## 1. Result

![Unrolled label of the sample](../outputs/sample/unrolled_label.png)

```
uv run python -m bottle_unroll samples -o out [--debug] [--baseline]
```

The views are taken in filename order. The run writes `unrolled_label.png`, `report.txt` and `report.json` to the output directory. `--debug` adds the per-stage figures and `--baseline` adds the feather variant with its metrics. Exit code 0 means success (warnings included) and 1 means a `PipelineError`. A run takes about a minute.

The image above is a **closed loop**, 2216 × 769 px, covering 360° cut at view 1's centre. The sample's run, made with `--debug --baseline`, is committed under [outputs/sample/](../outputs/sample/): [report.txt](../outputs/sample/report.txt), [report.json](../outputs/sample/report.json), [baseline_label.png](../outputs/sample/baseline_label.png) and [debug/](../outputs/sample/debug/). To keep the repo small, the committed debug figures are re-encoded as JPEG and the view-sized ones (the undistorted views, the silhouette overlays and the label rows) are halved in resolution. Only `label_after_blend` is left out, since it is the same image as `unrolled_label.png`. Running `--debug` writes all of them as full-size PNGs.

On the sample, the run estimates:

| Quantity | Value |
|---|---|
| distortion k | −0.176 (barrel); silhouette RMS 0.76 → 0.27 px, max bow 4.61 → 0.70 px |
| focal length f | 2530 px |
| shared tilt correction δ | −1.50° |
| Δθ 1→2, 2→3, 3→4, 4→1 | 84.99°, 97.75°, 80.55°, 96.74° (sum 360.03°) |
| inliers per pair | 105, 433, 449, 73 |
| s per pair | 0.996 – 1.002 |
| θ / h residual per pair | 1.31 – 1.75 px / 0.22 – 0.68 px RMS |
| label h range | −0.503 to +1.675 radii, from overlap agreement |
| warnings | 1: the gain loop misses closure (B 0.898, G 0.971, R 0.974) |

## 2. Pipeline

`run(images) -> Result` in [bottle_unroll/pipeline.py](../bottle_unroll/pipeline.py) is the only entry point. Data flows images → Locate → Solve geometry (which uses Unroll and the camera model) → Unroll each view onto the label grid → Composite → Score. The pipeline does no file I/O: warnings come back as data and errors are raised as one `PipelineError(stage, view, value)`. Every threshold below lives in [bottle_unroll/config.py](../bottle_unroll/config.py), stated as a fraction of the image or of the bottle radius, never in pixels.

Lengths on the bottle are measured in radii (r = 1). θ is the angle around the axis, 0 facing the camera and growing to image right. h is the height along the axis, growing down like image rows. Pixels are (u, v) with the principal point c = (W/2, H/2) (A10).

**2.1 Find the silhouettes** ([locate.py](../bottle_unroll/locate.py)). *Why: the bottle is the only object whose two straight silhouettes are about the same distance apart in all 4 views, and finding it this way needs no colour prior (A19).* A vertical-edge mask, |g_x| above its 97th percentile and |g_x| > 2|g_y|, is sheared over slopes of ±12° in 0.5° steps, so that a line of each slope becomes a column. The longest unbroken run per column becomes a candidate silhouette. Each (left, right) pair of runs at least 0.05 W apart is scored

  score = shared × (shared / union) × support,

where *shared* and *union* are the rows the two runs share and span. One pair per view is then chosen to maximise

  Σ_k ln score_k − 3 · 4 · max(0, (std_k ln w_k − 0.10) / 0.05),

so a log-width spread up to 10% is free and anything beyond it is penalised. If the best combination still spreads more than 10%, the run errors. Each row is refined to the outermost |g_x| peak with parabolic sub-pixel interpolation and fitted robustly with the line x = a·y + b. The silhouette band is the longest stretch of rows where a silhouette stays within 1.5 px of its line, trimmed by 3%.

**2.2 Undistort** (Locate, plumb-line). *Why: a straight cylinder's silhouettes are straight lines in an undistorted image, so their bow measures the lens without calibration (A10).* The lens is modelled with one division-model coefficient, centred at c, with r normalised by the half-diagonal R = |c|:

  p_u = c + (p_d − c) / (1 + k·r_d²),  r_d = |p_d − c| / R

k is chosen by 1-D bounded minimisation over |k| ≤ 0.5:

  k = argmin_k mean over the 8 silhouettes of (RMS residual of the line fitted to the silhouette's undistorted points)²

If the estimate lands within 0.01 of the bound, or the residual doesn't drop, the run warns and falls back to k = 0. The one exception is an estimate under 0.01 in magnitude: a straight lens leaves the residual flat around k = 0, so no drop is expected there, and that k is kept as measured, with no warning. Every view is then resampled undistorted and step 2.1 is repeated on the undistorted views, so everything downstream lives in undistorted pixels.

**2.3 Pose and unroll** ([camera.py](../bottle_unroll/camera.py), [unroll.py](../bottle_unroll/unroll.py)). *Why: the camera orbits a fixed bottle (A6), so each view is mapped about the bottle's own axis, not about the camera centre (ADR 0001).* With K = [[f, 0, c_x], [0, f, c_y], [0, 0, 1]], each silhouette line l back-projects to a plane tangent to the cylinder with unit normal n = Kᵀl. The pose follows from the two planes:

  a = n_L × n_R (the axis direction),  b ⊥ a on the bisector of the planes (pointing towards the axis),  e = a × b,  ρ = n·b = r/d

A point on the surface and its pixel are

  P(θ, h) = d·b + h·a + sin θ·e − cos θ·b,  (u, v) = (f·P_x/P_z + c_x, f·P_y/P_z + c_y)

With a = (0, 1, 0) and b = (0, 0, 1) this is ADR 0001's u = c_x + f·sin θ/(d − cos θ), v = c_y + f·h/(d − cos θ). The unit of length is each view's own silhouette half-width, so a change in camera distance cancels out (A12). The shared tilt correction δ rotates a and b about e. The distance d is then re-read from the silhouettes' width at the band's middle row. Unroll inverse-maps every output sample (θ, h) through this forward map and reads the view bilinearly. The label is sampled at px per radian = px per radius = the median silhouette half-width in pixels (352.6 on the sample). Each view is used over |θ| < 60°; beyond about 65°, foreshortening blurs text.

**2.4 Align consecutive views** ([geometry.py](../bottle_unroll/geometry.py)). *Why: in unrolled space, two views of the same body differ only by a turn and a small height shift and scale, which is a 3-parameter model instead of a homography.* Each view is unrolled over ±80° (stopping 2° short of the silhouette) and its silhouette band. For every pair including 4→1, the run fits

  θ_b = θ_a − Δθ,  h_b = s·h_a + Δh

SIFT runs on CIE L*, so a colour cast or a hue change moves the features least, with Lowe's ratio 0.75. A 2-point RANSAC with a tolerance of 0.01 radii (4000 iterations, seed 0) picks the inliers. Δθ is the inliers' interquartile mean of θ_a − θ_b, and (s, Δh) is the least-squares line through their (h_a, h_b). Fewer than 15 inliers on 1→2, 2→3 or 3→4 is an error.

**2.5 Direction.** *Why: A2 assumes the views are in order but not which way the camera turned.* If every Δθ is positive, σ = +1 ("forward"). If every one is negative, σ = −1 ("reversed"). Mixed signs are an error.

**2.6 Focal length and tilt, jointly.** *Why: f is unknown (A10), and the silhouettes alone read the tilt about 1.5° too steep (ADR 0001), so both come from the label content.* The inlier matches are kept as raw pixels and re-mapped analytically for any (f, δ):

  drift_k(f, δ) = slope over θ_a of the residual h_b − (s·h_a + Δh)
  δ*(f) = argmin_δ Σ_k drift_k(f, δ)²  (zero height drift; golden section over ±15°)
  loop(f) = σ·Σ_k Δθ_k(f, δ*(f)) − 360° = 0  (loop closure)

loop(f) is scanned over f ∈ [0.5, 3]·max(W, H), each sign change is refined by bisection, and the root with the least drift is kept. If there is no root, the run warns and falls back to f = 1.2·max(W, H) with δ = 0. Steps 2.4–2.6 run twice, the second time on the solved geometry, and then the pairs are aligned once more for the report.

**2.7 Geometry checks.** *Why: loop closure is spent on f, so the geometry needs independent checks (ADR 0001).* Each failed check is a warning:
- s within 0.95–1.05
- |ΣΔh| ≤ 2% of the unrolled height
- |δ| ≤ 5°
- the print's horizontal lines straight in every view: their sagitta over ±45° stays under 0.02 radii. This catches a per-view tilt error, which the overlaps cannot see because they only see the sum of two views' errors.

**2.8 Place the loop**. *Why: the loop residual should be spread over all 4 seams instead of landing on one.* Θ_k is view k's centre in label angle, with Θ_1 = 0. Each pair a→b gives Θ_b − Θ_a = Δθ_ab, and the wrap pair gives Θ_1 + σ·360° − Θ_4 = Δθ_41. These 4 equations in 3 unknowns are solved by least squares. Heights go the same way, with label height h_G = α_k·h + β_k:

  ln α_b − ln α_a = −ln s,  β_b − β_a = −α_a·Δh / s

A label column at angle φ is read from view k at θ_k = φ − Θ_k, wrapped to [−π, π). If 4→1 fails (fewer than 15 inliers, a step of the wrong sign, or s outside 0.95–1.05), the pipeline warns and falls back to an **open strip** chained 1→2→3→4 and cropped to the middle 360°.

**2.9 Label rows**. *Why: the body's surface matches across views, while the lid, the base rounding, the table and the background do not, so overlap agreement finds the body without a lid detector (A9).* Every view is unrolled over the common silhouette band ± 25% on the placed label grid, converted to grey and blurred by 0.01 radii. For each row and each pair, with the pair's brightness matched over the band, the disagreement is

  D(h) = mean_cols |A − B| / mean_cols (A + B)/2,

averaged over 0.02 radii of rows. A row agrees when the median of D over the pairs is under 0.15. The h range is the agreeing run around the band's middle. Its top is held below the step to the lid (where the silhouettes stop being straight) and its bottom above the row where both silhouettes are gone. If no agreeing run is at least half the band's height, the run warns and uses the silhouette band, extended down to where the silhouettes turn inward at the base.

**2.10 Composite** ([composite.py](../bottle_unroll/composite.py)). *Why: exposure is multiplicative only in linear light, a content-aware seam avoids cutting glyphs, and a multi-band blend mixes brightness widely but switches text sharply.* sRGB is decoded to linear light on input and re-encoded at the end.
- **Corridor.** For each pair, the corridor is the middle half of the measured overlap: |θ_a| − |θ_b| within half its span, centred on the equal-angle line.
- **Gains.** Per channel, the 4×3 gains g solve
  min Σ_ab N_ab·(ln g_a − ln g_b − ln(Ī_b / Ī_a))²  subject to  mean ln g = 0,
  where Ī are the corridor means (pixels clipped in either view excluded) and N_ab the pixel counts. No prior constants are involved. The loop product Π_ab Ī_b / Ī_a is what no per-view gain can fix. If it is off by more than 10% in any channel, the run warns (A16).
- **Seam.** A DP minimum-error vertical cut (Efros & Freeman) runs through the corridor, E(r, c) = ‖g_a·A − g_b·B‖²(r, c) + min_{|c′−c|≤1} E(r−1, c′), using colour only.
- **Blend.** A Laplacian-pyramid multi-band blend (Burt & Adelson) is applied on the hard masks, with N = ⌊log₂ w_overlap⌋ − 1 levels (w_overlap is the narrowest overlap in columns). The canvas is wrap-padded in θ, so the view-1 cut has no step.
- **White balance.** Shades-of-Gray with p = 6 (Finlayson & Trezzi) estimates e_c = (mean I_c⁶)^(1/6) over the unclipped label pixels. The von Kries gains are w_c = ē / e_c, scaled so that the Rec. 709 luminance of the mean is unchanged. This is a presentation estimate, not the label's true colour (A17).

**2.11 Score** ([score.py](../bottle_unroll/score.py)). *Why: seam quality should be measured, not eyeballed.* For every seam, including 4→1:
- **corridor SSIM** between the two grey unrolled views, measured before any blending; a low value signals misalignment.
- **seam step ratio**: (ΔE₀₀ + gradient jump of L*) across the seam ÷ the same in non-seam columns, measured down every label column outside all the overlaps (where one view alone supplies the label) and averaged. Those columns are the same for the chosen and the baseline composite. A value of about 1 means the seam is no more visible than the label's own content.
- **HFI-SSIM**: SSIM of the high-pass label against the high-pass source view, I − G_σ=2 ∗ I, in a strip of ±0.03 radii around the seam. **Ghosting** lowers it.
- **sharpness retention**: var(∇²label) ÷ var(∇²source) in the same strip.

The report also gives the gains, the loop product, the corridor ΔE₀₀ before and after the gains, and the white-balance gains.

## 3. Rejected alternatives

**General panorama stitchers** (ADR 0001). OpenCV's `Stitcher` (AutoStitch: features, homographies, rotational bundle adjustment, cylindrical warp) assumes that the camera rotates about its own optical centre (PANORAMA mode) or that the scene is a plane (SCANS mode). An orbiting camera looking at a curved label is neither. Its `f·atan(x/f)` cylinder is centred on the camera, not on the bottle's axis. The standalone baseline [tools/stitcher_baseline.py](../tools/stitcher_baseline.py) reproduces the failure (OpenCV 5.0.0):

```
uv run python -m tools.stitcher_baseline samples --out outputs/stitcher_baseline.md
```

| Mode | 1→2 | 2→3 | 3→4 | 4→1 | all 4 views |
|---|---|---|---|---|---|
| PANORAMA | ERR_NEED_MORE_IMGS | ERR_NEED_MORE_IMGS | ERR_NEED_MORE_IMGS | ERR_NEED_MORE_IMGS | ERR_NEED_MORE_IMGS |
| SCANS | ERR_NEED_MORE_IMGS | ERR_NEED_MORE_IMGS | ERR_NEED_MORE_IMGS | ERR_NEED_MORE_IMGS | ERR_NEED_MORE_IMGS |

"Need more images" means the stitcher found no pair of views it could confidently match under its model, so it produced no panorama at all ([outputs/stitcher_baseline.md](../outputs/stitcher_baseline.md)).

Other geometric approaches, from ADR 0001:
- **Planar homography per pair.** The label is curved, so a homography is the wrong model, and its output is not an unrolled label. On the sample it kept only 13–59 inliers per pair, with none on the bottle for 4→1.
- **Learning-based stitching (UDIS, UDIS++).** It cannot be explained end to end, may hallucinate or blur text, needs PyTorch, and does not output an unrolled label.
- **Spatially varying warps (APAP, mesh).** They handle parallax, but still output a perspective composite, and extrapolating the warp can bend text.
- **Full 3D (SfM + cylinder fit).** Four views give too few multi-view tracks, and it is far more machinery than needed.
- **f alone from loop closure, with the silhouette tilt used as is** (the original ADR). The silhouettes read the tilt too steep, so the overlaps drifted in height across θ and text lines bent. This is replaced by the joint (f, δ) solve (ADR 0001, amended).

Photometric and seam choices that were rejected:
- **Scalar gain:** cannot fix auto white-balance drift between views.
- **Block gain:** there is no data off the seam, and the block size would be a tuned constant.
- **Histogram matching:** not consistent around the loop.
- **BL07's gain prior (σ_N = 10, σ_g = 0.1):** its pull towards 1 depends on image brightness, so it is sample-dependent.
- **Unconstrained DP or graph cut:** wanders to the limbs.
- **Gradient term in the seam cost:** makes cutting through glyphs cheaper.
- **Wide feather:** causes ghosting and blurs text.
- **Poisson blending:** drifts and needs a custom solver.
- **Gray-world, white-patch and Gray-Edge white balance:** gray-world fails on the gold print and white-patch on specular highlights.

The simple variant is still built as the `--baseline` composite: a soft nearest-centre feather w_k = exp(−(|θ_k| − min_j |θ_j|)/τ), τ = 0.7°, with gains from whole-overlap 8-bit means. On the sample, the chosen composite has less ghosting at every seam and a lower step ratio at 3 of the 4:

| Seam | step ratio, chosen | step ratio, baseline | HFI-SSIM, chosen | HFI-SSIM, baseline |
|---|---|---|---|---|
| 1→2 | **0.54** | 0.90 | **0.973** | 0.961 |
| 2→3 | **0.98** | 1.02 | **0.976** | 0.970 |
| 3→4 | 0.89 | **0.80** | **0.971** | 0.963 |
| 4→1 | **0.43** | 0.78 | **0.974** | 0.964 |

HFI-SSIM is higher (less ghosting) at all 4 seams. The step ratio is lower at 1→2, 2→3 and 4→1, and higher at 3→4, where the baseline wins (0.80 against 0.89; see the limitations). The chosen composite's 4 step ratios are all under 1, so none of its seams is more visible than the print around it.

## 4. Assumptions

Every assumption the pipeline makes about its input (A1–A19) is listed in [docs/assumptions.md](assumptions.md). Anything not listed there is measured from the images, never hard-coded. The geometric model and its amendments are recorded in [docs/adr/0001-object-cylinder-unwrap.md](adr/0001-object-cylinder-unwrap.md).

## 5. Validation

```
uv run pytest                                              # tests through run(), the CLI and the tools
uv run python -m tools.validate --out outputs/validation.md   # about 20 minutes
```

Every test goes through the pipeline's one seam (`run()`, the CLI, or the tools built on `run()`), never a stage in isolation. Three expected misses are marked `xfail(strict=True)` with their measured numbers (see the limitations), so they are checked at the target value and fail loudly if they ever start passing.

[tools/validate.py](../tools/validate.py) re-runs the pipeline in memory and deterministically on several cases:
- the sample, against the reference numbers from the prototypes (f ≈ 2600 px, tilt correction ≈ −1.5°, k ≈ −0.173, inliers 70–446 per pair, s within 0.25% of 1, h residual 0.5–1.0 px, θ residual 2.2–2.7 px, every silhouette bowing under 0.7 px), plus the prototypes' per-pair Δθ and per-view tilt and silhouette residuals
- 6 **perturbations** of it (P1–P6), each against the unperturbed run transformed the same way
- a synthetic cylinder with exact ground truth (P7)

Its tolerances were frozen before any run and are never loosened. Summary from [outputs/validation.md](../outputs/validation.md), which also lists every individual check:

| Case | Checks passed | Result |
|---|---|---|
| regression vs prototypes (within a pixel or a degree) | 37/40 | **FAIL**: s 2→3 0.9962 (±0.0025); silhouette bow 0.7025 px over the plumb-line rows and 0.97 px over view 3's re-found band (under 0.7) |
| P1 start view rotated (2,3,4,1) | 11/11 | pass |
| P2 order reversed (4,3,2,1) | 11/11 | pass |
| P3 per-view gains 0.8–1.25 + global cast | 13/13 | pass |
| P4 hue rotated +60° | 11/11 | pass |
| P4 hue rotated +120° | 11/11 | pass |
| P5 resized ×0.5 | 11/11 | pass |
| P5 resized ×0.75 | 11/11 | pass |
| P6 off-centre crop, 15% of W | 11/11 | pass |
| P7 synthetic, straight | 9/9 | pass |
| P7 synthetic, tapered 0.5°/side | 9/9 | pass |

Tolerances per case:
- **Regression:** f within a degree as the horizontal half field of view (2530 px against ≈ 2600 px is 0.61°; the 70 px difference is reported, not judged, because the reference is approximate), tilt correction, Δθ and tilts ±1°, silhouette residuals ±1 px, k ±0.005, s within 0.25% of 1. Inliers, h residual and θ residual are judged one-sided against the reference's range: on the sample they are better than it (inliers 73–449, h residual 0.22–0.68 px against 0.5–1.0, θ residual 1.31–1.75 px against 2.2–2.7), which is no miss.
- **P1–P4:** f ±0.5%, each Δθ and tilt ±0.1°, label NCC ≥ 0.99 after undoing the θ-roll.
- **P3** additionally: the relative gains recovered within 2%, and mean ΔE₀₀ to the unperturbed label ≤ 2 (measured 0.3% and 1.46).
- **P5:** f scales ±2%, Δθ ±0.5°, tilt ±0.3°, NCC ≥ 0.95.
- **P6:** f ±5%, Δθ ±0.5°, tilt ±0.5°, NCC ≥ 0.95.
- **Every case:** no warnings beyond the unperturbed run's.

**Synthetic ground truth (P7)** ([tools/synthetic.py](../tools/synthetic.py)). A textured cylinder is ray-cast at 2448 × 2048 with known settings:
- f = 2700 px
- Δθ = 85°, 97°, 80°, 98°
- a 3° look-down
- camera distances of 7.4–8.0 radii, with the bottle off-centre by up to 300 px
- no lens distortion

It is rendered once straight and once with a 0.5°/side taper. The ground truth is stated in the pipeline's own camera model, so their conventions cannot drift apart. Tolerances are f ±3%, each Δθ ±0.3°, and tilt ±0.3° (±0.5° tapered). Measured errors:

| Case | f | worst Δθ | worst tilt |
|---|---|---|---|
| straight | +8.7 px (0.3%) | 0.02° | 0.10° |
| tapered 0.5°/side | −20 px (0.7%) | 0.07° | 0.18° |

## 6. Limitations

- **The lid is not unrolled.** Only the body is, from the step to the lid down to the start of the base rounding (A9). A lid flush with the body and of the same radius cannot be told apart from it, so it is unrolled as body. The magenta lid also spills pink light onto the plain white band just below it, and the white balance's R gain (1.53) makes that band look faintly pink in the result.
- **4 ordered views only** (A1, A2). The views must go around the bottle in filename order, in either direction, and the last view must overlap the first (A4). Shuffled views and other view counts are not supported. A sample with mixed turning directions is an error.
- **The gain loop is a compromise** (A16). On the sample, the product of the corridor ratios around the loop is 0.898 / 0.971 / 0.974 (B/G/R), so no set of per-view gains can make every seam match. The least-squares gains spread the mismatch over the 4 seams, the multi-band blend's low bands absorb it, and the run warns. Corridor ΔE₀₀ drops after the gains at every seam (3.87 → 3.40, 4.90 → 4.75, 5.03 → 4.63, 4.90 → 2.98), but not to zero. The named next step is a smooth Fourier-in-θ illumination gain shared by all views.
- **The residual warp is deferred.** Alignment is a rigid (Δθ, Δh, s) per pair, so a smooth 1–2 px warp inside the overlaps is left over. ADR 0001 set a 2 px RMS θ residual as the trigger for adding a residual warp. The prototypes measured 2.2–2.7 px, above the trigger; that figure is superseded (ADR 0001, 2026-10-31): this build measures 1.31–1.75 px per pair ([report.txt](../outputs/sample/report.txt)), under it, so the warp is deferred and no longer flagged. The per-pair residuals are reported on every run, so a sample that exceeds the trigger shows it. The DP seam routes between glyphs to hide what is left. An unmodelled taper adds to this residual: on the synthetic 0.5°/side taper with perfect parameters, the straight model leaves 2.1 px RMS / 6.5 px max error.
- **Misses against the prototypes' reference, measured on the sample** (the first two in [outputs/validation.md](../outputs/validation.md), the third in [report.txt](../outputs/sample/report.txt); each is an `xfail` in the tests):
  - **Silhouette bow.** The target is that every silhouette bows less than 0.7 px after undistortion. View 3's right silhouette bows 0.7025 px over the rows the plumb-line fit used, and 0.97 px over the silhouette band re-found on the undistorted view (the other 7 stay at 0.06–0.64 px). Over the same rows the re-found points bow the same 0.70 px, so this is not a re-find bug: undistortion straightens the silhouettes' ends, the band grows from 646 to 744 rows, and a sagitta grows with the span squared (0.70 × (744/646)² ≈ 0.93 px). It is the curvature that one division-model coefficient leaves in that silhouette.
  - **Vertical scale 2→3** is 0.9962, 0.38% from 1, against the reference's 0.25% (the other pairs are within 0.18%). The distance re-read from the silhouette width after the tilt correction, which the tapered synthetic cylinder needs, moves it there. It is well inside the 0.95–1.05 geometry check and is about 3 px over the label's height.
  - **Seam step ratio at 3→4.** The chosen composite's step ratio is 0.89 against the baseline's 0.80 (the chosen one wins at the other 3 seams: 0.54/0.90, 0.98/1.02, 0.43/0.78). It is not a compositing bug: measured along the very same seam path, the baseline label still steps less (0.86 against 0.89), because the feather averages two views across the overlap and softens the print there, while the reference columns outside the overlaps are sharp in both. HFI-SSIM, which penalises that softening, is higher for the chosen composite at every seam.
- **Error conditions**: the run stops with exit code 1, naming the stage, the view and the measured value, when:
  - no silhouette pair is found in a view
  - no combination of pairs passes the 10% cross-view width gate
  - a silhouette band is under 6% of the image height
  - a non-wrap pair (1→2, 2→3, 3→4) has fewer than 15 RANSAC inliers
  - the angle steps change sign between pairs

  Implausible estimates warn and use a fallback instead:
  - k within 0.01 of its bound, or no residual drop with |k| ≥ 0.01 → k = 0
  - no f closes the loop → f = 1.2·max(W, H)
  - |δ| > 5°
  - s outside 0.95–1.05, or |ΣΔh| > 2% of the height
  - curved print lines
  - no common h range → the silhouette band
  - gain loop off by more than 10%
  - 4→1 fails → open strip

  There are no retries and no partial outputs from 2–3 views.
- **Colours are a presentation estimate** (A17). Without a reference target, the label's true colours are unknowable. The Shades-of-Gray white balance removes the green **colour cast**, but does not calibrate.
