# Assumptions

Every assumption the pipeline makes about its input. Anything not listed here must be measured from the images, never hard-coded or tuned to the sample, so that other samples work too.

## About each sample

- A1. Exactly 4 views per sample.
- A2. Views are given in sequential order around the bottle (by filename sort); the direction (clockwise vs counter-clockwise) is **not** assumed and must be detected.
- A3. Consecutive views overlap; the amount is measured, not assumed (the sample shares ~40–52% of each view's visible arc, not the nominal ~20%).
- A4. The 4 views together cover the full circumference of the bottle (the last view overlaps the first).

## About the bottle

- A5. The bottle is a single upright right circular cylinder (constant radius over the label region). Tapered, oval or squeezed containers are not supported.
- A6. The bottle stays fixed; the camera moves around it.
- A7. The bottle is fully visible across its width in each view. It need not be centred (up to 12.5% of image width off-centre on the sample).
- A8. Bottle size (radius, height) is unknown and differs between samples.
- A9. The lid is treated as part of the bottle surface only where it is also cylindrical; no separate lid model.

## About the camera

- A10. Camera intrinsics (focal length, principal point, lens distortion) are unknown; no calibration data is available.
- A11. The same camera and lens are used for all 4 views of a sample.
- A12. Camera distance and height may change slightly between views (handheld or imperfect rig).
- A13. The camera may look slightly down at the bottle (non-zero tilt); it is not assumed to be level.

## About appearance

- A14. Lighting and colour cast may differ between samples, and exposure may differ slightly between views of the same sample.
- A15. The background differs between views (parallax from the moving camera) and is not stitched.

## Out of these assumptions (unsupported)

- Shuffled / unordered views, more or fewer than 4 views.
- Non-cylindrical containers, bottles lying on their side.
- A seamless background panorama.
