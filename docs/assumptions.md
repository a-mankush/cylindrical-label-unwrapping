# Assumptions

Every assumption the pipeline makes about its input. Anything not listed here must be measured from the images, never hard-coded or tuned to the sample, so that other samples work too.

## About each sample

- A1. Exactly 4 views per sample.
- A2. Views are given in sequential order around the bottle (by filename sort); the direction (clockwise vs counter-clockwise) is **not** assumed and must be detected.
- A3. Consecutive views overlap; the amount is measured, not assumed (the sample shares ~40–52% of each view's visible arc, not the nominal ~20%).
- A4. The 4 views together cover the full circumference of the bottle (the last view overlaps the first).

## About the bottle

- A5. The bottle is a single upright right circular cylinder (constant radius over the label region). Tapered, oval or squeezed containers are not supported. A slight taper (a moulding draft under about 1°) may be present and is tolerated: tilt is solved from the label content, not from the silhouettes alone (ADR 0001).
- A6. The bottle stays fixed; the camera moves around it.
- A7. The bottle is fully visible across its width in each view. It need not be centred (up to 12.5% of image width off-centre on the sample).
- A8. Bottle size (radius, height) is unknown and differs between samples.
- A18. The bottle is at least 5% of image width in every view, and its widths in the 4 views agree to within about 10%.
- A19. Each silhouette contrasts with the background along a continuous run of at least about 6% of image height. The bottle's colour is not assumed (no lid-colour or label-colour prior).
- A9. Only the body is unrolled: from the step to the lid down to the start of the base rounding, found geometrically (overlap agreement), not from the print or a lid detector. The lid is not unrolled and has no model of its own. A lid flush with the body and of the same radius cannot be told apart and is unrolled as body.

## About the camera

- A10. Camera intrinsics (focal length, principal point, lens distortion) are unknown; no calibration data is available. The principal point and the distortion centre are taken as the image centre. Lens distortion is modelled as one radial coefficient (division model) and estimated from the silhouettes.
- A11. The same camera and lens are used for all 4 views of a sample.
- A12. Camera distance and height may change slightly between views (handheld or imperfect rig).
- A13. The camera may look slightly down at the bottle (non-zero tilt); it is not assumed to be level.

## About appearance

- A14. Lighting and colour cast may differ between samples, and exposure may differ slightly between views of the same sample.
- A15. The background differs between views (parallax from the moving camera) and is not stitched.
- A16. Illumination may vary around the bottle, so a single gain per view and channel cannot make every overlap agree; the per-view gains are a least-squares compromise and the leftover mismatch is reported (on the sample the loop misses closure by 3–10% per channel in the pipeline's middle-half corridors, B worst, 5–13% in the photometric prototype's geometry).
- A17. Output colours are white-balanced by one global Shades-of-Gray correction; they are a presentation estimate, not the label's true colours, which are unknowable without a reference target.

## Out of these assumptions (unsupported)

- Shuffled / unordered views, more or fewer than 4 views.
- Non-cylindrical containers, bottles lying on their side.
- A seamless background panorama.
