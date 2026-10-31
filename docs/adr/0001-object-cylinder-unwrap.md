# Unroll each view about the bottle's own axis instead of using a panorama stitcher

The camera orbits a fixed bottle (A6), so the standard panorama model does not hold. That model assumes the camera rotates about its own optical centre, or that the scene is planar, and only then do homographies and `f·atan(x/f)` cylindrical warps apply. We therefore model each view as a pinhole camera looking at a right circular cylinder (A5). We fit that view's silhouettes, axis and downward tilt, then inverse-map the output label `(θ, h)` back into the view: `u = c_x + f·r·sinθ/(d − r·cosθ)`, `v = c_y + f·h/(d − r·cosθ)`. Each view is normalised by its own silhouette half-width, so changes in camera distance cancel out. In unrolled space, consecutive views are aligned by an angle shift, a height shift and a vertical scale, estimated with SIFT + RANSAC. The vertical scale is expected to be about 1. The one shared focal length is the value that makes the four angle shifts sum to 360° (loop closure, A4).

## Considered Options

- **OpenCV `Stitcher` / AutoStitch (rotational cylindrical warp + homographies):** this model assumes pure rotation. On the sample it returned `ERR_NEED_MORE_IMGS` for every pair in both PANORAMA and SCANS modes. It is kept as a standalone baseline script, not as part of the pipeline.
- **Planar homography per pair:** the label is curved, so a homography is the wrong model, and its output is not an unrolled label. On the sample it kept only 13–59 inliers per pair, and none on the bottle for pair 4→1.
- **Learning-based (UDIS, UDIS++):** cannot be explained end-to-end, may hallucinate or blur text, needs PyTorch, and does not output an unrolled label.
- **Spatially varying warps (APAP, mesh):** handle parallax, but still output a perspective composite, and extrapolating the warp can bend text.
- **Full 3D (SfM + cylinder fit):** too few multi-view tracks with 4 views, and far more machinery than needed.

## Consequences

- Loop closure is used up by the focal-length estimate, so it cannot also validate the geometry. Validation instead comes from:
  - the height shifts summing to about 0 around the loop
  - the vertical scales staying close to 1 and multiplying to about 1
  - the two tilt estimates agreeing (silhouette vanishing point vs. rim ellipses)
  - a focal-length sanity bound
  - a synthetic cylinder rendered with a known focal length, angle steps and tilt, which provides exact ground truth
- The pipeline depends on detecting the silhouettes accurately. When view 1's silhouette was wrong, alignment of pair 4→1 failed outright.
- Lens distortion is ignored in v1 (silhouettes bow by 1–4 px). A residual warp inside the overlaps is deferred unless the overlaps still misalign by more than about 2 px after alignment.
