# Cylindrical label unwrapping

Turns 4 photos taken around a bottle, can or jar into one flat, seamless 360° image of its label. There's no calibration target: lens distortion, focal length and camera pose are all solved from the photos.

**Input:** 4 photos taken around the jar. The label curves away from the camera, so the text squeezes and bends toward the edges.

![The 4 input photos, cropped around the jar](docs/img/inputs.jpg)

**Output:** the whole label as one flat, seamless 360° image, with straight, readable text and no visible seams.

![Unwrapped 360° label](outputs/sample/unrolled_label.png)

<sub>Inputs are cropped here for display. The originals (2448 × 2048) are in [samples/](samples/).</sub>

## How it works

1. **Find the bottle** by its two straight silhouette edges, the only pair of lines with the same spacing in every view. No colour or shape prior is used.
2. **Undistort the lens** by choosing the distortion that makes those edges straightest (plumb-line method).
3. **Unwrap each view about the bottle's own axis**, using a pinhole camera model and a pose taken from the silhouettes. General stitchers assume the camera rotates in place, which doesn't fit a camera moving around the bottle.
4. **Register neighbouring views** with SIFT and RANSAC on a 3-parameter cylinder model, then solve focal length and tilt so that the 4 views close a full 360° loop.
5. **Blend the views** in linear light, using exposure gains, seams that avoid cutting through text, and a multi-band blend, then white-balance the result.

## Results

| Check | Result |
|---|---|
| Synthetic cylinder with exact ground truth | focal length within 0.7%, view angles within 0.1° |
| 8 perturbed versions of the sample (colour casts, hue shifts, resizing, cropping, reordering) | all pass |
| Lens undistortion | silhouette straightness 0.76 → 0.27 px RMS |
| Ghosting vs a feather blend (HFI-SSIM) | lower at all 4 seams |
| OpenCV `Stitcher` on the same photos | no panorama on any pair |

## Run it

Needs [uv](https://docs.astral.sh/uv/).

```
uv run python -m bottle_unroll samples -o out             # add --debug for per-stage figures
uv run pytest                                              # test suite
uv run python -m tools.validate --out outputs/validation.md   # full validation, ~20 min
```

Views are read in filename order. The run writes `unrolled_label.png`, `report.txt` and `report.json`.

## More

- [docs/method.md](docs/method.md): every stage with its equations, the alternatives rejected, the validation, and the [limitations](docs/method.md#6-limitations)
- [docs/assumptions.md](docs/assumptions.md): what the pipeline assumes about its input
- [docs/adr/0001-object-cylinder-unwrap.md](docs/adr/0001-object-cylinder-unwrap.md): why the geometry is modelled this way
