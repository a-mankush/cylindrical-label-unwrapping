# Glossary

**Sample**: One set of 4 photographs of a single bottle, supplied together for stitching. The pipeline is built to work on samples other than this one.

**View**: One photograph within a sample, showing the bottle from one position around its perimeter. Views are ordered; consecutive views share an overlap.

**Silhouette**: The bottle's left and right outline edges in a view, where the line of sight grazes the bottle's side.
_Avoid_: outline, contour, edge (alone)

**Overlap**: The part of the bottle's surface visible in two consecutive views. Its size is measured per sample, never assumed.

**Body**: The bottle's straight cylindrical part, from the step to the lid down to where the base starts to round. The only part that is unrolled. A lid flush with the body and of the same radius counts as body.

**Unrolled label**: The body's side surface flattened into a rectangle, where horizontal position is the angle around the bottle's axis and vertical position is height along it. This is the panorama the effort produces. The background around the bottle, the lid and the base rounding are not part of it; plain unprinted bands of the body are.
_Avoid_: "label" alone for the printed area (say "print")

**Seam**: The boundary in the unrolled label where content from one view hands over to content from the next.

**Loop closure**: The requirement that the angular steps between consecutive views, including last-to-first, add up to exactly one full turn.

**Closed loop**: An unrolled label covering the full 360° of the bottle, so the last view joins back to the first with a seam.

**Open strip**: An unrolled label that runs from the first view to the last without the last-to-first join, ending in hard edges.

**Ghosting**: Doubled or semi-transparent content at a seam, caused by two views disagreeing about where something is.

**Colour cast**: A uniform tint over a whole view (e.g. the green tint in the sample) caused by capture conditions rather than the bottle itself.

**Perturbation**: A known, deliberate change to a sample (reordering, colour change, resizing, cropping) or a synthetic sample with known geometry, used to check that the pipeline does not depend on values that fit only the sample.
_Avoid_: augmentation, test case
