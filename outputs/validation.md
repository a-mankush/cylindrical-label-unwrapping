<!-- written by `uv run python -m tools.validate --out outputs/validation.md`; tolerances frozen 2026-10-31 -->

| Case | Checks passed | Result | Failing checks (measured vs truth, tolerance) |
|---|---|---|---|
| regression vs prototypes | 37/40 | **FAIL** | s 2->3: 0.9962 vs 1 (±0.0025); max silhouette bow, plumb-line rows (px): 0.7025 vs 0.7 (below 0.7); max silhouette bow view 3, re-found band (px): 0.9727 vs 0.7 (below 0.7) |
| p1 start view rotated (2,3,4,1) | 11/11 | pass | - |
| p2 order reversed (4,3,2,1) | 11/11 | pass | - |
| p3 per-view gains + cast | 13/13 | pass | - |
| p4 hue rotated +60 deg | 11/11 | pass | - |
| p4 hue rotated +120 deg | 11/11 | pass | - |
| p5 resized x0.5 | 11/11 | pass | - |
| p5 resized x0.75 | 11/11 | pass | - |
| p6 off-centre crop 15% of W | 11/11 | pass | - |
| p7 straight | 9/9 | pass | - |
| p7 tapered 0.5 deg/side | 9/9 | pass | - |

| Case | Quantity | Truth | Measured | Error | Tolerance | Result |
|---|---|---|---|---|---|---|
| regression vs prototypes | horizontal half FOV from f (deg) | 25.21 | 25.82 | +0.611 | ±1 (reference f 2600 px, rewrite 2530 px) | pass |
| regression vs prototypes | f (px) | 2600 | 2530 | -70.4 | - | info: reported only: the reference is approximate |
| regression vs prototypes | tilt correction (deg) | -1.5 | -1.497 | +0.00312 | ±1 | pass |
| regression vs prototypes | distortion k | -0.173 | -0.1759 | -0.00293 | ±0.005 | pass |
| regression vs prototypes | dtheta 1->2 (deg) | 84.76 | 84.99 | +0.232 | ±1 | pass |
| regression vs prototypes | inliers 1->2 | 70 | 105 | +35 | at least 70 (reference 70-446 per pair) | pass |
| regression vs prototypes | s 1->2 | 1 | 1.001 | +0.00135 | ±0.0025 (within 0.25 % of 1) | pass |
| regression vs prototypes | h residual 1->2 (px) | 1 | 0.3063 | -0.694 | at most 1 (reference 0.5-1.0 px) | pass |
| regression vs prototypes | theta residual 1->2 (px) | 2.7 | 1.752 | -0.948 | at most 2.7 (reference 2.2-2.7 px) | pass |
| regression vs prototypes | dtheta 2->3 (deg) | 97.36 | 97.75 | +0.386 | ±1 | pass |
| regression vs prototypes | inliers 2->3 | 70 | 433 | +363 | at least 70 (reference 70-446 per pair) | pass |
| regression vs prototypes | s 2->3 | 1 | 0.9962 | -0.00382 | ±0.0025 (within 0.25 % of 1) | **FAIL** |
| regression vs prototypes | h residual 2->3 (px) | 1 | 0.2194 | -0.781 | at most 1 (reference 0.5-1.0 px) | pass |
| regression vs prototypes | theta residual 2->3 (px) | 2.7 | 1.308 | -1.39 | at most 2.7 (reference 2.2-2.7 px) | pass |
| regression vs prototypes | dtheta 3->4 (deg) | 80.3 | 80.55 | +0.25 | ±1 | pass |
| regression vs prototypes | inliers 3->4 | 70 | 449 | +379 | at least 70 (reference 70-446 per pair) | pass |
| regression vs prototypes | s 3->4 | 1 | 1.001 | +0.00118 | ±0.0025 (within 0.25 % of 1) | pass |
| regression vs prototypes | h residual 3->4 (px) | 1 | 0.2748 | -0.725 | at most 1 (reference 0.5-1.0 px) | pass |
| regression vs prototypes | theta residual 3->4 (px) | 2.7 | 1.547 | -1.15 | at most 2.7 (reference 2.2-2.7 px) | pass |
| regression vs prototypes | dtheta 4->1 (deg) | 96.34 | 96.74 | +0.401 | ±1 | pass |
| regression vs prototypes | inliers 4->1 | 70 | 73 | +3 | at least 70 (reference 70-446 per pair) | pass |
| regression vs prototypes | s 4->1 | 1 | 1.002 | +0.00179 | ±0.0025 (within 0.25 % of 1) | pass |
| regression vs prototypes | h residual 4->1 (px) | 1 | 0.6843 | -0.316 | at most 1 (reference 0.5-1.0 px) | pass |
| regression vs prototypes | theta residual 4->1 (px) | 2.7 | 1.57 | -1.13 | at most 2.7 (reference 2.2-2.7 px) | pass |
| regression vs prototypes | max silhouette bow, plumb-line rows (px) | 0.7 | 0.7025 | +0.00246 | below 0.7 (target) | **FAIL** |
| regression vs prototypes | tilt view 1 (deg) | -2.07 | -2.015 | +0.0545 | ±1 | pass |
| regression vs prototypes | silhouette residual view 1 left (px) | 0.44 | 0.4284 | -0.0116 | ±1 | pass |
| regression vs prototypes | silhouette residual view 1 right (px) | 0.31 | 0.334 | +0.024 | ±1 | pass |
| regression vs prototypes | max silhouette bow view 1, re-found band (px) | 0.7 | 0.5325 | -0.167 | below 0.7 (target) | pass |
| regression vs prototypes | tilt view 2 (deg) | -3.48 | -3.403 | +0.0774 | ±1 | pass |
| regression vs prototypes | silhouette residual view 2 left (px) | 0.25 | 0.2437 | -0.00626 | ±1 | pass |
| regression vs prototypes | silhouette residual view 2 right (px) | 0.2 | 0.2062 | +0.00619 | ±1 | pass |
| regression vs prototypes | max silhouette bow view 2, re-found band (px) | 0.7 | 0.3209 | -0.379 | below 0.7 (target) | pass |
| regression vs prototypes | tilt view 3 (deg) | -2.26 | -2.198 | +0.0617 | ±1 | pass |
| regression vs prototypes | silhouette residual view 3 left (px) | 0.28 | 0.2591 | -0.0209 | ±1 | pass |
| regression vs prototypes | silhouette residual view 3 right (px) | 0.34 | 0.3423 | +0.00235 | ±1 | pass |
| regression vs prototypes | max silhouette bow view 3, re-found band (px) | 0.7 | 0.9727 | +0.273 | below 0.7 (target) | **FAIL** |
| regression vs prototypes | tilt view 4 (deg) | -3.06 | -2.93 | +0.13 | ±1 | pass |
| regression vs prototypes | silhouette residual view 4 left (px) | 0.3 | 0.3036 | +0.00364 | ±1 | pass |
| regression vs prototypes | silhouette residual view 4 right (px) | 0.35 | 0.3363 | -0.0137 | ±1 | pass |
| regression vs prototypes | max silhouette bow view 4, re-found band (px) | 0.7 | 0.6381 | -0.0619 | below 0.7 (target) | pass |
| p1 start view rotated (2,3,4,1) | f (px) | 2530 | 2530 | +0 | ±12.65 (+-0.5%) | pass |
| p1 start view rotated (2,3,4,1) | dtheta 1->2 (deg) | 97.75 | 97.75 | +0 | ±0.1 (unperturbed 2->3) | pass |
| p1 start view rotated (2,3,4,1) | dtheta 2->3 (deg) | 80.55 | 80.55 | +0 | ±0.1 (unperturbed 3->4) | pass |
| p1 start view rotated (2,3,4,1) | dtheta 3->4 (deg) | 96.74 | 96.74 | +0 | ±0.1 (unperturbed 4->1) | pass |
| p1 start view rotated (2,3,4,1) | dtheta 4->1 (deg) | 84.99 | 84.99 | +0 | ±0.1 (unperturbed 1->2) | pass |
| p1 start view rotated (2,3,4,1) | tilt view 1 (deg) | -3.403 | -3.403 | +0 | ±0.1 (unperturbed view 2) | pass |
| p1 start view rotated (2,3,4,1) | tilt view 2 (deg) | -2.198 | -2.198 | +0 | ±0.1 (unperturbed view 3) | pass |
| p1 start view rotated (2,3,4,1) | tilt view 3 (deg) | -2.93 | -2.93 | +0 | ±0.1 (unperturbed view 4) | pass |
| p1 start view rotated (2,3,4,1) | tilt view 4 (deg) | -2.015 | -2.015 | +0 | ±0.1 (unperturbed view 1) | pass |
| p1 start view rotated (2,3,4,1) | label NCC (luminance) | 1 | 0.9937 | -0.00628 | ±0.01 (NCC >= 0.99, theta-roll, scale and h range registered) | pass |
| p1 start view rotated (2,3,4,1) | label rows shared with the unperturbed label | 1 | 1 | +0 | - | info: reported only |
| p1 start view rotated (2,3,4,1) | warnings beyond the unperturbed run's | 0 | 0 | +0 | ±0 (none) | pass |
| p2 order reversed (4,3,2,1) | f (px) | 2530 | 2533 | +3.27 | ±12.65 (+-0.5%) | pass |
| p2 order reversed (4,3,2,1) | dtheta 1->2 (deg) | -80.55 | -80.55 | -0.00284 | ±0.1 (unperturbed 3->4, reversed) | pass |
| p2 order reversed (4,3,2,1) | dtheta 2->3 (deg) | -97.75 | -97.77 | -0.0228 | ±0.1 (unperturbed 2->3, reversed) | pass |
| p2 order reversed (4,3,2,1) | dtheta 3->4 (deg) | -84.99 | -84.98 | +0.0122 | ±0.1 (unperturbed 1->2, reversed) | pass |
| p2 order reversed (4,3,2,1) | dtheta 4->1 (deg) | -96.74 | -96.71 | +0.0268 | ±0.1 (unperturbed 4->1, reversed) | pass |
| p2 order reversed (4,3,2,1) | tilt view 1 (deg) | -2.93 | -2.948 | -0.0181 | ±0.1 (unperturbed view 4) | pass |
| p2 order reversed (4,3,2,1) | tilt view 2 (deg) | -2.198 | -2.215 | -0.017 | ±0.1 (unperturbed view 3) | pass |
| p2 order reversed (4,3,2,1) | tilt view 3 (deg) | -3.403 | -3.421 | -0.0187 | ±0.1 (unperturbed view 2) | pass |
| p2 order reversed (4,3,2,1) | tilt view 4 (deg) | -2.015 | -2.032 | -0.0169 | ±0.1 (unperturbed view 1) | pass |
| p2 order reversed (4,3,2,1) | label NCC (luminance) | 1 | 0.993 | -0.00705 | ±0.01 (NCC >= 0.99, theta-roll, scale and h range registered) | pass |
| p2 order reversed (4,3,2,1) | label rows shared with the unperturbed label | 1 | 0.9987 | -0.0013 | - | info: reported only |
| p2 order reversed (4,3,2,1) | warnings beyond the unperturbed run's | 0 | 0 | +0 | ±0 (none) | pass |
| p3 per-view gains + cast | f (px) | 2530 | 2532 | +2.54 | ±12.65 (+-0.5%) | pass |
| p3 per-view gains + cast | dtheta 1->2 (deg) | 84.99 | 84.99 | -0.00524 | ±0.1 (unperturbed 1->2) | pass |
| p3 per-view gains + cast | dtheta 2->3 (deg) | 97.75 | 97.72 | -0.0214 | ±0.1 (unperturbed 2->3) | pass |
| p3 per-view gains + cast | dtheta 3->4 (deg) | 80.55 | 80.57 | +0.0193 | ±0.1 (unperturbed 3->4) | pass |
| p3 per-view gains + cast | dtheta 4->1 (deg) | 96.74 | 96.73 | -0.0148 | ±0.1 (unperturbed 4->1) | pass |
| p3 per-view gains + cast | tilt view 1 (deg) | -2.015 | -2.057 | -0.0411 | ±0.1 (unperturbed view 1) | pass |
| p3 per-view gains + cast | tilt view 2 (deg) | -3.403 | -3.373 | +0.0291 | ±0.1 (unperturbed view 2) | pass |
| p3 per-view gains + cast | tilt view 3 (deg) | -2.198 | -2.14 | +0.0582 | ±0.1 (unperturbed view 3) | pass |
| p3 per-view gains + cast | tilt view 4 (deg) | -2.93 | -2.947 | -0.0163 | ±0.1 (unperturbed view 4) | pass |
| p3 per-view gains + cast | label NCC (luminance) | 1 | 0.9972 | -0.00275 | ±0.01 (NCC >= 0.99, theta-roll, scale and h range registered) | pass |
| p3 per-view gains + cast | label rows shared with the unperturbed label | 1 | 0.9974 | -0.0026 | - | info: reported only |
| p3 per-view gains + cast | relative gains recovered (worst ratio) | 1 | 1.003 | +0.0029 | ±0.02 (+-2 %, worst at view 1 R) | pass |
| p3 per-view gains + cast | label mean dE00 | 0 | 1.464 | +1.46 | ±2 (<= 2) | pass |
| p3 per-view gains + cast | warnings beyond the unperturbed run's | 0 | 0 | +0 | ±0 (none) | pass |
| p4 hue rotated +60 deg | f (px) | 2530 | 2525 | -4.35 | ±12.65 (+-0.5%) | pass |
| p4 hue rotated +60 deg | dtheta 1->2 (deg) | 84.99 | 84.97 | -0.0193 | ±0.1 (unperturbed 1->2) | pass |
| p4 hue rotated +60 deg | dtheta 2->3 (deg) | 97.75 | 97.69 | -0.0605 | ±0.1 (unperturbed 2->3) | pass |
| p4 hue rotated +60 deg | dtheta 3->4 (deg) | 80.55 | 80.57 | +0.0155 | ±0.1 (unperturbed 3->4) | pass |
| p4 hue rotated +60 deg | dtheta 4->1 (deg) | 96.74 | 96.74 | +0.00365 | ±0.1 (unperturbed 4->1) | pass |
| p4 hue rotated +60 deg | tilt view 1 (deg) | -2.015 | -1.993 | +0.022 | ±0.1 (unperturbed view 1) | pass |
| p4 hue rotated +60 deg | tilt view 2 (deg) | -3.403 | -3.358 | +0.0441 | ±0.1 (unperturbed view 2) | pass |
| p4 hue rotated +60 deg | tilt view 3 (deg) | -2.198 | -2.188 | +0.00991 | ±0.1 (unperturbed view 3) | pass |
| p4 hue rotated +60 deg | tilt view 4 (deg) | -2.93 | -2.908 | +0.0227 | ±0.1 (unperturbed view 4) | pass |
| p4 hue rotated +60 deg | label NCC (luminance) | 1 | 0.9946 | -0.00539 | ±0.01 (NCC >= 0.99, theta-roll, scale and h range registered) | pass |
| p4 hue rotated +60 deg | label rows shared with the unperturbed label | 1 | 1 | +0 | - | info: reported only |
| p4 hue rotated +60 deg | warnings beyond the unperturbed run's | 0 | 0 | +0 | ±0 (none) | pass |
| p4 hue rotated +120 deg | f (px) | 2530 | 2528 | -1.81 | ±12.65 (+-0.5%) | pass |
| p4 hue rotated +120 deg | dtheta 1->2 (deg) | 84.99 | 84.98 | -0.0121 | ±0.1 (unperturbed 1->2) | pass |
| p4 hue rotated +120 deg | dtheta 2->3 (deg) | 97.75 | 97.75 | +0.000548 | ±0.1 (unperturbed 2->3) | pass |
| p4 hue rotated +120 deg | dtheta 3->4 (deg) | 80.55 | 80.53 | -0.0175 | ±0.1 (unperturbed 3->4) | pass |
| p4 hue rotated +120 deg | dtheta 4->1 (deg) | 96.74 | 96.77 | +0.0309 | ±0.1 (unperturbed 4->1) | pass |
| p4 hue rotated +120 deg | tilt view 1 (deg) | -2.015 | -2.012 | +0.00379 | ±0.1 (unperturbed view 1) | pass |
| p4 hue rotated +120 deg | tilt view 2 (deg) | -3.403 | -3.393 | +0.00953 | ±0.1 (unperturbed view 2) | pass |
| p4 hue rotated +120 deg | tilt view 3 (deg) | -2.198 | -2.136 | +0.0623 | ±0.1 (unperturbed view 3) | pass |
| p4 hue rotated +120 deg | tilt view 4 (deg) | -2.93 | -2.885 | +0.0452 | ±0.1 (unperturbed view 4) | pass |
| p4 hue rotated +120 deg | label NCC (luminance) | 1 | 0.9936 | -0.00638 | ±0.01 (NCC >= 0.99, theta-roll, scale and h range registered) | pass |
| p4 hue rotated +120 deg | label rows shared with the unperturbed label | 1 | 1 | +0 | - | info: reported only |
| p4 hue rotated +120 deg | warnings beyond the unperturbed run's | 0 | 0 | +0 | ±0 (none) | pass |
| p5 resized x0.5 | f (px) | 1265 | 1269 | +4.17 | ±25.3 (+-2.0%, unperturbed f x 0.5) | pass |
| p5 resized x0.5 | dtheta 1->2 (deg) | 84.99 | 84.99 | -0.00581 | ±0.5 (unperturbed 1->2) | pass |
| p5 resized x0.5 | dtheta 2->3 (deg) | 97.75 | 97.78 | +0.036 | ±0.5 (unperturbed 2->3) | pass |
| p5 resized x0.5 | dtheta 3->4 (deg) | 80.55 | 80.65 | +0.101 | ±0.5 (unperturbed 3->4) | pass |
| p5 resized x0.5 | dtheta 4->1 (deg) | 96.74 | 96.7 | -0.0375 | ±0.5 (unperturbed 4->1) | pass |
| p5 resized x0.5 | tilt view 1 (deg) | -2.015 | -1.943 | +0.0728 | ±0.3 (unperturbed view 1) | pass |
| p5 resized x0.5 | tilt view 2 (deg) | -3.403 | -3.503 | -0.101 | ±0.3 (unperturbed view 2) | pass |
| p5 resized x0.5 | tilt view 3 (deg) | -2.198 | -2.151 | +0.0478 | ±0.3 (unperturbed view 3) | pass |
| p5 resized x0.5 | tilt view 4 (deg) | -2.93 | -2.745 | +0.186 | ±0.3 (unperturbed view 4) | pass |
| p5 resized x0.5 | label NCC (luminance) | 1 | 0.9861 | -0.0139 | ±0.05 (NCC >= 0.95, theta-roll, scale and h range registered) | pass |
| p5 resized x0.5 | label rows shared with the unperturbed label | 1 | 1 | +0 | - | info: reported only |
| p5 resized x0.5 | warnings beyond the unperturbed run's | 0 | 0 | +0 | ±0 (none) | pass |
| p5 resized x0.75 | f (px) | 1897 | 1903 | +6.12 | ±37.94 (+-2.0%, unperturbed f x 0.75) | pass |
| p5 resized x0.75 | dtheta 1->2 (deg) | 84.99 | 85.02 | +0.0275 | ±0.5 (unperturbed 1->2) | pass |
| p5 resized x0.75 | dtheta 2->3 (deg) | 97.75 | 97.65 | -0.0917 | ±0.5 (unperturbed 2->3) | pass |
| p5 resized x0.75 | dtheta 3->4 (deg) | 80.55 | 80.68 | +0.129 | ±0.5 (unperturbed 3->4) | pass |
| p5 resized x0.75 | dtheta 4->1 (deg) | 96.74 | 96.62 | -0.125 | ±0.5 (unperturbed 4->1) | pass |
| p5 resized x0.75 | tilt view 1 (deg) | -2.015 | -2.06 | -0.0443 | ±0.3 (unperturbed view 1) | pass |
| p5 resized x0.75 | tilt view 2 (deg) | -3.403 | -3.322 | +0.0809 | ±0.3 (unperturbed view 2) | pass |
| p5 resized x0.75 | tilt view 3 (deg) | -2.198 | -2.258 | -0.0595 | ±0.3 (unperturbed view 3) | pass |
| p5 resized x0.75 | tilt view 4 (deg) | -2.93 | -2.885 | +0.0455 | ±0.3 (unperturbed view 4) | pass |
| p5 resized x0.75 | label NCC (luminance) | 1 | 0.9936 | -0.00637 | ±0.05 (NCC >= 0.95, theta-roll, scale and h range registered) | pass |
| p5 resized x0.75 | label rows shared with the unperturbed label | 1 | 0.9987 | -0.0013 | - | info: reported only |
| p5 resized x0.75 | warnings beyond the unperturbed run's | 0 | 0 | +0 | ±0 (none) | pass |
| p6 off-centre crop 15% of W | f (px) | 2530 | 2493 | -36.7 | ±126.5 (+-5.0%) | pass |
| p6 off-centre crop 15% of W | dtheta 1->2 (deg) | 84.99 | 84.96 | -0.027 | ±0.5 (unperturbed 1->2) | pass |
| p6 off-centre crop 15% of W | dtheta 2->3 (deg) | 97.75 | 97.9 | +0.15 | ±0.5 (unperturbed 2->3) | pass |
| p6 off-centre crop 15% of W | dtheta 3->4 (deg) | 80.55 | 80.33 | -0.223 | ±0.5 (unperturbed 3->4) | pass |
| p6 off-centre crop 15% of W | dtheta 4->1 (deg) | 96.74 | 96.82 | +0.0814 | ±0.5 (unperturbed 4->1) | pass |
| p6 off-centre crop 15% of W | tilt view 1 (deg) | -2.015 | -1.848 | +0.168 | ±0.5 (unperturbed view 1) | pass |
| p6 off-centre crop 15% of W | tilt view 2 (deg) | -3.403 | -3.65 | -0.248 | ±0.5 (unperturbed view 2) | pass |
| p6 off-centre crop 15% of W | tilt view 3 (deg) | -2.198 | -2.17 | +0.0279 | ±0.5 (unperturbed view 3) | pass |
| p6 off-centre crop 15% of W | tilt view 4 (deg) | -2.93 | -2.797 | +0.134 | ±0.5 (unperturbed view 4) | pass |
| p6 off-centre crop 15% of W | label NCC (luminance) | 1 | 0.9824 | -0.0176 | ±0.05 (NCC >= 0.95, theta-roll, scale and h range registered) | pass |
| p6 off-centre crop 15% of W | label rows shared with the unperturbed label | 1 | 0.9792 | -0.0208 | - | info: reported only |
| p6 off-centre crop 15% of W | warnings beyond the unperturbed run's | 0 | 0 | +0 | ±0 (none) | pass |
| p7 straight | f (px) | 2700 | 2709 | +8.7 | ±81 (+-3 %) | pass |
| p7 straight | dtheta 1->2 (deg) | 85 | 84.98 | -0.0245 | ±0.3 | pass |
| p7 straight | dtheta 2->3 (deg) | 97 | 97.02 | +0.0194 | ±0.3 | pass |
| p7 straight | dtheta 3->4 (deg) | 80 | 79.99 | -0.0073 | ±0.3 | pass |
| p7 straight | dtheta 4->1 (deg) | 98 | 98.01 | +0.0149 | ±0.3 | pass |
| p7 straight | tilt view 1 (deg) | -2.982 | -3.078 | -0.0959 | ±0.3 | pass |
| p7 straight | tilt view 2 (deg) | -2.995 | -2.927 | +0.0686 | ±0.3 | pass |
| p7 straight | tilt view 3 (deg) | -2.999 | -2.962 | +0.0368 | ±0.3 | pass |
| p7 straight | tilt view 4 (deg) | -2.987 | -2.936 | +0.0511 | ±0.3 | pass |
| p7 straight | tilt bias, mean error (deg) | 0 | 0.01516 | +0.0152 | - | info: reported only |
| p7 straight | warnings | 0 | 0 | +0 | - | info |
| p7 tapered 0.5 deg/side | f (px) | 2700 | 2680 | -20 | ±81 (+-3 %) | pass |
| p7 tapered 0.5 deg/side | dtheta 1->2 (deg) | 85 | 84.93 | -0.0706 | ±0.3 | pass |
| p7 tapered 0.5 deg/side | dtheta 2->3 (deg) | 97 | 96.94 | -0.0596 | ±0.3 | pass |
| p7 tapered 0.5 deg/side | dtheta 3->4 (deg) | 80 | 80 | -0.00299 | ±0.3 | pass |
| p7 tapered 0.5 deg/side | dtheta 4->1 (deg) | 98 | 98.02 | +0.0202 | ±0.3 | pass |
| p7 tapered 0.5 deg/side | tilt view 1 (deg) | -2.982 | -3.052 | -0.0704 | ±0.5 | pass |
| p7 tapered 0.5 deg/side | tilt view 2 (deg) | -2.995 | -2.813 | +0.182 | ±0.5 | pass |
| p7 tapered 0.5 deg/side | tilt view 3 (deg) | -2.999 | -3.102 | -0.103 | ±0.5 | pass |
| p7 tapered 0.5 deg/side | tilt view 4 (deg) | -2.987 | -3.053 | -0.0657 | ±0.5 | pass |
| p7 tapered 0.5 deg/side | tilt bias, mean error (deg) | 0 | -0.0143 | -0.0143 | - | info: reported only |
| p7 tapered 0.5 deg/side | warnings | 0 | 0 | +0 | - | info |
