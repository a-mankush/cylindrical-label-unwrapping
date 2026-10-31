"""The pipeline's one external seam.

    run(images, *, debug=False, baseline=False) -> Result

Takes the 4 views in order, already decoded (BGR uint8). Does no file I/O and prints nothing:
warnings come back as data on the Result, and errors are raised as PipelineError.

Data flow: images -> Locate -> Solve Geometry (uses Unroll + Camera Model) -> Unroll each view on
the label grid -> Composite -> Score -> Result.
"""
from dataclasses import dataclass, field
import json
import math

import cv2
import numpy as np

from . import config
from .camera import project
from .composite import Composite, Method, composite
from .errors import PipelineError, Warning
from .geometry import Geometry, solve_geometry
from .locate import Located, locate
from .score import Metrics, score
from .unroll import unroll


BASELINE_METRICS = ("step_ratio", "hfi_ssim")      # what the baseline variant is scored on


@dataclass
class Result:
    label: np.ndarray
    located: Located
    geometry: Geometry
    composite: Composite
    metrics: Metrics
    warnings: list[Warning] = field(default_factory=list)
    baseline_label: np.ndarray | None = None
    baseline_metrics: Metrics | None = None
    debug: dict[str, np.ndarray] = field(default_factory=dict)   # figure name -> BGR image

    def report(self) -> dict:
        """Every estimated quantity, metric and warning, as plain JSON-ready data."""
        geometry = self.geometry
        plumb = self.located.plumb_line
        views = []
        for i, sil in enumerate(self.located.silhouettes):
            pose = geometry.poses[i]
            alpha, beta = geometry.height_maps[i]
            views.append(dict(
                view=i + 1,
                silhouette=dict(left=dict(a=sil.left.a, b=sil.left.b), right=dict(a=sil.right.a, b=sil.right.b),
                                band=list(sil.band), residual_px=list(sil.residual_px), bow_px=list(sil.bow_px),
                                half_width_px=sil.half_width),
                distance_radii=pose.d,
                tilt_deg=math.degrees(pose.tilt),
                placement_deg=math.degrees(geometry.placements[i]),
                height_map=dict(alpha=alpha, beta=beta),
                print_line_bow_px=geometry.line_bow_px[i],
                label_rows_on_axis=geometry.label_rows_on_axis(i),
            ))
        pairs = [dict(**{"from": p.a + 1, "to": p.b + 1}, dtheta_deg=math.degrees(p.dtheta), dh_radii=p.dh, s=p.s,
                      inliers=p.inliers, matches=p.matches, residual_theta_px=p.residual_theta_px,
                      residual_h_px=p.residual_h_px) for p in geometry.pairs]
        report = dict(
            views=views,
            distortion=dict(k=self.located.k,
                            silhouette_rms_px_before=plumb.rms_px[0], silhouette_rms_px_after=plumb.rms_px[1],
                            silhouette_bow_px_before=plumb.bow_px[0], silhouette_bow_px_after=plumb.bow_px[1]),
            geometry=dict(
                f_px=geometry.f, k=self.located.k, tilt_correction_deg=math.degrees(geometry.tilt_correction),
                direction=geometry.direction, topology=geometry.topology, h_range_radii=list(geometry.h_range),
                h_range_source=geometry.h_range_source,
                px_per_radian=geometry.px_per_radian,
                loop_sum_deg=sum(p["dtheta_deg"] for p in pairs), pairs=pairs,
            ),
            label=dict(method=self.composite.method, width_px=int(self.label.shape[1]),
                       height_px=int(self.label.shape[0])),
            photometric=self._photometric(),
            metrics=dict(seams=[m.as_dict() for m in self.metrics.seams]),
            warnings=[dict(stage=w.stage, message=w.message, value=w.value) for w in self.warnings],
        )
        if self.baseline_metrics is not None:
            report["baseline_metrics"] = dict(seams=[m.as_dict(*BASELINE_METRICS)
                                                     for m in self.baseline_metrics.seams])
        return report

    def _photometric(self) -> dict:
        comp = self.composite

        def bgr(v):
            return None if v is None else dict(b=float(v[0]), g=float(v[1]), r=float(v[2]))
        return dict(
            gains=[dict(view=i + 1, **bgr(gain)) for i, gain in enumerate(comp.gains)],
            loop_product=bgr(comp.loop_product),
            corridor_delta_e00=comp.delta_e,
            wb_gains=bgr(comp.wb_gains),
        )

    def to_json(self) -> str:
        return json.dumps(self.report(), indent=2, default=_json_default)

    def to_text(self) -> str:
        report = self.report()
        geometry, distortion = report["geometry"], report["distortion"]
        lines = [
            "Bottle unroll report",
            "",
            f"Topology: {geometry['topology']}   direction: {geometry['direction']}   "
            f"label {report['label']['width_px']} x {report['label']['height_px']} px "
            f"({report['label']['method']} composite)",
            f"Focal length f = {geometry['f_px']:.1f} px   distortion k = {geometry['k']:+.4f}   "
            f"tilt correction = {geometry['tilt_correction_deg']:+.2f} deg",
            f"Distortion (division model, plumb-line): k = {distortion['k']:+.4f}   silhouette RMS "
            f"{distortion['silhouette_rms_px_before']:.2f} -> {distortion['silhouette_rms_px_after']:.2f} px   "
            f"max bow {max(map(abs, distortion['silhouette_bow_px_before'])):.2f} -> "
            f"{max(map(abs, distortion['silhouette_bow_px_after'])):.2f} px",
            f"Label h range = [{geometry['h_range_radii'][0]:+.4f}, {geometry['h_range_radii'][1]:+.4f}] radii "
            f"(from {geometry['h_range_source']})   sampling = {geometry['px_per_radian']:.1f} px per radian",
            "Placement (cut at view 1's centre): " + "   ".join(
                f"view {v['view']} at {v['placement_deg']:.2f} deg" for v in report["views"]),
            "",
            "Views:",
        ]
        for v in report["views"]:
            sil = v["silhouette"]
            lines.append(f"  view {v['view']}: silhouettes x = {sil['left']['a']:+.4f}*y + {sil['left']['b']:.1f} | "
                         f"x = {sil['right']['a']:+.4f}*y + {sil['right']['b']:.1f}   "
                         f"band rows {sil['band'][0]}-{sil['band'][1]}   "
                         f"residual {sil['residual_px'][0]:.2f}/{sil['residual_px'][1]:.2f} px   "
                         f"bow {sil['bow_px'][0]:+.2f}/{sil['bow_px'][1]:+.2f} px   "
                         f"d = {v['distance_radii']:.2f} r   tilt {v['tilt_deg']:+.2f} deg   "
                         f"print-line bow {v['print_line_bow_px']:+.2f} px   "
                         f"placed at {v['placement_deg']:.2f} deg   label rows on the axis "
                         f"{v['label_rows_on_axis'][0]:.0f}-{v['label_rows_on_axis'][1]:.0f}")
        lines += ["", "Pairs (theta_b = theta_a - dtheta, h_b = s*h_a + dh):"]
        for p in geometry["pairs"]:
            lines.append(f"  {p['from']}->{p['to']}: dtheta {p['dtheta_deg']:.2f} deg   dh {p['dh_radii']:+.4f} r   "
                         f"s {p['s']:.4f}   inliers {p['inliers']}/{p['matches']}   residual theta/h "
                         f"{p['residual_theta_px']:.2f}/{p['residual_h_px']:.2f} px")
        lines.append(f"  loop sum of dtheta = {geometry['loop_sum_deg']:.2f} deg")
        photometric = report["photometric"]
        lines += ["", "Photometric (linear light, B/G/R):"]
        lines += [f"  gains view {gain['view']}: {gain['b']:.4f} / {gain['g']:.4f} / {gain['r']:.4f}"
                  for gain in photometric["gains"]]
        loop = photometric["loop_product"]
        lines.append("  gain loop product (corridor ratios around the loop): " + (
            "n/a (open strip)" if loop is None else f"{loop['b']:.4f} / {loop['g']:.4f} / {loop['r']:.4f}"))
        lines += [f"  corridor dE00 {d['seam']}: {d['before']:.2f} before gains -> {d['after']:.2f} after"
                  for d in photometric["corridor_delta_e00"]]
        wb = photometric["wb_gains"]
        lines.append(f"  white balance gains (Shades-of-Gray p = {config.SHADES_OF_GRAY_P}): "
                     f"{wb['b']:.4f} / {wb['g']:.4f} / {wb['r']:.4f}")
        lines += ["", "Metrics:"] + _metric_lines(report["metrics"]["seams"])
        if "baseline_metrics" in report:
            lines += ["", "Baseline metrics (feather):"] + _metric_lines(report["baseline_metrics"]["seams"])
        lines += ["", f"Warnings ({len(self.warnings)}):"] + [f"  {w}" for w in self.warnings]
        return "\n".join(lines) + "\n"


def _metric_lines(seams: list[dict]) -> list[str]:
    return ["  seam " + m["seam"] + ": " + "   ".join(f"{name} {value:.4f}" for name, value in m.items()
                                                     if name != "seam") for m in seams]


def run(images: list[np.ndarray], *, debug: bool = False, baseline: bool = False) -> Result:
    if len(images) != 4:
        raise PipelineError("input", None, len(images), "exactly 4 views are required (A1)")
    located = locate(images)
    try:
        geometry = solve_geometry(located)
    except PipelineError as err:
        raise err.after(located.warnings) from None
    layers = [unroll(view, pose, *geometry.view_coords(k))
              for k, (view, pose) in enumerate(zip(located.views, geometry.poses))]
    comp = composite(layers, geometry, Method.CHOSEN)
    metrics = score(comp, layers, geometry)
    result = Result(label=comp.label, located=located, geometry=geometry, composite=comp, metrics=metrics,
                    warnings=located.warnings + geometry.warnings + comp.warnings)
    if baseline:
        base = composite(layers, geometry, Method.BASELINE)
        result.baseline_label = base.label
        result.baseline_metrics = score(base, layers, geometry)
    if debug:
        result.debug = _debug_figures(located, geometry) | _composite_figures(comp)
    return result


def _debug_figures(located: Located, geometry: Geometry) -> dict[str, np.ndarray]:
    figures = {}
    for i, (view, sil) in enumerate(zip(located.views, located.silhouettes)):
        figures[f"undistorted_view{i + 1}"] = view
        o = view.copy()
        thick = max(2, view.shape[1] // 800)
        y0, y1 = sil.band
        for line in (sil.left, sil.right):
            cv2.line(o, (round(line.x(y0)), y0), (round(line.x(y1)), y1), (0, 255, 255), thick)
        for y in (y0, y1):
            cv2.line(o, (round(sil.left.x(y)) - 30, y), (round(sil.right.x(y)) + 30, y), (0, 255, 255), thick)
        figures[f"silhouettes_view{i + 1}"] = o
        figures[f"label_rows_view{i + 1}"] = _label_rows_figure(view, geometry, i)
    step = 1.0 / geometry.px_per_radian
    theta = np.arange(-config.USABLE_THETA, config.USABLE_THETA, step)
    _, h = geometry.label_grid()
    for i, (view, pose) in enumerate(zip(located.views, geometry.poses)):
        alpha, beta = geometry.height_maps[i]
        figures[f"unrolled_view{i + 1}"] = unroll(view, pose, theta[None, :], ((h - beta) / alpha)[:, None])
    for pair in geometry.pairs:
        figures[f"pair_matches_{pair.a + 1}_{pair.b + 1}"] = _pair_matches_figure(geometry.aligned_views, pair)
    return figures


def _composite_figures(comp: Composite) -> dict[str, np.ndarray]:
    """The label before blending (hard seam masks) and after, and the seam paths drawn over the overlaps
    (overlap tinted blue, its middle-half corridor orange, the seam red)."""
    seams = comp.hard_cut.copy()
    width = seams.shape[1]
    tint = seams.copy()
    for s in comp.seams:
        for (first, last), colour in ((s.overlap, (255, 128, 0)), (s.corridor, (0, 160, 255))):
            tint[:, (first + np.arange((last - first) % width + 1)) % width] = colour
    seams = cv2.addWeighted(seams, 0.8, tint, 0.2, 0)
    rows = np.arange(seams.shape[0])
    for s in comp.seams:
        seams[rows, s.columns % width] = (0, 0, 255)
    return {"label_before_blend": comp.hard_cut, "label_after_blend": comp.label, "seam_paths": seams}


def _label_rows_figure(view: np.ndarray, geometry: Geometry, k: int) -> np.ndarray:
    """The view with the label's top and bottom rows drawn across the visible surface: the h range acceptance check."""
    o = view.copy()
    pose, (alpha, beta) = geometry.poses[k], geometry.height_maps[k]
    theta = np.linspace(-pose.visible_half_angle, pose.visible_half_angle, 200)
    for h in geometry.h_range:
        u, v = project(pose, theta, np.full_like(theta, (h - beta) / alpha))
        cv2.polylines(o, [np.int32(np.stack([u, v], 1))], False, (255, 0, 255), max(2, view.shape[1] // 800),
                      cv2.LINE_AA)
    return o


def _pair_matches_figure(aligned_views: list[np.ndarray], pair) -> np.ndarray:
    """The two unrolled views the pair was aligned on, side by side, with a line per RANSAC inlier."""
    left, right = aligned_views[pair.a], aligned_views[pair.b]
    rows = max(left.shape[0], right.shape[0])
    canvas = np.zeros((rows, left.shape[1] + right.shape[1], 3), np.uint8)
    canvas[:left.shape[0], :left.shape[1]] = left
    canvas[:right.shape[0], left.shape[1]:] = right
    for (xa, ya), (xb, yb) in zip(pair.points_a, pair.points_b):
        a, b = (round(xa), round(ya)), (round(xb) + left.shape[1], round(yb))
        cv2.line(canvas, a, b, (0, 255, 0), 1, cv2.LINE_AA)
        cv2.circle(canvas, a, 3, (0, 0, 255), -1)
        cv2.circle(canvas, b, 3, (0, 0, 255), -1)
    label = (f"{pair.a + 1}->{pair.b + 1}: dtheta {math.degrees(pair.dtheta):.2f} deg  s {pair.s:.4f}  "
             f"inliers {pair.inliers}/{pair.matches}")
    cv2.putText(canvas, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
    return canvas


def _json_default(x):
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    return str(x)
