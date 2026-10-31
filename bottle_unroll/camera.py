"""Camera model: a pinhole camera looking at a right circular cylinder (ADR 0001). Pure maths.

Conventions, shared by Locate, Unroll and the synthetic renderer so they cannot drift apart:
  - pixels (u, v): u to the right, v down; principal point at the image centre (A10)
  - the bottle's radius is the unit of length (each view is normalised by its silhouette half-width,
    so camera distance cancels out, A12)
  - theta: angle around the axis, 0 facing the camera, growing to image right
  - h: height along the axis, growing down the image like rows

Pose from the silhouettes. Each silhouette line l back-projects to a plane tangent to the cylinder,
with normal n = K^T l. Then
  axis direction    a = n_L x n_R                 (the axis' vanishing point)
  towards the axis  b = unit, b perpendicular to a, on the bisector of the two tangent planes
  rho = r/d = n.b   (sine of the half-angle between the tangent planes), r = 1
  surface point     P(theta, h) = d*b + h*a + sin(theta)*e - cos(theta)*b,  e = a x b
  pixel             (u, v) = (f*Px/Pz + cx, f*Py/Pz + cy)
With a = (0,1,0), b = (0,0,1) this is the ADR's u = cx + f sin(theta)/(d - cos(theta)), v = cy + f h/(d - cos(theta)).

Lens distortion: one radial coefficient k of the division model, centred at the
image centre c, with r normalised by the half-diagonal R = |c|:
  undistort   p_u = c + (p_d - c) / (1 + k*r_d^2),   r_d = |p_d - c| / R      (k < 0: barrel)
  distort     r_u = r_d / (1 + k*r_d^2)  solved for r_d:  r_d = (1 - sqrt(1 - 4*k*r_u^2)) / (2*k*r_u)
The pinhole model above holds in undistorted pixels.
"""
from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class CylinderPose:
    """One view's cylinder in camera coordinates (unit radius)."""

    a: np.ndarray      # axis direction (h grows along it)
    b: np.ndarray      # from the camera towards the axis' closest point, perpendicular to a
    e: np.ndarray      # a x b: theta grows along it
    d: float           # distance from the camera centre to the axis, in radii
    f: float
    cx: float
    cy: float

    @property
    def visible_half_angle(self) -> float:
        """theta of the silhouette (the grazing ray): cos(theta) = r/d."""
        return float(np.arccos(1.0 / self.d))

    @property
    def tilt(self) -> float:
        """The axis' tilt towards the camera, arcsin(-a_z) in radians: a camera looking down reads negative."""
        return math.asin(-float(self.a[2]))


def pose_from_silhouette(left, right, mid_row: float, f: float, width: int, height: int,
                         tilt_correction: float = 0.0) -> CylinderPose:
    """Pose of the cylinder from its two silhouette lines x = a*y + b (left, right).

    tilt_correction (radians) rotates the axis about e: a shared correction for the silhouettes'
    biased tilt (ADR 0001), solved later from loop closure and zero height drift. The corrected axis no
    longer fits both silhouette lines exactly (on a slightly tapered body they converge, which is what
    biased the tilt), so the distance is then re-read from the silhouettes' width at the middle row:
    the unit radius is the body's radius there, the view's own normalisation (A12).
    """
    cx, cy = width / 2, height / 2
    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1.0]])
    n_left = K.T @ np.array([1.0, -left.a, -left.b])
    n_right = K.T @ np.array([1.0, -right.a, -right.b])
    n_left /= np.linalg.norm(n_left)
    n_right /= np.linalg.norm(n_right)
    x_mid = (left.x(mid_row) + right.x(mid_row)) / 2
    towards = np.linalg.solve(K, [x_mid, mid_row, 1.0])
    towards /= np.linalg.norm(towards)
    if n_left @ towards < 0:
        n_left = -n_left
    if n_right @ towards < 0:
        n_right = -n_right
    a = np.cross(n_left, n_right)
    a /= np.linalg.norm(a)
    if a[1] < 0:                    # h grows down the image, like rows
        a = -a
    b = np.cross(a, n_left - n_right)
    b /= np.linalg.norm(b)
    if b @ towards < 0:
        b = -b
    rho = float(n_left @ b)
    e = np.cross(a, b)
    if e[0] < 0:                    # theta grows to image right
        e = -e
    if tilt_correction:
        a, b = _rotate(a, e, tilt_correction), _rotate(b, e, tilt_correction)
        half_width = (right.x(mid_row) - left.x(mid_row)) / 2
        rho = _rho_from_width(b, e, half_width / f, (mid_row - cy) / f)
    return CylinderPose(a=a, b=b, e=e, d=1.0 / rho, f=f, cx=cx, cy=cy)


def _rho_from_width(b: np.ndarray, e: np.ndarray, w: float, y: float) -> float:
    """rho = r/d of the cylinder with axis frame (b, e) whose silhouettes are 2w apart at normalised row y.

    The tangent planes through the camera centre have normals n = rho*b +- sqrt(1 - rho^2)*e. On the
    normalised image row y, plane n meets x = -(n_y*y + n_z)/n_x. With t = rho/sqrt(1 - rho^2),
    B = b_y*y + b_z and E = e_y*y + e_z, the two silhouettes are 2t|B*e_x - E*b_x| / (e_x^2 - t^2*b_x^2)
    apart. Setting that to 2w gives w*b_x^2*t^2 + K*t - w*e_x^2 = 0 with K = |B*e_x - E*b_x|, whose
    positive root, written in its cancellation-free form, is t below.
    """
    k = abs((b[1] * y + b[2]) * e[0] - (e[1] * y + e[2]) * b[0])
    t = 2 * w * e[0] ** 2 / (k + np.sqrt(k * k + 4 * w * w * b[0] ** 2 * e[0] ** 2))
    return float(t / np.sqrt(1 + t * t))


def project(pose: CylinderPose, theta, h):
    """Forward map (theta, h) -> (u, v) for a point on the cylinder's surface."""
    theta, h = np.asarray(theta, float), np.asarray(h, float)
    P = [pose.d * pose.b[i] + h * pose.a[i] + np.sin(theta) * pose.e[i] - np.cos(theta) * pose.b[i] for i in range(3)]
    return pose.f * P[0] / P[2] + pose.cx, pose.f * P[1] / P[2] + pose.cy


def pixel_to_cylinder(pose: CylinderPose, u, v):
    """Inverse map: the ray through (u, v) hits the cylinder's front surface. Returns (theta, h)."""
    u, v = np.asarray(u, float), np.asarray(v, float)
    q = np.stack([(u - pose.cx) / pose.f, (v - pose.cy) / pose.f, np.ones_like(u)])
    qe, qa, qb = (np.tensordot(axis, q, 1) for axis in (pose.e, pose.a, pose.b))
    # |t*q - d*b|^2 restricted to the plane perpendicular to a equals 1
    A = qe ** 2 + qb ** 2
    B = -2 * pose.d * qb
    C = pose.d ** 2 - 1
    t = (-B - np.sqrt(np.maximum(B * B - 4 * A * C, 0))) / (2 * A)
    return np.arctan2(t * qe, pose.d - t * qb), t * qa


def _rotate(v: np.ndarray, axis: np.ndarray, angle: float) -> np.ndarray:
    """Rodrigues rotation of v about a unit axis."""
    return v * np.cos(angle) + np.cross(axis, v) * np.sin(angle) + axis * (axis @ v) * (1 - np.cos(angle))


def undistort_points(x, y, k: float, width: int, height: int):
    """Division model: distorted pixels (x, y) -> undistorted pixels."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    cx, cy, R = width / 2, height / 2, np.hypot(width / 2, height / 2)
    scale = 1.0 / (1.0 + k * ((x - cx) ** 2 + (y - cy) ** 2) / R ** 2)
    return cx + (x - cx) * scale, cy + (y - cy) * scale


def distort_points(x, y, k: float, width: int, height: int):
    """Inverse of undistort_points: undistorted pixels -> distorted pixels (NaN where there is no preimage)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    cx, cy, R = width / 2, height / 2, np.hypot(width / 2, height / 2)
    r_u = np.hypot(x - cx, y - cy) / R
    disc = 1.0 - 4.0 * k * r_u ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        # r_d / r_u = (1 - sqrt(disc)) / (2 k r_u^2) = 2 / (1 + sqrt(disc)), stable as k -> 0 and r_u -> 0
        scale = np.where(disc >= 0, 2.0 / (1.0 + np.sqrt(np.maximum(disc, 0))), np.nan)
    return cx + (x - cx) * scale, cy + (y - cy) * scale
