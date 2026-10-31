"""Synthetic textured cylinder at known poses: P7's exact ground truth (moved over from the prototype).

    truth = scene(taper_deg=0.0, scale=1.0)      # cheap: texture, poses, ground truth
    views = [render_view(truth, i, background) for i in range(4)]
    views, truth = render(taper_deg, background, scale)

Scene (unit: the label radius r = 1). The world axis is +y, pointing down so h grows down like image
rows, with its origin on the axis at the label's top edge. A surface point at world angle theta_w and
height h is (r(h) sin theta_w, h, -r(h) cos theta_w), with r(h) = 1 - tan(taper) (h - h_mid). That is
straight for taper 0, and narrower toward the bottom otherwise. View i's camera sits at azimuth phi_i,
distance D_i from the axis. It is pitched down by PITCH and yawed in place so the bottle is off-centre.
It is a pinhole camera with no distortion. Rendering is 2x supersampled ray casting of the lid, the body's
top annulus and the body wall.

Ground truth is stated in the pipeline's camera model (bottle_unroll.camera), so the two cannot drift
apart in their conventions. View i's true pose is a CylinderPose (a, b, e, d, f, cx, cy) in camera
coordinates, and the camera model's (theta, h) relate to the scene by
    theta_w = theta + azimuth_i        h_label = h + h_offset_i
The ray caster works in each pose's own frame (e, a, b), and pixels follow the camera model's
convention (u, v) = pixel index with centres at integers, principal point (W/2, H/2). The true Δθ
for pair i->i+1 is phi_{i+1} - phi_i, the model's theta_b = theta_a - Δθ.
"""
from dataclasses import dataclass
import math

import cv2
import numpy as np

from bottle_unroll.camera import CylinderPose

# ---------------------------------------------------------------- scene constants
WIDTH, HEIGHT = 2448, 2048                      # full-scale image size, like the sample
F = 2700.0                                      # px at full scale (the sample's loop-closure estimate)
PITCH = math.radians(3.0)                       # look-down
AZIMUTH = np.radians([0.0, 85.0, 182.0, 262.0]) # Δθ = 85, 97, 80, 98 deg: uneven, like the sample
DISTANCE = np.array([7.7, 7.4, 8.0, 7.85])      # camera distance / r
YAW_PX = np.array([300.0, -150.0, 80.0, -250.0])  # wanted horizontal axis offset at full scale (px)
AIM_DH = np.array([0.0, 0.03, -0.03, 0.015])    # aim-height jitter (radii)
LABEL_H = 1.3                                   # label height / r
TEXTURE_PX = 700.0                              # texture px per radian and per radius
SUPERSAMPLE = 2
SEED = 12
LID = (-0.32, -0.06, 0.97)                      # lid y range and radius; magenta like the sample's lid
BODY = (-0.06, 1.65)                            # body y range; the label is [0, LABEL_H] within it
LIGHT = np.array([0.5, -0.6, -0.62]) / np.linalg.norm([0.5, -0.6, -0.62])   # fixed world light (Lambert)
BACKGROUNDS = ("sample", "busy")

LID_BGR = (200, 40, 200)
PLAIN_BODY_BGR = (225, 228, 230)
ANNULUS_BGR = (235, 235, 235)


@dataclass(frozen=True)
class ViewTruth:
    pose: CylinderPose      # the true pose in the camera model's conventions
    azimuth: float          # radians: theta_w = theta + azimuth
    h_offset: float         # radii: h_label = h + h_offset
    tilt_deg: float         # the axis' tilt, arcsin(-a_z): look-down is negative

    @property
    def axis_offset_frac_w(self) -> float:
        """Where the axis crosses the centre row, as a signed fraction of W from the centre."""
        return float(self.pose.f * self.pose.b[0] / self.pose.b[2]) / (2 * self.pose.cx)


@dataclass(frozen=True)
class GroundTruth:
    width: int
    height: int
    f: float
    taper_deg: float
    pitch_deg: float
    label_h: float                      # label rows are h_label in [0, label_h]
    texture: np.ndarray                 # the label, 2*pi*S wide (periodic in theta_w), label_h*S tall
    texture_px_per_unit: float          # S: texture px per radian and per radius
    views: tuple[ViewTruth, ...]
    delta_theta_deg: tuple[float, ...]  # pairs 1->2, 2->3, 3->4, 4->1


def scene(taper_deg: float = 0.0, scale: float = 1.0, seed: int = SEED) -> GroundTruth:
    """The scene's ground truth and texture, without rendering. scale resizes the image and f together."""
    width, height = round(WIDTH * scale), round(HEIGHT * scale)
    f = F * scale
    views = tuple(_view_truth(i, f, width, height, scale) for i in range(4))
    dtheta = tuple(float(np.degrees(np.mod(AZIMUTH[(i + 1) % 4] - AZIMUTH[i], 2 * np.pi))) for i in range(4))
    return GroundTruth(width=width, height=height, f=f, taper_deg=taper_deg, pitch_deg=math.degrees(PITCH),
                       label_h=LABEL_H, texture=make_texture(seed), texture_px_per_unit=TEXTURE_PX,
                       views=views, delta_theta_deg=dtheta)


def render(taper_deg: float = 0.0, background: str = "sample", scale: float = 1.0,
           seed: int = SEED) -> tuple[list[np.ndarray], GroundTruth]:
    """The 4 views (BGR uint8, in memory) and their ground truth. Deterministic for a given seed."""
    truth = scene(taper_deg, scale, seed)
    return [render_view(truth, i, background, seed) for i in range(4)], truth


def render_view(truth: GroundTruth, i: int, background: str = "sample", seed: int = SEED) -> np.ndarray:
    """View i (0-based). 'sample' background is dark, low-contrast and greenish like the real rig;
    'busy' is a bright colour field with boxes (magenta among them), a stress case for Locate."""
    if background not in BACKGROUNDS:
        raise ValueError(f"background must be one of {BACKGROUNDS}")
    vt, ss = truth.views[i], SUPERSAMPLE
    pose = vt.pose
    rng = np.random.default_rng([seed, i])
    out = _background(background, truth.width * ss, truth.height * ss, rng)
    tex = np.concatenate([truth.texture, truth.texture[:, :2]], axis=1).astype(np.float32)   # wrap padding
    k = math.tan(math.radians(truth.taper_deg))
    origin = np.array([0.0, vt.h_offset, -pose.d])      # camera centre in the pose frame (e, a, b), y = h_label
    # supersample centres, in output pixel units with centres at integers
    us = (np.arange(truth.width * ss) + 0.5) / ss - 0.5
    for r0 in range(0, truth.height * ss, 128):
        vs = (np.arange(r0, min(r0 + 128, truth.height * ss)) + 0.5) / ss - 0.5
        uu, vv = np.meshgrid(us, vs)
        q = np.stack([(uu.ravel() - pose.cx) / pose.f, (vv.ravel() - pose.cy) / pose.f, np.ones(uu.size)])
        q = np.stack([pose.e @ q, pose.a @ q, pose.b @ q])
        surface, p = _ray_hits(origin, q, k)
        theta_w = np.mod(np.arctan2(p[0], -p[2]) + vt.azimuth, 2 * np.pi)
        h = p[1]
        colour = np.zeros((uu.size, 3), np.float32)
        on_label = (surface == 4) & (h >= 0) & (h < truth.label_h)
        if on_label.any():
            colour[on_label] = _bilinear(tex, theta_w[on_label] * truth.texture_px_per_unit,
                                         h[on_label] * truth.texture_px_per_unit)
        colour[(surface == 4) & ~on_label] = PLAIN_BODY_BGR
        colour[surface == 3] = ANNULUS_BGR
        colour[(surface == 1) | (surface == 2)] = LID_BGR
        normal = np.stack([np.sin(theta_w), np.zeros_like(h), -np.cos(theta_w)])   # world normal of the walls
        normal[:, (surface == 2) | (surface == 3)] = [[0.0], [-1.0], [0.0]]
        colour *= (0.78 + 0.22 * np.clip(LIGHT @ normal, 0, 1))[:, None].astype(np.float32)
        block = out[r0:r0 + len(vs)].reshape(-1, 3)
        hit = surface > 0
        block[hit] = colour[hit]
    small = cv2.resize(out, (truth.width, truth.height), interpolation=cv2.INTER_AREA)
    return small.round().clip(0, 255).astype(np.uint8)


def make_texture(seed: int = SEED) -> np.ndarray:
    """A text-heavy label, 2*pi*S wide and LABEL_H*S tall, periodic in theta_w: nothing is drawn across
    the wrap, so the texture has no discontinuity at theta_w = 0 (the prototype's did)."""
    rng = np.random.default_rng(seed)
    tw, th = round(2 * np.pi * TEXTURE_PX), round(LABEL_H * TEXTURE_PX)
    tex = np.full((th, tw, 3), (235, 240, 245), np.uint8)
    words = ("NATURAL CREAMY ROASTED PEANUT BUTTER PROTEIN FIBRE SALT NET WT FAMILY SIZE INGREDIENTS ENERGY "
             "FAT SUGARS SODIUM SERVING KCAL 100g BATCH BEST BEFORE MADE IN STORE COOL DRY PLACE ORGANIC").split()

    def text(s, x, y, font, size, colour, thick):
        width = cv2.getTextSize(s, font, size, thick)[0][0]
        if x + width < tw - 4:                                   # never across the wrap
            cv2.putText(tex, s, (x, y), font, size, colour, thick, cv2.LINE_AA)
        return width

    cv2.rectangle(tex, (0, 0), (tw, 70), (40, 60, 170), -1)                      # top band
    cv2.rectangle(tex, (0, th - 60), (tw, th), (30, 120, 40), -1)                # bottom band
    for x in range(0, tw, 230):                                                  # band text
        text(str(rng.choice(words)), x + 10, 50, cv2.FONT_HERSHEY_DUPLEX, 1.3, (255, 255, 255), 2)
    for k, x0 in enumerate(range(150, tw, 1100)):                                # big titles and discs
        colour = tuple(int(c) for c in rng.integers(20, 180, 3))
        text(str(rng.choice(words)), x0, 230, cv2.FONT_HERSHEY_TRIPLEX, 4.0, colour, 9)
        if x0 + 800 < tw:
            cv2.circle(tex, (x0 + 700, 420), 90, (60, 170, 60) if k % 2 else (40, 140, 230), -1)
            text("NEW", x0 + 630, 440, cv2.FONT_HERSHEY_SIMPLEX, 1.6, (255, 255, 255), 4)
    y = 320
    while y < th - 80:                                                           # body text, mixed sizes
        size = float(rng.choice([0.7, 0.9, 1.1, 1.5]))
        x = int(rng.integers(0, 60))
        while x < tw - 50:
            s = " ".join(rng.choice(words, int(rng.integers(1, 4))))
            colour = tuple(int(c) for c in rng.integers(0, 120, 3))
            x += text(s, x, y, cv2.FONT_HERSHEY_SIMPLEX, size, colour, 2 if size > 0.8 else 1) + int(rng.integers(30, 120))
        y += int(45 * size + 12)
    cv2.line(tex, (0, th // 2), (tw, th // 2), (0, 0, 0), 2)                     # a straight line shows any bend
    for x in range(0, tw - 20, round(math.radians(15) * TEXTURE_PX)):
        cv2.line(tex, (x, 75), (x, 110), (0, 0, 0), 2)
    return tex


def _view_truth(i: int, f: float, width: int, height: int, scale: float) -> ViewTruth:
    """Camera i's rotation from the scene's description, then its true pose in the camera model."""
    phi = AZIMUTH[i]
    x0 = np.array([np.cos(phi), 0.0, np.sin(phi)])        # direction of growing theta_w at theta_w = phi
    z0 = np.array([-np.sin(phi), 0.0, np.cos(phi)])       # horizontal, from the camera towards the axis
    y0 = np.array([0.0, 1.0, 0.0])                        # the axis, down
    z1 = math.cos(PITCH) * z0 + math.sin(PITCH) * y0      # forward, pitched down
    y1 = math.cos(PITCH) * y0 - math.sin(PITCH) * z0
    target = np.array([0.0, LABEL_H / 2 + AIM_DH[i], 0.0])
    centre = target - z1 * DISTANCE[i] / math.cos(PITCH)  # horizontal distance to the axis = DISTANCE[i]
    psi = -math.atan(YAW_PX[i] * scale / f)               # yaw left moves the bottle right
    z2 = math.cos(psi) * z1 + math.sin(psi) * x0
    x2 = np.cross(y1, z2)
    R = np.stack([x2, y1, z2])                            # world -> camera
    # world (x0, y0, z0) at the camera's height and azimuth is the camera model's (e, a, b) frame
    pose = CylinderPose(a=R @ y0, b=R @ z0, e=R @ x0, d=float(DISTANCE[i]), f=f, cx=width / 2, cy=height / 2)
    return ViewTruth(pose=pose, azimuth=float(phi), h_offset=float(centre[1]),
                     tilt_deg=math.degrees(math.asin(-pose.a[2])))


def _ray_hits(o: np.ndarray, q: np.ndarray, k: float):
    """Nearest hit of the rays o + t q (q: 3 x N, frame (e, a, b), y = h_label). Surfaces: 0 none, 1 lid wall,
    2 lid top cap, 3 body top annulus, 4 body wall (a cone r(y) = 1 - k (y - h_mid)). Returns ids and hit points."""
    n = q.shape[1]
    best = np.full(n, np.inf)
    surface = np.zeros(n, np.int8)
    h_mid = LABEL_H / 2

    def wall(r0, c, y0, y1, sid):                          # r(y) = r0 + c y
        A = q[0] ** 2 + q[2] ** 2 - c * c * q[1] ** 2
        B = 2 * (o[0] * q[0] + o[2] * q[2] - c * (r0 + c * o[1]) * q[1])
        C = o[0] ** 2 + o[2] ** 2 - (r0 + c * o[1]) ** 2
        disc = B * B - 4 * A * C
        t = (-B - np.sqrt(np.maximum(disc, 0))) / (2 * A)
        y = o[1] + t * q[1]
        ok = (disc > 0) & (t > 0) & (y >= y0) & (y <= y1) & (t < best)
        best[ok], surface[ok] = t[ok], sid

    def cap(y, r_in, r_out, sid):
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (y - o[1]) / q[1]
        p = o[:, None] + t * q
        rr = np.hypot(p[0], p[2])
        ok = (t > 0) & (rr <= r_out) & (rr >= r_in) & (t < best)
        best[ok], surface[ok] = t[ok], sid

    wall(LID[2], 0.0, LID[0], LID[1], 1)
    cap(LID[0], 0.0, LID[2], 2)
    cap(BODY[0], LID[2], 1 + k * (h_mid - BODY[0]), 3)
    wall(1 + k * h_mid, -k, BODY[0], BODY[1], 4)
    return surface, o[:, None] + np.where(np.isfinite(best), best, 0) * q


def _background(kind: str, width: int, height: int, rng) -> np.ndarray:
    """Different per view (A15: the background is discarded)."""
    if kind == "busy":
        small = rng.integers(40, 150, (6, 8, 3)).astype(np.float32)
        bg = cv2.resize(small, (width, height), interpolation=cv2.INTER_CUBIC)
        cv2.rectangle(bg, (0, int(height * 0.78)), (width, int(height * 0.82)), (200, 200, 205), -1)
        for _ in range(6):
            x, y = rng.integers(0, width), rng.integers(0, height)
            colour = tuple(float(v) for v in rng.integers(20, 200, 3))
            cv2.rectangle(bg, (int(x), int(y)), (int(x) + width // 6, int(y) + height // 7), colour, -1)
        cv2.rectangle(bg, (width // 20, height // 3), (width // 8, height // 2), LID_BGR, -1)   # a magenta decoy
        return np.clip(bg, 0, 255)
    small = (rng.integers(15, 55, (6, 8, 1)) * np.array([[[1.05, 1.25, 0.9]]])).astype(np.float32)  # dark, greenish
    bg = cv2.resize(small, (width, height), interpolation=cv2.INTER_CUBIC)
    bg[int(height * 0.62):] = (60, 75, 55)                                                         # floor
    for _ in range(4):                                                                             # faint posters
        x, y = rng.integers(0, width), rng.integers(0, height)
        colour = tuple(float(v) for v in rng.integers(30, 80, 3))
        cv2.rectangle(bg, (int(x), int(y * 0.5)), (int(x) + width // 5, int(y * 0.5) + height // 7), colour, -1)
    return np.clip(bg, 0, 255)


def _bilinear(img: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Sample img (float32) at texture coordinates x, y (texel j spans [j, j+1)), edge-clamped."""
    x = np.clip(x - 0.5, 0, img.shape[1] - 1.001)
    y = np.clip(y - 0.5, 0, img.shape[0] - 1.001)
    x0, y0 = x.astype(int), y.astype(int)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    return ((img[y0, x0] * (1 - fx) + img[y0, x0 + 1] * fx) * (1 - fy)
            + (img[y0 + 1, x0] * (1 - fx) + img[y0 + 1, x0 + 1] * fx) * fy)
