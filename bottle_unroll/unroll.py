"""Unroll: resample one view onto a (theta, h) grid of the bottle's surface (ADR 0001).

    unroll(view, pose, theta, h) -> image

Inverse mapping: every output sample (theta, h) is pushed through the camera model's forward map
to a pixel (u, v) of the view, which is read with bilinear interpolation. h is in radii of the
view's own silhouette half-width, so camera distance cancels out. Samples the view cannot see come
back black; only about +-60 deg of theta are sharp enough to use.
"""
import cv2
import numpy as np

from .camera import CylinderPose, project


def unroll(view: np.ndarray, pose: CylinderPose, theta, h) -> np.ndarray:
    """theta and h broadcast to the output's shape (rows = h, columns = theta)."""
    theta, h = np.broadcast_arrays(np.asarray(theta, float), np.asarray(h, float))
    u, v = project(pose, theta, h)
    return cv2.remap(view, u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT, borderValue=0)
