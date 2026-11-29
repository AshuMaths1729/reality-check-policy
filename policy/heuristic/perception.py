"""Camera geometry + colour segmentation for the Reality Check cell. World frame: table top z=0, base at z=BASE_Z."""
import math
import numpy as np
import cv2

BASE_Z = 0.187
W, H = 640, 360
# nominal side cameras from cell.json (base frame pos, xyaxes), fovy 54.9
NOMINAL = {
    "left": ((1.0258, 0.3027, 0.0043), (-0.57209, 0.82018, -0.00376, -0.09034, -0.05846, 0.99419), 54.9),
    "right": ((1.1212, -0.1976, 0.3731), (0.43279, 0.90074, -0.03695, -0.59615, 0.3167, 0.73777), 54.9),
}


def cam_from_xyaxes(pos_base, xyaxes, fovy):
    x = np.array(xyaxes[:3], float); x /= np.linalg.norm(x)
    y = np.array(xyaxes[3:], float); y -= x * (x @ y); y /= np.linalg.norm(y)
    R = np.column_stack([x, y, np.cross(x, y)])
    return np.array(pos_base, float) + [0, 0, BASE_Z], R, float(fovy)


def focal(fovy):
    return (H / 2) / math.tan(math.radians(fovy) / 2)


def pix_rays(cam, uv):
    """uv (N,2) pixel centres -> unit world rays (N,3)."""
    p, R, fovy = cam
    f = focal(fovy)
    uv = np.atleast_2d(np.asarray(uv, float))
    d = np.stack([(uv[:, 0] + 0.5 - W / 2) / f, -(uv[:, 1] + 0.5 - H / 2) / f, -np.ones(len(uv))], 1)
    d = d @ R.T
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def to_plane(cam, uv, z=0.0):
    p = cam[0]
    d = pix_rays(cam, uv)
    t = (z - p[2]) / np.where(np.abs(d[:, 2]) < 1e-9, -1e-9, d[:, 2])
    return p + t[:, None] * d, t


def project(cam, pts):
    p, R, fovy = cam
    f = focal(fovy)
    c = (np.atleast_2d(pts) - p) @ R
    z = -c[:, 2]
    return np.stack([c[:, 0] / z * f + W / 2 - 0.5, -c[:, 1] / z * f + H / 2 - 0.5], 1), z


def hsv(img):
    return cv2.cvtColor(img, cv2.COLOR_RGB2HSV_FULL).astype(np.float32)


def cyan_mask(img):
    h = hsv(img)
    hue = h[..., 0] * 360 / 256
    return ((hue > 170) & (hue < 215) & (h[..., 1] > 110) & (h[..., 2] > 90)).astype(np.uint8)


def grey_mask(img):
    """Light, unsaturated pixels (the PLA parts)."""
    h = hsv(img)
    return ((h[..., 1] < 45) & (h[..., 2] > 120)).astype(np.uint8)
