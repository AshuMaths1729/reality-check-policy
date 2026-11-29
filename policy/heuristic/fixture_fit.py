"""Fixture pose (x, y, yaw) from camera views, using the known fixture_v3 geometry."""
import math
import numpy as np
import cv2
from .perception import project, to_plane, cam_from_xyaxes, NOMINAL, hsv

MM = 0.001
TOP_Z = 0.115
BLOCK_X, BLOCK_Y = (-26.0, 125.0), (-115.0, 115.0)
TRAY_X, TRAY_Y = (-125.0, -26.0), (-115.0, 115.0)
BORES = {"bore_m24": ((7.2, 86.0), 28.0), "bore_m16": ((7.2, 3.5), 20.0), "bore_m30": ((7.2, -82.5), 35.0)}
POCKETS = {"hex_m30": ((77.35, 77.5), 51.0), "hex_m36": ((77.35, -5.0), 60.0), "hex_m24": ((77.35, -82.5), 41.0)}
TRAY_CENTRE = (-73.5, 0.0)
NOMINAL_POSE = (0.594, 0.009, -math.pi / 2)


def cyan_loose(img):
    h = hsv(img)
    hue = h[..., 0] * 360 / 256
    return (hue > 170) & (hue < 215) & (h[..., 1] > 90) & (h[..., 2] > 35)


def to_world(pose, local_mm, z=None):
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    p = np.asarray(local_mm, float) * MM
    w = np.stack([x + c * p[..., 0] - s * p[..., 1], y + s * p[..., 0] + c * p[..., 1]], -1)
    if z is not None:
        w = np.concatenate([w, np.full(w.shape[:-1] + (1,), z)], -1)
    return w


def _model_points():
    top, holes = [], []
    for x in list(np.arange(BLOCK_X[0] + 6, BLOCK_X[1] - 5, 9.0)) + [BLOCK_X[1] - 4.0]:
        for y in list(np.arange(BLOCK_Y[0] + 6, BLOCK_Y[1] - 5, 9.0)) + [BLOCK_Y[0] + 4.0, BLOCK_Y[1] - 4.0]:
            near = any(math.hypot(x - c[0], y - c[1]) < d / 2 + 7 for c, d in list(BORES.values()) + list(POCKETS.values()))
            if not near:
                top.append((x, y))
    for c, d in BORES.values():
        for a in np.linspace(0, 2 * math.pi, 6, endpoint=False):
            for r in (0.0, 0.3 * d):
                holes.append((c[0] + r * math.cos(a), c[1] + r * math.sin(a)))
    out, nrm = [], []
    for x in np.arange(-120, 126, 10.0):
        for off in (5.0, 12.0, 25.0):
            out += [(x, 115 + off), (x, -115 - off)]
            nrm += [(0, 1), (0, -1)]
    for y in np.arange(-110, 111, 10.0):
        for off in (5.0, 12.0, 25.0):
            out += [(125 + off, y), (-125 - off, y)]
            nrm += [(1, 0), (-1, 0)]
    tray = [(x, y) for x in np.arange(-115, -35, 10.0) for y in np.arange(-100, 101, 10.0)]
    return np.array(top), np.array(holes), np.array(out), np.array(nrm, float), np.array(tray)


TOP_PTS, HOLE_PTS, OUT_PTS, OUT_NRM, TRAY_PTS = _model_points()
TRAY_Z = 0.004


def wrist_occluder():
    """Gripper fingers and coupling as seen by the wrist camera with the gripper open."""
    m = np.zeros((360, 640), np.uint8)
    for poly in ([(185, 205), (255, 205), (255, 360), (185, 360)], [(420, 205), (505, 205), (505, 320), (420, 320)],
                 [(0, 275), (295, 275), (295, 360), (0, 360)], [(455, 275), (640, 275), (640, 360), (455, 360)]):
        cv2.fillPoly(m, [np.array(poly, np.int32)], 1)
    return m.astype(bool)


WRIST_OCC = wrist_occluder()


def _score(cam, mask, poses, occluded=True, terms=None):
    """mask: bool image (cyan). poses: (N,3). returns (N,) score."""
    Hh, Ww = mask.shape
    scores = np.zeros(len(poses))
    occ = WRIST_OCC if occluded else np.zeros_like(mask)
    for pts, z, want in ((TOP_PTS, TOP_Z, True), (HOLE_PTS, TOP_Z, False), (OUT_PTS, TOP_Z, False), (TRAY_PTS, TRAY_Z, True)):
        w = np.stack([to_world(p, pts, z) for p in poses])  # (N,M,3)
        uv, depth = project(cam, w.reshape(-1, 3))
        u, v = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
        ok = (u >= 0) & (u < Ww) & (v >= 0) & (v < Hh) & (depth > 0)
        ok[ok] &= ~occ[v[ok], u[ok]]
        if pts is OUT_PTS:  # only edges facing away from the camera show the table beyond them
            nw = np.stack([to_world((0, 0, p[2]), OUT_NRM * 1000) for p in poses]).reshape(-1, 2)
            ok &= ((w.reshape(-1, 3)[:, :2] - cam[0][:2]) * nw).sum(1) > 0
        val = np.zeros(len(u))
        val[ok] = mask[v[ok], u[ok]]
        hit = np.where(ok, val if want else 1.0 - val, 0.5)
        t = hit.reshape(len(poses), -1).mean(1)
        if terms is not None:
            terms.append(t)
        scores += (0.0 if pts is HOLE_PTS else 1.0) * t
    return scores


def fit(img, cam, init, span=(0.06, math.radians(22)), steps=(0.01, math.radians(2.5)), exclude=None):
    mask = cyan_loose(img)
    if exclude is not None:
        mask &= ~exclude
    mask = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 2.0)
    best = np.array(init, float)
    sxy, syaw = span
    dxy, dyaw = steps
    for _ in range(3):
        xs = np.arange(-sxy, sxy + 1e-9, dxy)
        ys = np.arange(-syaw, syaw + 1e-9, dyaw)
        g = np.array([(best[0] + a, best[1] + b, best[2] + c) for a in xs for b in xs for c in ys])
        sc = _score(cam, mask, g)
        top = sc >= sc.max() - 1e-3
        best = g[top].mean(0) if top.sum() > 1 else g[int(np.argmax(sc))]
        sxy, syaw, dxy, dyaw = 1.5 * dxy, 1.5 * dyaw, dxy / 4, dyaw / 4
    return best, float(sc.max())


def coarse_from_side(img, cam=None):
    """Footprint centre from the right camera (nominal extrinsics): cyan pixels projected to z≈half height."""
    cam = cam or cam_from_xyaxes(*NOMINAL["right"])
    m = cyan_loose(img).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return NOMINAL_POSE
    i = 1 + int(np.argmax(st[1:, 4]))
    ys, xs = np.nonzero(lab == i)
    P, _ = to_plane(cam, np.stack([xs, ys], 1), 0.07)
    c = np.median(P[:, :2], 0)
    return (float(c[0]), float(c[1]), NOMINAL_POSE[2])


def seat_world(pose, seat):
    if seat == "tray":
        return to_world(pose, TRAY_CENTRE)
    c = (BORES.get(seat) or POCKETS[seat])[0]
    return to_world(pose, c)
