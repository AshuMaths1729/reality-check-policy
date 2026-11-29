"""Part detection and classification in the wrist view (metric, via exact wrist extrinsics)."""
import math
import numpy as np
import cv2
from .perception import grey_mask, cyan_mask, to_plane
from .fixture_fit import WRIST_OCC

BOLT_LEN = {"m16": 0.060, "m24": 0.085, "m30": 0.1187}  # shank + head
BOLT_D = {"m16": 0.016, "m24": 0.024, "m30": 0.030}
NUT_AF = {"m12": 0.018, "m16": 0.024, "m20": 0.030, "m24": 0.036, "m30": 0.046, "m36": 0.055}
WASHER_OD = {"m12": 0.024, "m16": 0.030, "m20": 0.037, "m33": 0.060}


def detect(img, cam, z=0.012, occ=WRIST_OCC):
    m = grey_mask(img)
    m[occ] = 0
    m[cv2.dilate(cyan_mask(img), np.ones((7, 7), np.uint8)) > 0] = 0
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    out = []
    for i in range(1, n):
        if st[i, 4] < 40:
            continue
        x0, y0, w, h = st[i, :4]
        touches = x0 <= 1 or y0 <= 1 or x0 + w >= 639 or y0 + h >= 359
        comp = (lab == i).astype(np.uint8)
        cnts, hier = cv2.findContours(comp, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
        outer = max(range(len(cnts)), key=lambda k: cv2.contourArea(cnts[k]))
        holes = [k for k in range(len(cnts)) if hier[0][k][3] == outer and cv2.contourArea(cnts[k]) > 15]
        c = cnts[outer][:, 0, :].astype(float)
        P, _ = to_plane(cam, c, z)
        P = P[:, :2].astype(np.float32)
        area = cv2.contourArea(P)
        (cx, cy), (a, b), ang = cv2.minAreaRect(P)
        L, Wd = max(a, b), min(a, b)
        yaw = math.radians(ang) + (0 if a >= b else math.pi / 2)
        (ex, ey), rad = cv2.minEnclosingCircle(P)
        hole_area = 0.0
        for k in holes:
            Ph, _ = to_plane(cam, cnts[k][:, 0, :].astype(float), z)
            hole_area += cv2.contourArea(Ph[:, :2].astype(np.float32))
        out.append(dict(xy=np.array([cx, cy]), length=L, width=Wd, yaw=yaw, area=area, circ=area / (math.pi * rad * rad + 1e-12),
                        diam=2 * rad, hole=hole_area / (area + 1e-12), touches=touches, pix=int(st[i, 4]), contour=P))
    return out


def classify(b):
    """-> (kind, size, score). kinds: bolt, nut, washer, upright (standing bolt / on-edge nut), unknown."""
    L, Wd = b["length"], b["width"]
    asp = L / max(Wd, 1e-6)
    if asp > 1.9 and L > 0.045:
        size = min(BOLT_LEN, key=lambda s: abs(BOLT_LEN[s] - L))
        return "bolt", size, abs(BOLT_LEN[size] - L)
    if asp < 1.45:
        d = b["diam"]
        if b["circ"] > 0.9 or b["hole"] > 0.25:
            size = min(WASHER_OD, key=lambda s: abs(WASHER_OD[s] - d))
            wscore = abs(WASHER_OD[size] - d)
        else:
            wscore, size = 9, None
        nsize = min(NUT_AF, key=lambda s: abs(NUT_AF[s] * 2 / math.sqrt(3) - d))
        nscore = abs(NUT_AF[nsize] * 2 / math.sqrt(3) - d)
        if b["circ"] > 0.9 and wscore < 0.008:
            return "washer", size, wscore
        return "nut", nsize, nscore
    return "upright", None, 0.0


def bolt_head_dir(b):
    """Unit xy vector from tip to head: the head end is the wider one."""
    P = b["contour"].astype(float)
    ax = np.array([math.cos(b["yaw"]), math.sin(b["yaw"])])
    t = (P - b["xy"]) @ ax
    s = (P - b["xy"]) @ np.array([-ax[1], ax[0]])
    hi, lo = t > 0.25 * t.max(), t < 0.25 * t.min()
    w_hi = np.ptp(s[hi]) if hi.sum() > 2 else 0
    w_lo = np.ptp(s[lo]) if lo.sum() > 2 else 0
    return ax if w_hi >= w_lo else -ax
