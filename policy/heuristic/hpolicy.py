import os
"""Heuristic Reality Check policy: geometric perception (side + wrist cameras) and scripted manipulation.

No learned weights; nothing is fitted to the public seeds. The plan is rebuilt from what the cameras show
each episode: fixture pose from the wrist view, parts from right-camera blobs refined in the wrist view,
targets from the instruction and the goal images.
"""
import base64
import math
import re

import cv2
import numpy as np

from . import kin
from .. import safety
from .fixture_fit import coarse_from_side, fit as fit_fixture, to_world, seat_world, POCKETS, BORES
from .parts import detect, classify, bolt_head_dir, BOLT_LEN
from .perception import cam_from_xyaxes, NOMINAL, grey_mask, to_plane, project

MAX_STEP = 0.05
TCP_STEP = 0.015
MAX_TCP_STEP = 0.014  # m/step at TCP and flange; engine stops at 0.6 m/s instantaneous flange speed
ROT_STEP = 0.04
CARRY_Z = 0.30
MIN_TCP_Z = 0.105
PAD_REACH = 0.1145
WASHER_PAD_Z = 0.0015
FINGER_BELOW_TIP = 0.075
TOOL_HEADINGS = (180, 225, 135, 270, 90)
SIZE_SCALE = 1.09  # wrist-view blobs project to the table plane, so raised parts look larger
BOLT = {"m16": (0.05, 0.010, 0.016), "m24": (0.07, 0.015, 0.024), "m30": (0.10, 0.0187, 0.030)}  # L, head h, d
CLOSED_PAD_REACH = 0.138
POCKET_DEPTH = {"m24": 0.010, "m30": 0.013, "m36": 0.015}
NUT_T = {"m24": 0.0215, "m30": 0.0256, "m36": 0.031}
NUT_AF = {"m24": 0.036, "m30": 0.046, "m36": 0.055}
TABLE = (0.38, 1.0, -0.58, 0.38)


def _rz(t):
    c, s = math.cos(t), math.sin(t)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def _wrap(a, period):
    return (a + period / 2) % period - period / 2


def _axis_angle(r):
    ang = math.acos(np.clip((np.trace(r) - 1) / 2, -1, 1))
    if ang < 1e-6:
        return np.array([0, 0, 1.0]), 0.0
    ax = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    n = np.linalg.norm(ax)
    if n < 1e-6:  # 180 degrees
        w, v = np.linalg.eigh(r)
        return v[:, -1], ang
    return ax / n, ang


def _rot(axis, ang):
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(ang) * k + (1 - math.cos(ang)) * k @ k


R0 = kin.tcp(kin.HOME_Q)[1]


def top_down(yaw):
    return _rz(yaw) @ R0


def decode(img):
    if isinstance(img, np.ndarray):
        return img
    a = np.frombuffer(base64.b64decode(img), np.uint8)
    return cv2.imdecode(a, cv2.IMREAD_COLOR)[..., ::-1].copy()


# ------------------------------------------------------------------ instruction
SIZES = ("m16", "m24", "m30", "m36", "m33", "m12", "m20")


def parse_instruction(text):
    """-> list of goals {kind, sel, size, dest} in mention order."""
    t = text.lower().replace("m-", "m")
    clauses = re.split(r",? then |, and | and (?=(?:seat|put|place|insert|drop|move|set|stand|the|its)\b)|\. ", t)
    goals = []
    for c in clauses:
        km = re.search(r"\b(bolt|nut|washer)s?\b", c)
        if not km:
            if goals and re.search(r"tray|hole|bore|pocket|hex", c):
                goals[-1]["dest"] = "tray" if "tray" in c else ("pocket" if re.search(r"pocket|hex", c) else "hole")
                goals[-1]["explicit"] = True
            continue
        kind = km.group(1)
        dest = "tray" if "tray" in c and not re.search(r"(near|close)\w* (to )?the tray", c) else None
        if re.search(r"\bhole\b|\bbore\b", c):
            dest = "hole"
        if re.search(r"pocket|hex", c):
            dest = "pocket"
        if dest is None and "tray" in c:
            dest = "tray"
        sel = None
        if re.search(r"small|short|little|thin", c):
            sel = "min"
        elif re.search(r"large|long|big|thick", c):
            sel = "max"
        if re.search(r"(near|close)\w* (to )?the tray", c):
            sel = "near_tray"
        if re.search(r"(far)\w* (from )?the tray", c):
            sel = "far_tray"
        size = next((s for s in SIZES if re.search(rf"\b{s}\b", c)), None)
        goals.append(dict(kind=kind, sel=sel, size=size, dest=dest or ("pocket" if kind == "nut" else "hole"),
                          explicit=dest is not None))
    return goals


class Failed(Exception):
    pass


# ------------------------------------------------------------------ planner
class Planner:
    """A generator of ('act', delta, grip) / ('obs',) requests. `self.obs` is the latest observation."""

    def __init__(self, obs):
        self.obs = obs
        self.target = np.array(kin.HOME_Q, float)
        self.q = self.target.copy()
        self.grip = 1.0
        self.tcp, self.rot = kin.tcp(self.q)
        self.instruction = obs.get("instruction", "")
        self.goal_right = decode(obs["goal"]["right"]) if obs.get("goal") else None
        self.start_right = decode(obs["images"]["right"])
        self.log = []
        self.n = 0

    # -------------------------------------------------- motion
    def joints(self):
        return np.array(self.obs["proprio"]["joint_pos"], float)

    def look(self):
        yield ("obs",)

    def step(self, q):
        delta = np.clip(q - self.target, -MAX_STEP, MAX_STEP)
        delta = safety.safe_delta(self.target.copy(), delta, MAX_STEP)
        moved = max(np.linalg.norm(kin.tcp(self.target + delta)[0] - kin.tcp(self.target)[0]),
                    np.linalg.norm(kin.wrist3(self.target + delta)[0] - kin.wrist3(self.target)[0]))
        if moved > MAX_TCP_STEP:
            delta = delta * (MAX_TCP_STEP / moved)
        self.target = self.target + delta
        self.n += 1
        yield ("act", delta, self.grip)

    def move(self, pos, rot=None, grip=None, hold=0, step=TCP_STEP, settle=True):
        rot = self.rot if rot is None else rot
        grip = self.grip if grip is None else grip
        axis, ang = _axis_angle(rot @ self.rot.T)
        n = max(1, int(math.ceil(np.linalg.norm(pos - self.tcp) / step)), int(math.ceil(ang / ROT_STEP)))
        p0, r0 = self.tcp.copy(), self.rot.copy()
        for i in range(n + hold):
            f = min(i + 1, n) / n
            p, r = p0 + (pos - p0) * f, _rot(axis, ang * f) @ r0
            self.q, _ = kin.ik(self.q, p, r)
            if i >= n:
                self.grip = grip
            yield from self.step(self.q)
        self.tcp, self.rot = np.array(pos, float), rot
        if settle:
            for _ in range(10):
                if np.abs(self.q - self.target).max() < 1e-4:
                    break
                yield from self.step(self.q)
            yield from self.wait(4)

    def wait(self, n):
        for _ in range(n):
            self.n += 1
            yield ("act", np.zeros(6), self.grip)

    def lift(self, z=CARRY_Z, rot=None):
        yield from self.move(np.array([self.tcp[0], self.tcp[1], z]), rot)

    def hover(self, xy, z, z_obj, pix=(320, 150), yaw=0.0):
        """Put the wrist camera over xy (its ray through `pix` hits it) and wait for a settled image."""
        r = top_down(yaw)
        target = np.array(xy, float)
        tcp_xy = target.copy()
        for _ in range(4):
            q, _ = kin.ik(self.q, np.array([tcp_xy[0], tcp_xy[1], z]), r)
            cp, cR, f = kin.wrist_cam(q)
            from .perception import pix_rays
            ray = pix_rays((cp, cR, f), [pix])[0]
            hit = cp + ray * (z_obj - cp[2]) / ray[2]
            tcp_xy = tcp_xy + (target - hit[:2])
        tcp_xy[0] = np.clip(tcp_xy[0], 0.25, 0.95)
        tcp_xy[1] = np.clip(tcp_xy[1], -0.55, 0.40)
        yield from self.move(np.array([tcp_xy[0], tcp_xy[1], z]), r, step=0.02)
        yield from self.wait(4)
        yield from self.look()
        for _ in range(3):
            if np.linalg.norm(kin.tcp(self.joints())[0] - self.tcp) < 0.003:
                break
            yield from self.wait(4)
            yield from self.look()

    def wrist(self):
        return decode(self.obs["images"]["wrist"]), kin.wrist_cam(self.joints())

    # -------------------------------------------------- perception steps
    def find_fixture(self):
        c = coarse_from_side(self.start_right)
        pose = c
        for span, steps in (((0.07, math.radians(22)), (0.01, math.radians(2.5))),
                            ((0.03, math.radians(10)), (0.005, math.radians(1.5)))):
            yield from self.hover(to_world(pose, (50, 0)), 0.45, 0.115)
            img, cam = self.wrist()
            pose, score = fit_fixture(img, cam, pose, span=span, steps=steps)
        self.fixture = tuple(float(v) for v in pose)
        self.log.append(("fixture", self.fixture, score))

    def refine_at(self, seat):
        """Close wrist look at the target seat; keeps the refined fixture pose only if the shift is small."""
        pose = self.fixture
        yield from self.hover(seat_world(pose, seat), 0.36, 0.115)
        img, cam = self.wrist()
        new, score = fit_fixture(img, cam, pose, span=(0.012, math.radians(3)), steps=(0.003, math.radians(1)))
        shift = math.hypot(new[0] - pose[0], new[1] - pose[1])
        self.log.append(("refine", seat, round(shift, 4), round(math.degrees(new[2] - pose[2]), 2), [round(v, 4) for v in new]))
        if shift < 0.020:
            self.fixture = tuple(float(v) for v in new)

    def candidates(self):
        """Right-camera blobs on the table outside the fixture (nominal extrinsics, ~3 cm)."""
        img = self.start_right
        cam = cam_from_xyaxes(*NOMINAL["right"])
        m = grey_mask(img)
        from .perception import cyan_mask
        m[cv2.dilate(cyan_mask(img), np.ones((9, 9), np.uint8)) > 0] = 0
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        n, lab, st, _ = cv2.connectedComponentsWithStats(m)
        gmask = grey_mask(self.goal_right) if self.goal_right is not None else None
        out = []
        for i in range(1, n):
            if st[i, 4] < 30:
                continue
            ys, xs = np.nonzero(lab == i)
            P, t = to_plane(cam, np.stack([xs, ys], 1), 0.012)
            if (t <= 0).any():
                continue
            c = np.median(P[:, :2], 0)
            if not (TABLE[0] < c[0] < TABLE[1] and TABLE[2] < c[1] < TABLE[3]) or np.ptp(P[:, :2], 0).max() > 0.2:
                continue
            fl = self._fixture_local(c)
            if -0.14 < fl[0] < 0.14 and -0.13 < fl[1] < 0.13:
                continue
            gone = float(gmask[ys, xs].mean()) < 0.35 if gmask is not None else None
            out.append(dict(xy=c, pix=int(st[i, 4]), gone=gone))
        # merge blobs closer than 4 cm
        merged = []
        for b in sorted(out, key=lambda b: -b["pix"]):
            if all(np.linalg.norm(b["xy"] - m["xy"]) > 0.04 for m in merged):
                merged.append(b)
        return merged

    def _fixture_local(self, xy):
        x, y, yaw = getattr(self, "fixture", (0.594, 0.009, -math.pi / 2))
        d = np.asarray(xy) - [x, y]
        return np.array([math.cos(yaw) * d[0] + math.sin(yaw) * d[1], -math.sin(yaw) * d[0] + math.cos(yaw) * d[1]])

    def inspect(self, cand, cands=()):
        """Hover over a candidate and measure it in the wrist view."""
        yield from self.hover(cand["xy"], 0.30, 0.0)
        img, cam = self.wrist()
        self.debug_imgs = getattr(self, "debug_imgs", []) + [img]
        bl = [b for b in detect(img, cam) if b["width"] > 0.010 and not b["touches"]]
        self.log.append(("inspect", cand["xy"].round(3).tolist(), [(b["xy"].round(3).tolist(), round(b["length"], 3), round(b["width"], 3)) for b in detect(img, cam)][:6]))
        out = []
        for b in bl:
            if np.linalg.norm(b["xy"] - cand["xy"]) > 0.12:
                continue
            out.append(self._measure(b, cands))
        return out

    def _measure(self, b, cands):
        b = dict(b)
        b["length"] /= SIZE_SCALE
        b["width"] /= SIZE_SCALE
        b["diam"] /= SIZE_SCALE
        kind, size, _ = classify(b)
        near = [c for c in cands if np.linalg.norm(c["xy"] - b["xy"]) < 0.09]
        gone = min(near, key=lambda c: np.linalg.norm(c["xy"] - b["xy"]))["gone"] if near else None
        b.update(kind=kind, size=size, gone=gone)
        if kind == "bolt":
            b["head"] = bolt_head_dir(b)
            b["size"] = "m16" if b["length"] < 0.073 else ("m24" if b["length"] < 0.105 else "m30")
        elif kind == "nut":
            P = b["contour"] - b["xy"]
            r = np.hypot(P[:, 0], P[:, 1])
            th = np.arctan2(P[:, 1], P[:, 0])
            corner = np.angle(np.sum(r ** 4 * np.exp(6j * th))) / 6
            b["flat_yaw"] = corner + math.pi / 6
            af = 0.5 * (b["diam"] * math.sqrt(3) / 2 + b["width"])
            b["af"] = af
            b["size"] = min(NUT_AF, key=lambda s: abs(NUT_AF[s] - af))
        return b

    # -------------------------------------------------- skills
    def pick(self, part, grasp_frac=0.5):
        kind = part["kind"]
        if kind == "bolt":
            L, h, d = BOLT[part["size"]]
            u = np.array([*part["head"], 0.0])
            c = np.array([*part["xy"], d / 2])
            tip, under = c - u * 0.5 * (L + h), c + u * 0.5 * (L - h)
            grasp = tip + grasp_frac * (under - tip)
            yaw = _wrap(math.atan2(u[1], u[0]), math.pi)
            tcp = np.array([grasp[0], grasp[1], PAD_REACH + WASHER_PAD_Z + 0.002])
            part["tip_world"], part["grasp_world"] = tip, grasp
        elif kind == "nut":
            yaw = _wrap(part["flat_yaw"] - math.pi / 2, math.pi / 3)
            tcp = np.array([part["xy"][0], part["xy"][1], PAD_REACH + WASHER_PAD_Z + 0.002])
        else:
            yaw = 0.0
            tcp = np.array([part["xy"][0], part["xy"][1], PAD_REACH + WASHER_PAD_Z + 0.001])
        r = top_down(yaw)
        yield from self.move(np.array([tcp[0], tcp[1], max(tcp[2] + 0.15, self.tcp[2])]), r, grip=1.0, hold=8)
        yield from self.move(np.array([tcp[0], tcp[1], tcp[2] + 0.15]))
        yield from self.move(tcp, hold=3, step=0.008)
        yield from self.move(tcp, grip=0.0, hold=22)
        part["grasp_tcp"], part["grasp_rot"] = tcp.copy(), r.copy()
        yield from self.lift()
        yield from self.look()
        if self.obs["proprio"]["gripper"] < 0.03:  # fully closed: nothing between the pads
            raise Failed("empty grasp")

    def release(self, hold=15):
        yield from self.move(self.tcp, grip=1.0, hold=hold)

    def place_tray(self, part):
        fx = self.fixture
        xy = seat_world(fx, "tray")
        r = self.rot
        if part["kind"] == "bolt":
            yaw = math.atan2(self.rot[1, 0], self.rot[0, 0])
            r = _rz(_wrap(fx[2] + math.pi / 2 - yaw, math.pi)) @ self.rot
        yield from self.move(np.array([xy[0], xy[1], CARRY_Z]), r)
        yield from self.move(np.array([xy[0], xy[1], 0.022 + 0.2]), hold=3)
        yield from self.release(25)
        yield from self.lift()

    def place_hole(self, part, seat):
        rg, tg = part["grasp_rot"], part["grasp_tcp"]
        u = np.array([*part["head"], 0.0])
        a = rg.T @ u
        tip_off = rg.T @ (part["tip_world"] - tg)
        b = np.array([0.0, 0.0, 1.0]) - a[2] * a
        b /= np.linalg.norm(b)
        local = np.column_stack([a, b, np.cross(a, b)])
        sxy = seat_world(self.fixture, seat)
        target_tip = np.array([sxy[0], sxy[1], 0.115 + 0.04])
        best = None
        for deg in TOOL_HEADINGS:
            v = np.array([math.cos(math.radians(deg)), math.sin(math.radians(deg)), 0.0])
            r = np.column_stack([[0, 0, 1.0], v, np.cross([0, 0, 1.0], v)]) @ local.T
            above = target_tip - r @ tip_off
            q, err = kin.ik(self.q, above, r, iters=200)
            margin = safety.box_margin(safety.joint_origins(q)) - 10 * err
            if best is None or margin > best[0]:
                best = (margin, v, r, above)
            if margin > 0.10:
                break
        if best[0] < safety.BOX_MARGIN:
            raise Failed("no safe pose over the hole")
        _, v, r, above = best
        yield from self.move(np.array([self.tcp[0], self.tcp[1], max(above[2], CARRY_Z)]), r)
        yield from self.move(np.array([above[0], above[1], max(above[2], CARRY_Z)]))
        yield from self.move(above, hold=4)
        L = BOLT[part["size"]][0]
        grip_from_tip = np.linalg.norm(part["grasp_world"] - part["tip_world"])
        depth = min(0.035, max(0.008, grip_from_tip - 0.0135 - 0.006))
        final = above - np.array([0, 0, 0.04 + depth])
        if os.environ.get("HP_GUARD", "0") == "1":
            yield from self.guarded_insert(above, final)
        yield from self.move(final, step=0.005, hold=3)
        if os.environ.get("HP_DEBUG"):
            yield from self.look()
            self.debug_imgs = getattr(self, "debug_imgs", []) + [decode(self.obs["images"]["right"]), decode(self.obs["images"]["left"])]
        yield from self.release(15)
        yield from self.move(self.tcp - 0.10 * v, step=0.008)
        if os.environ.get("HP_DEBUG"):
            yield from self.look()
            self.debug_imgs = getattr(self, "debug_imgs", []) + [decode(self.obs["images"]["right"])]
        yield from self.move(self.tcp + np.array([0, 0, 0.10]))
        if os.environ.get("HP_DEBUG"):
            yield from self.look()
            self.debug_imgs = getattr(self, "debug_imgs", []) + [decode(self.obs["images"]["right"])]
        yield from self.lift(rot=top_down(0.0))
        L, h, _ = BOLT[part["size"]]
        head_top = 0.115 - depth + L + h
        yield from self.move(np.array([sxy[0], sxy[1], CARRY_Z]), grip=0.0, hold=6)
        yield from self.move(np.array([sxy[0], sxy[1], head_top + PAD_REACH + 0.01]), step=0.008)
        yield from self.move(np.array([sxy[0], sxy[1], head_top + PAD_REACH - 0.012]), step=0.003, hold=4)
        yield from self.lift()
        if os.environ.get("HP_DEBUG"):
            yield from self.look()
            self.debug_imgs = getattr(self, "debug_imgs", []) + [decode(self.obs["images"]["right"])]

    def guarded_insert(self, above, final):
        """Lower in small steps; if the measured TCP stalls above the command (tip on the block top), back up
        and retry at small xy offsets around the bore instead of forcing it."""
        offs = [(0.0, 0.0)] + [(0.004 * math.cos(a), 0.004 * math.sin(a)) for a in np.arange(0, 2 * math.pi, math.pi / 3)]
        for i, (dx, dy) in enumerate(offs):
            start = above + np.array([dx, dy, 0.0 if i == 0 else -0.03])
            yield from self.move(start, step=0.005)
            blocked = False
            for k in range(1, 60):
                z = max(final[2], start[2] - 0.003 * k)
                yield from self.move(np.array([start[0], start[1], z]), step=0.003, hold=1)
                if kin.tcp(self.joints())[0][2] - z > 0.004:
                    blocked = True
                    break
                if z <= final[2]:
                    break
            self.log.append(("insert", i, blocked, round(float(z), 3)))
            if not blocked:
                return True
            yield from self.move(np.array([start[0], start[1], z + 0.012]), step=0.004)
        return False

    def free_spot(self, near):
        """A clear patch of table in reach, away from every seen part and the fixture."""
        others = [p["xy"] for p in getattr(self, "parts", []) if np.linalg.norm(p["xy"] - near) > 0.02]
        best, best_s = np.asarray(near, float), -1e9
        for x in np.arange(0.45, 0.86, 0.025):
            for y in np.arange(-0.48, 0.0, 0.025):
                pt = np.array([x, y])
                fl = self._fixture_local(pt)
                if -0.18 < fl[0] < 0.18 and -0.17 < fl[1] < 0.17:
                    continue
                clear = min([np.linalg.norm(pt - o) for o in others] + [0.2])
                dn = np.linalg.norm(pt - near)
                if os.environ.get("HP_FREE", "near") == "near":
                    s = min(clear, 0.12) - 0.2 * dn
                else:
                    s = min(clear, 0.15) - 0.05 * dn - (0.2 if dn < 0.10 else 0.0)
                if s > best_s:
                    best, best_s = pt, s
        return best

    def regrasp_nut(self, part, cands):
        """Set the nut down flat where it was, then measure and grasp it again so its in-hand pose is known."""
        xy = self.free_spot(part["xy"])
        yield from self.move(np.array([xy[0], xy[1], CARRY_Z]))
        yield from self.move(np.array([xy[0], xy[1], PAD_REACH + 0.025]), step=0.008, hold=3)
        yield from self.release(15)
        yield from self.lift()
        fresh = yield from self.inspect(dict(xy=xy, gone=part.get("gone")), [])
        fresh = [f for f in fresh if f["kind"] in ("nut", "washer", "upright")]
        if not fresh:
            raise Failed("nut lost after regrasp")
        f = min(fresh, key=lambda f: np.linalg.norm(f["xy"] - xy))
        if "flat_yaw" not in f or f["kind"] != "nut":
            raise Failed("nut not flat after regrasp")
        part.update({k: f[k] for k in ("xy", "flat_yaw", "diam", "width")})
        self.log.append(("regrasp", f["kind"], f.get("size"), f["xy"].round(3).tolist(), round(math.degrees(f["flat_yaw"]), 1)))
        yield from self.pick(part)

    def place_pocket(self, part, seat):
        flat_seat = math.pi / 2 + self.fixture[2]
        dyaw = _wrap(flat_seat - part["flat_yaw"], math.pi / 3)
        r = _rz(dyaw) @ self.rot
        t = NUT_T.get(part["size"], 0.026)
        off = part["grasp_rot"].T @ (np.array([*part["xy"], t / 2]) - part["grasp_tcp"])
        sxy = seat_world(self.fixture, seat)
        target = np.array([sxy[0], sxy[1], 0.115 + 0.04 + 0.5 * t])
        above = target - r @ off
        self.log.append(("pocket", seat, round(math.degrees(part["flat_yaw"]), 1), round(math.degrees(dyaw), 1), sxy.round(3).tolist(), off.round(3).tolist()))
        yield from self.move(np.array([above[0], above[1], max(above[2], CARRY_Z)]), r)
        yield from self.move(above, hold=3)
        yield from self.move(above - np.array([0, 0, 0.036]), step=0.005, hold=3)
        yield from self.release(15)
        yield from self.move(self.tcp + np.array([0, 0, 0.06]), hold=4)
        yield from self.look()
        self.debug_imgs = getattr(self, "debug_imgs", []) + [decode(self.obs["images"]["wrist"]), decode(self.obs["images"]["right"])]
        top = 0.115 - POCKET_DEPTH.get(part["size"], 0.013) + t
        if os.environ.get("HP_WIGGLE", "0") == "1":
            yield from self.seat_wiggle(sxy, 0.115 + t, top)
        else:
            yield from self.move(self.tcp + np.array([0, 0, 0.04]), grip=0.0, hold=8)
            yield from self.move(np.array([sxy[0], sxy[1], top - 0.002 + CLOSED_PAD_REACH]), step=0.004, hold=6)
        yield from self.lift()
        yield from self.look()
        self.debug_imgs = getattr(self, "debug_imgs", []) + [decode(self.obs["images"]["right"])]

    def knock_over(self, part):
        """Push a standing/leaning part over with the closed gripper, along a direction whose path stays clear
        of the fixture. Returns roughly where it should end up."""
        xy = np.asarray(part["xy"], float)
        base = -xy / (np.linalg.norm(xy) + 1e-9)
        d = xy - np.array(self.fixture[:2])
        out = d / (np.linalg.norm(d) + 1e-9)
        perp = np.array([-base[1], base[0]])
        for away in (out, base, perp, -perp, -base):
            pts = [xy + k * away for k in np.linspace(-0.07, 0.07, 8)]
            if all(abs(self._fixture_local(p)[0]) > 0.20 or abs(self._fixture_local(p)[1]) > 0.19 for p in pts):
                break
        yaw = _wrap(math.atan2(away[1], away[0]) + math.pi / 2, math.pi)
        z = 0.035 + CLOSED_PAD_REACH
        start = xy - 0.07 * away
        self.log.append(("knock", xy.round(3).tolist(), away.round(2).tolist()))
        yield from self.move(np.array([start[0], start[1], max(CARRY_Z, z)]), top_down(yaw), grip=0.0, hold=10)
        yield from self.move(np.array([start[0], start[1], z]), step=0.008)
        yield from self.move(np.array([xy[0] + 0.06 * away[0], xy[1] + 0.06 * away[1], z]), step=0.006)
        yield from self.lift()
        yield from self.wait(20)
        return xy + 0.05 * away

    def seat_wiggle(self, xy, top_hi, top_lo):
        """Closed fingers on the part's top face, pressing down while twisting and circling a few mm,
        so a part resting on the rim of its pocket rotates/slides until it drops in."""
        r0 = self.rot.copy()
        z_hi, z_lo = top_hi - 0.003 + CLOSED_PAD_REACH, top_lo - 0.002 + CLOSED_PAD_REACH
        yield from self.move(np.array([xy[0], xy[1], z_hi + 0.03]), grip=0.0, hold=8)
        yield from self.move(np.array([xy[0], xy[1], z_hi]), step=0.004)
        n = 12
        for i in range(n + 1):
            a = math.radians(18) * math.sin(2 * math.pi * i / 6)
            off = 0.003 * np.array([math.cos(math.pi * i / 2), math.sin(math.pi * i / 2)])
            z = z_hi + (z_lo - z_hi) * i / n
            yield from self.move(np.array([xy[0] + off[0], xy[1] + off[1], z]), _rz(a) @ r0, step=0.004, hold=1)
        yield from self.move(np.array([xy[0], xy[1], z_lo]), r0, step=0.004, hold=4)

    # -------------------------------------------------- task logic
    def choose(self, goal, parts):
        pool = [p for p in parts if p["kind"] == goal["kind"] and not p.get("done")]
        if goal["kind"] == "washer" and not pool:
            pool = [p for p in parts if p["kind"] in ("nut", "washer") and not p.get("done")]
        if not pool:
            pool = [p for p in parts if p["kind"] == "upright" and not p.get("done")]
        if not pool:
            return None
        gone = [p for p in pool if p.get("gone")]
        if gone and goal["sel"] not in ("near_tray", "far_tray"):
            pool = gone
        if goal["size"]:
            exact = [p for p in pool if p.get("size") == goal["size"]]
            pool = exact or pool
        key = (lambda p: p["length"]) if goal["kind"] == "bolt" else (lambda p: p["diam"])
        if goal["sel"] == "min":
            return min(pool, key=key)
        if goal["sel"] == "max":
            return max(pool, key=key)
        tray = seat_world(self.fixture, "tray")
        if goal["sel"] in ("near_tray", "far_tray"):
            f = min if goal["sel"] == "near_tray" else max
            return f(pool, key=lambda p: np.linalg.norm(p["xy"] - tray))
        gone = [p for p in pool if p.get("gone")]
        pool = gone or pool
        # the main part of a tray task is the largest of its kind; clutter is small
        return max(pool, key=key)

    def run(self):
        goals = parse_instruction(self.instruction) or [dict(kind="bolt", sel=None, size=None, dest="tray")]
        self.log.append(("goals", goals))
        yield from self.find_fixture()
        cands = self.candidates()
        self.log.append(("cands", [(c["xy"].round(3).tolist(), c["gone"]) for c in cands]))
        parts = []
        for c in sorted(cands, key=lambda c: (not c["gone"], -c["pix"]))[:6]:
            if any(np.linalg.norm(p["xy"] - c["xy"]) < 0.035 for p in parts):
                continue
            for b in (yield from self.inspect(c, cands)):
                if all(np.linalg.norm(p["xy"] - b["xy"]) > 0.03 for p in parts):
                    parts.append(b)
        self.parts = parts
        self.log.append(("parts", [(p["kind"], p["size"], p["xy"].round(3).tolist(), round(p["length"], 3)) for p in parts]))
        for goal in goals:
            for attempt in range(2):
                part = self.choose(goal, parts)
                if part is None:
                    break
                if attempt:
                    fresh = yield from self.inspect(dict(xy=part["xy"], gone=part.get("gone")), cands)
                    fresh = [f for f in fresh if f["kind"] == part["kind"]]
                    if not fresh:
                        break
                    part.update(min(fresh, key=lambda f: np.linalg.norm(f["xy"] - part["xy"])))
                self.log.append(("goal", self.n, goal["kind"], goal["dest"], part["kind"], part["size"], part["xy"].round(3).tolist()))
                try:
                    if part["kind"] == "upright":
                        new_xy = yield from self.knock_over(part)
                        fresh = yield from self.inspect(dict(xy=new_xy, gone=part.get("gone")), cands)
                        fresh = [f for f in fresh if f["kind"] == goal["kind"]]
                        if not fresh:
                            raise Failed("nothing flat after knock-over")
                        part.update(min(fresh, key=lambda f: np.linalg.norm(f["xy"] - new_xy)))
                    if goal["dest"] == "hole" and part["kind"] == "bolt":
                        L = BOLT[part["size"]][0]
                        yield from self.refine_at(f"bore_{part['size']}")
                        frac = max(0.5, (L - 0.018) / L) if part["size"] == "m16" else 0.55
                        yield from self.pick(part, frac)
                        yield from self.place_hole(part, f"bore_{part['size']}")
                    elif goal["dest"] == "pocket" and part["kind"] == "nut":
                        size = part["size"]
                        yield from self.refine_at("bore_m16")
                        yield from self.pick(part)
                        yield from self.regrasp_nut(part, cands)
                        yield from self.place_pocket(part, f"hex_{size}")
                    else:
                        yield from self.pick(part)
                        yield from self.place_tray(part)
                    part["done"] = True
                    break
                except Failed as e:
                    self.log.append(("fail", str(e)))
                    yield from self.release(5)
                    yield from self.lift()
        self.log.append(("home", self.n))
        yield from self.move(kin.tcp(kin.HOME_Q)[0], R0, grip=1.0)
        self.log.append(("idle", self.n))
        while True:
            yield ("act", np.zeros(6), 1.0)


class HeuristicPolicy:
    """Policy-contract wrapper: one Planner generator per episode, chunks of up to 16 actions."""

    def __init__(self):
        self.eps = {}

    def act(self, obs):
        ep_id, step = str(obs["episode_id"]), int(obs["step"])
        ep = self.eps.get(ep_id)
        if ep is not None and ep.get("step") == step:
            return ep["response"]
        if ep is None or step == 0:
            planner = Planner(obs)
            ep = self.eps[ep_id] = {"planner": planner, "gen": planner.run(), "pending": None}
        planner, gen = ep["planner"], ep["gen"]
        planner.obs = obs
        actions = []
        req = ep["pending"]
        ep["pending"] = None
        while len(actions) < 16:
            try:
                req = next(gen) if req is None else req
            except StopIteration:
                break
            if req[0] == "obs":
                if actions:
                    ep["pending"] = None  # the next call brings the fresh observation
                    break
                req = None
                continue
            _, delta, grip = req
            actions.append({"type": "joint_delta", "values": [float(v) for v in delta], "gripper": float(grip)})
            req = None
        if not actions:
            actions.append({"type": "joint_delta", "values": [0.0] * 6, "gripper": float(planner.grip)})
        response = {"type": "action_chunk", "actions": actions}
        ep["step"], ep["response"] = step, response
        if len(self.eps) > 16:
            self.eps = {ep_id: ep}
        return response
