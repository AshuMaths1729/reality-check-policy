"""Keep commanded joint targets inside the UR12e safety limits (contestants/SAFETY.md).

A step outside them is a protective stop that ends the repetition, so every increment is filtered here:
J1 and J3 ranges, the safety box on the UR joint origins, and the flange (tool0) speed.
Forward kinematics follows the engine's ur12e.xml body chain; positions are in the base frame.
"""

import math

import numpy as np

HOME_J1 = -2.932028
J1_RANGE = (HOME_J1 - math.radians(90.0), HOME_J1 + math.radians(90.0))
J3_RANGE = (math.radians(-160.0), math.radians(-30.0))
JOINT_MARGIN = math.radians(4.0)
# (axis, bound, +1 lower bound / -1 upper bound); no top plane
PLANES = ((2, -0.20, 1), (1, 0.45, -1), (1, -0.60, 1), (0, -0.50, 1), (0, 0.95, -1))
BOX_MARGIN = 0.03  # m
STOP_SPEED = 0.6  # m/s, the flange
MAX_SPEED = 0.42  # m/s, the commanded flange speed we allow (the arm lags its target and can overshoot)
DT = 0.05


def _quat(w, x, y, z):
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


_S = math.sqrt(0.5)
# (pos, quat) of each jointed body in its parent, from ur12e.xml; base_link_inertia (quat 0 0 0 1) comes first.
_BASE = _quat(0, 0, 0, 1)
_CHAIN = (
    ((0, 0, 0.1807), (1, 0, 0, 0)),            # shoulder_link
    ((0, 0, 0), (_S, _S, 0, 0)),               # upper_arm_link
    ((-0.6127, 0, 0), (1, 0, 0, 0)),           # forearm_link
    ((-0.57155, 0, 0.17415), (1, 0, 0, 0)),    # wrist_1_link
    ((0, -0.11985, 0), (_S, _S, 0, 0)),        # wrist_2_link
    ((0, 0.11655, 0), (_S, -_S, 0, 0)),        # wrist_3_link (tool0 shares its origin)
)
_CHAIN = tuple((np.array(p, float), _quat(*q)) for p, q in _CHAIN)


def joint_origins(q) -> np.ndarray:
    """(6, 3) base-frame origins of shoulder, upper arm, forearm, wrist 1-3; the last is also tool0's."""
    R, p = _BASE, np.zeros(3)
    out = np.empty((6, 3))
    for i, (pos, rot) in enumerate(_CHAIN):
        p = p + R @ pos
        c, s = math.cos(q[i]), math.sin(q[i])
        R = R @ rot @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        out[i] = p
    return out


def box_margin(points: np.ndarray) -> float:
    return min(float((sign * (points[:, axis] - bound)).min()) for axis, bound, sign in PLANES)


def _ok(q) -> bool:
    return box_margin(joint_origins(q)) >= BOX_MARGIN


def safe_delta(target: np.ndarray, delta: np.ndarray, max_delta: float) -> np.ndarray:
    """The largest fraction of `delta` from `target` that keeps J1/J3, the box and the flange speed safe."""
    new = target + delta
    new[0] = np.clip(new[0], J1_RANGE[0] + JOINT_MARGIN, J1_RANGE[1] - JOINT_MARGIN)
    new[2] = np.clip(new[2], J3_RANGE[0] + JOINT_MARGIN, J3_RANGE[1] - JOINT_MARGIN)
    delta = np.clip(new - target, -max_delta, max_delta)

    p0 = joint_origins(target)[-1]
    speed = float(np.linalg.norm(joint_origins(target + delta)[-1] - p0)) / DT
    for _ in range(3):
        if speed <= MAX_SPEED:
            break
        delta = delta * (MAX_SPEED / speed) * 0.98
        speed = float(np.linalg.norm(joint_origins(target + delta)[-1] - p0)) / DT

    if not _ok(target + delta):
        here = box_margin(joint_origins(target))
        for frac in (0.5, 0.25):
            m = box_margin(joint_origins(target + frac * delta))
            if m >= BOX_MARGIN or m > here:  # inside, or at least moving back in
                return delta * frac
        return np.zeros_like(delta)
    return delta
