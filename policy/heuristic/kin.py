"""UR12e forward/inverse kinematics in the WORLD frame (table z=0) for the gripperframe TCP and wrist camera."""
import math
import numpy as np

BASE_Z = 0.187
HOME_Q = np.array([-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307])


def _quat(w, x, y, z):
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


_S = math.sqrt(0.5)
_BASE = _quat(0, 0, 0, 1)
_CHAIN = tuple((np.array(p, float), _quat(*q)) for p, q in (
    ((0, 0, 0.1807), (1, 0, 0, 0)), ((0, 0, 0), (_S, _S, 0, 0)), ((-0.6127, 0, 0), (1, 0, 0, 0)),
    ((-0.57155, 0, 0.17415), (1, 0, 0, 0)), ((0, -0.11985, 0), (_S, _S, 0, 0)), ((0, 0.11655, 0), (_S, -_S, 0, 0))))
TCP_P = np.array([0.0, 0.0, 0.1314])
TCP_R = np.array([[0.38268, -0.92388, 0], [0.92388, 0.38268, 0], [0, 0, 1.0]])
CAM_P = np.array([-0.05514, -0.09655, 0.0649])
CAM_R = np.array([[0.92388, -0.35355, -0.14645], [-0.38268, -0.85355, -0.35355], [0, 0.38268, -0.92388]])
WRIST_FOVY = 61.1


def wrist3(q):
    R, p = _BASE, np.array([0.0, 0.0, BASE_Z])
    for i, (pos, rot) in enumerate(_CHAIN):
        p = p + R @ pos
        c, s = math.cos(q[i]), math.sin(q[i])
        R = R @ rot @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return p, R


def tcp(q):
    p, R = wrist3(q)
    return p + R @ TCP_P, R @ TCP_R


def wrist_cam(q):
    p, R = wrist3(q)
    return p + R @ CAM_P, R @ CAM_R, WRIST_FOVY


def rot_err(R, Rd):
    return 0.5 * sum(np.cross(R[:, i], Rd[:, i]) for i in range(3))


def ik(q0, pos, rot, iters=60, wrot=1.0):
    """Damped least squares on a numeric Jacobian. Returns (q, pos_err)."""
    q = np.array(q0, float)
    for _ in range(iters):
        p, R = tcp(q)
        e = np.concatenate([pos - p, wrot * rot_err(R, rot)])
        if np.linalg.norm(e[:3]) < 3e-4 and np.linalg.norm(e[3:]) < 3e-3:
            break
        J = np.empty((6, 6))
        for j in range(6):
            dq = q.copy(); dq[j] += 1e-6
            p2, R2 = tcp(dq)
            J[:3, j] = (p2 - p) / 1e-6
            J[3:, j] = wrot * rot_err(R, R2) / 1e-6
        q += J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e)
    p, R = tcp(q)
    return q, float(np.linalg.norm(pos - p))


def down_rot(yaw):
    """TCP orientation pointing straight down (tool z = -world z), fingers' closing axis at heading yaw."""
    c, s = math.cos(yaw), math.sin(yaw)
    x = np.array([c, s, 0.0])
    z = np.array([0.0, 0.0, -1.0])
    return np.column_stack([x, np.cross(z, x), z])
