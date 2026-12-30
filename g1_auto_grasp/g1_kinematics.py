"""Exact Unitree G1-29 7-DoF arm kinematics, D435i transform, and DLS-IK solver.

Link origins, quaternions (w, x, y, z), joint axes, and limits are transcribed
verbatim from G1_Inspire/assets/base.xml and G1_Inspire/vla/g1_control.py.
Nominal camera extrinsic matches official Unitree G1-29 URDF:
  torso_link -> d435_link: xyz=(0.0576235, 0.01753, 0.41987), rpy=(0, 0.8307767239493009, 0)
"""

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# Soft joint limits matching G1_Inspire/vla/g1_control.py (0.04 rad margin inside URDF)
LEFT_LO = np.array([-3.0892, -1.5882, -2.618, -1.0472, -1.9722, -1.6144, -1.6144]) + 0.04
LEFT_HI = np.array([2.6704, 2.2515, 2.618, 2.0944, 1.9722, 1.6144, 1.6144]) - 0.04
RIGHT_LO = np.array([-3.0892, -2.2515, -2.618, -1.0472, -1.9722, -1.6144, -1.6144]) + 0.04
RIGHT_HI = np.array([2.6704, 1.5882, 2.618, 2.0944, 1.9722, 1.6144, 1.6144]) - 0.04

JOINT_NAMES = {
    "left": [
        "left_shoulder_pitch_joint",
        "left_shoulder_roll_joint",
        "left_shoulder_yaw_joint",
        "left_elbow_joint",
        "left_wrist_roll_joint",
        "left_wrist_pitch_joint",
        "left_wrist_yaw_joint",
    ],
    "right": [
        "right_shoulder_pitch_joint",
        "right_shoulder_roll_joint",
        "right_shoulder_yaw_joint",
        "right_elbow_joint",
        "right_wrist_roll_joint",
        "right_wrist_pitch_joint",
        "right_wrist_yaw_joint",
    ],
}

# Nominal URDF extrinsic: torso_link -> d435_link
URDF_D435_XYZ = np.array([0.0576235, 0.01753, 0.41987], dtype=float)
URDF_D435_RPY = np.array([0.0, 0.8307767239493009, 0.0], dtype=float)

# ROS optical frame convention: X_opt = -Y_link, Y_opt = -Z_link, Z_opt = X_link
R_LINK_FROM_OPT = np.array(
    [
        [0.0, 0.0, 1.0],
        [-1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
    ],
    dtype=float,
)


@dataclass(frozen=True)
class LinkSpec:
    pos: np.ndarray
    quat_wxyz: np.ndarray
    axis: np.ndarray


def _link(pos, quat_wxyz, axis) -> LinkSpec:
    return LinkSpec(
        pos=np.asarray(pos, dtype=float),
        quat_wxyz=np.asarray(quat_wxyz, dtype=float),
        axis=np.asarray(axis, dtype=float),
    )


ARM_CHAIN: Dict[str, List[LinkSpec]] = {
    "left": [
        _link([0.0039563, 0.10022, 0.24778], [0.990264, 0.139201, 1.38722e-5, -9.86868e-5], [0, 1, 0]),
        _link([0.0, 0.038, -0.013831], [0.990268, -0.139172, 0.0, 0.0], [1, 0, 0]),
        _link([0.0, 0.00624, -0.1032], [1.0, 0.0, 0.0, 0.0], [0, 0, 1]),
        _link([0.015783, 0.0, -0.080518], [1.0, 0.0, 0.0, 0.0], [0, 1, 0]),
        _link([0.1, 0.00188791, -0.01], [1.0, 0.0, 0.0, 0.0], [1, 0, 0]),
        _link([0.038, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0, 1, 0]),
        _link([0.046, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0, 0, 1]),
    ],
    "right": [
        _link([0.0039563, -0.10021, 0.24778], [0.990264, -0.139201, 1.38722e-5, 9.86868e-5], [0, 1, 0]),
        _link([0.0, -0.038, -0.013831], [0.990268, 0.139172, 0.0, 0.0], [1, 0, 0]),
        _link([0.0, -0.00624, -0.1032], [1.0, 0.0, 0.0, 0.0], [0, 0, 1]),
        _link([0.015783, 0.0, -0.080518], [1.0, 0.0, 0.0, 0.0], [0, 1, 0]),
        _link([0.1, -0.00188791, -0.01], [1.0, 0.0, 0.0, 0.0], [1, 0, 0]),
        _link([0.038, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0, 1, 0]),
        _link([0.046, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0, 0, 1]),
    ],
}


def quat_to_rot(q_wxyz: np.ndarray) -> np.ndarray:
    w, x, y, z = q_wxyz / np.linalg.norm(q_wxyz)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ],
        dtype=float,
    )


def rpy_to_rot(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=float)
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=float)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=float)
    return rz @ ry @ rx


def axis_angle_to_rot(axis: np.ndarray, angle: float) -> np.ndarray:
    a = axis / np.linalg.norm(axis)
    x, y, z = a
    c = math.cos(angle)
    s = math.sin(angle)
    C = 1.0 - c
    return np.array(
        [
            [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
            [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
            [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
        ],
        dtype=float,
    )


def rot_to_rotvec(R: np.ndarray) -> np.ndarray:
    """Log map SO(3) -> R^3 rotation vector."""
    tr = float(np.clip((np.trace(R) - 1.0) * 0.5, -1.0, 1.0))
    theta = math.acos(tr)
    if theta < 1e-8:
        return 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], dtype=float)
    if abs(math.pi - theta) < 1e-5:
        # Near pi: pick largest diagonal entry
        diag = np.clip((np.diag(R) + 1.0) * 0.5, 0.0, 1.0)
        k = int(np.argmax(diag))
        v = np.zeros(3, dtype=float)
        v[k] = math.sqrt(diag[k])
        for j in range(3):
            if j != k:
                v[j] = (R[k, j] + R[j, k]) / (4.0 * max(v[k], 1e-8))
        return v * (theta / max(np.linalg.norm(v), 1e-8))
    return (theta / (2.0 * math.sin(theta))) * np.array(
        [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], dtype=float
    )


def make_transform(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=float)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def joint_limits(side: str) -> Tuple[np.ndarray, np.ndarray]:
    if side == "left":
        return LEFT_LO.copy(), LEFT_HI.copy()
    if side == "right":
        return RIGHT_LO.copy(), RIGHT_HI.copy()
    raise ValueError(f"side must be 'left' or 'right', got {side!r}")


def load_calib(path: Optional[Path] = None) -> dict:
    default = {
        "d435_offset_xyz": [0.0, 0.0, 0.0],
        "d435_offset_rpy_deg": [0.0, 0.0, 0.0],
        "left_wrist_to_pinch_xyz": [0.185, 0.0, 0.0],
        "right_wrist_to_pinch_xyz": [0.185, 0.0, 0.0],
        "chest_handover_q": {
            "left": [-0.35, 0.25, 0.10, 0.75, 0.0, 0.0, 0.0],
            "right": [-0.35, -0.25, -0.10, 0.75, 0.0, 0.0, 0.0],
        },
    }
    if path is None:
        return default
    p = Path(path)
    if not p.exists():
        return default
    data = json.loads(p.read_text(encoding="utf-8"))
    default.update(data)
    return default


def torso_from_d435_optical(calib: Optional[dict] = None) -> np.ndarray:
    """Return 4x4 transform T_torso_from_opt combining URDF nominal + residual offset."""
    c = calib or load_calib()
    off_xyz = np.asarray(c.get("d435_offset_xyz", [0.0, 0.0, 0.0]), dtype=float)
    off_rpy = np.radians(np.asarray(c.get("d435_offset_rpy_deg", [0.0, 0.0, 0.0]), dtype=float))
    t_link = URDF_D435_XYZ + off_xyz
    R_link = rpy_to_rot(*(URDF_D435_RPY + off_rpy))
    T_torso_link = make_transform(R_link, t_link)
    T_link_opt = make_transform(R_LINK_FROM_OPT, np.zeros(3))
    return T_torso_link @ T_link_opt


def wrist_to_pinch(side: str, calib: Optional[dict] = None) -> np.ndarray:
    c = calib or load_calib()
    key = f"{side}_wrist_to_pinch_xyz"
    return np.asarray(c.get(key, [0.185, 0.0, 0.0]), dtype=float)


def forward_kinematics(
    side: str,
    q: np.ndarray,
    ee_offset_xyz: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute FK and analytical 6x7 geometric Jacobian in torso_link frame.

    Returns (pos[3], rot[3x3], J[6x7]) where J[:3] is linear, J[3:] is angular.
    """
    q = np.asarray(q, dtype=float)
    if q.shape != (7,):
        raise ValueError(f"Expected 7 joint angles, got {q.shape}")
    chain = ARM_CHAIN[side]

    T = np.eye(4, dtype=float)
    origins: List[np.ndarray] = []
    axes: List[np.ndarray] = []

    for link, angle in zip(chain, q):
        T_fixed = make_transform(quat_to_rot(link.quat_wxyz), link.pos)
        T = T @ T_fixed
        origins.append(T[:3, 3].copy())
        axes.append((T[:3, :3] @ link.axis).copy())
        T_joint = make_transform(axis_angle_to_rot(link.axis, float(angle)), np.zeros(3))
        T = T @ T_joint

    if ee_offset_xyz is not None:
        p_ee = T[:3, 3] + T[:3, :3] @ np.asarray(ee_offset_xyz, dtype=float)
    else:
        p_ee = T[:3, 3].copy()
    R_ee = T[:3, :3].copy()

    J = np.zeros((6, 7), dtype=float)
    for j in range(7):
        z = axes[j]
        J[:3, j] = np.cross(z, p_ee - origins[j])
        J[3:, j] = z
    return p_ee, R_ee, J


def make_topdown_grasp_rotation(side: str, yaw_rad: float, tilt_down_deg: float = 15.0) -> np.ndarray:
    """Build wrist_yaw_link target orientation for tabletop pinch grasping.

    Folds yaw modulo pi (pinch symmetry) into [-pi/2, +pi/2] and clamps to [-pi/4, +pi/4]
    so wrist_yaw never slams into its +-90 deg limit. Default tilt_down_deg=15.0 keeps
    RH56DFQ fingertips clear of the tabletop while unlocking forward reach.
    """
    # Fold modulo pi into [-pi/2, +pi/2]
    yaw_fold = ((float(yaw_rad) + math.pi * 0.5) % math.pi) - math.pi * 0.5
    yaw_clamped = float(np.clip(yaw_fold, -math.pi * 0.25, math.pi * 0.25))
    pitch = math.radians(tilt_down_deg)
    R_yaw = rpy_to_rot(0.0, 0.0, yaw_clamped)
    R_pitch = rpy_to_rot(0.0, pitch, 0.0)
    palm_roll = math.radians(-20.0 if side == "right" else 20.0)
    R_roll = rpy_to_rot(palm_roll, 0.0, 0.0)
    return R_yaw @ R_pitch @ R_roll


def _solve_ik_pass(
    side: str,
    target_pos: np.ndarray,
    target_rot: Optional[np.ndarray],
    q_start: np.ndarray,
    q_ref: np.ndarray,
    ee_offset_xyz: Optional[np.ndarray],
    pos_weight: float,
    rot_weight: float,
    damping: float,
    nullspace_gain: float,
    max_iter: int,
    pos_tol: float,
    rot_tol: float,
) -> Tuple[np.ndarray, int, float, float]:
    lo, hi = joint_limits(side)
    q = np.clip(np.asarray(q_start, dtype=float), lo, hi)
    use_rot = target_rot is not None
    pos_err_norm = float("inf")
    rot_err_norm = 0.0
    iters = 0

    for it in range(max_iter):
        iters = it + 1
        p, R, J = forward_kinematics(side, q, ee_offset_xyz)
        ep = target_pos - p
        pos_err_norm = float(np.linalg.norm(ep))
        if use_rot:
            er = rot_to_rotvec(target_rot @ R.T)
            rot_err_norm = float(np.linalg.norm(er))
            if pos_err_norm < pos_tol and rot_err_norm < rot_tol:
                break
            e = np.concatenate([pos_weight * ep, rot_weight * er])
            Jw = np.vstack([pos_weight * J[:3], rot_weight * J[3:]])
        else:
            if pos_err_norm < pos_tol:
                break
            e = pos_weight * ep
            Jw = pos_weight * J[:3]

        m = Jw.shape[0]
        A = Jw @ Jw.T + (damping * damping) * np.eye(m)
        J_pinv = Jw.T @ np.linalg.inv(A)
        dq = J_pinv @ e

        N = np.eye(7) - J_pinv @ Jw
        dq += nullspace_gain * (N @ (q_ref - q))

        max_step = float(np.max(np.abs(dq)))
        if max_step > 0.25:
            dq *= 0.25 / max_step
        q = np.clip(q + dq, lo, hi)

    p_fin, R_fin, _ = forward_kinematics(side, q, ee_offset_xyz)
    pos_err_norm = float(np.linalg.norm(target_pos - p_fin))
    rot_err_norm = float(np.linalg.norm(rot_to_rotvec(target_rot @ R_fin.T))) if use_rot else 0.0
    return q, iters, pos_err_norm, rot_err_norm


def solve_ik(
    side: str,
    target_pos: np.ndarray,
    target_rot: Optional[np.ndarray],
    q_init: np.ndarray,
    ee_offset_xyz: Optional[np.ndarray] = None,
    pos_weight: float = 1.0,
    rot_weight: float = 0.08,
    damping: float = 0.04,
    nullspace_gain: float = 0.05,
    max_iter: int = 200,
    pos_tol: float = 1e-3,
    rot_tol: float = 0.04,
) -> Tuple[np.ndarray, dict]:
    """Damped Least Squares 7-DoF IK with joint limits, nullspace pull, and polish pass."""
    lo, hi = joint_limits(side)
    q_ref = np.clip(np.asarray(q_init, dtype=float), lo, hi)
    target_pos = np.asarray(target_pos, dtype=float)
    use_rot = target_rot is not None

    q, iters, pos_err_norm, rot_err_norm = _solve_ik_pass(
        side, target_pos, target_rot, q_ref, q_ref, ee_offset_xyz,
        pos_weight, rot_weight, damping, nullspace_gain, max_iter, pos_tol, rot_tol,
    )
    if use_rot and pos_err_norm > 0.008:
        q, it2, pos_err_norm, rot_err_norm = _solve_ik_pass(
            side, target_pos, target_rot, q, q_ref, ee_offset_xyz,
            pos_weight, 0.02, damping, nullspace_gain, max_iter, pos_tol, rot_tol,
        )
        iters += it2
    if use_rot and pos_err_norm > 0.005:
        q, it3, pos_err_norm, rot_err_norm = _solve_ik_pass(
            side, target_pos, target_rot, q, q_ref, ee_offset_xyz,
            pos_weight, 0.005, damping, nullspace_gain, max_iter, pos_tol, rot_tol,
        )
        iters += it3

    p_fin, _, _ = forward_kinematics(side, q, ee_offset_xyz)
    converged = pos_err_norm <= max(pos_tol * 5.0, 0.008)

    info = {
        "converged": bool(converged),
        "iters": iters,
        "pos_err_m": round(pos_err_norm, 6),
        "rot_err_rad": round(rot_err_norm, 6),
        "max_dq_rad": round(float(np.max(np.abs(q - q_ref))), 4),
        "ee_pos": [round(float(x), 4) for x in p_fin],
    }
    return q, info
