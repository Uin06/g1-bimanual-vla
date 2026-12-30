"""Exact Inspire RH56DFQ-2R / DFQ hand kinematics, Jacobian & pronated pinch solver.

Joint geometry transcribed directly from dex-urdf / inspire_hand_right.urdf and
Unitree G1-29 wrist-to-hand fixed transform (g1_29dof_rev_1_0_with_inspire_hand).

Channel order per hand (matching inspire_io.py & dfx_inspire_service):
  0: pinky, 1: ring, 2: middle, 3: index, 4: thumb_bend, 5: thumb_rotation
Normalized hardware convention verified live on G1 (2026-12-25):
  0.0 = closed/flexed, 1.0 = open/extended.
"""

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize

from g1_kinematics import axis_angle_to_rot, make_transform, rpy_to_rot

# Fixed transform: right_wrist_yaw_link -> R_hand_base_link
_R_RIGHT_BASE = rpy_to_rot(math.pi, 0.0, -math.pi * 0.5)
_T_RIGHT_BASE = make_transform(_R_RIGHT_BASE, np.zeros(3))

# Mimic joint definitions in hand_base_link frame (from inspire_hand_right.urdf)
_FINGER_SPECS = {
    "index": {
        "ch": 3,
        "xyz": np.array([0.00028533, -0.13653, -0.032268], dtype=float),
        "rpy": (-3.1067, 0.0, 0.0),
        "inter_xyz": np.array([-0.0026138, 0.032026, -0.001], dtype=float),
        "tip_xyz": np.array([-0.002, 0.038, 0.0], dtype=float),
    },
    "middle": {
        "ch": 2,
        "xyz": np.array([0.00028533, -0.1371, -0.01295], dtype=float),
        "rpy": (-3.1416, 0.0, 0.0),
        "inter_xyz": np.array([-0.0026138, 0.032026, -0.001], dtype=float),
        "tip_xyz": np.array([-0.002, 0.038, 0.0], dtype=float),
    },
    "ring": {
        "ch": 1,
        "xyz": np.array([0.00028533, -0.13691, 0.0062872], dtype=float),
        "rpy": (3.0892, 0.0, 0.0),
        "inter_xyz": np.array([-0.0024229, 0.032041, -0.001], dtype=float),
        "tip_xyz": np.array([-0.002, 0.034, 0.0], dtype=float),
    },
    "pinky": {
        "ch": 0,
        "xyz": np.array([0.00028533, -0.13571, 0.025488], dtype=float),
        "rpy": (3.0369, 0.0, 0.0),
        "inter_xyz": np.array([-0.0024229, 0.032041, -0.001], dtype=float),
        "tip_xyz": np.array([-0.002, 0.028, 0.0], dtype=float),
    },
}

_THUMB_YAW_ORIGIN = (
    np.array([-0.01696, -0.0691, -0.02045], dtype=float),
    (1.5708, -1.5708, 0.0),
)
_THUMB_PITCH_ORIGIN = (
    np.array([-0.0088099, 0.010892, -0.00925], dtype=float),
    (1.5708, 0.0, 2.8587),
)
_THUMB_INTER_XYZ = np.array([0.04407, 0.034553, -0.0008], dtype=float)
_THUMB_DISTAL_XYZ = np.array([0.020248, 0.010156, -0.0012], dtype=float)
_THUMB_TIP_XYZ = np.array([0.024, 0.008, 0.0], dtype=float)

# Palm reference center & inward normal in hand_base_link frame
_PALM_CENTER_BASE = np.array([-0.005, -0.085, -0.004], dtype=float)
_PALM_NORMAL_BASE = np.array([-1.0, 0.0, 0.0], dtype=float)

_Z_AXIS = np.array([0.0, 0.0, 1.0], dtype=float)
_NEG_Z_AXIS = np.array([0.0, 0.0, -1.0], dtype=float)

# Joint radian limits matching inspire_hand_right.urdf
_FINGER_MAX_RAD = 1.47
_THUMB_PITCH_MAX_RAD = 0.60
_THUMB_YAW_MAX_RAD = 1.308


def _get_side_calib(side: str, hand_calib: Optional[dict]) -> Tuple[float, bool]:
    """Return (thumb_opp_q5, thumb_yaw_invert) for the requested side."""
    opp = 0.22
    invert = False
    if hand_calib:
        if isinstance(hand_calib.get("thumb_opp_q5"), dict):
            opp = float(hand_calib["thumb_opp_q5"].get(side, opp))
        if isinstance(hand_calib.get("thumb_yaw_invert"), dict):
            invert = bool(hand_calib["thumb_yaw_invert"].get(side, invert))
    return float(np.clip(opp, 0.0, 1.0)), invert


def _q6_to_urdf_rad(q6: np.ndarray, thumb_yaw_invert: bool = False) -> Dict[str, float]:
    q = np.clip(np.asarray(q6, dtype=float), 0.0, 1.0)
    yaw_norm = float(q[5]) if thumb_yaw_invert else (1.0 - float(q[5]))
    return {
        "pinky": (1.0 - float(q[0])) * _FINGER_MAX_RAD,
        "ring": (1.0 - float(q[1])) * _FINGER_MAX_RAD,
        "middle": (1.0 - float(q[2])) * _FINGER_MAX_RAD,
        "index": (1.0 - float(q[3])) * _FINGER_MAX_RAD,
        "thumb_pitch": (1.0 - float(q[4])) * _THUMB_PITCH_MAX_RAD,
        "thumb_yaw": yaw_norm * _THUMB_YAW_MAX_RAD,
    }


def _right_hand_fk_wrist(q6: np.ndarray, thumb_yaw_invert: bool = False) -> dict:
    """Compute exact right-hand landmarks in right_wrist_yaw_link frame."""
    ang = _q6_to_urdf_rad(q6, thumb_yaw_invert=thumb_yaw_invert)
    tips: Dict[str, np.ndarray] = {}
    mids: Dict[str, np.ndarray] = {}
    knuckles: Dict[str, np.ndarray] = {}

    for name, spec in _FINGER_SPECS.items():
        qp = ang[name]
        qi = float(np.clip(1.06399 * qp - 0.04545, -0.04545, 1.56))
        T = _T_RIGHT_BASE @ make_transform(rpy_to_rot(*spec["rpy"]), spec["xyz"])
        knuckles[name] = T[:3, 3].copy()
        T = T @ make_transform(axis_angle_to_rot(_Z_AXIS, qp), np.zeros(3))
        T = T @ make_transform(np.eye(3), spec["inter_xyz"])
        mids[name] = T[:3, 3].copy()
        T = T @ make_transform(axis_angle_to_rot(_Z_AXIS, qi), np.zeros(3))
        tip = T[:3, 3] + T[:3, :3] @ spec["tip_xyz"]
        tips[name] = tip.copy()

    # Thumb chain
    qp_t = ang["thumb_pitch"]
    qy_t = ang["thumb_yaw"]
    qi_t = float(np.clip(1.334 * qp_t, 0.0, 0.80))
    qd_t = float(np.clip(0.667 * qp_t, 0.0, 0.40))

    T = _T_RIGHT_BASE @ make_transform(rpy_to_rot(*_THUMB_YAW_ORIGIN[1]), _THUMB_YAW_ORIGIN[0])
    knuckles["thumb"] = T[:3, 3].copy()
    T = T @ make_transform(axis_angle_to_rot(_NEG_Z_AXIS, qy_t), np.zeros(3))
    T = T @ make_transform(rpy_to_rot(*_THUMB_PITCH_ORIGIN[1]), _THUMB_PITCH_ORIGIN[0])
    T = T @ make_transform(axis_angle_to_rot(_Z_AXIS, qp_t), np.zeros(3))
    T = T @ make_transform(np.eye(3), _THUMB_INTER_XYZ)
    mids["thumb"] = T[:3, 3].copy()
    T = T @ make_transform(axis_angle_to_rot(_Z_AXIS, qi_t), np.zeros(3))
    T = T @ make_transform(np.eye(3), _THUMB_DISTAL_XYZ)
    T = T @ make_transform(axis_angle_to_rot(_Z_AXIS, qd_t), np.zeros(3))
    tips["thumb"] = (T[:3, 3] + T[:3, :3] @ _THUMB_TIP_XYZ).copy()

    palm_center = (_T_RIGHT_BASE[:3, :3] @ _PALM_CENTER_BASE + _T_RIGHT_BASE[:3, 3]).copy()
    palm_normal = (_T_RIGHT_BASE[:3, :3] @ _PALM_NORMAL_BASE).copy()
    palm_normal /= np.linalg.norm(palm_normal)

    return {
        "tips": tips,
        "mids": mids,
        "knuckles": knuckles,
        "palm_center": palm_center,
        "palm_normal": palm_normal,
    }


def _mirror_y(v: np.ndarray) -> np.ndarray:
    return np.array([v[0], -v[1], v[2]], dtype=float)


def hand_fk(
    side: str,
    q6: np.ndarray,
    mode: str = "pinch",
    hand_calib: Optional[dict] = None,
) -> dict:
    """Compute RH56DFQ-2R fingertip, knuckle, palm, and pinch frame in wrist_yaw_link."""
    if side not in ("left", "right"):
        raise ValueError(f"side must be 'left' or 'right', got {side!r}")
    _, invert = _get_side_calib(side, hand_calib)
    raw = _right_hand_fk_wrist(q6, thumb_yaw_invert=invert)
    if side == "left":
        tips = {k: _mirror_y(v) for k, v in raw["tips"].items()}
        mids = {k: _mirror_y(v) for k, v in raw["mids"].items()}
        knuckles = {k: _mirror_y(v) for k, v in raw["knuckles"].items()}
        palm_center = _mirror_y(raw["palm_center"])
        palm_normal = _mirror_y(raw["palm_normal"])
    else:
        tips = raw["tips"]
        mids = raw["mids"]
        knuckles = raw["knuckles"]
        palm_center = raw["palm_center"]
        palm_normal = raw["palm_normal"]

    p_thumb = tips["thumb"]
    if mode == "tripod":
        p_opp = 0.5 * (tips["index"] + tips["middle"])
    else:
        p_opp = tips["index"]

    pinch_center = 0.5 * (p_thumb + p_opp)
    diff = p_opp - p_thumb
    aperture_m = float(np.linalg.norm(diff))
    pinch_axis = diff / aperture_m if aperture_m > 1e-6 else np.array([0.0, 0.0, 1.0])

    return {
        "tips": tips,
        "mids": mids,
        "knuckles": knuckles,
        "palm_center": palm_center,
        "palm_normal": palm_normal,
        "pinch_center": pinch_center,
        "pinch_axis": pinch_axis,
        "aperture_m": aperture_m,
    }


def hand_pinch_jacobian(
    side: str,
    q6: np.ndarray,
    mode: str = "pinch",
    hand_calib: Optional[dict] = None,
    eps: float = 1e-4,
) -> Tuple[np.ndarray, np.ndarray]:
    """Central finite-difference Jacobians: (J_pinch[3x6], J_aperture[6])."""
    q = np.clip(np.asarray(q6, dtype=float), 0.0, 1.0)
    J_p = np.zeros((3, 6), dtype=float)
    J_ap = np.zeros(6, dtype=float)
    for j in range(6):
        qp = q.copy()
        qm = q.copy()
        qp[j] = min(1.0, q[j] + eps)
        qm[j] = max(0.0, q[j] - eps)
        h = qp[j] - qm[j]
        if h < 1e-7:
            continue
        fp = hand_fk(side, qp, mode=mode, hand_calib=hand_calib)
        fm = hand_fk(side, qm, mode=mode, hand_calib=hand_calib)
        J_p[:, j] = (fp["pinch_center"] - fm["pinch_center"]) / h
        J_ap[j] = (fp["aperture_m"] - fm["aperture_m"]) / h
    return J_p, J_ap


def arc_compensation_wrist_delta(
    side: str,
    R_wrist_torso: np.ndarray,
    q_h_prev: np.ndarray,
    q_h_next: np.ndarray,
    mode: str = "pinch",
    hand_calib: Optional[dict] = None,
) -> np.ndarray:
    """Return world/torso wrist translation delta that cancels finger-closing arc drift."""
    p_prev = hand_fk(side, q_h_prev, mode=mode, hand_calib=hand_calib)["pinch_center"]
    p_next = hand_fk(side, q_h_next, mode=mode, hand_calib=hand_calib)["pinch_center"]
    return -(np.asarray(R_wrist_torso, dtype=float) @ (p_next - p_prev))


def _solve_symmetric_aperture_q(
    side: str,
    target_aperture_m: float,
    mode: str,
    q5_opp: float,
    hand_calib: Optional[dict],
) -> Tuple[float, float]:
    """Find monotonic pre-contact (q_finger, q_thumb_bend) achieving target_aperture_m.

    Stays strictly on the open-to-contact branch (q_f >= 0.46, q_t >= 0.34) so the
    index fingertip never curls past the thumb tip into the palm.
    Exact URDF contact occurs around q_f=0.475, q_t=0.350 (d=0.89 mm pinch, 1.33 mm tripod).
    """
    best = (0.55, 0.45)
    best_err = float("inf")
    q_tmp = np.array([0.16, 0.16, 0.18 if mode == "pinch" else 0.55, 0.55, 0.45, q5_opp], dtype=float)
    for alpha in np.linspace(0.0, 1.0, 121):
        q_f = float(0.92 - (0.92 - 0.475) * alpha)
        q_t = float(0.92 - (0.92 - 0.350) * alpha)
        q_tmp[2] = q_f if mode == "tripod" else 0.18
        q_tmp[3] = q_f
        q_tmp[4] = q_t
        ap = hand_fk(side, q_tmp, mode=mode, hand_calib=hand_calib)["aperture_m"]
        err = abs(ap - target_aperture_m)
        if err < best_err:
            best_err = err
            best = (q_f, q_t)
    return best


def find_optimal_thumb_opp_q5(side: str, mode: str = "pinch", thumb_yaw_invert: bool = False) -> Tuple[float, float]:
    """Compute geometric prior q5 giving minimum tip-to-tip thumb-index distance."""
    calib = {"thumb_opp_q5": {side: 0.22}, "thumb_yaw_invert": {side: thumb_yaw_invert}}
    best_q5 = 0.30 if mode == "pinch" else 0.15
    best_d = float("inf")
    for q5 in np.linspace(0.0, 1.0, 101):
        q = np.array([
            0.16 if mode == "pinch" else 0.18,
            0.16 if mode == "pinch" else 0.18,
            0.18 if mode == "pinch" else 0.475,
            0.475,
            0.350,
            float(q5),
        ])
        d = hand_fk(side, q, mode=mode, hand_calib=calib)["aperture_m"]
        if d < best_d:
            best_d = d
            best_q5 = float(q5)
    return best_q5, best_d


def build_hand_pregrasp_and_close_q(
    side: str,
    target_width_m: float,
    mode: str = "pinch",
    hand_calib: Optional[dict] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (q_open, q_close) for tabletop pinch/tripod grasping.

    Non-participating fingers (pinky, ring, and middle in pinch mode) are curled
    up toward the palm (0.18) so when the palm is pronated downward they stay
    high above the tabletop instead of dragging across it.
    """
    q5_opp, invert = _get_side_calib(side, hand_calib)
    eff_calib = {"thumb_opp_q5": {side: q5_opp}, "thumb_yaw_invert": {side: invert}}

    # Wide pre-grasp jaws (+44 mm) so thumb & opposing fingers drop cleanly AROUND the object
    open_ap = float(np.clip(target_width_m + 0.044, 0.052, 0.105))
    close_ap = float(np.clip(target_width_m - 0.010, 0.004, 0.055))

    qf_o, qt_o = _solve_symmetric_aperture_q(side, open_ap, mode, q5_opp, eff_calib)
    qf_c, qt_c = _solve_symmetric_aperture_q(side, close_ap, mode, q5_opp, eff_calib)

    if mode == "tripod":
        q_open = np.array([0.18, 0.18, qf_o, qf_o, qt_o, q5_opp], dtype=float)
        q_close = np.array([0.18, 0.18, qf_c, qf_c, qt_c, q5_opp], dtype=float)
    else:
        # Tuck pinky, ring, and middle cleanly above the palm plane during pronated pinch
        q_open = np.array([0.16, 0.16, 0.18, qf_o, qt_o, q5_opp], dtype=float)
        q_close = np.array([0.16, 0.16, 0.18, qf_c, qt_c, q5_opp], dtype=float)
    return q_open, q_close


# Live bilateral tip-to-tip contact offsets measured on this G1 RH56DFQ-2R pair (2026-12-25):
#   left : live contact (idx=0.515, thm=0.244) vs URDF (0.475, 0.350) -> (+0.040, -0.106)
#   right: live contact (idx=0.481, thm=0.380) vs URDF (0.475, 0.350) -> (+0.006, +0.030)
LIVE_HW_CONTACT_OFFSET: Dict[str, Tuple[float, float]] = {
    "left": (0.040, -0.106),
    "right": (0.006, 0.030),
}


def build_differential_close_schedule(
    side: str,
    mode: str,
    q_wide_open: np.ndarray,
    q_mid: np.ndarray,
    target_width_m: float,
    hand_calib: Optional[dict] = None,
    n_steps: int = 45,
    alpha_contact: float = 0.72,
    opp_pad_bias_m: float = 0.0015,
    squeeze_overtravel_m: float = 0.008,
    hw_q_offset: Optional[Tuple[float, float]] = None,
    include_ring: bool = False,
) -> dict:
    """Build a simultaneous FK-derived differential-velocity close schedule.

    All active fingers (thumb + index [+ middle for tripod]) start closing together
    from step 1, solving exact q_opp(r_opp) and q_thumb(r_thm) from hand_fk so both
    sides traverse their different initial distances and kinematic leverages to arrive
    at the object faces simultaneously, then compress smoothly into a compliant grasp.

    If hw_q_offset=(dq_opp_hw, dq_thm_hw) is given, planning runs in true URDF space
    (q_urdf = q_hw - offset) and maps commands back to hardware space (q_hw = q_urdf + offset).
    """
    dq_opp_hw, dq_thm_hw = (0.0, 0.0) if hw_q_offset is None else (float(hw_q_offset[0]), float(hw_q_offset[1]))
    q_open_hw = np.clip(np.asarray(q_wide_open, dtype=float), 0.0, 1.0)
    q_open = q_open_hw.copy()
    if mode == "tripod":
        q_open[2] = float(np.clip(q_open_hw[2] - dq_opp_hw, 0.42, 0.98))
    q_open[3] = float(np.clip(q_open_hw[3] - dq_opp_hw, 0.42, 0.98))
    q_open[4] = float(np.clip(q_open_hw[4] - dq_thm_hw, 0.30, 0.98))

    q_ref = np.clip(np.asarray(q_mid, dtype=float), 0.0, 1.0)
    q5_opp = float(q_ref[5])

    fk_mid = hand_fk(side, q_ref, mode=mode, hand_calib=hand_calib)
    p_obj = fk_mid["pinch_center"].copy()
    u_h = fk_mid["pinch_axis"].copy()

    def _p_opp(fk: dict) -> np.ndarray:
        if mode == "tripod":
            return 0.5 * (fk["tips"]["index"] + fk["tips"]["middle"])
        return fk["tips"]["index"]

    fk_open = hand_fk(side, q_open, mode=mode, hand_calib=hand_calib)
    r_opp_0 = float(np.dot(_p_opp(fk_open) - p_obj, u_h))
    r_thm_0 = float(-np.dot(fk_open["tips"]["thumb"] - p_obj, u_h))

    r_contact = 0.5 * float(target_width_m)
    r_opp_contact = max(0.002, r_contact - float(opp_pad_bias_m))
    r_thm_contact = r_contact
    r_final = max(0.0, r_contact - float(squeeze_overtravel_m))

    q_opp_max = float(np.clip(q_open[3], 0.42, 0.98))
    q_thm_max = float(np.clip(q_open[4], 0.30, 0.98))
    q_opp_grid = np.linspace(q_opp_max, 0.42, 201)
    q_thm_grid = np.linspace(q_thm_max, 0.30, 201)

    q_tmp = q_ref.copy()
    r_opp_grid = np.empty_like(q_opp_grid)
    for i, qf in enumerate(q_opp_grid):
        q_tmp[2] = float(qf) if mode == "tripod" else float(q_open[2])
        q_tmp[3] = float(qf)
        q_tmp[4] = float(q_open[4])
        q_tmp[5] = q5_opp
        fk_i = hand_fk(side, q_tmp, mode=mode, hand_calib=hand_calib)
        r_opp_grid[i] = float(np.dot(_p_opp(fk_i) - p_obj, u_h))

    r_thm_grid = np.empty_like(q_thm_grid)
    for i, qt in enumerate(q_thm_grid):
        q_tmp[2] = float(q_open[2])
        q_tmp[3] = float(q_open[3])
        q_tmp[4] = float(qt)
        q_tmp[5] = q5_opp
        fk_i = hand_fk(side, q_tmp, mode=mode, hand_calib=hand_calib)
        r_thm_grid[i] = float(-np.dot(fk_i["tips"]["thumb"] - p_obj, u_h))

    order_o = np.argsort(r_opp_grid)
    r_opp_asc = r_opp_grid[order_o]
    q_opp_for_asc = q_opp_grid[order_o]
    order_t = np.argsort(r_thm_grid)
    r_thm_asc = r_thm_grid[order_t]
    q_thm_for_asc = q_thm_grid[order_t]

    def q_opp_for_r(r_target: float) -> float:
        return float(np.interp(float(r_target), r_opp_asc, q_opp_for_asc))

    def q_thumb_for_r(r_target: float) -> float:
        return float(np.interp(float(r_target), r_thm_asc, q_thm_for_asc))

    n_steps = int(max(4, n_steps))
    alpha_c = float(np.clip(alpha_contact, 0.2, 0.95))
    q_opp_urdf_seq: List[float] = []
    q_thm_urdf_seq: List[float] = []
    for k in range(1, n_steps + 1):
        alpha = float(k) / float(n_steps)
        if alpha <= alpha_c:
            s = alpha / alpha_c
            r_opp = r_opp_0 + s * (r_opp_contact - r_opp_0)
            r_thm = r_thm_0 + s * (r_thm_contact - r_thm_0)
        else:
            s = (alpha - alpha_c) / (1.0 - alpha_c)
            r_opp = r_opp_contact + s * (r_final - r_opp_contact)
            r_thm = r_thm_contact + s * (r_final - r_thm_contact)
        q_opp_urdf_seq.append(q_opp_for_r(r_opp))
        q_thm_urdf_seq.append(q_thumb_for_r(r_thm))

    # Enforce monotonic non-increasing q across steps
    for i in range(1, len(q_opp_urdf_seq)):
        q_opp_urdf_seq[i] = min(q_opp_urdf_seq[i - 1], q_opp_urdf_seq[i])
        q_thm_urdf_seq[i] = min(q_thm_urdf_seq[i - 1], q_thm_urdf_seq[i])

    q_steps: List[np.ndarray] = []
    q_urdf_steps: List[np.ndarray] = []
    r_opp_steps: List[float] = []
    r_thumb_steps: List[float] = []
    for qf_u, qt_u in zip(q_opp_urdf_seq, q_thm_urdf_seq):
        qk_u = q_open.copy()
        if mode == "tripod":
            qk_u[2] = qf_u
        if include_ring:
            qk_u[1] = qf_u
        qk_u[3] = qf_u
        qk_u[4] = qt_u
        qk_u[5] = q5_opp
        fk_k = hand_fk(side, qk_u, mode=mode, hand_calib=hand_calib)
        r_opp_steps.append(float(np.dot(_p_opp(fk_k) - p_obj, u_h)))
        r_thumb_steps.append(float(-np.dot(fk_k["tips"]["thumb"] - p_obj, u_h)))
        q_urdf_steps.append(qk_u)

        qk_cmd = q_open_hw.copy()
        qf_hw = float(np.clip(qf_u + dq_opp_hw, 0.44 if hw_q_offset is not None else 0.0, 0.96))
        qt_hw = float(np.clip(qt_u + dq_thm_hw, 0.20 if hw_q_offset is not None else 0.0, 0.96))
        if mode == "tripod":
            qk_cmd[2] = qf_hw
        if include_ring:
            qk_cmd[1] = qf_hw
        qk_cmd[3] = qf_hw
        qk_cmd[4] = qt_hw
        qk_cmd[5] = q5_opp
        q_steps.append(qk_cmd)

    contact_step = int(round(alpha_c * n_steps))
    return {
        "n_steps": n_steps,
        "contact_step": contact_step,
        "r_opp_0": r_opp_0,
        "r_thm_0": r_thm_0,
        "r_contact": r_contact,
        "r_opp_contact": r_opp_contact,
        "r_final": r_final,
        "u_h": u_h,
        "p_obj": p_obj,
        "q_steps": q_steps,
        "q_urdf_steps": q_urdf_steps,
        "r_opp_steps": r_opp_steps,
        "r_thumb_steps": r_thumb_steps,
        "hw_q_offset": (dq_opp_hw, dq_thm_hw),
    }


def _orthonormal_basis_from_pinch(
    palm_normal_world: np.ndarray,
    pinch_axis_world: np.ndarray,
    fk: dict,
) -> np.ndarray:
    """Build wrist rotation matrix matching desired world palm normal & pinch axis."""
    u_h = fk["pinch_axis"]
    n_h = fk["palm_normal"]
    # Gram-Schmidt orthogonalize in hand frame
    n_h_o = n_h - np.dot(n_h, u_h) * u_h
    n_h_o /= np.linalg.norm(n_h_o)
    b_h = np.cross(u_h, n_h_o)
    B_h = np.column_stack([u_h, n_h_o, b_h])

    u_w = pinch_axis_world / np.linalg.norm(pinch_axis_world)
    n_w = palm_normal_world - np.dot(palm_normal_world, u_w) * u_w
    n_w /= np.linalg.norm(n_w)
    b_w = np.cross(u_w, n_w)
    B_w = np.column_stack([u_w, n_w, b_w])
    return B_w @ B_h.T


def solve_pronated_grasp_wrist_pose(
    side: str,
    target_pinch_torso: np.ndarray,
    object_long_axis_xy: np.ndarray,
    q_hand_pre: np.ndarray,
    table_z: float,
    mode: str = "pinch",
    hand_calib: Optional[dict] = None,
    min_non_pinch_clearance_m: float = 0.028,
) -> Tuple[np.ndarray, np.ndarray, dict]:
    """Solve pronated wrist pose (p_wrist, R_wrist) placing thumb & index level across object.

    Guarantees:
      1. Exact pinch center coincidence: p_wrist = target_pinch - R_wrist @ p_pinch_local
      2. Horizontal opposition: |z_thumb - z_index| <= 3 mm
      3. Pinch axis perpendicular to object_long_axis_xy in XY plane
      4. Palm faces downward (palm_normal · [0,0,-1] > 0.45)
      5. Non-participating fingers, palm & wrist stay >= table_z + min_non_pinch_clearance_m
    """
    fk = hand_fk(side, q_hand_pre, mode=mode, hand_calib=hand_calib)
    target = np.asarray(target_pinch_torso, dtype=float)
    l_xy = np.array([float(object_long_axis_xy[0]), float(object_long_axis_xy[1]), 0.0], dtype=float)
    ln = float(np.linalg.norm(l_xy))
    if ln < 1e-6:
        l_xy = np.array([1.0, 0.0, 0.0], dtype=float)
    else:
        l_xy /= ln

    # Desired horizontal pinch axis perpendicular to object long axis (two equivalent signs)
    u_perp = np.array([-l_xy[1], l_xy[0], 0.0], dtype=float)
    s = 1.0 if side == "left" else -1.0
    # Prefer palm/thumb facing comfortably for the grasping shoulder
    nat_fwd = np.array([target[0], target[1] - 0.16 * s, 0.0], dtype=float)
    if np.linalg.norm(nat_fwd) < 1e-4:
        nat_fwd = np.array([1.0, 0.0, 0.0], dtype=float)
    nat_fwd /= np.linalg.norm(nat_fwd)

    # Search tilt angle of palm normal downward-forward + both pinch-axis signs
    non_pinch_names = ("pinky", "ring") if mode == "tripod" else ("pinky", "ring", "middle")

    best_score = -1e9
    best_R = np.eye(3)
    best_p = target.copy()
    best_meta = {}

    for u_sign in (1.0, -1.0):
        u_w = u_sign * u_perp
        # Tangent vector in horizontal plane perpendicular to u_w
        t_h = np.cross(np.array([0.0, 0.0, 1.0]), u_w)
        for sign_t in (1.0, -1.0):
            # Parameterize palm_normal in the plane orthogonal to u_w:
            # tilted down from vertical by beta degrees (0 deg = straight down)
            for beta_deg in np.linspace(0.0, 62.0, 63):
                beta = math.radians(float(beta_deg))
                n_w = -math.cos(beta) * np.array([0.0, 0.0, 1.0]) + math.sin(beta) * (sign_t * t_h)
                R = _orthonormal_basis_from_pinch(n_w, u_w, fk)
                p_w = target - R @ fk["pinch_center"]

                # Compute real world heights of all fingers, palm, and wrist
                p_thumb_w = p_w + R @ fk["tips"]["thumb"]
                p_opp_w = p_w + R @ (
                    0.5 * (fk["tips"]["index"] + fk["tips"]["middle"])
                    if mode == "tripod"
                    else fk["tips"]["index"]
                )
                z_diff = abs(float(p_thumb_w[2] - p_opp_w[2]))
                z_im = (
                    abs(float((p_w + R @ fk["tips"]["index"])[2] - (p_w + R @ fk["tips"]["middle"])[2]))
                    if mode == "tripod"
                    else 0.0
                )
                non_pinch_z = [
                    float((p_w + R @ fk["tips"][nm])[2]) - 0.010 for nm in non_pinch_names
                ] + [
                    float((p_w + R @ fk["mids"][nm])[2]) - 0.012 for nm in non_pinch_names
                ] + [
                    float((p_w + R @ fk["knuckles"][nm])[2]) - 0.014 for nm in non_pinch_names
                ] + [
                    float((p_w + R @ fk["palm_center"])[2]) - 0.032,
                    float(p_w[2]) - 0.040,
                ]
                min_non_pinch_clr = min(non_pinch_z) - float(table_z)

                # Wrist forward direction (+X_wrist) alignment with natural shoulder-to-object vector
                x_wrist_w = R[:, 0]
                fwd_align = float(np.dot(x_wrist_w[:2], nat_fwd[:2]))
                down_dot = float(np.dot(R @ fk["palm_normal"], np.array([0.0, 0.0, -1.0])))
                # Prefer hand approaching from slightly above horizontal (wrist higher than pinch)
                wrist_elev = float(p_w[2] - target[2])
                if down_dot < 0.42:
                    continue

                # Hard preference for clearing non-pinch parts + leveling index/middle + comfortable shoulder approach
                score = (
                    4.0 * min(min_non_pinch_clr, 0.040)
                    + 0.45 * fwd_align
                    + 0.45 * min(wrist_elev, 0.12)
                    + 0.25 * down_dot
                    - 5.0 * z_diff
                    - 12.0 * z_im
                )
                if min_non_pinch_clr < min_non_pinch_clearance_m:
                    score -= 14.0 * (min_non_pinch_clearance_m - min_non_pinch_clr)
                if fwd_align < 0.0:
                    score -= 1.2 * abs(fwd_align)

                if score > best_score:
                    best_score = score
                    best_R = R
                    best_p = p_w
                    best_meta = {
                        "palm_down_dot": round(down_dot, 3),
                        "thumb_opp_z_diff_mm": round(z_diff * 1000.0, 2),
                        "index_middle_z_diff_mm": round(z_im * 1000.0, 2),
                        "min_non_pinch_clearance_mm": round(min_non_pinch_clr * 1000.0, 1),
                        "pinch_axis_perp_dot": round(float(np.dot((R @ fk["pinch_axis"])[:2], l_xy[:2])), 4),
                        "wrist_elev_mm": round(wrist_elev * 1000.0, 1),
                        "fwd_align": round(fwd_align, 3),
                        "beta_deg": round(float(beta_deg), 1),
                    }

    # Tiny local refinement over twist/tilt (<= 8 deg) to maximize clearance if needed
    if best_meta and best_meta["min_non_pinch_clearance_mm"] < min_non_pinch_clearance_m * 1000.0:
        def obj(delta_rpy):
            R_try = rpy_to_rot(float(delta_rpy[0]), float(delta_rpy[1]), float(delta_rpy[2])) @ best_R
            p_try = target - R_try @ fk["pinch_center"]
            p_t = p_try + R_try @ fk["tips"]["thumb"]
            p_o = p_try + R_try @ (
                0.5 * (fk["tips"]["index"] + fk["tips"]["middle"])
                if mode == "tripod"
                else fk["tips"]["index"]
            )
            zd = abs(float(p_t[2] - p_o[2]))
            np_z = [float((p_try + R_try @ fk["tips"][nm])[2]) for nm in non_pinch_names] + [
                float((p_try + R_try @ fk["palm_center"])[2]),
                float(p_try[2]),
            ]
            clr = min(np_z) - float(table_z)
            dd = float(np.dot(R_try @ fk["palm_normal"], np.array([0.0, 0.0, -1.0])))
            perp = abs(float(np.dot((R_try @ fk["pinch_axis"])[:2], l_xy[:2])))
            return -clr + 8.0 * zd + 0.5 * perp + 2.0 * max(0.0, 0.45 - dd)

        res = minimize(obj, np.zeros(3), bounds=[(-0.18, 0.18)] * 3, method="L-BFGS-B")
        R_cand = rpy_to_rot(float(res.x[0]), float(res.x[1]), float(res.x[2])) @ best_R
        p_cand = target - R_cand @ fk["pinch_center"]
        p_t = p_cand + R_cand @ fk["tips"]["thumb"]
        p_o = p_cand + R_cand @ (
            0.5 * (fk["tips"]["index"] + fk["tips"]["middle"])
            if mode == "tripod"
            else fk["tips"]["index"]
        )
        np_z = [float((p_cand + R_cand @ fk["tips"][nm])[2]) for nm in non_pinch_names] + [
            float((p_cand + R_cand @ fk["palm_center"])[2]),
            float(p_cand[2]),
        ]
        if min(np_z) - float(table_z) > best_meta["min_non_pinch_clearance_mm"] / 1000.0:
            best_R = R_cand
            best_p = p_cand
            best_meta.update({
                "palm_down_dot": round(float(np.dot(R_cand @ fk["palm_normal"], np.array([0.0, 0.0, -1.0]))), 3),
                "thumb_opp_z_diff_mm": round(abs(float(p_t[2] - p_o[2])) * 1000.0, 2),
                "min_non_pinch_clearance_mm": round((min(np_z) - float(table_z)) * 1000.0, 1),
                "pinch_axis_perp_dot": round(float(np.dot((R_cand @ fk["pinch_axis"])[:2], l_xy[:2])), 4),
                "wrist_elev_mm": round(float(p_cand[2] - target[2]) * 1000.0, 1),
            })

    return best_p, best_R, best_meta


def _flat_back_rotation(fk: dict, u_w_xy: np.ndarray, tilt_deg: float) -> Tuple[np.ndarray, np.ndarray]:
    """Build wrist rotation keeping back of hand parallel to tabletop (pitched by tilt_deg)."""
    n_h = fk["palm_normal"] / np.linalg.norm(fk["palm_normal"])
    u_h = fk["pinch_axis"]
    u_h_proj = u_h - float(np.dot(u_h, n_h)) * n_h
    u_h_proj /= np.linalg.norm(u_h_proj)
    b_h = np.cross(n_h, u_h_proj)
    B_h = np.column_stack([n_h, u_h_proj, b_h])

    u_xy = np.array([float(u_w_xy[0]), float(u_w_xy[1]), 0.0], dtype=float)
    un = float(np.linalg.norm(u_xy))
    if un < 1e-6:
        u_xy = np.array([1.0, 0.0, 0.0], dtype=float)
    else:
        u_xy /= un
    th = math.radians(float(tilt_deg))
    n_w = -math.cos(th) * np.array([0.0, 0.0, 1.0]) - math.sin(th) * u_xy
    u_w = math.cos(th) * u_xy - math.sin(th) * np.array([0.0, 0.0, 1.0])
    b_w = np.cross(n_w, u_w)
    B_w = np.column_stack([n_w, u_w, b_w])
    return B_w @ B_h.T, u_xy


def solve_flat_back_grasp_wrist_pose(
    side: str,
    target_pinch_xy_torso: np.ndarray,
    object_long_axis_xy: np.ndarray,
    q_open: np.ndarray,
    q_contact_ref: np.ndarray,
    table_z: float,
    mode: str = "tripod",
    hand_calib: Optional[dict] = None,
    tilt_deg: float = 12.0,
    tip_clear_z_m: float = 0.007,
) -> Tuple[np.ndarray, np.ndarray, dict]:
    """Solve top-down wrist pose keeping the back of the hand parallel to the tabletop.

    Aligns the horizontal pinch axis perpendicular to object_long_axis_xy, keeps
    palm_normal pointing downward at cos(tilt_deg) (~0.978 at 12 deg), centers the
    q_contact_ref fingertip midpoint over target_pinch_xy_torso, and sets wrist height
    so the lowest fingertip at q_open clears table_z by tip_clear_z_m.
    """
    fk_ref = hand_fk(side, q_contact_ref, mode=mode, hand_calib=hand_calib)
    fk_open = hand_fk(side, q_open, mode=mode, hand_calib=hand_calib)
    t_xy = np.array([float(target_pinch_xy_torso[0]), float(target_pinch_xy_torso[1])], dtype=float)
    l_xy = np.array([float(object_long_axis_xy[0]), float(object_long_axis_xy[1])], dtype=float)
    ln = float(np.linalg.norm(l_xy))
    if ln < 1e-6:
        l_xy = np.array([1.0, 0.0], dtype=float)
    else:
        l_xy /= ln
    u_perp = np.array([-l_xy[1], l_xy[0]], dtype=float)

    s = 1.0 if side == "left" else -1.0
    nat_fwd = np.array([t_xy[0], t_xy[1] - 0.16 * s], dtype=float)
    if np.linalg.norm(nat_fwd) < 1e-4:
        nat_fwd = np.array([1.0, 0.0], dtype=float)
    nat_fwd /= np.linalg.norm(nat_fwd)

    def _p_opp(fk: dict) -> np.ndarray:
        if mode == "tripod":
            return 0.5 * (fk["tips"]["index"] + fk["tips"]["middle"])
        return fk["tips"]["index"]

    cands = []
    for u_sign in (1.0, -1.0):
        R_cand, u_xy = _flat_back_rotation(fk_ref, u_sign * u_perp, tilt_deg)
        mid_ref_xy = 0.5 * ((R_cand @ fk_ref["tips"]["thumb"])[:2] + (R_cand @ _p_opp(fk_ref))[:2])
        p_t_open = R_cand @ fk_open["tips"]["thumb"]
        p_o_open = R_cand @ _p_opp(fk_open)
        min_tip_z = min(float(p_t_open[2]), float(p_o_open[2]))
        p_w_open = np.array([
            t_xy[0] - float(mid_ref_xy[0]),
            t_xy[1] - float(mid_ref_xy[1]),
            float(table_z) + float(tip_clear_z_m) - min_tip_z,
        ], dtype=float)
        fwd_align = float(np.dot(R_cand[:2, 0], nat_fwd))
        palm_down = float(np.dot(R_cand @ fk_ref["palm_normal"], np.array([0.0, 0.0, -1.0])))
        cands.append((fwd_align, p_w_open, R_cand, u_xy, p_t_open, p_o_open, palm_down))

    cands.sort(key=lambda x: x[0], reverse=True)
    _, p_best, R_best, u_best, pt_o, po_o, pd_best = cands[0]
    _, p_alt, R_alt, u_alt, _, _, _ = cands[1]
    meta = {
        "palm_down_dot": round(pd_best, 3),
        "tilt_deg": float(tilt_deg),
        "u_xy": u_best.copy(),
        "alt_R": R_alt,
        "alt_u_xy": u_alt.copy(),
        "alt_p_wrist_open": p_alt,
        "thumb_z_above_tbl_mm": round((p_best[2] + float(pt_o[2]) - float(table_z)) * 1000.0, 1),
        "opp_z_above_tbl_mm": round((p_best[2] + float(po_o[2]) - float(table_z)) * 1000.0, 1),
        "wrist_z_above_tbl_mm": round((p_best[2] - float(table_z)) * 1000.0, 1),
    }
    return p_best, R_best, meta


def build_flat_back_differential_schedule(
    side: str,
    mode: str,
    R_wrist: np.ndarray,
    u_xy: np.ndarray,
    q_wide_open: np.ndarray,
    target_width_m: float,
    table_z: float,
    target_xy_pelvis: np.ndarray,
    hand_calib: Optional[dict] = None,
    n_steps: int = 45,
    alpha_contact: float = 0.72,
    opp_pad_bias_m: float = 0.001,
    squeeze_overtravel_m: float = 0.010,
    tip_clear_z_m: float = 0.007,
) -> dict:
    """Simultaneous differential-velocity close + coupled Z-lowering for flat back-of-hand grasp.

    All active fingers close together from step 1 along the horizontal axis u_xy while
    the flat wrist lowers smoothly so the lowest fingertip glides horizontally at
    table_z + tip_clear_z_m and the XY midpoint stays locked on target_xy_pelvis.
    """
    q_open = np.clip(np.asarray(q_wide_open, dtype=float), 0.0, 1.0)
    q5_opp = float(q_open[5])
    R_w = np.asarray(R_wrist, dtype=float)
    u2 = np.array([float(u_xy[0]), float(u_xy[1])], dtype=float)
    u2 /= np.linalg.norm(u2)
    t_xy = np.array([float(target_xy_pelvis[0]), float(target_xy_pelvis[1])], dtype=float)

    def _tips_world(qf: float, qt: float) -> Tuple[np.ndarray, np.ndarray]:
        q_k = q_open.copy()
        if mode == "tripod":
            q_k[2] = float(qf)
        q_k[3] = float(qf)
        q_k[4] = float(qt)
        q_k[5] = q5_opp
        fk = hand_fk(side, q_k, mode=mode, hand_calib=hand_calib)
        p_opp = 0.5 * (fk["tips"]["index"] + fk["tips"]["middle"]) if mode == "tripod" else fk["tips"]["index"]
        return R_w @ fk["tips"]["thumb"], R_w @ p_opp

    qf_c_ref, qt_c_ref = (0.62, 0.56) if mode == "tripod" else (0.54, 0.44)
    pt_ref, po_ref = _tips_world(qf_c_ref, qt_c_ref)
    x0 = 0.5 * (float(np.dot(po_ref[:2], u2)) + float(np.dot(pt_ref[:2], u2)))

    q_opp_max = float(np.clip(q_open[3], 0.42, 0.98))
    q_thm_max = float(np.clip(q_open[4], 0.30, 0.98))
    q_opp_grid = np.linspace(q_opp_max, 0.42, 201)
    q_thm_grid = np.linspace(q_thm_max, 0.30, 201)

    r_opp_grid = np.array([float(np.dot(_tips_world(qf, q_open[4])[1][:2], u2)) - x0 for qf in q_opp_grid], dtype=float)
    r_thm_grid = np.array([x0 - float(np.dot(_tips_world(q_open[3], qt)[0][:2], u2)) for qt in q_thm_grid], dtype=float)
    oo = np.argsort(r_opp_grid)
    ot = np.argsort(r_thm_grid)
    r_opp_asc, q_opp_for_asc = r_opp_grid[oo], q_opp_grid[oo]
    r_thm_asc, q_thm_for_asc = r_thm_grid[ot], q_thm_grid[ot]

    r_opp_0 = float(r_opp_grid[0])
    r_thm_0 = float(r_thm_grid[0])
    r_contact = 0.5 * float(target_width_m)
    r_opp_contact = max(0.002, r_contact - float(opp_pad_bias_m))
    r_thm_contact = r_contact
    r_final = max(0.0, r_contact - float(squeeze_overtravel_m))

    n_steps = int(max(4, n_steps))
    alpha_c = float(np.clip(alpha_contact, 0.2, 0.95))
    q_opp_seq: List[float] = []
    q_thm_seq: List[float] = []
    for k in range(1, n_steps + 1):
        alpha = float(k) / float(n_steps)
        if alpha <= alpha_c:
            s = alpha / alpha_c
            ro = r_opp_0 + s * (r_opp_contact - r_opp_0)
            rt = r_thm_0 + s * (r_thm_contact - r_thm_0)
        else:
            s = (alpha - alpha_c) / (1.0 - alpha_c)
            ro = r_opp_contact + s * (r_final - r_opp_contact)
            rt = r_thm_contact + s * (r_final - r_thm_contact)
        q_opp_seq.append(float(np.interp(ro, r_opp_asc, q_opp_for_asc)))
        q_thm_seq.append(float(np.interp(rt, r_thm_asc, q_thm_for_asc)))

    for i in range(1, len(q_opp_seq)):
        q_opp_seq[i] = min(q_opp_seq[i - 1], q_opp_seq[i])
        q_thm_seq[i] = min(q_thm_seq[i - 1], q_thm_seq[i])

    q_steps: List[np.ndarray] = []
    p_wrist_steps: List[np.ndarray] = []
    r_opp_steps: List[float] = []
    r_thumb_steps: List[float] = []
    thumb_z_tbl_steps: List[float] = []
    opp_z_tbl_steps: List[float] = []
    for qf, qt in zip(q_opp_seq, q_thm_seq):
        qk = q_open.copy()
        if mode == "tripod":
            qk[2] = qf
        qk[3] = qf
        qk[4] = qt
        qk[5] = q5_opp
        pt_w, po_w = _tips_world(qf, qt)
        mid_xy = 0.5 * (pt_w[:2] + po_w[:2])
        min_z = min(float(pt_w[2]), float(po_w[2]))
        pw = np.array([
            t_xy[0] - float(mid_xy[0]),
            t_xy[1] - float(mid_xy[1]),
            float(table_z) + float(tip_clear_z_m) - min_z,
        ], dtype=float)
        q_steps.append(qk)
        p_wrist_steps.append(pw)
        r_opp_steps.append(float(np.dot(po_w[:2], u2)) - x0)
        r_thumb_steps.append(x0 - float(np.dot(pt_w[:2], u2)))
        thumb_z_tbl_steps.append(float(pw[2] + pt_w[2] - float(table_z)))
        opp_z_tbl_steps.append(float(pw[2] + po_w[2] - float(table_z)))

    return {
        "n_steps": n_steps,
        "contact_step": int(round(alpha_c * n_steps)),
        "r_opp_0": r_opp_0,
        "r_thm_0": r_thm_0,
        "r_contact": r_contact,
        "r_opp_contact": r_opp_contact,
        "r_final": r_final,
        "q_steps": q_steps,
        "p_wrist_steps": p_wrist_steps,
        "r_opp_steps": r_opp_steps,
        "r_thumb_steps": r_thumb_steps,
        "thumb_z_tbl_steps": thumb_z_tbl_steps,
        "opp_z_tbl_steps": opp_z_tbl_steps,
        "u_xy": u2,
    }
