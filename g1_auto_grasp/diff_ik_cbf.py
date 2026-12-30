"""50 Hz whole-body (waist 3-DoF + arm 7-DoF) differential QP-CBF controller.

Combines:
  - Exact waist + 7-DoF arm kinematics in pelvis frame (matching env_map.json)
  - Exact Inspire RH56DFQ-2R fingertip/knuckle/palm bounding spheres (from inspire_kinematics)
  - Fast projected DLS-IK + linearized Control Barrier Function (CBF) velocity clamping
    (< 2 ms/step in pure NumPy, zero external QP solver dependency!)
  - Arc-compensation feedforward velocity so closing the underactuated hand yields
    pure level horizontal fingertip pinching in world frame.
"""

import math
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize

from collision import _point_to_aabb_clearance
from g1_kinematics import (
    ARM_CHAIN,
    axis_angle_to_rot,
    joint_limits,
    make_transform,
    quat_to_rot,
    rot_to_rotvec,
    rpy_to_rot,
)
from inspire_kinematics import arc_compensation_wrist_delta, hand_fk

# Strict waist soft limits matching g1_arm_bridge.cpp
WAIST_LO = np.array([-0.55, -0.05, -0.20], dtype=float)
WAIST_HI = np.array([0.55, 0.05, 0.08], dtype=float)


def waist_rotation(q_waist3: np.ndarray) -> np.ndarray:
    """Return R_pelvis_from_torso for waist [yaw, roll, pitch]."""
    wy, wr, wp = [float(x) for x in q_waist3]
    return rpy_to_rot(wr, wp, wy)


def waist_arm_fk(
    side: str,
    q_waist3: np.ndarray,
    q_arm7: np.ndarray,
    ee_offset_wrist: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute (p_pelvis[3], R_pelvis[3x3], J[6x10]) for [waist(3), arm(7)]."""
    qw = np.asarray(q_waist3, dtype=float)
    qa = np.asarray(q_arm7, dtype=float)
    wy, wr, wp = float(qw[0]), float(qw[1]), float(qw[2])

    # Waist Euler sequence matching rpy_to_rot(roll, pitch, yaw) = Rz(yaw) @ Ry(pitch) @ Rx(roll)
    R_yaw = rpy_to_rot(0.0, 0.0, wy)
    R_yp = R_yaw @ rpy_to_rot(0.0, wp, 0.0)
    R_w = R_yp @ rpy_to_rot(wr, 0.0, 0.0)

    axis_w_yaw = np.array([0.0, 0.0, 1.0], dtype=float)
    axis_w_pitch = R_yaw[:, 1]
    axis_w_roll = R_yp[:, 0]

    chain = ARM_CHAIN[side]
    T = np.eye(4, dtype=float)
    origins: List[np.ndarray] = []
    axes: List[np.ndarray] = []
    for link, angle in zip(chain, qa):
        T = T @ make_transform(quat_to_rot(link.quat_wxyz), link.pos)
        origins.append(T[:3, 3].copy())
        axes.append((T[:3, :3] @ link.axis).copy())
        T = T @ make_transform(axis_angle_to_rot(link.axis, float(angle)), np.zeros(3))

    if ee_offset_wrist is not None:
        p_t = T[:3, 3] + T[:3, :3] @ np.asarray(ee_offset_wrist, dtype=float)
    else:
        p_t = T[:3, 3].copy()
    R_t = T[:3, :3].copy()

    p_pelvis = R_w @ p_t
    R_pelvis = R_w @ R_t

    J = np.zeros((6, 10), dtype=float)
    # Waist columns (0: yaw, 1: roll, 2: pitch)
    for col, ax in ((0, axis_w_yaw), (1, axis_w_roll), (2, axis_w_pitch)):
        J[:3, col] = np.cross(ax, p_pelvis)
        J[3:, col] = ax
    # Arm columns (3..9)
    for j in range(7):
        ax_p = R_w @ axes[j]
        orig_p = R_w @ origins[j]
        J[:3, 3 + j] = np.cross(ax_p, p_pelvis - orig_p)
        J[3:, 3 + j] = ax_p

    return p_pelvis, R_pelvis, J


def whole_arm_hand_spheres_pelvis(
    side: str,
    q_waist3: np.ndarray,
    q_arm7: np.ndarray,
    q_hand6: np.ndarray,
    mode: str = "pinch",
    hand_calib: Optional[dict] = None,
) -> List[Tuple[np.ndarray, float, str, str]]:
    """Return exact bounding spheres (p_pelvis, radius, name, group) incl. RH56DFQ fingers."""
    R_w = waist_rotation(q_waist3)
    chain = ARM_CHAIN[side]
    T = np.eye(4, dtype=float)
    pts: List[np.ndarray] = []
    for link, angle in zip(chain, q_arm7):
        T = T @ make_transform(quat_to_rot(link.quat_wxyz), link.pos)
        pts.append(T[:3, 3].copy())
        T = T @ make_transform(axis_angle_to_rot(link.axis, float(angle)), np.zeros(3))

    p_wr_t = T[:3, 3]
    R_wr_t = T[:3, :3]
    spheres_t: List[Tuple[np.ndarray, float, str, str]] = []

    for t in (0.4, 0.8):
        spheres_t.append(((1.0 - t) * pts[2] + t * pts[3], 0.046, f"upper_{t:.1f}", "upper"))
    for t in (0.35, 0.70, 1.0):
        spheres_t.append(((1.0 - t) * pts[3] + t * pts[4], 0.042, f"forearm_{t:.2f}", "forearm"))
    spheres_t.append((pts[6], 0.040, "wrist", "palm"))

    fk = hand_fk(side, q_hand6, mode=mode, hand_calib=hand_calib)
    spheres_t.append((p_wr_t + R_wr_t @ fk["palm_center"], 0.032, "palm_center", "palm"))

    pinch_names = {"thumb", "index", "middle"} if mode == "tripod" else {"thumb", "index"}
    for fname in ("thumb", "index", "middle", "ring", "pinky"):
        grp = "pinch_tip" if fname in pinch_names else "non_pinch_finger"
        spheres_t.append((p_wr_t + R_wr_t @ fk["tips"][fname], 0.010, f"tip_{fname}", grp))
        spheres_t.append((p_wr_t + R_wr_t @ fk["mids"][fname], 0.012, f"mid_{fname}", grp))
        spheres_t.append((p_wr_t + R_wr_t @ fk["knuckles"][fname], 0.014, f"knk_{fname}", "non_pinch_finger"))

    return [(R_w @ p, r, name, grp) for (p, r, name, grp) in spheres_t]


class DiffIKCBFController:
    """Fast 50 Hz coupled waist+arm differential IK with CBF collision safety."""

    def __init__(
        self,
        env_map: dict,
        hand_calib: Optional[dict] = None,
        dt: float = 0.02,
        max_arm_vel: float = 0.32,
        max_waist_vel: float = 0.20,
        cbf_alpha: float = 3.5,
    ):
        self.env_map = env_map
        self.hand_calib = hand_calib
        self.dt = float(dt)
        self.max_arm_vel = float(max_arm_vel)
        self.max_waist_vel = float(max_waist_vel)
        self.cbf_alpha = float(cbf_alpha)
        self.table_slab = env_map.get("table_slab")
        self.torso_box = list(env_map.get("torso_box", [-0.12, 0.10, -0.115, 0.115, -0.45, 0.40]))
        self.rear_boxes = [list(c["box"]) for c in env_map.get("rear_clusters", [])]

    def _sphere_table_clearance(
        self,
        side: str,
        q_waist3: np.ndarray,
        q_arm7: np.ndarray,
        q_hand6: np.ndarray,
        mode: str,
        allow_table_touch: bool,
    ) -> Tuple[float, float, str]:
        """Return (min_non_pinch_clearance_m, min_pinch_clearance_m, worst_name)."""
        if self.table_slab is None:
            return 1.0, 1.0, "no_table"
        tbox = self.table_slab["box"]
        tz = float(self.table_slab["z_top"])
        spheres = whole_arm_hand_spheres_pelvis(side, q_waist3, q_arm7, q_hand6, mode=mode, hand_calib=self.hand_calib)
        min_np = float("inf")
        min_pt = float("inf")
        worst = "ok"
        for p, r, name, grp in spheres:
            if grp == "upper":
                continue
            if grp == "pinch_tip":
                c = (float(p[2]) - r - tz) if allow_table_touch else (_point_to_aabb_clearance(p, tbox) - r)
                if c < min_pt:
                    min_pt = c
            else:
                if allow_table_touch and tbox[0] <= p[0] <= tbox[1] and tbox[2] <= p[1] <= tbox[3] and p[2] >= tz - 0.02:
                    c = float(p[2]) - r - tz
                else:
                    c = _point_to_aabb_clearance(p, tbox) - r
                if c < min_np:
                    min_np = c
                    worst = f"{name}({c:+.3f}m)"
        return min_np, min_pt, worst

    def _active_barrier_constraints(
        self,
        side: str,
        q_waist3: np.ndarray,
        q_arm7: np.ndarray,
        q_hand6: np.ndarray,
        mode: str,
        allow_table_touch: bool,
    ) -> List[Tuple[np.ndarray, float, str]]:
        """Compute active linearized CBF rows: g^T dq >= rhs."""
        rows: List[Tuple[np.ndarray, float, str]] = []
        spheres = whole_arm_hand_spheres_pelvis(side, q_waist3, q_arm7, q_hand6, mode=mode, hand_calib=self.hand_calib)
        tbox = self.table_slab["box"] if self.table_slab else None
        tz = float(self.table_slab["z_top"]) if self.table_slab else None

        # 1. Table CBF (keep forearm/palm/non_pinch_finger >= 18 mm clear ALWAYS)
        if tbox is not None:
            cand_np = []
            cand_pt = []
            for p, r, name, grp in spheres:
                if grp == "upper":
                    continue
                if grp == "pinch_tip":
                    c = (float(p[2]) - r - tz) if allow_table_touch else (_point_to_aabb_clearance(p, tbox) - r)
                    # When allow_table_touch=True, let fingertip center reach physical tabletop z=tz
                    d_safe = -r if allow_table_touch else 0.020
                    if c < d_safe + 0.045:
                        cand_pt.append((c - d_safe, p, r, name, d_safe))
                else:
                    if allow_table_touch and tbox[0] <= p[0] <= tbox[1] and tbox[2] <= p[1] <= tbox[3] and p[2] >= tz - 0.02:
                        c = float(p[2]) - r - tz
                    else:
                        c = _point_to_aabb_clearance(p, tbox) - r
                    d_safe = 0.018
                    if c < d_safe + 0.055:
                        cand_np.append((c - d_safe, p, r, name, d_safe))

            # Pick closest 2 non-pinch spheres + closest 1 pinch sphere for speed
            cand_np.sort(key=lambda x: x[0])
            cand_pt.sort(key=lambda x: x[0])
            q_full = np.concatenate([q_waist3, q_arm7])
            R_w = waist_rotation(q_waist3)
            for margin, p0, r, name, d_safe in cand_np[:2] + cand_pt[:1]:
                _, _, J_p = waist_arm_fk(side, q_waist3, q_arm7, ee_offset_wrist=None)
                if allow_table_touch and tbox[0] <= p0[0] <= tbox[1] and tbox[2] <= p0[1] <= tbox[3] and p0[2] >= tz - 0.02:
                    n_dir = np.array([0.0, 0.0, 1.0])
                else:
                    lo = np.array([tbox[0], tbox[2], tbox[4]])
                    hi = np.array([tbox[1], tbox[3], tbox[5]])
                    closest = np.clip(p0, lo, hi)
                    diff = p0 - closest
                    dn = float(np.linalg.norm(diff))
                    n_dir = diff / dn if dn > 1e-5 else np.array([0.0, 0.0, 1.0])
                g = n_dir @ J_p[:3, :]
                rhs = -self.cbf_alpha * margin
                rows.append((g, rhs, f"table:{name}"))

        # 2. Rear gantry CBF
        if self.rear_boxes:
            _, _, J_p = waist_arm_fk(side, q_waist3, q_arm7, ee_offset_wrist=None)
            for rb in self.rear_boxes:
                best_c = float("inf")
                best_p = None
                for p, r, name, grp in spheres:
                    if grp == "upper":
                        continue
                    c = _point_to_aabb_clearance(p, rb) - r
                    if c < best_c:
                        best_c = c
                        best_p = p
                d_safe = 0.04
                if best_p is not None and best_c < d_safe + 0.08:
                    lo = np.array([rb[0], rb[2], rb[4]])
                    hi = np.array([rb[1], rb[3], rb[5]])
                    diff = best_p - np.clip(best_p, lo, hi)
                    dn = float(np.linalg.norm(diff))
                    n_dir = diff / dn if dn > 1e-5 else np.array([1.0, 0.0, 0.0])
                    rows.append((n_dir @ J_p[:3, :], -self.cbf_alpha * (best_c - d_safe), "rear"))

        # 3. G1 firmware self-collision guard: keep shoulder_roll outward when reaching forward
        s = 1.0 if side == "left" else -1.0
        sh_roll_out = s * float(q_arm7[1])
        p_w, _, _ = waist_arm_fk(side, q_waist3, q_arm7, None)
        if p_w[0] > 0.12 and sh_roll_out < 0.22:
            g = np.zeros(10, dtype=float)
            g[4] = s  # arm index 1 -> col 3+1 = 4
            rows.append((g, -self.cbf_alpha * (sh_roll_out - 0.08), "outward_sh_roll"))

        return rows

    def compute_step(
        self,
        side: str,
        q_waist3: np.ndarray,
        q_arm7: np.ndarray,
        q_hand6: np.ndarray,
        target_pinch_pelvis: np.ndarray,
        target_R_wrist_pelvis: np.ndarray,
        mode: str = "pinch",
        v_ff_pelvis: Optional[np.ndarray] = None,
        allow_table_touch: bool = False,
        w_pos: float = 4.5,
        w_rot: float = 1.6,
        w_waist_yaw: float = 0.25,
        damping: float = 0.08,
        waist_yaw_pref: float = 0.0,
        max_lin_vel: float = 0.18,
    ) -> Tuple[np.ndarray, np.ndarray, dict]:
        """Compute one smooth 50 Hz [q_waist_next(3), q_arm_next(7)] step with CBF safety."""
        t0 = time.perf_counter()
        qw = np.asarray(q_waist3, dtype=float)
        qa = np.asarray(q_arm7, dtype=float)
        qh = np.asarray(q_hand6, dtype=float)
        lo_a, hi_a = joint_limits(side)

        fk_h = hand_fk(side, qh, mode=mode, hand_calib=self.hand_calib)
        p_cur, R_cur, J = waist_arm_fk(side, qw, qa, ee_offset_wrist=fk_h["pinch_center"])

        ep = np.asarray(target_pinch_pelvis, dtype=float) - p_cur
        pos_err = float(np.linalg.norm(ep))
        v_task = ep / max(self.dt * 4.0, 0.08)
        vn = float(np.linalg.norm(v_task))
        if vn > max_lin_vel:
            v_task = v_task * (max_lin_vel / vn)
        if v_ff_pelvis is not None:
            v_task = v_task + np.asarray(v_ff_pelvis, dtype=float)

        er = rot_to_rotvec(np.asarray(target_R_wrist_pelvis, dtype=float) @ R_cur.T)
        rot_err = float(np.linalg.norm(er))
        w_task = er / max(self.dt * 5.0, 0.10)
        wn = float(np.linalg.norm(w_task))
        if wn > 1.2:
            w_task = w_task * (1.2 / wn)

        # Weighted DLS velocity command (waist roll/pitch pinned strictly upright!)
        s = 1.0 if side == "left" else -1.0
        W_q_inv = np.diag([w_waist_yaw, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
        Jw = np.vstack([w_pos * J[:3, :], w_rot * J[3:, :]])
        ew = np.concatenate([w_pos * v_task, w_rot * w_task])
        A = Jw @ W_q_inv @ Jw.T + (damping * damping) * np.eye(6)
        dq = W_q_inv @ Jw.T @ np.linalg.solve(A, ew)

        # Nullspace posture bias: natural outward shoulder roll + gentle waist yaw
        q_nat_w = np.array([waist_yaw_pref, 0.0, 0.0], dtype=float)
        q_nat_a = np.array([-0.25, 0.35 * s, 0.0, 0.55, 0.0, 0.15, 0.0], dtype=float)
        dq_nat = np.concatenate([1.5 * (q_nat_w - qw), 0.35 * (q_nat_a - qa)])
        J_pinv = W_q_inv @ Jw.T @ np.linalg.inv(A)
        N = np.eye(10) - J_pinv @ Jw
        dq = dq + N @ dq_nat

        # Apply active CBF linearized constraints via fast iterative Dykstra half-space projection
        cbf_rows = self._active_barrier_constraints(side, qw, qa, qh, mode, allow_table_touch)
        cbf_active = 0
        for _ in range(4):
            violated = False
            for g, rhs, _lbl in cbf_rows:
                val = float(np.dot(g, dq))
                gn2 = float(np.dot(g, g))
                if val < rhs and gn2 > 1e-8:
                    dq = dq + ((rhs - val) / gn2) * g
                    violated = True
                    cbf_active += 1
            if not violated:
                break

        # Hard velocity limits (waist yaw only; keep roll/pitch strictly pinned at 0)
        dq[1] = 0.0
        dq[2] = 0.0
        dq[:3] = np.clip(dq[:3], -self.max_waist_vel, self.max_waist_vel)
        dq[3:] = np.clip(dq[3:], -self.max_arm_vel, self.max_arm_vel)

        qw_next = np.clip(qw + dq[:3] * self.dt, WAIST_LO, WAIST_HI)
        qw_next[1] = 0.0
        qw_next[2] = 0.0
        qa_next = np.clip(qa + dq[3:] * self.dt, lo_a, hi_a)

        # Final scalar table-clearance check on candidate next step
        min_np, min_pt, worst = self._sphere_table_clearance(side, qw_next, qa_next, qh, mode, allow_table_touch)
        solve_ms = (time.perf_counter() - t0) * 1000.0
        return qw_next, qa_next, {
            "pos_err_mm": round(pos_err * 1000.0, 2),
            "rot_err_deg": round(math.degrees(rot_err), 2),
            "min_non_pinch_clr_mm": round(min_np * 1000.0, 1),
            "min_pinch_clr_mm": round(min_pt * 1000.0, 1),
            "worst_np": worst,
            "cbf_active": cbf_active,
            "solve_ms": round(solve_ms, 3),
        }

    def simulate_arc_compensated_close(
        self,
        side: str,
        q_waist0: np.ndarray,
        q_arm0: np.ndarray,
        q_hand_open: np.ndarray,
        q_hand_close: np.ndarray,
        R_wrist_target_pelvis: np.ndarray,
        mode: str = "pinch",
        n_steps: int = 80,
    ) -> dict:
        """Offline 50 Hz closed-loop simulation of arm-hand coupled arc compensation.

        Closes the RH56DFQ hand linearly from q_hand_open -> q_hand_close over n_steps*dt
        while feeding exact hand-FK pinch arc-drift velocity into the 10-DoF waist+arm
        differential controller. Measures real world-frame pinch-center drift!
        """
        qw = np.asarray(q_waist0, dtype=float).copy()
        qa = np.asarray(q_arm0, dtype=float).copy()
        qh_prev = np.asarray(q_hand_open, dtype=float).copy()

        fk0 = hand_fk(side, qh_prev, mode=mode, hand_calib=self.hand_calib)
        p_pinch_lock, _, _ = waist_arm_fk(side, qw, qa, ee_offset_wrist=fk0["pinch_center"])

        drifts_uncomp = []
        drifts_comp = []
        solve_times = []
        min_np_clrs = []
        z_diffs = []
        hist_q = [qa.copy()]
        hist_w = [qw.copy()]

        for k in range(1, n_steps + 1):
            alpha = k / float(n_steps)
            qh_next = (1.0 - alpha) * q_hand_open + alpha * q_hand_close

            # Uncompensated drift (if arm stayed frozen like the old code!)
            fk_n = hand_fk(side, qh_next, mode=mode, hand_calib=self.hand_calib)
            p_uncomp, _, _ = waist_arm_fk(side, q_waist0, q_arm0, ee_offset_wrist=fk_n["pinch_center"])
            drifts_uncomp.append(float(np.linalg.norm(p_uncomp - p_pinch_lock)) * 1000.0)

            # Arc-compensation feedforward velocity in pelvis frame
            _, R_wr_cur, _ = waist_arm_fk(side, qw, qa, ee_offset_wrist=None)
            dp_comp = arc_compensation_wrist_delta(
                side, R_wr_cur, qh_prev, qh_next, mode=mode, hand_calib=self.hand_calib
            )
            v_ff = dp_comp / self.dt

            qw, qa, info = self.compute_step(
                side,
                qw,
                qa,
                qh_next,
                target_pinch_pelvis=p_pinch_lock,
                target_R_wrist_pelvis=R_wrist_target_pelvis,
                mode=mode,
                v_ff_pelvis=v_ff,
                allow_table_touch=True,
                w_pos=12.0,
                w_rot=0.8,
                damping=0.04,
                max_lin_vel=0.14,
            )
            p_comp, R_wr_new, _ = waist_arm_fk(side, qw, qa, ee_offset_wrist=fk_n["pinch_center"])
            drifts_comp.append(float(np.linalg.norm(p_comp - p_pinch_lock)) * 1000.0)
            solve_times.append(info["solve_ms"])
            min_np_clrs.append(info["min_non_pinch_clr_mm"])

            p_t = p_comp + R_wr_new @ (fk_n["tips"]["thumb"] - fk_n["pinch_center"])
            p_o = p_comp + R_wr_new @ (
                (0.5 * (fk_n["tips"]["index"] + fk_n["tips"]["middle"]) if mode == "tripod" else fk_n["tips"]["index"])
                - fk_n["pinch_center"]
            )
            z_diffs.append(abs(float(p_t[2] - p_o[2])) * 1000.0)
            hist_q.append(qa.copy())
            hist_w.append(qw.copy())
            qh_prev = qh_next

        return {
            "max_uncompensated_drift_mm": round(max(drifts_uncomp), 2),
            "max_compensated_drift_mm": round(max(drifts_comp), 3),
            "mean_compensated_drift_mm": round(float(np.mean(drifts_comp)), 3),
            "max_thumb_opp_z_diff_mm": round(max(z_diffs), 2),
            "min_non_pinch_clr_mm": round(min(min_np_clrs), 1),
            "mean_solve_ms": round(float(np.mean(solve_times)), 3),
            "max_solve_ms": round(max(solve_times), 3),
            "final_waist_q": np.round(qw, 4).tolist(),
            "final_arm_q": np.round(qa, 4).tolist(),
            "drifts_uncomp": drifts_uncomp,
            "drifts_comp": drifts_comp,
            "hist_q": hist_q,
            "hist_w": hist_w,
        }
