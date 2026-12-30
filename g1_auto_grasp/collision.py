"""Whole-arm capsule/sphere collision checking & RRT-Connect planner for Unitree G1."""

import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from g1_kinematics import (
    ARM_CHAIN,
    axis_angle_to_rot,
    joint_limits,
    make_transform,
    quat_to_rot,
)


def arm_link_spheres(side: str, q7: np.ndarray) -> List[Tuple[np.ndarray, float, str, str]]:
    """Return bounding spheres (pos[3], radius, name, group) along the 7-DoF arm + RH56DFQ hand."""
    q = np.asarray(q7, dtype=float)
    if q.shape != (7,):
        raise ValueError(f"Expected 7 joint angles, got {q.shape}")
    chain = ARM_CHAIN[side]
    T = np.eye(4, dtype=float)
    pts: List[np.ndarray] = []
    for link, angle in zip(chain, q):
        T = T @ make_transform(quat_to_rot(link.quat_wxyz), link.pos)
        pts.append(T[:3, 3].copy())
        T = T @ make_transform(axis_angle_to_rot(link.axis, float(angle)), np.zeros(3))
    p_ee = T[:3, 3].copy()
    R_ee = T[:3, :3].copy()

    spheres: List[Tuple[np.ndarray, float, str, str]] = []
    # Upper arm: shoulder (pts[2]) -> elbow (pts[3])
    for t in (0.35, 0.70, 1.0):
        spheres.append(((1.0 - t) * pts[2] + t * pts[3], 0.048, f"upper_{t:.2f}", "upper"))
    # Forearm: elbow (pts[3]) -> wrist_roll (pts[4]) -> wrist_yaw (pts[6])
    for t in (0.33, 0.67, 1.0):
        spheres.append(((1.0 - t) * pts[3] + t * pts[4], 0.044, f"forearm_{t:.2f}", "forearm"))
    spheres.append((pts[6], 0.045, "wrist_yaw", "hand"))

    # RH56DFQ hand envelope (~20 cm long from wrist_yaw)
    for x_off, r in ((0.04, 0.045), (0.10, 0.046), (0.16, 0.046), (0.20, 0.042)):
        spheres.append((p_ee + R_ee @ np.array([x_off, 0.0, 0.0]), r, f"hand_{x_off:.2f}", "hand"))
    for y_off in (-0.035, 0.035):
        spheres.append((p_ee + R_ee @ np.array([0.12, y_off, 0.0]), 0.035, f"palm_{y_off:+.2f}", "hand"))
    return spheres


def _point_to_aabb_clearance(p: np.ndarray, box: List[float]) -> float:
    """Signed distance from point p to axis-aligned box [x0,x1,y0,y1,z0,z1] (negative = inside)."""
    lo = np.array([box[0], box[2], box[4]], dtype=float)
    hi = np.array([box[1], box[3], box[5]], dtype=float)
    closest = np.clip(p, lo, hi)
    diff = p - closest
    dist_out = float(np.linalg.norm(diff))
    if dist_out > 0.0:
        return dist_out
    # Inside box: negative distance to nearest face
    d_faces = np.minimum(p - lo, hi - p)
    return -float(np.min(d_faces))


class EnvCollisionChecker:
    def __init__(
        self,
        env_map: dict,
        safety_margin: float = 0.02,
        check_voxels: bool = True,
    ):
        self.env_map = env_map
        self.margin = float(safety_margin)
        self.table_slab = env_map.get("table_slab")
        self.torso_box = list(env_map.get("torso_box", [-0.12, 0.10, -0.115, 0.115, -0.45, 0.40]))
        self.rear_boxes: List[List[float]] = [list(c["box"]) for c in env_map.get("rear_clusters", [])]
        raw_vox = env_map.get("voxels", [])
        self.voxels = np.asarray(raw_vox, dtype=float) if (check_voxels and len(raw_vox) > 0) else np.zeros((0, 3), dtype=float)
        self.voxel_half = 0.5 * float(env_map.get("voxel_size", 0.02))

    def check_config(
        self,
        side: str,
        q7: np.ndarray,
        allow_table_top_grasp: bool = False,
    ) -> Tuple[bool, float, str]:
        lo, hi = joint_limits(side)
        q = np.asarray(q7, dtype=float)
        if np.any(q < lo - 1e-4) or np.any(q > hi + 1e-4):
            return False, -1.0, "joint_limit"

        spheres = arm_link_spheres(side, q)
        min_clear = float("inf")
        worst_reason = "ok"

        tbox = self.table_slab["box"] if self.table_slab else None
        tz_top = float(self.table_slab["z_top"]) if self.table_slab else None

        # Filter voxels once if allow_table_top_grasp (ignore voxels sitting on tabletop surface)
        vox = self.voxels
        if allow_table_top_grasp and tz_top is not None and vox.shape[0] > 0:
            vox = vox[vox[:, 2] <= tz_top - 0.025]

        for pos, rad, name, group in spheres:
            # 1. Torso self-collision (forearm & hand only; upper arm mounts on torso)
            if group in ("forearm", "hand"):
                c = _point_to_aabb_clearance(pos, self.torso_box) - rad
                if c < min_clear:
                    min_clear = c
                    worst_reason = f"{name}_hits_torso({c:+.3f}m)"
                if c < 0.0:
                    return False, c, worst_reason

            # 2. Table slab (tabletop + front edge + underside apron)
            if tbox is not None and group in ("forearm", "hand"):
                if not (allow_table_top_grasp and tz_top is not None and pos[2] > tz_top - 0.015):
                    c = _point_to_aabb_clearance(pos, tbox) - (rad + self.margin)
                    if c < min_clear:
                        min_clear = c
                        worst_reason = f"{name}_hits_table({c:+.3f}m)"
                    if c < 0.0:
                        return False, c, worst_reason

            # 3. Rear/side obstacle clusters (gantry column, walls, side tables)
            for idx, rbox in enumerate(self.rear_boxes):
                c = _point_to_aabb_clearance(pos, rbox) - (rad + self.margin)
                if c < min_clear:
                    min_clear = c
                    worst_reason = f"{name}_hits_cluster{idx}({c:+.3f}m)"
                if c < 0.0:
                    return False, c, worst_reason

            # 4. Vectorized voxel occupancy distance
            if vox.shape[0] > 0 and group in ("forearm", "hand"):
                dists = np.linalg.norm(vox - pos, axis=1)
                c = float(dists.min()) - (rad + self.voxel_half + self.margin * 0.5)
                if c < min_clear:
                    min_clear = c
                    worst_reason = f"{name}_hits_voxel({c:+.3f}m)"
                if c < 0.0:
                    return False, c, worst_reason

        return True, min_clear, worst_reason

    def check_segment(
        self,
        side: str,
        q0: np.ndarray,
        q1: np.ndarray,
        step_rad: float = 0.04,
        allow_table_top_grasp: bool = False,
        other_q: Optional[np.ndarray] = None,
    ) -> Tuple[bool, str]:
        a = np.asarray(q0, dtype=float)
        b = np.asarray(q1, dtype=float)
        dist = float(np.max(np.abs(b - a)))
        n = max(2, int(math.ceil(dist / max(step_rad, 0.01))) + 1)
        for i in range(n):
            t = i / float(n - 1)
            q = (1.0 - t) * a + t * b
            ok, _, reason = self.check_config(side, q, allow_table_top_grasp=allow_table_top_grasp)
            if not ok:
                return False, f"t={t:.2f}:{reason}"
            if other_q is not None:
                ql, qr = (q, other_q) if side == "left" else (other_q, q)
                if not self.check_dual_clearance(ql, qr):
                    return False, f"t={t:.2f}:dual_arm_proximity"
        return True, "ok"

    def check_dual_clearance(
        self,
        q_left: np.ndarray,
        q_right: np.ndarray,
        min_dist: float = 0.03,
    ) -> bool:
        sl = [s for s in arm_link_spheres("left", q_left) if s[3] in ("forearm", "hand")]
        sr = [s for s in arm_link_spheres("right", q_right) if s[3] in ("forearm", "hand")]
        for pl, rl, _, _ in sl:
            for pr, rr, _, _ in sr:
                if float(np.linalg.norm(pl - pr)) < (rl + rr + min_dist):
                    return False
        return True

    def _candidate_waypoints(self, side: str) -> List[np.ndarray]:
        s = 1.0 if side == "left" else -1.0
        cands = [
            # High above front tabletop
            np.array([-0.85, 0.35 * s, 0.0, 0.35, 0.0, 0.25, 0.0]),
            # Higher tucked shoulder clearance
            np.array([-1.05, 0.55 * s, 0.0, 0.65, 0.0, 0.10, 0.0]),
            # Outward-yaw lift & pull-back clearance (stays strictly behind wide table front edge)
            np.array([0.05, 1.20 * s, 0.80 * s, 0.70, 0.0, 0.0, 0.0]),
            np.array([0.35, 1.10 * s, 0.35 * s, 1.05, 0.0, 0.0, 0.0]),
            # Wide high out-to-side
            np.array([-0.55, 1.15 * s, 0.0, 0.55, 0.0, 0.0, 0.0]),
            # Wide mid-height behind table edge (only used if clear of rear gantry!)
            np.array([0.20, 1.05 * s, 0.0, 1.00, 0.0, 0.0, 0.0]),
            # Gentle elevated elbow-tucked swing
            np.array([-0.25, 0.65 * s, 0.0, 0.90, 0.0, 0.0, 0.0]),
            # Shoulder-forward raised arc
            np.array([-0.65, 0.85 * s, 0.0, 0.85, 0.0, 0.0, 0.0]),
            # Rest-side slightly abducted
            np.array([0.25, 0.55 * s, 0.0, 1.00, 0.0, 0.0, 0.0]),
        ]
        lo, hi = joint_limits(side)
        return [np.clip(c, lo, hi) for c in cands]

    def _shortcut_smooth(
        self,
        side: str,
        path: List[np.ndarray],
        allow_table_top_grasp: bool,
        other_q: Optional[np.ndarray],
    ) -> List[np.ndarray]:
        if len(path) <= 2:
            return path
        out = list(path)
        improved = True
        while improved and len(out) > 2:
            improved = False
            i = 0
            while i < len(out) - 2:
                ok, _ = self.check_segment(
                    side, out[i], out[i + 2],
                    allow_table_top_grasp=allow_table_top_grasp,
                    other_q=other_q,
                )
                if ok:
                    del out[i + 1]
                    improved = True
                else:
                    i += 1
        return out

    def plan_safe_path(
        self,
        side: str,
        q_start: np.ndarray,
        q_goal: np.ndarray,
        other_q: Optional[np.ndarray] = None,
        allow_table_top_grasp: bool = False,
        max_nodes: int = 500,
        seed: int = 42,
    ) -> Tuple[Optional[List[np.ndarray]], dict]:
        qs = np.asarray(q_start, dtype=float)
        qg = np.asarray(q_goal, dtype=float)

        ok_goal, clr_g, r_g = self.check_config(side, qg, allow_table_top_grasp=allow_table_top_grasp)
        if not ok_goal:
            return None, {"method": "none", "error": f"goal in collision: {r_g}", "goal_clearance": round(clr_g, 4)}

        # 1. Direct segment
        ok_dir, r_dir = self.check_segment(side, qs, qg, allow_table_top_grasp=allow_table_top_grasp, other_q=other_q)
        if ok_dir:
            return [qs, qg], {"method": "direct", "waypoints": 1}

        # 2. Structured 1-waypoint and 2-waypoint clearance paths
        cands = [c for c in self._candidate_waypoints(side) if self.check_config(side, c, allow_table_top_grasp=False)[0]]
        for wp in cands:
            ok1, _ = self.check_segment(side, qs, wp, allow_table_top_grasp=allow_table_top_grasp, other_q=other_q)
            if not ok1:
                continue
            ok2, _ = self.check_segment(side, wp, qg, allow_table_top_grasp=allow_table_top_grasp, other_q=other_q)
            if ok2:
                return [qs, wp, qg], {"method": "structured_1wp", "waypoints": 2}

        for wp1 in cands:
            ok1, _ = self.check_segment(side, qs, wp1, allow_table_top_grasp=allow_table_top_grasp, other_q=other_q)
            if not ok1:
                continue
            for wp2 in cands:
                if np.allclose(wp1, wp2):
                    continue
                ok2, _ = self.check_segment(side, wp1, wp2, allow_table_top_grasp=False, other_q=other_q)
                if not ok2:
                    continue
                ok3, _ = self.check_segment(side, wp2, qg, allow_table_top_grasp=allow_table_top_grasp, other_q=other_q)
                if ok3:
                    return [qs, wp1, wp2, qg], {"method": "structured_2wp", "waypoints": 3}

        # 3. Seeded RRT-Connect in 7-DoF arm space (natural posture range)
        rng = np.random.default_rng(seed)
        s = 1.0 if side == "left" else -1.0
        lo_nat = np.array([-1.6, -0.15 if side == "left" else -1.55, -0.8, -0.35, -1.2, -0.6, -0.9])
        hi_nat = np.array([0.8, 1.55 if side == "left" else 0.15, 0.8, 1.65, 1.2, 1.5, 0.9])
        lo, hi = joint_limits(side)
        lo_s = np.maximum(lo, np.minimum(lo_nat, np.minimum(qs, qg) - 0.1))
        hi_s = np.minimum(hi, np.maximum(hi_nat, np.maximum(qs, qg) + 0.1))
        _ = s

        def steer(a: np.ndarray, b: np.ndarray, step: float = 0.22) -> np.ndarray:
            d = b - a
            m = float(np.max(np.abs(d)))
            if m <= step:
                return b.copy()
            return a + d * (step / m)

        tree_a: List[np.ndarray] = [qs]
        parent_a: List[int] = [-1]
        tree_b: List[np.ndarray] = [qg]
        parent_b: List[int] = [-1]
        swapped = False

        for _ in range(max_nodes):
            q_rand = rng.uniform(lo_s, hi_s)
            dists_a = [float(np.linalg.norm(n - q_rand)) for n in tree_a]
            ia = int(np.argmin(dists_a))
            q_new = steer(tree_a[ia], q_rand)
            ok_seg, _ = self.check_segment(side, tree_a[ia], q_new, step_rad=0.06, allow_table_top_grasp=allow_table_top_grasp, other_q=other_q)
            if not ok_seg:
                tree_a, tree_b = tree_b, tree_a
                parent_a, parent_b = parent_b, parent_a
                swapped = not swapped
                continue
            tree_a.append(q_new)
            parent_a.append(ia)
            new_idx_a = len(tree_a) - 1

            # Greedy connect tree_b toward q_new
            dists_b = [float(np.linalg.norm(n - q_new)) for n in tree_b]
            ib = int(np.argmin(dists_b))
            cur_b = ib
            connected = False
            for _step in range(10):
                q_try = steer(tree_b[cur_b], q_new)
                ok_b, _ = self.check_segment(side, tree_b[cur_b], q_try, step_rad=0.06, allow_table_top_grasp=allow_table_top_grasp, other_q=other_q)
                if not ok_b:
                    break
                tree_b.append(q_try)
                parent_b.append(cur_b)
                cur_b = len(tree_b) - 1
                if float(np.max(np.abs(q_try - q_new))) < 1e-4:
                    connected = True
                    break

            if connected:
                def trace(tree, parent, idx):
                    seq = []
                    while idx != -1:
                        seq.append(tree[idx])
                        idx = parent[idx]
                    seq.reverse()
                    return seq

                pa = trace(tree_a, parent_a, new_idx_a)
                pb = trace(tree_b, parent_b, cur_b)
                if swapped:
                    full = pb + list(reversed(pa[:-1]))
                else:
                    full = pa + list(reversed(pb[:-1]))
                smooth = self._shortcut_smooth(side, full, allow_table_top_grasp, other_q)
                return smooth, {"method": "rrt_connect", "raw_nodes": len(full), "waypoints": len(smooth) - 1}

            tree_a, tree_b = tree_b, tree_a
            parent_a, parent_b = parent_b, parent_a
            swapped = not swapped

        return None, {"method": "rrt_connect", "error": f"no collision-free path found (direct failed: {r_dir})"}
