"""3D environment mapping for Unitree G1 using waist-sweep D435i + Livox MID-360.

Builds a voxel occupancy grid in the fixed waist=0 torso_link frame, extracts structured
keep-out boxes (tabletop slab + front/underside apron, torso box, rear/side obstacle
clusters such as the black gantry column), and saves diagnostic top-down/side-view plots.
"""

from collections import deque
import json
import math
from pathlib import Path
import time
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from g1_kinematics import rpy_to_rot, torso_from_d435_optical

# Nominal MID-360 position in torso_link (G1-29 URDF)
URDF_MID360_XYZ = np.array([0.0002835, 0.00003, 0.41818], dtype=float)

# Default bounding box for G1 torso & waist (waist=0 torso_link frame)
TORSO_BOX = [-0.12, 0.10, -0.115, 0.115, -0.45, 0.40]

# Workspace crop bounds for mapping voxels
MAP_BOUNDS = {
    "x_min": -0.80,
    "x_max": 1.00,
    "y_min": -0.85,
    "y_max": 0.85,
    "z_min": -0.50,
    "z_max": 0.65,
}


def rot_base_from_torso(waist_q: np.ndarray) -> np.ndarray:
    """Return 3x3 rotation mapping waist-pitched/yawed torso_link into fixed waist=0 frame.

    G1-29 waist joint order: [yaw (Z), roll (X), pitch (Y)].
    """
    yaw, roll, pitch = float(waist_q[0]), float(waist_q[1]), float(waist_q[2])
    cy, sy = math.cos(yaw), math.sin(yaw)
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=float)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=float)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=float)
    return rz @ rx @ ry


def depth_to_base_points(
    depth_m: np.ndarray,
    intr: dict,
    T_torso_opt: np.ndarray,
    waist_q: np.ndarray,
    stride: int = 4,
    min_z: float = 0.22,
    max_z: float = 1.50,
) -> np.ndarray:
    """Back-project aligned D435i depth image into fixed waist=0 torso_link frame."""
    h, w = depth_m.shape
    ys = np.arange(0, h, stride)
    xs = np.arange(0, w, stride)
    uu, vv = np.meshgrid(xs, ys)
    zz = depth_m[vv, uu]
    mask = np.isfinite(zz) & (zz >= min_z) & (zz <= max_z)
    if not np.any(mask):
        return np.zeros((0, 3), dtype=float)
    uu = uu[mask].astype(float)
    vv = vv[mask].astype(float)
    zz = zz[mask].astype(float)
    xx = (uu - float(intr["ppx"])) * zz / float(intr["fx"])
    yy = (vv - float(intr["ppy"])) * zz / float(intr["fy"])
    p_opt = np.stack([xx, yy, zz], axis=1)
    p_torso = p_opt @ T_torso_opt[:3, :3].T + T_torso_opt[:3, 3]
    R_bt = rot_base_from_torso(waist_q)
    return p_torso @ R_bt.T


def filter_robot_self(pts: np.ndarray) -> np.ndarray:
    """Remove points falling inside G1's own torso, head, and resting-arm cylinder."""
    if pts.shape[0] == 0:
        return pts
    inside = (
        (pts[:, 0] >= -0.18)
        & (pts[:, 0] <= 0.16)
        & (pts[:, 1] >= -0.30)
        & (pts[:, 1] <= 0.30)
        & (pts[:, 2] >= -0.45)
        & (pts[:, 2] <= 0.55)
    )
    return pts[~inside]


def crop_to_bounds(pts: np.ndarray, bounds: Optional[dict] = None) -> np.ndarray:
    if pts.shape[0] == 0:
        return pts
    b = bounds or MAP_BOUNDS
    mask = (
        (pts[:, 0] >= b["x_min"])
        & (pts[:, 0] <= b["x_max"])
        & (pts[:, 1] >= b["y_min"])
        & (pts[:, 1] <= b["y_max"])
        & (pts[:, 2] >= b["z_min"])
        & (pts[:, 2] <= b["z_max"])
    )
    return pts[mask]


def align_mid360_to_d435(
    lidar_pts: np.ndarray,
    d435_pts: np.ndarray,
    waist_q: Optional[np.ndarray] = None,
    match_dist: float = 0.05,
) -> Tuple[np.ndarray, dict]:
    """Align upside-down Livox MID-360 cloud to fixed waist=0 frame.

    Scores all 4 upside-down yaw hypotheses (Rx(pi) @ Rz(k*pi/2)) against D435i
    scene points (especially the tabletop slab) and returns the highest-overlap match.
    """
    if lidar_pts.shape[0] == 0:
        return np.zeros((0, 3), dtype=float), {"selected_yaw_deg": None, "scores": {}}

    wq = np.zeros(3) if waist_q is None else np.asarray(waist_q, dtype=float)
    R_bt = rot_base_from_torso(wq)

    # Subsample D435i reference points into a 5 cm voxel set for O(N) overlap scoring
    ref = d435_pts[
        (d435_pts[:, 0] > 0.12)
        & (d435_pts[:, 0] < 0.85)
        & (np.abs(d435_pts[:, 1]) < 0.70)
        & (d435_pts[:, 2] > -0.25)
        & (d435_pts[:, 2] < 0.35)
    ] if d435_pts.shape[0] > 0 else np.zeros((0, 3))
    cell = float(match_dist)
    ref_keys = set()
    if ref.shape[0] > 0:
        rk = np.floor(ref / cell).astype(int)
        for row in rk:
            ref_keys.add((int(row[0]), int(row[1]), int(row[2])))

    scores: Dict[str, int] = {}
    best_yaw = 0
    best_score = -1
    best_pts = None

    for yaw_deg in (0, 90, 180, 270):
        R_cand = rpy_to_rot(math.pi, 0.0, math.radians(float(yaw_deg)))
        p_t = lidar_pts @ R_cand.T + URDF_MID360_XYZ
        p_b = p_t @ R_bt.T
        p_f = filter_robot_self(crop_to_bounds(p_b))
        score = 0
        if ref_keys and p_f.shape[0] > 0:
            qk = np.floor(p_f / cell).astype(int)
            # Check exact voxel hit (fast, deterministic)
            seen = set()
            for row in qk:
                t = (int(row[0]), int(row[1]), int(row[2]))
                if t in ref_keys and t not in seen:
                    seen.add(t)
                    score += 1
        scores[f"rx180_rz{yaw_deg}"] = int(score)
        if score > best_score:
            best_score = score
            best_yaw = yaw_deg
            best_pts = p_f

    assert best_pts is not None
    info = {
        "selected": f"rx180_rz{best_yaw}",
        "selected_yaw_deg": best_yaw,
        "best_overlap_voxels": int(best_score),
        "scores": scores,
        "lidar_points_kept": int(best_pts.shape[0]),
    }
    return best_pts, info


def build_voxel_occupancy(
    d435_pts: np.ndarray,
    lidar_pts: np.ndarray,
    voxel_size: float = 0.02,
    min_d435_count: int = 3,
    min_lidar_count: int = 1,
) -> np.ndarray:
    """Return (M, 3) float centers of occupied voxels meeting per-sensor density thresholds."""
    vs = float(voxel_size)
    occupied = set()

    for pts, min_cnt in ((d435_pts, min_d435_count), (lidar_pts, min_lidar_count)):
        if pts is None or pts.shape[0] == 0:
            continue
        p = crop_to_bounds(filter_robot_self(pts))
        if p.shape[0] == 0:
            continue
        keys = np.floor(p / vs).astype(np.int32)
        uniq, counts = np.unique(keys, axis=0, return_counts=True)
        for k in uniq[counts >= min_cnt]:
            occupied.add((int(k[0]), int(k[1]), int(k[2])))

    if not occupied:
        return np.zeros((0, 3), dtype=float)
    arr = np.array(sorted(occupied), dtype=float)
    return (arr + 0.5) * vs


def extract_table_slab(
    voxels: np.ndarray,
    dist_thresh: float = 0.035,
    max_trials: int = 250,
    seed: int = 42,
) -> Optional[dict]:
    """Fit dominant horizontal tabletop plane in front of G1 and build a solid slab box."""
    if voxels.shape[0] < 15:
        return None
    front = voxels[
        (voxels[:, 0] > 0.10)
        & (voxels[:, 0] < 0.90)
        & (voxels[:, 2] > -0.25)
        & (voxels[:, 2] < 0.25)
    ]
    if front.shape[0] < 15:
        return None

    rng = np.random.default_rng(seed)
    n_pts = front.shape[0]
    best_inliers = None
    best_count = 0
    for _ in range(max_trials):
        idx = rng.choice(n_pts, size=3, replace=False)
        p0, p1, p2 = front[idx]
        normal = np.cross(p1 - p0, p2 - p0)
        norm = float(np.linalg.norm(normal))
        if norm < 1e-6:
            continue
        normal /= norm
        if abs(normal[2]) < 0.85:
            continue
        d = -float(np.dot(normal, p0))
        dists = np.abs(front @ normal + d)
        inliers = dists <= dist_thresh
        cnt = int(np.count_nonzero(inliers))
        if cnt > best_count:
            best_count = cnt
            best_inliers = inliers

    if best_inliers is None or best_count < 12:
        return None

    inl = front[best_inliers]
    z_top = float(np.median(inl[:, 2]))
    x_front = float(np.percentile(inl[:, 0], 2))
    x_back = float(min(0.95, np.percentile(inl[:, 0], 98)))
    y_min = float(max(-0.85, np.percentile(inl[:, 1], 1)))
    y_max = float(min(0.85, np.percentile(inl[:, 1], 99)))
    box = [
        round(x_front - 0.02, 4),
        round(x_back, 4),
        round(min(y_min - 0.02, -1.20), 4),
        round(max(y_max + 0.02, 1.20), 4),
        round(z_top - 0.16, 4),
        round(z_top + 0.015, 4),
    ]
    return {
        "z_top": round(z_top, 4),
        "x_front": round(x_front, 4),
        "x_back": round(x_back, 4),
        "y_min": round(y_min, 4),
        "y_max": round(y_max, 4),
        "inlier_count": int(best_count),
        "box": box,
    }


def extract_rear_clusters(
    voxels: np.ndarray,
    table_slab: Optional[dict],
    voxel_size: float = 0.02,
    min_cluster_voxels: int = 4,
) -> List[dict]:
    """Cluster dense obstacle voxels behind/beside G1 (e.g. gantry column, walls)."""
    if voxels.shape[0] == 0:
        return []
    vs = float(voxel_size)
    x_cut = (float(table_slab["x_front"]) - 0.04) if table_slab else 0.12
    mask = (voxels[:, 2] > -0.35) & (voxels[:, 2] < 0.60)
    if table_slab:
        by_min, by_max = float(table_slab["y_min"]), float(table_slab["y_max"])
        outside_table_xy = (voxels[:, 0] < x_cut) | (voxels[:, 1] < by_min - 0.06) | (voxels[:, 1] > by_max + 0.06)
    else:
        outside_table_xy = voxels[:, 0] < x_cut
    cand = voxels[mask & outside_table_xy]
    if cand.shape[0] < min_cluster_voxels:
        return []

    keys = np.floor(cand / vs).astype(int)
    key_set = {(int(k[0]), int(k[1]), int(k[2])) for k in keys}
    visited = set()
    neighbors = [
        (dx, dy, dz)
        for dx in (-1, 0, 1)
        for dy in (-1, 0, 1)
        for dz in (-1, 0, 1)
        if not (dx == 0 and dy == 0 and dz == 0)
    ]

    clusters = []
    for k in sorted(key_set):
        if k in visited:
            continue
        q = deque([k])
        visited.add(k)
        comp = []
        while q:
            cur = q.popleft()
            comp.append(cur)
            cx, cy, cz = cur
            for dx, dy, dz in neighbors:
                nk = (cx + dx, cy + dy, cz + dz)
                if nk in key_set and nk not in visited:
                    visited.add(nk)
                    q.append(nk)
        if len(comp) >= min_cluster_voxels:
            arr = (np.array(comp, dtype=float) + 0.5) * vs
            pad = vs * 0.5
            box = [
                round(float(arr[:, 0].min() - pad), 4),
                round(float(arr[:, 0].max() + pad), 4),
                round(float(arr[:, 1].min() - pad), 4),
                round(float(arr[:, 1].max() + pad), 4),
                round(float(arr[:, 2].min() - pad), 4),
                round(float(arr[:, 2].max() + pad), 4),
            ]
            clusters.append({"voxels": len(comp), "box": box})
    clusters.sort(key=lambda c: c["voxels"], reverse=True)
    return clusters[:20]


def save_env_map_plots(env_map: dict, out_dir: Path) -> Tuple[Path, Path]:
    """Render clean top-down (XY) and side-view (XZ) diagnostic images using OpenCV."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    vox = np.asarray(env_map.get("voxels", []), dtype=float)
    table = env_map.get("table_slab")
    rear = env_map.get("rear_clusters", [])
    torso = env_map.get("torso_box", TORSO_BOX)

    # --- Top-down XY plot (X up, Y left matching ROS robot view) ---
    W, H = 720, 720
    img_top = np.full((H, W, 3), 24, dtype=np.uint8)
    x_lo, x_hi = -0.85, 1.00
    y_lo, y_hi = -0.85, 0.85

    def xy_px(x: float, y: float) -> Tuple[int, int]:
        u = int(round((y_hi - y) / (y_hi - y_lo) * (W - 80) + 40))
        v = int(round((x_hi - x) / (x_hi - x_lo) * (H - 80) + 40))
        return u, v

    for g in np.arange(-0.6, 1.05, 0.2):
        cv2.line(img_top, xy_px(g, y_lo), xy_px(g, y_hi), (50, 50, 50), 1)
        cv2.putText(img_top, f"{g:.1f}", (4, xy_px(g, y_hi)[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (150, 150, 150), 1)
    for g in np.arange(-0.8, 0.85, 0.2):
        cv2.line(img_top, xy_px(x_lo, g), xy_px(x_hi, g), (50, 50, 50), 1)
        cv2.putText(img_top, f"{g:+.1f}", (xy_px(x_lo, g)[0] - 14, H - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (150, 150, 150), 1)

    # Occupied voxels colored by Z height
    if vox.shape[0] > 0:
        for p in vox:
            u, v = xy_px(p[0], p[1])
            if 0 <= u < W and 0 <= v < H:
                t = float(np.clip((p[2] + 0.30) / 0.80, 0.0, 1.0))
                col = (int(255 * (1 - t)), int(180 * t + 60), int(255 * t))
                cv2.circle(img_top, (u, v), 2, col, -1)

    if table:
        bx0, bx1, by0, by1, _, _ = table["box"]
        cv2.rectangle(img_top, xy_px(bx1, by1), xy_px(bx0, by0), (0, 220, 100), 2)
        cv2.putText(img_top, f"TABLE z={table['z_top']:+.3f} xF={table['x_front']:+.3f}", (xy_px(bx1, by1)[0] + 4, xy_px(bx1, by1)[1] + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 120), 1)

    for cl in rear:
        bx0, bx1, by0, by1, _, _ = cl["box"]
        cv2.rectangle(img_top, xy_px(bx1, by1), xy_px(bx0, by0), (0, 80, 255), 2)

    tx0, tx1, ty0, ty1, _, _ = torso
    cv2.rectangle(img_top, xy_px(tx1, ty1), xy_px(tx0, ty0), (255, 220, 0), 2)
    cv2.arrowedLine(img_top, xy_px(0.0, 0.0), xy_px(0.18, 0.0), (255, 255, 0), 2)
    cv2.putText(img_top, "TOP VIEW (XY, +X fwd up, +Y left)", (40, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1)
    top_path = out_dir / "env_map_top.jpg"
    cv2.imwrite(str(top_path), img_top)

    # --- Side view XZ (X right, Z up) ---
    Ws, Hs = 760, 560
    img_side = np.full((Hs, Ws, 3), 24, dtype=np.uint8)
    z_lo, z_hi = -0.50, 0.65

    def xz_px(x: float, z: float) -> Tuple[int, int]:
        u = int(round((x - x_lo) / (x_hi - x_lo) * (Ws - 80) + 40))
        v = int(round((z_hi - z) / (z_hi - z_lo) * (Hs - 80) + 40))
        return u, v

    for g in np.arange(-0.6, 1.05, 0.2):
        cv2.line(img_side, xz_px(g, z_lo), xz_px(g, z_hi), (50, 50, 50), 1)
        cv2.putText(img_side, f"{g:+.1f}", (xz_px(g, z_lo)[0] - 12, Hs - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (150, 150, 150), 1)
    for g in np.arange(-0.4, 0.65, 0.2):
        cv2.line(img_side, xz_px(x_lo, g), xz_px(x_hi, g), (50, 50, 50), 1)
        cv2.putText(img_side, f"{g:+.1f}", (4, xz_px(x_lo, g)[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (150, 150, 150), 1)

    if vox.shape[0] > 0:
        for p in vox:
            u, v = xz_px(p[0], p[2])
            if 0 <= u < Ws and 0 <= v < Hs:
                t = float(np.clip((p[1] + 0.65) / 1.30, 0.0, 1.0))
                col = (int(255 * (1 - t)), int(180), int(255 * t))
                cv2.circle(img_side, (u, v), 2, col, -1)

    if table:
        bx0, bx1, _, _, bz0, bz1 = table["box"]
        cv2.rectangle(img_side, xz_px(bx0, bz1), xz_px(bx1, bz0), (0, 220, 100), 2)
        cv2.putText(img_side, f"TABLE SLAB z=[{bz0:+.2f},{bz1:+.2f}]", (xz_px(bx0, bz1)[0] + 4, max(45, xz_px(bx0, bz1)[1] - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 255, 120), 1)

    for cl in rear:
        bx0, bx1, _, _, bz0, bz1 = cl["box"]
        cv2.rectangle(img_side, xz_px(bx0, bz1), xz_px(bx1, bz0), (0, 80, 255), 2)

    tx0, tx1, _, _, tz0, tz1 = torso
    cv2.rectangle(img_side, xz_px(tx0, tz1), xz_px(tx1, tz0), (255, 220, 0), 2)
    cv2.putText(img_side, "SIDE VIEW (XZ, +X fwd right, +Z up)", (40, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1)
    side_path = out_dir / "env_map_side.jpg"
    cv2.imwrite(str(side_path), img_side)
    return top_path, side_path


def load_env_map(path: Path) -> Optional[dict]:
    p = Path(path)
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def scan_environment(
    gw,
    calib: dict,
    yaw_angles_deg=(-32.0, -16.0, 0.0, 16.0, 32.0),
    pitch_deg: float = -8.0,
    use_lidar: bool = True,
    speed: float = 0.20,
    out_dir: Optional[Path] = None,
    map_path: Optional[Path] = None,
    voxel_size: float = 0.02,
) -> dict:
    """Rotate G1 waist to sweep D435i (+ optional MID-360) and save env_map.json."""
    st = gw.state()
    if not st.get("lowstate_valid"):
        raise RuntimeError(f"Gateway lowstate invalid: {st}")
    arm = np.asarray(st["arm_q"], dtype=float)
    # Require arms near rest so waist rotation never swings an extended arm into table
    rest_l = np.array([0.29, 0.14, 0.0, 0.98, 0.0, 0.0, 0.0])
    rest_r = np.array([0.29, -0.14, 0.0, 0.98, 0.0, 0.0, 0.0])
    max_dev = max(float(np.max(np.abs(arm[:7] - rest_l))), float(np.max(np.abs(arm[7:] - rest_r))))
    if max_dev > 0.55:
        raise RuntimeError(
            f"Arms are not near rest pose (max_dev={max_dev:.2f} rad > 0.55). "
            "Safely rest arms before waist sweep!"
        )

    T_torso_opt = torso_from_d435_optical(calib)
    d435_chunks: List[np.ndarray] = []
    stops = [(math.radians(y), 0.0, 0.0) for y in yaw_angles_deg]
    if abs(pitch_deg) > 0.5:
        stops.append((0.0, 0.0, math.radians(pitch_deg)))

    lidar_raw = np.zeros((0, 3), dtype=float)
    lidar_meta: dict = {}
    waist_at_lidar = np.zeros(3, dtype=float)

    try:
        for yaw_r, roll_r, pitch_r in stops:
            target = [yaw_r, roll_r, pitch_r]
            print(f"[scan-env] waist -> yaw={math.degrees(yaw_r):+.1f} deg, pitch={math.degrees(pitch_r):+.1f} deg")
            res = gw.waist_move(target, speed=speed, timeout_s=25.0)
            if not res.get("ok"):
                raise RuntimeError(f"waist_move({target}) failed: {res}")
            time.sleep(0.25)
            st_cur = gw.state()
            wq = np.asarray(st_cur["waist_q"], dtype=float)
            _, depth_m, intr, _ = gw.rgbd()
            pts = depth_to_base_points(depth_m, intr, T_torso_opt, wq, stride=4)
            if pts.shape[0] > 0:
                d435_chunks.append(pts)
            print(f"  captured {pts.shape[0]} D435i pts (actual waist_q={np.round(wq, 3).tolist()})")

        # Return waist to zero before capturing MID-360
        print("[scan-env] Returning waist -> [0, 0, 0]")
        res = gw.waist_move([0.0, 0.0, 0.0], speed=speed, timeout_s=25.0)
        if not res.get("ok"):
            raise RuntimeError(f"waist_move(zero) failed: {res}")
        time.sleep(0.3)
        st_z = gw.state()
        waist_at_lidar = np.asarray(st_z["waist_q"], dtype=float)

        if use_lidar:
            print("[scan-env] Capturing Livox MID-360 snapshot...")
            try:
                lidar_raw, lidar_meta = gw.lidar(frames=5, timeout_s=3.5)
                print(f"  MID-360 captured {lidar_raw.shape[0]} pts (frame_id={lidar_meta.get('frame_id')})")
            except Exception as e:
                print(f"  WARNING: MID-360 snapshot failed ({e}); continuing with D435i only.")
                lidar_meta = {"ok": False, "error": str(e)}
    finally:
        # Always attempt returning waist to 0 and releasing when arms are at rest
        try:
            gw.waist_move([0.0, 0.0, 0.0], speed=speed, timeout_s=15.0)
        except Exception:
            pass
        try:
            gw.arm_release()
        except Exception:
            pass

    d435_all = np.concatenate(d435_chunks, axis=0) if d435_chunks else np.zeros((0, 3), dtype=float)
    d435_all = crop_to_bounds(filter_robot_self(d435_all))

    lidar_aligned, align_info = align_mid360_to_d435(lidar_raw, d435_all, waist_q=waist_at_lidar)
    if use_lidar and lidar_raw.shape[0] > 0:
        print(f"[scan-env] MID-360 alignment: {align_info}")

    voxels = build_voxel_occupancy(d435_all, lidar_aligned, voxel_size=voxel_size)
    table_slab = extract_table_slab(voxels)
    rear_clusters = extract_rear_clusters(voxels, table_slab, voxel_size=voxel_size)

    env_map = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "frame": "torso_link_waist0",
        "voxel_size": float(voxel_size),
        "d435_point_count": int(d435_all.shape[0]),
        "lidar_meta": {k: v for k, v in lidar_meta.items() if k != "points_f32_zlib_b64"},
        "lidar_alignment": align_info,
        "voxel_count": int(voxels.shape[0]),
        "voxels": np.round(voxels, 3).tolist(),
        "table_slab": table_slab,
        "torso_box": list(TORSO_BOX),
        "rear_clusters": rear_clusters,
    }

    if map_path is not None:
        mp = Path(map_path)
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_text(json.dumps(env_map, indent=2) + "\n", encoding="utf-8")
        print(f"[scan-env] Saved env map -> {mp} (voxels={len(voxels)}, rear_clusters={len(rear_clusters)})")

    if out_dir is not None:
        top_p, side_p = save_env_map_plots(env_map, Path(out_dir))
        print(f"[scan-env] Saved plots -> {top_p} | {side_p}")

    return env_map
