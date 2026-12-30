"""Tabletop RANSAC plane fitting and ray-plane grasp localization for D435i RGB-D.

Because D435i exhibits depth holes on small dark/metallic USB connectors at 0.5-0.8 m,
we fit the dominant supporting table plane with RANSAC and intersect the VLM pixel ray
with (table_plane + object_height_m), cross-checking local median valid depth when present.
"""

import base64
import math
from typing import Dict, Optional, Tuple
import zlib

import numpy as np


def decode_depth_z16(depth_b64: str, width: int, height: int, depth_scale: float) -> np.ndarray:
    raw = zlib.decompress(base64.b64decode(depth_b64))
    arr = np.frombuffer(raw, dtype=np.uint16).reshape((height, width))
    return arr.astype(np.float32) * float(depth_scale)


def pixel_ray_optical(u: float, v: float, intr: Dict[str, float]) -> np.ndarray:
    """Return unnormalized optical-frame ray direction with z=1."""
    x = (float(u) - float(intr["ppx"])) / float(intr["fx"])
    y = (float(v) - float(intr["ppy"])) / float(intr["fy"])
    return np.array([x, y, 1.0], dtype=float)


def backproject_depth(
    depth_m: np.ndarray,
    intr: Dict[str, float],
    stride: int = 4,
    min_z: float = 0.20,
    max_z: float = 1.50,
) -> np.ndarray:
    """Subsample valid depth pixels into (N, 3) points in camera optical frame."""
    h, w = depth_m.shape
    ys = np.arange(0, h, stride)
    xs = np.arange(0, w, stride)
    uu, vv = np.meshgrid(xs, ys)
    zz = depth_m[vv, uu]
    mask = np.isfinite(zz) & (zz >= min_z) & (zz <= max_z)
    uu = uu[mask].astype(float)
    vv = vv[mask].astype(float)
    zz = zz[mask].astype(float)
    xx = (uu - float(intr["ppx"])) * zz / float(intr["fx"])
    yy = (vv - float(intr["ppy"])) * zz / float(intr["fy"])
    return np.stack([xx, yy, zz], axis=1)


def fit_table_plane_ransac(
    depth_m: np.ndarray,
    intr: Dict[str, float],
    T_torso_from_opt: Optional[np.ndarray] = None,
    dist_thresh: float = 0.012,
    max_trials: int = 250,
    stride: int = 6,
    seed: int = 42,
) -> dict:
    """Fit dominant plane n . p + d = 0 in camera optical frame using RANSAC.

    Normal n is oriented toward the camera (d > 0 so origin [0,0,0] has n.0 + d > 0).
    """
    pts = backproject_depth(depth_m, intr, stride=stride)
    if pts.shape[0] < 80:
        raise RuntimeError(f"Insufficient valid depth points for table plane fit ({pts.shape[0]})")

    rng = np.random.default_rng(seed)
    n_pts = pts.shape[0]
    best_inliers = None
    best_count = 0

    for _ in range(max_trials):
        idx = rng.choice(n_pts, size=3, replace=False)
        p0, p1, p2 = pts[idx]
        normal = np.cross(p1 - p0, p2 - p0)
        norm = float(np.linalg.norm(normal))
        if norm < 1e-6:
            continue
        normal /= norm
        d = -float(np.dot(normal, p0))
        dists = np.abs(pts @ normal + d)
        inliers = dists <= dist_thresh
        count = int(np.count_nonzero(inliers))
        if count > best_count:
            best_count = count
            best_inliers = inliers

    if best_inliers is None or best_count < 30:
        raise RuntimeError("RANSAC failed to find a dominant table plane")

    # Refine with SVD least squares on inliers
    inlier_pts = pts[best_inliers]
    centroid = inlier_pts.mean(axis=0)
    _, _, vt = np.linalg.svd(inlier_pts - centroid, full_matrices=False)
    normal = vt[-1]
    normal /= np.linalg.norm(normal)
    d = -float(np.dot(normal, centroid))

    # Orient normal toward camera origin (so signed dist at origin is positive)
    if d < 0.0:
        normal = -normal
        d = -d

    # Transform plane to torso frame if provided
    table_z_torso = None
    normal_torso = None
    if T_torso_from_opt is not None:
        R = T_torso_from_opt[:3, :3]
        t = T_torso_from_opt[:3, 3]
        normal_torso = R @ normal
        if normal_torso[2] < 0:
            normal_torso = -normal_torso
        centroid_torso = R @ centroid + t
        table_z_torso = float(centroid_torso[2])

    return {
        "normal_opt": normal,
        "d_opt": d,
        "centroid_opt": centroid,
        "inlier_count": best_count,
        "total_points": int(n_pts),
        "inlier_ratio": round(best_count / float(n_pts), 4),
        "normal_torso": normal_torso,
        "table_z_torso": round(table_z_torso, 4) if table_z_torso is not None else None,
    }


def _intersect_ray_plane(ray_dir: np.ndarray, normal: np.ndarray, d: float) -> np.ndarray:
    denom = float(np.dot(normal, ray_dir))
    if abs(denom) < 1e-6:
        raise RuntimeError("Camera ray is nearly parallel to table plane")
    s = -d / denom
    if s <= 0.05 or s > 2.5:
        raise RuntimeError(f"Ray-plane intersection out of valid range (z={s:.3f} m)")
    return s * ray_dir


def _local_median_depth(depth_m: np.ndarray, u: float, v: float, half: int = 3) -> Optional[float]:
    h, w = depth_m.shape
    ui = int(round(u))
    vi = int(round(v))
    patch = depth_m[max(0, vi - half) : min(h, vi + half + 1), max(0, ui - half) : min(w, ui + half + 1)]
    valid = patch[np.isfinite(patch) & (patch >= 0.20) & (patch <= 1.50)]
    if valid.size < 3:
        return None
    return float(np.median(valid))


def localize_grasp_point(
    pinch_px: Tuple[float, float],
    tip_px: Tuple[float, float],
    depth_m: np.ndarray,
    intr: Dict[str, float],
    T_torso_from_opt: np.ndarray,
    plane: dict,
    object_height_m: float = 0.008,
    workspace_bounds: Optional[dict] = None,
) -> dict:
    """Compute 3D grasp point, heading yaw, and workspace safety check in torso_link."""
    n_opt = plane["normal_opt"]
    # Offset plane toward camera by object_height_m so pinch hits housing midpoint rather than tabletop
    d_obj = float(plane["d_opt"]) - float(object_height_m)

    ray_p = pixel_ray_optical(pinch_px[0], pinch_px[1], intr)
    p_plane_opt = _intersect_ray_plane(ray_p, n_opt, d_obj)

    local_z = _local_median_depth(depth_m, pinch_px[0], pinch_px[1], half=3)
    depth_source = "plane_only_fallback"
    p_opt = p_plane_opt
    depth_diff_mm = None
    if local_z is not None:
        depth_diff_mm = round((local_z - float(p_plane_opt[2])) * 1000.0, 2)
        if abs(local_z - float(p_plane_opt[2])) <= 0.025:
            # Blend 70% stable plane + 30% direct local depth when consistent
            z_blend = 0.7 * float(p_plane_opt[2]) + 0.3 * local_z
            p_opt = ray_p * z_blend
            depth_source = "plane_plus_depth"
        else:
            depth_source = "plane_rejected_outlier_depth"

    # Project tip onto same object plane to get 3D connector heading in torso_link
    ray_t = pixel_ray_optical(tip_px[0], tip_px[1], intr)
    t_opt = _intersect_ray_plane(ray_t, n_opt, d_obj)

    R = T_torso_from_opt[:3, :3]
    t = T_torso_from_opt[:3, 3]
    p_torso = R @ p_opt + t
    t_torso = R @ t_opt + t

    heading = t_torso - p_torso
    heading_xy_norm = float(math.hypot(heading[0], heading[1]))
    yaw_rad = float(math.atan2(heading[1], heading[0])) if heading_xy_norm > 1e-4 else 0.0

    # Perpendicular height above the fitted table plane right at p_opt
    # (n_opt is oriented toward the camera, so points above the table are positive)
    height_above_table = float(np.dot(n_opt, p_opt) + float(plane["d_opt"]))

    # Workspace safety check
    bounds = workspace_bounds or {
        "x_min": 0.16,
        "x_max": 0.52,
        "y_abs_max": 0.38,
        "min_above_table": 0.004,
    }
    issues = []
    if not (bounds["x_min"] <= p_torso[0] <= bounds["x_max"]):
        issues.append(f"x={p_torso[0]:.3f} outside [{bounds['x_min']}, {bounds['x_max']}]")
    if abs(p_torso[1]) > bounds["y_abs_max"]:
        issues.append(f"|y|={abs(p_torso[1]):.3f} > {bounds['y_abs_max']}")
    if height_above_table < bounds["min_above_table"]:
        issues.append(f"height_above_table={height_above_table:.4f} < {bounds['min_above_table']}")

    return {
        "pos_opt": [round(float(x), 4) for x in p_opt],
        "pos_torso": [round(float(x), 4) for x in p_torso],
        "tip_torso": [round(float(x), 4) for x in t_torso],
        "yaw_rad": round(yaw_rad, 4),
        "yaw_deg": round(math.degrees(yaw_rad), 1),
        "height_above_table_m": round(height_above_table, 4),
        "depth_source": depth_source,
        "local_depth_m": round(local_z, 4) if local_z is not None else None,
        "depth_diff_mm": depth_diff_mm,
        "workspace_ok": len(issues) == 0,
        "workspace_issues": issues,
    }
