"""Fast 10-15 Hz OpenCV tabletop tracker + future wrist-camera plug-in interface.

Replaces slow per-frame VLM calls inside the servo loop:
  - Uses pure OpenCV + RANSAC table-plane intersection (< 15 ms/frame)
  - Detects both:
      * usb_plug: paired dark plastic grip + bright metallic USB-A tip
      * white_charger: white rectangular body contour (minAreaRect) + port/prong avoidance
  - Provides ObservationProvider / HeadD435Provider (today) and WristCamProvider (future plug-in).
"""

from abc import ABC, abstractmethod
import math
import time
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

from table_geometry import fit_table_plane_ransac, localize_grasp_point, pixel_ray_optical


class ObservationProvider(ABC):
    """Abstract RGB-D observation interface (supports future wrist-camera handoff)."""

    @abstractmethod
    def capture(self) -> dict:
        """Return dict with rgb, depth_m, intrinsics, T_torso_from_opt, timestamp_ns, source."""


class HeadD435Provider(ObservationProvider):
    """Current active provider: head-mounted Intel RealSense D435i via PC2 gateway."""

    def __init__(self, gw, calib: dict):
        self.gw = gw
        self.calib = calib

    def capture(self) -> dict:
        from g1_kinematics import torso_from_d435_optical

        rgb, depth_m, intr, meta = self.gw.rgbd()
        return {
            "rgb": rgb,
            "depth_m": depth_m,
            "intrinsics": intr,
            "T_torso_from_opt": torso_from_d435_optical(self.calib),
            "timestamp_ns": meta.get("timestamp_ns", time.monotonic_ns()),
            "source": "head_d435i",
        }


class WristCamProvider(ObservationProvider):
    """Plug-in interface for future wrist-mounted close-range camera.

    When a wrist camera is installed, pass its calibrated rigid extrinsic
    T_wrist_from_cam and a capture_fn returning (rgb, depth_m_or_None, intrinsics).
    When distance to target < auto_handoff_dist_m, the orchestrator automatically
    switches perception from HeadD435Provider to WristCamProvider to eliminate occlusion.
    """

    def __init__(
        self,
        capture_fn,
        T_wrist_from_cam: np.ndarray,
        side: str,
        auto_handoff_dist_m: float = 0.12,
    ):
        self.capture_fn = capture_fn
        self.T_wrist_from_cam = np.asarray(T_wrist_from_cam, dtype=float)
        self.side = side
        self.auto_handoff_dist_m = float(auto_handoff_dist_m)
        self._last_T_torso_from_wrist = np.eye(4, dtype=float)

    def update_wrist_pose(self, T_torso_from_wrist: np.ndarray) -> None:
        self._last_T_torso_from_wrist = np.asarray(T_torso_from_wrist, dtype=float)

    def should_handoff(self, dist_to_target_m: float) -> bool:
        return dist_to_target_m <= self.auto_handoff_dist_m

    def capture(self) -> dict:
        rgb, depth_m, intr = self.capture_fn()
        return {
            "rgb": rgb,
            "depth_m": depth_m,
            "intrinsics": intr,
            "T_torso_from_opt": self._last_T_torso_from_wrist @ self.T_wrist_from_cam,
            "timestamp_ns": time.monotonic_ns(),
            "source": f"wrist_cam_{self.side}",
        }


def _green_table_mask(hsv: np.ndarray) -> np.ndarray:
    """Segment the green lab benchtop so objects pop cleanly with zero VLM."""
    return ((hsv[:, :, 0] >= 35) & (hsv[:, :, 0] <= 95) & (hsv[:, :, 1] >= 45) & (hsv[:, :, 2] >= 35)).astype(np.uint8) * 255


def _crop_roi(img: np.ndarray, roi_bbox_px: Optional[Tuple[int, int, int, int]]) -> Tuple[np.ndarray, int, int]:
    h, w = img.shape[:2]
    if roi_bbox_px is None:
        return img, 0, 0
    x1, y1, x2, y2 = roi_bbox_px
    x1 = max(0, min(w - 1, int(x1)))
    y1 = max(0, min(h - 1, int(y1)))
    x2 = max(x1 + 1, min(w, int(x2)))
    y2 = max(y1 + 1, min(h, int(y2)))
    return img[y1:y2, x1:x2], x1, y1


def _detect_white_charger_px(
    rgb_bgr: np.ndarray,
    roi_bbox_px: Optional[Tuple[int, int, int, int]] = None,
) -> dict:
    roi, ox, oy = _crop_roi(rgb_bgr, roi_bbox_px)
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    white_mask = ((hsv[:, :, 1] < 60) & (hsv[:, :, 2] > 165)).astype(np.uint8) * 255
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_OPEN, kern)
    white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_CLOSE, kern)

    # Filter out robot arms near left/right borders or bottom if searching full frame
    h_full, w_full = rgb_bgr.shape[:2]
    cnts, _ = cv2.findContours(white_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    best_score = -1.0
    for c in cnts:
        area = float(cv2.contourArea(c))
        if area < 450.0 or area > 12000.0:
            continue
        rect = cv2.minAreaRect(c)
        (rcx, rcy), (rw, rh), angle = rect
        if min(rw, rh) < 16.0 or max(rw, rh) > 160.0:
            continue
        aspect = max(rw, rh) / max(min(rw, rh), 1.0)
        if aspect > 2.6:
            continue
        # Compact rectangular charger scores high; prefer interior green-table surroundings
        hull_area = max(float(cv2.contourArea(cv2.convexHull(c))), 1.0)
        solidity = area / hull_area
        if solidity < 0.72:
            continue
        gx = rcx + ox
        gy = rcy + oy
        # Avoid edge strips where white robot arms appear
        if roi_bbox_px is None and (gy > h_full * 0.86 or gx < w_full * 0.08 or gx > w_full * 0.92):
            continue
        # Require green tabletop neighbors around bbox
        bx, by, bw, bh = cv2.boundingRect(c)
        px1 = max(0, bx - 10)
        py1 = max(0, by - 10)
        px2 = min(roi.shape[1], bx + bw + 10)
        py2 = min(roi.shape[0], by + bh + 10)
        ring = _green_table_mask(hsv[py1:py2, px1:px2])
        green_ratio = float(np.count_nonzero(ring)) / max(float(ring.size - area), 1.0)
        if green_ratio < 0.25:
            continue
        score = solidity * min(green_ratio, 1.0) * math.sqrt(area)
        if score > best_score:
            best_score = score
            best = (c, rect, area, solidity, green_ratio)

    if best is None:
        return {"found": False, "reason": "no_white_charger_candidate"}

    c, rect, area, solidity, green_ratio = best
    (rcx, rcy), (rw, rh), angle = rect
    box = cv2.boxPoints(rect)
    cx = float(rcx + ox)
    cy = float(rcy + oy)

    # Compute major axis vector from boxPoints (longer edge)
    e0 = box[1] - box[0]
    e1 = box[2] - box[1]
    long_vec = e0 if np.linalg.norm(e0) >= np.linalg.norm(e1) else e1
    long_vec = long_vec / max(float(np.linalg.norm(long_vec)), 1e-6)
    short_px = float(min(rw, rh))
    long_px = float(max(rw, rh))

    # Optional dark USB-A port / prong detection inside white body
    filled = np.zeros(white_mask.shape, dtype=np.uint8)
    cv2.drawContours(filled, [c], -1, 255, thickness=-1)
    dark_in = ((hsv[:, :, 2] < 115) & (filled > 0)).astype(np.uint8) * 255
    num, labels, stats, centroids = cv2.connectedComponentsWithStats(dark_in)
    port_px = None
    best_da = 0.0
    for idx in range(1, num):
        da = float(stats[idx, cv2.CC_STAT_AREA])
        if 8.0 <= da <= 260.0 and da > best_da:
            best_da = da
            port_px = (float(centroids[idx, 0] + ox), float(centroids[idx, 1] + oy))

    if port_px is not None:
        pv = np.array([port_px[0] - cx, port_px[1] - cy], dtype=float)
        if np.dot(pv, long_vec) < 0:
            long_vec = -long_vec
        tip_px = port_px
    else:
        tip_px = (cx + float(long_vec[0]) * 0.5 * long_px, cy + float(long_vec[1]) * 0.5 * long_px)

    bx1, by1, bw, bh = cv2.boundingRect(c)
    return {
        "found": True,
        "target_type": "white_charger",
        "pinch_px": (cx, cy),
        "tip_px": tip_px,
        "long_axis_px": (float(long_vec[0]), float(long_vec[1])),
        "short_px": round(short_px, 1),
        "long_px": round(long_px, 1),
        "bbox_px": (bx1 + ox, by1 + oy, bx1 + ox + bw, by1 + oy + bh),
        "confidence": round(min(0.99, 0.55 + 0.35 * solidity), 3),
        "area": round(area, 1),
        "green_ratio": round(green_ratio, 2),
        "port_detected": port_px is not None,
    }


def _blue_usb_mask(hsv: np.ndarray, on_table: np.ndarray, green: np.ndarray) -> np.ndarray:
    mask = (
        (hsv[:, :, 0] >= 95)
        & (hsv[:, :, 0] <= 135)
        & (hsv[:, :, 1] >= 90)
        & (hsv[:, :, 2] >= 45)
        & (on_table > 0)
        & (green == 0)
    ).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    return mask


def _detect_blue_usb_px(
    rgb_bgr: np.ndarray,
    roi_bbox_px: Optional[Tuple[int, int, int, int]] = None,
) -> dict:
    """Detect vivid blue USB-A drive body + adjacent bright silver metal tip on green table."""
    roi, ox, oy = _crop_roi(rgb_bgr, roi_bbox_px)
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    green = _green_table_mask(hsv)
    on_table = cv2.dilate(green, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)))
    blue_mask = _blue_usb_mask(hsv, on_table, green)
    contours, _ = cv2.findContours(blue_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    best_score = -1.0
    for c in contours:
        area = float(cv2.contourArea(c))
        if not (600.0 <= area <= 8000.0):
            continue
        hull = cv2.convexHull(c)
        hull_a = max(float(cv2.contourArea(hull)), 1.0)
        solidity = area / hull_a
        if solidity < 0.45:
            continue
        rect = cv2.minAreaRect(c)
        (_, _), (rw, rh), _ = rect
        short_px = float(min(rw, rh))
        long_px = float(max(rw, rh))
        if short_px < 10.0 or (long_px / max(short_px, 1.0)) < 1.5:
            continue
        bx, by, bw, bh = cv2.boundingRect(c)
        hx1, hy1 = max(0, bx - 12), max(0, by - 12)
        hx2, hy2 = min(roi.shape[1], bx + bw + 12), min(roi.shape[0], by + bh + 12)
        green_ratio = float(np.count_nonzero(green[hy1:hy2, hx1:hx2])) / max(float((hx2 - hx1) * (hy2 - hy1)), 1.0)
        if green_ratio < 0.20:
            continue
        score = area * solidity
        if score > best_score:
            best_score = score
            best = (c, rect, area, solidity, (bx, by, bw, bh))

    if best is None:
        return {"found": False, "reason": "no_blue_usb_candidate"}

    _c, rect, area, solidity, (bx, by, bw, bh) = best
    (rcx, rcy), (rw, rh), _ = rect
    box = cv2.boxPoints(rect)
    cx = float(rcx + ox)
    cy = float(rcy + oy)
    e0 = box[1] - box[0]
    e1 = box[2] - box[1]
    long_vec = e0 if np.linalg.norm(e0) >= np.linalg.norm(e1) else e1
    long_vec = long_vec / max(float(np.linalg.norm(long_vec)), 1e-6)
    short_px = float(min(rw, rh))
    long_px = float(max(rw, rh))

    # Locate adjacent bright silver USB-A metal tip near either end of long_vec
    silver_mask = ((hsv[:, :, 1] < 95) & (hsv[:, :, 2] > 135) & (on_table > 0) & (green == 0)).astype(np.uint8) * 255
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    silver_mask = cv2.morphologyEx(silver_mask, cv2.MORPH_OPEN, kern)
    silver_mask = cv2.morphologyEx(silver_mask, cv2.MORPH_CLOSE, kern)
    num, _lbl, stats, cents = cv2.connectedComponentsWithStats(silver_mask)
    best_tip = None
    best_tip_score = -1.0
    for idx in range(1, num):
        sa = float(stats[idx, cv2.CC_STAT_AREA])
        if not (40.0 <= sa <= 450.0):
            continue
        sx = float(cents[idx, 0] + ox)
        sy = float(cents[idx, 1] + oy)
        d_vec = np.array([sx - cx, sy - cy], dtype=float)
        dist = float(np.linalg.norm(d_vec))
        if not (15.0 <= dist <= 65.0):
            continue
        align = abs(float(np.dot(d_vec / dist, long_vec)))
        if align < 0.70:
            continue
        tscore = sa * align
        if tscore > best_tip_score:
            best_tip_score = tscore
            best_tip = (sx, sy, d_vec)

    if best_tip is not None:
        _sx, _sy, d_vec = best_tip
        if float(np.dot(d_vec, long_vec)) < 0.0:
            long_vec = -long_vec
    tip_px = (cx + float(long_vec[0]) * 0.5 * long_px, cy + float(long_vec[1]) * 0.5 * long_px)

    return {
        "found": True,
        "target_type": "usb_plug",
        "plug_variant": "blue_usb",
        "pinch_px": (cx, cy),
        "tip_px": tip_px,
        "long_axis_px": (float(long_vec[0]), float(long_vec[1])),
        "short_px": round(short_px, 1),
        "long_px": round(long_px, 1),
        "bbox_px": (bx + ox, by + oy, bx + ox + bw, by + oy + bh),
        "confidence": round(min(0.99, 0.60 + 0.35 * solidity), 3),
        "area": round(area, 1),
        "silver_tip_found": best_tip is not None,
    }


def _detect_usb_plug_px(
    rgb_bgr: np.ndarray,
    roi_bbox_px: Optional[Tuple[int, int, int, int]] = None,
) -> dict:
    """Detect vivid blue USB-A drive first, falling back to dark-plastic + silver-tip USB-A plug."""
    blue = _detect_blue_usb_px(rgb_bgr, roi_bbox_px=roi_bbox_px)
    if blue.get("found"):
        return blue
    roi, ox, oy = _crop_roi(rgb_bgr, roi_bbox_px)
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    green = _green_table_mask(hsv)
    # Dilate green table mask to restrict search strictly to tabletop surface
    on_table = cv2.dilate(green, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)))

    # Bright silver USB-A metal tip (neutral/metallic, NOT green desk glare)
    silver_mask = ((hsv[:, :, 1] < 95) & (hsv[:, :, 2] > 135) & (on_table > 0) & (green == 0)).astype(np.uint8) * 255
    # Dark plastic USB-A housing (low value, NOT the green desk; <100 captures slight plastic top sheen)
    dark_mask = ((hsv[:, :, 2] < 100) & (on_table > 0) & (green == 0)).astype(np.uint8) * 255
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    silver_mask = cv2.morphologyEx(silver_mask, cv2.MORPH_OPEN, kern)
    silver_mask = cv2.morphologyEx(silver_mask, cv2.MORPH_CLOSE, kern)
    dark_mask = cv2.morphologyEx(dark_mask, cv2.MORPH_CLOSE, kern)

    def comps(mask, min_a, max_a):
        num, _lbl, stats, cents = cv2.connectedComponentsWithStats(mask)
        out = []
        for idx in range(1, num):
            a = float(stats[idx, cv2.CC_STAT_AREA])
            if min_a <= a <= max_a:
                x, y, w, h = stats[idx, 0], stats[idx, 1], stats[idx, 2], stats[idx, 3]
                out.append((float(cents[idx, 0]), float(cents[idx, 1]), a, (int(x), int(y), int(w), int(h)), idx, _lbl))
        return out

    # Silver USB-A shell is ~85..480 px at 0.5-0.7 m D435i (excludes tiny 40-60 px USB-C tip!)
    silvers = comps(silver_mask, 85.0, 480.0)
    darks = comps(dark_mask, 40.0, 12000.0)
    if not silvers or not darks:
        return {"found": False, "reason": f"no_usb_pair(silvers={len(silvers)},darks={len(darks)})"}

    best_pair = None
    best_score = -1.0
    for sx, sy, sa, sb, s_idx, _s_lbl in silvers:
        # Ignore far top image border clutter when searching full frame
        if roi_bbox_px is None and sy < 50.0:
            continue
        # Must NOT touch the big white charger body (check local whiteness in 16 px halo)
        hx1 = max(0, sb[0] - 12)
        hy1 = max(0, sb[1] - 12)
        hx2 = min(roi.shape[1], sb[0] + sb[2] + 12)
        hy2 = min(roi.shape[0], sb[1] + sb[3] + 12)
        if float(np.count_nonzero(green[hy1:hy2, hx1:hx2])) < 0.25 * float((hx2 - hx1) * (hy2 - hy1)):
            continue
        # Search for dark plastic pixels within 42 px of the silver tip
        # (Use cropped dark patch rather than whole tangled cable centroid!)
        px1 = max(0, int(round(sx)) - 34)
        py1 = max(0, int(round(sy)) - 34)
        px2 = min(roi.shape[1], int(round(sx)) + 34)
        py2 = min(roi.shape[0], int(round(sy)) + 34)
        local_dark = dark_mask[py1:py2, px1:px2]
        # Mask out pixels closer than 6 px so we look at the grip neck, not shadow
        ys_l, xs_l = np.nonzero(local_dark)
        if xs_l.size < 25:
            continue
        dists = np.hypot(xs_l + px1 - sx, ys_l + py1 - sy)
        # Prefer dark grip body right behind silver shell (6..26 px away)
        neck = (dists >= 6.0) & (dists <= 28.0)
        if int(np.count_nonzero(neck)) < 20:
            continue
        gx = float(np.median(xs_l[neck] + px1))
        gy = float(np.median(ys_l[neck] + py1))
        sep = float(math.hypot(sx - gx, sy - gy))
        if not (8.0 <= sep <= 30.0):
            continue
        # Score prefers compact silver USB-A head + clean dark neck + moderate aspect
        sw, sh = sb[2], sb[3]
        aspect = max(sw, sh) / max(min(sw, sh), 1.0)
        if aspect > 3.2:
            continue
        score = float(np.count_nonzero(neck)) * (1.0 - abs(sa - 160.0) / 500.0)
        # Mild bonus for typical USB-A pair area
        if 70.0 <= sa <= 280.0:
            score *= 1.35
        if score > best_score:
            best_score = score
            best_pair = (sx, sy, sa, gx, gy, int(np.count_nonzero(neck)), sb)

    if best_pair is None:
        return {"found": False, "reason": "no_valid_silver_dark_pair"}

    sx, sy, sa, gx, gy, neck_px, sb = best_pair
    vec = np.array([sx - gx, sy - gy], dtype=float)
    vn = float(np.linalg.norm(vec))
    vec = vec / max(vn, 1e-6)
    # Place pinch center squarely on the black plastic grip (shifted slightly away from metal tip)
    pinch_x = gx + ox
    pinch_y = gy + oy
    tip_x = sx + ox
    tip_y = sy + oy
    bx1 = int(min(pinch_x, tip_x) - 18)
    by1 = int(min(pinch_y, tip_y) - 18)
    bx2 = int(max(pinch_x, tip_x) + 18)
    by2 = int(max(pinch_y, tip_y) + 18)

    return {
        "found": True,
        "target_type": "usb_plug",
        "pinch_px": (pinch_x, pinch_y),
        "tip_px": (tip_x, tip_y),
        "long_axis_px": (float(vec[0]), float(vec[1])),
        "bbox_px": (bx1, by1, bx2, by2),
        "confidence": round(min(0.98, 0.55 + neck_px / 350.0), 3),
        "silver_area": round(sa, 1),
        "neck_dark_px": neck_px,
    }


def _estimate_top_face_com_xy(
    rgb_bgr: np.ndarray,
    depth_m: np.ndarray,
    intr: Dict[str, float],
    T_torso_from_opt: np.ndarray,
    bbox_px: Tuple[int, int, int, int],
    table_z_torso: float,
    is_white: bool = True,
) -> Optional[dict]:
    """Refine XY grasp center to the 3D horizontal top-face OBB center (unbiased by oblique walls)."""
    h_img, w_img = rgb_bgr.shape[:2]
    x0 = max(0, int(bbox_px[0]))
    y0 = max(0, int(bbox_px[1]))
    x1 = min(w_img, int(bbox_px[2]))
    y1 = min(h_img, int(bbox_px[3]))
    if x1 <= x0 + 4 or y1 <= y0 + 4:
        return None
    roi = rgb_bgr[y0:y1, x0:x1]
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    if is_white:
        mask = (hsv[:, :, 1] < 55) & (hsv[:, :, 2] > 180)
    else:
        mask = (hsv[:, :, 2] < 95)
    vs, us = np.where(mask)
    if us.size < 40:
        return None
    us = us + x0
    vs = vs + y0
    zs = depth_m[vs, us]
    ok = np.isfinite(zs) & (zs > 0.25) & (zs < 1.2)
    us, vs, zs = us[ok], vs[ok], zs[ok]
    if zs.size < 40:
        return None
    fx, fy = float(intr["fx"]), float(intr["fy"])
    cx = float(intr.get("ppx", intr.get("cx", w_img * 0.5)))
    cy = float(intr.get("ppy", intr.get("cy", h_img * 0.5)))
    pts_opt = np.stack([(us - cx) * zs / fx, (vs - cy) * zs / fy, zs], axis=1)
    pts_t = (T_torso_from_opt[:3, :3] @ pts_opt.T).T + T_torso_from_opt[:3, 3]
    h = pts_t[:, 2] - float(table_z_torso)
    h90 = float(np.percentile(h, 90))
    top_mask = (h >= h90 - 0.010) & (h <= h90 + 0.008)
    pts_top = pts_t[top_mask]
    if pts_top.shape[0] < 40:
        return None
    com_xy = 0.5 * (np.percentile(pts_top[:, :2], 5, axis=0) + np.percentile(pts_top[:, :2], 95, axis=0))
    return {"com_xy": com_xy, "n_top": int(pts_top.shape[0]), "h90_mm": round(h90 * 1000.0, 1)}


def track_tabletop_target(
    rgb_bgr: np.ndarray,
    depth_m: Optional[np.ndarray],
    intr: Optional[Dict[str, float]],
    T_torso_from_opt: Optional[np.ndarray],
    plane: Optional[dict],
    target_type: str,
    roi_bbox_px: Optional[Tuple[int, int, int, int]] = None,
) -> dict:
    """Fast pure-OpenCV + RANSAC-plane 3D localization (< 15 ms/frame)."""
    t0 = time.perf_counter()
    if target_type == "white_charger":
        det = _detect_white_charger_px(rgb_bgr, roi_bbox_px=roi_bbox_px)
        obj_h = 0.032
        default_w = 0.036
    elif target_type == "usb_plug":
        det = _detect_usb_plug_px(rgb_bgr, roi_bbox_px=roi_bbox_px)
        obj_h = 0.008
        default_w = 0.015
    else:
        raise ValueError(f"Unsupported target_type: {target_type!r}")

    det["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
    if not det.get("found"):
        return det

    if depth_m is not None and intr is not None and T_torso_from_opt is not None:
        if plane is None:
            plane = fit_table_plane_ransac(depth_m, intr, T_torso_from_opt=T_torso_from_opt)
        geom = localize_grasp_point(
            det["pinch_px"],
            det["tip_px"],
            depth_m,
            intr,
            T_torso_from_opt,
            plane,
            object_height_m=obj_h,
        )
        pt = np.asarray(geom["pos_torso"], dtype=float)
        tt = np.asarray(geom["tip_torso"], dtype=float)
        hxy = tt[:2] - pt[:2]
        hn = float(np.linalg.norm(hxy))
        long_axis_xy = (hxy / hn).tolist() if hn > 1e-4 else [1.0, 0.0]
        det.update({
            "pos_torso": geom["pos_torso"],
            "tip_torso": geom["tip_torso"],
            "long_axis_xy": [round(float(long_axis_xy[0]), 4), round(float(long_axis_xy[1]), 4)],
            "width_m": default_w,
            "height_m": obj_h,
            "table_z_torso": plane["table_z_torso"],
            "geom": geom,
        })
        if target_type == "white_charger":
            com_info = _estimate_top_face_com_xy(
                rgb_bgr, depth_m, intr, T_torso_from_opt, det["bbox_px"], plane["table_z_torso"], is_white=True
            )
            if com_info is not None:
                old_xy = np.asarray(det["pos_torso"][:2], dtype=float)
                diff = np.asarray(com_info["com_xy"], dtype=float) - old_xy
                dn = float(np.linalg.norm(diff))
                if dn > 0.020:
                    diff = diff * (0.020 / dn)
                new_xy = old_xy + diff
                det["pos_torso"] = [round(float(new_xy[0]), 4), round(float(new_xy[1]), 4), det["pos_torso"][2]]
                det["com_method"] = "top_face_3d_obb"
                det["com_delta_mm"] = [round(float(diff[0]) * 1000.0, 1), round(float(diff[1]) * 1000.0, 1)]
                det["com_top_pts"] = com_info["n_top"]
        elif det.get("plug_variant") == "blue_usb":
            h_img, w_img = rgb_bgr.shape[:2]
            x0, y0 = max(0, int(det["bbox_px"][0])), max(0, int(det["bbox_px"][1]))
            x1, y1 = min(w_img, int(det["bbox_px"][2])), min(h_img, int(det["bbox_px"][3]))
            if x1 > x0 + 4 and y1 > y0 + 4:
                roi_hsv = cv2.cvtColor(rgb_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
                g_roi = _green_table_mask(roi_hsv)
                on_t = cv2.dilate(g_roi, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19)))
                b_roi = _blue_usb_mask(roi_hsv, on_t, g_roi)
                vs, us = np.where(b_roi > 0)
                if us.size >= 30:
                    us, vs = us + x0, vs + y0
                    zs = depth_m[vs, us]
                    ok = np.isfinite(zs) & (zs > 0.25) & (zs < 0.90)
                    us, vs, zs = us[ok], vs[ok], zs[ok]
                    if zs.size >= 30:
                        fx, fy = float(intr["fx"]), float(intr["fy"])
                        cx = float(intr.get("ppx", intr.get("cx", w_img * 0.5)))
                        cy = float(intr.get("ppy", intr.get("cy", h_img * 0.5)))
                        pts_opt = np.stack([(us - cx) * zs / fx, (vs - cy) * zs / fy, zs], axis=1)
                        pts_t = (T_torso_from_opt[:3, :3] @ pts_opt.T).T + T_torso_from_opt[:3, 3]
                        tz_ref = float(plane["table_z_torso"])
                        z_rel = pts_t[:, 2] - tz_ref
                        z_p90 = float(np.percentile(z_rel, 90))
                        pts_top = pts_t[z_rel >= max(0.005, z_p90 - 0.006)]
                        if pts_top.shape[0] >= 15:
                            xy = pts_top[:, :2]
                            ctr = np.median(xy, axis=0)
                            _, evecs = np.linalg.eigh(np.cov((xy - ctr).T))
                            major, minor = evecs[:, 1], evecs[:, 0]
                            proj_maj = (xy - ctr) @ major
                            proj_min = (xy - ctr) @ minor
                            w_3d = float(np.percentile(proj_min, 97) - np.percentile(proj_min, 3))
                            com_xy = ctr + 0.5 * (
                                float(np.percentile(proj_maj, 5) + np.percentile(proj_maj, 95)) * major
                                + float(np.percentile(proj_min, 5) + np.percentile(proj_min, 95)) * minor
                            )
                            new_h = float(np.clip(z_p90, 0.012, 0.024))
                            new_w = float(np.clip(w_3d, 0.014, 0.026))
                            det["pos_torso"] = [
                                round(float(com_xy[0]), 4),
                                round(float(com_xy[1]), 4),
                                round(float(tz_ref + new_h), 4),
                            ]
                            det["height_m"] = round(new_h, 4)
                            det["width_m"] = round(new_w, 4)
                            det["com_method"] = "blue_top_face_3d_obb"
                            det["com_top_pts"] = int(pts_top.shape[0])
    det["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
    return det


def measure_visual_kinematic_residual(
    predicted_pinch_torso: np.ndarray,
    observed_pinch_px: Tuple[float, float],
    depth_m: np.ndarray,
    intr: Dict[str, float],
    T_torso_from_opt: np.ndarray,
    plane: dict,
    object_height_m: float = 0.015,
    max_trim_m: float = 0.025,
) -> dict:
    """Compute bounded pre-occlusion XY residual correction in torso frame."""
    ray = pixel_ray_optical(observed_pinch_px[0], observed_pinch_px[1], intr)
    n_opt = np.asarray(plane["normal_opt"], dtype=float)
    d_obj = float(plane["d_opt"]) - float(object_height_m)
    denom = float(np.dot(n_opt, ray))
    if abs(denom) < 1e-6:
        return {"ok": False, "residual_xy": [0.0, 0.0]}
    s = -d_obj / denom
    p_obs_torso = T_torso_from_opt[:3, :3] @ (s * ray) + T_torso_from_opt[:3, 3]
    diff = np.asarray(p_obs_torso[:2] - np.asarray(predicted_pinch_torso)[:2], dtype=float)
    n = float(np.linalg.norm(diff))
    clamped = diff if n <= max_trim_m else diff * (max_trim_m / n)
    return {
        "ok": True,
        "obs_torso": [round(float(x), 4) for x in p_obs_torso],
        "residual_xy": [round(float(clamped[0]), 4), round(float(clamped[1]), 4)],
        "raw_norm_mm": round(n * 1000.0, 2),
    }


def save_tracker_overlay(rgb_bgr: np.ndarray, det: dict, out_path) -> None:
    vis = rgb_bgr.copy()
    if det.get("found"):
        x1, y1, x2, y2 = [int(v) for v in det["bbox_px"]]
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
        px, py = int(round(det["pinch_px"][0])), int(round(det["pinch_px"][1]))
        tx, ty = int(round(det["tip_px"][0])), int(round(det["tip_px"][1]))
        cv2.arrowedLine(vis, (px, py), (tx, ty), (0, 140, 255), 2, tipLength=0.25)
        cv2.circle(vis, (px, py), 5, (0, 0, 255), -1)
        label = f"{det['target_type']} conf={det['confidence']:.2f} {det['latency_ms']:.1f}ms"
        if "pos_torso" in det:
            pt = det["pos_torso"]
            label += f" ({pt[0]:.3f},{pt[1]:.3f},{pt[2]:.3f})"
        cv2.putText(vis, label, (10, vis.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(vis, label, (10, vis.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 255, 0), 1, cv2.LINE_AA)
    cv2.imwrite(str(out_path), vis)
