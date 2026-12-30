#!/usr/bin/env python3
"""Grip-firmness detector and firm-overtravel helper for Inspire RH56DFQ-2R hands.

Uses BOTH position tracking lag (act_q - cmd_q, since smaller q = more closed)
and zero-offset-compensated normal force (hand_frc_raw - frc_zero) to detect
whether each hand is firmly clamping an object vs closing on empty air / slipping.

Wire order: right[0..5], left[6..11].
Per-hand channels: 0=pinky, 1=ring, 2=middle, 3=index, 4=thumb_bend, 5=thumb_rot.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# Active grasping channels (0-based)
ACTIVE_CHANNELS: Dict[str, Tuple[int, ...]] = {
    "right": (2, 3, 4),      # middle, index, thumb_bend (3-finger tripod pinch)
    "left": (1, 2, 3, 4),    # ring, middle, index, thumb_bend (4-finger wrap)
}
OPPOSING_CHANNELS: Dict[str, Tuple[int, ...]] = {
    "right": (2, 3),
    "left": (1, 2, 3),
}
THUMB_CHANNEL = 4

# Measured empty-hand static sensor offsets from live G1 RH56DFQ-2R (g).
# Updated automatically whenever a hand is observed open and stationary.
DEFAULT_FORCE_ZERO: Dict[str, List[float]] = {
    "right": [55.0, 10.0, 0.0, 0.0, 0.0, 0.0],
    "left": [40.0, 220.0, 26.0, 430.0, 0.0, -2900.0],
}


def apply_firm_overtravel(
    close_6: Sequence[float],
    side: str,
    overtravel: float = 0.06,
    min_q: float = 0.02,
) -> np.ndarray:
    """Push active gripping fingers slightly past contact angle so firmware clamps tightly."""
    arr = np.clip(np.asarray(close_6, dtype=float).copy(), 0.0, 1.0)
    if arr.shape != (6,):
        raise ValueError(f"Expected 6-element hand pose, got {arr.shape}")
    ot = float(max(0.0, overtravel))
    if ot > 0.0:
        for ch in ACTIVE_CHANNELS[side]:
            arr[ch] = float(np.clip(arr[ch] - ot, min_q, 1.0))
    return arr


@dataclass
class GripStatus:
    side: str
    state: str          # "OPEN", "MOVING", "FIRM", "LOOSE"
    lag_max: float
    net_frc_sum: float
    thumb_ok: bool
    opp_ok: bool
    message: str


class GripFirmnessMonitor:
    """Tracks per-hand force zero-offsets and evaluates FIRM vs LOOSE grasp state."""

    def __init__(
        self,
        lag_thresh: float = 0.025,
        frc_finger_thresh_g: float = 120.0,
        frc_sum_thresh_g: float = 260.0,
    ):
        self.lag_thresh = float(lag_thresh)
        self.frc_finger_thresh_g = float(frc_finger_thresh_g)
        self.frc_sum_thresh_g = float(frc_sum_thresh_g)
        self.frc_zero: Dict[str, np.ndarray] = {
            "right": np.asarray(DEFAULT_FORCE_ZERO["right"], dtype=float).copy(),
            "left": np.asarray(DEFAULT_FORCE_ZERO["left"], dtype=float).copy(),
        }

    def update_open_baseline(self, side: str, frc_6: Optional[Sequence[float]], alpha: float = 0.25) -> None:
        """Slowly update empty-hand zero-load force baseline while hand is open and still."""
        if frc_6 is None or len(frc_6) != 6:
            return
        arr = np.asarray(frc_6, dtype=float)
        if not np.all(np.isfinite(arr)):
            return
        self.frc_zero[side] = (1.0 - alpha) * self.frc_zero[side] + alpha * arr

    def evaluate(
        self,
        side: str,
        closed_cmd: bool,
        ramp_moving: bool,
        cmd_6: Sequence[float],
        act_6: Optional[Sequence[float]],
        frc_6: Optional[Sequence[float]] = None,
    ) -> GripStatus:
        """Classify a hand's grasp state."""
        label = "右手" if side == "right" else "左手"
        if ramp_moving:
            return GripStatus(side, "MOVING", 0.0, 0.0, False, False, f"{label}运动中")
        if not closed_cmd:
            self.update_open_baseline(side, frc_6)
            return GripStatus(side, "OPEN", 0.0, 0.0, False, False, f"{label}已张开")

        if act_6 is None or len(act_6) != 6 or len(cmd_6) != 6:
            return GripStatus(side, "LOOSE", 0.0, 0.0, False, False, f"{label}缺少角度反馈")

        cmd = np.asarray(cmd_6, dtype=float)
        act = np.asarray(act_6, dtype=float)
        # Positive lag = actual finger stopped BEFORE (more open than) closed command -> object contact!
        lags = act - cmd
        active = ACTIVE_CHANNELS[side]
        lag_max = float(max(max(0.0, float(lags[i])) for i in active))

        net_frc: Optional[np.ndarray] = None
        net_frc_sum = 0.0
        if frc_6 is not None and len(frc_6) == 6:
            f_arr = np.asarray(frc_6, dtype=float)
            if np.all(np.isfinite(f_arr)):
                net_frc = f_arr - self.frc_zero[side]
                net_frc_sum = float(sum(max(0.0, float(net_frc[i])) for i in active))

        def _ch_contact(ch: int) -> bool:
            if float(lags[ch]) >= self.lag_thresh:
                return True
            if net_frc is not None and float(net_frc[ch]) >= self.frc_finger_thresh_g:
                return True
            return False

        thumb_ok = _ch_contact(THUMB_CHANNEL)
        opp_ok = any(_ch_contact(ch) for ch in OPPOSING_CHANNELS[side])
        firm = (thumb_ok and opp_ok) or (net_frc_sum >= self.frc_sum_thresh_g)

        if firm:
            return GripStatus(
                side, "FIRM", round(lag_max, 4), round(net_frc_sum, 1), thumb_ok, opp_ok,
                f"{label}已夹紧 (lag={lag_max:+.3f}, ΔF={net_frc_sum:.0f}g)",
            )
        return GripStatus(
            side, "LOOSE", round(lag_max, 4), round(net_frc_sum, 1), thumb_ok, opp_ok,
            f"{label}未夹紧! (lag={lag_max:+.3f}, ΔF={net_frc_sum:.0f}g)",
        )
