"""RH56DFQ tabletop pinch grasp primitives and angle-dependent FORCE_ACT baseline.

Channel order per hand (matching inspire_io.py & dfx_inspire_service):
  0: pinky, 1: ring, 2: middle, 3: index, 4: thumb_bend, 5: thumb_rotation
Wire order for rt/inspire/cmd (12 floats in [0, 1]):
  [0..5] right hand, [6..11] left hand
Convention verified on live G1 (2026-12-25): smaller value = more closed.
"""

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# Open ready pose for tabletop pinch (thumb opposed, index/middle/thumb open, pinky/ring tucked slightly clear)
OPEN_READY = np.array([0.85, 0.85, 0.85, 0.88, 0.82, 0.23], dtype=float)
# Conservative closed pinch limit (do NOT drive to 0.0 stall)
PINCH_CLOSE = np.array([0.85, 0.85, 0.35, 0.28, 0.32, 0.23], dtype=float)
# Object-specific grasp poses for dual-arm USB assembly
CHARGER_GRASP = np.array([0.25, 0.25, 0.22, 0.22, 0.30, 0.23], dtype=float)
PLUG_PINCH = np.array([0.85, 0.85, 0.12, 0.10, 0.15, 0.23], dtype=float)


def open_ready_pose() -> np.ndarray:
    return OPEN_READY.copy()


def pinch_target_pose() -> np.ndarray:
    return PINCH_CLOSE.copy()


def charger_grasp_pose() -> np.ndarray:
    return CHARGER_GRASP.copy()


def plug_pinch_pose() -> np.ndarray:
    return PLUG_PINCH.copy()


def pack_wire_12(right_q: np.ndarray, left_q: np.ndarray) -> List[float]:
    r = np.clip(np.asarray(right_q, dtype=float), 0.0, 1.0)
    l = np.clip(np.asarray(left_q, dtype=float), 0.0, 1.0)
    return [float(x) for x in np.concatenate([r, l])]


def progressive_close_steps(
    start_q: np.ndarray,
    goal_q: Optional[np.ndarray] = None,
    n_steps: int = 6,
) -> List[np.ndarray]:
    """Generate smooth intermediate finger targets from start_q toward pinch limit."""
    s = np.clip(np.asarray(start_q, dtype=float), 0.0, 1.0)
    g = np.clip(PINCH_CLOSE if goal_q is None else np.asarray(goal_q, dtype=float), 0.0, 1.0)
    # Keep thumb_rotation fixed during closure
    g[5] = s[5]
    steps = []
    for k in range(1, n_steps + 1):
        alpha = k / float(n_steps)
        steps.append((1.0 - alpha) * s + alpha * g)
    return steps


def check_contact_stop(
    target_q: np.ndarray,
    actual_q: np.ndarray,
    lag_thresh: float = 0.035,
    force_delta: Optional[np.ndarray] = None,
    force_thresh: float = 120.0,
) -> Tuple[bool, str]:
    """Check whether index/middle/thumb shows tracking lag or force spike."""
    active_idx = (2, 3, 4)
    lags = [abs(float(target_q[i] - actual_q[i])) for i in active_idx]
    if max(lags) >= lag_thresh:
        return True, f"lag_plateau (max_lag={max(lags):.3f})"
    if force_delta is not None:
        fd = [float(force_delta[i]) for i in active_idx]
        if max(abs(x) for x in fd) >= force_thresh:
            return True, f"force_delta ({[round(x, 1) for x in fd]})"
    return False, "closing"


class HandForceBaseline:
    """Angle-dependent FORCE_ACT zero-offset baseline (piecewise linear per finger).

    Matches the 2026-12-25 hardware finding that static FORCE_ACT has std=0.0
    but shifts strongly with finger joint angle (actuator preload bias).
    """

    def __init__(self, tables: Dict[str, List[Tuple[float, float]]]):
        self.tables = tables

    @classmethod
    def load(cls, path: Path) -> "HandForceBaseline":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(data)

    def predict(self, side: str, ang_raw: List[int]) -> np.ndarray:
        out = np.zeros(6, dtype=float)
        for ch in range(6):
            key = f"{side}_{ch}"
            pts = self.tables.get(key)
            if not pts:
                continue
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            out[ch] = float(np.interp(ang_raw[ch], xs, ys))
        return out

    def delta(self, side: str, ang_raw: List[int], frc_raw: List[int]) -> np.ndarray:
        return np.asarray(frc_raw, dtype=float) - self.predict(side, ang_raw)
