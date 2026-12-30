"""Angle-debiased RH56DFQ FORCE_ACT contact, table-touch & bilateral grasp estimator.

Uses the hardware finding verified live on G1 (2026-12-25):
  FORCE_ACT (0x062E) has std = 0.0 at rest but a large angle-dependent preload
  offset (500-1600 g on index/thumb). Subtracting the piecewise-linear zero-bias
  curve F_bias(ang_raw) yields a clean external contact force residual ΔF (g).
"""

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class HandCalibration:
    thumb_opp_q5: Dict[str, float] = field(default_factory=lambda: {"left": 0.22, "right": 0.22})
    thumb_yaw_invert: Dict[str, bool] = field(default_factory=lambda: {"left": False, "right": False})
    force_bias_tables: Dict[str, List[List[float]]] = field(default_factory=dict)
    force_residual_std_g: Dict[str, float] = field(default_factory=dict)
    calibrated_live: bool = False
    notes: str = "Default prior (run cc_ahc_calibrate.py on live G1 before live grasping)."

    def to_dict(self) -> dict:
        return {
            "thumb_opp_q5": {k: round(float(v), 4) for k, v in self.thumb_opp_q5.items()},
            "thumb_yaw_invert": {k: bool(v) for k, v in self.thumb_yaw_invert.items()},
            "force_bias_tables": self.force_bias_tables,
            "force_residual_std_g": {k: round(float(v), 2) for k, v in self.force_residual_std_g.items()},
            "calibrated_live": bool(self.calibrated_live),
            "notes": self.notes,
        }


def load_hand_calibration(path: Optional[Path] = None) -> HandCalibration:
    if path is None:
        return HandCalibration()
    p = Path(path)
    if not p.exists():
        return HandCalibration()
    data = json.loads(p.read_text(encoding="utf-8"))
    return HandCalibration(
        thumb_opp_q5=dict(data.get("thumb_opp_q5", {"left": 0.22, "right": 0.22})),
        thumb_yaw_invert=dict(data.get("thumb_yaw_invert", {"left": False, "right": False})),
        force_bias_tables=dict(data.get("force_bias_tables", {})),
        force_residual_std_g=dict(data.get("force_residual_std_g", {})),
        calibrated_live=bool(data.get("calibrated_live", False)),
        notes=str(data.get("notes", "")),
    )


def save_hand_calibration(calib: HandCalibration, path: Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(calib.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    return p


class ForceContactEstimator:
    """Angle-dependent FORCE_ACT zero-bias remover and contact classifier."""

    def __init__(self, calib: Optional[HandCalibration] = None):
        self.calib = calib or HandCalibration()

    @staticmethod
    def fit_from_sweep(
        side: str,
        samples: List[Tuple[List[int], List[int]]],
        n_bins: int = 12,
    ) -> Tuple[Dict[str, List[List[float]]], Dict[str, float]]:
        """Fit piecewise-linear angle->force zero-bias lookup curves from empty-hand sweep.

        Args:
            side: 'left' or 'right'
            samples: list of (ang_raw[6], frc_raw[6]) tuples recorded with hand free in air
        """
        if len(samples) < 6:
            raise ValueError(f"Need >= 6 sweep samples to fit force bias, got {len(samples)}")
        angs = np.asarray([s[0] for s in samples], dtype=float)
        frcs = np.asarray([s[1] for s in samples], dtype=float)
        if angs.shape[1] != 6 or frcs.shape[1] != 6:
            raise ValueError("Expected 6 channels per sample")

        tables: Dict[str, List[List[float]]] = {}
        stds: Dict[str, float] = {}
        for ch in range(6):
            xs = angs[:, ch]
            ys = frcs[:, ch]
            xmin, xmax = float(np.min(xs)), float(np.max(xs))
            key = f"{side}_{ch}"
            if xmax - xmin < 15.0:
                med = float(np.median(ys))
                tables[key] = [[round(xmin, 1), round(med, 2)], [round(xmax + 1.0, 1), round(med, 2)]]
                stds[key] = float(np.std(ys - med))
                continue

            edges = np.linspace(xmin, xmax, min(n_bins, max(3, len(xs) // 3)) + 1)
            pts: List[List[float]] = []
            for b in range(len(edges) - 1):
                if b == len(edges) - 2:
                    mask = (xs >= edges[b]) & (xs <= edges[b + 1])
                else:
                    mask = (xs >= edges[b]) & (xs < edges[b + 1])
                if not np.any(mask):
                    continue
                bx = float(np.median(xs[mask]))
                by = float(np.median(ys[mask]))
                if pts and bx <= pts[-1][0]:
                    continue
                pts.append([round(bx, 1), round(by, 2)])
            if len(pts) < 2:
                med = float(np.median(ys))
                pts = [[round(xmin, 1), round(med, 2)], [round(xmax, 1), round(med, 2)]]
            tables[key] = pts
            pred = np.interp(xs, [p[0] for p in pts], [p[1] for p in pts])
            stds[key] = float(np.std(ys - pred))
        return tables, stds

    def update_from_sweep(self, side: str, samples: List[Tuple[List[int], List[int]]]) -> Dict[str, float]:
        tables, stds = self.fit_from_sweep(side, samples)
        self.calib.force_bias_tables.update(tables)
        self.calib.force_residual_std_g.update(stds)
        return stds

    def predict_bias(self, side: str, ang_raw: List[int]) -> np.ndarray:
        out = np.zeros(6, dtype=float)
        for ch in range(6):
            pts = self.calib.force_bias_tables.get(f"{side}_{ch}")
            if not pts:
                continue
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            out[ch] = float(np.interp(float(ang_raw[ch]), xs, ys))
        return out

    def residual(self, side: str, ang_raw: List[int], frc_raw: List[int]) -> np.ndarray:
        """Return ΔF = frc_raw - F_bias(ang_raw) in grams (positive/negative external load)."""
        return np.asarray(frc_raw, dtype=float) - self.predict_bias(side, ang_raw)

    def detect_table_touch(
        self,
        side: str,
        ang_raw: List[int],
        frc_raw: List[int],
        thresh_g: float = 35.0,
    ) -> Tuple[bool, dict]:
        """Detect gentle tabletop contact on index (ch3) or thumb_bend (ch4)."""
        df = self.residual(side, ang_raw, frc_raw)
        idx_df = float(abs(df[3]))
        thm_df = float(abs(df[4]))
        touched = max(idx_df, thm_df) >= float(thresh_g)
        return touched, {
            "touched": touched,
            "index_df_g": round(float(df[3]), 1),
            "thumb_df_g": round(float(df[4]), 1),
            "max_df_g": round(max(idx_df, thm_df), 1),
            "thresh_g": float(thresh_g),
        }

    def classify_pinch_contact(
        self,
        side: str,
        cmd_q6: np.ndarray,
        act_q6: np.ndarray,
        ang_raw: Optional[List[int]],
        frc_raw: Optional[List[int]],
        mode: str = "pinch",
        force_thresh_g: float = 55.0,
        lag_thresh: float = 0.030,
    ) -> dict:
        """Classify current closing contact state and return lateral nudge direction.

        nudge_sign:
          +1 -> shift pinch center slightly toward index (thumb contacted early)
          -1 -> shift pinch center slightly toward thumb (index contacted early)
           0 -> centered / no nudge needed
        """
        cmd = np.asarray(cmd_q6, dtype=float)
        act = np.asarray(act_q6, dtype=float)
        lags = np.abs(cmd - act)

        has_force = (ang_raw is not None) and (frc_raw is not None) and len(ang_raw) == 6 and len(frc_raw) == 6
        df = self.residual(side, ang_raw, frc_raw) if has_force else np.zeros(6, dtype=float)
        adf = np.abs(df)

        non_pinch_chs = (0, 1) if mode == "tripod" else (0, 1)
        opp_chs = (2, 3) if mode == "tripod" else (3,)

        if has_force and any(adf[c] >= force_thresh_g * 1.4 for c in non_pinch_chs):
            return {
                "status": "NON_PINCH_INTERFERENCE",
                "nudge_sign": 0,
                "delta_f_g": [round(float(x), 1) for x in df],
                "lags": [round(float(x), 4) for x in lags],
            }

        thumb_hit = (adf[4] >= force_thresh_g) if has_force else (lags[4] >= lag_thresh)
        opp_hit = any((adf[c] >= force_thresh_g) if has_force else (lags[c] >= lag_thresh) for c in opp_chs)
        lag_bilateral = (lags[4] >= lag_thresh) and any(lags[c] >= lag_thresh for c in opp_chs)

        if (thumb_hit and opp_hit) or lag_bilateral:
            status = "BILATERAL_GRASP"
            nudge = 0
        elif thumb_hit and not opp_hit:
            status = "UNILATERAL_THUMB_ONLY"
            nudge = 1
        elif opp_hit and not thumb_hit:
            status = "UNILATERAL_INDEX_ONLY"
            nudge = -1
        else:
            status = "CLOSING"
            nudge = 0

        return {
            "status": status,
            "nudge_sign": nudge,
            "thumb_hit": bool(thumb_hit),
            "opp_hit": bool(opp_hit),
            "delta_f_g": [round(float(x), 1) for x in df],
            "lags": [round(float(x), 4) for x in lags],
        }
