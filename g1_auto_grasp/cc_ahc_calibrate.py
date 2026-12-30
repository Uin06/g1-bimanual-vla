#!/usr/bin/env python3
"""Live 3-minute safe in-air calibration for CC-AHC on Unitree G1 + RH56DFQ-2R.

Moves ONLY the fingers (arms stay completely untouched at rest, arm_weight = 0.0!).
Steps:
  1. force-bias: slowly sweeps both hands open -> closed -> open in air, records
     (ang_raw, frc_raw) across all 6 channels, fits piecewise-linear F_bias(ang_raw),
     and prints residual std (g) per channel.
  2. thumb-opp: interactively steps ch5 (thumb_rotation) across [0.0, 0.2, 0.4, 0.6,
     0.8, 1.0] while index & thumb are half-closed so you visually lock the exact
     opposition angle where thumb pad faces index fingertip directly.
"""

import argparse
from pathlib import Path
import time

import numpy as np

from force_contact import ForceContactEstimator, load_hand_calibration, save_hand_calibration
from gateway_client import GatewayClient

ROOT = Path(__file__).resolve().parent
DEFAULT_CALIB = ROOT / "hand_calibration.json"


def _hand_slice(side: str) -> slice:
    return slice(0, 6) if side == "right" else slice(6, 12)


def run_force_bias_sweep(gw: GatewayClient, calib_path: Path) -> int:
    calib = load_hand_calibration(calib_path)
    est = ForceContactEstimator(calib)
    print("[cal] Starting DECOUPLED collision-free FORCE_ACT sweep (arms stay untouched).")
    print("[cal] Ensure BOTH hands are completely empty and clear of obstacles!")

    s_fingers = {"right": [], "left": []}   # ch0..ch3 (thumb extended & rotated out of way)
    s_thumb_b = {"right": [], "left": []}   # ch4 (all four fingers fully open)
    s_thumb_r = {"right": [], "left": []}   # ch5 (all fingers & thumb fully open)

    def rec(bucket):
        st = gw.state()
        ang = st.get("hand_ang_raw")
        frc = st.get("hand_frc_raw")
        if ang and frc:
            bucket["right"].append((ang["right"], frc["right"]))
            bucket["left"].append((ang["left"], frc["left"]))
        return frc

    # Pass 1: four fingers ch0..ch3 with thumb extended (ch4=0.92, ch5=0.85)
    print("  [Pass 1/3] Sweeping ch0..ch3 (thumb held open & out of way)...")
    q_r = np.array([0.92, 0.92, 0.92, 0.92, 0.92, 0.85], dtype=float)
    q_l = q_r.copy()
    gw.hand_cmd(np.concatenate([q_r, q_l]).tolist())
    time.sleep(0.8)
    for v in np.concatenate([np.linspace(0.92, 0.18, 10), np.linspace(0.18, 0.92, 10)]):
        q_r[:4] = v
        q_l[:4] = v
        gw.hand_cmd(np.concatenate([q_r, q_l]).tolist())
        time.sleep(0.28)
        rec(s_fingers)

    # Pass 2: thumb bend ch4 with all four fingers open (ch0..ch3=0.92, ch5=0.25)
    print("  [Pass 2/3] Sweeping ch4 thumb_bend (all fingers held open)...")
    q_r = np.array([0.92, 0.92, 0.92, 0.92, 0.92, 0.25], dtype=float)
    q_l = q_r.copy()
    gw.hand_cmd(np.concatenate([q_r, q_l]).tolist())
    time.sleep(0.7)
    for v in np.concatenate([np.linspace(0.92, 0.18, 9), np.linspace(0.18, 0.92, 9)]):
        q_r[4] = v
        q_l[4] = v
        gw.hand_cmd(np.concatenate([q_r, q_l]).tolist())
        time.sleep(0.28)
        rec(s_thumb_b)

    # Pass 3: thumb rotation ch5 with all fingers & thumb bend open (ch0..ch4=0.92)
    print("  [Pass 3/3] Sweeping ch5 thumb_rotation (all fingers & thumb open)...")
    q_r = np.array([0.92, 0.92, 0.92, 0.92, 0.92, 0.05], dtype=float)
    q_l = q_r.copy()
    gw.hand_cmd(np.concatenate([q_r, q_l]).tolist())
    time.sleep(0.7)
    for v5 in np.concatenate([np.linspace(0.05, 0.95, 8), np.linspace(0.95, 0.05, 8)]):
        q_r[5] = v5
        q_l[5] = v5
        gw.hand_cmd(np.concatenate([q_r, q_l]).tolist())
        time.sleep(0.28)
        rec(s_thumb_r)

    # Return both hands open and release writer
    gw.hand_cmd([0.85, 0.85, 0.85, 0.88, 0.82, calib.thumb_opp_q5.get("right", 0.30)]
                + [0.85, 0.85, 0.85, 0.88, 0.82, calib.thumb_opp_q5.get("left", 0.15)])
    time.sleep(0.6)
    gw.hand_release_writer()

    # Fit each channel strictly from its own collision-free pass
    for side in ("right", "left"):
        if len(s_fingers[side]) < 8 or len(s_thumb_b[side]) < 8 or len(s_thumb_r[side]) < 8:
            print(f"[cal] ERROR: insufficient samples for {side}")
            return 2
        t_f, std_f = est.fit_from_sweep(side, s_fingers[side])
        t_b, std_b = est.fit_from_sweep(side, s_thumb_b[side])
        t_r, std_r = est.fit_from_sweep(side, s_thumb_r[side])
        for ch in range(4):
            k = f"{side}_{ch}"
            calib.force_bias_tables[k] = t_f[k]
            calib.force_residual_std_g[k] = std_f[k]
        calib.force_bias_tables[f"{side}_4"] = t_b[f"{side}_4"]
        calib.force_residual_std_g[f"{side}_4"] = std_b[f"{side}_4"]
        calib.force_bias_tables[f"{side}_5"] = t_r[f"{side}_5"]
        calib.force_residual_std_g[f"{side}_5"] = std_r[f"{side}_5"]
        print(
            f"[cal] {side} residual std (g): "
            + ", ".join(f"{side}_{c}={calib.force_residual_std_g[f'{side}_{c}']:.1f}" for c in range(6))
        )

    calib.notes = "Live decoupled collision-free force-bias sweep via cc_ahc_calibrate.py"
    save_hand_calibration(calib, calib_path)
    print(f"[cal] Saved force-bias curves -> {calib_path}")
    return 0


def run_thumb_opp_calib(gw: GatewayClient, calib_path: Path) -> int:
    calib = load_hand_calibration(calib_path)
    print("[cal] Interactive thumb opposition (ch5) calibration (arms stay untouched).")
    for side in ("right", "left"):
        base = [0.16, 0.16, 0.18 if side == "right" else 0.55, 0.55, 0.45, 0.25]
        other = [0.85, 0.85, 0.85, 0.88, 0.82, calib.thumb_opp_q5.get("left" if side == "right" else "right", 0.22)]
        print(f"\n=== Calibrating {side.upper()} hand thumb rotation (ch5) ===")
        for val in (0.0, 0.20, 0.35, 0.50, 0.70, 0.90):
            base[5] = val
            wire = (base + other) if side == "right" else (other + base)
            gw.hand_cmd(wire)
            time.sleep(0.6)
            st = gw.state()
            ang = st.get("hand_ang_raw", {}).get(side)
            print(f"  [{side}] cmd q5={val:.2f} -> ang_raw={ang}")
            input("    Observe thumb vs index opposition, press Enter for next...")
        chosen = input(f"  Enter best thumb_opp_q5 for {side} [default {calib.thumb_opp_q5.get(side, 0.25):.2f}]: ").strip()
        if chosen:
            calib.thumb_opp_q5[side] = float(np.clip(float(chosen), 0.0, 1.0))
        inv_ans = input(f"  Does SMALLER q5 swing thumb inward toward index on {side}? [Y/n]: ").strip().lower()
        calib.thumb_yaw_invert[side] = (inv_ans == "n")
        # Re-open gently
        open_h = [0.85, 0.85, 0.85, 0.88, 0.82, calib.thumb_opp_q5[side]]
        wire = (open_h + other) if side == "right" else (other + open_h)
        gw.hand_cmd(wire)
        time.sleep(0.5)

    gw.hand_release_writer()
    calib.calibrated_live = bool(calib.force_bias_tables)
    calib.notes = "Live force-bias + thumb opposition calibration completed."
    save_hand_calibration(calib, calib_path)
    print(f"[cal] Saved thumb opposition -> {calib_path} (calibrated_live={calib.calibrated_live})")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--step", choices=("force-bias", "thumb-opp", "all"), required=True)
    p.add_argument("--host", default="192.168.123.164")
    p.add_argument("--port", type=int, default=18556)
    p.add_argument("--calib", default=str(DEFAULT_CALIB))
    args = p.parse_args()

    gw = GatewayClient(args.host, args.port)
    calib_path = Path(args.calib)
    try:
        if args.step in ("force-bias", "all"):
            rc = run_force_bias_sweep(gw, calib_path)
            if rc != 0:
                return rc
        if args.step in ("thumb-opp", "all"):
            rc = run_thumb_opp_calib(gw, calib_path)
            if rc != 0:
                return rc
    finally:
        gw.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
