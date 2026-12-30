# VLA Platform Implementation Log — Unitree G1-29 + Dual Inspire RH56DFQ

Chronological engineering log for the **VLA (Vision–Language–Action)** bimanual teleoperation, PC2 onboard bridge, and 3-view data-collection platform (`g1_auto_grasp/` + `g1_onboard_tools/`).

> For the autonomous **RUA** visual pre-alignment & safe insertion companion module (`[P]` hook, `geom` & plug-agnostic `Qwen3-VL`, `preflight`, and `audit-data`), see **[Uin06/g1-bimanual-rua](https://github.com/Uin06/g1-bimanual-rua)**.

---

## Stage 1 — Zero-Dependency PC2 Onboard Bridges (`g1_onboard_tools/`)

- Built C++17 `inspire_readonly_bridge` and `inspire_rw_bridge` communicating directly with dual **Inspire RH56DFQ** hands over RS-485 (`115200` baud, FTDI `latency_timer=1 ms`, fixed udev symlinks).
  - Default grip force raised to **`FORCE=1000 g`** to prevent slip during USB mating while avoiding false lockups from left-index static `FORCE_ACT` zero-bias (`+427 to +436 g`).
- Built C++17 `g1_arm_bridge` publishing 50 Hz `rt/arm_sdk` commands with velocity/step clamps, smooth `arm_hold()` transitions, and gravity-compensated **teach mode** (`grav_scale=0.98`, upper cap `1.05`).
- Built `g1_grasp_gateway.py` (Follower `:18556`, Leader `:18557`) exposing unified HTTP APIs for arm control, hand control, and aligned Intel RealSense **D435i** RGB-D streaming (auto-pausing/restoring factory `videohub_pc4`).

## Stage 2 — Host Kinematics, Collision Safety & Hand Control (`g1_auto_grasp/`)

- Implemented `g1_kinematics.py` matching G1-29 arm FK, analytical Jacobian, DLS-IK, and URDF `torso_link <- d435_link` extrinsics.
- Implemented `env_map.py` and `collision.py` (`EnvCollisionChecker` with 4 cm margin, torso box, table slab, and dual-arm clearance enforcement).
- Defined verified 4-waypoint wing-sweep trajectories (`READY_WING_OUT_14`, `READY_WING_HIGH_14`, `READY_OVER_HIGH_14`, `READY_ARM_14`) keeping full 20 cm RH56DFQ hands clear of the table without ever sending `/hand/cmd`.
- Built `hand_jog.py`, `hand_primitives.py`, and `grip_monitor.py` (`FIRM / LOOSE / OPEN` monitoring) with saved grasp profiles in `hand_grasp_profile.json`.

## Stage 3 — Exoskeleton → Isomorphic Dual-G1 Teleop

- Built `exo_teleop_win.py` for XL330 exoskeleton teleoperation, plus Windows SAPI Chinese voice control (`voice_control.py`, full unambiguous phrases only).
- Upgraded to **isomorphic 1:1 Dual-G1 Leader–Follower teleoperation** (`g1_leader_teleop.py`):
  - Eliminated FK/IK sign ambiguity by reading 14-DoF `arm_q` directly from a second G1 over Wi-Fi (`:18557`).
  - Added Da Vinci precision ergonomics: `[T]` 98% gravity-comp teach mode, `[M]` / `[` `]` live-tunable `0.55×` micro-gear, `[L]` Follower left-arm lock with automatic Leader left-arm waist tuck, and `[V]` 2× dual-wrist microscope zoom preview.
- Added **`READY_OVER_HIGH_14` 2-hop fallback** in `_move_leader_direct()` after pairwise collision audit caught torso grazing on `READY → ANCHOR` / `READY → QWEN2` (bringing 30/30 pairwise transitions to 0 failures).

## Stage 4 — 3-View Data Collection & Review Pipeline

- Implemented USB VID/PID auto-binding `PersistentWristPool` (`wrist_camera.py`) so OpenCV index swaps never misbind left/right wrist cameras.
- Standardized **`g1_exo_teleop_v1`** episode format (`manifest.json`, `summary.json`, `events.jsonl`, synchronized `front`, `left_wrist`, `right_wrist` views at ~10 Hz camera / ~18.5 Hz control).
- Built browser-based replay and trimming tool `review_episodes.py` (`.\g1.ps1 review`).
- Unified CLI launcher `g1.ps1` / `g1_cmd.py` and `COMMANDS.md`.

## Stage 5 — Companion RUA Pre-Alignment Integration

- Wired optional additive hooks into `g1_leader_teleop.py`, `exo_teleop_win.py`, `start_dual_g1_collect.ps1`, `voice_control.py`, and `g1_cmd.py` to invoke the sibling **`g1-bimanual-rua`** module via `[P]`, voice `"自动预对准"`, or `.\g1.ps1 prealign`.
- Preserves 100% compatibility with existing VLA teleop defaults and the `g1_exo_teleop_v1` dataset schema.
- Added post-pre-align **1:1 Leader–Follower pose synchronization** (`tol_rad=0.025`, `max_diff_deg` verification).
