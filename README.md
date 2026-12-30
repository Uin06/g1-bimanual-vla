# G1 Bimanual VLA — Dual-G1 Teleoperation, PC2 Bridges & 3-View Data Collection

The main **VLA (Vision–Language–Action)** data-collection and teleoperation platform for bimanual connector insertion on a **Unitree G1-29 EDU** humanoid robot equipped with dual **Inspire RH56DFQ** dexterous hands.

> **Companion Repository (RUA Pre-Alignment Module)**:
> Autonomous visual pre-alignment (pure-geometry D435i & plug-agnostic local Qwen3-VL), pre-collection checks, and dataset auditing live in the companion repository:
> **[Uin06/g1-bimanual-rua](https://github.com/Uin06/g1-bimanual-rua)**

---

## System Architecture

```mermaid
flowchart LR
    subgraph Input["Operator Control"]
        L["Leader G1 (Wi-Fi :18557)<br/>98% Gravity-Comp Teach"]
        E["XL330 Exoskeleton (USB)<br/>Fallback Teleop"]
        V["Windows SAPI Voice<br/>& Hotkeys [S]/[SPACE]/[P]/[L]/[M]/[V]"]
    end

    subgraph Host["Host Collector (g1_auto_grasp/)"]
        T["g1_leader_teleop.py / exo_teleop_win.py<br/>EnvCollisionChecker + GripFirmnessMonitor"]
        W["PersistentWristPool<br/>VID/PID Auto-Bound USB Wrist Cams"]
        D["3-View Episode Recorder<br/>g1_exo_teleop_v1 (front + left_wrist + right_wrist)"]
    end

    subgraph PC2["Follower G1 PC2 (Ethernet :18556, g1_onboard_tools/)"]
        GW["g1_grasp_gateway.py<br/>D435i RGB-D + HTTP API"]
        ARM["g1_arm_bridge (C++)<br/>50 Hz rt/arm_sdk"]
        HND["inspire_rw_bridge (C++)<br/>RH56DFQ ForceLimit 1000g"]
    end

    RUA["Companion RUA Repo<br/>g1-bimanual-rua<br/>[P] Auto Pre-Align + Preflight + Audit"]

    L --> T
    E --> T
    V --> T
    T <--> GW
    GW <--> ARM
    GW <--> HND
    W --> T
    T --> D
    RUA -. "Optional [P] pre-align hook" .-> T
```

---

## Repository Layout

| Directory / File | Description |
|---|---|
| `g1_auto_grasp/` | Host-side kinematics, collision checking, Dual-G1 / exoskeleton teleop, voice control, 3-view recording, hand jogger, and episode reviewer |
| `g1_auto_grasp/g1_leader_teleop.py` | Isomorphic 1:1 Dual-G1 Leader–Follower teleop with Da Vinci precision controls (`[T]` teach, `[M]` micro-gear, `[L]` lock left arm, `[V]` 2× wrist preview, `[P]` pre-align) |
| `g1_auto_grasp/exo_teleop_win.py` | Exoskeleton teleop, `EnvCollisionChecker`-verified chest-ready / wing-sweep home / `_move_leader_direct` (`over_high` fallback across 30/30 pose transitions) |
| `g1_auto_grasp/g1_cmd.py` & `g1.ps1` | Unified command-line wrapper (`status`, `ready`, `home`, `jog`, `dual-collect`, `prealign`, `preflight`, `audit-data`, `review`) |
| `g1_auto_grasp/review_episodes.py` | Browser-based 3-view episode replay & trimming tool |
| `g1_auto_grasp/voice_control.py` | Windows SAPI Chinese voice command listener (collision-free full phrases) |
| `g1_auto_grasp/wrist_camera.py` | USB VID/PID auto-binding dual-wrist camera pool (`PersistentWristPool`) |
| `g1_auto_grasp/auto_grasp.py` / `vlm_agent.py` | Earlier single-object tabletop autonomous grasp agent |
| `g1_onboard_tools/` | Zero-extra-dependency C++17 & Python 3 onboard bridges for Unitree G1 PC2 (`Ubuntu 20.04 / aarch64`) |
| `g1_onboard_tools/g1_arm_bridge.cpp` | 50 Hz `rt/arm_sdk` streaming & gravity-compensated teach bridge |
| `g1_onboard_tools/inspire_rw_bridge.cpp` | Dual RH56DFQ RS-485 read/write bridge (`FORCE=1000 g` default, handles static index zero-bias) |
| `g1_onboard_tools/g1_grasp_gateway.py` | HTTP gateway (`:18556` Follower / `:18557` Leader) unifying arm, hand, and aligned D435i RGB-D |
| `docs/VLA_IMPLEMENTATION_LOG.md` | Full chronological engineering record of the VLA platform |

---

## Quick Start

### 1. Configure Local Leader Config
Copy `g1_auto_grasp/leader_g1.json.example` to `g1_auto_grasp/leader_g1.json` and fill in your Leader G1 IP / hotspot settings (never commit the live `leader_g1.json`).

### 2. Build & Start PC2 Onboard Bridges
```bash
# On Follower G1 PC2 (Ubuntu 20.04 / aarch64)
cd ~/g1_onboard_tools
bash build.sh
bash start_grasp_gateway.sh --enable-motion
```

### 3. Run Dual-G1 VLA Data Collection (Windows Host)
```powershell
cd g1_auto_grasp

# Check hardware readiness & existing data
.\g1.ps1 status
.\g1.ps1 grip-check

# Start Dual-G1 teleop + 3-view recording
.\g1.ps1 dual-collect

# Optional: wire in companion RUA auto pre-alignment repo (sibling folder g1_rua/)
.\g1.ps1 dual-collect -PrealignMode geom -PrealignRandMm 12 -PrealignRandDeg 4
.\g1.ps1 dual-collect -PrealignMode qwen -PrealignRandMm 12 -PrealignRandDeg 4
```

### Key Teleop Hotkeys & Voice Commands
- **`[SPACE]`** / `"开始跟随"` `"停止跟随"`: Follow / Hold
- **`[S]`** / `"开始采集"` `"停止采集"`: Start / Stop 3-view episode recording (Mode A keeps following after stop)
- **`[T]`** / `"主手松弛"`: Toggle Leader **98% gravity-compensation teach mode** (max 105%)
- **`[M]`** / `[` `]`: Toggle **`0.55×` micro-gear** precision mode and live-tune scale
- **`[L]`** / `"左手锁定"` `"释放左臂"`: Freeze Follower left arm and tuck Leader left arm rigidly aside
- **`[V]`** / `"放大视野"`: Toggle 2× center zoom on dual wrist microscope preview
- **`[P]`** / `"自动预对准"`: Trigger companion **RUA** pre-alignment (`g1-bimanual-rua`) and sync Leader 1:1
- **`[1]` `[2]` `[0]`**: Toggle left/right hand grip / open both
- **`[G]`** / `"预备位置"`: Move to wide chest-ready stance
- **`[R]`** / `"回到原位"`: Safe 4-waypoint wing-sweep return to rest (syncs Leader when online)

---

## Companion Repository Integration

Place [`Uin06/g1-bimanual-rua`](https://github.com/Uin06/g1-bimanual-rua) as a sibling directory named `g1_rua/` next to `g1_auto_grasp/` to unlock:
- `.\g1.ps1 prealign --interactive` / `--mode {geom,qwen,qwen-fast}`
- `.\g1.ps1 preflight` (6-point read-only pre-collection check)
- `.\g1.ps1 audit-data` (dataset integrity audit across `teleop_ep_*`)

The core VLA teleop and recording stack runs independently even without `g1_rua/`.

---

## Safety Invariants

1. **Never** touch PC1 (`192.168.123.161`) or Windows Ethernet/ICS (`192.168.123.99`).
2. **Never** call `arm_release()` while arms are raised; always end motion with `arm_hold()`.
3. All arm preset moves are pre-validated by `EnvCollisionChecker` with dual-arm clearance enforcement and never send `/hand/cmd`.
4. Always pause (`[SPACE]`) or quit (`[Q]`) before letting go of the exoskeleton or Leader arms.
5. Passwords and local Wi-Fi/MAC configs are excluded from version control (`sync_and_build_pc2.ps1` reads `$env:G1_PC2_PASSWORD`).
