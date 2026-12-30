#!/usr/bin/env bash
set -euo pipefail

# PC2 launcher for the Autonomous Tabletop USB Grasp Agent gateway.
# Default is strictly READ-ONLY (zero robot motion). Pass --enable-motion only
# after dry-run review. Always restores videohub_pc4 on Ctrl+C / exit.

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
IFACE="${IFACE:-eth0}"
DOMAIN="${DOMAIN:-0}"
RIGHT_PORT="${RIGHT_PORT:-/dev/inspire_right}"
LEFT_PORT="${LEFT_PORT:-/dev/inspire_left}"
LEFT_WRIST_DEV="${LEFT_WRIST_DEV:-}"
RIGHT_WRIST_DEV="${RIGHT_WRIST_DEV:-}"
WRIST_WIDTH="${WRIST_WIDTH:-1280}"
WRIST_HEIGHT="${WRIST_HEIGHT:-720}"
WRIST_FPS="${WRIST_FPS:-30}"
NO_WRIST=0
VELOCITY="${VELOCITY:-300}"
FORCE="${FORCE:-1000}"
ENABLE_MOTION=0
LOG_DIR="${HOME}/g1_onboard_logs"
mkdir -p "${LOG_DIR}"
STAMP="$(date +%Y%m%d_%H%M%S)"
FORCE_LOG="${LOG_DIR}/grasp_force_${STAMP}.csv"
HAND_LOG="${LOG_DIR}/grasp_hand_${STAMP}.log"
ARM_LOG="${LOG_DIR}/grasp_arm_${STAMP}.log"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --enable-motion) ENABLE_MOTION=1; shift ;;
        --left-wrist)
            LEFT_WRIST_DEV="${2:-}"
            shift 2 ;;
        --right-wrist)
            RIGHT_WRIST_DEV="${2:-}"
            shift 2 ;;
        --no-wrist) NO_WRIST=1; shift ;;
        -h|--help)
            echo "Usage: $0 [--enable-motion] [--left-wrist DEV] [--right-wrist DEV] [--no-wrist]"
            exit 0 ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 2 ;;
    esac
done

HAND_PID=""
ARM_PID=""
GW_PID=""
STOPPED_VIDEOHUB=0

cleanup() {
    echo ""
    echo "[grasp_gw] Cleaning up..."
    for pid in "${GW_PID}" "${ARM_PID}" "${HAND_PID}"; do
        if [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null; then
            kill -INT "${pid}" 2>/dev/null || true
            wait "${pid}" 2>/dev/null || true
        fi
    done
    if [[ "${STOPPED_VIDEOHUB}" == "1" ]]; then
        if ! pgrep -x videohub_pc4 >/dev/null 2>&1; then
            echo "[grasp_gw] Restoring /unitree/module/video_hub_pc4/videohub_pc4 /dev/video4 ..."
            sudo sh -c 'setsid /unitree/module/video_hub_pc4/videohub_pc4 /dev/video4 >/dev/null 2>&1 </dev/null &'
            sleep 1.5
            pgrep -a -x videohub_pc4 || echo "[grasp_gw] WARNING: verify videohub_pc4 manually!"
        fi
    fi
    echo "[grasp_gw] Done."
}
trap cleanup EXIT INT TERM

# Authenticate sudo upfront BEFORE spawning background processes so [hb] logs never bury the prompt.
if pgrep -x videohub_pc4 >/dev/null 2>&1; then
    echo "[grasp_gw] Need sudo once to pause/restore videohub_pc4 (sudo password):"
    sudo -v
fi

if [[ "${ENABLE_MOTION}" == "1" ]]; then
    echo "[grasp_gw] Starting inspire_rw_bridge (SetVelocity=${VELOCITY}, SetForce=${FORCE} g) -> ${HAND_LOG}"
    "${SCRIPT_DIR}/build/inspire_rw_bridge" \
        --iface "${IFACE}" --domain "${DOMAIN}" \
        --right "${RIGHT_PORT}" --left "${LEFT_PORT}" \
        --hz 50 --velocity "${VELOCITY}" --force "${FORCE}" \
        --read-force --force-log "${FORCE_LOG}" >"${HAND_LOG}" 2>&1 &
    HAND_PID=$!
    ARM_FLAGS=(--enable-motion)
else
    echo "[grasp_gw] Starting inspire_readonly_bridge (READ-ONLY safe default) -> ${HAND_LOG}"
    "${SCRIPT_DIR}/build/inspire_readonly_bridge" \
        --iface "${IFACE}" --domain "${DOMAIN}" \
        --right "${RIGHT_PORT}" --left "${LEFT_PORT}" \
        --hz 50 --read-force --force-log "${FORCE_LOG}" >"${HAND_LOG}" 2>&1 &
    HAND_PID=$!
    ARM_FLAGS=()
fi

sleep 1.5
if ! kill -0 "${HAND_PID}" 2>/dev/null; then
    echo "ERROR: hand bridge exited early. Check ${HAND_LOG}" >&2
    exit 1
fi

echo "[grasp_gw] Starting g1_arm_bridge -> ${ARM_LOG}"
"${SCRIPT_DIR}/build/g1_arm_bridge" --iface "${IFACE}" --domain "${DOMAIN}" --port 18555 "${ARM_FLAGS[@]}" >"${ARM_LOG}" 2>&1 &
ARM_PID=$!
sleep 1
if ! kill -0 "${ARM_PID}" 2>/dev/null; then
    echo "ERROR: g1_arm_bridge exited early. Check ${ARM_LOG}" >&2
    exit 1
fi

GW_CAM_ARGS=()
if pgrep -x videohub_pc4 >/dev/null 2>&1; then
    STOPPED_VIDEOHUB=1
    GW_CAM_ARGS+=(--stop-videohub)
    echo "[grasp_gw] Will stop videohub_pc4 just-in-time inside gateway (auto-restores on exit)..."
fi

GW_WRIST_ARGS=()
if [[ "${NO_WRIST}" == "0" ]]; then
    if [[ -z "${LEFT_WRIST_DEV}" ]] && [[ -e /dev/cam_hand_left ]]; then
        LEFT_WRIST_DEV="/dev/cam_hand_left"
    fi
    if [[ -z "${RIGHT_WRIST_DEV}" ]] && [[ -e /dev/cam_hand_right ]]; then
        RIGHT_WRIST_DEV="/dev/cam_hand_right"
    fi
    if [[ -n "${LEFT_WRIST_DEV}" ]]; then
        GW_WRIST_ARGS+=(--left-wrist-dev "${LEFT_WRIST_DEV}")
    fi
    if [[ -n "${RIGHT_WRIST_DEV}" ]]; then
        GW_WRIST_ARGS+=(--right-wrist-dev "${RIGHT_WRIST_DEV}")
    fi
    if [[ ${#GW_WRIST_ARGS[@]} -gt 0 ]]; then
        GW_WRIST_ARGS+=(--wrist-width "${WRIST_WIDTH}" --wrist-height "${WRIST_HEIGHT}" --wrist-fps "${WRIST_FPS}")
        echo "[grasp_gw] Wrist cameras: left='${LEFT_WRIST_DEV:-off}' right='${RIGHT_WRIST_DEV:-off}' (${WRIST_WIDTH}x${WRIST_HEIGHT}@${WRIST_FPS})"
    fi
fi

echo "[grasp_gw] Starting g1_grasp_gateway.py on http://0.0.0.0:18556 ..."
echo "[grasp_gw] Ready! Logs: ${HAND_LOG} | ${ARM_LOG} | ${FORCE_LOG}"
echo "[grasp_gw] Press Ctrl+C to stop cleanly."
GW_RC=0
for attempt in 1 2 3 4; do
    python3 "${SCRIPT_DIR}/g1_grasp_gateway.py" \
        --bind 0.0.0.0 --port 18556 --bridge-port 18555 \
        --force-log "${FORCE_LOG}" "${GW_CAM_ARGS[@]}" "${GW_WRIST_ARGS[@]}" &
    GW_PID=$!
    set +e
    wait "${GW_PID}"
    GW_RC=$?
    set -e
    GW_PID=""
    if [[ "${GW_RC}" == "75" ]] && [[ "${attempt}" -lt 4 ]]; then
        echo "[grasp_gw] D435i busy race (attempt ${attempt}/4), retrying with fresh process..."
        sleep 0.3
        continue
    fi
    break
done
exit "${GW_RC}"
