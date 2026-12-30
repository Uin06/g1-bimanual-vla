#!/usr/bin/env bash
set -euo pipefail

# PC2 one-shot onboard collector starter:
#   1. Starts inspire_rw_bridge (or inspire_readonly_bridge if --readonly)
#   2. Temporarily stops videohub_pc4, starts d435i_zmq_server.py on tcp://0.0.0.0:55555
#   3. On Ctrl+C / exit, stops both cleanly and ALWAYS restarts videohub_pc4.

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
IFACE="${IFACE:-eth0}"
DOMAIN="${DOMAIN:-0}"
RIGHT_PORT="${RIGHT_PORT:-/dev/inspire_right}"
LEFT_PORT="${LEFT_PORT:-/dev/inspire_left}"
VELOCITY="${VELOCITY:-300}"
FORCE="${FORCE:-250}"
ZMQ_BIND="${ZMQ_BIND:-0.0.0.0:55555}"
READONLY=0
NO_CAM=0
LOG_DIR="${HOME}/g1_onboard_logs"
mkdir -p "${LOG_DIR}"
STAMP="$(date +%Y%m%d_%H%M%S)"
BRIDGE_LOG="${LOG_DIR}/collect_hand_${STAMP}.log"
FORCE_LOG="${LOG_DIR}/hand_force_${STAMP}.csv"

for arg in "$@"; do
    case "$arg" in
        --readonly) READONLY=1 ;;
        --no-cam) NO_CAM=1 ;;
        -h|--help)
            echo "Usage: $0 [--readonly] [--no-cam]"
            exit 0 ;;
    esac
done

BRIDGE_PID=""
CAM_PID=""
STOPPED_VIDEOHUB=0

cleanup() {
    echo ""
    echo "[onboard] Cleaning up..."
    if [[ -n "${CAM_PID}" ]] && kill -0 "${CAM_PID}" 2>/dev/null; then
        kill -INT "${CAM_PID}" 2>/dev/null || true
        wait "${CAM_PID}" 2>/dev/null || true
    fi
    if [[ -n "${BRIDGE_PID}" ]] && kill -0 "${BRIDGE_PID}" 2>/dev/null; then
        kill -INT "${BRIDGE_PID}" 2>/dev/null || true
        wait "${BRIDGE_PID}" 2>/dev/null || true
    fi
    if [[ "${STOPPED_VIDEOHUB}" == "1" ]]; then
        if ! pgrep -x videohub_pc4 >/dev/null 2>&1; then
            echo "[onboard] Restoring /unitree/module/video_hub_pc4/videohub_pc4 /dev/video4 ..."
            sudo sh -c 'setsid /unitree/module/video_hub_pc4/videohub_pc4 /dev/video4 >/dev/null 2>&1 </dev/null &'
            sleep 1.5
            pgrep -a -x videohub_pc4 || echo "[onboard] WARNING: verify videohub_pc4 manually!"
        fi
    fi
    echo "[onboard] Done."
}
trap cleanup EXIT INT TERM

if [[ ! -e "${RIGHT_PORT}" || ! -e "${LEFT_PORT}" ]]; then
    echo "ERROR: missing ${RIGHT_PORT} or ${LEFT_PORT}. Check udev rule." >&2
    exit 1
fi

# Authenticate sudo upfront BEFORE spawning background processes so [hb] logs never bury the prompt.
if [[ "${NO_CAM}" == "0" ]] && pgrep -x videohub_pc4 >/dev/null 2>&1; then
    echo "[onboard] Need sudo once to pause/restore videohub_pc4 (sudo password):"
    sudo -v
fi

if [[ "${READONLY}" == "1" ]]; then
    BRIDGE_BIN="${SCRIPT_DIR}/build/inspire_readonly_bridge"
    BRIDGE_ARGS=(--iface "${IFACE}" --domain "${DOMAIN}" --right "${RIGHT_PORT}" --left "${LEFT_PORT}" --hz 50 --read-force --force-log "${FORCE_LOG}")
else
    BRIDGE_BIN="${SCRIPT_DIR}/build/inspire_rw_bridge"
    BRIDGE_ARGS=(--iface "${IFACE}" --domain "${DOMAIN}" --right "${RIGHT_PORT}" --left "${LEFT_PORT}" --hz 50 --velocity "${VELOCITY}" --force "${FORCE}" --read-force --force-log "${FORCE_LOG}")
fi

echo "[onboard] Starting $(basename "${BRIDGE_BIN}") -> ${BRIDGE_LOG}"
"${BRIDGE_BIN}" "${BRIDGE_ARGS[@]}" >"${BRIDGE_LOG}" 2>&1 &
BRIDGE_PID=$!
sleep 2
if ! kill -0 "${BRIDGE_PID}" 2>/dev/null; then
    echo "ERROR: bridge exited early. Check ${BRIDGE_LOG}" >&2
    exit 1
fi

if [[ "${NO_CAM}" == "0" ]]; then
    if pgrep -x videohub_pc4 >/dev/null 2>&1; then
        echo "[onboard] Temporarily stopping videohub_pc4 (will auto-restore on exit)..."
        sudo pkill -x videohub_pc4 || true
        STOPPED_VIDEOHUB=1
        released=0
        for _ in 1 2 3 4 5 6 7 8 9 10; do
            if ! sudo fuser /dev/video4 >/dev/null 2>&1; then
                released=1
                break
            fi
            sleep 0.5
        done
        if [[ "${released}" != "1" ]]; then
            echo "ERROR: /dev/video4 is still busy after stopping videohub_pc4:" >&2
            sudo fuser -v /dev/video4 >&2 || true
            exit 1
        fi
    fi
    echo "[onboard] Starting D435i ZMQ server on ${ZMQ_BIND} ..."
    python3 "${SCRIPT_DIR}/d435i_zmq_server.py" serve --bind "${ZMQ_BIND}" --width 640 --height 480 --fps 30 --quality 90 &
    CAM_PID=$!
fi

echo "[onboard] Ready! Logs: ${BRIDGE_LOG} | ${FORCE_LOG}"
echo "[onboard] Press Ctrl+C to stop cleanly."
if [[ -n "${CAM_PID}" ]]; then
    wait "${CAM_PID}"
else
    wait "${BRIDGE_PID}"
fi
