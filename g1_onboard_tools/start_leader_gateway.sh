#!/usr/bin/env bash
set -euo pipefail

# PC2 launcher for the Leader (Master) Unitree G1 on port 18557 (no camera, no sudo).
# - Default (no flag): strictly READ-ONLY g1_arm_bridge (safe in zero-torque mode).
# - With --enable-motion: starts inspire_rw_bridge (if /dev/inspire_{right,left} exist)
#   and g1_arm_bridge --enable-motion so Leader can move to chest-ready stance, match
#   Follower hand shape, and run 85% gravity-compensated light teach mode (/arm/teach).

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
IFACE="${IFACE:-eth0}"
DOMAIN="${DOMAIN:-0}"
PORT="${PORT:-18557}"
BRIDGE_PORT="${BRIDGE_PORT:-18555}"
RIGHT_PORT="${RIGHT_PORT:-/dev/inspire_right}"
LEFT_PORT="${LEFT_PORT:-/dev/inspire_left}"
VELOCITY="${VELOCITY:-300}"
FORCE="${FORCE:-750}"
ENABLE_MOTION=0
NO_HANDS=0
LOG_DIR="${HOME}/g1_onboard_logs"
mkdir -p "${LOG_DIR}"
STAMP="$(date +%Y%m%d_%H%M%S)"
ARM_LOG="${LOG_DIR}/leader_arm_${STAMP}.log"
HAND_LOG="${LOG_DIR}/leader_hand_${STAMP}.log"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --enable-motion) ENABLE_MOTION=1; shift ;;
        --no-hands) NO_HANDS=1; shift ;;
        --port) PORT="${2:-18557}"; shift 2 ;;
        -h|--help)
            echo "Usage: $0 [--enable-motion] [--no-hands] [--port PORT]"
            exit 0 ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 2 ;;
    esac
done

HAND_PID=""
ARM_PID=""
GW_PID=""

cleanup() {
    echo ""
    echo "[leader_gw] Cleaning up..."
    for pid in "${GW_PID}" "${ARM_PID}" "${HAND_PID}"; do
        if [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null; then
            kill -INT "${pid}" 2>/dev/null || true
            wait "${pid}" 2>/dev/null || true
        fi
    done
    echo "[leader_gw] Done."
}
trap cleanup EXIT INT TERM

ARM_FLAGS=()
if [[ "${ENABLE_MOTION}" == "1" ]]; then
    ARM_FLAGS=(--enable-motion)
    if [[ "${NO_HANDS}" == "0" ]] && [[ -e "${RIGHT_PORT}" ]] && [[ -e "${LEFT_PORT}" ]]; then
        echo "[leader_gw] Starting inspire_rw_bridge (SetVelocity=${VELOCITY}, SetForce=${FORCE} g) -> ${HAND_LOG}"
        "${SCRIPT_DIR}/build/inspire_rw_bridge" \
            --iface "${IFACE}" --domain "${DOMAIN}" \
            --right "${RIGHT_PORT}" --left "${LEFT_PORT}" \
            --hz 50 --velocity "${VELOCITY}" --force "${FORCE}" >"${HAND_LOG}" 2>&1 &
        HAND_PID=$!
        sleep 1.5
        if ! kill -0 "${HAND_PID}" 2>/dev/null; then
            echo "[leader_gw] WARNING: inspire_rw_bridge exited early (check ${HAND_LOG}); continuing arms-only."
            HAND_PID=""
        fi
    else
        echo "[leader_gw] Hands bridge skipped (no /dev/inspire_{right,left} or --no-hands)."
    fi
    echo "[leader_gw] Starting MOTION-ENABLED g1_arm_bridge (supports /arm/teach) -> ${ARM_LOG}"
else
    echo "[leader_gw] Starting READ-ONLY g1_arm_bridge (no --enable-motion) -> ${ARM_LOG}"
fi

"${SCRIPT_DIR}/build/g1_arm_bridge" --iface "${IFACE}" --domain "${DOMAIN}" --port "${BRIDGE_PORT}" "${ARM_FLAGS[@]}" >"${ARM_LOG}" 2>&1 &
ARM_PID=$!
sleep 1.0
if ! kill -0 "${ARM_PID}" 2>/dev/null; then
    echo "ERROR: g1_arm_bridge exited early. Check ${ARM_LOG}" >&2
    exit 1
fi

echo "[leader_gw] Starting gateway on http://0.0.0.0:${PORT} (no camera)..."
python3 "${SCRIPT_DIR}/g1_grasp_gateway.py" \
    --bind 0.0.0.0 --port "${PORT}" --bridge-port "${BRIDGE_PORT}" --no-camera &
GW_PID=$!
wait "${GW_PID}"
