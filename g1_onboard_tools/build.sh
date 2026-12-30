#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SDK_DIR="${UNITREE_SDK2_DIR:-/home/unitree/unitree_sdk2-main}"
BUILD_DIR="${SCRIPT_DIR}/build"

echo "[build] Checking UNITREE_SDK2_DIR=${SDK_DIR}"
for hdr in \
    "${SDK_DIR}/include/unitree/idl/hg/LowState_.hpp" \
    "${SDK_DIR}/include/unitree/idl/hg/LowCmd_.hpp" \
    "${SDK_DIR}/include/unitree/idl/go2/MotorStates_.hpp" \
    "${SDK_DIR}/include/unitree/idl/go2/MotorCmds_.hpp"; do
    if [[ ! -f "${hdr}" ]]; then
        echo "ERROR: Missing required SDK2 header: ${hdr}" >&2
        echo "       Pass UNITREE_SDK2_DIR=/path/to/unitree_sdk2 bash build.sh" >&2
        exit 1
    fi
done

cmake -S "${SCRIPT_DIR}" -B "${BUILD_DIR}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DUNITREE_SDK2_DIR="${SDK_DIR}"
cmake --build "${BUILD_DIR}" -j"$(nproc)"

echo ""
echo "=== Build succeeded ==="
echo "  ${BUILD_DIR}/g1_readonly_check"
echo "  ${BUILD_DIR}/inspire_readonly_bridge"
echo "  ${BUILD_DIR}/inspire_rw_bridge"
echo "  ${BUILD_DIR}/g1_arm_bridge"
echo ""
echo "Suggested read-only commands:"
echo "  1) Probe rt/arm_sdk & both hands:"
echo "     ${BUILD_DIR}/g1_readonly_check --mode all --iface eth0"
echo "  2) Physical damping-mode joint mapping check:"
echo "     ${BUILD_DIR}/g1_readonly_check --mode joints --iface eth0"
echo "  3) Live press-test to identify left/right RH56DFQ ports:"
echo "     ${BUILD_DIR}/g1_readonly_check --mode hands --port-a /dev/ttyUSB1 --port-b /dev/ttyUSB2"
echo "  4) Start read-only paired rt/inspire/state DDS bridge:"
echo "     ${BUILD_DIR}/inspire_readonly_bridge --iface eth0 --right <RIGHT_PORT> --left <LEFT_PORT> --read-force --force-log ~/hand_force.csv"
