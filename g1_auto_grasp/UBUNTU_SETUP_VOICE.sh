#!/usr/bin/env bash
set -euo pipefail

# Ubuntu workstation setup for offline Chinese voice-controlled G1 teleop recording.
# Safe to run on your Ubuntu laptop (NOT on G1 PC2 Orin NX!).

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
MODEL_DIR="${SCRIPT_DIR}/models"
MODEL_NAME="vosk-model-small-cn-0.22"
MODEL_URL="https://alphacephei.com/vosk/models/${MODEL_NAME}.zip"

echo "[1/3] Installing system audio packages (libportaudio2, espeak-ng, unzip)..."
sudo apt-get update -qq
sudo apt-get install -y libportaudio2 espeak-ng unzip curl python3-pip

echo "[2/3] Installing Python packages (pyserial, numpy, requests, vosk, sounddevice)..."
python3 -m pip install --user -U pyserial numpy requests vosk sounddevice

echo "[3/3] Downloading offline Chinese Vosk model (~42 MB) -> ${MODEL_DIR}/${MODEL_NAME}"
mkdir -p "${MODEL_DIR}"
if [[ -d "${MODEL_DIR}/${MODEL_NAME}" ]]; then
    echo "  Model already exists; skipping download."
else
    TMP_ZIP="${MODEL_DIR}/${MODEL_NAME}.zip"
    curl -L --fail -o "${TMP_ZIP}" "${MODEL_URL}"
    unzip -q -o "${TMP_ZIP}" -d "${MODEL_DIR}"
    rm -f "${TMP_ZIP}"
fi

echo ""
echo "[done] Verify serial group & voice backend:"
echo "  groups | grep -qw dialout || echo 'Run: sudo usermod -aG dialout $USER && re-login'"
echo "  python3 ${SCRIPT_DIR}/voice_control.py --backend vosk --self-test"
