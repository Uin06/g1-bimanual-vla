#pragma once

// OS-independent, strictly read-only Inspire RH56DFQ serial protocol helpers.
// Contains ONLY register-read framing (opcode 0x11) for ANGLE_ACT (0x060A) and
// FORCE_ACT (0x062E). Intentionally defines NO write opcodes or set registers.

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace inspire {

inline constexpr uint8_t kReqHdr0 = 0xEB;
inline constexpr uint8_t kReqHdr1 = 0x90;
inline constexpr uint8_t kRespHdr0 = 0x90;
inline constexpr uint8_t kRespHdr1 = 0xEB;

inline constexpr uint8_t kReadOpcode = 0x11;
inline constexpr uint16_t kRegAngleAct = 0x060A;  // 6 x int16, nominal [0, 1000]
inline constexpr uint16_t kRegForceAct = 0x062E;  // 6 x int16, raw force feedback

inline constexpr size_t kNumFingers = 6;
inline constexpr uint8_t kRegBytes = 12;          // 6 * sizeof(int16_t)
inline constexpr size_t kReqLen = 9;
inline constexpr size_t kRespLen = 20;            // 2 hdr + 1 id + 1 len + 1 op + 2 addr + 12 data + 1 csum
inline constexpr uint8_t kRespLenField = 0x0F;    // 1 op + 2 addr + 12 data = 15

inline constexpr int16_t kAngleFaultMin = -50;
inline constexpr int16_t kAngleFaultMax = 1050;

inline constexpr std::array<const char*, kNumFingers> kFingerNames = {
    "pinky", "ring", "middle", "index", "thumb_bend", "thumb_rotation"
};

inline uint8_t checksum_low8(const uint8_t* data, size_t len) noexcept {
    uint32_t sum = 0;
    for (size_t i = 0; i < len; ++i) {
        sum += data[i];
    }
    return static_cast<uint8_t>(sum & 0xFFu);
}

// Builds a 9-byte read-register request:
//   [0xEB, 0x90, id, 0x04, 0x11, addr_lo, addr_hi, reg_bytes, checksum]
// where checksum = sum(bytes[2..7]) & 0xFF.
inline std::array<uint8_t, kReqLen> build_read_request(
    uint8_t id,
    uint16_t reg_addr,
    uint8_t reg_bytes = kRegBytes) noexcept {
    std::array<uint8_t, kReqLen> frame = {
        kReqHdr0,
        kReqHdr1,
        id,
        0x04,
        kReadOpcode,
        static_cast<uint8_t>(reg_addr & 0xFFu),
        static_cast<uint8_t>((reg_addr >> 8) & 0xFFu),
        reg_bytes,
        0x00,
    };
    frame[kReqLen - 1] = checksum_low8(&frame[2], kReqLen - 3);
    return frame;
}

// Scans buf for a valid 20-byte read response matching expected_id and expected_addr.
// Resyncs past any leading noise bytes before 0x90 0xEB.
// If consumed != nullptr, reports how many bytes were consumed through the end of
// the matched frame (or the discardable prefix if false).
inline bool parse_read_response(
    const uint8_t* buf,
    size_t len,
    uint8_t expected_id,
    uint16_t expected_addr,
    std::array<int16_t, kNumFingers>& out,
    size_t* consumed = nullptr) noexcept {
    if (consumed) {
        *consumed = 0;
    }
    if (!buf || len < kRespLen) {
        return false;
    }

    const uint8_t addr_lo = static_cast<uint8_t>(expected_addr & 0xFFu);
    const uint8_t addr_hi = static_cast<uint8_t>((expected_addr >> 8) & 0xFFu);

    for (size_t i = 0; i + kRespLen <= len; ++i) {
        if (buf[i] != kRespHdr0 || buf[i + 1] != kRespHdr1) {
            continue;
        }
        const uint8_t* f = buf + i;
        if (f[2] != expected_id ||
            f[3] != kRespLenField ||
            f[4] != kReadOpcode ||
            f[5] != addr_lo ||
            f[6] != addr_hi) {
            continue;
        }
        const uint8_t expected_csum = checksum_low8(&f[2], 17);  // bytes [2..18]
        if (f[19] != expected_csum) {
            continue;
        }

        for (size_t k = 0; k < kNumFingers; ++k) {
            const uint16_t u = static_cast<uint16_t>(f[7 + 2 * k]) |
                               (static_cast<uint16_t>(f[8 + 2 * k]) << 8);
            out[k] = static_cast<int16_t>(u);
        }
        if (consumed) {
            *consumed = i + kRespLen;
        }
        return true;
    }
    return false;
}

// Rejects implausible raw angle readings (< -50 or > 1050).
// Clamps slightly out-of-bounds readings in [-50, 0) or (1000, 1050] to [0, 1000]
// and normalizes to [0.0f, 1.0f] as required by G1_Inspire/vla/inspire_io.py.
inline bool normalize_angle_q(int16_t raw, float& q_out) noexcept {
    if (raw < kAngleFaultMin || raw > kAngleFaultMax) {
        return false;
    }
    int16_t clamped = raw;
    if (clamped < 0) {
        clamped = 0;
    } else if (clamped > 1000) {
        clamped = 1000;
    }
    const float q = static_cast<float>(clamped) / 1000.0f;
    if (!std::isfinite(q) || q < 0.0f || q > 1.0f) {
        return false;
    }
    q_out = q;
    return true;
}

// Packs paired hands into Unitree DFX wire order: right[0..5], left[6..11].
// Matches dfx_inspire_service and G1_Inspire/vla/inspire_io.py (wire_order="right,left").
inline std::array<float, 12> pack_dfx_wire_order(
    const std::array<float, kNumFingers>& right_q,
    const std::array<float, kNumFingers>& left_q) noexcept {
    std::array<float, 12> wire{};
    for (size_t i = 0; i < kNumFingers; ++i) {
        wire[i] = right_q[i];
        wire[i + kNumFingers] = left_q[i];
    }
    return wire;
}

}  // namespace inspire
