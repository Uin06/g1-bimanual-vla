#pragma once

// OS-independent C++17 Inspire RH56DFQ write-register protocol helpers.
// Keeps inspire_protocol.hpp strictly read-only.

#include "inspire_protocol.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace inspire {

inline constexpr uint8_t kWriteOpcode = 0x12;
inline constexpr uint16_t kRegSetPosition = 0x05CE;  // 6 x int16, [0, 1000]
inline constexpr uint16_t kRegSetForce = 0x05DA;     // 6 x int16, force limit (g)
inline constexpr uint16_t kRegSetVelocity = 0x05F2;  // 6 x int16, speed limit

inline constexpr size_t kWriteReqLen = 20;           // 2 hdr + 1 id + 1 len + 1 op + 2 addr + 12 data + 1 csum
inline constexpr uint8_t kWriteReqLenField = 0x0F;   // 1 op + 2 addr + 12 data = 15
inline constexpr size_t kWriteRespLen = 9;           // 2 hdr + 1 id + 1 len + 1 op + 2 addr + 1 status + 1 csum
inline constexpr uint8_t kWriteRespLenField = 0x04;  // 1 op + 2 addr + 1 status = 4
inline constexpr uint8_t kAckOk = 0x01;

// Builds a 20-byte write-register request:
//   [0xEB, 0x90, id, 0x0F, 0x12, addr_lo, addr_hi, d0..d11 (LE int16), checksum]
// where checksum = sum(bytes[2..18]) & 0xFF.
inline std::array<uint8_t, kWriteReqLen> build_write_request(
    uint8_t id,
    uint16_t reg_addr,
    const std::array<int16_t, kNumFingers>& vals) noexcept {
    std::array<uint8_t, kWriteReqLen> f{};
    f[0] = kReqHdr0;
    f[1] = kReqHdr1;
    f[2] = id;
    f[3] = kWriteReqLenField;
    f[4] = kWriteOpcode;
    f[5] = static_cast<uint8_t>(reg_addr & 0xFFu);
    f[6] = static_cast<uint8_t>((reg_addr >> 8) & 0xFFu);
    for (size_t k = 0; k < kNumFingers; ++k) {
        const uint16_t u = static_cast<uint16_t>(vals[k]);
        f[7 + 2 * k] = static_cast<uint8_t>(u & 0xFFu);
        f[8 + 2 * k] = static_cast<uint8_t>((u >> 8) & 0xFFu);
    }
    f[19] = checksum_low8(&f[2], 17);
    return f;
}

// Scans buf for a valid 9-byte write ACK response matching expected_id and expected_addr.
// Sets *status_out to the hand's ACK byte when a structurally valid frame is found.
// Returns true ONLY when status == kAckOk (0x01).
inline bool parse_write_ack(
    const uint8_t* buf,
    size_t len,
    uint8_t expected_id,
    uint16_t expected_addr,
    uint8_t* status_out = nullptr,
    bool* frame_found = nullptr,
    size_t* consumed = nullptr) noexcept {
    if (status_out) *status_out = 0xFF;
    if (frame_found) *frame_found = false;
    if (consumed) *consumed = 0;
    if (!buf || len < kWriteRespLen) {
        return false;
    }

    const uint8_t addr_lo = static_cast<uint8_t>(expected_addr & 0xFFu);
    const uint8_t addr_hi = static_cast<uint8_t>((expected_addr >> 8) & 0xFFu);

    for (size_t i = 0; i + kWriteRespLen <= len; ++i) {
        if (buf[i] != kRespHdr0 || buf[i + 1] != kRespHdr1) {
            continue;
        }
        const uint8_t* f = buf + i;
        if (f[2] != expected_id ||
            f[3] != kWriteRespLenField ||
            f[4] != kWriteOpcode ||
            f[5] != addr_lo ||
            f[6] != addr_hi) {
            continue;
        }
        const uint8_t expected_csum = checksum_low8(&f[2], 6);  // bytes [2..7]
        if (f[8] != expected_csum) {
            continue;
        }
        if (status_out) *status_out = f[7];
        if (frame_found) *frame_found = true;
        if (consumed) *consumed = i + kWriteRespLen;
        return f[7] == kAckOk;
    }
    return false;
}

// Converts normalized q in [0.0, 1.0] to raw Inspire register units [0, 1000].
inline bool denormalize_q_to_raw(float q, int16_t& raw_out) noexcept {
    if (!std::isfinite(q) || q < 0.0f || q > 1.0f) {
        return false;
    }
    long v = std::lround(static_cast<double>(q) * 1000.0);
    if (v < 0) v = 0;
    if (v > 1000) v = 1000;
    raw_out = static_cast<int16_t>(v);
    return true;
}

// Unpacks Unitree DFX wire order (right[0..5], left[6..11]) into raw [0, 1000] arrays.
inline bool unpack_dfx_wire_order(
    const std::array<float, 12>& wire,
    std::array<int16_t, kNumFingers>& right_raw,
    std::array<int16_t, kNumFingers>& left_raw) noexcept {
    std::array<int16_t, kNumFingers> r{};
    std::array<int16_t, kNumFingers> l{};
    for (size_t i = 0; i < kNumFingers; ++i) {
        if (!denormalize_q_to_raw(wire[i], r[i])) {
            return false;
        }
        if (!denormalize_q_to_raw(wire[i + kNumFingers], l[i])) {
            return false;
        }
    }
    right_raw = r;
    left_raw = l;
    return true;
}

}  // namespace inspire
