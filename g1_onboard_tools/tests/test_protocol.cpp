#include "inspire_protocol.hpp"

#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

namespace {

std::vector<uint8_t> make_fake_response(
    uint8_t id,
    uint16_t addr,
    const std::array<int16_t, 6>& vals,
    uint8_t opcode = inspire::kReadOpcode,
    uint8_t len_field = inspire::kRespLenField) {
    std::vector<uint8_t> f(inspire::kRespLen, 0);
    f[0] = inspire::kRespHdr0;
    f[1] = inspire::kRespHdr1;
    f[2] = id;
    f[3] = len_field;
    f[4] = opcode;
    f[5] = static_cast<uint8_t>(addr & 0xFFu);
    f[6] = static_cast<uint8_t>((addr >> 8) & 0xFFu);
    for (size_t i = 0; i < 6; ++i) {
        const uint16_t u = static_cast<uint16_t>(vals[i]);
        f[7 + 2 * i] = static_cast<uint8_t>(u & 0xFFu);
        f[8 + 2 * i] = static_cast<uint8_t>((u >> 8) & 0xFFu);
    }
    f[19] = inspire::checksum_low8(&f[2], 17);
    return f;
}

void test_request_frames() {
    // Expected: EB 90 01 04 11 0A 06 0C 32
    const auto ang_req = inspire::build_read_request(1, inspire::kRegAngleAct);
    const std::array<uint8_t, 9> expected_ang = {0xEB, 0x90, 0x01, 0x04, 0x11, 0x0A, 0x06, 0x0C, 0x32};
    assert(ang_req == expected_ang);

    // Expected: EB 90 01 04 11 2E 06 0C 56
    const auto frc_req = inspire::build_read_request(1, inspire::kRegForceAct);
    const std::array<uint8_t, 9> expected_frc = {0xEB, 0x90, 0x01, 0x04, 0x11, 0x2E, 0x06, 0x0C, 0x56};
    assert(frc_req == expected_frc);
}

void test_parse_real_readings() {
    // Real readings from 2026-12-24 hardware probe
    const std::array<int16_t, 6> usb1_frc = {-4, 18, -3, 843, 925, 1563};
    const std::array<int16_t, 6> usb2_frc = {-20, 68, 26, 533, 596, 1023};
    const std::array<int16_t, 6> usb1_ang = {3, 0, 0, 146, 368, 230};

    std::array<int16_t, 6> out{};
    size_t consumed = 0;

    auto f1 = make_fake_response(1, inspire::kRegForceAct, usb1_frc);
    assert(inspire::parse_read_response(f1.data(), f1.size(), 1, inspire::kRegForceAct, out, &consumed));
    assert(out == usb1_frc);
    assert(consumed == inspire::kRespLen);

    auto f2 = make_fake_response(1, inspire::kRegForceAct, usb2_frc);
    assert(inspire::parse_read_response(f2.data(), f2.size(), 1, inspire::kRegForceAct, out, &consumed));
    assert(out == usb2_frc);

    auto f3 = make_fake_response(1, inspire::kRegAngleAct, usb1_ang);
    assert(inspire::parse_read_response(f3.data(), f3.size(), 1, inspire::kRegAngleAct, out, &consumed));
    assert(out == usb1_ang);
}

void test_resync_and_rejection() {
    const std::array<int16_t, 6> sample = {100, 200, 300, 400, 500, 600};
    auto valid = make_fake_response(1, inspire::kRegAngleAct, sample);

    // Prepend leading garbage including a false header byte
    std::vector<uint8_t> noisy = {0xFF, 0x00, 0x90, 0x90, 0xEB, 0x02};
    noisy.insert(noisy.end(), valid.begin(), valid.end());

    std::array<int16_t, 6> out{};
    size_t consumed = 0;
    assert(inspire::parse_read_response(noisy.data(), noisy.size(), 1, inspire::kRegAngleAct, out, &consumed));
    assert(out == sample);
    assert(consumed == 6 + inspire::kRespLen);

    // Corrupted checksum
    auto bad_csum = valid;
    bad_csum[19] ^= 0x01;
    assert(!inspire::parse_read_response(bad_csum.data(), bad_csum.size(), 1, inspire::kRegAngleAct, out));

    // Wrong hand ID
    assert(!inspire::parse_read_response(valid.data(), valid.size(), 2, inspire::kRegAngleAct, out));

    // Wrong register address
    assert(!inspire::parse_read_response(valid.data(), valid.size(), 1, inspire::kRegForceAct, out));

    // Short buffer
    assert(!inspire::parse_read_response(valid.data(), valid.size() - 1, 1, inspire::kRegAngleAct, out));
}

void test_normalize_and_wire_order() {
    float q = -1.0f;
    assert(inspire::normalize_angle_q(0, q) && std::fabs(q - 0.0f) < 1e-6f);
    assert(inspire::normalize_angle_q(500, q) && std::fabs(q - 0.5f) < 1e-6f);
    assert(inspire::normalize_angle_q(1000, q) && std::fabs(q - 1.0f) < 1e-6f);
    // Clamping within tolerance
    assert(inspire::normalize_angle_q(-10, q) && std::fabs(q - 0.0f) < 1e-6f);
    assert(inspire::normalize_angle_q(1015, q) && std::fabs(q - 1.0f) < 1e-6f);
    // Fault rejection
    assert(!inspire::normalize_angle_q(-51, q));
    assert(!inspire::normalize_angle_q(1051, q));
    assert(!inspire::normalize_angle_q(-30000, q));

    // Wire order: right[0..5], left[6..11]
    // G1_Inspire/vla/inspire_io.py reorder(wire) == wire[6:] + wire[:6] == left + right
    const std::array<float, 6> right_q = {0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f};
    const std::array<float, 6> left_q = {0.7f, 0.8f, 0.9f, 1.0f, 0.0f, 0.25f};
    const auto wire = inspire::pack_dfx_wire_order(right_q, left_q);
    for (size_t i = 0; i < 6; ++i) {
        assert(wire[i] == right_q[i]);
        assert(wire[i + 6] == left_q[i]);
    }
    // Simulate inspire_io.reorder(wire)
    std::array<float, 12> log_order{};
    for (size_t i = 0; i < 6; ++i) {
        log_order[i] = wire[i + 6];
        log_order[i + 6] = wire[i];
    }
    for (size_t i = 0; i < 6; ++i) {
        assert(log_order[i] == left_q[i]);
        assert(log_order[i + 6] == right_q[i]);
    }
}

}  // namespace

int main() {
    test_request_frames();
    test_parse_real_readings();
    test_resync_and_rejection();
    test_normalize_and_wire_order();
    std::cout << "PASS: all inspire_protocol.hpp unit tests succeeded.\n";
    return 0;
}
