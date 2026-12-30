#include "inspire_rw_protocol.hpp"

#include <array>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <vector>

namespace {

std::vector<uint8_t> make_write_ack(uint8_t id, uint16_t addr, uint8_t status) {
    std::vector<uint8_t> f(inspire::kWriteRespLen, 0);
    f[0] = inspire::kRespHdr0;
    f[1] = inspire::kRespHdr1;
    f[2] = id;
    f[3] = inspire::kWriteRespLenField;
    f[4] = inspire::kWriteOpcode;
    f[5] = static_cast<uint8_t>(addr & 0xFFu);
    f[6] = static_cast<uint8_t>((addr >> 8) & 0xFFu);
    f[7] = status;
    f[8] = inspire::checksum_low8(&f[2], 6);
    return f;
}

void test_write_frames() {
    std::array<int16_t, 6> vel = {300, 300, 300, 300, 300, 300};
    auto f_vel = inspire::build_write_request(1, inspire::kRegSetVelocity, vel);
    assert(f_vel[0] == 0xEB && f_vel[1] == 0x90);
    assert(f_vel[2] == 0x01 && f_vel[3] == 0x0F && f_vel[4] == 0x12);
    assert(f_vel[5] == 0xF2 && f_vel[6] == 0x05);
    assert(f_vel[7] == static_cast<uint8_t>(300 & 0xFF) && f_vel[8] == static_cast<uint8_t>(300 >> 8));
    assert(f_vel[19] == inspire::checksum_low8(&f_vel[2], 17));

    std::array<int16_t, 6> frc = {250, 250, 250, 250, 250, 250};
    auto f_frc = inspire::build_write_request(1, inspire::kRegSetForce, frc);
    assert(f_frc[5] == 0xDA && f_frc[6] == 0x05);
    assert(f_frc[19] == inspire::checksum_low8(&f_frc[2], 17));

    std::array<int16_t, 6> pos = {0, 100, 250, 500, 750, 1000};
    auto f_pos = inspire::build_write_request(1, inspire::kRegSetPosition, pos);
    assert(f_pos[5] == 0xCE && f_pos[6] == 0x05);
    assert(f_pos[19] == inspire::checksum_low8(&f_pos[2], 17));
}

void test_parse_write_ack() {
    uint8_t st = 0;
    bool found = false;
    size_t consumed = 0;

    auto ok_frame = make_write_ack(1, inspire::kRegSetPosition, 0x01);
    assert(inspire::parse_write_ack(ok_frame.data(), ok_frame.size(), 1, inspire::kRegSetPosition, &st, &found, &consumed));
    assert(found && st == 0x01 && consumed == inspire::kWriteRespLen);

    // Leading noise resync
    std::vector<uint8_t> noisy = {0xAA, 0x90, 0x90, 0xEB, 0xFF};
    noisy.insert(noisy.end(), ok_frame.begin(), ok_frame.end());
    assert(inspire::parse_write_ack(noisy.data(), noisy.size(), 1, inspire::kRegSetPosition, &st, &found, &consumed));
    assert(found && st == 0x01 && consumed == 5 + inspire::kWriteRespLen);

    // Non-0x01 status must return false with found=true
    auto err_frame = make_write_ack(1, inspire::kRegSetForce, 0x02);
    assert(!inspire::parse_write_ack(err_frame.data(), err_frame.size(), 1, inspire::kRegSetForce, &st, &found));
    assert(found && st == 0x02);

    // Corrupted checksum must return false with found=false
    auto bad_csum = ok_frame;
    bad_csum[8] ^= 0x01;
    assert(!inspire::parse_write_ack(bad_csum.data(), bad_csum.size(), 1, inspire::kRegSetPosition, &st, &found));
    assert(!found);

    // Wrong address / wrong ID
    assert(!inspire::parse_write_ack(ok_frame.data(), ok_frame.size(), 1, inspire::kRegSetForce, &st, &found));
    assert(!found);
    assert(!inspire::parse_write_ack(ok_frame.data(), ok_frame.size(), 2, inspire::kRegSetPosition, &st, &found));
    assert(!found);
}

void test_denormalize_and_unpack() {
    int16_t raw = -1;
    assert(inspire::denormalize_q_to_raw(0.0f, raw) && raw == 0);
    assert(inspire::denormalize_q_to_raw(0.3075f, raw) && raw == 308);
    assert(inspire::denormalize_q_to_raw(1.0f, raw) && raw == 1000);
    assert(!inspire::denormalize_q_to_raw(-0.001f, raw));
    assert(!inspire::denormalize_q_to_raw(1.001f, raw));
    assert(!inspire::denormalize_q_to_raw(NAN, raw));
    assert(!inspire::denormalize_q_to_raw(INFINITY, raw));

    const std::array<float, 6> right_q = {0.0f, 0.1f, 0.2f, 0.3f, 0.4f, 0.5f};
    const std::array<float, 6> left_q = {0.6f, 0.7f, 0.8f, 0.9f, 1.0f, 0.25f};
    const auto wire = inspire::pack_dfx_wire_order(right_q, left_q);
    std::array<int16_t, 6> r_raw{}, l_raw{};
    assert(inspire::unpack_dfx_wire_order(wire, r_raw, l_raw));
    assert((r_raw == std::array<int16_t, 6>{0, 100, 200, 300, 400, 500}));
    assert((l_raw == std::array<int16_t, 6>{600, 700, 800, 900, 1000, 250}));

    auto bad_wire = wire;
    bad_wire[11] = 1.2f;
    assert(!inspire::unpack_dfx_wire_order(bad_wire, r_raw, l_raw));
}

}  // namespace

int main() {
    test_write_frames();
    test_parse_write_ack();
    test_denormalize_and_unpack();
    std::cout << "PASS: all inspire_rw_protocol.hpp unit tests succeeded.\n";
    return 0;
}
