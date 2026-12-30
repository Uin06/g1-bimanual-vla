// Strictly read-only comprehensive onboard diagnostic tool for Unitree G1.
// Creates NO DDS publishers and sends NO motor or hand write commands.
//
// Modes:
//   all     : Runs arm_sdk probe + 20-sample read-only check on both RH56DFQ ports
//   arm_sdk : Subscribes rt/lowstate, rt/arm_sdk, rt/lowcmd to check active writers
//   joints  : Interactive damping-mode physical joint mapping verifier (slots 0..34)
//   hands   : Live baseline + delta press monitor on both RH56DFQ serial ports

#include "inspire_serial.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <unitree/idl/hg/LowCmd_.hpp>
#include <unitree/idl/hg/LowState_.hpp>
#include <unitree/robot/channel/channel_factory.hpp>
#include <unitree/robot/channel/channel_subscriber.hpp>

namespace {

std::atomic<bool> g_stop{false};

void handle_signal(int) {
    g_stop.store(true);
}

constexpr size_t kNumSlots = 35;

constexpr std::array<const char*, kNumSlots> kJointNames = {
    // 0..5 Left leg
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    // 6..11 Right leg
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    // 12..14 Waist
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    // 15..21 Left arm
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    // 22..28 Right arm
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
    // 29..34 Reserved / unused in G1-29
    "kNotUsedJoint",
    "kNotUsedJoint1",
    "kNotUsedJoint2",
    "kNotUsedJoint3",
    "kNotUsedJoint4",
    "kNotUsedJoint5",
};

struct Config {
    std::string mode = "all";
    std::string iface = "eth0";
    int domain = 0;
    double seconds = 6.0;
    std::string port_a = "/dev/ttyUSB1";
    std::string port_b = "/dev/ttyUSB2";
    uint8_t hand_id = 1;
    double threshold_rad = 0.03;
};

void print_usage(const char* prog) {
    std::cout
        << "Usage: " << prog << " [options]\n"
        << "Strictly READ-ONLY Unitree G1 onboard checker (no publishers, no hand writes).\n\n"
        << "Options:\n"
        << "  --mode <all|arm_sdk|joints|hands>  Mode to run (default: all)\n"
        << "  --iface <name>                     DDS network interface (default: eth0)\n"
        << "  --domain <int>                     DDS domain ID (default: 0)\n"
        << "  --seconds <float>                  Probe window for arm_sdk/all (default: 6.0)\n"
        << "  --port-a <path>                    First RH56DFQ serial port (default: /dev/ttyUSB1)\n"
        << "  --port-b <path>                    Second RH56DFQ serial port (default: /dev/ttyUSB2)\n"
        << "  --id <1..254>                      Inspire slave ID (default: 1)\n"
        << "  --threshold-rad <float>            Joint motion threshold in rad (default: 0.03)\n"
        << "  -h, --help                         Show this help\n";
}

bool parse_args(int argc, char** argv, Config& cfg) {
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto need_val = [&](const char* name) -> const char* {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << name << "\n";
                return nullptr;
            }
            return argv[++i];
        };
        if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            std::exit(0);
        } else if (arg == "--mode") {
            const char* v = need_val("--mode");
            if (!v) return false;
            cfg.mode = v;
        } else if (arg == "--iface") {
            const char* v = need_val("--iface");
            if (!v) return false;
            cfg.iface = v;
        } else if (arg == "--domain") {
            const char* v = need_val("--domain");
            if (!v) return false;
            cfg.domain = std::atoi(v);
        } else if (arg == "--seconds") {
            const char* v = need_val("--seconds");
            if (!v) return false;
            cfg.seconds = std::atof(v);
        } else if (arg == "--port-a") {
            const char* v = need_val("--port-a");
            if (!v) return false;
            cfg.port_a = v;
        } else if (arg == "--port-b") {
            const char* v = need_val("--port-b");
            if (!v) return false;
            cfg.port_b = v;
        } else if (arg == "--id") {
            const char* v = need_val("--id");
            if (!v) return false;
            int id = std::atoi(v);
            if (id < 1 || id > 254) {
                std::cerr << "Invalid --id (must be 1..254)\n";
                return false;
            }
            cfg.hand_id = static_cast<uint8_t>(id);
        } else if (arg == "--threshold-rad") {
            const char* v = need_val("--threshold-rad");
            if (!v) return false;
            cfg.threshold_rad = std::atof(v);
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            return false;
        }
    }
    if (cfg.mode != "all" && cfg.mode != "arm_sdk" && cfg.mode != "joints" && cfg.mode != "hands") {
        std::cerr << "Invalid --mode: " << cfg.mode << " (expected all|arm_sdk|joints|hands)\n";
        return false;
    }
    if (cfg.seconds <= 0.0 || cfg.threshold_rad <= 0.0) {
        std::cerr << "--seconds and --threshold-rad must be positive\n";
        return false;
    }
    return true;
}

struct LowStateSnap {
    bool valid = false;
    uint64_t count = 0;
    uint64_t tick_changes = 0;
    uint32_t last_tick = 0;
    uint8_t mode_machine = 0;
    size_t slots = 0;
    std::array<double, kNumSlots> q{};
    std::array<double, kNumSlots> dq{};
    std::array<double, kNumSlots> tau_est{};
    std::array<uint32_t, kNumSlots> motorstate{};
    std::array<bool, kNumSlots> upper_nonzero_seen{};
};

struct CmdStats {
    uint64_t arm_sdk_count = 0;
    double arm_sdk_max_weight = -1.0;
    double arm_sdk_last_weight = 0.0;
    double arm_sdk_max_arm_kp = 0.0;
    uint64_t lowcmd_count = 0;
    double lowcmd_max_arm_kp = 0.0;
};

int run_arm_sdk_probe(const Config& cfg) {
    std::mutex mtx;
    LowStateSnap ls;
    CmdStats cs;

    unitree::robot::ChannelSubscriber<unitree_hg::msg::dds_::LowState_> sub_ls("rt/lowstate");
    unitree::robot::ChannelSubscriber<unitree_hg::msg::dds_::LowCmd_> sub_arm("rt/arm_sdk");
    unitree::robot::ChannelSubscriber<unitree_hg::msg::dds_::LowCmd_> sub_low("rt/lowcmd");

    sub_ls.InitChannel([&](const void* raw) {
        const auto* msg = static_cast<const unitree_hg::msg::dds_::LowState_*>(raw);
        std::lock_guard<std::mutex> lk(mtx);
        const size_t n = msg->motor_state().size();
        ls.slots = n;
        ls.mode_machine = msg->mode_machine();
        const uint32_t tick = msg->tick();
        if (ls.count == 0 || tick != ls.last_tick) {
            if (ls.count > 0) ++ls.tick_changes;
            ls.last_tick = tick;
        }
        const size_t m = std::min(n, kNumSlots);
        for (size_t i = 0; i < m; ++i) {
            const auto& st = msg->motor_state()[i];
            ls.q[i] = st.q();
            ls.dq[i] = st.dq();
            ls.tau_est[i] = st.tau_est();
            ls.motorstate[i] = st.motorstate();
            if (i >= 12 && i <= 28 && st.motorstate() != 0) {
                ls.upper_nonzero_seen[i] = true;
            }
        }
        ++ls.count;
        ls.valid = true;
    }, 1);

    sub_arm.InitChannel([&](const void* raw) {
        const auto* msg = static_cast<const unitree_hg::msg::dds_::LowCmd_*>(raw);
        std::lock_guard<std::mutex> lk(mtx);
        ++cs.arm_sdk_count;
        if (msg->motor_cmd().size() > 29) {
            const double w = msg->motor_cmd()[29].q();
            cs.arm_sdk_last_weight = w;
            if (w > cs.arm_sdk_max_weight) cs.arm_sdk_max_weight = w;
        }
        for (size_t i = 15; i <= 28 && i < msg->motor_cmd().size(); ++i) {
            const double kp = msg->motor_cmd()[i].kp();
            if (kp > cs.arm_sdk_max_arm_kp) cs.arm_sdk_max_arm_kp = kp;
        }
    }, 1);

    sub_low.InitChannel([&](const void* raw) {
        const auto* msg = static_cast<const unitree_hg::msg::dds_::LowCmd_*>(raw);
        std::lock_guard<std::mutex> lk(mtx);
        ++cs.lowcmd_count;
        for (size_t i = 15; i <= 28 && i < msg->motor_cmd().size(); ++i) {
            const double kp = msg->motor_cmd()[i].kp();
            if (kp > cs.lowcmd_max_arm_kp) cs.lowcmd_max_arm_kp = kp;
        }
    }, 1);

    std::cout << "[arm_sdk] Subscribing rt/lowstate, rt/arm_sdk, rt/lowcmd on "
              << cfg.iface << " (domain " << cfg.domain << ") for "
              << cfg.seconds << " s (READ-ONLY)...\n";

    const auto t0 = std::chrono::steady_clock::now();
    const auto end = t0 + std::chrono::duration<double>(cfg.seconds);
    while (!g_stop.load() && std::chrono::steady_clock::now() < end) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    LowStateSnap ls_copy;
    CmdStats cs_copy;
    {
        std::lock_guard<std::mutex> lk(mtx);
        ls_copy = ls;
        cs_copy = cs;
    }

    const double hz = (elapsed > 0.0) ? (static_cast<double>(ls_copy.count) / elapsed) : 0.0;
    std::cout << "\n=== rt/lowstate Summary ===\n"
              << "  samples      : " << ls_copy.count << " (" << std::fixed << std::setprecision(1) << hz << " Hz)\n"
              << "  tick_changes : " << ls_copy.tick_changes << " (last_tick=" << ls_copy.last_tick << ")\n"
              << "  slots        : " << ls_copy.slots << "\n"
              << "  mode_machine : " << static_cast<int>(ls_copy.mode_machine) << "\n";

    std::vector<size_t> bad_flags;
    for (size_t i = 12; i <= 28; ++i) {
        if (ls_copy.upper_nonzero_seen[i]) bad_flags.push_back(i);
    }
    if (bad_flags.empty()) {
        std::cout << "  upper motorstate flags (12..28): all 0 (OK)\n";
    } else {
        std::cout << "  WARNING non-zero motorstate flags on slots:";
        for (size_t idx : bad_flags) std::cout << " " << idx << "(" << kJointNames[idx] << ")";
        std::cout << "\n";
    }

    std::cout << "\n=== Command Topic Activity ===\n"
              << "  rt/arm_sdk msgs : " << cs_copy.arm_sdk_count;
    if (cs_copy.arm_sdk_count == 0) {
        std::cout << "  -> SILENT (no active arm_sdk traffic observed; _CREATED_BY_BARE_DDS_APP_ is idle)\n";
    } else {
        std::cout << "  -> ACTIVE! last_weight=" << std::setprecision(3) << cs_copy.arm_sdk_last_weight
                  << " max_weight=" << cs_copy.arm_sdk_max_weight
                  << " max_arm_kp=" << cs_copy.arm_sdk_max_arm_kp << "\n"
                  << "     DO NOT start G1_Inspire live arm control until this writer is identified and stopped.\n";
    }

    std::cout << "  rt/lowcmd msgs  : " << cs_copy.lowcmd_count;
    if (cs_copy.lowcmd_count == 0) {
        std::cout << "  -> SILENT\n";
    } else {
        std::cout << "  -> ACTIVE! max_arm_kp=" << std::setprecision(3) << cs_copy.lowcmd_max_arm_kp << "\n";
    }

    return ls_copy.count > 0 ? 0 : 2;
}

int run_joints_check(const Config& cfg) {
    std::mutex mtx;
    LowStateSnap ls;

    unitree::robot::ChannelSubscriber<unitree_hg::msg::dds_::LowState_> sub_ls("rt/lowstate");
    sub_ls.InitChannel([&](const void* raw) {
        const auto* msg = static_cast<const unitree_hg::msg::dds_::LowState_*>(raw);
        std::lock_guard<std::mutex> lk(mtx);
        const size_t n = std::min(msg->motor_state().size(), kNumSlots);
        ls.slots = msg->motor_state().size();
        ls.mode_machine = msg->mode_machine();
        ls.last_tick = msg->tick();
        for (size_t i = 0; i < n; ++i) {
            ls.q[i] = msg->motor_state()[i].q();
            ls.dq[i] = msg->motor_state()[i].dq();
            ls.tau_est[i] = msg->motor_state()[i].tau_est();
            ls.motorstate[i] = msg->motor_state()[i].motorstate();
        }
        ++ls.count;
        ls.valid = true;
    }, 1);

    std::cout << "[joints] Waiting for rt/lowstate on " << cfg.iface << " (domain " << cfg.domain << ")...\n";
    const auto wait_end = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!g_stop.load() && std::chrono::steady_clock::now() < wait_end) {
        {
            std::lock_guard<std::mutex> lk(mtx);
            if (ls.count >= 5) break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }

    std::array<double, kNumSlots> q0{};
    size_t n_slots = 0;
    {
        std::lock_guard<std::mutex> lk(mtx);
        if (!ls.valid) {
            std::cerr << "[joints] No rt/lowstate received within 5s.\n";
            return 2;
        }
        q0 = ls.q;
        n_slots = std::min(ls.slots, kNumSlots);
    }

    std::array<bool, kNumSlots> seen_moved{};
    std::array<double, kNumSlots> max_abs_delta{};
    std::cout << "[joints] Baseline captured (" << n_slots << " slots). Gently move each arm joint in damping mode.\n"
              << "         Threshold: " << cfg.threshold_rad << " rad. Press Ctrl+C to finish and print checklist.\n\n";

    constexpr double kRad2Deg = 57.29577951308232;
    while (!g_stop.load()) {
        LowStateSnap snap;
        {
            std::lock_guard<std::mutex> lk(mtx);
            snap = ls;
        }
        std::vector<size_t> active;
        for (size_t i = 0; i < n_slots; ++i) {
            const double d = snap.q[i] - q0[i];
            const double ad = std::fabs(d);
            if (ad > max_abs_delta[i]) max_abs_delta[i] = ad;
            if (ad >= cfg.threshold_rad) {
                seen_moved[i] = true;
                active.push_back(i);
            }
        }

        // ANSI clear screen and home cursor for easy live reading.
        std::cout << "\x1b[2J\x1b[H";
        std::cout << "G1 Read-Only Joint Mapping Check | slots=" << snap.slots
                  << " mode_machine=" << static_cast<int>(snap.mode_machine)
                  << " samples=" << snap.count << " (Ctrl+C to exit)\n";
        std::cout << "Moving joints (|delta| >= " << std::fixed << std::setprecision(3) << cfg.threshold_rad << " rad):\n";
        if (active.empty()) {
            std::cout << "  (none above threshold)\n";
        } else {
            std::cout << "  SLOT  NAME                           q(rad)   dq(r/s)  d(rad)   d(deg)   tau_est\n";
            for (size_t i : active) {
                const double d = snap.q[i] - q0[i];
                std::cout << "  " << std::setw(4) << i << "  "
                          << std::left << std::setw(29) << kJointNames[i] << std::right
                          << " " << std::setw(7) << std::setprecision(3) << snap.q[i]
                          << "  " << std::setw(7) << std::setprecision(3) << snap.dq[i]
                          << "  " << std::setw(7) << std::showpos << d << std::noshowpos
                          << "  " << std::setw(7) << std::showpos << std::setprecision(1) << (d * kRad2Deg) << std::noshowpos
                          << "  " << std::setw(7) << std::setprecision(3) << snap.tau_est[i] << "\n";
            }
        }

        int arm_done = 0;
        std::cout << "\nArm checklist (15..28):\n";
        for (size_t i = 15; i <= 28; ++i) {
            if (seen_moved[i]) ++arm_done;
            std::cout << "  [" << (seen_moved[i] ? "x" : " ") << "] "
                      << std::setw(2) << i << " " << std::left << std::setw(28) << kJointNames[i] << std::right
                      << " max|d|=" << std::fixed << std::setprecision(3) << max_abs_delta[i] << " rad";
            if (i % 2 == 0) std::cout << "\n";
            else std::cout << "   ";
        }
        std::cout << "Verified arm slots: " << arm_done << "/14\n" << std::flush;
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }

    std::cout << "\n=== Final Arm Joint Checklist (15..28) ===\n";
    for (size_t i = 15; i <= 28; ++i) {
        std::cout << "  [" << (seen_moved[i] ? "x" : " ") << "] slot " << std::setw(2) << i
                  << " " << std::left << std::setw(28) << kJointNames[i] << std::right
                  << " max|d|=" << std::fixed << std::setprecision(3) << max_abs_delta[i] << " rad\n";
    }
    return 0;
}

void print_arr6(const char* label, const std::array<int16_t, 6>& v) {
    std::cout << label << "=(";
    for (size_t i = 0; i < 6; ++i) {
        if (i) std::cout << ",";
        std::cout << v[i];
    }
    std::cout << ")";
}

int run_hands_quick_bench(const Config& cfg) {
    std::cout << "\n=== RH56DFQ Read-Only Serial Check (20 samples each) ===\n";
    for (const std::string& port : {cfg.port_a, cfg.port_b}) {
        inspire::InspireSerialReader r;
        const int lat = inspire::read_ftdi_latency_timer(port);
        std::cout << "  " << port << " -> " << inspire::resolve_device_path(port)
                  << " | latency_timer=" << (lat >= 0 ? std::to_string(lat) + " ms" : "n/a") << "\n";
        if (!r.open(port, 115200)) {
            std::cout << "    SKIP/FAIL: " << r.last_error() << "\n";
            continue;
        }
        int ok_a = 0, ok_f = 0;
        double sum_ms = 0.0;
        std::array<int16_t, 6> last_a{}, last_f{};
        for (int k = 0; k < 20 && !g_stop.load(); ++k) {
            double rtt = 0.0;
            if (r.read_angles(cfg.hand_id, last_a, 60, &rtt)) {
                ++ok_a;
                sum_ms += rtt;
            }
            if (r.read_forces(cfg.hand_id, last_f, 60, nullptr)) {
                ++ok_f;
            }
        }
        const double avg = ok_a ? (sum_ms / ok_a) : 0.0;
        const double hz = avg > 0.0 ? (1000.0 / avg) : 0.0;
        std::cout << "    ANG " << ok_a << "/20 avg=" << std::fixed << std::setprecision(2) << avg
                  << " ms (" << std::setprecision(1) << hz << " Hz) ";
        if (ok_a) print_arr6("ANG", last_a);
        std::cout << "\n    FRC " << ok_f << "/20 ";
        if (ok_f) print_arr6("FRC", last_f);
        std::cout << "\n";
    }
    return 0;
}

int run_hands_live(const Config& cfg) {
    struct HandMon {
        std::string port;
        inspire::InspireSerialReader reader;
        bool open = false;
        std::array<int16_t, 6> base_a{};
        std::array<int16_t, 6> base_f{};
        bool has_base = false;
        std::array<int16_t, 6> cur_a{};
        std::array<int16_t, 6> cur_f{};
        bool ok_a = false, ok_f = false;
    };

    std::array<HandMon, 2> hands;
    hands[0].port = cfg.port_a;
    hands[1].port = cfg.port_b;

    for (auto& h : hands) {
        std::cout << "[hands] " << h.port << " -> " << inspire::resolve_device_path(h.port)
                  << " | latency_timer=" << inspire::read_ftdi_latency_timer(h.port) << " ms\n";
        h.open = h.reader.open(h.port, 115200);
        if (!h.open) {
            std::cerr << "  ERROR: " << h.reader.last_error() << "\n";
            return 2;
        }
        std::array<double, 6> sa{}, sf{};
        int na = 0, nf = 0;
        for (int k = 0; k < 5 && !g_stop.load(); ++k) {
            if (h.reader.read_angles(cfg.hand_id, h.cur_a, 60)) {
                for (size_t i = 0; i < 6; ++i) sa[i] += h.cur_a[i];
                ++na;
            }
            if (h.reader.read_forces(cfg.hand_id, h.cur_f, 60)) {
                for (size_t i = 0; i < 6; ++i) sf[i] += h.cur_f[i];
                ++nf;
            }
        }
        if (na == 0 || nf == 0) {
            std::cerr << "  ERROR: Failed to read baseline from " << h.port << "\n";
            return 2;
        }
        for (size_t i = 0; i < 6; ++i) {
            h.base_a[i] = static_cast<int16_t>(std::lround(sa[i] / na));
            h.base_f[i] = static_cast<int16_t>(std::lround(sf[i] / nf));
        }
        h.has_base = true;
    }

    std::cout << "[hands] Baselines captured. Press LEFT/RIGHT index & thumb gently (Ctrl+C to exit).\n";
    while (!g_stop.load()) {
        for (auto& h : hands) {
            h.ok_a = h.reader.read_angles(cfg.hand_id, h.cur_a, 60);
            h.ok_f = h.reader.read_forces(cfg.hand_id, h.cur_f, 60);
        }
        for (const auto& h : hands) {
            if (!h.ok_a && !h.ok_f) continue;
            for (size_t i = 0; i < 6; ++i) {
                const int da = h.ok_a ? (h.cur_a[i] - h.base_a[i]) : 0;
                const int df = h.ok_f ? (h.cur_f[i] - h.base_f[i]) : 0;
                if (std::abs(da) >= 10 || std::abs(df) >= 40) {
                    std::cout << "  HIT " << h.port << " ch" << (i + 1)
                              << " (" << inspire::kFingerNames[i] << ")"
                              << " ANG=" << h.cur_a[i] << " (d=" << std::showpos << da << std::noshowpos << ")"
                              << " FRC=" << h.cur_f[i] << " (d=" << std::showpos << df << std::noshowpos << ")\n"
                              << std::flush;
                }
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);

    Config cfg;
    if (!parse_args(argc, argv, cfg)) {
        return 1;
    }

    if (cfg.mode == "hands") {
        return run_hands_live(cfg);
    }

    unitree::robot::ChannelFactory::Instance()->Init(cfg.domain, cfg.iface);

    if (cfg.mode == "arm_sdk") {
        return run_arm_sdk_probe(cfg);
    }
    if (cfg.mode == "joints") {
        return run_joints_check(cfg);
    }

    // mode == "all"
    const int rc = run_arm_sdk_probe(cfg);
    run_hands_quick_bench(cfg);
    std::cout << "\nNext steps:\n"
              << "  1. Physical joint check (damping mode): " << argv[0] << " --mode joints --iface " << cfg.iface << "\n"
              << "  2. Left/right hand press ID           : " << argv[0] << " --mode hands --port-a " << cfg.port_a << " --port-b " << cfg.port_b << "\n"
              << "  3. Start read-only hand DDS bridge    : ./inspire_readonly_bridge --iface " << cfg.iface << " --right <RIGHT_PORT> --left <LEFT_PORT>\n";
    return rc;
}
