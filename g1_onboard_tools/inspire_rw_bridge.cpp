// Paired Inspire RH56DFQ read-write DDS bridge (rt/inspire/state + rt/inspire/cmd).
//
// Safety properties:
//   - Refuses to start if --right or --left is missing or resolves to the same device.
//   - On startup, writes SetVelocity (0x05F2) and SetForce (0x05DA) limits to BOTH
//     hands and REQUIRES ACK=0x01 on all 4 writes before publishing or accepting cmds.
//   - Waits until BOTH hands return valid ANGLE_ACT readings before publishing DDS.
//   - Watchdog: if no valid rt/inspire/cmd arrives within --cmd-timeout-ms, stops
//     sending SetPosition so the hands hold their current position safely.
//   - Optional --dry-run-cmd validates & counts rt/inspire/cmd without writing SetPosition.
//
// Wire order matches dfx_inspire_service and G1_Inspire/vla/inspire_io.py:
//   [0..5]  = right hand (pinky, ring, middle, index, thumb_bend, thumb_rotation)
//   [6..11] = left hand  (pinky, ring, middle, index, thumb_bend, thumb_rotation)

#include "inspire_rw_serial.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>

#include <unitree/idl/go2/MotorCmds_.hpp>
#include <unitree/idl/go2/MotorStates_.hpp>
#include <unitree/robot/channel/channel_factory.hpp>
#include <unitree/robot/channel/channel_publisher.hpp>
#include <unitree/robot/channel/channel_subscriber.hpp>

namespace {

constexpr const char* kTopicInspireState = "rt/inspire/state";
constexpr const char* kTopicInspireCmd = "rt/inspire/cmd";

std::atomic<bool> g_stop{false};

void handle_signal(int) {
    g_stop.store(true);
}

struct Config {
    std::string iface = "eth0";
    int domain = 0;
    std::string right_port;
    std::string left_port;
    uint8_t right_id = 1;
    uint8_t left_id = 1;
    double hz = 50.0;
    int stale_ms = 100;
    double startup_timeout_s = 5.0;
    int16_t velocity_limit = 300;
    int16_t force_limit = 250;
    int cmd_timeout_ms = 200;
    bool dry_run_cmd = false;
    bool read_force = false;
    std::string force_log;
};

void print_usage(const char* prog) {
    std::cout
        << "Usage: " << prog << " --right <port> --left <port> [options]\n"
        << "Paired RH56DFQ read-write DDS bridge (rt/inspire/state + rt/inspire/cmd).\n\n"
        << "Required:\n"
        << "  --right <port>              Right hand serial port (e.g. /dev/inspire_right)\n"
        << "  --left <port>               Left hand serial port (e.g. /dev/inspire_left)\n\n"
        << "Options:\n"
        << "  --iface <name>              DDS network interface (default: eth0)\n"
        << "  --domain <int>              DDS domain ID (default: 0)\n"
        << "  --right-id <1..254>         Right hand slave ID (default: 1)\n"
        << "  --left-id <1..254>          Left hand slave ID (default: 1)\n"
        << "  --hz <25..200>              Publish rate in Hz (default: 50)\n"
        << "  --stale-ms <int>            State stale timeout in ms (default: 100)\n"
        << "  --startup-timeout <float>   Wait for both hands in seconds (default: 5.0)\n"
        << "  --velocity <50..500>        Startup SetVelocity limit (default: 300)\n"
        << "  --force <50..1000>          Startup SetForce limit in g (default: 250)\n"
        << "  --cmd-timeout-ms <50..2000> Command watchdog timeout in ms (default: 200)\n"
        << "  --dry-run-cmd               Validate & log rt/inspire/cmd without SetPosition\n"
        << "  --read-force                Also poll FORCE_ACT (0x062E)\n"
        << "  --force-log <path.csv>      Log raw ANG/FRC/lost to CSV (implies --read-force)\n"
        << "  -h, --help                  Show this help\n";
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
        } else if (arg == "--iface") {
            const char* v = need_val("--iface");
            if (!v) return false;
            cfg.iface = v;
        } else if (arg == "--domain") {
            const char* v = need_val("--domain");
            if (!v) return false;
            cfg.domain = std::atoi(v);
        } else if (arg == "--right") {
            const char* v = need_val("--right");
            if (!v) return false;
            cfg.right_port = v;
        } else if (arg == "--left") {
            const char* v = need_val("--left");
            if (!v) return false;
            cfg.left_port = v;
        } else if (arg == "--right-id") {
            const char* v = need_val("--right-id");
            if (!v) return false;
            int id = std::atoi(v);
            if (id < 1 || id > 254) return false;
            cfg.right_id = static_cast<uint8_t>(id);
        } else if (arg == "--left-id") {
            const char* v = need_val("--left-id");
            if (!v) return false;
            int id = std::atoi(v);
            if (id < 1 || id > 254) return false;
            cfg.left_id = static_cast<uint8_t>(id);
        } else if (arg == "--hz") {
            const char* v = need_val("--hz");
            if (!v) return false;
            cfg.hz = std::atof(v);
        } else if (arg == "--stale-ms") {
            const char* v = need_val("--stale-ms");
            if (!v) return false;
            cfg.stale_ms = std::atoi(v);
        } else if (arg == "--startup-timeout") {
            const char* v = need_val("--startup-timeout");
            if (!v) return false;
            cfg.startup_timeout_s = std::atof(v);
        } else if (arg == "--velocity") {
            const char* v = need_val("--velocity");
            if (!v) return false;
            int vel = std::atoi(v);
            if (vel < 50 || vel > 500) {
                std::cerr << "ERROR: --velocity must be in [50, 500].\n";
                return false;
            }
            cfg.velocity_limit = static_cast<int16_t>(vel);
        } else if (arg == "--force") {
            const char* v = need_val("--force");
            if (!v) return false;
            int frc = std::atoi(v);
            if (frc < 50 || frc > 1000) {
                std::cerr << "ERROR: --force must be in [50, 1000] g.\n";
                return false;
            }
            cfg.force_limit = static_cast<int16_t>(frc);
        } else if (arg == "--cmd-timeout-ms") {
            const char* v = need_val("--cmd-timeout-ms");
            if (!v) return false;
            cfg.cmd_timeout_ms = std::atoi(v);
        } else if (arg == "--dry-run-cmd") {
            cfg.dry_run_cmd = true;
        } else if (arg == "--read-force") {
            cfg.read_force = true;
        } else if (arg == "--force-log") {
            const char* v = need_val("--force-log");
            if (!v) return false;
            cfg.force_log = v;
            cfg.read_force = true;
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            return false;
        }
    }

    if (cfg.right_port.empty() || cfg.left_port.empty()) {
        std::cerr << "ERROR: Both --right and --left serial ports are required.\n";
        print_usage(argv[0]);
        return false;
    }
    const std::string right_real = inspire::resolve_device_path(cfg.right_port);
    const std::string left_real = inspire::resolve_device_path(cfg.left_port);
    if (right_real == left_real) {
        std::cerr << "ERROR: --right (" << right_real << ") and --left (" << left_real
                  << ") resolve to the same device!\n";
        return false;
    }
    if (cfg.hz < 25.0 || cfg.hz > 200.0) {
        std::cerr << "ERROR: --hz must be in [25, 200].\n";
        return false;
    }
    if (cfg.stale_ms < 20 || cfg.stale_ms > 2000) {
        std::cerr << "ERROR: --stale-ms must be in [20, 2000].\n";
        return false;
    }
    if (cfg.cmd_timeout_ms < 50 || cfg.cmd_timeout_ms > 2000) {
        std::cerr << "ERROR: --cmd-timeout-ms must be in [50, 2000].\n";
        return false;
    }
    if (cfg.startup_timeout_s <= 0.0) {
        std::cerr << "ERROR: --startup-timeout must be positive.\n";
        return false;
    }
    return true;
}

struct CmdTarget {
    bool has_cmd = false;
    std::array<int16_t, inspire::kNumFingers> raw{};
    std::chrono::steady_clock::time_point stamp{};
};

struct HandSnapshot {
    std::array<int16_t, inspire::kNumFingers> raw_ang{};
    std::array<float, inspire::kNumFingers> q{};
    std::array<int16_t, inspire::kNumFingers> raw_frc{};
    bool has_force = false;
    bool valid = false;
    bool limits_ok = false;
    uint32_t lost_count = 0;
    uint64_t ok_count = 0;
    uint64_t cmd_tx = 0;
    uint64_t cmd_err = 0;
    std::chrono::steady_clock::time_point last_ok_mono{};
    double last_rtt_ms = 0.0;
};

struct HandWorker {
    const char* side;
    std::string port;
    uint8_t id;
    int16_t velocity_limit;
    int16_t force_limit;
    int cmd_timeout_ms;
    bool dry_run_cmd;
    bool read_force;

    std::mutex mtx;
    HandSnapshot snap;
    CmdTarget pending_cmd;
    std::atomic<bool> init_failed{false};
    std::string init_error;
    std::thread th;

    HandWorker(
        const char* s,
        std::string p,
        uint8_t hid,
        int16_t vel,
        int16_t frc,
        int cto,
        bool dry,
        bool rf)
        : side(s),
          port(std::move(p)),
          id(hid),
          velocity_limit(vel),
          force_limit(frc),
          cmd_timeout_ms(cto),
          dry_run_cmd(dry),
          read_force(rf) {}

    void start() { th = std::thread([this]() { run(); }); }
    void join() {
        if (th.joinable()) th.join();
    }

    void set_target(const std::array<int16_t, inspire::kNumFingers>& raw, std::chrono::steady_clock::time_point now) {
        std::lock_guard<std::mutex> lk(mtx);
        pending_cmd.has_cmd = true;
        pending_cmd.raw = raw;
        pending_cmd.stamp = now;
    }

    HandSnapshot snapshot() {
        std::lock_guard<std::mutex> lk(mtx);
        return snap;
    }

private:
    void run() {
        inspire::InspireSerialRW serial;
        if (!serial.open(port, 115200)) {
            init_error = "open failed: " + serial.last_error();
            init_failed.store(true);
            return;
        }

        // Mandatory startup safety limits: require ACK=0x01 on both SetVelocity and SetForce.
        std::array<int16_t, inspire::kNumFingers> vel_arr{};
        std::array<int16_t, inspire::kNumFingers> frc_arr{};
        vel_arr.fill(velocity_limit);
        frc_arr.fill(force_limit);

        uint8_t status = 0xFF;
        if (!serial.set_velocity(id, vel_arr, 100, &status)) {
            init_error = "SetVelocity(" + std::to_string(velocity_limit) + ") failed (status=" +
                         std::to_string(status) + "): " + serial.last_error();
            init_failed.store(true);
            return;
        }
        status = 0xFF;
        if (!serial.set_force(id, frc_arr, 100, &status)) {
            init_error = "SetForce(" + std::to_string(force_limit) + ") failed (status=" +
                         std::to_string(status) + "): " + serial.last_error();
            init_failed.store(true);
            return;
        }

        {
            std::lock_guard<std::mutex> lk(mtx);
            snap.limits_ok = true;
        }

        std::array<int16_t, inspire::kNumFingers> raw_a{};
        std::array<int16_t, inspire::kNumFingers> raw_f{};
        std::array<float, inspire::kNumFingers> q_norm{};
        bool have_last_sent = false;
        std::array<int16_t, inspire::kNumFingers> last_sent{};
        auto last_sent_time = std::chrono::steady_clock::time_point{};

        while (!g_stop.load()) {
            // 1. Poll feedback
            double rtt_ms = 0.0;
            bool ok = serial.read_angles(id, raw_a, 50, &rtt_ms);
            if (ok) {
                for (size_t i = 0; i < inspire::kNumFingers; ++i) {
                    if (!inspire::normalize_angle_q(raw_a[i], q_norm[i])) {
                        ok = false;
                        break;
                    }
                }
            }
            bool ok_f = false;
            if (read_force && !g_stop.load()) {
                ok_f = serial.read_forces(id, raw_f, 50, nullptr);
            }

            const auto now = std::chrono::steady_clock::now();
            CmdTarget cmd_copy;
            {
                std::lock_guard<std::mutex> lk(mtx);
                if (ok) {
                    snap.raw_ang = raw_a;
                    snap.q = q_norm;
                    snap.valid = true;
                    ++snap.ok_count;
                    snap.last_ok_mono = now;
                    snap.last_rtt_ms = rtt_ms;
                } else {
                    ++snap.lost_count;
                }
                if (ok_f) {
                    snap.raw_frc = raw_f;
                    snap.has_force = true;
                }
                cmd_copy = pending_cmd;
            }

            // 2. Write target if fresh command within watchdog timeout
            if (!dry_run_cmd && cmd_copy.has_cmd && !g_stop.load()) {
                const auto age_ms = std::chrono::duration_cast<std::chrono::milliseconds>(now - cmd_copy.stamp).count();
                if (age_ms <= cmd_timeout_ms) {
                    const bool changed = !have_last_sent || (cmd_copy.raw != last_sent);
                    const auto since_tx_ms = have_last_sent
                        ? std::chrono::duration_cast<std::chrono::milliseconds>(now - last_sent_time).count()
                        : 1000;
                    if (changed || since_tx_ms >= 100) {
                        uint8_t wst = 0xFF;
                        const bool wok = serial.set_position(id, cmd_copy.raw, 60, &wst);
                        std::lock_guard<std::mutex> lk(mtx);
                        if (wok) {
                            last_sent = cmd_copy.raw;
                            last_sent_time = std::chrono::steady_clock::now();
                            have_last_sent = true;
                            ++snap.cmd_tx;
                        } else {
                            ++snap.cmd_err;
                        }
                    }
                }
            }
        }
    }
};

void write_csv_row(
    std::ofstream& csv,
    int64_t t_mono_ns,
    int64_t t_wall_ns,
    const HandSnapshot& r,
    const HandSnapshot& l,
    uint32_t r_lost,
    uint32_t l_lost) {
    csv << t_mono_ns << "," << t_wall_ns;
    for (size_t i = 0; i < 6; ++i) csv << "," << r.raw_ang[i];
    for (size_t i = 0; i < 6; ++i) csv << "," << l.raw_ang[i];
    for (size_t i = 0; i < 6; ++i) csv << "," << (r.has_force ? r.raw_frc[i] : 0);
    for (size_t i = 0; i < 6; ++i) csv << "," << (l.has_force ? l.raw_frc[i] : 0);
    csv << "," << r_lost << "," << l_lost << "\n";
}

}  // namespace

int main(int argc, char** argv) {
    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);

    Config cfg;
    if (!parse_args(argc, argv, cfg)) {
        return 1;
    }

    std::ofstream csv;
    if (!cfg.force_log.empty()) {
        csv.open(cfg.force_log, std::ios::out | std::ios::trunc);
        if (!csv.is_open()) {
            std::cerr << "ERROR: Failed to open --force-log: " << cfg.force_log << "\n";
            return 1;
        }
        csv << "t_mono_ns,t_wall_ns";
        for (size_t i = 0; i < 6; ++i) csv << ",r_ang" << i;
        for (size_t i = 0; i < 6; ++i) csv << ",l_ang" << i;
        for (size_t i = 0; i < 6; ++i) csv << ",r_frc" << i;
        for (size_t i = 0; i < 6; ++i) csv << ",l_frc" << i;
        csv << ",r_lost,l_lost\n";
    }

    const int r_lat = inspire::read_ftdi_latency_timer(cfg.right_port);
    const int l_lat = inspire::read_ftdi_latency_timer(cfg.left_port);
    std::cout << "[rw_bridge] RH56DFQ paired DDS bridge ("
              << (cfg.dry_run_cmd ? "DRY-RUN CMD" : "READ-WRITE") << ")\n"
              << "  iface=" << cfg.iface << " domain=" << cfg.domain << " hz=" << cfg.hz
              << " stale_ms=" << cfg.stale_ms << " cmd_timeout_ms=" << cfg.cmd_timeout_ms << "\n"
              << "  startup limits: SetVelocity=" << cfg.velocity_limit
              << " SetForce=" << cfg.force_limit << " g (ACK=0x01 required)\n"
              << "  right=" << cfg.right_port << " -> " << inspire::resolve_device_path(cfg.right_port)
              << " (id=" << static_cast<int>(cfg.right_id) << ", latency_timer=" << r_lat << " ms)\n"
              << "  left =" << cfg.left_port << " -> " << inspire::resolve_device_path(cfg.left_port)
              << " (id=" << static_cast<int>(cfg.left_id) << ", latency_timer=" << l_lat << " ms)\n";

    HandWorker right_w("right", cfg.right_port, cfg.right_id, cfg.velocity_limit, cfg.force_limit,
                       cfg.cmd_timeout_ms, cfg.dry_run_cmd, cfg.read_force);
    HandWorker left_w("left", cfg.left_port, cfg.left_id, cfg.velocity_limit, cfg.force_limit,
                      cfg.cmd_timeout_ms, cfg.dry_run_cmd, cfg.read_force);
    right_w.start();
    left_w.start();

    const auto barrier_deadline = std::chrono::steady_clock::now() +
                                  std::chrono::duration<double>(cfg.startup_timeout_s);
    bool ready = false;
    while (!g_stop.load() && std::chrono::steady_clock::now() < barrier_deadline) {
        if (right_w.init_failed.load() || left_w.init_failed.load()) {
            break;
        }
        const auto rs = right_w.snapshot();
        const auto ls = left_w.snapshot();
        if (rs.limits_ok && ls.limits_ok && rs.ok_count > 0 && ls.ok_count > 0) {
            ready = true;
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }

    if (!ready) {
        if (right_w.init_failed.load()) {
            std::cerr << "ERROR: right init failed: " << right_w.init_error << "\n";
        }
        if (left_w.init_failed.load()) {
            std::cerr << "ERROR: left init failed: " << left_w.init_error << "\n";
        }
        const auto rs = right_w.snapshot();
        const auto ls = left_w.snapshot();
        std::cerr << "ERROR: Startup barrier failed (R limits=" << rs.limits_ok
                  << " ok=" << rs.ok_count << ", L limits=" << ls.limits_ok
                  << " ok=" << ls.ok_count << ").\n";
        g_stop.store(true);
        right_w.join();
        left_w.join();
        return 2;
    }

    std::cout << "[rw_bridge] Startup limits ACK=0x01 verified on BOTH hands. Both hands responding.\n";

    unitree::robot::ChannelFactory::Instance()->Init(cfg.domain, cfg.iface);
    unitree::robot::ChannelPublisher<unitree_go::msg::dds_::MotorStates_> pub(kTopicInspireState);
    pub.InitChannel();

    std::atomic<uint64_t> cmd_rx{0};
    std::atomic<uint64_t> cmd_bad{0};
    unitree::robot::ChannelSubscriber<unitree_go::msg::dds_::MotorCmds_> sub(kTopicInspireCmd);
    sub.InitChannel([&](const void* raw_msg) {
        const auto* m = static_cast<const unitree_go::msg::dds_::MotorCmds_*>(raw_msg);
        if (m->cmds().size() != 12) {
            ++cmd_bad;
            return;
        }
        std::array<float, 12> wire{};
        for (size_t i = 0; i < 12; ++i) {
            wire[i] = m->cmds()[i].q();
        }
        std::array<int16_t, inspire::kNumFingers> r_raw{};
        std::array<int16_t, inspire::kNumFingers> l_raw{};
        if (!inspire::unpack_dfx_wire_order(wire, r_raw, l_raw)) {
            ++cmd_bad;
            return;
        }
        const auto now = std::chrono::steady_clock::now();
        right_w.set_target(r_raw, now);
        left_w.set_target(l_raw, now);
        ++cmd_rx;
    }, 1);

    unitree_go::msg::dds_::MotorStates_ msg;
    msg.states().resize(12);

    const auto period = std::chrono::duration<double>(1.0 / cfg.hz);
    auto next_tick = std::chrono::steady_clock::now();
    auto last_report = next_tick;
    uint64_t pub_count = 0;
    uint64_t prev_r_ok = 0, prev_l_ok = 0, prev_pub = 0;
    uint32_t right_stale_lost = 0, left_stale_lost = 0;

    std::cout << "[rw_bridge] Publishing " << kTopicInspireState
              << " & subscribing " << kTopicInspireCmd << ". Ctrl+C to stop.\n";

    while (!g_stop.load()) {
        const auto now_mono = std::chrono::steady_clock::now();
        const auto rs = right_w.snapshot();
        const auto ls = left_w.snapshot();

        const auto r_age_ms = std::chrono::duration_cast<std::chrono::milliseconds>(now_mono - rs.last_ok_mono).count();
        const auto l_age_ms = std::chrono::duration_cast<std::chrono::milliseconds>(now_mono - ls.last_ok_mono).count();
        if (r_age_ms > cfg.stale_ms) ++right_stale_lost;
        if (l_age_ms > cfg.stale_ms) ++left_stale_lost;

        const uint32_t r_lost = rs.lost_count + right_stale_lost;
        const uint32_t l_lost = ls.lost_count + left_stale_lost;
        const auto wire_q = inspire::pack_dfx_wire_order(rs.q, ls.q);

        for (size_t i = 0; i < 6; ++i) {
            msg.states()[i].q() = wire_q[i];
            msg.states()[i].lost() = r_lost;
            msg.states()[i + 6].q() = wire_q[i + 6];
            msg.states()[i + 6].lost() = l_lost;
        }
        pub.Write(msg);
        ++pub_count;

        if (csv.is_open()) {
            const int64_t t_mono_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                now_mono.time_since_epoch()).count();
            const int64_t t_wall_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::system_clock::now().time_since_epoch()).count();
            write_csv_row(csv, t_mono_ns, t_wall_ns, rs, ls, r_lost, l_lost);
            csv.flush();
        }

        const double dt_rep = std::chrono::duration<double>(now_mono - last_report).count();
        if (dt_rep >= 2.0) {
            const double pub_hz = static_cast<double>(pub_count - prev_pub) / dt_rep;
            const double r_hz = static_cast<double>(rs.ok_count - prev_r_ok) / dt_rep;
            const double l_hz = static_cast<double>(ls.ok_count - prev_l_ok) / dt_rep;
            std::cout << "[hb] pub=" << pub_count << " (" << std::fixed << std::setprecision(1) << pub_hz << " Hz)"
                      << " cmd_rx=" << cmd_rx.load() << " bad=" << cmd_bad.load()
                      << " | R " << r_hz << " Hz rtt=" << std::setprecision(2) << rs.last_rtt_ms
                      << "ms lost=" << r_lost << " tx=" << rs.cmd_tx << " err=" << rs.cmd_err
                      << " q=[" << std::setprecision(3);
            for (size_t i = 0; i < 6; ++i) std::cout << (i ? "," : "") << rs.q[i];
            std::cout << "] | L " << std::setprecision(1) << l_hz << " Hz rtt=" << std::setprecision(2) << ls.last_rtt_ms
                      << "ms lost=" << l_lost << " tx=" << ls.cmd_tx << " err=" << ls.cmd_err
                      << " q=[" << std::setprecision(3);
            for (size_t i = 0; i < 6; ++i) std::cout << (i ? "," : "") << ls.q[i];
            std::cout << "]\n" << std::flush;
            prev_pub = pub_count;
            prev_r_ok = rs.ok_count;
            prev_l_ok = ls.ok_count;
            last_report = now_mono;
        }

        next_tick += std::chrono::duration_cast<std::chrono::steady_clock::duration>(period);
        const auto after = std::chrono::steady_clock::now();
        if (next_tick > after) {
            std::this_thread::sleep_until(next_tick);
        } else {
            next_tick = after;
        }
    }

    std::cout << "[rw_bridge] Stopping (hands hold current position)...\n";
    g_stop.store(true);
    right_w.join();
    left_w.join();
    if (csv.is_open()) {
        csv.flush();
        csv.close();
    }
    std::cout << "[rw_bridge] Clean exit. Total published: " << pub_count
              << " cmd_rx=" << cmd_rx.load() << "\n";
    return 0;
}
