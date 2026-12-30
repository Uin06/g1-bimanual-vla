// Localhost-only (127.0.0.1:18555) line-delimited JSON bridge for Unitree G1-29.
//
// Default mode is STRICTLY READ-ONLY:
//   - Subscribes to rt/lowstate and rt/inspire/state.
//   - Does NOT create rt/arm_sdk or rt/inspire/cmd publishers.
//   - Refuses arm_move, arm_release, hand_cmd, hand_release_writer commands.
//
// With explicit --enable-motion:
//   - arm_move: validates all 14 joints against G1_Inspire LO/HI soft limits,
//     locks current waist 12..14, ramps weight (motor_cmd[29].q) 0 -> 1 over 1.0 s,
//     interpolates at <= 0.25 rad/s (kp=80 shoulder/elbow, 50 wrist, kd=2.0),
//     freezes/holds current measured pose (NEVER drops arms) if tracking error > 0.32 rad
//     or lowstate stale > 100 ms.
//   - arm_hold: latches and holds current measured arm/waist pose at weight=1.0.
//   - waist_move: smoothly rotates waist [yaw, roll, pitch] within strict soft limits
//     while holding current arm pose (freezes/holds on tracking error, never drops arms).
//   - servo_step: non-blocking 50 Hz streaming target update for arm (14),
//     waist (3), and optional hand (12) with slew-rate limits, 350 ms watchdog
//     HOLD fallback, and HOLD-on-error (NEVER drops arms limp).
//   - arm_release: ramps weight 1 -> 0 over 1.0 s and stops publishing rt/arm_sdk.
//   - hand_cmd: publishes MotorCmds_ (12 floats [0,1], right[0..5], left[6..11])
//     to rt/inspire/cmd at 50 Hz.
//   - hand_release_writer: stops publishing rt/inspire/cmd so inspire_rw_bridge
//     holds current USB pose and G1_Inspire sees 0 competing hand writers.
//   - stop: halts arm interpolation and ramps weight -> 0 over 0.5 s.

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <unitree/idl/go2/MotorCmds_.hpp>
#include <unitree/idl/go2/MotorStates_.hpp>
#include <unitree/idl/hg/LowCmd_.hpp>
#include <unitree/idl/hg/LowState_.hpp>
#include <unitree/robot/channel/channel_factory.hpp>
#include <unitree/robot/channel/channel_publisher.hpp>
#include <unitree/robot/channel/channel_subscriber.hpp>

namespace {

constexpr const char* kTopicLowState = "rt/lowstate";
constexpr const char* kTopicArmSDK = "rt/arm_sdk";
constexpr const char* kTopicInspireState = "rt/inspire/state";
constexpr const char* kTopicInspireCmd = "rt/inspire/cmd";
constexpr int kWeightIdx = 29;

// Exact soft limits matching G1_Inspire/vla/g1_control.py (0.04 rad margin inside URDF)
constexpr std::array<double, 14> kArmLo = {
    -3.0892 + 0.04, -1.5882 + 0.04, -2.618 + 0.04, -1.0472 + 0.04,
    -1.9722 + 0.04, -1.6144 + 0.04, -1.6144 + 0.04,
    -3.0892 + 0.04, -2.2515 + 0.04, -2.618 + 0.04, -1.0472 + 0.04,
    -1.9722 + 0.04, -1.6144 + 0.04, -1.6144 + 0.04,
};
constexpr std::array<double, 14> kArmHi = {
    2.6704 - 0.04, 2.2515 - 0.04, 2.618 - 0.04, 2.0944 - 0.04,
    1.9722 - 0.04, 1.6144 - 0.04, 1.6144 - 0.04,
    2.6704 - 0.04, 1.5882 - 0.04, 2.618 - 0.04, 2.0944 - 0.04,
    1.9722 - 0.04, 1.6144 - 0.04, 1.6144 - 0.04,
};

std::atomic<bool> g_stop{false};

void handle_signal(int) {
    g_stop.store(true);
}

struct Config {
    std::string iface = "eth0";
    int domain = 0;
    int port = 18555;
    bool enable_motion = false;
};

struct RobotState {
    bool lowstate_valid = false;
    std::chrono::steady_clock::time_point lowstate_stamp{};
    int mode_machine = 0;
    std::array<double, 3> waist_q{};
    std::array<double, 14> arm_q{};
    std::array<double, 14> arm_dq{};
    std::array<double, 14> arm_tau{};
    std::array<uint32_t, 14> arm_flags{};

    bool hand_valid = false;
    std::chrono::steady_clock::time_point hand_stamp{};
    std::array<double, 12> hand_q{};
    std::array<uint32_t, 12> hand_lost{};
};

// Minimal JSON array/number extractors for our fixed localhost protocol.
bool extract_string(const std::string& s, const std::string& key, std::string& out) {
    const std::string pat = "\"" + key + "\"";
    auto p = s.find(pat);
    if (p == std::string::npos) return false;
    p = s.find(':', p + pat.size());
    if (p == std::string::npos) return false;
    p = s.find('"', p + 1);
    if (p == std::string::npos) return false;
    auto q = s.find('"', p + 1);
    if (q == std::string::npos) return false;
    out = s.substr(p + 1, q - p - 1);
    return true;
}

bool extract_double(const std::string& s, const std::string& key, double& out) {
    const std::string pat = "\"" + key + "\"";
    auto p = s.find(pat);
    if (p == std::string::npos) return false;
    p = s.find(':', p + pat.size());
    if (p == std::string::npos) return false;
    ++p;
    while (p < s.size() && (s[p] == ' ' || s[p] == '\t')) ++p;
    char* end = nullptr;
    out = std::strtod(s.c_str() + p, &end);
    return end != s.c_str() + p && std::isfinite(out);
}

bool extract_double_array(const std::string& s, const std::string& key, size_t n, std::vector<double>& out) {
    const std::string pat = "\"" + key + "\"";
    auto p = s.find(pat);
    if (p == std::string::npos) return false;
    p = s.find('[', p + pat.size());
    if (p == std::string::npos) return false;
    auto q = s.find(']', p + 1);
    if (q == std::string::npos) return false;
    std::string body = s.substr(p + 1, q - p - 1);
    std::stringstream ss(body);
    std::string tok;
    out.clear();
    while (std::getline(ss, tok, ',')) {
        char* end = nullptr;
        double v = std::strtod(tok.c_str(), &end);
        if (end == tok.c_str() || !std::isfinite(v)) return false;
        out.push_back(v);
    }
    return out.size() == n;
}

std::string json_arr(const double* data, size_t n, int prec = 5) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(prec) << "[";
    for (size_t i = 0; i < n; ++i) {
        if (i) oss << ",";
        oss << data[i];
    }
    oss << "]";
    return oss.str();
}

std::string json_uarr(const uint32_t* data, size_t n) {
    std::ostringstream oss;
    oss << "[";
    for (size_t i = 0; i < n; ++i) {
        if (i) oss << ",";
        oss << data[i];
    }
    oss << "]";
    return oss.str();
}

struct Vec3 {
    double x, y, z;
};
struct Mat3 {
    double m[3][3];
};

Vec3 v_add(const Vec3& a, const Vec3& b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
Vec3 v_sub(const Vec3& a, const Vec3& b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
Vec3 v_cross(const Vec3& a, const Vec3& b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
double v_dot(const Vec3& a, const Vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
Vec3 m_mul_v(const Mat3& R, const Vec3& v) {
    return {
        R.m[0][0] * v.x + R.m[0][1] * v.y + R.m[0][2] * v.z,
        R.m[1][0] * v.x + R.m[1][1] * v.y + R.m[1][2] * v.z,
        R.m[2][0] * v.x + R.m[2][1] * v.y + R.m[2][2] * v.z,
    };
}
Mat3 m_mul(const Mat3& A, const Mat3& B) {
    Mat3 C{};
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            C.m[r][c] = A.m[r][0] * B.m[0][c] + A.m[r][1] * B.m[1][c] + A.m[r][2] * B.m[2][c];
        }
    }
    return C;
}
Mat3 m_eye() {
    return {{{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}}};
}
Mat3 quat_wxyz_to_rot(double w, double x, double y, double z) {
    const double n = std::sqrt(w * w + x * x + y * y + z * z);
    w /= n; x /= n; y /= n; z /= n;
    return {{{1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)},
             {2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)},
             {2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)}}};
}
Mat3 axis_angle_to_rot(const Vec3& a, double angle) {
    const double c = std::cos(angle);
    const double s = std::sin(angle);
    const double t = 1.0 - c;
    const double x = a.x, y = a.y, z = a.z;
    return {{{t * x * x + c, t * x * y - s * z, t * x * z + s * y},
             {t * x * y + s * z, t * y * y + c, t * y * z - s * x},
             {t * x * z - s * y, t * y * z + s * x, t * z * z + c}}};
}

// Analytical Unitree G1-29 + Inspire RH56DFQ gravity-compensation torques (N*m).
// Kinematics match g1_kinematics.py / base.xml; masses/CoMs match official G1-29 URDF
// plus RH56DFQ hand (0.540 kg @ x=0.125 m combined with wrist_yaw_link 0.2546 kg @ x=0.0708 m).
void compute_arm_gravity_tau(bool is_right, const double q7[7], double tau7[7]) {
    struct ArmLink {
        Vec3 pos;
        double qw, qx, qy, qz;
        Vec3 axis;
        double mass;
        Vec3 com;
    };
    const double sy = is_right ? -1.0 : 1.0;
    const ArmLink chain[7] = {
        {{0.0039563, is_right ? -0.10021 : 0.10022, 0.24778}, 0.990264, -0.139201 * (is_right ? 1.0 : -1.0), 1.38722e-5, is_right ? 9.86868e-5 : -9.86868e-5, {0, 1, 0}, 0.718, {0.0, 0.035892 * sy, -0.011628}},
        {{0.0, 0.038 * sy, -0.013831}, 0.990268, (is_right ? 0.139172 : -0.139172), 0.0, 0.0, {1, 0, 0}, 0.643, {-0.000227, 0.00727 * sy, -0.063243}},
        {{0.0, 0.00624 * sy, -0.1032}, 1.0, 0.0, 0.0, 0.0, {0, 0, 1}, 0.734, {0.010773, -0.002949 * sy, -0.072009}},
        {{0.015783, 0.0, -0.080518}, 1.0, 0.0, 0.0, 0.0, {0, 1, 0}, 0.600, {0.064956, 0.004454 * sy, -0.010062}},
        {{0.100, 0.00188791 * sy, -0.010}, 1.0, 0.0, 0.0, 0.0, {1, 0, 0}, 0.085445, {0.0171394, 0.0005376 * sy, 0.0000005}},
        {{0.038, 0.0, 0.0}, 1.0, 0.0, 0.0, 0.0, {0, 1, 0}, 0.48405, {0.023000, -0.0011169 * sy, -0.0011166}},
        {{0.046, 0.0, 0.0}, 1.0, 0.0, 0.0, 0.0, {0, 0, 1}, 0.795, {0.107, 0.0, 0.0}},
    };

    Vec3 p{0.0, 0.0, 0.0};
    Mat3 R = m_eye();
    Vec3 p_j[7]{}, a_j[7]{}, p_c[7]{};
    for (int i = 0; i < 7; ++i) {
        p = v_add(p, m_mul_v(R, chain[i].pos));
        R = m_mul(R, quat_wxyz_to_rot(chain[i].qw, chain[i].qx, chain[i].qy, chain[i].qz));
        a_j[i] = m_mul_v(R, chain[i].axis);
        R = m_mul(R, axis_angle_to_rot(chain[i].axis, q7[i]));
        p_j[i] = p;
        p_c[i] = v_add(p, m_mul_v(R, chain[i].com));
    }

    const Vec3 g_vec{0.0, 0.0, -9.81};
    for (int i = 0; i < 7; ++i) {
        double t = 0.0;
        for (int k = i; k < 7; ++k) {
            const Vec3 r = v_sub(p_c[k], p_j[i]);
            const Vec3 fg{0.0, 0.0, chain[k].mass * g_vec.z};
            t -= v_dot(v_cross(r, fg), a_j[i]);
        }
        tau7[i] = t;
    }
}

class Bridge {
public:
    explicit Bridge(const Config& cfg) : cfg_(cfg) {}

    void init_dds() {
        unitree::robot::ChannelFactory::Instance()->Init(cfg_.domain, cfg_.iface);
        sub_ls_ = std::make_unique<unitree::robot::ChannelSubscriber<unitree_hg::msg::dds_::LowState_>>(kTopicLowState);
        sub_ls_->InitChannel([this](const void* raw) { on_lowstate(raw); }, 1);

        sub_hs_ = std::make_unique<unitree::robot::ChannelSubscriber<unitree_go::msg::dds_::MotorStates_>>(kTopicInspireState);
        sub_hs_->InitChannel([this](const void* raw) { on_handstate(raw); }, 1);

        if (cfg_.enable_motion) {
            pub_arm_ = std::make_unique<unitree::robot::ChannelPublisher<unitree_hg::msg::dds_::LowCmd_>>(kTopicArmSDK);
            pub_arm_->InitChannel();
            pub_hand_ = std::make_unique<unitree::robot::ChannelPublisher<unitree_go::msg::dds_::MotorCmds_>>(kTopicInspireCmd);
            pub_hand_->InitChannel();
        }
    }

    void start_hand_loop() {
        if (!cfg_.enable_motion) return;
        hand_th_ = std::thread([this]() { hand_loop(); });
        arm_hold_th_ = std::thread([this]() { arm_hold_loop(); });
    }

    void stop() {
        g_stop.store(true);
        if (arm_hold_th_.joinable()) arm_hold_th_.join();
        if (hand_th_.joinable()) hand_th_.join();
        if (cfg_.enable_motion && arm_weight_ > 0.0) {
            ramp_weight_down(0.5);
        }
    }

    std::string handle_request(const std::string& line) {
        std::string cmd;
        if (!extract_string(line, "cmd", cmd)) {
            return R"({"ok":false,"error":"missing cmd"})";
        }
        if (cmd == "state") {
            return build_state_json();
        }
        if (cmd == "ping") {
            return std::string(R"({"ok":true,"motion_enabled":)") + (cfg_.enable_motion ? "true" : "false") + "}";
        }
        if (!cfg_.enable_motion) {
            return R"json({"ok":false,"error":"motion disabled (bridge started in read-only mode; pass --enable-motion)"})json";
        }
        if (cmd == "arm_move") {
            std::vector<double> target;
            if (!extract_double_array(line, "target", 14, target)) {
                return R"({"ok":false,"error":"target must be 14 finite floats"})";
            }
            double speed = 0.18;
            extract_double(line, "speed", speed);
            speed = std::clamp(speed, 0.02, 0.25);
            std::array<double, 14> t{};
            for (size_t i = 0; i < 14; ++i) t[i] = target[i];
            return exec_arm_move(t, speed);
        }
        if (cmd == "arm_hold") {
            return exec_arm_hold();
        }
        if (cmd == "arm_teach") {
            double grav_scale = 0.98;
            double kd_arm = 0.25;
            double kd_wrist = 0.12;
            extract_double(line, "grav_scale", grav_scale);
            extract_double(line, "kd_arm", kd_arm);
            extract_double(line, "kd_wrist", kd_wrist);
            bool lock_left = (line.find("\"lock_left\":true") != std::string::npos ||
                              line.find("\"lock_left\": true") != std::string::npos);
            bool lock_right = (line.find("\"lock_right\":true") != std::string::npos ||
                               line.find("\"lock_right\": true") != std::string::npos);
            grav_scale = std::clamp(grav_scale, 0.0, 1.05);
            kd_arm = std::clamp(kd_arm, 0.15, 5.0);
            kd_wrist = std::clamp(kd_wrist, 0.08, 2.5);
            return exec_arm_teach(grav_scale, kd_arm, kd_wrist, lock_left, lock_right);
        }
        if (cmd == "waist_move") {
            std::vector<double> target;
            if (!extract_double_array(line, "target", 3, target)) {
                return R"({"ok":false,"error":"target must be 3 finite floats [yaw,roll,pitch]"})";
            }
            double speed = 0.22;
            extract_double(line, "speed", speed);
            speed = std::clamp(speed, 0.04, 0.30);
            std::array<double, 3> wt{target[0], target[1], target[2]};
            return exec_waist_move(wt, speed);
        }
        if (cmd == "servo_step") {
            std::vector<double> arm_t, waist_t, hand_t;
            if (!extract_double_array(line, "arm", 14, arm_t)) {
                return R"({"ok":false,"error":"arm must be 14 finite floats"})";
            }
            if (!extract_double_array(line, "waist", 3, waist_t)) {
                return R"({"ok":false,"error":"waist must be 3 finite floats"})";
            }
            bool has_hand = false;
            if (line.find("\"hand\"") != std::string::npos) {
                if (!extract_double_array(line, "hand", 12, hand_t)) {
                    return R"({"ok":false,"error":"hand must be 12 finite floats in [0,1]"})";
                }
                for (double v : hand_t) {
                    if (v < 0.0 || v > 1.0) {
                        return R"({"ok":false,"error":"hand q out of [0,1]"})";
                    }
                }
                has_hand = true;
            }
            double max_arm_vel = 0.30;
            extract_double(line, "max_arm_vel", max_arm_vel);
            max_arm_vel = std::clamp(max_arm_vel, 0.04, 0.45);
            double max_waist_vel = 0.22;
            extract_double(line, "max_waist_vel", max_waist_vel);
            max_waist_vel = std::clamp(max_waist_vel, 0.04, 0.30);
            double timeout_ms = 350.0;
            extract_double(line, "timeout_ms", timeout_ms);
            timeout_ms = std::clamp(timeout_ms, 100.0, 1000.0);

            std::array<double, 14> a{};
            for (size_t i = 0; i < 14; ++i) a[i] = arm_t[i];
            std::array<double, 3> w{waist_t[0], waist_t[1], waist_t[2]};
            std::array<double, 12> h{};
            if (has_hand) {
                for (size_t i = 0; i < 12; ++i) h[i] = hand_t[i];
            }
            return exec_servo_step(a, w, has_hand, h, max_arm_vel, max_waist_vel, timeout_ms);
        }
        if (cmd == "arm_release") {
            return exec_arm_release();
        }
        if (cmd == "hand_cmd") {
            std::vector<double> q;
            if (!extract_double_array(line, "q", 12, q)) {
                return R"({"ok":false,"error":"q must be 12 finite floats in [0,1]"})";
            }
            for (double v : q) {
                if (v < 0.0 || v > 1.0) {
                    return R"({"ok":false,"error":"hand q out of [0,1]"})";
                }
            }
            {
                std::lock_guard<std::mutex> lk(hand_mtx_);
                for (size_t i = 0; i < 12; ++i) hand_target_[i] = q[i];
                hand_active_ = true;
            }
            return R"({"ok":true,"hand_active":true})";
        }
        if (cmd == "hand_release_writer") {
            std::lock_guard<std::mutex> lk(hand_mtx_);
            hand_active_ = false;
            return R"({"ok":true,"hand_active":false})";
        }
        if (cmd == "stop") {
            std::lock_guard<std::mutex> lk(arm_mtx_);
            clear_servo();
            abort_arm_.store(true);
            ramp_weight_down(0.5);
            return R"({"ok":true,"stopped":true})";
        }
        return R"({"ok":false,"error":"unknown cmd"})";
    }

private:
    void on_lowstate(const void* raw) {
        const auto* m = static_cast<const unitree_hg::msg::dds_::LowState_*>(raw);
        if (m->motor_state().size() < 29) return;
        std::lock_guard<std::mutex> lk(st_mtx_);
        st_.lowstate_valid = true;
        st_.lowstate_stamp = std::chrono::steady_clock::now();
        st_.mode_machine = static_cast<int>(m->mode_machine());
        for (size_t i = 0; i < 3; ++i) {
            st_.waist_q[i] = m->motor_state()[12 + i].q();
        }
        for (size_t i = 0; i < 14; ++i) {
            const auto& ms = m->motor_state()[15 + i];
            st_.arm_q[i] = ms.q();
            st_.arm_dq[i] = ms.dq();
            st_.arm_tau[i] = ms.tau_est();
            st_.arm_flags[i] = ms.motorstate();
        }
    }

    void on_handstate(const void* raw) {
        const auto* m = static_cast<const unitree_go::msg::dds_::MotorStates_*>(raw);
        if (m->states().size() != 12) return;
        std::lock_guard<std::mutex> lk(st_mtx_);
        st_.hand_valid = true;
        st_.hand_stamp = std::chrono::steady_clock::now();
        for (size_t i = 0; i < 12; ++i) {
            st_.hand_q[i] = m->states()[i].q();
            st_.hand_lost[i] = m->states()[i].lost();
        }
    }

    RobotState snapshot() {
        std::lock_guard<std::mutex> lk(st_mtx_);
        return st_;
    }

    std::string build_state_json() {
        const auto s = snapshot();
        const auto now = std::chrono::steady_clock::now();
        const bool ls_fresh = s.lowstate_valid &&
            std::chrono::duration_cast<std::chrono::milliseconds>(now - s.lowstate_stamp).count() <= 200;
        const bool hs_fresh = s.hand_valid &&
            std::chrono::duration_cast<std::chrono::milliseconds>(now - s.hand_stamp).count() <= 200;
        bool hand_active = false;
        {
            std::lock_guard<std::mutex> lk(hand_mtx_);
            hand_active = hand_active_;
        }
        std::ostringstream oss;
        oss << "{\"ok\":true"
            << ",\"motion_enabled\":" << (cfg_.enable_motion ? "true" : "false")
            << ",\"lowstate_valid\":" << (ls_fresh ? "true" : "false")
            << ",\"hand_valid\":" << (hs_fresh ? "true" : "false")
            << ",\"mode_machine\":" << s.mode_machine
            << ",\"arm_weight\":" << std::fixed << std::setprecision(3) << arm_weight_
            << ",\"teach_active\":" << (teach_active_ ? "true" : "false")
            << ",\"hand_writer_active\":" << (hand_active ? "true" : "false")
            << ",\"waist_q\":" << json_arr(s.waist_q.data(), 3)
            << ",\"arm_q\":" << json_arr(s.arm_q.data(), 14)
            << ",\"arm_dq\":" << json_arr(s.arm_dq.data(), 14)
            << ",\"arm_tau\":" << json_arr(s.arm_tau.data(), 14, 4)
            << ",\"arm_flags\":" << json_uarr(s.arm_flags.data(), 14)
            << ",\"hand_q\":" << json_arr(s.hand_q.data(), 12, 4)
            << ",\"hand_lost\":" << json_uarr(s.hand_lost.data(), 12)
            << "}";
        return oss.str();
    }

    void reset_gravity_trim() {
        arm_tau_i_.fill(0.0);
        waist_tau_i_.fill(0.0);
    }

    void update_gravity_trim(
        const RobotState& s,
        const std::array<double, 14>& target_arm,
        const std::array<double, 3>& target_waist,
        double dt
    ) {
        if (arm_weight_ < 0.99 || !s.lowstate_valid) return;
        for (size_t i = 0; i < 14; ++i) {
            const bool is_wrist = (i >= 4 && i <= 6) || (i >= 11 && i <= 13);
            const double err = target_arm[i] - s.arm_q[i];
            if (std::fabs(err) < 0.22) {
                const double ki = is_wrist ? 8.0 : 18.0;
                const double lim = is_wrist ? 1.8 : 5.0;
                arm_tau_i_[i] = std::clamp(arm_tau_i_[i] + ki * err * dt, -lim, lim);
            }
        }
        for (size_t i = 0; i < 3; ++i) {
            const double err = target_waist[i] - s.waist_q[i];
            if (std::fabs(err) < 0.15) {
                waist_tau_i_[i] = std::clamp(waist_tau_i_[i] + 25.0 * err * dt, -8.0, 8.0);
            }
        }
    }

    void write_arm_cmd(const std::array<double, 14>& arm_q, const std::array<double, 3>& waist_q, double w) {
        unitree_hg::msg::dds_::LowCmd_ msg;
        const double wc = std::clamp(w, 0.0, 1.0);
        for (size_t i = 0; i < 3; ++i) {
            auto& c = msg.motor_cmd()[12 + i];
            c.q(static_cast<float>(waist_q[i]));
            c.dq(0.f);
            c.kp(85.f);
            c.kd(2.5f);
            c.tau(static_cast<float>(waist_tau_i_[i] * wc));
        }
        for (size_t i = 0; i < 14; ++i) {
            const bool is_wrist = (i >= 4 && i <= 6) || (i >= 11 && i <= 13);
            auto& c = msg.motor_cmd()[15 + i];
            c.q(static_cast<float>(arm_q[i]));
            c.dq(0.f);
            c.kp(is_wrist ? 55.f : 85.f);
            c.kd(is_wrist ? 1.8f : 2.5f);
            c.tau(static_cast<float>(arm_tau_i_[i] * wc));
        }
        msg.motor_cmd()[kWeightIdx].q(static_cast<float>(wc));
        pub_arm_->Write(msg);
        arm_weight_ = wc;
        last_arm_q_ = arm_q;
        last_waist_q_ = waist_q;
    }

    void ramp_weight_down(double duration_s) {
        if (!pub_arm_ || arm_weight_ <= 0.0) {
            reset_gravity_trim();
            return;
        }
        const int steps = std::max(1, static_cast<int>(duration_s / 0.02));
        const double w0 = arm_weight_;
        for (int i = 1; i <= steps; ++i) {
            const double w = w0 * (1.0 - static_cast<double>(i) / steps);
            write_arm_cmd(last_arm_q_, last_waist_q_, w);
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        arm_weight_ = 0.0;
        reset_gravity_trim();
    }

    void write_arm_teach_cmd(
        const RobotState& s,
        double grav_scale,
        double kd_arm,
        double kd_wrist,
        double blend
    ) {
        unitree_hg::msg::dds_::LowCmd_ msg;
        const double b = std::clamp(blend, 0.0, 1.0);
        // Keep waist rigidly locked at last_waist_q_ during Leader arm teach mode.
        for (size_t i = 0; i < 3; ++i) {
            auto& c = msg.motor_cmd()[12 + i];
            c.q(static_cast<float>(last_waist_q_[i]));
            c.dq(0.f);
            c.kp(85.f);
            c.kd(2.5f);
            c.tau(static_cast<float>(waist_tau_i_[i]));
        }
        double q_l[7], q_r[7], tau_gl[7], tau_gr[7];
        for (size_t i = 0; i < 7; ++i) {
            q_l[i] = s.arm_q[i];
            q_r[i] = s.arm_q[7 + i];
        }
        compute_arm_gravity_tau(false, q_l, tau_gl);
        compute_arm_gravity_tau(true, q_r, tau_gr);

        for (size_t i = 0; i < 14; ++i) {
            const bool is_wrist = (i >= 4 && i <= 6) || (i >= 11 && i <= 13);
            const double kp_hold = is_wrist ? 55.0 : 85.0;
            const double kd_hold = is_wrist ? 1.8 : 2.5;
            const double tau_g = (i < 7) ? tau_gl[i] : tau_gr[i - 7];
            const double tau_lim_max = is_wrist ? 2.5 : 12.0;
            const bool locked = (i < 7 && teach_lock_left_) || (i >= 7 && teach_lock_right_);
            auto& c = msg.motor_cmd()[15 + i];
            if (locked) {
                const double tau_ff = std::clamp(tau_g, -tau_lim_max, tau_lim_max);
                c.q(static_cast<float>(teach_hold_q_[i]));
                c.dq(0.f);
                c.kp(static_cast<float>(kp_hold));
                c.kd(static_cast<float>(kd_hold));
                c.tau(static_cast<float>(tau_ff));
                last_arm_q_[i] = teach_hold_q_[i];
            } else {
                const double kp_t = (1.0 - b) * kp_hold;
                const double kd_base = is_wrist ? kd_wrist : kd_arm;
                const double kd_brake = (std::fabs(s.arm_dq[i]) > 0.8) ? (is_wrist ? 1.0 : 2.5) : 0.0;
                const double kd_t = (1.0 - b) * kd_hold + b * (kd_base + kd_brake);
                double tau_lim = 0.0;
                const double margin = 0.08;
                if (s.arm_q[i] < kArmLo[i] + margin) {
                    tau_lim = std::min(2.0, 12.0 * (kArmLo[i] + margin - s.arm_q[i]));
                } else if (s.arm_q[i] > kArmHi[i] - margin) {
                    tau_lim = -std::min(2.0, 12.0 * (s.arm_q[i] - (kArmHi[i] - margin)));
                }
                const double tau_ff = std::clamp(b * (grav_scale * tau_g + tau_lim), -tau_lim_max, tau_lim_max);
                c.q(static_cast<float>(s.arm_q[i]));
                c.dq(0.f);
                c.kp(static_cast<float>(kp_t));
                c.kd(static_cast<float>(kd_t));
                c.tau(static_cast<float>(tau_ff));
                last_arm_q_[i] = s.arm_q[i];
            }
        }
        msg.motor_cmd()[kWeightIdx].q(1.0f);
        pub_arm_->Write(msg);
        arm_weight_ = 1.0;
    }

    void clear_servo() {
        std::lock_guard<std::mutex> lk(servo_mtx_);
        servo_active_ = false;
        teach_active_ = false;
    }

    std::string build_servo_json(const RobotState& s, bool servo_active, const std::string& fault) {
        std::ostringstream oss;
        oss << "{\"ok\":true"
            << ",\"servo_active\":" << (servo_active ? "true" : "false")
            << ",\"servo_fault\":\"" << fault << "\""
            << ",\"arm_weight\":" << std::fixed << std::setprecision(3) << arm_weight_
            << ",\"waist_q\":" << json_arr(s.waist_q.data(), 3)
            << ",\"arm_q\":" << json_arr(s.arm_q.data(), 14)
            << ",\"arm_dq\":" << json_arr(s.arm_dq.data(), 14)
            << ",\"arm_tau\":" << json_arr(s.arm_tau.data(), 14, 4)
            << ",\"hand_q\":" << json_arr(s.hand_q.data(), 12, 4)
            << ",\"hand_lost\":" << json_uarr(s.hand_lost.data(), 12)
            << "}";
        return oss.str();
    }

    std::string exec_servo_step(
        const std::array<double, 14>& arm_t,
        const std::array<double, 3>& waist_t,
        bool has_hand,
        const std::array<double, 12>& hand_t,
        double max_arm_vel,
        double max_waist_vel,
        double timeout_ms
    ) {
        for (size_t i = 0; i < 14; ++i) {
            if (arm_t[i] < kArmLo[i] || arm_t[i] > kArmHi[i]) {
                std::ostringstream oss;
                oss << "{\"ok\":false,\"error\":\"arm joint " << i << " out of soft limits\"}";
                return oss.str();
            }
        }
        if (waist_t[0] < -0.65 || waist_t[0] > 0.65) {
            return R"({"ok":false,"error":"waist yaw out of soft limits [-0.65, 0.65]"})";
        }
        if (waist_t[1] < -0.08 || waist_t[1] > 0.08) {
            return R"({"ok":false,"error":"waist roll out of soft limits [-0.08, 0.08]"})";
        }
        if (waist_t[2] < -0.25 || waist_t[2] > 0.12) {
            return R"({"ok":false,"error":"waist pitch out of soft limits [-0.25, 0.12]"})";
        }
        if (arm_busy_.load()) {
            return R"({"ok":false,"error":"arm busy with blocking move"})";
        }

        auto s = snapshot();
        const auto now0 = std::chrono::steady_clock::now();
        if (!s.lowstate_valid ||
            std::chrono::duration_cast<std::chrono::milliseconds>(now0 - s.lowstate_stamp).count() > 100) {
            return R"({"ok":false,"error":"lowstate missing or stale"})";
        }

        // First call ramps arm_sdk weight 0 -> 1 over 0.8 s holding current measured pose.
        if (arm_weight_ < 0.01) {
            std::lock_guard<std::mutex> lk(arm_mtx_);
            if (arm_weight_ < 0.01) {
                arm_busy_.store(true);
                struct BusyGuard {
                    std::atomic<bool>& flag;
                    ~BusyGuard() { flag.store(false); }
                } guard{arm_busy_};
                reset_gravity_trim();
                last_waist_q_ = s.waist_q;
                last_arm_q_ = s.arm_q;
                for (int i = 1; i <= 40 && !g_stop.load(); ++i) {
                    const double w = static_cast<double>(i) / 40.0;
                    write_arm_cmd(last_arm_q_, last_waist_q_, w);
                    std::this_thread::sleep_for(std::chrono::milliseconds(20));
                }
            }
            s = snapshot();
        }

        {
            std::lock_guard<std::mutex> lk(servo_mtx_);
            teach_active_ = false;
            servo_arm_target_ = arm_t;
            servo_waist_target_ = waist_t;
            servo_max_arm_vel_ = max_arm_vel;
            servo_max_waist_vel_ = max_waist_vel;
            servo_timeout_ms_ = timeout_ms;
            servo_stamp_ = std::chrono::steady_clock::now();
            servo_fault_.clear();
            servo_active_ = true;
        }
        if (has_hand) {
            std::lock_guard<std::mutex> lk(hand_mtx_);
            hand_target_ = hand_t;
            hand_active_ = true;
        }
        return build_servo_json(s, true, "");
    }

    std::string exec_arm_move(const std::array<double, 14>& target, double speed) {
        for (size_t i = 0; i < 14; ++i) {
            if (target[i] < kArmLo[i] || target[i] > kArmHi[i]) {
                std::ostringstream oss;
                oss << "{\"ok\":false,\"error\":\"joint " << i << " out of soft limits\"}";
                return oss.str();
            }
        }
        std::lock_guard<std::mutex> lk(arm_mtx_);
        clear_servo();
        arm_busy_.store(true);
        struct BusyGuard {
            std::atomic<bool>& flag;
            ~BusyGuard() { flag.store(false); }
        } guard{arm_busy_};
        abort_arm_.store(false);
        auto s = snapshot();
        const auto now0 = std::chrono::steady_clock::now();
        if (!s.lowstate_valid ||
            std::chrono::duration_cast<std::chrono::milliseconds>(now0 - s.lowstate_stamp).count() > 100) {
            return R"({"ok":false,"error":"lowstate missing or stale"})";
        }

        // Latch current waist pose once when acquiring arm_sdk control
        if (arm_weight_ < 0.01) {
            reset_gravity_trim();
            last_waist_q_ = s.waist_q;
            last_arm_q_ = s.arm_q;
            // Smooth weight ramp 0 -> 1 over 1.0 s while holding current pose
            for (int i = 1; i <= 50 && !g_stop.load() && !abort_arm_.load(); ++i) {
                const double w = static_cast<double>(i) / 50.0;
                write_arm_cmd(last_arm_q_, last_waist_q_, w);
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
            }
        }

        std::array<double, 14> cur = last_arm_q_;
        const double max_step = speed * 0.02;
        const int max_iters = 750;  // 15 s max
        for (int it = 0; it < max_iters && !g_stop.load() && !abort_arm_.load(); ++it) {
            s = snapshot();
            const auto now = std::chrono::steady_clock::now();
            if (std::chrono::duration_cast<std::chrono::milliseconds>(now - s.lowstate_stamp).count() > 100) {
                reset_gravity_trim();
                last_arm_q_ = s.arm_q;
                write_arm_cmd(last_arm_q_, last_waist_q_, 1.0);
                return R"({"ok":false,"held":true,"error":"lowstate went stale; HELD current pose"})";
            }
            double max_track = 0.0;
            size_t worst_joint = 0;
            for (size_t i = 0; i < 14; ++i) {
                const double err = std::fabs(s.arm_q[i] - cur[i]);
                if (err > max_track) {
                    max_track = err;
                    worst_joint = i;
                }
            }
            if (max_track > 0.35) {
                reset_gravity_trim();
                last_arm_q_ = s.arm_q;
                write_arm_cmd(last_arm_q_, last_waist_q_, 1.0);
                std::ostringstream oss;
                oss << "{\"ok\":false,\"held\":true,\"joint\":" << worst_joint
                    << ",\"error\":\"tracking error " << max_track
                    << " rad on joint " << worst_joint << "; HELD current pose\"}";
                return oss.str();
            }

            double max_rem = 0.0;
            for (size_t i = 0; i < 14; ++i) {
                const double diff = target[i] - cur[i];
                max_rem = std::max(max_rem, std::fabs(diff));
                cur[i] += std::clamp(diff, -max_step, max_step);
            }
            update_gravity_trim(s, cur, last_waist_q_, 0.02);
            write_arm_cmd(cur, last_waist_q_, 1.0);
            if (max_rem < 0.005) {
                return R"({"ok":true,"reached":true})";
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        return R"({"ok":false,"error":"move interrupted or timed out"})";
    }

    std::string exec_arm_hold() {
        std::lock_guard<std::mutex> lk(arm_mtx_);
        clear_servo();
        auto s = snapshot();
        const auto now0 = std::chrono::steady_clock::now();
        if (!s.lowstate_valid ||
            std::chrono::duration_cast<std::chrono::milliseconds>(now0 - s.lowstate_stamp).count() > 100) {
            return R"({"ok":false,"error":"lowstate missing or stale"})";
        }
        last_arm_q_ = s.arm_q;
        last_waist_q_ = s.waist_q;
        if (arm_weight_ < 0.01) {
            for (int i = 1; i <= 25 && !g_stop.load(); ++i) {
                const double w = static_cast<double>(i) / 25.0;
                write_arm_cmd(last_arm_q_, last_waist_q_, w);
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
            }
        } else {
            write_arm_cmd(last_arm_q_, last_waist_q_, 1.0);
        }
        return R"({"ok":true,"held":true,"arm_weight":1.0})";
    }

    std::string exec_arm_teach(double grav_scale, double kd_arm, double kd_wrist, bool lock_left = false, bool lock_right = false) {
        std::lock_guard<std::mutex> lk(arm_mtx_);
        clear_servo();
        arm_busy_.store(true);
        struct BusyGuard {
            std::atomic<bool>& flag;
            ~BusyGuard() { flag.store(false); }
        } guard{arm_busy_};
        auto s = snapshot();
        const auto now0 = std::chrono::steady_clock::now();
        if (!s.lowstate_valid ||
            std::chrono::duration_cast<std::chrono::milliseconds>(now0 - s.lowstate_stamp).count() > 100) {
            return R"({"ok":false,"error":"lowstate missing or stale"})";
        }
        if (arm_weight_ < 0.01) {
            reset_gravity_trim();
            last_waist_q_ = s.waist_q;
            last_arm_q_ = s.arm_q;
            for (int i = 1; i <= 30 && !g_stop.load(); ++i) {
                const double w = static_cast<double>(i) / 30.0;
                write_arm_cmd(last_arm_q_, last_waist_q_, w);
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
            }
        }
        teach_grav_scale_ = grav_scale;
        teach_kd_arm_ = kd_arm;
        teach_kd_wrist_ = kd_wrist;
        teach_lock_left_ = lock_left;
        teach_lock_right_ = lock_right;
        teach_hold_q_ = s.arm_q;
        for (int i = 1; i <= 30 && !g_stop.load(); ++i) {
            s = snapshot();
            const double b = static_cast<double>(i) / 30.0;
            write_arm_teach_cmd(s, teach_grav_scale_, teach_kd_arm_, teach_kd_wrist_, b);
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        teach_active_ = true;
        std::ostringstream oss;
        oss << "{\"ok\":true,\"teach_active\":true,\"grav_scale\":"
            << std::fixed << std::setprecision(2) << teach_grav_scale_
            << ",\"kd_arm\":" << teach_kd_arm_
            << ",\"kd_wrist\":" << teach_kd_wrist_
            << ",\"lock_left\":" << (teach_lock_left_ ? "true" : "false")
            << ",\"lock_right\":" << (teach_lock_right_ ? "true" : "false") << "}";
        return oss.str();
    }

    std::string exec_waist_move(const std::array<double, 3>& target, double speed) {
        if (target[0] < -0.65 || target[0] > 0.65) {
            return R"({"ok":false,"error":"waist yaw out of soft limits [-0.65, 0.65]"})";
        }
        if (target[1] < -0.08 || target[1] > 0.08) {
            return R"({"ok":false,"error":"waist roll out of soft limits [-0.08, 0.08]"})";
        }
        if (target[2] < -0.25 || target[2] > 0.12) {
            return R"({"ok":false,"error":"waist pitch out of soft limits [-0.25, 0.12]"})";
        }
        std::lock_guard<std::mutex> lk(arm_mtx_);
        clear_servo();
        arm_busy_.store(true);
        struct BusyGuard {
            std::atomic<bool>& flag;
            ~BusyGuard() { flag.store(false); }
        } guard{arm_busy_};
        abort_arm_.store(false);
        auto s = snapshot();
        const auto now0 = std::chrono::steady_clock::now();
        if (!s.lowstate_valid ||
            std::chrono::duration_cast<std::chrono::milliseconds>(now0 - s.lowstate_stamp).count() > 100) {
            return R"({"ok":false,"error":"lowstate missing or stale"})";
        }
        if (arm_weight_ < 0.01) {
            reset_gravity_trim();
            last_waist_q_ = s.waist_q;
            last_arm_q_ = s.arm_q;
            for (int i = 1; i <= 50 && !g_stop.load() && !abort_arm_.load(); ++i) {
                const double w = static_cast<double>(i) / 50.0;
                write_arm_cmd(last_arm_q_, last_waist_q_, w);
                std::this_thread::sleep_for(std::chrono::milliseconds(20));
            }
        }
        std::array<double, 3> cur = last_waist_q_;
        const double max_step = speed * 0.02;
        const int max_iters = 750;
        for (int it = 0; it < max_iters && !g_stop.load() && !abort_arm_.load(); ++it) {
            s = snapshot();
            const auto now = std::chrono::steady_clock::now();
            if (std::chrono::duration_cast<std::chrono::milliseconds>(now - s.lowstate_stamp).count() > 100) {
                last_arm_q_ = s.arm_q;
                last_waist_q_ = s.waist_q;
                write_arm_cmd(last_arm_q_, last_waist_q_, 1.0);
                return R"({"ok":false,"held":true,"error":"lowstate went stale during waist_move; HELD current pose"})";
            }
            double max_track = 0.0;
            size_t worst_j = 0;
            for (size_t i = 0; i < 3; ++i) {
                const double err = std::fabs(s.waist_q[i] - cur[i]);
                if (err > max_track) {
                    max_track = err;
                    worst_j = i;
                }
            }
            if (max_track > 0.25) {
                reset_gravity_trim();
                last_waist_q_ = s.waist_q;
                write_arm_cmd(last_arm_q_, last_waist_q_, 1.0);
                std::ostringstream oss;
                oss << "{\"ok\":false,\"held\":true,\"waist_joint\":" << worst_j
                    << ",\"error\":\"waist tracking error " << max_track
                    << " rad on waist joint " << worst_j << "; HELD current pose\"}";
                return oss.str();
            }
            double max_rem = 0.0;
            for (size_t i = 0; i < 3; ++i) {
                const double diff = target[i] - cur[i];
                max_rem = std::max(max_rem, std::fabs(diff));
                cur[i] += std::clamp(diff, -max_step, max_step);
            }
            update_gravity_trim(s, last_arm_q_, cur, 0.02);
            write_arm_cmd(last_arm_q_, cur, 1.0);
            if (max_rem < 0.005) {
                return R"({"ok":true,"reached":true})";
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        return R"({"ok":false,"held":true,"error":"waist_move interrupted or timed out; HELD current pose"})";
    }

    std::string exec_arm_release() {
        std::lock_guard<std::mutex> lk(arm_mtx_);
        clear_servo();
        arm_busy_.store(true);
        ramp_weight_down(1.0);
        arm_busy_.store(false);
        return R"({"ok":true,"arm_weight":0.0})";
    }

    void arm_hold_loop() {
        while (!g_stop.load()) {
            if (!arm_busy_.load() && pub_arm_) {
                if (arm_mtx_.try_lock()) {
                    if (arm_weight_ >= 0.99) {
                        const auto s = snapshot();
                        const auto now = std::chrono::steady_clock::now();
                        const bool ls_fresh = s.lowstate_valid &&
                            std::chrono::duration_cast<std::chrono::milliseconds>(now - s.lowstate_stamp).count() <= 100;

                        bool s_active = false;
                        std::array<double, 14> s_arm{};
                        std::array<double, 3> s_waist{};
                        double s_arm_vel = 0.30;
                        double s_waist_vel = 0.22;
                        double s_timeout_ms = 350.0;
                        std::chrono::steady_clock::time_point s_stamp{};
                        {
                            std::lock_guard<std::mutex> slk(servo_mtx_);
                            s_active = servo_active_;
                            s_arm = servo_arm_target_;
                            s_waist = servo_waist_target_;
                            s_arm_vel = servo_max_arm_vel_;
                            s_waist_vel = servo_max_waist_vel_;
                            s_timeout_ms = servo_timeout_ms_;
                            s_stamp = servo_stamp_;
                        }

                        if (teach_active_) {
                            if (!ls_fresh) {
                                teach_active_ = false;
                                reset_gravity_trim();
                                write_arm_cmd(last_arm_q_, last_waist_q_, 1.0);
                            } else {
                                write_arm_teach_cmd(s, teach_grav_scale_, teach_kd_arm_, teach_kd_wrist_, 1.0);
                            }
                        } else if (s_active) {
                            const double age_ms =
                                std::chrono::duration<double, std::milli>(now - s_stamp).count();
                            if (!ls_fresh) {
                                {
                                    std::lock_guard<std::mutex> slk(servo_mtx_);
                                    servo_active_ = false;
                                    servo_fault_ = "lowstate_stale";
                                }
                                reset_gravity_trim();
                                write_arm_cmd(last_arm_q_, last_waist_q_, 1.0);
                            } else if (age_ms > s_timeout_ms) {
                                {
                                    std::lock_guard<std::mutex> slk(servo_mtx_);
                                    servo_active_ = false;
                                    servo_fault_ = "watchdog_timeout";
                                }
                                update_gravity_trim(s, last_arm_q_, last_waist_q_, 0.02);
                                write_arm_cmd(last_arm_q_, last_waist_q_, 1.0);
                            } else {
                                double max_arm_err = 0.0;
                                size_t worst_arm = 0;
                                for (size_t i = 0; i < 14; ++i) {
                                    const double e = std::fabs(s.arm_q[i] - last_arm_q_[i]);
                                    if (e > max_arm_err) { max_arm_err = e; worst_arm = i; }
                                }
                                double max_waist_err = 0.0;
                                size_t worst_waist = 0;
                                for (size_t i = 0; i < 3; ++i) {
                                    const double e = std::fabs(s.waist_q[i] - last_waist_q_[i]);
                                    if (e > max_waist_err) { max_waist_err = e; worst_waist = i; }
                                }
                                if (max_arm_err > 0.35 || max_waist_err > 0.25) {
                                    std::ostringstream foss;
                                    if (max_arm_err > 0.35) {
                                        foss << "arm_track_err_" << worst_arm << "_" << std::fixed << std::setprecision(2) << max_arm_err;
                                    } else {
                                        foss << "waist_track_err_" << worst_waist << "_" << std::fixed << std::setprecision(2) << max_waist_err;
                                    }
                                    {
                                        std::lock_guard<std::mutex> slk(servo_mtx_);
                                        servo_active_ = false;
                                        servo_fault_ = foss.str();
                                    }
                                    reset_gravity_trim();
                                    last_arm_q_ = s.arm_q;
                                    last_waist_q_ = s.waist_q;
                                    write_arm_cmd(last_arm_q_, last_waist_q_, 1.0);
                                } else {
                                    const double max_da = s_arm_vel * 0.02;
                                    const double max_dw = s_waist_vel * 0.02;
                                    for (size_t i = 0; i < 14; ++i) {
                                        last_arm_q_[i] += std::clamp(s_arm[i] - last_arm_q_[i], -max_da, max_da);
                                    }
                                    for (size_t i = 0; i < 3; ++i) {
                                        last_waist_q_[i] += std::clamp(s_waist[i] - last_waist_q_[i], -max_dw, max_dw);
                                    }
                                    update_gravity_trim(s, last_arm_q_, last_waist_q_, 0.02);
                                    write_arm_cmd(last_arm_q_, last_waist_q_, 1.0);
                                }
                            }
                        } else if (ls_fresh) {
                            update_gravity_trim(s, last_arm_q_, last_waist_q_, 0.02);
                            write_arm_cmd(last_arm_q_, last_waist_q_, 1.0);
                        }
                    }
                    arm_mtx_.unlock();
                }
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(20));  // 50 Hz
        }
    }

    void hand_loop() {
        unitree_go::msg::dds_::MotorCmds_ msg;
        msg.cmds().resize(12);
        while (!g_stop.load()) {
            bool active = false;
            std::array<double, 12> q{};
            {
                std::lock_guard<std::mutex> lk(hand_mtx_);
                active = hand_active_;
                q = hand_target_;
            }
            if (active && pub_hand_) {
                for (size_t i = 0; i < 12; ++i) {
                    msg.cmds()[i].q(static_cast<float>(q[i]));
                }
                pub_hand_->Write(msg);
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(20));  // 50 Hz
        }
    }

    Config cfg_;
    std::unique_ptr<unitree::robot::ChannelSubscriber<unitree_hg::msg::dds_::LowState_>> sub_ls_;
    std::unique_ptr<unitree::robot::ChannelSubscriber<unitree_go::msg::dds_::MotorStates_>> sub_hs_;
    std::unique_ptr<unitree::robot::ChannelPublisher<unitree_hg::msg::dds_::LowCmd_>> pub_arm_;
    std::unique_ptr<unitree::robot::ChannelPublisher<unitree_go::msg::dds_::MotorCmds_>> pub_hand_;

    std::mutex st_mtx_;
    RobotState st_;

    std::mutex arm_mtx_;
    std::atomic<bool> abort_arm_{false};
    std::atomic<bool> arm_busy_{false};
    double arm_weight_ = 0.0;
    std::array<double, 14> last_arm_q_{};
    std::array<double, 3> last_waist_q_{};
    std::array<double, 14> arm_tau_i_{};
    std::array<double, 3> waist_tau_i_{};

    std::mutex servo_mtx_;
    bool servo_active_ = false;
    bool teach_active_ = false;
    bool teach_lock_left_ = false;
    bool teach_lock_right_ = false;
    std::array<double, 14> teach_hold_q_{};
    double teach_grav_scale_ = 0.98;
    double teach_kd_arm_ = 1.2;
    double teach_kd_wrist_ = 0.6;
    std::string servo_fault_;
    std::array<double, 14> servo_arm_target_{};
    std::array<double, 3> servo_waist_target_{};
    double servo_max_arm_vel_ = 0.30;
    double servo_max_waist_vel_ = 0.22;
    double servo_timeout_ms_ = 350.0;
    std::chrono::steady_clock::time_point servo_stamp_{};

    std::mutex hand_mtx_;
    bool hand_active_ = false;
    std::array<double, 12> hand_target_{};
    std::thread hand_th_;
    std::thread arm_hold_th_;
};

void serve_tcp(Bridge& bridge, int port) {
    int srv = ::socket(AF_INET, SOCK_STREAM, 0);
    if (srv < 0) {
        std::cerr << "ERROR: socket failed\n";
        return;
    }
    int opt = 1;
    ::setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    struct sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);

    if (::bind(srv, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) != 0) {
        std::cerr << "ERROR: bind 127.0.0.1:" << port << " failed: " << std::strerror(errno) << "\n";
        ::close(srv);
        return;
    }
    if (::listen(srv, 4) != 0) {
        std::cerr << "ERROR: listen failed\n";
        ::close(srv);
        return;
    }
    std::cout << "[g1_arm_bridge] Listening on 127.0.0.1:" << port << "\n" << std::flush;

    while (!g_stop.load()) {
        fd_set rfds;
        FD_ZERO(&rfds);
        FD_SET(srv, &rfds);
        struct timeval tv{0, 200000};
        if (::select(srv + 1, &rfds, nullptr, nullptr, &tv) <= 0) continue;

        int cli = ::accept(srv, nullptr, nullptr);
        if (cli < 0) continue;
        std::string buf;
        char chunk[4096];
        while (!g_stop.load()) {
            const ssize_t n = ::recv(cli, chunk, sizeof(chunk), 0);
            if (n <= 0) break;
            buf.append(chunk, static_cast<size_t>(n));
            size_t nl;
            while ((nl = buf.find('\n')) != std::string::npos) {
                std::string line = buf.substr(0, nl);
                buf.erase(0, nl + 1);
                if (line.empty()) continue;
                std::string resp = bridge.handle_request(line) + "\n";
                ::send(cli, resp.data(), resp.size(), 0);
            }
        }
        ::close(cli);
    }
    ::close(srv);
}

}  // namespace

int main(int argc, char** argv) {
    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);

    Config cfg;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--iface" && i + 1 < argc) cfg.iface = argv[++i];
        else if (arg == "--domain" && i + 1 < argc) cfg.domain = std::atoi(argv[++i]);
        else if (arg == "--port" && i + 1 < argc) cfg.port = std::atoi(argv[++i]);
        else if (arg == "--enable-motion") cfg.enable_motion = true;
        else if (arg == "-h" || arg == "--help") {
            std::cout << "Usage: " << argv[0] << " [--iface eth0] [--domain 0] [--port 18555] [--enable-motion]\n";
            return 0;
        }
    }

    std::cout << "[g1_arm_bridge] Starting in "
              << (cfg.enable_motion ? "MOTION-ENABLED" : "READ-ONLY (safe default)")
              << " mode on " << cfg.iface << " (domain " << cfg.domain << ")\n" << std::flush;

    Bridge bridge(cfg);
    bridge.init_dds();
    bridge.start_hand_loop();
    serve_tcp(bridge, cfg.port);
    bridge.stop();
    std::cout << "[g1_arm_bridge] Clean exit.\n";
    return 0;
}
