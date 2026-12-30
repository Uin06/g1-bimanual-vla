#pragma once

// Linux POSIX termios/select strictly read-only serial wrapper for Inspire RH56DFQ.
// Only sends 0x11 read-register requests via inspire_protocol.hpp.

#include "inspire_protocol.hpp"

#include <cerrno>
#include <chrono>
#include <climits>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>

#ifndef _WIN32
#include <fcntl.h>
#include <sys/select.h>
#include <termios.h>
#include <unistd.h>
#else
#error "inspire_serial.hpp requires POSIX Linux headers (termios/select)."
#endif

namespace inspire {

inline int read_ftdi_latency_timer(const std::string& port) {
    char resolved[PATH_MAX];
    const char* target = realpath(port.c_str(), resolved);
    std::string path = target ? std::string(target) : port;
    const size_t slash = path.find_last_of('/');
    const std::string base = (slash == std::string::npos) ? path : path.substr(slash + 1);
    if (base.empty()) {
        return -1;
    }
    const std::string sys_path = "/sys/bus/usb-serial/devices/" + base + "/latency_timer";
    std::ifstream ifs(sys_path);
    if (!ifs.is_open()) {
        return -1;
    }
    int val = -1;
    ifs >> val;
    return ifs.fail() ? -1 : val;
}

inline std::string resolve_device_path(const std::string& port) {
    char resolved[PATH_MAX];
    const char* target = realpath(port.c_str(), resolved);
    return target ? std::string(target) : port;
}

class InspireSerialReader {
public:
    InspireSerialReader() = default;
    ~InspireSerialReader() { close(); }

    InspireSerialReader(const InspireSerialReader&) = delete;
    InspireSerialReader& operator=(const InspireSerialReader&) = delete;

    bool is_open() const noexcept { return fd_ >= 0; }
    const std::string& port() const noexcept { return port_; }
    const std::string& last_error() const noexcept { return last_error_; }

    void close() noexcept {
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
    }

    bool open(const std::string& port, int baud = 115200) {
        close();
        port_ = port;
        last_error_.clear();

        speed_t speed = B115200;
        switch (baud) {
            case 9600: speed = B9600; break;
            case 19200: speed = B19200; break;
            case 38400: speed = B38400; break;
            case 57600: speed = B57600; break;
            case 115200: speed = B115200; break;
            case 230400: speed = B230400; break;
            default:
                last_error_ = "unsupported baud rate: " + std::to_string(baud);
                return false;
        }

        fd_ = ::open(port.c_str(), O_RDWR | O_NOCTTY | O_NONBLOCK);
        if (fd_ < 0) {
            last_error_ = "open(" + port + ") failed: " + std::strerror(errno);
            return false;
        }

        struct termios tty{};
        if (::tcgetattr(fd_, &tty) != 0) {
            last_error_ = "tcgetattr failed: " + std::string(std::strerror(errno));
            close();
            return false;
        }

        ::cfmakeraw(&tty);
        tty.c_cflag &= ~static_cast<tcflag_t>(CSIZE | PARENB | CSTOPB);
        tty.c_cflag |= static_cast<tcflag_t>(CS8 | CREAD | CLOCAL);
#ifdef CRTSCTS
        tty.c_cflag &= ~static_cast<tcflag_t>(CRTSCTS);
#endif
        tty.c_iflag &= ~static_cast<tcflag_t>(IXON | IXOFF | IXANY);
        tty.c_oflag = 0;
        tty.c_lflag = 0;
        tty.c_cc[VMIN] = 0;
        tty.c_cc[VTIME] = 0;

        if (::cfsetispeed(&tty, speed) != 0 || ::cfsetospeed(&tty, speed) != 0) {
            last_error_ = "cfset*speed failed: " + std::string(std::strerror(errno));
            close();
            return false;
        }
        if (::tcsetattr(fd_, TCSANOW, &tty) != 0) {
            last_error_ = "tcsetattr failed: " + std::string(std::strerror(errno));
            close();
            return false;
        }
        ::tcflush(fd_, TCIOFLUSH);
        return true;
    }

    bool read_register_6x16(
        uint8_t id,
        uint16_t reg_addr,
        std::array<int16_t, kNumFingers>& out,
        int timeout_ms = 50,
        double* rtt_ms = nullptr) {
        if (fd_ < 0) {
            last_error_ = "port not open";
            return false;
        }

        const auto req = build_read_request(id, reg_addr, kRegBytes);
        const auto t_start = std::chrono::steady_clock::now();
        const auto deadline = t_start + std::chrono::milliseconds(timeout_ms);

        ::tcflush(fd_, TCIFLUSH);

        size_t sent = 0;
        while (sent < req.size()) {
            const ssize_t n = ::write(fd_, req.data() + sent, req.size() - sent);
            if (n > 0) {
                sent += static_cast<size_t>(n);
                continue;
            }
            if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)) {
                const auto now = std::chrono::steady_clock::now();
                if (now >= deadline) {
                    last_error_ = "write timeout";
                    return false;
                }
                const auto rem_us = std::chrono::duration_cast<std::chrono::microseconds>(deadline - now).count();
                struct timeval tv{};
                tv.tv_sec = static_cast<time_t>(rem_us / 1000000);
                tv.tv_usec = static_cast<suseconds_t>(rem_us % 1000000);
                fd_set wfds;
                FD_ZERO(&wfds);
                FD_SET(fd_, &wfds);
                ::select(fd_ + 1, nullptr, &wfds, nullptr, &tv);
                continue;
            }
            last_error_ = "write failed: " + std::string(std::strerror(errno));
            return false;
        }

        uint8_t rx_buf[128];
        size_t rx_len = 0;

        while (true) {
            const auto now = std::chrono::steady_clock::now();
            if (now >= deadline) {
                last_error_ = "read timeout (got " + std::to_string(rx_len) + " bytes)";
                return false;
            }
            const auto rem_us = std::chrono::duration_cast<std::chrono::microseconds>(deadline - now).count();
            struct timeval tv{};
            tv.tv_sec = static_cast<time_t>(rem_us / 1000000);
            tv.tv_usec = static_cast<suseconds_t>(rem_us % 1000000);

            fd_set rfds;
            FD_ZERO(&rfds);
            FD_SET(fd_, &rfds);
            const int sel = ::select(fd_ + 1, &rfds, nullptr, nullptr, &tv);
            if (sel < 0) {
                if (errno == EINTR) {
                    continue;
                }
                last_error_ = "select failed: " + std::string(std::strerror(errno));
                return false;
            }
            if (sel == 0) {
                last_error_ = "read timeout (got " + std::to_string(rx_len) + " bytes)";
                return false;
            }

            const size_t space = sizeof(rx_buf) - rx_len;
            if (space == 0) {
                // Keep trailing bytes so a split frame across the buffer edge is preserved.
                constexpr size_t kKeep = kRespLen - 1;
                std::memmove(rx_buf, rx_buf + rx_len - kKeep, kKeep);
                rx_len = kKeep;
            }

            const ssize_t n = ::read(fd_, rx_buf + rx_len, sizeof(rx_buf) - rx_len);
            if (n > 0) {
                rx_len += static_cast<size_t>(n);
                size_t consumed = 0;
                if (parse_read_response(rx_buf, rx_len, id, reg_addr, out, &consumed)) {
                    if (rtt_ms) {
                        const auto t_end = std::chrono::steady_clock::now();
                        *rtt_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
                    }
                    return true;
                }
                continue;
            }
            if (n == 0) {
                continue;
            }
            if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) {
                continue;
            }
            last_error_ = "read failed: " + std::string(std::strerror(errno));
            return false;
        }
    }

    bool read_angles(uint8_t id, std::array<int16_t, kNumFingers>& out, int timeout_ms = 50, double* rtt_ms = nullptr) {
        return read_register_6x16(id, kRegAngleAct, out, timeout_ms, rtt_ms);
    }

    bool read_forces(uint8_t id, std::array<int16_t, kNumFingers>& out, int timeout_ms = 50, double* rtt_ms = nullptr) {
        return read_register_6x16(id, kRegForceAct, out, timeout_ms, rtt_ms);
    }

private:
    int fd_ = -1;
    std::string port_;
    std::string last_error_;
};

}  // namespace inspire
