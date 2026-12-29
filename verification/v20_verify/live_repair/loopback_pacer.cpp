// One bounded Windows loopback frame per call. No socket creation, thread,
// command line, retries, priority changes or global timer settings.
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#define _WIN32_WINNT 0x0A00
#include <winsock2.h>
#include <windows.h>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace {
using u32 = std::uint32_t;
using u16 = std::uint16_t;
using octet = std::uint8_t;
constexpr u32 size = 1348, max_grant = 40;
constexpr double service = 1418.0 / 125000000.0;
struct Span {
    double anchor, first, last, worst_lag, worst_send;
    u32 calls, packets;
};
static_assert(sizeof(Span) == 48 && sizeof(SOCKET) == 8);

bool local(SOCKET s, u16 from, u16 to) {
    sockaddr_in a{}, b{};
    int na = sizeof(a), nb = sizeof(b), type = 0, nt = sizeof(type);
    return from && to && from != to &&
        !getsockopt(s, SOL_SOCKET, SO_TYPE, reinterpret_cast<char*>(&type), &nt) &&
        type == SOCK_DGRAM && !getsockname(s, reinterpret_cast<sockaddr*>(&a), &na) &&
        !getpeername(s, reinterpret_cast<sockaddr*>(&b), &nb) &&
        a.sin_family == AF_INET && b.sin_family == AF_INET &&
        ntohl(a.sin_addr.s_addr) == INADDR_LOOPBACK && ntohl(b.sin_addr.s_addr) == INADDR_LOOPBACK &&
        ntohs(a.sin_port) == from && ntohs(b.sin_port) == to;
}

struct Clock {
    HANDLE timer = CreateWaitableTimerExW(nullptr, nullptr, 2, TIMER_ALL_ACCESS);
    double hz;
    explicit Clock(double freq) : hz(freq) {}
    ~Clock() { if (timer) CloseHandle(timer); }
    double now() const {
        LARGE_INTEGER ticks;
        QueryPerformanceCounter(&ticks);
        return double(ticks.QuadPart) / hz;
    }
    double wait(double target) const {
        double t = now();
        if (timer && target - t > .000200) {
            LARGE_INTEGER rel;
            rel.QuadPart = -LONGLONG((target - t - .000085) * 1.e7);
            if (SetWaitableTimer(timer, &rel, 0, nullptr, nullptr, FALSE) &&
                WaitForSingleObject(timer, 120) != WAIT_OBJECT_0) return -1.;
        }
        while ((t = now()) < target) YieldProcessor();
        return t;
    }
};
} // namespace

// UDP_SEND_MSG_SIZE = 1348 on the connected loopback socket. A grant is
// handed to Winsock when its first datagram is due, like cadence/sender.cpp.
// Omitted datagrams still occupy their scheduled positions.
extern "C" __declspec(dllexport) int emit_local(
    std::uint64_t fd, u16 from, u16 to, const octet* rows, u32 bytes,
    const octet* omit, u32 n, const octet* receipt, u32 control, double due, Span* span) {
    const SOCKET s = SOCKET(fd);
    if (!local(s, from, to) || !rows || !omit || !span || n < 1830 || n > 2022 ||
        bytes != n * size || !std::isfinite(due)) return -1;
    if (control && (control != 44 || !receipt || std::memcmp(receipt, "OHA4", 4))) return -2;
    for (u32 i = 0; i < n; ++i) {
        const auto p = rows + i*size;
        if (omit[i] > 1 || (std::memcmp(p, "OSH4", 4) && std::memcmp(p, "OHX1", 4) &&
                            std::memcmp(p, "OLX1", 4))) return -3;
    }
    LARGE_INTEGER f;
    if (!QueryPerformanceFrequency(&f)) return -4;
    Clock timer{double(f.QuadPart)};
    const double begin = timer.now();
    if (due - begin > .100 || begin - due > .120) return -5;
    *span = Span{};
    span->anchor = timer.wait(due);
    if (span->anchor < due) return -6;
    auto transmit = [&](const octet* data, u32 len, u32 count, double target) -> int {
        const double at = timer.wait(target);
        if (at < target || at - due > .120) return -7;
        const int result = send(s, reinterpret_cast<const char*>(data), int(len), 0);
        if (result == SOCKET_ERROR) return WSAGetLastError();
        if (result != int(len)) return -8;
        const double end = timer.now();
        if (!span->calls) span->first = at;
        span->last = end;
        if (at-target > span->worst_lag) span->worst_lag = at-target;
        if (end-at > span->worst_send) span->worst_send = end-at;
        ++span->calls;
        span->packets += count;
        return 0;
    };
    for (u32 i = 0; i < n;) {
        if (omit[i]) { ++i; continue; }
        u32 count = 1;
        while (count < max_grant && i+count < n && !omit[i+count]) ++count;
        const int ret = transmit(rows+i*size, count*size, count, span->anchor + i*service);
        if (ret) return ret;
        i += count;
    }
    if (control) return transmit(receipt, control, 1, span->anchor + n*service);
    return 0;
}
