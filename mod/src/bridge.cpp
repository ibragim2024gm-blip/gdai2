#include "bridge.hpp"

#include <atomic>
#include <chrono>
#include <cstring>
#include <mutex>
#include <thread>

#include "protocol.hpp"

#ifdef _WIN32
    // Geode's PCH already pulls in <windows.h> (and thus legacy winsock.h), so including
    // winsock2.h/ws2tcpip.h here causes redefinition errors. Use the winsock 1.1 API surface
    // (still linked against ws2_32) and avoid inet_pton/socklen_t.
    #include <winsock.h>
    using socklen_t = int;
    using sock_t = SOCKET;
    static constexpr sock_t kInvalid = INVALID_SOCKET;
    static void closeSock(sock_t s) { closesocket(s); }
    static void setTimeout(sock_t s, int ms) {
        DWORD v = static_cast<DWORD>(ms);
        setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&v), sizeof(v));
    }
#else
    #include <arpa/inet.h>
    #include <netinet/in.h>
    #include <netinet/tcp.h>
    #include <sys/socket.h>
    #include <sys/time.h>
    #include <unistd.h>
    using sock_t = int;
    static constexpr sock_t kInvalid = -1;
    static void closeSock(sock_t s) { close(s); }
    static void setTimeout(sock_t s, int ms) {
        timeval tv{ms / 1000, (ms % 1000) * 1000};
        setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    }
#endif

namespace gdai::bridge {

namespace {
std::mutex g_mutex;
sock_t g_listen = kInvalid;
sock_t g_client = kInvalid;
std::atomic<bool> g_running{false};
std::thread g_thread;

void dropClientLocked() {
    if (g_client != kInvalid) {
        closeSock(g_client);
        g_client = kInvalid;
    }
}

bool recvAll(sock_t s, uint8_t* dst, size_t n) {
    size_t got = 0;
    while (got < n) {
        int r = ::recv(s, reinterpret_cast<char*>(dst + got), static_cast<int>(n - got), 0);
        if (r <= 0) return false;  // closed, error or timeout
        got += static_cast<size_t>(r);
    }
    return true;
}

void acceptLoop() {
    while (g_running) {
        sockaddr_in addr{};
        socklen_t len = sizeof(addr);
        sock_t c = ::accept(g_listen, reinterpret_cast<sockaddr*>(&addr), &len);
        if (c == kInvalid) {
            if (!g_running) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            continue;
        }
        int one = 1;
        setsockopt(c, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&one), sizeof(one));
        std::lock_guard lk(g_mutex);
        dropClientLocked();  // the newest bot wins
        g_client = c;
    }
}
}  // namespace

bool start(uint16_t port) {
    if (g_running) return true;
#ifdef _WIN32
    WSADATA wsa;
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) return false;
#endif
    sock_t s = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (s == kInvalid) return false;
    int one = 1;
    setsockopt(s, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&one), sizeof(one));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);  // loopback only
    if (::bind(s, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 || ::listen(s, 1) != 0) {
        closeSock(s);
        return false;
    }
    g_listen = s;
    g_running = true;
    g_thread = std::thread(acceptLoop);
    g_thread.detach();
    return true;
}

void stop() {
    g_running = false;
    std::lock_guard lk(g_mutex);
    dropClientLocked();
    if (g_listen != kInvalid) {
        closeSock(g_listen);
        g_listen = kInvalid;
    }
}

bool connected() {
    std::lock_guard lk(g_mutex);
    return g_client != kInvalid;
}

bool send(const std::vector<uint8_t>& frame) {
    sock_t c;
    {
        std::lock_guard lk(g_mutex);
        c = g_client;
    }
    if (c == kInvalid) return false;
    size_t sent = 0;
    while (sent < frame.size()) {
        int r = ::send(c, reinterpret_cast<const char*>(frame.data() + sent), static_cast<int>(frame.size() - sent), 0);
        if (r <= 0) {
            std::lock_guard lk(g_mutex);
            if (g_client == c) dropClientLocked();
            return false;
        }
        sent += static_cast<size_t>(r);
    }
    return true;
}

bool recvFrame(uint8_t& type, std::vector<uint8_t>& payload, int timeoutMs) {
    sock_t c;
    {
        std::lock_guard lk(g_mutex);
        c = g_client;
    }
    if (c == kInvalid) return false;
    setTimeout(c, timeoutMs);
    uint8_t head[kHeader];
    bool ok = recvAll(c, head, kHeader);
    if (ok) {
        Reader rd(head, kHeader);
        uint32_t magic = 0, length = 0;
        uint8_t version = 0, t = 0;
        uint16_t flags = 0;
        rd.get(magic); rd.get(version); rd.get(t); rd.get(flags); rd.get(length);
        ok = magic == kMagic && version == kVersion && length <= (1u << 20);
        if (ok) {
            type = t;
            payload.resize(length);
            ok = length == 0 || recvAll(c, payload.data(), length);
        }
    }
    if (!ok) {
        std::lock_guard lk(g_mutex);
        if (g_client == c) dropClientLocked();
    }
    return ok;
}

}  // namespace gdai::bridge
