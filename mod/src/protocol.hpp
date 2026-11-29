// GD AI Bridge - wire protocol v2 (little-endian, packed by hand).
// MUST stay in sync with python/protocol.py.
#pragma once

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace gdai {

constexpr uint32_t kMagic   = 0x49414447u;  // bytes "GDAI"
constexpr uint8_t  kVersion = 2;
constexpr uint16_t kPort    = 47635;
constexpr uint32_t kTps     = 240;
constexpr size_t   kHeader  = 12;           // u32 magic, u8 version, u8 type, u16 flags, u32 length

enum MsgType : uint8_t { MSG_LEVEL = 1, MSG_STATE = 2, MSG_DEATH = 3, MSG_COMPLETE = 4, MSG_REPLY = 5, MSG_BYE = 6 };

enum Mode : uint8_t { MODE_CUBE = 0, MODE_SHIP = 1, MODE_BALL = 2, MODE_UFO = 3, MODE_WAVE = 4, MODE_ROBOT = 5, MODE_SPIDER = 6, MODE_SWING = 7 };

enum Flag : uint8_t {
    F_UPSIDE = 1 << 0, F_GROUND = 1 << 1, F_MINI = 1 << 2, F_DUAL = 1 << 3,
    F_DASH = 1 << 4, F_HELD = 1 << 5, F_MIRROR = 1 << 6, F_PLATFORMER = 1 << 7,
};

enum Reason : uint8_t { R_PERIODIC = 0, R_EVENT = 1, R_START = 2, R_LOAD = 3 };
enum Status : uint8_t { ST_OK = 0, ST_CP_MISSING = 1, ST_CP_FAILED = 2, ST_NO_CP = 3 };
enum Phase : uint8_t { PH_IDLE = 0, PH_SEARCH = 1, PH_PLAY = 2, PH_FAILED = 3, PH_DONE = 4 };
enum Cmd : uint8_t { CMD_NONE = 0, CMD_SAVE = 1, CMD_LOAD = 2, CMD_RESTART = 4, CMD_FREE = 8 };

enum ObjType : uint8_t {
    OT_SOLID = 0, OT_HAZARD = 1, OT_ORB = 2, OT_PAD = 3, OT_PORTAL_MODE = 4, OT_PORTAL_GRAV = 5,
    OT_PORTAL_SIZE = 6, OT_PORTAL_SPEED = 7, OT_PORTAL_OTHER = 8, OT_SLOPE = 9, OT_COIN = 10, OT_OTHER = 11,
};

#pragma pack(push, 1)
struct ObjRecord {
    float x0, y0, x1, y1;  // hitbox relative to the player's centre
    uint16_t id;
    uint8_t type;
    uint8_t flags;         // bit0: rotated (rect is an approximation)
};
#pragma pack(pop)
static_assert(sizeof(ObjRecord) == 20, "ObjRecord must be 20 bytes");

struct Reply {
    bool jump = false;
    uint8_t phase = PH_IDLE;
    uint8_t cmd = CMD_NONE;
    uint16_t interval = 4;
    uint16_t progress = 0;   // percent * 100
    float speed = 1.f;
    int32_t cpId = -1;
    int32_t freeId = -1;
};

// ---- tiny little-endian writer / reader --------------------------------------------
class Writer {
public:
    std::vector<uint8_t> buf;
    template <class T> void put(T v) {
        uint8_t raw[sizeof(T)];
        std::memcpy(raw, &v, sizeof(T));
        buf.insert(buf.end(), raw, raw + sizeof(T));
    }
    void bytes(const void* p, size_t n) {
        auto b = static_cast<const uint8_t*>(p);
        buf.insert(buf.end(), b, b + n);
    }
};

class Reader {
public:
    Reader(const uint8_t* p, size_t n) : m_p(p), m_n(n) {}
    template <class T> bool get(T& out) {
        if (m_i + sizeof(T) > m_n) return false;
        std::memcpy(&out, m_p + m_i, sizeof(T));
        m_i += sizeof(T);
        return true;
    }
private:
    const uint8_t* m_p;
    size_t m_n;
    size_t m_i = 0;
};

inline std::vector<uint8_t> makeFrame(uint8_t type, const std::vector<uint8_t>& payload) {
    Writer w;
    w.put<uint32_t>(kMagic);
    w.put<uint8_t>(kVersion);
    w.put<uint8_t>(type);
    w.put<uint16_t>(0);
    w.put<uint32_t>(static_cast<uint32_t>(payload.size()));
    w.bytes(payload.data(), payload.size());
    return std::move(w.buf);
}

inline bool parseReply(const std::vector<uint8_t>& payload, Reply& r) {
    Reader rd(payload.data(), payload.size());
    uint8_t jump, phase, cmd, pad;
    if (!(rd.get(jump) && rd.get(phase) && rd.get(cmd) && rd.get(pad) && rd.get(r.interval) &&
          rd.get(r.progress) && rd.get(r.speed) && rd.get(r.cpId) && rd.get(r.freeId)))
        return false;
    r.jump = jump != 0;
    r.phase = phase;
    r.cmd = cmd;
    return true;
}

}  // namespace gdai
