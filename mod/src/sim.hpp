// Offline Geometry Dash physics approximation + route search.
//
// Deliberately free of Geode / GD headers so it can be unit-tested on any machine
// (see mod/tests/sim_test.cpp). All coordinates are "level string" coordinates:
// the floor surface is y = 0, a block resting on the floor has its centre at y = 15.
//
// NOTE: every constant lives in sim.cpp (namespace `K`) and is an approximation of the real
// game. The replay logs where the real player diverges from this model so they can be tuned.
#pragma once

#include <atomic>
#include <cstdint>
#include <vector>

namespace gdai::sim {

enum Mode : uint8_t { CUBE = 0, SHIP = 1, BALL = 2, UFO = 3, WAVE = 4, ROBOT = 5, SPIDER = 6 };

enum Kind : uint8_t {
    K_SOLID = 0, K_HAZARD, K_ORB, K_PAD, K_PORTAL_MODE, K_PORTAL_GRAV, K_PORTAL_SIZE, K_PORTAL_SPEED,
};

// sub-types
enum OrbPad : uint8_t { OP_YELLOW = 0, OP_PINK, OP_RED, OP_BLUE, OP_GREEN, OP_BLACK, OP_NONE };
enum GravPortal : uint8_t { GP_NORMAL = 0, GP_INVERSE = 1, GP_TOGGLE = 2 };
// speed portal sub: 0 = slow, 1 = normal, 2 = fast, 3 = faster, 4 = fastest

struct Obj {
    float x0, y0, x1, y1;
    uint8_t kind;
    uint8_t sub;
};

struct Level {
    std::vector<Obj> objs;  // sorted by x0 after finalize()
    float maxWidth = 0.f;
    float endX = 0.f;       // player must reach this x
    // start configuration (from the level header)
    float startX = 0.f;
    uint8_t startMode = CUBE;
    bool startMini = false;
    bool startFlip = false;
    uint8_t startSpeed = 1;
    int skipped = 0;        // objects the model cannot handle (slopes, dash orbs, ...)

    void finalize();
};

struct State {
    float x = 0, y = 0, vy = 0;
    float floorY = 0, ceilY = -1;  // ceilY < 0: no ceiling
    uint8_t mode = CUBE, speed = 1;
    bool flip = false, mini = false, held = false, ground = false, orbLock = false, padLock = false;
    int32_t lastPortal = -1;
};

enum class Step { Alive, Dead, Won };

struct Params {
    int chunk = 4;            // ticks per decision
    int beam = 1500;          // states kept per layer
    float hazardMargin = 1.5f;  // hazards are inflated by this (safety against model error)
};

State initialState(Level const& lv);
Step stepTick(State& s, bool held, Level const& lv, Params const& p);

struct Event {
    float dist;  // distance travelled since the start of the run
    bool held;
};

struct TracePoint {
    float dist, y, vy;
    uint8_t mode;
};

struct Result {
    bool ok = false;
    float bestX = 0.f;           // furthest x any state reached
    std::vector<Event> events;   // input toggles
    std::vector<TracePoint> trace;
    uint32_t ticks = 0;
    // when no route exists: the object most branches died on at the furthest point
    int killIdx = -1;
    float killX = 0.f, killY = 0.f;
    uint8_t killMode = 0;
};

struct Progress {
    std::atomic<float> frac{0.f};  // 0..1
    std::atomic<bool> cancel{false};
};

Result solve(Level const& lv, Params const& p, Progress* prog);

}  // namespace gdai::sim
