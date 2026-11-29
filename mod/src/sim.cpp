#include "sim.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <unordered_map>

namespace gdai::sim {

// ------------------------------------------------------------------------------------------
// Tunable constants (approximations of Geometry Dash 2.2 values; units: level units, and
// velocities in "units per 1/60 s frame" like the game's own numbers).
namespace K {
constexpr float kTps = 240.f;
constexpr float kS = 60.f / kTps;  // frame fraction per tick

constexpr float kSpeedPx[5] = {251.16f, 311.58f, 387.42f, 468.0f, 576.0f};  // units / second

constexpr float kGravity = 0.958199f;
constexpr float kJump = 11.180032f;
constexpr float kTerminal = 15.f;

// orb / pad launch velocities
constexpr float kOrb[3] = {11.180032f, 7.2f, 14.0f};   // yellow, pink, red
constexpr float kPad[3] = {16.0f, 10.3f, 20.0f};

// ship
constexpr float kShipUp = 0.80f, kShipDown = 0.60f, kShipMax = 8.0f;
// ball
constexpr float kBallGrav = 0.958199f * 0.6f;
// ufo
constexpr float kUfoGrav = 0.958199f * 0.5f, kUfoJump = 7.5f, kUfoMax = 8.0f;
// robot (approximated as a cube with a lower jump)
constexpr float kRobotJump = 10.0f;

constexpr float kHalf[7] = {15.f, 15.f, 15.f, 15.f, 9.f, 15.f, 15.f};  // half hitbox per mode
constexpr float kMiniScale = 0.6f;

constexpr float kLandTol = 10.f;  // how farX below a block's top we still count it as a landing
constexpr float kShipGap = 300.f; // distance between floor and ceiling in ship-like modes
}  // namespace K

// ------------------------------------------------------------------------------------------
void Level::finalize() {
    std::sort(objs.begin(), objs.end(), [](Obj const& a, Obj const& b) { return a.x0 < b.x0; });
    maxWidth = 0.f;
    float farX = 0.f;
    for (auto const& o : objs) {
        maxWidth = std::max(maxWidth, o.x1 - o.x0);
        farX = std::max(farX, o.x1);
    }
    if (endX <= 0.f) endX = farX + 60.f;
}

State initialState(Level const& lv) {
    State s;
    s.x = lv.startX;
    s.mode = lv.startMode;
    s.mini = lv.startMini;
    s.flip = lv.startFlip;
    s.speed = lv.startSpeed;
    float h = K::kHalf[s.mode] * (s.mini ? K::kMiniScale : 1.f);
    s.y = s.flip ? 0.f : h;
    s.floorY = 0.f;
    s.ceilY = (s.mode == CUBE || s.mode == ROBOT || s.mode == SPIDER) ? -1.f : K::kShipGap;
    if (s.flip && s.ceilY < 0.f) s.ceilY = K::kShipGap;  // upside down needs a ceiling to stand on
    if (s.flip) s.y = s.ceilY - h;
    return s;
}

namespace {

thread_local int g_kill = -1;

inline Step dead(Level const& lv, std::vector<Obj>::const_iterator it) {
    g_kill = static_cast<int>(it - lv.objs.begin());
    return Step::Dead;
}

inline bool overlaps(float ax0, float ay0, float ax1, float ay1, Obj const& o, float grow = 0.f) {
    return ax0 < o.x1 + grow && ax1 > o.x0 - grow && ay0 < o.y1 + grow && ay1 > o.y0 - grow;
}

void applyOrbPad(State& s, uint8_t sub, bool pad) {
    float dir = s.flip ? -1.f : 1.f;
    switch (sub) {
        case OP_YELLOW:
        case OP_PINK:
        case OP_RED: {
            float v = pad ? K::kPad[sub] : K::kOrb[sub];
            if (s.mini) v *= 0.8f;
            if (s.mode == WAVE) break;
            s.vy = v * dir;
            s.ground = false;
            break;
        }
        case OP_BLUE:
            s.flip = !s.flip;
            s.vy = (s.flip ? -1.f : 1.f) * -2.0f;  // small push towards the new "down"
            s.ground = false;
            break;
        case OP_GREEN:
            s.flip = !s.flip;
            s.vy = (s.flip ? -1.f : 1.f) * K::kOrb[0];
            s.ground = false;
            break;
        case OP_BLACK:
            s.vy = -(s.flip ? -1.f : 1.f) * 14.0f;
            break;
        default: break;
    }
}

void enterModePortal(State& s, uint8_t mode, float portalY) {
    s.mode = mode;
    bool bounded = !(mode == CUBE || mode == ROBOT || mode == SPIDER);
    if (bounded) {
        s.floorY = std::max(0.f, std::floor((portalY - 150.f) / 30.f) * 30.f);
        s.ceilY = s.floorY + K::kShipGap;
    } else {
        s.floorY = 0.f;
        s.ceilY = s.flip ? K::kShipGap : -1.f;
    }
    s.ground = false;
}

}  // namespace

Step stepTick(State& s, bool held, Level const& lv, Params const& p) {
    bool press = held && !s.held;
    s.held = held;
    if (!held) s.orbLock = false;

    float const scale = s.mini ? K::kMiniScale : 1.f;
    float const h = K::kHalf[s.mode] * scale;
    float const dx = K::kSpeedPx[s.speed] / K::kTps;

    // ---- orbs / pads / portals (evaluated at the position at the start of the tick) ----------
    {
        float x0 = s.x - h, x1 = s.x + h, y0 = s.y - h, y1 = s.y + h;
        auto it = std::lower_bound(lv.objs.begin(), lv.objs.end(), x0 - lv.maxWidth - 2.f,
                                   [](Obj const& o, float v) { return o.x0 < v; });
        bool padTouch = false;
        int32_t portalTouch = -1;
        for (; it != lv.objs.end() && it->x0 <= x1 + 2.f; ++it) {
            Obj const& o = *it;
            if (o.kind == K_SOLID || o.kind == K_HAZARD) continue;
            if (!overlaps(x0, y0, x1, y1, o)) continue;
            int32_t idx = static_cast<int32_t>(it - lv.objs.begin());
            switch (o.kind) {
                case K_ORB:
                    if (press && !s.orbLock) {
                        applyOrbPad(s, o.sub, false);
                        s.orbLock = true;
                    }
                    break;
                case K_PAD:
                    padTouch = true;
                    if (!s.padLock) {
                        applyOrbPad(s, o.sub, true);
                        s.padLock = true;
                    }
                    break;
                default:
                    portalTouch = idx;
                    if (idx != s.lastPortal) {
                        float cy = 0.5f * (o.y0 + o.y1);
                        if (o.kind == K_PORTAL_MODE) enterModePortal(s, o.sub, cy);
                        else if (o.kind == K_PORTAL_GRAV) {
                            bool newFlip = o.sub == GP_TOGGLE ? !s.flip : (o.sub == GP_INVERSE);
                            if (newFlip != s.flip) {
                                s.flip = newFlip;
                                s.ground = false;
                                if (s.ceilY < 0.f && s.flip) s.ceilY = s.floorY + K::kShipGap;
                            }
                        } else if (o.kind == K_PORTAL_SIZE) s.mini = o.sub == 1;
                        else if (o.kind == K_PORTAL_SPEED) s.speed = o.sub;
                    }
                    break;
            }
        }
        if (!padTouch) s.padLock = false;
        s.lastPortal = portalTouch;
    }
    // portals may have changed these
    float const scale2 = s.mini ? K::kMiniScale : 1.f;
    float const hh = K::kHalf[s.mode] * scale2;
    float const dir2 = s.flip ? -1.f : 1.f;

    // ---- vertical dynamics ------------------------------------------------------------------
    float dy = 0.f;
    switch (s.mode) {
        case CUBE:
        case ROBOT:
        case SPIDER: {
            if (s.ground && held) {
                s.vy = (s.mode == ROBOT ? K::kRobotJump : K::kJump) * dir2;
                s.ground = false;
            }
            if (!s.ground) s.vy -= K::kGravity * K::kS * dir2;
            if (s.vy * dir2 < -K::kTerminal) s.vy = -K::kTerminal * dir2;
            dy = s.vy * K::kS;
            break;
        }
        case BALL: {
            if (s.ground && press) {
                s.flip = !s.flip;
                s.ground = false;
                s.vy = 0.f;
            }
            float d = s.flip ? -1.f : 1.f;
            s.vy -= K::kBallGrav * K::kS * d;
            if (s.vy * d < -K::kTerminal) s.vy = -K::kTerminal * d;
            dy = s.vy * K::kS;
            break;
        }
        case UFO: {
            if (press) {
                s.vy = K::kUfoJump * dir2;
                s.ground = false;
            }
            s.vy -= K::kUfoGrav * K::kS * dir2;
            if (s.vy * dir2 < -K::kUfoMax) s.vy = -K::kUfoMax * dir2;
            dy = s.vy * K::kS;
            break;
        }
        case SHIP: {
            float acc = (held ? K::kShipUp : -K::kShipDown) * dir2;
            if (s.mini) acc *= 1.4f;
            s.vy += acc * K::kS;
            s.vy = std::clamp(s.vy, -K::kShipMax, K::kShipMax);
            dy = s.vy * K::kS;
            break;
        }
        case WAVE: {
            float slope = s.mini ? 2.f : 1.f;
            dy = (held ? 1.f : -1.f) * dir2 * dx * slope;
            s.vy = dy / K::kS;
            break;
        }
    }

    // ---- horizontal move + side collisions -------------------------------------------------
    s.x += dx;
    float const prevY = s.y;
    {
        float x0 = s.x - hh, x1 = s.x + hh, y0 = s.y - hh, y1 = s.y + hh;
        auto it = std::lower_bound(lv.objs.begin(), lv.objs.end(), x0 - lv.maxWidth - 2.f,
                                   [](Obj const& o, float v) { return o.x0 < v; });
        for (; it != lv.objs.end() && it->x0 <= x1 + 2.f; ++it) {
            Obj const& o = *it;
            if (o.kind == K_HAZARD) {
                if (overlaps(x0, y0, x1, y1, o, p.hazardMargin)) return dead(lv, it);
            } else if (o.kind == K_SOLID) {
                // a solid we are standing on / sliding along has no vertical overlap (strict)
                if (overlaps(x0, y0 + 0.02f, x1, y1 - 0.02f, o)) {
                    float ov = std::min(y1, o.y1) - std::max(y0, o.y0);
                    // tiny corner overlaps while landing are resolved vertically instead
                    bool above = dir2 > 0 ? (y0 >= o.y1 - K::kLandTol) : (y1 <= o.y0 + K::kLandTol);
                    if (!(above && ov <= K::kLandTol)) return dead(lv, it);
                }
            }
        }
    }

    // ---- vertical move + landing -----------------------------------------------------------
    s.y += dy;
    bool landed = false;

    // floor / ceiling
    bool bounded = s.ceilY >= 0.f;
    float const lowBound = s.floorY + hh;
    if (s.y < lowBound) {
        s.y = lowBound;
        if (s.mode == WAVE) {
            // sliding along the floor is allowed
        } else if (!s.flip || bounded) {
            if (!s.flip) landed = true;
            if (s.vy < 0.f) s.vy = 0.f;
        }
    }
    if (bounded) {
        float const highBound = s.ceilY - hh;
        if (s.y > highBound) {
            s.y = highBound;
            if (s.flip && s.mode != WAVE) landed = true;
            if (s.vy > 0.f) s.vy = 0.f;
        }
    }

    {
        float x0 = s.x - hh, x1 = s.x + hh, y0 = s.y - hh, y1 = s.y + hh;
        auto it = std::lower_bound(lv.objs.begin(), lv.objs.end(), x0 - lv.maxWidth - 2.f,
                                   [](Obj const& o, float v) { return o.x0 < v; });
        for (; it != lv.objs.end() && it->x0 <= x1 + 2.f; ++it) {
            Obj const& o = *it;
            if (o.kind == K_HAZARD) {
                if (overlaps(x0, y0, x1, y1, o, p.hazardMargin)) return dead(lv, it);
                continue;
            }
            if (o.kind != K_SOLID) continue;
            if (!overlaps(x0, y0, x1, y1, o)) continue;
            float pBottom = prevY - hh, pTop = prevY + hh;
            if (dir2 > 0) {
                if (pBottom >= o.y1 - K::kLandTol && dy <= 0.f) {  // landing on top
                    s.y = o.y1 + hh;
                    if (s.vy < 0.f) s.vy = 0.f;
                    landed = true;
                } else if (pTop <= o.y0 + K::kLandTol && dy >= 0.f) {  // bumping a ceiling
                    if (s.mode == WAVE) return dead(lv, it);
                    s.y = o.y0 - hh;
                    if (s.vy > 0.f) s.vy = 0.f;
                } else {
                    return dead(lv, it);
                }
            } else {
                if (pTop <= o.y0 + K::kLandTol && dy >= 0.f) {
                    s.y = o.y0 - hh;
                    if (s.vy > 0.f) s.vy = 0.f;
                    landed = true;
                } else if (pBottom >= o.y1 - K::kLandTol && dy <= 0.f) {
                    if (s.mode == WAVE) return dead(lv, it);
                    s.y = o.y1 + hh;
                    if (s.vy < 0.f) s.vy = 0.f;
                } else {
                    return dead(lv, it);
                }
            }
            // geometry changed; refresh the box for the following objects
            y0 = s.y - hh;
            y1 = s.y + hh;
        }
    }

    s.ground = landed;
    if (s.mode == WAVE) s.ground = false;
    if (s.x >= lv.endX) return Step::Won;
    return Step::Alive;
}

// ------------------------------------------------------------------------------------------
namespace {

uint64_t cellKey(State const& s) {
    int64_t yq = static_cast<int64_t>(std::floor(s.y / 2.f)) + 4096;
    int64_t vq = static_cast<int64_t>(std::floor(s.vy * 2.f)) + 256;
    int64_t xq = static_cast<int64_t>(std::floor(s.x / 4.f));
    uint64_t flags = (s.mode & 7u) | (s.flip ? 8u : 0u) | (s.mini ? 16u : 0u) | (s.held ? 32u : 0u) |
                     (s.ground ? 64u : 0u) | (s.orbLock ? 128u : 0u) | (s.padLock ? 256u : 0u) |
                     (static_cast<uint64_t>(s.speed) << 9);
    uint64_t k = static_cast<uint64_t>(yq) & 0x1FFFu;
    k = (k << 10) | (static_cast<uint64_t>(vq) & 0x3FFu);
    k = (k << 12) | flags;
    k = (k << 20) | (static_cast<uint64_t>(xq) & 0xFFFFFu);
    k ^= static_cast<uint64_t>(s.lastPortal + 1) * 0x9E3779B97F4A7C15ull;
    return k;
}

struct Node {
    State s;
    uint64_t key;
    uint32_t parent;
    bool action;
    bool toggled;
};

}  // namespace

Result solve(Level const& lv, Params const& p, Progress* prog) {
    Result res;
    State start = initialState(lv);
    std::vector<Node> cur, next;
    cur.push_back({start, 0, 0, false, false});
    std::vector<std::vector<uint16_t>> hist;  // per layer: parent index (low 15 bits) | action << 15
    float const total = std::max(1.f, lv.endX - start.x);
    int const chunk = std::max(1, p.chunk);
    size_t const beam = std::min<size_t>(32000, std::max(16, p.beam));
    uint32_t layer = 0;

    auto finish = [&](uint32_t lastLayer, uint32_t node, bool lastAction) {
        // reconstruct actions per layer
        std::vector<uint8_t> acts(lastLayer + 1);
        acts[lastLayer] = lastAction;
        uint32_t idx = node;
        for (int64_t l = static_cast<int64_t>(lastLayer) - 1; l >= 0; --l) {
            uint16_t h = hist[static_cast<size_t>(l)][idx];
            acts[static_cast<size_t>(l)] = (h >> 15) & 1;
            idx = h & 0x7FFF;
        }
        // acts[l] is the action chosen *during* layer l (applied to ticks of that layer)
        State s = initialState(lv);
        bool prev = false;
        uint32_t tick = 0;
        for (uint32_t l = 0; l <= lastLayer; ++l) {
            bool a = acts[l] != 0;
            if (a != prev) res.events.push_back({s.x - start.x, a});
            res.trace.push_back({s.x - start.x, s.y, s.vy, s.mode});
            prev = a;
            for (int t = 0; t < chunk; ++t) {
                Step r = stepTick(s, a, lv, p);
                ++tick;
                if (r != Step::Alive) break;
            }
        }
        res.ok = true;
        res.ticks = tick;
    };

    for (;; ++layer) {
        if (prog && prog->cancel.load()) return res;
        next.clear();
        std::vector<uint16_t> parents;
        std::unordered_map<int, int> kills;
        float killY = 0.f;
        uint8_t killMode = 0;
        for (uint32_t i = 0; i < cur.size(); ++i) {
            for (int a = 0; a < 2; ++a) {
                bool held = a == 1;
                State s = cur[i].s;
                Step r = Step::Alive;
                for (int t = 0; t < chunk && r == Step::Alive; ++t) r = stepTick(s, held, lv, p);
                if (r == Step::Dead) {
                    ++kills[g_kill];
                    killY = s.y;
                    killMode = s.mode;
                    continue;
                }
                if (r == Step::Won) {
                    // append the final layer then rebuild
                    finish(layer, i, held);
                    return res;
                }
                next.push_back({s, cellKey(s), i, held, held != cur[i].s.held});
            }
        }
        if (next.empty()) {  // every branch died: res.ok == false, bestX is set
            int best = -1, bc = 0;
            for (auto const& [idx, c] : kills)
                if (c > bc) { bc = c; best = idx; }
            res.killIdx = best;
            res.killY = killY;
            res.killMode = killMode;
            res.killX = cur.empty() ? 0.f : cur[0].s.x;
            return res;
        }

        // de-duplicate equal cells, keep a spread over (y, vy) if there are too many
        std::sort(next.begin(), next.end(), [](Node const& a, Node const& b) {
            if (a.key != b.key) return a.key < b.key;
            return a.toggled < b.toggled;  // prefer routes with fewer input changes
        });
        next.erase(std::unique(next.begin(), next.end(),
                               [](Node const& a, Node const& b) { return a.key == b.key; }),
                   next.end());
        if (next.size() > beam) {
            std::vector<Node> kept;
            kept.reserve(beam);
            double stride = static_cast<double>(next.size()) / static_cast<double>(beam);
            for (size_t k = 0; k < beam; ++k) kept.push_back(next[static_cast<size_t>(k * stride)]);
            next.swap(kept);
        }
        parents.resize(next.size());
        float bx = 0.f;
        for (size_t i = 0; i < next.size(); ++i) {
            parents[i] = static_cast<uint16_t>((next[i].parent & 0x7FFF) | (next[i].action ? 0x8000 : 0));
            bx = std::max(bx, next[i].s.x);
        }
        hist.push_back(std::move(parents));
        res.bestX = std::max(res.bestX, bx);
        if (prog) prog->frac.store(std::clamp((res.bestX - start.x) / total, 0.f, 1.f));
        cur.swap(next);
    }
}

}  // namespace gdai::sim
