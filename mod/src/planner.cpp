#include "planner.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>

#include "ai.hpp"
#include "sim.hpp"

using namespace geode::prelude;

namespace gdai::planner {

namespace {

struct RawObj {
    int id = 0;
    float x = 0, y = 0, rot = 0, sx = 1, sy = 1;
    bool fx = false, fy = false;
    std::string raw;  // original object string, so the game can build the object itself
};

struct Parsed {
    std::vector<RawObj> objs;
    sim::Level level;
    float maxX = 0.f;
};

std::unordered_map<std::string, std::shared_ptr<sim::Result>>& cache() {
    static std::unordered_map<std::string, std::shared_ptr<sim::Result>> c;
    return c;
}

std::string levelKey(GJGameLevel* l) {
    std::string name = l->m_levelName;
    return fmt::format("{}|{}|{}", l->m_levelID.value(), name, l->m_levelString.size());
}

// ---- persistence (routes survive restarts) -----------------------------------------------------
std::filesystem::path planPath(std::string const& key) {
    return Mod::get()->getSaveDir() / fmt::format("plan_{:016x}.bin", std::hash<std::string>{}(key));
}

template <class T>
void wr(std::ofstream& f, T v) { f.write(reinterpret_cast<char const*>(&v), sizeof(T)); }
template <class T>
bool rd(std::ifstream& f, T& v) { return static_cast<bool>(f.read(reinterpret_cast<char*>(&v), sizeof(T))); }

void savePlan(std::string const& key, sim::Result const& r) {
    std::ofstream f(planPath(key), std::ios::binary | std::ios::trunc);
    if (!f) return;
    wr<uint32_t>(f, 0x31504447u);
    wr<uint32_t>(f, static_cast<uint32_t>(r.events.size()));
    for (auto const& e : r.events) { wr<float>(f, e.dist); wr<uint8_t>(f, e.held ? 1 : 0); }
    wr<uint32_t>(f, static_cast<uint32_t>(r.trace.size()));
    for (auto const& t : r.trace) { wr<float>(f, t.dist); wr<float>(f, t.y); wr<float>(f, t.vy); wr<uint8_t>(f, t.mode); }
}

std::shared_ptr<sim::Result> loadPlanFile(std::string const& key) {
    std::ifstream f(planPath(key), std::ios::binary);
    if (!f) return nullptr;
    uint32_t magic = 0, n = 0;
    if (!rd(f, magic) || magic != 0x31504447u || !rd(f, n) || n > 10000000) return nullptr;
    auto r = std::make_shared<sim::Result>();
    for (uint32_t i = 0; i < n; ++i) {
        sim::Event e; uint8_t h = 0;
        if (!rd(f, e.dist) || !rd(f, h)) return nullptr;
        e.held = h != 0;
        r->events.push_back(e);
    }
    if (!rd(f, n) || n > 10000000) return nullptr;
    for (uint32_t i = 0; i < n; ++i) {
        sim::TracePoint t;
        if (!rd(f, t.dist) || !rd(f, t.y) || !rd(f, t.vy) || !rd(f, t.mode)) return nullptr;
        r->trace.push_back(t);
    }
    r->ok = true;
    return r;
}

// ---- level string parsing -------------------------------------------------------------------
std::vector<std::string_view> split(std::string_view s, char c) {
    std::vector<std::string_view> out;
    size_t a = 0;
    while (a <= s.size()) {
        size_t b = s.find(c, a);
        if (b == std::string_view::npos) b = s.size();
        out.push_back(s.substr(a, b - a));
        a = b + 1;
    }
    return out;
}

float toF(std::string_view v) { return static_cast<float>(std::atof(std::string(v).c_str())); }
int toI(std::string_view v) { return std::atoi(std::string(v).c_str()); }

void parseLevel(std::string const& data, Parsed& out) {
    auto parts = split(data, ';');
    if (parts.empty()) return;
    // header: key,value,key,value...
    {
        auto kv = split(parts[0], ',');
        for (size_t i = 0; i + 1 < kv.size(); i += 2) {
            auto k = kv[i];
            auto v = kv[i + 1];
            if (k == "kA2") out.level.startMode = static_cast<uint8_t>(std::clamp(toI(v), 0, 6));
            else if (k == "kA3") out.level.startMini = toI(v) != 0;
            else if (k == "kA11") out.level.startFlip = toI(v) != 0;
            else if (k == "kA4") {
                static constexpr uint8_t map[5] = {1, 0, 2, 3, 4};  // header: 0 normal,1 slow,2 fast,3 faster,4 fastest
                int s = toI(v);
                out.level.startSpeed = map[std::clamp(s, 0, 4)];
            }
        }
    }
    out.objs.reserve(parts.size());
    for (size_t i = 1; i < parts.size(); ++i) {
        auto kv = split(parts[i], ',');
        RawObj o;
        bool hasScaleXY = false;
        for (size_t j = 0; j + 1 < kv.size(); j += 2) {
            int k = toI(kv[j]);
            auto v = kv[j + 1];
            switch (k) {
                case 1: o.id = toI(v); break;
                case 2: o.x = toF(v); break;
                case 3: o.y = toF(v); break;
                case 4: o.fx = toI(v) != 0; break;
                case 5: o.fy = toI(v) != 0; break;
                case 6: o.rot = toF(v); break;
                case 32: if (!hasScaleXY) o.sx = o.sy = toF(v); break;
                case 128: o.sx = toF(v); hasScaleXY = true; break;
                case 129: o.sy = toF(v); hasScaleXY = true; break;
                default: break;
            }
        }
        if (o.id <= 0) continue;
        o.raw = std::string(parts[i]);
        out.maxX = std::max(out.maxX, o.x);
        out.objs.push_back(o);
    }
}

// ---- classification (uses the game's own object types / hitboxes) -----------------------------
bool classify(GameObject* o, sim::Obj& out) {
    using namespace sim;
    auto set = [&](Kind k, uint8_t sub) {
        out.kind = k;
        out.sub = sub;
        return true;
    };
    switch (o->m_objectType) {
        case GameObjectType::Solid: return set(K_SOLID, 0);
        case GameObjectType::Hazard:
        case GameObjectType::AnimatedHazard: return set(K_HAZARD, 0);
        case GameObjectType::YellowJumpRing: return set(K_ORB, OP_YELLOW);
        case GameObjectType::PinkJumpRing: return set(K_ORB, OP_PINK);
        case GameObjectType::RedJumpRing: return set(K_ORB, OP_RED);
        case GameObjectType::GravityRing: return set(K_ORB, OP_BLUE);
        case GameObjectType::GreenRing: return set(K_ORB, OP_GREEN);
        case GameObjectType::DropRing: return set(K_ORB, OP_BLACK);
        case GameObjectType::YellowJumpPad: return set(K_PAD, OP_YELLOW);
        case GameObjectType::PinkJumpPad: return set(K_PAD, OP_PINK);
        case GameObjectType::RedJumpPad: return set(K_PAD, OP_RED);
        case GameObjectType::GravityPad: return set(K_PAD, OP_BLUE);
        case GameObjectType::CubePortal: return set(K_PORTAL_MODE, CUBE);
        case GameObjectType::ShipPortal: return set(K_PORTAL_MODE, SHIP);
        case GameObjectType::BallPortal: return set(K_PORTAL_MODE, BALL);
        case GameObjectType::UfoPortal: return set(K_PORTAL_MODE, UFO);
        case GameObjectType::WavePortal: return set(K_PORTAL_MODE, WAVE);
        case GameObjectType::RobotPortal: return set(K_PORTAL_MODE, ROBOT);
        case GameObjectType::SpiderPortal: return set(K_PORTAL_MODE, SPIDER);
        case GameObjectType::NormalGravityPortal: return set(K_PORTAL_GRAV, GP_NORMAL);
        case GameObjectType::InverseGravityPortal: return set(K_PORTAL_GRAV, GP_INVERSE);
        case GameObjectType::GravityTogglePortal: return set(K_PORTAL_GRAV, GP_TOGGLE);
        case GameObjectType::RegularSizePortal: return set(K_PORTAL_SIZE, 0);
        case GameObjectType::MiniSizePortal: return set(K_PORTAL_SIZE, 1);
        case GameObjectType::Modifier:
            switch (o->m_objectID) {
                case 200: return set(K_PORTAL_SPEED, 0);
                case 201: return set(K_PORTAL_SPEED, 1);
                case 202: return set(K_PORTAL_SPEED, 2);
                case 203: return set(K_PORTAL_SPEED, 3);
                case 1334: return set(K_PORTAL_SPEED, 4);
                default: return false;
            }
        default: return false;
    }
}

bool isUnsupported(GameObject* o) {
    switch (o->m_objectType) {
        case GameObjectType::Slope:
        case GameObjectType::DashRing:
        case GameObjectType::GravityDashRing:
        case GameObjectType::CustomRing:
        case GameObjectType::SpiderOrb:
        case GameObjectType::TeleportOrb:
        case GameObjectType::SpiderPad:
        case GameObjectType::DualPortal:
        case GameObjectType::SoloPortal:
        case GameObjectType::TeleportPortal:
        case GameObjectType::SwingPortal: return true;
        default: return false;
    }
}

float g_hazW = 0.f, g_hazH = 0.f;  // first hazard box the game gave us (diagnostics)

bool buildObject(RawObj const& r, sim::Obj& out, bool& unsupported) {
    unsupported = false;
    // objectFromString is what the game itself uses to load a level: it sets the object's type, hitbox,
    // rotation, flips and scale. createWithKey alone leaves every object as a plain solid block.
    GameObject* o = GameObject::objectFromString(r.raw, false);
    if (!o) {
        o = GameObject::createWithKey(r.id);
        if (!o) return false;
        o->setPosition({r.x, r.y});
        o->setRotation(r.rot);
        o->setScaleX(r.sx);
        o->setScaleY(r.sy);
        if (r.fx) o->setFlipX(true);
        if (r.fy) o->setFlipY(true);
    }
    if (isUnsupported(o)) {
        unsupported = true;
        return false;
    }
    if (!classify(o, out)) return false;

    CCRect rc = o->getObjectRect();
    float w = std::max(1.f, rc.size.width), h = std::max(1.f, rc.size.height);
    bool world = std::fabs(rc.getMidX() - r.x) < 3.f && std::fabs(rc.getMidY() - r.y) < 3.f;
    float cx = r.x, cy = r.y;
    if (!world) {
        // rect is local: apply the 90 degree swap ourselves
        float rot = std::fmod(std::fabs(r.rot), 180.f);
        if (std::fabs(rot - 90.f) < 1.f) std::swap(w, h);
    }
    if (out.kind == sim::K_HAZARD) {
        g_hazW = w;
        g_hazH = h;
        // If the game hands us a sprite-sized box for a spike (about one block), use the much smaller real
        // hit area (roughly 6 x 12 for a normal spike) instead of treating the whole block as deadly.
        if (w >= 24.f && w <= 36.f && h >= 24.f && h <= 36.f) {
            w *= 0.25f;
            h *= 0.45f;
        }
    }
    out.x0 = cx - w / 2;
    out.x1 = cx + w / 2;
    out.y0 = cy - h / 2;
    out.y1 = cy + h / 2;
    return true;
}

// ---- overlay + job ----------------------------------------------------------------------------
class PlanOverlay : public CCNode {
public:
    enum class Stage { Build, Solve, Done, Failed };

    static PlanOverlay* create(GJGameLevel* level, std::function<void(bool)> done) {
        auto* p = new PlanOverlay();
        if (p && p->init(level, std::move(done))) {
            p->autorelease();
            return p;
        }
        delete p;
        return nullptr;
    }

    ~PlanOverlay() override {
        m_prog.cancel = true;
        if (m_thread.joinable()) m_thread.join();
    }

private:
    GJGameLevel* m_level = nullptr;
    std::function<void(bool)> m_done;
    Stage m_stage = Stage::Build;
    Parsed m_parsed;
    size_t m_cursor = 0;
    int m_unsupported = 0;
    std::string m_key;

    sim::Progress m_prog;
    std::thread m_thread;
    std::atomic<bool> m_solved{false};
    std::atomic<int> m_attempt{1};
    std::atomic<float> m_bestPct{0.f};
    int m_counts[3] = {0, 0, 0};  // solid, hazard, other (diagnostics)
    std::shared_ptr<sim::Result> m_result = std::make_shared<sim::Result>();

    CCLabelBMFont* m_label = nullptr;
    CCLayerColor* m_bar = nullptr;
    float m_closeIn = -1.f;
    bool m_success = false;

    bool init(GJGameLevel* level, std::function<void(bool)> done) {
        if (!CCNode::init()) return false;
        m_level = level;
        m_done = std::move(done);
        m_key = levelKey(level);

        auto win = CCDirector::get()->getWinSize();
        auto* bg = CCLayerColor::create({0, 0, 0, 190}, 280.f, 54.f);
        bg->setPosition({win.width / 2 - 140.f, win.height / 2 - 27.f});
        this->addChild(bg);
        auto* track = CCLayerColor::create({60, 60, 60, 255}, 250.f, 8.f);
        track->setPosition({win.width / 2 - 125.f, win.height / 2 - 17.f});
        this->addChild(track);
        m_bar = CCLayerColor::create({110, 230, 130, 255}, 1.f, 8.f);
        m_bar->setPosition(track->getPosition());
        this->addChild(m_bar, 1);
        m_label = CCLabelBMFont::create("Reading level...", "bigFont.fnt");
        m_label->setScale(0.45f);
        m_label->setPosition({win.width / 2, win.height / 2 + 10.f});
        this->addChild(m_label, 2);
        this->setZOrder(500);

        std::string data = level->m_levelString;
        if (data.empty()) {
            fail("level data not downloaded yet");
            return true;
        }
        if (data.rfind("kS", 0) != 0) {
            std::string dec = ZipUtils::decompressString(data, false, 0);
            data = std::move(dec);
        }
        if (data.empty()) {
            fail("could not read level data");
            return true;
        }
        parseLevel(data, m_parsed);
        if (m_parsed.objs.empty()) {
            fail("level is empty");
            return true;
        }
        m_parsed.level.objs.reserve(m_parsed.objs.size() / 2);
        this->scheduleUpdate();
        return true;
    }

    void setBar(float f) { m_bar->changeWidth(std::max(1.f, 250.f * std::clamp(f, 0.f, 1.f))); }

    void fail(std::string const& why) {
        m_stage = Stage::Failed;
        m_label->setString(("AI Path: " + why).c_str());
        m_label->limitLabelWidth(270.f, 0.45f, 0.1f);
        m_closeIn = 12.0f;
        m_success = false;
        this->scheduleUpdate();
    }

    void update(float dt) override {
        switch (m_stage) {
            case Stage::Build: {
                size_t end = std::min(m_parsed.objs.size(), m_cursor + 500);
                for (; m_cursor < end; ++m_cursor) {
                    sim::Obj so;
                    bool unsup = false;
                    if (buildObject(m_parsed.objs[m_cursor], so, unsup)) {
                        m_parsed.level.objs.push_back(so);
                        ++m_counts[so.kind == sim::K_SOLID ? 0 : so.kind == sim::K_HAZARD ? 1 : 2];
                    }
                    else if (unsup) ++m_unsupported;
                }
                float f = static_cast<float>(m_cursor) / static_cast<float>(m_parsed.objs.size());
                setBar(f);
                m_label->setString(fmt::format("Reading level... {}%", static_cast<int>(f * 100)).c_str());
                if (m_cursor >= m_parsed.objs.size()) {
                    auto& lv = m_parsed.level;
                    lv.skipped = m_unsupported;
                    log::info("AI Path: built {} objects: {} solid, {} hazard, {} other (of {} in level), raw hazard box {:.0f}x{:.0f}",
                              lv.objs.size(), m_counts[0], m_counts[1], m_counts[2], m_parsed.objs.size(), g_hazW, g_hazH);
                    lv.endX = m_parsed.maxX;
                    lv.finalize();
                    lv.endX = std::max(lv.endX, m_parsed.maxX);
                    sim::Params p;
                    auto* mod = Mod::get();
                    p.beam = static_cast<int>(mod->getSettingValue<int64_t>("beam-width"));
                    p.chunk = static_cast<int>(mod->getSettingValue<int64_t>("chunk-ticks"));
                    p.hazardMargin = static_cast<float>(mod->getSettingValue<double>("hazard-margin"));
                    m_stage = Stage::Solve;
                    m_thread = std::thread([this, p]() {
                        auto const& lv = m_parsed.level;
                        float const total = std::max(1.f, lv.endX - lv.startX);
                        float best = 0.f;
                        // Keep going until a route is found (or the player leaves the page). Every attempt
                        // relaxes / varies the model: wider search, smaller safety margin, finer inputs.
                        for (int i = 0; !m_prog.cancel; ++i) {
                            sim::Params q = p;
                            if (i > 0) q.hazardMargin = std::max(-8.f, p.hazardMargin - 1.5f * static_cast<float>(i));
                            q.chunk = i < 2 ? p.chunk : std::max(1, p.chunk - 1 - (i % 3));
                            q.beam = std::min(8000, p.beam << std::min(i, 3));
                            // keep the history (layers x beam x 2 bytes) under ~300 MB
                            double ticks = total / (311.58 / 240.0);
                            double layers = std::max(1.0, ticks / q.chunk);
                            int cap = static_cast<int>(std::max(100.0, 150e6 / layers));
                            q.beam = std::min(q.beam, cap);
                            m_attempt = i + 1;
                            m_prog.frac = 0.f;
                            sim::Result r = sim::solve(lv, q, &m_prog);
                            best = std::max(best, r.bestX);
                            m_bestPct = 100.f * (best - lv.startX) / total;
                            if (r.ok) {
                                r.bestX = best;
                                *m_result = std::move(r);
                                break;
                            }
                            if (i == 0) {
                                *m_result = r;  // keep the first failure's diagnostics for the log
                                log::warn("AI Path: attempt 1 failed at {:.0f}% (killIdx {} mode {} y{:.0f})",
                                          m_bestPct.load(), r.killIdx, static_cast<int>(r.killMode), r.killY);
                            }
                        }
                        m_solved = true;
                    });
                }
                break;
            }
            case Stage::Solve: {
                float f = m_prog.frac.load();
                setBar(f);
                m_label->setString(fmt::format("Calculating route... {}%  attempt {} (best {:.0f}%)", static_cast<int>(f * 100), m_attempt.load(), m_bestPct.load()).c_str());
                if (m_solved) {
                    m_thread.join();
                    if (m_result->ok) {
                        m_stage = Stage::Done;
                        setBar(1.f);
                        std::string extra = m_unsupported ? fmt::format(" ({} unsupported objects ignored)", m_unsupported) : "";
                        m_label->setString(("Route ready - press Play Path" + extra).c_str());
                        m_label->limitLabelWidth(260.f, 0.45f, 0.1f);
                        cache()[m_key] = m_result;
                        savePlan(m_key, *m_result);
                        m_success = true;
                        m_closeIn = 1.5f;
                    } else {
                        float pct = 100.f * (m_result->bestX - m_parsed.level.startX) /
                                    std::max(1.f, m_parsed.level.endX - m_parsed.level.startX);
                        std::string killer = "?";
                        if (m_result->killIdx >= 0 && m_result->killIdx < static_cast<int>(m_parsed.level.objs.size())) {
                            auto const& o = m_parsed.level.objs[static_cast<size_t>(m_result->killIdx)];
                            killer = fmt::format("{} x{:.0f} y{:.0f} {:.0f}x{:.0f}", o.kind == sim::K_HAZARD ? "hazard" : "block",
                                                 o.x0, o.y0, o.x1 - o.x0, o.y1 - o.y0);
                        }
                        std::string report = fmt::format(
                            "no route: {:.0f}%, mode {}, player y{:.0f}, killed by {}, start x{:.0f} mode {}, {} objs ({} solid {} hazard), {} unsupported, raw hazard {:.0f}x{:.0f}",
                            pct, static_cast<int>(m_result->killMode), m_result->killY, killer, m_parsed.level.startX,
                            static_cast<int>(m_parsed.level.startMode), m_parsed.level.objs.size(), m_counts[0], m_counts[1], m_unsupported, g_hazW, g_hazH);
                        log::warn("AI Path: {}", report);
                        fail(fmt::format("no route found ({:.0f}%)", pct));
                        m_closeIn = 2.0f;
                        FLAlertLayer::create("AI Path: no route", report, "OK")->show();
                    }
                }
                break;
            }
            case Stage::Done:
            case Stage::Failed: break;
        }
        if (m_closeIn >= 0.f) {
            m_closeIn -= dt;
            if (m_closeIn < 0.f) {
                this->unscheduleUpdate();
                auto cb = std::move(m_done);
                bool ok = m_success;
                this->removeFromParent();  // `this` may be destroyed here
                if (cb) cb(ok);
            }
        }
    }
};

}  // namespace

void run(CCNode* parent, GJGameLevel* level, std::function<void(bool)> done) {
    if (!parent || !level) return;
    if (parent->getChildByID("ai-plan-overlay"_spr)) return;  // already calculating
    auto* ov = PlanOverlay::create(level, std::move(done));
    if (!ov) return;
    ov->setID("ai-plan-overlay"_spr);
    parent->addChild(ov, 500);
}

bool play(GJGameLevel* level) {
    if (!level) return false;
    std::string key = levelKey(level);
    auto it = cache().find(key);
    std::shared_ptr<sim::Result> plan = it != cache().end() ? it->second : nullptr;
    if (!plan) {
        plan = loadPlanFile(key);
        if (plan) cache()[key] = plan;
    }
    if (!plan || !plan->ok) return false;
    ai::arm(plan);
    return true;
}

}  // namespace gdai::planner
