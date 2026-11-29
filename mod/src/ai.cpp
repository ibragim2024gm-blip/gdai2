#include "ai.hpp"

#include <cmath>

using namespace geode::prelude;

namespace gdai::ai {

namespace {

struct State {
    std::shared_ptr<sim::Result> pending;  // armed by the menu
    std::shared_ptr<sim::Result> plan;     // currently replayed
    bool active = false;
    bool injecting = false;
    bool held = false;
    size_t nextEvent = 0;
    size_t nextTrace = 0;
    float x0 = 0.f;
    float yOffset = 0.f;
    bool yOffsetKnown = false;
    bool diverged = false;
    int attempts = 0;
};

State g;

bool settingBool(char const* name) { return Mod::get()->getSettingValue<bool>(name); }

void setJump(GJBaseGameLayer* gl, bool want) {
    if (want == g.held) return;
    g.injecting = true;
    gl->handleButton(want, static_cast<int>(PlayerButton::Jump), true);
    g.injecting = false;
    g.held = want;
}

void rewind(PlayLayer* pl) {
    g.nextEvent = 0;
    g.nextTrace = 0;
    g.held = false;
    g.diverged = false;
    g.yOffsetKnown = false;
    if (pl && pl->m_player1) g.x0 = pl->m_player1->getPositionX();
}

}  // namespace

void arm(std::shared_ptr<sim::Result> plan) { g.pending = std::move(plan); }

bool controlling() { return g.active; }
bool injecting() { return g.injecting; }

void onPlayLayerInit(PlayLayer* pl) {
    auto plan = std::move(g.pending);
    g = State{};
    g.plan = std::move(plan);
    if (!g.plan) return;
    g.active = true;
    if (Mod::get()->getSettingValue<bool>("safe-mode")) pl->m_isTestMode = true;  // nothing is saved / submitted
    rewind(pl);
    Notification::create("AI Path: replaying the calculated route", NotificationIcon::Info)->show();
}

void onPlayLayerQuit(PlayLayer*) {
    g.active = false;
    g.plan.reset();
}

void afterReset(PlayLayer* pl) {
    if (!g.active) return;
    ++g.attempts;
    rewind(pl);
}

void onDeath(PlayLayer* pl) {
    if (!g.active || !pl || !pl->m_player1) return;
    float dist = pl->m_player1->getPositionX() - g.x0;
    log::warn("AI Path: died at distance {:.1f} (attempt {}), real y={:.1f}", dist, g.attempts + 1,
              pl->m_player1->getPositionY());
}

void onComplete() {
    if (!g.active) return;
    g.active = false;
    log::info("AI Path: level completed by the calculated route");
}

void beforeTick(GJBaseGameLayer* gl) {
    if (!g.active || !g.plan || !gl || !gl->m_player1) return;
    auto* pl = PlayLayer::get();
    if (!pl || static_cast<GJBaseGameLayer*>(pl) != gl) return;
    auto* p1 = gl->m_player1;
    float dist = p1->getPositionX() - g.x0;
    auto const& ev = g.plan->events;
    while (g.nextEvent < ev.size() && dist >= ev[g.nextEvent].dist - 0.35f) {
        setJump(gl, ev[g.nextEvent].held);
        ++g.nextEvent;
    }
    // calibration: compare the real player with what the simulator predicted
    auto const& tr = g.plan->trace;
    while (g.nextTrace < tr.size() && dist >= tr[g.nextTrace].dist) {
        auto const& t = tr[g.nextTrace];
        float y = p1->getPositionY();
        if (!g.yOffsetKnown) {
            g.yOffset = y - t.y;
            g.yOffsetKnown = true;
        } else if (!g.diverged && std::fabs((y - g.yOffset) - t.y) > 6.f) {
            g.diverged = true;
            log::warn("AI Path: model diverged at distance {:.1f}: real y={:.1f} sim y={:.1f} (mode {})", dist,
                      y - g.yOffset, t.y, static_cast<int>(t.mode));
            if (settingBool("debug-log")) {
                Notification::create(fmt::format("AI Path: physics model off at {:.0f}", dist),
                                     NotificationIcon::Warning)->show();
            }
        }
        ++g.nextTrace;
    }
}

}  // namespace gdai::ai
