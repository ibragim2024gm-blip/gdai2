#include "ai.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <deque>
#include <string>
#include <string_view>
#include <unordered_map>

#include "bridge.hpp"
#include "protocol.hpp"

using namespace geode::prelude;

namespace gdai::ai {

namespace {

using Clock = std::chrono::steady_clock;

struct Snap {
    CheckpointObject* obj = nullptr;  // retained
    uint32_t tick = 0;
    bool held = false;
};

struct CachedObj {
    GameObject* obj;
    float x;
    uint8_t type;
    uint16_t id;
};

struct Overlay {
    CCNode* root = nullptr;
    CCLabelBMFont* label = nullptr;
    CCLayerColor* bar = nullptr;
    std::string text;
    int pct = -1;
    bool visible = false;
    Clock::time_point showUntil{};
};

struct State {
    bool armed = false;
    bool editor = false;
    GJGameLevel* level = nullptr;

    bool active = false;
    bool injecting = false;
    uint8_t phase = PH_IDLE;

    uint32_t tick = 0;
    uint32_t attempt = 0;
    uint32_t nextDecision = 0;
    bool held = false;
    uint8_t reason = R_START;
    uint8_t status = ST_OK;
    uint64_t lastSig = 0;

    bool resetPending = false;
    bool deathHandled = false;
    bool completeHandled = false;
    int32_t pendingLoad = -1;

    float progress = 0.f;   // percent
    float speed = 1.f;      // requested by the bot
    float appliedSpeed = 1.f;

    std::unordered_map<int32_t, Snap> snaps;
    std::deque<int32_t> snapOrder;

    std::vector<CachedObj> cache;
    bool cacheBuilt = false;
    std::vector<ObjRecord> scratch;

    Overlay ov;
};

State g;

// ---------------------------------------------------------------------------------------
int64_t settingInt(char const* name) { return Mod::get()->getSettingValue<int64_t>(name); }
bool settingBool(char const* name) { return Mod::get()->getSettingValue<bool>(name); }

void setSpeed(float s) {
    s = std::clamp(s, 0.05f, 100.f);
    if (std::fabs(s - g.appliedSpeed) > 1e-3f) {
        CCDirector::get()->getScheduler()->setTimeScale(s);
        g.appliedSpeed = s;
    }
}

uint8_t modeOf(PlayerObject* p) {
    if (p->m_isShip) return MODE_SHIP;
    if (p->m_isBird) return MODE_UFO;
    if (p->m_isBall) return MODE_BALL;
    if (p->m_isDart) return MODE_WAVE;
    if (p->m_isRobot) return MODE_ROBOT;
    if (p->m_isSpider) return MODE_SPIDER;
    if (p->m_isSwing) return MODE_SWING;
    return MODE_CUBE;
}

uint8_t flagsOf(GJBaseGameLayer* gl, PlayerObject* p) {
    uint8_t f = 0;
    if (p->m_isUpsideDown) f |= F_UPSIDE;
    if (p->m_isOnGround) f |= F_GROUND;
    if (p->m_vehicleSize < 0.99f) f |= F_MINI;
    if (gl->m_gameState.m_isDualMode) f |= F_DUAL;
    if (p->m_isDashing) f |= F_DASH;
    if (gl->m_isPlatformer) f |= F_PLATFORMER;
    return f;
}

// Anything that changes how the controls behave forces an immediate decision.
uint64_t eventSignature(GJBaseGameLayer* gl, PlayerObject* p) {
    uint64_t s = modeOf(p);
    s = s * 31 + (p->m_isUpsideDown ? 1 : 0);
    s = s * 131 + static_cast<uint64_t>(std::lround(p->m_vehicleSize * 100.f));
    s = s * 131 + static_cast<uint64_t>(std::lround(p->m_playerSpeed * 100.f));
    s = s * 31 + (gl->m_gameState.m_isDualMode ? 1 : 0);
    return s;
}

// ---- object classification & cache -----------------------------------------------------
bool classify(GameObject* o, uint8_t& t) {
    switch (o->m_objectType) {
        case GameObjectType::Solid: t = OT_SOLID; return true;
        case GameObjectType::Hazard:
        case GameObjectType::AnimatedHazard: t = OT_HAZARD; return true;
        case GameObjectType::Slope: t = OT_SLOPE; return true;
        case GameObjectType::YellowJumpRing:
        case GameObjectType::PinkJumpRing:
        case GameObjectType::GravityRing:
        case GameObjectType::GreenRing:
        case GameObjectType::RedJumpRing:
        case GameObjectType::CustomRing:
        case GameObjectType::DashRing:
        case GameObjectType::GravityDashRing:
        case GameObjectType::DropRing:
        case GameObjectType::SpiderOrb:
        case GameObjectType::TeleportOrb: t = OT_ORB; return true;
        case GameObjectType::YellowJumpPad:
        case GameObjectType::PinkJumpPad:
        case GameObjectType::GravityPad:
        case GameObjectType::RedJumpPad:
        case GameObjectType::SpiderPad: t = OT_PAD; return true;
        case GameObjectType::ShipPortal:
        case GameObjectType::CubePortal:
        case GameObjectType::BallPortal:
        case GameObjectType::UfoPortal:
        case GameObjectType::WavePortal:
        case GameObjectType::RobotPortal:
        case GameObjectType::SpiderPortal:
        case GameObjectType::SwingPortal: t = OT_PORTAL_MODE; return true;
        case GameObjectType::InverseGravityPortal:
        case GameObjectType::NormalGravityPortal:
        case GameObjectType::GravityTogglePortal: t = OT_PORTAL_GRAV; return true;
        case GameObjectType::RegularSizePortal:
        case GameObjectType::MiniSizePortal: t = OT_PORTAL_SIZE; return true;
        case GameObjectType::InverseMirrorPortal:
        case GameObjectType::NormalMirrorPortal:
        case GameObjectType::DualPortal:
        case GameObjectType::SoloPortal:
        case GameObjectType::TeleportPortal: t = OT_PORTAL_OTHER; return true;
        case GameObjectType::Modifier: {
            int id = o->m_objectID;  // speed portals are "modifier" objects
            if (id == 200 || id == 201 || id == 202 || id == 203 || id == 1334) {
                t = OT_PORTAL_SPEED;
                return true;
            }
            return false;
        }
        default: return false;
    }
}

void buildCache(PlayLayer* pl) {
    g.cache.clear();
    if (pl->m_objects) {
        for (auto* o : CCArrayExt<GameObject*>(pl->m_objects)) {
            uint8_t t;
            if (!o || !classify(o, t)) continue;
            g.cache.push_back({o, o->getPositionX(), t,
                               static_cast<uint16_t>(std::min(65535, std::max(0, static_cast<int>(o->m_objectID))))});
        }
    }
    std::sort(g.cache.begin(), g.cache.end(), [](CachedObj const& a, CachedObj const& b) { return a.x < b.x; });
    g.cacheBuilt = true;
}

constexpr float kBehind = 120.f;   // units behind the player that are still reported
constexpr float kAhead = 480.f;    // 16 blocks ahead
constexpr float kMargin = 90.f;    // objects are indexed by their centre

void collectObjects(PlayerObject* p1, std::vector<ObjRecord>& out) {
    out.clear();
    float px = p1->getPositionX(), py = p1->getPositionY();
    auto lo = std::lower_bound(g.cache.begin(), g.cache.end(), px - kBehind - kMargin,
                               [](CachedObj const& c, float v) { return c.x < v; });
    auto hi = std::upper_bound(lo, g.cache.end(), px + kAhead + kMargin,
                               [](float v, CachedObj const& c) { return v < c.x; });
    for (auto it = lo; it != hi; ++it) {
        CCRect const& r = it->obj->getObjectRect();
        float x0 = r.origin.x - px, x1 = r.origin.x + r.size.width - px;
        if (x1 < -kBehind || x0 > kAhead) continue;
        ObjRecord rec;
        rec.x0 = x0;
        rec.x1 = x1;
        rec.y0 = r.origin.y - py;
        rec.y1 = r.origin.y + r.size.height - py;
        rec.id = it->id;
        rec.type = it->type;
        float rot = std::fabs(std::fmod(it->obj->getRotation(), 90.f));
        rec.flags = (rot > 0.5f && rot < 89.5f) ? 1 : 0;
        out.push_back(rec);
    }
    size_t cap = static_cast<size_t>(std::max<int64_t>(50, settingInt("max-objects")));
    if (out.size() > cap) {  // keep the closest ones, objects behind count triple
        auto dist = [](ObjRecord const& a) { return a.x0 > 0 ? a.x0 : -a.x1 * 3.f; };
        std::nth_element(out.begin(), out.begin() + cap, out.end(),
                         [&](ObjRecord const& a, ObjRecord const& b) { return dist(a) < dist(b); });
        out.resize(cap);
    }
    std::sort(out.begin(), out.end(), [](ObjRecord const& a, ObjRecord const& b) { return a.x0 < b.x0; });
}

// ---- snapshots (the game's own checkpoint system) --------------------------------------
void freeSnap(int32_t id) {
    auto it = g.snaps.find(id);
    if (it == g.snaps.end()) return;
    if (it->second.obj) it->second.obj->release();
    g.snaps.erase(it);
    g.snapOrder.erase(std::remove(g.snapOrder.begin(), g.snapOrder.end(), id), g.snapOrder.end());
}

void clearSnaps() {
    for (auto& [id, s] : g.snaps)
        if (s.obj) s.obj->release();
    g.snaps.clear();
    g.snapOrder.clear();
}

void saveSnap(PlayLayer* pl, int32_t id) {
    size_t budget = static_cast<size_t>(std::max<int64_t>(0, settingInt("max-snapshots")));
    if (budget == 0) {
        g.status = ST_NO_CP;
        return;
    }
    CheckpointObject* cp = pl->createCheckpoint();
    if (!cp) {
        g.status = ST_CP_FAILED;
        return;
    }
    cp->retain();
    freeSnap(id);
    g.snaps[id] = Snap{cp, g.tick, g.held};
    g.snapOrder.push_back(id);
    while (g.snapOrder.size() > budget) freeSnap(g.snapOrder.front());  // LRU-ish: oldest first
}

// ---- input -----------------------------------------------------------------------------
void setJump(GJBaseGameLayer* gl, bool want) {
    if (want == g.held) return;
    g.injecting = true;
    gl->handleButton(want, static_cast<int>(PlayerButton::Jump), true);
    g.injecting = false;
    g.held = want;
}

// ---- overlay ---------------------------------------------------------------------------
void makeOverlay(PlayLayer* pl) {
    auto& o = g.ov;
    o = Overlay{};
    if (!pl->m_uiLayer) return;
    o.root = CCNode::create();
    o.root->setPosition({10.f, 10.f});
    o.root->setZOrder(9999);
    auto bg = CCLayerColor::create({0, 0, 0, 150}, 130.f, 9.f);
    o.bar = CCLayerColor::create({110, 230, 130, 255}, 0.f, 5.f);
    o.bar->setPosition({2.f, 2.f});
    o.label = CCLabelBMFont::create("", "bigFont.fnt");
    o.label->setScale(0.42f);
    o.label->setAnchorPoint({0.f, 0.f});
    o.label->setPosition({0.f, 12.f});
    o.root->addChild(bg);
    o.root->addChild(o.bar, 1);
    o.root->addChild(o.label);
    o.root->setVisible(false);
    pl->m_uiLayer->addChild(o.root);  // non-interactive: plain CCNode tree, no touch handlers
}

void showOverlay(std::string const& text, float frac, bool bar, double holdSeconds) {
    auto& o = g.ov;
    if (!o.root) return;
    int pct = static_cast<int>(std::lround(std::clamp(frac, 0.f, 1.f) * 100.f));
    std::string shown = bar && g.phase == PH_SEARCH ? text + " " + std::to_string(pct) + "%" : text;
    if (shown != o.text) {
        o.text = shown;
        o.label->setString(shown.c_str());
    }
    if (pct != o.pct) {
        o.pct = pct;
        o.bar->changeWidth(bar ? 126.f * std::clamp(frac, 0.f, 1.f) : 0.f);
    }
    o.bar->setVisible(bar);
    o.root->setVisible(true);
    o.visible = true;
    o.showUntil = Clock::now() + std::chrono::milliseconds(static_cast<int>(holdSeconds * 1000));
}

void updateOverlay() {
    switch (g.phase) {
        case PH_SEARCH: showOverlay("Calculating route...", g.progress / 100.f, true, 1e6); break;
        case PH_DONE: showOverlay("Done!", 1.f, true, 1.6); break;
        case PH_FAILED: showOverlay("No route found", 0.f, false, 4.0); break;
        default: break;  // PLAY / IDLE: let the hold timer fade it out
    }
}

void tickOverlay() {
    auto& o = g.ov;
    if (o.root && o.visible && g.phase != PH_SEARCH && Clock::now() > o.showUntil) {
        o.root->setVisible(false);
        o.visible = false;
    }
}

// ---- bot exchange ----------------------------------------------------------------------
void releaseControl(GJBaseGameLayer* gl) {
    if (gl) setJump(gl, false);
    setSpeed(1.f);
}

void abortSession(GJBaseGameLayer* gl, char const* why) {
    log::warn("AI session aborted: {}", why);
    g.phase = PH_IDLE;
    releaseControl(gl);
    clearSnaps();
    g.resetPending = false;
    Notification::create(fmt::format("AI Path: {}", why), NotificationIcon::Warning)->show();
}

bool exchange(std::vector<uint8_t> const& frame, Reply& out) {
    if (!bridge::send(frame)) return false;
    int timeout = static_cast<int>(settingInt("reply-timeout"));
    uint8_t type = 0;
    std::vector<uint8_t> payload;
    for (int i = 0; i < 4; ++i) {
        if (!bridge::recvFrame(type, payload, timeout)) return false;
        if (type == MSG_REPLY) return parseReply(payload, out);
    }
    return false;
}

void applyCommon(Reply const& r) {
    g.phase = r.phase;
    g.progress = r.progress / 100.f;
    g.speed = r.speed;
    setSpeed(r.speed);
    if (r.cmd & CMD_FREE) freeSnap(r.freeId);
    updateOverlay();
}

void scheduleReset(int32_t cpId) {
    g.resetPending = true;
    g.pendingLoad = cpId;
    queueInMainThread([] {
        if (!g.active) return;
        if (auto pl = PlayLayer::get()) pl->resetLevel();  // lands in afterReset()
    });
}

std::vector<uint8_t> stateFrame(PlayLayer* pl, uint8_t why) {
    auto gl = static_cast<GJBaseGameLayer*>(pl);
    PlayerObject* p1 = gl->m_player1;
    PlayerObject* p2 = gl->m_player2;
    bool dual = gl->m_gameState.m_isDualMode && p2;
    collectObjects(p1, g.scratch);

    CCRect const& hb = p1->getObjectRect();
    uint8_t f1 = flagsOf(gl, p1);
    if (g.held) f1 |= F_HELD;

    Writer w;
    w.put<uint32_t>(g.tick);
    w.put<uint32_t>(g.attempt);
    w.put<float>(p1->getPositionX());
    w.put<float>(p1->getPositionY());
    w.put<float>(static_cast<float>(p1->m_yVelocity));
    w.put<float>(p1->m_playerSpeed);
    w.put<float>(p1->m_vehicleSize);
    w.put<float>(pl->getCurrentPercent());
    w.put<float>(hb.size.width);
    w.put<float>(hb.size.height);
    w.put<uint8_t>(modeOf(p1));
    w.put<uint8_t>(f1);
    w.put<uint8_t>(why);
    w.put<uint8_t>(g.status);
    w.put<float>(dual ? p2->getPositionY() : 0.f);
    w.put<float>(dual ? static_cast<float>(p2->m_yVelocity) : 0.f);
    w.put<float>(dual ? p2->getPositionX() : 0.f);
    w.put<uint8_t>(dual ? modeOf(p2) : 0);
    w.put<uint8_t>(dual ? flagsOf(gl, p2) : 0);
    w.put<uint16_t>(static_cast<uint16_t>(g.scratch.size()));
    w.bytes(g.scratch.data(), g.scratch.size() * sizeof(ObjRecord));
    return makeFrame(MSG_STATE, w.buf);
}

uint64_t fnv1a(std::string_view s) {
    uint64_t h = 1469598103934665603ull;
    for (unsigned char c : s) {
        h ^= c;
        h *= 1099511628211ull;
    }
    return h;
}

void sendLevel(PlayLayer* pl) {
    GJGameLevel* lv = g.level ? g.level : pl->m_level;
    std::string name = lv ? std::string(lv->m_levelName.c_str()) : std::string("unknown");
    std::string_view str = lv ? std::string_view(lv->m_levelString.c_str(), lv->m_levelString.size()) : std::string_view();
    Writer w;
    w.put<uint32_t>(kVersion);
    w.put<int32_t>(lv ? static_cast<int32_t>(lv->m_levelID.value()) : 0);
    w.put<uint64_t>(str.empty() ? 0 : fnv1a(str));
    w.put<uint8_t>(g.editor ? 1 : 0);
    w.put<uint8_t>(static_cast<GJBaseGameLayer*>(pl)->m_isPlatformer ? 1 : 0);
    w.put<uint16_t>(static_cast<uint16_t>(std::min<size_t>(255, name.size())));
    w.put<uint32_t>(kTps);
    w.put<float>(pl->m_levelLength);
    w.bytes(name.data(), std::min<size_t>(255, name.size()));
    bridge::send(makeFrame(MSG_LEVEL, w.buf));
}

}  // namespace

// ======================================================================================
//  public API
// ======================================================================================
void arm(GJGameLevel* level, bool editorLevel) {
    g.armed = true;
    g.editor = editorLevel;
    g.level = level;
}

bool controlling() {
    return g.active && (g.phase == PH_SEARCH || g.phase == PH_PLAY || g.phase == PH_DONE);
}

bool injecting() { return g.injecting; }

void onPlayLayerInit(PlayLayer* pl) {
    clearSnaps();
    g.cache.clear();
    g.cacheBuilt = false;
    g.active = false;
    if (!g.armed) return;
    g.armed = false;  // one level entry per button press

    if (!bridge::connected()) {
        Notification::create("AI Path: start gd_bot.py first (no bot connected)", NotificationIcon::Error)->show();
        return;
    }
    g.active = true;
    g.phase = PH_SEARCH;
    g.tick = 0;
    g.attempt = 0;
    g.nextDecision = 0;
    g.held = false;
    g.reason = R_START;
    g.status = ST_OK;
    g.lastSig = 0;
    g.resetPending = g.deathHandled = g.completeHandled = false;
    g.pendingLoad = -1;
    g.progress = 0.f;
    g.speed = 1.f;

    if (settingBool("safe-mode")) pl->m_isTestMode = true;  // nothing is submitted / saved
    makeOverlay(pl);
    sendLevel(pl);

    if (static_cast<GJBaseGameLayer*>(pl)->m_isPlatformer) {
        g.phase = PH_FAILED;
        showOverlay("Platformer: unsupported", 0.f, false, 5.0);
        g.active = true;  // stays "active" only to keep the overlay alive; controlling() is false
    }
}

void onPlayLayerQuit(PlayLayer*) {
    if (g.active) bridge::send(makeFrame(MSG_BYE, {}));
    g.active = false;
    g.armed = false;
    g.phase = PH_IDLE;
    clearSnaps();
    g.cache.clear();
    g.cacheBuilt = false;
    g.ov = Overlay{};
    setSpeed(1.f);
}

void onEndLevelLayer() {
    if (!g.active) return;
    g.phase = PH_IDLE;
    setSpeed(1.f);
}

void beforeTick(GJBaseGameLayer* gl) {
    if (!g.active) return;
    auto pl = PlayLayer::get();
    if (!pl || static_cast<GJBaseGameLayer*>(pl) != gl) return;
    if (!controlling() || g.resetPending) return;
    PlayerObject* p1 = gl->m_player1;
    if (!p1 || p1->m_isDead) return;

    uint64_t sig = eventSignature(gl, p1);
    bool event = g.reason == R_PERIODIC && g.tick > 0 && sig != g.lastSig;
    bool due = g.tick >= g.nextDecision || event || g.reason == R_START || g.reason == R_LOAD;
    if (!due) return;
    if (!g.cacheBuilt) buildCache(pl);

    uint8_t why = event ? static_cast<uint8_t>(R_EVENT) : g.reason;
    Reply r;
    if (!exchange(stateFrame(pl, why), r)) {
        abortSession(gl, "lost connection to the bot");
        return;
    }
    applyCommon(r);
    g.status = ST_OK;

    if (!controlling()) {  // bot finished / gave up: hand the controls back
        releaseControl(gl);
        return;
    }
    if (r.cmd & (CMD_LOAD | CMD_RESTART)) {
        scheduleReset((r.cmd & CMD_LOAD) ? r.cpId : -1);
        return;
    }
    if (r.cmd & CMD_SAVE) saveSnap(pl, r.cpId);  // before this tick's input and physics

    setJump(gl, r.jump);
    g.nextDecision = g.tick + std::max<uint16_t>(1, r.interval);
    g.reason = R_PERIODIC;
    g.lastSig = sig;
}

void afterTick(GJBaseGameLayer* gl) {
    if (!g.active) return;
    auto pl = PlayLayer::get();
    if (!pl || static_cast<GJBaseGameLayer*>(pl) != gl) return;
    tickOverlay();
    if (!controlling() || g.resetPending) return;
    if (gl->m_player1 && gl->m_player1->m_isDead) return;
    ++g.tick;  // the tick counter names the tick that is about to be processed
}

void onDeath(PlayLayer* pl, PlayerObject*, GameObject* killer) {
    if (!controlling() || g.deathHandled || g.resetPending) return;
    g.deathHandled = true;
    auto gl = static_cast<GJBaseGameLayer*>(pl);
    PlayerObject* p1 = gl->m_player1;

    uint8_t ktype = OT_OTHER;
    uint16_t kid = 0;
    if (killer) {
        kid = static_cast<uint16_t>(std::min(65535, std::max(0, static_cast<int>(killer->m_objectID))));
        classify(killer, ktype);
    }
    Writer w;
    w.put<uint32_t>(g.tick);  // tick that was being processed when the player died
    w.put<uint32_t>(g.attempt);
    w.put<float>(p1->getPositionX());
    w.put<float>(p1->getPositionY());
    w.put<float>(pl->getCurrentPercent());
    w.put<uint16_t>(kid);
    w.put<uint8_t>(ktype);
    w.put<uint8_t>(0);

    Reply r;
    if (!exchange(makeFrame(MSG_DEATH, w.buf), r)) {
        abortSession(gl, "lost connection to the bot");
        return;
    }
    applyCommon(r);
    if (!controlling()) {
        releaseControl(gl);
        return;
    }
    // The game's own delayed reset will call resetLevel() -> afterReset(); don't wait out the
    // death animation at 1x.
    g.resetPending = true;
    g.pendingLoad = (r.cmd & CMD_LOAD) ? r.cpId : -1;
    setSpeed(std::min(60.f, std::max(g.speed, 1.f) * 4.f));
}

bool onComplete(PlayLayer* pl) {
    if (!controlling()) return false;
    if (g.completeHandled) return g.resetPending;  // keep swallowing until the reset lands
    g.completeHandled = true;

    Writer w;
    w.put<uint32_t>(g.tick);
    w.put<uint32_t>(g.attempt);
    w.put<float>(pl->getCurrentPercent());
    Reply r;
    if (!exchange(makeFrame(MSG_COMPLETE, w.buf), r)) {
        abortSession(static_cast<GJBaseGameLayer*>(pl), "lost connection to the bot");
        return false;
    }
    applyCommon(r);
    if (r.phase == PH_DONE || (r.cmd & (CMD_RESTART | CMD_LOAD))) {
        clearSnaps();                 // search is over; the route plays from a clean start
        scheduleReset(-1);
        return true;                  // route found: restart instead of showing the end screen
    }
    releaseControl(static_cast<GJBaseGameLayer*>(pl));
    return false;                     // route verified at normal speed: normal end screen
}

void afterReset(PlayLayer* pl) {
    if (!g.active) return;
    auto gl = static_cast<GJBaseGameLayer*>(pl);
    ++g.attempt;
    g.resetPending = false;
    g.deathHandled = false;
    g.completeHandled = false;
    g.status = ST_OK;

    // A fresh attempt: nothing is held. Trust the game's own view of the button, so we
    // only inject a transition when it is really needed (no phantom clicks).
    auto gameHeld = [&]() -> bool {
        return gl->m_player1 ? gl->m_player1->m_holdingButtons[static_cast<int>(PlayerButton::Jump)] : false;
    };
    g.held = gameHeld();
    setJump(gl, false);

    uint8_t reason = R_START;
    g.tick = 0;
    if (g.pendingLoad >= 0) {
        auto it = g.snaps.find(g.pendingLoad);
        if (it != g.snaps.end() && it->second.obj) {
            pl->loadFromCheckpoint(it->second.obj);
            g.tick = it->second.tick;
            g.held = gameHeld();                 // what the restored game believes
            setJump(gl, it->second.held);        // no-op when it already matches the snapshot
            reason = R_LOAD;
        } else {
            g.status = ST_CP_MISSING;  // evicted / never saved: we restarted from tick 0 instead
        }
    }
    g.pendingLoad = -1;
    g.reason = reason;
    g.nextDecision = g.tick;
    g.lastSig = 0;
    setSpeed(g.speed);
}

}  // namespace gdai::ai
