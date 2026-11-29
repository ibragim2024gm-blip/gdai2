// GD AI Bridge - Geode mod entry point: all hooks live here.
//
// Pressing "AI Path" on a level page calculates a route from the level data (with a progress
// bar), then opens the level and replays the route.

#include <Geode/Geode.hpp>
#include <Geode/modify/EditLevelLayer.hpp>
#include <Geode/modify/GJBaseGameLayer.hpp>
#include <Geode/modify/LevelInfoLayer.hpp>
#include <Geode/modify/PlayLayer.hpp>

#include "ai.hpp"
#include "planner.hpp"

using namespace geode::prelude;

// ---- physics ----------------------------------------------------------------------------
class $modify(AIBaseGameLayer, GJBaseGameLayer) {
    void processCommands(float dt, bool isHalfTick, bool isLastTick) {
        if (!isHalfTick) gdai::ai::beforeTick(this);
        GJBaseGameLayer::processCommands(dt, isHalfTick, isLastTick);
    }

    // Human input is ignored while the route is being replayed; our own injections pass through.
    void handleButton(bool down, int button, bool isPlayer1) {
        if (gdai::ai::controlling() && !gdai::ai::injecting() &&
            static_cast<GJBaseGameLayer*>(PlayLayer::get()) == this) {
            return;
        }
        GJBaseGameLayer::handleButton(down, button, isPlayer1);
    }
};

// ---- level lifecycle --------------------------------------------------------------------
class $modify(AIPlayLayer, PlayLayer) {
    bool init(GJGameLevel* level, bool useReplay, bool dontCreateObjects) {
        if (!PlayLayer::init(level, useReplay, dontCreateObjects)) return false;
        gdai::ai::onPlayLayerInit(this);
        return true;
    }

    void resetLevel() {
        PlayLayer::resetLevel();
        gdai::ai::afterReset(this);
    }

    void destroyPlayer(PlayerObject* player, GameObject* object) {
        gdai::ai::onDeath(this);
        PlayLayer::destroyPlayer(player, object);
    }

    void levelComplete() {
        gdai::ai::onComplete();
        PlayLayer::levelComplete();
    }

    void onQuit() {
        gdai::ai::onPlayLayerQuit(this);
        PlayLayer::onQuit();
    }
};

// ---- "AI Path" buttons ------------------------------------------------------------------
static CCMenuItemSpriteExtra* makeAIButton(CCObject* target, SEL_MenuHandler handler, char const* text, char const* id,
                                           char const* frame) {
    auto spr = ButtonSprite::create(text, 70, true, "bigFont.fnt", frame, 28.f, 0.55f);
    auto btn = CCMenuItemSpriteExtra::create(spr, target, handler);
    btn->setID(id);
    return btn;
}

static void calcRoute(CCNode* layer, GJGameLevel* level) {
    gdai::planner::run(layer, level, [](bool ok) {
        if (ok) Notification::create("AI Path: route saved - press Play Path", NotificationIcon::Success)->show();
    });
}

static bool playRoute(GJGameLevel* level) {
    if (gdai::planner::play(level)) return true;
    Notification::create("AI Path: no route yet - press Calc Path first", NotificationIcon::Warning)->show();
    return false;
}

class $modify(AILevelInfoLayer, LevelInfoLayer) {
    bool init(GJGameLevel* level, bool challenge) {
        if (!LevelInfoLayer::init(level, challenge)) return false;
        auto calc = makeAIButton(this, menu_selector(AILevelInfoLayer::onAICalc), "Calc Path", "ai-calc-button"_spr,
                                 "GJ_button_01.png");
        auto play = makeAIButton(this, menu_selector(AILevelInfoLayer::onAIPlay), "Play Path", "ai-play-button"_spr,
                                 "GJ_button_02.png");
        if (auto menu = typeinfo_cast<CCMenu*>(this->getChildByID("left-side-menu"))) {
            menu->addChild(calc);
            menu->addChild(play);
            menu->updateLayout();
        } else if (m_playBtnMenu) {
            m_playBtnMenu->addChild(calc);
            calc->setPosition({0.f, -70.f});
            m_playBtnMenu->addChild(play);
            play->setPosition({0.f, -105.f});
        }
        return true;
    }

    void onAICalc(CCObject*) { calcRoute(this, m_level); }

    void onAIPlay(CCObject*) {
        if (playRoute(m_level)) this->onPlay(nullptr);
    }
};

class $modify(AIEditLevelLayer, EditLevelLayer) {
    bool init(GJGameLevel* level) {
        if (!EditLevelLayer::init(level)) return false;
        auto calc = makeAIButton(this, menu_selector(AIEditLevelLayer::onAICalc), "Calc Path", "ai-calc-button"_spr,
                                 "GJ_button_01.png");
        auto play = makeAIButton(this, menu_selector(AIEditLevelLayer::onAIPlay), "Play Path", "ai-play-button"_spr,
                                 "GJ_button_02.png");
        if (m_buttonMenu) {
            m_buttonMenu->addChild(calc);
            m_buttonMenu->addChild(play);
            auto win = CCDirector::get()->getWinSize();
            calc->setPosition(m_buttonMenu->convertToNodeSpace({win.width - 62.f, 80.f}));
            play->setPosition(m_buttonMenu->convertToNodeSpace({win.width - 62.f, 44.f}));
        }
        return true;
    }

    void onAICalc(CCObject*) { calcRoute(this, m_level); }

    void onAIPlay(CCObject*) {
        if (playRoute(m_level)) this->onPlay(nullptr);
    }
};
