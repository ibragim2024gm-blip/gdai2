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
static CCMenuItemSpriteExtra* makeAIButton(CCObject* target, SEL_MenuHandler handler) {
    auto spr = ButtonSprite::create("AI Path", 70, true, "bigFont.fnt", "GJ_button_01.png", 28.f, 0.55f);
    auto btn = CCMenuItemSpriteExtra::create(spr, target, handler);
    btn->setID("ai-path-button"_spr);
    return btn;
}

class $modify(AILevelInfoLayer, LevelInfoLayer) {
    bool init(GJGameLevel* level, bool challenge) {
        if (!LevelInfoLayer::init(level, challenge)) return false;
        auto btn = makeAIButton(this, menu_selector(AILevelInfoLayer::onAIPath));
        if (auto menu = typeinfo_cast<CCMenu*>(this->getChildByID("left-side-menu"))) {
            menu->addChild(btn);
            menu->updateLayout();
        } else if (m_playBtnMenu) {
            m_playBtnMenu->addChild(btn);
            btn->setPosition({0.f, -70.f});
        }
        return true;
    }

    void onAIPath(CCObject*) {
        gdai::planner::run(this, m_level, [this](bool ok) {
            if (ok) this->onPlay(nullptr);
        });
    }
};

class $modify(AIEditLevelLayer, EditLevelLayer) {
    bool init(GJGameLevel* level) {
        if (!EditLevelLayer::init(level)) return false;
        auto btn = makeAIButton(this, menu_selector(AIEditLevelLayer::onAIPath));
        if (m_buttonMenu) {
            m_buttonMenu->addChild(btn);
            auto win = CCDirector::get()->getWinSize();
            btn->setPosition(m_buttonMenu->convertToNodeSpace({win.width - 62.f, 44.f}));
        }
        return true;
    }

    void onAIPath(CCObject*) {
        gdai::planner::run(this, m_level, [this](bool ok) {
            if (ok) this->onPlay(nullptr);
        });
    }
};
