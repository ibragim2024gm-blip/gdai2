// GD AI Bridge - Geode mod entry point: all hooks live here.
//
// Hooks: PlayLayer, GJBaseGameLayer, LevelInfoLayer, EditLevelLayer, EndLevelLayer.

#include <Geode/Geode.hpp>
#include <Geode/modify/EditLevelLayer.hpp>
#include <Geode/modify/EndLevelLayer.hpp>
#include <Geode/modify/GJBaseGameLayer.hpp>
#include <Geode/modify/LevelInfoLayer.hpp>
#include <Geode/modify/PlayLayer.hpp>

#include "ai.hpp"
#include "bridge.hpp"
#include "protocol.hpp"

using namespace geode::prelude;

$on_mod(Loaded) {
    if (!gdai::bridge::start(gdai::kPort)) {
        log::error("GD AI Bridge: could not listen on 127.0.0.1:{} (port in use?)", gdai::kPort);
    } else {
        log::info("GD AI Bridge: listening on 127.0.0.1:{}", gdai::kPort);
    }
}

// ---- physics ----------------------------------------------------------------------------
class $modify(AIBaseGameLayer, GJBaseGameLayer) {
    // Runs once per physics tick (240/s). Half ticks are skipped so the tick counter is exact.
    void processCommands(float dt, bool isHalfTick, bool isLastTick) {
        if (!isHalfTick) gdai::ai::beforeTick(this);
        GJBaseGameLayer::processCommands(dt, isHalfTick, isLastTick);
        if (!isHalfTick) gdai::ai::afterTick(this);
    }

    // Human input is ignored while the bot is driving; our own injections pass through.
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
        gdai::ai::onDeath(this, player, object);
        PlayLayer::destroyPlayer(player, object);
    }

    void levelComplete() {
        if (gdai::ai::onComplete(this)) return;  // route found: restart instead of the end screen
        PlayLayer::levelComplete();
    }

    void onQuit() {
        gdai::ai::onPlayLayerQuit(this);
        PlayLayer::onQuit();
    }
};

class $modify(AIEndLevelLayer, EndLevelLayer) {
    void customSetup() {
        EndLevelLayer::customSetup();
        gdai::ai::onEndLevelLayer();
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
        gdai::ai::arm(m_level, false);
        this->onPlay(nullptr);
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
        gdai::ai::arm(m_level, true);
        this->onPlay(nullptr);
    }
};
