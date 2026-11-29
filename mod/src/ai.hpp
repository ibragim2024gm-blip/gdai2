#pragma once

#include <Geode/Geode.hpp>

// Controller that sits between the game and the Python bot.
namespace gdai::ai {

// "AI Path" button pressed on a level page: the next PlayLayer is AI-controlled.
void arm(GJGameLevel* level, bool editorLevel);

void onPlayLayerInit(PlayLayer* pl);   // after PlayLayer::init
void onPlayLayerQuit(PlayLayer* pl);   // before PlayLayer::onQuit
void onEndLevelLayer();                // EndLevelLayer shown: hand control back

bool controlling();   // the bot currently owns the jump button
bool injecting();     // true only while *we* call handleButton

void beforeTick(GJBaseGameLayer* gl);  // GJBaseGameLayer::processCommands (before original, full ticks only)
void afterTick(GJBaseGameLayer* gl);   // ... and after

void onDeath(PlayLayer* pl, PlayerObject* player, GameObject* killer);  // before original destroyPlayer
bool onComplete(PlayLayer* pl);        // returns true => swallow original levelComplete
void afterReset(PlayLayer* pl);        // after original resetLevel

}  // namespace gdai::ai
