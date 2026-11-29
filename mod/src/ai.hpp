#pragma once

#include <Geode/Geode.hpp>
#include <memory>

#include "sim.hpp"

// Replays a pre-calculated route by injecting jump presses at the right distance.
namespace gdai::ai {

// Route calculated in the menu: the next PlayLayer replays it.
void arm(std::shared_ptr<sim::Result> plan);

void onPlayLayerInit(PlayLayer* pl);   // after PlayLayer::init
void onPlayLayerQuit(PlayLayer* pl);   // before PlayLayer::onQuit
void afterReset(PlayLayer* pl);        // after PlayLayer::resetLevel
void onDeath(PlayLayer* pl);           // before destroyPlayer
void onComplete();                     // levelComplete

bool controlling();   // the route currently owns the jump button
bool injecting();     // true only while *we* call handleButton

void beforeTick(GJBaseGameLayer* gl);  // GJBaseGameLayer::processCommands, before the original

}  // namespace gdai::ai
