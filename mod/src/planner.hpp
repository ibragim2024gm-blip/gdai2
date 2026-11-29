#pragma once

#include <Geode/Geode.hpp>
#include <functional>

// Calculates a route from the level data alone (no playing). Shows a progress bar on `parent`,
// then calls done(true) once the route is stored (memory + disk).
namespace gdai::planner {
void run(cocos2d::CCNode* parent, GJGameLevel* level, std::function<void(bool ok)> done);

// Loads the stored route for this level (memory or disk) and arms the replay. False if none exists.
bool play(GJGameLevel* level);
}
