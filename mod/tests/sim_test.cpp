// Offline sanity test for the simulator/solver: g++ -std=c++20 -O2 -I../src sim_test.cpp ../src/sim.cpp
#include <cstdio>
#include <chrono>
#include "sim.hpp"
using namespace gdai::sim;

static void block(Level& l, float gx, float gy, int w = 1, int h = 1) {  // grid cell coords, bottom-left
    l.objs.push_back({gx * 30, gy * 30, (gx + w) * 30, (gy + h) * 30, K_SOLID, 0});
}
static void spike(Level& l, float gx, float gy = 0) {
    l.objs.push_back({gx * 30 + 12, gy * 30, gx * 30 + 18, gy * 30 + 12, K_HAZARD, 0});
}
int main() {
    int fails = 0;
    {   // 1. cube: spikes, a gap of double spikes, a staircase, a pad
        Level l;
        spike(l, 20); spike(l, 30); spike(l, 31); spike(l, 40); spike(l, 41); spike(l, 42);
        block(l, 55, 0, 3, 1); spike(l, 52);
        block(l, 70, 0); block(l, 71, 0, 1, 2); block(l, 72, 0, 1, 3);
        l.objs.push_back({90 * 30 + 0, 0, 90 * 30 + 30, 8, K_PAD, OP_YELLOW});
        spike(l, 95, 0); spike(l, 96, 0);
        l.endX = 120 * 30; l.startX = 0; l.finalize();
        Params p; Progress pr;
        auto t0 = std::chrono::steady_clock::now();
        Result r = solve(l, p, &pr);
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::printf("cube level: ok=%d events=%zu bestX=%.0f ticks=%u (%.0f ms)\n", r.ok, r.events.size(), r.bestX, r.ticks, ms);
        fails += !r.ok;
        if (r.ok) {  // replay the events with the sim and make sure it really wins
            State s = initialState(l); size_t e = 0; bool held = false; Step st = Step::Alive;
            for (int t = 0; t < 100000 && st == Step::Alive; ++t) {
                while (e < r.events.size() && s.x - 0 >= r.events[e].dist - 1e-3) held = r.events[e++].held;
                st = stepTick(s, held, l, p);
            }
            std::printf("  replay: %s at x=%.0f\n", st == Step::Won ? "WON" : "DIED", s.x);
            fails += st != Step::Won;
        }
    }
    {   // 2. impossible: wall of solid
        Level l; block(l, 10, 0, 1, 6); l.endX = 600; l.finalize();
        Result r = solve(l, Params{}, nullptr);
        std::printf("wall level: ok=%d bestX=%.0f (expected fail)\n", r.ok, r.bestX);
        fails += r.ok;
    }
    {   // 3. ship corridor with a ship portal
        Level l;
        l.objs.push_back({300, 0, 330, 90, K_PORTAL_MODE, SHIP});
        for (int i = 14; i < 80; ++i) { block(l, i, 0); block(l, i, 9); }
        for (int i = 20; i < 70; i += 6) block(l, i, 1, 1, 2 + (i % 3));
        l.endX = 90 * 30; l.finalize();
        Params p; Progress pr;
        Result r = solve(l, p, &pr);
        std::printf("ship level: ok=%d events=%zu bestX=%.0f\n", r.ok, r.events.size(), r.bestX);
        fails += !r.ok;
    }
    std::printf(fails ? "FAILED\n" : "ALL OK\n");
    return fails;
}
