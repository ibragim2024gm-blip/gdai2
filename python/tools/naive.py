"""
Baseline: the classic fixed-interval backtracker described in the original project.

* a decision every N ticks (hold / release)
* first guess = "keep doing what you were doing"
* ship / wave / swing: forced minimum hold/release of MIN_HOLD_TICKS (12)
* on death, mark the failing action for that state key and backtrack to the latest
  decision that still has an untried alternative, then restart and replay the prefix
* restart-only (no snapshots)

Kept here purely as a benchmark reference for tools/bench.py.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from protocol import (  # noqa: E402
    CMD_RESTART, Complete, Death, F_GROUND, F_UPSIDE, HOLD_MODES, PH_FAILED, PH_IDLE, PH_SEARCH,
    R_LOAD, R_START, Reply, State,
)

MIN_HOLD_TICKS = 12


class NaiveBacktracker:
    def __init__(self, ticks: int = 4, min_hold: int = MIN_HOLD_TICKS) -> None:
        self.n = ticks
        self.min_hold = min_hold
        self.plan: list = []          # [key, action, tried:set, forced:bool]
        self.dead: dict = {}          # key -> set(actions)
        self.i = 0
        self.since = 10 ** 9
        self.last = False
        self.replay_ticks = 0
        self.deaths = 0
        self.best_pct = 0.0
        self.failed = False

    @staticmethod
    def _key(st: State):
        return (st.tick, st.mode, st.flags & (F_UPSIDE | F_GROUND), int(round(st.y / 3.0)),
                int(round(st.yvel / 0.4)))

    def _restart(self) -> Reply:
        self.i = 0
        return Reply(phase=PH_SEARCH, cmd=CMD_RESTART, interval=1, speed=10.0)

    def _backtrack(self) -> bool:
        while self.plan:
            key, act, tried, forced = self.plan[-1]
            if forced:
                self.plan.pop()
                continue
            self.dead.setdefault(key, set()).add(act)
            alt = [a for a in (True, False) if a not in self.dead[key] and a not in tried]
            if alt:
                self.plan[-1] = [key, alt[0], tried | {alt[0]}, False]
                return True
            self.plan.pop()
        return False

    def on_state(self, st: State) -> Reply:
        self.best_pct = max(self.best_pct, st.percent)
        if st.reason in (R_START, R_LOAD):
            self.i = 0
            self.since = 10 ** 9
            self.last = False
        key = self._key(st)
        if self.i < len(self.plan):
            _, act, _, _ = self.plan[self.i]
            self.replay_ticks += self.n
        else:
            forced = st.mode in HOLD_MODES and self.since < self.min_hold
            if forced:
                act, tried = self.last, {self.last}
            else:
                d = self.dead.get(key, set())
                opts = [a for a in (self.last, not self.last) if a not in d]
                if not opts:
                    if not self._backtrack():
                        self.failed = True
                        return Reply(phase=PH_FAILED)
                    return self._restart()
                act, tried = opts[0], {opts[0]}
            self.plan.append([key, act, tried, forced])
        self.i += 1
        if act == self.last:
            self.since += self.n
        else:
            self.since = self.n
            self.last = act
        return Reply(jump=act, phase=PH_SEARCH, interval=self.n, speed=10.0, progress=self.best_pct)

    def on_death(self, d: Death) -> Reply:
        self.deaths += 1
        if not self._backtrack():
            self.failed = True
            return Reply(phase=PH_FAILED)
        return self._restart()

    def on_complete(self, c: Complete) -> Reply:
        return Reply(phase=PH_IDLE, progress=100.0)
