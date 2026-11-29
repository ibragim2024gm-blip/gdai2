"""
A tiny stand-in for the real game, used ONLY to test and benchmark the search offline.

It is NOT a re-implementation of Geometry Dash physics - the real bot never uses it.
It just needs to behave like a plausible deterministic game exposing the same interface
as the Geode mod: decision points, deaths, snapshots (save/load), restarts and
mode/gravity portals (forced decisions).

Units follow GD conventions: 30 units per block, 240 physics ticks per second,
yVelocity in "units per 1/60 s frame" (so y changes by yvel/4 per tick).
"""
from __future__ import annotations

import random
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from protocol import (  # noqa: E402
    CMD_FREE, CMD_LOAD, CMD_RESTART, CMD_SAVE, Complete, Death, F_GROUND, F_HELD, F_UPSIDE,
    MODE_CUBE, MODE_SHIP, MODE_WAVE, OBJ_DTYPE, OT_HAZARD, OT_PORTAL_GRAV, OT_PORTAL_MODE, OT_SOLID,
    PH_FAILED, PH_IDLE, PH_PLAY, R_EVENT, R_LOAD, R_PERIODIC, R_START, Reply, S_CP_MISSING, S_OK, State,
)

BLOCK = 30.0
HW = HH = 13.5
CEIL = 300.0
UX = 0.9 * 1.44           # units / tick at speed 0.9
GRAV = 0.958 / 4          # dvy per tick (cube)
JUMP = 11.18
SHIP_A = 0.20
SHIP_VMAX = 7.0


# ---------------------------------------------------------------------------------- levels
class SimLevel:
    def __init__(self, name: str, end_x: float) -> None:
        self.name = name
        self.end_x = end_x
        self.objs: List[Tuple[float, float, float, float, int, int]] = []  # x0,y0,x1,y1,type,id

    def add(self, x0, y0, x1, y1, typ, oid=0) -> None:
        self.objs.append((x0, y0, x1, y1, typ, oid))

    def finish(self) -> "SimLevel":
        self.objs.sort(key=lambda o: o[0])
        a = np.array(self.objs, dtype=np.float32).reshape(-1, 6)
        self.x0, self.y0, self.x1, self.y1 = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
        self.typ = a[:, 4].astype(np.uint8)
        self.oid = a[:, 5].astype(np.uint16)
        self.maxw = float((self.x1 - self.x0).max()) if len(a) else 0.0
        return self


def _spike(lv: SimLevel, bx: float, n: int = 1) -> None:
    for i in range(n):
        x = (bx + i) * BLOCK
        lv.add(x + 9, 0, x + 21, 13, OT_HAZARD, 8)


def _corridor(lv: SimLevel, rng: random.Random, x_start: float, blocks: int, gap_blocks: float,
              wander: float, step: int = 4) -> None:
    """Hazard ceiling + floor leaving a wandering gap."""
    gap = gap_blocks * BLOCK
    centre = CEIL / 2
    target = centre
    cols: List[Tuple[float, float]] = []
    for i in range(blocks):
        if i % step == 0:
            target = max(gap / 2 + 10, min(CEIL - gap / 2 - 10, centre + rng.uniform(-wander, wander) * BLOCK))
        centre += max(-14.0, min(14.0, target - centre))
        cols.append((centre - gap / 2, centre + gap / 2))
    i = 0
    while i < len(cols):
        j = i
        while j + 1 < len(cols) and abs(cols[j + 1][0] - cols[i][0]) < 1.0:
            j += 1
        lo, hi = cols[i]
        x0, x1 = x_start + i * BLOCK, x_start + (j + 1) * BLOCK
        lv.add(x0, 0, x1, lo, OT_HAZARD, 9)
        lv.add(x0, hi, x1, CEIL, OT_HAZARD, 9)
        i = j + 1


def level_cube(seed: int = 1, blocks: int = 140) -> SimLevel:
    rng = random.Random(seed)
    lv = SimLevel(f"cube-spikes-{seed}", (blocks + 8) * BLOCK)
    b = 14
    while b < blocks:
        kind = rng.random()
        if kind < 0.45:
            _spike(lv, b, 1)
            b += rng.randint(7, 10)
        elif kind < 0.75:
            _spike(lv, b, 2)
            b += rng.randint(8, 11)
        elif kind < 0.9:
            lv.add(b * BLOCK, 0, (b + 1) * BLOCK, BLOCK, OT_SOLID, 1)
            b += rng.randint(7, 10)
        else:
            _spike(lv, b, 3)
            b += rng.randint(9, 12)
    return lv.finish()


def level_ship(seed: int = 1, blocks: int = 150, gap: float = 3.6, wander: float = 1.4) -> SimLevel:
    rng = random.Random(seed)
    lv = SimLevel(f"ship-corridor-{seed}", (blocks + 20) * BLOCK)
    lv.add(8 * BLOCK, 0, 8 * BLOCK + 4, CEIL, OT_PORTAL_MODE, MODE_SHIP)
    _corridor(lv, rng, 14 * BLOCK, blocks, gap, wander)
    return lv.finish()


def level_wave(seed: int = 1, blocks: int = 120) -> SimLevel:
    rng = random.Random(seed)
    lv = SimLevel(f"wave-corridor-{seed}", (blocks + 20) * BLOCK)
    lv.add(8 * BLOCK, 0, 8 * BLOCK + 4, CEIL, OT_PORTAL_MODE, MODE_WAVE)
    _corridor(lv, rng, 14 * BLOCK, blocks, 4.6, 1.1, step=5)
    return lv.finish()


def level_mixed(seed: int = 1) -> SimLevel:
    rng = random.Random(seed)
    lv = SimLevel(f"mixed-{seed}", 330 * BLOCK)
    b = 12
    for _ in range(5):
        _spike(lv, b, rng.randint(1, 2))
        b += rng.randint(8, 10)
    lv.add((b + 2) * BLOCK, 0, (b + 2) * BLOCK + 4, CEIL, OT_PORTAL_MODE, MODE_SHIP)
    _corridor(lv, rng, (b + 8) * BLOCK, 60, 3.8, 1.2)
    b = b + 8 + 60
    lv.add((b + 1) * BLOCK, 0, (b + 1) * BLOCK + 4, CEIL, OT_PORTAL_MODE, MODE_CUBE)
    b += 12
    for _ in range(5):
        _spike(lv, b, rng.randint(1, 3))
        b += rng.randint(8, 11)
    lv.add((b + 2) * BLOCK, 0, (b + 2) * BLOCK + 4, CEIL, OT_PORTAL_MODE, MODE_WAVE)
    _corridor(lv, rng, (b + 8) * BLOCK, 50, 4.8, 1.0, step=5)
    b = b + 8 + 50
    lv.add((b + 1) * BLOCK, 0, (b + 1) * BLOCK + 4, CEIL, OT_PORTAL_MODE, MODE_SHIP)
    lv.add((b + 6) * BLOCK, 0, (b + 6) * BLOCK + 4, CEIL, OT_PORTAL_GRAV, 1)   # gravity flip
    _corridor(lv, rng, (b + 10) * BLOCK, 30, 4.2, 1.0)
    lv.end_x = (b + 10 + 30 + 8) * BLOCK
    return lv.finish()


def level_ship_tight(seed: int = 2) -> SimLevel:
    rng = random.Random(seed)
    lv = SimLevel(f"ship-tight-{seed}", (150 + 20) * BLOCK)
    lv.add(8 * BLOCK, 0, 8 * BLOCK + 4, CEIL, OT_PORTAL_MODE, MODE_SHIP)
    _corridor(lv, rng, 14 * BLOCK, 150, 2.9, 1.8, step=3)
    return lv.finish()


def level_wave_tight(seed: int = 3) -> SimLevel:
    rng = random.Random(seed)
    lv = SimLevel(f"wave-tight-{seed}", (140 + 20) * BLOCK)
    lv.add(8 * BLOCK, 0, 8 * BLOCK + 4, CEIL, OT_PORTAL_MODE, MODE_WAVE)
    _corridor(lv, rng, 14 * BLOCK, 140, 3.4, 1.6, step=3)
    return lv.finish()


def level_cube_dense(seed: int = 4) -> SimLevel:
    rng = random.Random(seed)
    lv = SimLevel(f"cube-dense-{seed}", 190 * BLOCK)
    b = 12
    while b < 180:
        r = rng.random()
        if r < 0.5:
            _spike(lv, b, rng.randint(1, 3))
            b += rng.randint(6, 8)
        elif r < 0.8:
            lv.add(b * BLOCK, 0, (b + 1) * BLOCK, BLOCK, OT_SOLID, 1)
            _spike(lv, b + 3, 1)
            b += rng.randint(7, 9)
        else:
            _spike(lv, b, 2)
            _spike(lv, b + 5, 2)
            b += rng.randint(11, 13)
    return lv.finish()


def level_ship_scatter(seed: int = 5, blocks: int = 130) -> SimLevel:
    """Floating hazards scattered around a hidden, guaranteed-flyable path: no clean corridor."""
    rng = random.Random(seed)
    lv = SimLevel(f"ship-scatter-{seed}", (blocks + 24) * BLOCK)
    lv.add(8 * BLOCK, 0, 8 * BLOCK + 4, CEIL, OT_PORTAL_MODE, MODE_SHIP)
    centre, target = CEIL / 2, CEIL / 2
    for i in range(blocks):
        if i % 6 == 0:
            target = rng.uniform(100, CEIL - 100)
        centre += max(-9.0, min(9.0, target - centre))
        x = (16 + i) * BLOCK
        for row in range(10):
            ycell = row * BLOCK
            if abs(ycell + 15 - centre) > 2.3 * BLOCK and rng.random() < 0.55:
                lv.add(x + 3, ycell + 3, x + BLOCK - 3, ycell + BLOCK - 3, OT_HAZARD, 9)
    return lv.finish()


LEVELS: Dict[str, Callable[[], SimLevel]] = {
    "cube": lambda: level_cube(1),
    "cube_dense": lambda: level_cube_dense(4),
    "ship": lambda: level_ship(1),
    "ship_tight": lambda: level_ship_tight(2),
    "ship_scatter": lambda: level_ship_scatter(5),
    "wave": lambda: level_wave(1),
    "wave_tight": lambda: level_wave_tight(3),
    "mixed": lambda: level_mixed(1),
}


# ---------------------------------------------------------------------------------- game
class Sim:
    def __init__(self, level: SimLevel) -> None:
        self.lv = level
        self.reset()

    def reset(self) -> None:
        self.tick = 0
        self.x = 0.0
        self.y = HH
        self.vy = 0.0
        self.mode = MODE_CUBE
        self.up = False
        self.held = False
        self.ground = True
        self.dead = False
        self.done = False
        self.hit: frozenset = frozenset()
        self.death_tick = 0
        self.killer = 0

    def snapshot(self):
        return (self.tick, self.x, self.y, self.vy, self.mode, self.up, self.held, self.ground, self.hit)

    def restore(self, s) -> None:
        (self.tick, self.x, self.y, self.vy, self.mode, self.up, self.held, self.ground, self.hit) = s
        self.dead = False
        self.done = False

    # ---- physics ----------------------------------------------------------------------
    def step(self) -> None:
        lv = self.lv
        s = -1.0 if self.up else 1.0
        px, py = self.x, self.y
        self.x += UX
        if self.mode == MODE_CUBE:
            if self.held and self.ground:
                self.vy = s * JUMP
                self.ground = False
            self.vy -= s * GRAV
            self.vy = max(-15.0, min(15.0, self.vy))
            self.y += self.vy / 4
            self.ground = False
        elif self.mode == MODE_SHIP:
            self.vy += s * (SHIP_A if self.held else -SHIP_A)
            self.vy = max(-SHIP_VMAX, min(SHIP_VMAX, self.vy))
            self.y += self.vy / 4
            self.ground = False
        else:  # wave
            self.vy = s * (UX * 4 if self.held else -UX * 4)
            self.y += self.vy / 4
            self.ground = False

        # floor / ceiling
        if self.y - HH <= 0:
            self.y = HH
            if self.vy < 0:
                self.vy = 0.0
            self.ground = True
        if self.y + HH >= CEIL:
            self.y = CEIL - HH
            if self.vy > 0:
                self.vy = 0.0
            if self.up:
                self.ground = True

        # objects
        lo = np.searchsorted(lv.x0, self.x - HW - lv.maxw - 2, "left")
        hi = np.searchsorted(lv.x0, self.x + HW + 2, "right")
        for i in range(lo, hi):
            if lv.x1[i] < self.x - HW or lv.x0[i] > self.x + HW:
                continue
            t = lv.typ[i]
            if t in (OT_PORTAL_MODE, OT_PORTAL_GRAV):
                if self.x >= lv.x0[i] and i not in self.hit:
                    self.hit = self.hit | {i}
                    if t == OT_PORTAL_MODE:
                        self.mode = int(lv.oid[i])
                    else:
                        self.up = bool(lv.oid[i])
                continue
            if lv.y1[i] < self.y - HH + 0.5 or lv.y0[i] > self.y + HH - 0.5:
                continue
            if t == OT_HAZARD:
                self._die(int(lv.oid[i]))
                return
            if t == OT_SOLID:
                if self.mode == MODE_CUBE and not self.up and self.vy <= 0 and py - HH >= lv.y1[i] - 6:
                    self.y = float(lv.y1[i]) + HH
                    self.vy = 0.0
                    self.ground = True
                else:
                    self._die(int(lv.oid[i]))
                    return
        if self.x >= lv.end_x:
            self.done = True
            return
        self.tick += 1

    def _die(self, oid: int) -> None:
        self.dead = True
        self.death_tick = self.tick
        self.killer = oid

    # ---- wire-state -----------------------------------------------------------------------
    def make_state(self, reason: int, attempt: int, status: int = S_OK) -> State:
        lv = self.lv
        lo = np.searchsorted(lv.x0, self.x - 80 - lv.maxw, "left")
        hi = np.searchsorted(lv.x0, self.x + 450, "right")
        idx = [i for i in range(lo, hi) if lv.x1[i] >= self.x - 80 and lv.typ[i] not in (OT_PORTAL_GRAV,)]
        objs = np.zeros(len(idx), OBJ_DTYPE)
        if idx:
            ii = np.array(idx)
            objs["x0"], objs["x1"] = lv.x0[ii] - self.x, lv.x1[ii] - self.x
            objs["y0"], objs["y1"] = lv.y0[ii] - self.y, lv.y1[ii] - self.y
            objs["type"], objs["id"] = lv.typ[ii], lv.oid[ii]
        flags = (F_UPSIDE if self.up else 0) | (F_GROUND if self.ground else 0) | (F_HELD if self.held else 0)
        return State(self.tick, attempt, self.x, self.y, self.vy, 0.9, 1.0,
                     100.0 * self.x / lv.end_x, 2 * HW, 2 * HH, self.mode, flags, reason, status, objs=objs)

    def event_sig(self) -> tuple:
        return (self.mode, self.up)


# ---------------------------------------------------------------------------------- harness
class MockMod:
    """Plays the role of the Geode mod: drives the sim, asks the bot for decisions."""

    def __init__(self, level: SimLevel, bot, snapshots: bool = True, max_ticks: int = 5_000_000,
                 max_seconds: float = 120.0, on_progress=None) -> None:
        self.sim = Sim(level)
        self.bot = bot
        self.snapshots = snapshots
        self.max_ticks = max_ticks
        self.max_seconds = max_seconds
        self.snaps: Dict[int, tuple] = {}
        self.game_ticks = 0
        self.attempt = 1
        self.result = "running"
        self.phase = None
        self.on_progress = on_progress
        self.corrupt = 0.0      # test hook: make snapshot restores unfaithful

    def run(self) -> dict:
        import time
        t0 = time.time()
        sim, bot = self.sim, self.bot
        next_dec = 0
        reason = R_START
        status = S_OK
        last_sig = sim.event_sig()
        while True:
            if self.game_ticks > self.max_ticks or time.time() - t0 > self.max_seconds:
                self.result = "budget"
                break
            if sim.dead:
                d = Death(sim.death_tick, self.attempt, sim.x, sim.y, 100.0 * sim.x / sim.lv.end_x, sim.killer, OT_HAZARD)
                r = bot.on_death(d)
                self.phase = r.phase
                if r.phase == PH_FAILED:
                    self.result = "failed"
                    break
                reason, status = self._apply_reset(r)
                next_dec = sim.tick
                last_sig = sim.event_sig()
                continue
            if sim.done:
                r = bot.on_complete(Complete(sim.tick, self.attempt, 100.0))
                self.phase = r.phase
                if r.cmd & CMD_RESTART:
                    reason, status = self._apply_reset(r)
                    next_dec = 0
                    last_sig = sim.event_sig()
                    continue
                self.result = "complete"
                break
            sig = sim.event_sig()
            if sim.tick >= next_dec or sig != last_sig or reason in (R_START, R_LOAD):
                if reason not in (R_START, R_LOAD):
                    reason = R_PERIODIC if sim.tick >= next_dec else R_EVENT
                st = sim.make_state(reason, self.attempt, status)
                r = bot.on_state(st)
                self.phase = r.phase
                if r.phase == PH_FAILED:
                    self.result = "failed"
                    break
                if r.cmd & CMD_FREE:
                    self.snaps.pop(r.free_id, None)
                if r.cmd & (CMD_LOAD | CMD_RESTART):
                    reason, status = self._apply_reset(r)
                    next_dec = sim.tick
                    last_sig = sim.event_sig()
                    continue
                if r.cmd & CMD_SAVE and self.snapshots:
                    self.snaps[r.cp_id] = sim.snapshot()
                sim.held = r.jump
                next_dec = sim.tick + max(1, r.interval)
                last_sig = sig
                reason, status = R_PERIODIC, S_OK
                if r.phase == PH_IDLE:
                    self.result = "idle"
                    break
            sim.step()
            self.game_ticks += 1
            if self.on_progress:
                self.on_progress(self)
        return {"result": self.result, "game_ticks": self.game_ticks, "wall": time.time() - t0,
                "attempts": self.attempt}

    def _apply_reset(self, r: Reply):
        self.attempt += 1
        if r.cmd & CMD_FREE:
            self.snaps.pop(r.free_id, None)
        if r.cmd & CMD_LOAD and self.snapshots and r.cp_id in self.snaps:
            self.sim.restore(self.snaps[r.cp_id])
            self.sim.vy += self.corrupt
            return R_LOAD, S_OK
        self.sim.reset()
        return R_START, (S_CP_MISSING if r.cmd & CMD_LOAD else S_OK)
