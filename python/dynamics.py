"""
Tiny online model of continuous-mode physics, learned from the rollouts themselves.

It never replaces the game as the simulator.  It only predicts, roughly, where a
candidate hold / release segment would take the ship or wave so that the search can
try the most promising segment FIRST.  Wrong predictions cost nothing but time.
"""
from __future__ import annotations

from typing import Dict, List, Tuple

from protocol import F_DUAL, F_GROUND, F_MINI, F_UPSIDE, MODE_WAVE, HOLD_MODES, State
from heuristics import BASE_UX

EMA = 0.25


class Dynamics:
    def __init__(self) -> None:
        self.ux: float = 0.0                    # learned units / tick (0 = unknown)
        self.k: float = 0.25                    # dy per tick per unit of yVelocity (240 TPS: v/4)
        self.acc: Dict[Tuple[int, bool], float] = {}   # (mode, hold) -> dv/tick in gravity frame
        self.vmax: Dict[int, float] = {}
        self.wave: Dict[bool, float] = {}       # hold -> dy/tick in gravity frame
        self.samples = 0

    # ---- learning -----------------------------------------------------------
    def ux_for(self, st: State) -> float:
        return self.ux if self.ux > 0 else max(0.3, st.speed * BASE_UX)

    def observe(self, a: State, hold: bool, dur: int, b: State) -> None:
        if dur <= 0 or a.mode != b.mode:
            return
        if (a.flags ^ b.flags) & (F_UPSIDE | F_MINI | F_DUAL):
            return
        dx = b.x - a.x
        if dx > 0 and abs(a.speed - b.speed) < 1e-3:
            s = dx / dur
            self.ux = s if self.ux <= 0 else self.ux + EMA * (s - self.ux)
        if a.mode not in HOLD_MODES or (a.flags | b.flags) & F_GROUND:
            return
        sgn = -1.0 if a.upside else 1.0
        if a.mode == MODE_WAVE:
            rate = sgn * (b.y - a.y) / dur
            old = self.wave.get(hold)
            self.wave[hold] = rate if old is None else old + EMA * (rate - old)
            self.samples += 1
            return
        v0, v1 = sgn * a.yvel, sgn * b.yvel
        vm = max(self.vmax.get(a.mode, 0.0), abs(v1), abs(v0))
        self.vmax[a.mode] = vm
        if abs(v1) >= 0.97 * vm and abs(v0) >= 0.97 * vm:
            return  # saturated at terminal velocity: no acceleration information
        acc = (v1 - v0) / dur
        key = (a.mode, hold)
        old = self.acc.get(key)
        self.acc[key] = acc if old is None else old + EMA * (acc - old)
        avg = 0.5 * (v0 + v1)
        if abs(avg) > 0.8:
            kk = sgn * (b.y - a.y) / (avg * dur)
            if 0.05 < kk < 0.6:
                self.k += 0.1 * (kk - self.k)
        self.samples += 1

    def stopping(self, mode: int, yvel: float, upside: bool) -> Tuple[float, float]:
        """
        Distance (abs-up, abs-down) the player still travels while braking from `yvel`
        with the strongest opposing input.  0 for the wave (no inertia).
        """
        if mode == MODE_WAVE:
            return 0.0, 0.0
        sgn = -1.0 if upside else 1.0
        v = sgn * yvel                                  # gravity frame, up positive
        a_rel = max(0.05, abs(self.acc.get((mode, False), -0.18)))
        a_hold = max(0.05, abs(self.acc.get((mode, True), 0.18)))
        up_f = self.k * v * v / (2 * a_rel) if v > 0 else 0.0
        dn_f = self.k * v * v / (2 * a_hold) if v < 0 else 0.0
        return (dn_f, up_f) if upside else (up_f, dn_f)

    # ---- prediction ---------------------------------------------------------
    def predict(self, mode: int, y: float, yvel: float, upside: bool, hold: bool,
                dur: int, ux: float, fracs=(0.5, 1.0)) -> List[Tuple[float, float]]:
        """[(y_abs, yvel_abs)] after dur*f ticks of holding / releasing."""
        sgn = -1.0 if upside else 1.0
        out: List[Tuple[float, float]] = []
        if mode == MODE_WAVE:
            default = ux if hold else -ux
            rate = self.wave.get(hold, default)
            for f in fracs:
                out.append((y + sgn * rate * dur * f, sgn * rate * 4.0))
            return out
        acc = self.acc.get((mode, hold), 0.18 if hold else -0.18)
        vmax = self.vmax.get(mode, 8.0)
        v0 = sgn * yvel
        for f in fracs:
            t = dur * f
            v = max(-vmax, min(vmax, v0 + acc * t))
            out.append((y + sgn * self.k * 0.5 * (v0 + v) * t, sgn * v))
        return out
