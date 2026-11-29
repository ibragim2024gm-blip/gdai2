"""
Action primitives and their ordering.

A primitive is a *segment*: hold (or release) the jump button for `dur` physics ticks.
The search never decides tick by tick; it decides segment by segment.

Continuous modes (ship / wave)
    Both hold and release segments from a coarse-to-fine duration ladder, ordered by
    where the learned dynamics model predicts they will leave the player relative to
    the corridor.  Finer durations ("micro adjustments") are only generated when the
    coarse ones keep failing close to an obstacle.

Tap modes (cube / ball / ufo / robot / spider / swing)
    "Wait for N ticks" (release) segments, aligned with the arrival of hazards and
    orbs, followed by short holds (taps).
"""
from __future__ import annotations

from typing import Iterable, List, NamedTuple

from protocol import MODE_CUBE, MODE_BALL, MODE_ROBOT, MODE_SHIP, MODE_SPIDER, MODE_SWING, MODE_UFO, MODE_WAVE
from heuristics import Ctx, center_at, future_margin, margin_at
from dynamics import Dynamics


class Prim(NamedTuple):
    hold: bool
    dur: int


CONT_MODES = (MODE_SHIP, MODE_WAVE)

HOLDS0 = {MODE_CUBE: (1,), MODE_BALL: (1,), MODE_UFO: (1, 3), MODE_SPIDER: (1,),
          MODE_SWING: (1,), MODE_ROBOT: (1, 2, 4, 8, 16)}
HOLDS1 = {MODE_CUBE: (3, 6, 12), MODE_BALL: (3,), MODE_UFO: (6, 12), MODE_SPIDER: (3,),
          MODE_SWING: (), MODE_ROBOT: (3, 6, 12)}
LEADS = (20, 14, 28, 8, 36)   # how many ticks before a hazard to start reacting
ORB_SHIFTS = (0, -3, 3, -6, 6)

FRACS = (0.25, 0.5, 0.75, 1.0)
_MULT0 = (16, 8, 4, 2, 1)
_MULT1 = (12, 6, 3, 10, 5, 14)


def ladder(stage: int, u: int, m: int, horizon: int) -> List[int]:
    s0 = [k * u for k in _MULT0 if k * u <= horizon]
    s1 = [k * u for k in _MULT1 if k * u <= horizon]
    if stage == 0:
        return s0
    if stage == 1:
        return s1
    taken = set(s0) | set(s1)
    return [d for d in range(m, horizon + 1, m) if d not in taken][::-1]


def score_prim(c: Ctx, p: Prim, dyn: Dynamics) -> float:
    """Predicted quality of a continuous-mode segment (higher is better)."""
    pts = dyn.predict(c.mode, c.y, c.yvel, c.upside, p.hold, p.dur, c.ux, FRACS)
    s = 1e9
    ye = ve = 0.0
    dev = 0.0
    for f, (y, v) in zip(FRACS, pts):
        sd_up, sd_dn = dyn.stopping(c.mode, v, c.upside)
        s = min(s, margin_at(c, c.ux * p.dur * f, y - c.y, sd_up, sd_dn))
        ctr = center_at(c, c.ux * p.dur * f)
        if ctr is not None:
            dev += abs((y - c.y) - ctr)
        ye, ve = y, v
    sd_up, sd_dn = dyn.stopping(c.mode, ve, c.upside)
    s = min(s, 0.8 * future_margin(c, c.ux * p.dur, ye - c.y, sd_up, sd_dn))
    s -= 0.12 * dev / len(FRACS)       # follow the corridor's centreline
    if p.hold == c.held:
        s += 4.0           # first guess: keep doing what you were doing
    return s + 0.03 * p.dur


def _uniq(items: Iterable[Prim]) -> List[Prim]:
    seen = set()
    out = []
    for p in items:
        if p not in seen:
            seen.add(p)
            out.append(p)
    return out


def gen_cont(c: Ctx, stage: int, cfg, dyn: Dynamics) -> List[Prim]:
    durs = ladder(stage, cfg.ticks, cfg.micro, cfg.horizon)
    prims = [Prim(h, d) for d in durs for h in (True, False)]
    prims.sort(key=lambda p: (-score_prim(c, p, dyn), -p.dur))
    return prims


def gen_tap(c: Ctx, stage: int, cfg, dyn: Dynamics) -> List[Prim]:
    u, m, H = cfg.ticks, cfg.micro, cfg.horizon
    mode = c.mode
    h0 = {h * u for h in HOLDS0.get(mode, (1,))}
    if stage == 0:
        holds = sorted(h0)
    elif stage == 1:
        holds = sorted({h * u for h in HOLDS1.get(mode, ())} - h0)
    else:
        top = 4 * u if mode != MODE_ROBOT else 24 * u
        used = h0 | {h * u for h in HOLDS1.get(mode, ())}
        holds = [d for d in range(m, top + 1, m) if d not in used]
    releases = ladder(stage, u, m, H)

    aligned: List[int] = []
    if stage == 0:
        for lead in LEADS:
            for t in c.haz[:2]:
                d = int(round(t)) - lead
                d -= d % m
                if u <= d <= 2 * H:
                    aligned.append(d)
        for t in c.orb[:1]:
            for sh in ORB_SHIFTS:
                d = int(round(t)) + sh
                d -= d % m
                if u <= d <= 2 * H:
                    aligned.append(d)
        aligned = aligned[:8]

    urgent = (bool(c.haz) and c.haz[0] < 36) or (bool(c.orb) and c.orb[0] < 30)
    hold_p = [Prim(True, d) for d in holds]
    rel_p = [Prim(False, d) for d in releases]
    al_p = [Prim(False, d) for d in aligned]
    ordered = al_p + (hold_p + rel_p if urgent else rel_p + hold_p)
    return _uniq(ordered)


def gen_stage(c: Ctx, stage: int, cfg, dyn: Dynamics) -> List[Prim]:
    if c.mode in CONT_MODES:
        return gen_cont(c, stage, cfg, dyn)
    return gen_tap(c, stage, cfg, dyn)
