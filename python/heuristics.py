"""
Hand-crafted geometry heuristics used to ORDER candidate actions and states.

Nothing here is used to prune: pruning is only ever done from real deaths
(the live game is the ground truth), exact dominance rules, or state-key merges.
"""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from protocol import (
    F_DASH, F_DUAL, F_HELD, F_GROUND, F_MINI, F_UPSIDE,
    OT_HAZARD, OT_ORB, OT_SLOPE, OT_SOLID, OT_PORTAL_OTHER, State,
)

INF = 1e9
CAP = 120.0           # margins above this are "plenty of room"
BASE_UX = 1.44        # units / tick at m_playerSpeed == 1.0 (~1.30 u/tick for normal speed 0.9)
STEP = 15.0           # corridor sampling pitch (half a block)
LOOK = 420.0          # corridor look-ahead (14 blocks)

KEYFLAGS = F_UPSIDE | F_GROUND | F_MINI | F_DUAL | F_DASH | F_HELD
# (position quantum, velocity quantum) for each precision level
PRECISION = [(3.0, 0.40), (1.5, 0.20), (0.6, 0.08)]


class Ctx:
    """Compact per-node context. Replaces the raw object list so nodes stay tiny."""

    __slots__ = ("tick", "x", "y", "yvel", "mode", "flags", "hw", "hh", "ux",
                 "xs", "up", "dn", "ctr", "target", "haz", "orb", "held", "upside", "pct")


def solid_objs(objs: np.ndarray) -> np.ndarray:
    t = objs["type"]
    return objs[(t == OT_SOLID) | (t == OT_HAZARD) | (t == OT_SLOPE)]


def corridor(st: State, objs: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    For sample distances ahead of the player return (xs, ceiling, floor) of the free
    vertical interval the player should be in, relative to the player's centre.

    At each sample the obstacles covering that x are merged into blocked intervals;
    the gaps between them are the free intervals.  Gaps too small for the hitbox are
    ignored.  Bounded gaps (a real corridor) are preferred over open space; among
    candidates the one containing / closest to the player wins.  INF / -INF = open.
    """
    hw, hh = st.hit_w * 0.5, st.hit_h * 0.5
    xs = np.arange(0.0, LOOK + 0.01, STEP, dtype=np.float32)
    k = len(xs)
    up = np.full(k, INF, np.float32)
    dn = np.full(k, -INF, np.float32)
    o = solid_objs(objs)
    if len(o) == 0:
        return xs, up, dn
    x0 = (o["x0"] - hw)[:, None]
    x1 = (o["x1"] + hw)[:, None]
    cover = (x0 <= xs[None, :]) & (x1 >= xs[None, :])
    y0 = o["y0"]
    y1 = o["y1"]
    need = 2 * hh + 2
    for i in range(k):
        m = cover[:, i]
        if not m.any():
            continue
        iv = sorted(zip(y0[m].tolist(), y1[m].tolist()))
        merged = [list(iv[0])]
        for a_, b_ in iv[1:]:
            if a_ <= merged[-1][1] + need:
                if b_ > merged[-1][1]:
                    merged[-1][1] = b_
            else:
                merged.append([a_, b_])
        free = [(-INF, merged[0][0])]
        free += [(merged[j][1], merged[j + 1][0]) for j in range(len(merged) - 1)]
        free.append((merged[-1][1], INF))
        bounded = [f for f in free if f[0] > -INF / 2 and f[1] < INF / 2]
        pool = bounded or free
        lo, hi = min(pool, key=lambda f: 0.0 if f[0] <= 0.0 <= f[1] else min(abs(f[0]), abs(f[1])))
        dn[i], up[i] = lo, hi
    return xs, up, dn


def centreline(up: np.ndarray, dn: np.ndarray) -> Optional[np.ndarray]:
    """Middle of the open corridor per sample; gaps are back-filled from the next known
    sample so the far corridor acts as an attractor while the way ahead is still open."""
    ok = (up < INF / 2) & (dn > -INF / 2)
    if not ok.any():
        return None
    ctr = np.where(ok, (up + dn) * 0.5, np.nan).astype(np.float32)
    nxt = np.nan
    for k in range(len(ctr) - 1, -1, -1):
        if np.isnan(ctr[k]):
            ctr[k] = nxt
        else:
            nxt = ctr[k]
    last = np.nan
    for k in range(len(ctr)):                 # trailing open samples: hold the last centre
        if np.isnan(ctr[k]):
            ctr[k] = last
        else:
            last = ctr[k]
    return ctr


def center_at(c: "Ctx", dx: float) -> Optional[float]:
    if c.ctr is None:
        return None
    k = int(max(0, min(len(c.ctr) - 1, round(dx / STEP))))
    return float(c.ctr[k])


def margins(up: np.ndarray, dn: np.ndarray, y, hh: float):
    """Vertical room between the player's hitbox and the nearest obstacle, per sample."""
    m = np.minimum(up - (y + hh), (y - hh) - dn)
    return np.minimum(m, CAP)


def target_y(xs, up, dn, hh) -> Optional[float]:
    ok = (up < INF / 2) & (dn > -INF / 2)
    if not ok.any():
        return None
    gap = (up - dn) - 2 * hh
    cost = np.where(ok, gap + 0.2 * xs, INF)
    k = int(np.argmin(cost))
    return float((up[k] + dn[k]) * 0.5)


def event_ticks(st: State, objs: np.ndarray, ux: float, horizon: float = 256.0):
    """Ticks until the player reaches the next hazards / orbs that are in its lane."""
    hw, hh = st.hit_w * 0.5, st.hit_h * 0.5
    t = objs["type"]
    hz = objs[(t == OT_HAZARD) | (t == OT_SOLID) | (t == OT_SLOPE)]
    if len(hz):
        lane = (hz["y1"] > -2.5 * hh - 6) & (hz["y0"] < 2.5 * hh + 20)
        hz = hz[lane]
    enter = (hz["x0"] - hw) / ux if len(hz) else np.zeros(0, np.float32)
    enter = np.sort(enter[enter > 0.5])
    enter = enter[enter < horizon]
    orbs = objs[t == OT_ORB]
    if len(orbs):
        centre = (orbs["x0"] + orbs["x1"]) * 0.5 / ux
        near = np.abs((orbs["y0"] + orbs["y1"]) * 0.5) < 140
        centre = np.sort(centre[(centre > 0.5) & near])
        centre = centre[centre < horizon]
    else:
        centre = np.zeros(0, np.float32)
    return [float(v) for v in enter[:6]], [float(v) for v in centre[:3]]


def make_ctx(st: State, ux: float) -> Ctx:
    c = Ctx()
    c.tick, c.x, c.y, c.yvel = st.tick, st.x, st.y, st.yvel
    c.mode, c.flags = st.mode, st.flags
    c.hw, c.hh = st.hit_w * 0.5, st.hit_h * 0.5
    c.ux = ux
    c.xs, c.up, c.dn = corridor(st, st.objs)
    c.ctr = centreline(c.up, c.dn)
    c.target = target_y(c.xs, c.up, c.dn, c.hh)
    c.haz, c.orb = event_ticks(st, st.objs, ux)
    c.held = bool(st.flags & F_HELD)
    c.upside = bool(st.flags & F_UPSIDE)
    c.pct = st.percent
    return c


def safety(c: Ctx) -> float:
    """Higher = more room to manoeuvre right now (node ordering heuristic)."""
    m = margins(c.up, c.dn, 0.0, c.hh)
    near = float(np.min(m[:8]))
    return 0.7 * near + 0.3 * float(np.mean(m))


def margin_at(c: Ctx, dx: float, y_rel: float, sd_up: float = 0.0, sd_dn: float = 0.0) -> float:
    """Room left at `dx` ahead, minus the distance needed to stop moving toward each wall."""
    k = int(max(0, min(len(c.xs) - 2, dx / STEP)))
    m = np.minimum(c.up[k:k + 2] - (y_rel + c.hh) - sd_up, (y_rel - c.hh) - c.dn[k:k + 2] - sd_dn)
    return float(np.min(np.minimum(m, CAP)))


def future_margin(c: Ctx, dx: float, y_rel: float, sd_up: float = 0.0, sd_dn: float = 0.0,
                  span: int = 4) -> float:
    k = int(max(0, min(len(c.xs) - 1, dx / STEP)))
    m = np.minimum(c.up[k:k + span] - (y_rel + c.hh) - sd_up, (y_rel - c.hh) - c.dn[k:k + span] - sd_dn)
    return float(np.min(np.minimum(m, CAP)))


def state_key(st: State, prec: int) -> tuple:
    qp, qv = PRECISION[prec]
    key = (
        st.tick, st.mode, st.flags & KEYFLAGS,
        int(round(st.speed * 20)), int(round(st.size * 10)),
        int(round(st.y / qp)), int(round(st.yvel / qv)),
    )
    if st.flags & F_DUAL:
        key += (int(round(st.y2 / qp)), int(round(st.yvel2 / qv)))
    return key


def signature(st: State) -> int:
    """
    Layout signature for the macro cache: hash of the quantised object layout around
    the player (relative coordinates) + mode/gravity/size/speed/velocity.
    """
    o = st.objs
    if len(o):
        hw = st.hit_w * 0.5
        sel = o[(o["type"] <= OT_PORTAL_OTHER) & (o["x1"] > -hw - 20) & (o["x0"] < 180)]
    else:
        sel = o
    if len(sel):
        q = 7.5
        arr = np.rint(np.stack([sel["x0"], sel["y0"], sel["x1"], sel["y1"], sel["type"].astype(np.float32)]) / q)
        arr = arr.astype(np.int32).T
        order = np.lexsort(arr.T[::-1])
        blob = arr[order].tobytes()
    else:
        blob = b""
    return hash((st.mode, st.flags & (F_UPSIDE | F_MINI), round(st.speed, 2),
                 int(round(st.yvel * 2)), blob))
