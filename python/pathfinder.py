"""
pathfinder.py - deterministic route search that uses the LIVE GAME as the simulator.

Why this is much faster than fixed-interval backtracking
--------------------------------------------------------
1.  Segments, not ticks.   A decision is "hold/release for N ticks" picked from a
    coarse->fine ladder (see candidates.py).  Depth of the search tree drops by an
    order of magnitude, and long safe stretches cost one decision.
2.  Death dominance.       If hold(d) from a node died after `o` ticks, then *every*
    hold(d') with d' > o dies at the same tick (identical first o ticks).  Those
    candidates are discarded without being played.  This turns each failure into a
    binary-search-like bound.
3.  Snapshots.             With the mod's snapshot support (CMD_SAVE / CMD_LOAD) a
    backtrack costs ~0 game ticks instead of replaying the whole prefix.  Without
    snapshots (or when they prove unfaithful) the same search runs with
    restart + scripted replay.
4.  State merging.         Nodes are keyed by (tick, mode, flags, quantised y / vy ...).
    Two routes into the same state are searched once; dead states stay dead.  This
    turns the exponential tree into a graph of polynomial size.
5.  Limited width + widening.  Each node only tries its W best candidates first, W and
    the precision grow whenever the search stalls (iterative widening => complete).
6.  Ordering by prediction.  An online model of ship/wave response (dynamics.py) and a
    corridor heuristic (heuristics.py) pick the most promising segment first.
7.  Macro cache.            Segments that led to >= N further survived segments are
    remembered per local-layout signature and are tried first in similar situations.

Pruning is *only* ever done from real deaths, exact dominance, or state merges; the
heuristics only order work.  Everything is deterministic given the same level.
"""
from __future__ import annotations

import heapq
import json
import os
import re
import time
from bisect import bisect_right
from collections import OrderedDict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Deque, Dict, List, Optional, Tuple

from candidates import CONT_MODES, Prim, gen_stage
from dynamics import Dynamics
from heuristics import make_ctx, safety, signature, state_key
from protocol import (
    CMD_FREE, CMD_LOAD, CMD_RESTART, CMD_SAVE, Complete, Death, HOLD_MODES, LevelInfo,
    PH_DONE, PH_FAILED, PH_IDLE, PH_PLAY, PH_SEARCH, R_LOAD, R_START, Reply, S_CP_FAILED,
    S_OK, State,
)

INFI = 1 << 30
MIN_HOLD_TICKS = 12      # legacy value of the naive baseline (tools/naive.py); unused by the new search

T_PENDING, T_OK, T_DEAD, T_MERGED, T_MDEAD, T_SUBDEAD = range(6)


# ---------------------------------------------------------------------------------
@dataclass
class Level:
    width: int   # candidates tried per node
    stage: int   # 0 coarse ladder, 1 + medium, 2 + micro
    prec: int    # state-key precision


LEVELS = [Level(3, 0, 0), Level(4, 1, 0), Level(6, 2, 0), Level(8, 2, 1),
          Level(12, 2, 1), Level(24, 2, 2), Level(1 << 30, 2, 2)]


@dataclass
class Config:
    ticks: int = 4              # base decision granularity (physics ticks)
    search_speed: float = 10.0  # game speed while searching
    play_speed: float = 1.0     # game speed while playing the found route
    use_cp: bool = True         # use snapshots when the mod supports them
    cp_budget: int = 256        # max live snapshots
    horizon: int = 64           # longest ladder segment (ticks)
    replay_mult: float = 3.0    # scripted replays run this much faster than exploration
    max_retries: int = 2        # retries of the same prefix before backtracking
    lag_ticks: int = 720        # nodes further behind than this get half width
    verify_backoff: int = 240   # ticks to back off when a found route fails to replay
    macro_depth: int = 6
    micro_window: int = 64      # micro segments only near a recent death
    save_every: float = 20.0
    log_every: float = 2.0

    @property
    def micro(self) -> int:
        return max(1, self.ticks // 2)


class Stats:
    def __init__(self) -> None:
        self.rollouts = 0
        self.deaths = 0
        self.pruned = 0
        self.merged = 0
        self.loads = 0
        self.restarts = 0
        self.replay_ticks = 0
        self.desyncs = 0
        self.widenings = 0
        self.nodes = 0


class Node:
    __slots__ = ("id", "parent", "prim", "tick", "y", "key", "ctx", "cp", "dead", "tried",
                 "child_of", "dead_from", "live_children", "picks", "cands", "cand_stage",
                 "score", "sig", "pct", "desync", "children", "run")

    def __init__(self, nid: int, parent: Optional["Node"], prim: Prim, tick: int) -> None:
        self.id = nid
        self.parent = parent
        self.prim = prim
        self.tick = tick
        self.y: Optional[float] = None
        self.key = None
        self.ctx = None
        self.cp: Optional[int] = None
        self.dead = False
        self.tried: Dict[Prim, int] = {}
        self.child_of: Dict[Prim, "Node"] = {}
        self.dead_from: Dict[bool, int] = {}
        self.live_children = 0
        self.picks = 0
        self.cands: List[Prim] = []
        self.cand_stage = -1
        self.score = 0.0
        self.sig: Optional[int] = None
        self.pct = 0.0
        self.desync = 0
        self.children: List["Node"] = []
        self.run = 0          # total ticks of the current run of identical input ending here


class Plan:
    """Run-length encoded hold/release schedule indexed by absolute physics tick."""

    def __init__(self, prims: List[Prim]) -> None:
        out: List[Prim] = []
        for p in prims:
            if p.dur <= 0:
                continue
            if out and out[-1].hold == p.hold:
                out[-1] = Prim(p.hold, out[-1].dur + p.dur)
            else:
                out.append(p)
        self.prims = out
        self.starts: List[int] = []
        t = 0
        for p in out:
            self.starts.append(t)
            t += p.dur
        self.total = t

    def at(self, tick: int) -> Tuple[bool, int]:
        if not self.prims:
            return False, 240
        if tick >= self.total:
            return self.prims[-1].hold, 240
        i = bisect_right(self.starts, tick) - 1
        p = self.prims[i]
        return p.hold, self.starts[i] + p.dur - tick


# ---------------------------------------------------------------------------------
def level_key(info: LevelInfo) -> str:
    if info.level_id > 0:
        return f"level_{info.level_id}"
    safe = re.sub(r"[^A-Za-z0-9_-]+", "_", info.name or "unnamed").strip("_") or "unnamed"
    return f"local_{safe}"


class PathStore:
    """Per-level JSON persistence (route + search tree so an interrupted search resumes)."""

    def __init__(self, data_dir: str, info: LevelInfo, log: Callable[[str], None]) -> None:
        self.dir = Path(data_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / f"{level_key(info)}.json"
        self.info = info
        self.log = log

    def load(self) -> Optional[dict]:
        if not self.path.exists():
            return None
        try:
            doc = json.loads(self.path.read_text("utf-8"))
        except Exception as e:  # noqa: BLE001
            self.log(f"saved path unreadable ({e}); ignoring")
            return None
        if doc.get("v") != 2:
            return None
        h = str(self.info.level_hash)
        if self.info.level_hash and doc.get("hash") not in (None, h):
            self.log("level string changed since the route was saved -> route invalidated")
            return None
        return doc

    def save(self, doc: dict) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(doc, separators=(",", ":")), "utf-8")
        os.replace(tmp, self.path)

    def drop_complete(self) -> None:
        doc = self.load()
        if doc and doc.get("complete"):
            doc["complete"] = False
            doc["plan"] = []
            self.save(doc)


# ---------------------------------------------------------------------------------
class Pathfinder:
    def __init__(self, cfg: Config, info: LevelInfo, store: Optional[PathStore] = None,
                 log: Callable[[str], None] = print, fresh: bool = False) -> None:
        self.cfg = cfg
        self.info = info
        self.store = store
        self.log = log
        self.dyn = Dynamics()
        self.stats = Stats()
        self.phase = PH_SEARCH
        self.use_cp = cfg.use_cp

        self.nodes: Dict[int, Node] = {}
        self._next_id = 0
        self._next_cp = 1
        self.root = self._new_node(None, Prim(False, 0), 0)
        self.level_idx = 0
        self.open: List[Tuple[int, float, int]] = []
        self.seen: Dict[tuple, Node] = {}
        self.macro: Dict[int, Prim] = {}
        self.cps: "OrderedDict[int, Node]" = OrderedDict()
        self.free_q: List[int] = []

        self.goal: Optional[Node] = None
        self.cursor: Optional[Node] = None
        self.script: Deque[Node] = deque()
        self.replay_node: Optional[Node] = None
        self.load_node: Optional[Node] = None
        self.script_from: Optional[Node] = None
        self.inflight: Optional[Tuple[Node, Prim, int, State]] = None

        self.plan: Optional[Plan] = None
        self.best_tick = 0
        self.best_pct = 0.0
        self.play_failures = 0
        self.repairs = 0
        self.cp_suspect = 0
        self.t0 = time.time()
        self._t_log = self.t0
        self._t_save = self.t0
        self.last: Optional[State] = None

        if store is not None and not fresh:
            doc = store.load()
            if doc:
                self._restore(doc)

    # ---------------------------------------------------------------- properties
    @property
    def L(self) -> Level:
        return LEVELS[self.level_idx]

    @property
    def done(self) -> bool:
        return self.phase in (PH_PLAY, PH_IDLE, PH_FAILED)

    # ---------------------------------------------------------------- tree helpers
    def _new_node(self, parent: Optional[Node], prim: Prim, tick: int) -> Node:
        n = Node(self._next_id, parent, prim, tick)
        self._next_id += 1
        self.nodes[n.id] = n
        self.stats.nodes += 1
        return n

    def _attach(self, node: Node, st: State) -> None:
        node.ctx = make_ctx(st, self.dyn.ux_for(st))
        node.y = st.y
        node.score = safety(node.ctx)
        node.sig = signature(st)
        node.pct = st.percent
        if node.key is None:
            node.key = state_key(st, self.L.prec)
        self.seen.setdefault(node.key, node)

    def _prims_to(self, node: Node) -> List[Prim]:
        out: List[Prim] = []
        n: Optional[Node] = node
        while n is not None and n.parent is not None:
            out.append(n.prim)
            n = n.parent
        return out[::-1]

    def _path(self, a: Node, goal: Node) -> List[Node]:
        out: List[Node] = []
        n: Optional[Node] = goal
        while n is not None and n is not a:
            out.append(n)
            n = n.parent
        if n is None:                       # `a` is not an ancestor: replay from the root
            out = []
            n = goal
            while n is not None and n.parent is not None:
                out.append(n)
                n = n.parent
        return out[::-1]

    def _width(self, n: Node) -> int:
        w = self.L.width
        if n.tick < self.best_tick - self.cfg.lag_ticks:
            w = max(1, w // 2)
        return w

    def _micro_ok(self, n: Node) -> bool:
        return self.level_idx >= 3 or any(v <= self.cfg.micro_window for v in n.dead_from.values())

    def _ensure_cands(self, n: Node) -> None:
        target = self.L.stage
        while n.cand_stage < target:
            s = n.cand_stage + 1
            if s >= 2 and not self._micro_ok(n):
                break
            lst = gen_stage(n.ctx, s, self.cfg, self.dyn)
            if s == 0 and n.sig is not None:
                mp = self.macro.get(n.sig)
                if mp is not None:
                    lst = [mp] + [p for p in lst if p != mp]
            have = set(n.cands)
            n.cands.extend(p for p in lst if p not in have)
            n.cand_stage = s

    def _first_viable(self, n: Node) -> Optional[Prim]:
        df = n.dead_from
        cont = n.parent is not None
        same = n.prim.hold
        cont_mode = n.ctx is not None and n.ctx.mode in CONT_MODES
        H = self.cfg.horizon
        for p in n.cands:
            if p in n.tried:
                continue
            if p.dur >= df.get(p.hold, INFI):
                continue
            # Extending the current run of identical input by <= horizon reaches a state the
            # run's first node can reach directly with one longer segment: skip the duplicate.
            if cont and p.hold == same and n.run + p.dur <= H and (not same or cont_mode):
                continue
            return p
        return None

    def _has_potential(self, n: Node) -> bool:
        if n.dead:
            return False
        if n.picks >= self._width(n):
            return False
        if n.ctx is None:
            return True
        self._ensure_cands(n)
        return self._first_viable(n) is not None

    def _pick(self, n: Node) -> Optional[Prim]:
        if n.picks >= self._width(n):
            return None
        self._ensure_cands(n)
        return self._first_viable(n)

    def _push(self, n: Node) -> None:
        heapq.heappush(self.open, (-n.tick, -n.score, n.id))

    def _pop_goal(self) -> Optional[Node]:
        while self.open:
            _, _, nid = heapq.heappop(self.open)
            n = self.nodes.get(nid)
            if n is None or n.dead or not self._has_potential(n):
                continue
            return n
        return None

    def _kill(self, node: Node) -> None:
        """Mark a dead end and propagate upwards while parents run out of options."""
        while node is not None and not node.dead:
            node.dead = True
            self.stats.pruned += 1
            self._free_cp(node)
            p = node.parent
            if p is None:
                break
            p.live_children -= 1
            if p.tried.get(node.prim) in (None, T_OK, T_PENDING):
                p.tried[node.prim] = T_SUBDEAD
            if self.macro.get(p.sig) == node.prim:
                self.macro.pop(p.sig, None)
            if p.live_children <= 0 and not p.dead and not self._has_potential(p):
                node = p
            else:
                break

    # ---------------------------------------------------------------- snapshots
    def _free_cp(self, node: Node) -> None:
        if node.cp is not None:
            self.cps.pop(node.cp, None)
            self.free_q.append(node.cp)
            node.cp = None

    def _drop_cp(self, node: Optional[Node]) -> None:
        if node is not None:
            self._free_cp(node)

    def _free_all_cps(self) -> None:
        for n in list(self.cps.values()):
            n.cp = None
        self.cps.clear()
        self.free_q.clear()

    def _assign_cp(self, node: Node, reply: Reply) -> None:
        cid = self._next_cp
        self._next_cp += 1
        node.cp = cid
        self.cps[cid] = node
        reply.cmd |= CMD_SAVE
        reply.cp_id = cid
        while len(self.cps) > self.cfg.cp_budget:
            old_id, old = self.cps.popitem(last=False)
            old.cp = None
            self.free_q.append(old_id)

    def _cp_failed(self) -> None:
        self.cp_suspect += 1
        if self.cp_suspect >= 3 and self.use_cp:
            self.log("snapshots unreliable -> falling back to restart + replay")
            self.use_cp = False
            self._free_all_cps()

    # ---------------------------------------------------------------- reply builders
    def _reply(self, hold: bool, interval: int, phase: int = PH_SEARCH, cmd: int = 0) -> Reply:
        r = Reply(jump=hold, phase=phase, cmd=cmd, interval=max(1, interval),
                  progress=self.best_pct, speed=self.cfg.search_speed)
        if self.free_q and phase == PH_SEARCH:
            r.cmd |= CMD_FREE
            r.free_id = self.free_q.pop()
        return r

    def _request(self, node: Node) -> Reply:
        """Ask the mod to reset the level so the game ends up at `node`."""
        self.goal = node
        self.inflight = None
        self.replay_node = None
        self.cursor = None
        a: Optional[Node] = None
        if self.use_cp:
            a = node
            while a is not None and a.cp is None:
                a = a.parent
            if a is self.root:
                a = None
        r = self._reply(False, 1)
        if a is not None:
            self.cps.move_to_end(a.cp)  # type: ignore[arg-type]
            r.cmd |= CMD_LOAD
            r.cp_id = a.cp  # type: ignore[assignment]
            self.load_node = a
            self.stats.loads += 1
            self.stats.replay_ticks += node.tick - a.tick
        else:
            r.cmd |= CMD_RESTART
            self.load_node = None
            self.stats.restarts += 1
            self.stats.replay_ticks += node.tick
        return r

    def _fail(self) -> Reply:
        self.phase = PH_FAILED
        self.log(f"NO ROUTE FOUND (best {self.best_pct:.1f}%, {self.stats.rollouts} rollouts)")
        self._save(force=True)
        return Reply(phase=PH_FAILED, progress=self.best_pct, speed=1.0)

    # ---------------------------------------------------------------- entry points
    def on_state(self, st: State) -> Reply:
        self.last = st
        if st.status == S_CP_FAILED:
            self._cp_failed()
        if st.percent > self.best_pct and self.phase == PH_SEARCH:
            self.best_pct = st.percent
        self._tick_housekeeping()
        if self.phase == PH_PLAY:
            return self._play_state(st)
        if self.phase != PH_SEARCH:
            return Reply(phase=self.phase, progress=self.best_pct, speed=1.0)
        if st.reason in (R_START, R_LOAD):
            return self._on_reset(st)
        if self.inflight is None:
            return self._request(self.goal or self.root)
        return self._on_boundary(st)

    def on_death(self, d: Death) -> Reply:
        if self.phase == PH_PLAY:
            return self._play_death(d)
        if self.phase != PH_SEARCH:
            return Reply(phase=self.phase, progress=self.best_pct, speed=1.0)
        self.stats.deaths += 1
        self.best_pct = max(self.best_pct, d.percent)
        self.best_tick = max(self.best_tick, d.tick)
        inf, self.inflight = self.inflight, None
        if inf is None:
            return self._request(self.goal or self.root)
        parent, prim, t0, _ = inf
        if self.replay_node is not None:
            node, self.replay_node = self.replay_node, None
            return self._desync(node)
        offset = d.tick - t0
        parent.tried[prim] = T_DEAD
        parent.dead_from[prim.hold] = min(parent.dead_from.get(prim.hold, INFI), offset + 1)
        if parent.live_children <= 0 and not self._has_potential(parent):
            self._kill(parent)
        self._tick_housekeeping()
        return self._switch()

    def on_complete(self, c: Complete) -> Reply:
        if self.phase == PH_PLAY:
            self.log(f"route verified at normal speed (attempt tick {c.tick}). Done.")
            self.phase = PH_IDLE
            self._save(force=True, verified=True)
            return Reply(phase=PH_IDLE, progress=100.0, speed=1.0)
        if self.phase != PH_SEARCH or self.inflight is None:
            return Reply(phase=self.phase, progress=self.best_pct, speed=1.0)
        parent, prim, t0, _ = self.inflight
        self.inflight = None
        final = Prim(prim.hold, max(1, c.tick - t0 + 1))
        prims = self._prims_to(parent) + [final]
        self.plan = Plan(prims)
        self.best_pct = 100.0
        el = time.time() - self.t0
        self.log(f"ROUTE FOUND in {el:.1f}s: {self.plan.total} ticks ({self.plan.total / 240:.1f}s), "
                 f"{len(self.plan.prims)} input changes | {self._stat_line()}")
        self.phase = PH_PLAY
        self.play_failures = 0
        self._free_all_cps()
        self.replay_node = None
        self._save(force=True)
        return Reply(phase=PH_DONE, cmd=CMD_RESTART, progress=100.0, speed=self.cfg.play_speed)

    def on_bye(self) -> None:
        self._save(force=True)

    def reset_session(self) -> None:
        """The level was closed and re-opened: forget everything tied to the old game instance."""
        self.inflight = None
        self.replay_node = None
        self.cursor = None
        self.load_node = None
        self.script_from = None
        self.script.clear()
        self.goal = None
        self._free_all_cps()

    # ---------------------------------------------------------------- search flow
    def _on_reset(self, st: State) -> Reply:
        self.inflight = None
        self.replay_node = None
        self.stats.rollouts += 1
        if self.root.ctx is None:
            self._attach(self.root, st)
        goal = self.goal
        if goal is None:                       # fresh game instance: continue where the tree left off
            goal = self._pop_goal() or self.root
        self.goal = goal
        a = self.load_node
        self.load_node = None
        self.script_from = None
        if st.reason == R_LOAD and st.status == S_OK and a is not None and st.tick == a.tick:
            self.cursor = a
            self.script_from = a
            if a.ctx is None:
                self._attach(a, st)
            self.script = deque(self._path(a, goal))
        else:
            if a is not None:                      # asked for a snapshot but got a restart
                self._drop_cp(a)
            self.cursor = self.root
            self.script = deque(self._path(self.root, goal))
        return self._script_step(st)

    def _script_step(self, st: State) -> Reply:
        if not self.script:
            node = self.cursor
            assert node is not None
            return self._arrived(node, st)
        nxt = self.script.popleft()
        self.replay_node = nxt
        self.inflight = (self.cursor, nxt.prim, st.tick, st)  # type: ignore[assignment]
        r = self._reply(nxt.prim.hold, nxt.prim.dur)
        r.speed = min(60.0, self.cfg.search_speed * self.cfg.replay_mult)
        return r

    def _on_boundary(self, st: State) -> Reply:
        assert self.inflight is not None
        parent, prim, t0, st0 = self.inflight
        self.inflight = None
        if st.tick > 0:
            self.best_tick = max(self.best_tick, st.tick)

        # --- replaying a known path to reach the goal ------------------------------
        if self.replay_node is not None:
            node, self.replay_node = self.replay_node, None
            if st.tick != node.tick or (node.y is not None and abs(st.y - node.y) > 8.0):
                return self._desync(node)
            if node.ctx is None:
                self._attach(node, st)
            self.cursor = node
            r = self._script_step(st)
            if (self.use_cp and node.cp is None and node.tick > 0 and not r.cmd & (CMD_LOAD | CMD_RESTART | CMD_SAVE)
                    and not node.dead and self._has_potential(node)):
                self._assign_cp(node, r)
                self._push(node)
            return r

        # --- exploring: a fresh segment finished -----------------------------------
        actual = st.tick - t0
        if actual <= 0:
            return self._request(self.goal or self.root)
        self.dyn.observe(st0, prim.hold, actual, st)
        eff = prim if actual == prim.dur else Prim(prim.hold, actual)
        key = state_key(st, self.L.prec)
        other = self.seen.get(key)
        if other is not None:
            parent.tried[prim] = T_MDEAD if other.dead else T_MERGED
            parent.picks = max(0, parent.picks - 1)       # a merge is not a new branch
            self.stats.merged += 1
            if self._has_potential(parent):
                self._push(parent)
            elif parent.live_children <= 0:
                self._kill(parent)
            return self._switch()

        child = self._new_node(parent, eff, st.tick)
        child.key = key
        child.run = parent.run + eff.dur if (parent.parent is not None and parent.prim.hold == eff.hold) else eff.dur
        self._attach(child, st)
        parent.children.append(child)
        parent.live_children += 1
        parent.tried[prim] = T_OK
        parent.child_of[prim] = child
        if eff != prim:
            parent.tried[eff] = T_OK
            parent.child_of[eff] = child
        self.seen[key] = child
        self._macro_update(child)
        return self._expand(child, st)

    def _macro_update(self, child: Node) -> None:
        n, last = child, child
        for _ in range(self.cfg.macro_depth):
            if n.parent is None:
                return
            last, n = n, n.parent
        if n.sig is not None:
            self.macro[n.sig] = last.prim

    def _arrived(self, node: Node, st: State) -> Reply:
        self.cursor = None
        if node.ctx is None:
            self._attach(node, st)
        else:
            self.seen.setdefault(node.key or state_key(st, self.L.prec), node)
        return self._expand(node, st)

    def _expand(self, node: Node, st: State) -> Reply:
        prim = self._pick(node)
        if prim is None:
            if node.live_children <= 0:
                self._kill(node)
            return self._switch()
        node.picks += 1
        node.tried[prim] = T_PENDING
        r = self._reply(prim.hold, prim.dur)
        if self._has_potential(node):
            if self.use_cp and node.cp is None and node.tick > 0:
                self._assign_cp(node, r)
            self._push(node)
        self.inflight = (node, prim, st.tick, st)
        self.replay_node = None
        return r

    def _switch(self) -> Reply:
        node = self._pop_goal()
        while node is None:
            if self.level_idx + 1 >= len(LEVELS):
                return self._fail()
            self._widen()
            node = self._pop_goal()
        return self._request(node)

    def _widen(self) -> None:
        old = self.L
        self.level_idx += 1
        self.stats.widenings += 1
        new = self.L
        self.log(f"search stalled -> widening to level {self.level_idx}/{len(LEVELS) - 1} "
                 f"(width {new.width if new.width < 1000 else 'all'}, stage {new.stage}, precision {new.prec}) "
                 f"| {self._stat_line()}")
        if new.prec != old.prec:
            self.seen.clear()
        for n in self.nodes.values():
            n.dead = False
            n.picks = 0
            for p, v in list(n.tried.items()):
                if v == T_SUBDEAD:
                    n.tried[p] = T_OK
                elif v in (T_MERGED, T_MDEAD, T_PENDING):
                    del n.tried[p]
            n.live_children = len(n.children)
        self.open = []
        for n in self.nodes.values():
            if self._has_potential(n):
                self._push(n)

    # ---------------------------------------------------------------- desync / retries
    def _desync(self, node: Node) -> Reply:
        self.stats.desyncs += 1
        node.desync += 1
        self.log(f"desync while replaying to tick {node.tick} (retry {node.desync}/{self.cfg.max_retries})")
        if self.script_from is not None:
            self._drop_cp(self.script_from)
            self._cp_failed()
        if node.desync <= self.cfg.max_retries:
            return self._request(self.goal or self.root)
        self._kill(node)
        return self._switch()

    # ---------------------------------------------------------------- play phase
    def _play_state(self, st: State) -> Reply:
        assert self.plan is not None
        hold, remain = self.plan.at(st.tick)
        return Reply(jump=hold, phase=PH_PLAY, interval=min(remain, 240), progress=st.percent,
                     speed=self.cfg.play_speed)

    def _play_death(self, d: Death) -> Reply:
        self.play_failures += 1
        self.best_pct = max(self.best_pct, d.percent)
        if self.play_failures <= self.cfg.max_retries:
            self.log(f"replay died at tick {d.tick} ({d.percent:.1f}%): retry {self.play_failures}/"
                     f"{self.cfg.max_retries} (random triggers / flaky objects?)")
            return Reply(phase=PH_PLAY, cmd=CMD_RESTART, speed=self.cfg.play_speed, progress=d.percent)
        return self._repair(d)

    def _repair(self, d: Death) -> Reply:
        """A route found with snapshots does not hold up from a clean start -> re-search
        from a verified ancestor with restart+replay only (no snapshots)."""
        self.repairs += 1
        if self.repairs > 4 or self.plan is None:
            return self._fail()
        self.log(f"route failed verification at tick {d.tick}; re-searching from an earlier point "
                 f"without snapshots (repair {self.repairs})")
        self.use_cp = False
        plan = self.plan
        self.plan = None
        self._free_all_cps()
        self.nodes.clear()
        self.seen.clear()
        self.open = []
        self._next_id = 0
        self.root = self._new_node(None, Prim(False, 0), 0)
        limit = d.tick - self.cfg.verify_backoff
        chain = [self.root]
        t = 0
        for p in plan.prims:
            if t + p.dur > limit:
                break
            n = self._new_node(chain[-1], p, t + p.dur)
            n.run = chain[-1].run + p.dur if (chain[-1].parent is not None and chain[-1].prim.hold == p.hold) else p.dur
            chain[-1].children.append(n)
            chain[-1].live_children = 1
            chain[-1].tried[p] = T_OK
            chain[-1].child_of[p] = n
            chain.append(n)
            t += p.dur
        for n in chain:
            self._push(n)
        self.level_idx = 0
        self.phase = PH_SEARCH
        self.play_failures = 0
        if self.store:
            self.store.drop_complete()
        return self._request(chain[-1])

    # ---------------------------------------------------------------- persistence / logs
    def _stat_line(self) -> str:
        s = self.stats
        return (f"rollouts {s.rollouts} deaths {s.deaths} pruned {s.pruned} merged {s.merged} "
                f"loads {s.loads} restarts {s.restarts} replay {s.replay_ticks / 1000:.0f}k ticks")

    def _tick_housekeeping(self) -> None:
        now = time.time()
        if now - self._t_log >= self.cfg.log_every and self.phase == PH_SEARCH:
            self._t_log = now
            alive = sum(1 for n in self.nodes.values() if not n.dead)
            self.log(f"[{now - self.t0:6.1f}s] best {self.best_pct:5.1f}% | L{self.level_idx} "
                     f"| nodes {alive}/{len(self.nodes)} open {len(self.open)} cps {len(self.cps)} "
                     f"| {self._stat_line()}")
        if now - self._t_save >= self.cfg.save_every:
            self._save()

    def _save(self, force: bool = False, verified: bool = False) -> None:
        if self.store is None:
            return
        now = time.time()
        if not force and now - self._t_save < self.cfg.save_every:
            return
        self._t_save = now
        doc: dict = {
            "v": 2, "level_id": self.info.level_id, "name": self.info.name,
            "hash": str(self.info.level_hash), "ticks": self.cfg.ticks,
            "complete": self.plan is not None, "verified": verified,
            "best_pct": round(self.best_pct, 2),
            "plan": [[1 if p.hold else 0, p.dur] for p in self.plan.prims] if self.plan else [],
            "saved_at": int(now),
        }
        alive = [n for n in self.nodes.values() if not n.dead]
        if self.plan is None and 0 < len(alive) <= 200_000:
            rows = []
            for n in alive:
                tried = [[1 if p.hold else 0, p.dur, v] for p, v in n.tried.items()
                         if v in (T_OK, T_DEAD, T_SUBDEAD)]
                rows.append([n.id, n.parent.id if n.parent else -1, 1 if n.prim.hold else 0,
                             n.prim.dur, n.tick, n.y, round(n.score, 2), n.picks, tried,
                             {("1" if k else "0"): v for k, v in n.dead_from.items()}])
            doc["tree"] = rows
        try:
            self.store.save(doc)
        except OSError as e:
            self.log(f"could not save path: {e}")

    def _restore(self, doc: dict) -> None:
        assert self.store is not None
        if doc.get("complete") and doc.get("plan"):
            self.plan = Plan([Prim(bool(h), d) for h, d in doc["plan"]])
            self.phase = PH_PLAY
            self.best_pct = 100.0
            self.log(f"loaded saved route for '{self.info.name}': {self.plan.total} ticks - playing instantly")
            return
        rows = doc.get("tree")
        self.best_pct = float(doc.get("best_pct", 0.0))
        if not rows:
            return
        by_id: Dict[int, Node] = {}
        self.nodes.clear()
        self._next_id = 0
        for r in rows:
            nid, pid, hold, dur, tick, y, score, picks, tried, dfrom = r
            n = Node(nid, None, Prim(bool(hold), dur), tick)
            n.y, n.score, n.picks = y, score, picks
            for h, d, v in tried:
                n.tried[Prim(bool(h), d)] = v
            n.dead_from = {k == "1": v for k, v in dfrom.items()}
            by_id[nid] = n
            self.nodes[nid] = n
            self._next_id = max(self._next_id, nid + 1)
        for r in rows:
            n, pid = by_id[r[0]], r[1]
            if pid >= 0 and pid in by_id:
                n.parent = by_id[pid]
                by_id[pid].children.append(n)
                by_id[pid].live_children += 1
                by_id[pid].child_of[n.prim] = n
        self.root = by_id.get(0) or self.root
        for nid in sorted(by_id):
            n = by_id[nid]
            par = n.parent
            if par is not None:
                n.run = par.run + n.prim.dur if (par.parent is not None and par.prim.hold == n.prim.hold) else n.prim.dur
        self.best_tick = max(n.tick for n in self.nodes.values())
        self.open = []
        for n in self.nodes.values():
            self._push(n)
        self.log(f"resumed search tree: {len(self.nodes)} nodes, best {self.best_pct:.1f}%")
