"""
GD AI Bridge - wire protocol, version 2 (little-endian, no padding).

MUST stay in sync with mod/src/protocol.hpp.

Frame layout
------------
    u32 magic   = 0x49414447 ("GDAI" on the wire)
    u8  version = 2
    u8  type    (MSG_*)
    u16 flags   (reserved, 0)
    u32 length  (payload bytes that follow)

Messages
--------
    mod -> py   MSG_LEVEL     level metadata (sent when a PlayLayer starts)
    mod -> py   MSG_STATE     player state + nearby objects (decision point)
    mod -> py   MSG_DEATH     player died (mod blocks until REPLY)
    mod -> py   MSG_COMPLETE  level end reached (mod blocks until REPLY)
    mod -> py   MSG_BYE       PlayLayer closed
    py  -> mod  MSG_REPLY     answer to STATE / DEATH / COMPLETE

Only numpy is required.
"""
from __future__ import annotations

import socket
import struct
from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np

PORT = 47635
MAGIC = 0x49414447
VERSION = 2
TPS = 240  # physics ticks per second in GD 2.2

HEADER = struct.Struct("<IBBHI")

MSG_LEVEL = 1
MSG_STATE = 2
MSG_DEATH = 3
MSG_COMPLETE = 4
MSG_REPLY = 5
MSG_BYE = 6

# ---- player modes -----------------------------------------------------------
MODE_CUBE, MODE_SHIP, MODE_BALL, MODE_UFO = 0, 1, 2, 3
MODE_WAVE, MODE_ROBOT, MODE_SPIDER, MODE_SWING = 4, 5, 6, 7
MODE_NAMES = ["cube", "ship", "ball", "ufo", "wave", "robot", "spider", "swing"]
# Modes where holding/releasing is a continuous control (ship / wave / swing).
HOLD_MODES = frozenset({1, 4, 7})

# ---- player flags -----------------------------------------------------------
F_UPSIDE = 1 << 0
F_GROUND = 1 << 1
F_MINI = 1 << 2
F_DUAL = 1 << 3
F_DASH = 1 << 4
F_HELD = 1 << 5
F_MIRROR = 1 << 6
F_PLATFORMER = 1 << 7

# ---- why a STATE was sent ---------------------------------------------------
R_PERIODIC = 0  # the previously requested interval elapsed
R_EVENT = 1     # portal / mode / speed / size / gravity changed -> forced decision
R_START = 2     # level (re)started from tick 0
R_LOAD = 3      # a snapshot was restored

# ---- status byte of STATE ---------------------------------------------------
S_OK = 0
S_CP_MISSING = 1   # LOAD asked for an unknown/evicted snapshot -> restarted from 0
S_CP_FAILED = 2
S_NO_CP = 3        # snapshots unavailable (disabled in settings)

# ---- phases -----------------------------------------------------------------
PH_IDLE = 0
PH_SEARCH = 1
PH_PLAY = 2
PH_FAILED = 3
PH_DONE = 4  # route found; mod restarts the level and switches to PLAY

# ---- reply commands (bit flags) --------------------------------------------
CMD_NONE = 0
CMD_SAVE = 1     # snapshot the current tick as cp_id (before input is applied)
CMD_LOAD = 2     # reset the level and restore snapshot cp_id
CMD_RESTART = 4  # reset the level to tick 0
CMD_FREE = 8     # free snapshot free_id

# ---- object types -----------------------------------------------------------
OT_SOLID = 0
OT_HAZARD = 1
OT_ORB = 2
OT_PAD = 3
OT_PORTAL_MODE = 4
OT_PORTAL_GRAV = 5
OT_PORTAL_SIZE = 6
OT_PORTAL_SPEED = 7
OT_PORTAL_OTHER = 8
OT_SLOPE = 9
OT_COIN = 10
OT_OTHER = 11

OBJ_DTYPE = np.dtype(
    [
        ("x0", "<f4"), ("y0", "<f4"), ("x1", "<f4"), ("y1", "<f4"),
        ("id", "<u2"), ("type", "u1"), ("flags", "u1"),
    ]
)
assert OBJ_DTYPE.itemsize == 20

_LEVEL = struct.Struct("<IiQBBHIf")
_STATE = struct.Struct("<II8f4B3fBBH")
_DEATH = struct.Struct("<IIfffHBB")
_COMPLETE = struct.Struct("<IIf")
_REPLY = struct.Struct("<BBBBHHfii")


# ---- dataclasses ------------------------------------------------------------
@dataclass
class LevelInfo:
    proto: int = VERSION
    level_id: int = 0
    level_hash: int = 0
    kind: int = 0          # 0 = online/saved level, 1 = local editor level
    platformer: bool = False
    tps: int = TPS
    length: float = 0.0
    name: str = ""


@dataclass
class State:
    tick: int
    attempt: int
    x: float
    y: float
    yvel: float
    speed: float
    size: float
    percent: float
    hit_w: float
    hit_h: float
    mode: int
    flags: int
    reason: int
    status: int
    y2: float = 0.0
    yvel2: float = 0.0
    x2: float = 0.0
    mode2: int = 0
    flags2: int = 0
    objs: np.ndarray = field(default_factory=lambda: np.zeros(0, OBJ_DTYPE))

    @property
    def upside(self) -> bool:
        return bool(self.flags & F_UPSIDE)

    @property
    def ground(self) -> bool:
        return bool(self.flags & F_GROUND)

    @property
    def held(self) -> bool:
        return bool(self.flags & F_HELD)

    @property
    def dual(self) -> bool:
        return bool(self.flags & F_DUAL)


@dataclass
class Death:
    tick: int
    attempt: int
    x: float
    y: float
    percent: float
    killer_id: int = 0
    killer_type: int = 0


@dataclass
class Complete:
    tick: int
    attempt: int
    percent: float


@dataclass
class Reply:
    jump: bool = False
    phase: int = PH_IDLE
    cmd: int = CMD_NONE
    interval: int = 4
    progress: float = 0.0   # percent 0..100
    speed: float = 1.0      # game speed multiplier
    cp_id: int = -1
    free_id: int = -1

    def pack(self) -> bytes:
        payload = _REPLY.pack(
            1 if self.jump else 0,
            self.phase,
            self.cmd,
            0,
            max(1, min(0xFFFF, int(self.interval))),
            max(0, min(10000, int(round(self.progress * 100)))),
            float(self.speed),
            int(self.cp_id),
            int(self.free_id),
        )
        return frame(MSG_REPLY, payload)


# ---- framing ----------------------------------------------------------------
def frame(msg_type: int, payload: bytes) -> bytes:
    return HEADER.pack(MAGIC, VERSION, msg_type, 0, len(payload)) + payload


def recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("peer closed the connection")
        buf += chunk
    return bytes(buf)


def read_frame(sock: socket.socket) -> Tuple[int, bytes]:
    magic, version, mtype, _flags, length = HEADER.unpack(recv_exact(sock, HEADER.size))
    if magic != MAGIC:
        raise ValueError(f"bad magic 0x{magic:08x}")
    if version != VERSION:
        raise ValueError(f"protocol version mismatch: mod={version} python={VERSION}")
    if length > 8 * 1024 * 1024:
        raise ValueError("frame too large")
    return mtype, recv_exact(sock, length) if length else b""


# ---- decoders (mod -> py) ---------------------------------------------------
def decode_level(p: bytes) -> LevelInfo:
    proto, lid, h, kind, plat, nlen, tps, length = _LEVEL.unpack_from(p, 0)
    name = p[_LEVEL.size:_LEVEL.size + nlen].decode("utf-8", "replace")
    return LevelInfo(proto, lid, h, kind, bool(plat), tps, length, name)


def decode_state(p: bytes) -> State:
    f = _STATE.unpack_from(p, 0)
    (tick, attempt, x, y, yvel, speed, size, percent, hw, hh,
     mode, flags, reason, status, y2, yvel2, x2, mode2, flags2, n) = f
    off = _STATE.size
    objs = np.frombuffer(p, dtype=OBJ_DTYPE, count=n, offset=off).copy() if n else np.zeros(0, OBJ_DTYPE)
    return State(tick, attempt, x, y, yvel, speed, size, percent, hw, hh,
                 mode, flags, reason, status, y2, yvel2, x2, mode2, flags2, objs)


def decode_death(p: bytes) -> Death:
    tick, attempt, x, y, pct, kid, ktype, _ = _DEATH.unpack_from(p, 0)
    return Death(tick, attempt, x, y, pct, kid, ktype)


def decode_complete(p: bytes) -> Complete:
    return Complete(*_COMPLETE.unpack_from(p, 0))


# ---- encoders (used by the mock mod / tests; mirror of the C++ writer) ------
def encode_level(li: LevelInfo) -> bytes:
    name = li.name.encode("utf-8")[:255]
    body = _LEVEL.pack(li.proto, li.level_id, li.level_hash & 0xFFFFFFFFFFFFFFFF, li.kind,
                       1 if li.platformer else 0, len(name), li.tps, li.length)
    return frame(MSG_LEVEL, body + name)


def encode_state(s: State) -> bytes:
    objs = np.ascontiguousarray(s.objs, dtype=OBJ_DTYPE)
    body = _STATE.pack(s.tick, s.attempt, s.x, s.y, s.yvel, s.speed, s.size, s.percent,
                       s.hit_w, s.hit_h, s.mode, s.flags, s.reason, s.status,
                       s.y2, s.yvel2, s.x2, s.mode2, s.flags2, len(objs))
    return frame(MSG_STATE, body + objs.tobytes())


def encode_death(d: Death) -> bytes:
    return frame(MSG_DEATH, _DEATH.pack(d.tick, d.attempt, d.x, d.y, d.percent,
                                        d.killer_id, d.killer_type, 0))


def encode_complete(c: Complete) -> bytes:
    return frame(MSG_COMPLETE, _COMPLETE.pack(c.tick, c.attempt, c.percent))


def encode_bye() -> bytes:
    return frame(MSG_BYE, b"")


def decode_reply(p: bytes) -> Reply:
    jump, phase, cmd, _r, interval, prog, speed, cp, fr = _REPLY.unpack_from(p, 0)
    return Reply(bool(jump), phase, cmd, interval, prog / 100.0, speed, cp, fr)
