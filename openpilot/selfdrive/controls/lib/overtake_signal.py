"""RAM-only IPC channel for overtake_v2 (modeld <-> plannerd).

Uses two single-writer keys in Params("/dev/shm/params") so modeld and plannerd
never race on the same key:
  - OvertakeV2Signal:  modeld (overtake_v2) -> plannerd (overtake_boost)
  - OvertakeV2Context: plannerd (overtake_boost) -> modeld (overtake_v2)

Design guarantees:
  - F16 ALL-OFF: zero IPC writes/heartbeats when OvertakeV2Mode == 0.
  - Strictly monotonic timestamps (time.monotonic()) for TTL & session ordering.
  - Zero file I/O (no /dev/shm/*.json files, no open(), no print()).
  - Full exception isolation so IPC failures never disrupt modeld or plannerd.
"""

from dataclasses import dataclass
import json
import math
import time
from typing import Any, Callable

try:
  from openpilot.common.params import Params as _OpParams
except Exception:
  _OpParams = None


PARAMS_MEMORY_PATH = "/dev/shm/params"
OVERTAKE_SIGNAL_KEY = "OvertakeV2Signal"
OVERTAKE_CONTEXT_KEY = "OvertakeV2Context"

SIGNAL_STATE_OFF = "off"
SIGNAL_STATE_ACTIVE = "active"
SIGNAL_STATE_COAST = "coast"
VALID_SIGNAL_STATES = (SIGNAL_STATE_OFF, SIGNAL_STATE_ACTIVE, SIGNAL_STATE_COAST)

IPC_HEARTBEAT_S = 1.0
IPC_POLL_INTERVAL_S = 0.2
IPC_TTL_S = 2.5
MODE_POLL_INTERVAL_S = 1.0

KPH_TO_MS = 1.0 / 3.6
MS_TO_KPH = 3.6


def clip_float(val: float, lo: float, hi: float) -> float:
  """Pure-Python scalar clamp (hot-loop safe, zero NumPy overhead)."""
  if not math.isfinite(val):
    return lo
  if val < lo:
    return lo
  if val > hi:
    return hi
  return float(val)


def finite_float(val: Any, default: float = 0.0) -> float:
  """Convert value to a finite float, returning default on None/NaN/Inf/type errors."""
  try:
    f = float(val)
    return f if math.isfinite(f) else default
  except (TypeError, ValueError):
    return default


def boottime_ns() -> int:
  """Return CLOCK_BOOTTIME nanoseconds (matches CAN stockLaneGeometry.receivedMonoTime)."""
  clock_id = getattr(time, "CLOCK_BOOTTIME", None)
  if clock_id is not None and hasattr(time, "clock_gettime_ns"):
    try:
      return int(time.clock_gettime_ns(clock_id))
    except OSError:
      pass
  return time.monotonic_ns()


def make_memory_params(params_memory: Any = None) -> Any:
  """Create Params('/dev/shm/params') safely, returning None if unavailable."""
  if params_memory is not None:
    return params_memory
  if _OpParams is None:
    return None
  try:
    return _OpParams(PARAMS_MEMORY_PATH)
  except Exception:
    return None


def make_persistent_params(params: Any = None) -> Any:
  """Create persistent Params() safely, returning None if unavailable."""
  if params is not None:
    return params
  if _OpParams is None:
    return None
  try:
    return _OpParams()
  except Exception:
    return None


def _decode_raw(raw: Any) -> str | None:
  if raw is None:
    return None
  if isinstance(raw, bytes):
    try:
      return raw.decode("utf-8")
    except UnicodeDecodeError:
      return None
  if isinstance(raw, str):
    return raw
  return None


@dataclass(frozen=True)
class BoostSignal:
  """Decoded boost & blinker command sent from overtake_v2 (modeld) to plannerd / blink_source."""
  state: str = SIGNAL_STATE_OFF
  session_id: int = 0
  session_start_mono: float = 0.0
  updated_mono: float = 0.0
  boost_kph: float = 0.0
  mode: int = 0
  expired: bool = True
  blinker_dir: int = 0


@dataclass(frozen=True)
class PlannerContext:
  """Decoded planner context sent from overtake_boost (plannerd) to overtake_v2 (modeld)."""
  updated_mono: float = 0.0
  navi_motorway: bool | None = None
  e2e_stop: bool = False
  traffic_red: bool = False
  selfdrive_enabled: bool = True
  planner_fcw: bool = False
  expired: bool = True


class OvertakeSignalWriter:
  """Writes OvertakeV2Signal on state change + 1.0s heartbeat; zero writes when OFF (F16)."""

  def __init__(self, params_memory: Any = None, clock: Callable[[], float] = time.monotonic):
    self._pm = make_memory_params(params_memory)
    self._clock = clock
    self._last_write_mono: float = -1e9
    self._last_signature: tuple[Any, ...] | None = None
    self._ever_active: bool = False
    self.write_count: int = 0

  def publish(
    self,
    *,
    mode: int,
    state: str,
    session_id: int,
    session_start_mono: float,
    boost_kph: float,
    blinker_dir: int = 0,
    force: bool = False,
    now: float | None = None,
  ) -> bool:
    """Publish boost/blinker signal to /dev/shm/params. Returns True if a write occurred."""
    if self._pm is None:
      return False

    t_now = self._clock() if now is None else float(now)
    if not math.isfinite(t_now):
      return False

    safe_state = state if state in VALID_SIGNAL_STATES else SIGNAL_STATE_OFF
    safe_mode = int(mode) if isinstance(mode, int) else 0
    safe_bdir = int(blinker_dir) if blinker_dir in (0, 1, 2) else 0

    # F16 ALL-OFF guarantee: never write or heartbeat while mode == 0,
    # except a single final OFF flush if a session had previously been active.
    if safe_mode == 0:
      if not self._ever_active:
        return False
      safe_state = SIGNAL_STATE_OFF
      safe_bdir = 0
      self._ever_active = False
      force = True
    elif safe_state != SIGNAL_STATE_OFF or safe_bdir != 0:
      self._ever_active = True

    safe_boost = clip_float(finite_float(boost_kph, 0.0), 0.0, 20.0)
    sig = (safe_mode, safe_state, int(session_id), round(safe_boost, 2), safe_bdir)
    changed = (sig != self._last_signature)
    heartbeat_due = (
      safe_mode != 0
      and (safe_state != SIGNAL_STATE_OFF or safe_bdir != 0)
      and (t_now - self._last_write_mono) >= IPC_HEARTBEAT_S
    )

    if not (force or changed or heartbeat_due):
      return False

    payload = {
      "state": safe_state,
      "session_id": int(session_id),
      "session_start_mono": finite_float(session_start_mono, 0.0),
      "updated_mono": t_now,
      "boost_kph": safe_boost,
      "mode": safe_mode,
      "bdir": safe_bdir,
    }
    try:
      self._pm.put(OVERTAKE_SIGNAL_KEY, json.dumps(payload, separators=(",", ":")))
      self._last_write_mono = t_now
      self._last_signature = sig
      self.write_count += 1
      return True
    except Exception:
      return False


class OvertakeSignalReader:
  """Polls OvertakeV2Signal at 5Hz (0.2s) and enforces 2.5s TTL fail-closed OFF."""

  def __init__(self, params_memory: Any = None, clock: Callable[[], float] = time.monotonic):
    self._pm = make_memory_params(params_memory)
    self._clock = clock
    self._last_poll_mono: float = -1e9
    self._cached: BoostSignal = BoostSignal()
    self._mode_cache: int = 0
    self._last_mode_poll_mono: float = -1e9
    self._last_mode_params_id: int = 0

  def reset(self) -> None:
    self._last_poll_mono = -1e9
    self._cached = BoostSignal()
    self._mode_cache = 0
    self._last_mode_poll_mono = -1e9
    self._last_mode_params_id = 0

  def _refresh_params(self, params: Any, now: float | None = None) -> int:
    """1s cached reader for OvertakeV2Mode (avoids per-tick Params DB reads in hot loops)."""
    if params is None:
      self._mode_cache = 0
      return 0
    t_now = self._clock() if now is None else float(now)
    if not math.isfinite(t_now):
      return 0
    pid = id(params)
    if (
      pid != self._last_mode_params_id
      or (t_now - self._last_mode_poll_mono) >= MODE_POLL_INTERVAL_S
      or t_now < self._last_mode_poll_mono
    ):
      self._last_mode_poll_mono = t_now
      self._last_mode_params_id = pid
      try:
        self._mode_cache = int(params.get_int("OvertakeV2Mode"))
      except Exception:
        self._mode_cache = 0
    return self._mode_cache

  def read(self, now: float | None = None, *, force: bool = False) -> BoostSignal:
    t_now = self._clock() if now is None else float(now)
    if not math.isfinite(t_now) or self._pm is None:
      self._cached = BoostSignal()
      return self._cached

    if force or (t_now - self._last_poll_mono) >= IPC_POLL_INTERVAL_S or t_now < self._last_poll_mono:
      self._last_poll_mono = t_now
      self._cached = self._read_now(t_now)
    else:
      # Still check TTL on cached signal every tick so expiration is immediate.
      age = t_now - self._cached.updated_mono
      if not self._cached.expired and (age < -0.5 or age > IPC_TTL_S):
        self._cached = BoostSignal(
          state=SIGNAL_STATE_OFF,
          session_id=self._cached.session_id,
          session_start_mono=self._cached.session_start_mono,
          updated_mono=self._cached.updated_mono,
          boost_kph=0.0,
          mode=self._cached.mode,
          expired=True,
        )
    return self._cached

  def _read_now(self, t_now: float) -> BoostSignal:
    try:
      raw = _decode_raw(self._pm.get(OVERTAKE_SIGNAL_KEY))
      if not raw:
        return BoostSignal()
      data = json.loads(raw)
      if not isinstance(data, dict):
        return BoostSignal()
      state = str(data.get("state", SIGNAL_STATE_OFF))
      if state not in VALID_SIGNAL_STATES:
        state = SIGNAL_STATE_OFF
      session_id = int(data.get("session_id", 0))
      session_start = finite_float(data.get("session_start_mono", 0.0), 0.0)
      updated = finite_float(data.get("updated_mono", 0.0), 0.0)
      boost_kph = clip_float(finite_float(data.get("boost_kph", 0.0), 0.0), 0.0, 20.0)
      mode = int(data.get("mode", 0))
      bdir_raw = int(data.get("bdir", 0))
      bdir = bdir_raw if bdir_raw in (0, 1, 2) else 0
      age = t_now - updated
      expired = (updated <= 0.0) or (age < -0.5) or (age > IPC_TTL_S)
      if expired or mode == 0:
        return BoostSignal(
          state=SIGNAL_STATE_OFF,
          session_id=session_id,
          session_start_mono=session_start,
          updated_mono=updated,
          boost_kph=0.0,
          mode=mode,
          expired=True,
          blinker_dir=0,
        )
      return BoostSignal(
        state=state,
        session_id=session_id,
        session_start_mono=session_start,
        updated_mono=updated,
        boost_kph=boost_kph,
        mode=mode,
        expired=False,
        blinker_dir=bdir,
      )
    except Exception:
      return BoostSignal()


def overtake_v2_lane_active(
  params: Any,
  reader: OvertakeSignalReader | None,
  lane: str | None,
  now: float,
  prev_lane: str | None = None,
) -> bool:
  """Return True ONLY when OvertakeV2Mode > 0 and fresh OvertakeV2Signal matches lane ('left'/'right')."""
  if reader is None or lane not in ("left", "right"):
    return False
  try:
    if reader._refresh_params(params, now) <= 0:
      return False
    sig = reader.read(now, force=(lane != prev_lane))
    return (not sig.expired and sig.mode > 0 and sig.blinker_dir == (1 if lane == "left" else 2))
  except Exception:
    return False


def resolve_overtake_v2_blink(
  *,
  auto: Any,
  ov_lane_active: bool,
  lane: str | None,
  auto_valid_base: bool,
  auto_valid: bool,
  local_observation: bool,
  auto_paused: bool,
  ok: bool,
  model_fresh: bool,
  ov_mode_enabled: bool = False,
  has_hold: bool = False,
) -> tuple[Any, bool]:
  """Pure blink_source decision helper: promote OvertakeV2 lane blinker when no nav guidance is active."""
  next_auto = ("lane", lane) if (auto is None and ov_lane_active and auto_valid_base and lane in ("left", "right")) else auto
  use_ov_base = ov_lane_active or (ov_mode_enabled and next_auto is None and not has_hold)
  policy_valid = (
    (not auto_paused and ok and model_fresh)
    if local_observation
    else (auto_valid_base if use_ov_base else auto_valid)
  )
  return next_auto, policy_valid


class OvertakeBlinkHook:
  """Thin adapter keeping tools/jetlink/blink_source.py <= 10 lines with 1s cached Params."""

  def __init__(self, params: Any, reader: OvertakeSignalReader | None = None):
    self._params = params
    self._reader = reader if reader is not None else OvertakeSignalReader()
    self._prev_lane: str | None = None
    self._last_active_now: float = -1e9
    self._last_lane: str | None = None
    self._active: bool = False

  def promote_auto(self, auto: Any, lane: str | None, now: float, auto_valid_base: bool) -> Any:
    active = overtake_v2_lane_active(self._params, self._reader, lane, now, self._prev_lane)
    self._prev_lane = lane if active else None
    self._last_active_now = now
    self._last_lane = lane
    self._active = active
    if not active:
      return auto
    next_auto, _ = resolve_overtake_v2_blink(
      auto=auto,
      ov_lane_active=True,
      lane=lane,
      auto_valid_base=auto_valid_base,
      auto_valid=auto_valid_base,
      local_observation=False,
      auto_paused=False,
      ok=True,
      model_fresh=True,
    )
    return next_auto

  def resolve_policy_valid(
    self,
    now: float,
    *,
    auto: Any,
    auto_valid_base: bool,
    auto_valid: bool,
    local_observation: bool,
    auto_paused: bool,
    ok: bool,
    model_fresh: bool,
    has_hold: bool = False,
  ) -> bool:
    if self._last_active_now != now:
      self._active = False
      self._prev_lane = None
      self._last_lane = None
    ov_mode_enabled = self._reader._refresh_params(self._params, now) > 0
    _, policy_valid = resolve_overtake_v2_blink(
      auto=auto,
      ov_lane_active=self._active,
      lane=self._last_lane,
      auto_valid_base=auto_valid_base,
      auto_valid=auto_valid,
      local_observation=local_observation,
      auto_paused=auto_paused,
      ok=ok,
      model_fresh=model_fresh,
      ov_mode_enabled=ov_mode_enabled,
      has_hold=has_hold,
    )
    return policy_valid


class PlannerContextWriter:
  """Writes OvertakeV2Context from plannerd -> modeld at 5Hz; zero writes when mode == 0 (F16)."""

  def __init__(self, params_memory: Any = None, clock: Callable[[], float] = time.monotonic):
    self._pm = make_memory_params(params_memory)
    self._clock = clock
    self._last_write_mono: float = -1e9
    self._last_signature: tuple[Any, ...] | None = None
    self.write_count: int = 0

  def publish(
    self,
    *,
    mode: int,
    navi_motorway: bool | None,
    e2e_stop: bool,
    traffic_red: bool,
    selfdrive_enabled: bool,
    planner_fcw: bool,
    now: float | None = None,
  ) -> bool:
    if self._pm is None or int(mode) == 0:
      return False

    t_now = self._clock() if now is None else float(now)
    if not math.isfinite(t_now):
      return False

    sig = (navi_motorway, bool(e2e_stop), bool(traffic_red), bool(selfdrive_enabled), bool(planner_fcw))
    changed = (sig != self._last_signature)
    prev = self._last_signature
    urgent_rise = (
      prev is not None
      and (
        (sig[1] and not prev[1])  # e2e_stop rising edge
        or (sig[2] and not prev[2])  # traffic_red rising edge
        or (sig[4] and not prev[4])  # planner_fcw rising edge
      )
    )
    due = (t_now - self._last_write_mono) >= IPC_POLL_INTERVAL_S
    heartbeat = (t_now - self._last_write_mono) >= IPC_HEARTBEAT_S
    if not (urgent_rise or (changed and due) or heartbeat or self._last_signature is None):
      return False

    payload = {
      "updated_mono": t_now,
      "navi_motorway": navi_motorway,
      "e2e_stop": bool(e2e_stop),
      "traffic_red": bool(traffic_red),
      "selfdrive_enabled": bool(selfdrive_enabled),
      "planner_fcw": bool(planner_fcw),
    }
    try:
      self._pm.put(OVERTAKE_CONTEXT_KEY, json.dumps(payload, separators=(",", ":")))
      self._last_write_mono = t_now
      self._last_signature = sig
      self.write_count += 1
      return True
    except Exception:
      return False


class PlannerContextReader:
  """Polls OvertakeV2Context in modeld at 5Hz with 2.5s TTL fail-safe fallback."""

  def __init__(self, params_memory: Any = None, clock: Callable[[], float] = time.monotonic):
    self._pm = make_memory_params(params_memory)
    self._clock = clock
    self._last_poll_mono: float = -1e9
    self._cached: PlannerContext = PlannerContext()

  def reset(self) -> None:
    self._last_poll_mono = -1e9
    self._cached = PlannerContext()

  def read(self, now: float | None = None, *, force: bool = False) -> PlannerContext:
    t_now = self._clock() if now is None else float(now)
    if not math.isfinite(t_now) or self._pm is None:
      self._cached = PlannerContext()
      return self._cached

    if force or (t_now - self._last_poll_mono) >= IPC_POLL_INTERVAL_S or t_now < self._last_poll_mono:
      self._last_poll_mono = t_now
      self._cached = self._read_now(t_now)
    else:
      age = t_now - self._cached.updated_mono
      if not self._cached.expired and (age < -0.5 or age > IPC_TTL_S):
        self._cached = PlannerContext(expired=True)
    return self._cached

  def _read_now(self, t_now: float) -> PlannerContext:
    try:
      raw = _decode_raw(self._pm.get(OVERTAKE_CONTEXT_KEY))
      if not raw:
        return PlannerContext()
      data = json.loads(raw)
      if not isinstance(data, dict):
        return PlannerContext()
      updated = finite_float(data.get("updated_mono", 0.0), 0.0)
      age = t_now - updated
      if updated <= 0.0 or age < -0.5 or age > IPC_TTL_S:
        return PlannerContext(updated_mono=updated, expired=True)
      nm = data.get("navi_motorway", None)
      if nm is not None:
        nm = bool(nm)
      return PlannerContext(
        updated_mono=updated,
        navi_motorway=nm,
        e2e_stop=bool(data.get("e2e_stop", False)),
        traffic_red=bool(data.get("traffic_red", False)),
        selfdrive_enabled=bool(data.get("selfdrive_enabled", True)),
        planner_fcw=bool(data.get("planner_fcw", False)),
        expired=False,
      )
    except Exception:
      return PlannerContext()
