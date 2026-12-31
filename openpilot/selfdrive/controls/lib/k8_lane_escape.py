# k8:100hz
"""K8 NOA v4 Step 2: 4-layer outermost boundary-lane escape & overpass/underpass guidance.

Zero HMM, zero .capnp changes, zero file/JSON I/O in hotloops.
Single-writer (`K8LaneHintPublisher` in carrot_serv.py) -> `/dev/shm/params` `K8LaneHint`
-> single-reader (`K8LaneEscapeController` in DesireHelper) with 3.0s monotonic TTL fail-closed.
When `K8LaneEscape` is OFF (default "0"), performs zero RAM reads/writes (F16 stock parity).
"""
from __future__ import annotations

import math
import time
from typing import Any

try:
  from openpilot.common.params import Params
except Exception:
  Params = None  # type: ignore[assignment]

from openpilot.selfdrive.carrot.k8_clock import boottime_ns_to_monotonic_s
from openpilot.selfdrive.controls.lib.desire_lib.atc_gap import target_front_clear

BLINKER_NONE = 0
BLINKER_LEFT = 1
BLINKER_RIGHT = 2

_LC_STATE_BY_INT = {
  0: "off",
  1: "preLaneChange",
  2: "laneChangeStarting",
  3: "laneChangeFinishing",
}


def _lc_state_name(state: Any) -> str:
  if isinstance(state, str):
    return state
  if isinstance(state, int):
    return _LC_STATE_BY_INT.get(state, "unknown")
  raw = getattr(state, "raw", None)
  if isinstance(raw, int):
    return _LC_STATE_BY_INT.get(raw, str(state))
  s = str(state)
  return s.rsplit(".", 1)[-1] if "." in s else s

K8_LANE_ESCAPE_PARAM = "K8LaneEscape"
K8_LANE_HINT_KEY = "K8LaneHint"

# Clock / IPC freshness & cadence constants
NAVI_SERVICE_MAX_AGE_S = 2.0
LANE_SOURCE_MAX_AGE_S = 5.0
HINT_PUBLISH_MIN_INTERVAL_S = 0.5
HINT_READ_INTERVAL_S = 0.2
HINT_TTL_S = 3.0
HINT_CLOCK_TOL_S = 0.05           # tolerates :.3f rounding (+0.5ms) & minor cross-process skew
PARAM_REFRESH_S = 1.0
LINE_STAMP_MAX_AGE_S = 0.35

# Physical K8 gating thresholds (explicit units)
MIN_SPEED_MPS = 45.0 / 3.6        # 45 kph (12.5 m/s) minimum speed
MIN_LANE_DIST_M = 80              # meters: too close (<80m) cannot safely complete escape
MAX_LANE_DIST_M = 1000            # meters: calm 2-hop lookahead up to 1.0 km (Kakao sends <=1.5 km)
MIN_LANE_COUNT = 2                # at least 2 lanes required
MAX_LANE_COUNT = 10               # sanity upper bound
OUTER_EDGE_MAX_DIST_M = 2.5       # meters: ego must be physically adjacent to road edge
CONFIRM_DEBOUNCE_S = 0.50         # seconds continuous confirmation before arming
COMPLETE_COOLDOWN_S = 7.0         # seconds calm dwell after clean completion (allows 2-hop in ~330 m)
ABORT_COOLDOWN_S = 15.0           # seconds strict cooldown after abort/override/timeout
COOLDOWN_S = ABORT_COOLDOWN_S     # backward-compatible alias for abort cooldown
ACTIVE_MAX_HOLD_S = 7.0           # seconds safety cap on active escape ownership

# K8 0x1B5 / 0x362 lane line codes
WHITE_DASHED = 10
WHITE_SOLID = 11
YELLOW_SOLID = 21
YELLOW_LINE_CODES = (20, 21, 24, 25)

# K8CamLaneIndex 2~5-lane physical double-lock bounds (Reinforcement R2, units: meters)
MIN_CUR_LANE_COUNT = 2
MAX_CUR_LANE_COUNT = 6
GEOM_EDGE_L0_MAX_M = 3.2
GEOM_EDGE_R0_MAX_M = 3.5
GEOM_EDGE_1_MIN_M = 1.8
GEOM_EDGE_1_MAX_M = 6.8
GEOM_EDGE_2PLUS_MIN_M = 4.0
NOMINAL_EGO_LANE_WIDTH_M = 3.3
ROAD_WIDTH_MIN_PER_LANE_M = 2.5
ROAD_WIDTH_MIN_OFFSET_M = 0.5
ROAD_WIDTH_MIN_CAP_M = 9.5  # modelV2 roadEdges lateral FOV saturates ~7.5-8.5m on 5-lane outer edges
ROAD_WIDTH_MAX_PER_LANE_M = 4.2
ROAD_WIDTH_MAX_OFFSET_M = 2.8

IDLE_ATC_TYPES = ("", "none", "none prepare", "straight", "straight prepare")
ARTERIAL_PREPARE_ATC_TYPES = (
  "fork left prepare",
  "fork right prepare",
  "atc left prepare",
  "atc right prepare",
  "turn left prepare",
  "turn right prepare",
)


def _atc_type_allows_escape(atc_type: str, carstate: Any) -> bool:
  """Allow escape when ATC is idle, or during arterial `prepare` where highway pre_lane is inactive."""
  if atc_type in IDLE_ATC_TYPES:
    return True
  if atc_type in ARTERIAL_PREPARE_ATC_TYPES:
    controlled_access = bool(
      getattr(carstate, "vehicleNaviControlledAccessRoad", False)
      or getattr(carstate, "naviMotorway", False)
      or getattr(carstate, "vehicleNaviCurveRoadAllowed", False)
    )
    return not controlled_access
  return False


def encode_lane_hint(ts_mono: float, dist_m: int, count: int,
                     avail: list[int], etc: list[int]) -> str:
  a_csv = ",".join(str(int(v)) for v in avail)
  e_csv = ",".join(str(int(v)) for v in etc)
  return f"{ts_mono:.3f}|{int(dist_m)}|{int(count)}|{a_csv}|{e_csv}"


def decode_lane_hint(raw: Any) -> tuple[float, int, int, tuple[int, ...], tuple[int, ...]] | None:
  if raw is None:
    return None
  if isinstance(raw, bytes):
    try:
      text = raw.decode("ascii")
    except UnicodeDecodeError:
      return None
  elif isinstance(raw, str):
    text = raw
  else:
    return None
  parts = text.strip().split("|")
  if len(parts) != 5:
    return None
  try:
    ts_mono = float(parts[0])
    dist_m = int(parts[1])
    count = int(parts[2])
    if not math.isfinite(ts_mono) or ts_mono <= 0.0:
      return None
    if not (MIN_LANE_COUNT <= count <= MAX_LANE_COUNT) or dist_m <= 0:
      return None
    avail = tuple(int(x) for x in parts[3].split(",") if x != "")
    etc = tuple(int(x) for x in parts[4].split(",") if x != "")
  except (TypeError, ValueError):
    return None
  if len(avail) != count or len(etc) != count:
    return None
  return ts_mono, dist_m, count, avail, etc


def _lane_needs_escape(avail: list[int], etc: list[int]) -> bool:
  n = len(avail)
  if n < MIN_LANE_COUNT or len(etc) != n:
    return False
  if not any(a > 0 for a in avail):
    return False
  return any(a == 0 and (e & 0x0F) == 0 for a, e in zip(avail, etc))


_boundary_needs_escape = _lane_needs_escape


def _map_cur_lane_to_avail(
  cur_lane: int,
  lane_count: int,
  avail: tuple[int, ...],
  etc: tuple[int, ...],
) -> tuple[int, tuple[int, ...]] | None:
  """Map confirmed 1-based `(cur_lane, lane_count)` onto Kakao `KNLane` arrays.

  Accepts exact length match (rejecting pocket lanes), or stripping contiguous outer future
  pocket lanes (`(etc[i] & 0x0F) != 0`) when the remaining physical lane count matches `lane_count`.
  """
  if not (MIN_CUR_LANE_COUNT <= lane_count <= MAX_CUR_LANE_COUNT and 1 <= cur_lane <= lane_count):
    return None
  if len(avail) != len(etc):
    return None
  if len(avail) == lane_count:
    if (etc[cur_lane - 1] & 0x0F) != 0:
      return None
    return cur_lane - 1, avail

  lo = 0
  hi = len(avail)
  while lo < hi and (etc[lo] & 0x0F) != 0:
    lo += 1
  while hi > lo and (etc[hi - 1] & 0x0F) != 0:
    hi -= 1
  core_avail = avail[lo:hi]
  core_etc = etc[lo:hi]
  if len(core_avail) == lane_count and all((e & 0x0F) == 0 for e in core_etc):
    return cur_lane - 1, core_avail
  return None


def _geom_matches_cur_lane(
  cur_lane: int,
  lane_count: int,
  left_side: Any,
  right_side: Any,
  carstate: Any,
) -> bool:
  """Reinforcement R2: Physical modelV2 (dL, dR, road width) cross-check against `cur_lane`."""
  dL = float(getattr(left_side, "dist_to_edge", math.nan))
  dR = float(getattr(right_side, "dist_to_edge", math.nan))
  if not (math.isfinite(dL) and math.isfinite(dR) and dL > 0.0 and dR > 0.0):
    return False

  l_bsd = bool(getattr(carstate, "leftBlindspot", False))
  r_bsd = bool(getattr(carstate, "rightBlindspot", False)) or bool(getattr(carstate, "tbtRightRearBlocked", False))
  l_yellow = int(getattr(left_side, "lane_line_info_raw", 0)) in YELLOW_LINE_CODES

  exp_l = cur_lane - 1
  exp_r = lane_count - cur_lane

  if not l_bsd:
    if exp_l == 0 and not l_yellow:
      if dL > GEOM_EDGE_L0_MAX_M or bool(getattr(left_side, "lane_available", True)):
        return False
    elif exp_l == 1:
      if not (GEOM_EDGE_1_MIN_M <= dL <= GEOM_EDGE_1_MAX_M):
        return False
    elif exp_l >= 2:
      if dL < GEOM_EDGE_2PLUS_MIN_M:
        return False

  if not r_bsd:
    if exp_r == 0:
      if dR > GEOM_EDGE_R0_MAX_M or bool(getattr(right_side, "lane_available", True)):
        return False
    elif exp_r == 1:
      if not (GEOM_EDGE_1_MIN_M <= dR <= GEOM_EDGE_1_MAX_M):
        return False
    elif exp_r >= 2:
      if dR < GEOM_EDGE_2PLUS_MIN_M:
        return False

  if not l_yellow and not l_bsd and not r_bsd:
    tot_w = dL + NOMINAL_EGO_LANE_WIDTH_M + dR
    min_w = min(lane_count * ROAD_WIDTH_MIN_PER_LANE_M - ROAD_WIDTH_MIN_OFFSET_M, ROAD_WIDTH_MIN_CAP_M)
    max_w = lane_count * ROAD_WIDTH_MAX_PER_LANE_M + ROAD_WIDTH_MAX_OFFSET_M
    if not (min_w <= tot_w <= max_w):
      return False
  elif l_yellow and exp_l == 0 and not r_bsd and lane_count >= 2:
    # Even against a yellow center line, verify unobstructed right width against expected right lanes
    min_r = min(exp_r * ROAD_WIDTH_MIN_PER_LANE_M - ROAD_WIDTH_MIN_OFFSET_M, ROAD_WIDTH_MIN_CAP_M - NOMINAL_EGO_LANE_WIDTH_M)
    max_r = exp_r * ROAD_WIDTH_MAX_PER_LANE_M + ROAD_WIDTH_MAX_OFFSET_M
    if not (min_r <= dR <= max_r):
      return False
  return True


def _target_side_clear(direction: int, side: Any, carstate: Any, radar_state: Any) -> bool:
  left = direction == BLINKER_LEFT
  bsd = (
    (bool(getattr(carstate, "leftBlindspot", True)) or bool(getattr(carstate, "leftBlindspotOem", False)))
    if left else
    (
      bool(getattr(carstate, "rightBlindspot", True))
      or bool(getattr(carstate, "rightBlindspotOem", False))
      or bool(getattr(carstate, "tbtRightRearBlocked", True))
    )
  )
  return (
    side.lane_line_info_raw == WHITE_DASHED  # Strictly white dashed == 10 ONLY
    and bool(side.lane_available)
    and bool(side.lane_change_available)
    and side.bsd_hold_counter == 0
    and not bool(side.side_object_detected)
    and not bsd
    and bool(target_front_clear(radar_state, left=left))
  )


class K8LaneHintPublisher:
  """Single-writer RAM IPC publisher called from carrot_serv.py (zero writes when OFF/idle)."""

  def __init__(self, params_memory: Any | None = None):
    if params_memory is not None:
      self._params_mem = params_memory
    elif Params is not None:
      try:
        self._params_mem = Params("/dev/shm/params")
      except Exception:
        self._params_mem = None
    else:
      self._params_mem = None
    self._published = False
    self._last_sig = ""
    self._last_write_mono = -1e9

  def _clear_once(self) -> None:
    if not self._published or self._params_mem is None:
      self._published = False
      return
    try:
      self._params_mem.remove(K8_LANE_HINT_KEY)
    except Exception:
      pass
    self._published = False
    self._last_sig = ""
    self._last_write_mono = -1e9

  def update(self, sm: Any, now: float, *, enabled: bool) -> None:
    if not enabled or self._params_mem is None:
      self._clear_once()
      return
    payload = self._extract_payload(sm, now)
    if payload is None:
      self._clear_once()
      return
    sig, encoded = payload
    if sig == self._last_sig and (now - self._last_write_mono) < HINT_PUBLISH_MIN_INTERVAL_S:
      return
    try:
      self._params_mem.put_nonblocking(K8_LANE_HINT_KEY, encoded)
      self._published = True
      self._last_sig = sig
      self._last_write_mono = now
    except Exception:
      pass

  @staticmethod
  def _extract_payload(sm: Any, now: float) -> tuple[str, str] | None:
    try:
      if not (sm.alive['carrotNavi'] and sm.valid['carrotNavi']):
        return None
      recv_t = float(sm.recv_time['carrotNavi'])
      if not (0.0 <= now - recv_t <= NAVI_SERVICE_MAX_AGE_S):
        return None
      navi = sm['carrotNavi']
      if int(getattr(navi, "schemaVersion", 0)) != 1 or not bool(getattr(navi, "connected", False)):
        return None
      status = getattr(navi, "navigationStatus", None)
      if status is None or not bool(getattr(getattr(status, "meta", None), "present", False)):
        return None
      if not bool(getattr(status, "guidanceActive", False)) or bool(getattr(status, "offRoute", False)):
        return None
      lane = getattr(navi, "laneCurrent", None)
      if lane is None or not bool(getattr(getattr(lane, "meta", None), "present", False)):
        return None
      if not bool(getattr(lane, "visible", False)):
        return None
      rx_ns = int(getattr(getattr(lane, "meta", None), "receivedMonoTimeNanos", 0) or 0)
      if rx_ns <= 0:
        return None
      rx_s = rx_ns / 1e9
      if not (0.0 <= now - rx_s <= LANE_SOURCE_MAX_AGE_S):
        return None
      count = int(getattr(lane, "count", 0) or 0)
      dist_m = int(getattr(lane, "distanceM", 0) or 0)
      if not (MIN_LANE_COUNT <= count <= MAX_LANE_COUNT):
        return None
      if not (MIN_LANE_DIST_M <= dist_m <= MAX_LANE_DIST_M):
        return None
      avail = [int(x) for x in list(getattr(lane, "available", ()) or ())]
      etc_raw = [int(x) for x in list(getattr(lane, "etcInfo", ()) or ())]
      if len(avail) != count:
        return None
      etc = etc_raw if len(etc_raw) == count else [0] * count
      if not _boundary_needs_escape(avail, etc):
        return None
      sig = f"{count}:{dist_m // 10}:{avail}:{etc}"
      encoded = encode_lane_hint(now, dist_m, count, avail, etc)
      return sig, encoded
    except Exception:
      return None


class K8LaneEscapeController:
  """Single-reader 20Hz DesireHelper helper for 4-layer confirmed boundary-lane escape."""

  def __init__(self, params: Any | None = None, params_memory: Any | None = None):
    if params is not None:
      self._params = params
    elif Params is not None:
      try:
        self._params = Params()
      except Exception:
        self._params = None
    else:
      self._params = None

    if params_memory is not None:
      self._params_mem = params_memory
    elif Params is not None:
      try:
        self._params_mem = Params("/dev/shm/params")
      except Exception:
        self._params_mem = None
    else:
      self._params_mem = None

    self._enabled = False
    self._last_param_mono = -1e9
    self._last_read_mono = -1e9
    self._cached_hint: tuple[float, int, int, tuple[int, ...], tuple[int, ...]] | None = None

    self._candidate_dir = BLINKER_NONE
    self._candidate_since = -1e9
    self.active_escape_dir = BLINKER_NONE
    self._active_since = -1e9
    self._saw_starting = False
    self._prev_lc_state = "off"
    self.cooldown_until = -1e9

  def _refresh_enabled(self, now: float) -> bool:
    if self._params is None:
      self._enabled = False
      return False
    if (now - self._last_param_mono) >= PARAM_REFRESH_S or now < self._last_param_mono:
      self._last_param_mono = now
      try:
        self._enabled = bool(self._params.get_bool(K8_LANE_ESCAPE_PARAM))  # k8:100hz-ok (1s cached)
      except Exception:
        self._enabled = False
    return self._enabled

  def _read_hint(self, now: float):
    if self._params_mem is None:
      return None
    if (now - self._last_read_mono) >= HINT_READ_INTERVAL_S or now < self._last_read_mono:
      self._last_read_mono = now
      try:
        raw = self._params_mem.get(K8_LANE_HINT_KEY)  # k8:100hz-ok (5Hz rate-limited /dev/shm)
      except Exception:
        raw = None
      self._cached_hint = decode_lane_hint(raw)
    hint = self._cached_hint
    if hint is None:
      return None
    ts_mono = hint[0]
    if not (-HINT_CLOCK_TOL_S <= now - ts_mono <= HINT_TTL_S):
      self._cached_hint = None
      return None
    return hint

  def _reset_candidate(self) -> None:
    self._candidate_dir = BLINKER_NONE
    self._candidate_since = -1e9

  def _disarm(self, now: float, *, cooldown: bool, cooldown_s: float = ABORT_COOLDOWN_S) -> None:
    self._reset_candidate()
    self.active_escape_dir = BLINKER_NONE
    self._active_since = -1e9
    self._saw_starting = False
    if cooldown:
      self.cooldown_until = max(self.cooldown_until, now + cooldown_s)

  def update(
    self,
    *,
    now: float,
    carstate: Any,
    radar_state: Any,
    left_side: Any,
    right_side: Any,
    atc_type: str,
    lane_change_state: Any,
    crossing_since: float = -1.0,
    lateral_active: bool,
    long_active: bool,
    atc_valid: bool,
    nav_allowed: bool,
    lane_change_need_torque: int,
    driver_enabled: bool,
    stalk_press: int,
    remote: Any,
    next_lane_change: bool,
    desire_disable_count: int,
    trailer_maneuver_blocked: bool,
    overtake_busy: bool = False,
  ) -> tuple[int, bool]:
    """Returns (escape_blinker_direction, abort_active_escape).

    When K8LaneEscape is OFF, returns (BLINKER_NONE, False) with zero RAM reads.
    """
    lc_state = _lc_state_name(lane_change_state)
    prev_state = self._prev_lc_state
    self._prev_lc_state = lc_state

    if not self._refresh_enabled(now):
      # Never counter-steer abort mid-crossing if vehicle already crossed the dashed line (crossing_since >= 0.0)
      was_active_uncrossed = (self.active_escape_dir != BLINKER_NONE) and (crossing_since < 0.0)
      self._cached_hint = None
      self._disarm(now, cooldown=False)
      return BLINKER_NONE, was_active_uncrossed

    # Common hard safety / Cruise-ON invariants
    v_ego = float(getattr(carstate, "vEgo", 0.0) or 0.0)
    common_ok = (
      long_active
      and lateral_active
      and atc_valid
      and nav_allowed
      and lane_change_need_torque == 0
      and not driver_enabled
      and stalk_press == BLINKER_NONE
      and not remote
      and not trailer_maneuver_blocked
      and desire_disable_count == 0
      and not overtake_busy
      and bool(getattr(carstate, "canValid", False))
      and not bool(getattr(carstate, "vehicleSensorsInvalid", True))
      and not bool(getattr(carstate, "steeringPressed", True))
      and not bool(getattr(carstate, "brakePressed", True))
      and not bool(getattr(carstate, "cruiseCancelState", False))
      and not bool(getattr(carstate, "steerFaultTemporary", True))
      and not bool(getattr(carstate, "steerFaultPermanent", True))
      and str(getattr(carstate, "gearShifter", "")) == "drive"
      and math.isfinite(v_ego)
      and v_ego >= MIN_SPEED_MPS
    )

    # 1) Active escape ownership lifecycle & abort propagation
    if self.active_escape_dir != BLINKER_NONE:
      if lc_state in ("laneChangeStarting", "laneChangeFinishing"):
        self._saw_starting = True

      # Normal completion: DesireHelper transitions laneChangeFinishing -> preLaneChange (when desire_enabled)
      # or -> off! Must catch BOTH to enforce calm 7.0s dwell and prevent 0.25s 2-lane double sweeps!
      if (
        (lc_state == "off" and (prev_state == "laneChangeFinishing" or self._saw_starting))
        or (lc_state == "preLaneChange" and prev_state == "laneChangeFinishing")
      ):
        self._disarm(now, cooldown=True, cooldown_s=COMPLETE_COOLDOWN_S)
        return BLINKER_NONE, False

      # Abort on driver override, Cruise OFF, active ATC taking over, timeout, or BSD while starting
      target_left = self.active_escape_dir == BLINKER_LEFT
      target_side = left_side if target_left else right_side
      target_bsd = (
        (bool(getattr(carstate, "leftBlindspot", True)) or bool(getattr(carstate, "leftBlindspotOem", False)))
        if target_left else
        (
          bool(getattr(carstate, "rightBlindspot", True))
          or bool(getattr(carstate, "rightBlindspotOem", False))
          or bool(getattr(carstate, "tbtRightRearBlocked", True))
        )
      )
      driver_override = (
        driver_enabled
        or stalk_press != BLINKER_NONE
        or bool(remote)
        or bool(getattr(carstate, "steeringPressed", True))
        or bool(getattr(carstate, "brakePressed", True))
        or bool(getattr(carstate, "cruiseCancelState", False))
      )
      bsd_abort = (
        lc_state in ("preLaneChange", "laneChangeStarting")
        and (target_bsd or target_side.bsd_hold_counter > 0 or target_side.side_object_detected)
      )
      line_abort = (
        lc_state == "preLaneChange"
        and target_side.lane_line_info_raw != WHITE_DASHED
      )
      timed_out = (now - self._active_since) > ACTIVE_MAX_HOLD_S
      atc_conflict = not _atc_type_allows_escape(atc_type, carstate)
      if (not common_ok) or bsd_abort or line_abort or timed_out or atc_conflict:
        # Never counter-steer abort mid-crossing after the vehicle crossed the dashed line (except explicit driver override)
        uncrossed = (crossing_since < 0.0)
        can_abort_motion = (
          lc_state == "preLaneChange"
          or (lc_state == "laneChangeStarting" and (uncrossed or driver_override))
        )
        self._disarm(now, cooldown=True)
        return BLINKER_NONE, can_abort_motion

      # Hold escape direction through preLaneChange -> laneChangeStarting -> laneChangeFinishing
      if lc_state in ("laneChangeStarting", "laneChangeFinishing"):
        return self.active_escape_dir, False

      # Still in preLaneChange (or off before first tick): verify hint is still fresh & valid
      hint = self._read_hint(now)
      if hint is None:
        self._disarm(now, cooldown=True)
        return BLINKER_NONE, lc_state == "preLaneChange"
      cur_lane_now = int(getattr(carstate, "vehicleNaviCurrentLane", 0) or 0)
      lane_cnt_now = int(getattr(carstate, "vehicleNaviLaneCount", 0) or 0)
      mapped_now = _map_cur_lane_to_avail(cur_lane_now, lane_cnt_now, hint[3], hint[4])
      if mapped_now is not None and mapped_now[1][mapped_now[0]] > 0:
        # Already confirmed inside an allowed lane before laneChangeStarting -> abort cleanly
        self._disarm(now, cooldown=True)
        return BLINKER_NONE, lc_state == "preLaneChange"
      return self.active_escape_dir, False

    # 2) Cooldown gate (checked on EVERY entry/re-entry path)
    if now < self.cooldown_until:
      self._reset_candidate()
      return BLINKER_NONE, False

    # 3) Preconditions to arm a new escape
    if (not common_ok or next_lane_change or not _atc_type_allows_escape(atc_type, carstate) or
        lc_state != "off" or
        bool(getattr(carstate, "naviTunnel", False)) or
        bool(getattr(carstate, "naviRoundabout", False))):
      self._reset_candidate()
      return BLINKER_NONE, False

    hint = self._read_hint(now)
    if hint is None:
      self._reset_candidate()
      return BLINKER_NONE, False

    _, dist_m, count, avail, etc = hint
    if not (MIN_LANE_DIST_M <= dist_m <= MAX_LANE_DIST_M):
      self._reset_candidate()
      return BLINKER_NONE, False

    # Fresh 0x1B5 lane line classification
    line_stamp = boottime_ns_to_monotonic_s(getattr(carstate, "laneLineInfoMonoTime", 0), now)
    if line_stamp <= 0.0 or not (0.0 <= now - line_stamp < LINE_STAMP_MAX_AGE_S):
      self._reset_candidate()
      return BLINKER_NONE, False
    if not bool(getattr(carstate, "tbtRearInputsAvailable", False)):
      self._reset_candidate()
      return BLINKER_NONE, False

    # Path A: Confirmed 2~5-lane cur_lane mode (K8CamLaneIndex ON) + Reinforcement R2 physical double-lock
    cur_lane = int(getattr(carstate, "vehicleNaviCurrentLane", 0) or 0)
    lane_count = int(getattr(carstate, "vehicleNaviLaneCount", 0) or 0)
    mapped = _map_cur_lane_to_avail(cur_lane, lane_count, avail, etc)
    cand = BLINKER_NONE
    if mapped is not None:
      idx, eff_avail = mapped
      if eff_avail[idx] > 0:
        # Confirmed inside an allowed route lane -> no escape needed
        self._reset_candidate()
        return BLINKER_NONE, False
      valid_idxs = [i for i, a in enumerate(eff_avail) if a > 0]
      if valid_idxs and max(valid_idxs) < idx:
        want_dir = BLINKER_LEFT
      elif valid_idxs and min(valid_idxs) > idx:
        want_dir = BLINKER_RIGHT
      else:
        # Split on both sides or no valid lane -> fail-closed
        self._reset_candidate()
        return BLINKER_NONE, False
      target_side = left_side if want_dir == BLINKER_LEFT else right_side
      if (_geom_matches_cur_lane(cur_lane, lane_count, left_side, right_side, carstate) and
          _target_side_clear(want_dir, target_side, carstate, radar_state)):
        cand = want_dir
      else:
        self._reset_candidate()
        return BLINKER_NONE, False
    else:
      # Path B: 4-layer outermost fallback (exact Step 2 behavior when K8CamLaneIndex is OFF or blank)
      right_edge_d = float(getattr(right_side, "dist_to_edge", 99.0))
      left_edge_d = float(getattr(left_side, "dist_to_edge", 99.0))

      can_escape_left = (
        avail[-1] == 0
        and (etc[-1] & 0x0F) == 0   # Reject future right-turn pocket lane!
        and avail[-2] > 0
        and right_side.lane_line_info_raw == WHITE_SOLID
        and not right_side.lane_available
        and math.isfinite(right_edge_d) and 0.0 < right_edge_d < OUTER_EDGE_MAX_DIST_M
        and _target_side_clear(BLINKER_LEFT, left_side, carstate, radar_state)
      )

      can_escape_right = (
        avail[0] == 0
        and (etc[0] & 0x0F) == 0    # Reject future left-turn pocket lane!
        and avail[1] > 0
        and left_side.lane_line_info_raw in (WHITE_SOLID, YELLOW_SOLID)
        and not left_side.lane_available
        and math.isfinite(left_edge_d) and 0.0 < left_edge_d < OUTER_EDGE_MAX_DIST_M
        and _target_side_clear(BLINKER_RIGHT, right_side, carstate, radar_state)
      )

      if can_escape_left == can_escape_right:
        # Neither (or ambiguous both) -> fail-closed
        self._reset_candidate()
        return BLINKER_NONE, False
      cand = BLINKER_LEFT if can_escape_left else BLINKER_RIGHT
    if cand != self._candidate_dir:
      self._candidate_dir = cand
      self._candidate_since = now
      return BLINKER_NONE, False

    if (now - self._candidate_since) < CONFIRM_DEBOUNCE_S:
      return BLINKER_NONE, False

    # Debounce satisfied -> arm active escape ownership
    self.active_escape_dir = cand
    self._active_since = now
    self._saw_starting = False
    self._reset_candidate()
    return cand, False
