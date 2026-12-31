# k8:100hz
"""K8 NOA v4 Step 4 (Option A):
  1. K8ExitEdgeReleaseController: 5-lock solid-line (`oRL == 11`) exit opening for
     stock `Desire.laneChangeRight` (`0: OFF`, `1: Highway <=180m`,
     `2: + >=70 kph National Fork <=110m` with 3-lock anti-bus-bay guard),
     bypassing both `LaneLineCheck=1 & 2` and `1.0s ATC_SOLID_HOLD_S` delay with
     0.05s immediate abort propagation on MADS/brake/steer/BSD.
  2. K8CalmPreLaneHelper: Highway `AtcPreLaneChange` lane-aware start distance
     (`1 lane = 1000m`, `2+ lanes = 1500m`, unknown `1000m`) + `5.0s` stabilization
     dwell between consecutive highway pre-lane moves (active ONLY when
     `K8LaneEscape` or `K8ExitEdgeRelease` is ON -> F16 100% stock parity when OFF).

Pure Python, zero NumPy, zero per-tick file/JSON/Params I/O, single monotonic clock domain.
"""
from __future__ import annotations

from collections import deque
import math
from typing import Any

try:
  from openpilot.common.params import Params
except Exception:
  Params = None  # type: ignore[assignment]

from openpilot.selfdrive.carrot.k8_clock import boottime_ns_to_monotonic_s
from openpilot.selfdrive.carrot.k8_osm_ramp import (
  K8_OSM_EXIT_HINT_KEY,
  K8OsmRampDB,
  OSM_EXIT_HINT_CLOCK_TOL_S,
  OSM_EXIT_HINT_TTL_S,
  decode_osm_exit_hint,
)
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


# Params keys
K8_EXIT_EDGE_PARAM = "K8ExitEdgeRelease"
K8_CALM_PRELANE_PARAMS = ("K8LaneEscape", "K8ExitEdgeRelease")

# Cadence & freshness constants (units: seconds)
PARAM_REFRESH_S = 1.0
OSM_HINT_READ_INTERVAL_S = 0.2
LINE_STAMP_MAX_AGE_S = 0.35
GPS_MAX_AGE_S = 2.0
GAP_HIST_WINDOW_S = 3.0
GAP_HIST_MIN_LAG_S = 0.25         # 5 frames at 20 Hz
GAP_HIST_RESET_DT_S = 1.0
OPEN_CONFIRM_FRAMES = 5           # 0.25 s continuous opening at 20 Hz
ACTIVE_MAX_HOLD_S = 6.0
COMPLETE_COOLDOWN_S = 10.0
ABORT_COOLDOWN_S = 15.0

# K8 physical thresholds (explicit units & sign: right lateral gap > 0 in modelV2)
WHITE_SOLID_LINE = 11
JUNCTION_TYPE_MERGE = 2
FORK_RIGHT_TURN_INFO = 4

# Mode 1: Highway / Motorway (controlled_access == True)
HW_MAX_DIST_M = 180.0
HW_MIN_G1_M = 2.5
HW_MIN_G2_M = 2.5
HW_MIN_G4_M = 2.40                # Non-closing far 4s guard (blocks short highway emergency pullouts!)
HW_MIN_WIDEN_M = 1.0

# Mode 2: Grade-Separated National Fork (controlled_access == False)
NAT_MAX_DIST_M = 110.0
NAT_MIN_ROAD_LIMIT_KPH = 70.0
NAT_MIN_SPEED_KPH = 45.0
NAT_MIN_G1_M = 2.8
NAT_MIN_G2_M = 2.8
NAT_MIN_WIDEN_M = 1.2
NAT_MIN_G4_M = 2.85               # Lock B: far 4s edge stays wide - anti-bus-bay
NAT_G4_CLOSING_TOL_M = 0.05       # Lock B: g4 >= g1 - 0.05 m (non-closing)

# Lock A: OSM bifurcation start-node corridor (units: m, deg)
OSM_MIN_ALONG_M = -15.0
OSM_MAX_ALONG_M = 45.0
OSM_MAX_CROSS_M = 22.0
OSM_MAX_HDG_DIFF_DEG = 30.0
OSM_MAX_ENTRY_ANCHOR_S_M = 250.0  # covers stitched bridge/decel-lane trunk_link before physical opening

# Model confidence bounds
MAX_EDGE_STD_M = 1.0
MIN_RIGHT_LINE_PROB = 0.40

# Exact ModelConstants.T_IDXS interpolation pairs for t = 1.0s, 2.0s, 4.0s
# T_IDXS[10]=0.9765625, T_IDXS[11]=1.181640625 -> w1 = 0.11428571428571428
# T_IDXS[14]=1.9140625, T_IDXS[15]=2.197265625 -> w2 = 0.30344827586206896
# T_IDXS[20]=3.90625,   T_IDXS[21]=4.306640625 -> w4 = 0.23414634146341465
_W_T1 = (1.0 - 0.9765625) / (1.181640625 - 0.9765625)
_W_T2 = (2.0 - 1.9140625) / (2.197265625 - 1.9140625)
_W_T4 = (4.0 - 3.90625) / (4.306640625 - 3.90625)

# K8 Calm Highway Pre-Lane constants (monotonic: unknown <= 1-lane < 2+-lane!)
PRELANE_DIST_1_LANE_M = 1000.0
PRELANE_DIST_2PLUS_LANES_M = 1500.0
PRELANE_DIST_UNKNOWN_LANE_M = 1000.0
PRELANE_CONSECUTIVE_DWELL_S = 5.0
HW_PREPARE_ATC_TYPES = (
  "fork left prepare",
  "fork right prepare",
  "atc left prepare",
  "atc right prepare",
)


def _lerp_at(seq: list[float], i0: int, w: float) -> float:
  a = float(seq[i0])
  b = float(seq[i0 + 1])
  return a + (b - a) * w


def extract_right_edge_metrics(modeldata: Any) -> tuple[float, float, float, float, float] | None:
  """Extract `(g1_m, g2_m, g4_m, edge_std_m, right_line_prob)` in pure Python (F03 list-safe)."""
  if modeldata is None:
    return None
  try:
    lls = list(modeldata.laneLines)
    res = list(modeldata.roadEdges)
    llp = list(modeldata.laneLineProbs)
    stds = list(modeldata.roadEdgeStds)
    if len(lls) < 3 or len(res) < 2 or len(llp) < 3 or len(stds) < 2:
      return None
    l2y = list(lls[2].y)
    rey = list(res[1].y)
    if len(l2y) < 22 or len(rey) < 22:
      return None
    g1 = _lerp_at(rey, 10, _W_T1) - _lerp_at(l2y, 10, _W_T1)
    g2 = _lerp_at(rey, 14, _W_T2) - _lerp_at(l2y, 14, _W_T2)
    g4 = _lerp_at(rey, 20, _W_T4) - _lerp_at(l2y, 20, _W_T4)
    e_std = float(stds[1])
    p2 = float(llp[2])
  except (AttributeError, IndexError, TypeError, ValueError):
    return None
  if not (math.isfinite(g1) and math.isfinite(g2) and math.isfinite(g4) and
          math.isfinite(e_std) and math.isfinite(p2)):
    return None
  return g1, g2, g4, e_std, p2


def _extract_fresh_gps(now: float, carstate: Any, carrot_man: Any, v_ego_mps: float) -> tuple[float, float, float] | None:
  """Read fresh `(lat, lon, heading_deg)` in unified `time.monotonic()` domain, else None (fail-closed)."""
  if carrot_man is not None:
    fix_ns = int(getattr(carrot_man, "positionFixMonoTime", 0) or 0)
    if fix_ns > 0:
      fix_s = fix_ns * 1e-9
      hdg_ok = bool(getattr(carrot_man, "positionHeadingValid", False)) or v_ego_mps >= 5.0
      if 0.0 <= now - fix_s <= GPS_MAX_AGE_S and hdg_ok:
        lat = float(getattr(carrot_man, "xPosLat", 0.0) or 0.0)
        lon = float(getattr(carrot_man, "xPosLon", 0.0) or 0.0)
        hdg = float(getattr(carrot_man, "xPosAngle", 0.0) or 0.0)
        if math.isfinite(lat) and math.isfinite(lon) and math.isfinite(hdg) and (lat != 0.0 or lon != 0.0):
          return lat, lon, hdg
      return None

  # Secondary fallback ONLY when carrotMan has no fix timestamp (e.g. direct vehicleGps replay)
  vgps = getattr(carstate, "vehicleGps", None) if carstate is not None else None
  if vgps is not None and bool(getattr(vgps, "valid", False)) and bool(getattr(vgps, "headingValid", False)):
    sample_ns = int(getattr(vgps, "sampleMonoTime", 0) or 0)
    if sample_ns > 0:
      fix_s = boottime_ns_to_monotonic_s(sample_ns, now)
      if fix_s > 0.0 and 0.0 <= now - fix_s <= GPS_MAX_AGE_S:
        lat = float(getattr(vgps, "latitude", 0.0) or 0.0)
        lon = float(getattr(vgps, "longitude", 0.0) or 0.0)
        hdg = float(getattr(vgps, "headingDeg", 0.0) or 0.0)
        if math.isfinite(lat) and math.isfinite(lon) and math.isfinite(hdg) and (lat != 0.0 or lon != 0.0):
          return lat, lon, hdg
  return None


class K8ExitEdgeReleaseController:
  """20Hz-lightweight 5-lock solid-line exit opening controller for `DesireHelper`.

  ZERO disk/zlib OSM DB loading in 20Hz `modeld`: Mode 2 Lock A reads `/dev/shm/params`
  `K8OsmExitHint` (1.0s TTL fail-closed, written by `carrot_serv.py`). An optional
  pre-loaded `osm_db` may be injected ONLY by offline tests/replay harnesses.
  """

  def __init__(self, params: Any, *, params_mem: Any = None, osm_db: K8OsmRampDB | None = None) -> None:
    self._params = params
    if params_mem is not None:
      self._params_mem = params_mem
    elif Params is not None:
      try:
        self._params_mem = Params("/dev/shm/params")
      except Exception:
        self._params_mem = None
    else:
      self._params_mem = None
    self._osm_db: K8OsmRampDB | None = osm_db
    self._osm_db_loaded = osm_db is not None
    self._mode = 0
    self._last_param_check = -1e9
    self._last_hint_read = -1e9
    self._cached_osm_hint: tuple[float, bool] | None = None
    self._prev_now: float | None = None
    self._prev_lc_state = "off"
    self._gap_hist: deque[tuple[float, float]] = deque(maxlen=80)
    self._open_frames = 0
    self._active_owned = False
    self._active_since = -1e9
    self.cooldown_until = -1e9

  def _refresh_mode(self, now: float) -> int:
    if self._params is None:
      return self._mode
    if now - self._last_param_check >= PARAM_REFRESH_S or now < self._last_param_check:
      self._last_param_check = now
      try:
        raw = int(self._params.get_int(K8_EXIT_EDGE_PARAM))  # k8:100hz-ok (1s cached refresh)
        self._mode = raw if raw in (0, 1, 2) else 0
      except Exception:
        self._mode = 0
    return self._mode

  def _read_osm_exit_hint(self, now: float) -> bool:
    if self._params_mem is None:
      return False
    if (now - self._last_hint_read) >= OSM_HINT_READ_INTERVAL_S or now < self._last_hint_read:
      self._last_hint_read = now
      try:
        raw = self._params_mem.get(K8_OSM_EXIT_HINT_KEY)  # k8:100hz-ok (5Hz rate-limited /dev/shm)
      except Exception:
        raw = None
      self._cached_osm_hint = decode_osm_exit_hint(raw)
    hint = self._cached_osm_hint
    if hint is None:
      return False
    ts_mono, hit = hint
    if not (-OSM_EXIT_HINT_CLOCK_TOL_S <= now - ts_mono <= OSM_EXIT_HINT_TTL_S):
      self._cached_osm_hint = None
      return False
    return hit

  def confirm_started(self, now: float) -> None:
    """Called synchronously by `K8DesireHook.after_fsm` when THIS controller starts the LC."""
    self._active_owned = True
    self._active_since = now
    self._open_frames = 0

  def _reset_transient(self) -> None:
    self._open_frames = 0

  def _reset_all(self, *, clear_cooldown: bool = False) -> None:
    self._gap_hist.clear()
    self._open_frames = 0
    self._active_owned = False
    self._active_since = -1e9
    self._cached_osm_hint = None
    if clear_cooldown:
      self.cooldown_until = -1e9

  def update(
    self,
    *,
    now: float,
    carstate: Any,
    modeldata: Any,
    radar_state: Any,
    carrot_man: Any,
    right_side: Any,
    atc_type: str,
    blinker_state: int,
    atc_lane_change_only: bool,
    earlier_exit: bool,
    controlled_access: bool,
    lane_change_state: Any,
    prev_lane_change_state: Any = None,
    crossing_since: float,
    lateral_active: bool,
    long_active: bool,
    atc_valid: bool,
    indicator_valid: bool,
    nav_allowed: bool,
    lane_change_need_torque: int,
    driver_enabled: bool,
    stalk_press: int,
    remote: Any,
    next_lane_change: bool,
    atc_repeat_crossed: bool,
    desire_disable_count: int,
    trailer_maneuver_blocked: bool,
    overtake_busy: bool = False,
  ) -> tuple[bool, bool]:
    """Return `(release_solid_exit, abort_active_exit)`.

    When `K8ExitEdgeRelease == 0` (OFF), immediately returns `(False, False)` with
    zero RAM IPC reads and zero model/geometry overhead (`F16` stock parity).
    """
    lc_state = _lc_state_name(lane_change_state)
    prev_state = _lc_state_name(prev_lane_change_state) if prev_lane_change_state is not None else self._prev_lc_state
    self._prev_lc_state = lc_state

    mode = self._refresh_mode(now)
    if mode == 0:
      # Never counter-steer abort if vehicle already crossed the boundary (crossing_since >= 0.0)
      was_owned_uncrossed = self._active_owned and (crossing_since < 0.0)
      self._reset_all(clear_cooldown=False)
      self._prev_now = now
      return False, was_owned_uncrossed

    if self._prev_now is None or now < self._prev_now or (now - self._prev_now) > GAP_HIST_RESET_DT_S:
      self._gap_hist.clear()
      self._open_frames = 0
    self._prev_now = now

    # Update rolling 3.0s gap history continuously while enabled
    metrics = extract_right_edge_metrics(modeldata)
    widen = 0.0
    if metrics is not None:
      g1, g2, g4, e_std, p2 = metrics
      self._gap_hist.append((now, g1))
      cutoff = now - GAP_HIST_WINDOW_S
      while self._gap_hist and self._gap_hist[0][0] < cutoff:
        self._gap_hist.popleft()
      lag_cutoff = now - GAP_HIST_MIN_LAG_S
      prev_min = math.inf
      for ts_h, val_h in self._gap_hist:
        if ts_h <= lag_cutoff and val_h < prev_min:
          prev_min = val_h
      if math.isfinite(prev_min):
        widen = g1 - prev_min
    else:
      g1 = g2 = g4 = e_std = p2 = math.nan

    # Evaluate active ownership abort / completion FIRST (0.05s abort propagation)
    v_ego = float(getattr(carstate, "vEgo", 0.0) or 0.0) if carstate is not None else 0.0
    right_bsd_any = (
      right_side is None
      or getattr(right_side, "bsd_hold_counter", 1) > 0
      or bool(getattr(right_side, "side_object_detected", True))
      or bool(getattr(carstate, "rightBlindspot", True))
      or bool(getattr(carstate, "rightBlindspotOem", True))
      or bool(getattr(carstate, "tbtRightRearBlocked", True))
    )
    driver_override = (
      driver_enabled
      or stalk_press != BLINKER_NONE
      or bool(remote)
      or bool(getattr(carstate, "brakePressed", True))
      or bool(getattr(carstate, "steeringPressed", True))
      or bool(getattr(carstate, "cruiseCancelState", True))
    )

    if self._active_owned:
      if lc_state == "off":
        self._active_owned = False
        self._open_frames = 0
        self.cooldown_until = max(self.cooldown_until, now + COMPLETE_COOLDOWN_S)
        return False, False
      if lc_state == "preLaneChange" and prev_state == "laneChangeFinishing":
        self._active_owned = False
        self._open_frames = 0
        self.cooldown_until = max(self.cooldown_until, now + COMPLETE_COOLDOWN_S)
        return False, False
      if lc_state == "laneChangeFinishing":
        if driver_override or not lateral_active:
          self._active_owned = False
          self.cooldown_until = max(self.cooldown_until, now + ABORT_COOLDOWN_S)
        return False, False
      # Still in preLaneChange or laneChangeStarting BEFORE crossing: abort immediately on fault/MADS/BSD/override!
      if crossing_since < 0.0:
        still_safe = (
          long_active
          and lateral_active
          and nav_allowed
          and atc_valid
          and indicator_valid
          and not driver_override
          and not right_bsd_any
          and bool(target_front_clear(radar_state, left=False))
          and not trailer_maneuver_blocked
          and not overtake_busy
          and desire_disable_count == 0
          and (now - self._active_since) <= ACTIVE_MAX_HOLD_S
        )
        if not still_safe:
          self._active_owned = False
          self._open_frames = 0
          self.cooldown_until = max(self.cooldown_until, now + ABORT_COOLDOWN_S)
          return False, True
      return False, False

    # Not currently owning a maneuver -> check cooldown on EVERY entry path
    if now < self.cooldown_until:
      self._reset_transient()
      return False, False

    # Lock 1: Cruise-ON, lateral active, sensor validity, no driver/overtake conflict
    if (
      carstate is None
      or right_side is None
      or metrics is None
      or not math.isfinite(v_ego)
      or not long_active
      or not lateral_active
      or not atc_valid
      or not indicator_valid
      or not nav_allowed
      or driver_override
      or lane_change_need_torque != 0
      or (next_lane_change and not atc_repeat_crossed)
      or desire_disable_count != 0
      or trailer_maneuver_blocked
      or overtake_busy
      or not bool(getattr(carstate, "canValid", False))
      or bool(getattr(carstate, "vehicleSensorsInvalid", True))
      or str(getattr(carstate, "gearShifter", "")) != "drive"
      or bool(getattr(carstate, "steerFaultTemporary", True))
      or bool(getattr(carstate, "steerFaultPermanent", True))
      or bool(getattr(carstate, "naviTunnel", False))
      or bool(getattr(carstate, "naviRoundabout", False))
    ):
      self._reset_transient()
      return False, False

    # Lock 2: Active right-fork ATC ONLY (`xTurnInfo == 4` & `atc_type == "fork right"`), never earlier exit or merge
    x_turn = int(getattr(carrot_man, "xTurnInfo", -1) if carrot_man is not None else -1)
    x_dist = float(getattr(carrot_man, "xDistToTurn", 0.0) if carrot_man is not None else 0.0)
    jtype = int(getattr(carstate, "vehicleNaviJunctionType", 0) or 0)
    if (
      not atc_lane_change_only
      or blinker_state != BLINKER_RIGHT
      or atc_type != "fork right"
      or x_turn != FORK_RIGHT_TURN_INFO
      or not math.isfinite(x_dist)
      or x_dist <= 0.0
      or earlier_exit
      or jtype == JUNCTION_TYPE_MERGE
    ):
      self._reset_transient()
      return False, False

    # Determine Mode 1 (Highway) vs Mode 2 (National Grade-Separated Fork)
    if controlled_access:
      is_mode2 = False
      max_dist = HW_MAX_DIST_M
      min_g1 = HW_MIN_G1_M
      min_g2 = HW_MIN_G2_M
      min_widen = HW_MIN_WIDEN_M
    else:
      if mode < 2:
        self._reset_transient()
        return False, False
      v_kph = v_ego * 3.6
      # Prefer navi nRoadLimitSpeed (avoids K8 0x1FA false ramp sign latch); never allow speeding in <70 kph urban zones!
      nav_lim = float(getattr(carrot_man, "nRoadLimitSpeed", 0) or 0) if carrot_man is not None else 0.0
      road_lim = nav_lim if nav_lim > 0.0 else float(getattr(carstate, "speedLimit", 0) or 0)
      if not (road_lim >= NAT_MIN_ROAD_LIMIT_KPH and v_kph >= NAT_MIN_SPEED_KPH):
        self._reset_transient()
        return False, False
      is_mode2 = True
      max_dist = NAT_MAX_DIST_M
      min_g1 = NAT_MIN_G1_M
      min_g2 = NAT_MIN_G2_M
      min_widen = NAT_MIN_WIDEN_M

    if x_dist > max_dist:
      self._reset_transient()
      return False, False

    # Lock 3 (Reinforcement ④): Strict K8 `0x1B5` white solid (`== 11`) ONLY + fresh line stamp
    line_raw = int(getattr(right_side, "lane_line_info_raw", 0) or 0)
    line_ns = int(getattr(carstate, "laneLineInfoMonoTime", 0) or 0)
    line_stamp = boottime_ns_to_monotonic_s(line_ns, now) if line_ns > 0 else 0.0
    if line_raw != WHITE_SOLID_LINE or line_stamp <= 0.0 or not (0.0 <= now - line_stamp < LINE_STAMP_MAX_AGE_S):
      self._reset_transient()
      return False, False

    # Lock 4: BSD / OEM BSD / Rear inputs / Side & Front Radar clear
    if (
      right_bsd_any
      or not bool(getattr(carstate, "tbtRearInputsAvailable", False))
      or not target_front_clear(radar_state, left=False)
    ):
      self._reset_transient()
      return False, False

    # Lock 5: Physical geometry opening + confidence + continuous 0.25s counter (Lock C)
    geom_ok = (g1 >= min_g1 and g2 >= min_g2 and e_std <= MAX_EDGE_STD_M and p2 >= MIN_RIGHT_LINE_PROB)
    if is_mode2:
      # Mode 2 Lock B: Non-closing 3~4s far road edge (rejects short bus bays & pullouts!)
      geom_ok = geom_ok and (g4 >= g1 - NAT_G4_CLOSING_TOL_M) and (g4 >= NAT_MIN_G4_M)
    else:
      # Mode 1 non-closing guard: rejects short 30-50 m highway emergency pullouts (all 11 real IC exits have g4 >= 2.50 m)
      geom_ok = geom_ok and (g4 >= HW_MIN_G4_M)

    if geom_ok:
      self._open_frames = min(self._open_frames + 1, 20)
    else:
      self._open_frames = 0

    if self._open_frames < OPEN_CONFIRM_FRAMES or widen < min_widen:
      return False, False

    # Mode 2 Lock A: Nationwide OSM right-exit match (production reads /dev/shm/params K8OsmExitHint from carrot_serv!)
    if is_mode2:
      if self._osm_db is not None:
        # Offline replay / test injection path ONLY
        gps = _extract_fresh_gps(now, carstate, carrot_man, v_ego)
        if gps is None:
          return False, False
        lat, lon, hdg = gps
        hit = self._osm_db.find_nearby_link_start(
          lat, lon, hdg,
          min_along_m=OSM_MIN_ALONG_M,
          max_along_m=OSM_MAX_ALONG_M,
          max_cross_m=OSM_MAX_CROSS_M,
          max_hdg_diff_deg=OSM_MAX_HDG_DIFF_DEG,
          max_anchor_s_m=OSM_MAX_ENTRY_ANCHOR_S_M,
          require_right_exit=True,
        )
        if hit is None:
          return False, False
      elif not self._read_osm_exit_hint(now):
        return False, False

    # Only emit release when FSM is in preLaneChange ready to start
    if lc_state == "preLaneChange":
      return True, False

    return False, False


class K8CalmPreLaneHelper:
  """Option A: Highway `AtcPreLaneChange` lane-aware distance & 5.0s consecutive dwell.

  Active ONLY when `K8LaneEscape` or `K8ExitEdgeRelease` is enabled. When ALL K8 toggles
  are OFF, returns `pre_lane_direction` unmodified (`F16` 100% stock parity).
  """

  def __init__(self, params: Any) -> None:
    self._params = params
    self._enabled = False
    self._last_param_check = -1e9
    self._prev_lc_state = "off"
    self._prev_was_hw_pre_lane = False
    self.dwell_until = -1e9

  @property
  def enabled(self) -> bool:
    return self._enabled

  def _refresh_enabled(self, now: float) -> bool:
    if self._params is None:
      return self._enabled
    if now - self._last_param_check >= PARAM_REFRESH_S or now < self._last_param_check:
      self._last_param_check = now
      en = False
      try:
        for key in K8_CALM_PRELANE_PARAMS:
          if key == K8_EXIT_EDGE_PARAM:
            if int(self._params.get_int(key)) > 0:  # k8:100hz-ok (1s cached refresh)
              en = True
              break
          elif bool(self._params.get_bool(key)):  # k8:100hz-ok (1s cached refresh)
            en = True
            break
      except Exception:
        en = False
      self._enabled = en
    return self._enabled

  def filter_direction(
    self,
    *,
    now: float,
    pre_lane_direction: int,
    carstate: Any,
    carrot_man: Any,
    controlled_access: bool,
    lane_change_state: Any,
    atc_pre_lane_move: bool,
    driver_enabled: bool,
  ) -> int:
    lc_state = _lc_state_name(lane_change_state)
    prev_state = self._prev_lc_state
    self._prev_lc_state = lc_state

    if not self._refresh_enabled(now):
      self._prev_was_hw_pre_lane = False
      self.dwell_until = -1e9
      return pre_lane_direction

    if driver_enabled:
      self._prev_was_hw_pre_lane = False
      self.dwell_until = -1e9
      return pre_lane_direction

    # Detect completion of a highway pre-lane move -> arm 5.0s stabilization dwell (anti-double-sweep!)
    if prev_state == "laneChangeFinishing" and lc_state in ("off", "preLaneChange") and self._prev_was_hw_pre_lane:
      self.dwell_until = max(self.dwell_until, now + PRELANE_CONSECUTIVE_DWELL_S)
      self._prev_was_hw_pre_lane = False
    elif lc_state == "off":
      # Clear orphan flag after any aborted maneuver (e.g. laneChangeStarting -> off)
      self._prev_was_hw_pre_lane = False

    if lc_state in ("laneChangeStarting", "laneChangeFinishing"):
      if atc_pre_lane_move and controlled_access:
        self._prev_was_hw_pre_lane = True
      return pre_lane_direction

    if pre_lane_direction == BLINKER_NONE or not controlled_access:
      return pre_lane_direction

    atc_type = str(getattr(carrot_man, "atcType", "") if carrot_man is not None else "")
    if atc_type not in HW_PREPARE_ATC_TYPES:
      return pre_lane_direction

    # Rule 2: 5.0s calm stabilization dwell between consecutive automatic highway lane changes
    if now < self.dwell_until:
      return BLINKER_NONE

    # Rule 1: Lane-aware highway start distance (1 lane = 1000m, 2+ lanes = 1500m, unknown = 1000m)
    x_dist = float(getattr(carrot_man, "xDistToTurn", 0.0) if carrot_man is not None else 0.0)
    if not math.isfinite(x_dist) or x_dist <= 0.0:
      return BLINKER_NONE

    lane = int(getattr(carstate, "vehicleNaviCurrentLane", 0) or 0) if carstate is not None else 0
    count = int(getattr(carstate, "vehicleNaviLaneCount", 0) or 0) if carstate is not None else 0
    if bool(getattr(carstate, "canValid", False)) and 1 <= lane <= count < 15:
      lanes_to_move = (lane - 1) if pre_lane_direction == BLINKER_LEFT else (count - lane)
      if lanes_to_move <= 0:
        return BLINKER_NONE
      max_dist = PRELANE_DIST_1_LANE_M if lanes_to_move == 1 else PRELANE_DIST_2PLUS_LANES_M
    else:
      max_dist = PRELANE_DIST_UNKNOWN_LANE_M

    if x_dist > max_dist:
      return BLINKER_NONE
    return pre_lane_direction
