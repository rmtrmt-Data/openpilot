"""Overtake V2 lateral state machine for 2026 Kia K8 HEV PE (aabc88/openpilot:navi).

Pure-Python (zero NumPy, zero file I/O, zero print) Tier 3 module.
Strict invariants:
  - Right overtaking is unconditionally forbidden (overtake = LEFT only, return = RIGHT only).
  - F16 ALL-OFF: OvertakeV2Mode == 0 returns immediately with 0 IPC writes and 0 side effects.
  - F03: Every pycapnp list is converted via list(...) before slicing.
  - F19 / 00000553: Stock camera lane line whitelist == 10 (white dashed) for >= 1.0 s.
  - F22: Right auto-return requires physical OEM BSD / corner-radar pass confirmation after
    entering lane 1 (never timer-only or estimated-distance fallback).
  - CanfdBlinkerKick integration: verifies physical blinkerLamp illumination before counting
    1.8 s preblink, isolates lamp echo via boundary_indicator.own(), and only treats physical
    stalk/driver input as driver override/cancel.
  - Full exception isolation + 2nd-level clear_all() guard + circuit breaker (3 consecutive
    errors OR 5 errors within 60 s -> permanently OFF for this drive).
"""

from collections import deque
from dataclasses import dataclass, field
import logging
import math
import time
from typing import Any, Callable

from openpilot.selfdrive.controls.lib.overtake_signal import (
  KPH_TO_MS,
  MS_TO_KPH,
  OvertakeSignalWriter,
  PlannerContext,
  PlannerContextReader,
  SIGNAL_STATE_ACTIVE,
  SIGNAL_STATE_COAST,
  SIGNAL_STATE_OFF,
  boottime_ns,
  clip_float,
  finite_float,
  make_persistent_params,
)

try:
  from openpilot.common.swaglog import cloudlog as _cloudlog
except Exception:
  _cloudlog = logging.getLogger(__name__)


# Direction constants matching desire_lib.constants
DIR_NONE = 0
DIR_LEFT = 1
DIR_RIGHT = 2

# Phases
PHASE_IDLE = "IDLE"
PHASE_PREBLINK_LEFT = "PREBLINK_LEFT"
PHASE_CHANGING_LEFT = "CHANGING_LEFT"
PHASE_OVERTAKING = "OVERTAKING"
PHASE_PREBLINK_RIGHT = "PREBLINK_RIGHT"
PHASE_CHANGING_RIGHT = "CHANGING_RIGHT"

# Fixed single-value tuning constants (all SI: m, m/s, s)
PARAM_REFRESH_S = 1.0
PREBLINK_CONFIRM_S = 1.8
LAMP_FIRST_LIGHT_TIMEOUT_S = 2.2
LAMP_DARK_CANCEL_S = 1.0
START_CONFIRM_TIMEOUT_S = 0.30

# Speed thresholds (m/s)
CRUISE_MIN_ENTER_MS = 70.0 * KPH_TO_MS
CRUISE_MIN_EXIT_MS = 60.0 * KPH_TO_MS
HIGHWAY_VEGO_ENTER_MS = 70.0 * KPH_TO_MS
HIGHWAY_VEGO_EXIT_MS = 60.0 * KPH_TO_MS
NATIONAL_VEGO_ENTER_MS = 60.0 * KPH_TO_MS
NATIONAL_VEGO_EXIT_MS = 50.0 * KPH_TO_MS
NATIONAL_LIMIT_MIN_KPH = 70.0
NATIONAL_ROAD_CONFIRM_S = 5.0
TRAFFIC_STOP_HOLD_S = 12.0

# Lane geometry & road edge
LANE_PROB_MIN = 0.55
LANE_PROB_AVG_MIN = 0.65
LANE_WIDTH_ENTER_MIN_M = 2.7
LANE_WIDTH_ENTER_MAX_M = 4.1
LANE_WIDTH_ABORT_MIN_M = 2.5
LANE_WIDTH_ABORT_MAX_M = 4.3
ROAD_EDGE_ENTER_MIN_M = 3.0
ROAD_EDGE_ABORT_MIN_M = 2.6
ROAD_EDGE_STD_ENTER_MAX_M = 1.8
ROAD_EDGE_STD_EXIT_MAX_M = 1.5
STOCK_LINE_CONFIRM_S = 1.0
STOCK_LINE_WHITE_DASHED = 10
STOCK_LINE_FORK_ENTRANCE = 15
STOCK_LINE_YELLOW_CODES = (20, 21)
STOCK_LINE_BLUE_CODES = (30, 31)
STOCK_LINE_MAX_AGE_NS = 350_000_000
STOCK_GEOM_MAX_AGE_NS = 350_000_000
STOCK_POS_MISMATCH_MAX_M = 0.55

# Curvature / lateral accel prediction (modelV2.orientationRate.z indices 14..20 = 1.91..3.91 s)
CURVE_IDX_START = 14
CURVE_IDX_END = 21
CURVE_LAT_ACCEL_ENTER_MS2 = 1.5
CURVE_LAT_ACCEL_EXIT_MS2 = 1.2

# Holds & locks (s / m)
COLOR_HOLD_S = 12.0
FORK15_HOLD_S = 9.0
EDGE_EMA_ALPHA = 0.20
EDGE_WINDOW_S = 1.5
EDGE_JUMP_M = 1.8
EDGE_JUMP_NEAR_MAX_M = 4.5
EDGE_HOLD_S = 4.0
BLOCK_LANE1_ENTER_M = 6.2
BLOCK_LANE1_EXIT_M = 5.8
SPEED_CAM_BLOCK_DIST_M = 450.0
SPEED_BUMP_BLOCK_DIST_M = 250.0
TOLL_PRE_BLOCK_DIST_M = 500.0
TOLL_POST_BLOCK_DIST_M = 150.0
ROUTE_FORK_LOCK_DIST_M = 2000.0
JUNCTION_NEAR_LOCK_DIST_M = 300.0
TBT_DROPOUT_HOLD_S = 5.0
TBT_DROPOUT_TRIGGER_DIST_M = 150.0
MERGE_HOLD_S = 8.0
LANE_COUNT_CHANGE_HOLD_S = 7.0

# Corner radar 4-channel & side clearance
CORNER_INVALID_DIST_M = 0.1
CORNER_JUMP_RESET_M = 5.0
CORNER_SUDDEN_CLOSE_MAX_M = 22.0
CORNER_MIN_DT_S = 0.04
CORNER_EMA_ALPHA = 0.35
CORNER_VALID_UPDATES_MIN = 2
REAR_ABS_BLOCK_M = 20.0
REAR_CHECK_MAX_M = 25.0
REAR_SATURATED_ENTER_M = 24.85
REAR_SATURATED_EXIT_M = 24.4
REAR_RECEDED_MIN_LAST_M = 18.0
REAR_RECEDED_MIN_DELTA_M = -0.05
REAR_RECEDED_MIN_GAIN_M = 0.3
REAR_RECEDED_GRACE_S = 0.50
REAR_FAR_HOLD_S = 1.0
REAR_SAT_STEADY_RELEASE_S = 5.0
REAR_SAT_LAT_JUMP_M = 1.5
REAR_EXIT_SAT_TTC_HOLD_S = 0.50
REAR_TTC_HOLD_S = 1.0
REAR_TTC_MIN_SAMPLES = 6
REAR_TTC_MAX_SAMPLES = 11
REAR_TTC_JUMP_RESET_M = 2.5
REAR_TTC_CLOSING_MIN_MS = 1.5
REAR_TTC_RECEDE_RELEASE_MS = 0.5
REAR_TTC_HIGH_SPEED_MS = 95.0 * KPH_TO_MS
REAR_TTC_LIMIT_HIGH_S = 5.5
REAR_TTC_LIMIT_LOW_S = 4.5
REAR_ADJ_LAT_MAX_M = 4.6
REAR_RECEDE_MIN_MS = 1.0
FRONT_ABS_BLOCK_M = 20.0
FRONT_APPROACH_MAX_M = 45.0
APPROACH_RATE_THRESH_MS = -1.0
ABORT_SIDE_DIST_M = 18.0
ABORT_APPROACH_FRAMES = 2
SIDE_CLEAR_REQ_S = 2.5
DISPLAY_ICON_MAX_AGE_MS = 500
RADAR_MD_MAX_GAP_S = 0.30

# Adjacent multi-track & F22 bounds
ADJ_TRACK_MAX_DPATH_M = 5.2
ADJ_TRACK_SBS_MIN_M = -15.0
ADJ_TRACK_SBS_MAX_M = 5.0
ADJ_TRACK_REAR_MIN_M = -25.0
ADJ_TRACK_REAR_MIN_VREL_MS = -1.0
F22_RF_PASS_MAX_M = 15.0
F22_RR_PASS_MAX_M = 10.0
F22_RF_AHEAD_HOLD_M = 24.9
UNCROSSED_RELABEL_NEAR_M = 1.0
UNCROSSED_RELABEL_JUMP_M = 1.5
UNCROSSED_LEAD_SPEED_TOL_MS = 3.0

# Target front & lead slow rules
STOPPED_FAR_SPEED_MS = 40.0 * KPH_TO_MS
STOPPED_FAR_DIST_M = 150.0
STOPPED_FAR_DEBOUNCE_S = 0.25
LEFT_GAP_MIN_M = 45.0
LEFT_GAP_TIME_S = 1.8
RIGHT_GAP_MIN_M = 55.0
RIGHT_GAP_TIME_S = 2.2
TARGET_TTC_MIN_S = 5.0
GATE_TTC_MIN_S = 3.0
TARGET_DECEL_ENTER_MS2 = -0.8
TARGET_DECEL_EXIT_MS2 = -0.5
A_EGO_DECEL_ENTER_MS2 = -1.8
A_EGO_DECEL_EXIT_MS2 = -1.2
LEAD_HARD_DECEL_ENTER_MS2 = -1.5
LEAD_HARD_DECEL_EXIT_MS2 = -1.0
LEAD_ACCEL_ENTER_MS2 = 0.5
LEAD_ACCEL_EXIT_MS2 = 0.3
ACCEL_DEBOUNCE_S = 0.25
LEFT_SPEED_ADVANTAGE_MS = 6.0 * KPH_TO_MS
LEFT_WASTED_CHECK_DIST_M = 100.0
LEFT_DOMINO_DIST_M = 120.0
LEFT_DOMINO_SLOW_MARGIN_MS = 10.0 * KPH_TO_MS
LEFT_PREEMPT_RATIO = 0.90
RIGHT_SLOW_DIST_M = 110.0
RIGHT_SLOW_MARGIN_MS = 5.0 * KPH_TO_MS
RIGHT_PINGPONG_CATCHUP_S = 15.0
RIGHT_FRONT_CLEAR_REQ_S = 1.8
CONGESTION_CHECK_DIST_M = 100.0
CONGESTION_SPEED_RATIO = 0.65

# Overtake trigger distances & speeds
OVERTAKE_MIN_DIST_BASE_M = 20.0
OVERTAKE_MIN_DIST_TIME_S = 0.9
GATE_MIN_DIST_BASE_M = 12.0
GATE_MIN_DIST_TIME_S = 0.6
NORMAL_OVERTAKE_MAX_M = 55.0
PREEMPT_OVERTAKE_MAX_M = 95.0
LEAD_SLOW_MARGIN_MS = 8.0 * KPH_TO_MS
LEAD_RECOVER_MARGIN_MS = 3.0 * KPH_TO_MS
LEAD_SLOW_CONFIRM_S = 2.5
LEAD_PREEMPT_EGO_DIFF_MS = 3.0 * KPH_TO_MS
LEAD_PREEMPT_CRUISE_DIFF_MS = 10.0 * KPH_TO_MS
PREBLINK_LEAD_RECOVER_S = 0.5
PREBLINK_LEAD_SHIFT_CONFIRM_S = 0.25
GATE_LEAD_MISSING_MAX_S = 0.35
LEAD_LEFT_DRIFT_Y_M = 0.85
LEAD_LEFT_DRIFT_COMB_Y_M = 0.40
LEAD_LEFT_DRIFT_VLAT_MS = 0.35
LEAD_VLAT_EMA_ALPHA = 0.25
LEAD_TRACK_JUMP_M = 5.0
STRAIGHT_PATH_Y_MAX_M = 0.30
SECTION_ACTIVE_DECEL_MARGIN_KPH = 1.0

# Abort & crossed_boundary (K8 half-width = 0.94 m)
ABORT_MAX_TIME_S = 1.0
BOUNDARY_TOWARD_MAX_M = 0.50
BOUNDARY_LINE_DIST_MIN_M = 1.15
PHYS_CROSS_TOWARD_M = 1.20
PHYS_CROSS_LINE_DIST_M = 0.35
CENTER_JUMP_LATCH_M = 1.2
LANE_PROB_RELIABLE_MIN = 0.30
LANE_WIDTH_RELIABLE_MIN_M = 2.2
LANE_WIDTH_RELIABLE_MAX_M = 5.0

# Return, timeouts, boost caps, cooldowns
RETURN_MIN_HOLD_S = 7.0
RETURN_POST_PASS_S = 3.0
RETURN_SESSION_TTL_S = 75.0
OVERTAKING_MAX_S = 75.0
LANE1_BLOCKED_TIMEOUT_S = 18.0
NO_RETURN_CLEAR_HOLD_S = 4.0
BOOST_SINGLE_CAP_S = 75.0  # Aligned with RETURN_SESSION_TTL_S / OVERTAKING_MAX_S (75.0 s)
BOOST_CONTINUOUS_CAP_S = 120.0
BOOST_COAST_MAX_S = 10.0  # 20 kph / 2.5 kph/s = 8.0 s max coast + 2.0 s margin
HARD_ROAD_ENV_CANCEL_REASONS = frozenset((
  "not_highway",
  "national_limit_below_70",
  "traffic_signal_hold",
  "tollgate",
  "navi_roundabout",
  "school_zone",
  "navi_tunnel",
  "speed_bump",
  "section_control",
  "mode_invalid",
))
HARD_OVERTAKE_EXIT_REASONS = frozenset((
  "not_highway",
  "national_limit_below_70",
  "traffic_signal_hold",
  "tollgate",
  "navi_roundabout",
  "mode_invalid",
))
COOLDOWN_DRIVER_CANCEL_S = 25.0
COOLDOWN_MANUAL_OP_S = 12.0
COOLDOWN_GAS_RELEASE_S = 6.0
COOLDOWN_COMPLETE_S = 12.0
COOLDOWN_ABORT_S = 6.0
COOLDOWN_ESP_ACTIVE_S = 30.0
MANUAL_STEER_DISCARD_S = 0.5
CAM_LANE_DROP_GRACE_S = 1.5
CAM_LANE_DROP_DEBOUNCE_S = 0.5

# Circuit breaker
CB_MAX_CONSECUTIVE_ERRORS = 3
CB_MAX_WINDOW_ERRORS = 5
CB_WINDOW_S = 60.0

# Carrot desiredSource values that represent real deceleration advisories (excluding plain 'road')
REAL_DECEL_SOURCES = frozenset((
  "cam", "section", "hda", "hda_section", "bump", "hda_bump",
  "school", "hda_curve", "hda_ramp", "vturn", "atc", "hda_atc", "atc2",
  "police", "waze", "route", "k8_gap",
))
SECTION_DECEL_SOURCES = frozenset(("section", "hda_section"))
NON_SECTION_DECEL_SOURCES = REAL_DECEL_SOURCES - SECTION_DECEL_SOURCES
SPEED_CAM_SDI_TYPES = frozenset((0, 1, 2, 3, 4, 5, 6, 7, 8, 75, 76, 100, 101))
TUNNEL_SDI_TYPES = frozenset((24, 65))
TOLL_SDI_TYPE = 26
ROUTE_FORK_TURN_INFOS = frozenset((1, 2, 3, 4, 5, 7))
STOCK_FORK_TURN_INFOS = frozenset((1, 2, 3, 4, 5, 7, 10))


_LANE_CHANGE_STATE_NAMES: dict[int, str] = {
  0: "off",
  1: "preLaneChange",
  2: "laneChangeStarting",
  3: "laneChangeFinishing",
}


def _state_name(enum_or_str: Any) -> str:
  if enum_or_str is None:
    return "off"
  if isinstance(enum_or_str, str):
    return enum_or_str
  name = getattr(enum_or_str, "name", None)
  if isinstance(name, str):
    return name
  return str(enum_or_str)


def _lane_change_state_name(enum_or_str: Any, state_cls: Any = None) -> str:
  if enum_or_str is None:
    return "off"
  if isinstance(enum_or_str, str):
    return enum_or_str
  if state_cls is not None:
    for attr in ("off", "preLaneChange", "laneChangeStarting", "laneChangeFinishing"):
      if hasattr(state_cls, attr) and enum_or_str == getattr(state_cls, attr):
        return attr
  name = getattr(enum_or_str, "name", None)
  if isinstance(name, str):
    return name
  if isinstance(enum_or_str, int) and not isinstance(enum_or_str, bool):
    return _LANE_CHANGE_STATE_NAMES.get(enum_or_str, str(enum_or_str))
  return str(enum_or_str)


def _is_turn_direction_active(val: Any) -> bool:
  if val is None:
    return False
  if isinstance(val, bool):
    return val
  if isinstance(val, int):
    return val != 0
  return _state_name(val).strip().lower() not in ("", "none", "off", "0")


def _opt_int(obj: Any, attr: str, default: int) -> int:
  raw = getattr(obj, attr, default)
  return default if raw is None else int(raw)


@dataclass
class CornerChannelState:
  sat_enter_m: float = 0.0
  sat_exit_m: float = 0.0
  prev_dist: float = 0.0
  prev_update_mono: float = 0.0
  d_rate: float = 0.0
  valid_updates: int = 0
  d_rate_valid: bool = False
  approach_frames: int = 0
  sudden_close_abort: bool = False
  saturated: bool = False
  # Rear saturation distinction (receded_out vs far_approaching) & OLS TTC state
  last_raw_dist: float = 0.0
  last_delta_m: float = 0.0
  recede_min_dist_m: float = 0.0
  receded_out: bool = False
  receded_grace_s: float = 0.0
  far_approaching: bool = False
  far_hold_s: float = 0.0
  sat_steady_s: float = 0.0
  sat_prev_adjacent: bool = False
  sat_prev_lat: float = 0.0
  ttc_hist: deque = field(default_factory=lambda: deque(maxlen=REAR_TTC_MAX_SAMPLES))
  ttc_hold_s: float = 0.0
  ttc_closing: bool = False

  def reset(self) -> None:
    self.prev_dist = 0.0
    self.prev_update_mono = 0.0
    self.d_rate = 0.0
    self.valid_updates = 0
    self.d_rate_valid = False
    self.approach_frames = 0
    self.sudden_close_abort = False
    self.saturated = False

  def _update_rear_ols_ttc(self, d: float, now: float, lat: float, v_ego_ms: float, dt: float, was_far: bool) -> None:
    if d <= CORNER_INVALID_DIST_M or d >= self.sat_enter_m:
      self.ttc_hist.clear()
      self.ttc_closing = False
      self.ttc_hold_s = max(0.0, self.ttc_hold_s - dt)
      return
    if was_far and d >= REAR_RECEDED_MIN_LAST_M and not self.ttc_hist:
      self.ttc_hold_s = max(self.ttc_hold_s, REAR_EXIT_SAT_TTC_HOLD_S)
    if self.ttc_hist:
      last_t, last_d = self.ttc_hist[-1]
      if abs(last_d - d) >= REAR_TTC_JUMP_RESET_M or now < last_t or (now - last_t) > 0.35:
        self.ttc_hist.clear()
    if not self.ttc_hist or now > self.ttc_hist[-1][0]:
      self.ttc_hist.append((now, d))
    n = len(self.ttc_hist)
    if n >= REAR_TTC_MIN_SAMPLES:
      t0 = self.ttc_hist[0][0]
      ts = [pt[0] - t0 for pt in self.ttc_hist]
      ds = [pt[1] for pt in self.ttc_hist]
      t_mean = sum(ts) / n
      d_mean = sum(ds) / n
      num = sum((tk - t_mean) * (dk - d_mean) for tk, dk in zip(ts, ds))
      den = sum((tk - t_mean) * (tk - t_mean) for tk in ts)
      if den > 1e-6:
        slope = num / den
        abs_lat = abs(finite_float(lat, 0.0))
        adjacent = (not (0.5 <= abs_lat <= 6.0)) or (abs_lat <= REAR_ADJ_LAT_MAX_M)
        ttc_limit = REAR_TTC_LIMIT_HIGH_S if v_ego_ms >= REAR_TTC_HIGH_SPEED_MS else REAR_TTC_LIMIT_LOW_S
        if adjacent and (-slope) >= REAR_TTC_CLOSING_MIN_MS and (d / (-slope)) < ttc_limit:
          self.ttc_closing = True
          self.ttc_hold_s = REAR_TTC_HOLD_S
          return
        if slope > REAR_TTC_RECEDE_RELEASE_MS:
          self.ttc_closing = False
          self.ttc_hold_s = 0.0
          return
    self.ttc_closing = False
    self.ttc_hold_s = max(0.0, self.ttc_hold_s - dt)

  def update(self, dist: float, now: float, *, lat: float = 0.0, v_ego_ms: float = 0.0, dt: float = 0.05) -> None:
    self.sudden_close_abort = False
    d = finite_float(dist, 0.0)
    safe_dt = clip_float(finite_float(dt, 0.05), 0.0, 0.25)

    # Rear channel saturation distinction (receded_out vs far_approaching) & OLS TTC
    if self.sat_enter_m > 0.0:
      was_far = self.far_approaching
      was_saturated = self.saturated
      was_sat_unreceded = was_saturated and (not self.receded_out)
      if d <= CORNER_INVALID_DIST_M:
        self.far_approaching = False
        self.receded_grace_s = REAR_RECEDED_GRACE_S if self.receded_out else max(0.0, self.receded_grace_s - safe_dt)
        self.receded_out = False
        self.far_hold_s = max(0.0, self.far_hold_s - safe_dt)
        self.sat_steady_s = 0.0
        self.sat_prev_adjacent = False
        self.sat_prev_lat = 0.0
        self.last_delta_m = 0.0
        self.last_raw_dist = 0.0
        self.recede_min_dist_m = 0.0
        self._update_rear_ols_ttc(0.0, now, lat, v_ego_ms, safe_dt, was_far or was_sat_unreceded)
        self.reset()
        return
      exit_thresh = self.sat_exit_m if self.sat_exit_m > 0.0 else self.sat_enter_m
      in_sat = (d >= self.sat_enter_m) or (was_saturated and d > exit_thresh)
      if not in_sat:
        self.far_approaching = False
        self.saturated = False
        self.sat_steady_s = 0.0
        self.sat_prev_adjacent = False
        self.sat_prev_lat = 0.0
        if (not was_saturated) and (CORNER_INVALID_DIST_M < self.last_raw_dist < self.sat_enter_m):
          delta_raw = d - self.last_raw_dist
          self.last_delta_m = delta_raw
          if delta_raw >= REAR_RECEDED_MIN_DELTA_M:
            if self.recede_min_dist_m <= CORNER_INVALID_DIST_M:
              self.recede_min_dist_m = self.last_raw_dist
            else:
              self.recede_min_dist_m = min(self.recede_min_dist_m, self.last_raw_dist)
          else:
            self.recede_min_dist_m = d
        else:
          self.last_delta_m = 0.0
          self.recede_min_dist_m = d
        self.receded_grace_s = 0.0
        self.receded_out = False
        self.far_hold_s = 0.0
        self._update_rear_ols_ttc(d, now, lat, v_ego_ms, safe_dt, was_far or was_sat_unreceded)
        self.last_raw_dist = d
      else:
        abs_lat = abs(finite_float(lat, 0.0))
        adjacent = (not (0.5 <= abs_lat <= 6.0)) or (abs_lat <= REAR_ADJ_LAT_MAX_M)
        if not was_saturated:
          recede_gain = (
            (self.last_raw_dist - self.recede_min_dist_m)
            if self.recede_min_dist_m > CORNER_INVALID_DIST_M
            else 0.0
          )
          self.receded_out = (
            (
              self.last_raw_dist >= REAR_RECEDED_MIN_LAST_M
              and self.last_delta_m >= REAR_RECEDED_MIN_DELTA_M
              and recede_gain >= REAR_RECEDED_MIN_GAIN_M
            )
            or (self.last_raw_dist <= CORNER_INVALID_DIST_M and self.receded_grace_s > 0.0)
          )
        if (not adjacent) or self.receded_out:
          self.sat_steady_s = 0.0
        else:
          lat_jumped = (
            self.sat_prev_lat > CORNER_INVALID_DIST_M
            and abs_lat > CORNER_INVALID_DIST_M
            and abs(abs_lat - self.sat_prev_lat) > REAR_SAT_LAT_JUMP_M
          )
          if (not was_saturated) or (not self.sat_prev_adjacent) or lat_jumped:
            self.sat_steady_s = 0.0
          else:
            self.sat_steady_s = min(60.0, self.sat_steady_s + safe_dt)
        self.sat_prev_adjacent = adjacent
        self.sat_prev_lat = abs_lat
        self.receded_grace_s = 0.0
        self.recede_min_dist_m = 0.0
        self.saturated = True
        self.far_approaching = (
          adjacent
          and (not self.receded_out)
          and (self.sat_steady_s < (REAR_SAT_STEADY_RELEASE_S - 1e-6))
        )
        self.far_hold_s = REAR_FAR_HOLD_S if self.far_approaching else 0.0
        self._update_rear_ols_ttc(self.sat_enter_m, now, lat, v_ego_ms, safe_dt, was_far or was_sat_unreceded)
        self.last_raw_dist = d
    elif d <= CORNER_INVALID_DIST_M:
      self.reset()
      return

    if self.prev_dist <= CORNER_INVALID_DIST_M or self.prev_update_mono <= 0.0:
      self.prev_dist = d
      self.prev_update_mono = now
      self.d_rate = 0.0
      self.valid_updates = 1
      self.d_rate_valid = False
      self.approach_frames = 0
      return

    delta = d - self.prev_dist
    if abs(delta) > CORNER_JUMP_RESET_M:
      # Valid -> valid sudden drop within 22 m is an ultra-fast approaching vehicle!
      if delta < -CORNER_JUMP_RESET_M and d < CORNER_SUDDEN_CLOSE_MAX_M:
        self.sudden_close_abort = True
        self.approach_frames += 1
      else:
        self.approach_frames = 0
      self.prev_dist = d
      self.prev_update_mono = now
      self.d_rate = 0.0
      self.valid_updates = 1
      self.d_rate_valid = False
      return

    # Only differentiate on real distance change with dt >= 0.04s to avoid 0.0 dilution & 0x1EA/0x162 phase spikes.
    dt_step = now - self.prev_update_mono
    did_update = False
    if abs(delta) > 1e-4 and dt_step >= CORNER_MIN_DT_S:
      raw_rate = clip_float(delta / dt_step, -50.0, 50.0)
      if self.valid_updates <= 1:
        self.d_rate = raw_rate
      else:
        self.d_rate = CORNER_EMA_ALPHA * raw_rate + (1.0 - CORNER_EMA_ALPHA) * self.d_rate
      self.prev_dist = d
      self.prev_update_mono = now
      self.valid_updates += 1
      self.d_rate_valid = self.valid_updates >= CORNER_VALID_UPDATES_MIN
      did_update = True
    elif dt_step > 0.6:
      # Stationary / saturated (e.g. stuck at 24.9 m): rate decays toward 0.0 and stays valid.
      self.d_rate = 0.0
      self.prev_update_mono = now
      self.valid_updates = max(self.valid_updates, CORNER_VALID_UPDATES_MIN)
      self.d_rate_valid = True
      self.approach_frames = 0

    if did_update:
      if self.d_rate_valid and self.d_rate < APPROACH_RATE_THRESH_MS:
        self.approach_frames += 1
      else:
        self.approach_frames = 0


@dataclass
class DebounceHyst:
  enter_s: float = ACCEL_DEBOUNCE_S
  timer_s: float = 0.0
  active: bool = False

  def reset(self) -> None:
    self.timer_s = 0.0
    self.active = False

  def update(self, enter_cond: bool, stay_cond: bool, dt: float) -> bool:
    if self.active:
      if not stay_cond:
        self.active = False
        self.timer_s = 0.0
    else:
      if enter_cond:
        self.timer_s += dt
        if self.timer_s >= self.enter_s:
          self.active = True
      else:
        self.timer_s = 0.0
    return self.active


@dataclass
class RadarMem:
  left_front: CornerChannelState = field(default_factory=CornerChannelState)
  left_rear: CornerChannelState = field(
    default_factory=lambda: CornerChannelState(sat_enter_m=REAR_SATURATED_ENTER_M, sat_exit_m=REAR_SATURATED_EXIT_M)
  )
  right_front: CornerChannelState = field(default_factory=CornerChannelState)
  right_rear: CornerChannelState = field(
    default_factory=lambda: CornerChannelState(sat_enter_m=REAR_SATURATED_ENTER_M, sat_exit_m=REAR_SATURATED_EXIT_M)
  )
  left_side_clear_s: float = 0.0
  right_side_clear_s: float = 0.0
  right_front_clear_s: float = 0.0
  lead_slow_s: float = 0.0
  lead_missing_s: float = 0.0
  lead_recovered_s: float = 0.0
  lead_shift_left_s: float = 0.0
  a_ego_decel: DebounceHyst = field(default_factory=lambda: DebounceHyst(ACCEL_DEBOUNCE_S))
  lead_hard_decel: DebounceHyst = field(default_factory=lambda: DebounceHyst(ACCEL_DEBOUNCE_S))
  lead_accel: DebounceHyst = field(default_factory=lambda: DebounceHyst(ACCEL_DEBOUNCE_S))
  lead_left_decel: DebounceHyst = field(default_factory=lambda: DebounceHyst(ACCEL_DEBOUNCE_S))
  lead_right_decel: DebounceHyst = field(default_factory=lambda: DebounceHyst(ACCEL_DEBOUNCE_S))
  left_stop150_s: float = 0.0
  right_stop150_s: float = 0.0
  sensors_healthy: bool = False
  lead_one_track_id: int = -1
  last_radar_md_ns: int = 0
  last_radar_md_rx_mono: float = 0.0
  prev_lead_rel_y: float | None = None
  prev_lead_d_rel: float = 0.0
  lead_rel_vlat_ema: float = 0.0

  def reset_transient(self) -> None:
    self.lead_slow_s = 0.0
    self.lead_missing_s = 0.0
    self.lead_recovered_s = 0.0
    self.lead_shift_left_s = 0.0
    self.right_front_clear_s = 0.0
    self.lead_one_track_id = -1
    self.prev_lead_rel_y = None
    self.prev_lead_d_rel = 0.0
    self.lead_rel_vlat_ema = 0.0


@dataclass
class RoadMem:
  left_dashed_s: float = 0.0
  right_dashed_s: float = 0.0
  left_prob_hist: deque = field(default_factory=lambda: deque(maxlen=20))
  right_prob_hist: deque = field(default_factory=lambda: deque(maxlen=20))
  left_color_hold_until: float = 0.0
  right_fork15_hold_until: float = 0.0
  left_edge_ema: float | None = None
  right_edge_ema: float | None = None
  left_edge_hist: deque = field(default_factory=deque)
  right_edge_hist: deque = field(default_factory=deque)
  left_edge_hold_until: float = 0.0
  right_edge_hold_until: float = 0.0
  edge_frozen: bool = False
  block_lane1_ok: bool = False
  road_edge_std_blocked: bool = False
  curve_lat_accel_blocked: bool = False
  national_ok_s: float = 0.0
  traffic_stop_hold_until: float = 0.0
  tbt_dropout_hold_until: float = 0.0
  last_valid_turn_info: int = -1
  last_valid_turn_dist: float = 0.0
  toll_near_seen: bool = False
  toll_post_remain_m: float = 0.0
  merge_hold_until: float = 0.0
  prev_lane_count: int = 0
  lane_count_hold_until: float = 0.0
  esp_active_hold_until: float = 0.0
  was_gas_pressed: bool = False
  was_brake_pressed: bool = False
  was_driver_blinker: bool = False
  was_manual_lc: bool = False
  prev_center_y: float | None = None
  steering_pressed_s: float = 0.0
  lane_drop_since_mono: float = -1e9


@dataclass
class OvertakeState:
  phase: str = PHASE_IDLE
  crossed_boundary: bool = False
  phys_crossed: bool = False
  uncertain_center_seen: bool = False
  boost_started_this_lc: bool = False
  saw_finishing: bool = False
  change_start_mono: float = 0.0
  change_prev_center_y: float | None = None
  change_min_line_dist: float | None = None
  return_pending: bool = False
  return_pending_mono: float = 0.0
  overtake_complete_mono: float = 0.0
  overtake_start_lane_count: int = 0
  overtake_target_v_ms: float = 0.0
  overtake_target_track_id: int = -1
  seen_target_right: bool = False
  passed_confirmed: bool = False
  passed_confirmed_mono: float = 0.0
  lane1_blocked_s: float = 0.0
  right_clear_after_overtake_s: float = 0.0
  boost_session_id: int = 0
  boost_session_start_mono: float = 0.0
  boost_active_start_mono: float = 0.0
  boost_continuous_start_mono: float = 0.0
  boost_coast_start_mono: float = 0.0
  boost_state: str = SIGNAL_STATE_OFF
  cooldown_until_mono: float = 0.0
  keep_ext_blinker_dir: int = DIR_NONE


@dataclass
class PreblinkState:
  direction: int = DIR_NONE
  started_mono: float = 0.0
  first_light_mono: float = 0.0
  last_light_mono: float = 0.0
  start_requested_mono: float = 0.0
  require_physical_lamp: bool = False

  def reset(self) -> None:
    self.direction = DIR_NONE
    self.started_mono = 0.0
    self.first_light_mono = 0.0
    self.last_light_mono = 0.0
    self.start_requested_mono = 0.0
    self.require_physical_lamp = False


@dataclass(frozen=True)
class OvertakeOutput:
  active: bool = False
  phase: str = PHASE_IDLE
  request_start_dir: int = DIR_NONE
  auto_turn_signal_dir: int = DIR_NONE
  own_indicator_dir: int = DIR_NONE
  abort_lane_change: bool = False
  boost_state: str = SIGNAL_STATE_OFF
  reason: str = "off"


class OvertakeV2:
  """Autonomous left-only overtake and F22 pass-confirmed right-return controller."""

  def __init__(
    self,
    *,
    params: Any = None,
    params_memory: Any = None,
    clock: Callable[[], float] = time.monotonic,
    boottime_ns_fn: Callable[[], int] = boottime_ns,
  ):
    self._params = make_persistent_params(params)
    self._clock = clock
    self._boottime_ns = boottime_ns_fn
    self._signal_writer = OvertakeSignalWriter(params_memory=params_memory, clock=clock)
    self._ctx_reader = PlannerContextReader(params_memory=params_memory, clock=clock)

    # 1Hz cached UI parameters (all safe OFF defaults)
    self._last_param_mono: float = -1e9
    self.mode: int = 0
    self.right_return: bool = False
    self.boost_kph: float = 0.0
    self.block_lane1: bool = False
    self._auto_blinker_control: int = 0
    self._canfd_blinker_kick: bool = False

    # 4 structured state bundles
    self.radar = RadarMem()
    self.road = RoadMem()
    self.state = OvertakeState()
    self.preblink = PreblinkState()

    # Timing & circuit breaker
    self._last_mono: float | None = None
    self._consecutive_errors: int = 0
    self._error_times: deque = deque()
    self._circuit_open: bool = False
    self._last_error_log_mono: float = -1e9
    self._last_ctx: PlannerContext = PlannerContext()

  def _refresh_params(self, now: float) -> bool:
    if (now - self._last_param_mono) < PARAM_REFRESH_S and self._last_param_mono > -1e8:
      return False
    self._last_param_mono = now
    if self._params is None:
      return False
    prev_mode = self.mode
    prev_rr = self.right_return
    try:
      raw_mode = int(self._params.get_int("OvertakeV2Mode"))
      self.mode = raw_mode if raw_mode in (0, 1, 2) else 0
    except Exception:
      self.mode = 0
    try:
      self.right_return = bool(self._params.get_bool("OvertakeV2RightReturn"))
    except Exception:
      self.right_return = False
    try:
      self.boost_kph = clip_float(finite_float(self._params.get_int("OvertakeV2BoostKph"), 0.0), 0.0, 20.0)
    except Exception:
      self.boost_kph = 0.0
    try:
      self.block_lane1 = bool(self._params.get_bool("OvertakeV2BlockLane1"))
    except Exception:
      self.block_lane1 = False
    try:
      self._auto_blinker_control = int(self._params.get_int("AutoBlinkerControl"))
    except Exception:
      self._auto_blinker_control = 0
    try:
      self._canfd_blinker_kick = bool(self._params.get_bool("CanfdBlinkerKick"))
    except Exception:
      self._canfd_blinker_kick = False

    # Immediate cleanup on live toggle changes (mode -> 0 handled in update() so abort/blinker carry-over is preserved)
    if prev_mode != 0 and self.mode == 0:
      return True
    if prev_rr and not self.right_return:
      self.state.return_pending = False
      if self.state.phase == PHASE_PREBLINK_RIGHT:
        self._cancel_preblink(now, cooldown_s=0.0, discard_return=True)
    return False

  def clear_all(
    self,
    now: float | None = None,
    *,
    discard_return: bool = True,
    keep_blinker_if_crossed: bool = True,
    keep_blinker_if_active: bool = False,
    reason: str = "clear_all",
  ) -> None:
    """Reset internal overtake state, preblink, boost, and optionally return_pending.

    NEVER forces DesireHelper lane_change_state = off (safe abort is separate).
    Double-guarded with try/except so recovery itself cannot raise.
    """
    try:
      t_now = self._clock() if now is None else float(now)
      if not math.isfinite(t_now):
        t_now = 0.0
      prev_keep = self.state.keep_ext_blinker_dir
      was_dirty = (
        self.state.phase != PHASE_IDLE
        or self.state.boost_state != SIGNAL_STATE_OFF
        or self.preblink.direction != DIR_NONE
        or self.preblink.start_requested_mono > 0.0
        or (discard_return and self.state.return_pending)
      )
      in_changing = self.state.phase in (PHASE_CHANGING_LEFT, PHASE_CHANGING_RIGHT)
      in_just_started = (
        self.state.phase in (PHASE_PREBLINK_LEFT, PHASE_PREBLINK_RIGHT)
        and self.preblink.start_requested_mono > 0.0
      )
      active_dir_now = (
        DIR_LEFT if self.state.phase in (PHASE_PREBLINK_LEFT, PHASE_CHANGING_LEFT)
        else (DIR_RIGHT if self.state.phase in (PHASE_PREBLINK_RIGHT, PHASE_CHANGING_RIGHT) else DIR_NONE)
      )
      if (keep_blinker_if_crossed and self.state.crossed_boundary and in_changing) or (keep_blinker_if_active and (in_changing or in_just_started)):
        new_keep = active_dir_now
      elif (keep_blinker_if_crossed or keep_blinker_if_active) and prev_keep != DIR_NONE:
        new_keep = prev_keep
      else:
        new_keep = DIR_NONE
      keep_changed = (new_keep != prev_keep)
      self.state.keep_ext_blinker_dir = new_keep
      self.preblink.reset()
      self.state.phase = PHASE_IDLE
      self.state.crossed_boundary = False
      self.state.phys_crossed = False
      self.state.uncertain_center_seen = False
      self.state.boost_started_this_lc = False
      self.state.saw_finishing = False
      self.state.change_start_mono = 0.0
      self.state.change_prev_center_y = None
      self.state.change_min_line_dist = None
      self.state.lane1_blocked_s = 0.0
      self.state.right_clear_after_overtake_s = 0.0
      self.road.lane_drop_since_mono = -1e9
      if discard_return:
        self.state.return_pending = False
        self.state.return_pending_mono = 0.0
        self.state.overtake_target_track_id = -1
        self.state.seen_target_right = False
        self.state.passed_confirmed = False
        self.state.passed_confirmed_mono = 0.0
        self.state.boost_continuous_start_mono = 0.0
      self.state.boost_state = SIGNAL_STATE_OFF
      self.state.boost_active_start_mono = 0.0
      self.state.boost_coast_start_mono = 0.0
      self.radar.reset_transient()
      if was_dirty or keep_changed or self.state.keep_ext_blinker_dir != DIR_NONE:
        self._signal_writer.publish(
          mode=self.mode,
          state=SIGNAL_STATE_OFF,
          session_id=self.state.boost_session_id,
          session_start_mono=self.state.boost_session_start_mono,
          boost_kph=0.0,
          blinker_dir=self.state.keep_ext_blinker_dir,
          force=(was_dirty or keep_changed) and (self.mode != 0),
          now=t_now,
        )
    except Exception:
      self.state.phase = PHASE_IDLE
      self.state.boost_state = SIGNAL_STATE_OFF
      self.state.return_pending = False
      self.preblink.reset()

  def _record_error(self, now: float, exc: Exception) -> None:
    self._consecutive_errors += 1
    self._error_times.append(now)
    while self._error_times and (now - self._error_times[0]) > CB_WINDOW_S:
      self._error_times.popleft()
    if self._consecutive_errors >= CB_MAX_CONSECUTIVE_ERRORS or len(self._error_times) >= CB_MAX_WINDOW_ERRORS:
      self._circuit_open = True
    if (now - self._last_error_log_mono) >= 5.0:
      self._last_error_log_mono = now
      _cloudlog.warning("overtake_v2 error (consec=%d, win60=%d, open=%s): %r",
                        self._consecutive_errors, len(self._error_times), self._circuit_open, exc)

  def _set_cooldown(self, now: float, duration_s: float) -> None:
    if duration_s > 0.0:
      self.state.cooldown_until_mono = max(self.state.cooldown_until_mono, now + duration_s)

  def _cancel_preblink(self, now: float, *, cooldown_s: float, discard_return: bool = False) -> None:
    self.preblink.reset()
    if self.state.phase == PHASE_PREBLINK_RIGHT and not discard_return and self.state.return_pending:
      self.state.phase = PHASE_OVERTAKING
    else:
      self.state.phase = PHASE_IDLE
      if discard_return:
        self.state.return_pending = False
        self.state.seen_target_right = False
        self.state.passed_confirmed = False
    self._set_cooldown(now, cooldown_s)

  def _start_boost_session(self, now: float) -> None:
    if self.boost_kph <= 0.0:
      self.state.boost_state = SIGNAL_STATE_OFF
      self.state.boost_coast_start_mono = 0.0
      return
    self.state.boost_session_id += 1
    self.state.boost_session_start_mono = now
    self.state.boost_active_start_mono = now
    self.state.boost_coast_start_mono = 0.0
    if self.state.boost_continuous_start_mono <= 0.0:
      self.state.boost_continuous_start_mono = now
    self.state.boost_state = SIGNAL_STATE_ACTIVE

  def _enter_boost_coast(self, now: float) -> None:
    if self.state.boost_state == SIGNAL_STATE_ACTIVE:
      self.state.boost_state = SIGNAL_STATE_COAST
      self.state.boost_coast_start_mono = now

  def _can_abort_active_lc(
    self,
    now: float,
    lane_change_state: str = "",
    *,
    enforce_time_limit: bool = False,
    allow_after_cross: bool = False,
  ) -> bool:
    # Include the 1-tick (50 ms) PREBLINK -> CHANGING handoff window after DesireHelper started laneChangeStarting
    if (
      self.state.phase in (PHASE_PREBLINK_LEFT, PHASE_PREBLINK_RIGHT)
      and self.preblink.start_requested_mono > 0.0
      and lane_change_state == "laneChangeStarting"
    ):
      return True
    if self.state.phase not in (PHASE_CHANGING_LEFT, PHASE_CHANGING_RIGHT):
      return False
    if self.state.crossed_boundary and not allow_after_cross:
      return False
    if enforce_time_limit:
      return self.state.change_start_mono > 0.0 and (now - self.state.change_start_mono) <= ABORT_MAX_TIME_S
    return True

  def _current_blinker_dir(self) -> int:
    if self.state.phase in (PHASE_PREBLINK_LEFT, PHASE_CHANGING_LEFT):
      return DIR_LEFT
    if self.state.phase in (PHASE_PREBLINK_RIGHT, PHASE_CHANGING_RIGHT):
      return DIR_RIGHT
    return self.state.keep_ext_blinker_dir

  def _publish_signal(self, now: float, *, force: bool = False) -> None:
    self._signal_writer.publish(
      mode=self.mode,
      state=self.state.boost_state,
      session_id=self.state.boost_session_id,
      session_start_mono=self.state.boost_session_start_mono,
      boost_kph=self.boost_kph if self.state.boost_state != SIGNAL_STATE_OFF else 0.0,
      blinker_dir=self._current_blinker_dir(),
      force=force,
      now=now,
    )

  # ─────────────────────────────────────────────────────────────
  # Top-level entry point (exception-isolated + circuit breaker)
  # ─────────────────────────────────────────────────────────────
  def update(
    self,
    *,
    carstate: Any,
    modeldata: Any,
    radarstate: Any,
    carrot_man: Any,
    lateral_active: bool,
    long_active: bool,
    lane_change_state: Any,
    left_side: Any,
    right_side: Any,
    driver_blinker_state: int = DIR_NONE,
    physical_stalk_press: int = DIR_NONE,
    atc_busy: bool = False,
    external_lc_busy: bool = False,
    lane_change_need_torque: int = 0,
    kick_supported: bool = False,
    sensors_valid: bool = True,
    core_sensors_valid: bool = True,
    enabled: bool | None = None,
    now: float | None = None,
  ) -> OvertakeOutput:
    t_now = self._clock() if now is None else float(now)
    if not math.isfinite(t_now):
      return OvertakeOutput(reason="nonfinite_clock")

    if self._circuit_open:
      return OvertakeOutput(reason="circuit_open")

    lc_state_str = _lane_change_state_name(lane_change_state)
    try:
      mode_turned_off = self._refresh_params(t_now)

      # Live OvertakeV2Mode 1/2 -> 0: immediately release blinker & abort active LC (consistent with IPC/blink_source fail-closed)
      if mode_turned_off:
        can_abort = self._can_abort_active_lc(t_now, lc_state_str, enforce_time_limit=False, allow_after_cross=True)
        self.clear_all(
          t_now,
          discard_return=True,
          keep_blinker_if_crossed=False,
          keep_blinker_if_active=False,
          reason="mode_off",
        )
        return OvertakeOutput(
          auto_turn_signal_dir=DIR_NONE,
          abort_lane_change=can_abort,
          reason="mode_off",
        )

      # F16 ALL-OFF: zero IPC writes, zero mutations, 100% stock identity
      if self.mode == 0:
        return OvertakeOutput(reason="mode_off")

      out = self._update_inner(
        now=t_now,
        carstate=carstate,
        modeldata=modeldata,
        radarstate=radarstate,
        carrot_man=carrot_man,
        lateral_active=bool(lateral_active),
        long_active=bool(long_active),
        lane_change_state=lc_state_str,
        left_side=left_side,
        right_side=right_side,
        driver_blinker_state=int(driver_blinker_state),
        physical_stalk_press=int(physical_stalk_press),
        atc_busy=bool(atc_busy),
        external_lc_busy=bool(external_lc_busy),
        lane_change_need_torque=int(lane_change_need_torque),
        kick_supported=bool(kick_supported),
        sensors_valid=bool(sensors_valid),
        core_sensors_valid=bool(core_sensors_valid),
        enabled=enabled,
      )
      self._consecutive_errors = 0
      return out
    except Exception as exc:
      self._record_error(t_now, exc)
      can_abort = self._can_abort_active_lc(t_now, lc_state_str, enforce_time_limit=False, allow_after_cross=True)
      self.clear_all(
        t_now,
        discard_return=True,
        keep_blinker_if_crossed=False,
        keep_blinker_if_active=False,
        reason="exception",
      )
      return OvertakeOutput(
        auto_turn_signal_dir=DIR_NONE,
        abort_lane_change=can_abort,
        reason="exception_cleared",
      )

  # ─────────────────────────────────────────────────────────────
  # Core 4-stage pipeline:
  #   1) _update_memories -> 2) _check_active_abort
  #   3) _eval_return     -> 4) _eval_overtake
  # ─────────────────────────────────────────────────────────────
  def _update_inner(
    self,
    *,
    now: float,
    carstate: Any,
    modeldata: Any,
    radarstate: Any,
    carrot_man: Any,
    lateral_active: bool,
    long_active: bool,
    lane_change_state: str,
    left_side: Any,
    right_side: Any,
    driver_blinker_state: int,
    physical_stalk_press: int,
    atc_busy: bool,
    external_lc_busy: bool,
    lane_change_need_torque: int,
    kick_supported: bool,
    sensors_valid: bool,
    core_sensors_valid: bool,
    enabled: bool | None,
  ) -> OvertakeOutput:
    dt = 0.05 if self._last_mono is None else clip_float(now - self._last_mono, 0.0, 0.25)
    self._last_mono = now

    # Poll planner context (navi_motorway, e2e_stop, traffic_red, selfdrive_enabled, planner_fcw)
    self._last_ctx = self._ctx_reader.read(now)

    # Clear exterior blinker carry-over once lane change completes (flush bdir=0 to /dev/shm/params immediately)
    if lane_change_state == "off" and self.state.keep_ext_blinker_dir != DIR_NONE:
      self.state.keep_ext_blinker_dir = DIR_NONE
      self._publish_signal(now, force=(self.mode != 0))

    # Auto-expire boost COAST back to OFF after 10 s (max physical coast 8 s) and flush OFF once to stop idle heartbeats
    if (
      self.state.boost_state == SIGNAL_STATE_COAST
      and self.state.boost_coast_start_mono > 0.0
      and (now - self.state.boost_coast_start_mono) >= BOOST_COAST_MAX_S
    ):
      self.state.boost_state = SIGNAL_STATE_OFF
      self.state.boost_coast_start_mono = 0.0
      self._publish_signal(now, force=(self.mode != 0))

    # 1) Update all sensor/road/radar memories first
    mem = self._update_memories(
      now=now,
      dt=dt,
      carstate=carstate,
      modeldata=modeldata,
      radarstate=radarstate,
      carrot_man=carrot_man,
      lane_change_state=lane_change_state,
      left_side=left_side,
      right_side=right_side,
      driver_blinker_state=driver_blinker_state,
      physical_stalk_press=physical_stalk_press,
    )

    # System activation & emergency safety guard (highest priority)
    is_enabled = bool(enabled) if enabled is not None else (
      self._last_ctx.selfdrive_enabled if not self._last_ctx.expired else bool(getattr(getattr(carstate, "cruiseState", None), "enabled", True))
    )
    emergency = self._has_emergency_warning(carstate, radarstate)
    esp_active = bool(getattr(carstate, "espActive", False))
    if esp_active:
      self.road.esp_active_hold_until = now + COOLDOWN_ESP_ACTIVE_S

    gear_ok = _state_name(getattr(carstate, "gearShifter", "drive")) == "drive"
    core_sys_ok = (
      is_enabled
      and lateral_active
      and long_active
      and gear_ok
      and core_sensors_valid
      and bool(getattr(carstate, "canValid", True))
      and not bool(getattr(carstate, "canTimeout", False))
      and not bool(getattr(carstate, "vehicleSensorsInvalid", False))
      and not bool(getattr(carstate, "trailerConnected", False))
      and not bool(getattr(carstate, "cruiseCancelState", False))
      and not bool(getattr(carstate, "paddleStopActive", False))
      and not bool(getattr(carstate, "standstill", False))
      and not bool(getattr(carstate, "brakePressed", False))
      and not bool(getattr(carstate, "carFaultedNonCritical", False))
    )
    sys_ok = core_sys_ok and sensors_valid

    if not sys_ok or emergency or esp_active:
      # Driver brake/MADS, emergency (FCW/AEB/ESP), or stale carState MUST ALWAYS abort immediately.
      # If ONLY auxiliary sensors (carrotMan/radarState) jittered for 0.35 s AFTER crossing the lane boundary,
      # cancel boost & return immediately without yanking steering back mid-crossing.
      aux_jitter_after_cross = (
        core_sys_ok
        and not emergency
        and not esp_active
        and not sensors_valid
        and (
          self.state.crossed_boundary
          or (self.state.keep_ext_blinker_dir != DIR_NONE and lane_change_state != "off")
        )
      )
      can_abort = self._can_abort_active_lc(
        now,
        lane_change_state,
        enforce_time_limit=False,
        allow_after_cross=not aux_jitter_after_cross,
      )
      if emergency:
        self._set_cooldown(now, COOLDOWN_MANUAL_OP_S)
      elif esp_active:
        self._set_cooldown(now, COOLDOWN_ESP_ACTIVE_S)
      self.clear_all(
        now,
        discard_return=True,
        keep_blinker_if_crossed=aux_jitter_after_cross,
        keep_blinker_if_active=aux_jitter_after_cross,
        reason="aux_jitter_after_cross" if aux_jitter_after_cross else "sys_or_emergency",
      )
      return OvertakeOutput(
        auto_turn_signal_dir=self.state.keep_ext_blinker_dir if aux_jitter_after_cross else DIR_NONE,
        abort_lane_change=can_abort,
        reason="emergency" if emergency else ("esp_active" if esp_active else ("sensors_stale" if not sensors_valid else "sys_inactive")),
      )

    # Hazard / ATC / external lane change yield
    hazard = bool(getattr(carstate, "leftBlinker", False) and getattr(carstate, "rightBlinker", False))
    if hazard or atc_busy or external_lc_busy:
      # Hazard ALWAYS aborts & releases blinker immediately; atc_busy aborts uncrossed only
      can_abort = (
        self._can_abort_active_lc(now, lane_change_state, enforce_time_limit=False, allow_after_cross=hazard)
        if (hazard or atc_busy) else False
      )
      keep_live = (not hazard) and (not can_abort) and (not external_lc_busy) and (lane_change_state != "off")
      self.clear_all(
        now,
        discard_return=True,
        keep_blinker_if_crossed=(not hazard) and (not can_abort),
        keep_blinker_if_active=keep_live,
        reason="yield",
      )
      return OvertakeOutput(
        auto_turn_signal_dir=DIR_NONE if (hazard or can_abort) else self.state.keep_ext_blinker_dir,
        abort_lane_change=can_abort,
        reason="hazard" if hazard else ("atc_busy" if atc_busy else "external_lc_busy"),
      )

    # Driver physical blinker lever / opposite steering torque handling
    lever_dir = self._physical_driver_blinker(carstate, driver_blinker_state, physical_stalk_press)
    if lever_dir != DIR_NONE:
      active_dir = self._active_direction()
      if active_dir != DIR_NONE and lever_dir != active_dir:
        # Opposite lever -> explicit driver cancel (25 s lock); ALWAYS abort & release blinker immediately
        can_abort = self._can_abort_active_lc(now, lane_change_state, enforce_time_limit=False, allow_after_cross=True)
        self._set_cooldown(now, COOLDOWN_DRIVER_CANCEL_S)
        self.clear_all(
          now,
          discard_return=True,
          keep_blinker_if_crossed=False,
          keep_blinker_if_active=False,
          reason="driver_opposite_lever",
        )
        return OvertakeOutput(
          auto_turn_signal_dir=DIR_NONE,
          abort_lane_change=can_abort,
          reason="driver_cancel_lever",
        )
      # Same-side lever -> driver took over manually (12 s lock, never kill driver's manual LC)
      self._set_cooldown(now, COOLDOWN_MANUAL_OP_S)
      self.clear_all(now, discard_return=True, keep_blinker_if_crossed=False, reason="driver_same_lever")
      return OvertakeOutput(reason="driver_manual_takeover")

    # Gas pedal override: hold new overtake & immediately turn boost OFF
    gas_pressed = bool(getattr(carstate, "gasPressed", False))
    if gas_pressed:
      if self.state.boost_state != SIGNAL_STATE_OFF:
        self.state.boost_state = SIGNAL_STATE_OFF
        self._publish_signal(now, force=True)
      if (
        self.state.phase in (PHASE_PREBLINK_LEFT, PHASE_PREBLINK_RIGHT)
        and not (self.preblink.start_requested_mono > 0.0 and lane_change_state == "laneChangeStarting")
      ):
        self._cancel_preblink(now, cooldown_s=COOLDOWN_GAS_RELEASE_S, discard_return=False)

    # Check return_pending permanent invalidation rules (road exit, 2 km fork, lane drop, TTL)
    self._check_return_invalidation(now, carstate, mem)

    # 2) Active lane-change / preblink abort & completion tracking
    abort_out = self._check_active_abort(
      now=now,
      dt=dt,
      carstate=carstate,
      modeldata=modeldata,
      radarstate=radarstate,
      carrot_man=carrot_man,
      lane_change_state=lane_change_state,
      left_side=left_side,
      right_side=right_side,
      mem=mem,
      lane_change_need_torque=lane_change_need_torque,
      kick_supported=kick_supported,
    )
    if abort_out is not None:
      self._publish_signal(now)
      return abort_out

    # 3) Evaluate right return / overtaking state management
    if self.state.phase == PHASE_OVERTAKING:
      ret_out = self._eval_return(
        now=now,
        dt=dt,
        carstate=carstate,
        modeldata=modeldata,
        radarstate=radarstate,
        carrot_man=carrot_man,
        left_side=left_side,
        right_side=right_side,
        mem=mem,
        lane_change_need_torque=lane_change_need_torque,
        kick_supported=kick_supported,
        gas_pressed=gas_pressed,
      )
      self._publish_signal(now)
      return ret_out

    # 4) Keep exterior/virtual blinker alive while finishing a post-boundary-crossed lane change
    # (prevents desire_helper.py:804 from counter-steering when virtual blinker drops to 0 mid-LC)
    if self.state.keep_ext_blinker_dir != DIR_NONE and lane_change_state != "off":
      self._publish_signal(now)
      return OvertakeOutput(
        auto_turn_signal_dir=self.state.keep_ext_blinker_dir,
        boost_state=self.state.boost_state,
        reason="keep_ext_blinker_after_cross",
      )

    # 5) Evaluate new left overtake from IDLE
    if self.state.phase == PHASE_IDLE:
      ov_out = self._eval_overtake(
        now=now,
        dt=dt,
        carstate=carstate,
        modeldata=modeldata,
        radarstate=radarstate,
        carrot_man=carrot_man,
        left_side=left_side,
        right_side=right_side,
        mem=mem,
        lane_change_need_torque=lane_change_need_torque,
        kick_supported=kick_supported,
        gas_pressed=gas_pressed,
      )
      self._publish_signal(now)
      return ov_out

    self._publish_signal(now)
    return OvertakeOutput(
      active=(self.state.phase != PHASE_IDLE),
      phase=self.state.phase,
      auto_turn_signal_dir=self.state.keep_ext_blinker_dir,
      boost_state=self.state.boost_state,
      reason="steady",
    )

  # ─────────────────────────────────────────────────────────────
  # Stage 1: Memory updates (4-channel radar, lane lines, edges, holds)
  # ─────────────────────────────────────────────────────────────
  def _update_memories(
    self,
    *,
    now: float,
    dt: float,
    carstate: Any,
    modeldata: Any,
    radarstate: Any,
    carrot_man: Any,
    lane_change_state: str,
    left_side: Any,
    right_side: Any,
    driver_blinker_state: int,
    physical_stalk_press: int,
  ) -> dict[str, Any]:
    v_ego_ms = max(0.0, finite_float(getattr(carstate, "vEgo", 0.0), 0.0))
    a_ego = finite_float(getattr(carstate, "aEgo", 0.0), 0.0)
    v_cruise_raw = finite_float(getattr(carstate, "vCruise", 0.0), 0.0)
    base_v_cruise_kph = 0.0 if (v_cruise_raw <= 0.0 or v_cruise_raw >= 250.0) else clip_float(v_cruise_raw, 0.0, 145.0)
    base_v_cruise_ms = base_v_cruise_kph * KPH_TO_MS

    # Manual release cooldown trackers
    gas_now = bool(getattr(carstate, "gasPressed", False))
    if self.road.was_gas_pressed and not gas_now:
      self._set_cooldown(now, COOLDOWN_GAS_RELEASE_S)
    self.road.was_gas_pressed = gas_now

    brake_now = bool(getattr(carstate, "brakePressed", False))
    if self.road.was_brake_pressed and not brake_now:
      self._set_cooldown(now, COOLDOWN_MANUAL_OP_S)
    self.road.was_brake_pressed = brake_now

    phys_blinker = (self._physical_driver_blinker(carstate, driver_blinker_state, physical_stalk_press) != DIR_NONE)
    if self.road.was_driver_blinker and not phys_blinker:
      self._set_cooldown(now, COOLDOWN_MANUAL_OP_S)
    self.road.was_driver_blinker = phys_blinker

    manual_lc_now = (
      self.state.phase not in (PHASE_PREBLINK_LEFT, PHASE_PREBLINK_RIGHT, PHASE_CHANGING_LEFT, PHASE_CHANGING_RIGHT)
      and self.state.keep_ext_blinker_dir == DIR_NONE
      and lane_change_state in ("laneChangeStarting", "laneChangeFinishing")
    )
    if self.road.was_manual_lc and not manual_lc_now:
      self._set_cooldown(now, COOLDOWN_MANUAL_OP_S)
      self.state.return_pending = False
    self.road.was_manual_lc = manual_lc_now

    # Unsignaled manual lane change / steering override immediately yields PHASE_OVERTAKING, PREBLINK, boost & return_pending
    center_y, y_left, y_right, center_reliable = self._extract_lane_center(modeldata)
    preblink_manual_override = False
    if self.state.phase not in (PHASE_CHANGING_LEFT, PHASE_CHANGING_RIGHT):
      unsignaled_jump = (
        lane_change_state == "off"
        and center_reliable
        and self.road.prev_center_y is not None
        and abs(center_y - self.road.prev_center_y) > CENTER_JUMP_LATCH_M
      )
      if bool(getattr(carstate, "steeringPressed", False)):
        self.road.steering_pressed_s += dt
      else:
        self.road.steering_pressed_s = 0.0
      manual_steer_override = self.road.steering_pressed_s >= MANUAL_STEER_DISCARD_S
      if unsignaled_jump or manual_steer_override:
        if self.state.phase in (PHASE_PREBLINK_LEFT, PHASE_PREBLINK_RIGHT):
          preblink_manual_override = True
        elif self.state.phase == PHASE_OVERTAKING:
          self.clear_all(
            now,
            discard_return=True,
            keep_blinker_if_crossed=False,
            keep_blinker_if_active=False,
            reason="manual_unsignaled_lane_jump" if unsignaled_jump else "manual_steer_override",
          )
          self._set_cooldown(now, COOLDOWN_MANUAL_OP_S)
        elif self.state.return_pending:
          self.state.return_pending = False
          if unsignaled_jump:
            self._set_cooldown(now, COOLDOWN_MANUAL_OP_S)
    else:
      self.road.steering_pressed_s = 0.0
    self.road.prev_center_y = center_y if center_reliable else None

    # Radar & BSD sensor health gate (prevents treating dead/unreceived 0.0 as safe)
    radar_errors = getattr(radarstate, "radarErrors", None)
    radar_fault = False
    if radar_errors is not None:
      radar_fault = any(bool(getattr(radar_errors, f, False)) for f in (
        "canError", "radarFault", "wrongConfig", "radarUnavailableTemporary",
      ))
    radar_md_stale = False
    md_ns = _opt_int(radarstate, "mdMonoTime", 0) if radarstate is not None else 0
    if md_ns > 0:
      if md_ns != self.radar.last_radar_md_ns:
        if self.radar.last_radar_md_ns > 0:
          md_dt = (md_ns - self.radar.last_radar_md_ns) * 1e-9
          radar_md_stale = not (0.0 < md_dt <= RADAR_MD_MAX_GAP_S)
        self.radar.last_radar_md_ns = md_ns
        self.radar.last_radar_md_rx_mono = now
      elif (now - self.radar.last_radar_md_rx_mono) > RADAR_MD_MAX_GAP_S:
        radar_md_stale = True
    tbt_rear_ok = bool(getattr(carstate, "tbtRearInputsAvailable", True))
    icon_mono = int(getattr(carstate, "stockDisplayIconMonoTime", 0) or 0)
    icon_age_ms = int(getattr(carstate, "stockDisplayIconAgeMs", 0) or 0)
    # If stockDisplayIconMonoTime field exists on schema, require fresh 0x162 (< 500 ms).
    icon_ok = (icon_mono > 0 and 0 <= icon_age_ms < DISPLAY_ICON_MAX_AGE_MS) if hasattr(carstate, "stockDisplayIconMonoTime") else True
    self.radar.sensors_healthy = (not radar_fault) and (not radar_md_stale) and tbt_rear_ok and icon_ok

    # Update 4 independent corner radar channels
    lf = finite_float(getattr(carstate, "leftLongDist", 0.0), 0.0)
    lr = finite_float(getattr(carstate, "leftRearLongDist", 0.0), 0.0)
    lr_lat = finite_float(getattr(carstate, "leftRearLatDist", 0.0), 0.0)
    rf = finite_float(getattr(carstate, "rightLongDist", 0.0), 0.0)
    rr = finite_float(getattr(carstate, "rightRearLongDist", 0.0), 0.0)
    rr_lat = finite_float(getattr(carstate, "rightRearLatDist", 0.0), 0.0)
    self.radar.left_front.update(lf, now, dt=dt)
    self.radar.left_rear.update(lr, now, lat=lr_lat, v_ego_ms=v_ego_ms, dt=dt)
    self.radar.right_front.update(rf, now, dt=dt)
    self.radar.right_rear.update(rr, now, lat=rr_lat, v_ego_ms=v_ego_ms, dt=dt)

    # Update left/right side_clear_s timers
    left_bsd = bool(
      getattr(carstate, "leftBlindspot", False)
      or getattr(carstate, "leftBlindspotOem", False)
      or getattr(carstate, "leftBlindspotOnnx", False)
    )
    right_tbt_blk = bool(getattr(carstate, "tbtRearInputsAvailable", False) and getattr(carstate, "tbtRightRearBlocked", False))
    right_bsd = bool(
      getattr(carstate, "rightBlindspot", False)
      or getattr(carstate, "rightBlindspotOem", False)
      or getattr(carstate, "rightBlindspotOnnx", False)
      or right_tbt_blk
    )
    if self.radar.sensors_healthy and not left_bsd and self._side_channels_clear_enter(lf, self.radar.left_front, lr, self.radar.left_rear):
      self.radar.left_side_clear_s = min(60.0, self.radar.left_side_clear_s + dt)
    else:
      self.radar.left_side_clear_s = 0.0

    if self.radar.sensors_healthy and not right_bsd and self._side_channels_clear_enter(rf, self.radar.right_front, rr, self.radar.right_rear):
      self.radar.right_side_clear_s = min(60.0, self.radar.right_side_clear_s + dt)
    else:
      self.radar.right_side_clear_s = 0.0

    # Debounced acceleration / deceleration states (HEV K1 ripple guard)
    self.radar.a_ego_decel.update(a_ego < A_EGO_DECEL_ENTER_MS2, a_ego < A_EGO_DECEL_EXIT_MS2, dt)

    lead_one = getattr(radarstate, "leadOne", None)
    lead_one_status = bool(lead_one is not None and getattr(lead_one, "status", False))
    lead_one_a = self._lead_accel(lead_one) if lead_one_status else 0.0
    self.radar.lead_hard_decel.update(
      lead_one_status and lead_one_a <= LEAD_HARD_DECEL_ENTER_MS2,
      lead_one_status and lead_one_a <= LEAD_HARD_DECEL_EXIT_MS2,
      dt,
    )
    self.radar.lead_accel.update(
      lead_one_status and lead_one_a >= LEAD_ACCEL_ENTER_MS2,
      lead_one_status and lead_one_a >= LEAD_ACCEL_EXIT_MS2,
      dt,
    )

    lead_left = getattr(radarstate, "leadLeft", None)
    lead_right = getattr(radarstate, "leadRight", None)
    ll_status = bool(lead_left is not None and getattr(lead_left, "status", False))
    lr_status = bool(lead_right is not None and getattr(lead_right, "status", False))
    ll_a = self._lead_accel(lead_left) if ll_status else 0.0
    lr_a = self._lead_accel(lead_right) if lr_status else 0.0
    self.radar.lead_left_decel.update(ll_status and ll_a <= TARGET_DECEL_ENTER_MS2, ll_status and ll_a <= TARGET_DECEL_EXIT_MS2, dt)
    self.radar.lead_right_decel.update(lr_status and lr_a <= TARGET_DECEL_ENTER_MS2, lr_status and lr_a <= TARGET_DECEL_EXIT_MS2, dt)

    # Far 100~150 m stopped-object debounce (prevents 1-frame guardrail false reset)
    ll_stop_far = any(self._is_far_stopped(t) for t, _ in self._iter_adjacent_tracks(radarstate, "left"))
    lr_stop_far = any(self._is_far_stopped(t) for t, _ in self._iter_adjacent_tracks(radarstate, "right"))
    self.radar.left_stop150_s = (self.radar.left_stop150_s + dt) if ll_stop_far else 0.0
    self.radar.right_stop150_s = (self.radar.right_stop150_s + dt) if lr_stop_far else 0.0

    # Lane line whitelist (stock camera == 10 continuous 1.0 s + vision prob >= 0.55 & avg >= 0.65)
    probs = list(getattr(modeldata, "laneLineProbs", ()))
    p_l_cur = finite_float(probs[1], 0.0) if len(probs) > 1 else 0.0
    p_r_cur = finite_float(probs[2], 0.0) if len(probs) > 2 else 0.0
    self.road.left_prob_hist.append(p_l_cur)
    self.road.right_prob_hist.append(p_r_cur)
    left_prob_avg = sum(self.road.left_prob_hist) / max(1, len(self.road.left_prob_hist))
    right_prob_avg = sum(self.road.right_prob_hist) / max(1, len(self.road.right_prob_hist))

    left_line_code = _opt_int(carstate, "leftLaneLine", -1)
    right_line_code = _opt_int(carstate, "rightLaneLine", -1)
    line_mono_ns = _opt_int(carstate, "laneLineInfoMonoTime", 0)
    boot_now_ns = self._boottime_ns()
    line_fresh = (
      line_mono_ns > 0 and 0 <= (boot_now_ns - line_mono_ns) < STOCK_LINE_MAX_AGE_NS
    ) if hasattr(carstate, "laneLineInfoMonoTime") else True

    if left_line_code in STOCK_LINE_YELLOW_CODES or left_line_code in STOCK_LINE_BLUE_CODES:
      self.road.left_color_hold_until = max(self.road.left_color_hold_until, now + COLOR_HOLD_S)
    if right_line_code == STOCK_LINE_FORK_ENTRANCE:
      self.road.right_fork15_hold_until = max(self.road.right_fork15_hold_until, now + FORK15_HOLD_S)

    if line_fresh and left_line_code == STOCK_LINE_WHITE_DASHED and p_l_cur >= LANE_PROB_MIN and left_prob_avg >= LANE_PROB_AVG_MIN:
      self.road.left_dashed_s = min(10.0, self.road.left_dashed_s + dt)
    else:
      self.road.left_dashed_s = 0.0

    if line_fresh and right_line_code == STOCK_LINE_WHITE_DASHED and p_r_cur >= LANE_PROB_MIN and right_prob_avg >= LANE_PROB_AVG_MIN:
      self.road.right_dashed_s = min(10.0, self.road.right_dashed_s + dt)
    else:
      self.road.right_dashed_s = 0.0

    # Road edge EMA + 1.5s jump detector (freeze ONLY during laneChangeStarting / Finishing)
    left_edge = clip_float(finite_float(getattr(left_side, "dist_to_edge", 0.0), 0.0), 0.0, 20.0)
    right_edge = clip_float(finite_float(getattr(right_side, "dist_to_edge", 0.0), 0.0), 0.0, 20.0)
    in_lc_move = lane_change_state in ("laneChangeStarting", "laneChangeFinishing")
    if in_lc_move:
      self.road.edge_frozen = True
    else:
      if self.road.edge_frozen:
        # Reset EMA & history immediately after lane change completes (prevents self-abort)
        self.road.edge_frozen = False
        self.road.left_edge_ema = left_edge
        self.road.right_edge_ema = right_edge
        self.road.left_edge_hist.clear()
        self.road.right_edge_hist.clear()
      self._update_edge_jump(now, left_edge, is_left=True)
      self._update_edge_jump(now, right_edge, is_left=False)

    # BlockLane1 hysteresis (6.2 m enter / 5.8 m exit)
    if self.road.block_lane1_ok:
      if left_edge < BLOCK_LANE1_EXIT_M:
        self.road.block_lane1_ok = False
    else:
      if left_edge >= BLOCK_LANE1_ENTER_M:
        self.road.block_lane1_ok = True

    # roadEdgeStds hysteresis (1.8 m enter / 1.5 m exit)
    edge_stds = list(getattr(modeldata, "roadEdgeStds", ()))
    max_edge_std = max((finite_float(s, 9.9) for s in edge_stds[:2]), default=9.9)
    if self.road.road_edge_std_blocked:
      if max_edge_std < ROAD_EDGE_STD_EXIT_MAX_M:
        self.road.road_edge_std_blocked = False
    else:
      if max_edge_std >= ROAD_EDGE_STD_ENTER_MAX_M:
        self.road.road_edge_std_blocked = True

    # Predicted future curve lateral accel (modelV2.orientationRate.z[14:21] * v_ego + stock curvature)
    ori_z = list(getattr(getattr(modeldata, "orientationRate", None), "z", ()))
    future_yaw = max((abs(finite_float(v, 0.0)) for v in ori_z[CURVE_IDX_START:CURVE_IDX_END]), default=0.0)
    pred_lat_accel = future_yaw * v_ego_ms
    stock_curv_accel = self._stock_curvature_lat_accel(carstate, v_ego_ms)
    eff_lat_accel = max(pred_lat_accel, stock_curv_accel)
    if self.road.curve_lat_accel_blocked:
      if eff_lat_accel < CURVE_LAT_ACCEL_EXIT_MS2:
        self.road.curve_lat_accel_blocked = False
    else:
      if eff_lat_accel >= CURVE_LAT_ACCEL_ENTER_MS2:
        self.road.curve_lat_accel_blocked = True

    # Road class & Mode 2 national-road confirmation
    is_highway = self._is_highway(carstate)
    road_limit_kph = self._effective_road_limit_kph(carstate, carrot_man)
    traffic_red = self._is_traffic_red_or_e2e_stop(carrot_man)
    if traffic_red:
      self.road.traffic_stop_hold_until = max(self.road.traffic_stop_hold_until, now + TRAFFIC_STOP_HOLD_S)

    if self.mode == 2 and not is_highway:
      if road_limit_kph >= NATIONAL_LIMIT_MIN_KPH and not traffic_red and now >= self.road.traffic_stop_hold_until:
        self.road.national_ok_s = min(20.0, self.road.national_ok_s + dt)
      else:
        self.road.national_ok_s = 0.0
    else:
      self.road.national_ok_s = 0.0

    # TBT dropout 5.0 s hold (0000054f)
    x_turn_info = _opt_int(carrot_man, "xTurnInfo", -1) if carrot_man is not None else -1
    x_dist_turn = finite_float(getattr(carrot_man, "xDistToTurn", 0.0), 0.0) if carrot_man is not None else 0.0
    if x_turn_info > 0 and x_dist_turn > 0.0:
      self.road.last_valid_turn_info = x_turn_info
      self.road.last_valid_turn_dist = x_dist_turn
    elif x_turn_info == -1 and self.road.last_valid_turn_info > 0 and 0.0 < self.road.last_valid_turn_dist <= TBT_DROPOUT_TRIGGER_DIST_M:
      self.road.tbt_dropout_hold_until = max(self.road.tbt_dropout_hold_until, now + TBT_DROPOUT_HOLD_S)
      self.road.last_valid_turn_info = -1
      self.road.last_valid_turn_dist = 0.0

    # Tollgate 500 m pre + 150 m post distance integration
    x_spd_type = _opt_int(carrot_man, "xSpdType", -1) if carrot_man is not None else -1
    x_spd_dist = finite_float(getattr(carrot_man, "xSpdDist", 0.0), 0.0) if carrot_man is not None else 0.0
    toll_ahead = (
      (x_turn_info == 6 and 0.0 < x_dist_turn <= TOLL_PRE_BLOCK_DIST_M)
      or (x_spd_type == TOLL_SDI_TYPE and 0.0 < x_spd_dist <= TOLL_PRE_BLOCK_DIST_M)
    )
    if toll_ahead:
      self.road.toll_near_seen = True
    elif self.road.toll_near_seen:
      self.road.toll_near_seen = False
      self.road.toll_post_remain_m = TOLL_POST_BLOCK_DIST_M
    if self.road.toll_post_remain_m > 0.0:
      self.road.toll_post_remain_m = max(0.0, self.road.toll_post_remain_m - v_ego_ms * dt)

    # Merge hold & lane count change hold
    jtype = int(getattr(carstate, "vehicleNaviJunctionType", 0) or 0)
    jdist = finite_float(getattr(carstate, "vehicleNaviJunctionDistance", 0.0), 0.0)
    if jtype == 2 and 0.0 <= jdist <= 150.0:
      self.road.merge_hold_until = max(self.road.merge_hold_until, now + MERGE_HOLD_S)

    lane_count = self._effective_lane_count(carstate)
    if lane_count > 0:
      if self.road.prev_lane_count > 0 and lane_count != self.road.prev_lane_count:
        self.road.lane_count_hold_until = max(self.road.lane_count_hold_until, now + LANE_COUNT_CHANGE_HOLD_S)
      self.road.prev_lane_count = lane_count

    # Right front continuous clear timer (instant 0 reset on any violation)
    right_front_ok = self._target_front_ok(
      side="right",
      carstate=carstate,
      radarstate=radarstate,
      v_ego_ms=v_ego_ms,
      base_v_cruise_ms=base_v_cruise_ms,
      preemptive=False,
    )
    if right_front_ok:
      self.radar.right_front_clear_s = min(10.0, self.radar.right_front_clear_s + dt)
    else:
      self.radar.right_front_clear_s = 0.0

    # Curve-compensated leadOne lateral offset & speed (LEFT-positive: yRel + modelV2.position.y)
    lead_rel_y_left = 0.0
    lead_path_y_right = 0.0
    lead_path_valid = False
    if lead_one_status:
      d_rel_now = finite_float(getattr(lead_one, "dRel", 0.0), 0.0)
      y_rel_now = finite_float(getattr(lead_one, "yRel", 0.0), 0.0)
      lead_path_y_right, lead_path_valid = self._interp_path_y(modeldata, d_rel_now)
      lead_rel_y_left = y_rel_now + (lead_path_y_right if lead_path_valid else 0.0)
      if (
        self.radar.prev_lead_rel_y is not None
        and 0.02 <= dt <= 0.25
        and abs(d_rel_now - self.radar.prev_lead_d_rel) <= LEAD_TRACK_JUMP_M
      ):
        raw_rel_vlat = clip_float((lead_rel_y_left - self.radar.prev_lead_rel_y) / dt, -5.0, 5.0)
        self.radar.lead_rel_vlat_ema = (
          LEAD_VLAT_EMA_ALPHA * raw_rel_vlat + (1.0 - LEAD_VLAT_EMA_ALPHA) * self.radar.lead_rel_vlat_ema
        )
      else:
        self.radar.lead_rel_vlat_ema = 0.0
      self.radar.prev_lead_rel_y = lead_rel_y_left
      self.radar.prev_lead_d_rel = d_rel_now
    else:
      self.radar.prev_lead_rel_y = None
      self.radar.prev_lead_d_rel = 0.0
      self.radar.lead_rel_vlat_ema = 0.0

    # Section-control detection (Option A1: allow lane-change overtake within section target, keep boost OFF)
    in_section_control = bool(getattr(carstate, "vehicleNaviSectionActive", False)) or (
      carrot_man is not None and (
        _opt_int(carrot_man, "xSpdType", -1) == 4
        or bool(getattr(carrot_man, "vehicleNaviSectionActive", False))
      )
    )
    eff_cruise_kph = base_v_cruise_kph
    if carrot_man is not None:
      cm_src = str(getattr(carrot_man, "desiredSource", "") or "")
      cm_spd = finite_float(getattr(carrot_man, "desiredSpeed", 250.0), 250.0)
      if cm_src in SECTION_DECEL_SOURCES and 0.0 < cm_spd < 200.0:
        eff_cruise_kph = min(eff_cruise_kph, cm_spd)
    eff_cruise_ms = eff_cruise_kph * KPH_TO_MS

    # Road environment check (used by lead_slow timer reset rule & overtake/return gates)
    road_env_ok, road_env_reason = self._road_env_ok(
      now=now,
      carstate=carstate,
      carrot_man=carrot_man,
      is_highway=is_highway,
      road_limit_kph=road_limit_kph,
      base_v_cruise_kph=base_v_cruise_kph,
      v_ego_kph=v_ego_ms * MS_TO_KPH,
      traffic_red=traffic_red,
    )

    # lead_slow & preblink lead recovery tracking (uses section-capped eff_cruise_ms inside section control)
    if not road_env_ok:
      self.radar.lead_slow_s = 0.0
      if not lead_one_status:
        self.radar.lead_one_track_id = -1
    elif lead_one_status:
      if hasattr(lead_one, "radarTrackId"):
        tid = _opt_int(lead_one, "radarTrackId", -1)
        if tid >= 0:
          if self.radar.lead_one_track_id >= 0 and tid != self.radar.lead_one_track_id:
            self.radar.lead_slow_s = 0.0
          self.radar.lead_one_track_id = tid
        else:
          self.radar.lead_one_track_id = -1
      lead_v = finite_float(getattr(lead_one, "vLead", v_ego_ms), v_ego_ms)
      if lead_v <= (eff_cruise_ms - LEAD_SLOW_MARGIN_MS):
        self.radar.lead_slow_s = min(30.0, self.radar.lead_slow_s + dt)
      else:
        self.radar.lead_slow_s = 0.0
    else:
      self.radar.lead_slow_s = 0.0
      self.radar.lead_one_track_id = -1

    lead_shifting_left_now = False
    if lead_one_status:
      self.radar.lead_missing_s = 0.0
      lead_v = finite_float(getattr(lead_one, "vLead", v_ego_ms), v_ego_ms)
      if lead_v >= (eff_cruise_ms - LEAD_RECOVER_MARGIN_MS):
        self.radar.lead_recovered_s = min(10.0, self.radar.lead_recovered_s + dt)
      else:
        self.radar.lead_recovered_s = 0.0
      lead_shifting_left_now = self._is_lead_shifting_left(
        lead_one, lead_rel_y_left, lead_path_y_right, lead_path_valid,
      )
      if lead_shifting_left_now:
        self.radar.lead_shift_left_s = min(10.0, self.radar.lead_shift_left_s + dt)
      else:
        self.radar.lead_shift_left_s = 0.0
    else:
      self.radar.lead_missing_s = min(10.0, self.radar.lead_missing_s + dt)
      self.radar.lead_recovered_s = min(10.0, self.radar.lead_recovered_s + dt)
      self.radar.lead_shift_left_s = 0.0

    route_fork_2km = self._is_route_fork_within_2km(carstate, carrot_man)
    return {
      "v_ego_ms": v_ego_ms,
      "base_v_cruise_kph": base_v_cruise_kph,
      "base_v_cruise_ms": base_v_cruise_ms,
      "eff_cruise_ms": eff_cruise_ms,
      "in_section_control": in_section_control,
      "lead_rel_y_left": lead_rel_y_left,
      "lead_path_y_right": lead_path_y_right,
      "lead_path_valid": lead_path_valid,
      "lead_shifting_left": lead_shifting_left_now,
      "is_highway": is_highway,
      "road_limit_kph": road_limit_kph,
      "traffic_red": traffic_red,
      "road_env_ok": road_env_ok,
      "road_env_reason": road_env_reason,
      "route_fork_2km": route_fork_2km,
      "center_y": center_y,
      "y_left": y_left,
      "y_right": y_right,
      "center_reliable": center_reliable,
      "preblink_manual_override": preblink_manual_override,
      "left_edge": left_edge,
      "right_edge": right_edge,
      "lane_count": lane_count,
    }

  # ─────────────────────────────────────────────────────────────
  # Stage 2: Active preblink & changing monitoring / safe abort
  # ─────────────────────────────────────────────────────────────
  def _check_active_abort(
    self,
    *,
    now: float,
    dt: float,
    carstate: Any,
    modeldata: Any,
    radarstate: Any,
    carrot_man: Any,
    lane_change_state: str,
    left_side: Any,
    right_side: Any,
    mem: dict[str, Any],
    lane_change_need_torque: int = 0,
    kick_supported: bool,
  ) -> OvertakeOutput | None:
    phase = self.state.phase

    # A) Preblink phases (LEFT or RIGHT)
    if phase in (PHASE_PREBLINK_LEFT, PHASE_PREBLINK_RIGHT):
      is_left = (phase == PHASE_PREBLINK_LEFT)
      side_name = "left" if is_left else "right"
      direction = DIR_LEFT if is_left else DIR_RIGHT

      # Opposite steering torque during preblink (incl. 50 ms handoff) -> explicit driver cancel (25 s lock)
      if self._opposite_steering_torque(carstate, direction):
        can_abort = self._can_abort_active_lc(now, lane_change_state, enforce_time_limit=False, allow_after_cross=True)
        if can_abort:
          self._set_cooldown(now, COOLDOWN_DRIVER_CANCEL_S)
          self.clear_all(
            now,
            discard_return=True,
            keep_blinker_if_crossed=False,
            keep_blinker_if_active=False,
            reason="preblink_driver_opposite_torque",
          )
        else:
          self._cancel_preblink(now, cooldown_s=COOLDOWN_DRIVER_CANCEL_S, discard_return=True)
        return OvertakeOutput(
          auto_turn_signal_dir=DIR_NONE,
          abort_lane_change=can_abort,
          boost_state=SIGNAL_STATE_OFF if can_abort else self.state.boost_state,
          reason="preblink_driver_opposite_torque",
        )

      # Route fork 2.0 km lock cancels preblink immediately (incl. 50 ms handoff)
      if mem["route_fork_2km"]:
        can_abort = self._can_abort_active_lc(now, lane_change_state, enforce_time_limit=False, allow_after_cross=True)
        if can_abort:
          self._set_cooldown(now, COOLDOWN_ABORT_S)
          self.clear_all(
            now,
            discard_return=True,
            keep_blinker_if_crossed=False,
            keep_blinker_if_active=False,
            reason="preblink_route_fork_2km",
          )
        else:
          self._cancel_preblink(now, cooldown_s=COOLDOWN_ABORT_S, discard_return=True)
        return OvertakeOutput(
          auto_turn_signal_dir=DIR_NONE,
          abort_lane_change=can_abort,
          boost_state=SIGNAL_STATE_OFF if can_abort else self.state.boost_state,
          reason="preblink_route_fork_2km",
        )

      # Unsignaled manual lane change or >=0.5 s manual steering during preblink (incl. 50 ms handoff) -> immediate yield
      if mem["preblink_manual_override"]:
        can_abort = self._can_abort_active_lc(now, lane_change_state, enforce_time_limit=False, allow_after_cross=True)
        self._set_cooldown(now, COOLDOWN_MANUAL_OP_S)
        self.clear_all(
          now,
          discard_return=True,
          keep_blinker_if_crossed=False,
          keep_blinker_if_active=False,
          reason="preblink_manual_override",
        )
        return OvertakeOutput(
          auto_turn_signal_dir=DIR_NONE,
          abort_lane_change=can_abort,
          boost_state=SIGNAL_STATE_OFF,
          reason="preblink_manual_override",
        )

      # Right-return preblink invalidated (e.g. 75 s TTL / lane drop / road exit cleared return_pending) -> cancel immediately
      if (not is_left) and (not self.state.return_pending):
        can_abort = self._can_abort_active_lc(now, lane_change_state, enforce_time_limit=False, allow_after_cross=True)
        if can_abort:
          self._set_cooldown(now, COOLDOWN_ABORT_S)
          self.clear_all(
            now,
            discard_return=True,
            keep_blinker_if_crossed=False,
            keep_blinker_if_active=False,
            reason="preblink_return_invalidated",
          )
        else:
          self._cancel_preblink(now, cooldown_s=COOLDOWN_ABORT_S, discard_return=True)
        return OvertakeOutput(
          auto_turn_signal_dir=DIR_NONE,
          abort_lane_change=can_abort,
          boost_state=SIGNAL_STATE_OFF if can_abort else self.state.boost_state,
          reason="preblink_return_invalidated",
        )

      # Check if DesireHelper actually entered laneChangeStarting after start request
      if self.preblink.start_requested_mono > 0.0:
        if lane_change_state == "laneChangeStarting":
          self.state.phase = PHASE_CHANGING_LEFT if is_left else PHASE_CHANGING_RIGHT
          self.state.crossed_boundary = False
          self.state.phys_crossed = False
          self.state.uncertain_center_seen = False
          self.state.boost_started_this_lc = False
          self.state.saw_finishing = False
          self.state.change_start_mono = now
          self.state.change_prev_center_y = mem["center_y"] if mem["center_reliable"] else None
          self.state.change_min_line_dist = None
          if not mem["center_reliable"]:
            self.state.crossed_boundary = True
            self.state.uncertain_center_seen = True
          else:
            d_toward = mem["center_y"] if is_left else -mem["center_y"]
            dist_to_target = (-mem["y_left"]) if is_left else mem["y_right"]
            self.state.change_min_line_dist = dist_to_target
            if d_toward >= BOUNDARY_TOWARD_MAX_M or dist_to_target <= BOUNDARY_LINE_DIST_MIN_M:
              self.state.crossed_boundary = True
            if d_toward >= PHYS_CROSS_TOWARD_M or dist_to_target <= PHYS_CROSS_LINE_DIST_M:
              self.state.phys_crossed = True
          self.preblink.reset()
          # Boost starts on LEFT only if genuinely committed (>=0.50 m / phys_crossed / faint lines), road env valid, no gas/section
          boost_commit_ok = (
            self.state.phys_crossed
            or self.state.uncertain_center_seen
            or (mem["center_reliable"] and (mem["center_y"] if is_left else -mem["center_y"]) >= BOUNDARY_TOWARD_MAX_M)
          )
          if (
            is_left
            and self.state.crossed_boundary
            and boost_commit_ok
            and now >= self.state.cooldown_until_mono
            and not self._left_lc_remained_behind_target(radarstate, mem)
            and self.boost_kph > 0.0
            and mem["road_env_ok"]
            and not mem["route_fork_2km"]
            and not mem["in_section_control"]
            and not bool(getattr(carstate, "gasPressed", False))
          ):
            self._start_boost_session(now)
            self.state.boost_started_this_lc = True
          elif not is_left and self.state.boost_state == SIGNAL_STATE_ACTIVE:
            self._enter_boost_coast(now)
          return OvertakeOutput(
            active=True,
            phase=self.state.phase,
            auto_turn_signal_dir=direction,
            own_indicator_dir=direction,
            boost_state=self.state.boost_state,
            reason="lc_started",
          )
        if (now - self.preblink.start_requested_mono) > START_CONFIRM_TIMEOUT_S:
          self._cancel_preblink(now, cooldown_s=COOLDOWN_ABORT_S, discard_return=False)
          return OvertakeOutput(reason="start_confirm_timeout")
        # Re-verify blinker output, torque setting (only 0 allows auto LC), and full final_start_gate before every re-request tick
        if not self._blinker_output_enabled(kick_supported):
          self._cancel_preblink(now, cooldown_s=COOLDOWN_ABORT_S, discard_return=False)
          return OvertakeOutput(reason="preblink_auto_blinker_disabled")
        if lane_change_need_torque != 0:
          self._cancel_preblink(now, cooldown_s=COOLDOWN_ABORT_S, discard_return=False)
          return OvertakeOutput(reason="preblink_need_torque_enabled")
        retry_ok, retry_reason = self.final_start_gate(
          now=now,
          carstate=carstate,
          modeldata=modeldata,
          radarstate=radarstate,
          carrot_man=carrot_man,
          left_side=left_side,
          right_side=right_side,
          mem=mem,
          side=side_name,
        )
        if not retry_ok:
          self._cancel_preblink(now, cooldown_s=COOLDOWN_ABORT_S, discard_return=False)
          return OvertakeOutput(reason=f"start_retry_reject:{retry_reason}")
        return OvertakeOutput(
          active=True,
          phase=phase,
          request_start_dir=direction,
          auto_turn_signal_dir=direction,
          own_indicator_dir=direction,
          boost_state=self.state.boost_state,
          reason="waiting_lc_start",
        )

      # Live toggle-off of AutoBlinkerControl / CanfdBlinkerKick or need-torque != 0 during preblink
      if not self._blinker_output_enabled(kick_supported):
        self._cancel_preblink(now, cooldown_s=COOLDOWN_ABORT_S, discard_return=False)
        return OvertakeOutput(reason="preblink_auto_blinker_disabled")
      if lane_change_need_torque != 0:
        self._cancel_preblink(now, cooldown_s=COOLDOWN_ABORT_S, discard_return=False)
        return OvertakeOutput(reason="preblink_need_torque_enabled")

      # Left-only lead recovery / disappearance (0.5 s) & simultaneous left-overtake drift (0.25 s debounce)
      if is_left and self.radar.lead_recovered_s >= PREBLINK_LEAD_RECOVER_S:
        self._cancel_preblink(now, cooldown_s=COOLDOWN_ABORT_S, discard_return=False)
        return OvertakeOutput(reason="preblink_lead_recovered")
      if is_left and self.radar.lead_shift_left_s >= (PREBLINK_LEAD_SHIFT_CONFIRM_S - 1e-6):
        self._cancel_preblink(now, cooldown_s=COOLDOWN_ABORT_S, discard_return=False)
        return OvertakeOutput(reason="preblink_lead_shifting_left")

      # Re-verify DesireHelper SideState availability throughout preblink (prevents forcing LC when side closes)
      side_obj = left_side if is_left else right_side
      if not bool(getattr(side_obj, "lane_change_available", False)):
        self._cancel_preblink(now, cooldown_s=COOLDOWN_ABORT_S, discard_return=False)
        return OvertakeOutput(reason=f"preblink_dh_{side_name}_unavailable")

      # Continuous safety gate check during preblink (including right _target_front_ok every tick)
      safe, reason = self.check_lane_change_safe(
        now=now,
        carstate=carstate,
        modeldata=modeldata,
        radarstate=radarstate,
        carrot_man=carrot_man,
        left_side=left_side,
        right_side=right_side,
        mem=mem,
        side=side_name,
        abort=False,
        in_preblink=True,
      )
      if not safe:
        self._cancel_preblink(now, cooldown_s=COOLDOWN_ABORT_S, discard_return=False)
        return OvertakeOutput(reason=f"preblink_unsafe:{reason}")

      # Physical exterior blinker confirmation (blinkerLamp flashing waveform 1->0->1)
      if self.preblink.require_physical_lamp:
        lamp = int(getattr(carstate, "blinkerLamp", 0) or 0)
        if lamp == direction:
          self.preblink.last_light_mono = now
          if self.preblink.first_light_mono <= 0.0:
            self.preblink.first_light_mono = now
        if self.preblink.first_light_mono <= 0.0:
          if (now - self.preblink.started_mono) >= LAMP_FIRST_LIGHT_TIMEOUT_S:
            self._cancel_preblink(now, cooldown_s=COOLDOWN_ABORT_S, discard_return=False)
            return OvertakeOutput(reason="preblink_lamp_not_lit")
          return OvertakeOutput(
            active=True,
            phase=phase,
            auto_turn_signal_dir=direction,
            own_indicator_dir=direction,
            boost_state=self.state.boost_state,
            reason="preblink_wait_lamp",
          )
        if (now - self.preblink.last_light_mono) >= LAMP_DARK_CANCEL_S:
          self._cancel_preblink(now, cooldown_s=COOLDOWN_ABORT_S, discard_return=False)
          return OvertakeOutput(reason="preblink_lamp_extinguished")
        elapsed_preblink = now - self.preblink.first_light_mono
      else:
        elapsed_preblink = now - self.preblink.started_mono

      if elapsed_preblink < PREBLINK_CONFIRM_S:
        return OvertakeOutput(
          active=True,
          phase=phase,
          auto_turn_signal_dir=direction,
          own_indicator_dir=direction,
          boost_state=self.state.boost_state,
          reason="preblinking",
        )

      # Preblink complete -> final 1-tick double-lock gate
      gate_ok, gate_reason = self.final_start_gate(
        now=now,
        carstate=carstate,
        modeldata=modeldata,
        radarstate=radarstate,
        carrot_man=carrot_man,
        left_side=left_side,
        right_side=right_side,
        mem=mem,
        side=side_name,
      )
      if not gate_ok:
        self._cancel_preblink(now, cooldown_s=COOLDOWN_ABORT_S, discard_return=False)
        return OvertakeOutput(reason=f"final_gate_reject:{gate_reason}")

      self.preblink.start_requested_mono = now
      return OvertakeOutput(
        active=True,
        phase=phase,
        request_start_dir=direction,
        auto_turn_signal_dir=direction,
        own_indicator_dir=direction,
        boost_state=self.state.boost_state,
        reason="final_gate_passed",
      )

    # B) Active lane-change execution phases (CHANGING_LEFT / CHANGING_RIGHT)
    if phase in (PHASE_CHANGING_LEFT, PHASE_CHANGING_RIGHT):
      is_left = (phase == PHASE_CHANGING_LEFT)
      side_name = "left" if is_left else "right"
      direction = DIR_LEFT if is_left else DIR_RIGHT

      # Lane change finished OR externally aborted -> transition out
      if lane_change_state == "off":
        # Normal DesireHelper completion ALWAYS passes through laneChangeFinishing (~1.0 s).
        # Direct laneChangeStarting -> off without saw_finishing is 100% an external abort/timeout!
        if not self.state.saw_finishing:
          self.clear_all(now, discard_return=True, keep_blinker_if_crossed=False, reason="lc_external_abort")
          self._set_cooldown(now, COOLDOWN_ABORT_S)
          return OvertakeOutput(
            active=False,
            phase=PHASE_IDLE,
            boost_state=SIGNAL_STATE_OFF,
            reason="lc_external_abort",
          )
        if is_left:
          if self._left_lc_remained_behind_target(radarstate, mem):
            self.clear_all(now, discard_return=True, keep_blinker_if_crossed=False, reason="left_lc_not_crossed")
            self._set_cooldown(now, COOLDOWN_ABORT_S)
            return OvertakeOutput(
              active=False,
              phase=PHASE_IDLE,
              boost_state=SIGNAL_STATE_OFF,
              reason="left_lc_not_crossed",
            )
          already_boosted = self.state.boost_started_this_lc
          self.state.phase = PHASE_OVERTAKING
          self.state.overtake_complete_mono = now
          self.state.crossed_boundary = False
          self.state.phys_crossed = False
          self.state.uncertain_center_seen = False
          self.state.boost_started_this_lc = False
          self.state.saw_finishing = False
          self.state.change_prev_center_y = None
          self.state.change_min_line_dist = None
          self.state.overtake_target_track_id = -1
          self.state.lane1_blocked_s = 0.0
          self.state.right_clear_after_overtake_s = 0.0
          self.state.seen_target_right = False
          self.state.passed_confirmed = False
          self.state.passed_confirmed_mono = 0.0
          self.road.lane_drop_since_mono = -1e9
          if self.right_return:
            # Multi-lane chain: refresh return_pending to return only 1 lane
            self.state.return_pending = True
            self.state.return_pending_mono = now
          else:
            self.state.return_pending = False
          # If boost hasn't started yet (fast LC), start now if boost enabled, road env valid, and NOT in section control / gasPressed / cooldown
          if (
            self.boost_kph > 0.0
            and not already_boosted
            and now >= self.state.cooldown_until_mono
            and self.state.boost_state == SIGNAL_STATE_OFF
            and mem["road_env_ok"]
            and not mem["route_fork_2km"]
            and not mem["in_section_control"]
            and not bool(getattr(carstate, "gasPressed", False))
          ):
            self._start_boost_session(now)
          return OvertakeOutput(
            active=True,
            phase=PHASE_OVERTAKING,
            boost_state=self.state.boost_state,
            reason="overtake_lc_complete",
          )
        # Right return finished -> IDLE + cooldown + coast boost off
        self.state.phase = PHASE_IDLE
        self.state.crossed_boundary = False
        self.state.phys_crossed = False
        self.state.uncertain_center_seen = False
        self.state.boost_started_this_lc = False
        self.state.saw_finishing = False
        self.state.change_prev_center_y = None
        self.state.change_min_line_dist = None
        self.state.return_pending = False
        self.state.seen_target_right = False
        self.state.passed_confirmed = False
        self.state.boost_continuous_start_mono = 0.0
        if self.state.boost_state == SIGNAL_STATE_ACTIVE:
          self._enter_boost_coast(now)
        self._set_cooldown(now, COOLDOWN_COMPLETE_S)
        return OvertakeOutput(
          active=False,
          phase=PHASE_IDLE,
          boost_state=self.state.boost_state,
          reason="return_lc_complete",
        )

      if lane_change_state == "laneChangeFinishing":
        self.state.saw_finishing = True

      # Track early anti-countersteer latch (crossed_boundary) AND strict real-crossing proof (phys_crossed) separately
      early_crossed_now = False
      if not mem["center_reliable"]:
        self.state.uncertain_center_seen = True
        self.state.change_prev_center_y = None
      else:
        d_toward_now = mem["center_y"] if is_left else -mem["center_y"]
        dist_to_target_now = (-mem["y_left"]) if is_left else mem["y_right"]
        jump_now = (
          self.state.change_prev_center_y is not None
          and abs(mem["center_y"] - self.state.change_prev_center_y) > CENTER_JUMP_LATCH_M
        )
        min_d = (
          dist_to_target_now
          if self.state.change_min_line_dist is None
          else min(self.state.change_min_line_dist, dist_to_target_now)
        )
        relabel_jump = (
          min_d < UNCROSSED_RELABEL_NEAR_M
          and (dist_to_target_now - min_d) > UNCROSSED_RELABEL_JUMP_M
        )
        self.state.change_min_line_dist = min_d
        early_crossed_now = (
          d_toward_now >= BOUNDARY_TOWARD_MAX_M
          or dist_to_target_now <= BOUNDARY_LINE_DIST_MIN_M
          or jump_now
        )
        if (
          d_toward_now >= PHYS_CROSS_TOWARD_M
          or dist_to_target_now <= PHYS_CROSS_LINE_DIST_M
          or jump_now
          or relabel_jump
        ):
          self.state.phys_crossed = True
        self.state.change_prev_center_y = mem["center_y"]

      # Update crossed_boundary one-way latch (signed toward-target + K8 half-width line distance)
      if not self.state.crossed_boundary:
        if lane_change_state == "laneChangeFinishing":
          self.state.crossed_boundary = True
        elif not mem["center_reliable"]:
          # Uncertain lane position mid-change -> fail-safe latch (never counter-steer blind)
          self.state.crossed_boundary = True
        elif early_crossed_now or self.state.phys_crossed:
          self.state.crossed_boundary = True

      # Start boost on LEFT overtake once car genuinely commits leftward (>=0.50 m / phys_crossed / faint lines),
      # never on a tiny in-lane drift or uncrossed laneChangeFinishing (and never inside section control or gasPressed).
      boost_commit_ok = (
        self.state.phys_crossed
        or self.state.uncertain_center_seen
        or (mem["center_reliable"] and (mem["center_y"] if is_left else -mem["center_y"]) >= BOUNDARY_TOWARD_MAX_M)
      )
      if (
        is_left
        and self.state.crossed_boundary
        and not self.state.boost_started_this_lc
        and now >= self.state.cooldown_until_mono
        and self.state.boost_state == SIGNAL_STATE_OFF
        and boost_commit_ok
        and self.boost_kph > 0.0
        and mem["road_env_ok"]
        and not mem["route_fork_2km"]
        and not mem["in_section_control"]
        and not bool(getattr(carstate, "gasPressed", False))
      ):
        self._start_boost_session(now)
        self.state.boost_started_this_lc = True
      if self.state.boost_state != SIGNAL_STATE_OFF and mem["in_section_control"]:
        self.state.boost_state = SIGNAL_STATE_OFF
        self.state.boost_coast_start_mono = 0.0
        self.state.boost_continuous_start_mono = 0.0
      elif self.state.boost_state == SIGNAL_STATE_ACTIVE:
        if not mem["road_env_ok"]:
          if str(mem["road_env_reason"]) in HARD_ROAD_ENV_CANCEL_REASONS:
            self.state.boost_state = SIGNAL_STATE_OFF
            self.state.boost_coast_start_mono = 0.0
            self.state.boost_continuous_start_mono = 0.0
          else:
            self._enter_boost_coast(now)
        elif mem["route_fork_2km"]:
          self._enter_boost_coast(now)

      # Driver opposite steering torque -> immediate cancel & yield (ALWAYS abort regardless of crossed_boundary)
      if self._opposite_steering_torque(carstate, direction):
        can_abort = self._can_abort_active_lc(now, lane_change_state, enforce_time_limit=False, allow_after_cross=True)
        self._set_cooldown(now, COOLDOWN_DRIVER_CANCEL_S)
        self.clear_all(
          now,
          discard_return=True,
          keep_blinker_if_crossed=False,
          keep_blinker_if_active=False,
          reason="lc_driver_opposite_torque",
        )
        return OvertakeOutput(
          auto_turn_signal_dir=DIR_NONE,
          abort_lane_change=can_abort,
          boost_state=SIGNAL_STATE_OFF,
          reason="lc_driver_cancel",
        )

      # Real-time safety abort check (ONLY when not crossed_boundary and elapsed <= 1.0 s)
      elapsed_lc = now - self.state.change_start_mono
      if (not self.state.crossed_boundary) and elapsed_lc <= ABORT_MAX_TIME_S:
        safe, reason = self.check_lane_change_safe(
          now=now,
          carstate=carstate,
          modeldata=modeldata,
          radarstate=radarstate,
          carrot_man=carrot_man,
          left_side=left_side,
          right_side=right_side,
          mem=mem,
          side=side_name,
          abort=True,
          in_preblink=False,
        )
        if not safe:
          self._set_cooldown(now, COOLDOWN_ABORT_S)
          if is_left:
            self.clear_all(now, discard_return=True, keep_blinker_if_crossed=False, reason=f"abort:{reason}")
          else:
            # Return-LC safety abort before boundary cross: return cleanly to PHASE_OVERTAKING if return_pending
            # so return_pending is never orphaned in PHASE_IDLE, and respect 6 s cooldown before retry.
            self.preblink.reset()
            self.state.phase = PHASE_OVERTAKING if self.state.return_pending else PHASE_IDLE
            self.state.crossed_boundary = False
            self.state.phys_crossed = False
            self.state.uncertain_center_seen = False
            self.state.saw_finishing = False
            self.state.change_start_mono = 0.0
            self.state.change_prev_center_y = None
            self.state.change_min_line_dist = None
            self.state.keep_ext_blinker_dir = DIR_NONE
            self.state.boost_state = SIGNAL_STATE_OFF
            self.state.boost_active_start_mono = 0.0
            self.state.boost_coast_start_mono = 0.0
            self.radar.reset_transient()
            self._publish_signal(now, force=(self.mode != 0))
          return OvertakeOutput(
            abort_lane_change=True,
            boost_state=SIGNAL_STATE_OFF,
            reason=f"abort:{reason}",
          )

      return OvertakeOutput(
        active=True,
        phase=phase,
        auto_turn_signal_dir=direction,
        own_indicator_dir=direction,
        boost_state=self.state.boost_state,
        reason="changing",
      )

    return None

  # ─────────────────────────────────────────────────────────────
  # Stage 3: Overtaking state & F22 Pass-Confirm right auto-return
  # ─────────────────────────────────────────────────────────────
  def _eval_return(
    self,
    *,
    now: float,
    dt: float,
    carstate: Any,
    modeldata: Any,
    radarstate: Any,
    carrot_man: Any,
    left_side: Any,
    right_side: Any,
    mem: dict[str, Any],
    lane_change_need_torque: int,
    kick_supported: bool,
    gas_pressed: bool,
  ) -> OvertakeOutput:
    v_ego_ms = mem["v_ego_ms"]
    base_v_cruise_ms = mem["base_v_cruise_ms"]

    # 1) Physical F22 Pass-Confirm observation (starts ONLY after entering lane 1)
    # Require OEM BSD or close right-front (<15 m) / close just-passed rear (<10 m) so a distant
    # trailing vehicle at rr=15..24 m cannot prematurely latch seen_target_right before passing target.
    right_oem_bsd = bool(getattr(carstate, "rightBlindspotOem", False))
    rf = finite_float(getattr(carstate, "rightLongDist", 0.0), 0.0)
    rr = finite_float(getattr(carstate, "rightRearLongDist", 0.0), 0.0)
    if (
      right_oem_bsd
      or (CORNER_INVALID_DIST_M < rf < F22_RF_PASS_MAX_M)
      or (not self.radar.right_rear.saturated and CORNER_INVALID_DIST_M < rr < F22_RR_PASS_MAX_M)
    ):
      self.state.seen_target_right = True

    # Guard against premature pass confirm if the overtaken slow vehicle is still ahead in lane 2 (aligned with 95 m preempt range)
    lead_right = getattr(radarstate, "leadRight", None)
    slow_target_still_ahead = (CORNER_INVALID_DIST_M < rf < F22_RF_AHEAD_HOLD_M) or any(
      0.1 < finite_float(getattr(trk, "dRel", 999.0), 999.0) <= PREEMPT_OVERTAKE_MAX_M
      and finite_float(getattr(trk, "vLead", 99.0), 99.0) <= (self.state.overtake_target_v_ms + 10.0 * KPH_TO_MS)
      for trk, _ in self._iter_adjacent_tracks(radarstate, "right")
    )
    if self.state.seen_target_right and not self.state.passed_confirmed and not slow_target_still_ahead:
      if self.radar.right_side_clear_s >= SIDE_CLEAR_REQ_S:
        self.state.passed_confirmed = True
        self.state.passed_confirmed_mono = now

    # 2) Lane 1 blocked timeout (18 s only while actually stuck behind a slow car in lane 1)
    lead_one = getattr(radarstate, "leadOne", None)
    stuck_in_lane1 = (
      lead_one is not None
      and bool(getattr(lead_one, "status", False))
      and finite_float(getattr(lead_one, "dRel", 999.0), 999.0) < 70.0
      and finite_float(getattr(lead_one, "vLead", 99.0), 99.0) <= (base_v_cruise_ms - LEAD_SLOW_MARGIN_MS)
      and v_ego_ms < (base_v_cruise_ms - 5.0 * KPH_TO_MS)
    )
    if stuck_in_lane1:
      self.state.lane1_blocked_s += dt
    else:
      self.state.lane1_blocked_s = 0.0

    if self.state.lane1_blocked_s >= LANE1_BLOCKED_TIMEOUT_S:
      self.state.phase = PHASE_IDLE
      self.state.return_pending = False
      if self.state.boost_state == SIGNAL_STATE_ACTIVE:
        self._enter_boost_coast(now)
      else:
        self.state.boost_state = SIGNAL_STATE_OFF
        self.state.boost_coast_start_mono = 0.0
      self.state.boost_continuous_start_mono = 0.0
      self._set_cooldown(now, COOLDOWN_COMPLETE_S)
      return OvertakeOutput(boost_state=self.state.boost_state, reason="lane1_blocked_timeout")

    # 2b) Independent max overtaking session duration (75 s from overtake_complete_mono)
    # Prevents permanent PHASE_OVERTAKING lock when BoostKph==0, after gasPressed, or after COAST->OFF expiry.
    if self.state.overtake_complete_mono > 0.0 and (now - self.state.overtake_complete_mono) >= OVERTAKING_MAX_S:
      self.state.phase = PHASE_IDLE
      self.state.return_pending = False
      if self.state.boost_state == SIGNAL_STATE_ACTIVE:
        self._enter_boost_coast(now)
      self.state.boost_continuous_start_mono = 0.0
      self._set_cooldown(now, COOLDOWN_COMPLETE_S)
      return OvertakeOutput(boost_state=self.state.boost_state, reason="overtake_session_timeout")

    # 2c) Road environment loss / section control / 2 km fork / lane drop cancels active boost
    if mem["in_section_control"] and self.state.boost_state != SIGNAL_STATE_OFF:
      self.state.boost_state = SIGNAL_STATE_OFF
      self.state.boost_coast_start_mono = 0.0
      self.state.boost_continuous_start_mono = 0.0
    env_ok = bool(mem["road_env_ok"])
    env_reason = str(mem["road_env_reason"])
    if not env_ok:
      if env_reason in HARD_ROAD_ENV_CANCEL_REASONS:
        if self.state.boost_state != SIGNAL_STATE_OFF:
          self.state.boost_state = SIGNAL_STATE_OFF
          self.state.boost_coast_start_mono = 0.0
          self.state.boost_continuous_start_mono = 0.0
      elif self.state.boost_state == SIGNAL_STATE_ACTIVE:
        self._enter_boost_coast(now)
      if env_reason in HARD_OVERTAKE_EXIT_REASONS:
        self.state.phase = PHASE_IDLE
        self.state.return_pending = False
        self.state.boost_continuous_start_mono = 0.0
        self._set_cooldown(now, COOLDOWN_COMPLETE_S)
        return OvertakeOutput(boost_state=self.state.boost_state, reason=f"overtake_road_exit:{env_reason}")

    lane_cnt = mem["lane_count"]
    cur_lane = int(getattr(carstate, "vehicleNaviCurrentLane", 0) or 0)
    lane_dropped = (
      (self.state.overtake_start_lane_count > 0 and lane_cnt > 0 and lane_cnt < self.state.overtake_start_lane_count)
      or self._cur_lane_at_outermost_debounced(now, cur_lane, lane_cnt)
    )
    if mem["route_fork_2km"] or lane_dropped:
      if self.state.boost_state == SIGNAL_STATE_ACTIVE:
        self._enter_boost_coast(now)
      self.state.phase = PHASE_IDLE
      self.state.return_pending = False
      self.state.boost_continuous_start_mono = 0.0
      self._set_cooldown(now, COOLDOWN_COMPLETE_S)
      return OvertakeOutput(
        boost_state=self.state.boost_state,
        reason="overtake_route_fork_2km" if mem["route_fork_2km"] else "overtake_lane_drop",
      )

    # 3) Boost cap enforcement (75 s single aligned with return/session TTL / 120 s continuous)
    if self.state.boost_state == SIGNAL_STATE_ACTIVE:
      single_elapsed = now - self.state.boost_active_start_mono
      cont_elapsed = now - self.state.boost_continuous_start_mono if self.state.boost_continuous_start_mono > 0.0 else 0.0
      if single_elapsed >= BOOST_SINGLE_CAP_S or cont_elapsed >= BOOST_CONTINUOUS_CAP_S:
        self._enter_boost_coast(now)

    # 4) RightReturn == OFF completion (hold while slow car within 60 m on right; end after 4 s clear or boost cap)
    if not self.right_return or not self.state.return_pending:
      right_slow_near = (
        lead_right is not None
        and bool(getattr(lead_right, "status", False))
        and 0.1 < finite_float(getattr(lead_right, "dRel", 999.0), 999.0) <= 60.0
        and finite_float(getattr(lead_right, "vLead", 99.0), 99.0) < (base_v_cruise_ms - RIGHT_SLOW_MARGIN_MS)
      )
      if self.radar.right_side_clear_s >= SIDE_CLEAR_REQ_S and not right_slow_near:
        self.state.right_clear_after_overtake_s += dt
      else:
        self.state.right_clear_after_overtake_s = 0.0

      if self.state.right_clear_after_overtake_s >= NO_RETURN_CLEAR_HOLD_S or self.state.boost_state == SIGNAL_STATE_COAST:
        self.state.phase = PHASE_IDLE
        if self.state.boost_state == SIGNAL_STATE_ACTIVE:
          self._enter_boost_coast(now)
        self.state.boost_continuous_start_mono = 0.0
        self._set_cooldown(now, COOLDOWN_COMPLETE_S)
        return OvertakeOutput(boost_state=self.state.boost_state, reason="overtake_done_no_return")

      return OvertakeOutput(
        active=True,
        phase=PHASE_OVERTAKING,
        boost_state=self.state.boost_state,
        reason="overtaking_no_return",
      )

    # 5) RightReturn == ON: evaluate F22 pass-confirmed return
    if now < self.state.cooldown_until_mono or now < self.road.esp_active_hold_until:
      return OvertakeOutput(active=True, phase=PHASE_OVERTAKING, boost_state=self.state.boost_state, reason="return_cooldown")

    if gas_pressed or bool(getattr(carstate, "steeringPressed", False)) or mem["route_fork_2km"] or lane_change_need_torque != 0:
      return OvertakeOutput(
        active=True,
        phase=PHASE_OVERTAKING,
        boost_state=self.state.boost_state,
        reason="driver_steering" if bool(getattr(carstate, "steeringPressed", False)) else "return_hold_driver_or_route",
      )

    if not self.state.passed_confirmed:
      return OvertakeOutput(active=True, phase=PHASE_OVERTAKING, boost_state=self.state.boost_state, reason="waiting_f22_pass_confirm")

    since_lc = now - self.state.overtake_complete_mono
    since_pass = now - self.state.passed_confirmed_mono
    if since_lc < RETURN_MIN_HOLD_S or since_pass < RETURN_POST_PASS_S:
      return OvertakeOutput(active=True, phase=PHASE_OVERTAKING, boost_state=self.state.boost_state, reason="waiting_return_hold")

    if self.radar.right_front_clear_s < RIGHT_FRONT_CLEAR_REQ_S:
      return OvertakeOutput(active=True, phase=PHASE_OVERTAKING, boost_state=self.state.boost_state, reason="waiting_right_front_clear")

    if not self._blinker_output_enabled(kick_supported):
      return OvertakeOutput(active=True, phase=PHASE_OVERTAKING, boost_state=self.state.boost_state, reason="auto_blinker_disabled")

    if not bool(getattr(right_side, "lane_change_available", False)):
      return OvertakeOutput(active=True, phase=PHASE_OVERTAKING, boost_state=self.state.boost_state, reason="dh_right_unavailable")

    safe, reason = self.check_lane_change_safe(
      now=now,
      carstate=carstate,
      modeldata=modeldata,
      radarstate=radarstate,
      carrot_man=carrot_man,
      left_side=left_side,
      right_side=right_side,
      mem=mem,
      side="right",
      abort=False,
      in_preblink=False,
    )
    if not safe:
      return OvertakeOutput(active=True, phase=PHASE_OVERTAKING, boost_state=self.state.boost_state, reason=f"return_blocked:{reason}")

    # Start right return preblink & begin coasting boost down smoothly
    if self.state.boost_state == SIGNAL_STATE_ACTIVE:
      self._enter_boost_coast(now)
    self._begin_preblink(now, DIR_RIGHT, kick_supported)
    return OvertakeOutput(
      active=True,
      phase=PHASE_PREBLINK_RIGHT,
      auto_turn_signal_dir=DIR_RIGHT,
      own_indicator_dir=DIR_RIGHT,
      boost_state=self.state.boost_state,
      reason="start_return_preblink",
    )

  # ─────────────────────────────────────────────────────────────
  # Stage 4: Evaluate new left overtake (normal <= 55 m / preempt 55..95 m)
  # ─────────────────────────────────────────────────────────────
  def _eval_overtake(
    self,
    *,
    now: float,
    dt: float,
    carstate: Any,
    modeldata: Any,
    radarstate: Any,
    carrot_man: Any,
    left_side: Any,
    right_side: Any,
    mem: dict[str, Any],
    lane_change_need_torque: int,
    kick_supported: bool,
    gas_pressed: bool,
  ) -> OvertakeOutput:
    if gas_pressed:
      return OvertakeOutput(reason="gas_pressed")
    if bool(getattr(carstate, "steeringPressed", False)):
      return OvertakeOutput(reason="driver_steering")
    if now < self.state.cooldown_until_mono or now < self.road.esp_active_hold_until:
      return OvertakeOutput(reason="cooldown")
    if lane_change_need_torque != 0:
      return OvertakeOutput(reason="need_torque_enabled")
    if not self._blinker_output_enabled(kick_supported):
      return OvertakeOutput(reason="auto_blinker_disabled")
    if not mem["road_env_ok"]:
      return OvertakeOutput(reason=f"road_env:{mem['road_env_reason']}")
    if mem["route_fork_2km"]:
      return OvertakeOutput(reason="route_fork_2km")

    v_ego_ms = mem["v_ego_ms"]
    base_v_cruise_ms = mem["base_v_cruise_ms"]

    # Dual speed floors (entry)
    if base_v_cruise_ms < CRUISE_MIN_ENTER_MS:
      return OvertakeOutput(reason="cruise_below_70")
    min_v_ego = HIGHWAY_VEGO_ENTER_MS if mem["is_highway"] else NATIONAL_VEGO_ENTER_MS
    if v_ego_ms < min_v_ego:
      return OvertakeOutput(reason="vego_below_floor")

    # Lead vehicle check
    lead_one = getattr(radarstate, "leadOne", None)
    if lead_one is None or not bool(getattr(lead_one, "status", False)):
      return OvertakeOutput(reason="no_lead")
    d_rel = finite_float(getattr(lead_one, "dRel", 0.0), 0.0)
    lead_v = finite_float(getattr(lead_one, "vLead", v_ego_ms), v_ego_ms)

    # Speed-proportional close-cutin block: max(20.0, v_ego * 0.9) (~25.0 m @ 100 kph)
    min_dist = max(OVERTAKE_MIN_DIST_BASE_M, v_ego_ms * OVERTAKE_MIN_DIST_TIME_S)
    if d_rel < min_dist or d_rel > PREEMPT_OVERTAKE_MAX_M:
      return OvertakeOutput(reason="lead_dist_out_of_range")

    # Hold while lead is accelerating (post-toll/merge)
    if self.radar.lead_accel.active:
      return OvertakeOutput(reason="lead_accelerating")

    # Simultaneous overtake block (curve-compensated lane-relative offset & lateral velocity; + is LEFT)
    if mem["lead_shifting_left"]:
      return OvertakeOutput(reason="lead_shifting_left")

    # Congestion block: BOTH ego AND leadLeft (< 100 m) below 65% of base_v_cruise
    lead_left = getattr(radarstate, "leadLeft", None)
    if (
      lead_left is not None
      and bool(getattr(lead_left, "status", False))
      and 0.1 < finite_float(getattr(lead_left, "dRel", 999.0), 999.0) <= CONGESTION_CHECK_DIST_M
      and v_ego_ms < base_v_cruise_ms * CONGESTION_SPEED_RATIO
      and finite_float(getattr(lead_left, "vLead", 99.0), 99.0) < base_v_cruise_ms * CONGESTION_SPEED_RATIO
    ):
      return OvertakeOutput(reason="traffic_congestion")

    # Lead slow duration check (2.5 s)
    if self.radar.lead_slow_s < LEAD_SLOW_CONFIRM_S:
      return OvertakeOutput(reason="lead_slow_confirming")

    preemptive = d_rel > NORMAL_OVERTAKE_MAX_M
    if preemptive:
      if hasattr(lead_one, "radar") and not bool(lead_one.radar):
        return OvertakeOutput(reason="preempt_vision_only_lead")
      if hasattr(lead_one, "radarTrackId") and _opt_int(lead_one, "radarTrackId", -1) < 0:
        return OvertakeOutput(reason="preempt_no_radar_track_id")
      if not (v_ego_ms > lead_v + LEAD_PREEMPT_EGO_DIFF_MS or base_v_cruise_ms > lead_v + LEAD_PREEMPT_CRUISE_DIFF_MS):
        return OvertakeOutput(reason="preempt_speed_diff_low")

    # DesireHelper internal left availability check (avoids blinker without execution)
    if not bool(getattr(left_side, "lane_change_available", False)):
      return OvertakeOutput(reason="dh_left_unavailable")

    safe, reason = self.check_lane_change_safe(
      now=now,
      carstate=carstate,
      modeldata=modeldata,
      radarstate=radarstate,
      carrot_man=carrot_man,
      left_side=left_side,
      right_side=right_side,
      mem=mem,
      side="left",
      abort=False,
      in_preblink=False,
      preemptive=preemptive,
    )
    if not safe:
      return OvertakeOutput(reason=f"overtake_blocked:{reason}")

    # Record start metadata for F22, uncrossed-LC guard & lane-drop checks, then start left preblink (boost stays OFF!)
    self.state.overtake_start_lane_count = mem["lane_count"]
    self.state.overtake_target_v_ms = lead_v
    self.state.overtake_target_track_id = _opt_int(lead_one, "radarTrackId", -1)
    self._begin_preblink(now, DIR_LEFT, kick_supported)
    return OvertakeOutput(
      active=True,
      phase=PHASE_PREBLINK_LEFT,
      auto_turn_signal_dir=DIR_LEFT,
      own_indicator_dir=DIR_LEFT,
      boost_state=SIGNAL_STATE_OFF,
      reason="start_overtake_preblink",
    )

  # ─────────────────────────────────────────────────────────────
  # Unified safety gate & final 1-tick start gate
  # ─────────────────────────────────────────────────────────────
  def check_lane_change_safe(
    self,
    *,
    now: float,
    carstate: Any,
    modeldata: Any,
    radarstate: Any,
    carrot_man: Any,
    left_side: Any,
    right_side: Any,
    mem: dict[str, Any],
    side: str,
    abort: bool = False,
    in_preblink: bool = False,
    preemptive: bool = False,
  ) -> tuple[bool, str]:
    is_left = (side == "left")
    v_ego_ms = mem["v_ego_ms"]
    base_v_cruise_ms = mem["base_v_cruise_ms"]
    side_obj = left_side if is_left else right_side

    # Speed floor (exit hysteresis during abort/preblink)
    min_cruise = CRUISE_MIN_EXIT_MS if (abort or in_preblink) else CRUISE_MIN_ENTER_MS
    min_vego = (
      (HIGHWAY_VEGO_EXIT_MS if (abort or in_preblink) else HIGHWAY_VEGO_ENTER_MS)
      if mem["is_highway"]
      else (NATIONAL_VEGO_EXIT_MS if (abort or in_preblink) else NATIONAL_VEGO_ENTER_MS)
    )
    if base_v_cruise_ms < min_cruise or v_ego_ms < min_vego:
      return False, "speed_below_min"

    # Sensor health gate
    if not self.radar.sensors_healthy:
      return False, "sensors_unhealthy"

    # Cut-in risk from radard
    cutin = getattr(radarstate, "leadCutInRisk", None)
    if cutin is not None and bool(getattr(cutin, "status", False)):
      return False, "front_cutin_risk"

    # Ego / lead hard deceleration check
    if self.radar.a_ego_decel.active:
      return False, "a_ego_hard_decel"
    if is_left and self.radar.lead_hard_decel.active:
      return False, "lead_hard_decel"

    # Side BSD & 4-channel corner radar check (entry vs abort strictly separated)
    right_tbt_blk = bool(getattr(carstate, "tbtRearInputsAvailable", False) and getattr(carstate, "tbtRightRearBlocked", False))
    bsd = (
      bool(
        getattr(carstate, "leftBlindspot", False)
        or getattr(carstate, "leftBlindspotOem", False)
        or getattr(carstate, "leftBlindspotOnnx", False)
      )
      if is_left
      else bool(
        getattr(carstate, "rightBlindspot", False)
        or getattr(carstate, "rightBlindspotOem", False)
        or getattr(carstate, "rightBlindspotOnnx", False)
        or right_tbt_blk
      )
    )
    if bsd:
      return False, "bsd_active"

    if abort:
      # Immediate danger only (no 2.5 s clear timer, no 0x1B5 position cross-check during yaw)
      f_dist = finite_float(getattr(carstate, "leftLongDist" if is_left else "rightLongDist", 0.0), 0.0)
      r_dist = finite_float(getattr(carstate, "leftRearLongDist" if is_left else "rightRearLongDist", 0.0), 0.0)
      f_ch = self.radar.left_front if is_left else self.radar.right_front
      r_ch = self.radar.left_rear if is_left else self.radar.right_rear
      if (CORNER_INVALID_DIST_M < f_dist < ABORT_SIDE_DIST_M) or (CORNER_INVALID_DIST_M < r_dist < ABORT_SIDE_DIST_M):
        return False, "abort_side_close"
      if f_ch.sudden_close_abort or r_ch.sudden_close_abort:
        return False, "abort_sudden_close"
      if r_ch.ttc_closing:
        return False, "abort_rear_ttc_closing"
      if (f_ch.d_rate_valid and f_ch.approach_frames >= ABORT_APPROACH_FRAMES and f_dist <= FRONT_APPROACH_MAX_M):
        return False, "abort_front_approaching"
      if (not r_ch.saturated and r_ch.d_rate_valid and r_ch.approach_frames >= ABORT_APPROACH_FRAMES and r_dist <= REAR_CHECK_MAX_M):
        return False, "abort_rear_approaching"
      # Immediate adjacent multi-track danger during uncrossed execution (close side-by-side / front / low TTC)
      for trk, _ in self._iter_adjacent_tracks(radarstate, side):
        d_rel = finite_float(getattr(trk, "dRel", 999.0), 999.0)
        v_target = finite_float(getattr(trk, "vLead", v_ego_ms), v_ego_ms)
        if ADJ_TRACK_SBS_MIN_M <= d_rel <= ABORT_SIDE_DIST_M:
          return False, "abort_adj_track_close"
        if d_rel > ABORT_SIDE_DIST_M:
          closing = v_ego_ms - v_target
          if closing > 0.5 and (d_rel / closing) < GATE_TTC_MIN_S:
            return False, "abort_adj_track_ttc"
      # Geometry abort hysteresis
      lw = finite_float(getattr(side_obj, "lane_width", 0.0), 0.0)
      edge_d = mem["left_edge"] if is_left else mem["right_edge"]
      if lw < LANE_WIDTH_ABORT_MIN_M or lw > LANE_WIDTH_ABORT_MAX_M or edge_d < ROAD_EDGE_ABORT_MIN_M:
        return False, "abort_geom_narrow"
      return True, "ok"

    # Entry & preblink strict checks
    if not mem["road_env_ok"]:
      return False, f"road_env:{mem['road_env_reason']}"

    # Side clear 2.5 s timer
    clear_s = self.radar.left_side_clear_s if is_left else self.radar.right_side_clear_s
    if clear_s < SIDE_CLEAR_REQ_S:
      return False, "side_not_clear_2.5s"

    # White dashed line whitelist == 10 for >= 1.0 s
    dashed_s = self.road.left_dashed_s if is_left else self.road.right_dashed_s
    if dashed_s < STOCK_LINE_CONFIRM_S:
      return False, "not_white_dashed_1s"

    # Direction-specific locks
    if is_left:
      if now < self.road.left_color_hold_until:
        return False, "left_yellow_or_blue_hold"
      if now < self.road.left_edge_hold_until:
        return False, "left_edge_jump_hold"
      if self.block_lane1:
        lane_cnt = mem["lane_count"]
        if not self.road.block_lane1_ok or (lane_cnt > 0 and lane_cnt < 3):
          return False, "block_lane1"
    else:
      if now < self.road.right_fork15_hold_until:
        return False, "right_fork15_hold"
      if now < self.road.right_edge_hold_until:
        return False, "right_edge_jump_hold"
      cur_lane = int(getattr(carstate, "vehicleNaviCurrentLane", 0) or 0)
      lane_cnt = mem["lane_count"]
      if 1 <= cur_lane <= lane_cnt < 15 and cur_lane >= lane_cnt:
        return False, "already_outermost_lane"

    # Target lane geometry: width 2.7..4.1 m, edge >= 3.0 m, stable roadEdge
    lw = finite_float(getattr(side_obj, "lane_width", 0.0), 0.0)
    edge_d = mem["left_edge"] if is_left else mem["right_edge"]
    if not (LANE_WIDTH_ENTER_MIN_M <= lw <= LANE_WIDTH_ENTER_MAX_M):
      return False, "lane_width_out_of_range"
    if edge_d < ROAD_EDGE_ENTER_MIN_M:
      return False, "road_edge_too_close"
    if self.road.road_edge_std_blocked:
      return False, "road_edge_std_high"

    # Stock 0x1B5 geometry cross-check (CLOCK_BOOTTIME freshness + > 0.55 m mismatch, entry/preblink ONLY)
    geom_ok, geom_reason = self._stock_geometry_cross_check(carstate, modeldata, is_left)
    if not geom_ok:
      return False, geom_reason

    # Curve prediction check
    if self.road.curve_lat_accel_blocked:
      return False, "curve_lat_accel_high"

    # Target lane front clearance & speed/ping-pong/stopped-150m check
    if not self._target_front_ok(
      side=side,
      carstate=carstate,
      radarstate=radarstate,
      v_ego_ms=v_ego_ms,
      base_v_cruise_ms=base_v_cruise_ms,
      preemptive=preemptive,
    ):
      return False, "target_front_unsafe"

    return True, "ok"

  def final_start_gate(
    self,
    *,
    now: float,
    carstate: Any,
    modeldata: Any,
    radarstate: Any,
    carrot_man: Any,
    left_side: Any,
    right_side: Any,
    mem: dict[str, Any],
    side: str,
  ) -> tuple[bool, str]:
    """Final 1-tick double-lock right before committing laneChangeStarting."""
    safe, reason = self.check_lane_change_safe(
      now=now,
      carstate=carstate,
      modeldata=modeldata,
      radarstate=radarstate,
      carrot_man=carrot_man,
      left_side=left_side,
      right_side=right_side,
      mem=mem,
      side=side,
      abort=False,
      in_preblink=True,
    )
    if not safe:
      return False, reason

    side_obj = left_side if side == "left" else right_side
    if not bool(getattr(side_obj, "lane_change_available", False)):
      return False, f"gate_dh_{side}_unavailable"

    if side == "left":
      if self.radar.lead_missing_s >= GATE_LEAD_MISSING_MAX_S:
        return False, "gate_lead_missing"
      if self.radar.lead_recovered_s >= PREBLINK_LEAD_RECOVER_S:
        return False, "gate_lead_recovered"
      if self.radar.lead_shift_left_s >= (PREBLINK_LEAD_SHIFT_CONFIRM_S - 1e-6):
        return False, "gate_lead_shifting_left"
      lead_one = getattr(radarstate, "leadOne", None)
      if lead_one is None or not bool(getattr(lead_one, "status", False)):
        return False, "gate_no_lead"
      v_ego_ms = mem["v_ego_ms"]
      d_rel = finite_float(getattr(lead_one, "dRel", 0.0), 0.0)
      lead_v = finite_float(getattr(lead_one, "vLead", v_ego_ms), v_ego_ms)
      min_gate_d = max(GATE_MIN_DIST_BASE_M, v_ego_ms * GATE_MIN_DIST_TIME_S)
      if d_rel < min_gate_d:
        return False, "gate_lead_too_close"
      closing = v_ego_ms - lead_v
      if closing > 0.5 and (d_rel / closing) < GATE_TTC_MIN_S:
        return False, "gate_lead_ttc_low"
    else:
      if self.radar.right_front_clear_s < RIGHT_FRONT_CLEAR_REQ_S:
        return False, "gate_right_front_not_clear"

    return True, "ok"

  # ─────────────────────────────────────────────────────────────
  # Helper checks (all pure Python, finite-guarded)
  # ─────────────────────────────────────────────────────────────
  def _blinker_output_enabled(self, kick_supported: bool) -> bool:
    # Strictly fail-closed: requires AutoBlinkerControl == 2 AND hardware kick_supported AND CanfdBlinkerKick == ON.
    # Prevents preblink entry and boundary_indicator.own() masking manual turn signals when kick is off/unsupported.
    return bool(self._auto_blinker_control == 2 and kick_supported and self._canfd_blinker_kick)

  def _begin_preblink(self, now: float, direction: int, kick_supported: bool) -> None:
    self.state.phase = PHASE_PREBLINK_LEFT if direction == DIR_LEFT else PHASE_PREBLINK_RIGHT
    if direction == DIR_LEFT:
      self.state.boost_state = SIGNAL_STATE_OFF
      self.state.boost_coast_start_mono = 0.0
    self.preblink.reset()
    self.preblink.direction = direction
    self.preblink.started_mono = now
    # Always verify actual exterior blinkerLamp illumination before counting 1.8 s preblink
    self.preblink.require_physical_lamp = True

  def _active_direction(self) -> int:
    if self.state.phase in (PHASE_PREBLINK_LEFT, PHASE_CHANGING_LEFT):
      return DIR_LEFT
    if self.state.phase in (PHASE_PREBLINK_RIGHT, PHASE_CHANGING_RIGHT):
      return DIR_RIGHT
    return DIR_NONE

  def _has_emergency_warning(self, carstate: Any, radarstate: Any) -> bool:
    lead_one = getattr(radarstate, "leadOne", None)
    lead_fcw = bool(lead_one is not None and getattr(lead_one, "fcw", False))
    planner_fcw = (not self._last_ctx.expired) and self._last_ctx.planner_fcw
    return any((
      lead_fcw,
      planner_fcw,
      bool(getattr(carstate, "stockFcw", False)),
      bool(getattr(carstate, "stockAeb", False)),
      bool(getattr(carstate, "steerFaultTemporary", False)),
      bool(getattr(carstate, "steerFaultPermanent", False)),
      bool(getattr(carstate, "espDisabled", False)),
    ))

  def _physical_driver_blinker(self, carstate: Any, driver_blinker_state: int, physical_stalk_press: int) -> int:
    if physical_stalk_press in (DIR_LEFT, DIR_RIGHT):
      return physical_stalk_press
    if driver_blinker_state in (DIR_LEFT, DIR_RIGHT):
      return driver_blinker_state
    if bool(getattr(carstate, "turnSignalDriverValid", False)):
      td = int(getattr(carstate, "turnSignalDriverDirection", 0) or 0)
      if td in (DIR_LEFT, DIR_RIGHT):
        return td
    return DIR_NONE

  @staticmethod
  def _opposite_steering_torque(carstate: Any, direction: int) -> bool:
    if not bool(getattr(carstate, "steeringPressed", False)):
      return False
    torque = finite_float(getattr(carstate, "steeringTorque", 0.0), 0.0)
    # +torque is LEFT, -torque is RIGHT (desire_helper.py:797)
    return (direction == DIR_LEFT and torque < 0.0) or (direction == DIR_RIGHT and torque > 0.0)

  @staticmethod
  def _lead_accel(lead: Any) -> float:
    val = getattr(lead, "aLeadK", None)
    if val is None:
      val = getattr(lead, "aLead", 0.0)
    return finite_float(val, 0.0)

  @staticmethod
  def _is_far_stopped(lead: Any) -> bool:
    if lead is None or not bool(getattr(lead, "status", False)):
      return False
    d_rel = finite_float(getattr(lead, "dRel", 999.0), 999.0)
    v_lead = finite_float(getattr(lead, "vLead", 99.0), 99.0)
    return 100.0 < d_rel <= STOPPED_FAR_DIST_M and v_lead < STOPPED_FAR_SPEED_MS

  @staticmethod
  def _side_channels_clear_enter(f_dist: float, f_ch: CornerChannelState, r_dist: float, r_ch: CornerChannelState) -> bool:
    # Rear corner radar (0..25.0 m): block far_approaching / OLS TTC holds; allow >=24.85 m ONLY if receded_out or far lane
    if r_ch.far_hold_s > 0.0 or r_ch.ttc_hold_s > 0.0:
      return False
    if r_dist > CORNER_INVALID_DIST_M:
      if r_dist < REAR_ABS_BLOCK_M:
        return False
      if r_ch.saturated:
        if r_ch.far_approaching:
          return False
      elif r_dist <= REAR_CHECK_MAX_M:
        if not (r_ch.d_rate_valid and r_ch.d_rate > REAR_RECEDE_MIN_MS):
          return False
    # Front corner radar (0..79.6 m): only gate <= 45 m; > 45 m handled by _target_front_ok
    if f_dist > CORNER_INVALID_DIST_M:
      if f_dist < FRONT_ABS_BLOCK_M:
        return False
      if f_dist <= FRONT_APPROACH_MAX_M:
        if (not f_ch.d_rate_valid) or (f_ch.d_rate < APPROACH_RATE_THRESH_MS):
          return False
    return True

  def _update_edge_jump(self, now: float, dist: float, *, is_left: bool) -> None:
    if is_left:
      ema = dist if self.road.left_edge_ema is None else (EDGE_EMA_ALPHA * dist + (1.0 - EDGE_EMA_ALPHA) * self.road.left_edge_ema)
      self.road.left_edge_ema = ema
      hist = self.road.left_edge_hist
    else:
      ema = dist if self.road.right_edge_ema is None else (EDGE_EMA_ALPHA * dist + (1.0 - EDGE_EMA_ALPHA) * self.road.right_edge_ema)
      self.road.right_edge_ema = ema
      hist = self.road.right_edge_hist

    hist.append((now, ema))
    while hist and (now - hist[0][0]) > EDGE_WINDOW_S:
      hist.popleft()
    if len(hist) >= 2:
      vals = [v for _, v in hist]
      if (max(vals) - min(vals)) >= EDGE_JUMP_M and min(vals) <= EDGE_JUMP_NEAR_MAX_M:
        if is_left:
          self.road.left_edge_hold_until = max(self.road.left_edge_hold_until, now + EDGE_HOLD_S)
        else:
          self.road.right_edge_hold_until = max(self.road.right_edge_hold_until, now + EDGE_HOLD_S)

  @staticmethod
  def _interp_path_y(modeldata: Any, d_rel: float) -> tuple[float, bool]:
    """Interpolate modelV2.position.y [m, RIGHT-positive] at forward distance d_rel [m]."""
    pos = getattr(modeldata, "position", None)
    if pos is None:
      return 0.0, False
    px = list(getattr(pos, "x", ()))
    py = list(getattr(pos, "y", ()))
    if len(px) < 2 or len(px) != len(py):
      return 0.0, False
    d = finite_float(d_rel, 0.0)
    x0 = finite_float(px[0], math.nan)
    y0 = finite_float(py[0], math.nan)
    if not (math.isfinite(x0) and math.isfinite(y0)):
      return 0.0, False
    if d <= x0:
      return y0, True
    for j in range(len(px) - 1):
      xa = finite_float(px[j], math.nan)
      xb = finite_float(px[j + 1], math.nan)
      if not (math.isfinite(xa) and math.isfinite(xb)):
        return 0.0, False
      if xa <= d <= xb:
        ya = finite_float(py[j], math.nan)
        yb = finite_float(py[j + 1], math.nan)
        if not (math.isfinite(ya) and math.isfinite(yb)):
          return 0.0, False
        span = xb - xa
        if span <= 1e-6:
          return ya, True
        return ya + ((d - xa) / span) * (yb - ya), True
    ylast = finite_float(py[-1], math.nan)
    return (ylast, True) if math.isfinite(ylast) else (0.0, False)

  def _extract_lane_center(self, modeldata: Any) -> tuple[float, float, float, bool]:
    lines = list(getattr(modeldata, "laneLines", ()))
    probs = list(getattr(modeldata, "laneLineProbs", ()))
    if len(lines) < 3 or len(probs) < 3:
      return 0.0, 0.0, 0.0, False
    ly_list = list(getattr(lines[1], "y", ()))
    ry_list = list(getattr(lines[2], "y", ()))
    if not ly_list or not ry_list:
      return 0.0, 0.0, 0.0, False
    y_l = finite_float(ly_list[0], 0.0)
    y_r = finite_float(ry_list[0], 0.0)
    p_l = finite_float(probs[1], 0.0)
    p_r = finite_float(probs[2], 0.0)
    width = y_r - y_l
    reliable = (
      p_l >= LANE_PROB_RELIABLE_MIN
      and p_r >= LANE_PROB_RELIABLE_MIN
      and LANE_WIDTH_RELIABLE_MIN_M < width < LANE_WIDTH_RELIABLE_MAX_M
    )
    return 0.5 * (y_l + y_r), y_l, y_r, reliable

  def _stock_geometry_cross_check(self, carstate: Any, modeldata: Any, is_left: bool) -> tuple[bool, str]:
    geom = getattr(carstate, "stockLaneGeometry", None)
    if geom is None:
      return True, "no_stock_geom"
    stamp_ns = int(getattr(geom, "receivedMonoTime", 0) or 0)
    now_boot_ns = self._boottime_ns()
    if stamp_ns <= 0 or (now_boot_ns - stamp_ns) > STOCK_GEOM_MAX_AGE_NS or (now_boot_ns - stamp_ns) < -50_000_000:
      return False, "stock_geom_stale"
    left_v = bool(getattr(geom, "leftValid", False))
    right_v = bool(getattr(geom, "rightValid", False))
    if not (left_v or right_v):
      return False, "stock_geom_both_invalid"

    # Cross-check position mismatch > 0.55 m when target side is valid (unsaturated <= 2.025 m)
    side_valid = left_v if is_left else right_v
    if side_valid:
      stock_pos = finite_float(getattr(geom, "leftPositionM" if is_left else "rightPositionM", math.nan), math.nan)
      lines = list(getattr(modeldata, "laneLines", ()))
      if math.isfinite(stock_pos) and len(lines) >= 3:
        vis_list = list(getattr(lines[1 if is_left else 2], "y", ()))
        if vis_list:
          vis_pos = finite_float(vis_list[0], math.nan)
          if math.isfinite(vis_pos) and abs(stock_pos - vis_pos) > STOCK_POS_MISMATCH_MAX_M:
            return False, "stock_vision_pos_mismatch"
    return True, "ok"

  @staticmethod
  def _stock_curvature_lat_accel(carstate: Any, v_ego_ms: float) -> float:
    geom = getattr(carstate, "stockLaneGeometry", None)
    if geom is None:
      return 0.0
    max_curv = 0.0
    if bool(getattr(geom, "leftShapeValid", False)):
      max_curv = max(max_curv, abs(finite_float(getattr(geom, "leftCurvatureInvM", 0.0), 0.0)))
    if bool(getattr(geom, "rightShapeValid", False)):
      max_curv = max(max_curv, abs(finite_float(getattr(geom, "rightCurvatureInvM", 0.0), 0.0)))
    return max_curv * v_ego_ms * v_ego_ms

  def _is_highway(self, carstate: Any) -> bool:
    if not self._last_ctx.expired and self._last_ctx.navi_motorway is not None:
      return bool(self._last_ctx.navi_motorway)
    # Exclude vehicleNaviCurveRoadAllowed (True on IC/JC ramps LinkClass 2/3)
    return bool(
      getattr(carstate, "vehicleNaviControlledAccessRoad", False)
      or getattr(carstate, "naviMotorway", False)
    )

  @staticmethod
  def _effective_road_limit_kph(carstate: Any, carrot_man: Any) -> float:
    cm_lim = finite_float(getattr(carrot_man, "nRoadLimitSpeed", 0.0), 0.0) if carrot_man is not None else 0.0
    cs_lim = finite_float(getattr(carstate, "speedLimit", 0.0), 0.0)
    # carrot_serv defaults nRoadLimitSpeed to 30 when unreceived; prefer > 0 real value
    if cm_lim >= 40.0:
      return cm_lim
    if cs_lim > 0.0:
      return cs_lim
    return cm_lim

  @staticmethod
  def _effective_lane_count(carstate: Any) -> int:
    c = int(getattr(carstate, "vehicleNaviLaneCount", 0) or 0)
    if 1 <= c < 15:
      return c
    m = int(getattr(carstate, "stockMapLaneCount", 0) or 0)
    return m if 1 <= m < 15 else 0

  def _is_traffic_red_or_e2e_stop(self, carrot_man: Any) -> bool:
    if not self._last_ctx.expired and (self._last_ctx.e2e_stop or self._last_ctx.traffic_red):
      return True
    if carrot_man is not None and int(getattr(carrot_man, "trafficState", 0) or 0) == 1:
      return True
    return False

  def _is_route_fork_within_2km(self, carstate: Any, carrot_man: Any) -> bool:
    if carrot_man is not None:
      ti = _opt_int(carrot_man, "xTurnInfo", -1)
      td = finite_float(getattr(carrot_man, "xDistToTurn", 0.0), 0.0)
      if ti in ROUTE_FORK_TURN_INFOS and 0.0 < td <= ROUTE_FORK_LOCK_DIST_M:
        return True
    src = _opt_int(carstate, "vehicleNaviTurnSource", 0)
    vti = _opt_int(carstate, "vehicleNaviTurnInfo", -1)
    vtd = finite_float(getattr(carstate, "vehicleNaviTurnDistance", 0.0), 0.0)
    if src in (1, 3) and vti in STOCK_FORK_TURN_INFOS and 0.0 < vtd <= ROUTE_FORK_LOCK_DIST_M:
      return True
    # K8 0x4BF selected highway exit (display_exit) exposed via stockDisplayFork
    if bool(getattr(carstate, "vehicleNaviCurveRouteActive", False)) and int(getattr(carstate, "vehicleNaviCurveRouteState", 0) or 0) == 1:
      fork = getattr(carstate, "stockDisplayFork", None)
      if fork is not None:
        fd = finite_float(getattr(fork, "distanceM", 0.0), 0.0)
        if 0.0 < fd <= ROUTE_FORK_LOCK_DIST_M:
          return True
    return False

  def _road_env_ok(
    self,
    *,
    now: float,
    carstate: Any,
    carrot_man: Any,
    is_highway: bool,
    road_limit_kph: float,
    base_v_cruise_kph: float,
    v_ego_kph: float = 0.0,
    traffic_red: bool,
  ) -> tuple[bool, str]:
    # Mode 1: highway/expressway only. Mode 2: highway OR confirmed >= 70 kph national road
    if self.mode == 1:
      if not is_highway:
        return False, "not_highway"
    elif self.mode == 2:
      if not is_highway:
        if road_limit_kph < NATIONAL_LIMIT_MIN_KPH:
          return False, "national_limit_below_70"
        if traffic_red or now < self.road.traffic_stop_hold_until:
          return False, "traffic_signal_hold"
        if self.road.national_ok_s < NATIONAL_ROAD_CONFIRM_S:
          return False, "national_confirming"
    else:
      return False, "mode_invalid"

    # Special zones (tunnel, roundabout, school zone, speed bump, tollgate, merge, junction, TBT dropout)
    if bool(getattr(carstate, "naviTunnel", False)):
      return False, "navi_tunnel"
    if bool(getattr(carstate, "naviRoundabout", False)):
      return False, "navi_roundabout"
    if bool(getattr(carstate, "schoolZoneActive", False)):
      return False, "school_zone"
    bump_d = finite_float(getattr(carstate, "speedBumpDistance", 0.0), 0.0)
    if 0.0 < bump_d <= SPEED_BUMP_BLOCK_DIST_M:
      return False, "speed_bump"
    if self.road.toll_near_seen or self.road.toll_post_remain_m > 0.0:
      return False, "tollgate"
    if now < self.road.tbt_dropout_hold_until:
      return False, "tbt_dropout_hold"
    if now < self.road.merge_hold_until:
      return False, "merge_hold"
    if now < self.road.lane_count_hold_until:
      return False, "lane_count_changed"

    # Near highway junction / diverge taper
    jtype = int(getattr(carstate, "vehicleNaviJunctionType", 0) or 0)
    jdist = finite_float(getattr(carstate, "vehicleNaviJunctionDistance", 0.0), 0.0)
    if jtype == 1 and 0.0 <= jdist <= JUNCTION_NEAR_LOCK_DIST_M:
      return False, "junction_diverge_near"

    if carrot_man is not None:
      x_spd_type = _opt_int(carrot_man, "xSpdType", -1)
      x_spd_dist = finite_float(getattr(carrot_man, "xSpdDist", 0.0), 0.0)
      if x_spd_type in TUNNEL_SDI_TYPES and x_spd_dist > 0.0:
        return False, "sdi_tunnel"
      if x_spd_type == 22 and 0.0 < x_spd_dist <= SPEED_BUMP_BLOCK_DIST_M:
        return False, "sdi_bump"
      if x_spd_type == 20 and x_spd_dist > 0.0:
        return False, "sdi_school_zone"
      if x_spd_type in SPEED_CAM_SDI_TYPES and 0.0 < x_spd_dist <= SPEED_CAM_BLOCK_DIST_M:
        return False, "speed_camera_450m"

      # Real deceleration advisory check (excluding plain 'road' limit clamp; section allows non-braking overtake)
      desired_spd = finite_float(getattr(carrot_man, "desiredSpeed", 250.0), 250.0)
      desired_src = str(getattr(carrot_man, "desiredSource", "") or "")
      if desired_src in NON_SECTION_DECEL_SOURCES and desired_spd < (base_v_cruise_kph - 0.5):
        return False, f"carrot_decel:{desired_src}"
      if desired_src in SECTION_DECEL_SOURCES and desired_spd < (v_ego_kph - SECTION_ACTIVE_DECEL_MARGIN_KPH):
        return False, f"carrot_decel:{desired_src}"

      v_turn = abs(finite_float(getattr(carrot_man, "vTurnSpeed", 250.0), 250.0))
      if 0.0 < v_turn < (base_v_cruise_kph - 0.5):
        return False, "v_turn_decel"

    return True, "ok"

  @staticmethod
  def _iter_adjacent_tracks(radarstate: Any, side: str) -> list[tuple[Any, bool]]:
    """Collect all active adjacent radar tracks across leads*/lead*/leadsCutIn (F03 list() safe)."""
    if radarstate is None:
      return []
    is_left = (side == "left")
    list_names = ("leadsLeft", "leadsLeft2") if is_left else ("leadsRight", "leadsRight2")
    single_name = "leadLeft" if is_left else "leadRight"
    raw: list[tuple[Any, bool]] = []
    for lname in list_names:
      seq = getattr(radarstate, lname, None)
      if seq is not None:
        for obj in list(seq):
          raw.append((obj, False))
    single = getattr(radarstate, single_name, None)
    if single is not None:
      raw.append((single, False))
    cutins = getattr(radarstate, "leadsCutIn", None)
    if cutins is not None:
      for obj in list(cutins):
        raw.append((obj, True))
    cutin_risk = getattr(radarstate, "leadCutInRisk", None)
    if cutin_risk is not None:
      raw.append((cutin_risk, True))

    tracks: list[tuple[Any, bool]] = []
    for obj, is_cutin in raw:
      if obj is None or not bool(getattr(obj, "status", False)):
        continue
      d_rel = finite_float(getattr(obj, "dRel", math.nan), math.nan)
      if not math.isfinite(d_rel):
        continue
      d_path = finite_float(getattr(obj, "dPath", 0.0), 0.0)
      y_rel = finite_float(getattr(obj, "yRel", d_path), d_path)
      if is_cutin:
        if is_left and not (d_path > 1.0 or y_rel > 1.0):
          continue
        if (not is_left) and not (d_path < -1.0 or y_rel < -1.0):
          continue
      if abs(d_path) > ADJ_TRACK_MAX_DPATH_M:
        continue
      tracks.append((obj, is_cutin))
    return tracks

  def _target_front_ok(
    self,
    *,
    side: str,
    carstate: Any,
    radarstate: Any,
    v_ego_ms: float,
    base_v_cruise_ms: float,
    preemptive: bool,
  ) -> bool:
    is_left = (side == "left")
    tracks = self._iter_adjacent_tracks(radarstate, side)
    if not tracks:
      return True

    lead_one = getattr(radarstate, "leadOne", None)
    lead_one_v = (
      finite_float(getattr(lead_one, "vLead", 0.0), 0.0)
      if (lead_one is not None and getattr(lead_one, "status", False))
      else 0.0
    )
    min_gap = max(LEFT_GAP_MIN_M, v_ego_ms * LEFT_GAP_TIME_S) if is_left else max(RIGHT_GAP_MIN_M, v_ego_ms * RIGHT_GAP_TIME_S)

    for target, is_cutin in tracks:
      d_rel = finite_float(getattr(target, "dRel", 999.0), 999.0)
      v_target = finite_float(getattr(target, "vLead", v_ego_ms), v_ego_ms)
      v_rel = finite_float(getattr(target, "vRel", v_target - v_ego_ms), v_target - v_ego_ms)

      # 0) Side-by-side (-15..+5 m) and approaching close-rear (-25..-15 m) block
      if ADJ_TRACK_SBS_MIN_M <= d_rel <= ADJ_TRACK_SBS_MAX_M:
        return False
      if ADJ_TRACK_REAR_MIN_M <= d_rel < ADJ_TRACK_SBS_MIN_M and v_rel > ADJ_TRACK_REAR_MIN_VREL_MS:
        return False
      if d_rel <= ADJ_TRACK_SBS_MAX_M:
        continue

      # 1) Far stopped/crawl block (<= 150 m, < 40 kph; <= 100 m immediate, 100..150 m 0.25 s debounced)
      if v_target < STOPPED_FAR_SPEED_MS:
        if d_rel <= 100.0:
          return False
        if d_rel <= STOPPED_FAR_DIST_M:
          stop_s = self.radar.left_stop150_s if is_left else self.radar.right_stop150_s
          if stop_s >= STOPPED_FAR_DEBOUNCE_S:
            return False

      # 2) Speed-proportional safe distance
      if d_rel < min_gap:
        return False

      # 3) TTC >= 5.0 s & target not decelerating (debounced aLeadK <= -0.8)
      closing = v_ego_ms - v_target
      if closing > 0.5 and (d_rel / closing) < TARGET_TTC_MIN_S:
        return False
      if (self.radar.lead_left_decel.active if is_left else self.radar.lead_right_decel.active):
        return False

      # 4) Side-specific wasted-overtake / ping-pong guards (non-cut-in tracks)
      if is_cutin:
        continue
      if is_left:
        if d_rel <= LEFT_WASTED_CHECK_DIST_M:
          if v_target < (lead_one_v + LEFT_SPEED_ADVANTAGE_MS):
            return False
          if preemptive and v_target < (base_v_cruise_ms * LEFT_PREEMPT_RATIO):
            return False
        # Domino wasted-overtake guard (<= 120 m and lane 1 itself is >= 10 kph below cruise)
        if d_rel <= LEFT_DOMINO_DIST_M and v_target <= (base_v_cruise_ms - LEFT_DOMINO_SLOW_MARGIN_MS):
          return False
      else:
        if d_rel <= RIGHT_SLOW_DIST_M and v_target < (base_v_cruise_ms - RIGHT_SLOW_MARGIN_MS):
          return False
        if v_target < base_v_cruise_ms:
          catchup_s = d_rel / max(0.1, base_v_cruise_ms - v_target)
          if catchup_s < RIGHT_PINGPONG_CATCHUP_S:
            return False

    return True

  def _is_lead_shifting_left(
    self,
    lead_one: Any,
    lead_rel_y_left: float,
    lead_path_y_right: float,
    lead_path_valid: bool,
  ) -> bool:
    """Detect lead vehicle simultaneously drifting/changing into the left lane (+ is LEFT)."""
    if lead_one is None or not bool(getattr(lead_one, "status", False)):
      return False
    lead_y = finite_float(getattr(lead_one, "yRel", 0.0), 0.0)
    lead_vlat = finite_float(getattr(lead_one, "vLat", 0.0), 0.0)
    if lead_path_valid:
      straight_road = abs(lead_path_y_right) < STRAIGHT_PATH_Y_MAX_M
      eff_rel_vlat = max(self.radar.lead_rel_vlat_ema, lead_vlat) if straight_road else self.radar.lead_rel_vlat_ema
      return (
        lead_rel_y_left > LEAD_LEFT_DRIFT_Y_M
        or (lead_rel_y_left > LEAD_LEFT_DRIFT_COMB_Y_M and eff_rel_vlat > LEAD_LEFT_DRIFT_VLAT_MS)
        or (straight_road and lead_vlat > LEAD_LEFT_DRIFT_VLAT_MS)
      )
    return lead_y > LEAD_LEFT_DRIFT_Y_M or lead_vlat > LEAD_LEFT_DRIFT_VLAT_MS

  def _left_lc_remained_behind_target(self, radarstate: Any, mem: dict[str, Any]) -> bool:
    """Detect a left LC that ended via laneChangeFinishing without physically crossing out of the ego lane."""
    if self.state.phys_crossed or self.state.uncertain_center_seen:
      return False
    lead_one = getattr(radarstate, "leadOne", None)
    if lead_one is None or not bool(getattr(lead_one, "status", False)):
      return False
    d_rel = finite_float(getattr(lead_one, "dRel", 999.0), 999.0)
    if not (0.1 < d_rel <= PREEMPT_OVERTAKE_MAX_M):
      return False
    tid_now = _opt_int(lead_one, "radarTrackId", -1)
    if self.state.overtake_target_track_id >= 0 and tid_now >= 0:
      return tid_now == self.state.overtake_target_track_id
    v_lead = finite_float(getattr(lead_one, "vLead", 99.0), 99.0)
    return (
      v_lead <= (self.state.overtake_target_v_ms + UNCROSSED_LEAD_SPEED_TOL_MS)
      and v_lead <= (mem["eff_cruise_ms"] - LEAD_SLOW_MARGIN_MS)
    )

  def _cur_lane_at_outermost_debounced(self, now: float, cur_lane: int, lane_cnt: int) -> bool:
    """Require >=1.5 s post-overtake grace + >=0.5 s continuous debounce on cur_lane >= lane_cnt.

    Prevents K8CamLaneIndex's 0.80 s dropout hold from spuriously cancelling PHASE_OVERTAKING
    right after a 2-lane left overtake while still cancelling genuine outermost-lane traps.
    """
    if not (1 <= cur_lane <= lane_cnt < 15 and cur_lane >= lane_cnt):
      self.road.lane_drop_since_mono = -1e9
      return False
    if self.state.overtake_complete_mono > 0.0 and (now - self.state.overtake_complete_mono) < CAM_LANE_DROP_GRACE_S:
      self.road.lane_drop_since_mono = -1e9
      return False
    if self.road.lane_drop_since_mono < 0.0 or now < self.road.lane_drop_since_mono:
      self.road.lane_drop_since_mono = now
      return False
    return (now - self.road.lane_drop_since_mono) >= CAM_LANE_DROP_DEBOUNCE_S

  def _check_return_invalidation(self, now: float, carstate: Any, mem: dict[str, Any]) -> None:
    if not self.state.return_pending:
      return
    # TTL 75 s expiration
    if (now - self.state.return_pending_mono) >= RETURN_SESSION_TTL_S:
      self.state.return_pending = False
      return
    # Route fork within 2.0 km
    if mem["route_fork_2km"]:
      self.state.return_pending = False
      return
    # Allowed road class exited
    if self.mode == 1 and not mem["is_highway"]:
      self.state.return_pending = False
      return
    if self.mode == 2 and (not mem["is_highway"]) and (mem["road_limit_kph"] < NATIONAL_LIMIT_MIN_KPH or mem["traffic_red"]):
      self.state.return_pending = False
      return
    # Lane drop (e.g., 3 -> 2 climbing-lane end) or sustained outermost lane after post-LC grace
    lane_cnt = mem["lane_count"]
    cur_lane = int(getattr(carstate, "vehicleNaviCurrentLane", 0) or 0)
    if self.state.overtake_start_lane_count > 0 and lane_cnt > 0 and lane_cnt < self.state.overtake_start_lane_count:
      self.state.return_pending = False
      return
    if self._cur_lane_at_outermost_debounced(now, cur_lane, lane_cnt):
      self.state.return_pending = False
      return

  def apply_to_desire_helper(
    self,
    dh: Any,
    carstate: Any,
    modeldata: Any,
    radarstate: Any,
    carrot_man: Any,
    *,
    lateral_active: bool,
    long_active: bool,
    driver_st: int,
    physical_stalk_press: int,
    atc_enabled: bool,
    driver_enabled: bool,
    below_lane_change_speed: bool,
    sensors_valid: bool = True,
    core_sensors_valid: bool = True,
    lane_change_state_cls: Any,
    lane_change_dir_cls: Any,
  ) -> Any:
    """Thin adapter called from DesireHelper.update() (keeps desire_helper hook <= 10 lines)."""
    lc_state_str = _lane_change_state_name(dh.lane_change_state, lane_change_state_cls)
    our_lc = (
      self.state.phase in (PHASE_CHANGING_LEFT, PHASE_CHANGING_RIGHT)
      or self.preblink.start_requested_mono > 0.0
      or self.state.keep_ext_blinker_dir != DIR_NONE
    )
    city_sig = getattr(dh, "city_lane_signal", None)
    assist_lane = getattr(dh, "assistant_lane", None)
    external_lc_busy = bool(
      int(getattr(dh, "carrot_lane_change_count", 0) or 0) > 0
      or _is_turn_direction_active(getattr(dh, "turn_direction", 0))
      or (city_sig is not None and bool(getattr(city_sig, "request_ns", 0)))
      or (assist_lane is not None and bool(getattr(assist_lane, "signal_id", 0)))
      or (dh.lane_change_state != lane_change_state_cls.off and not our_lc)
    )
    out = self.update(
      carstate=carstate,
      modeldata=modeldata,
      radarstate=radarstate,
      carrot_man=carrot_man,
      lateral_active=bool(lateral_active),
      long_active=bool(long_active),
      lane_change_state=lc_state_str,
      left_side=dh.left,
      right_side=dh.right,
      driver_blinker_state=int(driver_st),
      physical_stalk_press=int(physical_stalk_press),
      atc_busy=bool(atc_enabled),
      external_lc_busy=external_lc_busy,
      lane_change_need_torque=int(getattr(dh, "laneChangeNeedTorque", 0) or 0),
      kick_supported=bool(getattr(dh, "kick_supported", False)),
      sensors_valid=bool(sensors_valid),
      core_sensors_valid=bool(core_sensors_valid),
    )
    if out.own_indicator_dir != DIR_NONE and hasattr(dh, "boundary_indicator"):
      dh.boundary_indicator.own(self._clock(), out.own_indicator_dir)
    if out.abort_lane_change and dh.lane_change_state in (
      lane_change_state_cls.laneChangeStarting,
      lane_change_state_cls.laneChangeFinishing,
    ):
      dh.lane_change_state = lane_change_state_cls.off
      dh.lane_change_direction = lane_change_dir_cls.none
    elif (
      out.request_start_dir != DIR_NONE
      and dh.lane_change_state == lane_change_state_cls.off
      and not driver_enabled
      and not atc_enabled
      and not below_lane_change_speed
    ):
      dh.maneuver_type = "lane_change"
      dh.lane_change_state = lane_change_state_cls.laneChangeStarting
      dh.lane_change_direction = lane_change_dir_cls.left if out.request_start_dir == DIR_LEFT else lane_change_dir_cls.right
      dh.lane_change_ll_prob = 1.0
    if self.mode > 0 and hasattr(dh, "desireLog"):
      cur_log = str(dh.desireLog or "")
      if (
        not cur_log
        or cur_log.startswith("OV2:")
        or (not driver_enabled and not atc_enabled and cur_log.startswith(("left:ALC=", "right:ALC=")))
      ):
        dh.desireLog = f"OV2:{out.phase}:{out.reason}"
    if out.auto_turn_signal_dir == DIR_LEFT:
      return lane_change_dir_cls.left
    if out.auto_turn_signal_dir == DIR_RIGHT:
      return lane_change_dir_cls.right
    return lane_change_dir_cls.none
