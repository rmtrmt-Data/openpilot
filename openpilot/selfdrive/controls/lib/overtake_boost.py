"""Overtake V2 longitudinal boost, coasting, and planner context bridge.

Pure-Python Tier 3 module called from longitudinal_planner.py via a minimal thin hook.
Design invariants:
  - F16 ALL-OFF: OvertakeV2Mode == 0 returns stock (v_cruise_kph, v_cruise_ms) immediately
    with 0 IPC writes and 0 mutations to carrot.v_cruise.
  - F25 Bumpless Transfer: clamps sentinel (250/255) / None / NaN / <= 0 previous targets
    to physical v_ego before applying boost ramp.
  - F26 Monotonicity: never lets target jump upward while decelerating for cameras/curves/leads.
  - Single Writer & long_mpc.py:449 sync: updates returned (v_cruise_kph, v_cruise_ms) AND
    carrot.v_cruise consistently (including vCluRatio) while clamping <= V_CRUISE_MAX (145 kph).
  - Real elapsed dt (time.monotonic()): safe at both 20 Hz (modelV2) and 40 Hz (liveTracks).
  - Race-free session cancellation: records cancelled boost_session_id AND last_local_cancel_mono
    to defeat both 1.0 s heartbeat re-ignition and 5 Hz delayed stale session reads.
  - Reverse context bridge: publishes navi_motorway (reusing signal_road_policy.navi_motorway),
    e2e_stop, traffic_red, selfdrive_enabled, and planner_fcw to modeld via OvertakeV2Context.
"""

from collections import deque
import logging
import math
import time
from typing import Any, Callable

from openpilot.selfdrive.controls.lib.overtake_signal import (
  KPH_TO_MS,
  MS_TO_KPH,
  OvertakeSignalReader,
  PlannerContextWriter,
  SIGNAL_STATE_ACTIVE,
  SIGNAL_STATE_COAST,
  SIGNAL_STATE_OFF,
  clip_float,
  finite_float,
  make_persistent_params,
)

try:
  from openpilot.selfdrive.carrot.signal_road_policy import navi_motorway as _navi_motorway
except Exception:
  _navi_motorway = None

try:
  from openpilot.common.swaglog import cloudlog as _cloudlog
except Exception:
  _cloudlog = logging.getLogger(__name__)


PARAM_REFRESH_S = 1.0
V_CRUISE_MAX_KPH = 145.0
V_CRUISE_UNSET_THRESH_KPH = 250.0
BOOST_MAX_KPH = 20.0
BOOST_RAMP_UP_KPH_S = 4.0
BOOST_COAST_DOWN_KPH_S = 2.5
SET_SPEED_CHANGE_THRESH_KPH = 0.1
LONG_ACTIVE_SYNC_GRACE_S = 0.30

LEAD_HARD_DECEL_MS2 = -1.5
LEAD_TTC_CANCEL_S = 4.0
SPEED_CAM_CANCEL_DIST_M = 450.0
SPEED_BUMP_CANCEL_DIST_M = 250.0
JUNCTION_CANCEL_DIST_M = 300.0
TOLL_PRE_BLOCK_DIST_M = 500.0
TOLL_SDI_TYPE = 26
NATIONAL_LIMIT_MIN_KPH = 70.0
ROUTE_FORK_TURN_INFOS = frozenset((1, 2, 3, 4, 5, 7))
ROUTE_FORK_CANCEL_DIST_M = 2000.0
CURVE_CAP_MAX_DIST_M = 450.0

CB_MAX_CONSECUTIVE_ERRORS = 3
CB_MAX_WINDOW_ERRORS = 5
CB_WINDOW_S = 60.0
CARROT_MAN_TIMEOUT_S = 1.0

REAL_DECEL_SOURCES = frozenset((
  "cam", "section", "hda", "hda_section", "bump", "hda_bump",
  "school", "hda_curve", "hda_ramp", "vturn", "atc", "hda_atc", "atc2",
  "police", "waze", "route", "k8_gap",
))
SPEED_CAM_SDI_TYPES = frozenset((0, 1, 2, 3, 4, 5, 6, 7, 8, 75, 76, 100, 101))
TUNNEL_SDI_TYPES = frozenset((24, 65))


def _enum_name(val: Any) -> str:
  if val is None:
    return ""
  if isinstance(val, str):
    return val
  name = getattr(val, "name", None)
  return name if isinstance(name, str) else str(val)


def _opt_int(obj: Any, attr: str, default: int) -> int:
  raw = getattr(obj, attr, default)
  return default if raw is None else int(raw)


def _sm_get(sm: Any, key: str) -> Any:
  if sm is None:
    return None
  try:
    return sm[key]
  except Exception:
    return None


def _sm_get_fresh(sm: Any, key: str, now: float, timeout_s: float = CARROT_MAN_TIMEOUT_S) -> tuple[Any, bool]:
  """Return (msg, stale_after_seen).

  If the service was previously seen and subsequently drops out or exceeds timeout_s age,
  stale_after_seen is True so boost cancels fail-closed instead of acting on stale snapshots.
  """
  if sm is None:
    return None, False
  try:
    seen = getattr(sm, "seen", None)
    alive = getattr(sm, "alive", None)
    valid = getattr(sm, "valid", None)
    recv_time = getattr(sm, "recv_time", None)
    was_seen = bool(seen.get(key, False)) if seen is not None else True
    if not was_seen:
      return None, False
    if alive is not None and not alive.get(key, False):
      return None, True
    if valid is not None and not valid.get(key, False):
      return None, True
    if recv_time is not None:
      age = now - float(recv_time.get(key, -1e9))
      if not (0.0 <= age <= timeout_s):
        return None, True
    return sm[key], False
  except Exception:
    return None, False


class OvertakeBoost:
  """Longitudinal boost & coasting controller for overtake_v2."""

  def __init__(
    self,
    *,
    params: Any = None,
    params_memory: Any = None,
    clock: Callable[[], float] = time.monotonic,
  ):
    self._params = make_persistent_params(params)
    self._clock = clock
    self._sig_reader = OvertakeSignalReader(params_memory=params_memory, clock=clock)
    self._ctx_writer = PlannerContextWriter(params_memory=params_memory, clock=clock)

    # 1Hz cached UI params (safe OFF defaults)
    self._last_param_mono: float = -1e9
    self.mode: int = 0
    self.max_boost_kph: float = 0.0

    # Runtime boost & session cancellation state
    self.current_boost_kph: float = 0.0
    self.active_session_id: int = 0
    self.coasting: bool = False
    self._cancelled_sessions: deque = deque(maxlen=64)
    self._last_local_cancel_mono: float = -1e9
    self._prev_target_kph: float | None = None
    self._prev_mono: float | None = None

    # Set-speed change detection (single path, no 100Hz buttonEvents polling)
    self._prev_base_v_cruise_kph: float | None = None
    self._prev_long_active: bool = False
    self._long_active_since_mono: float = -1e9

    # Real-time abort transition tracking (laneChangeStarting -> off directly)
    self._prev_lc_state: str = "off"

    # Circuit breaker
    self._consecutive_errors: int = 0
    self._error_times: deque = deque()
    self._circuit_open: bool = False
    self._last_error_log_mono: float = -1e9
    self.last_reason: str = "off"

  def _refresh_params(self, now: float) -> None:
    if (now - self._last_param_mono) < PARAM_REFRESH_S and self._last_param_mono > -1e8:
      return
    self._last_param_mono = now
    if self._params is None:
      return
    prev_mode = self.mode
    try:
      raw_mode = int(self._params.get_int("OvertakeV2Mode"))
      self.mode = raw_mode if raw_mode in (0, 1, 2) else 0
    except Exception:
      self.mode = 0
    try:
      self.max_boost_kph = clip_float(finite_float(self._params.get_int("OvertakeV2BoostKph"), 0.0), 0.0, BOOST_MAX_KPH)
    except Exception:
      self.max_boost_kph = 0.0

    if prev_mode != 0 and self.mode == 0:
      self._hard_reset(now, reason="mode_off")
    elif self.current_boost_kph > self.max_boost_kph:
      self.current_boost_kph = self.max_boost_kph
      if self.max_boost_kph <= 0.0:
        self.coasting = False

  def _hard_reset(self, now: float, *, reason: str, cancel_session: bool = False) -> None:
    if cancel_session:
      if self.active_session_id > 0 and self.active_session_id not in self._cancelled_sessions:
        self._cancelled_sessions.append(self.active_session_id)
      self._last_local_cancel_mono = max(self._last_local_cancel_mono, now)
    self.current_boost_kph = 0.0
    self.coasting = False
    self._prev_target_kph = None
    self.last_reason = reason

  def _record_error(self, now: float, exc: Exception) -> None:
    self._consecutive_errors += 1
    self._error_times.append(now)
    while self._error_times and (now - self._error_times[0]) > CB_WINDOW_S:
      self._error_times.popleft()
    if self._consecutive_errors >= CB_MAX_CONSECUTIVE_ERRORS or len(self._error_times) >= CB_MAX_WINDOW_ERRORS:
      self._circuit_open = True
    if (now - self._last_error_log_mono) >= 5.0:
      self._last_error_log_mono = now
      _cloudlog.warning("overtake_boost error (consec=%d, win60=%d, open=%s): %r",
                        self._consecutive_errors, len(self._error_times), self._circuit_open, exc)

  def apply(
    self,
    sm: Any,
    carrot: Any,
    raw_base_v_cruise_kph: float,
    carrot_v_cruise_kph: float,
    v_cruise_ms: float,
    *,
    force_slow_decel: bool = False,
    planner_fcw: bool = False,
    now: float | None = None,
  ) -> tuple[float, float]:
    """Apply overtake boost/coasting to longitudinal planner targets.

    Returns (updated_v_cruise_kph, updated_v_cruise_ms) and synchronizes carrot.v_cruise
    when boost is active/coasting. Guaranteed stock identity when mode == 0 (F16).
    """
    t_now = self._clock() if now is None else float(now)
    if not math.isfinite(t_now) or self._circuit_open:
      return carrot_v_cruise_kph, v_cruise_ms

    try:
      self._refresh_params(t_now)
      # F16 ALL-OFF: zero IPC writes, zero mutations
      if self.mode == 0:
        self.last_reason = "mode_off"
        return carrot_v_cruise_kph, v_cruise_ms

      res = self._apply_inner(
        now=t_now,
        sm=sm,
        carrot=carrot,
        raw_base_v_cruise_kph=raw_base_v_cruise_kph,
        carrot_v_cruise_kph=carrot_v_cruise_kph,
        v_cruise_ms=v_cruise_ms,
        force_slow_decel=bool(force_slow_decel),
        planner_fcw=bool(planner_fcw),
      )
      self._consecutive_errors = 0
      return res
    except Exception as exc:
      self._record_error(t_now, exc)
      self._hard_reset(t_now, reason="exception", cancel_session=True)
      return carrot_v_cruise_kph, v_cruise_ms

  def _apply_inner(
    self,
    *,
    now: float,
    sm: Any,
    carrot: Any,
    raw_base_v_cruise_kph: float,
    carrot_v_cruise_kph: float,
    v_cruise_ms: float,
    force_slow_decel: bool,
    planner_fcw: bool,
  ) -> tuple[float, float]:
    dt = 0.05 if self._prev_mono is None else clip_float(now - self._prev_mono, 0.0, 0.10)
    self._prev_mono = now

    cs = _sm_get(sm, "carState")
    cc = _sm_get(sm, "carControl")
    ss = _sm_get(sm, "selfdriveState")
    rs, rs_stale = _sm_get_fresh(sm, "radarState", now)
    md = _sm_get(sm, "modelV2")
    cm, cm_stale = _sm_get_fresh(sm, "carrotMan", now)

    # 1) Publish planner context to modeld at 5Hz (navi_motorway, e2e_stop, traffic_red, enabled, fcw)
    nm = self._resolve_navi_motorway(sm, now)
    x_state_name = _enum_name(getattr(carrot, "xState", ""))
    traffic_name = _enum_name(getattr(carrot, "trafficState", ""))
    e2e_stop = x_state_name in ("e2eStop", "e2eStopped")
    traffic_red = (traffic_name == "red") or (cm is not None and int(getattr(cm, "trafficState", 0) or 0) == 1)
    enabled = bool(getattr(ss, "enabled", False)) if ss is not None else False
    long_active = bool(getattr(cc, "longActive", False)) if cc is not None else False

    self._ctx_writer.publish(
      mode=self.mode,
      navi_motorway=nm,
      e2e_stop=e2e_stop,
      traffic_red=traffic_red,
      selfdrive_enabled=enabled,
      planner_fcw=planner_fcw,
      now=now,
    )

    # 2) Track pure base_v_cruise (+/- change detection single path with longActive 0.3s sync grace)
    base_raw = finite_float(raw_base_v_cruise_kph, 0.0)
    base_valid = 0.0 < base_raw < V_CRUISE_UNSET_THRESH_KPH
    base_kph = clip_float(base_raw, 0.0, V_CRUISE_MAX_KPH) if base_valid else 0.0

    if long_active and not self._prev_long_active:
      self._long_active_since_mono = now
      self._prev_base_v_cruise_kph = base_kph if base_valid else None
    self._prev_long_active = long_active

    in_sync_grace = (not long_active) or ((now - self._long_active_since_mono) <= LONG_ACTIVE_SYNC_GRACE_S)
    driver_speed_changed = False
    if base_valid:
      if self._prev_base_v_cruise_kph is None or in_sync_grace:
        self._prev_base_v_cruise_kph = base_kph
      elif abs(base_kph - self._prev_base_v_cruise_kph) > SET_SPEED_CHANGE_THRESH_KPH:
        driver_speed_changed = True
        self._prev_base_v_cruise_kph = base_kph
    else:
      self._prev_base_v_cruise_kph = None

    # 3) Track direct laneChangeStarting -> off abort transition (20Hz local)
    meta = getattr(md, "meta", None) if md is not None else None
    lc_state = _enum_name(getattr(meta, "laneChangeState", "off")) if meta is not None else "off"
    direct_abort = (self._prev_lc_state == "laneChangeStarting" and lc_state == "off")
    self._prev_lc_state = lc_state

    # 4) Poll RAM IPC signal at 5Hz + check TTL
    sig = self._sig_reader.read(now)

    # Reject expired, cancelled, or delayed past sessions (session_start_mono <= last_local_cancel_mono)
    sig_state = sig.state
    if sig.expired or sig.mode == 0 or sig.session_id <= 0:
      sig_state = SIGNAL_STATE_OFF
    elif sig.session_id in self._cancelled_sessions:
      sig_state = SIGNAL_STATE_OFF
    elif sig.session_start_mono <= self._last_local_cancel_mono:
      sig_state = SIGNAL_STATE_OFF

    # 5) Check 20-40Hz local danger / regulation / emergency / stop-decel priority / abort / driver-speed-change cancel
    cancel_reason = self._local_cancel_reason(
      cs=cs,
      rs=rs,
      cm=cm,
      carrot=carrot,
      enabled=enabled,
      long_active=long_active,
      force_slow_decel=force_slow_decel,
      planner_fcw=planner_fcw,
      e2e_stop=e2e_stop,
      traffic_red=traffic_red,
      navi_motorway=nm,
      base_kph=base_kph,
      base_valid=base_valid,
      carrot_v_cruise_kph=carrot_v_cruise_kph,
      carrot_man_stale=cm_stale,
      radar_state_stale=rs_stale,
      driver_speed_changed=driver_speed_changed,
      direct_abort=direct_abort,
    )
    if cancel_reason is not None:
      had_session = (self.active_session_id > 0 or self.current_boost_kph > 0.0 or sig_state != SIGNAL_STATE_OFF)
      if sig.session_id > 0 and sig.session_id not in self._cancelled_sessions:
        self._cancelled_sessions.append(sig.session_id)
      self._hard_reset(now, reason=f"local_cancel:{cancel_reason}", cancel_session=had_session)
      return carrot_v_cruise_kph, v_cruise_ms

    # 6) Update boost magnitude according to 3-state IPC (off / active / coast)
    target_cap_kph = clip_float(min(self.max_boost_kph, sig.boost_kph), 0.0, BOOST_MAX_KPH)

    if sig_state == SIGNAL_STATE_ACTIVE and target_cap_kph > 0.0:
      self.active_session_id = sig.session_id
      self.coasting = False
      # Gentle +4.0 km/h/s ramp-up (prevents HEV kickdown jerk)
      self.current_boost_kph = min(target_cap_kph, self.current_boost_kph + BOOST_RAMP_UP_KPH_S * dt)
      self.last_reason = "boost_active"
    elif sig_state == SIGNAL_STATE_COAST and self.current_boost_kph > 0.0:
      self.coasting = True
      self.current_boost_kph = max(0.0, self.current_boost_kph - BOOST_COAST_DOWN_KPH_S * dt)
      self.last_reason = "boost_coasting"
      if self.current_boost_kph <= 0.0:
        self.coasting = False
        self._prev_target_kph = None
    else:
      # OFF or TTL expired -> immediate 0 release (never coast on comm loss or explicit OFF!)
      self._hard_reset(now, reason="signal_off", cancel_session=False)
      return carrot_v_cruise_kph, v_cruise_ms

    if self.current_boost_kph <= 0.0:
      return carrot_v_cruise_kph, v_cruise_ms

    # 7) Compute final target with F25 (Bumpless Transfer) & F26 (Monotonicity)
    v_ego_kph = max(0.0, finite_float(getattr(cs, "vEgo", 0.0), 0.0)) * MS_TO_KPH if cs is not None else 0.0
    desired_boosted_kph = clip_float(base_kph + self.current_boost_kph, 0.0, V_CRUISE_MAX_KPH)

    # F25: guard sentinel (250/255) / None / NaN / <= 0 previous target -> clamp initial step to <= +3.0 kph & sync boost
    prev_kph = self._prev_target_kph
    if prev_kph is None or not math.isfinite(prev_kph) or prev_kph <= 0.0 or prev_kph >= V_CRUISE_UNSET_THRESH_KPH:
      pv_base = max(base_kph, v_ego_kph)
      final_kph = min(desired_boosted_kph, pv_base + 3.0)
      if final_kph < desired_boosted_kph:
        self.current_boost_kph = clip_float(final_kph - base_kph, 0.0, BOOST_MAX_KPH)
    else:
      final_kph = desired_boosted_kph

    # Apply hard cap from carrot raw limits (v_turn / real decel / navi curve or ramp even if masked by 'road') & F26 monotonicity
    decel_cap = self._raw_speed_cap_kph(cm, cs)
    if decel_cap is not None and decel_cap < final_kph:
      final_kph = decel_cap
      if prev_kph is not None and math.isfinite(prev_kph) and 0.0 < prev_kph < V_CRUISE_UNSET_THRESH_KPH:
        final_kph = min(prev_kph, final_kph)
      # Sync current_boost_kph to the clamped ceiling so cap release ramps smoothly (no 1-tick jump)
      self.current_boost_kph = clip_float(final_kph - base_kph, 0.0, BOOST_MAX_KPH)

    # While coasting down, strictly monotonic non-increasing (F26)
    if self.coasting and prev_kph is not None and math.isfinite(prev_kph) and 0.0 < prev_kph < V_CRUISE_UNSET_THRESH_KPH:
      final_kph = min(prev_kph, final_kph)

    final_kph = clip_float(final_kph, 0.0, V_CRUISE_MAX_KPH)
    # Anti-windup sync for V_CRUISE_MAX_KPH ceiling (prevents deadband when entering COAST)
    self.current_boost_kph = clip_float(final_kph - base_kph, 0.0, BOOST_MAX_KPH)
    self._prev_target_kph = final_kph

    # Apply vCluRatio consistently and synchronize carrot.v_cruise for long_mpc.py:449
    v_clu_ratio = finite_float(getattr(cs, "vCluRatio", 1.0), 1.0) if cs is not None else 1.0
    eff_ratio = v_clu_ratio if v_clu_ratio > 0.5 else 1.0
    final_ms = final_kph * KPH_TO_MS * eff_ratio

    if carrot is not None and hasattr(carrot, "v_cruise"):
      carrot.v_cruise = final_ms
    return final_kph, final_ms

  def _resolve_navi_motorway(self, sm: Any, now: float) -> bool | None:
    if _navi_motorway is not None and sm is not None:
      try:
        return _navi_motorway(sm, now)
      except Exception:
        return None
    return None

  @staticmethod
  def _navi_curve_cap_kph(cm: Any, cs: Any = None) -> float | None:
    caps = []
    if cm is not None:
      cm_curve = finite_float(getattr(cm, "vehicleNaviCurveCurrentSpeed", 0.0), 0.0)
      if 0.0 < cm_curve < 200.0:
        caps.append(cm_curve)
    if cs is not None:
      curve_dist = finite_float(getattr(cs, "vehicleNaviCurveDistance", 0.0), 0.0)
      is_ramp = bool(getattr(cs, "vehicleNaviCurveIsRamp", False))
      if is_ramp or (0.0 <= curve_dist <= CURVE_CAP_MAX_DIST_M):
        cs_target = finite_float(getattr(cs, "vehicleNaviCurveTargetSpeed", 0.0), 0.0)
        cs_ref = finite_float(getattr(cs, "vehicleNaviCurveSpeed", 0.0), 0.0)
        cs_curve = cs_target if (0.0 < cs_target < 200.0) else (cs_ref if (0.0 < cs_ref < 200.0) else 0.0)
        if 0.0 < cs_curve < 200.0:
          caps.append(cs_curve)
    return min(caps) if caps else None

  @classmethod
  def _raw_speed_cap_kph(cls, cm: Any, cs: Any = None) -> float | None:
    caps = []
    if cm is not None:
      v_turn = abs(finite_float(getattr(cm, "vTurnSpeed", 250.0), 250.0))
      if 0.0 < v_turn < 200.0:
        caps.append(v_turn)
      desired_src = str(getattr(cm, "desiredSource", "") or "")
      desired_spd = finite_float(getattr(cm, "desiredSpeed", 250.0), 250.0)
      if desired_src in REAL_DECEL_SOURCES and 0.0 < desired_spd < 200.0:
        caps.append(desired_spd)
    curve_cap = cls._navi_curve_cap_kph(cm, cs)
    if curve_cap is not None:
      caps.append(curve_cap)
    return min(caps) if caps else None

  def _local_cancel_reason(
    self,
    *,
    cs: Any,
    rs: Any,
    cm: Any,
    carrot: Any,
    enabled: bool,
    long_active: bool,
    force_slow_decel: bool,
    planner_fcw: bool,
    e2e_stop: bool,
    traffic_red: bool,
    navi_motorway: bool | None,
    base_kph: float,
    base_valid: bool,
    carrot_v_cruise_kph: float,
    carrot_man_stale: bool,
    radar_state_stale: bool,
    driver_speed_changed: bool,
    direct_abort: bool,
  ) -> str | None:
    if not enabled or not long_active or not base_valid or force_slow_decel:
      return "control_inactive"
    if carrot_man_stale:
      return "carrot_man_stale"
    if radar_state_stale:
      return "radar_state_stale"
    if driver_speed_changed:
      return "driver_set_speed_changed"
    if direct_abort:
      return "lc_direct_abort"
    if planner_fcw:
      return "planner_fcw"
    # Braking / stop commands ALWAYS win over boost in ALL modes and road classes (F25/F26)
    if e2e_stop or traffic_red:
      return "traffic_or_e2e_stop"
    carrot_kph = finite_float(carrot_v_cruise_kph, 0.0)
    if carrot_kph <= 1.0:
      return "carrot_stop_zero"
    if carrot is not None:
      if bool(getattr(carrot, "soft_hold_active", False)):
        return "carrot_soft_hold"
      if bool(getattr(carrot, "prepare_control_active", False)):
        return "carrot_prepare_control"
      user_stop_d = finite_float(getattr(carrot, "user_stop_distance", -1.0), -1.0)
      if 0.0 <= user_stop_d < 200.0:
        return "carrot_user_stop_distance"
      if hasattr(carrot, "v_cruise") and finite_float(getattr(carrot, "v_cruise", 1.0), 1.0) <= 0.1:
        return "carrot_vcruise_zero"
    if carrot_kph < (base_kph - 0.5):
      return "carrot_decel_below_base"

    if cs is not None:
      if bool(getattr(cs, "brakePressed", False)):
        return "brake_pressed"
      if bool(getattr(cs, "gasPressed", False)):
        return "gas_pressed"
      if bool(getattr(cs, "standstill", False)):
        return "standstill"
      if bool(getattr(cs, "cruiseCancelState", False)) or bool(getattr(cs, "paddleStopActive", False)):
        return "cruise_cancel"
      if any(bool(getattr(cs, f, False)) for f in (
        "stockFcw", "stockAeb", "steerFaultTemporary", "steerFaultPermanent", "espDisabled", "espActive",
      )):
        return "vehicle_emergency"
      if bool(getattr(cs, "naviTunnel", False)):
        return "navi_tunnel"
      if bool(getattr(cs, "naviRoundabout", False)):
        return "navi_roundabout"
      if bool(getattr(cs, "schoolZoneActive", False)):
        return "school_zone"
      if bool(getattr(cs, "vehicleNaviSectionActive", False)):
        return "section_control"
      cam_d = finite_float(getattr(cs, "speedLimitDistance", 0.0), 0.0)
      cam_lim = finite_float(getattr(cs, "speedLimit", 0.0), 0.0)
      if cam_lim > 0.0 and 0.0 < cam_d <= SPEED_CAM_CANCEL_DIST_M:
        return "stock_speed_camera_450m"
      bump_d = finite_float(getattr(cs, "speedBumpDistance", 0.0), 0.0)
      if 0.0 < bump_d <= SPEED_BUMP_CANCEL_DIST_M:
        return "speed_bump"
      jtype = int(getattr(cs, "vehicleNaviJunctionType", 0) or 0)
      jdist = finite_float(getattr(cs, "vehicleNaviJunctionDistance", 0.0), 0.0)
      if jtype == 1 and 0.0 <= jdist <= JUNCTION_CANCEL_DIST_M:
        return "junction_near"

      # Mode 1 highway-only & Mode 2 national-road checks (exclude vehicleNaviCurveRoadAllowed IC/JC ramps)
      is_highway = (
        bool(navi_motorway) if navi_motorway is not None else bool(
          getattr(cs, "vehicleNaviControlledAccessRoad", False)
          or getattr(cs, "naviMotorway", False)
        )
      )
      if self.mode == 1 and not is_highway:
        return "mode1_not_highway"
      if self.mode == 2 and not is_highway:
        cm_lim = finite_float(getattr(cm, "nRoadLimitSpeed", 0.0), 0.0) if cm is not None else 0.0
        cs_lim = finite_float(getattr(cs, "speedLimit", 0.0), 0.0)
        eff_lim = cm_lim if cm_lim >= 40.0 else (cs_lim if cs_lim > 0.0 else cm_lim)
        if eff_lim < NATIONAL_LIMIT_MIN_KPH:
          return "national_limit_drop"

    # Lead hard decel or low TTC (< 4.0 s)
    if rs is not None:
      lead_one = getattr(rs, "leadOne", None)
      if lead_one is not None and bool(getattr(lead_one, "status", False)):
        if bool(getattr(lead_one, "fcw", False)):
          return "lead_fcw"
        a_lead = getattr(lead_one, "aLeadK", None)
        if a_lead is None:
          a_lead = getattr(lead_one, "aLead", 0.0)
        if finite_float(a_lead, 0.0) <= LEAD_HARD_DECEL_MS2:
          return "lead_hard_decel"
        v_ego_ms = max(0.0, finite_float(getattr(cs, "vEgo", 0.0), 0.0)) if cs is not None else 0.0
        d_rel = finite_float(getattr(lead_one, "dRel", 999.0), 999.0)
        v_lead = finite_float(getattr(lead_one, "vLead", v_ego_ms), v_ego_ms)
        closing = v_ego_ms - v_lead
        if d_rel > 0.0 and closing > 0.5 and (d_rel / closing) < LEAD_TTC_CANCEL_S:
          return "lead_ttc_low"

    # CarrotMan camera / section / bump / school / tunnel / curve / real decel
    if cm is not None:
      x_spd_type = _opt_int(cm, "xSpdType", -1)
      x_spd_dist = finite_float(getattr(cm, "xSpdDist", 0.0), 0.0)
      if x_spd_type in TUNNEL_SDI_TYPES and x_spd_dist > 0.0:
        return "sdi_tunnel"
      if x_spd_type == 22 and 0.0 < x_spd_dist <= SPEED_BUMP_CANCEL_DIST_M:
        return "sdi_bump"
      if x_spd_type == 20 and x_spd_dist > 0.0:
        return "sdi_school_zone"
      if x_spd_type == 4 or bool(getattr(cm, "vehicleNaviSectionActive", False)):
        return "sdi_section_control"
      if x_spd_type in SPEED_CAM_SDI_TYPES and 0.0 < x_spd_dist <= SPEED_CAM_CANCEL_DIST_M:
        return "speed_camera_450m"
      x_turn_info = _opt_int(cm, "xTurnInfo", -1)
      x_dist_turn = finite_float(getattr(cm, "xDistToTurn", 0.0), 0.0)
      if x_turn_info == 6 and 0.0 < x_dist_turn <= TOLL_PRE_BLOCK_DIST_M:
        return "tollgate_turn"
      if x_turn_info in ROUTE_FORK_TURN_INFOS and 0.0 < x_dist_turn <= ROUTE_FORK_CANCEL_DIST_M:
        return "route_fork_2km"
      if x_spd_type == TOLL_SDI_TYPE and 0.0 < x_spd_dist <= TOLL_PRE_BLOCK_DIST_M:
        return "tollgate_sdi"
      desired_src = str(getattr(cm, "desiredSource", "") or "")
      desired_spd = finite_float(getattr(cm, "desiredSpeed", 250.0), 250.0)
      if desired_src in REAL_DECEL_SOURCES and desired_spd < (base_kph - 0.5):
        return f"carrot_decel:{desired_src}"
      v_turn = abs(finite_float(getattr(cm, "vTurnSpeed", 250.0), 250.0))
      if 0.0 < v_turn < (base_kph - 0.5):
        return "v_turn_decel"
    curve_cap = self._navi_curve_cap_kph(cm, cs)
    if curve_cap is not None and curve_cap < (base_kph - 0.5):
      return "navi_curve_decel"

    return None
