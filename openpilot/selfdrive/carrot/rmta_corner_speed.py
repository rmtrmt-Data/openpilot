"""Step 54: K8 rmtA Vision-First 3-Layer Corner Speed Controller (코너 감속 제어 고도화).

Independent experimental toggle (`K8RmtACornerSpeedControl`, default OFF).
When OFF, CarrotPilot runs 100% unmodified ej `vturn`.
When ON:
  - Preserves original `carrotMan.vTurnSpeed` for steering/lanemode/cluster icon isolation.
  - Replaces `"vturn"` in `carrot_serv.py` speed_n_sources with `"rmta_curve"` (after `base_spd`
    so `rmta_fork` never double-subtracts, and works standalone even if `TurnSpeedControlMode == 0`).
  - 3-layer veteran-balanced deceleration (1.68 -> 1.90 m/s^2, K8+MPC 1.35s lag compensation,
    downhill tight-curve margin, far heading sweep Anti-Surge, 1-lane ramp pre-coast,
    and 4-layer roundabout/rotary safety including steering-angle release hold).
"""
from collections import deque
import math
import numpy as np

try:
  from openpilot.selfdrive.modeld.constants import ModelConstants
  _T_IDXS = np.asarray(ModelConstants.T_IDXS, dtype=float)
  _IDX_N = int(ModelConstants.IDX_N)
except Exception:
  _IDX_N = 33
  _T_IDXS = np.asarray([10.0 * (i / 32.0) ** 2 for i in range(_IDX_N)], dtype=float)


NO_LIMIT_KPH = 250.0
MIN_MODEL_SPEED = 2.5
MAX_MODEL_TIME = 7.5
MAX_PREVIEW_DISTANCE = 190.0
RESP_TIME_BASE = 1.35
RELEASE_HOLD = 0.35
GEOMETRY_RELEASE_WINDOW = 0.25
GEOMETRY_MIN_SPAN = 0.20
RELEASE_RATE_KPH = 7.2

# Schmitt low-speed hysteresis (enter >= 32 kph, stay active down to 15 kph for roundabouts)
ACTIVE_ENTER_KPH = 32.0
ACTIVE_EXIT_KPH = 15.0

# Roundabout / hairpin 4-layer protection constants
ROTARY_TAPER_MIN_R = 20.0
ROTARY_TAPER_MAX_R = 38.0
ROTARY_FLOOR_KPH = 20.0
ROTARY_CONFIRM_S = 0.15
ROTARY_STEER_HOLD_ON_DEG = 45.0
ROTARY_STEER_HOLD_OFF_DEG = 35.0
ROTARY_STEER_HOLD_MAX_S = 8.0

# Layer 1 (1-lane ramp) & Layer 2 (far heading sweep) constants
FAR_SWEEP_ENTER_DEG = 22.0
FAR_SWEEP_EXIT_DEG = 16.0
FAR_SWEEP_CONFIRM_S = 0.20
PRECOAST_SLEW_DOWN_KPH_S = 4.0
PRECOAST_SLEW_UP_KPH_S = 6.0
PRECOAST_TIMEOUT_S = 6.0
POST_FORK_WINDOW_S = 15.0
RAMP_COAST_TARGET_KPH = 60.0


def _as_float_array(seq) -> np.ndarray:
  """Convert sequence (including pycapnp _DynamicListReader which forbids slicing) to 1-D float ndarray."""
  if seq is None:
    return np.empty(0, dtype=float)
  if isinstance(seq, np.ndarray):
    return seq.astype(float, copy=False)
  try:
    return np.asarray(list(seq), dtype=float)
  except (TypeError, ValueError):
    return np.empty(0, dtype=float)


class RmtaCornerSpeedController:
  """Veteran-balanced 3-layer vision corner speed controller for K8 HEV (rmtA Step 54)."""

  def __init__(self):
    self.reset()

  def reset(self):
    self.speed = NO_LIMIT_KPH
    self.last_time = None
    self.last_model_time = None
    self.geometry = deque()
    self.release_since = None
    self.active = False
    self.spike_confirm_s = 0.0
    self.tight_rotary_s = 0.0
    self.rotary_latched = False
    self.rotary_hold_s = 0.0
    self.far_sweep_s = 0.0
    self.far_sweep_active_s = 0.0
    self.far_sweep_cap = NO_LIMIT_KPH
    self.ramp_coast_s = 0.0
    self.ramp_coast_cap = NO_LIMIT_KPH
    self.post_fork_until = -1.0
    self.prev_fork_cd = False
    self.last_min_r = 9999.0
    self.last_layer = "none"
    self.last_sharp_shm = False

  @staticmethod
  def _is_strict_solid_lane(lane_info: int) -> bool:
    """0x362 color*10 + type: accept only confirmed solid/edge/dlm_solid/barrier (1,3,4,8)."""
    if lane_info <= 0:
      return False
    return (lane_info % 10) in (1, 3, 4, 8)

  @staticmethod
  def _far_heading_sweep_deg(pos_x, pos_y, distance) -> tuple[float, float]:
    """Distance-based far heading change |dPsi(35m..125m)| using all 33 model points."""
    if len(distance) < 6 or distance[-1] < 55.0:
      return 0.0, 0.0
    dx = np.diff(pos_x)
    dy = np.diff(pos_y)
    seg_len = np.hypot(dx, dy)
    seg_d = 0.5 * (distance[:-1] + distance[1:])
    valid = seg_len > 0.5
    if int(np.sum(valid)) < 4:
      return 0.0, 0.0
    psi = np.unwrap(np.arctan2(dy[valid], dx[valid]))
    sd = seg_d[valid]
    d0 = max(float(sd[0]), 25.0)
    d_end = min(float(sd[-1]), 125.0)
    if d_end - d0 < 30.0:
      return 0.0, 0.0
    psi0 = float(np.interp(d0, sd, psi))
    mask = (sd >= 35.0) & (sd <= 125.0)
    if not np.any(mask):
      return 0.0, 0.0
    diffs = psi[mask] - psi0
    idx_max = int(np.argmax(np.abs(diffs)))
    return math.degrees(abs(float(diffs[idx_max]))), float(sd[mask][idx_max])

  @staticmethod
  def _downhill_drop_m(pos_z, distance) -> float:
    """Vertical change dz from ~15m to ~65m ahead. Negative = downhill."""
    if len(distance) < 6 or distance[-1] < 45.0:
      return 0.0
    z_near = float(np.interp(min(15.0, distance[-1] * 0.3), distance, pos_z))
    z_far = float(np.interp(min(65.0, distance[-1]), distance, pos_z))
    return z_far - z_near

  def _clear_precoast_and_rotary_hold(self):
    self.far_sweep_s = 0.0
    self.far_sweep_active_s = 0.0
    self.far_sweep_cap = NO_LIMIT_KPH
    self.ramp_coast_s = 0.0
    self.ramp_coast_cap = NO_LIMIT_KPH
    self.rotary_latched = False
    self.rotary_hold_s = 0.0

  def update_from_messages(self, CS, model, now: float, *, model_time=None,
                           sensitivity: float = 1.0, lower_limit_kph: float = 30.0):
    """Convenience entrypoint for CarrotMan using live CarState + ModelDataV2."""
    if CS is None or model is None:
      return self.update(
        now=now, model_time=model_time,
        pos_x=None, pos_y=None, pos_z=None, vel_x=None, yaw_z=None,
        v_ego=0.0, sensitivity=sensitivity, lower_limit_kph=lower_limit_kph,
      )
    probs = getattr(model, "laneLineProbs", None)
    o_l = float(probs[0]) if probs is not None and len(probs) >= 4 and math.isfinite(float(probs[0])) else 0.5
    o_r = float(probs[3]) if probs is not None and len(probs) >= 4 and math.isfinite(float(probs[3])) else 0.5
    meta = getattr(model, "meta", None)
    lc_raw = getattr(meta, "laneChangeState", 0) if meta is not None else 0
    lc_active = str(lc_raw) not in ("0", "off", "LaneChangeState.off")
    fork_cd = bool(getattr(CS, "rmtaForkCountdownActive", False)) or bool(getattr(CS, "rmtaForkNearActive", False))
    return self.update(
      now=now,
      model_time=model_time,
      pos_x=getattr(getattr(model, "position", None), "x", None),
      pos_y=getattr(getattr(model, "position", None), "y", None),
      pos_z=getattr(getattr(model, "position", None), "z", None),
      vel_x=getattr(getattr(model, "velocity", None), "x", None),
      yaw_z=getattr(getattr(model, "orientationRate", None), "z", None),
      v_ego=float(getattr(CS, "vEgo", 0.0)),
      a_ego=float(getattr(CS, "aEgo", 0.0)),
      speed_ratio=float(getattr(CS, "vCluRatio", 1.0)),
      sensitivity=float(sensitivity),
      lower_limit_kph=float(lower_limit_kph),
      gas_pressed=bool(getattr(CS, "gasPressed", False)),
      brake_pressed=bool(getattr(CS, "brakePressed", False)),
      blinker_on=bool(getattr(CS, "leftBlinker", False) or getattr(CS, "rightBlinker", False)),
      lane_change_active=lc_active,
      steering_angle_deg=float(getattr(CS, "steeringAngleDeg", 0.0)),
      link_class=int(getattr(CS, "rmtaLinkClass", 0)),
      tunnel_hold=bool(getattr(CS, "rmtaTunnelHold", False)),
      navi_toll=bool(getattr(CS, "rmtaNaviToll", False)),
      fork_cd_active=fork_cd,
      left_lane_line=int(getattr(CS, "leftLaneLine", 0)),
      right_lane_line=int(getattr(CS, "rightLaneLine", 0)),
      outer_left_prob=o_l,
      outer_right_prob=o_r,
    )

  def update(
    self,
    *,
    now: float,
    model_time=None,
    pos_x, pos_y, pos_z, vel_x, yaw_z,
    v_ego: float,
    a_ego: float = 0.0,
    speed_ratio: float = 1.0,
    sensitivity: float = 1.0,
    lower_limit_kph: float = 30.0,
    gas_pressed: bool = False,
    brake_pressed: bool = False,
    blinker_on: bool = False,
    lane_change_active: bool = False,
    steering_angle_deg: float = 0.0,
    link_class: int = 0,
    tunnel_hold: bool = False,
    navi_toll: bool = False,
    fork_cd_active: bool = False,
    left_lane_line: int = 0,
    right_lane_line: int = 0,
    outer_left_prob: float = 0.5,
    outer_right_prob: float = 0.5,
  ) -> tuple[float, bool]:
    """Return (desired_cap_cluster_kph, sharp_curve_shm_active)."""
    if not math.isfinite(now):
      return NO_LIMIT_KPH, False
    dt = 0.0 if self.last_time is None else max(0.0, min(now - self.last_time, 0.2))
    self.last_time = now

    if not all(math.isfinite(v) for v in (v_ego, a_ego, speed_ratio, sensitivity, lower_limit_kph, steering_angle_deg)):
      self.last_sharp_shm = False
      return NO_LIMIT_KPH, False
    if sensitivity <= 0.0 or v_ego < 0.0:
      self.last_sharp_shm = False
      return NO_LIMIT_KPH, False

    ratio = speed_ratio if 0.5 < speed_ratio <= 1.2 else 1.0
    v_clu_kph = max(0.0, v_ego * 3.6 / ratio)
    v_phys_kph = max(0.0, v_ego * 3.6)

    # Track 15s post-fork window after falling edge of fork countdown
    if self.prev_fork_cd and not fork_cd_active:
      self.post_fork_until = now + POST_FORK_WINDOW_S
    self.prev_fork_cd = bool(fork_cd_active)
    if link_class == 1 and not fork_cd_active and now > self.post_fork_until:
      self.post_fork_until = -1.0
    post_fork_window = (now <= self.post_fork_until)

    # Schmitt low-speed hysteresis (enter >= 32 kph, stay active down to 15 kph)
    if self.active:
      if v_clu_kph < ACTIVE_EXIT_KPH:
        self.active = False
    else:
      if v_clu_kph >= ACTIVE_ENTER_KPH:
        self.active = True

    if not self.active:
      self.speed = NO_LIMIT_KPH
      self.geometry.clear()
      self.release_since = None
      self.spike_confirm_s = 0.0
      self.tight_rotary_s = 0.0
      self._clear_precoast_and_rotary_hold()
      self.last_min_r = 9999.0
      self.last_layer = "low_speed_idle"
      self.last_sharp_shm = False
      return NO_LIMIT_KPH, False

    pedal_override = bool(gas_pressed or brake_pressed)
    if pedal_override:
      # Clear L1/L2 pre-coast and rotary steering hold immediately on driver pedal input,
      # while keeping live Layer 3 geometry updated so carrot_serv._apply_speed_source_gas_floor
      # can latch native "gas" floor during curves and release immediately on straights.
      self._clear_precoast_and_rotary_hold()

    geom_valid = (
      pos_x is not None and pos_y is not None and pos_z is not None
      and vel_x is not None and yaw_z is not None
      and len(pos_x) == _IDX_N and len(pos_y) == _IDX_N and len(pos_z) == _IDX_N
      and len(vel_x) == _IDX_N and len(yaw_z) == _IDX_N
    )

    new_model_frame = True
    if geom_valid:
      stamp = now if (model_time is None or model_time <= 0) else model_time
      if self.last_model_time is not None and stamp <= self.last_model_time:
        new_model_frame = False
      else:
        self.last_model_time = stamp

    l3_approach = NO_LIMIT_KPH
    min_r_valid = 9999.0
    far_sweep_deg = 0.0
    eff_lower_limit = float(lower_limit_kph)
    rotary_confirmed = False

    if geom_valid:
      px_all = _as_float_array(pos_x)
      py_all = _as_float_array(pos_y)
      pz_all = _as_float_array(pos_z)
      if np.all(np.isfinite(px_all)) and np.all(np.isfinite(py_all)) and np.all(np.isfinite(pz_all)):
        dist_all = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(np.vstack([px_all, py_all, pz_all]), axis=1), axis=0))]
        far_sweep_deg, _ = self._far_heading_sweep_deg(px_all, py_all, dist_all)

        end = int(np.searchsorted(_T_IDXS, MAX_MODEL_TIME, side="right"))
        distance = dist_all[:end]
        pz = pz_all[:end]
        vx = _as_float_array(vel_x)[:end]
        wz = _as_float_array(yaw_z)[:end]

        max_distance = min(MAX_PREVIEW_DISTANCE, max(35.0, v_ego * MAX_MODEL_TIME))
        valid = np.isfinite(vx) & np.isfinite(wz) & (vx >= MIN_MODEL_SPEED)
        curvature = np.divide(wz, vx, out=np.zeros_like(wz), where=valid)

        # Speed-dependent outlier floor (protects small roundabouts R=12..18m at low speed)
        if v_phys_kph >= 65.0:
          r_outlier_floor = 22.0
        elif v_phys_kph >= 40.0:
          r_outlier_floor = 14.0
        else:
          r_outlier_floor = 8.0

        dz_m = self._downhill_drop_m(pz, distance)
        sens_scale = 1.0 / float(np.clip(sensitivity, 0.5, 3.0))

        # Check 0.15s confirmation before opening small-rotary linear taper floor
        min_r_raw_tight = 9999.0
        for i in range(len(distance)):
          start = min(max(i - 1, 0), len(distance) - 3)
          nb = slice(start, start + 3)
          if distance[i] > max_distance or not np.all(valid[nb]):
            continue
          if distance[start + 2] - distance[start] < 0.05:
            continue
          c_val = abs(float(np.median(curvature[nb])))
          if c_val >= 1e-6:
            rm = 1.0 / c_val
            if rm >= r_outlier_floor and rm < min_r_raw_tight:
              min_r_raw_tight = rm

        rotary_allowed = (lower_limit_kph <= 30.0)
        if rotary_allowed and min_r_raw_tight <= ROTARY_TAPER_MAX_R:
          if new_model_frame:
            self.tight_rotary_s += dt if dt > 0.0 else 0.05
        else:
          self.tight_rotary_s = 0.0
        rotary_confirmed = rotary_allowed and (self.tight_rotary_s >= ROTARY_CONFIRM_S)

        found_node = False
        best_app_no_spike = NO_LIMIT_KPH
        best_app_all = NO_LIMIT_KPH
        min_r_all = 9999.0
        min_r_no_spike = 9999.0

        for i in range(len(distance)):
          start = min(max(i - 1, 0), len(distance) - 3)
          nb = slice(start, start + 3)
          if distance[i] > max_distance or not np.all(valid[nb]):
            continue
          if distance[start + 2] - distance[start] < 0.05:
            continue
          found_node = True
          curve = abs(float(np.median(curvature[nb])))
          if curve < 1e-6:
            continue
          r_m = 1.0 / curve
          if r_m < r_outlier_floor:
            continue

          # Veteran Balanced curve-radius-dependent lateral budget & approach decel
          if r_m <= 30.0:
            base_lat = 1.65
            base_dec = 0.90
          elif r_m <= 60.0:
            a_r = (r_m - 30.0) / 30.0
            base_lat = 1.65 + a_r * 0.03
            base_dec = 0.90 - a_r * 0.25
          elif r_m <= 105.0:
            base_lat = 1.68
            base_dec = 0.65
          elif r_m >= 220.0:
            base_lat = 1.90
            base_dec = 0.90
          else:
            alpha = (r_m - 105.0) / (220.0 - 105.0)
            base_lat = 1.68 + alpha * (1.90 - 1.68)
            base_dec = 0.65 + alpha * (0.90 - 0.65)

          # Downhill tight-curve safety margin (up to -0.18 m/s^2 for steep drops)
          if r_m <= 135.0 and dz_m <= -0.8:
            dh_blend = min(1.0, (-dz_m - 0.8) / 0.6)
            base_lat -= dh_blend * 0.18
            base_dec = max(0.45, base_dec - dh_blend * 0.20)

          # Tunnel glare guard: ignore distant mild vision bends in tunnel
          if tunnel_hold and distance[i] > 45.0 and r_m > 120.0:
            continue

          # Zero-cliff linear taper floor for confirmed small roundabouts/hairpins
          if rotary_confirmed and r_m < ROTARY_TAPER_MAX_R:
            t_rot = max(0.0, min(1.0, (r_m - ROTARY_TAPER_MIN_R) / (ROTARY_TAPER_MAX_R - ROTARY_TAPER_MIN_R)))
            node_floor_kph = ROTARY_FLOOR_KPH + t_rot * (lower_limit_kph - ROTARY_FLOOR_KPH)
          else:
            node_floor_kph = lower_limit_kph
          floor_ms = max(5.0, node_floor_kph) * ratio / 3.6

          lat_budget = base_lat * sens_scale
          resp_t = RESP_TIME_BASE + (max(0.0, a_ego) + base_dec) / (2.0 * 0.80)
          resp_d = v_ego * resp_t
          curve_ms = max(floor_ms, math.sqrt(lat_budget / curve))
          brake_d = max(0.0, float(distance[i]) - resp_d)
          app_ms = math.sqrt(curve_ms ** 2 + 2.0 * base_dec * brake_d)
          app_kph = min(NO_LIMIT_KPH, app_ms * 3.6 / ratio)

          if app_kph < best_app_all:
            best_app_all = app_kph
          if r_m < min_r_all:
            min_r_all = r_m

          if not (v_phys_kph >= 65.0 and r_m < 40.0):
            if app_kph < best_app_no_spike:
              best_app_no_spike = app_kph
            if r_m < min_r_no_spike:
              min_r_no_spike = r_m

        if found_node:
          if v_phys_kph >= 65.0 and min_r_all < 40.0:
            if new_model_frame:
              self.spike_confirm_s += dt if dt > 0.0 else 0.05
            if self.spike_confirm_s >= 0.15:
              l3_approach = best_app_all
              min_r_valid = min_r_all
            else:
              l3_approach = best_app_no_spike
              min_r_valid = min_r_no_spike
          else:
            self.spike_confirm_s = 0.0
            l3_approach = best_app_all
            min_r_valid = min_r_all

        if rotary_confirmed and min_r_valid < ROTARY_TAPER_MAX_R:
          t_rot = max(0.0, min(1.0, (min_r_valid - ROTARY_TAPER_MIN_R) / (ROTARY_TAPER_MAX_R - ROTARY_TAPER_MIN_R)))
          eff_lower_limit = ROTARY_FLOOR_KPH + t_rot * (lower_limit_kph - ROTARY_FLOOR_KPH)

        if min_r_valid > 450.0:
          l3_approach = NO_LIMIT_KPH

        # Steering-angle rotary release-hold (prevents mid-roundabout surge on brief lane/path dropout)
        abs_steer = abs(steering_angle_deg)
        if not pedal_override and (min_r_valid <= ROTARY_TAPER_MAX_R or rotary_confirmed) and self.speed < 45.0:
          self.rotary_latched = True
          self.rotary_hold_s = 0.0

        rotary_hold_active = False
        if self.rotary_latched:
          if pedal_override or abs_steer < ROTARY_STEER_HOLD_OFF_DEG:
            self.rotary_latched = False
            self.rotary_hold_s = 0.0
          elif abs_steer >= ROTARY_STEER_HOLD_ON_DEG:
            if min_r_valid <= ROTARY_TAPER_MAX_R:
              self.rotary_hold_s = 0.0
            else:
              self.rotary_hold_s += dt
            if self.rotary_hold_s <= ROTARY_STEER_HOLD_MAX_S:
              rotary_hold_active = True
              if lower_limit_kph <= 30.0:
                eff_lower_limit = min(eff_lower_limit, max(ROTARY_FLOOR_KPH, self.speed))
            else:
              # 8s straight-vision safety timeout against steering sensor drift
              self.rotary_latched = False
              self.rotary_hold_s = 0.0

        if pedal_override:
          # Track live geometry immediately (zero 1-frame stale ghost on straight lift-off,
          # while keeping source=="rmta_curve" alive in curves for native gas_override_speed latch)
          self.speed = l3_approach
          self.geometry.clear()
          self.release_since = None
        elif new_model_frame:
          if self.geometry and (now < self.geometry[-1][0] or now - self.geometry[-1][0] > GEOMETRY_MIN_SPAN):
            self.geometry.clear()
          self.geometry.append((now, l3_approach))
          while self.geometry and now - self.geometry[0][0] > GEOMETRY_RELEASE_WINDOW + 1e-9:
            self.geometry.popleft()
          confirmed = len(self.geometry) >= 3 and now - self.geometry[0][0] >= GEOMETRY_MIN_SPAN - 1e-9
          if l3_approach <= self.speed:
            self.speed = l3_approach
          elif rotary_hold_active:
            # Hold current low rotary ceiling while wheel is still sharply turned (>= 45 deg)
            pass
          elif confirmed:
            self.speed = min(v for _, v in self.geometry)
          self.release_since = None
        elif l3_approach < self.speed:
          self.speed = l3_approach
          self.geometry.clear()
      else:
        geom_valid = False
        rotary_hold_active = False
    else:
      rotary_hold_active = False

    if not geom_valid:
      self.geometry.clear()
      if self.release_since is None:
        self.release_since = now
      if now - self.release_since >= RELEASE_HOLD:
        self.speed = min(NO_LIMIT_KPH, self.speed + RELEASE_RATE_KPH * dt)

    # Layer 2: Far Heading Sweep Early Preparation + Anti-Surge
    l2_env_ok = (not pedal_override) and (not blinker_on) and (not lane_change_active) and (not tunnel_hold) and (not navi_toll)
    if geom_valid and l2_env_ok and far_sweep_deg >= FAR_SWEEP_ENTER_DEG and v_clu_kph >= 40.0:
      if new_model_frame:
        self.far_sweep_s += dt if dt > 0.0 else 0.05
    else:
      if far_sweep_deg < FAR_SWEEP_EXIT_DEG or not l2_env_ok:
        self.far_sweep_s = 0.0
        self.far_sweep_active_s = 0.0
        self.far_sweep_cap = NO_LIMIT_KPH

    l2_active = False
    if self.far_sweep_s >= FAR_SWEEP_CONFIRM_S:
      if min_r_valid <= 220.0:
        self.far_sweep_active_s = 0.0
      else:
        self.far_sweep_active_s += dt
      if self.far_sweep_active_s <= PRECOAST_TIMEOUT_S:
        l2_active = True
        sev = min(1.0, max(0.0, (far_sweep_deg - FAR_SWEEP_ENTER_DEG) / 13.0))
        l2_target = max(lower_limit_kph, 62.0 - 10.0 * sev)
        if self.far_sweep_cap >= NO_LIMIT_KPH - 1.0:
          self.far_sweep_cap = v_clu_kph
        if self.far_sweep_cap > l2_target:
          self.far_sweep_cap = max(l2_target, self.far_sweep_cap - PRECOAST_SLEW_DOWN_KPH_S * dt)
        else:
          self.far_sweep_cap = min(self.far_sweep_cap, v_clu_kph)
      else:
        self.far_sweep_cap = min(NO_LIMIT_KPH, self.far_sweep_cap + PRECOAST_SLEW_UP_KPH_S * dt)
        if self.far_sweep_cap >= v_clu_kph + 3.0:
          self.far_sweep_cap = NO_LIMIT_KPH
    else:
      self.far_sweep_cap = NO_LIMIT_KPH

    # Layer 1: 1-Lane Ramp / Post-Fork Connector Early Coast
    strict_1lane = (
      self._is_strict_solid_lane(left_lane_line)
      and self._is_strict_solid_lane(right_lane_line)
      and outer_left_prob < 0.25
      and outer_right_prob < 0.25
    )
    ramp_1lane_ok = strict_1lane or (link_class == 2 and outer_left_prob < 0.25 and outer_right_prob < 0.25)
    l1_context = (link_class == 2) or post_fork_window
    l1_env_ok = l2_env_ok and l1_context and ramp_1lane_ok and v_clu_kph >= RAMP_COAST_TARGET_KPH

    l1_active = False
    if l1_env_ok:
      if min_r_valid <= 220.0 or far_sweep_deg >= 18.0:
        self.ramp_coast_s = 0.0
      else:
        self.ramp_coast_s += dt
      if self.ramp_coast_s <= PRECOAST_TIMEOUT_S:
        l1_active = True
        l1_target = max(lower_limit_kph, RAMP_COAST_TARGET_KPH)
        if self.ramp_coast_cap >= NO_LIMIT_KPH - 1.0:
          self.ramp_coast_cap = v_clu_kph
        self.ramp_coast_cap = max(l1_target, self.ramp_coast_cap - PRECOAST_SLEW_DOWN_KPH_S * dt)
      else:
        self.ramp_coast_cap = min(NO_LIMIT_KPH, self.ramp_coast_cap + PRECOAST_SLEW_UP_KPH_S * dt)
        if self.ramp_coast_cap >= v_clu_kph + 3.0:
          self.ramp_coast_cap = NO_LIMIT_KPH
    else:
      if self.ramp_coast_cap < NO_LIMIT_KPH:
        self.ramp_coast_cap = min(NO_LIMIT_KPH, self.ramp_coast_cap + PRECOAST_SLEW_UP_KPH_S * dt)
        if self.ramp_coast_cap >= v_clu_kph + 3.0:
          self.ramp_coast_cap = NO_LIMIT_KPH
      self.ramp_coast_s = 0.0

    # Combine 3 layers
    candidates = [(self.speed, "L3_curve")]
    if l2_active or self.far_sweep_cap < NO_LIMIT_KPH:
      candidates.append((self.far_sweep_cap, "L2_sweep"))
    if l1_active or self.ramp_coast_cap < NO_LIMIT_KPH:
      candidates.append((self.ramp_coast_cap, "L1_ramp"))

    out_cap, win_layer = min(candidates, key=lambda x: x[0])

    if brake_pressed:
      # Never emit an active cap during driver braking
      out_cap = NO_LIMIT_KPH
      win_layer = "brake_yield"
    elif (out_cap >= NO_LIMIT_KPH - 0.5
          or (min_r_valid > 350.0 and out_cap >= v_clu_kph + 18.0 and not l2_active and not l1_active and not rotary_hold_active)):
      out_cap = NO_LIMIT_KPH
      win_layer = "none"
    else:
      out_cap = max(out_cap, eff_lower_limit)

    sharp_shm = (
      (not pedal_override)
      and out_cap < NO_LIMIT_KPH - 0.5
      and (
        (min_r_valid <= 150.0 and out_cap < v_clu_kph + 2.0)
        or l2_active
        or l1_active
        or rotary_hold_active
        or (min_r_valid <= 260.0 and out_cap < v_clu_kph - 3.5)
      )
    )
    self.last_min_r = min_r_valid
    self.last_layer = win_layer
    self.last_sharp_shm = sharp_shm
    return out_cap, sharp_shm
