#!/usr/bin/env python3
"""NOA v2.2 + Addendum v2.2.1 Layer 4 C4 Bridge, Safety Veto, Watchdog & Step 1 10-Min CSV Logger.

Sign Convention Lock (§0.1):
  ALL lateral coordinates y inside this module strictly follow:
    LEFT = Positive (+), RIGHT = Negative (-).

Step 1 Execution Lock (§0.6):
  Default noa_config.json keeps actuation_enabled=false and use_noa_longitudinal=false.
  In Step 1 this process runs as a standalone 20Hz read-only UDP bridge + 10-min CSV logger
  with ZERO edits to longitudinal_planner, controlsd, overtake_v2, overtake_boost, or steering_touch.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
import math
import os
import secrets
import signal
import socket
import struct
import time
from typing import Any, Callable, Sequence

from openpilot.selfdrive.carrot.branch_adapter import (
  BranchSensorSnapshot,
  K8BranchAdapter,
  normalize_model_y,
)

# Immutable safety constants (NOA_V2_2_SPEC_LOCK.md §4.5, §5.1, §5.3, Addendum v2.2.1)
WALL_MIN_LEFT_M = 3.3
WALL_MIN_RIGHT_M = 3.1
SHOULDER_EDGE_STD_MAX_M = 0.85
SHOULDER_OUTER_PROB_MAX = 0.35
BSM_LCA_DEBOUNCE_FRAMES = 2  # 2 frames = 100ms at 20Hz (§5.3.3)
PHANTOM_BRAKE_DROP_KPH = 25.0
WATCHDOG_SUA_HOLD_S = 2.0
WATCHDOG_SUA_MAX_RAMP_KPH_S = 3.0
RECOVERY_LC_COOLDOWN_S = 2.0
ENVELOPE_HORIZON_M = 450.0
PLAN_DECEL_FLAT_MPS2 = 1.0
PLAN_DECEL_MIN_MPS2 = 0.70
GRAVITY_MPS2 = 9.81
OEM_WHITE_DASHED_CODE = 10
DEFAULT_UDP_PORT = 7701
DEFAULT_LOG_DIR = "/data/media/0/noa_logs"
MAX_CSV_LOG_BYTES = 50 * 1024 * 1024  # 50 MB hard cap per session (prevents /data fill)


def _finite(val: Any, default: float = 0.0) -> float:
  try:
    f = float(val)
    return f if math.isfinite(f) else default
  except (TypeError, ValueError):
    return default


@dataclass
class NoaConfig:
  actuation_enabled: bool = False
  use_noa_longitudinal: bool = False
  conf_enter: float = 0.85
  conf_cancel: float = 0.78
  speed_lc_enter_kph: float = 35.0
  speed_lc_cancel_kph: float = 25.0
  pre_blinker_sec: float = 2.5
  taper_pre_blinker_sec: float = 1.4
  taper_pre_blinker_dist_m: float = 65.0
  bsm_yield_max_sec: float = 3.5
  bsm_clear_settle_sec: float = 0.8
  inter_lc_dwell_sec: float = 2.0
  kinematic_d0_m: float = 6.0
  kinematic_a_comf_mps2: float = 2.0
  a_lat_main_mps2: float = 1.7
  a_lat_ramp_mps2: float = 2.15
  long_lag_sec: float = 1.0
  max_v_decel_kph_per_s: float = 4.3
  max_v_accel_kph_per_s: float = 5.0
  watchdog_soft_ms: int = 300
  watchdog_hard_ms: int = 600

  @classmethod
  def from_dict(cls, data: dict[str, Any]) -> NoaConfig:
    defaults = cls()
    kwargs = {}
    for field_name in cls.__dataclass_fields__:
      if field_name in data:
        kwargs[field_name] = data[field_name]
      else:
        kwargs[field_name] = getattr(defaults, field_name)
    return cls(**kwargs)

  @classmethod
  def load(cls, path: str | None = None) -> NoaConfig:
    cfg_path = path or os.path.join(os.path.dirname(os.path.abspath(__file__)), "noa_config.json")
    try:
      with open(cfg_path, encoding="utf-8") as f:
        return cls.from_dict(json.load(f))
    except Exception:
      return cls()


# ============================================================================
# Pure Safety / Kinematic Math Functions (Tested by Locked Unit Tests)
# ============================================================================

def frenet_y_path(
  d_rel: float,
  y_rel: float,
  y_model_path_fn: Callable[[float], float] | None = None,
  kappa: float = 0.0,
) -> float:
  """Compute Frenet lateral offset y_path(d_rel) = y_rel - y_model_path(d_rel).

  Sign convention: LEFT +, RIGHT -.
  - Right curve of radius R -> kappa = -1/R -> y_model_path(d) = -0.5 * d^2 / R < 0.
  - Left curve of radius R  -> kappa = +1/R -> y_model_path(d) = +0.5 * d^2 / R > 0.
  """
  d = _finite(d_rel, 0.0)
  y = _finite(y_rel, 0.0)
  if y_model_path_fn is not None:
    y_model = _finite(y_model_path_fn(d), 0.0)
  else:
    y_model = 0.5 * _finite(kappa, 0.0) * d * d
  return y - y_model


def classify_frenet_lane(y_path: float, lane_w_m: float = 3.5) -> str:
  """Classify track relative to ego path in Left(+) / Right(-) coordinates."""
  w = max(2.5, min(5.0, _finite(lane_w_m, 3.5)))
  y = _finite(y_path, 0.0)
  half_w = 0.5 * w
  if -half_w <= y <= half_w:
    return "EGO"
  if half_w < y <= 1.5 * w:
    return "LEFT"
  if -1.5 * w <= y < -half_w:
    return "RIGHT"
  return "FAR_LEFT" if y > 0.0 else "FAR_RIGHT"


def compute_shoulder_threshold_m(w_lane: float, w_sh: float) -> float:
  """Symmetric upper/lower-clamped shoulder veto threshold (§5.3.2 & Addendum v2.2.1).

  T_sh(s) = min(0.5 * w_lane + w_sh + 0.5, 1.5 * w_lane - 0.25)
  """
  wl = max(2.5, min(5.0, _finite(w_lane, 3.5)))
  ws = max(0.0, min(6.0, _finite(w_sh, 1.0)))
  return min(0.5 * wl + ws + 0.5, 1.5 * wl - 0.25)


def is_oem_lane_code_allowed_for_lc(oem_code: int) -> bool:
  """26MY K8 0x1B5/0x362 lane code invariant: ONLY verified white dashed (10) allowed."""
  return int(oem_code) == OEM_WHITE_DASHED_CODE


def is_left_bus_lane_exit_allowed(bus_lane_mask: bool, in_m_valid: bool, allow_cross_l: bool) -> bool:
  """Addendum v2.2.1 #3: allow entering left bus-lane ONLY when in M_valid and allow_cross_L==True."""
  if not bus_lane_mask:
    return True
  return bool(in_m_valid and allow_cross_l)


def compute_decel_envelope_v_req_kph(
  s_ego: float,
  v_ego_kph: float,
  profile_points: Sequence[dict[str, float]],
  *,
  tau_lag: float = 1.0,
  a_lat_main: float = 1.7,
  a_lat_ramp: float = 2.15,
) -> float:
  """450m forward reverse deceleration envelope with 1.0s lag & downhill grade compensation (§4.5).

  Units: s_ego / s_m in meters, v_ego_kph / return in km/h, grade in dimensionless rise/run (negative = downhill).
  """
  v_ego_ms = max(0.0, _finite(v_ego_kph, 0.0) / 3.6)
  v_req_ms = max(v_ego_ms, 250.0 / 3.6)
  lag_dist = v_ego_ms * max(0.0, _finite(tau_lag, 1.0))

  for pt in profile_points:
    s_i = _finite(pt.get("s_m", 0.0), 0.0)
    ds = s_i - _finite(s_ego, 0.0)
    if ds < 0.0 or ds > ENVELOPE_HORIZON_M:
      continue
    if "v_cap_kph" in pt:
      v_cap_ms = max(0.0, _finite(pt["v_cap_kph"], 250.0) / 3.6)
    else:
      v_lim_ms = max(0.0, _finite(pt.get("speed_limit_kph", 250.0), 250.0) / 3.6)
      kappa = abs(_finite(pt.get("curvature_inv_m", 0.0), 0.0))
      if kappa > 1e-6:
        # Linear interpolation between ramp (<= 15 m/s) and mainline (>= 25 m/s) lateral accel
        alpha = max(0.0, min(1.0, (v_ego_ms - 15.0) / 10.0))
        a_lat = a_lat_ramp + alpha * (a_lat_main - a_lat_ramp)
        v_curv_ms = math.sqrt(max(0.1, a_lat) / kappa)
        v_cap_ms = min(v_lim_ms, v_curv_ms)
      else:
        v_cap_ms = v_lim_ms

    grade = _finite(pt.get("grade", 0.0), 0.0)
    a_plan = max(PLAN_DECEL_MIN_MPS2, PLAN_DECEL_FLAT_MPS2 + GRAVITY_MPS2 * min(0.0, grade))
    d_eff = max(0.0, ds - lag_dist)
    cand_ms = math.sqrt(max(0.0, v_cap_ms * v_cap_ms + 2.0 * a_plan * d_eff))
    if cand_ms < v_req_ms:
      v_req_ms = cand_ms

  return v_req_ms * 3.6


def apply_v_slew_rate(
  prev_v_kph: float,
  target_v_kph: float,
  *,
  dt_s: float,
  max_decel_kph_s: float = 4.3,
  max_accel_kph_s: float = 5.0,
) -> float:
  """Slew-rate limiter for target velocity (km/h)."""
  prev = _finite(prev_v_kph, 0.0)
  tgt = _finite(target_v_kph, prev)
  dt = max(0.0, min(0.5, _finite(dt_s, 0.05)))
  max_drop = max(0.0, _finite(max_decel_kph_s, 4.3)) * dt
  max_rise = max(0.0, _finite(max_accel_kph_s, 5.0)) * dt
  if tgt < prev:
    return max(tgt, prev - max_drop)
  return min(tgt, prev + max_rise)


@dataclass
class VetoDecision:
  vetoed: bool = False
  reason: str = "ok"


def evaluate_hard_veto(
  *,
  lc_dir: str,
  is_taper_full: bool,
  taper_side: str,
  lane_w_m: float,
  sh_l_m: float,
  sh_r_m: float,
  edge_dist_l: float,
  edge_dist_r: float,
  edge_std_l: float,
  edge_std_r: float,
  wall_dist_l: float,
  wall_dist_r: float,
  lane_prob: Sequence[float],
  bsm_l_debounced: bool = False,
  bsm_r_debounced: bool = False,
  lca_l_debounced: bool = False,
  lca_r_debounced: bool = False,
  oem_lane_code_l: int | None = None,
  oem_lane_code_r: int | None = None,
) -> VetoDecision:
  """Layer 4 C4 Independent Hard Veto (§5.3 + Addendum v2.2.1 symmetric left/right)."""
  direction = str(lc_dir or "NONE").upper()
  t_side = str(taper_side or "NONE").upper()
  probs = [float(p) for p in lane_prob] if len(lane_prob) >= 4 else [0.0, 0.0, 0.0, 0.0]

  if direction not in ("LEFT", "RIGHT"):
    return VetoDecision(False, "ok")

  if direction == "LEFT":
    # 1. Curve-corrected physical wall cut (§5.3.1) — ALWAYS active regardless of taper_side
    if _finite(wall_dist_l, 0.0) < WALL_MIN_LEFT_M:
      return VetoDecision(True, "wall_l")
    # 2. Symmetric left shoulder veto (Addendum v2.2.1 #1 & #2)
    taper_relaxes_left = bool(is_taper_full and t_side == "LEFT")
    if not taper_relaxes_left:
      t_sh_l = compute_shoulder_threshold_m(lane_w_m, sh_l_m)
      if (
        _finite(edge_dist_l, 0.0) < t_sh_l
        and _finite(edge_std_l, 9.9) < SHOULDER_EDGE_STD_MAX_M
        and probs[0] < SHOULDER_OUTER_PROB_MAX
      ):
        return VetoDecision(True, "shoulder_l")
    # 3. Raw CAN BSM / LCA debounced veto (§5.3.3)
    if bsm_l_debounced or lca_l_debounced:
      return VetoDecision(True, "bsm_lca_l")
    # 4. 26MY K8 OEM camera lane code veto (0x1B5/0x362: allow ONLY white dashed == 10)
    if oem_lane_code_l is not None and not is_oem_lane_code_allowed_for_lc(oem_lane_code_l):
      return VetoDecision(True, f"oem_lane_l_{int(oem_lane_code_l)}")
  else:
    # 1. Curve-corrected physical wall cut (§5.3.1) — ALWAYS active regardless of taper_side
    if _finite(wall_dist_r, 0.0) < WALL_MIN_RIGHT_M:
      return VetoDecision(True, "wall_r")
    # 2. Right shoulder veto (§5.3.2 & Addendum v2.2.1 #2)
    taper_relaxes_right = bool(is_taper_full and t_side == "RIGHT")
    if not taper_relaxes_right:
      t_sh_r = compute_shoulder_threshold_m(lane_w_m, sh_r_m)
      if (
        _finite(edge_dist_r, 0.0) < t_sh_r
        and _finite(edge_std_r, 9.9) < SHOULDER_EDGE_STD_MAX_M
        and probs[3] < SHOULDER_OUTER_PROB_MAX
      ):
        return VetoDecision(True, "shoulder_r")
    # 3. Raw CAN BSM / LCA debounced veto (§5.3.3)
    if bsm_r_debounced or lca_r_debounced:
      return VetoDecision(True, "bsm_lca_r")
    # 4. 26MY K8 OEM camera lane code veto (0x1B5/0x362: allow ONLY white dashed == 10)
    if oem_lane_code_r is not None and not is_oem_lane_code_allowed_for_lc(oem_lane_code_r):
      return VetoDecision(True, f"oem_lane_r_{int(oem_lane_code_r)}")

  return VetoDecision(False, "ok")


# ============================================================================
# 2-Stage Watchdog, Ramp SUA Guard & K8 HOD / LC No-Abort Controller
# ============================================================================

@dataclass
class SafetyStepOutput:
  mode: str = "PASSIVE"
  lc_dir: str = "NONE"
  effective_mode: str = "PASSIVE"
  noa_long_active: bool = False
  effective_noa_long_active: bool = False
  v_max_kph: float = 250.0
  watchdog_stage: str = "NO_LINK"
  veto_reason: str = "ok"
  abort_lane_change: bool = False
  lc_in_progress_protected: bool = False


class NoaSafetyController:
  """C4 Layer 4 safety arbiter implementing 2-stage watchdog, SUA guard, Hard Veto & HOD rules."""

  def __init__(self, config: NoaConfig) -> None:
    self.config = config
    self._last_rx_s: float | None = None
    self._last_rx_seq: int = -1
    self._last_cmd: dict[str, Any] | None = None
    self._last_step_s: float | None = None

    self._last_valid_v_max_kph: float | None = None
    self._sua_active: bool = False
    self._sua_start_s: float = 0.0
    self._sua_v_out_kph: float = 250.0
    self._recovery_cooldown_until_s: float = 0.0

    self._bsm_l_cnt: int = 0
    self._bsm_r_cnt: int = 0
    self._lca_l_cnt: int = 0
    self._lca_r_cnt: int = 0

  def on_app_packet(self, pkt: dict[str, Any], now_s: float) -> bool:
    """Ingest Android -> C4 packet. Rejects non-monotonic tx_seq (§5.1, §5.3.5)."""
    try:
      seq = int(pkt.get("tx_seq", -1))
    except (TypeError, ValueError):
      return False
    if seq <= self._last_rx_seq:
      return False

    was_hard_loss = self._sua_active
    self._last_rx_seq = seq
    self._last_rx_s = now_s
    if was_hard_loss:
      self._recovery_cooldown_until_s = max(self._recovery_cooldown_until_s, now_s + RECOVERY_LC_COOLDOWN_S)
      self._sua_active = False

    # §5.3.4 Phantom brake drop cut
    v_max_raw = _finite(pkt.get("v_max_kph", 250.0), 250.0)
    upcoming_curve = bool(pkt.get("upcoming_curve_500m", False))
    noa_long = bool(pkt.get("noa_long_active", False))
    if noa_long and self._last_valid_v_max_kph is not None:
      if (not upcoming_curve) and (self._last_valid_v_max_kph - v_max_raw >= PHANTOM_BRAKE_DROP_KPH):
        pkt = dict(pkt)
        pkt["noa_long_active"] = False
        pkt["v_max_kph"] = self._last_valid_v_max_kph
      else:
        self._last_valid_v_max_kph = v_max_raw
    elif noa_long:
      self._last_valid_v_max_kph = v_max_raw

    self._last_cmd = dict(pkt)
    return True

  def step(self, sensor: dict[str, Any], now_s: float) -> SafetyStepOutput:
    dt = 0.05 if self._last_step_s is None else max(0.0, min(0.5, now_s - self._last_step_s))
    self._last_step_s = now_s

    # Debounce raw CAN BSM / LCA (2 frames = 100ms at 20Hz)
    self._bsm_l_cnt = self._bsm_l_cnt + 1 if bool(sensor.get("bsm_l", False)) else 0
    self._bsm_r_cnt = self._bsm_r_cnt + 1 if bool(sensor.get("bsm_r", False)) else 0
    self._lca_l_cnt = self._lca_l_cnt + 1 if bool(sensor.get("lca_l", False)) else 0
    self._lca_r_cnt = self._lca_r_cnt + 1 if bool(sensor.get("lca_r", False)) else 0

    desire_state = str(sensor.get("desire_state", "OFF"))
    in_lc_starting = desire_state == "laneChangeStarting"
    gas_pressed = bool(sensor.get("gas_pressed", False))
    steer_pressed = bool(sensor.get("steer_pressed", False))
    driver_blinker = str(sensor.get("driver_blinker", "NONE")).upper()
    v_cruise_kph = _finite(sensor.get("v_cruise_kph", 110.0), 110.0)

    out = SafetyStepOutput(
      lc_in_progress_protected=in_lc_starting,
      abort_lane_change=False,  # §0.4 / §5.1: NEVER force abort of laneChangeStarting from app/watchdog
    )

    if self._last_rx_s is None or self._last_cmd is None:
      out.watchdog_stage = "NO_LINK"
      return out

    age_ms = (now_s - self._last_rx_s) * 1000.0
    soft_ms = float(self.config.watchdog_soft_ms)
    hard_ms = float(self.config.watchdog_hard_ms)

    cmd = self._last_cmd
    req_mode = str(cmd.get("mode", "PASSIVE")).upper()
    req_dir = str(cmd.get("lc_dir", "NONE")).upper()

    # 2-stage watchdog evaluation (§5.1)
    if age_ms > hard_ms:
      out.watchdog_stage = "HARD_FAILSAFE"
      # Cancel pre-blinker; NEVER abort if laneChangeStarting already entered!
      out.mode = "PASSIVE"
      out.lc_dir = "NONE"
      # Ramp SUA prevention: hold last_valid_v_max_kph for 2.0s, then ramp <= +3.0 km/h/s (gas releases)
      if gas_pressed or self._last_valid_v_max_kph is None:
        self._sua_active = False
        out.noa_long_active = False
        out.v_max_kph = v_cruise_kph
      else:
        if not self._sua_active:
          self._sua_active = True
          self._sua_start_s = now_s
          self._sua_v_out_kph = self._last_valid_v_max_kph
        elapsed_hold = now_s - self._sua_start_s
        if elapsed_hold < WATCHDOG_SUA_HOLD_S:
          out.v_max_kph = self._sua_v_out_kph
          out.noa_long_active = True
        else:
          ramp_dt = min(dt, max(0.0, elapsed_hold - WATCHDOG_SUA_HOLD_S))
          self._sua_v_out_kph = min(v_cruise_kph, self._sua_v_out_kph + WATCHDOG_SUA_MAX_RAMP_KPH_S * ramp_dt)
          out.v_max_kph = self._sua_v_out_kph
          out.noa_long_active = self._sua_v_out_kph < (v_cruise_kph - 1e-3)
      out.effective_mode = out.mode if self.config.actuation_enabled else "PASSIVE"
      out.effective_noa_long_active = out.noa_long_active if self.config.use_noa_longitudinal else False
      return out

    if age_ms > soft_ms:
      out.watchdog_stage = "SOFT_HOLD"
      # Stage 1 Soft Hold: freeze new EXEC_LC; keep PREPARE_BLINK if C4 sensors safe
      if req_mode == "EXEC_LC":
        req_mode = "PREPARE_BLINK"
    else:
      out.watchdog_stage = "OK"

    # K8 HOD rule (§5.2): hod_touched does NOT cancel! Only real steeringPressed or opposite lever cancels.
    opposite_lever = (
      (req_dir == "LEFT" and driver_blinker == "RIGHT")
      or (req_dir == "RIGHT" and driver_blinker == "LEFT")
    )
    if (steer_pressed or opposite_lever) and req_mode in ("PREPARE_BLINK", "EXEC_LC"):
      req_mode = "PASSIVE"
      req_dir = "NONE"

    # Post-recovery 2.0s LC cooldown (§5.1)
    if now_s < self._recovery_cooldown_until_s and req_mode in ("PREPARE_BLINK", "EXEC_LC"):
      req_mode = "INHIBIT_OVERTAKE"
      req_dir = "NONE"

    # Independent Hard Veto on PREPARE_BLINK / EXEC_LC (§5.3 + Addendum v2.2.1)
    if req_mode in ("PREPARE_BLINK", "EXEC_LC") and req_dir in ("LEFT", "RIGHT"):
      veto = evaluate_hard_veto(
        lc_dir=req_dir,
        is_taper_full=bool(cmd.get("is_taper_full", False)),
        taper_side=str(cmd.get("taper_side", "NONE")),
        lane_w_m=_finite(cmd.get("lane_w_m", 3.5), 3.5),
        sh_l_m=_finite(cmd.get("sh_l_m", 1.0), 1.0),
        sh_r_m=_finite(cmd.get("sh_r_m", 3.0), 3.0),
        edge_dist_l=_finite(sensor.get("edge_dist_l", 0.0), 0.0),
        edge_dist_r=_finite(sensor.get("edge_dist_r", 0.0), 0.0),
        edge_std_l=_finite(sensor.get("edge_std_l", 9.9), 9.9),
        edge_std_r=_finite(sensor.get("edge_std_r", 9.9), 9.9),
        wall_dist_l=_finite(sensor.get("wall_dist_l", sensor.get("edge_dist_l", 0.0)), 0.0),
        wall_dist_r=_finite(sensor.get("wall_dist_r", sensor.get("edge_dist_r", 0.0)), 0.0),
        lane_prob=sensor.get("lane_prob", (0.0, 0.0, 0.0, 0.0)),
        bsm_l_debounced=self._bsm_l_cnt >= BSM_LCA_DEBOUNCE_FRAMES,
        bsm_r_debounced=self._bsm_r_cnt >= BSM_LCA_DEBOUNCE_FRAMES,
        lca_l_debounced=self._lca_l_cnt >= BSM_LCA_DEBOUNCE_FRAMES,
        lca_r_debounced=self._lca_r_cnt >= BSM_LCA_DEBOUNCE_FRAMES,
        oem_lane_code_l=sensor.get("oem_lane_code_l"),
        oem_lane_code_r=sensor.get("oem_lane_code_r"),
      )
      if veto.vetoed:
        out.veto_reason = veto.reason
        if req_mode == "EXEC_LC":
          req_mode = "INHIBIT_OVERTAKE"
          req_dir = "NONE"

    out.mode = req_mode
    out.lc_dir = req_dir if req_mode in ("PREPARE_BLINK", "EXEC_LC") else "NONE"
    out.noa_long_active = bool(cmd.get("noa_long_active", False)) and (not gas_pressed)
    out.v_max_kph = _finite(cmd.get("v_max_kph", 250.0), 250.0) if out.noa_long_active else v_cruise_kph

    # Step 1 lock: actuation_enabled=false / use_noa_longitudinal=false => 100% passthrough
    out.effective_mode = out.mode if self.config.actuation_enabled else "PASSIVE"
    out.effective_noa_long_active = out.noa_long_active if self.config.use_noa_longitudinal else False
    return out


# ============================================================================
# Hotspot Gateway Auto-Detection & Step 1 20Hz UDP + 10-Min CSV Logger
# ============================================================================

def detect_default_gateway_ip() -> str | None:
  """Read Linux /proc/net/route for default gateway (Android hotspot IP) with zero subprocess cost."""
  route_path = "/proc/net/route"
  if not os.path.isfile(route_path):
    return None
  try:
    with open(route_path, encoding="ascii") as f:
      next(f, None)
      for line in f:
        fields = line.strip().split()
        if len(fields) < 4:
          continue
        dest_hex, gw_hex, flags_hex = fields[1], fields[2], fields[3]
        if dest_hex == "00000000" and (int(flags_hex, 16) & 0x2):
          gw_int = int(gw_hex, 16)
          return socket.inet_ntoa(struct.pack("<L", gw_int))
  except Exception:
    return None
  return None


def build_c4_udp_packet(sid: str, tx_seq: int, snap: BranchSensorSnapshot) -> dict[str, Any]:
  return {
    "sid": sid,
    "tx_seq": int(tx_seq),
    "t_mono_ms": int(snap.t_mono_ms),
    "cruise_enabled": bool(snap.cruise_enabled),
    "gas_pressed": bool(snap.gas_pressed),
    "steer_pressed": bool(snap.steer_pressed),
    "hod_touched": bool(snap.hod_touched),
    "v_ego": round(snap.v_ego, 3),
    "yaw_rate": round(snap.yaw_rate, 5),
    "lat": round(snap.lat, 7),
    "lon": round(snap.lon, 7),
    "alt": round(snap.alt, 2),
    "heading": round(snap.heading, 2),
    "gps_acc": round(snap.gps_acc, 2),
    "lane_y": snap.lane_y,
    "lane_prob": snap.lane_prob,
    "lane_std": snap.lane_std,
    "edge_dist_l": snap.edge_dist_l,
    "edge_dist_r": snap.edge_dist_r,
    "edge_std_l": snap.edge_std_l,
    "edge_std_r": snap.edge_std_r,
    "path_y_at_10m": snap.path_y_at_10m,
    "path_y_at_30m": snap.path_y_at_30m,
    "path_y_at_60m": snap.path_y_at_60m,
    "bsm_l": bool(snap.bsm_l),
    "bsm_r": bool(snap.bsm_r),
    "lca_l": bool(snap.lca_l),
    "lca_r": bool(snap.lca_r),
    "oem_lane_code_l": int(snap.oem_lane_code_l),
    "oem_lane_code_r": int(snap.oem_lane_code_r),
    "desire_state": snap.desire_state,
    "overtake_active": bool(snap.overtake_active),
    "driver_blinker": snap.driver_blinker,
    "adj_tracks": snap.adj_tracks,
  }


CSV_COLUMNS = [
  "t_mono_ms",
  "v_ego",
  "cruise_enabled",
  "steer_pressed",
  "0x2AF_raw_hex",
  "bsm_l",
  "bsm_r",
  "lca_l",
  "lca_r",
  "lca_ttc_l",
  "lca_ttc_r",
  "oem_lane_code_l",
  "oem_lane_code_r",
  "edge_dist_l",
  "edge_dist_r",
  "edge_std_l",
  "edge_std_r",
  "lane_prob_0",
  "lane_prob_1",
  "lane_prob_2",
  "lane_prob_3",
  "adj_tracks_count",
  "adj_tracks_nearest_d",
  "adj_tracks_nearest_y",
  "adj_tracks_nearest_v",
  "rtt_ms",
  "pkt_drop_cnt",
]


def format_csv_row(snap: BranchSensorSnapshot, rtt_ms: float, pkt_drop_cnt: int) -> list[Any]:
  if snap.adj_tracks:
    nearest = snap.adj_tracks[0]
    nd, ny, nv = nearest["d_rel"], nearest["y_rel"], nearest["v_rel"]
  else:
    nd, ny, nv = -1.0, 0.0, 0.0
  lp = snap.lane_prob if len(snap.lane_prob) >= 4 else [0.0, 0.0, 0.0, 0.0]
  return [
    snap.t_mono_ms,
    round(snap.v_ego, 3),
    int(snap.cruise_enabled),
    int(snap.steer_pressed),
    snap.raw_0x2af_hex,
    int(snap.bsm_l),
    int(snap.bsm_r),
    int(snap.lca_l),
    int(snap.lca_r),
    snap.lca_ttc_l,
    snap.lca_ttc_r,
    snap.oem_lane_code_l,
    snap.oem_lane_code_r,
    snap.edge_dist_l,
    snap.edge_dist_r,
    snap.edge_std_l,
    snap.edge_std_r,
    lp[0],
    lp[1],
    lp[2],
    lp[3],
    len(snap.adj_tracks),
    nd,
    ny,
    nv,
    round(rtt_ms, 2) if rtt_ms >= 0.0 else -1.0,
    int(pkt_drop_cnt),
  ]


def run_bridge_logger(
  *,
  duration_min: float = 10.0,
  target_ip: str | None = None,
  port: int = DEFAULT_UDP_PORT,
  log_dir: str = DEFAULT_LOG_DIR,
  config_path: str | None = None,
) -> str:
  """Run 20Hz read-only C4 UDP bridge & Step 1 CSV logger on Comma 4."""
  import openpilot.cereal.messaging as messaging
  from openpilot.common.realtime import Ratekeeper

  cfg = NoaConfig.load(config_path)
  # Hard Step 1 guard: force read-only passthrough regardless of config drift
  cfg.actuation_enabled = False
  cfg.use_noa_longitudinal = False

  adapter = K8BranchAdapter(cfg)
  controller = NoaSafetyController(cfg)

  os.makedirs(log_dir, exist_ok=True)
  ts_tag = time.strftime("%Y%m%d_%H%M%S")
  csv_path = os.path.join(log_dir, f"noa_step1_{ts_tag}.csv")

  sm = messaging.SubMaster(["carState", "modelV2", "liveTracks", "can", "gpsLocationExternal", "gpsLocation"])
  sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
  sock.setblocking(False)
  sock.bind(("0.0.0.0", 0))

  sid = secrets.token_hex(2)
  tx_seq = 0
  tx_sent_mono: dict[int, float] = {}
  last_acked_seq = 0
  pkt_drop_cnt = 0
  last_rtt_ms = -1.0
  gw_ip = target_ip or detect_default_gateway_ip()
  last_gw_refresh_s = time.monotonic()

  stop_requested = False

  def _handle_sig(_signum, _frame):
    nonlocal stop_requested
    stop_requested = True

  signal.signal(signal.SIGINT, _handle_sig)
  signal.signal(signal.SIGTERM, _handle_sig)

  start_s = time.monotonic()
  end_s = start_s + max(0.1, float(duration_min)) * 60.0
  rk = Ratekeeper(20, print_delay_threshold=None)
  rows_since_flush = 0
  csv_cap_reached = False

  with open(csv_path, "w", newline="", encoding="utf-8") as csv_file:
    writer = csv.writer(csv_file)
    writer.writerow(CSV_COLUMNS)

    while not stop_requested and time.monotonic() < end_s:
      try:
        now_s = time.monotonic()
        sm.update(0)

        if sm.updated["can"]:
          adapter.ingest_can_messages(sm["can"])

        gps_ext_ok = (
          sm.alive["gpsLocationExternal"]
          and sm.valid["gpsLocationExternal"]
          and bool(sm["gpsLocationExternal"].hasFix)
        )
        gps_msg = sm["gpsLocationExternal"] if gps_ext_ok else (sm["gpsLocation"] if sm.alive["gpsLocation"] else None)
        gps_valid = gps_ext_ok or (
          sm.alive["gpsLocation"]
          and sm.valid["gpsLocation"]
          and bool(sm["gpsLocation"].hasFix)
        )

        snap = adapter.extract_snapshot(
          now_s=now_s,
          t_mono_ms=int(now_s * 1000.0),
          car_state=sm["carState"] if sm.alive["carState"] else None,
          model_v2=sm["modelV2"] if sm.alive["modelV2"] else None,
          live_tracks=sm["liveTracks"] if sm.alive["liveTracks"] else None,
          gps_msg=gps_msg,
          gps_valid=gps_valid,
        )

        # Refresh hotspot gateway IP every 5s when no target override
        if not target_ip and (gw_ip is None or (now_s - last_gw_refresh_s) >= 5.0):
          gw_ip = detect_default_gateway_ip() or gw_ip
          last_gw_refresh_s = now_s

        # Transmit 20Hz C4 -> Android UDP packet
        tx_seq += 1
        if gw_ip:
          pkt = build_c4_udp_packet(sid, tx_seq, snap)
          payload = json.dumps(pkt, separators=(",", ":")).encode("utf-8")
          try:
            sock.sendto(payload, (gw_ip, int(port)))
            tx_sent_mono[tx_seq] = now_s
            if len(tx_sent_mono) > 200:
              cutoff = tx_seq - 200
              for old_k in [k for k in tx_sent_mono if k <= cutoff]:
                tx_sent_mono.pop(old_k, None)
          except OSError:
            pass

        # Drain non-blocking UDP replies from Android (bounded per 20Hz tick to prevent UDP flood stall)
        for _ in range(32):
          try:
            data, _addr = sock.recvfrom(4096)
          except BlockingIOError:
            break
          except OSError:
            break
          try:
            reply = json.loads(data.decode("utf-8"))
          except Exception:
            continue
          if not isinstance(reply, dict):
            continue
          controller.on_app_packet(reply, now_s)
          try:
            ack = int(reply.get("ack_c4_seq", 0) or 0)
          except (TypeError, ValueError):
            ack = 0
          if ack > last_acked_seq:
            if last_acked_seq > 0 and ack > last_acked_seq + 1:
              pkt_drop_cnt += ack - last_acked_seq - 1
            last_acked_seq = ack
            sent_t = tx_sent_mono.pop(ack, None)
            if sent_t is not None:
              last_rtt_ms = max(0.0, (now_s - sent_t) * 1000.0)

        # Evaluate Layer 4 safety controller (read-only passthrough in Step 1)
        decision = controller.step(
          {
            "cruise_enabled": snap.cruise_enabled,
            "gas_pressed": snap.gas_pressed,
            "steer_pressed": snap.steer_pressed,
            "hod_touched": snap.hod_touched,
            "driver_blinker": snap.driver_blinker,
            "desire_state": snap.desire_state,
            "v_ego_kph": snap.v_ego * 3.6,
            "v_cruise_kph": snap.v_cruise_kph,
            "edge_dist_l": snap.edge_dist_l,
            "edge_dist_r": snap.edge_dist_r,
            "edge_std_l": snap.edge_std_l,
            "edge_std_r": snap.edge_std_r,
            "wall_dist_l": snap.wall_dist_l,
            "wall_dist_r": snap.wall_dist_r,
            "lane_prob": snap.lane_prob,
            "bsm_l": snap.bsm_l,
            "bsm_r": snap.bsm_r,
            "lca_l": snap.lca_l,
            "lca_r": snap.lca_r,
            "oem_lane_code_l": snap.oem_lane_code_l,
            "oem_lane_code_r": snap.oem_lane_code_r,
          },
          now_s=now_s,
        )
        _ = adapter.apply_actuation_passthrough(decision)

        if not csv_cap_reached:
          writer.writerow(format_csv_row(snap, last_rtt_ms, pkt_drop_cnt))
          rows_since_flush += 1
          if rows_since_flush >= 20:
            csv_file.flush()
            rows_since_flush = 0
            if csv_file.tell() >= MAX_CSV_LOG_BYTES:
              csv_cap_reached = True

        rk.keep_time()
      except Exception:
        # F05: recreate Ratekeeper on outer exception recovery
        rk = Ratekeeper(20, print_delay_threshold=None)
        time.sleep(0.05)

    csv_file.flush()

  sock.close()
  return csv_path


def main() -> None:
  parser = argparse.ArgumentParser(description="NOA v2.2 Step 1 read-only 20Hz UDP bridge & CSV logger")
  parser.add_argument("--duration-min", type=float, default=10.0, help="Logging duration in minutes (default: 10)")
  parser.add_argument("--target-ip", type=str, default=None, help="Optional Android IP override (default: hotspot gateway)")
  parser.add_argument("--port", type=int, default=DEFAULT_UDP_PORT, help="UDP port (default: 7701)")
  parser.add_argument("--log-dir", type=str, default=DEFAULT_LOG_DIR, help="CSV output directory")
  parser.add_argument("--config", type=str, default=None, help="Path to noa_config.json")
  args = parser.parse_args()
  out_csv = run_bridge_logger(
    duration_min=args.duration_min,
    target_ip=args.target_ip,
    port=args.port,
    log_dir=args.log_dir,
    config_path=args.config,
  )
  print(f"[noa_bridge] Step 1 CSV saved: {out_csv}")


if __name__ == "__main__":
  main()
