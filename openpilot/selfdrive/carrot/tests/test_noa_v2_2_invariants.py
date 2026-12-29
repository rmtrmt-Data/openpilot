"""NOA v2.2 + Addendum v2.2.1 Safety Invariant Unit Tests (LOCKED — DO NOT RELAX).

Covers all 5 mandatory safety invariants from NOA_V2_2_SPEC_LOCK.md §7 plus
Addendum v2.2.1 (symmetric left shoulder veto T_sh_L, taper_side direction lock,
K8 0x1B5/0x362 OEM lane code veto, bus-lane left-exit exception, and Step 1
actuation_enabled=false / use_noa_longitudinal=false passthrough lock).
"""

import json
import math
import os
import pytest

from openpilot.selfdrive.carrot.noa_bridge import (
  NoaConfig,
  NoaSafetyController,
  apply_v_slew_rate,
  classify_frenet_lane,
  compute_decel_envelope_v_req_kph,
  compute_shoulder_threshold_m,
  evaluate_hard_veto,
  frenet_y_path,
  is_left_bus_lane_exit_allowed,
  normalize_model_y,
)
from openpilot.selfdrive.carrot.branch_adapter import (
  K8BranchAdapter,
  RearOlsLcaTracker,
)


def _load_default_config() -> NoaConfig:
  cfg_path = os.path.join(os.path.dirname(__file__), "..", "noa_config.json")
  with open(cfg_path, encoding="utf-8") as f:
    raw = json.load(f)
  assert raw["actuation_enabled"] is False
  assert raw["use_noa_longitudinal"] is False
  return NoaConfig.from_dict(raw)


def _base_sensor_state(**overrides):
  state = {
    "cruise_enabled": True,
    "gas_pressed": False,
    "steer_pressed": False,
    "hod_touched": False,
    "driver_blinker": "NONE",
    "desire_state": "OFF",
    "v_ego_kph": 100.0,
    "v_cruise_kph": 110.0,
    "edge_dist_l": 5.5,
    "edge_dist_r": 6.5,
    "edge_std_l": 0.35,
    "edge_std_r": 0.35,
    "wall_dist_l": 5.5,
    "wall_dist_r": 6.5,
    "lane_prob": [0.9, 0.95, 0.95, 0.9],
    "bsm_l": False,
    "bsm_r": False,
    "lca_l": False,
    "lca_r": False,
    "oem_lane_code_l": 10,
    "oem_lane_code_r": 10,
  }
  state.update(overrides)
  return state


def _base_app_cmd(**overrides):
  cmd = {
    "sid": "s1",
    "tx_seq": 1,
    "ack_c4_seq": 1,
    "fsm_state": "PREPARE",
    "mode": "PREPARE_BLINK",
    "lc_dir": "RIGHT",
    "is_taper_full": False,
    "taper_side": "NONE",
    "lane_w_m": 3.5,
    "sh_l_m": 1.0,
    "sh_r_m": 3.0,
    "noa_long_active": True,
    "v_max_kph": 55.0,
    "upcoming_curve_500m": True,
    "beep_cue": False,
  }
  cmd.update(overrides)
  return cmd


# ============================================================================
# 1. test_ramp_sua_on_watchdog_loss (§5.1, §7.1)
# ============================================================================
def test_ramp_sua_on_watchdog_loss():
  """v_max_kph=55, cruise=110: >600ms comm loss must hold 55 for 2.0s,
  then ramp back toward 110 at <= +3.0 km/h/s (never jump immediately to 110)."""
  cfg = NoaConfig(actuation_enabled=True, use_noa_longitudinal=True)
  ctrl = NoaSafetyController(cfg)

  # Receive valid ramp speed command v_max_kph=55 at t=10.0s
  ctrl.on_app_packet(_base_app_cmd(tx_seq=10, mode="CRUISE", lc_dir="NONE", v_max_kph=55.0), now_s=10.0)
  out0 = ctrl.step(_base_sensor_state(v_ego_kph=55.0, v_cruise_kph=110.0), now_s=10.05)
  assert out0.v_max_kph == pytest.approx(55.0, abs=1e-6)
  assert out0.watchdog_stage == "OK"

  # 450ms silence -> Stage 1 Soft Hold (300..600ms), still holding 55.0
  out_soft = ctrl.step(_base_sensor_state(v_ego_kph=55.0, v_cruise_kph=110.0), now_s=10.45)
  assert out_soft.watchdog_stage == "SOFT_HOLD"
  assert out_soft.v_max_kph == pytest.approx(55.0, abs=1e-6)

  # 650ms silence -> Stage 2 Hard Fail-Safe starts at t=10.65s
  # Must hold 55.0 for full 2.0s (until t=12.65s)
  prev_v = 55.0
  t = 10.65
  while t <= 12.60 + 1e-9:
    out = ctrl.step(_base_sensor_state(v_ego_kph=55.0, v_cruise_kph=110.0), now_s=t)
    assert out.watchdog_stage == "HARD_FAILSAFE"
    assert out.v_max_kph == pytest.approx(55.0, abs=1e-6), f"Premature SUA jump at t={t:.2f}s: {out.v_max_kph}"
    prev_v = out.v_max_kph
    t = round(t + 0.05, 4)

  # After 2.0s hold (t=12.65s .. 16.65s = 4.0s of ramp), rate must stay <= +3.0 km/h/s
  t = 12.70
  while t <= 16.65 + 1e-9:
    out = ctrl.step(_base_sensor_state(v_ego_kph=prev_v, v_cruise_kph=110.0), now_s=t)
    dt = 0.05
    delta = out.v_max_kph - prev_v
    assert delta >= -1e-6
    assert delta <= 3.0 * dt + 1e-6, f"SUA ramp exceeded +3.0 km/h/s at t={t:.2f}s: delta={delta}"
    assert out.v_max_kph < 110.0
    prev_v = out.v_max_kph
    t = round(t + 0.05, 4)

  # After 4.0s of ramp from 55.0 at 3.0 km/h/s, should be ~67.0 km/h (nowhere near 110)
  assert 66.5 <= prev_v <= 67.5

  # Pressing gas immediately releases SUA hold/ramp
  out_gas = ctrl.step(_base_sensor_state(gas_pressed=True, v_ego_kph=67.0, v_cruise_kph=110.0), now_s=16.70)
  assert out_gas.noa_long_active is False


# ============================================================================
# 2. test_frenet_curve_radar_sign (§0.1, §4.1, §7.2, G1)
# ============================================================================
def test_frenet_curve_radar_sign():
  """Sign convention lock (+Left / -Right) + modelV2 -y normalization:
  - Right curve (R=600m): ego-lane car at d=60m, y_rel=-3.0m -> y_path=0.0m (EGO, must NOT block right lane).
  - Left curve (R=600m): right-lane car at d=60m, y_rel=0.0m -> y_path=-3.0m (RIGHT)."""
  # G1: modelV2 raw sign (Right +, Left -) must negate to NOA canonical (Left +, Right -)
  assert normalize_model_y(+3.0) == pytest.approx(-3.0, abs=1e-6)  # modelV2 +3.0 (right) -> -3.0 (right)
  assert normalize_model_y(-1.75) == pytest.approx(+1.75, abs=1e-6)  # modelV2 -1.75 (left) -> +1.75 (left)

  # Right curve R=600m -> road bends right -> modelV2 raw path_y(60m) = +3.0m -> normalized y_model_path = -3.0m
  y_model_right_curve_60 = normalize_model_y(+3.0)
  y_path_ego_on_right_curve = frenet_y_path(
    d_rel=60.0,
    y_rel=-3.0,
    y_model_path_fn=lambda d: y_model_right_curve_60 * (d / 60.0) ** 2,
  )
  assert y_path_ego_on_right_curve == pytest.approx(0.0, abs=1e-6)
  assert classify_frenet_lane(y_path_ego_on_right_curve, lane_w_m=3.5) == "EGO"

  # Same check using curvature fallback (kappa = -1/600 for right curve in Left+ coords)
  y_path_kappa_right = frenet_y_path(d_rel=60.0, y_rel=-3.0, y_model_path_fn=None, kappa=-1.0 / 600.0)
  assert y_path_kappa_right == pytest.approx(0.0, abs=1e-6)
  assert classify_frenet_lane(y_path_kappa_right, lane_w_m=3.5) == "EGO"

  # Left curve R=600m -> road bends left -> modelV2 raw path_y(60m) = -3.0m -> normalized y_model_path = +3.0m
  y_model_left_curve_60 = normalize_model_y(-3.0)
  y_path_right_car_on_left_curve = frenet_y_path(
    d_rel=60.0,
    y_rel=0.0,
    y_model_path_fn=lambda d: y_model_left_curve_60 * (d / 60.0) ** 2,
  )
  assert y_path_right_car_on_left_curve == pytest.approx(-3.0, abs=1e-6)
  assert classify_frenet_lane(y_path_right_car_on_left_curve, lane_w_m=3.5) == "RIGHT"

  # Same check using curvature fallback (kappa = +1/600 for left curve in Left+ coords)
  y_path_kappa_left = frenet_y_path(d_rel=60.0, y_rel=0.0, y_model_path_fn=None, kappa=+1.0 / 600.0)
  assert y_path_kappa_left == pytest.approx(-3.0, abs=1e-6)
  assert classify_frenet_lane(y_path_kappa_left, lane_w_m=3.5) == "RIGHT"


# ============================================================================
# 3. test_shoulder_veto_threshold (§5.3.2, §7.3 + Addendum v2.2.1 symmetric)
# ============================================================================
def test_shoulder_veto_threshold():
  """3.5m lane + 3.0m shoulder -> T_sh = 5.00m:
  - Right false 4th-lane shift (4.75m / 3.25m, prob[3]=0.20) -> 100% VETO.
  - Night 3rd-lane valid exit (6.45m, prob[3]=0.20) -> ALLOW.
  - Addendum v2.2.1: Symmetric left shoulder T_sh_L, taper_side direction lock,
    K8 0x1B5/0x362 OEM solid/yellow/fork rejection, and left bus-lane exception."""
  t_sh_r = compute_shoulder_threshold_m(w_lane=3.5, w_sh=3.0)
  assert t_sh_r == pytest.approx(5.00, abs=1e-6)

  # Right shoulder veto cases (4.75m and 3.25m blocked)
  for dist_r in (4.75, 3.25):
    v = evaluate_hard_veto(
      lc_dir="RIGHT",
      is_taper_full=False,
      taper_side="NONE",
      lane_w_m=3.5,
      sh_l_m=1.0,
      sh_r_m=3.0,
      edge_dist_l=5.5,
      edge_dist_r=dist_r,
      edge_std_l=0.40,
      edge_std_r=0.40,
      wall_dist_l=5.5,
      wall_dist_r=dist_r,
      lane_prob=[0.8, 0.95, 0.95, 0.20],
      oem_lane_code_l=10,
      oem_lane_code_r=10,
    )
    assert v.vetoed is True
    assert "shoulder_r" in v.reason

  # Night 3rd-lane valid right exit (6.45m, prob[3]=0.20 -> ALLOWED)
  v_ok = evaluate_hard_veto(
    lc_dir="RIGHT",
    is_taper_full=False,
    taper_side="NONE",
    lane_w_m=3.5,
    sh_l_m=1.0,
    sh_r_m=3.0,
    edge_dist_l=5.5,
    edge_dist_r=6.45,
    edge_std_l=0.40,
    edge_std_r=0.40,
    wall_dist_l=5.5,
    wall_dist_r=6.45,
    lane_prob=[0.8, 0.95, 0.95, 0.20],
    oem_lane_code_l=10,
    oem_lane_code_r=10,
  )
  assert v_ok.vetoed is False

  # Addendum v2.2.1 #1: Symmetric LEFT wide-shoulder veto (3.5m lane + 3.0m left shoulder -> T_sh_L=5.00m)
  t_sh_l = compute_shoulder_threshold_m(w_lane=3.5, w_sh=3.0)
  assert t_sh_l == pytest.approx(5.00, abs=1e-6)
  v_left_sh = evaluate_hard_veto(
    lc_dir="LEFT",
    is_taper_full=False,
    taper_side="NONE",
    lane_w_m=3.5,
    sh_l_m=3.0,
    sh_r_m=1.0,
    edge_dist_l=4.75,
    edge_dist_r=6.5,
    edge_std_l=0.40,
    edge_std_r=0.40,
    wall_dist_l=4.75,
    wall_dist_r=6.5,
    lane_prob=[0.20, 0.95, 0.95, 0.80],
    oem_lane_code_l=10,
    oem_lane_code_r=10,
  )
  assert v_left_sh.vetoed is True
  assert "shoulder_l" in v_left_sh.reason

  # Addendum v2.2.1 #2: taper_side direction lock!
  # is_taper_full=True with taper_side="RIGHT" must NOT relax LEFT shoulder veto!
  v_wrong_side = evaluate_hard_veto(
    lc_dir="LEFT",
    is_taper_full=True,
    taper_side="RIGHT",
    lane_w_m=3.5,
    sh_l_m=3.0,
    sh_r_m=3.0,
    edge_dist_l=4.75,
    edge_dist_r=6.5,
    edge_std_l=0.40,
    edge_std_r=0.40,
    wall_dist_l=4.75,
    wall_dist_r=6.5,
    lane_prob=[0.20, 0.95, 0.95, 0.80],
    oem_lane_code_l=10,
    oem_lane_code_r=10,
  )
  assert v_wrong_side.vetoed is True
  assert "shoulder_l" in v_wrong_side.reason

  # Matching taper_side="LEFT" relaxes left shoulder veto (while keeping 3.3m physical wall cut!)
  v_match_side = evaluate_hard_veto(
    lc_dir="LEFT",
    is_taper_full=True,
    taper_side="LEFT",
    lane_w_m=3.5,
    sh_l_m=3.0,
    sh_r_m=3.0,
    edge_dist_l=4.75,
    edge_dist_r=6.5,
    edge_std_l=0.40,
    edge_std_r=0.40,
    wall_dist_l=4.75,
    wall_dist_r=6.5,
    lane_prob=[0.20, 0.95, 0.95, 0.80],
    oem_lane_code_l=10,
    oem_lane_code_r=10,
  )
  assert v_match_side.vetoed is False

  # Physical wall cut (< 3.3m left) stays active even when is_taper_full=True & taper_side="LEFT"
  v_wall = evaluate_hard_veto(
    lc_dir="LEFT",
    is_taper_full=True,
    taper_side="LEFT",
    lane_w_m=3.5,
    sh_l_m=3.0,
    sh_r_m=3.0,
    edge_dist_l=3.20,
    edge_dist_r=6.5,
    edge_std_l=0.40,
    edge_std_r=0.40,
    wall_dist_l=3.20,
    wall_dist_r=6.5,
    lane_prob=[0.90, 0.95, 0.95, 0.80],
    oem_lane_code_l=10,
    oem_lane_code_r=10,
  )
  assert v_wall.vetoed is True
  assert "wall_l" in v_wall.reason

  # K8 0x1B5/0x362 OEM camera lane code rejection (solid=11, fork=15, yellow=20/21, unknown=0) on both sides
  for bad_code in (0, 11, 15, 20, 21):
    vr = evaluate_hard_veto(
      lc_dir="RIGHT", is_taper_full=False, taper_side="NONE",
      lane_w_m=3.5, sh_l_m=1.0, sh_r_m=3.0,
      edge_dist_l=5.5, edge_dist_r=6.5, edge_std_l=0.4, edge_std_r=0.4,
      wall_dist_l=5.5, wall_dist_r=6.5, lane_prob=[0.8, 0.95, 0.95, 0.8],
      oem_lane_code_l=10, oem_lane_code_r=bad_code,
    )
    assert vr.vetoed is True and "oem_lane_r" in vr.reason
    vl = evaluate_hard_veto(
      lc_dir="LEFT", is_taper_full=False, taper_side="NONE",
      lane_w_m=3.5, sh_l_m=1.0, sh_r_m=3.0,
      edge_dist_l=6.5, edge_dist_r=5.5, edge_std_l=0.4, edge_std_r=0.4,
      wall_dist_l=6.5, wall_dist_r=5.5, lane_prob=[0.8, 0.95, 0.95, 0.8],
      oem_lane_code_l=bad_code, oem_lane_code_r=10,
    )
    assert vl.vetoed is True and "oem_lane_l" in vl.reason

  # Addendum v2.2.1 #3: Left-exit bus-lane exception
  assert is_left_bus_lane_exit_allowed(bus_lane_mask=True, in_m_valid=True, allow_cross_l=True) is True
  assert is_left_bus_lane_exit_allowed(bus_lane_mask=True, in_m_valid=True, allow_cross_l=False) is False
  assert is_left_bus_lane_exit_allowed(bus_lane_mask=True, in_m_valid=False, allow_cross_l=True) is False
  assert is_left_bus_lane_exit_allowed(bus_lane_mask=False, in_m_valid=False, allow_cross_l=False) is True


# ============================================================================
# 4. test_downhill_450m_envelope (§4.5, §7.4)
# ============================================================================
def test_downhill_450m_envelope():
  """At 100 km/h approaching a curve (v_cap=55 km/h) 300m ahead:
  - Downhill (grade=-0.04) must begin decelerating earlier (lower v_req) than flat (grade=0.0).
  - Slew rate must never exceed -4.3 km/h/s."""
  v_ego_kph = 100.0
  flat_pts = [{"s_m": 300.0, "v_cap_kph": 55.0, "grade": 0.0}]
  downhill_pts = [{"s_m": 300.0, "v_cap_kph": 55.0, "grade": -0.04}]

  v_req_flat = compute_decel_envelope_v_req_kph(s_ego=0.0, v_ego_kph=v_ego_kph, profile_points=flat_pts, tau_lag=1.0)
  v_req_downhill = compute_decel_envelope_v_req_kph(s_ego=0.0, v_ego_kph=v_ego_kph, profile_points=downhill_pts, tau_lag=1.0)

  # Downhill a_plan = max(0.70, 1.0 - 9.81*0.04) = 0.70 vs flat 1.00 -> earlier decel (lower required speed)
  assert v_req_downhill < v_ego_kph
  assert v_req_downhill < v_req_flat

  # Slew rate clamp check: descending from 100 kph toward v_req_downhill in 50ms steps
  dt = 0.05
  cur = v_ego_kph
  for _ in range(40):
    nxt = apply_v_slew_rate(cur, v_req_downhill, dt_s=dt, max_decel_kph_s=4.3, max_accel_kph_s=5.0)
    drop = cur - nxt
    assert drop <= 4.3 * dt + 1e-6
    cur = nxt
  assert cur < v_ego_kph


# ============================================================================
# 5. test_k8_hod_no_cancel_and_lc_no_abort (§5.1, §5.2, §7.5)
# ============================================================================
def test_k8_hod_no_cancel_and_lc_no_abort():
  """K8 HOD grip (hod_touched=True, steer_pressed=False) must NOT cancel
  PREPARE_BLINK or EXEC_LC; once desire_state == laneChangeStarting, neither
  app cancel nor watchdog hard timeout may abort lateral execution."""
  cfg = NoaConfig(actuation_enabled=True, use_noa_longitudinal=True)
  ctrl = NoaSafetyController(cfg)

  # 1) PREPARE_BLINK with hod_touched=True, steer_pressed=False -> MUST NOT CANCEL
  ctrl.on_app_packet(_base_app_cmd(tx_seq=1, mode="PREPARE_BLINK", lc_dir="RIGHT"), now_s=1.0)
  out_pb = ctrl.step(_base_sensor_state(hod_touched=True, steer_pressed=False, desire_state="OFF"), now_s=1.05)
  assert out_pb.mode == "PREPARE_BLINK"
  assert out_pb.abort_lane_change is False

  # 2) EXEC_LC with hod_touched=True, steer_pressed=False -> MUST NOT CANCEL
  ctrl.on_app_packet(_base_app_cmd(tx_seq=2, mode="EXEC_LC", lc_dir="RIGHT"), now_s=1.10)
  out_ex = ctrl.step(_base_sensor_state(hod_touched=True, steer_pressed=False, desire_state="OFF"), now_s=1.15)
  assert out_ex.mode == "EXEC_LC"
  assert out_ex.abort_lane_change is False

  # 3) Enter laneChangeStarting, then app sends PASSIVE/cancel -> MUST NOT ABORT
  ctrl.on_app_packet(_base_app_cmd(tx_seq=3, mode="PASSIVE", lc_dir="NONE"), now_s=1.25)
  out_cancel = ctrl.step(
    _base_sensor_state(hod_touched=True, steer_pressed=False, desire_state="laneChangeStarting"),
    now_s=1.30,
  )
  assert out_cancel.abort_lane_change is False
  assert out_cancel.lc_in_progress_protected is True

  # 4) Watchdog hard timeout (> 600ms silence) during laneChangeStarting -> MUST NOT ABORT
  out_wd = ctrl.step(
    _base_sensor_state(hod_touched=True, steer_pressed=False, desire_state="laneChangeStarting"),
    now_s=2.10,
  )
  assert out_wd.watchdog_stage == "HARD_FAILSAFE"
  assert out_wd.abort_lane_change is False
  assert out_wd.lc_in_progress_protected is True


# ============================================================================
# Step 1 Safety Lock: actuation_enabled=false / 0x1EA OLS LCA / passthrough
# ============================================================================
def test_step1_default_config_passthrough_and_ols_lca():
  cfg = _load_default_config()
  ctrl = NoaSafetyController(cfg)
  ctrl.on_app_packet(_base_app_cmd(tx_seq=1, mode="EXEC_LC", lc_dir="RIGHT", v_max_kph=60.0), now_s=1.0)
  out = ctrl.step(_base_sensor_state(), now_s=1.05)
  # With actuation_enabled=false & use_noa_longitudinal=false, effective outputs are 100% passthrough
  assert out.effective_mode == "PASSIVE"
  assert out.effective_noa_long_active is False

  # 0x1EA OLS rear closing tracker detects fast approach and ignores 25.0m saturation
  tracker = RearOlsLcaTracker()
  # Saturated 25.0m -> no false trigger
  for i in range(15):
    tracker.update(25.0, now_s=i * 0.05, v_ego_ms=25.0, dt=0.05)
  assert tracker.active is False

  # Fast approach: 20m -> 14m over 0.5s (-12 m/s -> TTC ~ 1.1s < 3.5s) -> triggers LCA
  for i in range(11):
    t = 1.0 + i * 0.05
    d = 20.0 - 12.0 * (i * 0.05)
    tracker.update(d, now_s=t, v_ego_ms=25.0, dt=0.05)
  assert tracker.active is True
  assert tracker.min_ttc_s < 3.5

  # Adapter passthrough enforces F16 stock identity
  adapter = K8BranchAdapter(cfg)
  assert adapter.apply_actuation_passthrough(out) == {"mode": "PASSIVE", "noa_long_active": False}
