"""
rmtA Hardened Auto-Overtake & Lane-1 Auto-Return module for rmtrmt-Data/openpilot:navi (navi-rmtA 1n).

Design invariants:
- Zero changes to opendbc_repo / car.capnp / carstate.py / ClampEnable / navi stock-navi ATC.
- Uses native navi CarState fields (leftRearLongDist, rightRearLongDist, leftLongDist, rightLongDist,
  naviMotorway, vehicleNaviControlledAccessRoad, vehicleNaviCurveRoadAllowed, vehicleNaviLaneCount,
  naviTunnel, naviRoundabout, vehicleNaviJunctionType, vehicleNaviJunctionDistance, vehicleNaviFrwInfo,
  stockLaneGeometry, schoolZoneActive, vehicleNaviSectionActive, speedBumpDistance).
- Way-B Boost: 150s safety cap (overtake_boost_max_s; drops boost only while keeping return-wait). Pauses on Lane-1 lead or single-shot / rear-camera hold
  (respecting AutoNaviRearCameraHoldDistance), resumes immediately when cleared; hard-clears on
  section/school/bump/toll/tunnel/curve/fork/ATC/driver intervention.
- All 9 simulated safety fixes enforced (1-tick rear-radar fail-safe, <=1.2s laneChangeStarting
  unified abort, Fail-Closed target lane width/road-edge, final-tick double-lock, 25m saturation
  strict receding unlock, wiper boost clear, navi ATC auto-yield).
"""
import math
import os
import time
from openpilot.cereal import log
from openpilot.common.constants import CV
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.controls.lib.rmta_config import RMTA_CFG, load_rmta_config
from openpilot.selfdrive.controls.lib.rmta_adapter import extract_road_snapshot

LaneChangeState = log.LaneChangeState
LaneChangeDirection = log.LaneChangeDirection

BLINKER_NONE = 0
BLINKER_LEFT = 1
BLINKER_RIGHT = 2

OT_SHM_ACTIVE = "/dev/shm/rmta_overtake_active"
OT_SHM_CAM_STATE = "/dev/shm/rmta_overtake_cam_state"  # "0"=clear, "P"=pause(single/rear cam), "H"=hard-clear


class RmtAOvertakeAssist:
  def __init__(self, dh):
    self.dh = dh
    self.cfg = RMTA_CFG
    self.auto_overtake = False
    self.multilane_ot_filter = False
    self.keep_right_lane1_return = False
    self.arterial_road_mode = 0
    self._red_signal_grace_s = 0.0

    self.lc_requested = False
    self.lc_kind = ""
    self.overtake_active = False

    self._preblink_s = 0.0
    self._preblink_target_s = 1.8
    self._preblink_soft_bad_s = 0.0
    self._preblink_orl15_s = 0.0
    self._lead_lost_s = 0.0

    self._highway_ok_s = 0.0
    self._gas_grace_s = 0.0
    self._steer_pressed_s = 0.0
    self._climb_locked = False
    self._merge_hold_s = 0.0
    self._overtake_cooldown_s = 0.0
    self._return_retry_cd_s = 0.0
    self._left_blue_lane_hold_s = 0.0

    self._low_speed_lead_s = 0.0
    self._mid_speed_lead_s = 0.0
    self._preempt_lead_s = 0.0
    self._left_clear_s = 0.0
    self._ot_lead_reaccel_s = 0.0
    self._ot_left_brake_s = 0.0

    self._overtake_pending = False
    self._overtake_pending_s = 0.0
    self._overtake_lc_started = False
    self._overtake_lc_crossed = False
    self._overtake_in_left = False
    self._overtake_returning = False
    self._overtake_return_lc_started = False
    self._overtake_return_crossed = False
    self._overtake_elapsed_s = 0.0
    self._right_return_clear_s = 0.0
    self._ot_v0 = 0.0
    self._ot_v_track = 0.0
    self._ot_d0 = 0.0
    self._ot_rel_adv_cons = 0.0
    self._ot_bsd_or_rr_seen = False
    self._ot_rr_clear_s = 0.0
    self._ot_open_clear_s = 0.0
    self._ot_escape_clear_s = 0.0
    self._ot_was_in_lane1 = False
    self._ot_in_l1_s = 0.0
    self._ot_not_l1_s = 0.0
    self._reR_narrow_mem_s = 0.0
    self._ramp_open_hold_s = 0.0
    self._ramp_open_hold_ot_s = 0.0
    self._reR_hist = []
    self._lc_reR_settle_s = 0.0
    self._reR_stable_s = 0.0
    self._reR_stable_ot_s = 0.0

    self._r_slow_mem_s = 0.0
    self._r_clear_s = 0.0
    self._r_static_mem_s = 0.0
    self._l_slow_mem_s = 0.0
    self._prev_driver_lc_active = False

    self._lane1_cruise_s = 0.0
    self._lane1_hold_blocked_s = 0.0
    self._lane1_clear_s = 0.0
    self._lane1_manual_grace_s = 0.0
    self._l1_right_busy_s = 0.0
    self._prev_v_cruise_kph = 0.0

    # Rear radar 0x1EA/corner-radar trackers (left & right)
    self._lr_prev_dist = 0.0
    self._lr_vel_ema = 0.0
    self._lr_zero_s = 0.0
    self._lr_sat_s = 0.0
    self._lr_rec_s = 0.0
    self._lr_rec_sat_s = 0.0
    self._lr_receding_sat = False
    self._lr_far_blocked = False
    self._lr_urgent_blocked = False

    self._rr_prev_dist = 0.0
    self._rr_vel_ema = 0.0
    self._rr_zero_s = 0.0
    self._rr_sat_s = 0.0
    self._rr_rec_s = 0.0
    self._rr_rec_sat_s = 0.0
    self._rr_receding_sat = False
    self._rr_far_blocked = False
    self._rr_urgent_blocked = False

    # Front cut-in trackers
    self._lf_hist = []
    self._rf_hist = []
    self._lf_cutin = False
    self._rf_cutin = False

    # Wiper & road quality
    self._cs_has_wiper = None
    self._wiper_high_s = 0.0
    self._wiper_calm_s = 0.0
    self._wiper_blocked = False
    self._road_q_ema = 0.5

    # 1c safety timers & final_start_gate snapshots
    self._tunnel_exit_hold_s = 0.0
    self._low_limit_s = 0.0
    self._last_zone_hard_clear = False
    self._last_fork_near_block = False
    self._last_congestion = False
    self._last_return_congestion = False
    self._last_expressway_road = False
    self._last_cruise_active = False
    self._last_v_cruise_kph = 0.0

    # SHM IPC cache
    self._shm_last_val = None
    self._shm_last_ts = 0.0
    self._cam_shm_mtime_ns = 0
    self._cam_shm_val = "0"

  def update_params(self, params):
    try:
      self.auto_overtake = bool(params.get_bool("K8RmtAAutoOvertake"))
    except Exception:
      self.auto_overtake = False
    try:
      self.multilane_ot_filter = self.auto_overtake and bool(params.get_bool("K8MultiLaneOvertakeFilter"))
    except Exception:
      self.multilane_ot_filter = False
    try:
      self.keep_right_lane1_return = bool(params.get_bool("K8KeepRightLane1Return"))
    except Exception:
      self.keep_right_lane1_return = False
    try:
      self.arterial_road_mode = max(0, min(2, int(params.get_int("K8ArterialRoadMode"))))
    except Exception:
      self.arterial_road_mode = 0
    self.cfg = load_rmta_config(params)

  def _set_overtake_shm(self, active: bool):
    if (not active) and (not self.auto_overtake) and (self._shm_last_val in (None, "0")):
      return
    now = time.monotonic()
    val = "1" if active else "0"
    if self._shm_last_val == val and (now - self._shm_last_ts) < 0.4:
      return
    try:
      tmp_p = f"{OT_SHM_ACTIVE}.{os.getpid()}.tmp"
      with open(tmp_p, "w", encoding="ascii") as fp:
        fp.write(val)
      os.replace(tmp_p, OT_SHM_ACTIVE)
      self._shm_last_val = val
      self._shm_last_ts = now
    except OSError:
      pass

  def _read_cam_state(self) -> str:
    try:
      st = os.stat(OT_SHM_CAM_STATE)
      if 0.0 <= (time.time() - st.st_mtime) <= self.cfg.shm_cam_ttl_s:
        if st.st_mtime_ns != self._cam_shm_mtime_ns:
          with open(OT_SHM_CAM_STATE, "rb") as fp:
            raw_b = fp.read(1)
          self._cam_shm_val = raw_b.decode("ascii") if raw_b in (b"0", b"P", b"H") else "0"
          self._cam_shm_mtime_ns = st.st_mtime_ns
        return self._cam_shm_val
    except (OSError, ValueError):
      pass
    return "0"

  def clear_overtake_all(self):
    self.overtake_active = False
    self._overtake_pending = False
    self._overtake_pending_s = 0.0
    self._overtake_lc_started = False
    self._overtake_lc_crossed = False
    self._overtake_in_left = False
    self._overtake_returning = False
    self._overtake_return_lc_started = False
    self._overtake_return_crossed = False
    self._overtake_elapsed_s = 0.0
    self._right_return_clear_s = 0.0
    self._ot_v_track = 0.0
    self._ot_d0 = 0.0
    self._ot_rel_adv_cons = 0.0
    self._ot_bsd_or_rr_seen = False
    self._ot_rr_clear_s = 0.0
    self._ot_open_clear_s = 0.0
    self._ot_escape_clear_s = 0.0
    self._ot_was_in_lane1 = False
    self._ot_in_l1_s = 0.0
    self._ot_not_l1_s = 0.0
    self._set_overtake_shm(False)

  def _abort_preblink(self, is_overtake: bool = False, *, restore_overtake_return: bool = False):
    dh = self.dh
    dh.carrot_lane_change_count = 0
    dh.carrot_blinker_state = BLINKER_NONE
    self.lc_requested = False
    self.lc_kind = ""
    self._preblink_s = 0.0
    self._preblink_soft_bad_s = 0.0
    self._preblink_orl15_s = 0.0
    self._lead_lost_s = 0.0
    if dh.lane_change_state == LaneChangeState.preLaneChange:
      dh.lane_change_state = LaneChangeState.off
      dh.lane_change_direction = LaneChangeDirection.none
    if is_overtake:
      self.overtake_active = False
      self._overtake_pending = False
      self._overtake_pending_s = 0.0
      self._overtake_lc_started = False
      self._overtake_lc_crossed = False
      self._overtake_cooldown_s = max(self._overtake_cooldown_s, self.cfg.overtake_cooldown_s)
      self._set_overtake_shm(False)
    elif restore_overtake_return:
      self._overtake_returning = False
      self._overtake_return_lc_started = False
      self._overtake_return_crossed = False
      self._overtake_in_left = True
      self._right_return_clear_s = 0.0
      self._return_retry_cd_s = max(self._return_retry_cd_s, self.cfg.return_retry_cooldown_s)

  def on_driver_cancel(self):
    if self.lc_requested:
      self._abort_preblink(is_overtake=(self.lc_kind == "overtake_left"), restore_overtake_return=False)
    self.clear_overtake_all()
    self._lane1_cruise_s = 0.0
    self._lane1_clear_s = 0.0
    self._overtake_cooldown_s = max(self._overtake_cooldown_s, self.cfg.driver_cancel_cooldown_s)
    self._lane1_manual_grace_s = max(self._lane1_manual_grace_s, self.cfg.lane1_manual_grace_s)

  @staticmethod
  def _lin_interp(x: float, xs: tuple, ys: tuple) -> float:
    if x <= xs[0]:
      return ys[0]
    if x >= xs[-1]:
      return ys[-1]
    t = (x - xs[0]) / max(1e-6, xs[-1] - xs[0])
    return ys[0] + t * (ys[-1] - ys[0])

  @staticmethod
  def _target_lane_front_safe(target_lead, v_ego: float, min_dist: float,
                              min_speed_kph: float = 40.0, min_ttc: float = 5.0,
                              closing_check: bool = False) -> bool:
    if not getattr(target_lead, "status", False):
      return True
    v_lead = float(getattr(target_lead, "vLead", 0.0))
    d_rel = float(getattr(target_lead, "dRel", 0.0))
    a_lead = float(getattr(target_lead, "aLead", 0.0))
    if not (math.isfinite(v_lead) and math.isfinite(d_rel) and math.isfinite(a_lead)):
      return False
    if (v_lead * CV.MS_TO_KPH) < min_speed_kph:
      return False
    if d_rel < min_dist or a_lead <= -1.5:
      return False
    rel_v = v_ego - v_lead
    if rel_v > 0.5 and (d_rel / rel_v) < min_ttc:
      return False
    if closing_check and rel_v > 1.5 and d_rel < max(85.0, v_ego * 3.2):
      return False
    return True

  @staticmethod
  def _right_lead_slow(lead_r, v_cruise_kph: float, v_ego_kph: float = 0.0) -> bool:
    if not getattr(lead_r, "status", False) or v_cruise_kph < 60.0:
      return False
    lr_d = float(getattr(lead_r, "dRel", 999.0))
    lr_v_kph = float(getattr(lead_r, "vLead", 0.0)) * CV.MS_TO_KPH
    if not (math.isfinite(lr_d) and math.isfinite(lr_v_kph)):
      return False
    ref_kph = max(v_cruise_kph, v_ego_kph)
    if lr_v_kph < (ref_kph - 2.0):
      dv_ms = max(0.0, (ref_kph - lr_v_kph) / CV.MS_TO_KPH)
      dyn_req_m = max(130.0, dv_ms * 18.0 + 35.0)
      if lr_d < dyn_req_m:
        return True
    return False

  @staticmethod
  def _overtake_decel_bad(a_ego: float, lead, v_ego: float, *, entry: bool = False) -> bool:
    a_lead = float(getattr(lead, "aLead", 0.0)) if getattr(lead, "status", False) else 0.0
    d_rel = float(getattr(lead, "dRel", 999.0)) if getattr(lead, "status", False) else 999.0
    if a_ego < (-1.5 if entry else -1.8):
      return True
    if getattr(lead, "status", False) and (a_lead < -1.8 or (d_rel < max(18.0, v_ego * 0.8) and a_ego < -0.9)):
      return True
    return False

  @staticmethod
  def _update_rear_radar_side(dist: float, lat_dist: float, prev_dist: float, vel_ema: float,
                              zero_s: float, sat_s: float, rec_s: float, rec_sat_s: float,
                              receding_sat: bool, prev_blk_ot: bool, prev_blk_urg: bool):
    """
    Hardened rear radar tracker (Fixes #1 & #8):
    - Fix #1 (CRITICAL): 1-tick CAN dropout (dist <= 0.05 while zero_s < 0.5) preserves prev_blk_ot/prev_blk_urg (Fail-Safe).
    - Fix #8 (MEDIUM): 25m saturation stays blocked for overtake/return unless receding_sat is verified (no 7.5s pace-car unblock).
    """
    if dist <= 0.05 or (lat_dist > 5.0 and dist >= 20.0):
      zero_s = min(5.0, zero_s + DT_MDL)
      if zero_s >= 0.5:
        return 0.0, 0.0, zero_s, 0.0, 0.0, 0.0, False, False, False
      return prev_dist, vel_ema, zero_s, sat_s, rec_s, rec_sat_s, receding_sat, prev_blk_ot, prev_blk_urg
    zero_s = 0.0
    in_sat = (dist >= 24.8) or (sat_s > 0.0 and dist >= 24.4)
    if in_sat:
      if receding_sat and prev_dist > 0.05 and (prev_dist - dist) >= 0.29:
        receding_sat = False
        rec_sat_s = 0.0
        sat_s = 0.0
        rec_s = 0.0
      elif (sat_s == 0.0 or (not receding_sat and sat_s <= 0.15)) and (0.05 < prev_dist < 24.8) and (
          prev_dist < 24.5 or rec_s > 0.0 or vel_ema >= 0.25):
        receding_sat = True
        rec_sat_s = 0.0
      if receding_sat:
        rec_sat_s += DT_MDL
        if rec_sat_s >= 5.5:
          receding_sat = False
          sat_s = 0.0
      sat_s = min(30.0, sat_s + DT_MDL)
      # Fix #8: Keep overtake/return blocked during persistent 25m saturation unless genuinely receding.
      blk_overtake = not receding_sat
      blk_urgent = (not receding_sat) and (sat_s < 4.5)
      return dist, vel_ema, zero_s, sat_s, rec_s, rec_sat_s, receding_sat, blk_overtake, blk_urgent
    was_in_sat = (sat_s > 0.0)
    sat_s = 0.0
    rec_sat_s = 0.0
    if was_in_sat or prev_dist >= 24.8:
      inst_v = (dist - prev_dist) / DT_MDL
      vel_ema = min(-0.5, 0.15 * inst_v)
    elif 0.05 < prev_dist < 24.8:
      inst_v = (dist - prev_dist) / DT_MDL
      vel_ema = 0.15 * inst_v + 0.85 * vel_ema
    else:
      vel_ema = 0.0
    if dist >= 16.0 and vel_ema >= 0.5:
      rec_s = min(2.0, rec_s + DT_MDL)
    elif dist >= 16.0 and vel_ema >= 0.15 and (prev_dist <= 0.05 or dist >= prev_dist - 0.15):
      rec_s = max(0.0, rec_s - 0.5 * DT_MDL)
    else:
      rec_s = 0.0
    blocked = not (rec_s >= 0.4)
    return dist, vel_ema, zero_s, sat_s, rec_s, rec_sat_s, False, blocked, blocked

  @staticmethod
  def _update_front_cutin(dist: float, lat_dist: float, hist: list, steer_deg: float):
    hist = (hist + [(dist, lat_dist)])[-4:]
    cutin = False
    if abs(steer_deg) <= 10.0 and len(hist) == 4 and all(0.05 < d < 35.0 for d, _ in hist) and lat_dist <= 2.2:
      if (hist[0][1] - lat_dist) >= 0.25 and (hist[0][0] - dist) >= 0.20:
        cutin = True
    return hist, cutin

  @staticmethod
  def _model_lane_metrics(modeldata, v_ego: float):
    p_l = p_r = ly0 = ry0 = max_lata_near = max_lata_far = None
    try:
      probs = modeldata.laneLineProbs
      if len(probs) >= 3:
        p_l = float(probs[1])
        p_r = float(probs[2])
      lines = modeldata.laneLines
      if len(lines) >= 3 and len(lines[1].y) > 0 and len(lines[2].y) > 0:
        ly0 = float(lines[1].y[0])
        ry0 = float(lines[2].y[0])
      ori = modeldata.orientationRate.z
      if len(ori) > 10 and v_ego > 5.0:
        near_max = max(abs(float(x)) for x in ori[:12])
        far_max = max(abs(float(x)) for x in ori[:25]) if len(ori) >= 25 else near_max
        max_lata_near = near_max * v_ego
        max_lata_far = far_max * v_ego
    except Exception:
      pass
    return p_l, p_r, ly0, ry0, max_lata_near, max_lata_far

  def _target_meta_geometry(self, modeldata, target_side):
    """Extract target adjacent lane (laneWidth, distanceToRoadEdge) from SideState or modeldata."""
    lw = getattr(target_side, "lane_width", None)
    re = getattr(target_side, "dist_to_edge", None)
    if lw is None or re is None:
      try:
        meta = modeldata.meta
        is_left = (target_side is self.dh.left)
        if lw is None:
          lw = float(getattr(meta, "laneWidthLeft" if is_left else "laneWidthRight", -1.0))
          if lw <= 0.0:
            lw = None
        if re is None:
          re = float(getattr(meta, "distanceToRoadEdgeLeft" if is_left else "distanceToRoadEdgeRight", -1.0))
          if re <= 0.0:
            re = None
      except Exception:
        pass
    return lw, re

  def _target_meta_ok(self, modeldata, target_side, *, abort_hyst: bool = False, max_lw: float | None = None) -> bool:
    """Fix #6/1N-5 (Fail-Closed): Missing/narrow target lane width/road-edge or abnormal exit-gore widening blocks LC."""
    lw, re = self._target_meta_geometry(modeldata, target_side)
    lw_min, re_min = (2.20, 1.90) if abort_hyst else (2.50, 2.20)
    if lw is None or re is None:
      return False
    if not (math.isfinite(lw) and math.isfinite(re)):
      return False
    if lw < lw_min or re < re_min:
      return False
    if max_lw is not None and lw > max_lw:
      return False
    return True

  def _side_strict_clear(self, side, *, strict_dashed_only: bool = False, carstate=None) -> bool:
    is_left = (side is self.dh.left)
    if is_left:
      far_blocked = self._lr_far_blocked
      cutin_blocked = self._lf_cutin
    else:
      far_blocked = self._rr_far_blocked
      cutin_blocked = self._rf_cutin
    bsd_cs_blocked = False
    if carstate is not None:
      bsd_cs_blocked = bool(
        getattr(carstate, "leftBlindspot" if is_left else "rightBlindspot", False)
        or getattr(carstate, "leftBlindspotOem" if is_left else "rightBlindspotOem", False)
      )
    blue_bus_blocked = (
      is_left
      and (side.lane_line_info_raw // 10 == 3 or self._left_blue_lane_hold_s > 0.0)
    )
    yellow_blocked = (side.lane_line_info_raw // 10 == 2)
    line_ok = (side.lane_line_info_mod == 0) if strict_dashed_only else (side.lane_line_info_mod in (0, 5))
    return (
      side.lane_change_available
      and line_ok
      and not yellow_blocked
      and not blue_bus_blocked
      and not side.side_object_detected
      and not bsd_cs_blocked
      and getattr(side, "bsd_hold_counter", 0) == 0
      and not far_blocked
      and not cutin_blocked
    )

  def _optional_lc_env_ok(self, carstate, modeldata, target_side, *, abort_hyst: bool = False, lane1_return: bool = False):
    v_ego = float(getattr(carstate, "vEgo", 0.0))
    v_kph = v_ego * CV.MS_TO_KPH
    steer_deg = abs(float(getattr(carstate, "steeringAngleDeg", 0.0)))
    tgt_color = target_side.lane_line_info_raw // 10
    if tgt_color == 2 or (self.dh.left.lane_line_info_raw // 10 == 2 and self.dh.right.lane_line_info_raw // 10 == 2):
      return False
    p_l, p_r, ly0, ry0, max_lata_near, max_lata_far = self._model_lane_metrics(modeldata, v_ego)
    avg_p_min = 0.55 if abort_hyst else 0.65
    min_p_min = 0.40 if abort_hyst else 0.50
    w_lo, w_hi = (2.3, 4.4) if abort_hyst else (2.5, 4.2)
    steer_max = self._lin_interp(v_kph, (70.0, 110.0), (14.0, 8.5)) + (3.0 if abort_hyst else 0.0)
    q = max(0.0, min(1.0, self._road_q_ema))
    hyst_add = 0.15 if abort_hyst else 0.0
    if lane1_return:
      near_lim = (0.95 + 0.20 * q) + hyst_add
      far_lim = (1.05 + 0.25 * q) + hyst_add
      curv_lata_max = (0.95 + 0.20 * q) + hyst_add
    else:
      near_lim = (0.85 + 0.20 * q) + hyst_add
      far_lim = (0.95 + 0.25 * q) + hyst_add
      curv_lata_max = (0.85 + 0.20 * q) + hyst_add
    pos_diff_max = 0.65 if abort_hyst else 0.55

    if not (math.isfinite(v_ego) and math.isfinite(steer_deg)) or steer_deg > steer_max:
      return False
    if p_l is None or p_r is None or not (math.isfinite(p_l) and math.isfinite(p_r)):
      return False
    if ((p_l + p_r) * 0.5) < avg_p_min or min(p_l, p_r) < min_p_min:
      return False
    if ly0 is not None and ry0 is not None:
      if not (math.isfinite(ly0) and math.isfinite(ry0)):
        return False
      width = ry0 - ly0
      if not (w_lo <= width <= w_hi):
        return False
    if max_lata_near is not None and ((not math.isfinite(max_lata_near)) or max_lata_near > near_lim):
      return False
    if max_lata_far is not None and ((not math.isfinite(max_lata_far)) or max_lata_far > far_lim):
      return False

    # Cross-check against navi native stockLaneGeometry (0x1B5)
    slg = getattr(carstate, "stockLaneGeometry", None)
    if slg is not None:
      if getattr(slg, "leftValid", False) and ly0 is not None and p_l > 0.5:
        if abs(float(getattr(slg, "leftPositionM", 0.0)) - ly0) > pos_diff_max:
          return False
      if getattr(slg, "rightValid", False) and ry0 is not None and p_r > 0.5:
        if abs(float(getattr(slg, "rightPositionM", 0.0)) - ry0) > pos_diff_max:
          return False
      curv_vals = []
      if getattr(slg, "leftShapeValid", False):
        curv_vals.append(abs(float(getattr(slg, "leftCurvatureInvM", 0.0))))
      if getattr(slg, "rightShapeValid", False):
        curv_vals.append(abs(float(getattr(slg, "rightCurvatureInvM", 0.0))))
      if curv_vals and (sum(curv_vals) / len(curv_vals)) * (v_ego ** 2) > curv_lata_max:
        return False

    _max_lw = (self.cfg.ramp_max_lw_abort_m if abort_hyst else self.cfg.ramp_max_lw_m) if (target_side is self.dh.right) else None
    if not self._target_meta_ok(modeldata, target_side, abort_hyst=abort_hyst, max_lw=_max_lw):
      return False
    return True

  def _start_lc(self, blinker_dir: int, kind: str, *, carstate=None, target_lead=None):
    dh = self.dh
    v_kph = float(getattr(carstate, "vEgo", 25.0)) * CV.MS_TO_KPH if carstate is not None else 90.0
    q = max(0.0, min(1.0, self._road_q_ema))
    if kind == "overtake_left":
      base_preblink = min(2.1, self._lin_interp(v_kph, (75.0, 115.0), (1.7, 2.0)) + (1.0 - q) * 0.20)
      if target_lead is not None and getattr(target_lead, "status", False) and float(getattr(target_lead, "dRel", 999.0)) < 80.0:
        base_preblink = max(base_preblink, 1.85)
    elif kind == "overtake_return":
      base_preblink = min(2.2, self._lin_interp(v_kph, (75.0, 115.0), (1.9, 2.1)) + (1.0 - q) * 0.15)
    else:
      base_preblink = min(2.3, self._lin_interp(v_kph, (75.0, 115.0), (2.0, 2.2)) + (1.0 - q) * 0.15)
    target_s = max(base_preblink, float(getattr(dh, "laneChangeDelay", 0.0)))
    dh.carrot_lane_change_count = int((target_s + 2.0) / DT_MDL)
    dh.carrot_blinker_state = blinker_dir
    self.lc_requested = True
    self.lc_kind = kind
    self._preblink_s = 0.0
    self._preblink_target_s = target_s
    self._preblink_soft_bad_s = 0.0
    self._preblink_orl15_s = 0.0
    self._lead_lost_s = 0.0

  def _right_return_ramp_blocked(self, kind: str, side, return_congestion: bool, check_settle: bool = True) -> bool:
    """SSOT predicate shared across Trigger(overtake_return/lane1_return), preLaneChange, laneChangeStarting, and final_start_gate."""
    is_ot = (kind == "overtake_return")
    ramp_hold = self._ramp_open_hold_ot_s if is_ot else self._ramp_open_hold_s
    stable_s = self._reR_stable_ot_s if is_ot else self._reR_stable_s
    if self._reR_narrow_mem_s > 0.0 or ramp_hold > 0.0 or self._r_static_mem_s > 0.0:
      return True
    if is_ot and return_congestion:
      return True
    if check_settle and (self._lc_reR_settle_s > 0.0 or stable_s < self.cfg.ramp_post_lc_stable_s):
      return True
    if side is not None and not getattr(side, "edge_available", True):
      return True
    return False

  def final_start_gate(self, carstate, modeldata, radarState, side) -> bool:
    """Fix #6/Double-Lock: Final-tick verification right before preLaneChange -> laneChangeStarting."""
    if not self.lc_requested or side is None:
      return False
    if self._preblink_s < self._preblink_target_s:
      return False
    is_left = (side is self.dh.left)
    is_auto_right_ret = (not is_left) and (self.lc_kind in ("overtake_return", "lane1_return"))
    if not self._side_strict_clear(side, strict_dashed_only=is_auto_right_ret, carstate=carstate):
      return False
    if is_auto_right_ret:
      if self._right_return_ramp_blocked(self.lc_kind, side, self._last_return_congestion, check_settle=True):
        return False
    _max_lw_fg = self.cfg.ramp_max_lw_abort_m if is_auto_right_ret else None
    if not self._target_meta_ok(modeldata, side, abort_hyst=True, max_lw=_max_lw_fg):
      return False
    if (getattr(carstate, "naviTunnel", False) or self._tunnel_exit_hold_s > 0.0
        or getattr(carstate, "naviRoundabout", False) or self._wiper_blocked
        or self._last_zone_hard_clear or self._last_fork_near_block
        or self._last_congestion or (not self._last_expressway_road)
        or (not self._last_cruise_active)):
      return False
    v_ego = float(getattr(carstate, "vEgo", 0.0))
    a_ego_fg = float(getattr(carstate, "aEgo", 0.0))
    if (not math.isfinite(v_ego)) or (v_ego * CV.MS_TO_KPH) < self.cfg.hard_clear_min_kph:
      return False
    if (not math.isfinite(a_ego_fg)) or a_ego_fg < (-1.5 if is_left else -0.9):
      return False
    if radarState is None:
      return False
    tgt_lead = radarState.leadLeft if is_left else radarState.leadRight
    min_d = max(55.0, v_ego * 2.2) if is_auto_right_ret else max(35.0, v_ego * 1.5)
    if not self._target_lane_front_safe(tgt_lead, v_ego, min_d, min_speed_kph=40.0, min_ttc=5.0, closing_check=is_auto_right_ret):
      return False
    if is_auto_right_ret and self._right_lead_slow(tgt_lead, self._last_v_cruise_kph, v_ego * CV.MS_TO_KPH):
      return False
    if is_left and self._l_slow_mem_s > 0.0:
      return False
    return True

  def _update_ramp_and_edge_state(self, modeldata):
    dh = self.dh
    if dh.lane_change_state in (LaneChangeState.laneChangeStarting, LaneChangeState.laneChangeFinishing):
      self._lc_reR_settle_s = self.cfg.ramp_lc_settle_s
      self._reR_hist.clear()
      self._reR_narrow_mem_s = 0.0
      self._ramp_open_hold_s = 0.0
      self._ramp_open_hold_ot_s = 0.0
      self._reR_stable_s = 0.0
      self._reR_stable_ot_s = 0.0
    elif self._lc_reR_settle_s > 0.0:
      self._lc_reR_settle_s = max(0.0, self._lc_reR_settle_s - DT_MDL)
      self._reR_hist.clear()
      self._reR_stable_s = 0.0
      self._reR_stable_ot_s = 0.0
    else:
      _lw_r_now, _re_r_now = self._target_meta_geometry(modeldata, dh.right)
      if _re_r_now is not None and math.isfinite(_re_r_now) and _re_r_now > 0.0:
        if _re_r_now < self.cfg.ramp_narrow_edge_m:
          self._reR_narrow_mem_s = max(self._reR_narrow_mem_s, self.cfg.ramp_narrow_hold_s)
        _max_hist = max(2, int(round(self.cfg.ramp_jump_window_s / DT_MDL)))
        self._reR_hist.append(_re_r_now)
        if len(self._reR_hist) > _max_hist:
          self._reR_hist = self._reR_hist[-_max_hist:]
        if len(self._reR_hist) >= 4 and (_re_r_now - min(self._reR_hist)) >= self.cfg.ramp_jump_delta_m:
          self._ramp_open_hold_s = max(self._ramp_open_hold_s, self.cfg.ramp_open_hold_s)
          _ot_wide_dashed_ok = (
            min(self._reR_hist) >= 4.8
            and _re_r_now >= 5.0
            and dh.right.lane_line_info_mod == 0
            and _lw_r_now is not None and math.isfinite(_lw_r_now) and _lw_r_now <= self.cfg.ramp_max_lw_m
          )
          if not _ot_wide_dashed_ok:
            self._ramp_open_hold_ot_s = max(self._ramp_open_hold_ot_s, self.cfg.ramp_open_hold_s)
        if self._reR_narrow_mem_s <= 0.0 and self._ramp_open_hold_s <= 0.0:
          self._reR_stable_s = min(10.0, self._reR_stable_s + DT_MDL)
        else:
          self._reR_stable_s = 0.0
        if self._reR_narrow_mem_s <= 0.0 and self._ramp_open_hold_ot_s <= 0.0:
          self._reR_stable_ot_s = min(10.0, self._reR_stable_ot_s + DT_MDL)
        else:
          self._reR_stable_ot_s = 0.0
      else:
        self._reR_stable_s = 0.0
        self._reR_stable_ot_s = 0.0
    if dh.left.lane_line_info_raw // 10 == 3:
      self._left_blue_lane_hold_s = 3.0
    else:
      self._left_blue_lane_hold_s = max(0.0, self._left_blue_lane_hold_s - DT_MDL)

  def _update_side_lead_memories(self, radarState, v_cruise_kph: float, v_ego_kph: float, eff_ref_kph: float) -> bool:
    r_lead_slow_now = self._right_lead_slow(radarState.leadRight, v_cruise_kph, v_ego_kph)
    _lr_obj = radarState.leadRight
    if getattr(_lr_obj, "status", False):
      _lr_d_st = float(getattr(_lr_obj, "dRel", 999.0))
      _lr_v_st = float(getattr(_lr_obj, "vLead", 0.0)) * CV.MS_TO_KPH
      if math.isfinite(_lr_d_st) and math.isfinite(_lr_v_st) and _lr_d_st < 110.0 and _lr_v_st < self.cfg.right_static_max_kph:
        self._r_static_mem_s = max(self._r_static_mem_s, self.cfg.right_static_hold_s)
    _ll_obj = radarState.leadLeft
    if getattr(_ll_obj, "status", False):
      _ll_d_tr = float(getattr(_ll_obj, "dRel", 999.0))
      _ll_v_tr = float(getattr(_ll_obj, "vLead", 0.0)) * CV.MS_TO_KPH
      if math.isfinite(_ll_d_tr) and math.isfinite(_ll_v_tr) and _ll_d_tr < 120.0:
        if _ll_v_tr < (eff_ref_kph * 0.93) or (_ll_v_tr < (v_ego_kph + 5.0) and _ll_d_tr < 95.0):
          self._l_slow_mem_s = max(self._l_slow_mem_s, self.cfg.left_slow_mem_s)
    r_slow_mem_arm_ok = (
      (not self._overtake_pending)
      and ((not self._overtake_in_left) or self._ot_bsd_or_rr_seen or self._overtake_elapsed_s >= 20.0)
    )
    if r_lead_slow_now and r_slow_mem_arm_ok:
      is_ot_ret_ctx = bool(self._overtake_in_left or self._overtake_returning or self.lc_kind == "overtake_return")
      self._r_slow_mem_s = max(self._r_slow_mem_s, self.cfg.right_slow_mem_ot_s if is_ot_ret_ctx else self.cfg.right_slow_mem_l1_s)
      self._r_clear_s = 0.0
    elif r_lead_slow_now or self._r_slow_mem_s > 0.0:
      self._r_clear_s = 0.0
    else:
      self._r_clear_s = min(10.0, self._r_clear_s + DT_MDL)
    return r_lead_slow_now

  def update(self, carstate, modeldata, radarState, carrotMan, lateral_active, driver_st, stalk_press, atc_enabled, atc_pre_lane_move):
    dh = self.dh
    if not (self.auto_overtake or self.keep_right_lane1_return):
      if self.lc_requested:
        self._abort_preblink(is_overtake=False, restore_overtake_return=False)
      self.clear_overtake_all()
      return
    if radarState is None:
      if self.lc_requested:
        self._abort_preblink(is_overtake=False, restore_overtake_return=False)
      self.clear_overtake_all()
      return

    # Decrement timers
    self._gas_grace_s = max(0.0, self._gas_grace_s - DT_MDL)
    self._overtake_cooldown_s = max(0.0, self._overtake_cooldown_s - DT_MDL)
    self._return_retry_cd_s = max(0.0, self._return_retry_cd_s - DT_MDL)
    self._lane1_manual_grace_s = max(0.0, self._lane1_manual_grace_s - DT_MDL)
    self._red_signal_grace_s = max(0.0, self._red_signal_grace_s - DT_MDL)
    self._l1_right_busy_s = max(0.0, self._l1_right_busy_s - DT_MDL)
    self._r_slow_mem_s = max(0.0, self._r_slow_mem_s - DT_MDL)
    self._r_static_mem_s = max(0.0, self._r_static_mem_s - DT_MDL)
    self._l_slow_mem_s = max(0.0, self._l_slow_mem_s - DT_MDL)
    self._merge_hold_s = max(0.0, self._merge_hold_s - DT_MDL)
    self._reR_narrow_mem_s = max(0.0, self._reR_narrow_mem_s - DT_MDL)
    self._ramp_open_hold_s = max(0.0, self._ramp_open_hold_s - DT_MDL)
    self._ramp_open_hold_ot_s = max(0.0, self._ramp_open_hold_ot_s - DT_MDL)
    self._update_ramp_and_edge_state(modeldata)

    # 1. Rear radar (with Fix #1 1-tick fail-safe & Fix #8 persistent saturation) & front cut-in
    lr_dist = float(getattr(carstate, "leftRearLongDist", 0.0))
    rr_dist = float(getattr(carstate, "rightRearLongDist", 0.0))
    lr_lat = float(getattr(carstate, "leftRearLatDist", 0.0))
    rr_lat = float(getattr(carstate, "rightRearLatDist", 0.0))
    (self._lr_prev_dist, self._lr_vel_ema, self._lr_zero_s, self._lr_sat_s,
     self._lr_rec_s, self._lr_rec_sat_s, self._lr_receding_sat,
     self._lr_far_blocked, self._lr_urgent_blocked) = self._update_rear_radar_side(
      lr_dist, lr_lat, self._lr_prev_dist, self._lr_vel_ema, self._lr_zero_s,
      self._lr_sat_s, self._lr_rec_s, self._lr_rec_sat_s, self._lr_receding_sat,
      self._lr_far_blocked, self._lr_urgent_blocked,
    )
    (self._rr_prev_dist, self._rr_vel_ema, self._rr_zero_s, self._rr_sat_s,
     self._rr_rec_s, self._rr_rec_sat_s, self._rr_receding_sat,
     self._rr_far_blocked, self._rr_urgent_blocked) = self._update_rear_radar_side(
      rr_dist, rr_lat, self._rr_prev_dist, self._rr_vel_ema, self._rr_zero_s,
      self._rr_sat_s, self._rr_rec_s, self._rr_rec_sat_s, self._rr_receding_sat,
      self._rr_far_blocked, self._rr_urgent_blocked,
    )
    steer_deg = float(getattr(carstate, "steeringAngleDeg", 0.0))
    self._lf_hist, self._lf_cutin = self._update_front_cutin(
      float(getattr(carstate, "leftLongDist", 0.0)), float(getattr(carstate, "leftLatDist", 0.0)), self._lf_hist, steer_deg
    )
    self._rf_hist, self._rf_cutin = self._update_front_cutin(
      float(getattr(carstate, "rightLongDist", 0.0)), float(getattr(carstate, "rightLatDist", 0.0)), self._rf_hist, steer_deg
    )

    # 2. Wiper high guard (Fix #9)
    if self._cs_has_wiper is None:
      sch = getattr(carstate, "schema", None)
      fnames = getattr(sch, "fieldnames", None) if sch is not None else None
      self._cs_has_wiper = ("wiperSpeed" in fnames) if fnames is not None else hasattr(carstate, "wiperSpeed")
    wiper_high = (int(getattr(carstate, "wiperSpeed", 0)) >= 2) if self._cs_has_wiper else False
    if wiper_high:
      self._wiper_high_s += DT_MDL
      self._wiper_calm_s = 0.0
      if self._wiper_high_s >= self.cfg.wiper_high_confirm_s:
        self._wiper_blocked = True
    else:
      self._wiper_high_s = 0.0
      self._wiper_calm_s += DT_MDL
      if self._wiper_calm_s >= self.cfg.wiper_calm_release_s:
        self._wiper_blocked = False

    # 3~5. Standardized cross-branch snapshot via rmta_adapter
    snap = extract_road_snapshot(carstate, carrotMan, dh, atc_enabled, atc_pre_lane_move, arterial_road_mode=self.arterial_road_mode)
    if snap.traffic_red and (not snap.is_motorway) and (not snap.is_controlled):
      self._red_signal_grace_s = 12.0
    v_ego = snap.v_ego
    v_ego_kph = snap.v_ego_kph
    p_l_m, p_r_m, ly0_m, ry0_m, max_lata_near_m, _ = self._model_lane_metrics(modeldata, v_ego)
    if p_l_m is not None and p_r_m is not None:
      raw_q = max(0.0, min(1.0, 0.5 * (p_l_m + p_r_m)))
      alpha = 0.20 if raw_q < self._road_q_ema else 0.025
      self._road_q_ema = (1.0 - alpha) * self._road_q_ema + alpha * raw_q

    cruise_active = snap.cruise_active
    self._last_cruise_active = cruise_active
    v_cruise_kph = snap.v_cruise_kph
    self._last_v_cruise_kph = v_cruise_kph
    _eff_ref_kph = v_cruise_kph
    _navi_atc_busy_early = snap.atc_busy or snap.external_lc_busy
    _driver_lc_now = (
      (not self.lc_requested)
      and (not self._overtake_pending)
      and (not self._overtake_returning)
      and (not _navi_atc_busy_early)
      and (dh.lane_change_state in (LaneChangeState.laneChangeStarting, LaneChangeState.laneChangeFinishing))
    )
    if self._prev_driver_lc_active and dh.lane_change_state == LaneChangeState.off:
      self._overtake_cooldown_s = max(self._overtake_cooldown_s, self.cfg.manual_lc_cooldown_s)
    self._prev_driver_lc_active = _driver_lc_now
    cruise_dropped = (self._prev_v_cruise_kph >= 10.0 and v_cruise_kph < (self._prev_v_cruise_kph - 0.5))
    self._prev_v_cruise_kph = v_cruise_kph
    a_ego = snap.a_ego

    if snap.gas_pressed:
      self._gas_grace_s = self.cfg.gas_grace_s
    if snap.steering_pressed:
      self._steer_pressed_s = min(5.0, self._steer_pressed_s + DT_MDL)
    else:
      self._steer_pressed_s = 0.0

    navi_atc_busy = snap.atc_busy or snap.external_lc_busy
    tunnel = snap.tunnel
    if tunnel:
      self._tunnel_exit_hold_s = self.cfg.tunnel_exit_hold_s
    else:
      self._tunnel_exit_hold_s = max(0.0, self._tunnel_exit_hold_s - DT_MDL)
    tunnel_or_exit = tunnel or (self._tunnel_exit_hold_s > 0.0)
    roundabout = snap.roundabout
    hazard = snap.hazard
    jtype = snap.jtype
    jdist = snap.jdist
    frw_info = snap.frw_info
    fork_near_block = bool(
      (jtype == 1 and 0.0 <= jdist <= self.cfg.fork_block_dist_m)
      or frw_info > 0
      or (carrotMan is not None and int(getattr(carrotMan, "xTurnInfo", -1)) in (1, 2, 3, 4, 6)
          and 0.0 <= float(getattr(carrotMan, "xDistToTurn", 9999.0)) <= self.cfg.fork_block_dist_m)
    )
    if jtype == 2 and 0.0 <= jdist <= self.cfg.merge_block_dist_m:
      self._merge_hold_s = max(self._merge_hold_s, self.cfg.merge_hold_s)

    if 1.0 <= snap.road_limit_kph <= self.cfg.low_limit_zone_kph:
      self._low_limit_s = min(10.0, self._low_limit_s + DT_MDL)
    else:
      self._low_limit_s = 0.0
    low_limit_zone = (self._low_limit_s >= self.cfg.low_limit_debounce_s)

    cam_state = self._read_cam_state()
    zone_hard_clear = bool(
      cam_state == "H"
      or low_limit_zone
      or snap.section_active
      or snap.school_zone
      or (0.0 < snap.speed_bump_dist < 250.0)
    )
    cam_pause_only = (cam_state == "P")

    is_motorway = snap.is_motorway
    expressway_road = snap.expressway_road
    congestion = (v_cruise_kph >= self.cfg.min_cruise_kph) and (v_ego_kph < (v_cruise_kph * self.cfg.congestion_ratio))
    return_congestion = (v_cruise_kph >= self.cfg.min_cruise_kph) and (v_ego_kph < (v_cruise_kph * self.cfg.return_congestion_ratio))

    self._last_zone_hard_clear = zone_hard_clear
    self._last_fork_near_block = fork_near_block
    self._last_congestion = congestion
    self._last_return_congestion = return_congestion
    self._last_expressway_road = expressway_road

    if driver_st != BLINKER_NONE or stalk_press != BLINKER_NONE or self._steer_pressed_s >= 1.5:
      self._lane1_cruise_s = 0.0
      self._lane1_hold_blocked_s = 0.0
      self._lane1_clear_s = 0.0
      self._climb_locked = False

    # Immediate full yield on driver intervention / brake / hazard / roundabout / navi ATC / zone hard-clear
    driver_intervened = (
      snap.brake_pressed
      or driver_st != BLINKER_NONE
      or stalk_press != BLINKER_NONE
      or cruise_dropped
    )
    if (not lateral_active or (not cruise_active) or hazard or roundabout or snap.trailer_connected
        or navi_atc_busy or driver_intervened):
      self._low_speed_lead_s = 0.0
      self._mid_speed_lead_s = 0.0
      self._preempt_lead_s = 0.0
      self._lane1_cruise_s = 0.0
      self._lane1_hold_blocked_s = 0.0
      self._lane1_clear_s = 0.0
      self._left_clear_s = 0.0
      if driver_intervened and (self.lc_requested or self.overtake_active):
        self.on_driver_cancel()
      else:
        if self.lc_requested:
          self._abort_preblink(is_overtake=False, restore_overtake_return=False)
        self.clear_overtake_all()
      if not lateral_active:
        self._climb_locked = False
      return

    r_lead_slow_now = self._update_side_lead_memories(radarState, v_cruise_kph, v_ego_kph, _eff_ref_kph)

    if self._overtake_in_left:
      self._overtake_elapsed_s += DT_MDL

    # 6. preLaneChange live safety & environment re-check (every tick!)
    if self.lc_requested and dh.lane_change_state == LaneChangeState.preLaneChange:
      self._preblink_s += DT_MDL
      is_left_req = (dh.carrot_blinker_state == BLINKER_LEFT)
      tgt_side = dh.left if is_left_req else dh.right
      tgt_lead = radarState.leadLeft if is_left_req else radarState.leadRight
      rear_blk = self._lr_far_blocked if is_left_req else self._rr_far_blocked
      cutin_blk = self._lf_cutin if is_left_req else self._rf_cutin
      is_auto_right_pb = (not is_left_req) and (self.lc_kind in ("overtake_return", "lane1_return"))
      min_pb_d = max(55.0, v_ego * 2.2) if is_auto_right_pb else max(35.0, v_ego * 1.5)
      front_ok = self._target_lane_front_safe(
        tgt_lead, v_ego, min_pb_d, min_speed_kph=40.0, min_ttc=5.0, closing_check=is_auto_right_pb
      )
      if front_ok and is_auto_right_pb and (r_lead_slow_now or self._r_static_mem_s > 0.0):
        if r_lead_slow_now:
          self._r_slow_mem_s = max(self._r_slow_mem_s, self.cfg.right_slow_mem_ot_s if self.lc_kind == "overtake_return" else self.cfg.right_slow_mem_l1_s)
          self._r_clear_s = 0.0
        front_ok = False
      if front_ok and (self.lc_kind == "overtake_left"):
        if self._l_slow_mem_s > 0.0:
          front_ok = False
        elif getattr(tgt_lead, "status", False):
          _ll_d_pb = float(getattr(tgt_lead, "dRel", 999.0))
          _ll_v_pb = float(getattr(tgt_lead, "vLead", 0.0)) * CV.MS_TO_KPH
          _lead1_v_pb = (float(getattr(radarState.leadOne, "vLead", 0.0)) * CV.MS_TO_KPH) if getattr(radarState.leadOne, "status", False) else 0.0
          if math.isfinite(_ll_d_pb) and math.isfinite(_ll_v_pb) and _ll_d_pb < max(75.0, v_ego * 2.5):
            if _ll_v_pb < (_lead1_v_pb + 5.0) or _ll_v_pb < (_eff_ref_kph * 0.90):
              front_ok = False
      side_hazard = (
        tgt_side.side_object_detected
        or getattr(tgt_side, "bsd_hold_counter", 0) > 0
        or getattr(carstate, "leftBlindspot" if is_left_req else "rightBlindspot", False)
        or getattr(carstate, "leftBlindspotOem" if is_left_req else "rightBlindspotOem", False)
        or rear_blk or cutin_blk
      )
      decel_bad = (
        self._overtake_decel_bad(a_ego, radarState.leadOne, v_ego, entry=False)
        if self.lc_kind == "overtake_left" else (a_ego < -0.7)
      )
      solid_line_now = tgt_side.lane_line_info_mod not in (0, 5)
      if is_auto_right_pb and tgt_side.lane_line_info_mod == 5:
        self._preblink_orl15_s += DT_MDL
      else:
        self._preblink_orl15_s = 0.0
      orl15_ramp_bad = is_auto_right_pb and (self._preblink_orl15_s >= self.cfg.preblink_orl15_debounce_s)
      ramp_bad_pb = is_auto_right_pb and self._right_return_ramp_blocked(
        self.lc_kind, tgt_side, return_congestion, check_settle=True
      )
      yellow_now = (tgt_side.lane_line_info_raw // 10) == 2
      blue_bus_now = is_left_req and ((tgt_side.lane_line_info_raw // 10) == 3)
      driver_cancel_lc = (self._steer_pressed_s >= self.cfg.steer_cancel_s)
      _cong_pb = return_congestion if (self.lc_kind == "overtake_return") else congestion
      hard_bad = (
        tunnel_or_exit or self._wiper_blocked or zone_hard_clear or fork_near_block
        or (not expressway_road) or (v_ego_kph < self.cfg.hard_clear_min_kph) or _cong_pb
        or side_hazard or not front_ok
        or yellow_now or solid_line_now or orl15_ramp_bad or ramp_bad_pb or blue_bus_now or driver_cancel_lc
        or decel_bad
      )
      if hard_bad:
        if driver_cancel_lc:
          self.on_driver_cancel()
        else:
          was_ot_ret = (self.lc_kind == "overtake_return")
          self._abort_preblink(is_overtake=(self.lc_kind == "overtake_left"), restore_overtake_return=was_ot_ret)
        return
      env_ok = self._optional_lc_env_ok(carstate, modeldata, tgt_side, abort_hyst=True, lane1_return=(self.lc_kind == "lane1_return"))
      if not env_ok:
        self._preblink_soft_bad_s += DT_MDL
        if self._preblink_soft_bad_s >= 0.30:
          was_ot_ret = (self.lc_kind == "overtake_return")
          self._abort_preblink(is_overtake=(self.lc_kind == "overtake_left"), restore_overtake_return=was_ot_ret)
          return
      else:
        self._preblink_soft_bad_s = 0.0

    # 7. Fix #2/#3/#4/#5: Unified laneChangeStarting <= 1.2s (pre-crossing) abort & return-to-lane guard
    # Applies to ALL 3 modes: overtake_left, overtake_return, lane1_return!
    if (self.lc_requested
        and self.lc_kind in ("overtake_left", "overtake_return", "lane1_return")
        and dh.lane_change_state == LaneChangeState.laneChangeStarting
        and dh.lane_change_timer <= self.cfg.lc_starting_abort_max_s
        and snap.crossing_since < 0.0):
      is_left_st = (dh.lane_change_direction == LaneChangeDirection.left)
      tgt_side_st = dh.left if is_left_st else dh.right
      tgt_lead_st = radarState.leadLeft if is_left_st else radarState.leadRight
      rear_blk_st = self._lr_far_blocked if is_left_st else self._rr_far_blocked
      cutin_blk_st = self._lf_cutin if is_left_st else self._rf_cutin
      bsd_st = (
        tgt_side_st.side_object_detected
        or getattr(tgt_side_st, "bsd_hold_counter", 0) > 0
        or getattr(carstate, "leftBlindspot" if is_left_st else "rightBlindspot", False)
        or getattr(carstate, "leftBlindspotOem" if is_left_st else "rightBlindspotOem", False)
        or rear_blk_st or cutin_blk_st
      )
      tgt_front_emer = bool(
        getattr(tgt_lead_st, "status", False)
        and (float(getattr(tgt_lead_st, "aLead", 0.0)) <= -1.5 or float(getattr(tgt_lead_st, "dRel", 999.0)) < 25.0)
      )
      is_auto_right_st = (not is_left_st) and (self.lc_kind in ("overtake_return", "lane1_return"))
      line_bad_st = (
        (tgt_side_st.lane_line_info_mod != 0 if is_auto_right_st else tgt_side_st.lane_line_info_mod not in (0, 5))
        or (tgt_side_st.lane_line_info_raw // 10) == 2
        or (is_left_st and (tgt_side_st.lane_line_info_raw // 10) == 3)
      )
      slow_right_st = (not is_left_st) and (r_lead_slow_now or self._r_static_mem_s > 0.0)
      _left_slow_st = False
      if is_left_st and self.lc_kind == "overtake_left" and getattr(tgt_lead_st, "status", False):
        _ll_d_st = float(getattr(tgt_lead_st, "dRel", 999.0))
        _ll_v_st = float(getattr(tgt_lead_st, "vLead", 0.0)) * CV.MS_TO_KPH
        _lead1_v_st = (float(getattr(radarState.leadOne, "vLead", 0.0)) * CV.MS_TO_KPH) if getattr(radarState.leadOne, "status", False) else 0.0
        if math.isfinite(_ll_d_st) and math.isfinite(_ll_v_st) and _ll_d_st < max(65.0, v_ego * 2.4):
          if _ll_v_st < (_lead1_v_st + 5.0) or _ll_v_st < (_eff_ref_kph * 0.90):
            _left_slow_st = True
      ramp_bad_st = is_auto_right_st and self._right_return_ramp_blocked(
        self.lc_kind, tgt_side_st, False, check_settle=False
      )
      meta_bad_st = not self._target_meta_ok(
        modeldata, tgt_side_st, abort_hyst=True,
        max_lw=(self.cfg.ramp_max_lw_abort_m if is_auto_right_st else None),
      )
      env_hard_st = tunnel_or_exit or fork_near_block or zone_hard_clear or (not expressway_road)
      if bsd_st or tgt_front_emer or line_bad_st or slow_right_st or _left_slow_st or ramp_bad_st or meta_bad_st or env_hard_st:
        # Verify car center has not drifted past lane boundary before aborting back into own lane
        geom_safe_abort = (
          (ly0_m is not None and ry0_m is not None
           and math.isfinite(ly0_m) and math.isfinite(ry0_m)
           and abs(0.5 * (ly0_m + ry0_m)) < 0.55
           and (abs(ly0_m) if is_left_st else abs(ry0_m)) >= 1.15)
          or ((ly0_m is None or ry0_m is None) and dh.lane_change_timer <= 0.6)
        )
        if geom_safe_abort:
          was_ot_left = (self.lc_kind == "overtake_left")
          was_ot_ret = (self.lc_kind == "overtake_return")
          if slow_right_st:
            self._r_slow_mem_s = max(self._r_slow_mem_s, self.cfg.right_slow_mem_ot_s if was_ot_ret else self.cfg.right_slow_mem_l1_s)
            self._r_clear_s = 0.0
          dh.lane_change_state = LaneChangeState.off
          dh.lane_change_direction = LaneChangeDirection.none
          dh.lane_change_timer = 0.0
          dh.lane_change_ll_prob = 1.0
          # 1m Fix: NEVER restore _overtake_in_left after laneChangeStarting abort (prevents tunnel/solid-line ghost state).
          self._abort_preblink(is_overtake=was_ot_left, restore_overtake_return=False)
          if was_ot_ret:
            self.clear_overtake_all()
          return

    # 8. Track active overtake_return lifecycle
    if self._overtake_returning:
      if dh.lane_change_state == LaneChangeState.laneChangeStarting:
        self._overtake_return_lc_started = True
      elif dh.lane_change_state == LaneChangeState.laneChangeFinishing:
        self._overtake_return_lc_started = True
        self._overtake_return_crossed = True
      elif dh.lane_change_state == LaneChangeState.off and not self.lc_requested:
        if self._overtake_return_crossed or self._overtake_return_lc_started:
          # 1n Fix 1N-1: Never revive ghost _overtake_in_left after laneChangeStarting externally aborts.
          self.clear_overtake_all()
          self._overtake_cooldown_s = max(self._overtake_cooldown_s, self.cfg.overtake_cooldown_s)
        else:
          self._overtake_returning = False
          self._overtake_return_lc_started = False
          self._overtake_return_crossed = False
          self._overtake_in_left = True
          self._right_return_clear_s = 0.0
          self._return_retry_cd_s = max(self._return_retry_cd_s, self.cfg.return_retry_cooldown_s)

    # 9. Expressway confirmation timer & hard-clear gate (expressway_road/congestion computed above)
    road_ok = (not tunnel_or_exit and not zone_hard_clear and not self._wiper_blocked and v_ego_kph >= self.cfg.road_ok_min_kph and expressway_road)
    confirm_s = 3.0 if is_motorway else 5.0
    self._highway_ok_s = min(confirm_s + 1.0, self._highway_ok_s + DT_MDL) if road_ok else 0.0

    arterial_red_grace = (self._red_signal_grace_s > 0.0) and (not is_motorway) and (not snap.is_controlled)
    if self._highway_ok_s < confirm_s or self._gas_grace_s > 0.0 or arterial_red_grace or zone_hard_clear or congestion:
      self._low_speed_lead_s = 0.0
      self._mid_speed_lead_s = 0.0
      self._preempt_lead_s = 0.0
      self._lane1_cruise_s = 0.0
      self._left_clear_s = 0.0
      # Hard-clear overtake, preblink & boost on tunnel / zone_hard_clear / non-expressway / <55kph / congestion / wiper
      if tunnel or zone_hard_clear or (not expressway_road) or v_ego_kph < self.cfg.hard_clear_min_kph or congestion or self._wiper_blocked:
        if self.lc_requested:
          self._abort_preblink(is_overtake=(self.lc_kind == "overtake_left"), restore_overtake_return=False)
        self.clear_overtake_all()
      else:
        self._set_overtake_shm(
          self.overtake_active and (not cam_pause_only) and (not fork_near_block)
          and (not self._overtake_returning)
          and (self._overtake_lc_started or self._overtake_in_left)
          and (self._overtake_elapsed_s < self.cfg.overtake_boost_max_s)
        )
      return

    # True Lane 1 detection
    lw_l_meta, re_l_meta = self._target_meta_geometry(modeldata, dh.left)
    l1_true_lane1 = (
      lw_l_meta is not None and re_l_meta is not None
      and 0.0 < lw_l_meta < 2.20
      and 0.0 < re_l_meta < 2.00
    )

    lead = radarState.leadOne
    lead_l = radarState.leadLeft
    lead_r = radarState.leadRight

    # 10. Auto Overtake state machine (Way-B: NO 60s timeout!)
    if self.auto_overtake and (not fork_near_block or self._overtake_pending or self._overtake_in_left or self._overtake_returning):
      if self._overtake_pending:
        self._overtake_pending_s += DT_MDL
        self._lead_lost_s = (self._lead_lost_s + DT_MDL) if not lead.status else 0.0
        left_front_ok = self._target_lane_front_safe(lead_l, v_ego, max(35.0, v_ego * 1.5), min_speed_kph=40.0, min_ttc=5.0)
        ot_side_haz = (
          dh.left.side_object_detected
          or getattr(dh.left, "bsd_hold_counter", 0) > 0
          or getattr(carstate, "leftBlindspot", False)
          or getattr(carstate, "leftBlindspotOem", False)
          or self._lr_far_blocked
          or self._lf_cutin
        )
        abort_pre_lc = (
          self._overtake_decel_bad(a_ego, lead, v_ego, entry=False)
          or self._lead_lost_s >= 0.30
          or not left_front_ok
          or ot_side_haz
        )
        if dh.lane_change_state == LaneChangeState.laneChangeStarting:
          self._overtake_lc_started = True
        elif dh.lane_change_state == LaneChangeState.laneChangeFinishing:
          self._overtake_lc_started = True
          self._overtake_lc_crossed = True
        elif self._overtake_lc_started and dh.lane_change_state == LaneChangeState.off:
          if self._overtake_lc_crossed:
            self._overtake_pending = False
            self._overtake_pending_s = 0.0
            self._overtake_lc_started = False
            self._overtake_lc_crossed = False
            self._overtake_in_left = True
            self._overtake_elapsed_s = 0.0
            self._right_return_clear_s = 0.0
            self._ot_rel_adv_cons = 0.0
            self._ot_bsd_or_rr_seen = False
            self._ot_rr_clear_s = 0.0
            self._ot_open_clear_s = 0.0
            self._ot_escape_clear_s = 0.0
            self._ot_was_in_lane1 = False
            self._ot_in_l1_s = 0.0
            self._ot_not_l1_s = 0.0
          else:
            self.clear_overtake_all()
            self._overtake_cooldown_s = max(self._overtake_cooldown_s, self.cfg.driver_cancel_cooldown_s)
        elif (not self._overtake_lc_started) and (
          abort_pre_lc
          or (not self.lc_requested and dh.lane_change_state == LaneChangeState.off)
          or self._overtake_pending_s >= max(4.5, self._preblink_target_s + 2.5)
        ):
          self._abort_preblink(is_overtake=True)

      elif self._overtake_in_left:
        # 1n Fix 1N-7: Faster driver steer cancel (0.30s) & hard ceiling (180s) against 3~4 lane ghost state
        if self._steer_pressed_s >= self.cfg.steer_cancel_s:
          self.clear_overtake_all()
          self._lane1_manual_grace_s = max(self._lane1_manual_grace_s, self.cfg.lane1_manual_grace_s)
          return
        if self._overtake_elapsed_s >= self.cfg.overtake_max_hold_s:
          self.clear_overtake_all()
          return
        # 1m Fix 1: Lane-1 transition latch self-heal against ghost overtake state
        # Only clears if car was confirmed in True Lane 1 (>=1.0s) AND later sees a full white-dashed lane on left (>=2.5s),
        # so 3-4 lane highway overtakes and Lane-1 emergency bays / wide medians never false-clear.
        if l1_true_lane1:
          self._ot_in_l1_s = min(5.0, self._ot_in_l1_s + DT_MDL)
          self._ot_not_l1_s = 0.0
          if self._ot_in_l1_s >= self.cfg.l1_latch_confirm_s:
            self._ot_was_in_lane1 = True
        elif self._ot_was_in_lane1:
          left_full_dashed = (
            lw_l_meta is not None and re_l_meta is not None
            and lw_l_meta >= 2.60 and re_l_meta >= 2.80
            and dh.left.lane_line_info_raw == 10
          )
          if left_full_dashed:
            self._ot_not_l1_s += DT_MDL
            if self._ot_not_l1_s >= self.cfg.l1_latch_clear_s:
              self.clear_overtake_all()
              return
          else:
            self._ot_not_l1_s = max(0.0, self._ot_not_l1_s - DT_MDL)
        else:
          self._ot_in_l1_s = 0.0

        # Way-B: No 60s timeout! Stay in overtake_in_left until Pass-Confirm / Open-Fast / Escape return or explicit cancel/hard-clear.
        self._low_speed_lead_s = 0.0
        self._mid_speed_lead_s = 0.0
        self._preempt_lead_s = 0.0

        # Live target accel tracking + conservative unseen relative advance integral
        if getattr(lead_r, "status", False) and float(getattr(lead_r, "dRel", 999.0)) < max(110.0, self._ot_d0 + 25.0):
          _lr_v_live = float(getattr(lead_r, "vLead", 0.0))
          if math.isfinite(_lr_v_live) and _lr_v_live > self._ot_v_track:
            self._ot_v_track = _lr_v_live
        _v_est_unseen = max(self._ot_v_track, self._ot_v0 + self.cfg.open_fast_unseen_accel_ms)
        self._ot_rel_adv_cons = max(0.0, self._ot_rel_adv_cons + (v_ego - _v_est_unseen) * DT_MDL)

        rr_d_ot = float(getattr(carstate, "rightRearLongDist", 0.0) or 0.0)
        r_bsd_any = bool(getattr(carstate, "rightBlindspot", False) or getattr(carstate, "rightBlindspotOem", False))
        bsd_or_rr_now = bool(r_bsd_any or (0.0 < rr_d_ot < 15.0))
        if bsd_or_rr_now:
          self._ot_bsd_or_rr_seen = True
          self._ot_rr_clear_s = 0.0
        elif self._ot_bsd_or_rr_seen and (not r_bsd_any) and (rr_d_ot == 0.0 or rr_d_ot >= 15.0):
          self._ot_rr_clear_s += DT_MDL

        pass_confirmed = bool(self._ot_bsd_or_rr_seen and self._ot_rr_clear_s >= self.cfg.pass_confirm_clear_s)

        # Track 2: Safe open-Lane-2 fast return (when overtaken target never appeared on BSD/rRR)
        open_l2_now = (
          (not r_bsd_any)
          and (not self._rr_far_blocked)
          and (rr_d_ot == 0.0 or rr_d_ot >= 20.0)
          and (not getattr(lead_r, "status", False) or float(getattr(lead_r, "dRel", 999.0)) >= self.cfg.open_fast_lead_r_min_m)
          and dh.right.lane_change_available
        )
        if open_l2_now:
          self._ot_open_clear_s += DT_MDL
        else:
          self._ot_open_clear_s = 0.0
        _v_req_fast = max(self._ot_v_track + 2.5, (v_cruise_kph - 2.0) / CV.MS_TO_KPH)
        open_fast_ok = bool(
          (not self._ot_bsd_or_rr_seen)
          and self._overtake_elapsed_s >= self.cfg.open_fast_min_stay_s
          and self._ot_rel_adv_cons >= (min(self._ot_d0, self.cfg.open_fast_max_d0_m) + self.cfg.open_fast_margin_m)
          and v_ego >= _v_req_fast
          and self._ot_open_clear_s >= self.cfg.open_fast_clear_s
        )

        v_esc_req = max(
          self._ot_v_track + 1.5,
          min(
            self._ot_v0 + (15.0 / CV.MS_TO_KPH),
            max(self._ot_v0 + (5.0 / CV.MS_TO_KPH), (v_cruise_kph - 2.0) / CV.MS_TO_KPH),
          ),
        )
        escape_clear_now = (
          (not r_bsd_any)
          and (not self._rr_far_blocked)
          and (rr_d_ot == 0.0 or rr_d_ot >= 20.0)
          and not (getattr(lead_r, "status", False) and float(getattr(lead_r, "dRel", 999.0)) <= 60.0)
          and (v_ego >= v_esc_req)
          and dh.right.lane_change_available
        )
        if self._overtake_elapsed_s >= self.cfg.escape_elapsed_s and not pass_confirmed and escape_clear_now:
          self._ot_escape_clear_s += DT_MDL
        else:
          self._ot_escape_clear_s = 0.0
        pass_ok = pass_confirmed or open_fast_ok or (self._ot_escape_clear_s >= self.cfg.escape_clear_s)
        min_r_front = max(65.0, v_ego * 2.8)
        right_front_ok = self._target_lane_front_safe(
          lead_r, v_ego, min_r_front, min_speed_kph=40.0, min_ttc=5.0, closing_check=True
        )
        if right_front_ok and (r_lead_slow_now or self._r_slow_mem_s > 0.0 or self._r_static_mem_s > 0.0 or self._r_clear_s < self.cfg.right_clear_confirm_s):
          right_front_ok = False
        ot_l1_close_lead = bool(getattr(lead, "status", False) and float(getattr(lead, "dRel", 999.0)) < max(85.0, v_ego * 3.5))
        return_env_ok = self._optional_lc_env_ok(carstate, modeldata, dh.right, abort_hyst=False)
        min_ot_stay_s = self.cfg.pass_confirm_min_stay_s if pass_confirmed else self._lin_interp(v_ego_kph, (70.0, 100.0), (6.5, 5.5))
        ramp_blocked_ret = self._right_return_ramp_blocked(
          "overtake_return", dh.right, return_congestion, check_settle=True
        )
        can_return_right = (
          pass_ok
          and not ot_l1_close_lead
          and not self._wiper_blocked
          and not ramp_blocked_ret
          and self._merge_hold_s <= 0.0
          and return_env_ok
          and a_ego >= -0.7
          and not fork_near_block
          and self._return_retry_cd_s <= 0.0
          and dh.lane_change_state == LaneChangeState.off
          and dh.carrot_lane_change_count == 0
          and self._overtake_elapsed_s >= min_ot_stay_s
          and self._side_strict_clear(dh.right, strict_dashed_only=True, carstate=carstate)
          and getattr(dh.right, "edge_available", True)
          and right_front_ok
        )
        if can_return_right:
          self._right_return_clear_s += DT_MDL
          if self._right_return_clear_s >= self.cfg.right_return_clear_s:
            self._start_lc(BLINKER_RIGHT, "overtake_return", carstate=carstate, target_lead=lead_r)
            self._overtake_in_left = False
            self._overtake_returning = True
            self._overtake_return_lc_started = False
            self._overtake_return_crossed = False
            self._right_return_clear_s = 0.0
        else:
          self._right_return_clear_s = 0.0

      elif self._overtake_returning or fork_near_block:
        self._low_speed_lead_s = 0.0
        self._mid_speed_lead_s = 0.0
        self._preempt_lead_s = 0.0
        self._left_clear_s = 0.0

      else:
        # Evaluate new overtake entry
        self._right_return_clear_s = 0.0
        left_strict_clear = self._side_strict_clear(dh.left, carstate=carstate)
        self._left_clear_s = min(3.0, self._left_clear_s + DT_MDL) if left_strict_clear else 0.0
        lead_v_kph = (lead.vLead * CV.MS_TO_KPH) if lead.status else 0.0

        num_lanes = snap.num_lanes
        lw_r_meta, re_r_meta = self._target_meta_geometry(modeldata, dh.right)
        vision_both = (
          lw_l_meta is not None and re_l_meta is not None and lw_l_meta >= 2.20 and re_l_meta >= 2.00
          and lw_r_meta is not None and re_r_meta is not None and lw_r_meta >= 2.20 and re_r_meta >= 2.00
        )
        ml_filter_active = self.multilane_ot_filter and (num_lanes >= 3 or (num_lanes == 0 and vision_both))
        spd_diff = (_eff_ref_kph - lead_v_kph) if lead.status else 0.0

        # 1n Preempt/Entry Refinement (P3): Apply lead re-accel & left-lane braking guards universally (2-lane + multi-lane)
        lead_d_rel = float(getattr(lead, "dRel", 999.0)) if lead.status else 999.0
        lead_a_val = float(getattr(lead, "aLead", 0.0)) if lead.status else 0.0
        lead_finite = (math.isfinite(lead_d_rel) and math.isfinite(lead_v_kph) and math.isfinite(lead_a_val))
        if lead.status and lead_finite and lead_a_val >= 0.8 and spd_diff < 20.0:
          self._ot_lead_reaccel_s = min(2.0, self._ot_lead_reaccel_s + DT_MDL)
        else:
          self._ot_lead_reaccel_s = 0.0
        ll_st = bool(getattr(lead_l, "status", False))
        ll_d = float(getattr(lead_l, "dRel", 999.0)) if ll_st else 999.0
        ll_v = (float(getattr(lead_l, "vLead", 0.0)) * CV.MS_TO_KPH) if ll_st else 0.0
        ll_a = float(getattr(lead_l, "aLead", 0.0)) if ll_st else 0.0
        ll_finite = (math.isfinite(ll_d) and math.isfinite(ll_v) and math.isfinite(ll_a))
        if ll_st and ll_finite and ll_a <= -0.9 and (ll_d < 65.0 or (ll_d < 95.0 and ll_v < (v_cruise_kph * 1.05))):
          self._ot_left_brake_s = min(2.0, self._ot_left_brake_s + DT_MDL)
        else:
          self._ot_left_brake_s = 0.0

        lead_slow_pct = self.cfg.ml_lead_slow_pct if ml_filter_active else self.cfg.lead_slow_pct
        lead_slow = (
          lead.status
          and lead_finite
          and lead_d_rel >= 12.0
          and v_cruise_kph >= self.cfg.min_cruise_kph
          and lead_v_kph >= self.cfg.lead_min_speed_kph
          and lead_v_kph < (_eff_ref_kph * lead_slow_pct)
          and (self._ot_lead_reaccel_s < 0.25)
          and not self._overtake_decel_bad(a_ego, lead, v_ego, entry=True)
        )
        # 1n Preempt Refinement (P1 & P2):
        # - Far preempt (55~95m) requires actually closing on lead (v_ego > lead_v + 3 kph) to avoid phantom overtakes.
        # - Close-range (12~25m) steady following with high spd_diff falls back to lead_mid (3.0s) instead of stalling to 4.5s;
        #   <12m tailgating never triggers mid/preempt due to occluded left-lane FOV.
        closing_on_lead = (v_ego_kph > (lead_v_kph + 3.0))
        lead_preempt = (
          lead_slow
          and (25.0 <= lead_d_rel <= 95.0)
          and (spd_diff >= self.cfg.preempt_speed_diff_kph)
          and (lead_d_rel <= 55.0 or closing_on_lead)
        )
        close_steady_mid = (
          (12.0 <= lead_d_rel < 25.0)
          and (spd_diff >= self.cfg.preempt_speed_diff_kph)
          and (a_ego >= -0.5)
          and ((v_ego_kph - lead_v_kph) <= 7.0)
        )
        lead_mid = lead_slow and (
          ((12.0 <= lead_d_rel <= 55.0) and (self.cfg.mid_speed_diff_kph <= spd_diff < self.cfg.preempt_speed_diff_kph))
          or close_steady_mid
        )

        left_front_ok = self._target_lane_front_safe(lead_l, v_ego, max(45.0, v_ego * 1.8), min_speed_kph=40.0, min_ttc=5.0)
        if self._l_slow_mem_s > 0.0:
          left_front_ok = False
        if self._ot_left_brake_s >= 0.20:
          left_front_ok = False
        if lead.status and ll_st and lead_finite and ll_finite and lead_a_val <= -2.0 and ll_a <= -2.0:
          left_front_ok = False
        if ml_filter_active:
          if left_front_ok and getattr(lead_l, "status", False):
            ll_d_chk = float(getattr(lead_l, "dRel", 999.0))
            ll_v_chk = float(getattr(lead_l, "vLead", 0.0)) * CV.MS_TO_KPH
            if ll_v_chk >= v_cruise_kph and ll_d_chk >= max(55.0, v_ego * 2.0):
              pass
            elif ll_d_chk < max(75.0, v_ego * 2.7):
              left_front_ok = False
            elif ll_d_chk < 130.0 and ll_v_chk < (v_cruise_kph * 0.95):
              left_front_ok = False
        elif left_front_ok and getattr(lead_l, "status", False) and float(getattr(lead_l, "dRel", 0.0)) < 100.0:
          if (float(lead_l.vLead) * CV.MS_TO_KPH) < (lead_v_kph + 5.0):
            left_front_ok = False

        ot_env_ok = self._optional_lc_env_ok(carstate, modeldata, dh.left, abort_hyst=False)
        if (not self._wiper_blocked and self._merge_hold_s <= 0.0 and not self._climb_locked
            and dh.lane_change_state == LaneChangeState.off and not self.overtake_active
            and self._overtake_cooldown_s <= 0.0 and lead_slow and left_front_ok
            and abs(snap.steer_deg) <= 15.0):
          if ot_env_ok:
            self._low_speed_lead_s += DT_MDL
            self._mid_speed_lead_s = (self._mid_speed_lead_s + DT_MDL) if lead_mid else 0.0
            self._preempt_lead_s = (self._preempt_lead_s + DT_MDL) if lead_preempt else 0.0
          trigger_ot = (
            (self._low_speed_lead_s >= self.cfg.low_speed_lead_s)
            or (self._mid_speed_lead_s >= self.cfg.mid_speed_lead_s)
            or (self._preempt_lead_s >= self.cfg.preempt_lead_s)
          )
          if trigger_ot and self._left_clear_s >= self.cfg.left_clear_confirm_s and ot_env_ok:
            self._start_lc(BLINKER_LEFT, "overtake_left", carstate=carstate, target_lead=lead_l)
            self.overtake_active = True
            self._overtake_pending = True
            self._overtake_pending_s = 0.0
            self._overtake_lc_started = False
            self._overtake_lc_crossed = False
            self._ot_v0 = float(getattr(lead, "vLead", v_ego * 0.8)) if getattr(lead, "status", False) else (v_ego * 0.8)
            self._ot_v_track = self._ot_v0
            self._ot_d0 = float(getattr(lead, "dRel", 40.0)) if getattr(lead, "status", False) else 40.0
            self._ot_rel_adv_cons = 0.0
            self._ot_bsd_or_rr_seen = False
            self._ot_rr_clear_s = 0.0
            self._low_speed_lead_s = 0.0
            self._mid_speed_lead_s = 0.0
            self._preempt_lead_s = 0.0
        else:
          self._low_speed_lead_s = 0.0
          self._mid_speed_lead_s = 0.0
          self._preempt_lead_s = 0.0
    else:
      self._low_speed_lead_s = 0.0
      self._mid_speed_lead_s = 0.0
      self._preempt_lead_s = 0.0
      self._left_clear_s = 0.0
      if self.lc_requested and self.lc_kind in ("overtake_left", "overtake_return"):
        self._abort_preblink(is_overtake=(self.lc_kind == "overtake_left"), restore_overtake_return=False)
      self.clear_overtake_all()

    # 11. Lane-1 Auto-Return (K8KeepRightLane1Return)
    right_front_l1_ok = self._target_lane_front_safe(lead_r, v_ego, max(80.0, v_ego * 3.0), min_speed_kph=40.0, min_ttc=5.0, closing_check=True)
    if right_front_l1_ok and (r_lead_slow_now or self._r_slow_mem_s > 0.0 or self._r_clear_s < self.cfg.right_clear_confirm_s):
      right_front_l1_ok = False
    right_slow_or_side = (
      bool(getattr(carstate, "rightBlindspot", False) or getattr(carstate, "rightBlindspotOem", False))
      or bool(self._rr_far_blocked)
      or bool(self._rf_cutin)
      or r_lead_slow_now
      or (getattr(lead_r, "status", False)
          and float(getattr(lead_r, "dRel", 999.0)) < 150.0
          and (float(getattr(lead_r, "vLead", 0.0)) * CV.MS_TO_KPH) < (v_cruise_kph * 0.90))
    )
    if l1_true_lane1 and right_slow_or_side:
      self._l1_right_busy_s = self.cfg.lane1_right_busy_mem_s
    l1_env_ok = self._optional_lc_env_ok(carstate, modeldata, dh.right, abort_hyst=False, lane1_return=True)
    l1_close_lead = bool(getattr(lead, "status", False) and float(getattr(lead, "dRel", 999.0)) < max(85.0, v_ego * 3.5))

    l1_in_lane1_dwell = (
      self.keep_right_lane1_return
      and l1_true_lane1
      and not self._wiper_blocked
      and dh.lane_change_state == LaneChangeState.off
      and not self.overtake_active
      and not self._overtake_returning
      and self._lane1_manual_grace_s <= 0.0
      and not getattr(dh.left, "lane_change_available_geom", False)
      and a_ego >= -0.7
    )
    l1_curve_ok = (max_lata_near_m is None or max_lata_near_m <= (0.95 + 0.20 * max(0.0, min(1.0, self._road_q_ema))))
    l1_right_exec_ok = (
      not l1_close_lead
      and self._merge_hold_s <= 0.0
      and not fork_near_block
      and l1_curve_ok
      and l1_env_ok
      and abs(snap.steer_deg) <= 15.0
      and not self._right_return_ramp_blocked("lane1_return", dh.right, False, check_settle=True)
      and self._side_strict_clear(dh.right, strict_dashed_only=True, carstate=carstate)
      and getattr(dh.right, "edge_available", True)
      and right_front_l1_ok
    )
    if l1_in_lane1_dwell:
      if l1_right_exec_ok:
        self._lane1_hold_blocked_s = 0.0
        self._lane1_cruise_s = min(60.0, self._lane1_cruise_s + DT_MDL)
        if self._lane1_cruise_s >= self.cfg.lane1_dwell_s:
          self._lane1_clear_s += DT_MDL
          req_clear_s = self.cfg.lane1_clear_s if self._l1_right_busy_s <= 0.0 else self.cfg.lane1_busy_clear_s
          if self._lane1_clear_s >= req_clear_s:
            self._start_lc(BLINKER_RIGHT, "lane1_return", carstate=carstate, target_lead=lead_r)
            self._lane1_cruise_s = 0.0
            self._lane1_hold_blocked_s = 0.0
            self._lane1_clear_s = 0.0
            self._climb_locked = False
            self._overtake_cooldown_s = max(self._overtake_cooldown_s, 5.0)
      else:
        self._lane1_clear_s = 0.0
        self._lane1_hold_blocked_s = min(120.0, self._lane1_hold_blocked_s + DT_MDL)
        if self._lane1_hold_blocked_s > 30.0:
          self._lane1_cruise_s = max(0.0, self._lane1_cruise_s - 0.25 * DT_MDL)
        elif (not l1_close_lead) and self._lane1_cruise_s < self.cfg.lane1_dwell_s:
          self._lane1_cruise_s = min(self.cfg.lane1_dwell_s, self._lane1_cruise_s + DT_MDL)
    else:
      self._lane1_cruise_s = 0.0
      self._lane1_hold_blocked_s = 0.0
      self._lane1_clear_s = 0.0

    # 12. Publish Way-B boost active SHM (pauses on single/rear cam "P", hard-clears on "H"/wiper/fork/returning, caps at overtake_boost_max_s)
    self._set_overtake_shm(
      self.overtake_active
      and not fork_near_block
      and not self._overtake_returning
      and not self._wiper_blocked
      and not cam_pause_only
      and not zone_hard_clear
      and (self._overtake_lc_started or self._overtake_in_left)
      and (self._overtake_elapsed_s < self.cfg.overtake_boost_max_s)
    )
