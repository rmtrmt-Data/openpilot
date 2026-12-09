import os
from collections import deque
import math
import time

from openpilot.cereal import log
from openpilot.common.constants import CV
from openpilot.common.realtime import DT_MDL
from openpilot.common.params import Params
from openpilot.selfdrive.carrot.bluetooth.model import CommandReader, RUNTIME, read_json
from openpilot.selfdrive.carrot.bluetooth.physical import HOLD_PATH
from openpilot.selfdrive.controls.lib.desire_lib.boundary_indicator import BoundaryIndicator
from openpilot.selfdrive.controls.lib.desire_lib.boundary_lane import MANUAL_INDICATOR_MIN_SPEED
from openpilot.selfdrive.controls.lib.desire_lib.indicator_observer import ModelIndicator
from openpilot.selfdrive.controls.lib.desire_lib.assistant_lane import AssistantLane
from openpilot.selfdrive.controls.lib.desire_lib.tesla_turn import TeslaTurnJourney

from openpilot.selfdrive.controls.lib.desire_lib.constants import (
  LaneChangeState, LaneChangeDirection, TurnDirection,
  LANE_CHANGE_SPEED_MIN, LANE_CHANGE_TIME_MAX,
  BLINKER_NONE, BLINKER_LEFT, BLINKER_RIGHT,
  DESIRES, TURN_DESIRES
)
from openpilot.selfdrive.controls.lib.desire_lib.side_state import SideState
from openpilot.selfdrive.controls.lib.desire_lib.maneuver_classifier import classify_maneuver_type
from openpilot.selfdrive.controls.lib.desire_lib.lever import LEVER_REQUEST_WAIT_S, LaneCrossing, LeverForcedTurn, LeverRequestWait, lever_maneuver

# Without a model-detected crossing, a lever press this early in laneChangeFinishing is still the driver
# re-lighting the lamp of the change that just crossed, not a request for the next one.
STALK_QUEUE_GUARD_S = 0.3
# An accepted App action may wait for interlocks, but must not start unexpectedly much later.
AUTO_APP_WAIT_S = 10.0


class DesireHelper:
  def __init__(self, tesla_auto_signals=False, boundary_indicator_supported=False, *, fingerprint='', native_voice_signal=False,
               kick_supported=False):
    self.params = Params()
    self.external_indicator_supported = boundary_indicator_supported
    self.boundary_indicator_supported = boundary_indicator_supported or kick_supported
    self.boundary_indicator_enabled = False
    self.manual_turn_indicator_enabled = False
    journal = read_json(RUNTIME/'boundary-indicator.json', {}) if fingerprint or self.boundary_indicator_supported else {}
    journal = journal if isinstance(journal, dict) else {}
    self.boundary_indicator = BoundaryIndicator(
      journal if self.boundary_indicator_supported or journal.get('voice_fingerprint') == fingerprint else None,
      minimum_speed=MANUAL_INDICATOR_MIN_SPEED)
    self.model_indicator = ModelIndicator()
    self.model_desire_indicator_enabled = False
    self.model_path_indicator_enabled = False
    self.indicator_journal_time = 0.
    self.bluetooth_commands = CommandReader('lane')
    self.assistant_lane = AssistantLane(fingerprint=fingerprint, native_signal=native_voice_signal)
    # Only a car whose carcontroller may kick the lamp (CanfdBlinkerKick: HyundaiSafetyFlags.CANFD_BLINKER_KICK, set by
    # modeld from CarParams) takes lamp ownership for it; every other car keeps the previous lamp interpretation.
    self.kick_supported = kick_supported
    self.manual_indicator_minimum = 0.
    self.frame = 0

    # FSM core
    self.lane_change_state = LaneChangeState.off
    self.lane_change_direction = LaneChangeDirection.none
    self.lane_change_timer = 0.0
    self.lane_change_ll_prob = 1.0
    self.lane_change_delay = 0.0
    self.maneuver_type = "none"  # "none" / "turn" / "lane_change"

    self.desire = log.Desire.none
    self.turn_direction = TurnDirection.none
    self.enable_turn_desires = True
    self.turn_desire_state = False
    self.desire_disable_count = 0
    self.turn_disable_count = 0

    # per-side states
    self.left = SideState("left")
    self.right = SideState("right")

    # blinker/ATC state (원본 변수들 유지)
    self.blinker_ignore = False
    self.driver_blinker_state = BLINKER_NONE
    self.carrot_blinker_state = BLINKER_NONE
    self.carrot_lane_change_count = 0
    self.carrot_cmd_index_last = 0
    self.atc_type = ""
    self.atc_active = 0  # 0: 없음, 1: ATC 동작, 2: 충돌
    # [Step 61 Neon] Pure-CAN Stock-Navi TBT/ATC/NOO
    self.k8_stock_navi_atc = False
    self.k8_stock_navi_city_turn = False
    self.k8_stock_navi_left_lc = False
    self._sn_turn_peak_steer = 0.0
    self._sn_turn_yaw_accum = 0.0
    self._sn_turn_end_confirm = 0
    self._sn_turn_gate_open = False
    self._sn_turn_gate_type = ""
    self._sn_turn_gate_last_td = 999.0
    self._sn_atc_preblink_s = 0.0
    self._sn_turn_pulse_timer = 0.0
    self._sn_turn_pulse_frames = 0

    # auto lane change
    self.auto_lane_change_enable = False
    self.next_lane_change = False

    # turn-signal lever presses (carState.*BlinkerStalkCount): an explicit request for the next lane change
    self.stalk_counts = None
    self.queued_lane_change = BLINKER_NONE
    self.finishing_timer = 0.0
    self.queued_wait = 0.0
    self.lever_wait = LeverRequestWait()
    self.lever_forced_turn = LeverForcedTurn()
    self.crossing = LaneCrossing()
    self.auto_turn_signal = LaneChangeDirection.none
    self.auto_turn_signal_lane_change = False
    self.blinker_hold_direction = LaneChangeDirection.none  # modelV2.meta.laneChangeBlinkerHold
    self.lever_turn = False  # modelV2.meta.leverTurn: the turn desire comes from a latched lever
    self.tesla_auto_signals = tesla_auto_signals
    self.auto_signal_direction = LaneChangeDirection.none
    self.auto_signal_request_id = 0
    self._auto_signal_counter = time.monotonic_ns()
    self._auto_lane_completed = False
    self._auto_lane_direction = LaneChangeDirection.none
    self._auto_app_direction = BLINKER_NONE
    self._auto_app_wait = 0.0
    self._auto_app_deadline = 0.0
    self._auto_atc_type = ""
    self._driver_signal_counts = None
    self._manual_signal_direction = BLINKER_NONE
    self._manual_signal_grace = 0.0
    self.auto_turn_journey = TeslaTurnJourney()

    # keep pulse
    self.keep_pulse_timer = 0.0

    # params
    self.laneChangeNeedTorque = 0
    self.laneChangeBsd = 0
    self.laneLineCheck = 0
    self.laneChangeDelay = 0.0
    self.blinkerLatchedTurn = 0.0  # m/s, 0 = off
    self.laneChangeLeverWait = False

    # misc
    self.prev_desire_enabled = False
    self.desireLog = ""

    # externally readable flags
    self.lane_change_available_left = False
    self.lane_change_available_right = False

    # rmtA: 3 core toggles + 4 experimental toggles (all default OFF; pure ej when OFF)
    self.rmta_curve_speed_control = False
    self.rmta_junction_lane_change = False
    self.rmta_auto_overtake = False
    self.rmta_overtake_accel_margin = False
    self.rmta_multilane_ot_filter = False
    self._rmta_ot_lead_reaccel_s = 0.0
    self._rmta_ot_left_brake_s = 0.0
    self.rmta_keep_right_lane1_return = False
    self.rmta_lane_end_merge = False
    self.rmta_stock_lane_guard = False
    self.rmta_overtake_active = False
    self.rmta_fork_takeover = False
    self.rmta_merge_stop_takeover = False
    self._rmta_highway_ok_s = 0.0
    self._rmta_low_speed_lead_s = 0.0
    self._rmta_preempt_lead_s = 0.0
    self._rmta_overtake_cooldown_s = 0.0
    self._rmta_gas_grace_s = 0.0
    self._rmta_lane1_cruise_s = 0.0
    self._rmta_curve_exit_hold_s = 0.0
    self._rmta_lc_requested = False
    self._rmta_lc_kind = ""
    self._rmta_preblink_s = 0.0
    self._sn_atc_preblink_s = 0.0
    self._rmta_preblink_target_s = 1.7
    self._rmta_preblink_soft_bad_s = 0.0
    self._rmta_road_q_ema = 0.5
    self._rmta_stock_guard_hold_s = 0.0
    self._rmta_stock_outward_s = 0.0
    self._rmta_1b5_taper_s = 0.0
    self._rmta_1b5_parallel_s = 0.0
    self._rmta_ot_bsd_abort_cnt = 0
    self._rmta_ot_bsd_abort_age_s = 0.0
    self._rmta_lead_lost_s = 0.0
    self._rmta_no_lead_s = 0.0
    self._rmta_mid_speed_lead_s = 0.0
    self._rmta_fork_paused = False
    self._rmta_link5_expressway_seen = False
    self._rmta_link5_low_limit_s = 0.0
    self._rmta_left_blue_lane_hold_s = 0.0
    self._rmta_lane_end_cooldown_s = 0.0
    self._rmta_fork_lc_cooldown_s = 0.0
    self._rmta_lane1_manual_grace_s = 0.0
    self._rmta_steer_pressed_s = 0.0
    self._rmta_lane1_hold_blocked_s = 0.0
    self._rmta_lane1_clear_s = 0.0
    self._rmta_lane1_from_ot_timeout = False
    self._rmta_lane1_ot_boost_s = 0.0
    self._rmta_prev_v_cruise_kph = 0.0
    self._rmta_l1_right_busy_s = 0.0
    self._rmta_r_slow_mem_s = 0.0
    self._rmta_r_clear_s = 0.0
    self._rmta_overtake_pending = False
    self._rmta_overtake_pending_s = 0.0
    self._rmta_overtake_lc_started = False
    self._rmta_overtake_lc_crossed = False
    self._rmta_overtake_in_left = False
    self._rmta_overtake_returning = False
    self._rmta_overtake_return_lc_started = False
    self._rmta_overtake_return_crossed = False
    self._rmta_return_retry_cd_s = 0.0
    self._rmta_overtake_elapsed_s = 0.0
    self._rmta_right_return_clear_s = 0.0
    self._rmta_ot_d0 = 0.0
    self._rmta_ot_v0 = 0.0
    self._rmta_ot_rel_passed_m = 0.0
    self._rmta_ot_bsd_or_rr_seen = False
    self._rmta_ot_rr_clear_s = 0.0
    self._rmta_ot_timeout_clear_s = 0.0
    self._rmta_ot_timeout_blk_s = 0.0
    self._rmta_tunnel_exit_cd_s = 0.0
    self._rmta_prev_tunnel = False
    self._rmta_left_clear_s = 0.0
    self._rmta_climb_locked = False
    self._rmta_merge_hold_s = 0.0
    self._rmta_fork_prepos_s = 0.0
    self._rmta_meta_r_narrow_s = 0.0
    self._rmta_meta_r_open_s = 0.0
    self._rmta_cam_exp_hist = deque(maxlen=300)
    self._rmta_cam_exp_spike_s = 0.0
    self._rmta_cam_exp_clear_s = 0.0
    self._rmta_cam_tunnel_active = False
    self._rmta_cam_tunnel_elapsed_s = 0.0
    self._rmta_ot_escape_clear_s = 0.0
    self._rmta_lr_prev_dist = 0.0
    self._rmta_rr_prev_dist = 0.0
    self._rmta_lr_vel_ema = 0.0
    self._rmta_rr_vel_ema = 0.0
    self._rmta_lr_zero_s = 1.0
    self._rmta_rr_zero_s = 1.0
    self._rmta_lr_sat_s = 0.0
    self._rmta_rr_sat_s = 0.0
    self._rmta_lr_rec_s = 0.0
    self._rmta_rr_rec_s = 0.0
    self._rmta_lr_rec_sat_s = 0.0
    self._rmta_rr_rec_sat_s = 0.0
    self._rmta_lr_receding_sat = False
    self._rmta_rr_receding_sat = False
    self._rmta_lr_far_blocked = False
    self._rmta_rr_far_blocked = False
    self._rmta_lr_urgent_blocked = False
    self._rmta_rr_urgent_blocked = False
    self._rmta_lf_hist = []
    self._rmta_rf_hist = []
    self._rmta_lf_cutin = False
    self._rmta_rf_cutin = False
    self._rmta_wiper_high_s = 0.0
    self._rmta_wiper_calm_s = 25.0
    self._rmta_wiper_blocked = False
    self._rmta_overtake_flag_written = None
    self._rmta_overtake_shm_ts = 0.0
    self._rmta_curve_shm_mtime_ns = -1
    self._rmta_curve_shm_val = False
    self._rmta_cs_has_wiper = None

  # ─────────────────────────────────────────────
  # params/model
  # ─────────────────────────────────────────────
  def _update_params_periodic(self):
    if self.kick_supported or self.boundary_indicator_supported and (self.frame == 1 or self.frame % 20 == 0):
      mode = self.params.get_int("AutoBlinkerControl")
      kick = self.params.get_bool("CanfdBlinkerKick")
      self.manual_indicator_minimum = 2. if self.kick_supported and kick else 0.
      supported = self.kick_supported if kick else self.external_indicator_supported
      lamp_mode = supported and mode in (1, 2) and not self.params.get_bool("CanfdBlinkerControl")
      self.boundary_indicator_enabled = lamp_mode and self.params.get_bool("ManualLaneChangeIndicator")
      self.manual_turn_indicator_enabled = lamp_mode and self.params.get_bool("ManualTurnIndicator")
      self.model_desire_indicator_enabled = lamp_mode and self.params.get_bool("ModelDesireIndicator")
      self.model_path_indicator_enabled = lamp_mode and self.params.get_bool("ModelPathIndicator")
      # Low-speed TBT source waits for this ownership acknowledgement BEFORE
      # sending a lamp-only command. Also restores masks after process restart.
      journal = read_json(RUNTIME/'boundary-indicator.json', {})
      stamp, direction = journal.get('time'), journal.get('mask', journal.get('direction'))
      now = time.monotonic()
      if (type(stamp) in (int, float) and math.isfinite(stamp) and self.indicator_journal_time < stamp <= now and
          now-stamp < 20 and type(direction) is int and direction in (1, 2, 3)):
        self.boundary_indicator.own(now, direction)
        self.indicator_journal_time = stamp
    if self.frame % 100 == 0:
      self.laneChangeNeedTorque = self.params.get_int("LaneChangeNeedTorque")
      self.laneChangeBsd = self.params.get_int("LaneChangeBsd")
      self.laneLineCheck = self.params.get_int("LaneLineCheck")
      self.laneChangeDelay = self.params.get_float("LaneChangeDelay") * 0.1
      self.blinkerLatchedTurn = self.params.get_int("BlinkerLatchedTurn") * CV.KPH_TO_MS
      self.laneChangeLeverWait = self.params.get_bool("LaneChangeLeverWait")
    if self.frame == 1 or self.frame % 100 == 0:
      self.rmta_curve_speed_control = self.params.get_bool("K8RmtACurveSpeedControl")
      self.rmta_junction_lane_change = self.params.get_bool("K8RmtAJunctionLaneChange")
      self.rmta_auto_overtake = self.params.get_bool("K8RmtAAutoOvertake")
      self.rmta_overtake_accel_margin = self.rmta_auto_overtake and self.params.get_bool("K8OvertakeAccelMargin")
      self.rmta_multilane_ot_filter = self.rmta_auto_overtake and self.params.get_bool("K8MultiLaneOvertakeFilter")
      self.rmta_keep_right_lane1_return = self.params.get_bool("K8KeepRightLane1Return")
      self.rmta_lane_end_merge = self.params.get_bool("K8LaneEndMergeAssist")
      self.rmta_stock_lane_guard = self.params.get_bool("K8RmtAStockLaneGuard")
      self.k8_stock_navi_atc = self.params.get_bool("K8StockNaviAtc")
      self.k8_stock_navi_city_turn = self.k8_stock_navi_atc and self.params.get_bool("K8StockNaviCityTurn")
      self.k8_stock_navi_left_lc = self.k8_stock_navi_atc and self.params.get_bool("K8StockNaviLeftLc")
      if not (self.rmta_junction_lane_change or self.rmta_auto_overtake or self.rmta_keep_right_lane1_return or self.rmta_lane_end_merge or self.k8_stock_navi_atc):
        self._reset_rmta_state()

  def _check_desire_state(self, modeldata, carstate, maneuver_type):
    desire_state = modeldata.meta.desireState
    orientation_rate = abs(modeldata.orientationRate.z[5])
    orientation_rate_future = abs(modeldata.orientationRate.z[15])

    self.turn_desire_state = (desire_state[1] + desire_state[2]) > 0.1

    if self.k8_stock_navi_atc:
      # [Step 61 Neon] PR #608 turn_done with K8 CAN-FD yawRate==0 fallback to orientationRate.z[5]
      _steer_raw = float(getattr(carstate, "steeringAngleDeg", 0.0))
      _steer_abs = abs(_steer_raw) if math.isfinite(_steer_raw) else 0.0
      _v_turn = float(getattr(carstate, "vEgo", 0.0))
      _turn_moving = math.isfinite(_v_turn) and _v_turn > 0.3
      if maneuver_type == "turn":
        if math.isfinite(_steer_raw):
          self._sn_turn_peak_steer = max(self._sn_turn_peak_steer, _steer_abs)
        if _turn_moving:
          _gyro_yr = float(getattr(carstate, "yawRate", 0.0))
          if math.isfinite(_gyro_yr) and abs(_gyro_yr) > 1e-4:
            _yr_meas = abs(_gyro_yr)
          else:
            _yr_meas = orientation_rate
          if math.isfinite(_yr_meas):
            self._sn_turn_yaw_accum += _yr_meas * DT_MDL
      else:
        self._sn_turn_peak_steer = 0.0
        self._sn_turn_yaw_accum = 0.0
      _yr0_now = abs(float(modeldata.orientationRate.z[0])) if len(modeldata.orientationRate.z) > 0 else orientation_rate
      _yr10_1s = abs(float(modeldata.orientationRate.z[10])) if len(modeldata.orientationRate.z) > 10 else orientation_rate_future
      _yr_fin = math.isfinite(_yr0_now) and math.isfinite(_yr10_1s)
      _model_eased = _yr_fin and (_yr10_1s < max(0.40 * _yr0_now, math.radians(5.0)))
      _turn_done = (self._sn_turn_yaw_accum >= math.radians(150.0)) or (self._sn_turn_yaw_accum >= math.radians(60.0) and _model_eased)
      _done_high_steer = (_turn_done and _steer_abs > 80.0 and orientation_rate_future < orientation_rate)
      _done_unwound = (_turn_done and self._sn_turn_peak_steer >= 55.0 and _steer_abs <= max(45.0, self._sn_turn_peak_steer * 0.65))
      if maneuver_type == "turn" and _turn_moving and (_done_high_steer or _done_unwound):
        self._sn_turn_end_confirm += 1
      else:
        self._sn_turn_end_confirm = 0
      if self._sn_turn_end_confirm >= round(0.35 / DT_MDL):
        self.turn_disable_count = int(6.0 / DT_MDL)
      else:
        self.turn_disable_count = max(0, self.turn_disable_count - 1)
    else:
      self._sn_turn_peak_steer = 0.0
      self._sn_turn_yaw_accum = 0.0
      self._sn_turn_end_confirm = 0
      if maneuver_type == "turn" and abs(carstate.steeringAngleDeg) > 80 and orientation_rate_future < orientation_rate:
        self.turn_disable_count = int(10.0 / DT_MDL)
      else:
        self.turn_disable_count = max(0, self.turn_disable_count - 1)

  # ─────────────────────────────────────────────
  # blinkers/ATC (원본 로직 유지, side 계산은 별개)
  # ─────────────────────────────────────────────
  def _update_driver_blinker(self, carstate, *, valid=True):
    lamps = carstate.leftBlinker * 1 + carstate.rightBlinker * 2
    st = self.boundary_indicator.filter_lamp(lamps)
    if self.tesla_auto_signals or self.kick_supported and self.boundary_indicator.blocked:
      driver_lamps = lamps if self.kick_supported else st
      driver = int(getattr(carstate, "turnSignalDriverDirection", 0))
      driver_valid = valid and bool(getattr(carstate, "turnSignalDriverValid", False))
      counts = (getattr(carstate, "leftBlinkerStalkCount", 0), getattr(carstate, "rightBlinkerStalkCount", 0))
      last, self._driver_signal_counts = self._driver_signal_counts, counts
      left_press, right_press = (counts[0] != last[0], counts[1] != last[1]) if last else (False, False)
      press = (BLINKER_LEFT if left_press else BLINKER_RIGHT) if left_press != right_press else BLINKER_NONE
      if driver_lamps == 3:
        self._manual_signal_direction = BLINKER_NONE
        self._manual_signal_grace = 0.0
      elif not driver_valid:
        self._manual_signal_direction = BLINKER_NONE
        self._manual_signal_grace = 0.0
        st = BLINKER_NONE
      elif driver in (1, 2) or press:
        self._manual_signal_direction = driver or press
        self._manual_signal_grace = 1.0
        st = self._manual_signal_direction
      elif driver_lamps == self._manual_signal_direction and driver_lamps:
        st = self._manual_signal_direction
        self._manual_signal_grace = 0.5
      elif st != 3 and self._manual_signal_grace > DT_MDL:
        self._manual_signal_grace -= DT_MDL
        st = BLINKER_NONE
      else:
        self._manual_signal_direction = BLINKER_NONE
        self._manual_signal_grace = 0.0
        st = BLINKER_NONE
    elif self.kick_supported:
      self._manual_signal_direction = BLINKER_NONE
      self._manual_signal_grace = 0.0
      self._driver_signal_counts = (getattr(carstate, 'leftBlinkerStalkCount', 0),
                                    getattr(carstate, 'rightBlinkerStalkCount', 0))
    changed = st != self.driver_blinker_state
    self.driver_blinker_state = st

    enabled = st in (BLINKER_LEFT, BLINKER_RIGHT)
    if self.laneChangeNeedTorque < 0:
      enabled = False
    return st, changed, enabled

  def _update_stalk(self, carstate, *, valid=True) -> int:
    """Side of a turn-signal lever press since the last update (BLINKER_LEFT/RIGHT), else BLINKER_NONE.

    The lamp-based blinker cannot show a press while the lamp is already flashing (one press flashes
    for ~4 s); the lever counters can, and a counter never misses a press between 20 Hz updates.
    """
    counts = (getattr(carstate, "leftBlinkerStalkCount", None), getattr(carstate, "rightBlinkerStalkCount", None))
    if counts[0] is None or counts[1] is None:
      return BLINKER_NONE
    last, self.stalk_counts = self.stalk_counts, counts
    if last is None:
      return BLINKER_NONE
    if self.tesla_auto_signals or self.kick_supported and self.boundary_indicator.blocked:
      left_press, right_press = counts[0] != last[0], counts[1] != last[1]
      if (carstate.leftBlinker and carstate.rightBlinker) or \
         not valid or not getattr(carstate, "turnSignalDriverValid", False) or left_press == right_press:
        return BLINKER_NONE
      direction = BLINKER_LEFT if left_press else BLINKER_RIGHT
      driver = getattr(carstate, "turnSignalDriverDirection", 0)
      return direction if driver in (0, direction) else BLINKER_NONE
    if counts[0] != last[0]:
      return BLINKER_LEFT
    if counts[1] != last[1]:
      return BLINKER_RIGHT
    return BLINKER_NONE

  def _update_atc_blinker(self, carrotMan, driver_blinker_state, remote=None):
    atc_type = carrotMan.atcType
    atc_blinker_state = BLINKER_NONE

    # 유지 카운트는 DesireHelper에서 관리
    if self.tesla_auto_signals and self._auto_app_direction:
      atc_blinker_state = self._auto_app_direction
    elif self.carrot_lane_change_count > 0:
      atc_blinker_state = self.carrot_blinker_state
    elif not self.tesla_auto_signals and remote in ('laneLeft', 'laneRight'):
      self.carrot_lane_change_count = int(0.2 / DT_MDL)
      self.carrot_blinker_state = BLINKER_LEFT if remote == 'laneLeft' else BLINKER_RIGHT
      atc_blinker_state = self.carrot_blinker_state
    elif not self.tesla_auto_signals and carrotMan.carrotCmdIndex != self.carrot_cmd_index_last and carrotMan.carrotCmd == "LANECHANGE":
      self.carrot_cmd_index_last = carrotMan.carrotCmdIndex
      self.carrot_lane_change_count = int(0.2 / DT_MDL)
      self.carrot_blinker_state = BLINKER_LEFT if carrotMan.carrotArg == "LEFT" else BLINKER_RIGHT
      atc_blinker_state = self.carrot_blinker_state
    elif atc_type in ("turn left", "turn right"):
      if self.atc_active != 2:
        atc_blinker_state = BLINKER_LEFT if atc_type == "turn left" else BLINKER_RIGHT
        self.atc_active = 1
        self.blinker_ignore = False
    elif atc_type in ("fork left", "fork right", "atc left", "atc right"):
      if self.atc_active != 2:
        atc_blinker_state = BLINKER_LEFT if atc_type in ("fork left", "atc left") else BLINKER_RIGHT
        self.atc_active = 1
    else:
      self.atc_active = 0

    # 충돌 시 ATC 무효
    if driver_blinker_state != BLINKER_NONE and atc_blinker_state != BLINKER_NONE and driver_blinker_state != atc_blinker_state:
      atc_blinker_state = BLINKER_NONE
      self.atc_active = 2

    atc_desire_enabled = atc_blinker_state in (BLINKER_LEFT, BLINKER_RIGHT)
    if self.tesla_auto_signals and self._auto_app_direction and self.lane_change_state not in (
      LaneChangeState.off, LaneChangeState.preLaneChange
    ):
      # The FSM now owns execution. Keep the side for torque cancellation, not a second request.
      atc_desire_enabled = False

    # blinker_ignore
    if driver_blinker_state == BLINKER_NONE:
      self.blinker_ignore = False
    if self.blinker_ignore:
      atc_blinker_state = BLINKER_NONE
      atc_desire_enabled = False

    # 타입 변경 1프레임 무시
    if self.atc_type != atc_type and not (self.tesla_auto_signals and self._auto_app_direction):
      atc_desire_enabled = False
    self.atc_type = atc_type

    return atc_blinker_state, atc_desire_enabled

  def _update_auto_app_request(self, carstate, lateral_active, carrot_man, remote, driver_st, stalk_press):
    new_command = carrot_man.carrotCmdIndex != self.carrot_cmd_index_last and carrot_man.carrotCmd == "LANECHANGE"
    if new_command:
      # Consume even rejected commands: recovery must never execute an old App action.
      self.carrot_cmd_index_last = carrot_man.carrotCmdIndex
    requested = (BLINKER_LEFT if remote == "laneLeft" else BLINKER_RIGHT if remote == "laneRight" else
                 BLINKER_LEFT if new_command and carrot_man.carrotArg == "LEFT" else
                 BLINKER_RIGHT if new_command and carrot_man.carrotArg == "RIGHT" else BLINKER_NONE)
    waiting = self.lane_change_state in (LaneChangeState.off, LaneChangeState.preLaneChange)
    now = time.clock_gettime(getattr(time, "CLOCK_BOOTTIME", time.CLOCK_MONOTONIC))
    permitted = (lateral_active and carstate.canValid and not carstate.trailerConnected and
                 not getattr(carstate, "vehicleSensorsInvalid", False) and
                 str(getattr(carstate, "gearShifter", "drive")) == "drive" and
                 carstate.turnSignalDriverValid and not driver_st and not stalk_press and
                 not self._manual_signal_direction and not (carstate.leftBlinker and carstate.rightBlinker) and
                 (not waiting or carstate.vEgo >= LANE_CHANGE_SPEED_MIN) and self.desire_disable_count == 0)
    self._auto_app_wait += DT_MDL if self._auto_app_direction and waiting else 0.0
    expired = waiting and self._auto_app_direction and (
      self._auto_app_wait >= AUTO_APP_WAIT_S or now >= self._auto_app_deadline)
    if not permitted or expired:
      if self._auto_app_direction and not driver_st:
        self.lane_change_state = LaneChangeState.off
        self.lane_change_direction = LaneChangeDirection.none
      self._auto_app_direction = BLINKER_NONE
    if (requested and permitted and not self._auto_app_direction and
        self.lane_change_state == LaneChangeState.off and not self.auto_signal_request_id):
      self._auto_app_direction, self._auto_app_wait = requested, 0.0
      self._auto_app_deadline = now + AUTO_APP_WAIT_S

  # ─────────────────────────────────────────────
  # per-side processing (핵심: 좌/우 모두 매 프레임 계산)
  # ─────────────────────────────────────────────
  def _process_sides(self, carstate, modeldata, radarState):
    # geometry (좌/우)
    # left: outer laneLines[0], current laneLines[1], edge[0], cur_prob laneLineProbs[1]
    self.left.update_lane_geometry(
      modeldata.laneLines[0], modeldata.laneLineProbs[0],
      modeldata.laneLines[1],
      modeldata.roadEdges[0],
      cur_prob=modeldata.laneLineProbs[1],
    )
    # right: outer laneLines[3], current laneLines[2], edge[1], cur_prob laneLineProbs[2]
    self.right.update_lane_geometry(
      modeldata.laneLines[3], modeldata.laneLineProbs[3],
      modeldata.laneLines[2],
      modeldata.roadEdges[1],
      cur_prob=modeldata.laneLineProbs[2],
    )

    # lane line info (HUD용 raw는 기존대로 leftLaneLine/rightLaneLine)
    self.left.update_lane_line_info(carstate.leftLaneLine)
    self.right.update_lane_line_info(carstate.rightLaneLine)

    # BSD 설정
    ignore_bsd = (self.laneChangeBsd < 0)

    # obstacles
    v_ego = carstate.vEgo
    self.left.update_obstacles(v_ego, radarState.leadLeft, carstate.leftBlindspot, ignore_bsd,
                               bsd_hold_sec=2.0, radar_objects=radarState.leadsLeft)
    self.right.update_obstacles(v_ego, radarState.leadRight, carstate.rightBlindspot, ignore_bsd,
                                bsd_hold_sec=2.0, radar_objects=radarState.leadsRight)

    # compute available (include BSD+object)
    if self.laneLineCheck >= 1:
      left_line_ok = self.left.lane_line_info_mod in (0, 5)
      right_line_ok = self.right.lane_line_info_mod in (0, 5)
    else:
      # Hyundai lane color: 0 none, 1 white, 2 yellow, 3 blue. Only yellow blocks a lane change.
      left_line_ok = self.left.lane_line_info_raw // 10 != 2
      right_line_ok = self.right.lane_line_info_raw // 10 != 2
    self.left.compute_lane_change_available(lane_line_info_lt_20=left_line_ok, ignore_bsd=ignore_bsd)
    self.right.compute_lane_change_available(lane_line_info_lt_20=right_line_ok, ignore_bsd=ignore_bsd)

    self.left.update_triggers()
    self.right.update_triggers()

    # externally readable
    self.lane_change_available_left = self.left.lane_change_available
    self.lane_change_available_right = self.right.lane_change_available

  def _is_rmta_curve_decel_active(self) -> bool:
    if not self.rmta_curve_speed_control:
      return False
    p = "/dev/shm/rmta_curve_decel_active"
    try:
      st = os.stat(p)
      if (time.time() - st.st_mtime) > 1.0:
        return False
      if st.st_mtime_ns != self._rmta_curve_shm_mtime_ns:
        with open(p, "r", encoding="ascii") as fp:
          self._rmta_curve_shm_val = (fp.read(1) == "1")
        self._rmta_curve_shm_mtime_ns = st.st_mtime_ns
      return self._rmta_curve_shm_val
    except OSError:
      return False

  def _set_rmta_overtake_shm(self, active: bool):
    val = "1" if active else "0"
    now_m = time.monotonic()
    if self._rmta_overtake_flag_written == val and (not active or (now_m - self._rmta_overtake_shm_ts) < 0.25):
      return
    try:
      tmp_p = "/dev/shm/rmta_overtake_active.tmp"
      with open(tmp_p, "w", encoding="ascii") as fp:
        fp.write(val)
      os.replace(tmp_p, "/dev/shm/rmta_overtake_active")
      self._rmta_overtake_flag_written = val
      self._rmta_overtake_shm_ts = now_m
    except OSError:
      pass
  def _reset_rmta_state(self):
    self.rmta_overtake_active = False
    self.rmta_fork_takeover = False
    self.rmta_merge_stop_takeover = False
    self._rmta_highway_ok_s = 0.0
    self._rmta_low_speed_lead_s = 0.0
    self._rmta_preempt_lead_s = 0.0
    self._rmta_ot_lead_reaccel_s = 0.0
    self._rmta_ot_left_brake_s = 0.0
    self._rmta_lane1_cruise_s = 0.0
    self._rmta_curve_exit_hold_s = 0.0
    self._rmta_lc_requested = False
    self._rmta_lc_kind = ""
    self._rmta_preblink_s = 0.0
    self._rmta_preblink_target_s = 1.7
    self._rmta_preblink_soft_bad_s = 0.0
    self._rmta_road_q_ema = 0.5
    self._rmta_stock_guard_hold_s = 0.0
    self._rmta_stock_outward_s = 0.0
    self._rmta_1b5_taper_s = 0.0
    self._rmta_1b5_parallel_s = 0.0
    self._rmta_ot_bsd_abort_cnt = 0
    self._rmta_ot_bsd_abort_age_s = 0.0
    self._rmta_lead_lost_s = 0.0
    self._rmta_no_lead_s = 0.0
    self._rmta_mid_speed_lead_s = 0.0
    self._rmta_fork_paused = False
    self._rmta_link5_expressway_seen = False
    self._rmta_link5_low_limit_s = 0.0
    self._rmta_left_blue_lane_hold_s = 0.0
    self._rmta_lane_end_cooldown_s = 0.0
    self._rmta_fork_lc_cooldown_s = 0.0
    self._rmta_steer_pressed_s = 0.0
    self._rmta_lane1_hold_blocked_s = 0.0
    self._rmta_lane1_clear_s = 0.0
    self._rmta_lane1_from_ot_timeout = False
    self._rmta_lane1_ot_boost_s = 0.0
    self._rmta_prev_v_cruise_kph = 0.0
    self._rmta_l1_right_busy_s = 0.0
    self._rmta_r_slow_mem_s = 0.0
    self._rmta_r_clear_s = 0.0
    self._rmta_overtake_pending = False
    self._rmta_overtake_pending_s = 0.0
    self._rmta_overtake_lc_started = False
    self._rmta_overtake_lc_crossed = False
    self._rmta_overtake_in_left = False
    self._rmta_overtake_returning = False
    self._rmta_overtake_return_lc_started = False
    self._rmta_overtake_return_crossed = False
    self._rmta_return_retry_cd_s = 0.0
    self._rmta_overtake_elapsed_s = 0.0
    self._rmta_right_return_clear_s = 0.0
    self._rmta_ot_d0 = 0.0
    self._rmta_ot_v0 = 0.0
    self._rmta_ot_rel_passed_m = 0.0
    self._rmta_ot_bsd_or_rr_seen = False
    self._rmta_ot_rr_clear_s = 0.0
    self._rmta_ot_timeout_clear_s = 0.0
    self._rmta_ot_timeout_blk_s = 0.0
    self._rmta_tunnel_exit_cd_s = 0.0
    self._rmta_prev_tunnel = False
    self._rmta_left_clear_s = 0.0
    self._rmta_climb_locked = False
    self._rmta_merge_hold_s = 0.0
    self._rmta_fork_prepos_s = 0.0
    self._rmta_meta_r_narrow_s = 0.0
    self._rmta_meta_r_open_s = 0.0
    self._rmta_cam_exp_hist.clear()
    self._rmta_cam_exp_spike_s = 0.0
    self._rmta_cam_exp_clear_s = 0.0
    self._rmta_cam_tunnel_active = False
    self._rmta_cam_tunnel_elapsed_s = 0.0
    self._rmta_ot_escape_clear_s = 0.0
    self._rmta_lr_prev_dist = 0.0
    self._rmta_rr_prev_dist = 0.0
    self._rmta_lr_vel_ema = 0.0
    self._rmta_rr_vel_ema = 0.0
    self._rmta_lr_zero_s = 1.0
    self._rmta_rr_zero_s = 1.0
    self._rmta_lr_sat_s = 0.0
    self._rmta_rr_sat_s = 0.0
    self._rmta_lr_rec_s = 0.0
    self._rmta_rr_rec_s = 0.0
    self._rmta_lr_rec_sat_s = 0.0
    self._rmta_rr_rec_sat_s = 0.0
    self._rmta_lr_receding_sat = False
    self._rmta_rr_receding_sat = False
    self._rmta_lr_far_blocked = False
    self._rmta_rr_far_blocked = False
    self._rmta_lr_urgent_blocked = False
    self._rmta_rr_urgent_blocked = False
    self._rmta_lf_hist = []
    self._rmta_rf_hist = []
    self._rmta_lf_cutin = False
    self._rmta_rf_cutin = False
    self._set_rmta_overtake_shm(False)

  @staticmethod
  def _rmta_target_lane_front_safe(target_lead, v_ego: float, min_dist: float,
                                   min_speed_kph: float = 40.0, min_ttc: float = 5.0) -> bool:
    """Blocks entering a lane with a stopped/slow vehicle ahead or insufficient TTC."""
    if not getattr(target_lead, "status", False):
      return True
    v_lead = float(getattr(target_lead, "vLead", 0.0))
    d_rel = float(getattr(target_lead, "dRel", 0.0))
    a_lead = float(getattr(target_lead, "aLead", 0.0))
    if (v_lead * CV.MS_TO_KPH) < min_speed_kph:
      return False
    if d_rel < min_dist or a_lead <= -1.5:
      return False
    rel_v = v_ego - v_lead
    if rel_v > 0.5 and (d_rel / rel_v) < min_ttc:
      return False
    return True

  @staticmethod
  def _update_rmta_rear_radar_side(dist: float, lat_dist: float, prev_dist: float, vel_ema: float,
                                   zero_s: float, sat_s: float, rec_s: float, rec_sat_s: float, receding_sat: bool):
    """Unlocks 0x1EA 25.0m saturation with 24.8/24.4m hysteresis, instant >0.3m/tick fast-approach drop, 5.5s receding cap, and 0.4s plateau grace."""
    if dist <= 0.05 or (lat_dist > 5.0 and dist >= 20.0):
      zero_s = min(5.0, zero_s + DT_MDL)
      if zero_s >= 0.5:
        return 0.0, 0.0, zero_s, 0.0, 0.0, 0.0, False, False, False
      return prev_dist, vel_ema, zero_s, sat_s, rec_s, rec_sat_s, receding_sat, False, False
    zero_s = 0.0
    in_sat = (dist >= 24.8) or (sat_s > 0.0 and dist >= 24.4)
    if in_sat:
      # Instant fast-approach guard inside saturation band (>0.3m single-tick drop = >6 m/s); immune to 0.1~0.2m CAN jitter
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
        # 5.5초 이상 포화 유지 시 2번째 후속 차량 재감지 위해 예외 해제
        if rec_sat_s >= 5.5:
          receding_sat = False
          sat_s = 0.0
      sat_s = min(30.0, sat_s + DT_MDL)
      blk_overtake = (not receding_sat) and (sat_s < 7.5)
      blk_urgent = (not receding_sat) and (sat_s < 4.5)
      return dist, vel_ema, zero_s, sat_s, rec_s, rec_sat_s, receding_sat, blk_overtake, blk_urgent
    was_in_sat = (sat_s > 0.0)
    sat_s = 0.0
    rec_sat_s = 0.0
    if was_in_sat or prev_dist >= 24.8:
      # Dropped cleanly below 24.4m hysteresis from saturation (incl. 24.4~24.7m exit) -> immediate approach velocity cue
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
      # 1~2 tick CAN quantization plateau grace (0.4s decay instead of instant wipe)
      rec_s = max(0.0, rec_s - 0.5 * DT_MDL)
    else:
      rec_s = 0.0
    blocked = not (rec_s >= 0.4)
    return dist, vel_ema, zero_s, sat_s, rec_s, rec_sat_s, False, blocked, blocked

  @staticmethod
  def _update_rmta_front_cutin(dist: float, lat_dist: float, hist: list, steer_deg: float):
    """Detects 3-frame (0.15s) continuous inward Cut-In on straight roads (|steer|<=10 deg, 0.02-0.04% false rate)."""
    hist = (hist + [(dist, lat_dist)])[-4:]
    cutin = False
    if abs(steer_deg) <= 10.0 and len(hist) == 4 and all(0.05 < d < 35.0 for d, _ in hist) and lat_dist <= 2.2:
      if (hist[0][1] - lat_dist) >= 0.25 and (hist[0][0] - dist) >= 0.20:
        cutin = True
    return hist, cutin

  def _rmta_side_strict_clear(self, side: SideState, urgent: bool = False) -> bool:
    """Double-checks BSD, side object, 0x1EA rear radar (7.5s overtake / 4.5s fork-merge), Cut-In, and dashed line."""
    if side is self.left:
      far_blocked = self._rmta_lr_urgent_blocked if urgent else self._rmta_lr_far_blocked
      cutin_blocked = self._rmta_lf_cutin
    else:
      far_blocked = self._rmta_rr_urgent_blocked if urgent else self._rmta_rr_far_blocked
      cutin_blocked = self._rmta_rf_cutin
    blue_bus_blocked = (
      side is self.left and not urgent
      and (side.lane_line_info_raw // 10 == 3 or self._rmta_left_blue_lane_hold_s > 0.0)
    )
    return (
      side.lane_change_available
      and side.lane_line_info_mod in (0, 5)
      and not blue_bus_blocked
      and not side.side_object_detected
      and side.bsd_hold_counter == 0
      and not far_blocked
      and not cutin_blocked
    )

  @staticmethod
  def _rmta_lin_interp(x: float, xs: tuple, ys: tuple) -> float:
    if x <= xs[0]:
      return ys[0]
    if x >= xs[-1]:
      return ys[-1]
    for i in range(len(xs) - 1):
      if xs[i] <= x <= xs[i + 1]:
        t = (x - xs[i]) / (xs[i + 1] - xs[i])
        return ys[i] + t * (ys[i + 1] - ys[i])
    return ys[-1]

  def _rmta_update_road_quality(self, carstate, p_l, p_r, ly0, ry0) -> float:
    """Step 51: Asymmetric road/lane quality EMA (fast 0.2s decay on rain/glare/mismatch, slow 2.0s recovery).
    Caps at 0.5 (Step 50 neutral) whenever 0x1B5 stock camera is absent so missing sensors never loosen guards."""
    if p_l is None or p_r is None:
      return self._rmta_road_q_ema
    avg_p = 0.5 * (p_l + p_r)
    q_lane = max(0.0, min(1.0, (avg_p - 0.72) / 0.14))
    has_1b5 = False
    max_diff = 0.0
    if getattr(carstate, "rmtaStockLeftValid", False) and ly0 is not None:
      has_1b5 = True
      max_diff = max(max_diff, abs(float(getattr(carstate, "rmtaStockLeftPositionM", 0.0)) - ly0))
    if getattr(carstate, "rmtaStockRightValid", False) and ry0 is not None:
      has_1b5 = True
      max_diff = max(max_diff, abs(float(getattr(carstate, "rmtaStockRightPositionM", 0.0)) - ry0))
    if has_1b5:
      q_1b5 = max(0.0, min(1.0, (0.30 - max_diff) / 0.15))
      q_raw = min(q_lane, q_1b5)
    else:
      q_raw = min(q_lane, 0.5)
    alpha = 0.14 if q_raw < self._rmta_road_q_ema else 0.05
    self._rmta_road_q_ema += alpha * (q_raw - self._rmta_road_q_ema)
    # Step 52: 순정 카메라 차선이탈 보정 활성 시, 모델 붕괴+순정 이탈 위험(바깥 유령 괴리 또는 LDW) 감지되면
    # 자동 차선변경(추월·1차로복귀)만 2초 보류 (운전자 수동 깜빡이 차선변경은 절대 잠그지 않음)
    if self._rmta_stock_guard_hold_s > 0.0:
      self._rmta_stock_guard_hold_s = max(0.0, self._rmta_stock_guard_hold_s - DT_MDL)
    if self.rmta_stock_lane_guard:
      mdl_bad = (avg_p < 0.55 or min(p_l, p_r) < 0.45 or (ly0 is not None and ry0 is not None and (ry0 - ly0) > 4.0))
      outward_hit = False
      ldw_hit = False
      if getattr(carstate, "rmtaStockLeftValid", False):
        lp_s = float(getattr(carstate, "rmtaStockLeftPositionM", 0.0) or 0.0)
        if ly0 is not None and ((-ly0) - (-lp_s)) >= 0.50 and abs(lp_s) < 1.25:
          outward_hit = True
        if int(getattr(carstate, "rmtaStockLeftLdw", 0) or 0) > 0 and mdl_bad and abs(lp_s) < 1.35:
          ldw_hit = True
      if getattr(carstate, "rmtaStockRightValid", False):
        rp_s = float(getattr(carstate, "rmtaStockRightPositionM", 0.0) or 0.0)
        if ry0 is not None and (ry0 - rp_s) >= 0.50 and abs(rp_s) < 1.25:
          outward_hit = True
        if int(getattr(carstate, "rmtaStockRightLdw", 0) or 0) > 0 and mdl_bad and abs(rp_s) < 1.35:
          ldw_hit = True
      self._rmta_stock_outward_s = (self._rmta_stock_outward_s + DT_MDL) if outward_hit else 0.0
      if ldw_hit or self._rmta_stock_outward_s >= 0.15:
        self._rmta_stock_guard_hold_s = 2.0
    else:
      self._rmta_stock_outward_s = 0.0
      self._rmta_stock_guard_hold_s = 0.0
    return self._rmta_road_q_ema

  def _rmta_update_1b5_merge_taper(self, carstate) -> tuple[bool, bool]:
    """Step 53: K8 0x1B5 asymmetric lane-end taper cross-check for K8LaneEndMergeAssist.
    Returns (taper_confirmed, parallel_confirmed):
      - taper_confirmed: both 0x1B5 lanes q==3, unsaturated, shapeValid, narrowing >=0.40m@15m & rhdg-lhdg <= -0.025 rad for >=0.50s.
      - parallel_confirmed: both 0x1B5 lanes q==3, unsaturated, shapeValid, width >=2.85m, parallel (<0.15m narrowing & |rhdg-lhdg| < 0.015 rad) for >=0.50s.
    Fail-open (False, False) whenever 0x1B5 is missing, degraded, or saturated on either side."""
    lv = bool(getattr(carstate, "rmtaStockLeftValid", False)) and bool(getattr(carstate, "rmtaStockLeftShapeValid", False))
    rv = bool(getattr(carstate, "rmtaStockRightValid", False)) and bool(getattr(carstate, "rmtaStockRightShapeValid", False))
    lq = int(getattr(carstate, "rmtaStockLeftQual", 0) or 0)
    rq = int(getattr(carstate, "rmtaStockRightQual", 0) or 0)
    lp = float(getattr(carstate, "rmtaStockLeftPositionM", 0.0) or 0.0)
    rp = float(getattr(carstate, "rmtaStockRightPositionM", 0.0) or 0.0)
    lh = float(getattr(carstate, "rmtaStockLeftHeadingRad", 0.0) or 0.0)
    rh = float(getattr(carstate, "rmtaStockRightHeadingRad", 0.0) or 0.0)
    lc = float(getattr(carstate, "rmtaStockLeftCurvatureInvM", 0.0) or 0.0)
    rc = float(getattr(carstate, "rmtaStockRightCurvatureInvM", 0.0) or 0.0)
    both_q3 = (lv and rv and lq == 3 and rq == 3
               and (-1.95 < lp < -0.20) and (0.20 < rp < 1.95)
               and abs(lh) < 0.15 and abs(rh) < 0.15)
    if not both_q3:
      self._rmta_1b5_taper_s = 0.0
      self._rmta_1b5_parallel_s = 0.0
      return False, False
    w0 = rp - lp
    w15 = (rp + rh * 15.0 + 0.5 * rc * 225.0) - (lp + lh * 15.0 + 0.5 * lc * 225.0)
    narrow_m = w0 - w15
    hdg_conv = rh - lh
    is_taper = (1.8 <= w0 <= 4.2) and (narrow_m >= 0.40) and (hdg_conv <= -0.025)
    is_parallel = (2.85 <= w0 <= 4.2) and (narrow_m < 0.15) and (abs(hdg_conv) < 0.015)
    self._rmta_1b5_taper_s = min(2.0, self._rmta_1b5_taper_s + DT_MDL) if is_taper else 0.0
    self._rmta_1b5_parallel_s = min(2.0, self._rmta_1b5_parallel_s + DT_MDL) if is_parallel else 0.0
    return (self._rmta_1b5_taper_s >= 0.50), (self._rmta_1b5_parallel_s >= 0.50)

  def _rmta_curve_and_steer_limits(self, v_kph: float, *, abort_hyst: bool = False):
    """Step 51+: Speed-adaptive steer limit + quality-adaptive 2-zone curve limits (blocks R<350m sharp curves, allows gentle R=450..750m expressway sweeps)."""
    q = max(0.0, min(1.0, self._rmta_road_q_ema))
    steer_max = self._rmta_lin_interp(v_kph, (70.0, 90.0, 110.0, 125.0), (8.0, 7.0, 6.0, 5.0))
    near_lim = 0.75 + 0.25 * q   # 0.75 (wet/dark) .. 1.00 (clear)
    far_lim = 0.85 + 0.30 * q    # 0.85 (wet/dark) .. 1.15 (clear)
    curv_lim = 0.75 + 0.25 * q   # 0.75 (wet/dark) .. 1.00 (clear)
    exit_hold_s = 2.0 - 1.0 * q  # 2.0s (wet/dark) .. 1.0s (clear)
    if abort_hyst:
      steer_max += 1.5
      near_lim += 0.20
      far_lim += 0.20
      curv_lim += 0.20
    return steer_max, near_lim, far_lim, curv_lim, exit_hold_s

  @staticmethod
  def _rmta_right_lead_slow(lead_r, v_cruise_kph: float) -> bool:
    """Step 59j: Return True if right-lane lead is slower than driver cruise setpoint (v_cruise - 2.0 kph)
    within dynamic safe distance max(130.0, dv_ms * 18.0 + 35.0). Strictly leadRight only."""
    if not getattr(lead_r, "status", False) or v_cruise_kph < 60.0:
      return False
    lr_d = float(getattr(lead_r, "dRel", 999.0))
    lr_v_kph = float(getattr(lead_r, "vLead", 0.0)) * CV.MS_TO_KPH
    if not (math.isfinite(lr_d) and math.isfinite(lr_v_kph)):
      return False
    if lr_v_kph < (v_cruise_kph - 2.0):
      dv_ms = max(0.0, (v_cruise_kph - lr_v_kph) / CV.MS_TO_KPH)
      dyn_req_m = max(130.0, dv_ms * 18.0 + 35.0)
      if lr_d < dyn_req_m:
        return True
    return False

  @staticmethod
  def _rmta_overtake_decel_bad(a_ego: float, lead, v_ego: float, *, entry: bool = False) -> bool:
    """Step 51: Separate gentle ACC closing on steady slow lead from real traffic-jam braking / close approach.
    Entry thresholds (-1.1, 20m/0.85s) are strictly tighter than pre-blink abort (-1.2, 18m/0.80s) for clean hysteresis."""
    a_thr = -1.1 if entry else -1.2
    d_min = max(20.0, v_ego * 0.85) if entry else max(18.0, v_ego * 0.80)
    if a_ego < a_thr:
      return True
    if lead is not None and getattr(lead, "status", False):
      if float(getattr(lead, "aLead", 0.0)) <= -0.8:
        return True
      if float(getattr(lead, "dRel", 999.0)) < d_min:
        return True
    return False

  def _start_rmta_lc(self, blinker_dir: int, kind: str, *, carstate=None, target_lead=None, opening: bool = False):
    """Step 51: Arm rmtA lane change with adaptive early human-like pre-blink (locked once at arming):
    overtake_left 1.7~2.1s, overtake_return 1.9~2.2s, lane1_return 2.0~2.3s, fork 1.2s(opening)/1.6s(dashed), merge 1.2s."""
    v_kph = float(getattr(carstate, "vEgo", 25.0)) * CV.MS_TO_KPH if carstate is not None else 90.0
    q = max(0.0, min(1.0, self._rmta_road_q_ema))
    if kind == "fork":
      base_preblink = 1.2 if opening else 1.6
    elif kind == "merge":
      base_preblink = 1.2
    elif kind == "overtake_left":
      base_preblink = min(2.1, self._rmta_lin_interp(v_kph, (75.0, 115.0), (1.7, 2.0)) + (1.0 - q) * 0.20)
      if target_lead is not None and getattr(target_lead, "status", False) and float(getattr(target_lead, "dRel", 999.0)) < 80.0:
        base_preblink = max(base_preblink, 1.85)
    elif kind == "overtake_return":
      base_preblink = min(2.2, self._rmta_lin_interp(v_kph, (75.0, 115.0), (1.9, 2.1)) + (1.0 - q) * 0.15)
    else:  # lane1_return
      base_preblink = min(2.3, self._rmta_lin_interp(v_kph, (75.0, 115.0), (2.0, 2.2)) + (1.0 - q) * 0.15)
    target_s = max(base_preblink, float(getattr(self, 'laneChangeDelay', 0.0)))
    self.carrot_lane_change_count = int((target_s + 2.0) / DT_MDL)
    self.carrot_blinker_state = blinker_dir
    self._rmta_lc_requested = True
    self._rmta_lc_kind = kind
    self._rmta_preblink_s = 0.0
    self._rmta_preblink_target_s = target_s
    self._rmta_preblink_soft_bad_s = 0.0
    self._rmta_lead_lost_s = 0.0

  @staticmethod
  def _rmta_model_lane_metrics(modeldata, v_ego: float):
    """Extract (pL, pR, ly0, ry0, max_lata_near_3s, max_lata_far_45s) from modeldata; returns None for unavailable fields."""
    if modeldata is None:
      return None, None, None, None, None, None
    probs = getattr(modeldata, "laneLineProbs", None)
    p_l = float(probs[1]) if probs is not None and len(probs) >= 3 else None
    p_r = float(probs[2]) if probs is not None and len(probs) >= 3 else None
    lines = getattr(modeldata, "laneLines", None)
    ly0 = ry0 = None
    if lines is not None and len(lines) >= 3:
      ly = getattr(lines[1], "y", None)
      ry = getattr(lines[2], "y", None)
      if ly is not None and len(ly) >= 1 and ry is not None and len(ry) >= 1:
        ly0, ry0 = float(ly[0]), float(ry[0])
    ori = getattr(modeldata, "orientationRate", None)
    oz = getattr(ori, "z", None) if ori is not None else None
    max_lata_near = max_lata_far = None
    if oz is not None and len(oz) >= 1:
      v_pos = max(0.0, float(v_ego))
      n_near = min(15, len(oz))
      max_lata_near = max(abs(float(oz[i])) for i in range(n_near)) * v_pos
      n_far = min(22, len(oz))
      max_lata_far = max(abs(float(oz[i])) for i in range(n_near, n_far)) * v_pos if n_far > n_near else 0.0
    return p_l, p_r, ly0, ry0, max_lata_near, max_lata_far

  def _rmta_target_meta_geometry(self, modeldata, target_side: SideState):
    """Step 58/59: Extract target adjacent lane (laneWidth, distanceToRoadEdge) from live SideState
    (populated in _process_sides BEFORE _update_k8_rmta_assist) with modelV2.meta fallback for offline replay/tests."""
    lw_raw = getattr(target_side, "lane_width", None) if target_side is not None else None
    re_raw = getattr(target_side, "dist_to_edge", None) if target_side is not None else None
    lw = float(lw_raw) if isinstance(lw_raw, (int, float)) and math.isfinite(lw_raw) and lw_raw > 0.0 else None
    re = float(re_raw) if isinstance(re_raw, (int, float)) and math.isfinite(re_raw) and re_raw > 0.0 else None
    if lw is None or re is None:
      meta = getattr(modeldata, "meta", None) if modeldata is not None else None
      if meta is not None:
        if lw is None:
          m_lw = getattr(meta, "laneWidthLeft" if target_side is self.left else "laneWidthRight", None)
          if isinstance(m_lw, (int, float)) and math.isfinite(m_lw) and m_lw > 0.0:
            lw = float(m_lw)
        if re is None:
          m_re = getattr(meta, "distanceToRoadEdgeLeft" if target_side is self.left else "distanceToRoadEdgeRight", None)
          if isinstance(m_re, (int, float)) and math.isfinite(m_re) and m_re > 0.0:
            re = float(m_re)
    return lw, re

  def _rmta_target_meta_ok(self, modeldata, target_side: SideState, *, abort_hyst: bool = False, fork_or_merge: bool = False) -> bool:
    """Step 58: Target adjacent lane width & road-edge safety gate (0.30m hysteresis for pre-blink, fail-open when absent)."""
    lw, re = self._rmta_target_meta_geometry(modeldata, target_side)
    if fork_or_merge:
      lw_min, re_min = 2.40, 2.10
    elif abort_hyst:
      lw_min, re_min = 2.20, 1.90
    else:
      lw_min, re_min = 2.50, 2.20
    if lw is not None and lw < lw_min:
      return False
    if re is not None and re < re_min:
      return False
    return True

  def _rmta_optional_lc_env_ok(self, carstate, modeldata, target_side: SideState, *, abort_hyst: bool = False, lane1_return: bool = False):
    """Step 51: Speed-adaptive steer + quality-adaptive 2-zone curve + wet/low-conf + wide-lane + 0x1B5 guard
    for optional LCs (K8RmtAAutoOvertake entry/return & K8KeepRightLane1Return). Fail-open when model/0x1B5 absent."""
    v_ego = float(getattr(carstate, "vEgo", 0.0))
    v_kph = v_ego * CV.MS_TO_KPH
    steer_deg = abs(float(getattr(carstate, "steeringAngleDeg", 0.0)))
    tgt_color = target_side.lane_line_info_raw // 10
    if tgt_color == 2 or (self.left.lane_line_info_raw // 10 == 2 and self.right.lane_line_info_raw // 10 == 2):
      return False, True
    if self._rmta_stock_guard_hold_s > 0.0:
      return False, False
    p_l, p_r, ly0, ry0, max_lata_near, max_lata_far = self._rmta_model_lane_metrics(modeldata, v_ego)
    avg_p_min = 0.55 if abort_hyst else 0.65
    min_p_min = 0.40 if abort_hyst else 0.50
    w_lo, w_hi = (2.3, 4.4) if abort_hyst else (2.5, 4.2)
    steer_max, near_lim, far_lim, curv_lata_max, _ = self._rmta_curve_and_steer_limits(v_kph, abort_hyst=abort_hyst)
    if lane1_return:
      q_l1 = max(0.0, min(1.0, self._rmta_road_q_ema))
      hyst_add = 0.15 if abort_hyst else 0.0
      near_lim = (0.95 + 0.20 * q_l1) + hyst_add
      far_lim = (1.05 + 0.25 * q_l1) + hyst_add
      curv_lata_max = (0.95 + 0.20 * q_l1) + hyst_add
    pos_diff_max = 0.65 if abort_hyst else 0.55
    if steer_deg > steer_max:
      return False, False
    if p_l is not None and p_r is not None:
      if ((p_l + p_r) * 0.5) < avg_p_min or min(p_l, p_r) < min_p_min:
        return False, False
    if ly0 is not None and ry0 is not None:
      width = ry0 - ly0
      if not (w_lo <= width <= w_hi):
        return False, False
    if max_lata_near is not None and max_lata_near > near_lim:
      return False, False
    if max_lata_far is not None and max_lata_far > far_lim:
      return False, False
    if getattr(carstate, "rmtaStockLeftValid", False) and ly0 is not None and (p_l is None or p_l > 0.5):
      if abs(float(getattr(carstate, "rmtaStockLeftPositionM", 0.0)) - ly0) > pos_diff_max:
        return False, False
    if getattr(carstate, "rmtaStockRightValid", False) and ry0 is not None and (p_r is None or p_r > 0.5):
      if abs(float(getattr(carstate, "rmtaStockRightPositionM", 0.0)) - ry0) > pos_diff_max:
        return False, False
    curv_vals = []
    if getattr(carstate, "rmtaStockLeftShapeValid", False):
      curv_vals.append(abs(float(getattr(carstate, "rmtaStockLeftCurvatureInvM", 0.0))))
    if getattr(carstate, "rmtaStockRightShapeValid", False):
      curv_vals.append(abs(float(getattr(carstate, "rmtaStockRightCurvatureInvM", 0.0))))
    if curv_vals and (sum(curv_vals) / len(curv_vals)) * (v_ego ** 2) > curv_lata_max:
      return False, False
    if not self._rmta_target_meta_ok(modeldata, target_side, abort_hyst=abort_hyst):
      return False, False
    return True, False

  def _clear_rmta_overtake_all(self):
    self.rmta_overtake_active = False
    self._rmta_overtake_pending = False
    self._rmta_overtake_pending_s = 0.0
    self._rmta_overtake_lc_started = False
    self._rmta_overtake_lc_crossed = False
    self._rmta_overtake_in_left = False
    self._rmta_overtake_returning = False
    self._rmta_overtake_return_lc_started = False
    self._rmta_overtake_return_crossed = False
    self._rmta_overtake_elapsed_s = 0.0
    self._rmta_right_return_clear_s = 0.0
    self._rmta_ot_escape_clear_s = 0.0
    self._set_rmta_overtake_shm(False)

  def _rmta_abort_preblink(self, is_overtake: bool = False, *, bsd_abort: bool = False, restore_overtake_return: bool = False):
    prev_kind = self._rmta_lc_kind
    self.carrot_lane_change_count = 0
    self.carrot_blinker_state = BLINKER_NONE
    self._rmta_lc_requested = False
    self._rmta_lc_kind = ""
    self._rmta_preblink_s = 0.0
    self._rmta_preblink_soft_bad_s = 0.0
    self._rmta_lead_lost_s = 0.0
    if self.lane_change_state == LaneChangeState.preLaneChange:
      self.lane_change_state = LaneChangeState.off
      self.lane_change_direction = LaneChangeDirection.none
    if restore_overtake_return and (prev_kind == "overtake_return" or self._rmta_overtake_returning):
      self._rmta_overtake_returning = False
      self._rmta_overtake_return_lc_started = False
      self._rmta_overtake_return_crossed = False
      self._rmta_overtake_in_left = True
      self.rmta_overtake_active = True
      self._rmta_right_return_clear_s = 0.0
      self._rmta_return_retry_cd_s = max(self._rmta_return_retry_cd_s, 2.0)
      return
    if is_overtake:
      self.rmta_overtake_active = False
      self._rmta_overtake_pending = False
      self._rmta_overtake_pending_s = 0.0
      self._rmta_overtake_lc_started = False
      self._rmta_overtake_lc_crossed = False
      if bsd_abort:
        self._rmta_ot_bsd_abort_cnt = min(5, self._rmta_ot_bsd_abort_cnt + 1)
        self._rmta_ot_bsd_abort_age_s = 0.0
        cd_s = 12.0 if self._rmta_ot_bsd_abort_cnt >= 2 else 6.0
      else:
        cd_s = 6.0
      self._rmta_overtake_cooldown_s = max(self._rmta_overtake_cooldown_s, cd_s)
      self._rmta_lane1_from_ot_timeout = False
      self._set_rmta_overtake_shm(False)

  def _update_k8_rmta_assist(self, carstate, modeldata, radarState, lateral_active, driver_st, stalk_press, atc_enabled, road_cam_exp=None):
    """K8 HEV rmtA assist hook (v2 stabilized: stopped-car/TTC guard, LC-completion verify, climb-lock, merge-hold, wiper hysteresis)."""
    if not (self.rmta_junction_lane_change or self.rmta_auto_overtake or self.rmta_keep_right_lane1_return or self.rmta_lane_end_merge or self.k8_stock_navi_atc):
      self._reset_rmta_state()
      return

    self._rmta_overtake_cooldown_s = max(0.0, self._rmta_overtake_cooldown_s - DT_MDL)
    self._rmta_return_retry_cd_s = max(0.0, self._rmta_return_retry_cd_s - DT_MDL)
    self._rmta_gas_grace_s = max(0.0, self._rmta_gas_grace_s - DT_MDL)
    self._rmta_lane1_manual_grace_s = max(0.0, self._rmta_lane1_manual_grace_s - DT_MDL)
    self._rmta_l1_right_busy_s = max(0.0, self._rmta_l1_right_busy_s - DT_MDL)
    self._rmta_r_slow_mem_s = max(0.0, self._rmta_r_slow_mem_s - DT_MDL)
    self._rmta_merge_hold_s = max(0.0, self._rmta_merge_hold_s - DT_MDL)
    self._rmta_lane_end_cooldown_s = max(0.0, self._rmta_lane_end_cooldown_s - DT_MDL)
    if self.lane_change_state == LaneChangeState.off:
      self._rmta_fork_lc_cooldown_s = max(0.0, self._rmta_fork_lc_cooldown_s - DT_MDL)

    # K8 0x1EA 후측방 원거리(7.5s 추월 / 4.5s 분기·합류) + 전측방 3프레임 직진 Cut-In 방어 (수동 깜빡이 무간섭)
    lr_dist = float(getattr(carstate, "leftRearLongDist", 0.0))
    rr_dist = float(getattr(carstate, "rightRearLongDist", 0.0))
    lr_lat = float(getattr(carstate, "leftRearLatDist", 0.0))
    rr_lat = float(getattr(carstate, "rightRearLatDist", 0.0))
    (self._rmta_lr_prev_dist, self._rmta_lr_vel_ema, self._rmta_lr_zero_s, self._rmta_lr_sat_s,
     self._rmta_lr_rec_s, self._rmta_lr_rec_sat_s, self._rmta_lr_receding_sat,
     self._rmta_lr_far_blocked, self._rmta_lr_urgent_blocked) = self._update_rmta_rear_radar_side(
      lr_dist, lr_lat, self._rmta_lr_prev_dist, self._rmta_lr_vel_ema, self._rmta_lr_zero_s,
      self._rmta_lr_sat_s, self._rmta_lr_rec_s, self._rmta_lr_rec_sat_s, self._rmta_lr_receding_sat
    )
    (self._rmta_rr_prev_dist, self._rmta_rr_vel_ema, self._rmta_rr_zero_s, self._rmta_rr_sat_s,
     self._rmta_rr_rec_s, self._rmta_rr_rec_sat_s, self._rmta_rr_receding_sat,
     self._rmta_rr_far_blocked, self._rmta_rr_urgent_blocked) = self._update_rmta_rear_radar_side(
      rr_dist, rr_lat, self._rmta_rr_prev_dist, self._rmta_rr_vel_ema, self._rmta_rr_zero_s,
      self._rmta_rr_sat_s, self._rmta_rr_rec_s, self._rmta_rr_rec_sat_s, self._rmta_rr_receding_sat
    )
    steer_deg = float(getattr(carstate, "steeringAngleDeg", 0.0))
    self._rmta_lf_hist, self._rmta_lf_cutin = self._update_rmta_front_cutin(
      float(getattr(carstate, "leftLongDist", 0.0)), float(getattr(carstate, "leftLatDist", 0.0)), self._rmta_lf_hist, steer_deg
    )
    self._rmta_rf_hist, self._rmta_rf_cutin = self._update_rmta_front_cutin(
      float(getattr(carstate, "rightLongDist", 0.0)), float(getattr(carstate, "rightLatDist", 0.0)), self._rmta_rf_hist, steer_deg
    )

    # Step 56c (5cfd2a0): Cache wiperSpeed schema existence once to eliminate 20Hz pycapnp C++ AttributeError overhead
    if self._rmta_cs_has_wiper is None:
      sch = getattr(carstate, "schema", None)
      fnames = getattr(sch, "fieldnames", None) if sch is not None else None
      self._rmta_cs_has_wiper = ("wiperSpeed" in fnames) if fnames is not None else hasattr(carstate, "wiperSpeed")
    wiper_high = (int(getattr(carstate, "wiperSpeed", 0)) >= 2) if self._rmta_cs_has_wiper else False
    if wiper_high:
      self._rmta_wiper_high_s += DT_MDL
      self._rmta_wiper_calm_s = 0.0
      if self._rmta_wiper_high_s >= 5.0:
        self._rmta_wiper_blocked = True
    else:
      self._rmta_wiper_high_s = 0.0
      self._rmta_wiper_calm_s += DT_MDL
      if self._rmta_wiper_calm_s >= 25.0:
        self._rmta_wiper_blocked = False

    if self._rmta_overtake_in_left:
      self._rmta_overtake_elapsed_s += DT_MDL
      # 우측 복귀 완료 전까지 1차로 추월 상태(+14km/h 보정) 유지 (카메라·커브·앞차·분기·브레이크·크루즈 내림 시 즉시 해제)

    hazard = bool(carstate.leftBlinker and carstate.rightBlinker)
    roundabout = bool(getattr(carstate, "naviRoundabout", False))
    # Step 59b (F36): 0x4A3 TunnelExist + 주간 camExp 상대 급등(진입·유지 중 기준선 동결, base_ce<=6.0, 180s 상한+버퍼 리셋, 0.30s 드롭 디바운스)
    v_ego_tmp_kph = float(carstate.vEgo) * CV.MS_TO_KPH
    if isinstance(road_cam_exp, (int, float)) and math.isfinite(road_cam_exp) and road_cam_exp > 0.0:
      if len(self._rmta_cam_exp_hist) >= 100:
        sb_ce = sorted(self._rmta_cam_exp_hist)
        base_ce = max(0.3, sb_ce[len(sb_ce) // 4])
        if (not self._rmta_cam_tunnel_active) and base_ce <= 6.0 and road_cam_exp >= 10.0 and road_cam_exp >= (base_ce * 4.0) and v_ego_tmp_kph >= 30.0:
          self._rmta_cam_exp_spike_s = min(5.0, self._rmta_cam_exp_spike_s + DT_MDL)
          self._rmta_cam_exp_clear_s = 0.0
          if self._rmta_cam_exp_spike_s >= 0.40:
            self._rmta_cam_tunnel_active = True
            self._rmta_cam_tunnel_elapsed_s = 0.0
        elif self._rmta_cam_tunnel_active:
          self._rmta_cam_exp_spike_s = 0.0
          self._rmta_cam_tunnel_elapsed_s += DT_MDL
          if self._rmta_cam_tunnel_elapsed_s >= 180.0:
            self._rmta_cam_tunnel_active = False
            self._rmta_cam_exp_clear_s = 0.0
            self._rmta_cam_tunnel_elapsed_s = 0.0
            self._rmta_cam_exp_hist.clear()
          elif road_cam_exp < 8.0 or road_cam_exp < (base_ce * 2.5):
            self._rmta_cam_exp_clear_s += DT_MDL
            if self._rmta_cam_exp_clear_s >= 0.30:
              self._rmta_cam_tunnel_active = False
              self._rmta_cam_exp_clear_s = 0.0
              self._rmta_cam_tunnel_elapsed_s = 0.0
          else:
            self._rmta_cam_exp_clear_s = 0.0
        else:
          self._rmta_cam_exp_spike_s = 0.0
      if (not self._rmta_cam_tunnel_active) and self._rmta_cam_exp_spike_s == 0.0:
        self._rmta_cam_exp_hist.append(float(road_cam_exp))
    elif self._rmta_cam_tunnel_active:
      self._rmta_cam_exp_spike_s = 0.0
      self._rmta_cam_exp_clear_s += DT_MDL
      if self._rmta_cam_exp_clear_s >= 0.30:
        self._rmta_cam_tunnel_active = False
        self._rmta_cam_exp_clear_s = 0.0
        self._rmta_cam_tunnel_elapsed_s = 0.0
    else:
      self._rmta_cam_exp_spike_s = 0.0
      self._rmta_cam_exp_clear_s = 0.0
    tunnel = bool(getattr(carstate, "naviTunnel", False) or getattr(carstate, "rmtaTunnelHold", False) or self._rmta_cam_tunnel_active)
    if self._rmta_prev_tunnel and not tunnel:
      self._rmta_tunnel_exit_cd_s = 3.5
    elif self._rmta_tunnel_exit_cd_s > 0.0:
      self._rmta_tunnel_exit_cd_s = max(0.0, self._rmta_tunnel_exit_cd_s - DT_MDL)
    self._rmta_prev_tunnel = tunnel
    toll = bool(getattr(carstate, "rmtaNaviToll", False))
    merge_stab = bool(getattr(carstate, "rmtaMergeStabilizing", False))
    link_class = int(getattr(carstate, "rmtaLinkClass", 0))
    fork_type = int(getattr(carstate, "rmtaForkType", 0))
    fork_pair = bool(getattr(carstate, "rmtaForkPairActive", False))
    fork_countdown_raw = bool(getattr(carstate, "rmtaForkCountdownActive", False))
    stub_type = int(getattr(carstate, "rmtaStubBranchType", 0))
    v_ego = float(carstate.vEgo)
    v_ego_kph = v_ego * CV.MS_TO_KPH
    vc_raw = float(getattr(carstate, "vCruise", 0.0))
    v_cruise_kph = vc_raw if (10.0 <= vc_raw < 250.0) else (float(carstate.cruiseState.speed) * CV.MS_TO_KPH)
    a_ego = float(getattr(carstate, "aEgo", 0.0))
    r_lead_slow_now = self._rmta_right_lead_slow(radarState.leadRight, v_cruise_kph)
    # Step 59j: 우측 저속차 기억(overtake_return 7s / lane1_return 15s) + 1.5s 연속 클리어
    # (추월 대상 차량을 아직 통과하기 전인 overtake_in_left 초반에는 추월 대상 자체로 메모리가 오염되지 않게 제외)
    r_slow_mem_arm_ok = (
      (not self._rmta_overtake_pending)
      and ((not self._rmta_overtake_in_left) or self._rmta_ot_bsd_or_rr_seen or self._rmta_overtake_elapsed_s >= 20.0)
    )
    if r_lead_slow_now and r_slow_mem_arm_ok:
      is_ot_ret_ctx = bool(self._rmta_overtake_in_left or self._rmta_overtake_returning or self._rmta_lc_kind == "overtake_return")
      self._rmta_r_slow_mem_s = max(self._rmta_r_slow_mem_s, 7.0 if is_ot_ret_ctx else 15.0)
      self._rmta_r_clear_s = 0.0
    elif r_lead_slow_now or self._rmta_r_slow_mem_s > 0.0:
      self._rmta_r_clear_s = 0.0
    else:
      self._rmta_r_clear_s = min(10.0, self._rmta_r_clear_s + DT_MDL)

    p_l_m, p_r_m, ly0_m, ry0_m, max_lata_near_m, max_lata_far_m = self._rmta_model_lane_metrics(modeldata, v_ego)
    self._rmta_update_road_quality(carstate, p_l_m, p_r_m, ly0_m, ry0_m)
    _, near_lim_m, far_lim_m, _, curve_exit_hold_target = self._rmta_curve_and_steer_limits(v_ego_kph, abort_hyst=False)
    rmta_curve_decel = self._is_rmta_curve_decel_active()
    rmta_curve_ahead = (
      (max_lata_near_m is not None and max_lata_near_m > near_lim_m)
      or (max_lata_far_m is not None and max_lata_far_m > far_lim_m)
    )
    if rmta_curve_decel or rmta_curve_ahead:
      self._rmta_curve_exit_hold_s = max(self._rmta_curve_exit_hold_s, curve_exit_hold_target)
    elif self._rmta_curve_exit_hold_s > 0.0:
      self._rmta_curve_exit_hold_s = max(0.0, self._rmta_curve_exit_hold_s - DT_MDL)
    rmta_curve_hold = rmta_curve_decel or rmta_curve_ahead or (self._rmta_curve_exit_hold_s > 0.0)
    if self._rmta_ot_bsd_abort_cnt > 0:
      self._rmta_ot_bsd_abort_age_s += DT_MDL
      if self._rmta_ot_bsd_abort_age_s >= 25.0:
        self._rmta_ot_bsd_abort_cnt = 0
        self._rmta_ot_bsd_abort_age_s = 0.0
    if not getattr(radarState.leadOne, "status", False):
      self._rmta_no_lead_s = min(10.0, self._rmta_no_lead_s + DT_MDL)
      if self._rmta_no_lead_s >= 3.0:
        self._rmta_ot_bsd_abort_cnt = 0
        self._rmta_ot_bsd_abort_age_s = 0.0
    else:
      self._rmta_no_lead_s = 0.0
    if self.left.lane_line_info_raw // 10 == 3:
      self._rmta_left_blue_lane_hold_s = 10.0
    elif self._rmta_left_blue_lane_hold_s > 0.0:
      self._rmta_left_blue_lane_hold_s = max(0.0, self._rmta_left_blue_lane_hold_s - DT_MDL)
    if not fork_pair and fork_type != 2 and not fork_countdown_raw:
      self._rmta_fork_paused = False
    elif driver_st == BLINKER_LEFT or stalk_press == BLINKER_LEFT:
      self._rmta_fork_paused = True
    # 본선 주행 중 우측 IC/휴게소 합류 구간(0x4BF=0x01) 감지 시 5초간 추월/우측 복귀 보류
    if fork_pair and stub_type == 0x01 and link_class in (1, 5):
      self._rmta_merge_hold_s = max(self._rmta_merge_hold_s, 5.0)

    if carstate.gasPressed:
      self._rmta_gas_grace_s = 3.0
    if carstate.steeringPressed:
      self._rmta_steer_pressed_s = min(5.0, self._rmta_steer_pressed_s + DT_MDL)
    else:
      self._rmta_steer_pressed_s = 0.0
    if driver_st != BLINKER_NONE or stalk_press != BLINKER_NONE or self._rmta_steer_pressed_s >= 1.5:
      # Step 59g: 단순 수동 진입/조작 해제는 40s 유예 없이 0s부터 18s(~20s) 자연 복귀 (40s 유예는 복귀 직접 취소 시에만 유지)
      self._rmta_lane1_cruise_s = 0.0
      self._rmta_lane1_hold_blocked_s = 0.0
      self._rmta_lane1_clear_s = 0.0
      self._rmta_lane1_from_ot_timeout = False
      self._rmta_climb_locked = False  # 운전자 직접 개입 시 상향 잠금 해제

    if (not lateral_active or hazard or roundabout or carstate.brakePressed or carstate.trailerConnected
        or driver_st != BLINKER_NONE or stalk_press != BLINKER_NONE or atc_enabled):
      self._rmta_low_speed_lead_s = 0.0
      self._rmta_mid_speed_lead_s = 0.0
      self._rmta_preempt_lead_s = 0.0
      self._rmta_ot_bsd_abort_cnt = 0
      self._rmta_ot_bsd_abort_age_s = 0.0
      self._rmta_lane1_cruise_s = 0.0
      self._rmta_lane1_hold_blocked_s = 0.0
      self._rmta_lane1_clear_s = 0.0
      self._rmta_left_clear_s = 0.0
      self.rmta_fork_takeover = False
      self.rmta_merge_stop_takeover = False
      if self._rmta_lc_requested:
        self._rmta_abort_preblink(is_overtake=False, restore_overtake_return=False)
      self._clear_rmta_overtake_all()
      self._rmta_lane1_from_ot_timeout = False
      self._rmta_1b5_taper_s = 0.0
      self._rmta_1b5_parallel_s = 0.0
      if not lateral_active or link_class == 2:
        self._rmta_climb_locked = False
      self._set_rmta_overtake_shm(False)
      return

    eff_limit = float(getattr(carstate, "rmtaEffectiveSpeedLimit", 0.0))
    if link_class == 5:
      if eff_limit >= 80.0:
        self._rmta_link5_expressway_seen = True
        self._rmta_link5_low_limit_s = 0.0
      elif self._rmta_link5_expressway_seen and 60.0 <= eff_limit < 80.0:
        self._rmta_link5_low_limit_s = min(15.0, self._rmta_link5_low_limit_s + DT_MDL)
      else:
        self._rmta_link5_low_limit_s = 15.0
    elif link_class != 1:
      self._rmta_link5_expressway_seen = False
      self._rmta_link5_low_limit_s = 0.0
    link5_grace_ok = (link_class == 5 and self._rmta_link5_expressway_seen and 60.0 <= eff_limit < 80.0 and self._rmta_link5_low_limit_s < 10.0)
    expressway_road = (link_class == 1) or (link_class == 5 and eff_limit >= 80.0) or link5_grace_ok
    fork_expressway_road = (link_class == 1) or (link_class == 5 and (eff_limit >= 80.0 or (self._rmta_link5_expressway_seen and eff_limit >= 60.0)))
    # Step 50: LinkClass=5 70km/h 시내간선(s36~s38)에서는 Frwinfo==0 카운트다운 진출 차단 (80km/h+ 전용도로 & 고속도로만 허용)
    fork_countdown_ok = fork_countdown_raw and ((link_class == 1) or (link_class == 5 and eff_limit >= 80.0))

    # Step 50: preLaneChange(사전 깜빡이 1.2~1.5s) 도중 실시간 안전·환경 재검증 (위험 시 조향 0 상태로 즉시 취소)
    if self._rmta_lc_requested and self.lane_change_state == LaneChangeState.preLaneChange:
      is_left_req = (self.carrot_blinker_state == BLINKER_LEFT)
      tgt_side = self.left if is_left_req else self.right
      tgt_lead = radarState.leadLeft if is_left_req else radarState.leadRight
      is_urgent = self._rmta_lc_kind in ("fork", "merge")
      rear_blk = (self._rmta_lr_urgent_blocked if is_left_req else self._rmta_rr_urgent_blocked) if is_urgent else (
        self._rmta_lr_far_blocked if is_left_req else self._rmta_rr_far_blocked
      )
      cutin_blk = self._rmta_lf_cutin if is_left_req else self._rmta_rf_cutin
      min_f_dist = max(40.0, v_ego * 1.5) if is_urgent else max(35.0, v_ego * 1.5)
      front_ok = self._rmta_target_lane_front_safe(tgt_lead, v_ego, min_f_dist, min_speed_kph=30.0 if is_urgent else 40.0, min_ttc=4.0 if is_urgent else 5.0)
      if front_ok and self._rmta_lc_kind in ("overtake_return", "lane1_return") and r_lead_slow_now:
        self._rmta_r_slow_mem_s = max(self._rmta_r_slow_mem_s, 7.0 if self._rmta_lc_kind == "overtake_return" else 15.0)
        self._rmta_r_clear_s = 0.0
        front_ok = False
      tgt_prob = p_l_m if is_left_req else p_r_m
      side_hazard = (
        tgt_side.side_object_detected
        or tgt_side.bsd_hold_counter > 0
        or rear_blk or cutin_blk
      )
      if self._rmta_lc_kind == "overtake_left":
        decel_bad = self._rmta_overtake_decel_bad(a_ego, radarState.leadOne, v_ego, entry=False)
      elif not is_urgent:
        decel_bad = (a_ego < -0.7)
      else:
        decel_bad = False
      # Step 56c: Abort preLaneChange immediately if dashed->white solid line (1,3,4,8), left blue bus lane,
      # or driver holds steer >=0.5s during return reservation (127410c / 00000552 <0.5s bump filter)
      solid_line_now = tgt_side.lane_line_info_mod in (1, 3, 4, 8)
      blue_bus_now = is_left_req and (not is_urgent) and ((tgt_side.lane_line_info_raw // 10) == 3)
      # Step 59 (F35): preLaneChange 중 overtake_left 포함 운전자 >=0.5s 조향 취소 시 즉시 중단 + 30s 쿨다운
      driver_cancel_lc = (self._rmta_lc_kind in ("overtake_left", "overtake_return", "lane1_return")) and (self._rmta_steer_pressed_s >= 0.5)
      hard_bad = (
        toll or tunnel or self._rmta_wiper_blocked
        or side_hazard or not front_ok
        or (tgt_side.lane_line_info_raw // 10) == 2
        or solid_line_now or blue_bus_now or driver_cancel_lc
        or decel_bad
        or (is_urgent and tgt_prob is not None and tgt_prob < 0.45)
      )
      if hard_bad:
        if driver_cancel_lc:
          was_ot_left = (self._rmta_lc_kind == "overtake_left")
          self._rmta_abort_preblink(is_overtake=False, bsd_abort=False, restore_overtake_return=False)
          self._clear_rmta_overtake_all()
          self._rmta_lane1_cruise_s = 0.0
          self._rmta_lane1_clear_s = 0.0
          self._rmta_lane1_from_ot_timeout = False
          if was_ot_left:
            self._rmta_overtake_cooldown_s = max(self._rmta_overtake_cooldown_s, 30.0)
          else:
            self._rmta_lane1_manual_grace_s = max(self._rmta_lane1_manual_grace_s, 40.0)
        else:
          self._rmta_abort_preblink(
            is_overtake=(self._rmta_lc_kind == "overtake_left"),
            bsd_abort=side_hazard,
            restore_overtake_return=(self._rmta_lc_kind == "overtake_return"),
          )
        return
      if not is_urgent:
        env_ok, env_hard = self._rmta_optional_lc_env_ok(carstate, modeldata, tgt_side, abort_hyst=True, lane1_return=(self._rmta_lc_kind == "lane1_return"))
        if env_hard:
          self._rmta_abort_preblink(
            is_overtake=(self._rmta_lc_kind == "overtake_left"),
            restore_overtake_return=(self._rmta_lc_kind == "overtake_return"),
          )
          return
        if not env_ok:
          self._rmta_preblink_soft_bad_s += DT_MDL
          if self._rmta_preblink_soft_bad_s >= 0.20:
            self._rmta_abort_preblink(
              is_overtake=(self._rmta_lc_kind == "overtake_left"),
              restore_overtake_return=(self._rmta_lc_kind == "overtake_return"),
            )
            return
        else:
          self._rmta_preblink_soft_bad_s = 0.0

    # Step 59j: overtake_return / lane1_return laneChangeStarting 극초반(<=1.2s, 차선 넘기 전) 우측 저속차(leadRight 전용) 안전 취소
    if (self._rmta_lc_requested
        and self._rmta_lc_kind in ("overtake_return", "lane1_return")
        and self.lane_change_state == LaneChangeState.laneChangeStarting
        and self.lane_change_direction == LaneChangeDirection.right
        and self.lane_change_timer <= 1.2
        and self.crossing.since < 0.0
        and r_lead_slow_now):
      geom_safe_abort = (
        (ly0_m is not None and ry0_m is not None
         and math.isfinite(ly0_m) and math.isfinite(ry0_m)
         and abs(0.5 * (ly0_m + ry0_m)) < 0.55
         and abs(ry0_m) >= 1.15)
        or ((ly0_m is None or ry0_m is None) and self.lane_change_timer <= 0.6)
      )
      if geom_safe_abort:
        was_ot_ret = (self._rmta_lc_kind == "overtake_return")
        self._rmta_r_slow_mem_s = max(self._rmta_r_slow_mem_s, 7.0 if was_ot_ret else 15.0)
        self._rmta_r_clear_s = 0.0
        self.lane_change_state = LaneChangeState.off
        self.lane_change_direction = LaneChangeDirection.none
        self.lane_change_timer = 0.0
        self.lane_change_ll_prob = 1.0
        self._rmta_abort_preblink(is_overtake=False, bsd_abort=False, restore_overtake_return=was_ot_ret)
        return

    # Track active overtake_return above early-return guards (line 1205) so tunnel/gas/slowdown never leaves zombie state
    if self._rmta_overtake_returning:
      if self.lane_change_state == LaneChangeState.laneChangeStarting:
        self._rmta_overtake_return_lc_started = True
      elif self.lane_change_state == LaneChangeState.laneChangeFinishing:
        self._rmta_overtake_return_lc_started = True
        self._rmta_overtake_return_crossed = True
      elif self.lane_change_state == LaneChangeState.off and not self._rmta_lc_requested:
        if self._rmta_overtake_return_crossed:
          self._clear_rmta_overtake_all()
          self._rmta_overtake_cooldown_s = max(self._rmta_overtake_cooldown_s, 10.0)
        else:
          # Preblink/start ended without crossing -> restore overtake_in_left with 2.0s retry cooldown
          self._rmta_overtake_returning = False
          self._rmta_overtake_return_lc_started = False
          self._rmta_overtake_return_crossed = False
          self._rmta_overtake_in_left = True
          self.rmta_overtake_active = True
          self._rmta_right_return_clear_s = 0.0
          self._rmta_return_retry_cd_s = max(self._rmta_return_retry_cd_s, 2.0)

    # 1) Core Toggle 2: Junction Auto Lane Change (K8RmtAJunctionLaneChange)
    # Strictly expressway/highway only (blocks city roads LinkClass=0/4/6/7 & <50km/h), tollgate (15s&300m), and tunnels.
    self.rmta_fork_takeover = False
    # Step 59 (F34 통합): 확정 2km 카운트다운(rmtaForkCountdownActive)만 분기 진입 허용 (직진 본선 오탐 경로 폐기)
    fork_signal_ready = fork_countdown_ok
    if (self.rmta_junction_lane_change and (not self.k8_stock_navi_atc) and fork_expressway_road and v_ego_kph >= 50.0 and not self._rmta_fork_paused
        and self._rmta_fork_lc_cooldown_s <= 0.0 and not toll and not tunnel and self._rmta_tunnel_exit_cd_s <= 0.0 and not self._rmta_wiper_blocked
        and fork_signal_ready and self.lane_change_state == LaneChangeState.off):
      # Only drop +14 accel margin SHM here; clear full overtake/return states when fork LC actually fires
      self._set_rmta_overtake_shm(False)
      lead_r = radarState.leadRight
      right_front_ok = self._rmta_target_lane_front_safe(lead_r, v_ego, max(45.0, v_ego * 1.8), min_speed_kph=30.0, min_ttc=4.0)
      right_non_yellow = (self.right.lane_line_info_raw // 10) != 2
      # Step 56: 백색/황색 실선·길가장자리·방호벽(mod in 1,3,4,8) 자율 월선 전면 금지 (seg 20 갓길 진입 원천 차단)
      right_dashed = self.right.lane_line_info_mod in (0, 5)
      right_solid_blocked = self.right.lane_line_info_mod in (1, 3, 4, 8)
      right_prob_ok = (p_r_m is None) or (p_r_m >= 0.50)
      right_meta_ok = self._rmta_target_meta_ok(modeldata, self.right, fork_or_merge=True)
      lw_r_meta, re_r_meta = self._rmta_target_meta_geometry(modeldata, self.right)
      meta_right_opening = False
      if lw_r_meta is not None and re_r_meta is not None:
        if lw_r_meta <= 2.10 or re_r_meta <= 2.00:
          self._rmta_meta_r_narrow_s = min(5.0, self._rmta_meta_r_narrow_s + DT_MDL)
          self._rmta_meta_r_open_s = 0.0
        elif self._rmta_meta_r_narrow_s >= 0.30 and lw_r_meta >= 2.75 and re_r_meta >= 2.75:
          self._rmta_meta_r_open_s += DT_MDL
          if self._rmta_meta_r_open_s >= 0.15:
            meta_right_opening = True
            self._rmta_meta_r_narrow_s = 0.0
            self._rmta_meta_r_open_s = 0.0
        else:
          self._rmta_meta_r_open_s = 0.0
      else:
        self._rmta_meta_r_open_s = 0.0
      right_safety_ok = (
        self.right.lane_change_available
        and self.right.edge_available
        and right_meta_ok
        and right_non_yellow
        and (not right_solid_blocked)
        and right_prob_ok
        and not self.right.side_object_detected
        and self.right.bsd_hold_counter == 0
        and not self._rmta_rr_urgent_blocked
        and not self._rmta_rf_cutin
        and right_front_ok
      )
      right_opening = bool(self.right.lane_appeared or self.right.lane_available_trigger or meta_right_opening)
      left_fork_opening = bool(
        self.left.lane_available_trigger
        or (self.left.lane_available and not self.left.lane_available_last)
      )
      if right_safety_ok and right_dashed and not left_fork_opening:
        if right_opening:
          self._rmta_fork_prepos_s = 0.0
          self._clear_rmta_overtake_all()
          self._start_rmta_lc(BLINKER_RIGHT, "fork", carstate=carstate, target_lead=lead_r, opening=True)
          self._rmta_fork_lc_cooldown_s = 1.5
          return
        else:
          self._rmta_fork_prepos_s += DT_MDL
          if self._rmta_fork_prepos_s >= 0.20:
            self._rmta_fork_prepos_s = 0.0
            self._clear_rmta_overtake_all()
            self._start_rmta_lc(BLINKER_RIGHT, "fork", carstate=carstate, target_lead=lead_r, opening=False)
            self._rmta_fork_lc_cooldown_s = 1.5
            return
      else:
        self._rmta_fork_prepos_s = 0.0
        if right_opening and right_meta_ok and not left_fork_opening:
          self.rmta_fork_takeover = True
    else:
      self._rmta_fork_prepos_s = 0.0
      self._rmta_meta_r_narrow_s = 0.0
      self._rmta_meta_r_open_s = 0.0

    # 1-b) Experimental Toggle 4: K8LaneEndMergeAssist (LinkClass=1/2/5 early merge assist on ending lane; placed before expressway_road return)
    # Step 53: 0x1B5 asymmetric taper cross-check (suppress parallel continuing mainline false merge; allow night/rain merge when 0x1B5 q3/3 confirms 0.5s taper + dashed inner line; fail-open if 0x1B5 unavailable)
    self.rmta_merge_stop_takeover = False
    stock_taper_ok, stock_parallel_ok = self._rmta_update_1b5_merge_taper(carstate)
    merge_mdl_avg_p = (0.5 * (p_l_m + p_r_m)) if (p_l_m is not None and p_r_m is not None) else 1.0
    merge_weather_ok = (not self._rmta_wiper_blocked) or stock_taper_ok
    mainline_parallel_suppress = (link_class in (1, 5) and stock_parallel_ok and not stock_taper_ok)
    if (self.rmta_lane_end_merge and link_class in (1, 2, 5) and v_ego_kph >= 40.0
        and not toll and not tunnel and merge_weather_ok and not mainline_parallel_suppress
        and fork_pair and stub_type == 0x01 and self._rmta_lane_end_cooldown_s <= 0.0
        and self.lane_change_state == LaneChangeState.off):
      lead_l_m = radarState.leadLeft
      lead_r_m = radarState.leadRight
      if self._is_last_lane(self.right) and self._rmta_side_strict_clear(self.left, urgent=True):
        blind_rain_l = self._rmta_wiper_blocked and (merge_mdl_avg_p < 0.50 or (p_l_m is not None and p_l_m < 0.45))
        left_merge_ok = (not blind_rain_l) and self._rmta_target_meta_ok(modeldata, self.left, fork_or_merge=True) and self._rmta_target_lane_front_safe(lead_l_m, v_ego, max(40.0, v_ego * 1.5), min_speed_kph=30.0, min_ttc=4.0)
        if left_merge_ok:
          self._clear_rmta_overtake_all()
          self._start_rmta_lc(BLINKER_LEFT, "merge", carstate=carstate, target_lead=lead_l_m, opening=True)
          self._rmta_lane_end_cooldown_s = 8.0
          return
        else:
          self.rmta_merge_stop_takeover = True
      elif self._is_last_lane(self.left) and self._rmta_side_strict_clear(self.right, urgent=True):
        blind_rain_r = self._rmta_wiper_blocked and (merge_mdl_avg_p < 0.50 or (p_r_m is not None and p_r_m < 0.45))
        right_merge_ok = (not blind_rain_r) and self._rmta_target_meta_ok(modeldata, self.right, fork_or_merge=True) and self._rmta_target_lane_front_safe(lead_r_m, v_ego, max(40.0, v_ego * 1.5), min_speed_kph=30.0, min_ttc=4.0)
        if right_merge_ok:
          self._clear_rmta_overtake_all()
          self._start_rmta_lc(BLINKER_RIGHT, "merge", carstate=carstate, target_lead=lead_r_m, opening=True)
          self._rmta_lane_end_cooldown_s = 8.0
          return
        else:
          self.rmta_merge_stop_takeover = True

    road_ok = (not tunnel and not toll and not merge_stab and v_ego_kph >= 60.0 and expressway_road)
    confirm_s = 3.0 if link_class == 1 else 5.0
    self._rmta_highway_ok_s = min(confirm_s + 1.0, self._rmta_highway_ok_s + DT_MDL) if road_ok else 0.0
    if link_class == 2:
      self._rmta_climb_locked = False
    if self._rmta_highway_ok_s < confirm_s or self._rmta_gas_grace_s > 0.0:
      self._rmta_low_speed_lead_s = 0.0
      self._rmta_mid_speed_lead_s = 0.0
      self._rmta_preempt_lead_s = 0.0
      self._rmta_lane1_cruise_s = 0.0
      self._rmta_lane1_from_ot_timeout = False
      self._rmta_lane1_ot_boost_s = 0.0
      self._rmta_left_clear_s = 0.0
      # Step 59i (F43): 요금소·터널·고속도로 이탈·저속(<55kph) 진입 시 추월 상태 및 +14 SHM 부스트 즉시 완전 해제
      if toll or tunnel or (not expressway_road) or v_ego_kph < 55.0:
        self._clear_rmta_overtake_all()
      else:
        self._set_rmta_overtake_shm(self.rmta_overtake_active and (self._rmta_overtake_lc_started or self._rmta_overtake_in_left))
      return

    lw_l_meta, re_l_meta = self._rmta_target_meta_geometry(modeldata, self.left)
    l1_true_lane1 = (
      lw_l_meta is not None and re_l_meta is not None
      and 0.0 < lw_l_meta < 2.20
      and 0.0 < re_l_meta < 2.00
    )

    # 2) Core Toggle 3: Auto Overtake (1-lane-up -> LC completion verify -> safe return; blocks stopped cars & consecutive climbs)
    lead = radarState.leadOne
    lead_l = radarState.leadLeft
    lead_r = radarState.leadRight
    # Step 59: 분기 1,500m 전부터 신규 추월 잠금 (기존 추월 중 복귀는 350m 전까지 허용해 조기 복귀 유도)
    fork_ot_lock_ok = bool(getattr(carstate, "rmtaForkOvertakeLock", False)) and ((link_class == 1) or (link_class == 5 and eff_limit >= 80.0))
    sn_ot_lock = self.k8_stock_navi_atc and bool(getattr(carstate, "k8StockNaviOvertakeLock", False))
    sn_l1_lock = sn_ot_lock and int(getattr(carstate, "k8StockNaviTurnInfo", -1)) in (1, 3)
    fork_ot_block = bool(fork_countdown_ok or fork_ot_lock_ok or sn_ot_lock)
    if self.rmta_auto_overtake and (not fork_ot_block or self._rmta_overtake_pending or self._rmta_overtake_in_left or self._rmta_overtake_returning):
      if self._rmta_overtake_pending:
        # 좌측 차선변경 실제 완료 검증 (취소/실패 시 절대 우측(4차로) 오복귀 금지)
        self._rmta_overtake_pending_s += DT_MDL
        if not lead.status:
          self._rmta_lead_lost_s += DT_MDL
        else:
          self._rmta_lead_lost_s = 0.0
        left_front_ok = self._rmta_target_lane_front_safe(lead_l, v_ego, max(35.0, v_ego * 1.5), min_speed_kph=40.0, min_ttc=5.0)
        ot_side_haz = (
          self.left.side_object_detected
          or self.left.bsd_hold_counter > 0
          or self._rmta_lr_far_blocked
          or self._rmta_lf_cutin
        )
        abort_pre_lc = (
          self._rmta_overtake_decel_bad(a_ego, lead, v_ego, entry=False)
          or self._rmta_lead_lost_s >= 0.30
          or not left_front_ok
          or ot_side_haz
        )
        # Step 59: 차선변경 도중 우측 기존 차선 차량으로 bsd_or_rr_seen 조기 오판(OT#10) 방지 -> 좌측 진입 완료 후부터만 통과 감시
        if self.lane_change_state == LaneChangeState.laneChangeStarting:
          self._rmta_overtake_lc_started = True
        elif self.lane_change_state == LaneChangeState.laneChangeFinishing:
          self._rmta_overtake_lc_started = True
          self._rmta_overtake_lc_crossed = True
        elif self._rmta_overtake_lc_started and self.lane_change_state == LaneChangeState.off:
          if self._rmta_overtake_lc_crossed:
            # 실제 차선 통과(laneChangeFinishing) 후 완료 -> 원차선 복귀 감시 단계 진입
            self._rmta_overtake_pending = False
            self._rmta_overtake_pending_s = 0.0
            self._rmta_overtake_lc_started = False
            self._rmta_overtake_lc_crossed = False
            self._rmta_overtake_in_left = True
            self._rmta_overtake_elapsed_s = 0.0
            self._rmta_right_return_clear_s = 0.0
            self._rmta_ot_bsd_or_rr_seen = False
            self._rmta_ot_rr_clear_s = 0.0
            self._rmta_ot_escape_clear_s = 0.0
            self._rmta_ot_bsd_abort_cnt = 0
            self._rmta_ot_bsd_abort_age_s = 0.0
          else:
            # Step 59 (F35): laneChangeStarting 도중 운전자 조향/중단 취소 시 30s 쿨다운으로 연속 재발동 차단
            self._rmta_overtake_pending = False
            self._rmta_overtake_pending_s = 0.0
            self._rmta_overtake_lc_started = False
            self._rmta_overtake_lc_crossed = False
            self.rmta_overtake_active = False
            self._rmta_overtake_cooldown_s = max(self._rmta_overtake_cooldown_s, 30.0)
        elif (not self._rmta_overtake_lc_started) and (
          abort_pre_lc
          or (not self._rmta_lc_requested and self.lane_change_state == LaneChangeState.off)
          or self._rmta_overtake_pending_s >= max(4.5, self._rmta_preblink_target_s + 2.5)
        ):
          # 차선 경계 넘기 전 앞차 급제동/동시 좌측 이탈/토크미입력 만료/타임아웃 -> 안전 취소
          self._rmta_abort_preblink(is_overtake=True, bsd_abort=ot_side_haz)
      elif self._rmta_overtake_in_left:
        # Step 56c: 운전자가 >=0.5s 연속 수동 조향으로 1차로 유지 의사 표시 시 추월 복귀 예약 즉시 취소
        if self._rmta_steer_pressed_s >= 0.5:
          self._clear_rmta_overtake_all()
          self._rmta_lane1_manual_grace_s = max(self._rmta_lane1_manual_grace_s, 40.0)
          return
        # Step 59f: 좌측 추월 60.0s 도달 시 1차로+복귀ON이면 18.0s 선반영·부스트 유지 상태로 즉시 이관 (2·3차로/복귀OFF는 기존대로 안전 해제)
        if self._rmta_overtake_elapsed_s >= 60.0 and self.lane_change_state == LaneChangeState.off:
          self._clear_rmta_overtake_all()
          self._rmta_overtake_cooldown_s = max(self._rmta_overtake_cooldown_s, 30.0)
          if self.rmta_keep_right_lane1_return and l1_true_lane1 and not fork_ot_block:
            self._rmta_lane1_from_ot_timeout = True
            self._rmta_lane1_ot_boost_s = 0.0
            self._rmta_lane1_cruise_s = 18.0
            self._rmta_lane1_hold_blocked_s = 0.0
            self._rmta_lane1_clear_s = 0.0
            self._rmta_lane1_manual_grace_s = 0.0
            self._set_rmta_overtake_shm(True)
          return
        # 상위 1개 차선에서 추월 중: 연속 상위차선 진입 절대 금지, Pass-Confirm(실제 통과 확인) 후 복귀
        self._rmta_low_speed_lead_s = 0.0
        self._rmta_mid_speed_lead_s = 0.0
        self._rmta_preempt_lead_s = 0.0
        self._rmta_ot_rel_passed_m += max(0.0, v_ego - self._rmta_ot_v0) * DT_MDL
        rr_d_ot = float(getattr(carstate, "rightRearLongDist", 0.0) or 0.0)
        bsd_or_rr_now = bool(carstate.rightBlindspot or (0.0 < rr_d_ot < 15.0))
        if bsd_or_rr_now:
          self._rmta_ot_bsd_or_rr_seen = True
          self._rmta_ot_rr_clear_s = 0.0
        elif self._rmta_ot_bsd_or_rr_seen and (not carstate.rightBlindspot) and (rr_d_ot == 0.0 or rr_d_ot >= 15.0):
          self._rmta_ot_rr_clear_s += DT_MDL

        # Step 59b (F37): Pass-Confirm 우선 + 크루즈 상한 연동 탈출구 + 60.0s 부스트 상한
        # - 기본 복귀: 좌측 진입 후 bsdR/rRR 실제 통과 관측 -> 0.8s 클리어
        # - 탈출구(앞차가 3차로/IC로 빠진 경우): 20s 경과 + 우측 전방 >60m/부재 5.0s 연속 + v_ego >= v_esc_req
        # - 60.0s 상한 도달 시 강제 우측 복귀 없이 부스트만 안전 해제 후 K8KeepRightLane1Return 이관
        pass_confirmed = bool(self._rmta_ot_bsd_or_rr_seen and self._rmta_ot_rr_clear_s >= 0.8)
        v_esc_req = min(
          self._rmta_ot_v0 + (15.0 / CV.MS_TO_KPH),
          max(self._rmta_ot_v0 + (5.0 / CV.MS_TO_KPH), (v_cruise_kph - 2.0) / CV.MS_TO_KPH),
        )
        escape_clear_now = (
          (not carstate.rightBlindspot)
          and (rr_d_ot == 0.0 or rr_d_ot >= 20.0)
          and not (getattr(lead_r, "status", False) and float(getattr(lead_r, "dRel", 999.0)) <= 60.0)
          and (v_ego >= v_esc_req)
          and self.right.lane_change_available
        )
        if self._rmta_overtake_elapsed_s >= 20.0 and not pass_confirmed and escape_clear_now:
          self._rmta_ot_escape_clear_s += DT_MDL
        else:
          self._rmta_ot_escape_clear_s = 0.0
        pass_ok = pass_confirmed or (self._rmta_ot_escape_clear_s >= 5.0)
        min_r_front = max(60.0, v_ego * 2.5)
        right_front_ok = self._rmta_target_lane_front_safe(lead_r, v_ego, min_r_front, min_speed_kph=40.0, min_ttc=5.0)
        if right_front_ok and (r_lead_slow_now or self._rmta_r_slow_mem_s > 0.0 or self._rmta_r_clear_s < 1.5):
          right_front_ok = False
        return_env_ok, _ = self._rmta_optional_lc_env_ok(carstate, modeldata, self.right, abort_hyst=False)
        min_ot_stay_s = self._rmta_lin_interp(v_ego_kph, (70.0, 100.0), (6.5, 5.5))
        can_return_right = (
          pass_ok
          and not self._rmta_wiper_blocked
          and self._rmta_merge_hold_s <= 0.0
          and not rmta_curve_hold
          and return_env_ok
          and a_ego >= -0.7
          and not fork_countdown_ok
          and self._rmta_return_retry_cd_s <= 0.0
          and self.lane_change_state == LaneChangeState.off
          and self.carrot_lane_change_count == 0
          and self._rmta_overtake_elapsed_s >= min_ot_stay_s
          and self._rmta_side_strict_clear(self.right)
          and self.right.edge_available
          and right_front_ok
        )
        if can_return_right:
          self._rmta_right_return_clear_s += DT_MDL
          if self._rmta_right_return_clear_s >= 0.7:
            self._start_rmta_lc(BLINKER_RIGHT, "overtake_return", carstate=carstate, target_lead=lead_r)
            self._rmta_overtake_in_left = False
            self._rmta_overtake_returning = True
            self._rmta_overtake_return_lc_started = False
            self._rmta_overtake_return_crossed = False
            self._rmta_right_return_clear_s = 0.0
        else:
          self._rmta_right_return_clear_s = 0.0
      elif self._rmta_overtake_returning or fork_ot_block:
        self._rmta_low_speed_lead_s = 0.0
        self._rmta_mid_speed_lead_s = 0.0
        self._rmta_preempt_lead_s = 0.0
        self._rmta_left_clear_s = 0.0
      else:
        self._rmta_right_return_clear_s = 0.0
        left_strict_clear = self._rmta_side_strict_clear(self.left)
        self._rmta_left_clear_s = min(3.0, self._rmta_left_clear_s + DT_MDL) if left_strict_clear else 0.0
        lead_v_kph = (lead.vLead * CV.MS_TO_KPH) if lead.status else 0.0
        # 정체 비활성화 감속 비율: 크루즈 대비 40% 이상 감속된 정체 흐름에서는 자동 추월 비활성화
        congestion_drop = (v_cruise_kph >= 70.0) and (v_ego_kph < (v_cruise_kph * 0.60))
        # Step 59d: K8MultiLaneOvertakeFilter (왕복 6차로 이상 P3 통일 필터; 4차로 및 토글 OFF 시 Step 59c 100% 동일)
        num_lanes_59d = int(getattr(carstate, "rmtaNumLanes", 0))
        lw_l_59d, re_l_59d = self._rmta_target_meta_geometry(modeldata, self.left)
        lw_r_59d, re_r_59d = self._rmta_target_meta_geometry(modeldata, self.right)
        vision_both_59d = (
          lw_l_59d is not None and re_l_59d is not None and lw_l_59d >= 2.20 and re_l_59d >= 2.00
          and lw_r_59d is not None and re_r_59d is not None and lw_r_59d >= 2.20 and re_r_59d >= 2.00
        )
        ml_filter_active = self.rmta_multilane_ot_filter and (
          num_lanes_59d >= 3 or (num_lanes_59d == 0 and vision_both_59d)
        )
        spd_diff = (v_cruise_kph - lead_v_kph) if lead.status else 0.0
        if ml_filter_active:
          if lead.status and float(getattr(lead, "aLead", 0.0)) >= 0.8 and spd_diff < 20.0:
            self._rmta_ot_lead_reaccel_s = min(2.0, self._rmta_ot_lead_reaccel_s + DT_MDL)
          else:
            self._rmta_ot_lead_reaccel_s = 0.0
          ll_st_59d = bool(getattr(lead_l, "status", False))
          ll_d_59d = float(getattr(lead_l, "dRel", 999.0)) if ll_st_59d else 999.0
          ll_v_59d = (float(getattr(lead_l, "vLead", 0.0)) * CV.MS_TO_KPH) if ll_st_59d else 0.0
          ll_a_59d = float(getattr(lead_l, "aLead", 0.0)) if ll_st_59d else 0.0
          if ll_st_59d and ll_a_59d <= -0.9 and (ll_d_59d < 65.0 or (ll_d_59d < 95.0 and ll_v_59d < (v_cruise_kph * 1.05))):
            self._rmta_ot_left_brake_s = min(2.0, self._rmta_ot_left_brake_s + DT_MDL)
          else:
            self._rmta_ot_left_brake_s = 0.0
        else:
          self._rmta_ot_lead_reaccel_s = 0.0
          self._rmta_ot_left_brake_s = 0.0
        lead_slow_pct = 0.88 if ml_filter_active else 0.93
        lead_slow = (
          not congestion_drop
          and lead.status
          and v_cruise_kph >= 70.0
          and lead_v_kph >= 35.0
          and lead_v_kph < (v_cruise_kph * lead_slow_pct)
          and (self._rmta_ot_lead_reaccel_s < 0.25)
          and not self._rmta_overtake_decel_bad(a_ego, lead, v_ego, entry=True)
        )
        # Step 51: 판단 대기를 0.3~0.5s 줄이고 사전 깜빡이(1.7~2.1s)로 앞당겨 총 반응시간 유지 + 예고 극대화
        lead_preempt = (
          lead_slow
          and (25.0 <= lead.dRel <= 95.0)
          and spd_diff >= 12.0
        )
        lead_mid = (
          lead_slow
          and (lead.dRel <= 55.0)
          and (8.0 <= spd_diff < 12.0)
        )
        left_front_ok = self._rmta_target_lane_front_safe(lead_l, v_ego, max(45.0, v_ego * 1.8), min_speed_kph=40.0, min_ttc=5.0)
        # 다차로 연쇄 급감속(leadOne & leadLeft 동시 <= -2.0 m/s^2) 시 추월 즉시 차단
        if lead.status and getattr(lead_l, "status", False) and lead.aLead <= -2.0 and float(getattr(lead_l, "aLead", 0.0)) <= -2.0:
          left_front_ok = False
        if ml_filter_active:
          if self._rmta_ot_left_brake_s >= 0.20:
            left_front_ok = False
          elif left_front_ok and getattr(lead_l, "status", False):
            ll_d_chk = float(getattr(lead_l, "dRel", 999.0))
            ll_v_chk = float(getattr(lead_l, "vLead", 0.0)) * CV.MS_TO_KPH
            if ll_v_chk >= v_cruise_kph and ll_d_chk >= max(55.0, v_ego * 2.0):
              pass  # 고속 이탈 예외: 크루즈 이상으로 멀어지는 좌측차는 55m/2.0s부터 허용
            elif ll_d_chk < max(75.0, v_ego * 2.7):
              left_front_ok = False
            elif ll_d_chk < 130.0 and ll_v_chk < (v_cruise_kph * 0.95):
              left_front_ok = False
        elif left_front_ok and getattr(lead_l, "status", False) and float(getattr(lead_l, "dRel", 0.0)) < 100.0:
          # 원래 rmtA 기준: 좌측 전방 100m 미만일 때만 현재 앞차보다 +5km/h 이상 속도 우위 요구
          if (float(lead_l.vLead) * CV.MS_TO_KPH) < (lead_v_kph + 5.0):
            left_front_ok = False
        ot_env_ok, _ = self._rmta_optional_lc_env_ok(carstate, modeldata, self.left, abort_hyst=False)
        if (not self._rmta_wiper_blocked and self._rmta_merge_hold_s <= 0.0 and not self._rmta_climb_locked
            and self.lane_change_state == LaneChangeState.off and not self.rmta_overtake_active
            and self._rmta_overtake_cooldown_s <= 0.0 and lead_slow and left_front_ok
            and abs(carstate.steeringAngleDeg) <= 15.0):
          if not rmta_curve_hold and ot_env_ok:
            self._rmta_low_speed_lead_s += DT_MDL
            self._rmta_mid_speed_lead_s = (self._rmta_mid_speed_lead_s + DT_MDL) if lead_mid else 0.0
            self._rmta_preempt_lead_s = (self._rmta_preempt_lead_s + DT_MDL) if lead_preempt else 0.0
          trigger_ot = (
            (self._rmta_low_speed_lead_s >= 4.5)
            or (self._rmta_mid_speed_lead_s >= 3.0)
            or (self._rmta_preempt_lead_s >= 1.2)
          )
          if trigger_ot and self._rmta_left_clear_s >= 1.2 and not rmta_curve_hold and ot_env_ok:
            self._start_rmta_lc(BLINKER_LEFT, "overtake_left", carstate=carstate, target_lead=lead_l)
            self.rmta_overtake_active = True
            self._rmta_overtake_pending = True
            self._rmta_overtake_pending_s = 0.0
            self._rmta_overtake_lc_started = False
            self._rmta_overtake_lc_crossed = False
            self._rmta_ot_d0 = float(getattr(lead, "dRel", 40.0)) if getattr(lead, "status", False) else 40.0
            self._rmta_ot_v0 = float(getattr(lead, "vLead", v_ego * 0.8)) if getattr(lead, "status", False) else (v_ego * 0.8)
            self._rmta_ot_rel_passed_m = 0.0
            self._rmta_ot_bsd_or_rr_seen = False
            self._rmta_ot_rr_clear_s = 0.0
            self._rmta_ot_timeout_clear_s = 0.0
            self._rmta_ot_timeout_blk_s = 0.0
            self._rmta_low_speed_lead_s = 0.0
            self._rmta_mid_speed_lead_s = 0.0
            self._rmta_preempt_lead_s = 0.0
        else:
          self._rmta_low_speed_lead_s = 0.0
          self._rmta_mid_speed_lead_s = 0.0
          self._rmta_preempt_lead_s = 0.0
    else:
      self._rmta_low_speed_lead_s = 0.0
      self._rmta_mid_speed_lead_s = 0.0
      self._rmta_preempt_lead_s = 0.0
      self._rmta_left_clear_s = 0.0
      self._clear_rmta_overtake_all()

    # 3) Experimental Toggle 3: K8KeepRightLane1Return (Step 59f: dynamic re-overtake guard, convoy memory, lead HOLD, OT-timeout boost handoff)
    right_front_l1_ok = self._rmta_target_lane_front_safe(lead_r, v_ego, max(80.0, v_ego * 3.0), min_speed_kph=40.0, min_ttc=5.0)
    if right_front_l1_ok and (r_lead_slow_now or self._rmta_r_slow_mem_s > 0.0 or self._rmta_r_clear_s < 1.5):
      right_front_l1_ok = False
    # ③ 우측 트럭 행렬(단기 혼잡) 기억: 최근 15초 내 우측 느린차(<90%, <150m) 또는 우측 측면/BSD 차단 감지 시 기록
    right_slow_or_side = (
      bool(carstate.rightBlindspot)
      or bool(self._rmta_rr_far_blocked)
      or bool(self._rmta_rf_cutin)
      or r_lead_slow_now
      or (getattr(lead_r, "status", False)
          and float(getattr(lead_r, "dRel", 999.0)) < 150.0
          and (float(getattr(lead_r, "vLead", 0.0)) * CV.MS_TO_KPH) < (v_cruise_kph * 0.90))
    )
    if l1_true_lane1 and right_slow_or_side:
      self._rmta_l1_right_busy_s = 15.0
    l1_env_ok, _ = self._rmta_optional_lc_env_ok(carstate, modeldata, self.right, abort_hyst=False, lane1_return=True)
    l1_close_lead = bool(getattr(lead, "status", False) and float(getattr(lead, "dRel", 999.0)) < max(85.0, v_ego * 3.5))
    l1_congestion = (v_cruise_kph >= 70.0) and (v_ego_kph < (v_cruise_kph * 0.60))
    cruise_dropped = (self._rmta_prev_v_cruise_kph >= 10.0 and v_cruise_kph < (self._rmta_prev_v_cruise_kph - 0.5))
    self._rmta_prev_v_cruise_kph = v_cruise_kph
    if self._rmta_lane1_from_ot_timeout:
      self._rmta_lane1_ot_boost_s += DT_MDL
      if self._rmta_steer_pressed_s >= 0.5:
        self._rmta_lane1_from_ot_timeout = False
        self._rmta_lane1_ot_boost_s = 0.0
        self._rmta_lane1_manual_grace_s = max(self._rmta_lane1_manual_grace_s, 40.0)
        self._rmta_lane1_cruise_s = 0.0
      elif (self._rmta_lane1_ot_boost_s >= 60.0
            or l1_close_lead
            or cruise_dropped
            or not self.rmta_keep_right_lane1_return or not l1_true_lane1 or l1_congestion
            or fork_ot_block or self._rmta_lane1_manual_grace_s > 0.0):
        if self._rmta_lane1_ot_boost_s >= 60.0:
          self._rmta_lane1_hold_blocked_s = 0.0
        self._rmta_lane1_from_ot_timeout = False
        self._rmta_lane1_ot_boost_s = 0.0
    else:
      self._rmta_lane1_ot_boost_s = 0.0
    l1_in_lane1_dwell = (
      self.rmta_keep_right_lane1_return
      and not sn_l1_lock
      and l1_true_lane1
      and not self._rmta_wiper_blocked
      and self.lane_change_state == LaneChangeState.off
      and not self.rmta_overtake_active
      and not self._rmta_overtake_returning
      and self._rmta_lane1_manual_grace_s <= 0.0
      and not self.left.lane_change_available_geom
      and not l1_congestion
      and a_ego >= -0.7
    )
    l1_curve_ok = (not rmta_curve_decel) and (max_lata_near_m is None or max_lata_near_m <= (0.95 + 0.20 * max(0.0, min(1.0, self._rmta_road_q_ema))))
    l1_right_exec_ok = (
      not l1_close_lead
      and self._rmta_merge_hold_s <= 0.0
      and not fork_countdown_ok
      and not sn_l1_lock
      and l1_curve_ok
      and l1_env_ok
      and abs(carstate.steeringAngleDeg) <= 15.0
      and self._rmta_side_strict_clear(self.right)
      and self.right.edge_available
      and right_front_l1_ok
    )
    if l1_in_lane1_dwell:
      if l1_right_exec_ok:
        self._rmta_lane1_hold_blocked_s = 0.0
        self._rmta_lane1_cruise_s = min(60.0, self._rmta_lane1_cruise_s + DT_MDL)
        if self._rmta_lane1_cruise_s >= 18.0:
          self._rmta_lane1_clear_s += DT_MDL
          req_clear_s = 1.1 if (self._rmta_lane1_from_ot_timeout or self._rmta_l1_right_busy_s <= 0.0) else 2.2
          if self._rmta_lane1_clear_s >= req_clear_s:
            self._start_rmta_lc(BLINKER_RIGHT, "lane1_return", carstate=carstate, target_lead=lead_r)
            self._rmta_lane1_cruise_s = 0.0
            self._rmta_lane1_hold_blocked_s = 0.0
            self._rmta_lane1_clear_s = 0.0
            self._rmta_lane1_from_ot_timeout = False
            self._rmta_climb_locked = False
            self._rmta_overtake_cooldown_s = max(self._rmta_overtake_cooldown_s, 5.0)
      else:
        # Transient right car / solid line / gentle curve / Lane-1 lead: HOLD dwell timer (slow decay only after 30s continuous block)
        self._rmta_lane1_clear_s = 0.0
        self._rmta_lane1_hold_blocked_s = min(120.0, self._rmta_lane1_hold_blocked_s + DT_MDL)
        if self._rmta_lane1_hold_blocked_s > 30.0 and not self._rmta_lane1_from_ot_timeout:
          self._rmta_lane1_cruise_s = max(0.0, self._rmta_lane1_cruise_s - 0.25 * DT_MDL)
        elif (not l1_close_lead) and self._rmta_lane1_cruise_s < 18.0:
          # Still cruising freely in Lane 1 while right lane is temporarily busy/curved -> keep accumulating up to 18s cap
          self._rmta_lane1_cruise_s = min(18.0, self._rmta_lane1_cruise_s + DT_MDL)
    else:
      self._rmta_lane1_cruise_s = 0.0
      self._rmta_lane1_hold_blocked_s = 0.0
      self._rmta_lane1_clear_s = 0.0
      if not l1_true_lane1 or not self.rmta_keep_right_lane1_return or l1_congestion or sn_l1_lock:
        self._rmta_lane1_from_ot_timeout = False

    self._set_rmta_overtake_shm(
      (
        self.rmta_overtake_active
        and not fork_ot_block
        and not self._rmta_overtake_returning
        and (self._rmta_overtake_lc_started or self._rmta_overtake_in_left)
      )
      or (
        self._rmta_lane1_from_ot_timeout
        and self.rmta_keep_right_lane1_return
        and l1_true_lane1
        and not fork_ot_block
        and not l1_close_lead
        and not l1_congestion
        and not rmta_curve_hold
        and self.lane_change_state == LaneChangeState.off
      )
    )

  def _get_selected_side(self, blinker_state: int) -> SideState:
    return self.left if blinker_state == BLINKER_LEFT else self.right

  @staticmethod
  def _is_last_lane(side: SideState) -> bool:
    return side.lane_exist_count.counter <= 0 and not side.lane_change_available_geom

  # ─────────────────────────────────────────────
  # main update
  # ─────────────────────────────────────────────
  def update(self, carstate, modeldata, lateral_active, lane_change_prob, carrotMan, radarState, *,
             indicator_valid=False, indicator_curvature=None, assistant_valid=False, turn_hold_allowed=False, turn_pose=None,
             indicator_yaw_rate=None, road_cam_exp=None):
    self.frame += 1
    self._update_params_periodic()
    if self.boundary_indicator_supported:
      indicator_now = time.monotonic()
      # Reset parking maneuver evidence while CANCEL is latched. Keep updating
      # lamp isolation so an OEM one-touch tail cannot become a steering request.
      lamp_busy = getattr(carstate, 'cruiseCancelState', False) or self.lane_change_state in (
        LaneChangeState.laneChangeStarting, LaneChangeState.laneChangeFinishing) or (
        self._rmta_lc_requested and self.lane_change_state == LaneChangeState.preLaneChange)
      self.boundary_indicator.update(indicator_now, carstate, modeldata,
        enabled=self.boundary_indicator_enabled, valid=indicator_valid,
        # Navigation preparation is not driver intent. Reserve only an executing
        # lane-change maneuver; model desire probabilities also predict manual moves.
        busy=lamp_busy)
      if self.model_indicator.active and self.model_indicator.active.source == 'manual' and not self.boundary_indicator_enabled:
        self.model_indicator.active = None
      self.model_indicator.update(indicator_now, carstate, modeldata,
        valid=indicator_valid, lateral_active=lateral_active,
        desire_enabled=self.model_desire_indicator_enabled, path_enabled=self.model_path_indicator_enabled,
        busy=lamp_busy,
        isolation=self.boundary_indicator, manual_edge=self.boundary_indicator.request_direction, command_curvature=indicator_curvature,
        feedback=read_json(HOLD_PATH, {}) if self.model_indicator.active else None,
        manual_turn_enabled=self.manual_turn_indicator_enabled, yaw_rate=indicator_yaw_rate,
        manual_minimum=self.manual_indicator_minimum)

    elif self.boundary_indicator.blocked or not self.boundary_indicator.initialized:
      # Expire a voice-owned lamp mask without enabling PE-only geometry observation.
      self.boundary_indicator.update(time.monotonic(), carstate, modeldata, enabled=False, valid=assistant_valid, busy=False)

    # counts
    self.carrot_lane_change_count = max(0, self.carrot_lane_change_count - 1)
    self.lane_change_delay = max(0.0, self.lane_change_delay - DT_MDL)

    v_ego = carstate.vEgo
    below_lane_change_speed = v_ego < LANE_CHANGE_SPEED_MIN
    trailer_maneuver_blocked = carstate.trailerConnected

    prev_lane_change_state = self.lane_change_state
    lever_decided_turn = False

    # per-side compute (좌/우 모두)
    self._process_sides(carstate, modeldata, radarState)
    if trailer_maneuver_blocked:
      self.left.lane_change_available = False
      self.right.lane_change_available = False
      self.lane_change_available_left = False
      self.lane_change_available_right = False
      self.auto_lane_change_enable = False
      self.next_lane_change = False
      self.desireLog = "TRAILER:MANEUVER_BLOCKED"

    # desire state from model
    self._check_desire_state(modeldata, carstate, self.maneuver_type)

    # blinkers
    driver_input_valid = not self.kick_supported or indicator_valid and carstate.canValid
    driver_st, driver_changed, driver_enabled = self._update_driver_blinker(carstate, valid=driver_input_valid)
    physical_stalk_press = self._update_stalk(carstate, valid=driver_input_valid)
    stalk_press = (physical_stalk_press if self.kick_supported and getattr(carstate, 'turnSignalDriverValid', False)
                   else self.boundary_indicator.filter_lamp(physical_stalk_press))
    lever = getattr(carstate, "blinkerLever", 0)
    forced_turn = self.lever_forced_turn.update(lever, getattr(carstate, "blinkerLamp", 0))
    if self.lever_wait.update(self.laneChangeLeverWait, stalk_press, lever, driver_st, self.lane_change_state,
                              self.laneChangeDelay):
      driver_enabled = driver_changed = False  # one-touch request timed out: ignore the lamp until it goes dark
    remote = self.bluetooth_commands.read(allowed=(lateral_active and carstate.canValid and
      not below_lane_change_speed and not trailer_maneuver_blocked))
    # Separate authenticated voice intent; never synthesize physical remote events,
    # steering torque or turn-signal acknowledgement. All normal FSM gates remain.
    assistant_direction = None
    try:
      voice_side = self.assistant_lane.active.get('direction') if self.assistant_lane.active else None
      opposite_torque = carstate.steeringPressed and ((voice_side == 'left' and carstate.steeringTorque < 0) or
                                                     (voice_side == 'right' and carstate.steeringTorque > 0))
      owned_signal = self.assistant_lane.signal_id
      raw_lamps = int(carstate.leftBlinker) | (int(carstate.rightBlinker) << 1)
      expected_lamps = (BLINKER_LEFT if voice_side == 'left' else BLINKER_RIGHT) if owned_signal else BLINKER_NONE
      if owned_signal and raw_lamps and raw_lamps != expected_lamps and not (lever or physical_stalk_press):
        # Unexplained opposite/hazard feedback must not re-enter the FSM as a driver request.
        self.boundary_indicator.own(time.monotonic(), raw_lamps)
        driver_st = BLINKER_NONE
        driver_changed = driver_enabled = False
      signal_driver_busy = not self.tesla_auto_signals and (
        (raw_lamps and raw_lamps != expected_lamps) or
        ((lever or physical_stalk_press) and not self.assistant_lane.own_tap(carstate)))
      assistant_state = {
        'valid': assistant_valid and carstate.canValid and not getattr(carstate, 'vehicleSensorsInvalid', True),
        'lateral_active': lateral_active, 'drive': str(getattr(carstate, 'gearShifter', '')) == 'drive',
        'trailer': trailer_maneuver_blocked, 'speed': v_ego,
        'phase': {LaneChangeState.off: 'off', LaneChangeState.preLaneChange: 'preLaneChange',
                  LaneChangeState.laneChangeStarting: 'laneChangeStarting', LaneChangeState.laneChangeFinishing: 'laneChangeFinishing'
                  }.get(self.lane_change_state, 'unknown'),
        'driver_busy': bool(driver_enabled or stalk_press or opposite_torque),
        'indicator_driver_busy': signal_driver_busy,
        'driver_override': bool(stalk_press or opposite_torque or (owned_signal and signal_driver_busy)),
        'other_request': bool(remote or self.desire_disable_count or self.turn_desire_state or self.turn_direction != TurnDirection.none or
                              carrotMan.atcType not in ('', 'none', 'none prepare', 'straight', 'straight prepare') or
                              (carrotMan.carrotCmd == 'LANECHANGE' and carrotMan.carrotCmdIndex != self.carrot_cmd_index_last)),
      }
      for side_name, side_value in (('left', self.left), ('right', self.right)):
        assistant_state[side_name] = {'available': side_value.lane_change_available and side_value.lane_change_available_geom,
                                     'blindspot': bool(getattr(carstate, side_name + 'Blindspot', True) or side_value.bsd_hold_counter or
                                                      side_value.side_object_detected)}
      assistant_direction, cancel_voice = self.assistant_lane.before(assistant_state)
      if cancel_voice:
        self.carrot_lane_change_count = 0
        self._auto_app_direction = BLINKER_NONE
        if self.lane_change_state == LaneChangeState.preLaneChange:
          self.lane_change_state = LaneChangeState.off
          self.lane_change_direction = LaneChangeDirection.none
      if assistant_direction:
        remote = 'laneLeft' if assistant_direction == 'left' else 'laneRight'
    except (OSError, ValueError, TypeError, KeyError):
      # A failed intent/status channel cannot take down the model loop.
      assistant_direction = None
    if self.tesla_auto_signals:
      self._update_auto_app_request(carstate, lateral_active, carrotMan, remote, driver_st, stalk_press)
    ej_atc_busy = getattr(carrotMan, 'atcType', '') not in ('', 'none', 'none prepare', 'straight', 'straight prepare')
    self._update_k8_rmta_assist(carstate, modeldata, radarState, lateral_active, driver_st, stalk_press, ej_atc_busy, road_cam_exp=road_cam_exp)
    atc_st, atc_enabled = self._update_atc_blinker(carrotMan, driver_st, remote)

    desire_enabled = driver_enabled or atc_enabled
    blinker_state = driver_st if driver_enabled else atc_st

    # 선택된 side (FSM은 이 side만 참고)
    side = self._get_selected_side(blinker_state) if blinker_state in (BLINKER_LEFT, BLINKER_RIGHT) else None
    atc_lane_change_requested = (
      atc_enabled and not self._auto_app_direction and
      self.atc_type in ("fork left", "fork right", "atc left", "atc right")
    )
    atc_lane_change_manual_only = (
      atc_lane_change_requested and
      not driver_enabled and
      self.atc_type in ("fork left", "atc left") and
      not (self.k8_stock_navi_atc and self.k8_stock_navi_left_lc)
    )
    # [Step 61 Neon] City turn wrong-lane guard + early-steer gate (Golgory v6.1)
    _sn_wrong_lane_turn = False
    _sn_turn_early_block = False
    if self.k8_stock_navi_atc and self.k8_stock_navi_city_turn and not driver_enabled and self.atc_type in ("turn left", "turn right"):
      if side is not None and self.turn_direction == TurnDirection.none:
        _sn_outer_lane = (
          getattr(getattr(side, "lane_exist_count", None), "counter", 0) > int(0.2 / DT_MDL) and
          (side.lane_line_info_raw // 10 in (1, 3)) and side.lane_width >= 2.6
        )
        _sn_wrong_lane_turn = (
          (_sn_outer_lane and v_ego > (8.0 / 3.6)) or
          (v_ego > (35.0 / 3.6) and (side.lane_line_info_raw // 10 in (1, 3)) and
           (side.lane_available or side.edge_available) and side.lane_width >= 2.6)
        )
      _td_sn = float(getattr(carrotMan, "xDistToTurn", 0.0)) if carrotMan is not None else 0.0
      _ti_sn = int(getattr(carrotMan, "xTurnInfo", 0)) if carrotMan is not None else 0
      if (self.turn_disable_count > 0 or self.atc_type != self._sn_turn_gate_type or
          not math.isfinite(_td_sn) or _td_sn > 130.0 or _td_sn > self._sn_turn_gate_last_td + 15.0):
        self._sn_turn_gate_open = False
      self._sn_turn_gate_type = self.atc_type
      self._sn_turn_gate_last_td = _td_sn if math.isfinite(_td_sn) else 999.0
      if _ti_sn in (1, 2) and not self._sn_turn_gate_open and math.isfinite(_td_sn):
        _ve_g = float(v_ego) if math.isfinite(v_ego) else 0.0
        _g_hit = False
        if self.atc_type == "turn right":
          if _td_sn <= max(30.0, _ve_g * 1.6):
            _g_hit = True
          elif _td_sn <= 44.0 and len(modeldata.roadEdges) > 1 and len(modeldata.roadEdges[1].y) > 8:
            _re1_0, _re1_8 = float(modeldata.roadEdges[1].y[0]), float(modeldata.roadEdges[1].y[8])
            if math.isfinite(_re1_0) and math.isfinite(_re1_8) and (_re1_8 - _re1_0) >= 1.1 and _re1_8 >= 3.3:
              _g_hit = True
        elif self.atc_type == "turn left":
          if _td_sn <= max(29.0, _ve_g * 1.6):
            _g_hit = True
          elif _td_sn <= 40.0 and len(modeldata.roadEdges) > 0 and len(modeldata.roadEdges[0].y) > 8:
            _re0_0, _re0_8 = float(modeldata.roadEdges[0].y[0]), float(modeldata.roadEdges[0].y[8])
            if math.isfinite(_re0_0) and math.isfinite(_re0_8) and (_re0_0 - _re0_8) >= 1.2 and _re0_8 <= -5.5:
              _g_hit = True
        if _g_hit:
          self._sn_turn_gate_open = True
      if not self._sn_turn_gate_open and self.turn_direction == TurnDirection.none:
        _sn_turn_early_block = True
    else:
      self._sn_turn_gate_open = False
      self._sn_turn_gate_type = ""
      self._sn_turn_gate_last_td = 999.0
    if _sn_wrong_lane_turn or _sn_turn_early_block:
      desire_enabled = False
    atc_lane_change_only = atc_lane_change_requested and not driver_enabled
    # Do not treat a blocked->available retry as permission to cross solid/unknown lines.
    # Geometry-based ATC at the last lane still works when the lane/road edge opens up.
    atc_lane_change_retry_line_blocked = (
      atc_lane_change_only and
      side is not None and
      side.lane_line_info_mod not in (0, 5)
    )

    # auto lane change trigger (기존 로직 유지하되 side 기반)
    auto_lane_change_trigger = False
    if desire_enabled and side is not None and not trailer_maneuver_blocked:
      # carrot_lane_change_count>0이면 강제 허용
      if self.carrot_lane_change_count > 0 or (self.tesla_auto_signals and self._auto_app_direction):
        auto_lane_change_trigger = side.lane_change_available
      else:
        # 기존 조건: edge_available + (trigger or appeared) + not side_object_detected
        auto_lane_change_trigger = (
          self.auto_lane_change_enable and
          (not atc_lane_change_manual_only) and
          side.edge_available and
          (side.lane_available_trigger or side.lane_appeared) and
          (not side.side_object_detected) and
          (side.bsd_hold_counter == 0)
        )
      self.desireLog = (
        f"{side.name}:ALC={self.auto_lane_change_enable}, "
        #f"L={side.lane_available},E={side.edge_available}, "
        #f"T={side.lane_available_trigger},A={side.lane_appeared}, "
        #f"OBJ={side.side_object_detected},BSD={side.bsd_hold_counter>0}"
      )
    else:
      self.auto_lane_change_enable = False
      self.next_lane_change = False

    # ───────────────────────── FSM ─────────────────────────
    if not lateral_active or self.lane_change_timer > LANE_CHANGE_TIME_MAX or trailer_maneuver_blocked:
      self.lane_change_state = LaneChangeState.off
      self.lane_change_direction = LaneChangeDirection.none
      self.turn_direction = TurnDirection.none
      self.maneuver_type = "none"

    elif self.desire_disable_count > 0:
      self.lane_change_state = LaneChangeState.off
      self.lane_change_direction = LaneChangeDirection.none
      self.turn_direction = TurnDirection.none
      self.maneuver_type = "none"

    else:
      # classify maneuver type using selected side
      if desire_enabled and side is not None:
        new_type = classify_maneuver_type(
          blinker_state=blinker_state,
          carstate=carstate,
          side=side,
          turn_desire_state=self.turn_desire_state,
          atc_type=self.atc_type,
          old_type=self.maneuver_type,
        )
      else:
        new_type = "none"
      if self.tesla_auto_signals and self._auto_app_direction:
        new_type = "lane_change"
      if self.assistant_lane.active and not self.assistant_lane.active['began'] and new_type != 'lane_change':
        try:
          self.assistant_lane.publish('rejected', 'not_a_lane_change')
        except OSError:
          pass
        self.carrot_lane_change_count = 0
        self._auto_app_direction = BLINKER_NONE
        desire_enabled = False
        new_type = 'none'

      # BlinkerLatchedTurn: the driver's lever replaces the speed/lane-line guess (see lever_maneuver).
      lever_type, lever_undecided = (None, False)
      if driver_enabled and side is not None:
        lever_type, lever_undecided = lever_maneuver(lever, v_ego, self.blinkerLatchedTurn, forced_turn)
      if lever_type is not None:
        new_type = lever_type
      lever_decided_turn = lever_type == "turn"

      if trailer_maneuver_blocked and new_type in ("lane_change", "turn"):
        new_type = "none"

      # switching rules
      if self.maneuver_type == "lane_change" and new_type == "turn" and self.lane_change_state not in (
        LaneChangeState.preLaneChange, LaneChangeState.laneChangeStarting
      ):
        self.maneuver_type = "turn"
        self.lane_change_state = LaneChangeState.off
      elif self.lane_change_state in (LaneChangeState.off, LaneChangeState.preLaneChange):
        self.maneuver_type = new_type

      # ─ TURN mode ─
      if desire_enabled and self.maneuver_type == "turn" and self.enable_turn_desires:
        self.lane_change_state = LaneChangeState.off
        if self.turn_disable_count > 0:
          self.turn_direction = TurnDirection.none
          self.lane_change_direction = LaneChangeDirection.none
        else:
          self.turn_direction = TurnDirection.turnLeft if blinker_state == BLINKER_LEFT else TurnDirection.turnRight
          self.lane_change_direction = self.turn_direction

      # ─ Lane change FSM ─
      else:
        self.turn_direction = TurnDirection.none

        if self.lane_change_state == LaneChangeState.off:
          self._sn_atc_preblink_s = 0.0
          # A lever press while the lamp is still flashing has no lamp edge but is still a fresh request.
          driver_desire_started = driver_enabled and (driver_changed or stalk_press == blinker_state)
          rmta_desire_started = self._rmta_lc_requested and not driver_enabled and self._rmta_preblink_s == 0.0
          if desire_enabled and (not self.prev_desire_enabled or driver_desire_started or rmta_desire_started) and \
             not below_lane_change_speed and side is not None:
            self.lane_change_state = LaneChangeState.preLaneChange
            self.lane_change_ll_prob = 1.0
            self.lane_change_delay = self._rmta_preblink_target_s if (self._rmta_lc_requested and not driver_enabled) else self.laneChangeDelay
            if self._rmta_lc_requested and not driver_enabled:
              self.lane_change_direction = LaneChangeDirection.left if blinker_state == BLINKER_LEFT else LaneChangeDirection.right
              self._rmta_preblink_s = 0.0

            # 맨 끝 차선이 아니면, ATC 자동 차선변경 비활성
            # (원본 유지: 차선 존재하거나 geom 가능하면 auto off, 아니면 on)
            self.auto_lane_change_enable = self._is_last_lane(side)
            self.next_lane_change = False

        elif self.lane_change_state == LaneChangeState.preLaneChange:
          if side is None:
            self.lane_change_state = LaneChangeState.off
            self.lane_change_direction = LaneChangeDirection.none
            self._sn_atc_preblink_s = 0.0
          else:
            self.lane_change_direction = LaneChangeDirection.left if blinker_state == BLINKER_LEFT else LaneChangeDirection.right
            # An explicit lever press asks for this change: no steering-torque confirmation needed.
            if self.next_lane_change and driver_enabled and stalk_press == blinker_state:
              self.next_lane_change = False

            # torque direction cond
            torque_cond = (carstate.steeringTorque > 0) if blinker_state == BLINKER_LEFT else (carstate.steeringTorque < 0)
            torque_applied = carstate.steeringPressed and torque_cond

            # BSD config
            ignore_bsd = (self.laneChangeBsd < 0)
            block_lanechange_bsd = (self.laneChangeBsd == 1)
            bsd_active = (side.bsd_hold_counter > 0) and (not ignore_bsd)
            side_clear_without_line = (side.lane_available or side.edge_available) and \
                                      (not side.side_object_detected) and (not bsd_active)
            atc_driver_confirm = atc_lane_change_requested and driver_enabled
            atc_geometry_release = atc_lane_change_only and auto_lane_change_trigger
            atc_line_release = (atc_driver_confirm or atc_geometry_release) and side_clear_without_line

            # Arm automatic ATC only after this side has actually become the last lane.
            # Keep it latched so a newly appearing lane can start the maneuver later.
            if atc_lane_change_only and self._is_last_lane(side):
              self.auto_lane_change_enable = True

            if self._rmta_lc_requested and not driver_enabled:
              self._rmta_preblink_s += DT_MDL
            if not desire_enabled or below_lane_change_speed:
              self.lane_change_state = LaneChangeState.off
              self.lane_change_direction = LaneChangeDirection.none
              self._sn_atc_preblink_s = 0.0
            else:
              # 차선변경 시작 조건:
              # - side.lane_change_available는 BSD+object 포함(요구사항)
              # - 하지만 BSD 중에도 torque override 허용해야 하므로, BSD 분기를 별도로 둠(원본 동작 유지)
              # LaneLineCheck=2: 실선에서도 토크 override 허용
              solid_line_blocked = (self.laneLineCheck >= 2) and (not side.lane_change_available_geom) and \
                                   (side.lane_available or side.edge_available)
              block_released = side.lane_change_available_released
              # A BSD/radar release must not start pure ATC unless ATC was armed at a last lane.
              # Driver blinkers retain the existing retry behavior.
              block_released_auto = block_released and (driver_enabled or self.auto_lane_change_enable) and \
                                    not atc_lane_change_retry_line_blocked
              # [Step 61 Neon] Mid-lane Pure-CAN ATC auto LC (2->3 lane highway exit / city pre-positioning)
              # Requires K8 dashed line (10/15/30/35), vision+BSD+corner-radar+front-lead clear, and >=1.0s pre-blink.
              _sn_atc_dashed_ready = False
              if (self.k8_stock_navi_atc and atc_lane_change_only and (not atc_lane_change_manual_only)
                  and self.laneChangeNeedTorque == 0 and (not self.next_lane_change)
                  and (not carstate.steeringPressed) and carstate.canValid
                  and side.lane_line_info_raw in (10, 15, 30, 35)
                  and side.lane_change_available and side.bsd_hold_counter == 0
                  and (not side.side_object_detected) and (not bsd_active)):
                _sn_is_l = (blinker_state == BLINKER_LEFT)
                _sn_rear_blk = self._rmta_lr_urgent_blocked if _sn_is_l else self._rmta_rr_urgent_blocked
                _sn_cutin_blk = self._rmta_lf_cutin if _sn_is_l else self._rmta_rf_cutin
                _sn_lead = radarState.leadLeft if _sn_is_l else radarState.leadRight
                _sn_front_ok = self._rmta_target_lane_front_safe(
                  _sn_lead, v_ego, max(35.0, v_ego * 1.5), min_speed_kph=25.0, min_ttc=3.5
                )
                if (not _sn_rear_blk) and (not _sn_cutin_blk) and _sn_front_ok:
                  _sn_atc_dashed_ready = True
              if _sn_atc_dashed_ready:
                self._sn_atc_preblink_s = min(5.0, self._sn_atc_preblink_s + DT_MDL)
              else:
                self._sn_atc_preblink_s = 0.0
              sn_atc_dashed_clear = _sn_atc_dashed_ready and (self._sn_atc_preblink_s >= 1.0)
              start_gate = (side.lane_change_available_geom and self.lane_change_delay == 0) or \
                           side.lane_line_info_edge_detect or solid_line_blocked or block_released_auto or atc_line_release or sn_atc_dashed_clear
              # Only automatic Tesla requests wait for their own echoed, physically confirmed lamp session.
              signal_ready = (not self.tesla_auto_signals or driver_enabled or
                              (self.auto_signal_request_id != 0 and
                               getattr(carstate, "autoTurnSignalReadyRequestId", 0) == self.auto_signal_request_id))
              can_start = False
              if start_gate and not lever_undecided and signal_ready:
                if solid_line_blocked:
                  if atc_line_release or (torque_applied and not (bsd_active and block_lanechange_bsd)):
                    can_start = True
                elif bsd_active:
                  if torque_applied and (not block_lanechange_bsd):
                    can_start = True
                elif self.laneChangeNeedTorque > 0 or self.next_lane_change:
                  if torque_applied:
                    can_start = True
                elif driver_enabled:
                  # driver blinker면 바로 시작(원본 유지)
                  # 단, object/bzd 막힘은 side.lane_change_available에서 걸림
                  if side.lane_change_available or atc_line_release:
                    can_start = True
                else:
                  if torque_applied or ((not atc_lane_change_manual_only) and (
                    auto_lane_change_trigger or side.lane_line_info_edge_detect or block_released_auto or sn_atc_dashed_clear
                  )):
                    # 여기서는 시작 직전 안전성 체크
                    if side.lane_change_available or atc_line_release or sn_atc_dashed_clear:
                      can_start = True
              if can_start and assistant_direction and not self.tesla_auto_signals and self.assistant_lane.signal_route != 'ordinary':
                # Reserve our lamp before publishing its intent. A delayed blink must never become driver input.
                self.boundary_indicator.own(time.monotonic(), blinker_state)
                can_start = self.assistant_lane.request_signal(assistant_direction, carstate)
              elif self.assistant_lane.signal_id:
                # Once armed, losing admission cancels the attempt rather than rearming a delayed maneuver.
                can_start = False
                self.assistant_lane.publish('rejected', 'lane_conditions_changed')
                self.carrot_lane_change_count = 0
                self.lane_change_state = LaneChangeState.off
                self.lane_change_direction = LaneChangeDirection.none
                self._sn_atc_preblink_s = 0.0
              if can_start and self._rmta_lc_requested and not driver_enabled and self._rmta_preblink_s < self._rmta_preblink_target_s:
                can_start = False
              if can_start:
                self.lane_change_state = LaneChangeState.laneChangeStarting
                if self._rmta_lc_requested and not driver_enabled:
                  self.carrot_lane_change_count = 0

        elif self.lane_change_state == LaneChangeState.laneChangeStarting:
          self._sn_atc_preblink_s = 0.0
          # A press before the car centre crossed the line re-lights this change's lamp and is ignored (never a second
          # lane at once); one after it asks for the next change. The model keeps the lane-change probability up
          # ~1.5 s past the crossing, so waiting for laneChangeFinishing missed them (2026-10-05 drive: 4/4 next-lane
          # presses came 0.1-1.1 s after the crossing, all still in laneChangeStarting).
          since_crossing = self.crossing.update(modeldata, self.lane_change_direction == LaneChangeDirection.left)
          if stalk_press != BLINKER_NONE and since_crossing >= 0.0:
            self.queued_lane_change = stalk_press
          self.lane_change_ll_prob = max(self.lane_change_ll_prob - 2 * DT_MDL, 0.0)
          if lane_change_prob < 0.02 and self.lane_change_ll_prob < 0.01:
            self.lane_change_state = LaneChangeState.laneChangeFinishing
            self.finishing_timer = 0.0

        elif self.lane_change_state == LaneChangeState.laneChangeFinishing:
          self.finishing_timer += DT_MDL
          crossed = self.crossing.since >= 0.0  # the crossing was seen during laneChangeStarting
          if stalk_press != BLINKER_NONE and (crossed or self.finishing_timer >= STALK_QUEUE_GUARD_S):
            self.queued_lane_change = stalk_press
          self.lane_change_ll_prob = min(self.lane_change_ll_prob + DT_MDL, 1.0)
          if self.lane_change_ll_prob > 0.99:
            self.lane_change_direction = LaneChangeDirection.none
            if desire_enabled:
              self.lane_change_state = LaneChangeState.preLaneChange
              # Holding the blinker through the change still needs torque for the next one; a lever press
              # made during finishing (same side as the lamp) is an explicit request and does not.
              self.next_lane_change = not (driver_enabled and self.queued_lane_change == blinker_state)
              self.queued_wait = 0.0
            else:
              self.lane_change_state = LaneChangeState.off

    # timer
    if self.lane_change_state in (LaneChangeState.off, LaneChangeState.preLaneChange):
      self.lane_change_timer = 0.0
    else:
      self.lane_change_timer += DT_MDL

    # commit last per-side
    self.left.commit_last()
    self.right.commit_last()

    self.prev_desire_enabled = desire_enabled

    # 반대 방향 토크로 cancel (blinker_state가 꺼진 laneChangeStarting/Finishing 중에도 lane_change_direction 기준 즉시 취소)
    cancel_is_left = (blinker_state == BLINKER_LEFT) or (self._rmta_lc_requested and self.lane_change_direction == LaneChangeDirection.left)
    cancel_is_right = (blinker_state == BLINKER_RIGHT) or (self._rmta_lc_requested and self.lane_change_direction == LaneChangeDirection.right)
    steering_pressed_cancel = carstate.steeringPressed and (
      (carstate.steeringTorque < 0 and cancel_is_left) or
      (carstate.steeringTorque > 0 and cancel_is_right)
    )
    if steering_pressed_cancel and self.lane_change_state != LaneChangeState.off:
      self.lane_change_direction = LaneChangeDirection.none
      self.lane_change_state = LaneChangeState.off
      self._sn_atc_preblink_s = 0.0
      self.blinker_ignore = True
      if self._rmta_lc_requested:
        if cancel_is_right and (getattr(carstate, "rmtaForkPairActive", False) or int(getattr(carstate, "rmtaForkType", 0)) == 2 or getattr(carstate, "rmtaForkCountdownActive", False)):
          self._rmta_fork_paused = True
        self.carrot_lane_change_count = 0
        self.carrot_blinker_state = BLINKER_NONE
        self._rmta_lc_requested = False
        self._rmta_lc_kind = ""
        self._clear_rmta_overtake_all()

    if self.lane_change_state in (LaneChangeState.off, LaneChangeState.preLaneChange):
      self.crossing = LaneCrossing()
    # A queued request lives until the next change starts; waiting in preLaneChange (blocked) it gets the same
    # 5 flashes as a one-touch press, and it ends if the lamp side changes or everything goes off.
    if self.lane_change_state == LaneChangeState.preLaneChange and self.queued_lane_change != BLINKER_NONE:
      self.queued_wait += DT_MDL
    if self.lane_change_state == LaneChangeState.off or        (self.lane_change_state == LaneChangeState.laneChangeStarting and
        prev_lane_change_state == LaneChangeState.preLaneChange) or        (self.lane_change_state == LaneChangeState.preLaneChange and
        (self.queued_wait >= LEVER_REQUEST_WAIT_S or self.queued_lane_change != blinker_state)):
      self.queued_lane_change = BLINKER_NONE

    hold = self.lever_wait.update_hold(self.lane_change_state, blinker_state)
    if self.queued_lane_change != BLINKER_NONE:
      # The lamp of a press made during a change may stop before that change ends (2026-10-05: ~2.5 s after the
      # press), which would drop the request just as it becomes due: keep it lit until the queued change starts.
      hold = self.queued_lane_change
    self.blinker_hold_direction = {BLINKER_LEFT: LaneChangeDirection.left,
                                   BLINKER_RIGHT: LaneChangeDirection.right}.get(hold, LaneChangeDirection.none)

    # final desire
    if self.turn_direction != TurnDirection.none:
      self.desire = TURN_DESIRES[self.turn_direction]
      self.lane_change_direction = self.turn_direction
    else:
      self.desire = DESIRES[self.lane_change_direction][self.lane_change_state]
    self.lever_turn = lever_decided_turn and self.turn_direction != TurnDirection.none
    if self.tesla_auto_signals:
      self._update_auto_signal(carstate, carrotMan, lateral_active, atc_enabled, atc_st, driver_st, prev_lane_change_state,
                               turn_hold_allowed, turn_pose)
    if self.tesla_auto_signals and (self.lane_change_state == LaneChangeState.off or self._auto_lane_completed):
      self._auto_app_direction = BLINKER_NONE

    try:
      phase = {LaneChangeState.off: 'off', LaneChangeState.preLaneChange: 'preLaneChange',
               LaneChangeState.laneChangeStarting: 'laneChangeStarting', LaneChangeState.laneChangeFinishing: 'laneChangeFinishing'
               }.get(self.lane_change_state, 'unknown')
      direction = {LaneChangeDirection.left: 'left', LaneChangeDirection.right: 'right'}.get(self.lane_change_direction, 'none')
      self.assistant_lane.after(phase, direction, crossed=self.crossing.since >= 0)
    except (OSError, ValueError, TypeError, KeyError):
      pass  # Missing feedback is not completion; the caller must report unknown.

    # keep pulse
    if self.lane_change_state in (LaneChangeState.off, LaneChangeState.laneChangeStarting):
      self.keep_pulse_timer = 0.0
    elif self.lane_change_state == LaneChangeState.preLaneChange:
      self.keep_pulse_timer += DT_MDL
      if self._rmta_lc_requested and not driver_enabled:
        # Step 50: rmtA 사전 깜빡이(1.2~1.5s) 동안은 조향 쏠림(keepLeft/keepRight) 없이 완전히 직진 유지
        self.desire = log.Desire.none
      elif self.keep_pulse_timer > 1.0:
        self.keep_pulse_timer = 0.0
      elif self.desire in (log.Desire.keepLeft, log.Desire.keepRight):
        self.desire = log.Desire.none

    # Origin is latched before injected lamps can look like driver input.
    # preLaneChange is excluded for stock ATC, but included for rmtA human-like pre-blink (1.2~1.5s before steering).
    turning = self.desire in (log.Desire.turnLeft, log.Desire.turnRight)
    sn_atc_preblinking = (
      self.k8_stock_navi_atc and atc_lane_change_only and (not atc_lane_change_manual_only)
      and self.lane_change_state == LaneChangeState.preLaneChange
      and self._sn_atc_preblink_s > 0.0
      and self.lane_change_direction in (LaneChangeDirection.left, LaneChangeDirection.right)
    )
    rmta_preblinking = (
      (self._rmta_lc_requested and not driver_enabled
       and self.lane_change_state == LaneChangeState.preLaneChange
       and self.lane_change_direction in (LaneChangeDirection.left, LaneChangeDirection.right))
      or sn_atc_preblinking
    )
    changing = self.lane_change_state in (LaneChangeState.laneChangeStarting, LaneChangeState.laneChangeFinishing) or rmta_preblinking
    continuing = changing if self.auto_turn_signal_lane_change else turning
    if not continuing or self.lane_change_direction != self.auto_turn_signal:
      self.auto_turn_signal = LaneChangeDirection.none
    if driver_enabled or (self.lane_change_state == LaneChangeState.off and self.carrot_lane_change_count == 0):
      self._rmta_lc_requested = False
      self._rmta_lc_kind = ""
      self._rmta_preblink_s = 0.0
      self._rmta_preblink_soft_bad_s = 0.0
    if self.auto_turn_signal == LaneChangeDirection.none and atc_enabled and not driver_enabled and self.atc_active == 1:
      if turning and self.atc_type in ("turn left", "turn right"):
        if self.kick_supported and getattr(carstate, "turnSignalDriverValid", False):
          _atc_lamp = BLINKER_LEFT if self.lane_change_direction == LaneChangeDirection.left else BLINKER_RIGHT
          self.boundary_indicator.own(time.monotonic(), _atc_lamp)
        self.auto_turn_signal = self.lane_change_direction
        self.auto_turn_signal_lane_change = False
      elif (self.lane_change_state == LaneChangeState.laneChangeStarting or sn_atc_preblinking) and atc_lane_change_only:
        if self.kick_supported and getattr(carstate, "turnSignalDriverValid", False):
          _atc_lamp = BLINKER_LEFT if self.lane_change_direction == LaneChangeDirection.left else BLINKER_RIGHT
          self.boundary_indicator.own(time.monotonic(), _atc_lamp)
        self.auto_turn_signal = self.lane_change_direction
        self.auto_turn_signal_lane_change = True
    elif (self.auto_turn_signal == LaneChangeDirection.none and not driver_enabled
          and self._rmta_lc_requested
          and self.lane_change_state in (LaneChangeState.preLaneChange, LaneChangeState.laneChangeStarting)
          and self.lane_change_direction in (LaneChangeDirection.left, LaneChangeDirection.right)):
      if self.kick_supported and getattr(carstate, "turnSignalDriverValid", False):
        rmta_dir_lamp = BLINKER_LEFT if self.lane_change_direction == LaneChangeDirection.left else BLINKER_RIGHT
        self.boundary_indicator.own(time.monotonic(), rmta_dir_lamp)
      self.auto_turn_signal = self.lane_change_direction
      self.auto_turn_signal_lane_change = True
    # [Step 61b / v5.0] TurnPulse: re-ignite model turn intent every 5.5s (2 frames) after auto_turn_signal update
    if (self.k8_stock_navi_atc and self.k8_stock_navi_city_turn
        and self.desire in (log.Desire.turnLeft, log.Desire.turnRight)):
      _tp_steer = abs(float(getattr(carstate, "steeringAngleDeg", 0.0)))
      _tp_v = float(getattr(carstate, "vEgo", 0.0))
      if self._sn_turn_pulse_frames > 0:
        self._sn_turn_pulse_frames -= 1
        self.desire = log.Desire.none
        return self.desire
      if (self._sn_turn_yaw_accum < math.radians(35.0)
          and math.isfinite(_tp_steer) and _tp_steer < 45.0
          and math.isfinite(_tp_v) and _tp_v > 0.5):
        self._sn_turn_pulse_timer += DT_MDL
        if self._sn_turn_pulse_timer >= 5.5:
          self._sn_turn_pulse_timer = 0.0
          self._sn_turn_pulse_frames = 1  # this frame + 1 more = 2 frames (0.10s)
          self.desire = log.Desire.none
          return self.desire
      else:
        self._sn_turn_pulse_timer = 0.0
        self._sn_turn_pulse_frames = 0
    else:
      self._sn_turn_pulse_timer = 0.0
      self._sn_turn_pulse_frames = 0
    return self.desire

  def _update_auto_signal(self, carstate, carrot_man, lateral_active, atc_enabled, atc_st, driver_st, previous,
                          turn_hold_allowed, turn_pose):
    direction = LaneChangeDirection.none
    if self.atc_type != self._auto_atc_type:
      self._auto_lane_completed = False
    self._auto_atc_type = self.atc_type
    if previous == LaneChangeState.laneChangeFinishing and self.lane_change_state != previous:
      self._auto_lane_completed = True
    if self.lane_change_state == LaneChangeState.laneChangeStarting and previous != self.lane_change_state:
      self._auto_lane_completed = False
    if ((self.carrot_lane_change_count > 0 or self._auto_app_direction) and previous == LaneChangeState.off and
        self.lane_change_state == LaneChangeState.preLaneChange):
      self._auto_lane_completed = False
    common = (self.tesla_auto_signals and not getattr(carstate, "cruiseCancelState", False) and carstate.canValid and not carstate.trailerConnected and
                 not getattr(carstate, "vehicleSensorsInvalid", False) and
                 str(getattr(carstate, "gearShifter", "drive")) == "drive" and carstate.turnSignalDriverValid and
                 not driver_st and not self._manual_signal_direction and
                 not (carstate.leftBlinker and carstate.rightBlinker) and self.desire_disable_count == 0)
    stopped_hold = (self.auto_turn_journey.direction and turn_hold_allowed and getattr(carstate, "standstill", False) and
                    math.isfinite(carstate.vEgo) and abs(carstate.vEgo) < .1 and self.auto_signal_request_id and
                    getattr(carstate, "autoTurnSignalReadyRequestId", 0) == self.auto_signal_request_id)
    turn_desire = (1 if self.desire == log.Desire.turnLeft else 2 if self.desire == log.Desire.turnRight else 0) if atc_enabled else 0
    direction = self.auto_turn_journey.update(time.monotonic(), carstate, turn_pose, self.atc_type,
      getattr(carrot_man, "xDistToTurn", None), turn_desire, common and (lateral_active or stopped_hold), lateral_active)
    permitted = common and lateral_active
    if not permitted or self.lane_change_state == LaneChangeState.off or self._auto_lane_completed:
      if not permitted and self._auto_lane_direction != LaneChangeDirection.none:
        self._auto_lane_completed = True
      self._auto_lane_direction = LaneChangeDirection.none
    elif (atc_enabled and self._auto_lane_direction == LaneChangeDirection.none and
          (self.lane_change_state == LaneChangeState.preLaneChange or previous == LaneChangeState.preLaneChange)):
      # The existing FSM owns the maneuver, including a bounded App preparation wait.
      self._auto_lane_direction = LaneChangeDirection.left if atc_st == BLINKER_LEFT else LaneChangeDirection.right
    if permitted and not direction and not self.auto_turn_journey.consumed:
      if self._auto_lane_direction != LaneChangeDirection.none:
        direction = self._auto_lane_direction
      elif (not self._auto_lane_completed and self.atc_active != 2 and not self.blinker_ignore and
            self.atc_type in ("atc left", "atc right") and getattr(carrot_man, "xTurnInfo", 0) in (1, 2) and
            0 < getattr(carrot_man, "xDistToTurn", 0) <= min(250, max(40, carstate.vEgo * 8 + 20))):
        direction = LaneChangeDirection.left if carrot_man.xTurnInfo == 1 else LaneChangeDirection.right
    if direction != LaneChangeDirection.none and direction != self.auto_signal_direction:
      self._auto_signal_counter += 1
    self.auto_signal_direction = direction
    self.auto_signal_request_id = self._auto_signal_counter if direction != LaneChangeDirection.none else 0
