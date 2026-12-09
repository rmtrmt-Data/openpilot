from collections import deque
import copy
import math
import numpy as np
import ast

from opendbc.can import CANDefine, CANParser
from opendbc.car import Bus, create_button_events, structs, DT_CTRL
from opendbc.car.common.conversions import Conversions as CV
from opendbc.car.carlog import carlog
from opendbc.car.hyundai.hyundaicanfd import CanBus
from opendbc.car.hyundai.k8_display_icons import K8DisplayIcons
from opendbc.car.hyundai.k8_lamps import K8_STOP_LAMP_MSG, read_k8_rear_lamps
from opendbc.car.hyundai.navi_speedcam import SpeedcamPolicy
from opendbc.car.hyundai.section_average import DISTANCE_SCALE as SECTION_DISTANCE_SCALE, SectionAverage
from opendbc.car.hyundai.steering_touch import HyundaiSteeringTouch
from opendbc.car.hyundai.rear_gap import tbt_bsd_inputs
from opendbc.car.hyundai.lane_line_time import lane_line_time
from opendbc.car.hyundai.vehicle_gps import VehicleGPS, register_vehicle_gps
from opendbc.car.hyundai.values import HyundaiFlags, CAR, DBC, Buttons, CarControllerParams, CAMERA_SCC_CAR, HyundaiExtFlags, \
                                       HyundaiSafetyFlags, EV_MODE_ACTIVE_VALUES, EV_MODE_STATUS_ADDR, EV_MODE_STATUS_DLC, EV_MODE_STATUS_MSG, \
                                       EV_MODE_STATUS_SIGNAL
from opendbc.car.interfaces import CarStateBase
from opendbc.car.hyundai.values import get_pedal_interceptor_params
from opendbc.car.pedal_interceptor import (PEDAL_INTERCEPTOR_BUS,
                                         PEDAL_INTERCEPTOR_RX_FREQUENCY, PedalInterceptorState)

from openpilot.common.params import Params

from datetime import datetime
from zoneinfo import ZoneInfo


ButtonType = structs.CarState.ButtonEvent.Type

PREV_BUTTON_SAMPLES = 8
CLUSTER_SAMPLE_RATE = 20  # frames
VEHICLE_SPEED_CAMERA_PARAM_UPDATE_FRAMES = round(1.0 / DT_CTRL)
VEHICLE_NAVI_MAX_EVENT_DISTANCE = 2500.0
VEHICLE_NAVI_PASSED_EVENT_DISTANCE = 30.0
VEHICLE_NAVI_CAMERA_MATCH_MARGIN = 40.0
VEHICLE_NAVI_MAX_EVENTS = 32
VEHICLE_NAVI_CAMERA_KINDS = (0, 1, 2)
VEHICLE_NAVI_CONTROLLED_ACCESS_LINK_CLASSES = (1, 2, 3)  # Freeway, IC, JC
VEHICLE_NAVI_CONTROLLED_ACCESS_ROAD_CLASSES = (1, 2)  # Freeway, arterial/city freeway
VEHICLE_NAVI_SCHOOL_ZONE_MAX_DISTANCE = 1000.0
VEHICLE_NAVI_POSITION_TIMEOUT_NS = 1_000_000_000
SPEEDCAM_SKIP_MIN_SPEED = 5.0  # m/s; below this + keeps its resume/set-speed role
SPEEDCAM_GAS_TOK_FRAMES = 40   # matches cruise.py _gas_tok_timer (0.4 s at 100 Hz)
VEHICLE_NAVI_ROUTE_TIMEOUT_NS = 2_000_000_000
CANFD_HDA_INFO_MSG = "CANFD_HDA_INFO_364"
CANFD_NAVI_PROFILE_MSG = "CANFD_NAVI_PROFILE_093"
CANFD_NAVI_STATUS_MSG = "CANFD_NAVI_STATUS_380"
CANFD_NAVI_CAMERA_ACTIVE_BIT = 0x40
CANFD_NAVI_STATUS_TIMEOUT_NS = 1_000_000_000
STANDSTILL_THRESHOLD = 12 * 0.03125 * CV.KPH_TO_MS
CANFD_AVH_RELEASE_GRACE_FRAMES = round(0.5 / DT_CTRL)
CANFD_AVH_LAMP_ACTIVE = 2
K8_SERVICE_BRAKE_MAX_AGE_NS = 100_000_000

BUTTONS_DICT = {Buttons.RES_ACCEL: ButtonType.accelCruise, Buttons.SET_DECEL: ButtonType.decelCruise,
                Buttons.GAP_DIST: ButtonType.gapAdjustCruise, Buttons.CANCEL: ButtonType.cancel, Buttons.LFA_BUTTON: ButtonType.lfaButton}

GearShifter = structs.CarState.GearShifter

READY_COUNT_OK = 200
STOCK_ADOPT_FRAMES = int(30. / DT_CTRL)  # restart hand-over window after the device starts
CANFD_CAMERA_TX_MESSAGES = (
  ("LFA", "lfa", 121), ("LFA_ALT", "lfa_alt", 121),
  ("LFAHDA_CLUSTER", "lfahda_cluster", 121),
  ("ADRV_0x161", "adrv_0x161", 122), ("ADRV_0x200", "adrv_0x200", 122),
  ("ADRV_0x1ea", "adrv_0x1ea", 122), ("ADRV_0x160", "adrv_0x160", 122),
  ("CCNC_0x162", "ccnc_0x162", 122),
)
CANFD_CAMERA_FIRST_FRAME_MAX_AGE_NS = 150_000_000
TRAILER_DISCONNECT_GRACE_FRAMES = int(5.0 / DT_CTRL)
EV_MODE_STATUS_TIMEOUT_NS = 500_000_000
LEGACY_LFA_BUTTON_ADDR = 0x391
LEGACY_CRUISE_BUTTON_ALT_ADDR = 0x3EF
LEGACY_LFA_BUTTON_ALT_ADDR = 0x416


def is_canfd_avh_active(avh_state: int) -> bool:
  return avh_state in (1, 2)


def is_canfd_parking_brake_active(parking_brake_state: int) -> bool:
  return parking_brake_state == 1


def update_canfd_auto_hold_interlock_state(avh_state: int, avh_lamp: int, oem_hold_latched: bool,
                                           release_grace_frames: int) -> tuple[bool, int]:
  """Track an OEM AutoHold without confusing SCC-induced hydraulic holds.

  AVH_Sta reports the hydraulic service-brake state and is also asserted by
  openpilot longitudinal control. AVH_LAMP identifies the OEM AutoHold state:
  2 is actively holding and 3 is ready/releasing. Start the interlock only from
  the active lamp state, then retain it through AVH release and short dropouts.
  """
  if avh_lamp == CANFD_AVH_LAMP_ACTIVE:
    oem_hold_latched = True
    release_grace_frames = CANFD_AVH_RELEASE_GRACE_FRAMES
  elif oem_hold_latched and avh_state == 2:
    release_grace_frames = CANFD_AVH_RELEASE_GRACE_FRAMES
  elif oem_hold_latched:
    release_grace_frames = max(0, release_grace_frames - 1)
    if release_grace_frames == 0:
      oem_hold_latched = False
  else:
    release_grace_frames = 0

  return oem_hold_latched, release_grace_frames


def _get_legacy_button_capabilities(fingerprint: dict[int, int]) -> tuple[bool, bool, bool]:
  return (
    LEGACY_LFA_BUTTON_ADDR in fingerprint,
    LEGACY_CRUISE_BUTTON_ALT_ADDR in fingerprint,
    LEGACY_LFA_BUTTON_ALT_ADDR in fingerprint,
  )


def _get_ev_mode_state(cp: CANParser) -> tuple[bool, bool]:
  timestamps = cp.ts_nanos.get(EV_MODE_STATUS_MSG)
  if timestamps is None:
    return False, False

  timestamp = timestamps.get(EV_MODE_STATUS_SIGNAL, 0)
  dat = cp.dat.get(EV_MODE_STATUS_ADDR, b"")
  # The update timestamp advances even when the whole ECAN bus is silent.
  # last_nonempty_nanos would leave the final decoded state valid forever.
  age = cp._last_update_nanos - timestamp
  valid = timestamp > 0 and len(dat) == EV_MODE_STATUS_DLC and not cp.bus_timeout and 0 <= age <= EV_MODE_STATUS_TIMEOUT_NS
  active = valid and int(cp.vl[EV_MODE_STATUS_MSG][EV_MODE_STATUS_SIGNAL]) in EV_MODE_ACTIVE_VALUES
  return active, valid


def _k8_service_brake_released(cp: CANParser) -> bool:
  if cp.bus_timeout:
    return False
  for address, dlc, message, signal in ((0x60, 32, "ESP_STATUS", "AVH_Sta"), (0x175, 24, "TCS", "DriverBraking")):
    stamp = cp.ts_nanos.get(message, {}).get(signal, 0)
    if stamp <= 0 or not 0 <= cp._last_update_nanos - stamp <= K8_SERVICE_BRAKE_MAX_AGE_NS:
      return False
    if len(cp.dat.get(address, b"")) != dlc or cp.vl[message][signal] != 0:
      return False
  return True


def is_canfd_navi_camera_active(values) -> bool:
  return bool(int(values.get("CAMERA_STATUS", 0)) & CANFD_NAVI_CAMERA_ACTIVE_BIT)


NUMERIC_TO_TZ = {
    840: "America/New_York",   # 미국 (US) → 동부 시간대
    124: "America/Toronto",    # 캐나다 (CA) → 동부 시간대
    250: "Europe/Paris",       # 프랑스 (FR)
    276: "Europe/Berlin",      # 독일 (DE)
    826: "Europe/London",      # 영국 (GB)
    392: "Asia/Tokyo",         # 일본 (JP)
    156: "Asia/Shanghai",      # 중국 (CN)
    410: "Asia/Seoul",         # 한국 (KR)
     36: "Australia/Sydney",   # 호주 (AU)
    356: "Asia/Kolkata",       # 인도 (IN)
}

class CarState(CarStateBase):
  def __init__(self, CP):
    super().__init__(CP)
    can_define = CANDefine(DBC[CP.carFingerprint][Bus.pt])

    self.cruise_buttons: deque = deque([Buttons.NONE] * PREV_BUTTON_SAMPLES, maxlen=PREV_BUTTON_SAMPLES)
    self.main_buttons: deque = deque([Buttons.NONE] * PREV_BUTTON_SAMPLES, maxlen=PREV_BUTTON_SAMPLES)

    self.gear_msg_canfd = "GEAR" if CP.extFlags & HyundaiExtFlags.CANFD_GEARS_69 else \
                          "ACCELERATOR" if CP.flags & HyundaiFlags.EV else \
                          "GEAR_ALT" if CP.flags & HyundaiFlags.CANFD_ALT_GEARS else \
                          "GEAR_ALT_2" if CP.flags & HyundaiFlags.CANFD_ALT_GEARS_2 else \
                          "GEAR_SHIFTER"

    self.use_accelerator = self.gear_msg_canfd == "ACCELERATOR"
    if CP.flags & HyundaiFlags.CANFD:
      self.shifter_values = can_define.dv[self.gear_msg_canfd]["GEAR"]
    elif CP.flags & (HyundaiFlags.HYBRID | HyundaiFlags.EV):
      self.shifter_values = can_define.dv["ELECT_GEAR"]["Elect_Gear_Shifter"]
    elif self.CP.flags & HyundaiFlags.CLUSTER_GEARS:
      self.shifter_values = can_define.dv["CLU15"]["CF_Clu_Gear"]
    elif self.CP.flags & HyundaiFlags.TCU_GEARS:
      self.shifter_values = can_define.dv["TCU12"]["CUR_GR"]
    elif CP.flags & HyundaiFlags.FCEV:
      self.shifter_values = can_define.dv["EMS20"]["HYDROGEN_GEAR_SHIFTER"]
    else:
      self.shifter_values = can_define.dv["LVR12"]["CF_Lvr_Gear"]

    self.accelerator_msg_canfd = "ACCELERATOR" if CP.flags & HyundaiFlags.EV else \
                                 "ACCELERATOR_ALT" if CP.flags & HyundaiFlags.HYBRID else \
                                 "ACCELERATOR_BRAKE_ALT"
    self.cruise_btns_msg_canfd = "CRUISE_BUTTONS_ALT" if CP.flags & HyundaiFlags.CANFD_ALT_BUTTONS else \
                                 "CRUISE_BUTTONS"
    self.is_metric = False
    self.buttons_counter = 0

    # for generic CAN parsing
    self.fca11 = None
    self.scc11 = None
    self.scc12 = None
    self.scc13 = None
    self.scc14 = None
    self.lkas11 = None
    self.clu11 = None

    # for CANFD parsing
    self.scc_control = None
    self.canfdSccHoldActive = False
    self.lfa = None
    self.lfa_alt = None
    self.lfahda_cluster = None
    self.adrv_0x161 = None
    self.adrv_0x200 = None
    self.adrv_0x1ea = None
    self.adrv_0x160 = None
    self.ccnc_0x162 = None
    self.k8_display_icons = K8DisplayIcons() if CP.carFingerprint == CAR.KIA_K8_HEV_1ST_GEN else None
    self.canfd_wrapped_navi = CP.carFingerprint == CAR.KIA_PV5
    self.navi_profile_msg = CANFD_NAVI_PROFILE_MSG if self.canfd_wrapped_navi else "NEW_MSG_4BE"
    self.vehicleNaviZoneControlSupported = not self.canfd_wrapped_navi  # Legacy kind-7 profile zones only
    self.hda_info_4a3 = None
    self.navi_position_4b4 = None
    self.navi_segment_4b9 = None
    self.navi_profile_4be = None
    self.navi_status_380 = None
    self.pv5_section_start_prev = False
    self.pv5_completed_camera_speed = 0
    self.tcs = None
    self.mdps = None
    # CanfdBlinkerKick handoff (carcontroller.aprk_blinkers, CANFD_BLINKER_KICK only): last stock SPAS1/SPAS2 frame on
    # ECAN and last positive UDS reply (50 03) from the parking ECU on ECAN or ACAN, in CAN nanos
    self.can_nanos = self.aprk_stock_nanos = self.aprk_ack_nanos = 0
    self.aprk_watch = False
    self.steer_touch_2af = None
    self.steering_touch = HyundaiSteeringTouch()
    self.vehicle_gps = VehicleGPS()
    self.cruise_buttons_msg = None
    self.cam_0x362 = None
    self.cam_0x2a4 = None
    self.manual_speed_limit_assist = None
    self.accelerator = None
    self.blinkers = None
    self.blinkers_alt = None
    self.blinker_stalks = None
    self.left_stalk_prev = self.right_stalk_prev = False
    self.left_blinker_stalk_count = self.right_blinker_stalk_count = 0
    self.doors_seatbelts = None
    self.cruise_buttons_alt2 = None

    # On some cars, CLU15->CF_Clu_VehicleSpeed can oscillate faster than the dash updates. Sample at 5 Hz
    self.cluster_speed = 0
    self.cluster_speed_counter = CLUSTER_SAMPLE_RATE

    self.params = CarControllerParams(CP)
    self.op_params = Params()
    # Diagnostic only: retain this onroad session's observed camera-bus SCC.
    self.camera_scc_hint_enabled = self.op_params.get_int("HyundaiCameraSCC") == 0 and not (CP.flags & HyundaiFlags.CAMERA_SCC)
    self.camera_scc_hint = False
    self.op_params.put_bool("HyundaiCameraSccHint", False)

    self.main_enabled = True if self.op_params.get_int("AutoEngage") == 2 else False
    # The APRK ack watch (_update_aprk) adds optional SPAS1/SPAS2/APRK_DIAG_RESP parser entries, so it runs only when
    # CANFD_BLINKER_KICK is set (CanfdBlinkerKick on at fingerprint time, KICK_CARS, camera-SCC harness: interface.py);
    # without it the parsers stay exactly as in carrot-wip. Like panda's Kick allowlist, it follows the next start.
    self.aprk_enabled = any(cfg.safetyParam & HyundaiSafetyFlags.CANFD_BLINKER_KICK for cfg in CP.safetyConfigs)
    # Stock cruise hand-over: the device (re)started while the camera's stock SCC was cruising (e.g. it rebooted
    # mid-drive). Keep stock driving and engage openpilot at the stock set speed instead of cutting it off with ACCMode 0.
    # Always on for camera-SCC CAN-FD with openpilot longitudinal (no key since 11-15); see _update_stock_adopt.
    self.stock_adopt_pending = (bool(CP.flags & HyundaiFlags.CANFD) and bool(CP.flags & HyundaiFlags.CAMERA_SCC)
                                and CP.openpilotLongitudinalControl)
    self.stock_adopt_kph = 0.
    self.stock_adopt_frames = 0
    self.pedal_interceptor_params = get_pedal_interceptor_params(CP)
    self.pedal_interceptor_state = PedalInterceptorState() if self.pedal_interceptor_params is not None else None
    self.pedal_interceptor_cruise_blocked = True
    self.manual_main_off_latched = False
    self.gear_shifter = GearShifter.drive # Gear_init for Nexo ?? unknown 21.02.23.LSW

    self.totalDistance = 0.0
    self.speedLimitDistance = 0
    distance_time_tenths = self.op_params.get_int("VehicleSpeedCameraDistanceTime")
    self.vehicleSpeedCameraDistanceTime = self._vehicle_speed_camera_distance_time(distance_time_tenths)
    self.vehicleNaviCanControl = self._vehicle_navi_can_control_mode(self.op_params.get_int("VehicleNaviCanControl"))
    self.vehicleNaviSchoolZoneControl = self.op_params.get_bool("VehicleNaviSchoolZoneControl")
    self.vehicleSpeedCameraParamsCounter = 0
    self.vehicleNaviEvents = []
    # joongyu01/speedcam: stock-navigation camera-kind policy (mobile zones, +-button skip, section average)
    self.speedcam_policy = SpeedcamPolicy()
    self.speedcam_accel_swallow = False
    self.speedcam_engaged = False            # set by card from carControl.enabled
    self.speedcam_gas_count = 0
    self.speedcam_gas_tok_consumed = False   # read by card, tells cruise.py to ignore this gas tap
    self.speedcam_input_consumed = False
    self.speedcam_v_cruise = 0.0             # set by card from the cruise set speed
    self.speedcam_decel_count = 0
    self.speedcam_decel_hold = False         # cruise - held back from cruise.py while a section is unlocked
    self.speedcam_decel_long_fired = False   # that held press reached the long press (section relocked)
    self.speedcam_time = 0.0
    self.section_average = SectionAverage()
    self._read_speedcam_params()
    self.vehicleNaviSegmentTimestamp = 0
    self.vehicleNaviProfileTimestamp = 0
    self.vehicleNaviAvailable = False
    self.vehicleNaviRouteResetTimestamp = 0
    self.vehicleNaviRouteState = 0
    self.vehicleNaviRoutePathIndex = None
    self.vehicleNaviRoadClass = 7
    self.vehicleNaviCameraTarget = None
    self.vehicleNaviCameraStatusEvent = None
    self.vehicleNaviCameraStatusSpeed = 0.0
    self.vehicleNaviCameraStatusTarget = None
    self.vehicleNaviSpeedZoneActive = False
    self.vehicleNaviSpeedZoneSpeed = 0.0
    self.vehicleNaviSchoolZoneActive = False
    self.vehicleNaviSchoolZoneStartDistance = 0.0
    self.vehicleNaviSchoolZoneUsesCameraStatus = False
    self.pcmCruiseGap = 0

    self.MainMode_ACC = False
    self.ACCMode = 0
    self.LFA_ICON = 0
    self.paddle_button_prev = 0
    self.paddle_hold_frames = 0
    self.canfdOemBrakeHoldLatched = False
    self.canfdAvhReleaseGraceFrames = 0

    self.lf_distance = 0
    self.rf_distance = 0
    self.lr_distance = 0
    self.rr_distance = 0
    #self.lf_lateral = 0
    #self.rf_lateral = 0

    fingerprints_str = Params().get("FingerPrints")
    fingerprints = ast.literal_eval(fingerprints_str)
    #print("fingerprints =", fingerprints)
    ecu_disabled = False
    if self.CP.openpilotLongitudinalControl and not (self.CP.flags & HyundaiFlags.CANFD_CAMERA_SCC):
      ecu_disabled = True


    self.HAS_LFA_BUTTON, self.CRUISE_BUTTON_ALT, self.CRUISE_BUTTON_LFA = (
      _get_legacy_button_capabilities(fingerprints[0])
    )

    cam_bus = CanBus(CP).CAM
    pt_bus = CanBus(CP).ECAN
    alt_bus = CanBus(CP).ACAN
    self.GEAR = True if 69 in fingerprints[pt_bus] else False
    self.GEAR_ALT = True if 64 in fingerprints[pt_bus] else False
    self.TPMS = True if 0x3a0 in fingerprints[pt_bus] else False
    self.LOCAL_TIME = True if 1264 in fingerprints[pt_bus] else False

    self.cp_bsm = None
    self.time_zone = "UTC"

    self.cp = None
    self.cp_cam = None
    self.cp_alt = None
    self.controls_ready_count = 0

    # trailer detection
    self.trailer_connected = False
    self.trailer_timeout_cnt = 0
    self.trailer_connected_prev = False
    self.trailer_status = None

    # rmtA: K8 HEV CAN-FD refinement state (all 7 toggles default OFF -> pure ej when all OFF)
    self.rmta_any_enabled = False
    self.rmta_phantom_brake_filter = False
    self._read_rmta_params()
    self.rmta_time_s = 0.0
    self.rmta_tunnel_hold_until = 0.0
    self.rmta_toll_hold_until = 0.0
    self.rmta_toll_active = False
    self.rmta_toll_post_s = 0.0
    self.rmta_toll_post_dist_m = 0.0
    self.rmta_fork_4b9_ts = -1e9
    self.rmta_fork_4bf_ts = -1e9
    self.rmta_fork_pair_until = 0.0
    self.rmta_stub_branch_type = 0
    self.rmta_prev_link_class = 0
    self._rmta_lc1_to_5_zero_reset = False
    self.rmta_merge_stabilize_until = 0.0
    self.rmta_eff_speed_limit_kph = 0.0
    self.rmta_drop_pending_kph = 0.0
    self.rmta_drop_since = None
    self.rmta_zero_limit_since = None
    self.rmta_route_state = 0
    self.rmta_route_state_ts = -1e9
    self.rmta_route_calc2_since = None
    self.rmta_num_lanes = 0
    self.rmta_num_lanes_pending = []
    self.rmta_multilane_ot_filter = False
    self.rmta_exit_stub_until = 0.0
    self.rmta_merge_stub_until = 0.0
    self.rmta_4b9_last_ts = 0
    self.rmta_4bf_last_ts = 0
    self.rmta_4b4_last_ts = 0
    self.rmta_4b4_last_alive_s = -1e9
    self.rmta_4b4_seen = False
    self.rmta_odometer_m = 0.0
    self.rmta_fork_target_odom_m = None
    self.rmta_1b5_last_counter = None
    self.rmta_1b5_rx_ns = 0
    self.rmta_4b9_fow_events = deque(maxlen=16)
    self.rmta_4bf_fow_events = deque(maxlen=16)
    self.rmta_fork_confirmed_exit = False
    self.rmta_fork_is_right_exit = False
    self.rmta_prev_fork_cd = False
    self.rmta_post_fork_until = 0.0
    self.rmta_post_fork_end_odom_m = 0.0
    self.rmta_1fa_unconfirmed_since = None
    self.rmta_prev_good_limit_kph = 0.0
    # [Step 61 Neon] Pure-CAN Stock-Navi TBT/ATC/NOO (Golgory v6.3 core + K8 CAN-FD spec)
    self.k8_stock_navi_atc = False
    self.k8_stock_navi_city_turn = False
    self.k8_stock_navi_left_lc = False
    self.k8_stock_navi_ramp_ctrl = False
    self.k8_stock_navi_dist_offset = 0.0
    self.sn_4b4_last_ts = 0
    self.sn_4b4_last_rx_t = 0.0
    self.sn_4a3_last_ts = 0
    self.sn_4a3_last_rx_t = 0.0
    self.sn_4b9_last_ts = 0
    self.sn_4bf_last_ts = 0
    self.sn_4c1_last_ts = 0
    self.sn_4dc_last_ts = 0
    self.sn_active_path_idx = 0
    self.sn_fow_horizon = []
    self.sn_current_fow = 0
    self.sn_seg_speed_limit = 0.0
    self.sn_sub_exits = []
    self.sn_last_mpp_stub = None
    self.sn_turns = []
    self.sn_ramp_limits = []
    self.sn_ramp_curves = []

  def _get_legacy_cruise_buttons(self, cp):
    if self.CRUISE_BUTTON_LFA and cp.vl["CRUISE_BUTTON_LFA"]["CruiseSwLfa"] > 0:
      return [Buttons.LFA_BUTTON]
    if self.HAS_LFA_BUTTON and cp.vl["BCM_PO_11"]["LFA_Pressed"] == 1:
      return [Buttons.LFA_BUTTON]
    if self.CRUISE_BUTTON_ALT:
      return [cp.vl["CRUISE_BUTTON_ALT"]["CruiseSwState"]]
    return cp.vl_all["CLU11"]["CF_Clu_CruiseSwState"]

  def _get_legacy_main_buttons(self, cp):
    if self.CRUISE_BUTTON_ALT:
      return cp.vl_all["CRUISE_BUTTON_ALT"]["CruiseSwMain"]
    return cp.vl_all["CLU11"]["CF_Clu_CruiseSwMain"]

  def _update_canfd_main_enabled(self, cruise_button, main_button_released):
    if cruise_button in (Buttons.RES_ACCEL, Buttons.SET_DECEL) and self.CP.openpilotLongitudinalControl:
      self.main_enabled = True
      self.manual_main_off_latched = False

    if main_button_released:
      self.main_enabled = not self.main_enabled
      self.manual_main_off_latched = not self.main_enabled
      print(f"main_enabled = {self.main_enabled}")

    # CameraSCC MAIN can be requested automatically for cluster objects. Driver
    # intent comes from AutoEngage initialization and the physical buttons above.
    # Importing that OEM state would raise cruiseState.available and arm steering.
    if (self.CP.openpilotLongitudinalControl and not self.CP.flags & HyundaiFlags.CAMERA_SCC
        and self.MainMode_ACC and not self.manual_main_off_latched):
      self.main_enabled = True

  def _update_stock_adopt(self, camera_scc_seen, stock_set_speed_ms, off_requested=False):
    """Restart hand-over of the camera's cruising stock SCC.

    While pending, carcontroller sends no SCC_CONTROL (panda keeps forwarding the camera's own frame, so the car keeps
    cruising as before the restart) and cruise.py requests an engage every 0.5 s at stock_adopt_kph, subject to the
    normal interlocks and the cancel latch. The wait ends, and normal SCC_CONTROL (ACCMode 0 until openpilot engages)
    resumes, when:
      - off_requested: the driver's CANCEL / pause or any MAIN button activity on the car's buttons, or a cancel / off
        request inside openpilot (cancel latch or activateCruise < 0 from the previous frame: Bluetooth remote cancel,
        Carrot CRUISE OFF). The driver wants cruise off, so openpilot must not take it over, and our ACCMode 0 also
        stops the stock cruise for the requests the camera never receives (remote, Carrot, NORMAL_CRUISE_MAIN_BTN,
        which create_ccnc_messages does not forward).
      - stock not cruising (MAIN off, or ACCMode not 1 enabled / 2 gas override) when the camera frame is first seen:
        a normal start, never a hand-over.
      - STOCK_ADOPT_FRAMES (30 s) after start: a normal start from then on (carrot-wip does this from the first frame).
    Once openpilot engages, carcontroller clears stock_adopt_pending and normal control continues."""
    self.stock_adopt_kph = 0.
    if not self.stock_adopt_pending:
      return
    if off_requested:
      self.stock_adopt_pending = False
      return
    self.stock_adopt_frames += 1
    if self.stock_adopt_frames > STOCK_ADOPT_FRAMES:
      self.stock_adopt_pending = False  # too late to be a restart hand-over: normal startup
      return
    if not camera_scc_seen:
      return
    if not (self.MainMode_ACC and self.ACCMode in (1, 2)):  # 1 enabled, 2 driver override (gas)
      self.stock_adopt_pending = False  # stock is not cruising: normal startup
      return
    self.main_enabled = True
    self.manual_main_off_latched = False
    self.stock_adopt_kph = stock_set_speed_ms * CV.MS_TO_KPH

  def _update_camera_scc_hint(self, cp_cam, canfd):
    if self.camera_scc_hint_enabled and not self.camera_scc_hint:
      name = "SCC_CONTROL" if canfd else "SCC12"
      msg = cp_cam.dbc.name_to_msg.get(name)
      if msg is not None and msg.address in cp_cam.seen_addresses:
        self.camera_scc_hint = True
        self.op_params.put_bool_nonblocking("HyundaiCameraSccHint", True)

  def _discover_canfd_camera_tx_messages(self, parser):
    # Startup CAN interruptions must not permanently disable host copies.
    # Keep the original earliest registration time, but retry missing messages
    # throughout the session. Absent variants must not add CAN validity checks.
    for name, attr, ready_count in CANFD_CAMERA_TX_MESSAGES:
      if self.controls_ready_count < ready_count or getattr(self, attr) is not None:
        continue
      msg = parser.dbc.name_to_msg.get(name)
      if msg is None or msg.address not in parser.seen_addresses:
        continue
      if msg.address not in parser.addresses:
        parser._add_message(name)

      # _add_message creates a zero-filled dictionary. Do not expose it to TX;
      # wait for a real frame accepted by the existing CRC/counter checks.
      timestamp = self._vehicle_navi_message_timestamp(parser, name)
      age = parser._last_update_nanos - timestamp
      if (timestamp > 0 and 0 <= age <= CANFD_CAMERA_FIRST_FRAME_MAX_AGE_NS and
          len(parser.dat.get(msg.address, b"")) == msg.size):
        setattr(self, attr, parser.vl[name])
        carlog.info(f"CAN-FD camera TX template ready: {name} bus={parser.bus} ready_count={self.controls_ready_count}")

  def monitor_fingerprint(self, can_parsers, canfd):
    # Keep observing after startup fingerprint registration has finished.
    # Reading seen_addresses does not register extra CAN validity checks.
    self._update_camera_scc_hint(can_parsers[Bus.cam], canfd)
    if self.controls_ready_count <= READY_COUNT_OK:
      if Params().get_bool("ControlsReady"):
        self.controls_ready_count += 1

      self.cp = can_parsers[Bus.pt]
      self.cp_cam = can_parsers[Bus.cam]
      self.cp_alt = can_parsers[Bus.alt] if Bus.alt in can_parsers else None

      def add_if_seen(parser, name, ignore_counter = False):
        msg = parser.dbc.name_to_msg.get(name)
        if not msg:
          print(f"{name} not in DBC")
          return
        if msg.address not in parser.seen_addresses:
          return
        if msg.address in parser.addresses:
          return
        parser._add_message(name, ignore_counter = ignore_counter)   # ← 이름으로 등록

      def add_and_cache(parser, name: str, attr: str, ignore_counter: bool = False):
        add_if_seen(parser, name, ignore_counter)
        if name in parser.vl:   # 등록 성공했을 때만
          setattr(self, attr, parser.vl[name])
          return True
        return False

      if self.controls_ready_count == 50:
        self.cp.controls_ready = self.cp_cam.controls_ready = True
        if self.cp_alt is not None:
          self.cp_alt.controls_ready = True
      elif self.controls_ready_count == 100:
        self.cp.enable_capture = self.cp_cam.enable_capture = False
        if self.cp_alt is not None:
          self.cp_alt.enable_capture = False
      elif self.controls_ready_count == 101:
        print("cp_cam.seen_addresses =", self.cp_cam.seen_addresses)
      elif self.controls_ready_count == 102:
        print("cp.seen_addresses =", self.cp.seen_addresses)
      elif self.controls_ready_count == 103:
        if self.cp_alt is not None:
          print("cp_alt.seen_addresses =", self.cp_alt.seen_addresses)
        else:
          print("cp_alt.seen_addresses = None")
      if not canfd:
        if self.controls_ready_count == 104:
          if not add_and_cache(self.cp_cam, "FCA11", "fca11"):
            add_and_cache(self.cp, "FCA11", "fca11")
          add_and_cache(self.cp_cam, "LKAS11", "lkas11")
          add_and_cache(self.cp, "CLU11", "clu11")
        elif self.controls_ready_count == 105:
          cp_cruise = self.cp_cam if self.CP.flags & HyundaiFlags.CAMERA_SCC else self.cp
          scc_messages_expected = not self.CP.openpilotLongitudinalControl or self.CP.flags & HyundaiFlags.CAMERA_SCC
          if scc_messages_expected:
            add_and_cache(cp_cruise, "SCC11", "scc11")
            add_and_cache(cp_cruise, "SCC12", "scc12")
            add_and_cache(cp_cruise, "SCC13", "scc13")
            add_and_cache(cp_cruise, "SCC14", "scc14")
      else: # canfd
        if self.controls_ready_count == 120:
          cp_cruise = self.cp_cam if self.CP.flags & HyundaiFlags.CANFD_CAMERA_SCC else self.cp
          add_and_cache(cp_cruise, "SCC_CONTROL", "scc_control")
        elif self.controls_ready_count == 121:
          add_and_cache(self.cp, "TCS", "tcs")
          add_and_cache(self.cp, "MDPS", "mdps")
        elif self.controls_ready_count == 123:
          if self.canfd_wrapped_navi:
            add_and_cache(self.cp, CANFD_HDA_INFO_MSG, "hda_info_4a3")
            add_and_cache(self.cp, CANFD_NAVI_PROFILE_MSG, "navi_profile_4be")
            if self.cp_alt is not None:
              add_and_cache(self.cp_alt, CANFD_NAVI_STATUS_MSG, "navi_status_380")
          else:
            add_and_cache(self.cp, "HDA_INFO_4A3", "hda_info_4a3")
            add_and_cache(self.cp, "NEW_MSG_4B4", "navi_position_4b4")
            add_and_cache(self.cp, "NEW_MSG_4B9", "navi_segment_4b9")
            add_and_cache(self.cp, "NEW_MSG_4BE", "navi_profile_4be")
          add_and_cache(self.cp, "STEER_TOUCH_2AF", "steer_touch_2af")
        elif self.controls_ready_count == 124:
          add_and_cache(self.cp, self.cruise_btns_msg_canfd, "cruise_buttons_msg")
          if not add_and_cache(self.cp_cam, "CAM_0x362", "cam_0x362") and self.cp_alt is not None:
            add_and_cache(self.cp_alt, "CAM_0x362", "cam_0x362")
          if not add_and_cache(self.cp_alt, "CAM_0x2a4", "cam_0x2a4") and self.cp_cam is not None:
            add_and_cache(self.cp_cam, "CAM_0x2a4", "cam_0x2a4")
        elif self.controls_ready_count == 125:
          add_and_cache(self.cp, "MANUAL_SPEED_LIMIT_ASSIST", "manual_speed_limit_assist", ignore_counter = True)
          if self.gear_msg_canfd == "ACCELERATOR":
            add_and_cache(self.cp, "ACCELERATOR", "accelerator", ignore_counter = True)
          add_and_cache(self.cp, "BLINKERS", "blinkers")
          add_and_cache(self.cp, "BLINKERS_ALT", "blinkers_alt")
          # Turn-signal lever pulses (0.04-0.2 s per press, ~5 Hz) on the PT bus only: the alt bus carries an
          # unrelated 24-byte frame with the same 0x3C1 id (Ioniq 5 PE, 2026-09-19 drive).
          add_and_cache(self.cp, "BLINKER_STALKS", "blinker_stalks", ignore_counter=True)
          add_and_cache(self.cp, "DOORS_SEATBELTS", "doors_seatbelts")
        elif self.controls_ready_count == 126:
          add_and_cache(self.cp, "CRUISE_BUTTONS_ALT2", "cruise_buttons_alt2", ignore_counter = True)
          add_and_cache(self.cp, "TRAILER_STATUS", "trailer_status", ignore_counter = True)

    if canfd and self.CP.flags & HyundaiFlags.CANFD:
      self._discover_canfd_camera_tx_messages(can_parsers[Bus.cam])





  def update(self, can_parsers) -> structs.CarState:
    self.monitor_fingerprint(can_parsers, self.CP.flags & HyundaiFlags.CANFD)
    cp = can_parsers[Bus.pt]
    cp_cam = can_parsers[Bus.cam]
    cp_alt = can_parsers[Bus.alt] if Bus.alt in can_parsers else None

    if self.CP.flags & HyundaiFlags.CANFD:
      return self.update_canfd(can_parsers)

    ret = structs.CarState()
    cp_cruise = cp_cam if self.CP.flags & HyundaiFlags.CAMERA_SCC else cp
    self.is_metric = cp.vl["CLU11"]["CF_Clu_SPEED_UNIT"] == 0
    speed_conv = CV.KPH_TO_MS if self.is_metric else CV.MPH_TO_MS

    ret.doorOpen = any([cp.vl["CGW1"]["CF_Gway_DrvDrSw"], cp.vl["CGW1"]["CF_Gway_AstDrSw"],
                        cp.vl["CGW2"]["CF_Gway_RLDrSw"], cp.vl["CGW2"]["CF_Gway_RRDrSw"]])

    ret.seatbeltUnlatched = cp.vl["CGW1"]["CF_Gway_DrvSeatBeltSw"] == 0

    if cp.ts_nanos["EMS21"]["SCR_UREA_LEVEL"] > 0:
      ret.ureaGauge = float(np.clip(cp.vl["EMS21"]["SCR_UREA_LEVEL"] / 100.0, 0.0, 1.0))

    ret.wheelSpeeds = self.get_wheel_speeds(
      cp.vl["WHL_SPD11"]["WHL_SPD_FL"],
      cp.vl["WHL_SPD11"]["WHL_SPD_FR"],
      cp.vl["WHL_SPD11"]["WHL_SPD_RL"],
      cp.vl["WHL_SPD11"]["WHL_SPD_RR"],
    )
    ret.vEgoRaw = (ret.wheelSpeeds.fl + ret.wheelSpeeds.fr + ret.wheelSpeeds.rl + ret.wheelSpeeds.rr) / 4.
    ret.vEgo, ret.aEgo = self.update_speed_kf(ret.vEgoRaw)
    ret.standstill = ret.wheelSpeeds.fl <= STANDSTILL_THRESHOLD and ret.wheelSpeeds.rr <= STANDSTILL_THRESHOLD

    self.cluster_speed_counter += 1
    if self.cluster_speed_counter > CLUSTER_SAMPLE_RATE:
      self.cluster_speed = cp.vl["CLU15"]["CF_Clu_VehicleSpeed"]
      self.cluster_speed_counter = 0

      # Mimic how dash converts to imperial.
      # Sorento is the only platform where CF_Clu_VehicleSpeed is already imperial when not is_metric
      # TODO: CGW_USM1->CF_Gway_DrLockSoundRValue may describe this
      if not self.is_metric and self.CP.carFingerprint not in (CAR.KIA_SORENTO,):
        self.cluster_speed = math.floor(self.cluster_speed * CV.KPH_TO_MPH + CV.KPH_TO_MPH)

    #ret.vEgoCluster = self.cluster_speed * speed_conv

    ret.steeringAngleDeg = cp.vl["SAS11"]["SAS_Angle"]
    ret.steeringRateDeg = cp.vl["SAS11"]["SAS_Speed"]
    ret.yawRate = cp.vl["ESP12"]["YAW_RATE"]
    ret.leftBlinker, ret.rightBlinker = self.update_blinker_from_lamp(
      50, cp.vl["CGW1"]["CF_Gway_TurnSigLh"], cp.vl["CGW1"]["CF_Gway_TurnSigRh"])
    ret.steeringTorque = cp.vl["MDPS12"]["CR_Mdps_StrColTq"]
    ret.steeringTorqueEps = cp.vl["MDPS12"]["CR_Mdps_OutTq"]
    ret.steeringPressed = self.update_steering_pressed(abs(ret.steeringTorque) > self.params.STEER_THRESHOLD, 5)
    ret.steerFaultTemporary = cp.vl["MDPS12"]["CF_Mdps_ToiUnavail"] != 0 or cp.vl["MDPS12"]["CF_Mdps_ToiFlt"] != 0

    # cruise state
    if self.CP.openpilotLongitudinalControl:
      # These are not used for engage/disengage since openpilot keeps track of state using the buttons
      ret.cruiseState.available = self.main_enabled and self.controls_ready_count >= READY_COUNT_OK #cp.vl["TCS13"]["ACCEnable"] == 0
      ret.cruiseState.enabled = cp.vl["TCS13"]["ACC_REQ"] == 1
      ret.cruiseState.standstill = False
      ret.cruiseState.nonAdaptive = False
    elif not self.CP.flags & HyundaiFlags.CC_ONLY_CAR:
      self.main_enabled = ret.cruiseState.available = cp_cruise.vl["SCC11"]["MainMode_ACC"] == 1
      ret.cruiseState.enabled = cp_cruise.vl["SCC12"]["ACCMode"] != 0
      ret.cruiseState.standstill = cp_cruise.vl["SCC11"]["SCCInfoDisplay"] == 4.
      ret.cruiseState.nonAdaptive = cp_cruise.vl["SCC11"]["SCCInfoDisplay"] == 2.  # Shows 'Cruise Control' on dash
      ret.cruiseState.speed = cp_cruise.vl["SCC11"]["VSetDis"] * speed_conv

      ret.pcmCruiseGap = cp_cruise.vl["SCC11"]["TauGapSet"]

    if self.pedal_interceptor_params is not None:
      pedal_interceptor_params = self.pedal_interceptor_params
      self.pedal_interceptor_state.update(can_parsers[Bus.party], pedal_interceptor_params)
      message, signal = pedal_interceptor_params.cruise_ready
      address, bit = pedal_interceptor_params.cruise_enabled_bit
      payload = cp.dat.get(address, b"")
      ret.cruiseState.enabled = len(payload) == 8 and bool(int.from_bytes(payload, "little") & (1 << bit))
      cruise_valid = (cp.ts_nanos[message][signal] > 0 and len(payload) == 8 and
                      cp.message_states[address].valid(cp._last_update_nanos, False))
      self.pedal_interceptor_cruise_blocked = (not cruise_valid or bool(cp.vl[message][signal]) or ret.cruiseState.enabled)
      # OEM Cruise ready/engaged takes priority. Keep Carrot's independent
      # main-switch/controls-initialization gate as well.
      ret.cruiseState.available = ret.cruiseState.available and not self.pedal_interceptor_cruise_blocked
      message, signal = pedal_interceptor_params.cruise_speed
      ret.cruiseState.speed = cp.vl[message][signal] * speed_conv

    # TODO: Find brake pressure
    ret.brake = 0
    if not self.CP.flags & HyundaiFlags.CC_ONLY_CAR or self.pedal_interceptor_params is not None:
      ret.brakePressed = cp.vl["TCS13"]["DriverOverride"] == 2  # 2 includes regen braking by user on HEV/EV
      ret.brakeHoldActive = cp.vl["TCS15"]["AVH_LAMP"] == 2  # 0 OFF, 1 ERROR, 2 ACTIVE, 3 READY
      ret.parkingBrake = cp.vl["TCS13"]["PBRAKE_ACT"] == 1
      ret.espDisabled = cp.vl["TCS11"]["TCS_PAS"] == 1
      ret.espActive = cp.vl["TCS11"]["ABS_ACT"] == 1
      ret.accFaulted = cp.vl["TCS13"]["ACCEnable"] != 0  # 0 ACC CONTROL ENABLED, 1-3 ACC CONTROL DISABLED
      ret.brakeLights = bool(cp.vl["TCS13"]["BrakeLight"] or ret.brakePressed)

    if self.pedal_interceptor_state is not None:
      # ACCEnable describes a nonexistent SCC in this adapter. Brake/hold,
      # parking, ESP, main/READY and CAN health continue through Carrot's paths.
      ret.accFaulted = self.pedal_interceptor_state.faulted

    if self.CP.flags & (HyundaiFlags.HYBRID | HyundaiFlags.EV | HyundaiFlags.FCEV):
      if self.CP.flags & HyundaiFlags.FCEV:
        ret.gas = cp.vl["FCEV_ACCELERATOR"]["ACCELERATOR_PEDAL"] / 254.
      elif self.CP.flags & HyundaiFlags.HYBRID:
        ret.gas = cp.vl["E_EMS11"]["CR_Vcu_AccPedDep_Pos"] / 254.
      else:
        ret.gas = cp.vl["E_EMS11"]["Accel_Pedal_Pos"] / 254.
      ret.gasPressed = ret.gas > 0
    else:
      ret.gas = cp.vl["EMS12"]["PV_AV_CAN"] / 100.
      ret.gasPressed = bool(cp.vl["EMS16"]["CF_Ems_AclAct"])

    if self.pedal_interceptor_state is not None and self.pedal_interceptor_state.valid:
      ret.gasPressed = self.pedal_interceptor_state.gas_pressed

    # Gear Selection via Cluster - For those Kia/Hyundai which are not fully discovered, we can use the Cluster Indicator for Gear Selection,
    # as this seems to be standard over all cars, but is not the preferred method.
    if self.CP.flags & (HyundaiFlags.HYBRID | HyundaiFlags.EV):
      gear = cp.vl["ELECT_GEAR"]["Elect_Gear_Shifter"]
      ret.gearStep = cp.vl["ELECT_GEAR"]["Elect_Gear_Step"]
      if self.CP.carFingerprint == CAR.HYUNDAI_CASPER_EV:
        ret.gearStep = 0
    elif self.CP.flags & HyundaiFlags.FCEV:
      gear = cp.vl["EMS20"]["HYDROGEN_GEAR_SHIFTER"]
    elif self.CP.flags & HyundaiFlags.CLUSTER_GEARS:
      gear = cp.vl["CLU15"]["CF_Clu_Gear"]
      if self.CP.carFingerprint == CAR.KIA_K7:
        ret.gearStep = cp.vl["LVR11"]["CF_Lvr_GearInf"]
    elif self.CP.flags & HyundaiFlags.TCU_GEARS:
      gear = cp.vl["TCU12"]["CUR_GR"]
    else:
      gear = cp.vl["LVR12"]["CF_Lvr_Gear"]
      ret.gearStep = cp.vl["LVR11"]["CF_Lvr_GearInf"]

    if not self.CP.carFingerprint in (CAR.HYUNDAI_NEXO):
      ret.gearShifter = self.parse_gear_shifter(self.shifter_values.get(gear))
    else:
      gear = cp.vl["ELECT_GEAR"]["Elect_Gear_Shifter"]
      gear_disp = cp.vl["ELECT_GEAR"]

      gear_shifter = GearShifter.unknown

      if gear == 1546:  # Thank you for Neokii  # fix PolorBear 22.06.05
        gear_shifter = GearShifter.drive
      elif gear == 2314:
        gear_shifter = GearShifter.neutral
      elif gear == 2569:
        gear_shifter = GearShifter.park
      elif gear == 2566:
        gear_shifter = GearShifter.reverse

      if gear_shifter != GearShifter.unknown and self.gear_shifter != gear_shifter:
        self.gear_shifter = gear_shifter

      ret.gearShifter = self.gear_shifter

    if not self.CP.flags & HyundaiFlags.CC_ONLY_CAR and (not self.CP.openpilotLongitudinalControl or self.CP.flags & HyundaiFlags.CAMERA_SCC):
      aeb_src = "FCA11" if self.CP.flags & HyundaiFlags.USE_FCA.value else "SCC12"
      aeb_sig = "FCA_CmdAct" if self.CP.flags & HyundaiFlags.USE_FCA.value else "AEB_CmdAct"
      aeb_warning = cp_cruise.vl[aeb_src]["CF_VSM_Warn"] != 0
      scc_warning = cp_cruise.vl["SCC12"]["TakeOverReq"] == 1  # sometimes only SCC system shows an FCW
      aeb_braking = cp_cruise.vl[aeb_src]["CF_VSM_DecCmdAct"] != 0 or cp_cruise.vl[aeb_src][aeb_sig] != 0
      if self.CP.carFingerprint == CAR.HYUNDAI_CASPER_EV and aeb_src == "FCA11":
        fca_fault = cp_cruise.vl["FCA11"]["FCA_Failinfo"] != 0 or cp_cruise.vl["FCA11"]["FCA_Status"] == 3
        ret.stockSccFault = fca_fault
        if fca_fault:
          aeb_warning = False
          aeb_braking = False
      ret.stockFcw = (aeb_warning or scc_warning) and not aeb_braking
      ret.stockAeb = aeb_warning and aeb_braking

    if self.CP.enableBsm:
      ret.leftBlindspot = cp.vl["LCA11"]["CF_Lca_IndLeft"] != 0
      ret.rightBlindspot = cp.vl["LCA11"]["CF_Lca_IndRight"] != 0

    self.steer_state = cp.vl["MDPS12"]["CF_Mdps_ToiActive"]  # 0 NOT ACTIVE, 1 ACTIVE
    prev_cruise_buttons = self.cruise_buttons[-1]
    self.cruise_buttons.extend(self._get_legacy_cruise_buttons(cp))
    prev_main_buttons = self.main_buttons[-1]
    self.main_buttons.extend(self._get_legacy_main_buttons(cp))
    self.mdps12 = copy.copy(cp.vl["MDPS12"])

    ret.buttonEvents = [*create_button_events(self.cruise_buttons[-1], prev_cruise_buttons, BUTTONS_DICT),
                        *create_button_events(self.main_buttons[-1], prev_main_buttons, {1: ButtonType.mainCruise})]


    if not self.CP.flags & HyundaiFlags.CC_ONLY_CAR:
      tpms_unit = cp.vl["TPMS11"]["UNIT"] * 0.725 if int(cp.vl["TPMS11"]["UNIT"]) > 0 else 1.
      ret.tpms.fl = tpms_unit * cp.vl["TPMS11"]["PRESSURE_FL"]
      ret.tpms.fr = tpms_unit * cp.vl["TPMS11"]["PRESSURE_FR"]
      ret.tpms.rl = tpms_unit * cp.vl["TPMS11"]["PRESSURE_RL"]
      ret.tpms.rr = tpms_unit * cp.vl["TPMS11"]["PRESSURE_RR"]

    cluSpeed = cp.vl["CLU11"]["CF_Clu_Vanz"]
    decimal = cp.vl["CLU11"]["CF_Clu_VanzDecimal"]
    if 0. < decimal < 0.5:
      cluSpeed += decimal

    ret.vEgoCluster = cluSpeed * speed_conv
    vEgoClu, aEgoClu = self.update_clu_speed_kf(ret.vEgoCluster)
    ret.vCluRatio = (ret.vEgo / vEgoClu) if (vEgoClu > 3. and ret.vEgo > 3.) else 1.0

    if self.CP.extFlags & HyundaiExtFlags.NAVI_CLUSTER.value:
      speedLimit = cp.vl["Navi_HU"]["SpeedLim_Nav_Clu"]
      speedLimitCam = cp.vl["Navi_HU"]["SpeedLim_Nav_Cam"]
      ret.speedLimit = speedLimit if speedLimit < 255 and speedLimitCam == 1 else 0
      speed_limit_cam = speedLimitCam == 1
    else:
      ret.speedLimit = 0
      ret.speedLimitDistance = 0
      speed_limit_cam = False

    self.update_speed_limit(ret, speed_limit_cam)

    if prev_main_buttons == 0 and self.main_buttons[-1] != 0:
      self.main_enabled = not self.main_enabled

    ret.vehicleGps = self.vehicle_gps.update(cp, ret.vEgoRaw, ret.gearShifter == GearShifter.reverse)
    return ret

  @staticmethod
  def _vehicle_speed_camera_distance_time(raw_value):
    return min(200, max(10, raw_value)) / 10.0

  @staticmethod
  def _vehicle_navi_can_control_mode(raw_value):
    return min(3, max(0, raw_value))

  def _update_vehicle_speed_camera_params(self):
    self.vehicleSpeedCameraParamsCounter += 1
    if self.vehicleSpeedCameraParamsCounter < VEHICLE_SPEED_CAMERA_PARAM_UPDATE_FRAMES:
      return False

    self.vehicleSpeedCameraParamsCounter = 0
    distance_time_tenths = self.op_params.get_int("VehicleSpeedCameraDistanceTime")
    distance_time = self._vehicle_speed_camera_distance_time(distance_time_tenths)
    changed = distance_time != self.vehicleSpeedCameraDistanceTime
    self.vehicleSpeedCameraDistanceTime = distance_time
    if changed and self.vehicleNaviCameraStatusTarget is not None:
      self.vehicleNaviCameraStatusTarget = self.totalDistance + self.vehicleNaviCameraStatusSpeed * distance_time
    vehicle_navi_can_control = self._vehicle_navi_can_control_mode(self.op_params.get_int("VehicleNaviCanControl"))
    if vehicle_navi_can_control != self.vehicleNaviCanControl:
      self.vehicleNaviCanControl = vehicle_navi_can_control
      if not vehicle_navi_can_control:
        self._clear_vehicle_navi_events()
        self._clear_vehicle_navi_speed_zone()
      elif vehicle_navi_can_control >= 2:
        self._clear_vehicle_navi_route_filtered_events()
    vehicle_navi_school_zone_control = self.op_params.get_bool("VehicleNaviSchoolZoneControl")
    if vehicle_navi_school_zone_control != self.vehicleNaviSchoolZoneControl:
      self.vehicleNaviSchoolZoneControl = vehicle_navi_school_zone_control
      if not vehicle_navi_school_zone_control:
        self._clear_vehicle_navi_school_zone()
    self._read_speedcam_params()
    self._read_rmta_params()
    return changed

  def _read_speedcam_params(self):
    # AutoNaviSpeedCtrlMode 3 (+mobile cameras) also decelerates for stock mobile zones (0x4BE kind 3).
    self.speedcamMobileZoneDecel = self.op_params.get_int("AutoNaviSpeedCtrlMode") >= 3
    # Deceleration cancel request (+ / gas tap): one master toggle with a toggle per kind in its details.
    cancel = self.op_params.get_bool("VehicleNaviDecelCancel")
    self.speedcamSkipBox = cancel and self.op_params.get_bool("VehicleNaviDecelCancelBox")
    self.speedcamSkipMobileZone = cancel and self.op_params.get_bool("VehicleNaviDecelCancelMobileZone")
    self.speedcamCancelBump = cancel and self.op_params.get_bool("VehicleNaviDecelCancelBump")
    self.speedcamSkipUnknown = cancel and self.op_params.get_bool("VehicleNaviDecelCancelUnknown")
    self.speedcam_policy.early_lead = cancel and self.op_params.get_bool("VehicleNaviDecelCancelEarlyWarning")
    # carrot_serv's stock-navigation bump source, mirrored to tell when a bump is actually decelerating.
    self.speedcamBumpDecel = self.op_params.get_int("AutoNaviSpeedCtrlMode") >= 2
    self.speedcamBumpSpeed = float(self.op_params.get_int("AutoNaviSpeedBumpSpeed"))
    self.speedcamBumpTime = float(self.op_params.get_int("AutoNaviSpeedBumpTime"))
    self.speedcamBumpEndDistance = min(5000, max(0, self.op_params.get_int("AutoNaviSpeedBumpEndDistance"))) * 0.01
    self.speedcamDecelRate = self.op_params.get_int("AutoNaviSpeedDecelRate") * 0.01
    self.speedcamSectionAvgControl = self.op_params.get_bool("VehicleNaviSectionAvgControl")
    # The existing section cap is limit x AutoNaviSpeedSafetyFactor (carrot_serv); unlock only above it.
    self.speedcamSafetyFactor = self.op_params.get_int("AutoNaviSpeedSafetyFactor") * 0.01
    self.speedcamLongPressFrames = self.op_params.get_int("CruiseButtonLongDelay")  # cruise.py long press

  def _update_speedcam_decel_long_press(self):
    """True once when cruise - has been held past cruise.py's long-press threshold (the -10 step)."""
    if self.cruise_buttons[-1] != Buttons.SET_DECEL:
      self.speedcam_decel_count = 0
      return False
    self.speedcam_decel_count += 1
    return self.speedcam_decel_count == self.speedcamLongPressFrames + 1

  def _update_speedcam_gas_tok(self, gas_pressed):
    """Mirror cruise.py's gas tap: pressed for fewer than SPEEDCAM_GAS_TOK_FRAMES, reported on release."""
    if gas_pressed:
      self.speedcam_gas_count += 1
      return False
    gas_tok = 0 < self.speedcam_gas_count < SPEEDCAM_GAS_TOK_FRAMES
    self.speedcam_gas_count = 0
    return gas_tok

  def _apply_speedcam_policy(self, ret, speed_limit_cam, warning_active, warning_speed, accel_rising, gas_tok=False):
    """Suppress a stock camera warning for ignored mobile zones or a +-button / gas-tap skip."""
    self.speedcam_gas_tok_consumed = False
    self.speedcam_input_consumed = False
    if self.canfd_wrapped_navi or not self.vehicleNaviCanControl:
      self.speedcam_policy.reset_warning()
      return speed_limit_cam
    # Only while engaged: otherwise + and a gas tap keep their resume/engage roles.
    can_skip = self.speedcam_engaged and ret.vEgo > SPEEDCAM_SKIP_MIN_SPEED
    suppress, consume = self.speedcam_policy.update(
      warning_active, int(round(warning_speed)), self.totalDistance, can_skip and (accel_rising or gas_tok),
      self.speedcamMobileZoneDecel, self.speedcamSkipBox, self.speedcamSkipMobileZone,
      # inside a section its cameras are the section's: + stays the section unlock
      self.speedcamSkipUnknown and not getattr(ret, "vehicleNaviSectionActive", False))
    if consume:
      self._consume_speedcam_input(accel_rising, gas_tok)
    return False if suppress else speed_limit_cam

  def _speedcam_bump_target_kph(self, distance):
    """carrot_serv.calculate_current_speed for the bump source (cluster km/h)."""
    safe = self.speedcamBumpSpeed / 3.6
    decel_dist = distance - safe * self.speedcamBumpTime
    if decel_dist <= 0:
      return self.speedcamBumpSpeed
    return max(self.speedcamBumpSpeed, min(250.0, math.sqrt(safe ** 2 + 2 * self.speedcamDecelRate * decel_dist) * 3.6))

  def _apply_speedcam_bump_cancel(self, ret, accel_rising, gas_tok):
    """Deceleration cancel request for stock-navigation speed bumps: while the nearest bump is
    actually slowing the car (its target below the set speed), + or a gas tap cancels that bump."""
    if self.canfd_wrapped_navi or not self.vehicleNaviCanControl:
      return
    live = [event for event in self.vehicleNaviEvents
            if event["type"] == "bump" and event["target"] > self.totalDistance and not event.get("cancelled")]
    ret.speedBumpDistance = live[0]["target"] - self.totalDistance if live else 0.0
    if (not live or not self.speedcamCancelBump or not self.speedcamBumpDecel or self.speedcam_input_consumed or
        not (accel_rising or gas_tok) or not self.speedcam_engaged or ret.vEgo <= SPEEDCAM_SKIP_MIN_SPEED):
      return
    distance = ret.speedBumpDistance
    if distance <= self.speedcamBumpEndDistance or self._speedcam_bump_target_kph(distance) >= self.speedcam_v_cruise:
      return  # carrot_serv is not slowing for this bump: + and the gas tap keep their roles
    live[0]["cancelled"] = True
    ret.speedBumpDistance = live[1]["target"] - self.totalDistance if len(live) > 1 else 0.0
    self._consume_speedcam_input(accel_rising, gas_tok)

  def _consume_speedcam_input(self, accel_rising, gas_tok):
    # The input spent on a camera skip or section unlock must not also raise the set speed (+1 / gas tap +10).
    self.speedcam_input_consumed = True
    self.speedcam_accel_swallow = accel_rising
    self.speedcam_gas_tok_consumed = gas_tok and not accel_rising

  def _apply_section_average(self, ret, accel_rising, gas_tok, decel_long_press):
    """Section cap stays at limit x factor until + / gas tap unlocks it; then spend banked time up to the set speed."""
    self.speedcam_time += DT_CTRL
    active = (not self.canfd_wrapped_navi and self.speedcamSectionAvgControl and self.vehicleNaviCanControl and
              ret.vehicleNaviSectionActive and ret.vehicleNaviSpeed > 0)
    section_speed = int(round(ret.vehicleNaviSpeed)) if active else 0
    section = self.section_average
    section.update(active, section_speed, self.speedcam_time, self.totalDistance)
    if not active:
      return

    cap_kph = section_speed * self.speedcamSafetyFactor
    if (not section.unlocked and not self.speedcam_input_consumed and (accel_rising or gas_tok) and self.speedcam_engaged and
        ret.vEgo > SPEEDCAM_SKIP_MIN_SPEED and self.speedcam_v_cruise > cap_kph):
      section.unlock()
      self._consume_speedcam_input(accel_rising, gas_tok)
    elif section.unlocked and decel_long_press:
      section.lock()
    if not section.unlocked:
      return  # existing section cap and camera distances, unchanged

    # allowance is a true speed; carrot_serv caps at vehicleNaviSpeed x factor as a cluster speed and
    # the planner drives cluster x vCluRatio in vEgo units, so invert that chain (else ~+3.6 % over).
    allowance = section.allowance_kph(self.speedcam_time, self.totalDistance)
    clu_ratio = ret.vCluRatio if ret.vCluRatio > 0.5 else 1.0
    navi_speed = allowance / SECTION_DISTANCE_SCALE / clu_ratio / max(self.speedcamSafetyFactor, 0.5)
    if navi_speed > section_speed:
      ret.vehicleNaviSpeed = navi_speed
    # Keep spot deceleration only for a same-speed camera ahead (the end camera); no virtual distance.
    ahead = [event["target"] - self.totalDistance for event in self.vehicleNaviEvents
             if event["type"] == "camera" and event["speed"] == section_speed and event["target"] > self.totalDistance]
    ret.speedLimitDistance = min(ahead) if ahead else 0.0

  def _swallow_speedcam_accel(self, button_events):
    if not self.speedcam_accel_swallow:
      return button_events
    kept = []
    for event in button_events:
      if event.type == ButtonType.accelCruise:
        if not event.pressed:
          self.speedcam_accel_swallow = False
        continue
      kept.append(event)
    return kept

  def _update_blinker_stalks(self, ret):
    """Turn-signal lever (BLINKER_STALKS): presses (rising edges) into carState.*BlinkerStalkCount, position into blinkerLever."""
    if self.blinker_stalks is not None:
      left_stalk, right_stalk = bool(self.blinker_stalks["LEFT_BLINKER"]), bool(self.blinker_stalks["RIGHT_BLINKER"])
      if left_stalk and not self.left_stalk_prev:
        self.left_blinker_stalk_count = (self.left_blinker_stalk_count + 1) % 256
      if right_stalk and not self.right_stalk_prev:
        self.right_blinker_stalk_count = (self.right_blinker_stalk_count + 1) % 256
      self.left_stalk_prev, self.right_stalk_prev = left_stalk, right_stalk
      # *_TAP is set only in the one-touch detent; a latch passes through it for ~0.1 s (2026-10-04 lever test)
      tap = self.blinker_stalks["LEFT_BLINKER_TAP"] or self.blinker_stalks["RIGHT_BLINKER_TAP"]
      ret.blinkerLever = 1 if tap else 2 if (left_stalk or right_stalk) else 0
    ret.leftBlinkerStalkCount = self.left_blinker_stalk_count
    ret.rightBlinkerStalkCount = self.right_blinker_stalk_count

  def _hold_speedcam_decel(self, button_events, decel_long_press):
    """While a section is unlocked, cruise - goes to carstate only: a long press relocks the section
    without cruise.py's -10 step, and a short press is handed to cruise.py at release (where it acts)."""
    if decel_long_press and self.speedcam_decel_hold:
      self.speedcam_decel_long_fired = True
    kept = []
    for event in button_events:
      if event.type != ButtonType.decelCruise:
        kept.append(event)
      elif event.pressed:
        if self.section_average.unlocked:
          self.speedcam_decel_hold = True
          self.speedcam_decel_long_fired = False
        else:
          kept.append(event)
      elif self.speedcam_decel_hold:
        if not self.speedcam_decel_long_fired:
          kept += [structs.CarState.ButtonEvent(pressed=True, type=ButtonType.decelCruise), event]
        self.speedcam_decel_hold = False
      else:
        kept.append(event)
    return kept

  def _clear_vehicle_navi_events(self):
    self.vehicleNaviEvents = []
    self.vehicleNaviCameraTarget = None
    self.vehicleNaviCameraStatusEvent = None
    self.speedcam_policy.clear()

  def _clear_vehicle_navi_route_filtered_events(self):
    if self.vehicleNaviCanControl < 2:
      return

    filtered_types = ("bump",) if self.vehicleNaviCanControl == 2 else ("camera", "bump")
    self.vehicleNaviEvents = [event for event in self.vehicleNaviEvents if event["type"] not in filtered_types]
    if self.vehicleNaviCameraStatusEvent is not None and self.vehicleNaviCameraStatusEvent not in self.vehicleNaviEvents:
      self.vehicleNaviCameraStatusEvent = None
      self.vehicleNaviCameraTarget = None
    if self.vehicleNaviCanControl == 3:
      self._clear_vehicle_navi_speed_zone()

  def _clear_vehicle_navi_school_zone(self):
    self.vehicleNaviSchoolZoneActive = False
    self.vehicleNaviSchoolZoneStartDistance = self.totalDistance
    self.vehicleNaviSchoolZoneUsesCameraStatus = False

  def _clear_vehicle_navi_speed_zone(self):
    self.vehicleNaviSpeedZoneActive = False
    self.vehicleNaviSpeedZoneSpeed = 0.0

  def _pv5_navi_message_fresh(self, cp, parser, name, address, size):
    if parser is None:
      return False
    timestamp = self._vehicle_navi_message_timestamp(parser, name)
    age = cp._last_update_nanos - timestamp
    return (timestamp > 0 and 0 <= age <= CANFD_NAVI_STATUS_TIMEOUT_NS and
            not parser.bus_timeout and len(parser.dat.get(address, b"")) == size)

  def _update_pv5_camera_warning(self, cp, cp_alt):
    # A-CAN 0x380 bit 6 pulses for about five seconds; neither its falling
    # edge nor byte value 0x04 proves passage. Finish an associated distance
    # event by traveled distance, then consume its map warning so it cannot
    # restart a virtual distance or claim the next same-speed preview.
    event = self.vehicleNaviCameraStatusEvent
    if event is not None and event["target"] <= self.totalDistance:
      self.pv5_completed_camera_speed = event["speed"]
      self.vehicleNaviEvents = [candidate for candidate in self.vehicleNaviEvents if candidate is not event]
      self.vehicleNaviCameraStatusEvent = None

    fresh = (self._pv5_navi_message_fresh(cp, cp, CANFD_HDA_INFO_MSG, 0x364, 16) and
             self._pv5_navi_message_fresh(cp, cp_alt, CANFD_NAVI_STATUS_MSG, 0x380, 24) and
             self.hda_info_4a3 is not None and self.navi_status_380 is not None)
    speed = self.hda_info_4a3["SPEED_LIMIT"] * (1 if self.is_metric else CV.MPH_TO_KPH) if fresh else 0
    map_warning = fresh and int(self.hda_info_4a3["MapSource"]) == 2 and 0 < self.hda_info_4a3["SPEED_LIMIT"] < 255
    previous_speed = self.vehicleNaviCameraStatusSpeed or self.pv5_completed_camera_speed
    if not map_warning or (previous_speed and speed != previous_speed):
      # PV5 has no decoded current-route/path signal. Stored distance alone
      # cannot authorize control after navigation cancels or changes its warning.
      # Flush every camera, including future previews, and consume the cached
      # profile so it cannot reinsert the old route's distance in this update.
      self.vehicleNaviEvents = [candidate for candidate in self.vehicleNaviEvents if candidate["type"] != "camera"]
      self.vehicleNaviCameraStatusEvent = None
      self.vehicleNaviCameraTarget = None
      self.vehicleNaviCameraStatusTarget = None
      self.vehicleNaviCameraStatusSpeed = 0
      profile_event = (self._classify_vehicle_navi_profile(self._decode_vehicle_navi_profile(self.navi_profile_4be))
                       if self.navi_profile_4be is not None else None)
      if profile_event is not None and profile_event[0] == "camera":
        self.vehicleNaviProfileTimestamp = max(self.vehicleNaviProfileTimestamp,
                                             self._vehicle_navi_message_timestamp(cp, self.navi_profile_msg))

    if not fresh:
      return False
    if not map_warning or speed != self.pv5_completed_camera_speed:
      self.pv5_completed_camera_speed = 0
    return map_warning and self.pv5_completed_camera_speed == 0

  def _update_pv5_navi_section(self, cp, cp_alt):
    # PV5 byte 10 bit 4 pulses at entry and again within the section (about
    # five seconds in the 2026-09-07 logs). Latch only its
    # rising edge, and require fresh, agreeing navigation limits to retain it.
    status_valid = self._pv5_navi_message_fresh(cp, cp_alt, CANFD_NAVI_STATUS_MSG, 0x380, 24)
    hda_valid = self._pv5_navi_message_fresh(cp, cp, CANFD_HDA_INFO_MSG, 0x364, 16)
    if not status_valid or not hda_valid or self.navi_status_380 is None or self.hda_info_4a3 is None:
      self._clear_vehicle_navi_speed_zone()
      # After a dropout, observe an alert-low frame before accepting a new
      # rising edge. A repeated old high must not resurrect a released cap.
      self.pv5_section_start_prev = True
      return

    start = bool(self.navi_status_380["SECTION_ALERT"])
    rising = start and not self.pv5_section_start_prev
    self.pv5_section_start_prev = start
    speed = int(self.navi_status_380["SPEED_LIMIT"])
    valid_limit = (30 < speed <= 150 and speed % 5 == 0 and
                   speed == int(self.hda_info_4a3["SPEED_LIMIT"]) and
                   int(self.hda_info_4a3["MapSource"]) == 2)
    if not self.vehicleNaviCanControl or not valid_limit:
      self._clear_vehicle_navi_speed_zone()
      return

    speed_kph = speed if self.is_metric else speed * CV.MPH_TO_KPH
    if self.vehicleNaviSpeedZoneActive and speed_kph != self.vehicleNaviSpeedZoneSpeed:
      self._clear_vehicle_navi_speed_zone()
    if rising:
      self.vehicleNaviSpeedZoneActive = True
      self.vehicleNaviSpeedZoneSpeed = speed_kph

  @staticmethod
  def _vehicle_navi_message_timestamp(cp, name):
    return max(cp.ts_nanos.get(name, {}).values(), default=0)

  @staticmethod
  def _decode_vehicle_navi_segment(values):
    raw = sum(int(values.get(f"BYTE_{i + 1}", 0)) << (i * 8) for i in range(8))
    return {
      "offset": raw & 0x1fff,
      "path_index": (raw >> 13) & 0x3f,
      "calculated_route": (raw >> 22) & 0x3,
      "functional_road_class": (raw >> 24) & 0x7,
    }

  def _vehicle_navi_segment_update(self, cp):
    values = self.navi_segment_4b9
    if values is None:
      return 0, None

    timestamp = self._vehicle_navi_message_timestamp(cp, "NEW_MSG_4B9")
    if timestamp <= self.vehicleNaviSegmentTimestamp:
      return 0, None
    # In mode 2 only bumps use route matching. Keep camera behavior in
    # mode 3, where an invalid route also clears camera events.
    if self.vehicleNaviCanControl != 2 or any(value != 0xFF for value in values.values()):
      return timestamp, values

    # The last frame may be padding even when the parser received a real
    # route frame in the same update. Use that frame's original timestamp.
    batch = cp.vl_all["NEW_MSG_4B9"]
    timestamps = cp.message_states[0x4B9].timestamps
    for index, received_ns in enumerate(reversed(timestamps), start=1):
      if index > len(batch["BYTE_1"]) or received_ns <= self.vehicleNaviSegmentTimestamp:
        break
      candidate = {name: batch[name][-index] for name in values}
      if any(value != 0xFF for value in candidate.values()):
        return received_ns, candidate
    return 0, None

  def _vehicle_navi_is_controlled_access_road(self):
    link_class = int(self.hda_info_4a3.get("LinkClass", 0)) if self.hda_info_4a3 is not None else 0
    return (link_class in VEHICLE_NAVI_CONTROLLED_ACCESS_LINK_CLASSES or
            self.vehicleNaviRoadClass in VEHICLE_NAVI_CONTROLLED_ACCESS_ROAD_CLASSES)

  @staticmethod
  def _decode_vehicle_navi_profile(values):
    return {
      "value": int(values.get("PROLONG_VALUE", 0xffffffff)),
      "offset": int(values.get("PROLONG_OFFSET", 8191)),
      "counter": int(values.get("PROLONG_CYCLIC_COUNTER", 0)),
      "update": int(values.get("PROLONG_UPDATE", 0)),
      "path_index": int(values.get("PROLONG_PATH_INDEX", 0)),
      "profile_type": int(values.get("PROLONG_PROFILE_TYPE", 31)),
    }

  def _vehicle_navi_profile_allowed(self, event_type, profile):
    if not self.vehicleNaviCanControl:
      return False

    # Mode 1 accepts all future profiles. Mode 2 route-gates bumps, and mode 3
    # route-gates cameras and bumps. A route-gated profile must belong to the
    # currently calculated path reported by 0x4B9.
    route_required = (self.vehicleNaviCanControl == 3 or
                      (self.vehicleNaviCanControl == 2 and event_type == "bump"))
    if not route_required:
      return True
    return (self.vehicleNaviRouteState == 1 and
            profile["path_index"] == self.vehicleNaviRoutePathIndex)

  @staticmethod
  def _classify_vehicle_navi_profile(profile):
    if profile["profile_type"] != 16:
      return None

    value = profile["value"]
    if 0 < value <= 0x1ff:
      kind = value & 0xf
      speed_code = value >> 4
      if kind == 7 and profile["offset"] == 0 and 1 < speed_code <= 31:
        return "speed_limit_zone", (speed_code - 1) * 5, kind

    if not 0 < profile["offset"] <= VEHICLE_NAVI_MAX_EVENT_DISTANCE:
      return None
    if value == 6:
      return "bump", 0, 6

    if not 0 < value <= 0x1ff:
      return None
    kind = value & 0xf
    speed_code = value >> 4
    if kind not in VEHICLE_NAVI_CAMERA_KINDS or not 1 < speed_code <= 31:
      return None
    return "camera", (speed_code - 1) * 5, kind

  def _add_vehicle_navi_event(self, event_type, speed, kind, offset):
    target = self.totalDistance + offset
    for event in self.vehicleNaviEvents:
      if event["type"] == event_type and event["speed"] == speed and event["kind"] == kind and abs(event["target"] - target) < 20:
        event["target"] = target
        return

    self.vehicleNaviEvents.append({"type": event_type, "speed": speed, "kind": kind, "target": target})
    self.vehicleNaviEvents.sort(key=lambda event: event["target"])
    self.vehicleNaviEvents = self.vehicleNaviEvents[:VEHICLE_NAVI_MAX_EVENTS]

  def _update_vehicle_navi_events(self, cp, ret, speed_limit_cam, cp_alt=None):
    ret.speedBumpDistance = 0.0
    ret.schoolZoneActive = False
    ret.vehicleNaviActive = False
    ret.vehicleNaviSectionActive = False
    ret.vehicleNaviSpeed = 0.0
    if self.canfd_wrapped_navi:
      self._update_pv5_navi_section(cp, cp_alt)
    profile_timestamp = self._vehicle_navi_message_timestamp(cp, self.navi_profile_msg)
    self.vehicleNaviAvailable = self.vehicleNaviAvailable or profile_timestamp > 0 or self.vehicleNaviSpeedZoneActive
    ret.vehicleNaviAvailable = self.vehicleNaviAvailable
    self.vehicleNaviCameraTarget = None

    # Track the current warning independently of future 0x4BE previews. A new
    # warning must not inherit a distant preview's virtual-distance origin.
    camera_status_speed = ret.speedLimit if speed_limit_cam else 0
    if camera_status_speed != self.vehicleNaviCameraStatusSpeed:
      self.vehicleNaviCameraStatusTarget = (self.totalDistance + camera_status_speed * self.vehicleSpeedCameraDistanceTime
                                            if camera_status_speed > 0 else None)
      self.vehicleNaviCameraStatusSpeed = camera_status_speed

    # 0x4B4 is periodic while the stock navigation is running. Its range
    # average speed is zero outside a section-camera zone and valid inside it.
    # It is therefore authoritative for the *current* section state; 0x4BE is
    # sparse future spot data and must not be used alone to hold this state.
    position_timestamp = self._vehicle_navi_message_timestamp(cp, "NEW_MSG_4B4")
    position_seen = position_timestamp > 0
    position_age = getattr(cp, "_last_update_nanos", position_timestamp) - position_timestamp
    position_recent = position_seen and 0 <= position_age <= VEHICLE_NAVI_POSITION_TIMEOUT_NS
    range_avg_speed = (int(self.navi_position_4b4.get("POS_RANGE_AVG_SPEED", 0))
                       if position_recent and self.navi_position_4b4 is not None else 0)
    range_section_active = 0 < range_avg_speed < 511

    timestamp, segment_values = self._vehicle_navi_segment_update(cp)
    if segment_values is not None:
      self.vehicleNaviSegmentTimestamp = timestamp
      segment = self._decode_vehicle_navi_segment(segment_values)
      previous_route_state = self.vehicleNaviRouteState
      previous_path_index = self.vehicleNaviRoutePathIndex
      self.vehicleNaviRouteState = segment["calculated_route"]
      self.vehicleNaviRoutePathIndex = (segment["path_index"]
                                        if segment["calculated_route"] in (0, 1) else None)
      if segment["functional_road_class"] != 7:
        self.vehicleNaviRoadClass = segment["functional_road_class"]
      if segment["calculated_route"] == 2:
        self.vehicleNaviRouteResetTimestamp = timestamp
        self._clear_vehicle_navi_events()
        self._clear_vehicle_navi_speed_zone()
        self._clear_vehicle_navi_school_zone()
      elif (self.vehicleNaviCanControl >= 2 and
            (segment["calculated_route"] != 1 or
             (previous_route_state == 1 and previous_path_index != segment["path_index"]))):
        self._clear_vehicle_navi_route_filtered_events()

    route_age = getattr(cp, "_last_update_nanos", max(profile_timestamp, self.vehicleNaviSegmentTimestamp)) - self.vehicleNaviSegmentTimestamp
    if (self.vehicleNaviCanControl >= 2 and self.vehicleNaviRouteState == 1 and
        (route_age < 0 or route_age > VEHICLE_NAVI_ROUTE_TIMEOUT_NS)):
      self.vehicleNaviRouteState = 0
      self.vehicleNaviRoutePathIndex = None
      self._clear_vehicle_navi_route_filtered_events()

    on_controlled_access_road = self._vehicle_navi_is_controlled_access_road()
    if on_controlled_access_road:
      self._clear_vehicle_navi_school_zone()
    if not (self.vehicleNaviCanControl or self.vehicleNaviSchoolZoneControl):
      return False

    if self.navi_profile_4be is not None:
      timestamp = profile_timestamp
      if timestamp > self.vehicleNaviProfileTimestamp:
        self.vehicleNaviProfileTimestamp = timestamp
        profile = self._decode_vehicle_navi_profile(self.navi_profile_4be)
        if (not self.canfd_wrapped_navi and profile["profile_type"] == 16 and
            timestamp > self.vehicleNaviRouteResetTimestamp):
          self.speedcam_policy.add_preview(profile["value"], profile["offset"], self.totalDistance)
        event = self._classify_vehicle_navi_profile(profile)
        if event is not None and timestamp > self.vehicleNaviRouteResetTimestamp:
          if event[0] == "speed_limit_zone":
            if self.vehicleNaviZoneControlSupported:
              if self._vehicle_navi_profile_allowed("camera", profile) and event[1] > 30:
                self.vehicleNaviSpeedZoneActive = True
                self.vehicleNaviSpeedZoneSpeed = event[1]
              if self.vehicleNaviSchoolZoneControl:
                # 0x77 describes a generic 30 km/h zone and also appears outside
                # school zones. Only use it for the school cap while 0x4A3
                # independently confirms an active 30 km/h camera/zone.
                if event[1] == 30 and speed_limit_cam and ret.speedLimit == 30 and not on_controlled_access_road:
                  self.vehicleNaviSchoolZoneActive = True
                  self.vehicleNaviSchoolZoneStartDistance = self.totalDistance
                  self.vehicleNaviSchoolZoneUsesCameraStatus = True
                else:
                  self._clear_vehicle_navi_school_zone()
          elif self._vehicle_navi_profile_allowed(event[0], profile) and (not on_controlled_access_road or
                                                                          (event[0] != "bump" and not (event[0] == "camera" and event[1] == 30))):
            self._add_vehicle_navi_event(*event, profile["offset"])

    if position_seen:
      if not range_section_active or not self.vehicleNaviCanControl or 0 < ret.speedLimit <= 30:
        self._clear_vehicle_navi_speed_zone()
      elif 30 < ret.speedLimit < 255:
        self.vehicleNaviSpeedZoneActive = True
        self.vehicleNaviSpeedZoneSpeed = ret.speedLimit

    self.vehicleNaviEvents = [event for event in self.vehicleNaviEvents
                              if event["target"] >= self.totalDistance - VEHICLE_NAVI_PASSED_EVENT_DISTANCE and
                              (not on_controlled_access_road or
                               (event["type"] != "bump" and not (event["type"] == "camera" and event["speed"] == 30)))]

    # Legacy 0x4BE offsets can point 30-40 m beyond the physical camera, so
    # legacy 0x4A3 status ends its matching event. PV5 notification pulses
    # cannot prove passage and must not retire a queued distance event.
    # A same-speed profile beyond the
    # warning's initial virtual endpoint (plus offset margin) is a future
    # preview, not evidence of the current camera's distance. Keep this bound
    # fixed in traveled-distance coordinates so later profiles cannot extend it.
    status_event = self.vehicleNaviCameraStatusEvent
    if self.canfd_wrapped_navi:
      # Only a fresh, unchanged map warning authorizes the retained distance.
      # The warning helper cancels old camera profiles on loss/change; the
      # short notification pulse alone does not end that authorization.
      if status_event is not None and not any(event is status_event for event in self.vehicleNaviEvents):
        status_event = None
      if status_event is None and speed_limit_cam:
        matching_cameras = [event for event in self.vehicleNaviEvents
                            if event["type"] == "camera" and event["speed"] == camera_status_speed and
                            self.totalDistance < event["target"] <=
                            (self.vehicleNaviCameraStatusTarget or self.totalDistance) + VEHICLE_NAVI_CAMERA_MATCH_MARGIN]
        if matching_cameras:
          status_event = matching_cameras[0]
      self.vehicleNaviCameraStatusEvent = status_event
    elif speed_limit_cam:
      if status_event is not None and status_event["speed"] != camera_status_speed:
        self.vehicleNaviEvents = [event for event in self.vehicleNaviEvents if event is not status_event]
        status_event = None
      if status_event is None:
        matching_cameras = [event for event in self.vehicleNaviEvents
                            if event["type"] == "camera" and event["speed"] == camera_status_speed and
                            self.totalDistance - VEHICLE_NAVI_PASSED_EVENT_DISTANCE <= event["target"] <=
                            (self.vehicleNaviCameraStatusTarget or self.totalDistance) + VEHICLE_NAVI_CAMERA_MATCH_MARGIN]
        if matching_cameras:
          status_event = matching_cameras[0]
      self.vehicleNaviCameraStatusEvent = status_event
    elif status_event is not None:
      self.vehicleNaviEvents = [event for event in self.vehicleNaviEvents if event is not status_event]
      self.vehicleNaviCameraStatusEvent = None

    upcoming = [event for event in self.vehicleNaviEvents if event["target"] > self.totalDistance]

    bumps = [event for event in upcoming if event["type"] == "bump"]
    if bumps:
      ret.speedBumpDistance = bumps[0]["target"] - self.totalDistance

    if self.vehicleNaviSpeedZoneActive and not self.canfd_wrapped_navi and (not position_seen and not speed_limit_cam):
      self._clear_vehicle_navi_speed_zone()

    if self.vehicleNaviSchoolZoneActive:
      camera_status_ended = (self.vehicleNaviSchoolZoneUsesCameraStatus and
                             (not speed_limit_cam or ret.speedLimit != 30))
      distance_expired = self.totalDistance - self.vehicleNaviSchoolZoneStartDistance >= VEHICLE_NAVI_SCHOOL_ZONE_MAX_DISTANCE
      if camera_status_ended or distance_expired:
        self._clear_vehicle_navi_school_zone()

    if self.vehicleNaviSchoolZoneControl and self.vehicleNaviSchoolZoneActive and not on_controlled_access_road:
      ret.schoolZoneActive = True
      ret.speedLimit = 30
      if self.vehicleNaviCanControl:
        ret.vehicleNaviActive = True
        ret.vehicleNaviSpeed = 30
      return False

    if self.vehicleNaviCanControl and self.vehicleNaviSpeedZoneActive:
      ret.vehicleNaviActive = True
      ret.vehicleNaviSectionActive = True
      ret.vehicleNaviSpeed = self.vehicleNaviSpeedZoneSpeed

    cameras = [event for event in upcoming if event["type"] == "camera"]
    # PV5 previews have no current-route proof: never promote one to control
    # without a fresh matching warning, including after the previous target.
    if self.canfd_wrapped_navi:
      camera = self.vehicleNaviCameraStatusEvent if speed_limit_cam else None
    else:
      camera = self.vehicleNaviCameraStatusEvent if speed_limit_cam else (cameras[0] if cameras else None)
    if camera is not None:
      self.vehicleNaviCameraTarget = camera["target"]
      ret.speedLimit = camera["speed"]
      ret.vehicleNaviActive = True
      if ret.vehicleNaviSpeed <= 0:
        ret.vehicleNaviSpeed = camera["speed"]

    if bumps:
      ret.vehicleNaviActive = True

    return camera is not None

  def update_speed_limit(self, ret, speed_limit_cam, distance_time_changed=None):
    if distance_time_changed is None:
      distance_time_changed = self._update_vehicle_speed_camera_params()
    if self._vehicle_navi_is_controlled_access_road() and ret.speedLimit == 30:
      speed_limit_cam = False
    self.totalDistance += ret.vEgo * DT_CTRL
    if ret.speedLimit > 0 and speed_limit_cam and self.vehicleNaviCanControl and self.vehicleNaviCameraTarget is not None:
      self.speedLimitDistance = self.vehicleNaviCameraTarget
      ret.speedLimitDistance = max(1.0 if self.vehicleNaviCameraStatusTarget is not None else 0.0,
                                   self.speedLimitDistance - self.totalDistance)
    elif ret.speedLimit > 0 and speed_limit_cam and self.vehicleNaviCameraStatusTarget is not None:
      # No nearby matching profile: use the current warning's own fallback.
      # Keep the cap at its endpoint until the warning ends; never restart a
      # full virtual distance or attach a later, far-away same-speed camera.
      self.speedLimitDistance = self.vehicleNaviCameraStatusTarget
      ret.speedLimitDistance = max(1.0, self.speedLimitDistance - self.totalDistance)
    elif ret.speedLimit > 0 and speed_limit_cam:
      if distance_time_changed or self.speedLimitDistance <= self.totalDistance:
        self.speedLimitDistance = self.totalDistance + ret.speedLimit * self.vehicleSpeedCameraDistanceTime
      self.speedLimitDistance = max(self.totalDistance + 1, self.speedLimitDistance)
      ret.speedLimitDistance = self.speedLimitDistance - self.totalDistance
    else:
      self.speedLimitDistance = self.totalDistance
      ret.speedLimitDistance = 0.0

  def _update_aprk(self, cp, cp_alt):
    if not self.aprk_watch:
      # Optional, counter and checksum ignored: only "did a frame arrive" matters, and a missing or restarting stream
      # must never touch CAN validity
      for parser, names in ((cp, ("SPAS1", "SPAS2", "APRK_DIAG_RESP")), (cp_alt, ("APRK_DIAG_RESP",))):
        for name in names if parser is not None else ():
          msg = parser.dbc.name_to_msg.get(name)
          if msg is not None and msg.address not in parser.message_states:
            parser._add_message(name, math.nan, ignore_counter=True)
            parser.message_states[msg.address].ignore_checksum = True
      self.aprk_watch = True
    self.can_nanos = cp._last_update_nanos
    self.aprk_stock_nanos = max((cp.ts_nanos[n]["COUNTER"] for n in ("SPAS1", "SPAS2") if n in cp.ts_nanos), default=0)
    for parser in (cp, cp_alt):
      replies = parser.vl_all.get("APRK_DIAG_RESP") if parser is not None else None
      if replies and any(sid == 0x50 and sub == 0x03 for sid, sub in zip(replies["SID"], replies["SUB"])):
        self.aprk_ack_nanos = parser._last_update_nanos

  def _read_rmta_params(self):
    self.rmta_phantom_brake_filter = self.op_params.get_bool("K8PhantomBrakeFilter")
    rmta_auto_ot_cs = self.op_params.get_bool("K8RmtAAutoOvertake")
    self.rmta_multilane_ot_filter = rmta_auto_ot_cs and self.op_params.get_bool("K8MultiLaneOvertakeFilter")
    self.k8_stock_navi_atc = self.op_params.get_bool("K8StockNaviAtc")
    self.k8_stock_navi_city_turn = self.k8_stock_navi_atc and self.op_params.get_bool("K8StockNaviCityTurn")
    self.k8_stock_navi_left_lc = self.k8_stock_navi_atc and self.op_params.get_bool("K8StockNaviLeftLc")
    self.k8_stock_navi_ramp_ctrl = self.k8_stock_navi_atc and self.op_params.get_bool("K8StockNaviRampControl")
    self.k8_stock_navi_dist_offset = float(max(-30, min(30, int(self.op_params.get_int("K8StockNaviDistOffset")))))
    self.rmta_any_enabled = (
      self.op_params.get_bool("K8RmtACurveSpeedControl") or
      self.op_params.get_bool("K8RmtAJunctionLaneChange") or
      self.op_params.get_bool("K8RmtAAutoOvertake") or
      self.rmta_phantom_brake_filter or
      self.op_params.get_bool("K8OvertakeAccelMargin") or
      self.op_params.get_bool("K8KeepRightLane1Return") or
      self.op_params.get_bool("K8LaneEndMergeAssist") or
      self.op_params.get_bool("K8RmtAStockLaneGuard") or
      self.k8_stock_navi_atc
    )

  def _update_k8_rmta_signals(self, cp, ret):
    """K8 HEV rmtA CAN-FD signal refinement (runs only when any rmtA toggle is ON)."""
    self.rmta_time_s += DT_CTRL
    now = self.rmta_time_s

    link_class = int(self.hda_info_4a3.get("LinkClass", 0)) if self.hda_info_4a3 is not None else 0
    fork_type = int(self.hda_info_4a3.get("Frwinfo", 0)) if self.hda_info_4a3 is not None else 0
    toll_raw = bool(int(self.hda_info_4a3.get("TollExist", 0)) != 0) if self.hda_info_4a3 is not None else False
    tunnel_raw = bool(int(self.hda_info_4a3.get("TunnelExist", 0)) != 0) if self.hda_info_4a3 is not None else False
    spd_4a3 = float(self.hda_info_4a3.get("SPEED_LIMIT", 0)) if self.hda_info_4a3 is not None else 0.0
    if spd_4a3 >= 255:
      spd_4a3 = 0.0

    if tunnel_raw:
      self.rmta_tunnel_hold_until = now + 3.5
    if toll_raw:
      self.rmta_toll_active = True
      self.rmta_toll_post_s = 0.0
      self.rmta_toll_post_dist_m = 0.0
      self.rmta_toll_hold_until = now + 15.0
    elif self.rmta_toll_active:
      self.rmta_toll_post_s += DT_CTRL
      self.rmta_toll_post_dist_m += max(0.0, float(ret.vEgo)) * DT_CTRL
      if self.rmta_toll_post_s >= 15.0 and self.rmta_toll_post_dist_m >= 300.0:
        self.rmta_toll_active = False

    gear_str = str(getattr(ret, "gearShifter", "drive"))
    if gear_str in ("reverse", "park", "unknown"):
      self.rmta_fork_target_odom_m = None
      self.rmta_fork_is_right_exit = False
      self.rmta_num_lanes = 0
      self.rmta_num_lanes_pending.clear()
    else:
      self.rmta_odometer_m += max(0.0, float(ret.vEgo)) * DT_CTRL
      if link_class == 0:
        self.rmta_num_lanes = 0
        self.rmta_num_lanes_pending.clear()

    if self.rmta_prev_link_class == 2 and link_class != 2:
      self.rmta_fork_confirmed_exit = False
      self.rmta_fork_is_right_exit = False
      self.rmta_post_fork_until = 0.0
      self.rmta_post_fork_end_odom_m = 0.0
    if self.rmta_prev_link_class == 2 and link_class in (1, 5):
      self.rmta_merge_stabilize_until = now + 6.0
    if link_class == 2:
      self.rmta_fork_pair_until = 0.0
      self.rmta_exit_stub_until = 0.0
      self.rmta_fork_target_odom_m = None
      self.rmta_fork_is_right_exit = False
    if self.rmta_prev_link_class == 1 and link_class == 5:
      self._rmta_lc1_to_5_zero_reset = True
    elif link_class != 5:
      self._rmta_lc1_to_5_zero_reset = False
    self.rmta_prev_link_class = link_class

    # Step 50 (4cea2d0): 0x4B4 ADASIS Position heartbeat (10Hz, path&31==8, offset!=8191)
    # 0x4B4가 살아 있으면 경로 활성(rmta_route_state==1)을 240s까지 안전하게 연장하고, 2.5s 침묵 시 즉시 해제
    dat_4b4 = cp.dat.get(0x4B4, b"")
    ts_4b4 = self._vehicle_navi_message_timestamp(cp, "NEW_MSG_4B4")
    if ts_4b4 > self.rmta_4b4_last_ts:
      self.rmta_4b4_last_ts = ts_4b4
      if len(dat_4b4) == 8 and dat_4b4 != b"\xff" * 8:
        bits_4b4 = int.from_bytes(dat_4b4, "little")
        off_4b4 = bits_4b4 & 0x1FFF
        path_4b4 = (bits_4b4 >> 13) & 0x3F
        if off_4b4 != 8191 and (path_4b4 & 31) == 8:
          self.rmta_4b4_last_alive_s = now
          self.rmta_4b4_seen = True

    # rmtA: 0x4B9 경로 상태 독립 추적 (VehicleNaviCanControl=1에서도 0xFF*8 패딩 무시)
    dat_4b9 = cp.dat.get(0x4B9, b"")
    ts_4b9 = self._vehicle_navi_message_timestamp(cp, "NEW_MSG_4B9")
    valid_4b9_raw = None
    valid_4b9_bytes = None
    if ts_4b9 > self.rmta_4b9_last_ts:
      self.rmta_4b9_last_ts = ts_4b9
      if len(dat_4b9) == 8 and dat_4b9 != b"\xff" * 8:
        valid_4b9_raw = int.from_bytes(dat_4b9, "little")
        valid_4b9_bytes = bytes(dat_4b9)
      elif "NEW_MSG_4B9" in getattr(cp, "vl_all", {}):
        batch_4b9 = cp.vl_all["NEW_MSG_4B9"]
        n_4b9 = len(batch_4b9.get("BYTE_1", ()))
        for idx in range(n_4b9 - 1, -1, -1):
          b_vals = [int(batch_4b9[f"BYTE_{i + 1}"][idx]) for i in range(8)]
          if any(v != 0xFF for v in b_vals):
            valid_4b9_bytes = bytes(b_vals)
            valid_4b9_raw = int.from_bytes(valid_4b9_bytes, "little")
            break
    if valid_4b9_raw is not None:
      self.rmta_fork_4b9_ts = now
      calc_route = (valid_4b9_raw >> 22) & 0x3
      if calc_route in (0, 1, 2, 3):
        self.rmta_route_state = 1 if calc_route == 1 else (0 if calc_route in (0, 3) else 2)
        self.rmta_route_state_ts = now
        if calc_route == 1:
          self.rmta_route_calc2_since = None
        elif calc_route == 2:
          # Step 59c: 5분 주기 내비 리프레시(실측 최대 4.56s) 동안 기존 분기 타겟 4.8s 유예 (신규 타겟 등록은 calc==1 전용)
          if self.rmta_route_calc2_since is None:
            self.rmta_route_calc2_since = now
          if (now - self.rmta_route_calc2_since) > 4.8:
            self.rmta_exit_stub_until = 0.0
            self.rmta_fork_target_odom_m = None
            self.rmta_fork_confirmed_exit = False
            self.rmta_fork_is_right_exit = False
        else:
          # 경로 취소(0/3): 0초 즉시 소거
          self.rmta_route_calc2_since = None
          self.rmta_exit_stub_until = 0.0
          self.rmta_fork_target_odom_m = None
          self.rmta_fork_confirmed_exit = False
          self.rmta_fork_is_right_exit = False
      if valid_4b9_bytes is not None:
        off_4b9_m = valid_4b9_raw & 0x1FFF
        fow_4b9 = valid_4b9_bytes[4] & 0x0F
        nl_4b9 = (valid_4b9_bytes[4] >> 4) & 0x0F
        # Step 59d: 0x4B9 현재 위치 편도 차로 수 추적 (정렬 오도미터 큐, 톨게이트 동결, nl==0 무시)
        if not toll_raw and 1 <= nl_4b9 <= 6 and gear_str not in ("reverse", "park", "unknown") and link_class != 0:
          if off_4b9_m <= 30 or (self.rmta_num_lanes == 0 and off_4b9_m <= 150):
            self.rmta_num_lanes = nl_4b9
          elif off_4b9_m <= 2500:
            tgt_nl_o = self.rmta_odometer_m + float(off_4b9_m)
            if not any(abs(x[0] - tgt_nl_o) <= 20.0 and x[1] == nl_4b9 for x in self.rmta_num_lanes_pending):
              self.rmta_num_lanes_pending.append((tgt_nl_o, nl_4b9))
              self.rmta_num_lanes_pending.sort(key=lambda x: x[0])
              if len(self.rmta_num_lanes_pending) > 24:
                self.rmta_num_lanes_pending = self.rmta_num_lanes_pending[:24]
        if self.rmta_route_state == 1 and 30 <= off_4b9_m <= 2500:
          self.rmta_4b9_fow_events.append((now, off_4b9_m, fow_4b9, self.rmta_odometer_m))
    elif self.rmta_route_state == 1:
      route_age = now - self.rmta_route_state_ts
      if self.rmta_4b4_seen:
        # 0x4B4 하트비트가 확인된 K8 실차: 하트비트 2.5s 단절 또는 240s 경과 시 경로 해제
        if (now - self.rmta_4b4_last_alive_s) > 2.5 or route_age > 240.0:
          self.rmta_route_state = 0
          self.rmta_exit_stub_until = 0.0
          self.rmta_fork_target_odom_m = None
          self.rmta_fork_confirmed_exit = False
          self.rmta_fork_is_right_exit = False
      elif route_age > 90.0:
        self.rmta_route_state = 0
        self.rmta_exit_stub_until = 0.0
        self.rmta_fork_target_odom_m = None
        self.rmta_fork_confirmed_exit = False
        self.rmta_fork_is_right_exit = False

    route_grace_active = (
      self.rmta_route_state == 1
      or (self.rmta_route_state == 2 and self.rmta_route_calc2_since is not None and (now - self.rmta_route_calc2_since) <= 4.8)
    )
    countdown_rem_m = (self.rmta_fork_target_odom_m - self.rmta_odometer_m) if self.rmta_fork_target_odom_m is not None else None
    countdown_lock = (
      countdown_rem_m is not None
      and -25.0 <= countdown_rem_m <= 350.0
      and route_grace_active
      and link_class in (1, 5)
    )

    dat_4bf = cp.dat.get(0x4BF, b"")
    ts_4bf = self._vehicle_navi_message_timestamp(cp, "NEW_MSG_4BF")
    if ts_4bf > self.rmta_4bf_last_ts:
      self.rmta_4bf_last_ts = ts_4bf
      if len(dat_4bf) == 8 and dat_4bf != b"\xff" * 8:
        self.rmta_fork_4bf_ts = now
        raw_b3 = dat_4bf[3]
        exit_latched = ((now < self.rmta_exit_stub_until and fork_type == 2) or countdown_lock) and self.rmta_stub_branch_type == 0x49
        if raw_b3 in (0x49, 0xA9):
          bits_4bf = int.from_bytes(dat_4bf, "little")
          off_4bf_m = bits_4bf & 0x1FFF
          ang_s8 = dat_4bf[5] if dat_4bf[5] < 128 else (dat_4bf[5] - 256)
          fow_4bf = dat_4bf[6] & 0x0F
          self.rmta_4bf_fow_events.append((now, off_4bf_m, ang_s8, fow_4bf, self.rmta_odometer_m, raw_b3))
          # Step 59 (F34 + 2km FOW=5 통합): 0xA9(bit7=1)=활성 내비 경로, 0x49(bit7=0)=미진입 대안 분기
          # 기존 0x49 단독 매칭(오탐 원인) 완전 폐기 -> LC=1 4/4 적중 & 156km 오탐 0건
          slip_road_match = (raw_b3 == 0xA9 and ang_s8 >= 5) and (
            (fow_4bf == 3) or any(
              (now - ev_t) <= 15.0 and ev_fow == 3 and abs((ev_o + ev_off) - (self.rmta_odometer_m + float(off_4bf_m))) <= 20.0
              for ev_t, ev_off, ev_fow, ev_o in self.rmta_4b9_fow_events
            )
          )
          stub_route_bit3 = (dat_4bf[4] & 0x08) != 0
          hwy_exit_target = None
          hwy_exit_right = False
          if self.rmta_route_state == 1 and stub_route_bit3 and link_class == 1 and 50 <= off_4bf_m <= 2500:
            cur_abs_m = self.rmta_odometer_m + float(off_4bf_m)
            # 1) 활성 경로 SlipRoad(0xA9 & fow=5, ang>=0): 고속도로 4/4 전수 포착 (직진 통과 0xA9 fow=2 완벽 분리)
            if raw_b3 == 0xA9 and fow_4bf == 5 and ang_s8 >= 0:
              hwy_exit_target = cur_abs_m
              hwy_exit_right = (ang_s8 >= 5)
            # 2) F34 양방향 0xA9(ang>=5) + 0x49(|ang|<=8) 페어링 보조 확인
            if hwy_exit_target is None and raw_b3 == 0xA9 and ang_s8 >= 5:
              if any((now - ev_t) <= 1.5 and ev_b3 == 0x49 and abs(ev_ang) <= 8 and abs((ev_o + ev_off) - cur_abs_m) <= 25.0
                     for ev_t, ev_off, ev_ang, _, ev_o, ev_b3 in self.rmta_4bf_fow_events):
                hwy_exit_target = cur_abs_m
                hwy_exit_right = True
            elif hwy_exit_target is None and raw_b3 == 0x49 and abs(ang_s8) <= 8:
              for ev_t, ev_off, ev_ang, _, ev_o, ev_b3 in reversed(self.rmta_4bf_fow_events):
                if (now - ev_t) <= 1.5 and ev_b3 == 0xA9 and ev_ang >= 5 and 50 <= ev_off <= 2500 and abs((ev_o + ev_off) - cur_abs_m) <= 25.0:
                  hwy_exit_target = ev_o + float(ev_off)
                  hwy_exit_right = True
                  break
          confirmed_target = None
          confirmed_right = False
          if self.rmta_route_state == 1 and stub_route_bit3 and slip_road_match and 50 <= off_4bf_m <= 2500 and link_class in (1, 5):
            confirmed_target = self.rmta_odometer_m + float(off_4bf_m)
            confirmed_right = True
          elif hwy_exit_target is not None:
            confirmed_target = hwy_exit_target
            confirmed_right = hwy_exit_right
          if confirmed_target is not None:
            # 2중 송출(nl=1 -> 20~30s 뒤 nl=2) 시 더 먼 타겟(+50m 초과)으로 덮어쓰기 금지
            if self.rmta_fork_target_odom_m is None or confirmed_target <= self.rmta_fork_target_odom_m + 50.0:
              self.rmta_fork_target_odom_m = confirmed_target
              self.rmta_fork_confirmed_exit = True
              if confirmed_right:
                self.rmta_fork_is_right_exit = True
            elif confirmed_right and abs(confirmed_target - self.rmta_fork_target_odom_m) <= 120.0:
              self.rmta_fork_is_right_exit = True
            if confirmed_right:
              self.rmta_stub_branch_type = 0x49
              self.rmta_exit_stub_until = now + 8.0
          elif not exit_latched:
            self.rmta_stub_branch_type = 0x48
        elif raw_b3 == 0x01:
          off_01_m = int.from_bytes(dat_4bf, "little") & 0x1FFF
          if link_class in (1, 2, 5) and (0 < off_01_m <= 500):
            self.rmta_merge_stub_until = now + 6.0
            if not exit_latched:
              self.rmta_stub_branch_type = 0x01
        elif not exit_latched:
          self.rmta_stub_branch_type = raw_b3

    # Step 59: 1,500m 분기 전 추월 잠금 + 350m 우측 분기 진출/감속 카운트다운 (-25m 미만 자동 해제)
    fork_countdown_active = False
    fork_near_active = False
    fork_ot_lock_active = False
    if self.rmta_fork_target_odom_m is not None:
      rem_m = self.rmta_fork_target_odom_m - self.rmta_odometer_m
      if rem_m < -25.0 or (not route_grace_active) or link_class not in (1, 5):
        self.rmta_fork_target_odom_m = None
        self.rmta_fork_is_right_exit = False
      else:
        fork_ot_lock_lim_m = 2000.0 if (self.rmta_multilane_ot_filter and self.rmta_num_lanes >= 4) else 1500.0
        if -25.0 <= rem_m <= fork_ot_lock_lim_m:
          fork_ot_lock_active = True
        if -25.0 <= rem_m <= 350.0 and self.rmta_fork_is_right_exit:
          fork_countdown_active = True
          fork_near_active = (rem_m <= 100.0)
          self.rmta_stub_branch_type = 0x49

    # Step 56c: 확정 분기 종료 후 14s/250m 램프 속도 홀드는 국도 진출(LinkClass=5) 및 램프(LinkClass=2)로 한정
    # (고속도로 본선 JC 직결 LinkClass=1 유지 시 불필요한 68 km/h 저속 고착 방지)
    if link_class == 2 and self.rmta_fork_confirmed_exit:
      self.rmta_post_fork_until = max(self.rmta_post_fork_until, now + 14.0)
      self.rmta_post_fork_end_odom_m = max(self.rmta_post_fork_end_odom_m, self.rmta_odometer_m + 250.0)
    elif self.rmta_prev_fork_cd and not fork_countdown_active and self.rmta_fork_confirmed_exit:
      if link_class in (2, 5):
        self.rmta_post_fork_until = now + 14.0
        self.rmta_post_fork_end_odom_m = self.rmta_odometer_m + 250.0
      self.rmta_fork_confirmed_exit = False
    self.rmta_prev_fork_cd = bool(fork_countdown_active)
    if link_class not in (2, 5) or bool(ret.gasPressed):
      self.rmta_post_fork_until = 0.0
      self.rmta_post_fork_end_odom_m = 0.0
    post_fork_ramp_hold = (now < self.rmta_post_fork_until and self.rmta_odometer_m < self.rmta_post_fork_end_odom_m)

    if link_class != 2 and abs(self.rmta_fork_4b9_ts - self.rmta_fork_4bf_ts) <= 1.2 and (now - max(self.rmta_fork_4b9_ts, self.rmta_fork_4bf_ts)) <= 1.2:
      self.rmta_fork_pair_until = now + 6.0
    if now < self.rmta_exit_stub_until and fork_type == 2 and link_class in (1, 5):
      self.rmta_fork_pair_until = max(self.rmta_fork_pair_until, min(self.rmta_exit_stub_until, now + 2.0))

    # rmtA: 순정 지도(0x4A3) 최우선; 0x4A3==0 구간에서는 0x1FA 확정값(b14==b26>0)만 보조 채택 (b26==0 오인식·폴백 100% 차단)
    dat_1fa = cp.dat.get(0x1FA, b"")
    spd_1fa_confirmed = 0.0
    if len(dat_1fa) >= 27:
      raw_b14 = float(dat_1fa[14])
      raw_b26 = float(dat_1fa[26])
      if 0 < raw_b14 < 255 and raw_b14 == raw_b26:
        spd_1fa_confirmed = raw_b14
    raw_eff = spd_4a3 if spd_4a3 > 0 else spd_1fa_confirmed
    v_ego_kph_rmta = float(ret.vEgo) * CV.MS_TO_KPH

    if self.rmta_phantom_brake_filter and link_class in (1, 5) and self.rmta_eff_speed_limit_kph > 0 and raw_eff > 0 and (self.rmta_eff_speed_limit_kph - raw_eff) >= 30.0:
      # Step 56: 0x4A3==0 본선 정속(>=70km/h) 중 0x1FA<=50 IC 램프 오인식(seg 15 20.95s) 차단: 감속 동반(<65) 아니면 22s 요구
      if spd_4a3 <= 0.0 and raw_eff <= 50.0 and v_ego_kph_rmta >= 70.0:
        drop_confirm_s = 22.0
      elif spd_4a3 <= 0.0 and raw_eff <= 50.0 and v_ego_kph_rmta >= 65.0:
        drop_confirm_s = 12.0
      else:
        drop_confirm_s = 2.5
      if self.rmta_drop_since is None or abs(self.rmta_drop_pending_kph - raw_eff) > 1.0:
        self.rmta_drop_pending_kph = raw_eff
        self.rmta_drop_since = now
      if (now - self.rmta_drop_since) >= drop_confirm_s:
        self.rmta_eff_speed_limit_kph = raw_eff
        self.rmta_drop_since = None
    else:
      self.rmta_drop_since = None
      if raw_eff > 0:
        self.rmta_eff_speed_limit_kph = raw_eff
        if link_class in (1, 5) and raw_eff >= 70.0:
          self.rmta_prev_good_limit_kph = raw_eff
        self.rmta_zero_limit_since = None
        self.rmta_1fa_unconfirmed_since = None
        self._rmta_lc1_to_5_zero_reset = False
      elif link_class in (1, 5) and self.rmta_eff_speed_limit_kph > 0 and not self._rmta_lc1_to_5_zero_reset:
        # Step 56: seg 15~18 eLim<=50 고착 방어 — 0x4A3==0 + 0x1FA 미확정 + v>=68 km/h 본선 순항이 12s 지속되면 오인식 해제
        if self.rmta_eff_speed_limit_kph <= 50.0 and v_ego_kph_rmta >= 68.0:
          if self.rmta_1fa_unconfirmed_since is None:
            self.rmta_1fa_unconfirmed_since = now
          elif (now - self.rmta_1fa_unconfirmed_since) >= 12.0:
            self.rmta_eff_speed_limit_kph = self.rmta_prev_good_limit_kph if self.rmta_prev_good_limit_kph >= 70.0 else 0.0
            self.rmta_1fa_unconfirmed_since = None
        else:
          self.rmta_1fa_unconfirmed_since = None
        self.rmta_zero_limit_since = None
      else:
        self.rmta_1fa_unconfirmed_since = None
        if self.rmta_zero_limit_since is None:
          self.rmta_zero_limit_since = now
        elif (now - self.rmta_zero_limit_since) >= 3.0 or link_class == 0:
          self.rmta_eff_speed_limit_kph = 0.0
          if link_class not in (1, 5):
            self.rmta_prev_good_limit_kph = 0.0
          self._rmta_lc1_to_5_zero_reset = False

    ret.rmtaLinkClass = link_class
    ret.rmtaForkType = fork_type
    ret.rmtaNaviToll = bool(self.rmta_toll_active or (now < self.rmta_toll_hold_until))
    ret.rmtaTunnelHold = now < self.rmta_tunnel_hold_until
    ret.rmtaForkPairActive = (now < self.rmta_fork_pair_until) or (now < self.rmta_merge_stub_until)
    ret.rmtaStubBranchType = self.rmta_stub_branch_type
    ret.rmtaMergeStabilizing = now < self.rmta_merge_stabilize_until
    ret.rmtaEffectiveSpeedLimit = float(self.rmta_eff_speed_limit_kph)
    ret.rmtaForkCountdownActive = bool(fork_countdown_active)
    ret.rmtaForkNearActive = bool(fork_near_active)
    ret.rmtaPostForkRampHold = bool(post_fork_ramp_hold)
    if self.rmta_num_lanes_pending:
      nl_keep = []
      for tgt_o, nl_v in self.rmta_num_lanes_pending:
        if tgt_o <= self.rmta_odometer_m + 10.0:
          if not toll_raw and (self.rmta_odometer_m - tgt_o) <= 80.0 and link_class in (1, 2, 5):
            self.rmta_num_lanes = nl_v
        else:
          nl_keep.append((tgt_o, nl_v))
      self.rmta_num_lanes_pending = nl_keep
    ret.rmtaForkOvertakeLock = bool(fork_ot_lock_active)
    ret.rmtaNumLanes = int(self.rmta_num_lanes if link_class in (1, 5) else 0)
    self._update_k8_stock_navi_can(cp, ret, now, link_class, toll_raw, route_grace_active)

  def _sn_clear_all(self):
    self.sn_turns.clear()
    self.sn_sub_exits.clear()
    self.sn_last_mpp_stub = None
    self.sn_ramp_limits.clear()
    self.sn_ramp_curves.clear()
    self.sn_active_path_idx = 0

  def _sn_fow_before(self, target):
    fow = self.sn_current_fow
    for d, f, _, _ in self.sn_fow_horizon:
      if d < target - 20.0:
        fow = f
      else:
        break
    return fow

  def _sn_upsert_fow(self, target, fow, lanes, spd_lim=0.0):
    if fow <= 0:
      return
    self.sn_fow_horizon = [x for x in self.sn_fow_horizon if abs(x[0] - target) > 15.0]
    self.sn_fow_horizon.append((target, fow, lanes, spd_lim))
    self.sn_fow_horizon.sort(key=lambda x: x[0])
    behind = [i for i, x in enumerate(self.sn_fow_horizon) if x[0] <= self.rmta_odometer_m]
    if len(behind) > 1:
      self.sn_fow_horizon = self.sn_fow_horizon[behind[-1]:]
    if self.sn_fow_horizon and self.sn_fow_horizon[0][0] <= self.rmta_odometer_m:
      self.sn_current_fow = self.sn_fow_horizon[0][1]
      if self.sn_fow_horizon[0][3] > 0.0:
        self.sn_seg_speed_limit = self.sn_fow_horizon[0][3]

  def _sn_add_turn(self, target, turn_info, angle, fow, lanes, is_hw_exit=False):
    # Pure-CAN input filter #2b (navi_turn.py): compound U-turn within 60m (|ang1+ang2| > 135 deg) -> invalidate both
    for idx, item in enumerate(self.sn_turns):
      if abs(item["target"] - target) <= 60.0 and ((item["turn_info"] in (1, 3)) == (turn_info in (1, 3))):
        if abs(item["angle"] + float(angle)) > 135.0:
          self.sn_turns.pop(idx)
          return
    # Direction-aware dedup_m (Golgory v6.3 + K8 spec): 120m gentle fork / 50m sharp turn
    dedup_m = 120.0 if (turn_info in (3, 4) and abs(angle) < 60.0) else 50.0
    for item in self.sn_turns:
      if abs(item["target"] - target) <= dedup_m and ((item["turn_info"] in (1, 3)) == (turn_info in (1, 3))):
        item.update(
          target=min(item["target"], target) if turn_info in (3, 4) else target,
          angle=float(angle), fow=int(fow), lanes=int(lanes),
          is_hw_exit=bool(item["is_hw_exit"] or is_hw_exit),
        )
        if not item["is_hw_exit"] and abs(angle) >= 35.0:
          item["turn_info"] = 1 if angle < 0 else 2
        return
    self.sn_turns.append({
      "target": float(target),
      "turn_info": int(turn_info),
      "angle": float(angle),
      "fow": int(fow),
      "lanes": int(lanes),
      "is_hw_exit": bool(is_hw_exit),
    })
    self.sn_turns.sort(key=lambda x: x["target"])
    del self.sn_turns[16:]

  def _sn_classify_mpp_stub(self, target, angle, fow, lanes, link_class):
    # [Step 61b / v7.1] Block roundabout (FOW=9) stubs from registering as city/fork turns
    if fow == 9:
      return
    pf = self._sn_fow_before(target)
    comp_sub = next((s for s in self.sn_sub_exits if abs(s["target"] - target) <= 30.0 and s["btype"] == 0x49), None)
    # Rule 1: Highway mainline -> IC/JC ramp (evaluated before city turn so steep IC exits work with CityTurn=0)
    if fow in (3, 5, 7) and (pf == 2 or link_class == 1):
      side_ang = (angle - comp_sub["angle"]) if (comp_sub is not None and abs(angle) < 5.0) else angle
      if abs(side_ang) >= 5.0:
        self._sn_add_turn(target, 3 if side_ang < 0 else 4, angle, fow, lanes, is_hw_exit=True)
      return
    # Rule 2: Inner IC/JC diverging Y-fork
    if fow in (3, 5, 7) and comp_sub is not None and (angle * comp_sub["angle"] < 0.0) and abs(angle - comp_sub["angle"]) >= 20.0:
      side_ang = angle - comp_sub["angle"]
      self._sn_add_turn(target, 3 if side_ang < 0 else 4, angle, fow, lanes, is_hw_exit=True)
      return
    # Rule 3: City / arterial intersection turn (>=35 deg, K8 LinkClass=1 guard)
    if abs(angle) >= 35.0:
      if self.k8_stock_navi_city_turn and link_class != 1:
        self._sn_add_turn(target, 1 if angle < 0 else 2, angle, fow, lanes, is_hw_exit=False)
      return
    # Rule 4: Arterial fork or ramp-exit merge
    if self.k8_stock_navi_city_turn and ((abs(angle) >= 28.0 and link_class == 5) or (abs(angle) >= 20.0 and pf in (3, 5) and fow != pf)):
      self._sn_add_turn(target, 3 if angle < 0 else 4, angle, fow, lanes, is_hw_exit=(pf in (2, 3, 5)))

  def _sn_extract_byte_frames(self, cp, msg_name, addr):
    frames = []
    vl_all = getattr(cp, "vl_all", {})
    if msg_name in vl_all and isinstance(vl_all[msg_name], dict):
      batch = vl_all[msg_name]
      sig_names = tuple(
        "STUB_BRANCH_TYPE" if (msg_name == "NEW_MSG_4BF" and i == 3) else f"BYTE_{i + 1}"
        for i in range(8)
      )
      if all(k in batch for k in sig_names):
        n = min(len(batch[k]) for k in sig_names)
        if n > 0:
          for idx in range(n):
            b_vals = [int(batch[sig_names[i]][idx]) for i in range(8)]
            if any(v != 0xFF for v in b_vals):
              frames.append(bytes(b_vals))
          return frames
    raw_dat = cp.dat.get(addr, b"")
    if len(raw_dat) == 8 and raw_dat != b"\xff" * 8:
      frames.append(bytes(raw_dat))
    return frames

  def _update_k8_stock_navi_can(self, cp, ret, now, link_class, toll_raw, route_grace_active):
    ret.k8StockNaviTurnInfo = -1
    ret.k8StockNaviTurnDist = 0.0
    ret.k8StockNaviTurnAngle = 0.0
    ret.k8StockNaviTurnNextInfo = -1
    ret.k8StockNaviTurnNextDist = 0.0
    ret.k8StockNaviTurnNextLanes = 0
    ret.k8StockNaviRampCapKph = 0.0
    ret.k8StockNaviOvertakeLock = False
    ret.k8StockNaviRouteActive = False
    if not self.k8_stock_navi_atc:
      if self.sn_turns or self.sn_ramp_limits or self.sn_ramp_curves:
        self._sn_clear_all()
      return

    if not route_grace_active:
      if self.sn_turns or self.sn_ramp_limits or self.sn_ramp_curves:
        self._sn_clear_all()
      return

    # [Step 61b / v7.1] 0x4B4 & 0x4A3 liveness guard (POS_OFFSET=8191 or >10s stale -> clear)
    ts_4b4 = self._vehicle_navi_message_timestamp(cp, "NEW_MSG_4B4")
    if ts_4b4 > self.sn_4b4_last_ts:
      self.sn_4b4_last_ts = ts_4b4
      self.sn_4b4_last_rx_t = now
    vl_4b4 = cp.vl.get("NEW_MSG_4B4")
    if vl_4b4 is not None and ts_4b4 > 0 and int(vl_4b4.get("POS_OFFSET", 0)) == 8191:
      if self.sn_turns or self.sn_ramp_limits or self.sn_ramp_curves:
        self._sn_clear_all()
      return
    if self.sn_4b4_last_rx_t > 0.0 and (now - self.sn_4b4_last_rx_t) > 10.0:
      if self.sn_turns or self.sn_ramp_limits or self.sn_ramp_curves:
        self._sn_clear_all()
      return
    ts_4a3 = self._vehicle_navi_message_timestamp(cp, "HDA_INFO_4A3")
    if ts_4a3 > self.sn_4a3_last_ts:
      self.sn_4a3_last_ts = ts_4a3
      self.sn_4a3_last_rx_t = now
    if self.sn_4a3_last_rx_t > 0.0 and (now - self.sn_4a3_last_rx_t) > 10.0:
      if self.sn_turns or self.sn_ramp_limits or self.sn_ramp_curves:
        self._sn_clear_all()
      return

    ret.k8StockNaviRouteActive = True
    odom = self.rmta_odometer_m

    # 1) Same-tick 0x4B9 -> 0x4BF strict order: parse 0x4B9 FOW/lanes/speed + PATH_INDEX sync first
    ts_4b9 = self._vehicle_navi_message_timestamp(cp, "NEW_MSG_4B9")
    if ts_4b9 > self.sn_4b9_last_ts:
      self.sn_4b9_last_ts = ts_4b9
      for fb in self._sn_extract_byte_frames(cp, "NEW_MSG_4B9", 0x4B9):
        raw = int.from_bytes(fb, "little")
        off = raw & 0x1FFF
        pidx_4b9 = (raw >> 13) & 0x3F
        calc = (raw >> 22) & 0x3
        spc = (raw >> 27) & 0x1F
        spd_lim = (spc - 1) * 5.0 if 1 < spc <= 31 else 0.0
        fow = fb[4] & 0x0F
        lanes = (fb[4] >> 4) & 0x0F
        if calc == 1 and 1 <= pidx_4b9 <= 62:
          if self.sn_active_path_idx > 0 and pidx_4b9 != self.sn_active_path_idx:
            self._sn_clear_all()
          self.sn_active_path_idx = pidx_4b9
        if calc in (0, 1) and off <= 2500:
          self._sn_upsert_fow(odom + float(off), fow, lanes, spd_lim)

    # 2) Parse 0x4BF stub bursts (new turn registration only when rmta_route_state == 1)
    ts_4bf = self._vehicle_navi_message_timestamp(cp, "NEW_MSG_4BF")
    if ts_4bf > self.sn_4bf_last_ts:
      self.sn_4bf_last_ts = ts_4bf
      for fb in self._sn_extract_byte_frames(cp, "NEW_MSG_4BF", 0x4BF):
        raw = int.from_bytes(fb, "little")
        off = raw & 0x1FFF
        pidx = (raw >> 13) & 0x3F
        spf = (raw >> 21) & 0x7
        btype = fb[3]
        rattr = fb[4]
        ang = float(fb[5] if fb[5] < 128 else (fb[5] - 256)) * 1.40625
        fow = fb[6] & 0x0F
        lanes = (fb[6] >> 4) & 0x0F
        if not (0 <= off <= 2500) or pidx in (0, 63):
          continue
        tgt = odom + float(off)
        if spf == 1 and btype in (0x49, 0x01):
          if not any(abs(s["target"] - tgt) <= 10.0 and s["btype"] == btype for s in self.sn_sub_exits):
            self.sn_sub_exits.append({"target": tgt, "angle": ang, "fow": fow, "btype": btype})
            del self.sn_sub_exits[:-64]
          if self.sn_last_mpp_stub is not None and abs(self.sn_last_mpp_stub["target"] - tgt) <= 30.0:
            m = self.sn_last_mpp_stub
            if m["calc_bit"] and self.rmta_route_state == 1:
              self._sn_classify_mpp_stub(m["target"], m["angle"], m["fow"], m["lanes"], link_class)
        elif spf == 0 and btype == 0xA9:
          if self.sn_active_path_idx > 0 and pidx != self.sn_active_path_idx:
            continue
          calc_bit = bool(rattr & 0x08)
          # Pure-CAN input filter #2a: ignore >135 deg single U-turn stub
          if abs(ang) > 135.0:
            continue
          self.sn_last_mpp_stub = {"target": tgt, "angle": ang, "fow": fow, "lanes": lanes, "calc_bit": calc_bit}
          if not calc_bit:
            self.sn_turns = [t for t in self.sn_turns if abs(t["target"] - tgt) > 30.0]
          elif self.rmta_route_state == 1:
            self._sn_classify_mpp_stub(tgt, ang, fow, lanes, link_class)
          self._sn_upsert_fow(tgt, fow, lanes)

    # 3) Parse 0x4C1 (pidx=9 ramp speed limit 30..90 kph) & 0x4DC (pidx=9 ramp curvature)
    if self.k8_stock_navi_ramp_ctrl:
      ts_4c1 = self._vehicle_navi_message_timestamp(cp, "NEW_MSG_4C1")
      if ts_4c1 > self.sn_4c1_last_ts:
        self.sn_4c1_last_ts = ts_4c1
        for fb in self._sn_extract_byte_frames(cp, "NEW_MSG_4C1", 0x4C1):
          raw = int.from_bytes(fb, "little")
          off = raw & 0x1FFF
          pidx = (raw >> 13) & 0x3F
          spc = (raw >> 27) & 0x1F
          spd = (spc - 1) * 5.0 if 1 < spc <= 31 else 0.0
          if pidx == 9 and 0 <= off <= 2500 and 30.0 <= spd <= 90.0:
            tgt = odom + float(off)
            self.sn_ramp_limits = [x for x in self.sn_ramp_limits if abs(x[0] - tgt) > 15.0]
            self.sn_ramp_limits.append((tgt, spd))
            self.sn_ramp_limits.sort(key=lambda x: x[0])
            del self.sn_ramp_limits[32:]
      ts_4dc = self._vehicle_navi_message_timestamp(cp, "NEW_MSG_4DC")
      if ts_4dc > self.sn_4dc_last_ts:
        self.sn_4dc_last_ts = ts_4dc
        for fb in self._sn_extract_byte_frames(cp, "NEW_MSG_4DC", 0x4DC):
          raw = int.from_bytes(fb, "little")
          off = raw & 0x1FFF
          pidx = (raw >> 13) & 0x3F
          ptype = (raw >> 53) & 0x1F
          val = (raw >> 33) & 0x3FF
          if pidx == 9 and ptype == 1 and 0 <= off <= 2500 and 0 < val < 1023:
            radius = 3.8 * abs(val - 511)
            if 25.0 <= radius <= 360.0:
              tgt = odom + float(off)
              c_spd = max(30.0, min(90.0, math.sqrt(1.90 * radius) * 3.6))
              self.sn_ramp_curves = [x for x in self.sn_ramp_curves if abs(x[0] - tgt) > 10.0]
              self.sn_ramp_curves.append((tgt, c_spd))
              self.sn_ramp_curves.sort(key=lambda x: x[0])
              del self.sn_ramp_curves[64:]

    # 4) Prune passed entries
    self.sn_turns = [
      t for t in self.sn_turns
      if t["target"] >= odom - (35.0 if t["turn_info"] in (1, 2) else 5.0)
    ]
    self.sn_sub_exits = [s for s in self.sn_sub_exits if s["target"] >= odom - 30.0]
    self.sn_ramp_limits = [x for x in self.sn_ramp_limits if x[0] >= odom - 40.0]
    self.sn_ramp_curves = [x for x in self.sn_ramp_curves if x[0] >= odom - 40.0]

    # 5) Emit primary & secondary turns + overtake lock + active-exit-gated ramp cap
    hw_exit_armed = False
    if self.sn_turns:
      t0 = self.sn_turns[0]
      ti0 = int(t0["turn_info"])
      rem0 = t0["target"] - odom - self.k8_stock_navi_dist_offset
      ret.k8StockNaviTurnInfo = ti0
      ret.k8StockNaviTurnDist = float(max(-34.5, rem0)) if ti0 in (1, 2) else float(max(0.0, rem0))
      ret.k8StockNaviTurnAngle = float(t0["angle"])
      ret.k8StockNaviTurnNextLanes = int(t0["lanes"])
      if len(self.sn_turns) > 1:
        t1 = self.sn_turns[1]
        ret.k8StockNaviTurnNextInfo = int(t1["turn_info"])
        ret.k8StockNaviTurnNextDist = float(max(0.0, t1["target"] - odom - self.k8_stock_navi_dist_offset))

      nl_now = int(self.rmta_num_lanes)
      if t0["is_hw_exit"] or link_class == 1:
        lock_lim = 2000.0 if nl_now >= 4 else 1500.0
      else:
        lock_lim = 800.0 if nl_now >= 3 else 700.0
      if -35.0 <= rem0 <= lock_lim:
        ret.k8StockNaviOvertakeLock = True
      if t0["is_hw_exit"] and -25.0 <= rem0 <= 600.0:
        hw_exit_armed = True

    if self.k8_stock_navi_ramp_ctrl and (hw_exit_armed or link_class == 2) and not toll_raw:
      caps = []
      for tgt, spd_kph in (*self.sn_ramp_limits, *self.sn_ramp_curves):
        rem = tgt - odom
        if -25.0 <= rem <= 600.0:
          v_tgt = spd_kph / 3.6
          d_brk = max(0.0, rem - 1.5 * v_tgt)
          cap_kph = 3.6 * math.sqrt(v_tgt * v_tgt + 2.0 * 0.95 * d_brk)
          caps.append(cap_kph)
      if caps:
        min_cap = min(caps)
        if min_cap < 250.0:
          ret.k8StockNaviRampCapKph = float(min_cap)

  def _update_k8_stock_lane_1b5(self, cp, ret):
    """Step 50 (676b7b4+5629910): Decode K8 PE CCNC_0x1B5 (Bus 0, 20Hz) stock camera lane geometry.
    Always runs on K8 regardless of rmtA toggles so ClampSteerCorrector gets 0m+10m protection."""
    vl_1b5 = cp.vl.get("CCNC_0x1B5")
    if not vl_1b5:
      return
    ts_1b5 = self._vehicle_navi_message_timestamp(cp, "CCNC_0x1B5")
    now_ns = int(getattr(cp, "_last_update_nanos", 0) or 0)
    if ts_1b5 <= 0:
      return
    counter = int(vl_1b5.get("COUNTER", -1))
    if counter != self.rmta_1b5_last_counter:
      self.rmta_1b5_last_counter = counter
      self.rmta_1b5_rx_ns = ts_1b5
    if self.rmta_1b5_rx_ns <= 0:
      return
    if now_ns > 0 and not (0 <= now_ns - self.rmta_1b5_rx_ns <= 150_000_000):
      return
    sat_p = 511.0 * 0.0039625
    sat_h = 511.0 * 0.000976563
    sat_c = 32767.0 * 1e-6
    ret.rmtaStockLaneMonoTime = int(self.rmta_1b5_rx_ns)
    lq = int(vl_1b5.get("LEFT_QUAL", 0))
    lldw = int(vl_1b5.get("LEFT_LDW", 0))
    lp = float(vl_1b5.get("LEFT_POSITION", 0.0))
    lh = float(vl_1b5.get("LEFT_HEADING", 0.0))
    lc = float(vl_1b5.get("LEFT_CURVATURE", 0.0))
    ret.rmtaStockLeftQual = max(0, min(7, lq))
    ret.rmtaStockLeftLdw = max(0, min(3, lldw))
    ret.rmtaStockLeftSaturated = bool(lq in (2, 3) and math.isfinite(lp) and lp <= -1.98)
    if lq in (2, 3) and math.isfinite(lp) and -sat_p < lp < 0.0:
      ret.rmtaStockLeftValid = True
      ret.rmtaStockLeftPositionM = lp
      if math.isfinite(lh) and math.isfinite(lc) and abs(lh) < sat_h and abs(lc) < sat_c:
        ret.rmtaStockLeftShapeValid = True
        ret.rmtaStockLeftHeadingRad = lh
        ret.rmtaStockLeftCurvatureInvM = lc
    rq = int(vl_1b5.get("RIGHT_QUAL", 0))
    rldw = int(vl_1b5.get("RIGHT_LDW", 0))
    rp = float(vl_1b5.get("RIGHT_POSITION", 0.0))
    rh = float(vl_1b5.get("RIGHT_HEADING", 0.0))
    rc = float(vl_1b5.get("RIGHT_CURVATURE", 0.0))
    ret.rmtaStockRightQual = max(0, min(7, rq))
    ret.rmtaStockRightLdw = max(0, min(3, rldw))
    ret.rmtaStockRightSaturated = bool(rq in (2, 3) and math.isfinite(rp) and rp >= 1.98)
    if rq in (2, 3) and math.isfinite(rp) and 0.0 < rp < sat_p:
      ret.rmtaStockRightValid = True
      ret.rmtaStockRightPositionM = rp
      if math.isfinite(rh) and math.isfinite(rc) and abs(rh) < sat_h and abs(rc) < sat_c:
        ret.rmtaStockRightShapeValid = True
        ret.rmtaStockRightHeadingRad = rh
        ret.rmtaStockRightCurvatureInvM = rc

  def update_canfd(self, can_parsers) -> structs.CarState:
    cp = can_parsers[Bus.pt]
    cp_cam = can_parsers[Bus.cam]
    cp_alt = can_parsers[Bus.alt] if Bus.alt in can_parsers else None
    if self.aprk_enabled:
      self._update_aprk(cp, cp_alt)

    ret = structs.CarState()
    ret.steeringTouch = self.steering_touch.update(cp)

    if self.CP.extFlags & HyundaiExtFlags.EV_MODE_STATUS_230:
      ret.evModeActive, ret.evModeValid = _get_ev_mode_state(cp)

    self.is_metric = cp.vl["CRUISE_BUTTONS_ALT"]["DISTANCE_UNIT"] != 1
    speed_factor = CV.KPH_TO_MS if self.is_metric else CV.MPH_TO_MS

    if self.CP.flags & (HyundaiFlags.EV | HyundaiFlags.HYBRID):
      offset = 255. if self.CP.flags & HyundaiFlags.EV else 1023.
      ret.gas = cp.vl[self.accelerator_msg_canfd]["ACCELERATOR_PEDAL"] / offset if not self.use_accelerator else 0 if self.accelerator is None else self.accelerator["ACCELERATOR_PEDAL"] / offset
      ret.gasPressed = ret.gas > 1e-5
    else:
      ret.gasPressed = bool(cp.vl[self.accelerator_msg_canfd]["ACCELERATOR_PEDAL_PRESSED"]) if not self.use_accelerator else False if self.accelerator is None else bool(self.accelerator["ACCELERATOR_PEDAL_PRESSED"])

    ret.brakePressed = cp.vl["TCS"]["DriverBraking"] == 1
    ret.parkingBrake = is_canfd_parking_brake_active(cp.vl["TCS"]["ESC_PrkBrkActvSta"])
    #print(cp.vl["TCS"], cp.vl_all["TCS"]["DriverBraking"][-10:])

    if self.doors_seatbelts is not None:
      ret.doorOpen = self.doors_seatbelts["DRIVER_DOOR"] == 1
      ret.seatbeltUnlatched = self.doors_seatbelts["DRIVER_SEATBELT"] == 0

    gear = cp.vl[self.gear_msg_canfd]["GEAR"] if not self.use_accelerator else 0 if self.accelerator is None else self.accelerator["GEAR"]
    ret.gearShifter = self.parse_gear_shifter(self.shifter_values.get(gear))

    if self.TPMS:
      tpms_unit = cp.vl["TPMS"]["UNIT"] * 0.725 if int(cp.vl["TPMS"]["UNIT"]) > 0 else 1.
      ret.tpms.fl = tpms_unit * cp.vl["TPMS"]["PRESSURE_FL"]
      ret.tpms.fr = tpms_unit * cp.vl["TPMS"]["PRESSURE_FR"]
      ret.tpms.rl = tpms_unit * cp.vl["TPMS"]["PRESSURE_RL"]
      ret.tpms.rr = tpms_unit * cp.vl["TPMS"]["PRESSURE_RR"]

    # TODO: figure out positions
    ret.wheelSpeeds = self.get_wheel_speeds(
      cp.vl["WHEEL_SPEEDS"]["WHEEL_SPEED_1"],
      cp.vl["WHEEL_SPEEDS"]["WHEEL_SPEED_2"],
      cp.vl["WHEEL_SPEEDS"]["WHEEL_SPEED_3"],
      cp.vl["WHEEL_SPEEDS"]["WHEEL_SPEED_4"],
    )
    ret.vEgoRaw = (ret.wheelSpeeds.fl + ret.wheelSpeeds.fr + ret.wheelSpeeds.rl + ret.wheelSpeeds.rr) / 4.
    ret.vEgo, ret.aEgo = self.update_speed_kf(ret.vEgoRaw)
    ret.vehicleGps = self.vehicle_gps.update(cp, ret.vEgoRaw, ret.gearShifter == GearShifter.reverse)
    ret.standstill = ret.wheelSpeeds.fl <= STANDSTILL_THRESHOLD and ret.wheelSpeeds.rr <= STANDSTILL_THRESHOLD

    ret.brakeLights = ret.brakePressed or cp.vl["TCS"]["BrakeLight"] == 1 or ret.aEgo < -0.5

    ret.steeringRateDeg = cp.vl["STEERING_SENSORS"]["STEERING_RATE"]

    # steering angle deg값이 이상함. mdps값이 더 신뢰가 가는듯.. torque steering 차량도 확인해야함.
    #ret.steeringAngleDeg = cp.vl["STEERING_SENSORS"]["STEERING_ANGLE"] * -1
    #ret.steeringAngleDeg = cp.vl["MDPS"]["STEERING_ANGLE"] * -1
    if self.CP.flags & HyundaiFlags.ANGLE_CONTROL:
      ret.steeringAngleDeg = cp.vl["MDPS"]["STEERING_ANGLE_2"] * -1
    else:
      ret.steeringAngleDeg = cp.vl["STEERING_SENSORS"]["STEERING_ANGLE"] * -1

    trailer_signal = self.trailer_status is not None and self.trailer_status["TRAILER_CONNECTED"] != 0
    if trailer_signal:
      # Rising edge is immediate so trailer-specific behavior is preserved.
      self.trailer_timeout_cnt = 0
      self.trailer_connected = True
    elif self.trailer_connected:
      # During ignition-off, the trailer bit can clear before the cluster shuts down.
      # Keep suppression active through that transient, while still detecting a real
      # disconnect after 5 seconds at the 100 Hz CarState update rate.
      self.trailer_timeout_cnt += 1
      if self.trailer_timeout_cnt > TRAILER_DISCONNECT_GRACE_FRAMES:
        self.trailer_connected = False
    else:
      self.trailer_timeout_cnt = 0

    ret.trailerConnected = self.trailer_connected

    if self.trailer_connected != self.trailer_connected_prev:
      print(f"[TRAILER_DEBUG] connected={self.trailer_connected} timeout={self.trailer_timeout_cnt}")
      self.trailer_connected_prev = self.trailer_connected

    ret.steeringTorque = cp.vl["MDPS"]["STEERING_COL_TORQUE"]
    ret.steeringTorqueEps = cp.vl["MDPS"]["STEERING_OUT_TORQUE"]
    ret.steeringPressed = self.update_steering_pressed(abs(ret.steeringTorque) > self.params.STEER_THRESHOLD, 5)
    ret.steerFaultTemporary = cp.vl["MDPS"]["LKA_FAULT"] != 0 or cp.vl["MDPS"]["LFA2_FAULT"] != 0
    #ret.steerFaultTemporary = False

    self._update_blinker_stalks(ret)

    blinkers_info = self.blinkers if self.blinkers is not None else self.blinkers_alt if self.blinkers_alt is not None else None
    if blinkers_info is not None:
      left_blinker_lamp = blinkers_info["LEFT_LAMP"] or blinkers_info["LEFT_LAMP_ALT"]
      right_blinker_lamp = blinkers_info["RIGHT_LAMP"] or blinkers_info["RIGHT_LAMP_ALT"]
      ret.leftBlinker, ret.rightBlinker = self.update_blinker_from_lamp(50, left_blinker_lamp, right_blinker_lamp)
      ret.blinkerLamp = 1 if left_blinker_lamp else 2 if right_blinker_lamp else 0

    if self.CP.carFingerprint == CAR.KIA_K8_HEV_1ST_GEN:
      if self.ccnc_0x162 is not None:
        self.k8_display_icons.publish(ret, cp_cam, max(cp._last_update_nanos, cp_cam._last_update_nanos))
      rear_lamps = read_k8_rear_lamps(cp)
      if rear_lamps is not None:
        ret.rearLamps.available = True
        ret.rearLamps.leftTurn, ret.rearLamps.rightTurn, ret.rearLamps.brake = rear_lamps

    if self.CP.enableBsm:
      if self.cp_bsm is None:
        if 442 in cp.seen_addresses:
          self.cp_bsm = cp
          print("######## BSM in ECAN")
        elif 442 in cp_cam.seen_addresses:
          self.cp_bsm = cp_cam
          print("######## BSM in CAM")
      else:
        bsm_info = self.cp_bsm.vl["BLINDSPOTS_REAR_CORNERS"]
        ret.leftBlindspot = (bsm_info["FL_INDICATOR"] + bsm_info["INDICATOR_LEFT_TWO"] + bsm_info["INDICATOR_LEFT_FOUR"]) > 0
        ret.rightBlindspot = (bsm_info["FR_INDICATOR"] + bsm_info["INDICATOR_RIGHT_TWO"] + bsm_info["INDICATOR_RIGHT_FOUR"]) > 0

    prev_main_buttons = self.main_buttons[-1]
    if self.cruise_buttons_alt2 is not None:
      self.main_buttons.extend([1 if int(self.cruise_buttons_alt2.get("CRUISE_BUTTONS", 0)) == 8 else 0])
    else:
      adaptive_main = cp.vl_all[self.cruise_btns_msg_canfd]["ADAPTIVE_CRUISE_MAIN_BTN"]
      normal_main = cp.vl_all[self.cruise_btns_msg_canfd]["NORMAL_CRUISE_MAIN_BTN"]
      self.main_buttons.extend(int(adaptive or normal) for adaptive, normal in zip(adaptive_main, normal_main, strict=True))
    main_button_released = self.main_buttons[-1] != prev_main_buttons and not self.main_buttons[-1]

    # cruise state
    if self.cruise_buttons_alt2 is not None:
      cruise_button = self.cruise_buttons_alt2["CRUISE_BUTTONS"]
    else:
      cruise_button = cp.vl[self.cruise_btns_msg_canfd]["CRUISE_BUTTONS"]
    if self.CP.flags & HyundaiFlags.CAMERA_SCC.value:
      self.MainMode_ACC = cp_cam.vl["SCC_CONTROL"]["MainMode_ACC"] == 1
      self.ACCMode = cp_cam.vl["SCC_CONTROL"]["ACCMode"]
      self.LFA_ICON = cp_cam.vl["LFAHDA_CLUSTER"]["HDA_LFA_SymSta"]
      self._update_stock_adopt(0x1A0 in cp_cam.seen_addresses, cp_cam.vl["SCC_CONTROL"]["VSetDis"] * speed_factor,
                               cruise_button == Buttons.CANCEL or bool(self.main_buttons[-1]) or main_button_released
                               or self.out.cruiseCancelState or self.out.activateCruise < 0)
    self._update_canfd_main_enabled(cruise_button, main_button_released)
    # CAN FD cars enable on main button press, set available if no TCS faults preventing engagement
    ret.cruiseState.available = self.main_enabled and self.controls_ready_count >= READY_COUNT_OK #cp.vl["TCS"]["ACCEnable"] == 0

    avh_state = cp.vl["ESP_STATUS"]["AVH_Sta"]
    self.canfdSccHoldActive = avh_state == 1
    if self.CP.carFingerprint == CAR.KIA_K8_HEV_1ST_GEN:
      ret.k8ServiceBrakeReleased = _k8_service_brake_released(cp)
    avh_lamp = cp.vl["ESP_STATUS"]["AVH_LAMP"]
    ret.brakeHoldActive, self.canfdAvhReleaseGraceFrames = update_canfd_auto_hold_interlock_state(
      avh_state, avh_lamp, self.canfdOemBrakeHoldLatched, self.canfdAvhReleaseGraceFrames,
    )
    self.canfdOemBrakeHoldLatched = ret.brakeHoldActive
    if self.CP.openpilotLongitudinalControl:
      # These are not used for engage/disengage since openpilot keeps track of state using the buttons
      acc_req = cp.vl["TCS"]["ACC_REQ"]
      ret.cruiseState.enabled = acc_req == 1
      ret.cruiseState.standstill = False
    else:
      cp_cruise_info = cp_cam if self.CP.flags & HyundaiFlags.CANFD_CAMERA_SCC else cp
      ret.cruiseState.enabled = cp_cruise_info.vl["SCC_CONTROL"]["ACCMode"] in (1, 2)
      if cp_cruise_info.vl["SCC_CONTROL"]["MainMode_ACC"] == 1: # carrot
        ret.cruiseState.available = self.main_enabled = True
        ret.pcmCruiseGap = int(np.clip(cp_cruise_info.vl["SCC_CONTROL"]["DISTANCE_SETTING"], 1, 4))
      ret.cruiseState.standstill = cp_cruise_info.vl["SCC_CONTROL"]["InfoDisplay"] >= 4
      ret.cruiseState.speed = cp_cruise_info.vl["SCC_CONTROL"]["VSetDis"] * speed_factor

    # The optional 250m trigger uses OEM BSD independently of corner display data.
    if self.CP.enableBsm:
      ret.tbtRearInputsAvailable, ret.tbtRightRearBlocked = tbt_bsd_inputs(
        self.cp_bsm, max(cp._last_update_nanos, cp_cam._last_update_nanos))

    speed_limit_cam = False
    corner = False
    corner_infos = [info for info in (self.adrv_0x1ea, self.ccnc_0x162) if info is not None]
    if corner_infos:
      def corner_max(signal):
        return max(info[signal] for info in corner_infos)

      ret.leftLongDist = self.lf_distance = corner_max("LF_DETECT_DISTANCE")
      ret.rightLongDist = self.rf_distance = corner_max("RF_DETECT_DISTANCE")
      self.lr_distance = corner_max("LR_DETECT_DISTANCE")
      self.rr_distance = corner_max("RR_DETECT_DISTANCE")
      ret.leftLatDist = corner_max("LF_DETECT_LATERAL")
      ret.rightLatDist = corner_max("RF_DETECT_LATERAL")
      ret.leftRearLongDist = self.lr_distance
      ret.rightRearLongDist = self.rr_distance
      ret.leftRearLatDist = corner_max("LR_DETECT_LATERAL")
      ret.rightRearLatDist = corner_max("RR_DETECT_LATERAL")
      corner = True
    if corner:
      raw_corner_radar_enabled = (
        self.op_params.get_int("EnableCornerRadar") > 0 and
        bool(self.CP.extFlags & (HyundaiExtFlags.CORNER_RADAR_OBJECTS_235.value |
                                 HyundaiExtFlags.CORNER_RADAR_OBJECTS_180.value))
      )
      left_front_block = (not raw_corner_radar_enabled) and 0 < ret.leftLongDist < 7.0
      right_front_block = (not raw_corner_radar_enabled) and 0 < ret.rightLongDist < 7.0
      rear_block_dist = 5.0 if raw_corner_radar_enabled else 7.0
      left_rear_block = 0 < self.lr_distance < rear_block_dist
      right_rear_block = 0 < self.rr_distance < rear_block_dist
      left_block = left_front_block or left_rear_block
      right_block = right_front_block or right_rear_block
      if left_block:
        ret.leftBlindspot = True
      if right_block:
        ret.rightBlindspot = True

    if self.hda_info_4a3 is not None:
      speedLimit = self.hda_info_4a3["SPEED_LIMIT"]
      if not self.is_metric:
        speedLimit *= CV.MPH_TO_KPH
      ret.speedLimit = speedLimit if speedLimit < 255 else 0
      if int(self.hda_info_4a3["MapSource"]) == 2:
        speed_limit_cam = True

      if self.time_zone == "UTC":
        country_code = int(self.hda_info_4a3["CountryCode"])
        self.time_zone = ZoneInfo(NUMERIC_TO_TZ.get(country_code, "UTC"))

    if self.canfd_wrapped_navi:
      speed_limit_cam = self._update_pv5_camera_warning(cp, cp_alt)

    ret.gearStep = cp.vl["GEAR"]["GEAR_STEP"] if self.GEAR else 0
    if 1 <= ret.gearStep <= 8 and ret.gearShifter == GearShifter.unknown:
      ret.gearShifter = GearShifter.drive
    ret.gearStep = cp.vl["GEAR_ALT"]["GEAR_STEP"] if self.GEAR_ALT else ret.gearStep

    lane_info = self.cam_0x2a4 if self.cam_0x2a4 is not None else self.cam_0x362
    ret.laneLineInfoMonoTime = lane_line_time((self.cp_cam, self.cp_alt), lane_info)

    if lane_info is not None:
      left_lane_prob = lane_info["LEFT_LANE_PROB"]
      right_lane_prob = lane_info["RIGHT_LANE_PROB"]
      left_lane_type = lane_info["LEFT_LANE_TYPE"] # 0: dashed, 1: solid, 2: undecided, 3: road edge, 4: DLM Inner Solid, 5: DLM InnerDashed, 6:DLM Inner Undecided, 7: Botts Dots, 8: Barrier
      right_lane_type = lane_info["RIGHT_LANE_TYPE"]
      left_lane_color = lane_info["LEFT_LANE_COLOR"]  # 0: none, 1: white, 2: yellow, 3: blue
      right_lane_color = lane_info["RIGHT_LANE_COLOR"]
      left_lane_info = left_lane_color * 10 + left_lane_type
      right_lane_info = right_lane_color * 10 + right_lane_type
      ret.leftLaneLine = left_lane_info
      ret.rightLaneLine = right_lane_info

    # Manual Speed Limit Assist is a feature that replaces non-adaptive cruise control on EV CAN FD platforms.
    # It limits the vehicle speed, overridable by pressing the accelerator past a certain point.
    # The car will brake, but does not respect positive acceleration commands in this mode
    # TODO: find this message on ICE & HYBRID cars + cruise control signals (if exists)
    if self.CP.flags & HyundaiFlags.EV:
      if self.manual_speed_limit_assist is not None:
        #ret.cruiseState.nonAdaptive = cp.vl["MANUAL_SPEED_LIMIT_ASSIST"]["MSLA_ENABLED"] == 1
        ret.cruiseState.nonAdaptive = self.manual_speed_limit_assist["MSLA_ENABLED"] == 1

    if self.LOCAL_TIME and self.time_zone != "UTC":
      lt = cp.vl["LOCAL_TIME"]
      y, m, d, H, M, S = int(lt["YEAR"]) + 2000, int(lt["MONTH"]), int(lt["DATE"]), int(lt["HOURS"]), int(lt["MINUTES"]), int(lt["SECONDS"])
      try:
        dt_local = datetime(y, m, d, H, M, S, tzinfo=self.time_zone)
        ret.datetime = int(dt_local.timestamp() * 1000)
      except:
        #print(f"Error parsing local time: {y}-{m}-{d} {H}:{M}:{S} in {self.time_zone}")
        pass

    prev_cruise_buttons = self.cruise_buttons[-1]
    #self.cruise_buttons.extend(cp.vl_all[self.cruise_btns_msg_canfd]["CRUISE_BUTTONS"])
    #carrot {{

    if self.cruise_buttons_alt2 is not None:
      if int(self.cruise_buttons_alt2.get("LFA_BTN", 0)) == 1:
        cruise_button = [Buttons.LFA_BUTTON]
      else:
        v = int(self.cruise_buttons_alt2.get("CRUISE_BUTTONS", 0))
        cruise_button = [v if v < 5 else Buttons.NONE]
    elif cp.vl[self.cruise_btns_msg_canfd]["LFA_BTN"]:
      cruise_button = [Buttons.LFA_BUTTON]
    else:
      cruise_button = cp.vl_all[self.cruise_btns_msg_canfd]["CRUISE_BUTTONS"]

    self.cruise_buttons.extend(cruise_button)
    # }} carrot


    #if self.cruise_btns_msg_canfd in cp.vl:
    #  self.cruise_buttons_msg = copy.copy(cp.vl[self.cruise_btns_msg_canfd])
    """
    if self.cruise_btns_msg_canfd in cp.vl: #carrot
      if not cp.vl[self.cruise_btns_msg_canfd]["CRUISE_BUTTONS"]:
        pass
        #print("empty cruise btns...")
      else:
        self.cruise_buttons_msg = copy.copy(cp.vl[self.cruise_btns_msg_canfd])
     """
    self.buttons_counter = cp.vl[self.cruise_btns_msg_canfd]["COUNTER"]
    ret.accFaulted = cp.vl["TCS"]["ACCEnable"] != 0  # 0 ACC CONTROL ENABLED, 1-3 ACC CONTROL DISABLED

    speed_conv = CV.KPH_TO_MS # if self.is_metric else CV.MPH_TO_MS
    cluSpeed = cp.vl["CRUISE_BUTTONS_ALT"]["CLU_SPEED"]
    ret.vEgoCluster = cluSpeed  * speed_conv # MPH단위에서도 KPH로 나오는듯..
    vEgoClu, aEgoClu = self.update_clu_speed_kf(ret.vEgoCluster)
    ret.vCluRatio = (ret.vEgo / vEgoClu) if (vEgoClu > 3. and ret.vEgo > 3.) else 1.0

    distance_time_changed = self._update_vehicle_speed_camera_params()
    speedcam_warning_active, speedcam_warning_speed = speed_limit_cam, ret.speedLimit
    speed_limit_cam = self._update_vehicle_navi_events(cp, ret, speed_limit_cam, cp_alt) or speed_limit_cam
    speedcam_accel_rising = self.cruise_buttons[-1] == Buttons.RES_ACCEL and prev_cruise_buttons != Buttons.RES_ACCEL
    speedcam_gas_tok = self._update_speedcam_gas_tok(ret.gasPressed)
    speed_limit_cam = self._apply_speedcam_policy(ret, speed_limit_cam, speedcam_warning_active, speedcam_warning_speed,
                                                  speedcam_accel_rising, speedcam_gas_tok)
    self._apply_speedcam_bump_cancel(ret, speedcam_accel_rising, speedcam_gas_tok)
    self.update_speed_limit(ret, speed_limit_cam, distance_time_changed)
    speedcam_decel_long_press = self._update_speedcam_decel_long_press()
    self._apply_section_average(ret, speedcam_accel_rising, speedcam_gas_tok, speedcam_decel_long_press)

    paddle_button = self.paddle_button_prev
    if self.cruise_btns_msg_canfd == "CRUISE_BUTTONS":
      paddle_button = 1 if cp.vl["CRUISE_BUTTONS"]["LEFT_PADDLE"] == 1 else 2 if cp.vl["CRUISE_BUTTONS"]["RIGHT_PADDLE"] == 1 else 0
    elif self.gear_msg_canfd == "GEAR":
      paddle_button = 1 if cp.vl["GEAR"]["LEFT_PADDLE"] == 1 else 2 if cp.vl["GEAR"]["RIGHT_PADDLE"] == 1 else 0
    # A held paddle reads 0 for 0.1-0.2 s every few frames; bridge 0.3 s so SCC does not re-engage under the
    # still-held paddle (that re-engage raised the cluster's "paddle shifter conditions not met" popup, 11-03 18:24).
    self.paddle_hold_frames = 30 if paddle_button > 0 else max(0, self.paddle_hold_frames - 1)

    # Filter the Python list before the single capnp assignment: re-assigning a
    # capnp list field from itself clears the source first and zeroes every event.
    ret.buttonEvents = self._hold_speedcam_decel(self._swallow_speedcam_accel([
      *create_button_events(self.cruise_buttons[-1], prev_cruise_buttons, BUTTONS_DICT),
      *create_button_events(paddle_button, self.paddle_button_prev, {1: ButtonType.paddleLeft, 2: ButtonType.paddleRight}),
      *create_button_events(self.main_buttons[-1], prev_main_buttons, {1: ButtonType.mainCruise})]), speedcam_decel_long_press)

    self.paddle_button_prev = paddle_button

    if self.CP.carFingerprint == CAR.KIA_K8_HEV_1ST_GEN:
      self._update_k8_stock_lane_1b5(cp, ret)
      if self.rmta_any_enabled:
        self._update_k8_rmta_signals(cp, ret)
      else:
        ret.k8StockNaviTurnInfo = -1
        ret.k8StockNaviTurnNextInfo = -1

    return ret

  def get_can_parsers_canfd(self, CP):
    # Register stock-navigation position/route/profile messages as optional
    # from startup so dynamic fingerprint timing cannot miss sparse profiles.
    wrapped_navi = CP.carFingerprint == CAR.KIA_PV5
    msgs = ([(CANFD_HDA_INFO_MSG, math.nan), (CANFD_NAVI_PROFILE_MSG, math.nan)] if wrapped_navi else
            [("NEW_MSG_4B4", math.nan), ("NEW_MSG_4B9", math.nan), ("NEW_MSG_4BE", math.nan)])
    alt_msgs = [(CANFD_NAVI_STATUS_MSG, math.nan)] if wrapped_navi else []
    if CP.carFingerprint == CAR.KIA_K8_HEV_1ST_GEN:
      msgs += [
        (K8_STOP_LAMP_MSG, math.nan),
        ("CLUSTER_SPEED_LIMIT", math.nan),
        ("NEW_MSG_4B8", math.nan),
        ("NEW_MSG_4BF", math.nan),
        ("NEW_MSG_4C1", math.nan),
        ("NEW_MSG_4DC", math.nan),
      ]
    if not (CP.flags & HyundaiFlags.CANFD_ALT_BUTTONS):
      # TODO: this can be removed once we add dynamic support to vl_all
      msgs += [
        ("CRUISE_BUTTONS", 50)
      ]

    CAN = CanBus(CP)
    pt_parser = register_vehicle_gps(CANParser(DBC[CP.carFingerprint][Bus.pt], msgs, CAN.ECAN))
    if CP.extFlags & HyundaiExtFlags.EV_MODE_STATUS_230:
      # Display-only while the signal is fleet-validated: checksum and freshness
      # gate the value without making a counter/alive fault disable controls.
      pt_parser._add_message(EV_MODE_STATUS_MSG, math.nan, ignore_counter=True)
    if CP.carFingerprint == CAR.KIA_K8_HEV_1ST_GEN:
      # Step 50 (676b7b4): Checksum-checked optional stock camera lane geometry (Bus 0, 20Hz);
      # ignore_counter=True prevents missed frames from tripping CAN validity faults.
      pt_parser._add_message("CCNC_0x1B5", math.nan, ignore_counter=True)

    return {
      Bus.pt: pt_parser,
      Bus.cam: CANParser(DBC[CP.carFingerprint][Bus.pt], [], CAN.CAM),
      Bus.alt: CANParser(DBC[CP.carFingerprint][Bus.pt], alt_msgs, CAN.ACAN),
    }

  def get_can_parsers(self, CP):
    if CP.flags & HyundaiFlags.CANFD:
      return self.get_can_parsers_canfd(CP)

    parsers = {
      # EMS21 carries SCR_UREA_LEVEL on diesel platforms. NaN frequency makes
      # it optional, so gasoline/EV platforms do not fail CAN validity.
      Bus.pt: register_vehicle_gps(CANParser(DBC[CP.carFingerprint][Bus.pt], [("EMS21", math.nan)], 0)),
      Bus.cam: CANParser(DBC[CP.carFingerprint][Bus.pt], [], 2),
    }
    pedal_interceptor_params = get_pedal_interceptor_params(CP)
    if pedal_interceptor_params is not None:
      parsers[Bus.party] = CANParser(pedal_interceptor_params.dbc_name, [("GAS_SENSOR", PEDAL_INTERCEPTOR_RX_FREQUENCY)],
                                    PEDAL_INTERCEPTOR_BUS)
      # Register the configured OEM CC input at its actual receive rate.
      parsers[Bus.pt]._add_message(pedal_interceptor_params.cruise_ready[0], 10)
    return parsers
