"""Unit, downstream integration, and real-K8 rlog regression tests for NOA v4 Step 3 + Audit Fixes 1-4."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import pytest

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
  sys.path.insert(0, str(REPO))
if str(REPO / "openpilot") not in sys.path:
  sys.path.insert(0, str(REPO / "openpilot"))
if sys.platform == "win32":
  if str(REPO / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO / "scripts"))
  import run_upstream_pytest as _rup
  _rup.install_windows_capnp_shim()

from openpilot.selfdrive.carrot.k8_gap_yield import (
  BLOCKED_HOLD_S,
  COOLDOWN_S as GAP_COOLDOWN_S,
  FLOOR_SPEED_KPH,
  K8GapYieldController,
  MAX_ACTIVE_S,
  SENTINEL_SPEED_KPH,
  YIELD_DELTA_KPH,
)
from openpilot.selfdrive.carrot.k8_osm_ramp import (
  DEFAULT_DB_PATH,
  DR_MAX_S,
  KIND_MOTORWAY_LINK,
  KIND_TRUNK_LINK,
  K8OsmRampController,
  K8OsmRampDB,
  calculate_approach_speed_kph,
  get_k8_osm_db,
  interp_curve_speed_kph,
)
from openpilot.selfdrive.carrot.vehicle_navi_atc import VehicleNaviAtc, curve_speed_for_radius
from openpilot.selfdrive.controls.lib.k8_lane_escape import (
  ABORT_COOLDOWN_S,
  BLINKER_LEFT,
  BLINKER_NONE,
  COMPLETE_COOLDOWN_S,
  K8_LANE_ESCAPE_PARAM,
  K8_LANE_HINT_KEY,
  K8LaneEscapeController,
  K8LaneHintPublisher,
  MAX_LANE_DIST_M,
)


def test_osm_db_loads_fast_and_matches_stock_curve_table():
  assert DEFAULT_DB_PATH.exists(), f"Missing nationwide DB: {DEFAULT_DB_PATH}"
  t0 = time.monotonic()
  db = K8OsmRampDB.load(DEFAULT_DB_PATH)
  dt = time.monotonic() - t0
  assert dt < 3.0
  assert len(db.links) > 15_000
  mw = sum(1 for k, _, _, _ in db.links if k == KIND_MOTORWAY_LINK)
  tr = sum(1 for k, _, _, _ in db.links if k == KIND_TRUNK_LINK)
  apx = sum(len(a) for _, _, _, a in db.links)
  assert mw > 5_000 and tr > 10_000 and apx > 50_000

  # Pure-Python curve speed table must match numpy-based vehicle_navi_atc.curve_speed_for_radius
  for r in (20.0, 30.0, 45.0, 55.0, 75.0, 85.0, 120.0, 135.0, 200.0, 300.0, 600.0, 1000.0):
    assert abs(interp_curve_speed_kph(r) - curve_speed_for_radius(r)) < 1e-6

  # Kinematic decel formula monotonic with decreasing distance (F26)
  prev = 250.0
  for d in (300.0, 200.0, 150.0, 100.0, 50.0, 20.0, 0.0):
    s = calculate_approach_speed_kph(d, 45.0, 3.0, 1.2)
    assert s <= prev + 1e-9
    prev = s
  assert prev == pytest.approx(45.0)


def test_osm_ramp_f16_lookahead_onramp_dr_and_zero_mainline_phantom():
  # Synthetic ramp in Gwangju: heading North (0 deg), start at (35.1500, 126.8500),
  # sharp apex R=45m at s=150m (~30-40 kph target).
  syn_db = K8OsmRampDB([
    (
      KIND_MOTORWAY_LINK,
      300,
      (
        (35.1500, 126.8500, 0.0, 0.0),
        (35.15072, 126.8500, 0.0, 80.0),
        (35.15144, 126.8500, 0.0, 160.0),
      ),
      ((150.0, 45.0),),
    ),
  ])

  # 1) F16 ALL-OFF: never loads disk DB, returns 250.0
  ctrl_off = K8OsmRampController(db_path=DEFAULT_DB_PATH)
  assert ctrl_off.update(
    now=10.0, lat=35.1480, lon=126.8500, heading_deg=0.0, gps_fresh=True,
    v_ego_mps=25.0, x_turn_info=4, x_dist_to_turn_m=220.0, on_ramp_can=False,
    atc_paused=False, enabled=False,
  ) == SENTINEL_SPEED_KPH
  assert ctrl_off._db_loaded is False

  ctrl = K8OsmRampController(db=syn_db)

  # 2) Anti-mainline phantom brake: driving right past ramp with NO fork guidance & on_ramp_can=False -> 250.0!
  for i in range(5):
    spd = ctrl.update(
      now=10.0 + i * 0.1, lat=35.1500, lon=126.8500, heading_deg=0.0, gps_fresh=True,
      v_ego_mps=25.0, x_turn_info=-1, x_dist_to_turn_m=0.0, on_ramp_can=False,
      atc_paused=False, enabled=True,
    )
    assert spd == SENTINEL_SPEED_KPH

  # 3) Lookahead mode: 200m south of start node (~35.14820), active right fork xTurnInfo=4, xDist=200m
  spd_far = ctrl.update(
    now=20.0, lat=35.14820, lon=126.8500, heading_deg=0.0, gps_fresh=True,
    v_ego_mps=25.0, x_turn_info=4, x_dist_to_turn_m=200.0, on_ramp_can=False,
    atc_paused=False, enabled=True,
  )
  # Closer (100m south, xDist=100m) -> lower target speed (monotonic approach!)
  spd_near = ctrl.update(
    now=24.0, lat=35.14910, lon=126.8500, heading_deg=0.0, gps_fresh=True,
    v_ego_mps=25.0, x_turn_info=4, x_dist_to_turn_m=100.0, on_ramp_can=False,
    atc_paused=False, enabled=True,
  )
  assert spd_far < 120.0
  assert spd_near < spd_far

  # 4) Tunnel / underpass 4.0s wheel-speed DR: GPS drops while latched -> continues smoothly up to 4.0s, then 250.0!
  t = 24.0
  for step in range(8):  # 8 * 0.5s = 4.0s
    t += 0.5
    s_dr = ctrl.update(
      now=t, lat=0.0, lon=0.0, heading_deg=0.0, gps_fresh=False,
      v_ego_mps=20.0, x_turn_info=4, x_dist_to_turn_m=50.0, on_ramp_can=False,
      atc_paused=False, enabled=True,
    )
    assert s_dr < 100.0
  # Past 4.0s (DR_MAX_S) -> fail-closed 250.0!
  s_expired = ctrl.update(
    now=t + 0.2, lat=0.0, lon=0.0, heading_deg=0.0, gps_fresh=False,
    v_ego_mps=20.0, x_turn_info=4, x_dist_to_turn_m=30.0, on_ramp_can=False,
    atc_paused=False, enabled=True,
  )
  assert s_expired == SENTINEL_SPEED_KPH

  # 5) On-ramp tracing after gore + atc_paused immediate abort!
  s_ramp = ctrl.update(
    now=40.0, lat=35.15072, lon=126.8500, heading_deg=0.0, gps_fresh=True,
    v_ego_mps=15.0, x_turn_info=-1, x_dist_to_turn_m=0.0, on_ramp_can=True,
    atc_paused=False, enabled=True,
  )
  assert s_ramp < 70.0
  s_paused = ctrl.update(
    now=40.1, lat=35.15072, lon=126.8500, heading_deg=0.0, gps_fresh=True,
    v_ego_mps=15.0, x_turn_info=-1, x_dist_to_turn_m=0.0, on_ramp_can=True,
    atc_paused=True, enabled=True,
  )
  assert s_paused == SENTINEL_SPEED_KPH

  # 6) Shared Step 4 Mode 2 helper `find_nearby_link_start`
  hit = syn_db.find_nearby_link_start(35.14982, 126.8500, 0.0, kind_filter=(KIND_MOTORWAY_LINK,))
  assert hit is not None
  assert 15.0 <= hit[0] <= 25.0 and abs(hit[1]) < 1.0 and hit[2] == KIND_MOTORWAY_LINK
  # Opposite heading (180 deg) rejected!
  assert syn_db.find_nearby_link_start(35.14982, 126.8500, 180.0) is None


def test_audit_fix3_kakao_7714_keeps_stock_0x4ba_mainline_curves_when_enabled():
  class _Host(VehicleNaviAtc):
    def __init__(self, k8_osm: bool):
      self.external_navigation_active = True
      self.k8OsmRampSpeed = k8_osm
      self.vehicleNaviCurveControl = True
      self.vehicleNaviRampCurveControl = True
      self.vehicleNaviCurveMppControl = True
      self.autoCurveSpeedLowerLimit = 30.0
      self.vehicleNaviCurveSpeedFactor = 1.0
      self.vehicleNaviCurveControlEnd = 3.0
      self.autoNaviSpeedDecelRate = 1.2

    @staticmethod
    def calculate_current_speed(dist, target, end_s, decel):
      return calculate_approach_speed_kph(dist, target, end_s, decel)

  cs = SimpleNamespace(
    vehicleNaviCurveRoadAllowed=True,
    vehicleNaviCurveSpeed=70.0,
    vehicleNaviCurveCurvature=0.005,
    vehicleNaviCurveRouteActive=False,
    vehicleNaviCurveRouteState=0,  # MPP mainline curve
    vehicleNaviCurveIsRamp=False,
    vehicleNaviCurveDistance=120.0,
  )
  # F16 OFF: stock behavior suppresses stock curves under Kakao external_navigation_active=True
  host_off = _Host(k8_osm=False)
  assert host_off._vehicle_navi_curve_enabled(cs) is False
  assert host_off._vehicle_navi_curve_speed(cs) == 250.0

  # K8OsmRampSpeed ON (Audit Fix #3): preserves K8 0x4BA mainline curves under Kakao :7714!
  host_on = _Host(k8_osm=True)
  assert host_on._vehicle_navi_curve_enabled(cs) is True
  spd = host_on._vehicle_navi_curve_speed(cs)
  assert 70.0 <= spd < 100.0


def test_k8_gap_yield_f25_f26_mads_cooldown_hysteresis_and_audit_fix4():
  ctrl = K8GapYieldController()

  def _cs(v_kph: float = 80.0, *, now_s: float = 30.0, r_line: int = 10, r_bsd: bool = True, gas: bool = False,
          brake: bool = False, steer: bool = False, cur_lane: int = 0, lane_cnt: int = 0,
          rear_avail: bool = True):
    return SimpleNamespace(
      vEgo=v_kph / 3.6,
      canValid=True,
      vehicleSensorsInvalid=False,
      gasPressed=gas,
      brakePressed=brake,
      steeringPressed=steer,
      gearShifter="drive",
      leftLaneLine=10,
      rightLaneLine=r_line,
      laneLineInfoMonoTime=int((now_s - 0.05) * 1e9),
      leftBlindspot=False,
      rightBlindspot=r_bsd,
      tbtRearInputsAvailable=rear_avail,
      tbtRightRearBlocked=False,
      vehicleNaviCurrentLane=cur_lane,
      vehicleNaviLaneCount=lane_cnt,
    )

  empty_radar = SimpleNamespace(leadLeft=SimpleNamespace(status=False), leadRight=SimpleNamespace(status=False),
                                leadsLeft=[], leadsRight=[])

  # 1) F16 ALL-OFF -> 250.0
  assert ctrl.update(
    now=10.0, enabled=False, long_active=True, controlled_access=True, atc_paused=False,
    x_turn_info=4, x_dist_to_turn_m=600.0, carstate=_cs(), radar_state=empty_radar,
  ) == SENTINEL_SPEED_KPH

  # 2) MADS (long_active=False) -> blocked!
  for i in range(50):
    assert ctrl.update(
      now=10.0 + i * 0.1, enabled=True, long_active=False, controlled_access=True, atc_paused=False,
      x_turn_info=4, x_dist_to_turn_m=600.0, carstate=_cs(), radar_state=empty_radar,
    ) == SENTINEL_SPEED_KPH

  # 3) Audit Fix #4: K8CamLaneIndex confirms ALREADY in outermost lane (L4/4) -> NEVER yields!
  for i in range(30):
    assert ctrl.update(
      now=20.0 + i * 0.1, enabled=True, long_active=True, controlled_access=True, atc_paused=False,
      x_turn_info=4, x_dist_to_turn_m=600.0, carstate=_cs(cur_lane=4, lane_cnt=4), radar_state=empty_radar,
    ) == SENTINEL_SPEED_KPH

  # 4) Real middle lane (L3/4), blocked continuously for 2.0s -> F25 bumpless from 80 kph down to 72 kph!
  t = 30.0
  for i in range(20):  # 0.0..1.9s (<2.0s) -> still 250.0
    now = t + i * 0.1
    s = ctrl.update(
      now=now, enabled=True, long_active=True, controlled_access=True, atc_paused=False,
      x_turn_info=4, x_dist_to_turn_m=600.0, carstate=_cs(80.0, now_s=now, cur_lane=3, lane_cnt=4), radar_state=empty_radar,
    )
    assert s == SENTINEL_SPEED_KPH

  # At +2.0s -> arms bumplessly near 80 kph (NEVER jumps to 72 instantly, NEVER from 250!)
  s_first = ctrl.update(
    now=t + 2.0, enabled=True, long_active=True, controlled_access=True, atc_paused=False,
    x_turn_info=4, x_dist_to_turn_m=600.0, carstate=_cs(80.0, now_s=t + 2.0, cur_lane=3, lane_cnt=4), radar_state=empty_radar,
  )
  assert 79.0 <= s_first <= 80.0

  # Ramp down monotonically for 5s -> floors cleanly at 80 - 8 = 72.0 kph!
  prev = s_first
  for i in range(1, 51):
    now = t + 2.0 + i * 0.1
    s = ctrl.update(
      now=now, enabled=True, long_active=True, controlled_access=True, atc_paused=False,
      x_turn_info=4, x_dist_to_turn_m=550.0, carstate=_cs(prev, now_s=now, cur_lane=3, lane_cnt=4), radar_state=empty_radar,
    )
    assert 72.0 - 1e-6 <= s <= prev + 1e-6
    prev = s
  assert prev == pytest.approx(80.0 - YIELD_DELTA_KPH, abs=0.05)

  # 5) Gap opens (r_bsd=False) -> smooth RELEASING at +3.0 kph/s back to 80 kph -> cooldown 15s!
  t_rel = t + 7.0
  prev_up = prev
  released_at = None
  for i in range(1, 40):
    now = t_rel + i * 0.1
    s = ctrl.update(
      now=now, enabled=True, long_active=True, controlled_access=True, atc_paused=False,
      x_turn_info=4, x_dist_to_turn_m=500.0, carstate=_cs(prev_up, now_s=now, r_bsd=False, cur_lane=3, lane_cnt=4),
      radar_state=empty_radar,
    )
    if s == SENTINEL_SPEED_KPH:
      released_at = now
      break
    assert s >= prev_up - 1e-6
    prev_up = s
  assert released_at is not None
  assert ctrl.cooldown_until >= released_at + GAP_COOLDOWN_S - 0.01

  # 6) Cooldown blocks re-entry for 15s even if blocked again!
  for i in range(30):
    now = released_at + 2.0 + i * 0.1
    assert ctrl.update(
      now=now, enabled=True, long_active=True, controlled_access=True,
      atc_paused=False, x_turn_info=4, x_dist_to_turn_m=450.0,
      carstate=_cs(80.0, now_s=now, cur_lane=3, lane_cnt=4), radar_state=empty_radar,
    ) == SENTINEL_SPEED_KPH

  # 7) After cooldown: re-arm and verify immediate gasPressed abort + 50/46 kph hysteresis floor!
  t2 = released_at + GAP_COOLDOWN_S + 1.0
  for i in range(22):
    now = t2 + i * 0.1
    ctrl.update(
      now=now, enabled=True, long_active=True, controlled_access=True,
      atc_paused=False, x_turn_info=4, x_dist_to_turn_m=450.0,
      carstate=_cs(52.0, now_s=now, cur_lane=3, lane_cnt=4), radar_state=empty_radar,
    )
  # Gas press -> instant 250.0!
  assert ctrl.update(
    now=t2 + 2.3, enabled=True, long_active=True, controlled_access=True,
    atc_paused=False, x_turn_info=4, x_dist_to_turn_m=450.0,
    carstate=_cs(51.0, now_s=t2 + 2.3, gas=True, cur_lane=3, lane_cnt=4), radar_state=empty_radar,
  ) == SENTINEL_SPEED_KPH

  # Below 50 kph (48 kph) cannot enter!
  t3 = t2 + 2.3 + GAP_COOLDOWN_S + 1.0
  for i in range(25):
    now = t3 + i * 0.1
    assert ctrl.update(
      now=now, enabled=True, long_active=True, controlled_access=True,
      atc_paused=False, x_turn_info=4, x_dist_to_turn_m=450.0,
      carstate=_cs(48.0, now_s=now, cur_lane=3, lane_cnt=4), radar_state=empty_radar,
    ) == SENTINEL_SPEED_KPH
  assert FLOOR_SPEED_KPH == 46.0


def test_audit_fix1_and_fix2_lane_escape_arterial_prepare_7s_cooldown_and_1000m():
  assert COMPLETE_COOLDOWN_S == 7.0
  assert ABORT_COOLDOWN_S == 15.0
  assert MAX_LANE_DIST_M == 1000

  class _MemParams:
    def __init__(self):
      self.store: dict[str, str] = {}
    def get_bool(self, k): return self.store.get(k) == "1"
    def get(self, k): return self.store.get(k)
    def put_nonblocking(self, k, v): self.store[k] = v
    def remove(self, k): self.store.pop(k, None)

  class _FakeSM:
    def __init__(self, now_s: float, dist_m: int, avail: list[int]):
      self.alive = {"carrotNavi": True}
      self.valid = {"carrotNavi": True}
      self.recv_time = {"carrotNavi": now_s}
      self._navi = SimpleNamespace(
        schemaVersion=1,
        connected=True,
        navigationStatus=SimpleNamespace(meta=SimpleNamespace(present=True), guidanceActive=True, offRoute=False),
        laneCurrent=SimpleNamespace(
          meta=SimpleNamespace(present=True, receivedMonoTimeNanos=int(now_s * 1e9)),
          visible=True, count=len(avail), distanceM=dist_m, available=avail, etcInfo=[0] * len(avail),
        ),
      )
    def __getitem__(self, k): return self._navi

  p, pm = _MemParams(), _MemParams()
  p.store[K8_LANE_ESCAPE_PARAM] = "1"
  pub = K8LaneHintPublisher(params_memory=pm)
  ctrl = K8LaneEscapeController(params=p, params_memory=pm)

  # Audit Fix #2: 950m accepted (<=1000m), 1050m rejected
  t0 = 100.0
  pub.update(_FakeSM(t0, 1050, [1, 1, 0, 0]), t0, enabled=True)
  assert K8_LANE_HINT_KEY not in pm.store
  pub.update(_FakeSM(t0, 950, [1, 1, 0, 0]), t0, enabled=True)
  assert K8_LANE_HINT_KEY in pm.store

  def _side(raw: int, avail: bool, d_edge: float):
    return SimpleNamespace(lane_line_info_raw=raw, lane_available=avail, lane_change_available=avail,
                           bsd_hold_counter=0, side_object_detected=False, dist_to_edge=d_edge)

  empty_lead = SimpleNamespace(status=False, dRel=255.0, vRel=0.0, yRel=0.0)
  radar = SimpleNamespace(
    radarErrors=SimpleNamespace(canError=False, radarFault=False, wrongConfig=False, radarUnavailableTemporary=False),
    leadOne=empty_lead, leadTwo=empty_lead, leadLeft=empty_lead, leadRight=empty_lead, leadsLeft=[], leadsRight=[],
  )

  def _cs(now_s: float, *, controlled_access: bool, cur_lane: int = 3, lane_cnt: int = 4):
    return SimpleNamespace(
      vEgo=20.0, canValid=True, vehicleSensorsInvalid=False, steeringPressed=False, brakePressed=False,
      cruiseCancelState=False, steerFaultTemporary=False, steerFaultPermanent=False, gearShifter="drive",
      naviTunnel=False, naviRoundabout=False, leftBlindspot=False, rightBlindspot=False,
      tbtRightRearBlocked=False, tbtRearInputsAvailable=True, laneLineInfoMonoTime=int(now_s * 1e9),
      vehicleNaviCurrentLane=cur_lane, vehicleNaviLaneCount=lane_cnt,
      vehicleNaviControlledAccessRoad=controlled_access, naviMotorway=controlled_access,
      vehicleNaviCurveRoadAllowed=controlled_access,
    )

  l_l3, r_l3 = _side(10, True, 5.7), _side(10, True, 3.5)

  # Audit Fix #1A: Highway (controlled_access=True) + "fork right prepare" -> yields to stock pre_lane!
  for i in range(12):
    d, _ = ctrl.update(
      now=t0 + i * 0.05, carstate=_cs(t0 + i * 0.05, controlled_access=True), radar_state=radar,
      left_side=l_l3, right_side=r_l3, atc_type="fork right prepare", lane_change_state="off",
      lateral_active=True, long_active=True, atc_valid=True, nav_allowed=True,
      lane_change_need_torque=0, driver_enabled=False, stalk_press=0, remote=0,
      next_lane_change=False, desire_disable_count=0, trailer_maneuver_blocked=False,
    )
    assert d == BLINKER_NONE

  # Audit Fix #1B: Arterial (controlled_access=False) + "fork right prepare" -> ARMS cleanly!
  t1 = 101.0
  armed = BLINKER_NONE
  for i in range(12):
    now = t1 + i * 0.05
    d, _ = ctrl.update(
      now=now, carstate=_cs(now, controlled_access=False), radar_state=radar,
      left_side=l_l3, right_side=r_l3, atc_type="fork right prepare", lane_change_state="off",
      lateral_active=True, long_active=True, atc_valid=True, nav_allowed=True,
      lane_change_need_torque=0, driver_enabled=False, stalk_press=0, remote=0,
      next_lane_change=False, desire_disable_count=0, trailer_maneuver_blocked=False,
    )
    if d != BLINKER_NONE:
      armed = d
      t_arm = now
      break
  assert armed == BLINKER_LEFT

  # Clean completion -> 7.0s cooldown (NOT 15s!), allowing calm 2-hop escape!
  ctrl.update(
    now=t_arm + 0.5, carstate=_cs(t_arm + 0.5, controlled_access=False), radar_state=radar,
    left_side=l_l3, right_side=r_l3, atc_type="fork right prepare", lane_change_state="laneChangeStarting",
    lateral_active=True, long_active=True, atc_valid=True, nav_allowed=True,
    lane_change_need_torque=0, driver_enabled=False, stalk_press=0, remote=0,
    next_lane_change=False, desire_disable_count=0, trailer_maneuver_blocked=False,
  )
  ctrl.update(
    now=t_arm + 2.0, carstate=_cs(t_arm + 2.0, controlled_access=False), radar_state=radar,
    left_side=l_l3, right_side=r_l3, atc_type="fork right prepare", lane_change_state="laneChangeFinishing",
    lateral_active=True, long_active=True, atc_valid=True, nav_allowed=True,
    lane_change_need_torque=0, driver_enabled=False, stalk_press=0, remote=0,
    next_lane_change=False, desire_disable_count=0, trailer_maneuver_blocked=False,
  )
  t_done = t_arm + 3.0
  ctrl.update(
    now=t_done, carstate=_cs(t_done, controlled_access=False), radar_state=radar,
    left_side=l_l3, right_side=r_l3, atc_type="fork right prepare", lane_change_state="off",
    lateral_active=True, long_active=True, atc_valid=True, nav_allowed=True,
    lane_change_need_torque=0, driver_enabled=False, stalk_press=0, remote=0,
    next_lane_change=False, desire_disable_count=0, trailer_maneuver_blocked=False,
  )
  assert t_done + COMPLETE_COOLDOWN_S - 0.01 <= ctrl.cooldown_until <= t_done + COMPLETE_COOLDOWN_S + 0.01

  # Active execution ("fork right") ALWAYS blocks!
  t_act = t_done + COMPLETE_COOLDOWN_S + 1.0
  pub.update(_FakeSM(t_act, 150, [1, 1, 0, 0]), t_act, enabled=True)
  for i in range(12):
    d, _ = ctrl.update(
      now=t_act + i * 0.05, carstate=_cs(t_act + i * 0.05, controlled_access=False), radar_state=radar,
      left_side=l_l3, right_side=r_l3, atc_type="fork right", lane_change_state="off",
      lateral_active=True, long_active=True, atc_valid=True, nav_allowed=True,
      lane_change_need_torque=0, driver_enabled=False, stalk_press=0, remote=0,
      next_lane_change=False, desire_disable_count=0, trailer_maneuver_blocked=False,
    )
    assert d == BLINKER_NONE


def test_step3_params_and_ui_json_sync():
  keys_h = (REPO / "openpilot" / "common" / "params_keys.h").read_text(encoding="utf-8")
  for k in ("K8OsmRampSpeed", "K8GapYield"):
    assert f'{{"{k}", {{PERSISTENT, BOOL, "0"}}}}' in keys_h

  settings = json.loads((REPO / "openpilot" / "selfdrive" / "carrot_settings.json").read_text(encoding="utf-8"))
  k8_menu = next(m for m in settings["menu"] if m["id"] == "K8_NOA")
  menu_params = set(k8_menu["groups"][0]["params"])
  for k in ("K8OsmRampSpeed", "K8GapYield"):
    assert k in menu_params
    entry = next(p for p in settings["params"] if p["name"] == k)
    assert entry["default"] == 0 and entry["min"] == 0 and entry["max"] == 1 and entry["control"] == "toggle"


def test_real_k8_samples_rlog_replay_zero_mainline_phantom_brakes():
  """Replay ALL local verified K8 logs/samples/*.zst through K8OsmRampController (0 mainline phantom brakes!)."""
  samples_dir = REPO / "logs" / "samples"
  rlogs = sorted(samples_dir.glob("*.zst"))
  if not rlogs:
    pytest.skip("logs/samples/*.zst not present")
  try:
    import zstandard as zstd
    sys.path.insert(0, str(REPO / "scripts"))
    import extract_rlog
    schema = extract_rlog.load_capnp_schema(extract_rlog.find_log_capnp())
  except Exception as exc:
    pytest.skip(f"capnp/zstd replay unavailable: {exc}")

  db = get_k8_osm_db(DEFAULT_DB_PATH)
  assert db is not None

  phantom_brakes = 0
  off_violations = 0
  ramp_decel_hits = 0
  total_frames = 0

  for p in rlogs:
    raw = zstd.ZstdDecompressor().stream_reader(open(p, "rb")).read()
    ctrl_main = K8OsmRampController(db=db)
    ctrl_live = K8OsmRampController(db=db)
    ctrl_off = K8OsmRampController(db=db)
    lat = lon = hdg = 0.0
    gps_ts = -1e9
    x_turn = -1
    x_dist = 0.0

    for ev in schema.Event.read_multiple_bytes(raw):
      w = ev.which()
      if w == "gpsLocationExternal" or w == "gpsLocation":
        g = getattr(ev, w)
        if getattr(g, "hasFix", False):
          lat = float(g.latitude)
          lon = float(g.longitude)
          hdg = float(g.bearingDeg)
          gps_ts = ev.logMonoTime / 1e9
      elif w == "carrotMan":
        cm = ev.carrotMan
        x_turn = int(getattr(cm, "xTurnInfo", -1))
        x_dist = float(getattr(cm, "xDistToTurn", 0.0))
        clat = float(getattr(cm, "xPosLat", 0.0))
        clon = float(getattr(cm, "xPosLon", 0.0))
        chdg = float(getattr(cm, "xPosAngle", 0.0))
        if 33.0 <= clat <= 39.0 and 124.0 <= clon <= 132.0:
          lat, lon, hdg = clat, clon, chdg
          gps_ts = ev.logMonoTime / 1e9
      elif w == "carState":
        cs = ev.carState
        now = ev.logMonoTime / 1e9
        v_ego = float(cs.vEgo)
        on_ramp = bool(
          getattr(cs, "vehicleNaviCurveIsRamp", False)
          or (getattr(cs, "vehicleNaviCurveRoadAllowed", False)
              and not getattr(cs, "vehicleNaviControlledAccessRoad", False))
        )
        gps_fresh = (0.0 <= now - gps_ts <= 2.0)

        s_off = ctrl_off.update(
          now=now, lat=lat, lon=lon, heading_deg=hdg, gps_fresh=gps_fresh,
          v_ego_mps=v_ego, x_turn_info=x_turn, x_dist_to_turn_m=x_dist,
          on_ramp_can=on_ramp, atc_paused=False, enabled=False,
        )
        if s_off != SENTINEL_SPEED_KPH:
          off_violations += 1

        # Mainline phantom-brake check: when NO fork guidance (x_turn not in 3,4) and NOT on ramp
        s_main = ctrl_main.update(
          now=now, lat=lat, lon=lon, heading_deg=hdg, gps_fresh=gps_fresh,
          v_ego_mps=v_ego, x_turn_info=-1, x_dist_to_turn_m=0.0,
          on_ramp_can=False, atc_paused=False, enabled=True,
        )
        total_frames += 1
        if s_main < SENTINEL_SPEED_KPH:
          phantom_brakes += 1

        # Live ramp decel check (verifies LinkClass 2/3 real IC ramp in 00000586--10 decelerates!)
        s_live = ctrl_live.update(
          now=now, lat=lat, lon=lon, heading_deg=hdg, gps_fresh=gps_fresh,
          v_ego_mps=v_ego, x_turn_info=x_turn, x_dist_to_turn_m=x_dist,
          on_ramp_can=on_ramp, atc_paused=False, enabled=True,
        )
        if s_live < SENTINEL_SPEED_KPH:
          ramp_decel_hits += 1

  assert total_frames > 10_000
  assert off_violations == 0
  assert phantom_brakes == 0, f"Mainline phantom brake detected on {phantom_brakes} frames!"
  assert ramp_decel_hits > 200, f"Expected real IC ramp decel hits in samples, got {ramp_decel_hits}"
