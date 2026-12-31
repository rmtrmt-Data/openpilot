"""Real-class E2E regression tests for ALL Dual-AI Zero-Trust Audit v13 findings on k8_noa_v4.

Covers every Blocker (#1-#5) and Section-3 High/Medium finding using REAL production classes
(DesireHelper, K8OsmRampController, K8OsmExitHintPublisher, K8ExitEdgeReleaseController,
K8LaneEscapeController, K8GapYieldController, OvertakeV2, OvertakeBoostController,
PlannerContextWriter, K8CamLaneEstimator, VehicleGPS, ForkObserver, K8BranchAdapter).
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import time
from types import SimpleNamespace as NS

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
  sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "openpilot") not in sys.path:
  sys.path.insert(0, str(REPO_ROOT / "openpilot"))
if str(REPO_ROOT / "opendbc_repo") not in sys.path:
  sys.path.insert(0, str(REPO_ROOT / "opendbc_repo"))
if str(REPO_ROOT / "scripts") not in sys.path:
  sys.path.insert(0, str(REPO_ROOT / "scripts"))

if sys.platform == "win32":
  import run_upstream_pytest as _rup
  _rup.install_windows_capnp_shim()
  _rup.install_offline_signal_shims()

from openpilot.cereal import car, log
import openpilot.selfdrive.controls.lib.desire_helper as dh_mod
import openpilot.selfdrive.controls.lib.k8_desire_hook as kdh_mod
import openpilot.selfdrive.controls.lib.k8_exit_edge_release as ker_mod
from openpilot.selfdrive.controls.lib.desire_helper import DesireHelper
from openpilot.selfdrive.controls.lib.desire_lib.constants import (
  BLINKER_LEFT,
  BLINKER_NONE,
  BLINKER_RIGHT,
  LaneChangeDirection,
  LaneChangeState,
)
from openpilot.selfdrive.carrot.branch_adapter import K8BranchAdapter
from openpilot.selfdrive.carrot.k8_gap_yield import K8GapYieldController, SENTINEL_SPEED_KPH
from openpilot.selfdrive.carrot.k8_osm_ramp import (
  DEFAULT_DB_PATH,
  K8_OSM_EXIT_HINT_KEY,
  KIND_MOTORWAY_LINK,
  KIND_TRUNK_LINK,
  K8OsmExitHintPublisher,
  K8OsmRampController,
  K8OsmRampDB,
  decode_osm_exit_hint,
  encode_osm_exit_hint,
  get_k8_osm_db,
)
from openpilot.selfdrive.carrot.noa_bridge import NoaConfig
from openpilot.selfdrive.controls.lib.k8_exit_edge_release import (
  K8CalmPreLaneHelper,
  K8ExitEdgeReleaseController,
)
from openpilot.selfdrive.controls.lib.k8_lane_escape import (
  COMPLETE_COOLDOWN_S,
  K8_LANE_ESCAPE_PARAM,
  K8_LANE_HINT_KEY,
  K8LaneEscapeController,
  encode_lane_hint,
)
from openpilot.selfdrive.controls.lib.overtake_boost import OvertakeBoost
from openpilot.selfdrive.controls.lib.overtake_signal import (
  OVERTAKE_SIGNAL_KEY,
  OvertakeSignalWriter,
  PlannerContextWriter,
  SIGNAL_STATE_ACTIVE,
)
from openpilot.selfdrive.controls.lib.overtake_v2 import (
  DIR_LEFT,
  DIR_NONE,
  PHASE_CHANGING_LEFT,
  PHASE_IDLE,
  PHASE_OVERTAKING,
  PHASE_PREBLINK_LEFT,
)
from opendbc.car.hyundai.k8_cam_lane import (
  K8CamLaneEstimator,
  decode_cam_362_fields,
)
from tests.test_k8_overtake_v2 import (
  KPH_TO_MS,
  _enter_overtaking_phase,
  build_system,
  make_carrot_man,
  make_carstate,
  make_lead,
  make_model,
  make_radar,
  make_side,
  warm_up_ready,
)


class _MemParams:
  def __init__(self, values: dict | None = None):
    self.store: dict[str, object] = dict(values or {})

  def get_bool(self, key: str) -> bool:
    v = self.store.get(key, False)
    return v in (True, 1, "1", b"1", "true")

  def get_int(self, key: str) -> int:
    v = self.store.get(key, 0)
    try:
      return int(v)
    except Exception:
      return 0

  def get_float(self, key: str) -> float:
    v = self.store.get(key, 0.0)
    try:
      return float(v)
    except Exception:
      return 0.0

  def get(self, key: str):
    return self.store.get(key, None)

  def put(self, key: str, val: str) -> None:
    self.store[key] = val

  def put_nonblocking(self, key: str, val: str) -> None:
    self.store[key] = val

  def remove(self, key: str) -> None:
    self.store.pop(key, None)


def _make_exit_model(
  g1: float,
  g2: float,
  g4: float,
  *,
  p2: float = 0.85,
  p3: float = 0.05,
  e_std: float = 0.5,
):
  md = log.ModelDataV2.new_message()
  xs = list(range(33))
  re_y = [1.8 + g1] * 33
  for i in range(13, 18):
    re_y[i] = 1.8 + g2
  for i in range(18, 33):
    re_y[i] = 1.8 + g4
  md.laneLines = [
    {"x": xs, "y": [-5.4] * 33},
    {"x": xs, "y": [-1.8] * 33},
    {"x": xs, "y": [1.8] * 33},
    {"x": xs, "y": [5.4] * 33},
  ]
  md.roadEdges = [{"x": xs, "y": [-6.0] * 33}, {"x": xs, "y": re_y}]
  md.laneLineProbs = [0.8, 0.9, p2, p3]
  md.roadEdgeStds = [0.5, e_std]
  md.meta.desireState = [0.0] * 8
  return md


def _make_dh(monkeypatch, params_dict: dict, mem: _MemParams | None = None):
  p = _MemParams(params_dict)
  pm = mem if mem is not None else _MemParams()
  now = [1000.0]
  monkeypatch.setattr(dh_mod, "Params", lambda: p)
  monkeypatch.setattr(dh_mod, "CommandReader", lambda *a, **kw: NS(read=lambda **kw: None))
  monkeypatch.setattr(dh_mod, "read_json", lambda *a: {})
  monkeypatch.setattr(dh_mod.time, "monotonic", lambda: now[0])
  monkeypatch.setattr(kdh_mod.time, "monotonic", lambda: now[0])
  monkeypatch.setattr(kdh_mod, "boottime_ns_to_monotonic_s", lambda ns, n: ns * 1e-9 if ns > 0 else 0.0)
  monkeypatch.setattr(ker_mod, "boottime_ns_to_monotonic_s", lambda ns, n: ns * 1e-9 if ns > 0 else 0.0)
  dh = DesireHelper()
  dh._update_params_periodic = lambda: None
  dh._check_desire_state = lambda *a: None
  dh.laneChangeNeedTorque = 0
  dh.laneChangeDelay = 0.0
  dh.k8_lane_escape = K8LaneEscapeController(params=p, params_memory=pm)
  dh.k8_exit_edge_release = K8ExitEdgeReleaseController(params=p, params_mem=pm)
  return dh, now, p, pm


# ---------------------------------------------------------------------------
# BLOCKER 1: K8LaneEscape real DesireHelper completion cycle -> NO 2-lane sweep
# ---------------------------------------------------------------------------

def test_blocker1_k8_lane_escape_full_desire_helper_completion_blocks_double_sweep(monkeypatch):
  """Real DesireHelper transitions laneChangeFinishing -> preLaneChange when desire_enabled=True.
  K8LaneEscape MUST detect completion, enforce 7.0 s cooldown, and NEVER trigger a 0.25 s 2nd LC!
  """
  pm = _MemParams()
  dh, now, _, _ = _make_dh(monkeypatch, {K8_LANE_ESCAPE_PARAM: True}, mem=pm)
  dh._process_sides = lambda *a: None
  dh.laneLineCheck = 1

  # Ego in rightmost lane (3/3): left dashed clear, right solid edge
  dh.left.lane_available = True
  dh.left.edge_available = True
  dh.left.lane_change_available_geom = True
  dh.left.lane_change_available = True
  dh.left.lane_line_info_raw = 10
  dh.left.lane_line_info_mod = 0
  dh.left.dist_to_edge = 6.0
  dh.left.dist_to_edge_far = 6.0
  dh.left.bsd_hold_counter = 0
  dh.left.side_object_detected = False
  dh.left.lane_exist_count.counter = 10

  dh.right.lane_available = False
  dh.right.lane_change_available = False
  dh.right.lane_line_info_raw = 11
  dh.right.lane_line_info_mod = 1
  dh.right.dist_to_edge = 1.2
  dh.right.bsd_hold_counter = 0
  dh.right.side_object_detected = False

  empty_lead = NS(status=False, dRel=255.0, vRel=0.0, yRel=0.0)
  radar = NS(
    radarErrors=NS(canError=False, radarFault=False, wrongConfig=False, radarUnavailableTemporary=False),
    leadOne=empty_lead, leadTwo=empty_lead, leadLeft=empty_lead, leadRight=empty_lead,
    leadsLeft=[], leadsRight=[],
  )
  cm = NS(
    atcType="none", xDistToTurn=0, xTurnInfo=-1, carrotCmdIndex=0, carrotCmd="", carrotArg="",
    vehicleNaviAtcRequiresLong=True, vehicleNaviAtcBlocked=False,
  )

  def _cs(t_s: float):
    return NS(
      canValid=True, vehicleSensorsInvalid=False, leftBlinker=False, rightBlinker=False,
      leftBlindspot=False, rightBlindspot=False, leftBlindspotOem=False, rightBlindspotOem=False,
      tbtRightRearBlocked=False, tbtRearInputsAvailable=True, vEgo=80.0 / 3.6, aEgo=0.0,
      trailerConnected=False, steeringTorque=0.0, steeringPressed=False, steeringAngleDeg=0.0,
      brakePressed=False, cruiseCancelState=False, steerFaultTemporary=False, steerFaultPermanent=False,
      gearShifter="drive", naviTunnel=False, naviRoundabout=False,
      rightLaneLine=11, leftLaneLine=10, laneLineInfoMonoTime=int((t_s - 0.05) * 1e9),
      turnSignalDriverValid=True, turnSignalDriverDirection=0,
      vehicleNaviCurrentLane=0, vehicleNaviLaneCount=0,
    )

  md = _make_exit_model(1.2, 1.2, 1.2)
  starts = 0
  prev_st = LaneChangeState.off
  saw_finishing = False
  completed_at = None

  for step in range(160):  # 8.0 s total
    now[0] = 1000.0 + step * 0.05
    # Continuously publish hint (as Kakao does before lane index refreshes)
    pm.put_nonblocking(K8_LANE_HINT_KEY, encode_lane_hint(now[0], 400, 3, [1, 2, 0], [0, 0, 0]))
    # Simulate real LC progression: starting -> finishing (prob < 0.02 & ll_prob < 0.01) -> preLaneChange
    in_lc = dh.lane_change_state in (LaneChangeState.laneChangeStarting, LaneChangeState.laneChangeFinishing)
    prob = 0.01 if (in_lc and step >= 22) else 0.5
    if dh.lane_change_state == LaneChangeState.laneChangeStarting and step >= 22:
      dh.lane_change_ll_prob = 0.0
      dh.crossing.since = now[0] - 0.2
    dh.update(
      _cs(now[0]), md, True, prob, cm, radar,
      indicator_valid=True, long_active=True, assistant_valid=True, atc_valid=True,
    )
    cur_st = dh.lane_change_state
    if cur_st == LaneChangeState.laneChangeStarting and prev_st != LaneChangeState.laneChangeStarting:
      starts += 1
    if cur_st == LaneChangeState.laneChangeFinishing:
      saw_finishing = True
    if saw_finishing and cur_st in (LaneChangeState.off, LaneChangeState.preLaneChange) and completed_at is None:
      completed_at = now[0]
    prev_st = cur_st

  assert saw_finishing is True
  assert completed_at is not None
  assert dh.k8_lane_escape.cooldown_until >= completed_at + COMPLETE_COOLDOWN_S - 0.1
  assert starts == 1, f"Expected exactly 1 lane change (blocked 2nd sweep during 7 s cooldown), got {starts}"


def test_blocker1_rounding_tolerance_and_post_cross_non_driver_abort_guard():
  pm = _MemParams()
  p = _MemParams({K8_LANE_ESCAPE_PARAM: True})
  ctrl = K8LaneEscapeController(params=p, params_memory=pm)
  l_side = NS(lane_line_info_raw=10, lane_available=True, lane_change_available=True, bsd_hold_counter=0, side_object_detected=False, dist_to_edge=6.0)
  r_side = NS(lane_line_info_raw=11, lane_available=False, lane_change_available=False, bsd_hold_counter=0, side_object_detected=False, dist_to_edge=1.2)
  empty = NS(status=False, dRel=255.0, vRel=0.0, yRel=0.0)
  radar = NS(radarErrors=NS(canError=False, radarFault=False, wrongConfig=False, radarUnavailableTemporary=False),
             leadOne=empty, leadTwo=empty, leadLeft=empty, leadRight=empty, leadsLeft=[], leadsRight=[])

  def _cs(t_s: float):
    return NS(
      vEgo=22.0, canValid=True, vehicleSensorsInvalid=False, steeringPressed=False, brakePressed=False,
      cruiseCancelState=False, steerFaultTemporary=False, steerFaultPermanent=False, gearShifter="drive",
      naviTunnel=False, naviRoundabout=False, leftBlindspot=False, rightBlindspot=False,
      tbtRightRearBlocked=False, tbtRearInputsAvailable=True, laneLineInfoMonoTime=int(t_s * 1e9),
      vehicleNaviCurrentLane=0, vehicleNaviLaneCount=0,
    )

  # :.3f rounding puts ts_mono 0.0004s ahead of now -> HINT_CLOCK_TOL_S (0.05s) MUST NOT reject!
  t = 500.0004
  pm.put_nonblocking(K8_LANE_HINT_KEY, encode_lane_hint(500.0008, 400, 3, [1, 2, 0], [0, 0, 0]))
  armed = BLINKER_NONE
  for i in range(15):
    now = t + i * 0.05
    pm.put_nonblocking(K8_LANE_HINT_KEY, encode_lane_hint(now + 0.0004, 400, 3, [1, 2, 0], [0, 0, 0]))
    d, ab = ctrl.update(
      now=now, carstate=_cs(now), radar_state=radar, left_side=l_side, right_side=r_side,
      atc_type="none", lane_change_state="off", crossing_since=-1.0,
      lateral_active=True, long_active=True, atc_valid=True, nav_allowed=True,
      lane_change_need_torque=0, driver_enabled=False, stalk_press=0, remote=0,
      next_lane_change=False, desire_disable_count=0, trailer_maneuver_blocked=False,
    )
    assert ab is False
    if d == BLINKER_LEFT:
      armed = d
      break
  assert armed == BLINKER_LEFT

  # Once laneChangeStarting has crossed boundary (crossing_since >= 0.0), non-driver line change MUST NOT counter-steer abort!
  now += 0.05
  l_solid = NS(lane_line_info_raw=11, lane_available=True, lane_change_available=True, bsd_hold_counter=0, side_object_detected=False, dist_to_edge=6.0)
  d2, ab2 = ctrl.update(
    now=now, carstate=_cs(now), radar_state=radar, left_side=l_solid, right_side=r_side,
    atc_type="none", lane_change_state="laneChangeStarting", crossing_since=now - 0.1,
    lateral_active=True, long_active=True, atc_valid=True, nav_allowed=True,
    lane_change_need_torque=0, driver_enabled=False, stalk_press=0, remote=0,
    next_lane_change=False, desire_disable_count=0, trailer_maneuver_blocked=False,
  )
  assert ab2 is False


# ---------------------------------------------------------------------------
# BLOCKER 2: K8OsmRampSpeed (real DB link 16, no cross-link hijack, TBT dropout hold)
#            & K8GapYield (tbtRearInputsAvailable, stale line, smooth <250m release)
# ---------------------------------------------------------------------------

def test_blocker2_osm_ramp_rejects_opposite_side_fork_and_no_hijack_and_tbt_dropout_hold():
  # 1) Real nationwide DB: link diverging right MUST NOT trigger under x_turn_info == 3 (keep-left mainline!)
  db = get_k8_osm_db(DEFAULT_DB_PATH)
  assert db is not None and len(db.links) > 100
  # Construct synthetic right-diverging ramp (+18 deg heading departure & +12m right shift)
  syn_right_ramp = K8OsmRampDB([
    (
      KIND_MOTORWAY_LINK,
      260,
      (
        (35.1500, 126.8500, 10.0, 0.0),
        (35.1507, 126.8503, 22.0, 82.0),
        (35.1513, 126.8508, 35.0, 165.0),
      ),
      ((150.0, 40.0),),
    ),
    # Parallel adjacent link 12m right (simulates merge ramp) with sharp R=25m apex
    (
      KIND_TRUNK_LINK,
      200,
      (
        (35.1490, 126.85012, 0.0, 0.0),
        (35.1498, 126.85012, 0.0, 90.0),
      ),
      ((50.0, 25.0),),
    ),
  ])
  ctrl = K8OsmRampController(db=syn_right_ramp)

  # x_turn_info == 3 (left fork / keep-left mainline) approaching right-diverging ramp -> MUST return 250.0!
  spd_wrong_side = ctrl.update(
    now=10.0, lat=35.1483, lon=126.8500, heading_deg=0.0, gps_fresh=True,
    v_ego_mps=28.0, x_turn_info=3, x_dist_to_turn_m=190.0, on_ramp_can=False,
    atc_paused=False, enabled=True,
  )
  assert spd_wrong_side == SENTINEL_SPEED_KPH

  # x_turn_info == 4 (right fork) approaching right-diverging ramp -> latches link 0 (NOT parallel link 1!)
  spd_la1 = ctrl.update(
    now=20.0, lat=35.1483, lon=126.8500, heading_deg=0.0, gps_fresh=True,
    v_ego_mps=28.0, x_turn_info=4, x_dist_to_turn_m=190.0, on_ramp_can=False,
    atc_paused=False, enabled=True,
  )
  assert spd_la1 < SENTINEL_SPEED_KPH
  assert ctrl._latch is not None and ctrl._latch[0] == 0

  # Next tick right beside parallel link 1 (s=0..10m on link 1, still approaching link 0): MUST NOT hijack to link 1!
  spd_la2 = ctrl.update(
    now=23.5, lat=35.1491, lon=126.8500, heading_deg=0.0, gps_fresh=True,
    v_ego_mps=25.0, x_turn_info=4, x_dist_to_turn_m=100.0, on_ramp_can=False,
    atc_paused=False, enabled=True,
  )
  assert ctrl._latch is not None and ctrl._latch[0] == 0

  # K8_CAN_SPEC 3.8: TBT drops out (x_turn_info=-1) at 60m before fork for 4.5 s -> MUST HOLD smooth decel!
  for step in range(1, 45):  # 4.4 s (< 5.0 s TBT_DROPOUT_HOLD_S)
    t_now = 23.5 + step * 0.1
    s_hold = ctrl.update(
      now=t_now, lat=35.14945, lon=126.8500, heading_deg=0.0, gps_fresh=True,
      v_ego_mps=20.0, x_turn_info=-1, x_dist_to_turn_m=0.0, on_ramp_can=False,
      atc_paused=False, enabled=True,
    )
    assert s_hold < 100.0

  # Also test real link 16 from k8_osm_kr.bin.zlib: keep-left mainline (x_turn_info=3) MUST NOT falsely decelerate
  # if link 16 departs rightward relative to vehicle heading.
  _, _, ancs16, _ = db.links[16]
  if len(ancs16) >= 2:
    lat0, lon0, hdg0, _ = ancs16[0]
    lat1, lon1, hdg1, _ = ancs16[1]
    from openpilot.selfdrive.carrot.k8_osm_ramp import _signed_angle_diff_deg
    turn_sign = _signed_angle_diff_deg(hdg0, hdg1)
    if abs(turn_sign) >= 12.0:
      wrong_turn = 3 if turn_sign > 0 else 4
      ctrl_real = K8OsmRampController(db=db)
      # Position 100m behind start node along hdg0
      import math
      r_rad = math.radians(hdg0)
      lat_b = lat0 - (100.0 * math.cos(r_rad)) / 111320.0
      lon_b = lon0 - (100.0 * math.sin(r_rad)) / (111320.0 * math.cos(math.radians(lat0)))
      assert ctrl_real.update(
        now=100.0, lat=lat_b, lon=lon_b, heading_deg=hdg0, gps_fresh=True,
        v_ego_mps=27.8, x_turn_info=wrong_turn, x_dist_to_turn_m=100.0, on_ramp_can=False,
        atc_paused=False, enabled=True,
      ) == SENTINEL_SPEED_KPH


def test_blocker2_gap_yield_blocks_bsd_dropout_stale_line_and_smoothly_releases_at_250m():
  ctrl = K8GapYieldController()
  empty_radar = NS(leadLeft=NS(status=False), leadRight=NS(status=False), leadsLeft=[], leadsRight=[])

  def _cs(now_s: float, *, v_kph: float = 80.0, r_line: int = 10, rear_avail: bool = True,
          tbt_rear_blk: bool = False, r_bsd: bool = False, line_age: float = 0.05):
    return NS(
      vEgo=v_kph / 3.6, canValid=True, vehicleSensorsInvalid=False,
      gasPressed=False, brakePressed=False, steeringPressed=False, gearShifter="drive",
      leftLaneLine=10, rightLaneLine=r_line, laneLineInfoMonoTime=int((now_s - line_age) * 1e9),
      leftBlindspot=False, rightBlindspot=r_bsd,
      tbtRearInputsAvailable=rear_avail, tbtRightRearBlocked=tbt_rear_blk,
      vehicleNaviCurrentLane=2, vehicleNaviLaneCount=3,
    )

  # 1) Empty highway BSD 0x1BA dropout (tbtRearInputsAvailable=False, tbtRightRearBlocked=True fail-closed!) -> NEVER yields!
  for i in range(40):
    now = 10.0 + i * 0.1
    assert ctrl.update(
      now=now, enabled=True, long_active=True, controlled_access=True, atc_paused=False,
      x_turn_info=4, x_dist_to_turn_m=600.0,
      carstate=_cs(now, rear_avail=False, tbt_rear_blk=True),
      radar_state=empty_radar, atc_active=True, radar_fresh=True,
    ) == SENTINEL_SPEED_KPH

  # 2) Stale laneLineInfoMonoTime (0.50 s > 0.35 s), atc_active=False, or radar_fresh=False -> NEVER yields!
  for bad_kw in (
    dict(line_age=0.50, atc_active=True, radar_fresh=True),
    dict(line_age=0.05, atc_active=False, radar_fresh=True),
    dict(line_age=0.05, atc_active=True, radar_fresh=False),
  ):
    for i in range(30):
      now = 20.0 + i * 0.1
      assert ctrl.update(
        now=now, enabled=True, long_active=True, controlled_access=True, atc_paused=False,
        x_turn_info=4, x_dist_to_turn_m=600.0,
        carstate=_cs(now, r_bsd=True, line_age=bad_kw["line_age"]),
        radar_state=empty_radar, atc_active=bad_kw["atc_active"], radar_fresh=bad_kw["radar_fresh"],
      ) == SENTINEL_SPEED_KPH

  # 3) Arm normally, tolerate 2-frame (0.10 s < 0.25 s) camera line flicker, then cross 250 m -> SMOOTH release (+3 kph/s, NO 250 jump!)
  t0 = 40.0
  for i in range(35):  # 2.0s hold + 1.5s active decel (~77 kph)
    now = t0 + i * 0.1
    s = ctrl.update(
      now=now, enabled=True, long_active=True, controlled_access=True, atc_paused=False,
      x_turn_info=4, x_dist_to_turn_m=300.0,
      carstate=_cs(now, r_bsd=True), radar_state=empty_radar, atc_active=True, radar_fresh=True,
    )
  assert 72.0 <= s < 79.0

  # 0.10 s camera line blink (r_line=0) stays ACTIVE (does not jump to 250!)
  s_blink = ctrl.update(
    now=t0 + 3.55, enabled=True, long_active=True, controlled_access=True, atc_paused=False,
    x_turn_info=4, x_dist_to_turn_m=280.0,
    carstate=_cs(t0 + 3.55, r_line=0, r_bsd=True), radar_state=empty_radar, atc_active=True, radar_fresh=True,
  )
  assert 72.0 <= s_blink < 80.0

  # Cross <250m boundary -> MUST enter RELEASING and ramp up smoothly (NOT jump to 250.0 on 1st tick!)
  s_240 = ctrl.update(
    now=t0 + 3.65, enabled=True, long_active=True, controlled_access=True, atc_paused=False,
    x_turn_info=4, x_dist_to_turn_m=240.0,
    carstate=_cs(t0 + 3.65, r_bsd=True), radar_state=empty_radar, atc_active=True, radar_fresh=True,
  )
  assert s_240 < 80.0 and s_240 >= s_blink - 1e-6


# ---------------------------------------------------------------------------
# BLOCKER 3: Zero OSM DB load in 20 Hz modeld (K8OsmExitHint RAM IPC) + UnknownKeyName safety
# ---------------------------------------------------------------------------

def test_blocker3_mode2_uses_ram_ipc_without_loading_osm_in_modeld(monkeypatch):
  pm = _MemParams()
  # Verify params_keys.h registers K8OsmExitHint with CLEAR_ON_MANAGER_START | DONT_LOG
  hdr = (REPO_ROOT / "openpilot" / "common" / "params_keys.h").read_text(encoding="utf-8")
  assert '{"K8OsmExitHint", {CLEAR_ON_MANAGER_START | DONT_LOG, STRING}}' in hdr

  # Synthetic right-exit national trunk_link DB lives ONLY in carrot_serv publisher!
  syn_db = K8OsmRampDB([(KIND_TRUNK_LINK, 180, ((35.1500, 126.8202, 95.0, 0.0),), ((80.0, 55.0),))])
  pub = K8OsmExitHintPublisher(params_mem=pm, db=syn_db)

  dh, now, _, _ = _make_dh(monkeypatch, {"K8ExitEdgeRelease": 2}, mem=pm)
  dh.laneLineCheck = 1

  cs = car.CarState.new_message(
    canValid=True, vehicleSensorsInvalid=False, gearShifter="drive", vEgo=65.0 / 3.6,
    tbtRearInputsAvailable=True, tbtRightRearBlocked=False,
    leftBlindspot=False, rightBlindspot=False, leftBlindspotOem=False, rightBlindspotOem=False,
    leftLaneLine=10, rightLaneLine=11, vehicleNaviControlledAccessRoad=False,
    speedLimit=80, vehicleNaviJunctionType=1,
    brakePressed=False, steeringPressed=False, cruiseCancelState=False,
    steerFaultTemporary=False, steerFaultPermanent=False, naviTunnel=False, naviRoundabout=False,
  )
  radar = log.RadarState.new_message()
  nav = NS(
    atcType="fork right", xTurnInfo=4, xDistToTurn=90.0, nRoadLimitSpeed=80,
    xPosLat=35.1500, xPosLon=126.8200, xPosAngle=90.0,
    positionFixMonoTime=int(now[0] * 1e9), positionHeadingValid=True,
    carrotCmdIndex=0, carrotCmd="", carrotArg="",
    vehicleNaviAtcBlocked=False, vehicleNaviAtcRequiresLong=True,
  )

  # Publisher writes RAM hint in carrot_serv process -> DesireHelper reads RAM hint at 5Hz with ZERO DB load!
  md_narrow = _make_exit_model(1.5, 1.5, 1.5)
  md_open = _make_exit_model(3.3, 3.4, 3.9)
  for _ in range(10):
    now[0] += 0.05
    cs.laneLineInfoMonoTime = int((now[0] - 0.01) * 1e9)
    pub.update(
      now=now[0], enabled_mode=2, controlled_access=False,
      x_turn_info=4, x_dist_to_turn_m=90.0,
      lat=35.1500, lon=126.8200, heading_deg=90.0, gps_fresh=True,
    )
    dh.update(cs, md_narrow, True, 0.5, nav, radar, atc_valid=True, indicator_valid=True, long_active=True)
  assert dh.lane_change_state == LaneChangeState.preLaneChange

  for _ in range(5):
    now[0] += 0.05
    cs.laneLineInfoMonoTime = int((now[0] - 0.01) * 1e9)
    pub.update(
      now=now[0], enabled_mode=2, controlled_access=False,
      x_turn_info=4, x_dist_to_turn_m=90.0,
      lat=35.1500, lon=126.8200, heading_deg=90.0, gps_fresh=True,
    )
    dh.update(cs, md_open, True, 0.5, nav, radar, atc_valid=True, indicator_valid=True, long_active=True)

  assert dh.lane_change_state == LaneChangeState.laneChangeStarting
  assert dh.k8_exit_edge_release._osm_db is None
  assert dh.k8_exit_edge_release._osm_db_loaded is False

  # Hint codec + TTL expiry (>1.0 s stale) -> fail-closed!
  parsed = decode_osm_exit_hint(encode_osm_exit_hint(100.0, True))
  assert parsed == (100.0, True)
  pm.put(K8_OSM_EXIT_HINT_KEY, encode_osm_exit_hint(100.0, True))
  dh.k8_exit_edge_release._last_hint_read = -1e9
  assert dh.k8_exit_edge_release._read_osm_exit_hint(100.5) is True
  dh.k8_exit_edge_release._last_hint_read = -1e9
  assert dh.k8_exit_edge_release._read_osm_exit_hint(101.2) is False


def test_blocker3_carstate_configure_catches_unknown_key_name_and_cam_lane_guards():
  class UnknownKeyName(Exception):
    pass

  class _BrokenParams:
    def get_bool(self, key: str):
      raise UnknownKeyName(key)

    def get_int(self, key: str):
      raise UnknownKeyName(key)

  est = K8CamLaneEstimator(wrapped=False)
  cs_obj = NS(op_params=_BrokenParams(), navi_profile=None, navi_fork_atc=False, vehicle_gps=NS(allow_single_repeat=True))
  # MUST NOT raise UnknownKeyName and MUST fail closed to OFF!
  est.configure_carstate(cs_obj)
  assert est.enabled is False
  assert cs_obj.vehicle_gps.allow_single_repeat is False

  # 4-bit quality > 3 rejected
  kL, kR, _ = decode_cam_362_fields(0, 0, 1, 1, 3, 3, 1, 0, 4, 3, 18, 18)
  assert kL == -1

  # apply_to_carstate resets estimator when stock vehicleNaviCurrentLane != 0
  est.set_enabled(True)
  est._confirmed = (2, 4)
  ret = NS(vehicleNaviCurrentLane=2, vehicleNaviLaneCount=4, steeringAngleDeg=0.0, vEgo=20.0)
  est.apply_to_carstate(ret, None, None, None, 10_000_000_000, 0)
  assert est._confirmed == (0, 0)


# ---------------------------------------------------------------------------
# BLOCKER 4: K8ExitEdgeRelease deadlock/1-tick OFF/driver torque + OvertakeV2 steer + Boost cap
# ---------------------------------------------------------------------------

def test_blocker4_exit_release_no_deadlock_with_prelane_p3_and_1tick_off_and_no_driver_hijack(monkeypatch):
  # (A) AtcPreLaneChange=1 + laneLineProbs[3]=0.85 (outer exit line visible!) -> MUST NOT deadlock!
  dh, now, p, _ = _make_dh(monkeypatch, {"K8ExitEdgeRelease": 1})
  dh.atcPreLaneChange = True
  dh.laneLineCheck = 2
  cs = car.CarState.new_message(
    canValid=True, vehicleSensorsInvalid=False, gearShifter="drive", vEgo=85.0 / 3.6,
    tbtRearInputsAvailable=True, tbtRightRearBlocked=False,
    leftBlindspot=False, rightBlindspot=False, leftBlindspotOem=False, rightBlindspotOem=False,
    leftLaneLine=10, rightLaneLine=11, vehicleNaviControlledAccessRoad=True,
    speedLimit=100, vehicleNaviJunctionType=1,
    brakePressed=False, steeringPressed=False, cruiseCancelState=False,
    steerFaultTemporary=False, steerFaultPermanent=False, naviTunnel=False, naviRoundabout=False,
  )
  radar = log.RadarState.new_message()
  nav = NS(
    atcType="fork right", xTurnInfo=4, xDistToTurn=140.0, nRoadLimitSpeed=100,
    xPosLat=35.15, xPosLon=126.82, xPosAngle=90.0, positionFixMonoTime=int(now[0] * 1e9),
    positionHeadingValid=True, carrotCmdIndex=0, carrotCmd="", carrotArg="",
    vehicleNaviAtcBlocked=False, vehicleNaviAtcRequiresLong=True,
  )
  md_narrow = _make_exit_model(1.5, 1.5, 1.5, p3=0.85)
  md_open = _make_exit_model(3.2, 3.3, 3.8, p3=0.85)
  for _ in range(10):
    now[0] += 0.05
    cs.laneLineInfoMonoTime = int((now[0] - 0.01) * 1e9)
    dh.update(cs, md_narrow, True, 0.5, nav, radar, atc_valid=True, indicator_valid=True, long_active=True)
  for _ in range(5):
    now[0] += 0.05
    cs.laneLineInfoMonoTime = int((now[0] - 0.01) * 1e9)
    dh.update(cs, md_open, True, 0.5, nav, radar, atc_valid=True, indicator_valid=True, long_active=True)
  assert dh.lane_change_state == LaneChangeState.laneChangeStarting
  assert dh.k8_exit_edge_release._active_owned is True  # synchronous confirm_started on tick 1!

  # (B) Live toggle OFF on the VERY NEXT tick (tick 1 after start!) -> MUST abort immediately!
  p.store["K8ExitEdgeRelease"] = 0
  dh.k8_exit_edge_release._last_param_check = -1e9  # force immediate param refresh on next tick
  now[0] += 0.05
  cs.laneLineInfoMonoTime = int((now[0] - 0.01) * 1e9)
  dh.update(cs, md_open, True, 0.5, nav, radar, atc_valid=True, indicator_valid=True, long_active=True)
  assert dh.lane_change_state == LaneChangeState.off
  assert dh.auto_turn_signal == LaneChangeDirection.none

  # (C) Driver torque-initiated lane change while armed MUST NOT be hijacked/aborted by K8ExitEdgeRelease!
  dh2, now2, _, _ = _make_dh(monkeypatch, {"K8ExitEdgeRelease": 1})
  dh2.laneChangeNeedTorque = 1  # requires driver torque -> K8ExitEdgeRelease does not own start
  dh2.laneLineCheck = 0
  cs2 = car.CarState.new_message(
    canValid=True, vehicleSensorsInvalid=False, gearShifter="drive", vEgo=85.0 / 3.6,
    tbtRearInputsAvailable=True, tbtRightRearBlocked=False,
    leftBlindspot=False, rightBlindspot=False, leftBlindspotOem=False, rightBlindspotOem=False,
    leftLaneLine=10, rightLaneLine=11, vehicleNaviControlledAccessRoad=True,
    speedLimit=100, vehicleNaviJunctionType=1,
    brakePressed=False, steeringPressed=True, steeringTorque=-150.0, cruiseCancelState=False,
    steerFaultTemporary=False, steerFaultPermanent=False, naviTunnel=False, naviRoundabout=False,
  )
  for _ in range(15):
    now2[0] += 0.05
    cs2.laneLineInfoMonoTime = int((now2[0] - 0.01) * 1e9)
    dh2.update(cs2, md_open, True, 0.5, nav, radar, atc_valid=True, indicator_valid=True, long_active=True)
  assert dh2.lane_change_state == LaneChangeState.laneChangeStarting
  assert dh2.k8_exit_edge_release._active_owned is False
  # Next tick with steeringPressed=True MUST NOT abort driver's own lane change!
  now2[0] += 0.05
  cs2.laneLineInfoMonoTime = int((now2[0] - 0.01) * 1e9)
  dh2.update(cs2, md_open, True, 0.5, nav, radar, atc_valid=True, indicator_valid=True, long_active=True)
  assert dh2.lane_change_state == LaneChangeState.laneChangeStarting


def test_blocker4_mode2_rejects_speeding_on_60kph_road_and_left_side_osm_ramp():
  # Mode 2 road limit MUST strictly require road_limit >= 70 (no v_kph >= 70 speeding bypass!),
  # and MUST trust carrotMan.nRoadLimitSpeed (60) over stale carstate.speedLimit (100, 0x1FA)!
  syn_right = K8OsmRampDB([(KIND_TRUNK_LINK, 180, ((35.1500, 126.8202, 95.0, 0.0),), ((80.0, 55.0),))])
  syn_left = K8OsmRampDB([(KIND_TRUNK_LINK, 180, ((35.1502, 126.8202, 65.0, 0.0),), ((80.0, 55.0),))])
  # Left-side ramp (-25 deg heading, cross < -6m) MUST be rejected by require_right_exit=True!
  assert syn_left.find_nearby_link_start(35.1500, 126.8200, 90.0, require_right_exit=True) is None
  assert syn_right.find_nearby_link_start(35.1500, 126.8200, 90.0, require_right_exit=True) is not None

  ctrl = K8ExitEdgeReleaseController(_MemParams({"K8ExitEdgeRelease": 2}), osm_db=syn_right)
  cs = NS(
    vEgo=78.0 / 3.6, canValid=True, vehicleSensorsInvalid=False, gearShifter="drive",
    brakePressed=False, steeringPressed=False, cruiseCancelState=False,
    steerFaultTemporary=False, steerFaultPermanent=False, naviTunnel=False, naviRoundabout=False,
    rightBlindspot=False, rightBlindspotOem=False, tbtRightRearBlocked=False, tbtRearInputsAvailable=True,
    rightLaneLine=11, laneLineInfoMonoTime=int(100.0 * 1e9),
    speedLimit=100, vehicleNaviJunctionType=1,
  )
  nav = NS(
    atcType="fork right", xTurnInfo=4, xDistToTurn=90.0, nRoadLimitSpeed=60,
    xPosLat=35.1500, xPosLon=126.8200, xPosAngle=90.0, positionFixMonoTime=int(100.0 * 1e9),
    positionHeadingValid=True,
  )
  r_side = NS(lane_line_info_raw=11, bsd_hold_counter=0, side_object_detected=False)
  radar = log.RadarState.new_message()
  md_n = _make_exit_model(1.5, 1.5, 1.5)
  md_o = _make_exit_model(3.3, 3.4, 3.9)
  for i in range(10):
    now = 100.0 + i * 0.05
    cs.laneLineInfoMonoTime = int((now - 0.01) * 1e9)
    nav.positionFixMonoTime = int((now - 0.01) * 1e9)
    rel, _ = ctrl.update(
      now=now, carstate=cs, modeldata=md_n, radar_state=radar, carrot_man=nav, right_side=r_side,
      atc_type="fork right", blinker_state=BLINKER_RIGHT, atc_lane_change_only=True, earlier_exit=False,
      controlled_access=False, lane_change_state=LaneChangeState.preLaneChange, crossing_since=-1.0,
      lateral_active=True, long_active=True, atc_valid=True, indicator_valid=True, nav_allowed=True,
      lane_change_need_torque=0, driver_enabled=False, stalk_press=0, remote=0,
      next_lane_change=False, atc_repeat_crossed=False, desire_disable_count=0,
      trailer_maneuver_blocked=False, overtake_busy=False,
    )
    assert rel is False
  for i in range(10):
    now = 100.5 + i * 0.05
    cs.laneLineInfoMonoTime = int((now - 0.01) * 1e9)
    nav.positionFixMonoTime = int((now - 0.01) * 1e9)
    rel, _ = ctrl.update(
      now=now, carstate=cs, modeldata=md_o, radar_state=radar, carrot_man=nav, right_side=r_side,
      atc_type="fork right", blinker_state=BLINKER_RIGHT, atc_lane_change_only=True, earlier_exit=False,
      controlled_access=False, lane_change_state=LaneChangeState.preLaneChange, crossing_since=-1.0,
      lateral_active=True, long_active=True, atc_valid=True, indicator_valid=True, nav_allowed=True,
      lane_change_need_torque=0, driver_enabled=False, stalk_press=0, remote=0,
      next_lane_change=False, atc_repeat_crossed=False, desire_disable_count=0,
      trailer_maneuver_blocked=False, overtake_busy=False,
    )
    assert rel is False


def test_blocker4_overtake_v2_blocks_entry_on_steering_pressed_and_post_cross_jitter_and_cooldown():
  # 1) steeringPressed=True MUST block overtake entry (zero 1-tick phantom blinker!)
  clock, _, _, ov, _ = build_system(mode=1, auto_blinker=2, kick=True)
  for _ in range(70):
    clock.step(0.05)
    out = ov.update(
      carstate=make_carstate(clock, steeringPressed=True),
      modeldata=make_model(),
      radarstate=make_radar(lead_one=make_lead(status=True, dRel=40.0, vLead=75.0 * KPH_TO_MS)),
      carrot_man=make_carrot_man(),
      lateral_active=True, long_active=True, lane_change_state="off",
      left_side=make_side(), right_side=make_side(), kick_supported=True,
    )
    assert out.phase == PHASE_IDLE
    assert out.auto_turn_signal_dir == DIR_NONE

  # 2) Post-cross auxiliary carrotMan jitter (core_sensors_valid=True, sensors_valid=False) MUST NOT yank steering!
  clock2, _, _, ov2, _ = build_system(mode=1, auto_blinker=2, kick=True)
  warm_up_ready(clock2, ov2, duration_s=3.5, kick_supported=True)
  ov2.state.phase = PHASE_CHANGING_LEFT
  ov2.state.crossed_boundary = True
  ov2.state.return_pending = True
  clock2.step(0.05)
  out_jit = ov2.update(
    carstate=make_carstate(clock2),
    modeldata=make_model(),
    radarstate=make_radar(),
    carrot_man=make_carrot_man(),
    lateral_active=True, long_active=True, lane_change_state="laneChangeStarting",
    left_side=make_side(), right_side=make_side(), kick_supported=True,
    sensors_valid=False, core_sensors_valid=True,
  )
  assert out_jit.abort_lane_change is False
  assert ov2.state.return_pending is False

  # 3) Stale carState (core_sensors_valid=False) STILL aborts immediately even after cross!
  ov2.state.phase = PHASE_CHANGING_LEFT
  ov2.state.crossed_boundary = True
  clock2.step(0.05)
  out_core_stale = ov2.update(
    carstate=make_carstate(clock2),
    modeldata=make_model(),
    radarstate=make_radar(),
    carrot_man=make_carrot_man(),
    lateral_active=True, long_active=True, lane_change_state="laneChangeStarting",
    left_side=make_side(), right_side=make_side(), kick_supported=True,
    sensors_valid=False, core_sensors_valid=False,
  )
  assert out_core_stale.abort_lane_change is True


def test_blocker4_overtake_boost_respects_k8_gap_and_masked_navi_curve_and_2km_fork():
  pm = _MemParams()
  p = _MemParams({"OvertakeV2Mode": 1, "OvertakeV2BoostKph": 20})
  t_box = [200.0]
  boost = OvertakeBoost(params=p, params_memory=pm, clock=lambda: t_box[0])
  writer = OvertakeSignalWriter(params_memory=pm, clock=lambda: t_box[0])
  writer.publish(mode=1, state=SIGNAL_STATE_ACTIVE, session_id=1, session_start_mono=199.0, boost_kph=20.0, force=True, now=200.0)

  def _make_sm(desired_src: str, desired_spd: float, *, cm_curve: float = 0.0, cs_curve: float = 0.0, x_turn: int = -1, x_dist: float = 0.0):
    now = t_box[0]
    data = {
      "carState": NS(
        vEgo=100.0 / 3.6, vCluRatio=1.0, canValid=True, canTimeout=False,
        vehicleSensorsInvalid=False, trailerConnected=False, cruiseCancelState=False,
        paddleStopActive=False, standstill=False, brakePressed=False, gasPressed=False,
        espActive=False, carFaultedNonCritical=False, gearShifter="drive",
        fcw=False, stockFcw=False, stockAeb=False,
        naviMotorway=True, vehicleNaviControlledAccessRoad=True,
        vehicleNaviCurveDistance=120.0 if cs_curve > 0 else 0.0,
        vehicleNaviCurveTargetSpeed=cs_curve,
        vehicleNaviCurveSpeed=cs_curve,
        vehicleNaviCurveIsRamp=(cs_curve > 0),
      ),
      "carControl": NS(longActive=True, latActive=True),
      "selfdriveState": NS(enabled=True),
      "radarState": NS(leadOne=NS(status=False, dRel=255.0, vLead=30.0, aLeadK=0.0)),
      "modelV2": NS(meta=NS(laneChangeState="off")),
      "carrotMan": NS(
        desiredSource=desired_src, desiredSpeed=desired_spd, vTurnSpeed=250.0,
        nRoadLimitSpeed=100, xSpdType=-1, xSpdDist=0.0, xTurnInfo=x_turn, xDistToTurn=x_dist,
        vehicleNaviSectionActive=False, trafficState=0,
        vehicleNaviCurveCurrentSpeed=cm_curve,
      ),
    }

    class _SM:
      def __init__(self):
        self.alive = {k: True for k in data}
        self.valid = {k: True for k in data}
        self.recv_time = {k: now for k in data}

      def __getitem__(self, k):
        return data[k]

    return _SM()

  carrot = NS(xState="cruise", trafficState="none", v_cruise=100.0 * KPH_TO_MS)

  # 1) "road" (100 kph) masks "hda_curve" (105 kph) -> boost ramps cleanly to 105 kph (NEVER 120 kph!)
  max_seen = 0.0
  for _ in range(120):
    t_box[0] += 0.05
    writer.publish(mode=1, state=SIGNAL_STATE_ACTIVE, session_id=1, session_start_mono=199.0, boost_kph=20.0, force=True, now=t_box[0])
    out_kph, _ = boost.apply(
      sm=_make_sm("road", 100.0, cm_curve=105.0, cs_curve=105.0),
      carrot=carrot,
      raw_base_v_cruise_kph=100.0,
      carrot_v_cruise_kph=100.0,
      v_cruise_ms=100.0 * KPH_TO_MS,
      now=t_box[0],
    )
    assert out_kph <= 105.0 + 1e-6
    max_seen = max(max_seen, out_kph)
  assert 104.0 <= max_seen <= 105.0

  # 2) desiredSource == "k8_gap" (92 kph < 100 kph) -> MUST cancel boost immediately via REAL_DECEL_SOURCES!
  t_box[0] += 0.05
  out_gap, _ = boost.apply(
    sm=_make_sm("k8_gap", 92.0),
    carrot=carrot,
    raw_base_v_cruise_kph=100.0,
    carrot_v_cruise_kph=100.0,
    v_cruise_ms=100.0 * KPH_TO_MS,
    now=t_box[0],
  )
  assert out_gap == pytest.approx(100.0)
  assert boost.last_reason == "local_cancel:carrot_decel:k8_gap"

  # 3) Route fork within 2000m (xTurnInfo=4, xDistToTurn=1500m) -> MUST cancel boost!
  boost2 = OvertakeBoost(params=p, params_memory=pm, clock=lambda: t_box[0])
  writer.publish(mode=1, state=SIGNAL_STATE_ACTIVE, session_id=2, session_start_mono=t_box[0], boost_kph=20.0, force=True, now=t_box[0])
  out_fork, _ = boost2.apply(
    sm=_make_sm("road", 100.0, x_turn=4, x_dist=1500.0),
    carrot=carrot,
    raw_base_v_cruise_kph=100.0,
    carrot_v_cruise_kph=100.0,
    v_cruise_ms=100.0 * KPH_TO_MS,
    now=t_box[0],
  )
  assert out_fork == pytest.approx(100.0)
  assert boost2.last_reason == "local_cancel:route_fork_2km"


# ---------------------------------------------------------------------------
# SECTION 3: CalmPreLane, PlannerContext rising edge, HUD Screen 8, Signed wall_dist
# ---------------------------------------------------------------------------

def test_section3_calm_pre_lane_gating_orphan_clear_and_monotonic_distances():
  # K8CamLaneIndex alone MUST NOT implicitly enable K8CalmPreLaneHelper!
  calm_cam_only = K8CalmPreLaneHelper(_MemParams({"K8CamLaneIndex": True}))
  assert calm_cam_only.filter_direction(
    now=100.0, pre_lane_direction=BLINKER_RIGHT,
    carstate=NS(vehicleNaviCurrentLane=1, vehicleNaviLaneCount=3),
    carrot_man=NS(xDistToTurn=1800.0), controlled_access=True,
    lane_change_state="off", atc_pre_lane_move=False, driver_enabled=False,
  ) == BLINKER_RIGHT
  assert calm_cam_only.enabled is False

  # With K8LaneEscape=True: monotonic distances (1-lane=1000m, unknown=1000m, 2+-lane=1500m) + abort clears orphan flag!
  calm = K8CalmPreLaneHelper(_MemParams({"K8LaneEscape": True}))
  # Unknown lane at 1100m -> blocked (<=1000m, NOT >1-lane 1200m!)
  assert calm.filter_direction(
    now=100.0, pre_lane_direction=BLINKER_RIGHT,
    carstate=NS(canValid=True, vehicleNaviCurrentLane=0, vehicleNaviLaneCount=0),
    carrot_man=NS(atcType="fork right prepare", xDistToTurn=1100.0), controlled_access=True,
    lane_change_state="off", atc_pre_lane_move=False, driver_enabled=False,
  ) == BLINKER_NONE
  # 2 lanes to move at 1400m -> allowed (<=1500m)
  assert calm.filter_direction(
    now=101.0, pre_lane_direction=BLINKER_RIGHT,
    carstate=NS(canValid=True, vehicleNaviCurrentLane=1, vehicleNaviLaneCount=3),
    carrot_man=NS(atcType="fork right prepare", xDistToTurn=1400.0), controlled_access=True,
    lane_change_state="off", atc_pre_lane_move=False, driver_enabled=False,
  ) == BLINKER_RIGHT
  # Simulate laneChangeStarting -> aborted directly to off -> MUST clear _prev_was_hw_pre_lane (no orphan!)
  calm.filter_direction(
    now=102.0, pre_lane_direction=BLINKER_RIGHT,
    carstate=NS(canValid=True, vehicleNaviCurrentLane=1, vehicleNaviLaneCount=3),
    carrot_man=NS(atcType="fork right prepare", xDistToTurn=1350.0), controlled_access=True,
    lane_change_state="laneChangeStarting", atc_pre_lane_move=True, driver_enabled=False,
  )
  assert calm._prev_was_hw_pre_lane is True
  calm.filter_direction(
    now=102.05, pre_lane_direction=BLINKER_NONE,
    carstate=NS(canValid=True, vehicleNaviCurrentLane=1, vehicleNaviLaneCount=3),
    carrot_man=NS(atcType="fork right prepare", xDistToTurn=1348.0), controlled_access=True,
    lane_change_state="off", atc_pre_lane_move=False, driver_enabled=False,
  )
  assert calm._prev_was_hw_pre_lane is False


def test_section3_planner_context_urgent_rising_edge_bypasses_02s_throttle():
  pm = _MemParams()
  writer = PlannerContextWriter(params_memory=pm)
  assert writer.publish(mode=1, navi_motorway=True, e2e_stop=False, traffic_red=False, selfdrive_enabled=True, planner_fcw=False, now=10.00) is True
  # Normal non-urgent change within 0.05 s (< 0.2 s) stays throttled
  assert writer.publish(mode=1, navi_motorway=False, e2e_stop=False, traffic_red=False, selfdrive_enabled=True, planner_fcw=False, now=10.05) is False
  # Safety-critical rising edges (FCW / e2e_stop / traffic_red) bypass throttle immediately!
  assert writer.publish(mode=1, navi_motorway=True, e2e_stop=False, traffic_red=False, selfdrive_enabled=True, planner_fcw=True, now=10.05) is True
  assert writer.publish(mode=1, navi_motorway=True, e2e_stop=True, traffic_red=False, selfdrive_enabled=True, planner_fcw=True, now=10.06) is True
  assert writer.publish(mode=1, navi_motorway=True, e2e_stop=True, traffic_red=True, selfdrive_enabled=True, planner_fcw=True, now=10.07) is True


def test_section3_navi_fork_hud_screen8_preserved_and_branch_adapter_signed_wall_dist():
  # 1) Observation.can_display accepts vehicleNaviTurnSource == 3 (K8ForkExitAtc preserves Cluster HUD Screen 8!)
  nf_path = REPO_ROOT / "opendbc_repo" / "opendbc" / "car" / "hyundai" / "navi_fork.py"
  spec = importlib.util.spec_from_file_location("_k8_audit_navi_fork", nf_path)
  nf = importlib.util.module_from_spec(spec)
  assert spec is not None and spec.loader is not None
  spec.loader.exec_module(nf)
  obs = nf.Observation(
    node=2000, distance=650.0, side="right", delta=22.5,
    selected_radius=60.0, other_radius=None, atc_eligible=False, selected_angle=22.5, display_exit=True,
  )
  st_src3 = NS(
    vehicleNaviControlledAccessRoad=True, vehicleNaviCurveRoadAllowed=True,
    vehicleNaviCurveRouteActive=True, vehicleNaviCurveRouteState=1, vehicleNaviTurnSource=3,
  )
  assert obs.can_display(st_src3) is True

  # 2) branch_adapter preserves signed wall clearance (negative when path crosses beyond road edge!)
  adapter = K8BranchAdapter(NoaConfig())
  xs = [float(i) for i in range(33)]
  # Left wall crossed to the right of path (el_y = +1.0 while path_y = +2.0 -> signed wall_dist_l = -1.0m!)
  # Remember modelV2 y is Right+ and normalize_model_y flips to Left+!
  md = NS(
    position=NS(x=xs, y=[-2.0] * 33),  # normalized path_y = +2.0 (left)
    laneLines=[NS(x=xs, y=[0.0] * 33)] * 4,
    laneLineProbs=[0.9] * 4,
    laneLineStds=[0.2] * 4,
    roadEdges=[NS(x=xs, y=[-1.0] * 33), NS(x=xs, y=[5.0] * 33)],  # normalized el_y=+1.0, er_y=-5.0
    roadEdgeStds=[0.3, 0.3],
    meta=NS(desire=0),
  )
  snap = adapter.extract_snapshot(now_s=10.0, t_mono_ms=10000, car_state=None, model_v2=md, live_tracks=None)
  assert snap.wall_dist_l == pytest.approx(-1.0, abs=1e-3)
  assert snap.wall_dist_r == pytest.approx(7.0, abs=1e-3)


def test_section3_overtake_phase_overtaking_does_not_block_k8_lane_escape_and_lever_clears_signal(monkeypatch):
  pm = _MemParams()
  dh, now, _, _ = _make_dh(monkeypatch, {K8_LANE_ESCAPE_PARAM: True}, mem=pm)

  # 1) PHASE_OVERTAKING (post-LC cruising) MUST NOT set _overtake_lateral_busy -> ATC/K8LaneEscape has priority!
  dh.overtake_v2.state.phase = PHASE_OVERTAKING
  assert dh.k8_hook._overtake_lateral_busy() is False
  dh.overtake_v2.state.phase = PHASE_PREBLINK_LEFT
  assert dh.k8_hook._overtake_lateral_busy() is True
  dh.overtake_v2.state.phase = PHASE_CHANGING_LEFT
  assert dh.k8_hook._overtake_lateral_busy() is True

  # 2) Same-side driver lever takeover clears orphaned dh.auto_turn_signal cleanly!
  dh.auto_turn_signal = LaneChangeDirection.left
  dh.auto_turn_signal_lane_change = True
  dh.k8_hook._prev_ov_signal = LaneChangeDirection.left
  dh.k8_hook._ov_signal = LaneChangeDirection.none
  dh.k8_hook.after_signal(atc_enabled=False, driver_enabled=True, nav_allowed=True)
  assert dh.auto_turn_signal == LaneChangeDirection.none
  assert dh.auto_turn_signal_lane_change is False


# ---------------------------------------------------------------------------
# ROUND-2 BLOCKER #1 & CATASTROPHIC-SAFETY GUARDS
# ---------------------------------------------------------------------------

def test_round2_blocker1_non_driver_exit_abort_recovers_stock_atc_while_driver_abort_stays_off(monkeypatch):
  """Real DesireHelper regression for Round-2 Blocker #1:
  - Non-driver BSD abort resets prev_desire_enabled=False so stock fork-right ATC recovers cleanly
    once BSD clears and white dashed (10) appears, while K8ExitEdgeRelease stays locked by 15s cooldown.
  - Driver brake abort leaves prev_desire_enabled=True so ATC does NOT immediately re-arm against driver.
  """
  dh, now, _, _ = _make_dh(monkeypatch, {"K8ExitEdgeRelease": 1})
  dh.laneLineCheck = 2
  cs = car.CarState.new_message(
    canValid=True, vehicleSensorsInvalid=False, gearShifter="drive", vEgo=85.0 / 3.6,
    tbtRearInputsAvailable=True, tbtRightRearBlocked=False,
    leftBlindspot=False, rightBlindspot=False, leftBlindspotOem=False, rightBlindspotOem=False,
    leftLaneLine=10, rightLaneLine=11, vehicleNaviControlledAccessRoad=True,
    speedLimit=100, vehicleNaviJunctionType=1,
    brakePressed=False, steeringPressed=False, cruiseCancelState=False,
    steerFaultTemporary=False, steerFaultPermanent=False, naviTunnel=False, naviRoundabout=False,
  )
  radar = log.RadarState.new_message()
  nav = NS(
    atcType="fork right", xTurnInfo=4, xDistToTurn=140.0, nRoadLimitSpeed=100,
    xPosLat=35.15, xPosLon=126.82, xPosAngle=90.0, positionFixMonoTime=int(now[0] * 1e9),
    positionHeadingValid=True, carrotCmdIndex=0, carrotCmd="", carrotArg="",
    vehicleNaviAtcBlocked=False, vehicleNaviAtcRequiresLong=True,
  )
  md_narrow = _make_exit_model(1.5, 1.5, 1.5, p3=0.05)
  md_open = _make_exit_model(3.2, 3.3, 3.8, p3=0.90)

  for _ in range(10):
    now[0] += 0.05
    cs.laneLineInfoMonoTime = int((now[0] - 0.01) * 1e9)
    dh.update(cs, md_narrow, True, 0.5, nav, radar, atc_valid=True, indicator_valid=True, long_active=True)
  for _ in range(5):
    now[0] += 0.05
    cs.laneLineInfoMonoTime = int((now[0] - 0.01) * 1e9)
    dh.update(cs, md_open, True, 0.5, nav, radar, atc_valid=True, indicator_valid=True, long_active=True)
  assert dh.lane_change_state == LaneChangeState.laneChangeStarting

  # 1-tick BSD abort (non-driver) -> aborts to off AND resets prev_desire_enabled=False!
  cs.rightBlindspot = True
  now[0] += 0.05
  cs.laneLineInfoMonoTime = int((now[0] - 0.01) * 1e9)
  dh.update(cs, md_open, True, 0.5, nav, radar, atc_valid=True, indicator_valid=True, long_active=True)
  assert dh.lane_change_state == LaneChangeState.off
  assert dh.prev_desire_enabled is False

  # BSD clears on STILL-SOLID (11): DesireHelper re-enters preLaneChange (NOT stuck in off!),
  # while K8ExitEdgeRelease 15s cooldown blocks re-opening the solid line!
  cs.rightBlindspot = False
  for _ in range(50):  # 2.5 s (> 2.0 s BSD hold)
    now[0] += 0.05
    cs.laneLineInfoMonoTime = int((now[0] - 0.01) * 1e9)
    dh.update(cs, md_open, True, 0.5, nav, radar, atc_valid=True, indicator_valid=True, long_active=True)
  assert dh.lane_change_state == LaneChangeState.preLaneChange

  # Line becomes white dashed (10) -> stock fork-right ATC cleanly recovers after ATC_SOLID_HOLD_S (1.0 s)!
  cs.rightLaneLine = 10
  recovered = False
  for _ in range(25):
    now[0] += 0.05
    cs.laneLineInfoMonoTime = int((now[0] - 0.01) * 1e9)
    dh.update(cs, md_open, True, 0.5, nav, radar, atc_valid=True, indicator_valid=True, long_active=True)
    if dh.lane_change_state == LaneChangeState.laneChangeStarting:
      recovered = True
      break
  assert recovered is True, f"Stock fork-right ATC stayed deadlocked in {dh.lane_change_state}!"

  # Driver override (steeringPressed) abort MUST NOT clear prev_desire_enabled (stays off, no immediate re-arm!)
  dh2, now2, _, _ = _make_dh(monkeypatch, {"K8ExitEdgeRelease": 1})
  dh2.laneLineCheck = 2
  cs2 = car.CarState.new_message(
    canValid=True, vehicleSensorsInvalid=False, gearShifter="drive", vEgo=85.0 / 3.6,
    tbtRearInputsAvailable=True, tbtRightRearBlocked=False,
    leftBlindspot=False, rightBlindspot=False, leftBlindspotOem=False, rightBlindspotOem=False,
    leftLaneLine=10, rightLaneLine=11, vehicleNaviControlledAccessRoad=True,
    speedLimit=100, vehicleNaviJunctionType=1,
    brakePressed=False, steeringPressed=False, steeringTorque=0.0, cruiseCancelState=False,
    steerFaultTemporary=False, steerFaultPermanent=False, naviTunnel=False, naviRoundabout=False,
  )
  for _ in range(10):
    now2[0] += 0.05
    cs2.laneLineInfoMonoTime = int((now2[0] - 0.01) * 1e9)
    dh2.update(cs2, md_narrow, True, 0.5, nav, radar, atc_valid=True, indicator_valid=True, long_active=True)
  for _ in range(5):
    now2[0] += 0.05
    cs2.laneLineInfoMonoTime = int((now2[0] - 0.01) * 1e9)
    dh2.update(cs2, md_open, True, 0.5, nav, radar, atc_valid=True, indicator_valid=True, long_active=True)
  assert dh2.lane_change_state == LaneChangeState.laneChangeStarting

  cs2.steeringPressed = True
  now2[0] += 0.05
  cs2.laneLineInfoMonoTime = int((now2[0] - 0.01) * 1e9)
  dh2.update(cs2, md_open, True, 0.5, nav, radar, atc_valid=True, indicator_valid=True, long_active=True)
  assert dh2.lane_change_state == LaneChangeState.off
  assert dh2.prev_desire_enabled is True
  # Even after releasing wheel on white dashed (10), ATC stays off because driver overrode!
  cs2.steeringPressed = False
  cs2.rightLaneLine = 10
  for _ in range(25):
    now2[0] += 0.05
    cs2.laneLineInfoMonoTime = int((now2[0] - 0.01) * 1e9)
    dh2.update(cs2, md_open, True, 0.5, nav, radar, atc_valid=True, indicator_valid=True, long_active=True)
  assert dh2.lane_change_state == LaneChangeState.off


def test_catastrophic_guards_highway_pullout_front_abort_oem_bsd_midcross_toggle_and_stock_cam(monkeypatch):
  # 1) Mode 1 Highway emergency pullout (g1=2.9, g2=2.8, g4=1.7 < 2.40m) MUST be blocked!
  dh, now, p, _ = _make_dh(monkeypatch, {"K8ExitEdgeRelease": 1})
  dh.laneLineCheck = 2
  cs = car.CarState.new_message(
    canValid=True, vehicleSensorsInvalid=False, gearShifter="drive", vEgo=90.0 / 3.6,
    tbtRearInputsAvailable=True, tbtRightRearBlocked=False,
    leftBlindspot=False, rightBlindspot=False, leftBlindspotOem=False, rightBlindspotOem=False,
    leftLaneLine=10, rightLaneLine=11, vehicleNaviControlledAccessRoad=True,
    speedLimit=100, vehicleNaviJunctionType=1,
    brakePressed=False, steeringPressed=False, cruiseCancelState=False,
    steerFaultTemporary=False, steerFaultPermanent=False, naviTunnel=False, naviRoundabout=False,
  )
  radar = log.RadarState.new_message()
  nav = NS(
    atcType="fork right", xTurnInfo=4, xDistToTurn=140.0, nRoadLimitSpeed=100,
    xPosLat=35.15, xPosLon=126.82, xPosAngle=90.0, positionFixMonoTime=int(now[0] * 1e9),
    positionHeadingValid=True, carrotCmdIndex=0, carrotCmd="", carrotArg="",
    vehicleNaviAtcBlocked=False, vehicleNaviAtcRequiresLong=True,
  )
  md_narrow = _make_exit_model(1.5, 1.5, 1.5)
  md_pullout = _make_exit_model(2.9, 2.8, 1.7)
  md_real_ic = _make_exit_model(2.9, 2.8, 2.6)
  for _ in range(10):
    now[0] += 0.05
    cs.laneLineInfoMonoTime = int((now[0] - 0.01) * 1e9)
    dh.update(cs, md_narrow, True, 0.5, nav, radar, atc_valid=True, indicator_valid=True, long_active=True)
  for _ in range(10):
    now[0] += 0.05
    cs.laneLineInfoMonoTime = int((now[0] - 0.01) * 1e9)
    dh.update(cs, md_pullout, True, 0.5, nav, radar, atc_valid=True, indicator_valid=True, long_active=True)
  assert dh.lane_change_state == LaneChangeState.preLaneChange

  # Real highway IC (g4=2.6 >= 2.40m) opens cleanly, then front-right cut-in before crossing aborts in 1 tick!
  for _ in range(5):
    now[0] += 0.05
    cs.laneLineInfoMonoTime = int((now[0] - 0.01) * 1e9)
    dh.update(cs, md_real_ic, True, 0.5, nav, radar, atc_valid=True, indicator_valid=True, long_active=True)
  assert dh.lane_change_state == LaneChangeState.laneChangeStarting

  radar_cutin = log.RadarState.new_message()
  radar_cutin.leadsRight = [{"status": True, "dRel": 4.0, "vRel": 0.0}]
  now[0] += 0.05
  cs.laneLineInfoMonoTime = int((now[0] - 0.01) * 1e9)
  dh.update(cs, md_real_ic, True, 0.5, nav, radar_cutin, atc_valid=True, indicator_valid=True, long_active=True)
  assert dh.lane_change_state == LaneChangeState.off

  # 2) Mid-crossing (crossing_since >= 0) live toggle OFF MUST NOT counter-steer abort!
  ctrl_exit = K8ExitEdgeReleaseController(_MemParams({"K8ExitEdgeRelease": 0}))
  ctrl_exit._active_owned = True
  rel_off, ab_off = ctrl_exit.update(
    now=200.0, carstate=cs, modeldata=md_real_ic, radar_state=radar, carrot_man=nav,
    right_side=NS(lane_line_info_raw=11, bsd_hold_counter=0, side_object_detected=False),
    atc_type="fork right", blinker_state=BLINKER_RIGHT, atc_lane_change_only=True, earlier_exit=False,
    controlled_access=True, lane_change_state=LaneChangeState.laneChangeStarting, crossing_since=199.8,
    lateral_active=True, long_active=True, atc_valid=True, indicator_valid=True, nav_allowed=True,
    lane_change_need_torque=0, driver_enabled=False, stalk_press=0, remote=0,
    next_lane_change=False, atc_repeat_crossed=False, desire_disable_count=0,
    trailer_maneuver_blocked=False, overtake_busy=False,
  )
  assert rel_off is False and ab_off is False

  # 3) K8LaneEscape blocks when leftBlindspotOem=True even if leftBlindspot=False, and skips post-cross toggle-OFF abort!
  pm = _MemParams()
  ctrl_esc = K8LaneEscapeController(params=_MemParams({K8_LANE_ESCAPE_PARAM: True}), params_memory=pm)
  l_side = NS(lane_line_info_raw=10, lane_available=True, lane_change_available=True, bsd_hold_counter=0, side_object_detected=False, dist_to_edge=6.0)
  r_side = NS(lane_line_info_raw=11, lane_available=False, lane_change_available=False, bsd_hold_counter=0, side_object_detected=False, dist_to_edge=1.2)
  cs_oem = NS(
    vEgo=22.0, canValid=True, vehicleSensorsInvalid=False, steeringPressed=False, brakePressed=False,
    cruiseCancelState=False, steerFaultTemporary=False, steerFaultPermanent=False, gearShifter="drive",
    naviTunnel=False, naviRoundabout=False, leftBlindspot=False, leftBlindspotOem=True,
    rightBlindspot=False, rightBlindspotOem=False, tbtRightRearBlocked=False, tbtRearInputsAvailable=True,
    laneLineInfoMonoTime=int(300.0 * 1e9), vehicleNaviCurrentLane=0, vehicleNaviLaneCount=0,
  )
  for i in range(15):
    t_now = 300.0 + i * 0.05
    pm.put_nonblocking(K8_LANE_HINT_KEY, encode_lane_hint(t_now, 400, 3, [1, 2, 0], [0, 0, 0]))
    cs_oem.laneLineInfoMonoTime = int(t_now * 1e9)
    d_esc, _ = ctrl_esc.update(
      now=t_now, carstate=cs_oem, radar_state=radar, left_side=l_side, right_side=r_side,
      atc_type="none", lane_change_state="off", crossing_since=-1.0,
      lateral_active=True, long_active=True, atc_valid=True, nav_allowed=True,
      lane_change_need_torque=0, driver_enabled=False, stalk_press=0, remote=0,
      next_lane_change=False, desire_disable_count=0, trailer_maneuver_blocked=False,
    )
    assert d_esc == BLINKER_NONE

  ctrl_esc_off = K8LaneEscapeController(params=_MemParams({K8_LANE_ESCAPE_PARAM: False}), params_memory=pm)
  ctrl_esc_off.active_escape_dir = BLINKER_LEFT
  d_off, ab_esc_off = ctrl_esc_off.update(
    now=310.0, carstate=cs_oem, radar_state=radar, left_side=l_side, right_side=r_side,
    atc_type="none", lane_change_state="laneChangeStarting", crossing_since=309.8,
    lateral_active=True, long_active=True, atc_valid=True, nav_allowed=True,
    lane_change_need_torque=0, driver_enabled=False, stalk_press=0, remote=0,
    next_lane_change=False, desire_disable_count=0, trailer_maneuver_blocked=False,
  )
  assert d_off == BLINKER_NONE and ab_esc_off is False

  # 4) OvertakeBoost cancels on stock HDA speed camera (cs.speedLimitDistance <= 450m) even when "road" masks "hda"!
  pm_b = _MemParams()
  p_b = _MemParams({"OvertakeV2Mode": 1, "OvertakeV2BoostKph": 20})
  t_b = 500.0
  boost = OvertakeBoost(params=p_b, params_memory=pm_b, clock=lambda: t_b)
  writer = OvertakeSignalWriter(params_memory=pm_b, clock=lambda: t_b)
  writer.publish(mode=1, state=SIGNAL_STATE_ACTIVE, session_id=5, session_start_mono=499.0, boost_kph=20.0, force=True, now=t_b)
  data = {
    "carState": NS(
      vEgo=100.0 / 3.6, vCluRatio=1.0, canValid=True, canTimeout=False,
      vehicleSensorsInvalid=False, trailerConnected=False, cruiseCancelState=False,
      paddleStopActive=False, standstill=False, brakePressed=False, gasPressed=False,
      espActive=False, carFaultedNonCritical=False, gearShifter="drive",
      fcw=False, stockFcw=False, stockAeb=False,
      naviMotorway=True, vehicleNaviControlledAccessRoad=True,
      speedLimit=100.0, speedLimitDistance=300.0,
    ),
    "carControl": NS(longActive=True, latActive=True),
    "selfdriveState": NS(enabled=True),
    "radarState": NS(leadOne=NS(status=False, dRel=255.0, vLead=30.0, aLeadK=0.0)),
    "modelV2": NS(meta=NS(laneChangeState="off")),
    "carrotMan": NS(
      desiredSource="road", desiredSpeed=100.0, vTurnSpeed=250.0,
      nRoadLimitSpeed=100, xSpdType=-1, xSpdDist=0.0, xTurnInfo=-1, xDistToTurn=0.0,
      vehicleNaviSectionActive=False, trafficState=0, vehicleNaviCurveCurrentSpeed=0.0,
    ),
  }

  class _SM:
    def __init__(self):
      self.alive = {k: True for k in data}
      self.valid = {k: True for k in data}
      self.recv_time = {k: t_b for k in data}

    def __getitem__(self, k):
      return data[k]

  out_cam, _ = boost.apply(
    sm=_SM(), carrot=NS(xState="cruise", trafficState="none", v_cruise=100.0 * KPH_TO_MS),
    raw_base_v_cruise_kph=100.0, carrot_v_cruise_kph=100.0, v_cruise_ms=100.0 * KPH_TO_MS, now=t_b,
  )
  assert out_cam == pytest.approx(100.0)
  assert boost.last_reason == "local_cancel:stock_speed_camera_450m"

  # 5) OvertakeV2 preserves keep_ext_blinker_dir across 2 consecutive post-cross auxiliary jitter ticks!
  clock, _, _, ov, _ = build_system(mode=1, auto_blinker=2, kick=True)
  warm_up_ready(clock, ov, duration_s=3.5, kick_supported=True)
  ov.state.phase = PHASE_CHANGING_LEFT
  ov.state.crossed_boundary = True
  for _ in range(2):
    clock.step(0.05)
    out_j = ov.update(
      carstate=make_carstate(clock), modeldata=make_model(), radarstate=make_radar(),
      carrot_man=make_carrot_man(), lateral_active=True, long_active=True,
      lane_change_state="laneChangeStarting", left_side=make_side(), right_side=make_side(),
      kick_supported=True, sensors_valid=False, core_sensors_valid=True,
    )
    assert out_j.abort_lane_change is False
    assert out_j.auto_turn_signal_dir == DIR_LEFT

  # 6) K8CamLaneEstimator.configure_carstate clears _k8_fix_stamp / _k8_frozen_repeats on OFF!
  est = K8CamLaneEstimator(wrapped=False)
  vgps_obj = NS(allow_single_repeat=True, _k8_fix_stamp=123456, _k8_frozen_repeats=1)
  est.configure_carstate(NS(op_params=_MemParams({}), navi_profile=None, navi_fork_atc=False, vehicle_gps=vgps_obj))
  assert vgps_obj.allow_single_repeat is False
  assert vgps_obj._k8_fix_stamp == 0
  assert vgps_obj._k8_frozen_repeats == 0

