"""Unit, real-class E2E (DesireHelper + blink_policy), and real-K8 rlog replay tests
for K8 NOA v4 Step 4 (Option A):
  - K8ExitEdgeReleaseController (Mode 1 highway <=180m, Mode 2 national <=110m + 3-lock anti-bus-bay)
  - Audit Fix #5 (`LaneLineCheck == 1` & `2` + `next_lane_change` with `atc_repeat_crossed`)
  - Performance ④ (bypass 1.0s `ATC_SOLID_HOLD_S` delay + 0.05s immediate MADS/brake/BSD abort)
  - Option A: Highway `AtcPreLaneChange` blinker fix (`self.atc_pre_lane_move`), lane-aware start
    distance (`1000m`/`1500m`/`1200m`), and `5.0s` consecutive stabilization dwell
  - F16 ALL-OFF 100% stock identity
"""
from __future__ import annotations

import math
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
  sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "tools" / "jetlink") not in sys.path:
  sys.path.insert(0, str(REPO_ROOT / "tools" / "jetlink"))

if sys.platform == "win32":
  import scripts.run_upstream_pytest as _rup
  _rup.install_windows_capnp_shim()
  _rup.install_offline_signal_shims()

from openpilot.cereal import car, log
import openpilot.selfdrive.controls.lib.desire_helper as dh_mod
from openpilot.selfdrive.controls.lib.desire_helper import DesireHelper
from openpilot.selfdrive.controls.lib.desire_lib.constants import (
  BLINKER_NONE,
  BLINKER_RIGHT,
  LaneChangeDirection,
  LaneChangeState,
)
from openpilot.selfdrive.controls.lib.k8_exit_edge_release import (
  ABORT_COOLDOWN_S,
  COMPLETE_COOLDOWN_S,
  K8CalmPreLaneHelper,
  K8ExitEdgeReleaseController,
  PRELANE_CONSECUTIVE_DWELL_S,
  extract_right_edge_metrics,
)
from openpilot.selfdrive.carrot.k8_osm_ramp import K8OsmRampDB, get_k8_osm_db
from blink_policy import AutomaticSignals


class FakeParams:
  def __init__(self, values: dict[str, int | bool] | None = None):
    self._vals = dict(values or {})

  def get_bool(self, key: str) -> bool:
    return bool(self._vals.get(key, False))

  def get_int(self, key: str) -> int:
    return int(self._vals.get(key, 0))

  def get_float(self, key: str) -> float:
    return float(self._vals.get(key, 0.0))

  def get(self, key: str):
    return self._vals.get(key, None)


def _make_model(g1: float = 1.6, g2: float = 1.6, g4: float = 1.6, *, e_std: float = 0.5, p2: float = 0.85, p3: float = 0.05):
  md = log.ModelDataV2.new_message()
  xs = list(range(33))
  l2_y = [1.8] * 33
  re_y = [1.8 + g1] * 33
  # Set t=2s (idx 14..15) and t=4s (idx 20..21) independently so Lock B is explicitly testable
  for i in range(13, 18):
    re_y[i] = 1.8 + g2
  for i in range(18, 33):
    re_y[i] = 1.8 + g4
  md.laneLines = [
    {"x": xs, "y": [-5.4] * 33},
    {"x": xs, "y": [-1.8] * 33},
    {"x": xs, "y": l2_y},
    {"x": xs, "y": [1.8 + 0.5] * 33},
  ]
  md.roadEdges = [
    {"x": xs, "y": [-6.0] * 33},
    {"x": xs, "y": re_y},
  ]
  md.laneLineProbs = [0.8, 0.9, p2, p3]
  md.roadEdgeStds = [0.5, e_std]
  md.meta.desireState = [0.0] * 8
  return md


def _make_real_dh_harness(
  monkeypatch,
  *,
  params_dict: dict[str, int | bool] | None = None,
  lane_line_check: int = 2,
  controlled_access: bool = True,
  v_kph: float = 80.0,
  road_limit_kph: int = 80,
  atc_type: str = "fork right",
  x_turn_info: int = 4,
  x_dist: float = 120.0,
  right_line: int = 11,
  osm_db: K8OsmRampDB | None = None,
):
  p = FakeParams(params_dict)
  monkeypatch.setattr(dh_mod, "Params", lambda: p)
  monkeypatch.setattr(dh_mod, "CommandReader", lambda *a, **kw: NS(read=lambda **kw: None))
  monkeypatch.setattr(dh_mod, "read_json", lambda *a: {})
  now = [100.0]
  monkeypatch.setattr(dh_mod.time, "monotonic", lambda: now[0])
  import openpilot.selfdrive.controls.lib.k8_desire_hook as kdh_mod
  monkeypatch.setattr(kdh_mod.time, "monotonic", lambda: now[0])
  monkeypatch.setattr(kdh_mod, "boottime_ns_to_monotonic_s", lambda ns, n: ns * 1e-9 if ns > 0 else 0.0)
  import openpilot.selfdrive.controls.lib.k8_exit_edge_release as ker_mod
  monkeypatch.setattr(ker_mod, "boottime_ns_to_monotonic_s", lambda ns, n: ns * 1e-9 if ns > 0 else 0.0)

  h = DesireHelper()
  if osm_db is not None:
    h.k8_exit_edge_release._osm_db = osm_db
    h.k8_exit_edge_release._osm_db_loaded = True
  h._update_params_periodic = lambda: None
  h._check_desire_state = lambda *a: None
  h.laneLineCheck = lane_line_check
  h.laneChangeNeedTorque = 0
  h.laneChangeDelay = 0.0

  cs = car.CarState.new_message(
    canValid=True,
    vehicleSensorsInvalid=False,
    gearShifter="drive",
    vEgo=v_kph / 3.6,
    tbtRearInputsAvailable=True,
    tbtRightRearBlocked=False,
    leftBlindspot=False,
    rightBlindspot=False,
    leftBlindspotOem=False,
    rightBlindspotOem=False,
    leftLaneLine=10,
    rightLaneLine=right_line,
    vehicleNaviControlledAccessRoad=controlled_access,
    speedLimit=road_limit_kph,
    vehicleNaviJunctionType=1,
    vehicleNaviCurrentLane=0,
    vehicleNaviLaneCount=0,
    brakePressed=False,
    steeringPressed=False,
    cruiseCancelState=False,
    steerFaultTemporary=False,
    steerFaultPermanent=False,
    naviTunnel=False,
    naviRoundabout=False,
  )
  radar = log.RadarState.new_message()
  nav = NS(
    atcType=atc_type,
    xTurnInfo=x_turn_info,
    xDistToTurn=x_dist,
    nRoadLimitSpeed=road_limit_kph,
    xPosLat=35.1500,
    xPosLon=126.8200,
    xPosAngle=90.0,
    positionFixMonoTime=int(now[0] * 1e9),
    positionHeadingValid=True,
    carrotCmdIndex=0,
    carrotCmd="",
    carrotArg="",
    vehicleNaviAtcBlocked=False,
    vehicleNaviAtcRequiresLong=True,
  )
  state = NS(
    h=h,
    cs=cs,
    md=_make_model(1.5, 1.5, 1.5),
    radar=radar,
    nav=nav,
    now=now,
    params=p,
    long_active=True,
    lateral_active=True,
    atc_valid=True,
    indicator_valid=True,
    stale_line=False,
    stale_gps=False,
  )

  def step(n: int = 1, *, prob: float = 0.5):
    for _ in range(n):
      now[0] += 0.05
      cs.laneLineInfoMonoTime = int((now[0] - (1.0 if state.stale_line else 0.01)) * 1e9)
      if not state.stale_gps:
        nav.positionFixMonoTime = int((now[0] - 0.05) * 1e9)
      h.update(
        cs,
        state.md,
        state.lateral_active,
        prob,
        nav,
        radar,
        atc_valid=state.atc_valid,
        indicator_valid=state.indicator_valid,
        long_active=state.long_active,
      )
    return h.lane_change_state

  state.step = step
  return state


def _synthetic_osm_db(lat: float = 35.1500, lon: float = 126.8202, hdg: float = 90.0) -> K8OsmRampDB:
  # Single trunk_link starting ~18m ahead east of (35.1500, 126.8200)
  return K8OsmRampDB([(1, 180, ((lat, lon, hdg, 0.0),), ((80.0, 55.0),))])


# ---------------------------------------------------------------------------
# 1. Core Mode 1 (Highway <=180m) + Audit Fix #5 (`LaneLineCheck=1 & 2`) + Performance ④ (0s solid-hold bypass)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("lane_line_check", [1, 2])
def test_mode1_highway_solid_exit_both_lane_line_check_and_zero_delay(monkeypatch, lane_line_check):
  d = _make_real_dh_harness(
    monkeypatch,
    params_dict={"K8ExitEdgeRelease": 1},
    lane_line_check=lane_line_check,
    controlled_access=True,
    v_kph=85.0,
    x_dist=140.0,
    right_line=11,
  )
  # Build 0.5s baseline narrow shoulder (g1 = 1.5m) -> enters preLaneChange but does NOT start
  d.md = _make_model(1.5, 1.5, 1.5)
  assert d.step(10) == LaneChangeState.preLaneChange
  assert d.h.auto_turn_signal == LaneChangeDirection.none

  # Exit opens cleanly (g1=3.0m, g2=3.1m, widen=1.5m >= 1.0m) -> starts in 5 ticks (0.25s), bypassing 1.0s ATC_SOLID_HOLD_S!
  d.md = _make_model(3.0, 3.1, 3.5)
  assert d.step(4) == LaneChangeState.preLaneChange
  assert d.step(1) == LaneChangeState.laneChangeStarting
  assert d.h.lane_change_direction == LaneChangeDirection.right
  assert d.h.auto_turn_signal == LaneChangeDirection.right
  assert d.h.auto_turn_signal_lane_change is True

  # Verify real downstream blink_policy AutomaticSignals consumes auto_turn_signal -> ('lane', 'right')
  auto_sig = AutomaticSignals()
  sig = auto_sig.update(
    d.now[0], 2, True, 0.0, "none", "fork right", "laneChangeRight",
    lane="right", speed=d.cs.vEgo, angle=0.0, heading=0.0, distance=140.0, travel=100.0, use_travel=True,
  )
  assert sig == ("lane", "right")


def test_mode1_f16_all_off_never_opens_solid_line_and_never_loads_osm(monkeypatch):
  d = _make_real_dh_harness(
    monkeypatch,
    params_dict={"K8ExitEdgeRelease": 0},
    lane_line_check=2,
    controlled_access=True,
    x_dist=120.0,
    right_line=11,
  )
  d.md = _make_model(1.4, 1.4, 1.4)
  d.step(10)
  d.md = _make_model(3.5, 3.6, 4.0)
  assert d.step(30) == LaneChangeState.preLaneChange
  assert d.h.k8_exit_edge_release._osm_db_loaded is False


def test_mode1_allows_after_prior_crossed_lane_change_but_blocks_uncrossed(monkeypatch):
  # Sequence: L2->L3 just crossed (next_lane_change=True, atc_repeat_crossed=True) on LaneLineCheck=1 -> allowed!
  d = _make_real_dh_harness(
    monkeypatch,
    params_dict={"K8ExitEdgeRelease": 1},
    lane_line_check=1,
    controlled_access=True,
    x_dist=140.0,
    right_line=11,
  )
  d.md = _make_model(1.4, 1.4, 1.4)
  d.step(10)
  d.h.next_lane_change = True
  d.h.atc_repeat_crossed = False
  d.md = _make_model(3.2, 3.3, 3.8)
  assert d.step(10) == LaneChangeState.preLaneChange  # blocked when NOT crossed!

  d.h.atc_repeat_crossed = True
  assert d.step(6) == LaneChangeState.laneChangeStarting


# ---------------------------------------------------------------------------
# 2. Active 0.05s Abort Propagation (MADS / Brake / BSD / Steer) + Cooldown Re-Entry Block
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("abort_cause", ["mads", "brake", "bsd", "oem_bsd", "steer"])
def test_immediate_005s_abort_during_starting_before_crossing_and_cooldown(monkeypatch, abort_cause):
  d = _make_real_dh_harness(
    monkeypatch,
    params_dict={"K8ExitEdgeRelease": 1},
    lane_line_check=2,
    controlled_access=True,
    x_dist=130.0,
    right_line=11,
  )
  d.md = _make_model(1.4, 1.4, 1.4)
  d.step(10)
  d.md = _make_model(3.1, 3.2, 3.5)
  assert d.step(5) == LaneChangeState.laneChangeStarting
  # 1 tick to latch ownership in laneChangeStarting (crossing.since == -1.0)
  assert d.step(1) == LaneChangeState.laneChangeStarting
  assert d.h.k8_exit_edge_release._active_owned is True

  # Inject fault BEFORE crossing -> MUST abort on the VERY NEXT 0.05s tick!
  if abort_cause == "mads":
    d.long_active = False
  elif abort_cause == "brake":
    d.cs.brakePressed = True
  elif abort_cause == "bsd":
    d.cs.rightBlindspot = True
  elif abort_cause == "oem_bsd":
    d.cs.rightBlindspotOem = True
  elif abort_cause == "steer":
    d.cs.steeringPressed = True

  assert d.step(1) == LaneChangeState.off
  assert d.h.lane_change_direction == LaneChangeDirection.none
  assert d.h.auto_turn_signal == LaneChangeDirection.none
  assert d.h.k8_exit_edge_release._active_owned is False
  assert d.h.k8_exit_edge_release.cooldown_until >= d.now[0] + ABORT_COOLDOWN_S - 0.1

  # Clear fault immediately -> cooldown MUST block re-entry for full 15s!
  d.long_active = True
  d.cs.brakePressed = d.cs.rightBlindspot = d.cs.rightBlindspotOem = d.cs.steeringPressed = False
  d.step(20)
  assert d.h.lane_change_state != LaneChangeState.laneChangeStarting


# ---------------------------------------------------------------------------
# 3. Reinforcement ④ Strict Locks (oRL, jtype, earlier_exit, distance, no guidance, radar)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("case", [
  "oRL_14", "oRL_15", "oRL_21", "oRL_0", "stale_line", "jtype_merge",
  "dist_over_180", "no_guidance", "city_turn_x2", "mads_entry", "front_radar",
  "low_p2", "high_estd", "no_widen", "need_torque",
])
def test_reinforcement4_strict_rejection_matrix(monkeypatch, case):
  d = _make_real_dh_harness(
    monkeypatch,
    params_dict={"K8ExitEdgeRelease": 1},
    lane_line_check=2,
    controlled_access=True,
    x_dist=140.0,
    right_line=11,
  )
  d.md = _make_model(1.4, 1.4, 1.4)
  d.step(10)

  if case == "oRL_14":
    d.cs.rightLaneLine = 14
  elif case == "oRL_15":
    d.cs.rightLaneLine = 15
  elif case == "oRL_21":
    d.cs.rightLaneLine = 21
  elif case == "oRL_0":
    d.cs.rightLaneLine = 0
  elif case == "stale_line":
    d.stale_line = True
  elif case == "jtype_merge":
    d.cs.vehicleNaviJunctionType = 2
  elif case == "dist_over_180":
    d.nav.xDistToTurn = 190.0
  elif case == "no_guidance":
    d.nav.atcType = "none"
    d.nav.xTurnInfo = -1
  elif case == "city_turn_x2":
    d.nav.atcType = "atc right"
    d.nav.xTurnInfo = 2
  elif case == "mads_entry":
    d.long_active = False
  elif case == "front_radar":
    d.radar.leadsRight = [{"status": True, "dRel": 4.0, "vRel": 0.0}]
  elif case == "need_torque":
    d.h.laneChangeNeedTorque = 1

  if case == "low_p2":
    d.md = _make_model(3.2, 3.2, 3.6, p2=0.30)
  elif case == "high_estd":
    d.md = _make_model(3.2, 3.2, 3.6, e_std=1.25)
  elif case == "no_widen":
    # Already wide from start (never widened by >=1.0m)
    d.h.k8_exit_edge_release._gap_hist.clear()
    d.md = _make_model(3.0, 3.0, 3.0)
    d.step(10)
  else:
    d.md = _make_model(3.2, 3.2, 3.6)

  assert d.step(12) != LaneChangeState.laneChangeStarting


# ---------------------------------------------------------------------------
# 4. Mode 2 National Grade-Separated Fork (<=110m) + 3-Lock Anti-Bus-Bay
# ---------------------------------------------------------------------------

def test_mode2_national_fork_bokyong_passes_and_bus_bay_blocked(monkeypatch):
  db = _synthetic_osm_db(35.1500, 126.8202, 90.0)

  # (A) Real 복용삼거리 profile: road_limit=80 kph, actual v=65 kph (slowed by K8OsmRampSpeed!),
  #     dist=90m <=110m, g1=3.26, g2=3.37, g4=3.92 (>= g1-0.05 & >=2.85), OSM start 18m ahead!
  d = _make_real_dh_harness(
    monkeypatch,
    params_dict={"K8ExitEdgeRelease": 2},
    lane_line_check=1,
    controlled_access=False,
    v_kph=65.0,
    road_limit_kph=80,
    x_dist=90.0,
    right_line=11,
    osm_db=db,
  )
  d.md = _make_model(1.6, 1.6, 1.6)
  assert d.step(10) == LaneChangeState.preLaneChange
  d.md = _make_model(3.26, 3.37, 3.92)
  assert d.step(5) == LaneChangeState.laneChangeStarting
  assert d.h.auto_turn_signal == LaneChangeDirection.right

  # (B) Mode 1 (Highway only) MUST block national road even if all Mode 2 locks pass!
  d_m1 = _make_real_dh_harness(
    monkeypatch,
    params_dict={"K8ExitEdgeRelease": 1},
    controlled_access=False,
    v_kph=80.0,
    road_limit_kph=80,
    x_dist=90.0,
    right_line=11,
    osm_db=db,
  )
  d_m1.md = _make_model(1.6, 1.6, 1.6)
  d_m1.step(10)
  d_m1.md = _make_model(3.26, 3.37, 3.92)
  assert d_m1.step(10) == LaneChangeState.preLaneChange

  # (C) Fake Bus Bay #1: Lock B catches closing far edge (g1=3.2, g2=3.0, g4=2.2 < 2.85)!
  d_bay_b = _make_real_dh_harness(
    monkeypatch,
    params_dict={"K8ExitEdgeRelease": 2},
    controlled_access=False,
    v_kph=75.0,
    road_limit_kph=80,
    x_dist=90.0,
    right_line=11,
    osm_db=db,
  )
  d_bay_b.md = _make_model(1.5, 1.5, 1.5)
  d_bay_b.step(10)
  d_bay_b.md = _make_model(3.2, 3.0, 2.2)
  assert d_bay_b.step(12) == LaneChangeState.preLaneChange

  # (D) Fake Bus Bay #2: Lock A catches non-OSM location (250m away from any trunk_link start)!
  d_bay_a = _make_real_dh_harness(
    monkeypatch,
    params_dict={"K8ExitEdgeRelease": 2},
    controlled_access=False,
    v_kph=75.0,
    road_limit_kph=80,
    x_dist=90.0,
    right_line=11,
    osm_db=db,
  )
  d_bay_a.nav.xPosLon = 126.8240  # ~350m away from OSM bifurcation
  d_bay_a.md = _make_model(1.5, 1.5, 1.5)
  d_bay_a.step(10)
  d_bay_a.md = _make_model(3.3, 3.4, 4.0)
  assert d_bay_a.step(12) == LaneChangeState.preLaneChange

  # (E) Stale GPS (>2.0s) -> Lock A fail-closed!
  d_stale = _make_real_dh_harness(
    monkeypatch,
    params_dict={"K8ExitEdgeRelease": 2},
    controlled_access=False,
    v_kph=75.0,
    road_limit_kph=80,
    x_dist=90.0,
    right_line=11,
    osm_db=db,
  )
  d_stale.stale_gps = True
  d_stale.nav.positionFixMonoTime = int((d_stale.now[0] - 5.0) * 1e9)
  d_stale.md = _make_model(1.5, 1.5, 1.5)
  d_stale.step(10)
  d_stale.md = _make_model(3.3, 3.4, 4.0)
  assert d_stale.step(12) == LaneChangeState.preLaneChange

  # (F) 60 kph downtown road -> speed/road-limit lock blocks Mode 2!
  d_city = _make_real_dh_harness(
    monkeypatch,
    params_dict={"K8ExitEdgeRelease": 2},
    controlled_access=False,
    v_kph=58.0,
    road_limit_kph=60,
    x_dist=90.0,
    right_line=11,
    osm_db=db,
  )
  d_city.md = _make_model(1.5, 1.5, 1.5)
  d_city.step(10)
  d_city.md = _make_model(3.3, 3.4, 4.0)
  assert d_city.step(12) == LaneChangeState.preLaneChange


def test_mode2_real_compiled_db_matches_bokyong_and_rejects_random_street():
  db = get_k8_osm_db()
  assert db is not None and len(db.links) > 10000
  # Real Beopseong IC / national trunk_link stitched entry (rlog(1): 35.35216, 126.45822, hdg 185.6)
  hit = db.find_nearby_link_start(35.35216, 126.45822, 185.6, max_anchor_s_m=250.0)
  assert hit is not None
  # Random open field far from any ramp must fail-closed
  assert db.find_nearby_link_start(35.1000, 126.7000, 90.0, max_anchor_s_m=250.0) is None


# ---------------------------------------------------------------------------
# 5. Option A: Highway AtcPreLaneChange Blinker Fix + Calm Distance + 5.0s Dwell
# ---------------------------------------------------------------------------

def test_option_a_highway_pre_lane_blinker_fixed_and_calm_distance_and_5s_dwell(monkeypatch):
  d = _make_real_dh_harness(
    monkeypatch,
    params_dict={"K8LaneEscape": True, "K8CamLaneIndex": True},
    controlled_access=True,
    v_kph=100.0,
    road_limit_kph=100,
    atc_type="fork right prepare",
    x_turn_info=4,
    x_dist=1800.0,
    right_line=10,
  )
  d.h.atcPreLaneChange = True
  d.cs.vehicleNaviCurrentLane = 1
  d.cs.vehicleNaviLaneCount = 3
  # Open right lane geometry for normal dashed lane change
  d.md = log.ModelDataV2.new_message()
  d.md.laneLines = [{"x": list(range(33)), "y": [y] * 33} for y in (-5.4, -1.8, 1.8, 5.4)]
  d.md.roadEdges = [{"x": list(range(33)), "y": [y] * 33} for y in (-8.0, 8.0)]
  d.md.laneLineProbs = [1.0] * 4
  d.md.roadEdgeStds = [0.5, 0.5]
  d.md.meta.desireState = [0.0] * 8

  # 1800m with 2 lanes to move (max 1500m) -> calm helper holds off (does NOT trap in truck lane 2km early!)
  assert d.step(20) == LaneChangeState.off

  # 1400m with 2 lanes to move -> starts L1 -> L2 AND LIGHTS THE RIGHT BLINKER!
  d.nav.xDistToTurn = 1400.0
  assert d.step(25) == LaneChangeState.laneChangeStarting
  assert d.h.atc_pre_lane_move is True
  assert d.h.auto_turn_signal == LaneChangeDirection.right
  assert d.h.auto_turn_signal_lane_change is True

  # Verify downstream blink_policy AutomaticSignals receives ('lane', 'right')
  auto_sig = AutomaticSignals()
  assert auto_sig.update(
    d.now[0], 2, True, 0.0, "none", "fork right prepare", "laneChangeRight",
    lane="right", speed=d.cs.vEgo, angle=0.0, heading=0.0, distance=1400.0, travel=500.0, use_travel=True,
  ) == ("lane", "right")

  # Finish L1 -> L2 crossing
  d.h.crossing.since = 0.5
  d.cs.vehicleNaviCurrentLane = 2
  d.nav.xDistToTurn = 950.0  # within 1000m for 1 remaining lane
  for _ in range(40):
    st = d.step(1, prob=0.0)
    if st in (LaneChangeState.off, LaneChangeState.preLaneChange):
      break

  # Immediately after L1 -> L2 finish: 5.0s stabilization dwell MUST prevent 0.25s double-lane sweep!
  assert d.step(60, prob=0.5) != LaneChangeState.laneChangeStarting  # 3.0s elapsed -> still calm!

  # After 5.0s dwell expires -> smoothly starts L2 -> L3 with blinker ON!
  assert d.step(60, prob=0.5) == LaneChangeState.laneChangeStarting
  assert d.h.auto_turn_signal == LaneChangeDirection.right


def test_option_a_calm_pre_lane_all_off_preserves_stock_2000m_and_f16_blinker(monkeypatch):
  # ALL K8 toggles OFF -> stock 2000m distance AND stock auto_turn_signal (none) preserved 100% (F16!)
  d = _make_real_dh_harness(
    monkeypatch,
    params_dict={},
    controlled_access=True,
    v_kph=100.0,
    atc_type="fork right prepare",
    x_turn_info=4,
    x_dist=1800.0,
    right_line=10,
  )
  d.h.atcPreLaneChange = True
  d.md = log.ModelDataV2.new_message()
  d.md.laneLines = [{"x": list(range(33)), "y": [y] * 33} for y in (-5.4, -1.8, 1.8, 5.4)]
  d.md.roadEdges = [{"x": list(range(33)), "y": [y] * 33} for y in (-8.0, 8.0)]
  d.md.laneLineProbs = [1.0] * 4
  d.md.roadEdgeStds = [0.5, 0.5]
  d.md.meta.desireState = [0.0] * 8

  assert d.step(30) == LaneChangeState.laneChangeStarting
  assert d.h.auto_turn_signal == LaneChangeDirection.none


# ---------------------------------------------------------------------------
# 6. Real K8 Sample `logs/samples/*.zst` Replay Regression (0 false triggers & 0 exceptions)
# ---------------------------------------------------------------------------

def test_real_k8_samples_replay_zero_false_triggers():
  zstd = pytest.importorskip("zstandard")
  samples_dir = REPO_ROOT / "logs" / "samples"
  sample_files = sorted(samples_dir.glob("*.zst"))
  if not sample_files:
    pytest.skip("No local logs/samples/*.zst files")

  sys.path.insert(0, str(REPO_ROOT / "scripts"))
  import extract_rlog
  schema = extract_rlog.load_capnp_schema(extract_rlog.find_log_capnp())

  db = get_k8_osm_db()
  ctrl_off = K8ExitEdgeReleaseController(FakeParams({"K8ExitEdgeRelease": 0}), osm_db=db)
  ctrl_m2 = K8ExitEdgeReleaseController(FakeParams({"K8ExitEdgeRelease": 2}), osm_db=db)

  total_frames = 0
  off_triggers = 0
  m2_false_triggers = 0

  for p in sample_files:
    with open(p, "rb") as f:
      raw = zstd.ZstdDecompressor().stream_reader(f).read()
    cs = None
    radar = None
    cm = None
    ev_iter = schema.Event.read_multiple_bytes(raw)
    while True:
      try:
        ev = next(ev_iter)
      except Exception:
        break
      w = ev.which()
      if w == "carState":
        cs = ev.carState
      elif w == "radarState":
        radar = ev.radarState
      elif w == "carrotMan":
        cm = ev.carrotMan
      elif w == "modelV2" and cs is not None:
        total_frames += 1
        now = ev.logMonoTime / 1e9
        r_side = NS(
          lane_line_info_raw=int(getattr(cs, "rightLaneLine", 0)),
          bsd_hold_counter=1 if getattr(cs, "rightBlindspot", False) else 0,
          side_object_detected=False,
        )
        atc_type = str(getattr(cm, "atcType", "")) if cm is not None else ""
        ctrl_acc = bool(getattr(cs, "vehicleNaviControlledAccessRoad", False))
        kw = dict(
          now=now, carstate=cs, modeldata=ev.modelV2, radar_state=radar, carrot_man=cm,
          right_side=r_side, atc_type=atc_type, blinker_state=BLINKER_RIGHT,
          atc_lane_change_only=(atc_type == "fork right"), earlier_exit=False,
          controlled_access=ctrl_acc, lane_change_state=LaneChangeState.preLaneChange,
          crossing_since=-1.0, lateral_active=True, long_active=True,
          atc_valid=True, indicator_valid=True, nav_allowed=True,
          lane_change_need_torque=0, driver_enabled=False, stalk_press=BLINKER_NONE,
          remote=None, next_lane_change=False, atc_repeat_crossed=False,
          desire_disable_count=0, trailer_maneuver_blocked=False, overtake_busy=False,
        )
        rel_off, _ = ctrl_off.update(**kw)
        rel_m2, _ = ctrl_m2.update(**kw)
        if rel_off:
          off_triggers += 1
        if rel_m2 and atc_type != "fork right":
          m2_false_triggers += 1

  assert total_frames > 5000
  assert off_triggers == 0
  assert m2_false_triggers == 0
