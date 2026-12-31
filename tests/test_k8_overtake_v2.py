"""Comprehensive offline unit & scenario tests for overtake_v2, overtake_boost, and overtake_signal.

Covers:
  - F16 ALL-OFF stock identity (0 IPC writes, 0 carrot.v_cruise mutations) & toggle combinations
  - System / emergency / espActive / driver physical lever & opposite torque guards + cooldowns
  - CanfdBlinkerKick physical blinkerLamp flashing waveform verification (1->0->1) & fail-closed
  - K8 CAN traps: roadCategory=0 default guard, 0x362 white dashed whitelist (==10),
    0x1B5 CLOCK_BOOTTIME freshness & wide-lane saturation, 0000054f TBT dropout 5s hold,
    tollgate 500m pre + 150m post, 2km route fork (incl. K8 stockDisplayFork), F03 orientationRate.z
  - Edge jump 0.25s EMA + 1.3m side-separated lock & freeze/reset during LC (0 Self-Abort)
  - 4-channel corner radar independent EMA, dt>=0.04s, sensor health gate (tbtRearInputsAvailable,
    0x162 icon age, radarErrors), sudden close abort, congestion, HEV ripple, ping-pong
  - Directional crossed_boundary latch (K8 half-width 0.94m -> 1.15m line dist / 0.50m toward target)
  - Pure physical F22 Pass-Confirm, lane-drop discard, TTL 75s, 18s lane-1 blocked timeout
  - overtake_boost: post-crossed_boundary +4.0 kph/s ramp, -2.5 kph/s coasting @ 20Hz & 40Hz,
    carrot.v_cruise sync (long_mpc.py:449), F25/F26, 20Hz local cancel, session_id + mono race guard,
    TTL expiry, and 3-consecutive / 5-in-60s circuit breakers.
"""

import math
from types import SimpleNamespace
import pytest

from openpilot.selfdrive.controls.lib.overtake_signal import (
  IPC_TTL_S,
  KPH_TO_MS,
  OVERTAKE_CONTEXT_KEY,
  OVERTAKE_SIGNAL_KEY,
  OvertakeSignalReader,
  OvertakeSignalWriter,
  SIGNAL_STATE_ACTIVE,
  SIGNAL_STATE_COAST,
  SIGNAL_STATE_OFF,
)
from openpilot.selfdrive.controls.lib.overtake_v2 import (
  CornerChannelState,
  DIR_LEFT,
  DIR_NONE,
  DIR_RIGHT,
  OvertakeV2,
  PHASE_CHANGING_LEFT,
  PHASE_CHANGING_RIGHT,
  PHASE_IDLE,
  PHASE_OVERTAKING,
  PHASE_PREBLINK_LEFT,
  PHASE_PREBLINK_RIGHT,
)
from openpilot.selfdrive.controls.lib.overtake_boost import OvertakeBoost


# ─────────────────────────────────────────────────────────────
# Deterministic test fakes
# ─────────────────────────────────────────────────────────────
class FakeClock:
  def __init__(self, start: float = 100.0, boot_offset_s: float = 5000.0):
    self.t = float(start)
    self.boot_offset_s = float(boot_offset_s)

  def now(self) -> float:
    return self.t

  def boottime_ns(self) -> int:
    # Intentionally offset from monotonic() to test CLOCK_BOOTTIME vs monotonic separation!
    return int((self.t + self.boot_offset_s) * 1e9)

  def step(self, dt: float = 0.05) -> float:
    self.t += dt
    return self.t


class FakeParams:
  def __init__(self, values=None):
    self.store = dict(values or {})
    self.writes = []

  def get_int(self, key: str) -> int:
    return int(self.store.get(key, 0))

  def get_bool(self, key: str) -> bool:
    return bool(self.store.get(key, False))

  def get(self, key: str):
    return self.store.get(key, None)

  def put(self, key: str, val):
    self.writes.append((key, val))
    self.store[key] = val


def make_lead(
  status=False,
  dRel=50.0,
  vLead=22.0,
  aLeadK=0.0,
  yRel=0.0,
  vLat=0.0,
  fcw=False,
  radar=True,
  radarTrackId=1,
  dPath=0.0,
  vRel=None,
):
  ns = SimpleNamespace(
    status=status, dRel=dRel, vLead=vLead, aLead=aLeadK, aLeadK=aLeadK,
    yRel=yRel, vLat=vLat, fcw=fcw, radar=radar, radarTrackId=radarTrackId, dPath=dPath,
  )
  if vRel is not None:
    ns.vRel = vRel
  return ns


def make_carstate(clock: FakeClock, **overrides):
  now_s = clock.now()
  boot_ns = clock.boottime_ns()
  geom = SimpleNamespace(
    receivedMonoTime=boot_ns - 20_000_000,
    leftValid=True,
    rightValid=True,
    leftPositionM=-1.75,
    rightPositionM=1.75,
    leftShapeValid=True,
    rightShapeValid=True,
    leftCurvatureInvM=0.0,
    rightCurvatureInvM=0.0,
  )
  defaults = dict(
    vEgo=100.0 * KPH_TO_MS,
    aEgo=0.0,
    vCruise=100.0,
    vCluRatio=1.0,
    canValid=True,
    canTimeout=False,
    vehicleSensorsInvalid=False,
    trailerConnected=False,
    cruiseCancelState=False,
    paddleStopActive=False,
    standstill=False,
    brakePressed=False,
    gasPressed=False,
    steeringPressed=False,
    steeringTorque=0.0,
    gearShifter="drive",
    carFaultedNonCritical=False,
    stockFcw=False,
    stockAeb=False,
    steerFaultTemporary=False,
    steerFaultPermanent=False,
    espDisabled=False,
    espActive=False,
    leftBlinker=False,
    rightBlinker=False,
    blinkerLever=False,
    blinkerLamp=0,
    turnSignalDriverValid=True,
    turnSignalDriverDirection=0,
    leftBlindspot=False,
    rightBlindspot=False,
    leftBlindspotOem=False,
    rightBlindspotOem=False,
    leftBlindspotOnnx=False,
    rightBlindspotOnnx=False,
    tbtRearInputsAvailable=True,
    tbtRightRearBlocked=False,
    stockDisplayIconMonoTime=boot_ns - 20_000_000,
    stockDisplayIconAgeMs=20,
    leftLongDist=0.0,
    leftRearLongDist=0.0,
    leftRearLatDist=0.0,
    rightLongDist=0.0,
    rightRearLongDist=0.0,
    rightRearLatDist=0.0,
    leftLaneLine=10,
    rightLaneLine=10,
    laneLineInfoMonoTime=boot_ns - 50_000_000,
    stockLaneGeometry=geom,
    vehicleNaviControlledAccessRoad=True,
    naviMotorway=False,
    vehicleNaviCurveRoadAllowed=True,
    naviTunnel=False,
    naviRoundabout=False,
    schoolZoneActive=False,
    speedBumpDistance=0.0,
    vehicleNaviSectionActive=False,
    vehicleNaviJunctionType=0,
    vehicleNaviJunctionDistance=0.0,
    vehicleNaviLaneCount=3,
    vehicleNaviCurrentLane=2,
    stockMapLaneCount=3,
    vehicleNaviTurnSource=0,
    vehicleNaviTurnInfo=-1,
    vehicleNaviTurnDistance=0.0,
    vehicleNaviCurveRouteActive=False,
    vehicleNaviCurveRouteState=0,
    stockDisplayFork=SimpleNamespace(distanceM=0.0),
    speedLimit=100.0,
    cruiseState=SimpleNamespace(enabled=True),
  )
  defaults.update(overrides)
  return SimpleNamespace(**defaults)


def make_model(y_left=-1.75, y_right=1.75, probs=(0.8, 0.85, 0.85, 0.8), edge_stds=(0.6, 0.6), ori_z=None, lc_state="off"):
  if ori_z is None:
    ori_z = [0.0] * 33
  return SimpleNamespace(
    laneLines=[
      SimpleNamespace(y=[y_left - 3.5]),
      SimpleNamespace(y=[y_left]),
      SimpleNamespace(y=[y_right]),
      SimpleNamespace(y=[y_right + 3.5]),
    ],
    laneLineProbs=list(probs),
    roadEdgeStds=list(edge_stds),
    orientationRate=SimpleNamespace(z=list(ori_z)),
    meta=SimpleNamespace(laneChangeState=lc_state),
  )


def make_radar(
  lead_one=None,
  lead_left=None,
  lead_right=None,
  cutin=None,
  errors=None,
  leads_left=None,
  leads_left2=None,
  leads_right=None,
  leads_right2=None,
  leads_cutin=None,
  md_mono_time=0,
):
  if errors is None:
    errors = SimpleNamespace(canError=False, radarFault=False, wrongConfig=False, radarUnavailableTemporary=False)
  return SimpleNamespace(
    leadOne=lead_one or make_lead(status=False),
    leadLeft=lead_left or make_lead(status=False),
    leadRight=lead_right or make_lead(status=False),
    leadsLeft=list(leads_left or []),
    leadsLeft2=list(leads_left2 or []),
    leadsRight=list(leads_right or []),
    leadsRight2=list(leads_right2 or []),
    leadsCutIn=list(leads_cutin or []),
    leadCutInRisk=cutin or make_lead(status=False),
    radarErrors=errors,
    mdMonoTime=int(md_mono_time),
  )


def make_carrot_man(**overrides):
  defaults = dict(
    xTurnInfo=-1,
    xDistToTurn=0.0,
    xSpdType=-1,
    xSpdDist=0.0,
    nRoadLimitSpeed=100.0,
    desiredSpeed=250.0,
    desiredSource="none",
    vTurnSpeed=250.0,
    trafficState=0,
    vehicleNaviSectionActive=False,
  )
  defaults.update(overrides)
  return SimpleNamespace(**defaults)


def make_side(lane_width=3.5, dist_to_edge=5.0, available=True):
  return SimpleNamespace(lane_width=lane_width, dist_to_edge=dist_to_edge, lane_change_available=available)


def build_system(mode=1, right_return=True, boost_kph=15, block_lane1=False, auto_blinker=2, kick=True):
  clock = FakeClock()
  params = FakeParams({
    "OvertakeV2Mode": mode,
    "OvertakeV2RightReturn": right_return,
    "OvertakeV2BoostKph": boost_kph,
    "OvertakeV2BlockLane1": block_lane1,
    "AutoBlinkerControl": auto_blinker,
    "CanfdBlinkerKick": kick,
  })
  pm = FakeParams()
  ov = OvertakeV2(params=params, params_memory=pm, clock=clock.now, boottime_ns_fn=clock.boottime_ns)
  boost = OvertakeBoost(params=params, params_memory=pm, clock=clock.now)
  return clock, params, pm, ov, boost


def warm_up_ready(clock, ov, *, duration_s=3.0, cs_kw=None, rs=None, cm=None, md=None,
                  left_side=None, right_side=None, kick_supported=True, dt=0.05):
  """Run ticks to fill 2.5s side_clear_s, 1.0s dashed_s, and 2.5s lead_slow_s."""
  steps = int(round(duration_s / dt))
  out = None
  for _ in range(steps):
    clock.step(dt)
    cs = make_carstate(clock, **(cs_kw or {}))
    out = ov.update(
      carstate=cs,
      modeldata=md or make_model(),
      radarstate=rs or make_radar(lead_one=make_lead(status=True, dRel=40.0, vLead=80.0 * KPH_TO_MS)),
      carrot_man=cm or make_carrot_man(),
      lateral_active=True,
      long_active=True,
      lane_change_state="off",
      left_side=left_side or make_side(),
      right_side=right_side or make_side(),
      kick_supported=kick_supported,
    )
  return out


def enter_overtaking_phase(clock, ov, *, kick_supported=True):
  """Drive overtake_v2 cleanly from IDLE -> PREBLINK_LEFT -> CHANGING_LEFT -> OVERTAKING."""
  out = warm_up_ready(clock, ov, duration_s=3.0, kick_supported=kick_supported)
  assert out.phase == PHASE_PREBLINK_LEFT
  for _ in range(45):
    clock.step(0.05)
    out = ov.update(
      carstate=make_carstate(clock, blinkerLamp=DIR_LEFT),
      modeldata=make_model(),
      radarstate=make_radar(lead_one=make_lead(status=True, dRel=40.0, vLead=75.0 * KPH_TO_MS)),
      carrot_man=make_carrot_man(),
      lateral_active=True,
      long_active=True,
      lane_change_state="off",
      left_side=make_side(),
      right_side=make_side(),
      kick_supported=kick_supported,
    )
    if out.request_start_dir == DIR_LEFT:
      break
  assert out.request_start_dir == DIR_LEFT
  # Start and complete left lane change
  for st, y_l, y_r in (("laneChangeStarting", -1.5, 2.0), ("laneChangeStarting", -1.0, 2.5), ("laneChangeFinishing", -1.75, 1.75), ("off", -1.75, 1.75)):
    clock.step(0.05)
    out = ov.update(
      carstate=make_carstate(clock, blinkerLamp=DIR_LEFT if st != "off" else 0),
      modeldata=make_model(y_left=y_l, y_right=y_r),
      radarstate=make_radar(),
      carrot_man=make_carrot_man(),
      lateral_active=True,
      long_active=True,
      lane_change_state=st,
      left_side=make_side(),
      right_side=make_side(),
      kick_supported=kick_supported,
    )
  return out


def make_sm(clock, cs=None, rs=None, cm=None, md=None, *, enabled=True, long_active=True,
            navi_connected=False, road_category=0, road_category_valid=False):
  cs_obj = cs or make_carstate(clock)
  rs_obj = rs or make_radar()
  cm_obj = cm or make_carrot_man()
  md_obj = md or make_model()
  cc_obj = SimpleNamespace(longActive=long_active)
  ss_obj = SimpleNamespace(enabled=enabled)
  navi_obj = SimpleNamespace(
    schemaVersion=1,
    connected=navi_connected,
    sessionId="sess1" if navi_connected else "",
    navigationStatus=SimpleNamespace(meta=SimpleNamespace(present=False), offRoute=False),
    laneCurrent=SimpleNamespace(
      meta=SimpleNamespace(present=road_category_valid, receivedMonoTimeNanos=int(clock.now() * 1e9)),
      roadCategory=road_category,
      roadCategoryValid=road_category_valid,
    ),
  )

  class FakeSM:
    def __init__(self):
      self.data = {
        "carState": cs_obj,
        "carControl": cc_obj,
        "selfdriveState": ss_obj,
        "radarState": rs_obj,
        "modelV2": md_obj,
        "carrotMan": cm_obj,
        "carrotNavi": navi_obj,
      }
      self.seen = {k: True for k in self.data}
      self.valid = {k: True for k in self.data}
      self.alive = {k: True for k in self.data}
      self.recv_time = {k: clock.now() for k in self.data}

    def __getitem__(self, k):
      return self.data[k]

  return FakeSM()


# ─────────────────────────────────────────────────────────────
# 1. F16 ALL-OFF & Toggle Combinations
# ─────────────────────────────────────────────────────────────
def test_f16_all_off_zero_ipc_writes_and_stock_identity():
  clock, params, pm, ov, boost = build_system(mode=0, right_return=True, boost_kph=20)
  carrot = SimpleNamespace(v_cruise=100.0 * KPH_TO_MS, xState="cruise", trafficState="off")
  sm = make_sm(clock)

  for _ in range(40):
    clock.step(0.05)
    out = ov.update(
      carstate=make_carstate(clock),
      modeldata=make_model(),
      radarstate=make_radar(lead_one=make_lead(status=True, dRel=35.0, vLead=75.0 * KPH_TO_MS)),
      carrot_man=make_carrot_man(),
      lateral_active=True,
      long_active=True,
      lane_change_state="off",
      left_side=make_side(),
      right_side=make_side(),
      kick_supported=True,
    )
    assert out.active is False
    assert out.reason == "mode_off"
    kph, ms = boost.apply(sm, carrot, 100.0, 100.0, 100.0 * KPH_TO_MS)
    assert kph == 100.0
    assert ms == pytest.approx(100.0 * KPH_TO_MS)
    assert carrot.v_cruise == pytest.approx(100.0 * KPH_TO_MS)

  assert len(pm.writes) == 0


def test_live_toggle_off_resets_state_and_boost_immediately():
  clock, params, pm, ov, boost = build_system(mode=1, boost_kph=15)
  writer = OvertakeSignalWriter(params_memory=pm, clock=clock.now)
  carrot = SimpleNamespace(v_cruise=100.0 * KPH_TO_MS, xState="cruise", trafficState="off")
  out = warm_up_ready(clock, ov, duration_s=3.0)
  assert out.phase == PHASE_PREBLINK_LEFT

  # Ramp OvertakeBoost active before flipping mode -> 0
  writer.publish(mode=1, state=SIGNAL_STATE_ACTIVE, session_id=10, session_start_mono=clock.now(), boost_kph=15.0, force=True)
  for _ in range(10):
    clock.step(0.05)
    kph_active, _ = boost.apply(make_sm(clock), carrot, 100.0, 100.0, 100.0 * KPH_TO_MS)
  assert kph_active > 101.0

  # Flip mode to 0 live after 1s param refresh -> BOTH overtake_v2 AND overtake_boost immediately reset!
  params.store["OvertakeV2Mode"] = 0
  clock.step(1.1)
  out2 = ov.update(
    carstate=make_carstate(clock),
    modeldata=make_model(),
    radarstate=make_radar(lead_one=make_lead(status=True, dRel=35.0, vLead=75.0 * KPH_TO_MS)),
    carrot_man=make_carrot_man(),
    lateral_active=True,
    long_active=True,
    lane_change_state="off",
    left_side=make_side(),
    right_side=make_side(),
    kick_supported=True,
  )
  assert out2.phase == PHASE_IDLE
  assert out2.reason == "mode_off"
  kph_off, _ = boost.apply(make_sm(clock), carrot, 100.0, 100.0, 100.0 * KPH_TO_MS)
  assert kph_off == pytest.approx(100.0)
  assert boost.current_boost_kph == 0.0
  assert boost.last_reason == "mode_off"
  writes_after_off = len(pm.writes)
  clock.step(2.0)
  ov.update(
    carstate=make_carstate(clock),
    modeldata=make_model(),
    radarstate=make_radar(),
    carrot_man=make_carrot_man(),
    lateral_active=True,
    long_active=True,
    lane_change_state="off",
    left_side=make_side(),
    right_side=make_side(),
  )
  assert len(pm.writes) == writes_after_off


# ─────────────────────────────────────────────────────────────
# 2. Physical CanfdBlinkerKick Lamp Waveform & Full Left Overtake
# ─────────────────────────────────────────────────────────────
def test_canfd_blinker_lamp_flashing_waveform_and_start_gate():
  clock, params, pm, ov, _ = build_system(mode=1, boost_kph=15, kick=True)
  out = warm_up_ready(clock, ov, duration_s=3.0, kick_supported=True)
  assert out.phase == PHASE_PREBLINK_LEFT
  assert out.auto_turn_signal_dir == DIR_LEFT
  assert out.own_indicator_dir == DIR_LEFT

  # Simulate 0.6s APRK probe delay before first lamp flash
  for _ in range(12):
    clock.step(0.05)
    out = ov.update(
      carstate=make_carstate(clock, blinkerLamp=0),
      modeldata=make_model(),
      radarstate=make_radar(lead_one=make_lead(status=True, dRel=40.0, vLead=80.0 * KPH_TO_MS)),
      carrot_man=make_carrot_man(),
      lateral_active=True,
      long_active=True,
      lane_change_state="off",
      left_side=make_side(),
      right_side=make_side(),
      kick_supported=True,
    )
    assert out.phase == PHASE_PREBLINK_LEFT
    assert out.request_start_dir == DIR_NONE

  # Simulate realistic 1->0->1->0 flashing (0.35s on, 0.35s off) for 1.85s
  # Note: carState.leftBlinker=True echo must NOT self-cancel when driver_blinker_state=0!
  started = False
  for i in range(40):
    clock.step(0.05)
    lamp = DIR_LEFT if (i % 14) < 7 else 0
    out = ov.update(
      carstate=make_carstate(clock, blinkerLamp=lamp, leftBlinker=True),
      modeldata=make_model(),
      radarstate=make_radar(lead_one=make_lead(status=True, dRel=35.0, vLead=80.0 * KPH_TO_MS)),
      carrot_man=make_carrot_man(),
      lateral_active=True,
      long_active=True,
      lane_change_state="off",
      left_side=make_side(),
      right_side=make_side(),
      driver_blinker_state=DIR_NONE,
      kick_supported=True,
    )
    if out.request_start_dir == DIR_LEFT:
      started = True
      assert out.boost_state == SIGNAL_STATE_OFF  # Boost still OFF before crossed_boundary!
      break
  assert started is True


def test_blinker_lamp_not_lit_cancels_preblink_fail_closed():
  clock, _, _, ov, _ = build_system(mode=1, kick=True)
  out = warm_up_ready(clock, ov, duration_s=3.0, kick_supported=True)
  assert out.phase == PHASE_PREBLINK_LEFT

  # Lamp stays dark for 2.3s -> must cancel, never change lanes without exterior blinker
  cancelled = False
  for _ in range(50):
    clock.step(0.05)
    out = ov.update(
      carstate=make_carstate(clock, blinkerLamp=0),
      modeldata=make_model(),
      radarstate=make_radar(lead_one=make_lead(status=True, dRel=40.0, vLead=80.0 * KPH_TO_MS)),
      carrot_man=make_carrot_man(),
      lateral_active=True,
      long_active=True,
      lane_change_state="off",
      left_side=make_side(),
      right_side=make_side(),
      kick_supported=True,
    )
    assert out.request_start_dir == DIR_NONE
    if out.reason == "preblink_lamp_not_lit":
      cancelled = True
      break
  assert cancelled is True
  assert ov.state.phase == PHASE_IDLE


# ─────────────────────────────────────────────────────────────
# 3. Directional crossed_boundary Latch, Abort, & Post-Boundary Boost
# ─────────────────────────────────────────────────────────────
def test_directional_crossed_boundary_and_post_boundary_boost():
  clock, _, _, ov, _ = build_system(mode=1, boost_kph=15, kick=True)
  out = warm_up_ready(clock, ov, duration_s=3.0, kick_supported=True)
  assert out.phase == PHASE_PREBLINK_LEFT

  # Complete 1.8s preblink (with physical lamp lit) -> request start -> enter laneChangeStarting
  for _ in range(42):
    clock.step(0.05)
    out = ov.update(
      carstate=make_carstate(clock, blinkerLamp=DIR_LEFT),
      modeldata=make_model(),
      radarstate=make_radar(lead_one=make_lead(status=True, dRel=35.0, vLead=80.0 * KPH_TO_MS)),
      carrot_man=make_carrot_man(),
      lateral_active=True,
      long_active=True,
      lane_change_state="off",
      left_side=make_side(),
      right_side=make_side(),
      kick_supported=True,
    )
    if out.request_start_dir == DIR_LEFT:
      break
  assert out.request_start_dir == DIR_LEFT

  # Confirm transition to CHANGING_LEFT while car is offset +0.55m RIGHT (opposite side!)
  # Must NOT latch crossed_boundary prematurely and boost must STILL be OFF!
  clock.step(0.05)
  out = ov.update(
    carstate=make_carstate(clock),
    modeldata=make_model(y_left=-2.30, y_right=1.20),  # center_y = -0.55 (right of center)
    radarstate=make_radar(lead_one=make_lead(status=True, dRel=35.0, vLead=80.0 * KPH_TO_MS)),
    carrot_man=make_carrot_man(),
    lateral_active=True,
    long_active=True,
    lane_change_state="laneChangeStarting",
    left_side=make_side(),
    right_side=make_side(),
    kick_supported=True,
  )
  assert out.phase == PHASE_CHANGING_LEFT
  assert ov.state.crossed_boundary is False
  assert out.boost_state == SIGNAL_STATE_OFF

  # Move left until dist_to_target_line = 1.10 m (<= 1.15 m, K8 half-width 0.94 m!) -> latches & starts boost!
  clock.step(0.05)
  out = ov.update(
    carstate=make_carstate(clock),
    modeldata=make_model(y_left=-1.10, y_right=2.40),
    radarstate=make_radar(lead_one=make_lead(status=True, dRel=35.0, vLead=80.0 * KPH_TO_MS)),
    carrot_man=make_carrot_man(),
    lateral_active=True,
    long_active=True,
    lane_change_state="laneChangeStarting",
    left_side=make_side(),
    right_side=make_side(),
    kick_supported=True,
  )
  assert ov.state.crossed_boundary is True
  assert out.boost_state == SIGNAL_STATE_ACTIVE

  # Sudden BSD danger AFTER crossed_boundary == True -> MUST NOT abort/counter-steer!
  clock.step(0.05)
  out = ov.update(
    carstate=make_carstate(clock, leftBlindspot=True),
    modeldata=make_model(y_left=-0.90, y_right=2.60),
    radarstate=make_radar(),
    carrot_man=make_carrot_man(),
    lateral_active=True,
    long_active=True,
    lane_change_state="laneChangeStarting",
    left_side=make_side(),
    right_side=make_side(),
    kick_supported=True,
  )
  assert out.abort_lane_change is False

  # Emergency brake AFTER crossed_boundary == True -> MUST immediately yield (abort_lane_change=True, blinker OFF)!
  clock.step(0.05)
  out = ov.update(
    carstate=make_carstate(clock, brakePressed=True),
    modeldata=make_model(y_left=-0.80, y_right=2.70),
    radarstate=make_radar(),
    carrot_man=make_carrot_man(),
    lateral_active=True,
    long_active=False,
    lane_change_state="laneChangeFinishing",
    left_side=make_side(),
    right_side=make_side(),
    kick_supported=True,
  )
  assert out.abort_lane_change is True
  assert out.auto_turn_signal_dir == DIR_NONE
  assert out.boost_state == SIGNAL_STATE_OFF


def test_safe_abort_before_crossed_boundary_on_sudden_close():
  clock, _, _, ov, _ = build_system(mode=1, kick=True)
  warm_up_ready(clock, ov, duration_s=3.0, kick_supported=True)
  for _ in range(42):
    clock.step(0.05)
    out = ov.update(
      carstate=make_carstate(clock, blinkerLamp=DIR_LEFT),
      modeldata=make_model(),
      radarstate=make_radar(lead_one=make_lead(status=True, dRel=35.0, vLead=80.0 * KPH_TO_MS)),
      carrot_man=make_carrot_man(),
      lateral_active=True,
      long_active=True,
      lane_change_state="off",
      left_side=make_side(),
      right_side=make_side(),
      kick_supported=True,
    )
    if out.request_start_dir == DIR_LEFT:
      break
  # Enter CHANGING_LEFT centered (not crossed) with a rear car at 24.5 m
  clock.step(0.05)
  ov.update(
    carstate=make_carstate(clock, leftRearLongDist=24.5),
    modeldata=make_model(y_left=-1.75, y_right=1.75),
    radarstate=make_radar(lead_one=make_lead(status=True, dRel=35.0, vLead=80.0 * KPH_TO_MS)),
    carrot_man=make_carrot_man(),
    lateral_active=True,
    long_active=True,
    lane_change_state="laneChangeStarting",
    left_side=make_side(),
    right_side=make_side(),
    kick_supported=True,
  )
  # Next tick: ultra-fast vehicle jumps 24.5 -> 19.0 m (valid->valid > 5m drop within 22m!) -> immediate safe abort!
  clock.step(0.05)
  out = ov.update(
    carstate=make_carstate(clock, leftRearLongDist=19.0),
    modeldata=make_model(y_left=-1.60, y_right=1.90),
    radarstate=make_radar(lead_one=make_lead(status=True, dRel=35.0, vLead=80.0 * KPH_TO_MS)),
    carrot_man=make_carrot_man(),
    lateral_active=True,
    long_active=True,
    lane_change_state="laneChangeStarting",
    left_side=make_side(),
    right_side=make_side(),
    kick_supported=True,
  )
  assert out.abort_lane_change is True
  assert "abort:" in out.reason
  assert out.boost_state == SIGNAL_STATE_OFF


# ─────────────────────────────────────────────────────────────
# 4. Road Blocks, K8 CAN Traps, Edge Jump, & Sensor Health Gate
# ─────────────────────────────────────────────────────────────
def test_road_whitelist_rejects_yellow_20_solid_11_fork_15_and_holds():
  # 1) White solid (11, F19) MUST NEVER allow overtake
  clock_s, _, _, ov_s, _ = build_system(mode=1, kick=True)
  out_solid = warm_up_ready(clock_s, ov_s, duration_s=3.0, cs_kw={"leftLaneLine": 11}, kick_supported=True)
  assert out_solid.phase == PHASE_IDLE
  assert ov_s.road.left_dashed_s == 0.0

  # 2) Yellow dashed (20) must NEVER allow overtake (stricter than old 10/20 rule) + 12s hold
  clock, _, _, ov, _ = build_system(mode=1, kick=True)
  out = warm_up_ready(clock, ov, duration_s=3.0, cs_kw={"leftLaneLine": 20}, kick_supported=True)
  assert out.phase == PHASE_IDLE
  assert ov.road.left_color_hold_until > clock.now()

  # Even after switching to white dashed (10), hold remains active for 12s
  out2 = warm_up_ready(clock, ov, duration_s=2.0, cs_kw={"leftLaneLine": 10}, kick_supported=True)
  assert out2.phase == PHASE_IDLE

  # 3) Fork entrance (15) on right sets 9s right lock
  clock.step(0.05)
  ov.update(
    carstate=make_carstate(clock, rightLaneLine=15),
    modeldata=make_model(),
    radarstate=make_radar(),
    carrot_man=make_carrot_man(),
    lateral_active=True,
    long_active=True,
    lane_change_state="off",
    left_side=make_side(),
    right_side=make_side(),
  )
  assert ov.road.right_fork15_hold_until >= clock.now() + 8.5


def test_sensor_health_gate_blocks_zero_dist_when_bsd_or_icons_stale():
  clock, _, _, ov, _ = build_system(mode=1, kick=True)
  # tbtRearInputsAvailable == False -> dist=0.0 must NOT be treated as clear!
  out = warm_up_ready(clock, ov, duration_s=3.0, cs_kw={"tbtRearInputsAvailable": False}, kick_supported=True)
  assert out.phase == PHASE_IDLE
  assert ov.radar.left_side_clear_s == 0.0

  # Stale 0x162 display icons (age 800 ms) -> blocked
  out2 = warm_up_ready(clock, ov, duration_s=3.0, cs_kw={"stockDisplayIconAgeMs": 800}, kick_supported=True)
  assert out2.phase == PHASE_IDLE
  assert ov.radar.left_side_clear_s == 0.0

  # radarErrors.radarFault == True -> blocked
  err_rs = make_radar(
    lead_one=make_lead(status=True, dRel=40.0, vLead=80.0 * KPH_TO_MS),
    errors=SimpleNamespace(canError=False, radarFault=True, wrongConfig=False, radarUnavailableTemporary=False),
  )
  out3 = warm_up_ready(clock, ov, duration_s=3.0, rs=err_rs, kick_supported=True)
  assert out3.phase == PHASE_IDLE


def test_0x1b5_boottime_freshness_and_wide_lane_saturation():
  clock, _, _, ov, _ = build_system(mode=1, kick=True)
  # One side saturated (leftValid=False, rightValid=True) with fresh CLOCK_BOOTTIME -> STILL ALLOWED!
  cs_sat = make_carstate(clock)
  cs_sat.stockLaneGeometry.leftValid = False
  cs_sat.stockLaneGeometry.rightValid = True
  ok, _ = ov._stock_geometry_cross_check(cs_sat, make_model(), is_left=True)
  assert ok is True

  # Both invalid -> BLOCKED
  cs_sat.stockLaneGeometry.rightValid = False
  ok, reason = ov._stock_geometry_cross_check(cs_sat, make_model(), is_left=True)
  assert ok is False and reason == "stock_geom_both_invalid"

  # Position mismatch > 0.55 m -> BLOCKED
  cs_mis = make_carstate(clock)
  cs_mis.stockLaneGeometry.leftPositionM = -1.0  # vision is -1.75 -> diff 0.75 m > 0.55 m
  ok, reason = ov._stock_geometry_cross_check(cs_mis, make_model(y_left=-1.75), is_left=True)
  assert ok is False and reason == "stock_vision_pos_mismatch"

  # Stale receivedMonoTime (> 350 ms) -> BLOCKED
  cs_stale = make_carstate(clock)
  cs_stale.stockLaneGeometry.receivedMonoTime = clock.boottime_ns() - 600_000_000
  ok, reason = ov._stock_geometry_cross_check(cs_stale, make_model(), is_left=True)
  assert ok is False and reason == "stock_geom_stale"


def test_k8_route_fork_2km_including_stock_display_fork_and_toll_150m_post():
  clock, _, _, ov, _ = build_system(mode=1, kick=True)
  # K8 0x4BF selected highway exit via stockDisplayFork.distanceM = 1500 m -> blocks overtake!
  out = warm_up_ready(
    clock, ov, duration_s=3.0,
    cs_kw={
      "vehicleNaviCurveRouteActive": True,
      "vehicleNaviCurveRouteState": 1,
      "stockDisplayFork": SimpleNamespace(distanceM=1500.0),
    },
    kick_supported=True,
  )
  assert out.phase == PHASE_IDLE
  assert out.reason == "route_fork_2km"

  # Tollgate 500 m pre -> then passes (xTurnInfo=-1) -> 150 m post distance lock holds!
  clock2, _, _, ov2, _ = build_system(mode=1, kick=True)
  warm_up_ready(clock2, ov2, duration_s=0.5, cm=make_carrot_man(xTurnInfo=6, xDistToTurn=200.0), kick_supported=True)
  assert ov2.road.toll_near_seen is True
  # Pass tollgate: xTurnInfo drops to -1 -> toll_post_remain_m = 150 m
  clock2.step(0.05)
  out_post = ov2.update(
    carstate=make_carstate(clock2, vEgo=20.0),
    modeldata=make_model(),
    radarstate=make_radar(),
    carrot_man=make_carrot_man(xTurnInfo=-1, xDistToTurn=0.0),
    lateral_active=True,
    long_active=True,
    lane_change_state="off",
    left_side=make_side(),
    right_side=make_side(),
    kick_supported=True,
  )
  assert ov2.road.toll_post_remain_m > 140.0
  assert "tollgate" in out_post.reason


def test_desired_source_road_does_not_false_block_but_cam_does():
  clock, _, _, ov, _ = build_system(mode=1, kick=True)
  # Plain 'road' speed limit clamp (100 < 110) must NOT block normal highway overtake
  out = warm_up_ready(
    clock, ov, duration_s=3.0,
    cs_kw={"vCruise": 110.0, "vEgo": 100.0 * KPH_TO_MS},
    cm=make_carrot_man(desiredSpeed=100.0, desiredSource="road"),
    kick_supported=True,
  )
  assert out.phase == PHASE_PREBLINK_LEFT

  # Real 'cam' speed camera decel MUST block
  clock2, _, _, ov2, _ = build_system(mode=1, kick=True)
  out2 = warm_up_ready(
    clock2, ov2, duration_s=3.0,
    cs_kw={"vCruise": 110.0, "vEgo": 100.0 * KPH_TO_MS},
    cm=make_carrot_man(desiredSpeed=100.0, desiredSource="cam"),
    kick_supported=True,
  )
  assert out2.phase == PHASE_IDLE


def test_edge_jump_side_separated_and_frozen_during_lc():
  clock, _, _, ov, _ = build_system(mode=1, kick=True)
  # Stabilize baseline edges at 4.5 m
  for _ in range(15):
    clock.step(0.05)
    ov.update(
      carstate=make_carstate(clock),
      modeldata=make_model(),
      radarstate=make_radar(),
      carrot_man=make_carrot_man(),
      lateral_active=True,
      long_active=True,
      lane_change_state="off",
      left_side=make_side(dist_to_edge=4.5),
      right_side=make_side(dist_to_edge=4.5),
    )
  # Right rest-area pocket opens +3.0 m -> right_edge_hold triggers, left_edge_hold stays clear!
  for _ in range(10):
    clock.step(0.05)
    ov.update(
      carstate=make_carstate(clock),
      modeldata=make_model(),
      radarstate=make_radar(),
      carrot_man=make_carrot_man(),
      lateral_active=True,
      long_active=True,
      lane_change_state="off",
      left_side=make_side(dist_to_edge=4.5),
      right_side=make_side(dist_to_edge=7.5),
    )
  assert ov.road.right_edge_hold_until > clock.now()
  assert ov.road.left_edge_hold_until <= clock.now()

  # During laneChangeStarting, edge jump MUST be frozen (0 Self-Abort) and reset after off!
  clock.step(0.05)
  ov.update(
    carstate=make_carstate(clock),
    modeldata=make_model(),
    radarstate=make_radar(),
    carrot_man=make_carrot_man(),
    lateral_active=True,
    long_active=True,
    lane_change_state="laneChangeStarting",
    left_side=make_side(dist_to_edge=1.5),
    right_side=make_side(dist_to_edge=8.0),
  )
  assert ov.road.edge_frozen is True
  assert ov.road.left_edge_hold_until <= clock.now()


def test_hev_1tick_aego_ripple_and_normal_acc_decel_do_not_self_block():
  # 1) Normal ACC deceleration (-1.3 m/s^2) while approaching slow truck must NOT block overtake
  clock, _, _, ov, _ = build_system(mode=1, kick=True)
  out = warm_up_ready(clock, ov, duration_s=3.0, cs_kw={"aEgo": -1.3}, kick_supported=True)
  assert out.phase == PHASE_PREBLINK_LEFT

  # 2) Real 1-tick HEV EV<->engine aEgo spike (-2.2 m/s^2 for 1 tick = 0.05 s < 0.25 s debounce) MUST NOT block!
  clock_r, _, _, ov_r, _ = build_system(mode=1, kick=True)
  for idx in range(60):
    clock_r.step(0.05)
    a_val = -2.2 if idx == 20 else -0.4
    out_r = ov_r.update(
      carstate=make_carstate(clock_r, aEgo=a_val),
      modeldata=make_model(),
      radarstate=make_radar(lead_one=make_lead(status=True, dRel=40.0, vLead=80.0 * KPH_TO_MS)),
      carrot_man=make_carrot_man(),
      lateral_active=True, long_active=True, lane_change_state="off",
      left_side=make_side(), right_side=make_side(), kick_supported=True,
    )
    if out_r.phase == PHASE_PREBLINK_LEFT:
      break
  assert out_r.phase == PHASE_PREBLINK_LEFT
  assert ov_r.radar.a_ego_decel.active is False

  # 3) Sustained hard decel (-2.0 m/s^2 for >= 0.25 s) MUST block
  clock2, _, _, ov2, _ = build_system(mode=1, kick=True)
  out2 = warm_up_ready(clock2, ov2, duration_s=3.0, cs_kw={"aEgo": -2.0}, kick_supported=True)
  assert out2.phase == PHASE_IDLE
  assert ov2.radar.a_ego_decel.active is True


def test_preemptive_overtake_and_min_distance_no_false_blinker_loop():
  clock, _, _, ov, _ = build_system(mode=1, kick=True)
  # At 100 kph (27.78 m/s), min entry distance is 25.0 m -> 20 m is blocked (no 1.8s false blink loop!)
  out_close = warm_up_ready(
    clock, ov, duration_s=3.0,
    rs=make_radar(lead_one=make_lead(status=True, dRel=20.0, vLead=80.0 * KPH_TO_MS)),
    kick_supported=True,
  )
  assert out_close.phase == PHASE_IDLE

  # Preemptive 75 m with cruise > lead + 10 kph triggers cleanly
  clock2, _, _, ov2, _ = build_system(mode=1, kick=True)
  out_pre = warm_up_ready(
    clock2, ov2, duration_s=3.0,
    rs=make_radar(lead_one=make_lead(status=True, dRel=75.0, vLead=80.0 * KPH_TO_MS)),
    kick_supported=True,
  )
  assert out_pre.phase == PHASE_PREBLINK_LEFT


# ─────────────────────────────────────────────────────────────
# 5. Pure Physical F22 Pass-Confirm, Ping-Pong, & Lane-Drop Discard
# ─────────────────────────────────────────────────────────────
def _enter_overtaking_phase(clock, ov):
  ov.state.phase = PHASE_OVERTAKING
  ov.state.overtake_complete_mono = clock.now()
  ov.state.return_pending = True
  ov.state.return_pending_mono = clock.now()
  ov.state.overtake_start_lane_count = 3
  ov.state.overtake_target_v_ms = 80.0 * KPH_TO_MS
  ov.state.seen_target_right = False
  ov.state.passed_confirmed = False
  ov.state.passed_confirmed_mono = 0.0
  ov.state.boost_state = SIGNAL_STATE_ACTIVE
  ov.state.boost_active_start_mono = clock.now()
  ov.state.boost_continuous_start_mono = clock.now()


def test_pure_physical_f22_pass_confirm_and_return_hold():
  clock, _, _, ov, _ = build_system(mode=1, right_return=True, kick=True)
  _enter_overtaking_phase(clock, ov)

  # Run 10 seconds with NO physical right OEM BSD / corner radar detection (even if ONNX rightBlindspot flickers!)
  for i in range(200):
    clock.step(0.05)
    out = ov.update(
      carstate=make_carstate(clock, rightBlindspot=(i == 10), rightBlindspotOem=False, rightLongDist=0.0, rightRearLongDist=0.0),
      modeldata=make_model(),
      radarstate=make_radar(),
      carrot_man=make_carrot_man(),
      lateral_active=True,
      long_active=True,
      lane_change_state="off",
      left_side=make_side(),
      right_side=make_side(),
      kick_supported=True,
    )
    assert out.phase == PHASE_OVERTAKING  # NEVER timer-only return!
  assert ov.state.passed_confirmed is False

  # Now physical OEM BSD detects overtaken truck for 0.5s, then clears for 2.6s -> passed_confirmed == True!
  for _ in range(10):
    clock.step(0.05)
    ov.update(
      carstate=make_carstate(clock, rightBlindspot=True, rightBlindspotOem=True, rightRearLongDist=10.0),
      modeldata=make_model(),
      radarstate=make_radar(),
      carrot_man=make_carrot_man(),
      lateral_active=True,
      long_active=True,
      lane_change_state="off",
      left_side=make_side(),
      right_side=make_side(),
      kick_supported=True,
    )
  assert ov.state.seen_target_right is True

  # Wait 2.6s clear -> passed_confirmed turns True, then must still wait 3.0s post-pass before PREBLINK_RIGHT!
  for _ in range(54):
    clock.step(0.05)
    out = ov.update(
      carstate=make_carstate(clock),
      modeldata=make_model(),
      radarstate=make_radar(),
      carrot_man=make_carrot_man(),
      lateral_active=True,
      long_active=True,
      lane_change_state="off",
      left_side=make_side(),
      right_side=make_side(),
      kick_supported=True,
    )
  assert ov.state.passed_confirmed is True
  assert out.phase == PHASE_OVERTAKING  # Still waiting 3.0s post-pass margin!

  # After 3.1s post-pass -> enters PREBLINK_RIGHT and switches boost to COAST!
  for _ in range(64):
    clock.step(0.05)
    out = ov.update(
      carstate=make_carstate(clock),
      modeldata=make_model(),
      radarstate=make_radar(),
      carrot_man=make_carrot_man(),
      lateral_active=True,
      long_active=True,
      lane_change_state="off",
      left_side=make_side(),
      right_side=make_side(),
      kick_supported=True,
    )
    if out.phase == PHASE_PREBLINK_RIGHT:
      break
  assert out.phase == PHASE_PREBLINK_RIGHT
  assert out.boost_state == SIGNAL_STATE_COAST


def test_lane_drop_and_outermost_lane_permanently_discard_return_pending():
  # Case A: Lane drop ONLY (3 lanes -> 2 lanes while in lane 1, NOT outermost) -> discards return_pending!
  clock, _, _, ov, _ = build_system(mode=1, right_return=True, kick=True)
  _enter_overtaking_phase(clock, ov)
  assert ov.state.return_pending is True
  clock.step(0.05)
  ov.update(
    carstate=make_carstate(clock, vehicleNaviLaneCount=2, stockMapLaneCount=2, vehicleNaviCurrentLane=1),
    modeldata=make_model(),
    radarstate=make_radar(),
    carrot_man=make_carrot_man(),
    lateral_active=True, long_active=True, lane_change_state="off",
    left_side=make_side(), right_side=make_side(), kick_supported=True,
  )
  assert ov.state.return_pending is False

  # Case B: Outermost lane ONLY (lane count stays 3 -> 3, cur_lane=3 >= 3, NO lane drop):
  # Holds during 1.5 s post-overtake grace (prevents K8CamLaneIndex 0.8 s hold false cancel),
  # then discards return_pending cleanly after 1.5 s grace + 0.5 s continuous debounce!
  clock2, _, _, ov2, _ = build_system(mode=1, right_return=True, kick=True)
  _enter_overtaking_phase(clock2, ov2)
  assert ov2.state.return_pending is True
  for _ in range(18):  # 0.90 s (< 1.5 s grace) -> must NOT cancel prematurely
    clock2.step(0.05)
    ov2.update(
      carstate=make_carstate(clock2, vehicleNaviLaneCount=3, stockMapLaneCount=3, vehicleNaviCurrentLane=3),
      modeldata=make_model(),
      radarstate=make_radar(),
      carrot_man=make_carrot_man(),
      lateral_active=True, long_active=True, lane_change_state="off",
      left_side=make_side(), right_side=make_side(), kick_supported=True,
    )
  assert ov2.state.return_pending is True
  for _ in range(30):  # advance past 1.5 s grace + 0.5 s debounce -> permanently discards!
    clock2.step(0.05)
    ov2.update(
      carstate=make_carstate(clock2, vehicleNaviLaneCount=3, stockMapLaneCount=3, vehicleNaviCurrentLane=3),
      modeldata=make_model(),
      radarstate=make_radar(),
      carrot_man=make_carrot_man(),
      lateral_active=True, long_active=True, lane_change_state="off",
      left_side=make_side(), right_side=make_side(), kick_supported=True,
    )
  assert ov2.state.return_pending is False


def test_right_return_pingpong_15s_catchup_blocks_return():
  clock, _, _, ov, _ = build_system(mode=1, right_return=True, kick=True)
  # 100 kph (27.78 m/s) cruise vs 72 kph (20.0 m/s) leadRight at 90 m -> catchup = 90 / 7.78 = 11.6 s < 15 s!
  rs = make_radar(lead_right=make_lead(status=True, dRel=90.0, vLead=72.0 * KPH_TO_MS))
  ok = ov._target_front_ok(
    side="right",
    carstate=make_carstate(clock),
    radarstate=rs,
    v_ego_ms=100.0 * KPH_TO_MS,
    base_v_cruise_ms=100.0 * KPH_TO_MS,
    preemptive=False,
  )
  assert ok is False


def test_mode2_national_road_and_roadcategory_zero_default_never_highway():
  clock, params, pm, ov, boost = build_system(mode=1, kick=True)
  # Disconnected carrotNavi has roadCategory=0 default, roadCategoryValid=False -> MUST NOT be highway!
  sm = make_sm(clock, cs=make_carstate(clock, vehicleNaviControlledAccessRoad=False, vehicleNaviCurveRoadAllowed=False),
               navi_connected=False, road_category=0, road_category_valid=False)
  carrot = SimpleNamespace(v_cruise=80.0 * KPH_TO_MS, xState="cruise", trafficState="off")
  clock.step(0.05)
  boost.apply(sm, carrot, 80.0, 80.0, 80.0 * KPH_TO_MS)

  out = warm_up_ready(
    clock, ov, duration_s=3.0,
    cs_kw={"vehicleNaviControlledAccessRoad": False, "vehicleNaviCurveRoadAllowed": False, "vCruise": 80.0, "vEgo": 80.0 * KPH_TO_MS},
    kick_supported=True,
  )
  assert out.phase == PHASE_IDLE

  # Mode 2 on 80 kph national road: needs 5.0 s confirmation BEFORE lead_slow_s (2.5 s) starts
  clock2, _, _, ov2, _ = build_system(mode=2, kick=True)
  out_3s = warm_up_ready(
    clock2, ov2, duration_s=3.0,
    cs_kw={"vehicleNaviControlledAccessRoad": False, "vehicleNaviCurveRoadAllowed": False, "speedLimit": 80.0, "vCruise": 80.0, "vEgo": 75.0 * KPH_TO_MS},
    cm=make_carrot_man(nRoadLimitSpeed=80.0),
    rs=make_radar(lead_one=make_lead(status=True, dRel=40.0, vLead=60.0 * KPH_TO_MS)),
    kick_supported=True,
  )
  assert out_3s.phase == PHASE_IDLE  # < 5.0 s national confirmation
  # Reach 5.5 s (national confirmed at 5.0 s, lead_slow only 0.5 s) -> still IDLE
  out_55s = warm_up_ready(
    clock2, ov2, duration_s=2.5,
    cs_kw={"vehicleNaviControlledAccessRoad": False, "vehicleNaviCurveRoadAllowed": False, "speedLimit": 80.0, "vCruise": 80.0, "vEgo": 75.0 * KPH_TO_MS},
    cm=make_carrot_man(nRoadLimitSpeed=80.0),
    rs=make_radar(lead_one=make_lead(status=True, dRel=40.0, vLead=60.0 * KPH_TO_MS)),
    kick_supported=True,
  )
  assert out_55s.phase == PHASE_IDLE
  # Red traffic signal resets national_ok_s and imposes 12.0 s traffic_stop_hold!
  out_red = warm_up_ready(
    clock2, ov2, duration_s=0.5,
    cs_kw={"vehicleNaviControlledAccessRoad": False, "vehicleNaviCurveRoadAllowed": False, "speedLimit": 80.0, "vCruise": 80.0, "vEgo": 75.0 * KPH_TO_MS},
    cm=make_carrot_man(nRoadLimitSpeed=80.0, trafficState=1),
    rs=make_radar(lead_one=make_lead(status=True, dRel=40.0, vLead=60.0 * KPH_TO_MS)),
    kick_supported=True,
  )
  assert out_red.phase == PHASE_IDLE
  # Wait 10 s after red (< 12 s hold) -> MUST remain IDLE
  out_hold = warm_up_ready(
    clock2, ov2, duration_s=10.0,
    cs_kw={"vehicleNaviControlledAccessRoad": False, "vehicleNaviCurveRoadAllowed": False, "speedLimit": 80.0, "vCruise": 80.0, "vEgo": 75.0 * KPH_TO_MS},
    cm=make_carrot_man(nRoadLimitSpeed=80.0, trafficState=0),
    rs=make_radar(lead_one=make_lead(status=True, dRel=40.0, vLead=60.0 * KPH_TO_MS)),
    kick_supported=True,
  )
  assert out_hold.phase == PHASE_IDLE
  # Wait remaining 2.5 s hold + 5.0 s national confirmation + 2.6 s lead_slow -> triggers PREBLINK_LEFT!
  out_ok = warm_up_ready(
    clock2, ov2, duration_s=10.5,
    cs_kw={"vehicleNaviControlledAccessRoad": False, "vehicleNaviCurveRoadAllowed": False, "speedLimit": 80.0, "vCruise": 80.0, "vEgo": 75.0 * KPH_TO_MS},
    cm=make_carrot_man(nRoadLimitSpeed=80.0, trafficState=0),
    rs=make_radar(lead_one=make_lead(status=True, dRel=40.0, vLead=60.0 * KPH_TO_MS)),
    kick_supported=True,
  )
  assert out_ok.phase == PHASE_PREBLINK_LEFT


# ─────────────────────────────────────────────────────────────
# 6. OvertakeBoost: carrot.v_cruise Sync, 40Hz dt, F25/F26, Cancel & Race
# ─────────────────────────────────────────────────────────────
def test_boost_ramp_coasting_40hz_dt_and_carrot_vcruise_sync():
  clock, params, pm, _, boost = build_system(mode=1, boost_kph=12)
  writer = OvertakeSignalWriter(params_memory=pm, clock=clock.now)
  carrot = SimpleNamespace(v_cruise=100.0 * KPH_TO_MS, xState="cruise", trafficState="off")

  # Initial engage sync (tick continuously at 40Hz across 0.5 s grace period)
  for _ in range(20):
    clock.step(0.025)
    sm = make_sm(clock, cs=make_carstate(clock, vCruise=100.0, vEgo=100.0 * KPH_TO_MS, vCluRatio=0.98))
    boost.apply(sm, carrot, 100.0, 100.0, 100.0 * KPH_TO_MS * 0.98)

  # Publish active boost session
  writer.publish(mode=1, state=SIGNAL_STATE_ACTIVE, session_id=1, session_start_mono=clock.now(), boost_kph=12.0, force=True)

  # Run 40Hz (dt=0.025s) for 2.0s -> ramp should be +4.0 kph/s * 2.0s = ~+8.0 kph (NOT doubled to +16!)
  for _ in range(80):
    clock.step(0.025)
    sm = make_sm(clock, cs=make_carstate(clock, vCruise=100.0, vEgo=100.0 * KPH_TO_MS, vCluRatio=0.98))
    kph, ms = boost.apply(sm, carrot, 100.0, 100.0, 100.0 * KPH_TO_MS * 0.98)
  assert 107.5 <= kph <= 108.5
  # Crucial long_mpc.py:449 sync verification!
  assert carrot.v_cruise == pytest.approx(kph * KPH_TO_MS * 0.98)

  # Switch to COAST at 40Hz for 2.0s -> once 5Hz poll sees COAST (<= 0.2s), drops strictly monotonically at -2.5 kph/s
  writer.publish(mode=1, state=SIGNAL_STATE_COAST, session_id=1, session_start_mono=clock.now() - 2.0, boost_kph=12.0, force=True)
  peak_kph = kph
  prev_kph = None
  coast_ticks = 0
  for _ in range(88):
    clock.step(0.025)
    sm = make_sm(clock, cs=make_carstate(clock, vCruise=100.0, vEgo=100.0 * KPH_TO_MS, vCluRatio=0.98))
    kph, ms = boost.apply(sm, carrot, 100.0, 100.0, 100.0 * KPH_TO_MS * 0.98)
    if boost.coasting:
      coast_ticks += 1
      if prev_kph is not None:
        assert kph <= prev_kph + 1e-6  # F26 strictly monotonic non-increasing while coasting!
      prev_kph = kph
    else:
      peak_kph = max(peak_kph, kph)
  assert coast_ticks >= 72
  assert (peak_kph - kph) == pytest.approx(coast_ticks * 0.025 * 2.5, abs=0.4)


def test_boost_local_cancel_heartbeat_race_and_ttl_expiry():
  clock, params, pm, _, boost = build_system(mode=1, boost_kph=15)
  writer = OvertakeSignalWriter(params_memory=pm, clock=clock.now)
  carrot = SimpleNamespace(v_cruise=100.0 * KPH_TO_MS, xState="cruise", trafficState="off")

  # Engage & pass 0.3s sync grace
  for _ in range(10):
    clock.step(0.05)
    boost.apply(make_sm(clock), carrot, 100.0, 100.0, 100.0 * KPH_TO_MS)

  sess_start = clock.now()
  writer.publish(mode=1, state=SIGNAL_STATE_ACTIVE, session_id=7, session_start_mono=sess_start, boost_kph=15.0, force=True)
  for _ in range(25):
    clock.step(0.05)
    kph, _ = boost.apply(make_sm(clock), carrot, 100.0, 100.0, 100.0 * KPH_TO_MS)
  assert kph > 103.0

  # Driver presses +/- (base_v_cruise 100 -> 105) -> immediate 0 cancel!
  clock.step(0.05)
  kph, _ = boost.apply(make_sm(clock, cs=make_carstate(clock, vCruise=105.0)), carrot, 105.0, 105.0, 105.0 * KPH_TO_MS)
  assert kph == 105.0
  assert boost.current_boost_kph == 0.0

  # 1s heartbeat of the SAME session_id=7 arrives -> MUST NOT re-ignite!
  clock.step(1.0)
  writer.publish(mode=1, state=SIGNAL_STATE_ACTIVE, session_id=7, session_start_mono=sess_start, boost_kph=15.0, force=True)
  kph, _ = boost.apply(make_sm(clock, cs=make_carstate(clock, vCruise=105.0)), carrot, 105.0, 105.0, 105.0 * KPH_TO_MS)
  assert kph == 105.0
  assert boost.current_boost_kph == 0.0

  # Delayed stale session_id=8 whose session_start_mono <= last_local_cancel_mono -> MUST NOT ignite!
  clock.step(0.25)
  writer.publish(mode=1, state=SIGNAL_STATE_ACTIVE, session_id=8, session_start_mono=sess_start, boost_kph=15.0, force=True)
  kph, _ = boost.apply(make_sm(clock, cs=make_carstate(clock, vCruise=105.0)), carrot, 105.0, 105.0, 105.0 * KPH_TO_MS)
  assert kph == 105.0
  assert boost.current_boost_kph == 0.0

  # Fresh session_id=9 started AFTER cancel -> ignites, then TTL expires after 2.6s -> immediate 0!
  clock.step(0.25)
  writer.publish(mode=1, state=SIGNAL_STATE_ACTIVE, session_id=9, session_start_mono=clock.now(), boost_kph=15.0, force=True)
  for _ in range(10):
    clock.step(0.05)
    kph, _ = boost.apply(make_sm(clock, cs=make_carstate(clock, vCruise=105.0)), carrot, 105.0, 105.0, 105.0 * KPH_TO_MS)
  assert kph > 105.5

  clock.step(IPC_TTL_S + 0.2)
  kph, _ = boost.apply(make_sm(clock, cs=make_carstate(clock, vCruise=105.0)), carrot, 105.0, 105.0, 105.0 * KPH_TO_MS)
  assert kph == 105.0
  assert boost.current_boost_kph == 0.0


def test_boost_long_active_first_tick_255_unset_does_not_false_cancel():
  clock, _, pm, _, boost = build_system(mode=1, boost_kph=15)
  writer = OvertakeSignalWriter(params_memory=pm, clock=clock.now)
  carrot = SimpleNamespace(v_cruise=100.0 * KPH_TO_MS, xState="cruise", trafficState="off")

  # Disengaged with V_CRUISE_UNSET (255)
  boost.apply(make_sm(clock, long_active=False), carrot, 255.0, 255.0, 255.0 * KPH_TO_MS)
  # Engage first tick: 255 -> 100 (within 0.3s sync grace) -> must NOT record local cancel!
  clock.step(0.05)
  boost.apply(make_sm(clock, long_active=True), carrot, 100.0, 100.0, 100.0 * KPH_TO_MS)
  assert boost._last_local_cancel_mono < 0.0

  # Subsequent boost session activates cleanly
  clock.step(0.35)
  writer.publish(mode=1, state=SIGNAL_STATE_ACTIVE, session_id=1, session_start_mono=clock.now(), boost_kph=15.0, force=True)
  for _ in range(10):
    clock.step(0.05)
    kph, _ = boost.apply(make_sm(clock, long_active=True), carrot, 100.0, 100.0, 100.0 * KPH_TO_MS)
  assert kph > 100.5


def test_boost_direct_abort_and_emergency_cancel_immediately():
  clock, _, pm, _, boost = build_system(mode=1, boost_kph=15)
  writer = OvertakeSignalWriter(params_memory=pm, clock=clock.now)
  carrot = SimpleNamespace(v_cruise=100.0 * KPH_TO_MS, xState="cruise", trafficState="off")

  for _ in range(10):
    clock.step(0.05)
    boost.apply(make_sm(clock, md=make_model(lc_state="laneChangeStarting")), carrot, 100.0, 100.0, 100.0 * KPH_TO_MS)

  writer.publish(mode=1, state=SIGNAL_STATE_ACTIVE, session_id=1, session_start_mono=clock.now(), boost_kph=15.0, force=True)
  for _ in range(10):
    clock.step(0.05)
    kph, _ = boost.apply(make_sm(clock, md=make_model(lc_state="laneChangeStarting")), carrot, 100.0, 100.0, 100.0 * KPH_TO_MS)
  assert kph > 100.5

  # 1) Direct transition laneChangeStarting -> off (skipping laneChangeFinishing) -> immediate 0!
  clock.step(0.05)
  kph, _ = boost.apply(make_sm(clock, md=make_model(lc_state="off")), carrot, 100.0, 100.0, 100.0 * KPH_TO_MS)
  assert kph == 100.0
  assert boost.last_reason == "local_cancel:lc_direct_abort"

  # 2) Vehicle emergencies (FCW, AEB, brake, ESP) immediately cancel active boost to stock speed!
  for idx, (ename, cs_kw, expected_sub) in enumerate((
    ("fcw", {"stockFcw": True}, "vehicle_emergency"),
    ("aeb", {"stockAeb": True}, "vehicle_emergency"),
    ("brake", {"brakePressed": True}, "brake_pressed"),
    ("esp", {"espActive": True}, "vehicle_emergency"),
  ), start=2):
    clock_e, _, pm_e, _, boost_e = build_system(mode=1, boost_kph=15)
    w_e = OvertakeSignalWriter(params_memory=pm_e, clock=clock_e.now)
    c_e = SimpleNamespace(v_cruise=100.0 * KPH_TO_MS, xState="cruise", trafficState="off")
    for _ in range(10):
      clock_e.step(0.05)
      w_e.publish(mode=1, state=SIGNAL_STATE_ACTIVE, session_id=idx, session_start_mono=100.0, boost_kph=15.0, force=True)
      k_up, _ = boost_e.apply(make_sm(clock_e), c_e, 100.0, 100.0, 100.0 * KPH_TO_MS)
    assert k_up > 100.5, ename
    clock_e.step(0.05)
    w_e.publish(mode=1, state=SIGNAL_STATE_ACTIVE, session_id=idx, session_start_mono=100.0, boost_kph=15.0, force=True)
    k_em, _ = boost_e.apply(make_sm(clock_e, cs=make_carstate(clock_e, **cs_kw)), c_e, 100.0, 100.0, 100.0 * KPH_TO_MS)
    assert k_em == pytest.approx(100.0), ename
    assert expected_sub in boost_e.last_reason, f"{ename}: {boost_e.last_reason}"


# ─────────────────────────────────────────────────────────────
# 7. Exception Isolation & Circuit Breakers (3 consecutive / 5 in 60s)
# ─────────────────────────────────────────────────────────────
def test_overtake_v2_and_boost_circuit_breakers_and_nan_safety():
  clock, _, _, ov, boost = build_system(mode=1, boost_kph=15)

  # NaN / Inf inputs never raise
  clock.step(0.05)
  out = ov.update(
    carstate=make_carstate(clock, vEgo=math.nan, aEgo=math.inf, leftLongDist=math.nan),
    modeldata=make_model(y_left=math.nan, y_right=math.inf),
    radarstate=make_radar(lead_one=make_lead(status=True, dRel=math.nan, vLead=math.inf)),
    carrot_man=make_carrot_man(xDistToTurn=math.nan, desiredSpeed=math.nan),
    lateral_active=True,
    long_active=True,
    lane_change_state="off",
    left_side=make_side(lane_width=math.nan, dist_to_edge=math.inf),
    right_side=make_side(),
  )
  assert out.phase == PHASE_IDLE
  assert ov._circuit_open is False

  # Force 3 consecutive exceptions in overtake_v2 -> opens circuit breaker without crashing!
  def boom(*args, **kwargs):
    raise RuntimeError("injected_fault")

  ov._update_inner = boom
  for _ in range(3):
    clock.step(0.05)
    out = ov.update(
      carstate=make_carstate(clock),
      modeldata=make_model(),
      radarstate=make_radar(),
      carrot_man=make_carrot_man(),
      lateral_active=True,
      long_active=True,
      lane_change_state="off",
      left_side=make_side(),
      right_side=make_side(),
    )
    assert out.reason == "exception_cleared"
  assert ov._circuit_open is True
  out_after = ov.update(
    carstate=make_carstate(clock),
    modeldata=make_model(),
    radarstate=make_radar(),
    carrot_man=make_carrot_man(),
    lateral_active=True,
    long_active=True,
    lane_change_state="off",
    left_side=make_side(),
    right_side=make_side(),
  )
  assert out_after.reason == "circuit_open"

  # Force 3 consecutive exceptions in overtake_boost -> opens circuit breaker & returns stock unchanged!
  boost._apply_inner = boom
  carrot = SimpleNamespace(v_cruise=100.0 * KPH_TO_MS, xState="cruise", trafficState="off")
  for _ in range(3):
    clock.step(0.05)
    kph, ms = boost.apply(make_sm(clock), carrot, 100.0, 100.0, 100.0 * KPH_TO_MS)
    assert kph == 100.0
    assert ms == pytest.approx(100.0 * KPH_TO_MS)
  assert boost._circuit_open is True


# ─────────────────────────────────────────────────────────────
# 8. Extended Spec Coverage (BlockLane1, 0000054f, F03 Curve, Cooldowns, F25)
# ─────────────────────────────────────────────────────────────
def test_block_lane1_hysteresis_and_lane1_blocked_18s_timeout():
  clock, _, _, ov, _ = build_system(mode=1, block_lane1=True, kick=True)
  # 1) Start at 5.5 m (< 5.8 m) -> block_lane1_blocked=True (blocked)
  out_blk = warm_up_ready(clock, ov, duration_s=3.5, left_side=make_side(dist_to_edge=5.5), kick_supported=True)
  assert out_blk.phase == PHASE_IDLE
  assert "block_lane1" in out_blk.reason

  # 2) Move into hysteresis deadband 6.0 m (5.8 <= 6.0 < 6.2) -> MUST stay blocked (no chattering)!
  out_dead1 = warm_up_ready(clock, ov, duration_s=0.5, left_side=make_side(dist_to_edge=6.0), kick_supported=True)
  assert out_dead1.phase == PHASE_IDLE
  assert "block_lane1" in out_dead1.reason

  # 3) Move to 6.5 m (>= 6.2 m release threshold) -> block_lane1_ok flips True & stays True at 6.0 m until < 5.8 m!
  clock_h, _, _, ov_h, _ = build_system(mode=1, block_lane1=True, kick=True)
  warm_up_ready(clock_h, ov_h, duration_s=1.0, left_side=make_side(dist_to_edge=5.5), kick_supported=True)
  assert ov_h.road.block_lane1_ok is False
  warm_up_ready(clock_h, ov_h, duration_s=0.2, left_side=make_side(dist_to_edge=6.5), kick_supported=True)
  assert ov_h.road.block_lane1_ok is True
  # Drop back into deadband 6.0 m (>= 5.8 m) -> MUST STAY allowed (True) until < 5.8 m!
  warm_up_ready(clock_h, ov_h, duration_s=0.2, left_side=make_side(dist_to_edge=6.0), kick_supported=True)
  assert ov_h.road.block_lane1_ok is True
  # Drop to 5.7 m (< 5.8 m exit threshold) -> re-latches blocked (False)!
  warm_up_ready(clock_h, ov_h, duration_s=0.2, left_side=make_side(dist_to_edge=5.7), kick_supported=True)
  assert ov_h.road.block_lane1_ok is False

  out_ok = warm_up_ready(clock, ov, duration_s=1.0, left_side=make_side(dist_to_edge=6.5), kick_supported=True)
  assert out_ok.phase == PHASE_PREBLINK_LEFT

  # Test OVERTAKING lane1_blocked_timeout (18 s slow lead in lane 1 with RightReturn=ON)
  clock2, _, _, ov2, _ = build_system(mode=1, right_return=True, boost_kph=10, kick=True)
  enter_overtaking_phase(clock2, ov2, kick_supported=True)
  assert ov2.state.phase == PHASE_OVERTAKING
  # Slow car in lane 1 ahead of us (vEgo slowed to 85 kph < vCruise 100 - 5) for 18.5 s -> discard return & coast boost off
  for _ in range(375):
    clock2.step(0.05)
    out = ov2.update(
      carstate=make_carstate(clock2, vEgo=85.0 * KPH_TO_MS),
      modeldata=make_model(),
      radarstate=make_radar(lead_one=make_lead(status=True, dRel=35.0, vLead=80.0 * KPH_TO_MS)),
      carrot_man=make_carrot_man(),
      lateral_active=True,
      long_active=True,
      lane_change_state="off",
      left_side=make_side(),
      right_side=make_side(),
      kick_supported=True,
    )
  assert out.phase == PHASE_IDLE
  assert ov2.state.return_pending is False
  assert ov2.state.boost_state == SIGNAL_STATE_COAST


def test_tbt_dropout_0000054f_5s_hold_and_curve_orientation_rate_f03():
  clock, _, _, ov, _ = build_system(mode=1, kick=True)
  # Warm up road & dashed lines without lead
  warm_up_ready(clock, ov, duration_s=2.0, rs=make_radar(), kick_supported=True)
  # TBT reports upcoming turn at 120 m (<= 150 m 0000054f dropout trigger threshold)
  clock.step(0.05)
  ov.update(
    carstate=make_carstate(clock),
    modeldata=make_model(),
    radarstate=make_radar(),
    carrot_man=make_carrot_man(xTurnInfo=2, xDistToTurn=120.0),
    lateral_active=True,
    long_active=True,
    lane_change_state="off",
    left_side=make_side(),
    right_side=make_side(),
    kick_supported=True,
  )
  # Sudden TBT dropout (-1) -> must hold blocked for 5.0 s (0000054f)!
  out_drop = warm_up_ready(
    clock, ov, duration_s=3.5,
    cm=make_carrot_man(xTurnInfo=-1, xDistToTurn=0.0),
    kick_supported=True,
  )
  assert out_drop.phase == PHASE_IDLE

  # Future curve orientationRate.z[14:21] * v_ego >= 1.2 m/s^2 blocks overtake (uses list() copy for F03)
  clock2, _, _, ov2, _ = build_system(mode=1, kick=True)
  sharp_ori = [0.0] * 33
  for idx in range(14, 21):
    sharp_ori[idx] = 0.06  # 0.06 rad/s * 27.78 m/s = 1.67 m/s^2 >= 1.2
  out_curve = warm_up_ready(
    clock2, ov2, duration_s=3.5,
    md=make_model(ori_z=sharp_ori),
    kick_supported=True,
  )
  assert out_curve.phase == PHASE_IDLE
  assert ov2.road.curve_lat_accel_blocked is True


def test_driver_override_cooldowns_esp_opposite_lever_same_lever_and_gas():
  # 1) ESP active -> immediate clear + 30 s cooldown
  clock, _, _, ov, _ = build_system(mode=1, kick=True)
  out_pre = warm_up_ready(clock, ov, duration_s=3.0, kick_supported=True)
  assert out_pre.phase == PHASE_PREBLINK_LEFT
  clock.step(0.05)
  out_esp = ov.update(
    carstate=make_carstate(clock, espActive=True),
    modeldata=make_model(),
    radarstate=make_radar(),
    carrot_man=make_carrot_man(),
    lateral_active=True,
    long_active=True,
    lane_change_state="off",
    left_side=make_side(),
    right_side=make_side(),
    kick_supported=True,
  )
  assert out_esp.phase == PHASE_IDLE
  assert (ov.state.cooldown_until_mono - clock.now()) == pytest.approx(30.0, abs=0.2)

  # 2) Opposite physical stalk during left preblink -> 25 s cooldown
  clock2, _, _, ov2, _ = build_system(mode=1, kick=True)
  warm_up_ready(clock2, ov2, duration_s=3.0, kick_supported=True)
  clock2.step(0.05)
  out_opp = ov2.update(
    carstate=make_carstate(clock2, rightBlinker=True),
    modeldata=make_model(),
    radarstate=make_radar(),
    carrot_man=make_carrot_man(),
    lateral_active=True,
    long_active=True,
    lane_change_state="off",
    left_side=make_side(),
    right_side=make_side(),
    driver_blinker_state=2,
    physical_stalk_press=2,
    kick_supported=True,
  )
  assert out_opp.phase == PHASE_IDLE
  assert (ov2.state.cooldown_until_mono - clock2.now()) == pytest.approx(25.0, abs=0.2)

  # 3) Same-side physical stalk during left preblink -> 12 s takeover cooldown
  clock3, _, _, ov3, _ = build_system(mode=1, kick=True)
  warm_up_ready(clock3, ov3, duration_s=3.0, kick_supported=True)
  clock3.step(0.05)
  out_same = ov3.update(
    carstate=make_carstate(clock3, leftBlinker=True),
    modeldata=make_model(),
    radarstate=make_radar(),
    carrot_man=make_carrot_man(),
    lateral_active=True,
    long_active=True,
    lane_change_state="off",
    left_side=make_side(),
    right_side=make_side(),
    driver_blinker_state=1,
    physical_stalk_press=1,
    kick_supported=True,
  )
  assert out_same.phase == PHASE_IDLE
  assert (ov3.state.cooldown_until_mono - clock3.now()) == pytest.approx(12.0, abs=0.2)

  # 4) Gas pedal press during left preblink -> cancels preblink, forces boost OFF, enforces 6.0 s cooldown on release
  clock4, _, _, ov4, _ = build_system(mode=1, boost_kph=10, kick=True)
  out_pre4 = warm_up_ready(clock4, ov4, duration_s=3.0, kick_supported=True)
  assert out_pre4.phase == PHASE_PREBLINK_LEFT
  clock4.step(0.05)
  out_gas = ov4.update(
    carstate=make_carstate(clock4, gasPressed=True),
    modeldata=make_model(),
    radarstate=make_radar(lead_one=make_lead(status=True, dRel=40.0, vLead=80.0 * KPH_TO_MS)),
    carrot_man=make_carrot_man(),
    lateral_active=True,
    long_active=True,
    lane_change_state="off",
    left_side=make_side(),
    right_side=make_side(),
    kick_supported=True,
  )
  assert out_gas.phase == PHASE_IDLE
  assert ov4.state.boost_state == SIGNAL_STATE_OFF
  assert (ov4.state.cooldown_until_mono - clock4.now()) == pytest.approx(6.0, abs=0.2)
  # Immediately after gas release (< 6.0 s), cooldown must keep overtake blocked
  clock4.step(0.05)
  out_gas_rel = ov4.update(
    carstate=make_carstate(clock4, gasPressed=False),
    modeldata=make_model(),
    radarstate=make_radar(lead_one=make_lead(status=True, dRel=40.0, vLead=80.0 * KPH_TO_MS)),
    carrot_man=make_carrot_man(),
    lateral_active=True,
    long_active=True,
    lane_change_state="off",
    left_side=make_side(),
    right_side=make_side(),
    kick_supported=True,
  )
  assert out_gas_rel.phase == PHASE_IDLE
  assert out_gas_rel.reason == "cooldown"


def test_right_return_off_4s_clear_and_75s_boost_cap():
  clock, _, _, ov, _ = build_system(mode=1, right_return=False, boost_kph=10, kick=True)
  enter_overtaking_phase(clock, ov, kick_supported=True)
  assert ov.state.phase == PHASE_OVERTAKING
  assert ov.state.return_pending is False
  assert ov.state.boost_state == SIGNAL_STATE_ACTIVE

  # Pass slow car on right -> seen_target_right then cleared -> 4.0 s clear ends boost into COAST!
  for _ in range(10):
    clock.step(0.05)
    ov.update(
      carstate=make_carstate(clock, rightBlindspotOem=True),
      modeldata=make_model(),
      radarstate=make_radar(),
      carrot_man=make_carrot_man(),
      lateral_active=True,
      long_active=True,
      lane_change_state="off",
      left_side=make_side(),
      right_side=make_side(),
      kick_supported=True,
    )
  # Needs 2.5 s right_side_clear_s + 4.0 s right_clear_after_overtake_s = 6.5 s total clear
  for _ in range(140):
    clock.step(0.05)
    out = ov.update(
      carstate=make_carstate(clock, rightBlindspotOem=False),
      modeldata=make_model(),
      radarstate=make_radar(),
      carrot_man=make_carrot_man(),
      lateral_active=True,
      long_active=True,
      lane_change_state="off",
      left_side=make_side(),
      right_side=make_side(),
      kick_supported=True,
    )
  assert out.phase == PHASE_IDLE
  assert ov.state.boost_state == SIGNAL_STATE_COAST

  # Option B: both RightReturn=ON and RightReturn=OFF hold boost through 45 s convoy and cleanly exit at 75 s
  for rr_flag in (True, False):
    clock2, _, _, ov2, _ = build_system(mode=1, right_return=rr_flag, boost_kph=10, kick=True)
    enter_overtaking_phase(clock2, ov2, kick_supported=True)
    for _ in range(900):  # 45 s passing convoy on right
      clock2.step(0.05)
      out45 = ov2.update(
        carstate=make_carstate(clock2, rightBlindspotOem=True),
        modeldata=make_model(),
        radarstate=make_radar(),
        carrot_man=make_carrot_man(),
        lateral_active=True, long_active=True, lane_change_state="off",
        left_side=make_side(), right_side=make_side(), kick_supported=True,
      )
    assert out45.phase == PHASE_OVERTAKING
    assert ov2.state.boost_state == SIGNAL_STATE_ACTIVE
    for _ in range(620):  # +31 s -> total 76 s (>= 75 s aligned TTL & boost cap)
      clock2.step(0.05)
      out75 = ov2.update(
        carstate=make_carstate(clock2, rightBlindspotOem=True),
        modeldata=make_model(),
        radarstate=make_radar(),
        carrot_man=make_carrot_man(),
        lateral_active=True, long_active=True, lane_change_state="off",
        left_side=make_side(), right_side=make_side(), kick_supported=True,
      )
      if out75.phase == PHASE_IDLE:
        break
    assert out75.phase == PHASE_IDLE
    assert ov2.state.return_pending is False
    assert ov2.state.boost_state == SIGNAL_STATE_COAST


def test_boost_lead_decel_ttc_4s_speed_cam_450m_and_f25_sentinel_clamp():
  clock, _, pm, _, boost = build_system(mode=1, boost_kph=15)
  writer = OvertakeSignalWriter(params_memory=pm, clock=clock.now)
  carrot = SimpleNamespace(v_cruise=100.0 * KPH_TO_MS, xState="cruise", trafficState="off")

  for _ in range(10):
    clock.step(0.05)
    boost.apply(make_sm(clock), carrot, 100.0, 100.0, 100.0 * KPH_TO_MS)

  # F25 sentinel guard: even if _prev_target_kph were poisoned to 250.0 with pre-existing +12 kph boost,
  # output MUST clamp to base + 3.0 kph (103.0) and sync current_boost_kph=3.0 (would be 112.0 without F25 guard!)
  boost.current_boost_kph = 12.0
  boost._prev_target_kph = 250.0
  writer.publish(mode=1, state=SIGNAL_STATE_ACTIVE, session_id=21, session_start_mono=clock.now(), boost_kph=15.0, force=True)
  clock.step(0.05)
  kph, _ = boost.apply(make_sm(clock), carrot, 100.0, 100.0, 100.0 * KPH_TO_MS)
  assert kph == pytest.approx(103.0, abs=0.1)
  assert boost.current_boost_kph == pytest.approx(3.0, abs=0.1)

  # Speed camera within 450 m immediately cancels boost
  clock.step(0.05)
  kph_cam, _ = boost.apply(
    make_sm(clock, cm=make_carrot_man(xSpdType=1, xSpdDist=400.0)),
    carrot, 100.0, 100.0, 100.0 * KPH_TO_MS,
  )
  assert kph_cam == 100.0
  assert "speed_camera_450m" in boost.last_reason

  # Start fresh session and tick 0.25s so 5Hz signal reader picks up session_id=22, then trigger TTC < 4.0 s
  clock.step(0.05)
  writer.publish(mode=1, state=SIGNAL_STATE_ACTIVE, session_id=22, session_start_mono=clock.now(), boost_kph=15.0, force=True)
  for _ in range(5):
    clock.step(0.05)
    kph_up, _ = boost.apply(make_sm(clock), carrot, 100.0, 100.0, 100.0 * KPH_TO_MS)
  assert kph_up > 100.0
  clock.step(0.05)
  # vEgo = 27.78 m/s, vLead = 15 m/s -> rel_v = 12.78 m/s, dRel = 30 m -> TTC = 2.35 s < 4.0 s!
  kph_ttc, _ = boost.apply(
    make_sm(clock, rs=make_radar(lead_one=make_lead(status=True, dRel=30.0, vLead=15.0, aLeadK=0.0))),
    carrot, 100.0, 100.0, 100.0 * KPH_TO_MS,
  )
  assert kph_ttc == 100.0
  assert "lead_ttc_low" in boost.last_reason

  # Start fresh session=23, ramp boost, then trigger lead hard decel (aLeadK <= -1.5 m/s^2) with huge TTC
  clock.step(0.05)
  writer.publish(mode=1, state=SIGNAL_STATE_ACTIVE, session_id=23, session_start_mono=clock.now(), boost_kph=15.0, force=True)
  for _ in range(5):
    clock.step(0.05)
    kph_up2, _ = boost.apply(make_sm(clock), carrot, 100.0, 100.0, 100.0 * KPH_TO_MS)
  assert kph_up2 > 100.0
  clock.step(0.05)
  kph_decel, _ = boost.apply(
    make_sm(clock, rs=make_radar(lead_one=make_lead(status=True, dRel=60.0, vLead=27.5, aLeadK=-1.8))),
    carrot, 100.0, 100.0, 100.0 * KPH_TO_MS,
  )
  assert kph_decel == 100.0
  assert "lead_hard_decel" in boost.last_reason


def test_crossed_boundary_opposite_torque_immediately_yields_and_releases_blinker():
  clock, _, _, ov, _ = build_system(mode=1, kick=True)
  warm_up_ready(clock, ov, duration_s=3.0, kick_supported=True)
  for _ in range(42):
    clock.step(0.05)
    out = ov.update(
      carstate=make_carstate(clock, blinkerLamp=DIR_LEFT),
      modeldata=make_model(),
      radarstate=make_radar(lead_one=make_lead(status=True, dRel=40.0, vLead=75.0 * KPH_TO_MS)),
      carrot_man=make_carrot_man(),
      lateral_active=True,
      long_active=True,
      lane_change_state="off",
      left_side=make_side(),
      right_side=make_side(),
      kick_supported=True,
    )
    if out.request_start_dir == DIR_LEFT:
      break
  # Enter CHANGING_LEFT and cross boundary (d_toward = +0.65 m >= 0.50 m)
  clock.step(0.05)
  ov.update(
    carstate=make_carstate(clock),
    modeldata=make_model(y_left=-1.10, y_right=2.40),
    radarstate=make_radar(),
    carrot_man=make_carrot_man(),
    lateral_active=True,
    long_active=True,
    lane_change_state="laneChangeStarting",
    left_side=make_side(),
    right_side=make_side(),
    kick_supported=True,
  )
  assert ov.state.crossed_boundary is True

  # Driver applies opposite (right = negative) steering torque even after crossed_boundary=True:
  # MUST immediately yield (abort_lane_change=True -> Desire.none) and release blinker so we never fight driver!
  clock.step(0.05)
  out_torq = ov.update(
    carstate=make_carstate(clock, steeringPressed=True, steeringTorque=-1.5),
    modeldata=make_model(y_left=-1.10, y_right=2.40),
    radarstate=make_radar(),
    carrot_man=make_carrot_man(),
    lateral_active=True,
    long_active=True,
    lane_change_state="laneChangeStarting",
    left_side=make_side(),
    right_side=make_side(),
    kick_supported=True,
  )
  assert out_torq.abort_lane_change is True
  assert out_torq.auto_turn_signal_dir == DIR_NONE
  assert out_torq.own_indicator_dir == DIR_NONE
  assert ov.state.phase == PHASE_IDLE
  assert (ov.state.cooldown_until_mono - clock.now()) == pytest.approx(25.0, abs=0.2)


# ─────────────────────────────────────────────────────────────
# 9. Phase 2 Wiring: params_keys.h, carrot_settings.json & DesireHelper Adapter
# ─────────────────────────────────────────────────────────────
def test_phase2_params_keys_and_carrot_settings_parity():
  import json
  from pathlib import Path

  root = Path(__file__).resolve().parents[1]
  params_keys_text = (root / "openpilot" / "common" / "params_keys.h").read_text(encoding="utf-8")
  settings = json.loads((root / "openpilot" / "selfdrive" / "carrot_settings.json").read_text(encoding="utf-8"))
  by_name = {p["name"]: p for p in settings["params"]}

  expected_ui = {
    "OvertakeV2Mode": ("INT", 0, 2, 1, 0),
    "OvertakeV2RightReturn": ("BOOL", 0, 1, 1, 0),
    "OvertakeV2BoostKph": ("INT", 0, 20, 5, 0),
    "OvertakeV2BlockLane1": ("BOOL", 0, 1, 1, 0),
  }
  for name, (kind, low, high, step, default) in expected_ui.items():
    assert f'{{"{name}", {{PERSISTENT, {kind}, "{default}"}}}}' in params_keys_text
    item = by_name[name]
    assert (item["min"], item["max"], item["unit"], item["default"]) == (low, high, step, default)

  # RAM IPC keys are registered with CLEAR_ON_MANAGER_START | DONT_LOG
  assert '{"OvertakeV2Signal", {CLEAR_ON_MANAGER_START | DONT_LOG, STRING}}' in params_keys_text
  assert '{"OvertakeV2Context", {CLEAR_ON_MANAGER_START | DONT_LOG, STRING}}' in params_keys_text

  # Dedicated bottom top-level menu category K8_OVERTAKE_V2 preserves STEER untouched
  driving = next(c for c in settings["menu"] if c["id"] == "DRIVING")
  steer = next(g for g in driving["groups"] if g["id"] == "STEER")
  lc_sec = next(s for s in steer["groups"] if s["id"] == "STEER_LANECHANGE")
  assert lc_sec["params"] == ["LaneChangeNeedTorque", "LaneChangeDelay", "LaneChangeBsd", "LaneLineCheck"]
  assert all(s["id"] != "STEER_OVERTAKE_V2" for s in steer["groups"])
  last_cat = settings["menu"][-1]
  assert last_cat["id"] == "K8_OVERTAKE_V2"
  assert last_cat["groups"][0]["params"] == list(expected_ui)


def test_phase2_desire_helper_adapter_all_off_and_preblink_start_abort():
  class FakeLCState:
    off = "off"
    preLaneChange = "preLaneChange"
    laneChangeStarting = "laneChangeStarting"
    laneChangeFinishing = "laneChangeFinishing"

  class FakeLCDir:
    none = "none"
    left = "left"
    right = "right"

  class FakeBoundaryIndicator:
    def __init__(self):
      self.owned = []

    def own(self, now, direction):
      self.owned.append((now, direction))

  def make_dh():
    return SimpleNamespace(
      lane_change_state=FakeLCState.off,
      lane_change_direction=FakeLCDir.none,
      lane_change_ll_prob=0.0,
      maneuver_type="none",
      turn_direction="none",
      carrot_lane_change_count=0,
      laneChangeNeedTorque=0,
      kick_supported=True,
      left=make_side(),
      right=make_side(),
      boundary_indicator=FakeBoundaryIndicator(),
      city_lane_signal=SimpleNamespace(request_ns=0),
      assistant_lane=SimpleNamespace(signal_id=0),
    )

  # 1) ALL-OFF (mode=0) -> zero mutations, returns FakeLCDir.none
  clock0, _, pm0, ov0, _ = build_system(mode=0, kick=True)
  dh0 = make_dh()
  clock0.step(0.05)
  sig0 = ov0.apply_to_desire_helper(
    dh0, make_carstate(clock0), make_model(),
    make_radar(lead_one=make_lead(status=True, dRel=40.0, vLead=75.0 * KPH_TO_MS)),
    make_carrot_man(),
    lateral_active=True, long_active=True, driver_st=0, physical_stalk_press=0,
    atc_enabled=False, driver_enabled=False, below_lane_change_speed=False,
    lane_change_state_cls=FakeLCState, lane_change_dir_cls=FakeLCDir,
  )
  assert sig0 == FakeLCDir.none
  assert dh0.lane_change_state == FakeLCState.off
  assert dh0.boundary_indicator.owned == []
  assert len(pm0.writes) == 0

  # 2) Mode=1 with CanfdBlinkerKick -> preblink owns indicator, outputs auto_turn_signal=left, then starts LC!
  clock, _, _, ov, _ = build_system(mode=1, kick=True)
  dh = make_dh()
  lead_slow = make_radar(lead_one=make_lead(status=True, dRel=40.0, vLead=75.0 * KPH_TO_MS))
  started = False
  for i in range(120):
    clock.step(0.05)
    lamp = DIR_LEFT if ov.state.phase == PHASE_PREBLINK_LEFT and (i % 10 < 5) else 0
    sig = ov.apply_to_desire_helper(
      dh, make_carstate(clock, blinkerLamp=lamp), make_model(), lead_slow, make_carrot_man(),
      lateral_active=True, long_active=True, driver_st=0, physical_stalk_press=0,
      atc_enabled=False, driver_enabled=False, below_lane_change_speed=False,
      lane_change_state_cls=FakeLCState, lane_change_dir_cls=FakeLCDir,
    )
    if dh.lane_change_state == FakeLCState.laneChangeStarting:
      started = True
      assert sig == FakeLCDir.left
      assert dh.lane_change_direction == FakeLCDir.left
      assert dh.maneuver_type == "lane_change"
      assert len(dh.boundary_indicator.owned) > 0
      break
  assert started is True

  # 3) Next tick enters CHANGING_LEFT, then sudden close vehicle (<18 m) before crossed_boundary aborts cleanly!
  clock.step(0.05)
  ov.apply_to_desire_helper(
    dh, make_carstate(clock, blinkerLamp=DIR_LEFT), make_model(), make_radar(), make_carrot_man(),
    lateral_active=True, long_active=True, driver_st=0, physical_stalk_press=0,
    atc_enabled=False, driver_enabled=False, below_lane_change_speed=False,
    lane_change_state_cls=FakeLCState, lane_change_dir_cls=FakeLCDir,
  )
  assert ov.state.phase == PHASE_CHANGING_LEFT
  clock.step(0.05)
  sig_abort = ov.apply_to_desire_helper(
    dh, make_carstate(clock, blinkerLamp=DIR_LEFT, leftRearLongDist=12.0), make_model(), make_radar(), make_carrot_man(),
    lateral_active=True, long_active=True, driver_st=0, physical_stalk_press=0,
    atc_enabled=False, driver_enabled=False, below_lane_change_speed=False,
    lane_change_state_cls=FakeLCState, lane_change_dir_cls=FakeLCDir,
  )
  assert sig_abort == FakeLCDir.none
  assert dh.lane_change_state == FakeLCState.off
  assert dh.lane_change_direction == FakeLCDir.none


# ─────────────────────────────────────────────────────────────
# 10. Dual-AI Zero-Trust Audit Regression Suite (5 Blockers + 2 Minors)
# ─────────────────────────────────────────────────────────────
def test_audit_blocker1_auto_blinker_2_and_kick_required_plus_lane_change_flag():
  from pathlib import Path

  # 1) AutoBlinkerControl != 2 MUST fail-closed (never start no-blinker overtake)
  clock0, _, _, ov0, _ = build_system(mode=1, auto_blinker=1, kick=True)
  out0 = warm_up_ready(clock0, ov0, duration_s=3.5, kick_supported=True)
  assert out0.phase == PHASE_IDLE
  assert out0.reason == "auto_blinker_disabled"

  # 2) On K8 (kick_supported=True), CanfdBlinkerKick=0 MUST fail-closed (no silent overtake!)
  clock1, _, _, ov1, _ = build_system(mode=1, auto_blinker=2, kick=False)
  out1 = warm_up_ready(clock1, ov1, duration_s=3.5, kick_supported=True)
  assert out1.phase == PHASE_IDLE
  assert out1.reason == "auto_blinker_disabled"

  # 3) Booted with CanfdBlinkerKick=0 -> kick_supported=False: MUST stay IDLE and NEVER call boundary_indicator.own()!
  clock2, _, _, ov2, _ = build_system(mode=1, auto_blinker=2, kick=False)
  owned_calls = []

  class FakeBI:
    def own(self, now, direction):
      owned_calls.append((now, direction))

  class FakeLCS:
    off = "off"
    preLaneChange = "preLaneChange"
    laneChangeStarting = "laneChangeStarting"
    laneChangeFinishing = "laneChangeFinishing"

  class FakeLCD:
    none = "none"
    left = "left"
    right = "right"

  dh2 = SimpleNamespace(
    lane_change_state=FakeLCS.off,
    lane_change_direction=FakeLCD.none,
    lane_change_ll_prob=0.0,
    maneuver_type="none",
    turn_direction="none",
    carrot_lane_change_count=0,
    laneChangeNeedTorque=0,
    kick_supported=False,
    left=make_side(),
    right=make_side(),
    boundary_indicator=FakeBI(),
    city_lane_signal=SimpleNamespace(request_ns=0),
    assistant_lane=SimpleNamespace(signal_id=0),
  )
  for _ in range(180):
    clock2.step(0.05)
    sig2 = ov2.apply_to_desire_helper(
      dh2, make_carstate(clock2, blinkerLamp=0), make_model(),
      make_radar(lead_one=make_lead(status=True, dRel=40.0, vLead=75.0 * KPH_TO_MS)),
      make_carrot_man(),
      lateral_active=True, long_active=True, driver_st=0, physical_stalk_press=0,
      atc_enabled=False, driver_enabled=False, below_lane_change_speed=False,
      lane_change_state_cls=FakeLCS, lane_change_dir_cls=FakeLCD,
    )
    assert sig2 == FakeLCD.none
  assert ov2.state.phase == PHASE_IDLE
  assert owned_calls == []  # Never masks driver's manual left turn signal!

  # 4) desire_helper.py -> k8_desire_hook.py sets BOTH auto_turn_signal AND auto_turn_signal_lane_change = True
  root = Path(__file__).resolve().parents[1]
  dh_src = (root / "openpilot" / "selfdrive" / "controls" / "lib" / "desire_helper.py").read_text(encoding="utf-8")
  hook_src = (root / "openpilot" / "selfdrive" / "controls" / "lib" / "k8_desire_hook.py").read_text(encoding="utf-8")
  assert "self.k8_hook.after_signal(" in dh_src
  assert "dh.auto_turn_signal = self._ov_signal" in hook_src
  assert "dh.auto_turn_signal_lane_change = True" in hook_src


def test_audit_blocker2_lane_line_boottime_after_1h_sleep_offset():
  clock, _, _, ov, _ = build_system(mode=1, auto_blinker=2, kick=True)
  # Simulate Comma 4 parked sleep: CLOCK_BOOTTIME is 3600 s ahead of CLOCK_MONOTONIC
  clock.boot_offset_s = 3600.0
  out_fresh = warm_up_ready(clock, ov, duration_s=3.0, kick_supported=True)
  assert out_fresh.phase == PHASE_PREBLINK_LEFT

  # Stale laneLineInfoMonoTime (> 350 ms older than CLOCK_BOOTTIME) MUST reject!
  clock2, _, _, ov2, _ = build_system(mode=1, auto_blinker=2, kick=True)
  clock2.boot_offset_s = 3600.0
  for _ in range(60):
    clock2.step(0.05)
    out_stale = ov2.update(
      carstate=make_carstate(clock2, laneLineInfoMonoTime=clock2.boottime_ns() - 500_000_000),
      modeldata=make_model(),
      radarstate=make_radar(lead_one=make_lead(status=True, dRel=40.0, vLead=75.0 * KPH_TO_MS)),
      carrot_man=make_carrot_man(),
      lateral_active=True,
      long_active=True,
      lane_change_state="off",
      left_side=make_side(),
      right_side=make_side(),
      kick_supported=True,
    )
  assert out_stale.phase == PHASE_IDLE
  assert ov2.road.left_dashed_s == 0.0


def test_audit_blocker3_xspd_type_zero_signal_speed_camera_450m():
  # 1) overtake_v2 blocks overtake when xSpdType == 0 (신호과속) within 450 m
  clock, _, pm, ov, boost = build_system(mode=1, boost_kph=15, auto_blinker=2, kick=True)
  out_cam0 = warm_up_ready(
    clock, ov, duration_s=3.5,
    cm=make_carrot_man(xSpdType=0, xSpdDist=350.0),
    kick_supported=True,
  )
  assert out_cam0.phase == PHASE_IDLE
  assert "speed_camera_450m" in out_cam0.reason

  # 2) overtake_boost immediately cancels active boost when xSpdType == 0 within 450 m
  writer = OvertakeSignalWriter(params_memory=pm, clock=clock.now)
  carrot = SimpleNamespace(v_cruise=100.0 * KPH_TO_MS, xState="cruise", trafficState="off")
  for _ in range(10):
    clock.step(0.05)
    boost.apply(make_sm(clock), carrot, 100.0, 100.0, 100.0 * KPH_TO_MS)
  writer.publish(mode=1, state=SIGNAL_STATE_ACTIVE, session_id=91, session_start_mono=clock.now(), boost_kph=15.0, force=True)
  for _ in range(5):
    clock.step(0.05)
    kph_up, _ = boost.apply(make_sm(clock), carrot, 100.0, 100.0, 100.0 * KPH_TO_MS)
  assert kph_up > 100.0
  clock.step(0.05)
  kph_cam0, _ = boost.apply(
    make_sm(clock, cm=make_carrot_man(xSpdType=0, xSpdDist=350.0)),
    carrot, 100.0, 100.0, 100.0 * KPH_TO_MS,
  )
  assert kph_cam0 == 100.0
  assert "speed_camera_450m" in boost.last_reason


def test_audit_blocker4_boost_yields_to_stop_zero_soft_hold_and_decel_in_mode1_highway():
  def run_cancel_case(case_fn, expected_kph):
    clock, _, pm, _, boost = build_system(mode=1, boost_kph=15)
    writer = OvertakeSignalWriter(params_memory=pm, clock=clock.now)
    carrot = SimpleNamespace(v_cruise=100.0 * KPH_TO_MS, xState="cruise", trafficState="off")
    for _ in range(10):
      clock.step(0.05)
      boost.apply(make_sm(clock), carrot, 100.0, 100.0, 100.0 * KPH_TO_MS)
    writer.publish(mode=1, state=SIGNAL_STATE_ACTIVE, session_id=50, session_start_mono=clock.now(), boost_kph=15.0, force=True)
    for _ in range(6):
      clock.step(0.05)
      kph_up, _ = boost.apply(make_sm(clock), carrot, 100.0, 100.0, 100.0 * KPH_TO_MS)
    assert kph_up > 100.0
    clock.step(0.05)
    kph_out, ms_out = case_fn(clock, boost, carrot)
    assert kph_out == pytest.approx(expected_kph)
    assert boost.current_boost_kph == 0.0
    return ms_out

  # (a) Mode 1 highway carrot.v_cruise == 0.0 stop command MUST NEVER be overwritten upward!
  def case_zero_stop(clock, boost, carrot):
    carrot.v_cruise = 0.0
    return boost.apply(make_sm(clock), carrot, 100.0, 0.0, 0.0)
  ms_zero = run_cancel_case(case_zero_stop, 0.0)
  assert ms_zero == 0.0

  # (b) Mode 1 highway e2eStop cancels boost immediately
  def case_e2e_stop(clock, boost, carrot):
    carrot.xState = "e2eStop"
    return boost.apply(make_sm(clock), carrot, 100.0, 100.0, 100.0 * KPH_TO_MS)
  run_cancel_case(case_e2e_stop, 100.0)

  # (c) Mode 1 highway soft_hold_active cancels boost immediately
  def case_soft_hold(clock, boost, carrot):
    carrot.soft_hold_active = True
    return boost.apply(make_sm(clock), carrot, 100.0, 100.0, 100.0 * KPH_TO_MS)
  run_cancel_case(case_soft_hold, 100.0)

  # (d) Mode 1 highway carrot deceleration below base speed (e.g. 85 kph < 100 kph) MUST NOT be overwritten upward!
  def case_decel_below_base(clock, boost, carrot):
    carrot.v_cruise = 85.0 * KPH_TO_MS
    return boost.apply(make_sm(clock), carrot, 100.0, 85.0, 85.0 * KPH_TO_MS)
  run_cancel_case(case_decel_below_base, 85.0)


def test_audit_blocker5_lane_change_starting_to_off_abort_never_enters_overtaking():
  clock, _, _, ov, _ = build_system(mode=1, right_return=True, boost_kph=15, auto_blinker=2, kick=True)
  warm_up_ready(clock, ov, duration_s=3.0, kick_supported=True)
  for _ in range(45):
    clock.step(0.05)
    out = ov.update(
      carstate=make_carstate(clock, blinkerLamp=DIR_LEFT),
      modeldata=make_model(),
      radarstate=make_radar(lead_one=make_lead(status=True, dRel=40.0, vLead=75.0 * KPH_TO_MS)),
      carrot_man=make_carrot_man(),
      lateral_active=True,
      long_active=True,
      lane_change_state="off",
      left_side=make_side(),
      right_side=make_side(),
      kick_supported=True,
    )
    if out.request_start_dir == DIR_LEFT:
      break
  # Enter CHANGING_LEFT centered in original lane (crossed_boundary == False, saw_finishing == False)
  clock.step(0.05)
  ov.update(
    carstate=make_carstate(clock, blinkerLamp=DIR_LEFT),
    modeldata=make_model(y_left=-1.75, y_right=1.75),
    radarstate=make_radar(),
    carrot_man=make_carrot_man(),
    lateral_active=True,
    long_active=True,
    lane_change_state="laneChangeStarting",
    left_side=make_side(),
    right_side=make_side(),
    kick_supported=True,
  )
  assert ov.state.phase == PHASE_CHANGING_LEFT
  assert ov.state.crossed_boundary is False

  # External abort jumps directly laneChangeStarting -> off -> MUST go IDLE (NOT OVERTAKING / return_pending / boost!)
  clock.step(0.05)
  out_aborted = ov.update(
    carstate=make_carstate(clock, blinkerLamp=0),
    modeldata=make_model(y_left=-1.75, y_right=1.75),
    radarstate=make_radar(),
    carrot_man=make_carrot_man(),
    lateral_active=True,
    long_active=True,
    lane_change_state="off",
    left_side=make_side(),
    right_side=make_side(),
    kick_supported=True,
  )
  assert out_aborted.phase == PHASE_IDLE
  assert out_aborted.reason == "lc_external_abort"
  assert ov.state.return_pending is False
  assert ov.state.boost_state == SIGNAL_STATE_OFF

  # Round-2 Blocker #2: EVEN IF crossed_boundary latched True (e.g., 1-frame center_reliable=False or brief 0.5m drift)
  # during laneChangeStarting, direct laneChangeStarting -> off WITHOUT saw_finishing MUST still be an ABORT!
  clock2, _, _, ov2, _ = build_system(mode=1, right_return=True, boost_kph=15, auto_blinker=2, kick=True)
  warm_up_ready(clock2, ov2, duration_s=3.0, kick_supported=True)
  for _ in range(45):
    clock2.step(0.05)
    out = ov2.update(
      carstate=make_carstate(clock2, blinkerLamp=DIR_LEFT),
      modeldata=make_model(),
      radarstate=make_radar(lead_one=make_lead(status=True, dRel=40.0, vLead=75.0 * KPH_TO_MS)),
      carrot_man=make_carrot_man(),
      lateral_active=True,
      long_active=True,
      lane_change_state="off",
      left_side=make_side(),
      right_side=make_side(),
      kick_supported=True,
    )
    if out.request_start_dir == DIR_LEFT:
      break
  # Enter CHANGING_LEFT with crossed_boundary=True (y_left=-1.10 -> dist 1.10 <= 1.15 m), saw_finishing=False
  clock2.step(0.05)
  ov2.update(
    carstate=make_carstate(clock2, blinkerLamp=DIR_LEFT),
    modeldata=make_model(y_left=-1.10, y_right=2.40),
    radarstate=make_radar(),
    carrot_man=make_carrot_man(),
    lateral_active=True,
    long_active=True,
    lane_change_state="laneChangeStarting",
    left_side=make_side(),
    right_side=make_side(),
    kick_supported=True,
  )
  assert ov2.state.phase == PHASE_CHANGING_LEFT
  assert ov2.state.crossed_boundary is True
  assert ov2.state.saw_finishing is False

  # Direct jump laneChangeStarting -> off without laneChangeFinishing -> MUST abort (never arm return_pending!)
  clock2.step(0.05)
  out_aborted2 = ov2.update(
    carstate=make_carstate(clock2, blinkerLamp=0),
    modeldata=make_model(y_left=-1.10, y_right=2.40),
    radarstate=make_radar(),
    carrot_man=make_carrot_man(),
    lateral_active=True,
    long_active=True,
    lane_change_state="off",
    left_side=make_side(),
    right_side=make_side(),
    kick_supported=True,
  )
  assert out_aborted2.phase == PHASE_IDLE
  assert out_aborted2.reason == "lc_external_abort"
  assert ov2.state.return_pending is False
  assert ov2.state.boost_state == SIGNAL_STATE_OFF


def test_audit_minor6_mode_toggle_off_clears_keep_ext_blinker_and_minor7_stale_carrotman():
  # Minor #6: mode 1 -> 0 mid-crossing clears keep_ext_blinker_dir so re-enabling mode 1 never leaks it
  clock, params, pm, ov, boost = build_system(mode=1, auto_blinker=2, kick=True)
  warm_up_ready(clock, ov, duration_s=3.0, kick_supported=True)
  for _ in range(45):
    clock.step(0.05)
    out = ov.update(
      carstate=make_carstate(clock, blinkerLamp=DIR_LEFT),
      modeldata=make_model(),
      radarstate=make_radar(lead_one=make_lead(status=True, dRel=40.0, vLead=75.0 * KPH_TO_MS)),
      carrot_man=make_carrot_man(),
      lateral_active=True,
      long_active=True,
      lane_change_state="off",
      left_side=make_side(),
      right_side=make_side(),
      kick_supported=True,
    )
    if out.request_start_dir == DIR_LEFT:
      break
  clock.step(0.05)
  ov.update(
    carstate=make_carstate(clock, blinkerLamp=DIR_LEFT),
    modeldata=make_model(y_left=-1.10, y_right=2.40),
    radarstate=make_radar(),
    carrot_man=make_carrot_man(),
    lateral_active=True,
    long_active=True,
    lane_change_state="laneChangeStarting",
    left_side=make_side(),
    right_side=make_side(),
    kick_supported=True,
  )
  assert ov.state.crossed_boundary is True
  # Live toggle mode -> 0 while in laneChangeStarting: immediately yields & clears keep_ext_blinker_dir (matches IPC/blink_source)
  params.store["OvertakeV2Mode"] = 0
  clock.step(1.1)
  out_mid = ov.update(
    carstate=make_carstate(clock),
    modeldata=make_model(),
    radarstate=make_radar(),
    carrot_man=make_carrot_man(),
    lateral_active=True,
    long_active=True,
    lane_change_state="laneChangeStarting",
    left_side=make_side(),
    right_side=make_side(),
    kick_supported=True,
  )
  assert out_mid.abort_lane_change is True
  assert out_mid.auto_turn_signal_dir == DIR_NONE
  assert ov.state.keep_ext_blinker_dir == DIR_NONE

  # Minor #7: overtake_boost ignores stale carrotMan (> 1.0 s old)
  writer = OvertakeSignalWriter(params_memory=pm, clock=clock.now)
  params.store["OvertakeV2Mode"] = 1
  carrot = SimpleNamespace(v_cruise=100.0 * KPH_TO_MS, xState="cruise", trafficState="off")
  clock.step(1.1)
  for _ in range(10):
    clock.step(0.05)
    boost.apply(make_sm(clock), carrot, 100.0, 100.0, 100.0 * KPH_TO_MS)
  writer.publish(mode=1, state=SIGNAL_STATE_ACTIVE, session_id=77, session_start_mono=clock.now(), boost_kph=10.0, force=True)
  for _ in range(6):
    clock.step(0.05)
    kph_up, _ = boost.apply(make_sm(clock), carrot, 100.0, 100.0, 100.0 * KPH_TO_MS)
  assert kph_up > 100.0
  # Minor #7 (fail-closed): previously seen carrotMan going stale (> 1.0 s old) immediately cancels boost!
  clock.step(0.05)
  sm_stale = make_sm(clock, cm=make_carrot_man(xSpdType=-1, xSpdDist=0.0))
  sm_stale.recv_time["carrotMan"] = clock.now() - 2.0
  kph_stale, _ = boost.apply(sm_stale, carrot, 100.0, 100.0, 100.0 * KPH_TO_MS)
  assert kph_stale == 100.0
  assert "carrot_man_stale" in boost.last_reason


def test_boost_coast_auto_expires_to_off_after_10s_stopping_ipc_heartbeats():
  clock, _, pm, ov, _ = build_system(mode=1, right_return=False, boost_kph=10, auto_blinker=2, kick=True)
  enter_overtaking_phase(clock, ov, kick_supported=True)
  assert ov.state.boost_state == SIGNAL_STATE_ACTIVE

  # Clear right side for 2.5 s + 4.0 s -> transitions to IDLE with boost_state == COAST
  for _ in range(10):
    clock.step(0.05)
    ov.update(
      carstate=make_carstate(clock, rightBlindspotOem=True),
      modeldata=make_model(),
      radarstate=make_radar(),
      carrot_man=make_carrot_man(),
      lateral_active=True, long_active=True, lane_change_state="off",
      left_side=make_side(), right_side=make_side(), kick_supported=True,
    )
  for _ in range(140):
    clock.step(0.05)
    ov.update(
      carstate=make_carstate(clock, rightBlindspotOem=False),
      modeldata=make_model(),
      radarstate=make_radar(),
      carrot_man=make_carrot_man(),
      lateral_active=True, long_active=True, lane_change_state="off",
      left_side=make_side(), right_side=make_side(), kick_supported=True,
    )
    if ov.state.phase == PHASE_IDLE:
      break
  assert ov.state.phase == PHASE_IDLE
  assert ov.state.boost_state == SIGNAL_STATE_COAST

  # At +8.0 s (< 10.0 s), still COAST (gives OvertakeBoost full 8 s to coast down from max 20 kph)
  for _ in range(160):
    clock.step(0.05)
    ov.update(
      carstate=make_carstate(clock),
      modeldata=make_model(),
      radarstate=make_radar(),
      carrot_man=make_carrot_man(),
      lateral_active=True, long_active=True, lane_change_state="off",
      left_side=make_side(), right_side=make_side(), kick_supported=True,
    )
  assert ov.state.boost_state == SIGNAL_STATE_COAST

  # At +10.5 s (>= 10.0 s), auto-expires to OFF and stops all idle IPC heartbeats!
  for _ in range(50):
    clock.step(0.05)
    ov.update(
      carstate=make_carstate(clock),
      modeldata=make_model(),
      radarstate=make_radar(),
      carrot_man=make_carrot_man(),
      lateral_active=True, long_active=True, lane_change_state="off",
      left_side=make_side(), right_side=make_side(), kick_supported=True,
    )
  assert ov.state.boost_state == SIGNAL_STATE_OFF
  writes_after_off = len(pm.writes)
  for _ in range(40):
    clock.step(0.05)
    ov.update(
      carstate=make_carstate(clock),
      modeldata=make_model(),
      radarstate=make_radar(),
      carrot_man=make_carrot_man(),
      lateral_active=True, long_active=True, lane_change_state="off",
      left_side=make_side(), right_side=make_side(), kick_supported=True,
    )
  assert len(pm.writes) == writes_after_off  # Zero idle heartbeats!


def test_overtaking_phase_independent_75s_timeout_prevents_infinite_hold():
  # Case A: BoostKph=0 + RightReturn=OFF + continuous cars on right -> MUST exit at 75 s (no infinite PHASE_OVERTAKING)
  clock, _, _, ov, _ = build_system(mode=1, right_return=False, boost_kph=0, kick=True)
  enter_overtaking_phase(clock, ov, kick_supported=True)
  assert ov.state.phase == PHASE_OVERTAKING
  assert ov.state.boost_state == SIGNAL_STATE_OFF
  for _ in range(1520):  # 76 s
    clock.step(0.05)
    out = ov.update(
      carstate=make_carstate(clock, rightBlindspotOem=True),
      modeldata=make_model(),
      radarstate=make_radar(),
      carrot_man=make_carrot_man(),
      lateral_active=True, long_active=True, lane_change_state="off",
      left_side=make_side(), right_side=make_side(), kick_supported=True,
    )
    if out.phase == PHASE_IDLE:
      break
  assert out.phase == PHASE_IDLE
  assert out.reason == "overtake_session_timeout"

  # Case B: BoostKph=10 + RightReturn=ON + brief gasPressed (turns boost OFF) + continuous cars -> MUST exit at 75 s
  clock2, _, _, ov2, _ = build_system(mode=1, right_return=True, boost_kph=10, kick=True)
  enter_overtaking_phase(clock2, ov2, kick_supported=True)
  clock2.step(0.05)
  ov2.update(
    carstate=make_carstate(clock2, gasPressed=True, rightBlindspotOem=True),
    modeldata=make_model(),
    radarstate=make_radar(),
    carrot_man=make_carrot_man(),
    lateral_active=True, long_active=True, lane_change_state="off",
    left_side=make_side(), right_side=make_side(), kick_supported=True,
  )
  assert ov2.state.boost_state == SIGNAL_STATE_OFF
  for _ in range(1520):  # 76 s
    clock2.step(0.05)
    out2 = ov2.update(
      carstate=make_carstate(clock2, rightBlindspotOem=True),
      modeldata=make_model(),
      radarstate=make_radar(),
      carrot_man=make_carrot_man(),
      lateral_active=True, long_active=True, lane_change_state="off",
      left_side=make_side(), right_side=make_side(), kick_supported=True,
    )
    if out2.phase == PHASE_IDLE:
      break
  assert out2.phase == PHASE_IDLE
  assert ov2.state.return_pending is False
  assert out2.reason == "overtake_session_timeout"


def test_road_exit_fork_tollgate_roundabout_cancel_active_boost_both_modules():
  # 1) OvertakeV2: Mode 1 highway exit -> immediate boost OFF + PHASE_IDLE
  clock, _, _, ov, _ = build_system(mode=1, right_return=True, boost_kph=10, kick=True)
  enter_overtaking_phase(clock, ov, kick_supported=True)
  assert ov.state.boost_state == SIGNAL_STATE_ACTIVE
  clock.step(0.05)
  out_hw = ov.update(
    carstate=make_carstate(
      clock,
      vehicleNaviControlledAccessRoad=False,
      naviMotorway=False,
      vehicleNaviCurveRoadAllowed=False,
    ),
    modeldata=make_model(),
    radarstate=make_radar(),
    carrot_man=make_carrot_man(),
    lateral_active=True, long_active=True, lane_change_state="off",
    left_side=make_side(), right_side=make_side(), kick_supported=True,
  )
  assert out_hw.phase == PHASE_IDLE
  assert ov.state.boost_state == SIGNAL_STATE_OFF
  assert ov.state.return_pending is False

  # 2) OvertakeV2: 2 km route fork -> COAST + PHASE_IDLE + return_pending False (works for RightReturn=OFF too)
  for rr_flag in (True, False):
    clock2, _, _, ov2, _ = build_system(mode=1, right_return=rr_flag, boost_kph=10, kick=True)
    enter_overtaking_phase(clock2, ov2, kick_supported=True)
    clock2.step(0.05)
    out_fork = ov2.update(
      carstate=make_carstate(clock2),
      modeldata=make_model(),
      radarstate=make_radar(),
      carrot_man=make_carrot_man(xTurnInfo=3, xDistToTurn=1500.0),
      lateral_active=True, long_active=True, lane_change_state="off",
      left_side=make_side(), right_side=make_side(), kick_supported=True,
    )
    assert out_fork.phase == PHASE_IDLE
    assert ov2.state.boost_state == SIGNAL_STATE_COAST
    assert ov2.state.return_pending is False

  # 3) OvertakeV2: Tollgate 500 m & Roundabout -> immediate boost OFF + PHASE_IDLE
  for case_name, cs_kw, cm_kw in (
    ("toll", {}, {"xTurnInfo": 6, "xDistToTurn": 300.0}),
    ("roundabout", {"naviRoundabout": True}, {}),
  ):
    clock3, _, _, ov3, _ = build_system(mode=1, right_return=True, boost_kph=10, kick=True)
    enter_overtaking_phase(clock3, ov3, kick_supported=True)
    clock3.step(0.05)
    out3 = ov3.update(
      carstate=make_carstate(clock3, **cs_kw),
      modeldata=make_model(),
      radarstate=make_radar(),
      carrot_man=make_carrot_man(**cm_kw),
      lateral_active=True, long_active=True, lane_change_state="off",
      left_side=make_side(), right_side=make_side(), kick_supported=True,
    )
    assert out3.phase == PHASE_IDLE, case_name
    assert ov3.state.boost_state == SIGNAL_STATE_OFF, case_name

  # 3b) OvertakeV2: Lane drop during active boost -> COAST + PHASE_IDLE + return_pending False
  clock_ld, _, _, ov_ld, _ = build_system(mode=1, right_return=True, boost_kph=10, kick=True)
  enter_overtaking_phase(clock_ld, ov_ld, kick_supported=True)
  clock_ld.step(0.05)
  out_ld = ov_ld.update(
    carstate=make_carstate(clock_ld, vehicleNaviLaneCount=2, stockMapLaneCount=2, vehicleNaviCurrentLane=2),
    modeldata=make_model(),
    radarstate=make_radar(),
    carrot_man=make_carrot_man(),
    lateral_active=True, long_active=True, lane_change_state="off",
    left_side=make_side(), right_side=make_side(), kick_supported=True,
  )
  assert out_ld.phase == PHASE_IDLE
  assert ov_ld.state.boost_state == SIGNAL_STATE_COAST
  assert ov_ld.state.return_pending is False

  # 4) OvertakeBoost independent local cancel: Mode 1 highway exit, tollgate (turn & SDI 26), roundabout
  for case_name, cs_kw, cm_kw, expected_reason in (
    (
      "mode1_exit",
      {"vehicleNaviControlledAccessRoad": False, "naviMotorway": False, "vehicleNaviCurveRoadAllowed": False},
      {},
      "mode1_not_highway",
    ),
    ("toll_turn", {}, {"xTurnInfo": 6, "xDistToTurn": 300.0}, "tollgate_turn"),
    ("toll_sdi", {}, {"xSpdType": 26, "xSpdDist": 300.0}, "tollgate_sdi"),
    ("roundabout", {"naviRoundabout": True}, {}, "navi_roundabout"),
  ):
    clock4, _, pm4, _, boost4 = build_system(mode=1, boost_kph=10)
    writer4 = OvertakeSignalWriter(params_memory=pm4, clock=clock4.now)
    carrot4 = SimpleNamespace(v_cruise=100.0 * KPH_TO_MS, xState="cruise", trafficState="off")
    # Ramp up boost first
    for _ in range(15):
      clock4.step(0.05)
      writer4.publish(state=SIGNAL_STATE_ACTIVE, boost_kph=10.0, mode=1, session_id=77, session_start_mono=100.0, force=True)
      sm4 = make_sm(clock4, cs=make_carstate(clock4), cm=make_carrot_man(), rs=make_radar())
      kph_up, _ = boost4.apply(
        sm=sm4, carrot=carrot4, raw_base_v_cruise_kph=100.0, carrot_v_cruise_kph=100.0,
        v_cruise_ms=100.0 * KPH_TO_MS, force_slow_decel=False, planner_fcw=False,
      )
    assert kph_up > 101.0, case_name
    # Inject hazard while IPC still says ACTIVE -> OvertakeBoost MUST independently cancel!
    clock4.step(0.05)
    writer4.publish(state=SIGNAL_STATE_ACTIVE, boost_kph=10.0, mode=1, session_id=77, session_start_mono=100.0, force=True)
    sm_haz = make_sm(clock4, cs=make_carstate(clock4, **cs_kw), cm=make_carrot_man(**cm_kw), rs=make_radar())
    kph_after, _ = boost4.apply(
      sm=sm_haz, carrot=carrot4, raw_base_v_cruise_kph=100.0, carrot_v_cruise_kph=100.0,
      v_cruise_ms=100.0 * KPH_TO_MS, force_slow_decel=False, planner_fcw=False,
    )
    assert kph_after == pytest.approx(100.0), case_name
    assert expected_reason in boost4.last_reason, f"{case_name}: {boost4.last_reason}"


def test_corner_radar_01m_single_tick_jitter_does_not_false_approach():
  ch = CornerChannelState()
  t = 100.0
  # First sample 18.0 m, then 1-tick 0.1 m jitter to 17.9 m (-2.0 m/s raw, valid_updates=2 -> d_rate_valid=True)
  ch.update(18.0, t)
  t += 0.05
  ch.update(17.9, t)
  assert ch.d_rate_valid is True
  assert ch.approach_frames == 1

  # Constant 17.9 m on subsequent ticks MUST NOT increment approach_frames to >= 2!
  for _ in range(5):
    t += 0.05
    ch.update(17.9, t)
    assert ch.approach_frames == 1
  # After > 0.6 s stationary, decays back to 0
  t += 0.50
  ch.update(17.9, t)
  assert ch.approach_frames == 0

  # Real approaching car (-2.0 m/s across consecutive distance updates) -> MUST reach approach_frames >= 2
  ch2 = CornerChannelState()
  t2 = 200.0
  ch2.update(18.0, t2)
  t2 += 0.05
  ch2.update(17.9, t2)  # update 1: -2.0 m/s
  assert ch2.approach_frames == 1
  t2 += 0.05
  ch2.update(17.8, t2)  # update 2: -2.0 m/s
  assert ch2.approach_frames >= 2


def _enter_changing_left(clock: FakeClock, ov: OvertakeV2, *, crossed: bool = False) -> None:
  out = warm_up_ready(clock, ov, duration_s=3.0, kick_supported=True)
  assert out.phase == PHASE_PREBLINK_LEFT
  # Flash physical blinkerLamp 1 -> 0 -> 1 until final_gate_passed requests lane change start
  for i in range(45):
    clock.step(0.05)
    lamp = DIR_LEFT if (i // 4) % 2 == 0 else 0
    out = ov.update(
      carstate=make_carstate(clock, blinkerLamp=lamp),
      modeldata=make_model(),
      radarstate=make_radar(lead_one=make_lead(status=True, dRel=40.0, vLead=80.0 * KPH_TO_MS)),
      carrot_man=make_carrot_man(),
      lateral_active=True, long_active=True, lane_change_state="off",
      left_side=make_side(), right_side=make_side(), kick_supported=True,
    )
    if out.request_start_dir == DIR_LEFT:
      break
  assert out.request_start_dir == DIR_LEFT
  # DesireHelper enters laneChangeStarting -> PHASE_CHANGING_LEFT
  clock.step(0.05)
  ov.update(
    carstate=make_carstate(clock, blinkerLamp=DIR_LEFT),
    modeldata=make_model(),
    radarstate=make_radar(lead_one=make_lead(status=True, dRel=40.0, vLead=80.0 * KPH_TO_MS)),
    carrot_man=make_carrot_man(),
    lateral_active=True, long_active=True, lane_change_state="laneChangeStarting",
    left_side=make_side(), right_side=make_side(), kick_supported=True,
  )
  assert ov.state.phase == PHASE_CHANGING_LEFT
  if crossed:
    ov.state.crossed_boundary = True


def test_emergency_brake_hazard_opposite_lever_abort_lane_change_before_boundary():
  # Before boundary cross & within 1.0 s -> emergency, brake, esp, hazard, opposite lever MUST return abort_lane_change=True
  cases = (
    ("emergency_fcw", {"stockFcw": True}, {}),
    ("brake_pressed", {"brakePressed": True}, {}),
    ("esp_active", {"espActive": True}, {}),
    ("hazard", {"leftBlinker": True, "rightBlinker": True}, {}),
    ("opposite_lever", {}, {"driver_blinker_state": DIR_RIGHT}),
  )
  for name, cs_kw, upd_kw in cases:
    clock, _, _, ov, _ = build_system(mode=1, boost_kph=10, kick=True)
    _enter_changing_left(clock, ov, crossed=False)
    clock.step(0.05)
    out = ov.update(
      carstate=make_carstate(clock, **cs_kw),
      modeldata=make_model(),
      radarstate=make_radar(),
      carrot_man=make_carrot_man(),
      lateral_active=True, long_active=True, lane_change_state="laneChangeStarting",
      left_side=make_side(), right_side=make_side(), kick_supported=True,
      **upd_kw,
    )
    assert out.abort_lane_change is True, name
    assert out.phase == PHASE_IDLE, name
    assert out.auto_turn_signal_dir == DIR_NONE, name

  # Even after crossed_boundary=True, driver brake/override/emergency MUST immediately yield (abort_lane_change=True, blinker OFF)!
  for name, cs_kw, upd_kw in (
    ("brake_post_cross", {"brakePressed": True}, {}),
    ("fcw_post_cross", {"stockFcw": True}, {}),
    ("hazard_post_cross", {"leftBlinker": True, "rightBlinker": True}, {}),
    ("opp_lever_post_cross", {}, {"driver_blinker_state": DIR_RIGHT}),
    ("opp_torque_post_cross", {"steeringPressed": True, "steeringTorque": -2.0}, {}),
  ):
    clock_c, _, _, ov_c, _ = build_system(mode=1, boost_kph=10, kick=True)
    _enter_changing_left(clock_c, ov_c, crossed=True)
    clock_c.step(0.05)
    out_c = ov_c.update(
      carstate=make_carstate(clock_c, **cs_kw),
      modeldata=make_model(),
      radarstate=make_radar(),
      carrot_man=make_carrot_man(),
      lateral_active=True, long_active=True, lane_change_state="laneChangeStarting",
      left_side=make_side(), right_side=make_side(), kick_supported=True,
      **upd_kw,
    )
    assert out_c.abort_lane_change is True, name
    assert out_c.auto_turn_signal_dir == DIR_NONE, name

  # External LC busy -> yields cleanly without aborting external LC
  clock_e, _, _, ov_e, _ = build_system(mode=1, boost_kph=10, kick=True)
  _enter_changing_left(clock_e, ov_e, crossed=False)
  clock_e.step(0.05)
  out_e = ov_e.update(
    carstate=make_carstate(clock_e),
    modeldata=make_model(),
    radarstate=make_radar(),
    carrot_man=make_carrot_man(),
    lateral_active=True, long_active=True, lane_change_state="laneChangeStarting",
    left_side=make_side(), right_side=make_side(), external_lc_busy=True, kick_supported=True,
  )
  assert out_e.abort_lane_change is False


def test_right_return_preblink_failure_enforces_6s_cooldown_no_50ms_loop():
  clock, _, _, ov, _ = build_system(mode=1, right_return=True, boost_kph=0, kick=True)
  enter_overtaking_phase(clock, ov, kick_supported=True)
  # Pass slow car on right (F22 seen -> cleared) and wait >= 7.0 s hold
  for _ in range(10):
    clock.step(0.05)
    ov.update(
      carstate=make_carstate(clock, rightBlindspotOem=True),
      modeldata=make_model(),
      radarstate=make_radar(),
      carrot_man=make_carrot_man(),
      lateral_active=True, long_active=True, lane_change_state="off",
      left_side=make_side(), right_side=make_side(), kick_supported=True,
    )
  for _ in range(150):
    clock.step(0.05)
    out = ov.update(
      carstate=make_carstate(clock, rightBlindspotOem=False),
      modeldata=make_model(),
      radarstate=make_radar(),
      carrot_man=make_carrot_man(),
      lateral_active=True, long_active=True, lane_change_state="off",
      left_side=make_side(), right_side=make_side(), kick_supported=True,
    )
    if out.phase == PHASE_PREBLINK_RIGHT:
      break
  assert out.phase == PHASE_PREBLINK_RIGHT

  # Fail physical lamp check (blinkerLamp=0 for 2.3 s) -> cancels back to PHASE_OVERTAKING with 6 s cooldown
  for _ in range(50):
    clock.step(0.05)
    out_fail = ov.update(
      carstate=make_carstate(clock, blinkerLamp=0),
      modeldata=make_model(),
      radarstate=make_radar(),
      carrot_man=make_carrot_man(),
      lateral_active=True, long_active=True, lane_change_state="off",
      left_side=make_side(), right_side=make_side(), kick_supported=True,
    )
    if out_fail.reason == "preblink_lamp_not_lit":
      break
  assert out_fail.reason == "preblink_lamp_not_lit"
  assert ov.state.phase == PHASE_OVERTAKING

  # For next 5.5 s (110 ticks), MUST stay in return_cooldown (zero 50 ms re-entry / zero own_indicator_dir)
  for _ in range(110):
    clock.step(0.05)
    out_cd = ov.update(
      carstate=make_carstate(clock, blinkerLamp=0),
      modeldata=make_model(),
      radarstate=make_radar(),
      carrot_man=make_carrot_man(),
      lateral_active=True, long_active=True, lane_change_state="off",
      left_side=make_side(), right_side=make_side(), kick_supported=True,
    )
    assert out_cd.phase == PHASE_OVERTAKING
    assert out_cd.reason == "return_cooldown"
    assert out_cd.own_indicator_dir == DIR_NONE

  # After 6.0 s cooldown elapses -> cleanly retries PREBLINK_RIGHT
  for _ in range(15):
    clock.step(0.05)
    out_retry = ov.update(
      carstate=make_carstate(clock, blinkerLamp=0),
      modeldata=make_model(),
      radarstate=make_radar(),
      carrot_man=make_carrot_man(),
      lateral_active=True, long_active=True, lane_change_state="off",
      left_side=make_side(), right_side=make_side(), kick_supported=True,
    )
    if out_retry.phase == PHASE_PREBLINK_RIGHT:
      break
  assert out_retry.phase == PHASE_PREBLINK_RIGHT


def test_blink_source_allows_overtake_v2_without_nav_guidance_and_keeps_f16_stock():
  import ast
  import sys
  from pathlib import Path
  repo = Path(__file__).resolve().parents[1]
  jetlink_dir = str(repo / "tools" / "jetlink")
  if jetlink_dir not in sys.path:
    sys.path.insert(0, jetlink_dir)
  from openpilot.selfdrive.controls.lib.overtake_signal import OvertakeBlinkHook, overtake_v2_lane_active, resolve_overtake_v2_blink
  from blink_policy import Policy

  # 0) AST wiring guard: verify tools/jetlink/blink_source.py wires OvertakeBlinkHook cleanly (<= 10 diff lines)
  bs_src = (repo / "tools" / "jetlink" / "blink_source.py").read_text(encoding="utf-8")
  bs_tree = ast.parse(bs_src)
  bs_calls = {
    (n.func.id if isinstance(n.func, ast.Name) else (n.func.attr if isinstance(n.func, ast.Attribute) else ""))
    for n in ast.walk(bs_tree) if isinstance(n, ast.Call)
  }
  assert "OvertakeBlinkHook" in bs_calls
  assert "promote_auto" in bs_calls
  assert "resolve_policy_valid" in bs_calls

  # 1) F16 ALL-OFF: OvertakeV2Mode == 0 -> overtake_v2_lane_active=False, resolve_overtake_v2_blink keeps stock (None, False)
  clock0, params0, pm0, _, _ = build_system(mode=0, boost_kph=0, kick=True)
  reader0 = OvertakeSignalReader(params_memory=pm0, clock=clock0.now)
  ov_act0 = overtake_v2_lane_active(params0, reader0, "left", clock0.now())
  assert ov_act0 is False
  assert len(pm0.writes) == 0
  auto0, valid0 = resolve_overtake_v2_blink(
    auto=None, ov_lane_active=ov_act0, lane="left",
    auto_valid_base=True, auto_valid=False,  # navigation_cancelled=True (no nav destination)
    local_observation=False, auto_paused=False, ok=True, model_fresh=True,
  )
  assert auto0 is None and valid0 is False

  # 2) OvertakeV2Mode == 1 with BoostKph == 0 enters PREBLINK_LEFT -> publishes bdir == 1 even with boost OFF!
  clock, params, pm, ov, _ = build_system(mode=1, boost_kph=0, kick=True)
  reader = OvertakeSignalReader(params_memory=pm, clock=clock.now)
  out = warm_up_ready(clock, ov, duration_s=3.0, kick_supported=True)
  assert out.phase == PHASE_PREBLINK_LEFT
  ov_act = overtake_v2_lane_active(params, reader, "left", clock.now(), None)
  assert ov_act is True
  assert overtake_v2_lane_active(params, reader, "right", clock.now(), None) is False

  # 3) Real resolve_overtake_v2_blink -> Policy.update() while navigation_cancelled=True (auto_valid=False, auto_valid_base=True):
  policy = Policy()
  t = clock.now()
  # Idle tick (no auto, policy.hold is None -> local_observation=True)
  auto_idle, pv_idle = resolve_overtake_v2_blink(
    auto=None, ov_lane_active=False, lane=None,
    auto_valid_base=True, auto_valid=False,
    local_observation=True, auto_paused=False, ok=True, model_fresh=True,
  )
  _, hold_idle = policy.update(t, 2, True, [], 25.0, 0.0, "drive", False, automatic=auto_idle, auto_valid=pv_idle)
  assert hold_idle is None

  # OvertakeV2 tick: real resolve_overtake_v2_blink promotes auto=('lane', 'left') & policy_valid=True!
  auto_ov, _ = resolve_overtake_v2_blink(
    auto=None, ov_lane_active=ov_act, lane="left",
    auto_valid_base=True, auto_valid=False,
    local_observation=False, auto_paused=False, ok=True, model_fresh=True,
  )
  local_obs = (auto_ov is not None and auto_ov[0] == "observation") or (auto_ov is None and policy.hold is None)
  _, pv_ov = resolve_overtake_v2_blink(
    auto=auto_ov, ov_lane_active=ov_act, lane="left",
    auto_valid_base=True, auto_valid=False,
    local_observation=local_obs, auto_paused=False, ok=True, model_fresh=True,
  )
  assert auto_ov == ("lane", "left")
  assert pv_ov is True
  _, hold_ov = policy.update(t + 0.05, 2, True, [], 25.0, 0.0, "drive", False, automatic=auto_ov, auto_valid=pv_ov)
  assert hold_ov is not None
  assert hold_ov["source"] == "lane"
  assert hold_ov["direction"] == "left"

  # 4) Clear OvertakeV2 -> bdir == 0 -> resolve_overtake_v2_blink returns auto=None & Policy drops hold
  ov.clear_all(t + 0.10, reason="done")
  ov_act_off = overtake_v2_lane_active(params, reader, "left", t + 0.10, None)
  assert ov_act_off is False
  auto_off, pv_off = resolve_overtake_v2_blink(
    auto=None, ov_lane_active=ov_act_off, lane=None,
    auto_valid_base=True, auto_valid=False,
    local_observation=False, auto_paused=False, ok=True, model_fresh=True,
  )
  assert auto_off is None
  _, hold_off = policy.update(t + 0.10, 2, True, [], 25.0, 0.0, "drive", False, automatic=auto_off, auto_valid=pv_off)
  assert hold_off is None

  # 5) OvertakeBlinkHook end-to-end: 1s cached Params + auto_fresh=False reset + F16 ALL-OFF stock identity
  hook_reads = [0]

  class CountingParams(FakeParams):
    def get_int(self, key: str) -> int:
      hook_reads[0] += 1
      return super().get_int(key)

  cp0 = CountingParams({"OvertakeV2Mode": 0})
  hook0 = OvertakeBlinkHook(cp0, reader=OvertakeSignalReader(params_memory=pm0, clock=clock0.now))
  assert hook0.promote_auto(None, "left", 10.0, True) is None
  assert hook0.resolve_policy_valid(
    10.0, auto=None, auto_valid_base=True, auto_valid=False,
    local_observation=False, auto_paused=False, ok=True, model_fresh=True, has_hold=False,
  ) is False
  assert hook_reads[0] == 1  # cached across promote_auto + resolve_policy_valid within 1.0 s!

  cp1 = CountingParams({"OvertakeV2Mode": 1})
  hook1 = OvertakeBlinkHook(cp1, reader=OvertakeSignalReader(params_memory=pm, clock=clock.now))
  # Active signal at t -> promoted even with navigation_cancelled (auto_valid=False)
  ov_w = warm_up_ready(clock, ov, duration_s=3.0, kick_supported=True)
  assert ov_w.phase == PHASE_PREBLINK_LEFT
  t_h = clock.now()
  hook_reads[0] = 0
  for step in range(5):
    ts = t_h + step * 0.05
    a_h = hook1.promote_auto(None, "left", ts, True)
    pv_h = hook1.resolve_policy_valid(
      ts, auto=a_h, auto_valid_base=True, auto_valid=False,
      local_observation=False, auto_paused=False, ok=True, model_fresh=True, has_hold=False,
    )
    assert a_h == ("lane", "left") and pv_h is True
  assert hook_reads[0] == 1  # 5 ticks (0.25 s) -> only 1 Params read!
  # auto_fresh=False tick (promote_auto skipped) -> active cleared, stock hold cancellation preserved
  pv_stale = hook1.resolve_policy_valid(
    t_h + 0.30, auto=None, auto_valid_base=True, auto_valid=False,
    local_observation=False, auto_paused=False, ok=True, model_fresh=True, has_hold=True,
  )
  assert pv_stale is False


def test_changing_right_safety_abort_returns_to_overtaking_not_orphaned_idle():
  clock, _, _, ov, _ = build_system(mode=1, right_return=True, boost_kph=10, kick=True)
  enter_overtaking_phase(clock, ov, kick_supported=True)
  # Pass slow car and start right return preblink -> changing right
  for _ in range(10):
    clock.step(0.05)
    ov.update(
      carstate=make_carstate(clock, rightBlindspotOem=True),
      modeldata=make_model(),
      radarstate=make_radar(),
      carrot_man=make_carrot_man(),
      lateral_active=True, long_active=True, lane_change_state="off",
      left_side=make_side(), right_side=make_side(), kick_supported=True,
    )
  for _ in range(150):
    clock.step(0.05)
    out = ov.update(
      carstate=make_carstate(clock, rightBlindspotOem=False),
      modeldata=make_model(),
      radarstate=make_radar(),
      carrot_man=make_carrot_man(),
      lateral_active=True, long_active=True, lane_change_state="off",
      left_side=make_side(), right_side=make_side(), kick_supported=True,
    )
    if out.phase == PHASE_PREBLINK_RIGHT:
      break
  assert out.phase == PHASE_PREBLINK_RIGHT
  for i in range(38):
    clock.step(0.05)
    lamp = 2 if (i // 4) % 2 == 0 else 0
    ov.update(
      carstate=make_carstate(clock, blinkerLamp=lamp),
      modeldata=make_model(),
      radarstate=make_radar(),
      carrot_man=make_carrot_man(),
      lateral_active=True, long_active=True, lane_change_state="off",
      left_side=make_side(), right_side=make_side(), kick_supported=True,
    )
  clock.step(0.05)
  ov.update(
    carstate=make_carstate(clock, blinkerLamp=2),
    modeldata=make_model(),
    radarstate=make_radar(),
    carrot_man=make_carrot_man(),
    lateral_active=True, long_active=True, lane_change_state="laneChangeStarting",
    left_side=make_side(), right_side=make_side(), kick_supported=True,
  )
  assert ov.state.phase == PHASE_CHANGING_RIGHT
  assert ov.state.crossed_boundary is False

  # Sudden right OEM BSD during first 0.2 s -> safe abort back to PHASE_OVERTAKING (never orphaned in PHASE_IDLE!)
  clock.step(0.05)
  out_ab = ov.update(
    carstate=make_carstate(clock, blinkerLamp=2, rightBlindspotOem=True),
    modeldata=make_model(),
    radarstate=make_radar(),
    carrot_man=make_carrot_man(),
    lateral_active=True, long_active=True, lane_change_state="laneChangeStarting",
    left_side=make_side(), right_side=make_side(), kick_supported=True,
  )
  assert out_ab.abort_lane_change is True
  assert ov.state.phase == PHASE_OVERTAKING
  assert ov.state.return_pending is True
  assert ov.state.cooldown_until_mono > clock.now()


def test_boost_decel_cap_syncs_current_boost_preventing_1tick_jump_on_release():
  clock, _, pm, _, boost = build_system(mode=1, boost_kph=10)
  writer = OvertakeSignalWriter(params_memory=pm, clock=clock.now)
  carrot = SimpleNamespace(v_cruise=100.0 * KPH_TO_MS, xState="cruise", trafficState="off")
  # Ramp up to full +10 kph (110 kph)
  for _ in range(60):
    clock.step(0.05)
    writer.publish(state=SIGNAL_STATE_ACTIVE, boost_kph=10.0, mode=1, session_id=91, session_start_mono=100.0, force=True)
    sm = make_sm(clock, cs=make_carstate(clock), cm=make_carrot_man(), rs=make_radar())
    kph_full, _ = boost.apply(
      sm=sm, carrot=carrot, raw_base_v_cruise_kph=100.0, carrot_v_cruise_kph=100.0,
      v_cruise_ms=100.0 * KPH_TO_MS,
    )
  assert kph_full == pytest.approx(110.0, abs=0.2)

  # Apply decel_cap via vTurnSpeed=103.0 (above base 100.0, below boosted 110.0) -> clamps to 103.0 & syncs current_boost_kph
  clock.step(0.05)
  writer.publish(state=SIGNAL_STATE_ACTIVE, boost_kph=10.0, mode=1, session_id=91, session_start_mono=100.0, force=True)
  sm_cap = make_sm(clock, cs=make_carstate(clock), cm=make_carrot_man(vTurnSpeed=103.0), rs=make_radar())
  kph_cap, _ = boost.apply(
    sm=sm_cap, carrot=carrot, raw_base_v_cruise_kph=100.0, carrot_v_cruise_kph=100.0,
    v_cruise_ms=100.0 * KPH_TO_MS,
  )
  assert kph_cap == pytest.approx(103.0, abs=0.1)
  assert boost.current_boost_kph == pytest.approx(3.0, abs=0.1)

  # Release vTurnSpeed -> next 0.05 s tick MUST ramp smoothly (+0.2 kph to ~103.2), NOT jump to 110.0!
  clock.step(0.05)
  writer.publish(state=SIGNAL_STATE_ACTIVE, boost_kph=10.0, mode=1, session_id=91, session_start_mono=100.0, force=True)
  sm_rel = make_sm(clock, cs=make_carstate(clock), cm=make_carrot_man(vTurnSpeed=250.0), rs=make_radar())
  kph_rel, _ = boost.apply(
    sm=sm_rel, carrot=carrot, raw_base_v_cruise_kph=100.0, carrot_v_cruise_kph=100.0,
    v_cruise_ms=100.0 * KPH_TO_MS,
  )
  assert kph_rel <= 103.35


def test_uncrossed_forced_abort_beyond_1s_and_50ms_handoff_window_and_live_mode_off():
  # 1) t = 1.4 s (> 1.0 s) while STILL uncrossed (crossed_boundary=False): forced cancels MUST abort!
  cases = (
    ("brake_gt1s", {"brakePressed": True}, {}),
    ("emergency_gt1s", {"stockFcw": True}, {}),
    ("esp_gt1s", {"espActive": True}, {}),
    ("hazard_gt1s", {"leftBlinker": True, "rightBlinker": True}, {}),
    ("opp_lever_gt1s", {}, {"driver_blinker_state": DIR_RIGHT}),
    ("opp_torque_gt1s", {"steeringPressed": True, "steeringTorque": -2.0}, {}),
    ("atc_busy_gt1s", {}, {"atc_busy": True}),
  )
  for name, cs_kw, upd_kw in cases:
    clock, _, _, ov, _ = build_system(mode=1, boost_kph=10, kick=True)
    _enter_changing_left(clock, ov, crossed=False)
    # Advance 1.4 s (> ABORT_MAX_TIME_S=1.0 s) while still centered in original lane (crossed_boundary=False)
    for _ in range(28):
      clock.step(0.05)
      ov.update(
        carstate=make_carstate(clock, blinkerLamp=DIR_LEFT),
        modeldata=make_model(y_left=-1.75, y_right=1.75),
        radarstate=make_radar(),
        carrot_man=make_carrot_man(),
        lateral_active=True, long_active=True, lane_change_state="laneChangeStarting",
        left_side=make_side(), right_side=make_side(), kick_supported=True,
      )
    assert ov.state.phase == PHASE_CHANGING_LEFT, name
    assert ov.state.crossed_boundary is False, name
    clock.step(0.05)
    out = ov.update(
      carstate=make_carstate(clock, blinkerLamp=DIR_LEFT, **cs_kw),
      modeldata=make_model(y_left=-1.75, y_right=1.75),
      radarstate=make_radar(),
      carrot_man=make_carrot_man(),
      lateral_active=True, long_active=True, lane_change_state="laneChangeStarting",
      left_side=make_side(), right_side=make_side(), kick_supported=True,
      **upd_kw,
    )
    assert out.abort_lane_change is True, name
    assert out.phase == PHASE_IDLE, name
    assert out.auto_turn_signal_dir == DIR_NONE, name

  # 2) Live OvertakeV2Mode 1 -> 0: both uncrossed and crossed abort cleanly and release blinker (fail-closed)
  clock_off1, params_off1, _, ov_off1, _ = build_system(mode=1, boost_kph=10, kick=True)
  _enter_changing_left(clock_off1, ov_off1, crossed=False)
  params_off1.put("OvertakeV2Mode", "0")
  clock_off1.step(1.1)  # trigger 1 Hz param refresh
  out_off1 = ov_off1.update(
    carstate=make_carstate(clock_off1, blinkerLamp=DIR_LEFT),
    modeldata=make_model(y_left=-1.75, y_right=1.75),
    radarstate=make_radar(),
    carrot_man=make_carrot_man(),
    lateral_active=True, long_active=True, lane_change_state="laneChangeStarting",
    left_side=make_side(), right_side=make_side(), kick_supported=True,
  )
  assert out_off1.abort_lane_change is True
  assert out_off1.auto_turn_signal_dir == DIR_NONE

  clock_off2, params_off2, _, ov_off2, _ = build_system(mode=1, boost_kph=10, kick=True)
  _enter_changing_left(clock_off2, ov_off2, crossed=True)
  params_off2.put("OvertakeV2Mode", "0")
  clock_off2.step(1.1)
  out_off2 = ov_off2.update(
    carstate=make_carstate(clock_off2, blinkerLamp=DIR_LEFT),
    modeldata=make_model(),
    radarstate=make_radar(),
    carrot_man=make_carrot_man(),
    lateral_active=True, long_active=True, lane_change_state="laneChangeStarting",
    left_side=make_side(), right_side=make_side(), kick_supported=True,
  )
  assert out_off2.abort_lane_change is True
  assert out_off2.auto_turn_signal_dir == DIR_NONE
  assert ov_off2.state.keep_ext_blinker_dir == DIR_NONE

  # 3) 50 ms 1-tick PREBLINK -> CHANGING handoff window: brake/emergency MUST abort!
  clock_w, _, _, ov_w, _ = build_system(mode=1, boost_kph=10, kick=True)
  out_pb = warm_up_ready(clock_w, ov_w, duration_s=3.0, kick_supported=True)
  assert out_pb.phase == PHASE_PREBLINK_LEFT
  for i in range(45):
    clock_w.step(0.05)
    lamp = DIR_LEFT if (i // 4) % 2 == 0 else 0
    out_g = ov_w.update(
      carstate=make_carstate(clock_w, blinkerLamp=lamp),
      modeldata=make_model(),
      radarstate=make_radar(lead_one=make_lead(status=True, dRel=40.0, vLead=80.0 * KPH_TO_MS)),
      carrot_man=make_carrot_man(),
      lateral_active=True, long_active=True, lane_change_state="off",
      left_side=make_side(), right_side=make_side(), kick_supported=True,
    )
    if out_g.request_start_dir == DIR_LEFT:
      break
  assert out_g.request_start_dir == DIR_LEFT
  assert ov_w.state.phase == PHASE_PREBLINK_LEFT  # Still PREBLINK before next tick!
  assert ov_w.preblink.start_requested_mono > 0.0
  # Next tick: DesireHelper already entered laneChangeStarting, AND driver presses brake!
  clock_w.step(0.05)
  out_win = ov_w.update(
    carstate=make_carstate(clock_w, blinkerLamp=DIR_LEFT, brakePressed=True),
    modeldata=make_model(),
    radarstate=make_radar(),
    carrot_man=make_carrot_man(),
    lateral_active=True, long_active=False, lane_change_state="laneChangeStarting",
    left_side=make_side(), right_side=make_side(), kick_supported=True,
  )
  assert out_win.abort_lane_change is True
  assert out_win.phase == PHASE_IDLE
  assert out_win.auto_turn_signal_dir == DIR_NONE


def test_navi_motorway_explicit_false_overrides_can_highway_flag_both_modules():
  from openpilot.selfdrive.controls.lib.overtake_signal import PlannerContextWriter

  # 1) OvertakeV2: CAN vehicleNaviControlledAccessRoad=True alone IS highway; fresh navi_motorway=False MUST override it!
  clock, _, pm, ov, boost = build_system(mode=1, boost_kph=10, kick=True)
  ctx_w = PlannerContextWriter(params_memory=pm, clock=clock.now)
  cs_can_hw = {"vehicleNaviControlledAccessRoad": True, "naviMotorway": False, "vehicleNaviCurveRoadAllowed": False}
  # Baseline without planner context: CAN controlled-access flag -> True
  assert ov._is_highway(make_carstate(clock, **cs_can_hw)) is True
  for _ in range(60):  # 3.0 s with fresh 5 Hz planner context (navi_motorway=False)
    clock.step(0.05)
    ctx_w.publish(mode=1, navi_motorway=False, e2e_stop=False, traffic_red=False, selfdrive_enabled=True, planner_fcw=False, now=clock.now())
    out = ov.update(
      carstate=make_carstate(clock, **cs_can_hw),
      modeldata=make_model(),
      radarstate=make_radar(lead_one=make_lead(status=True, dRel=40.0, vLead=80.0 * KPH_TO_MS)),
      carrot_man=make_carrot_man(),
      lateral_active=True, long_active=True, lane_change_state="off",
      left_side=make_side(), right_side=make_side(), kick_supported=True,
    )
  assert out.phase == PHASE_IDLE
  assert ov._is_highway(make_carstate(clock, **cs_can_hw)) is False

  # 2) OvertakeBoost: explicit navi_motorway=False cancels Mode 1 boost EVEN WHEN vehicleNaviControlledAccessRoad=True!
  writer = OvertakeSignalWriter(params_memory=pm, clock=clock.now)
  carrot = SimpleNamespace(v_cruise=100.0 * KPH_TO_MS, xState="cruise", trafficState="off")
  # Ramp boost on real motorway first
  for _ in range(15):
    clock.step(0.05)
    writer.publish(state=SIGNAL_STATE_ACTIVE, boost_kph=10.0, mode=1, session_id=88, session_start_mono=100.0, force=True)
    sm_hw = make_sm(clock, cs=make_carstate(clock, **cs_can_hw), cm=make_carrot_man(), rs=make_radar(), navi_connected=True, road_category=1, road_category_valid=True)
    kph_up, _ = boost.apply(
      sm=sm_hw, carrot=carrot, raw_base_v_cruise_kph=100.0, carrot_v_cruise_kph=100.0, v_cruise_ms=100.0 * KPH_TO_MS,
    )
  assert kph_up > 101.0
  # Now carrotNavi explicitly says road_category=4 (general road -> navi_motorway=False) while CAN flag is STILL True!
  clock.step(0.05)
  writer.publish(state=SIGNAL_STATE_ACTIVE, boost_kph=10.0, mode=1, session_id=88, session_start_mono=100.0, force=True)
  sm_non_hw = make_sm(
    clock,
    cs=make_carstate(clock, **cs_can_hw),
    cm=make_carrot_man(),
    rs=make_radar(),
    navi_connected=True,
    road_category=4,
    road_category_valid=True,
  )
  kph_after, _ = boost.apply(
    sm=sm_non_hw, carrot=carrot, raw_base_v_cruise_kph=100.0, carrot_v_cruise_kph=100.0, v_cruise_ms=100.0 * KPH_TO_MS,
  )
  assert kph_after == pytest.approx(100.0)
  assert "mode1_not_highway" in boost.last_reason


def test_real_boundary_indicator_and_desire_helper_adapter_mads_brake_abort():
  """Real downstream integration test: BoundaryIndicator.update() + apply_to_desire_helper() + AST hook wiring."""
  import ast
  from pathlib import Path
  from openpilot.selfdrive.controls.lib.desire_lib.boundary_indicator import BoundaryIndicator

  # 0) AST wiring audit for BOTH upstream thin-hooks (desire_helper.py -> k8_desire_hook.py & longitudinal_planner.py)
  repo = Path(__file__).resolve().parents[1]
  dh_tree = ast.parse((repo / "openpilot" / "selfdrive" / "controls" / "lib" / "desire_helper.py").read_text(encoding="utf-8"))
  dh_hook_calls = [
    n for n in ast.walk(dh_tree)
    if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "after_fsm"
  ]
  assert len(dh_hook_calls) == 1
  hook_tree = ast.parse((repo / "openpilot" / "selfdrive" / "controls" / "lib" / "k8_desire_hook.py").read_text(encoding="utf-8"))
  dh_ov_calls = [
    n for n in ast.walk(hook_tree)
    if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "apply_to_desire_helper"
  ]
  assert len(dh_ov_calls) == 1
  dh_kw_names = {kw.arg for kw in dh_ov_calls[0].keywords}
  assert {"sensors_valid", "core_sensors_valid", "lateral_active", "long_active", "physical_stalk_press"} <= dh_kw_names

  lp_tree = ast.parse((repo / "openpilot" / "selfdrive" / "controls" / "lib" / "longitudinal_planner.py").read_text(encoding="utf-8"))
  lp_boost_calls = [
    n for n in ast.walk(lp_tree)
    if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "apply"
    and isinstance(n.func.value, ast.Attribute) and n.func.value.attr == "overtake_boost"
  ]
  assert len(lp_boost_calls) == 1
  lp_kw_names = {kw.arg for kw in lp_boost_calls[0].keywords}
  assert {"force_slow_decel", "planner_fcw"} <= lp_kw_names

  class _LCState:
    off = "off"
    preLaneChange = "preLaneChange"
    laneChangeStarting = "laneChangeStarting"
    laneChangeFinishing = "laneChangeFinishing"

  class _LCDir:
    none = "none"
    left = "left"
    right = "right"

  clock, _, _, ov, _ = build_system(mode=1, boost_kph=10, kick=True)
  bi = BoundaryIndicator()
  dh = SimpleNamespace(
    lane_change_state=_LCState.off,
    lane_change_direction=_LCDir.none,
    lane_change_ll_prob=1.0,
    maneuver_type="none",
    left=make_side(),
    right=make_side(),
    carrot_lane_change_count=0,
    turn_direction="none",
    city_lane_signal=SimpleNamespace(request_ns=0),
    assistant_lane=SimpleNamespace(signal_id=0),
    laneChangeNeedTorque=0,
    kick_supported=True,
    boundary_indicator=bi,
    auto_turn_signal=_LCDir.none,
    auto_turn_signal_lane_change=False,
  )

  # 1) Warm up via real BoundaryIndicator.update() + apply_to_desire_helper() -> PREBLINK_LEFT owns BoundaryIndicator!
  last_sig = _LCDir.none
  for _ in range(60):
    clock.step(0.05)
    cs = make_carstate(clock)
    md = make_model()
    bi.update(clock.now(), cs, md, enabled=True, valid=True, busy=False)
    last_sig = ov.apply_to_desire_helper(
      dh, cs, md,
      make_radar(lead_one=make_lead(status=True, dRel=40.0, vLead=80.0 * KPH_TO_MS)),
      make_carrot_man(),
      lateral_active=True, long_active=True, driver_st=0, physical_stalk_press=0,
      atc_enabled=False, driver_enabled=False, below_lane_change_speed=False,
      lane_change_state_cls=_LCState, lane_change_dir_cls=_LCDir,
    )
  assert ov.state.phase == PHASE_PREBLINK_LEFT
  assert last_sig == _LCDir.left
  # Run real BoundaryIndicator.update() with our own injected left lamp lit -> must remain isolated (blocked & 1) and mask lamp!
  clock.step(0.05)
  bi.update(clock.now(), make_carstate(clock, leftBlinker=True), make_model(), enabled=True, valid=True, busy=False)
  assert bi.blocked & 1
  assert bi.filter_lamp(1) == 0
  assert bi.filter_lamp(2) == 2

  # 2) Flash physical blinkerLamp -> apply_to_desire_helper starts real laneChangeStarting on dh!
  for i in range(45):
    clock.step(0.05)
    lamp = DIR_LEFT if (i // 4) % 2 == 0 else 0
    cs = make_carstate(clock, blinkerLamp=lamp, leftBlinker=(lamp == DIR_LEFT))
    md = make_model()
    bi.update(clock.now(), cs, md, enabled=True, valid=True, busy=False)
    ov.apply_to_desire_helper(
      dh, cs, md,
      make_radar(lead_one=make_lead(status=True, dRel=40.0, vLead=80.0 * KPH_TO_MS)),
      make_carrot_man(),
      lateral_active=True, long_active=True, driver_st=0, physical_stalk_press=0,
      atc_enabled=False, driver_enabled=False, below_lane_change_speed=False,
      lane_change_state_cls=_LCState, lane_change_dir_cls=_LCDir,
    )
    if dh.lane_change_state == _LCState.laneChangeStarting:
      break
  assert dh.lane_change_state == _LCState.laneChangeStarting
  assert dh.lane_change_direction == _LCDir.left

  # 3) Advance 1.3 s (> 1.0 s) still uncrossed, then press brake under MADS (lateral_active=True, long_active=False)!
  for _ in range(26):
    clock.step(0.05)
    ov.apply_to_desire_helper(
      dh, make_carstate(clock, blinkerLamp=DIR_LEFT), make_model(y_left=-1.75, y_right=1.75),
      make_radar(), make_carrot_man(),
      lateral_active=True, long_active=True, driver_st=0, physical_stalk_press=0,
      atc_enabled=False, driver_enabled=False, below_lane_change_speed=False,
      lane_change_state_cls=_LCState, lane_change_dir_cls=_LCDir,
    )
  assert dh.lane_change_state == _LCState.laneChangeStarting
  clock.step(0.05)
  sig_ab = ov.apply_to_desire_helper(
    dh, make_carstate(clock, blinkerLamp=DIR_LEFT, brakePressed=True), make_model(y_left=-1.75, y_right=1.75),
    make_radar(), make_carrot_man(),
    lateral_active=True, long_active=False, driver_st=0, physical_stalk_press=0,
    atc_enabled=False, driver_enabled=False, below_lane_change_speed=False,
    lane_change_state_cls=_LCState, lane_change_dir_cls=_LCDir,
  )
  assert dh.lane_change_state == _LCState.off
  assert dh.lane_change_direction == _LCDir.none
  assert sig_ab == _LCDir.none

  # 4) Abort during laneChangeFinishing (e.g. driver opposite steering torque after crossing) MUST ALSO clear dh.lane_change_state -> off!
  clock2, _, _, ov2, _ = build_system(mode=1, boost_kph=10, kick=True)
  _enter_changing_left(clock2, ov2, crossed=True)
  dh2 = SimpleNamespace(
    lane_change_state=_LCState.laneChangeFinishing,
    lane_change_direction=_LCDir.left,
    lane_change_ll_prob=0.2,
    maneuver_type="lane_change",
    left=make_side(),
    right=make_side(),
    carrot_lane_change_count=0,
    turn_direction="none",
    city_lane_signal=SimpleNamespace(request_ns=0),
    assistant_lane=SimpleNamespace(signal_id=0),
    laneChangeNeedTorque=0,
    kick_supported=True,
    boundary_indicator=BoundaryIndicator(),
    auto_turn_signal=_LCDir.left,
    auto_turn_signal_lane_change=True,
  )
  clock2.step(0.05)
  sig_fin_ab = ov2.apply_to_desire_helper(
    dh2, make_carstate(clock2, blinkerLamp=DIR_LEFT, steeringPressed=True, steeringTorque=-2.0),
    make_model(y_left=-1.10, y_right=2.40),
    make_radar(), make_carrot_man(),
    lateral_active=True, long_active=True, driver_st=0, physical_stalk_press=0,
    atc_enabled=False, driver_enabled=False, below_lane_change_speed=False,
    lane_change_state_cls=_LCState, lane_change_dir_cls=_LCDir,
  )
  assert dh2.lane_change_state == _LCState.off
  assert dh2.lane_change_direction == _LCDir.none
  assert sig_fin_ab == _LCDir.none


def test_sensors_valid_stale_fail_closed_and_ic_jc_ramp_excluded_and_f25_clamp():
  # 1) sensors_valid=False (stale radarState/carrotMan from modeld indicator_valid & atc_valid) blocks overtake & aborts active LC
  clock, _, _, ov, _ = build_system(mode=1, boost_kph=10, kick=True)
  _enter_changing_left(clock, ov, crossed=False)
  clock.step(0.05)
  out_st = ov.update(
    carstate=make_carstate(clock, blinkerLamp=DIR_LEFT),
    modeldata=make_model(),
    radarstate=make_radar(),
    carrot_man=make_carrot_man(),
    lateral_active=True, long_active=True, lane_change_state="laneChangeStarting",
    left_side=make_side(), right_side=make_side(), kick_supported=True,
    sensors_valid=False,
  )
  assert out_st.abort_lane_change is True
  assert out_st.reason == "sensors_stale"

  # 2) OvertakeBoost: stale radarState (> 1.0 s) cancels boost fail-closed
  clock2, _, pm2, _, boost2 = build_system(mode=1, boost_kph=10)
  writer2 = OvertakeSignalWriter(params_memory=pm2, clock=clock2.now)
  carrot2 = SimpleNamespace(v_cruise=100.0 * KPH_TO_MS, xState="cruise", trafficState="off")
  for _ in range(15):
    clock2.step(0.05)
    writer2.publish(state=SIGNAL_STATE_ACTIVE, boost_kph=10.0, mode=1, session_id=55, session_start_mono=100.0, force=True)
    kph_up, _ = boost2.apply(make_sm(clock2), carrot2, 100.0, 100.0, 100.0 * KPH_TO_MS)
  assert kph_up > 101.0
  clock2.step(0.05)
  writer2.publish(state=SIGNAL_STATE_ACTIVE, boost_kph=10.0, mode=1, session_id=55, session_start_mono=100.0, force=True)
  sm_rs_stale = make_sm(clock2)
  sm_rs_stale.recv_time["radarState"] = clock2.now() - 2.0
  kph_rs, _ = boost2.apply(sm_rs_stale, carrot2, 100.0, 100.0, 100.0 * KPH_TO_MS)
  assert kph_rs == pytest.approx(100.0)
  assert "radar_state_stale" in boost2.last_reason

  # 3) IC/JC ramp (vehicleNaviCurveRoadAllowed=True ONLY, controlledAccess=False, naviMotorway=False) MUST NOT be highway in Mode 1!
  clock3, _, pm3, ov3, boost3 = build_system(mode=1, boost_kph=10, kick=True)
  cs_ramp = make_carstate(clock3, vehicleNaviControlledAccessRoad=False, naviMotorway=False, vehicleNaviCurveRoadAllowed=True)
  assert ov3._is_highway(cs_ramp) is False
  writer3 = OvertakeSignalWriter(params_memory=pm3, clock=clock3.now)
  carrot3 = SimpleNamespace(v_cruise=100.0 * KPH_TO_MS, xState="cruise", trafficState="off")
  clock3.step(0.05)
  writer3.publish(state=SIGNAL_STATE_ACTIVE, boost_kph=10.0, mode=1, session_id=66, session_start_mono=100.0, force=True)
  kph_ramp, _ = boost3.apply(make_sm(clock3, cs=cs_ramp), carrot3, 100.0, 100.0, 100.0 * KPH_TO_MS)
  assert kph_ramp == pytest.approx(100.0)
  assert "mode1_not_highway" in boost3.last_reason

  # 4) F25 Bumpless Transfer: sentinel prev_target (250.0) with high pre-existing boost_kph clamps initial step to <= base + 3.0 kph & syncs!
  clock4, _, pm4, _, boost4 = build_system(mode=1, boost_kph=15)
  writer4 = OvertakeSignalWriter(params_memory=pm4, clock=clock4.now)
  carrot4 = SimpleNamespace(v_cruise=100.0 * KPH_TO_MS, xState="cruise", trafficState="off")
  boost4.current_boost_kph = 12.0
  boost4._prev_target_kph = 250.0
  clock4.step(0.05)
  writer4.publish(state=SIGNAL_STATE_ACTIVE, boost_kph=15.0, mode=1, session_id=77, session_start_mono=100.0, force=True)
  kph_f25, _ = boost4.apply(make_sm(clock4, cs=make_carstate(clock4, vEgo=95.0 * KPH_TO_MS)), carrot4, 100.0, 100.0, 100.0 * KPH_TO_MS)
  assert kph_f25 == pytest.approx(103.0, abs=0.1)
  assert boost4.current_boost_kph == pytest.approx(3.0, abs=0.1)


def test_real_k8_rlog_sample_replay_all_off_and_mode1_zero_false_triggers():
  """Real 2026 KIA_K8_HEV_PE rlog.zst replay: F16 ALL-OFF (0 IPC writes/0 mutations) & Mode 1 (0 false national-road triggers)."""
  import os
  from pathlib import Path

  repo = Path(__file__).resolve().parents[1]
  sample = repo / "logs" / "samples" / "0000057e--0302d5311a--10--rlog.zst"
  if not sample.is_file():
    pytest.skip("Real K8 rlog sample not present on this checkout")
  try:
    import capnp
    import zstandard
  except ImportError:
    pytest.skip("pycapnp/zstandard required for real rlog replay")

  prev_cwd = os.getcwd()
  try:
    os.chdir(str(repo))
    log_capnp = capnp.load(
      "openpilot/cereal/log.capnp",
      imports=["openpilot/cereal", "openpilot", ".", "openpilot/cereal/include", "opendbc_repo", "opendbc_repo/opendbc/car"],
    )
  finally:
    os.chdir(prev_cwd)

  chunks = []
  with open(sample, "rb") as f:
    reader = zstandard.ZstdDecompressor().stream_reader(f, read_across_frames=True)
    while True:
      buf = reader.read(1 << 20)
      if not buf:
        break
      chunks.append(buf)
  raw = b"".join(chunks)

  clock_box = [0.0, 0]
  p0 = FakeParams({"OvertakeV2Mode": 0, "OvertakeV2RightReturn": 0, "OvertakeV2BoostKph": 0, "OvertakeV2BlockLane1": 0, "AutoBlinkerControl": 2, "CanfdBlinkerKick": 1})
  pm0 = FakeParams()
  ov0 = OvertakeV2(params=p0, params_memory=pm0, clock=lambda: clock_box[0], boottime_ns_fn=lambda: clock_box[1])
  boost0 = OvertakeBoost(params=p0, params_memory=pm0, clock=lambda: clock_box[0])

  p1 = FakeParams({"OvertakeV2Mode": 1, "OvertakeV2RightReturn": 1, "OvertakeV2BoostKph": 10, "OvertakeV2BlockLane1": 0, "AutoBlinkerControl": 2, "CanfdBlinkerKick": 1})
  pm1 = FakeParams()
  ov1 = OvertakeV2(params=p1, params_memory=pm1, clock=lambda: clock_box[0], boottime_ns_fn=lambda: clock_box[1])
  boost1 = OvertakeBoost(params=p1, params_memory=pm1, clock=lambda: clock_box[0])

  class _ReplaySM:
    def __init__(self):
      self.data = {}
      self.seen = {}
      self.valid = {}
      self.alive = {}
      self.recv_time = {}

    def __getitem__(self, key):
      return self.data[key]

  latest = {}
  sm = _ReplaySM()
  frames = 0
  mode1_triggers = 0
  all_off_mutations = 0

  try:
    it = log_capnp.Event.read_multiple_bytes(raw, traversal_limit_in_words=2**63 - 1)
  except (TypeError, OverflowError):
    it = log_capnp.Event.read_multiple_bytes(raw)

  for ev in it:
    try:
      which = ev.which()
    except Exception:
      continue
    if which not in ("carState", "modelV2", "radarState", "carrotMan", "carControl", "selfdriveState", "controlsState", "carrotNavi"):
      continue
    mono_ns = int(ev.logMonoTime)
    mono_s = mono_ns * 1e-9
    clock_box[0] = mono_s
    clock_box[1] = mono_ns
    msg = getattr(ev, which)
    latest[which] = msg
    sm.data[which] = msg
    sm.seen[which] = True
    sm.valid[which] = bool(ev.valid)
    sm.alive[which] = True
    sm.recv_time[which] = mono_s

    if which == "modelV2" and "carState" in latest and "radarState" in latest and "carrotMan" in latest:
      frames += 1
      cs = latest["carState"]
      md = msg
      rs = latest["radarState"]
      cm = latest["carrotMan"]
      cc = latest.get("carControl")
      ss = latest.get("selfdriveState")
      lat_act = bool(getattr(cc, "latActive", False)) if cc is not None else False
      lng_act = bool(getattr(cc, "longActive", False)) if cc is not None else False
      en = bool(getattr(ss, "enabled", False)) if ss is not None else False
      lc_st = str(getattr(getattr(md, "meta", None), "laneChangeState", "off"))

      out0 = ov0.update(
        carstate=cs, modeldata=md, radarstate=rs, carrot_man=cm,
        lateral_active=lat_act, long_active=lng_act, lane_change_state=lc_st,
        left_side=make_side(), right_side=make_side(), enabled=en, kick_supported=True,
      )
      if out0.phase != PHASE_IDLE or out0.auto_turn_signal_dir != DIR_NONE or out0.request_start_dir != DIR_NONE or out0.abort_lane_change:
        all_off_mutations += 1

      out1 = ov1.update(
        carstate=cs, modeldata=md, radarstate=rs, carrot_man=cm,
        lateral_active=lat_act, long_active=lng_act, lane_change_state=lc_st,
        left_side=make_side(), right_side=make_side(), enabled=en, kick_supported=True,
      )
      if out1.phase != PHASE_IDLE:
        mode1_triggers += 1

      if "controlsState" in latest and "selfdriveState" in latest:
        vc_kph = float(getattr(cs, "vCruise", 0.0))
        vc_ms = vc_kph * KPH_TO_MS
        carrot0 = SimpleNamespace(v_cruise=vc_ms, xState="cruise", trafficState="off", soft_hold_active=False, prepare_control_active=False, user_stop_distance=-1.0)
        k0, m0 = boost0.apply(sm, carrot0, vc_kph, vc_kph, vc_ms)
        if k0 != vc_kph or m0 != vc_ms or carrot0.v_cruise != vc_ms:
          all_off_mutations += 1
        carrot1 = SimpleNamespace(v_cruise=vc_ms, xState="cruise", trafficState="off", soft_hold_active=False, prepare_control_active=False, user_stop_distance=-1.0)
        k1, _ = boost1.apply(sm, carrot1, vc_kph, vc_kph, vc_ms)
        if k1 > vc_kph + 1e-6:
          mode1_triggers += 1

  assert frames >= 500
  assert all_off_mutations == 0
  assert len(pm0.writes) == 0
  assert mode1_triggers == 0
  assert ov0._circuit_open is False and len(ov0._error_times) == 0
  assert ov1._circuit_open is False and len(ov1._error_times) == 0


def test_section_control_allows_overtake_without_boost_option_a1():
  """Option A1: allow left overtake in section control when not braking & >=8 kph gain, while keeping boost OFF."""
  clock, params, pm, ov, boost = build_system(mode=2, boost_kph=14, kick=True)
  # 1) 80 kph national section control: vCruise=91, hda_section desiredSpeed=88, vEgo=78, lead=78 -> allows overtake, boost stays OFF
  out = None
  for _ in range(160):  # 8.0 s (5s national confirm + 2.5s slow lead confirm)
    clock.step(0.05)
    out = ov.update(
      carstate=make_carstate(
        clock, vEgo=78.0 * KPH_TO_MS, vCruise=91.0, speedLimit=80.0,
        vehicleNaviControlledAccessRoad=False, naviMotorway=False, vehicleNaviSectionActive=True,
      ),
      modeldata=make_model(),
      radarstate=make_radar(lead_one=make_lead(status=True, dRel=47.0, vLead=78.0 * KPH_TO_MS)),
      carrot_man=make_carrot_man(
        nRoadLimitSpeed=80, desiredSource="hda_section", desiredSpeed=88.0, vehicleNaviSectionActive=True,
      ),
      lateral_active=True, long_active=True, lane_change_state="off",
      left_side=make_side(), right_side=make_side(), kick_supported=True,
    )
    if out.phase == PHASE_PREBLINK_LEFT:
      break
  assert out is not None and out.phase == PHASE_PREBLINK_LEFT

  # Complete preblink + enter CHANGING_LEFT and cross boundary -> boost_state MUST remain OFF inside section control!
  for _ in range(42):
    clock.step(0.05)
    out = ov.update(
      carstate=make_carstate(
        clock, vEgo=78.0 * KPH_TO_MS, vCruise=91.0, speedLimit=80.0, blinkerLamp=DIR_LEFT,
        vehicleNaviControlledAccessRoad=False, naviMotorway=False, vehicleNaviSectionActive=True,
      ),
      modeldata=make_model(),
      radarstate=make_radar(lead_one=make_lead(status=True, dRel=47.0, vLead=78.0 * KPH_TO_MS)),
      carrot_man=make_carrot_man(
        nRoadLimitSpeed=80, desiredSource="hda_section", desiredSpeed=88.0, vehicleNaviSectionActive=True,
      ),
      lateral_active=True, long_active=True, lane_change_state="off",
      left_side=make_side(), right_side=make_side(), kick_supported=True,
    )
    if out.request_start_dir == DIR_LEFT:
      break
  assert out.request_start_dir == DIR_LEFT

  clock.step(0.05)
  out_ch = ov.update(
    carstate=make_carstate(
      clock, vEgo=80.0 * KPH_TO_MS, vCruise=91.0, speedLimit=80.0, blinkerLamp=DIR_LEFT,
      vehicleNaviControlledAccessRoad=False, naviMotorway=False, vehicleNaviSectionActive=True,
    ),
    modeldata=make_model(y_left=-0.9, y_right=2.6, lc_state="laneChangeStarting"),
    radarstate=make_radar(lead_one=make_lead(status=True, dRel=47.0, vLead=78.0 * KPH_TO_MS)),
    carrot_man=make_carrot_man(
      nRoadLimitSpeed=80, desiredSource="hda_section", desiredSpeed=88.0, vehicleNaviSectionActive=True,
    ),
    lateral_active=True, long_active=True, lane_change_state="laneChangeStarting",
    left_side=make_side(), right_side=make_side(), kick_supported=True,
  )
  assert out_ch.phase == PHASE_CHANGING_LEFT
  assert out_ch.boost_state == SIGNAL_STATE_OFF

  # 2) Section control target speed only +4 kph over lead (82 vs 78) -> must NOT overtake
  clock2, _, _, ov2, _ = build_system(mode=2, boost_kph=14, kick=True)
  for _ in range(180):
    clock2.step(0.05)
    out2 = ov2.update(
      carstate=make_carstate(
        clock2, vEgo=78.0 * KPH_TO_MS, vCruise=91.0, speedLimit=80.0,
        vehicleNaviControlledAccessRoad=False, naviMotorway=False, vehicleNaviSectionActive=True,
      ),
      modeldata=make_model(),
      radarstate=make_radar(lead_one=make_lead(status=True, dRel=47.0, vLead=78.0 * KPH_TO_MS)),
      carrot_man=make_carrot_man(
        nRoadLimitSpeed=80, desiredSource="hda_section", desiredSpeed=82.0, vehicleNaviSectionActive=True,
      ),
      lateral_active=True, long_active=True, lane_change_state="off",
      left_side=make_side(), right_side=make_side(), kick_supported=True,
    )
  assert out2.phase == PHASE_IDLE
  assert out2.reason == "lead_slow_confirming"

  # 3) Section control actively decelerating ego (desiredSpeed=75 < vEgo=78 - 1) -> must block
  clock3, _, _, ov3, _ = build_system(mode=2, boost_kph=14, kick=True)
  for _ in range(120):
    clock3.step(0.05)
    out3 = ov3.update(
      carstate=make_carstate(
        clock3, vEgo=78.0 * KPH_TO_MS, vCruise=91.0, speedLimit=80.0,
        vehicleNaviControlledAccessRoad=False, naviMotorway=False, vehicleNaviSectionActive=True,
      ),
      modeldata=make_model(),
      radarstate=make_radar(lead_one=make_lead(status=True, dRel=47.0, vLead=65.0 * KPH_TO_MS)),
      carrot_man=make_carrot_man(
        nRoadLimitSpeed=80, desiredSource="hda_section", desiredSpeed=75.0, vehicleNaviSectionActive=True,
      ),
      lateral_active=True, long_active=True, lane_change_state="off",
      left_side=make_side(), right_side=make_side(), kick_supported=True,
    )
  assert out3.phase == PHASE_IDLE
  assert out3.reason == "road_env:carrot_decel:hda_section"


def test_lead_shifting_left_curve_compensated_left_and_right_curves():
  """Curve-compensated lead_shifting_left: no FP on left curves, detects real left shift on right curves."""
  def make_curved_model(path_y_at_50m: float):
    md = make_model()
    xs = [0.0, 25.0, 50.0, 100.0]
    ys = [0.0, path_y_at_50m * 0.25, path_y_at_50m, path_y_at_50m * 4.0]
    md.position = SimpleNamespace(x=xs, y=ys)
    return md

  # 1) Gentle LEFT curve (path_y_right = -2.0 m at 50 m): lead centered in lane (yRel = +1.95 m, raw vLat = +0.45 m/s) -> MUST allow overtake
  clock, _, _, ov, _ = build_system(mode=1, kick=True)
  out = None
  for _ in range(70):
    clock.step(0.05)
    out = ov.update(
      carstate=make_carstate(clock, vEgo=80.0 * KPH_TO_MS, vCruise=100.0),
      modeldata=make_curved_model(-2.0),
      radarstate=make_radar(lead_one=make_lead(status=True, dRel=50.0, vLead=78.0 * KPH_TO_MS, yRel=1.95, vLat=0.45)),
      carrot_man=make_carrot_man(),
      lateral_active=True, long_active=True, lane_change_state="off",
      left_side=make_side(), right_side=make_side(), kick_supported=True,
    )
    if out.phase == PHASE_PREBLINK_LEFT:
      break
  assert out is not None and out.phase == PHASE_PREBLINK_LEFT

  # 2) Gentle RIGHT curve (path_y_right = +2.0 m at 50 m): lead centered in lane (yRel = -2.0 m) -> MUST allow overtake
  clock2, _, _, ov2, _ = build_system(mode=1, kick=True)
  out2 = None
  for _ in range(70):
    clock2.step(0.05)
    out2 = ov2.update(
      carstate=make_carstate(clock2, vEgo=80.0 * KPH_TO_MS, vCruise=100.0),
      modeldata=make_curved_model(+2.0),
      radarstate=make_radar(lead_one=make_lead(status=True, dRel=50.0, vLead=78.0 * KPH_TO_MS, yRel=-2.0, vLat=-0.30)),
      carrot_man=make_carrot_man(),
      lateral_active=True, long_active=True, lane_change_state="off",
      left_side=make_side(), right_side=make_side(), kick_supported=True,
    )
    if out2.phase == PHASE_PREBLINK_LEFT:
      break
  assert out2 is not None and out2.phase == PHASE_PREBLINK_LEFT

  # 3) Gentle RIGHT curve (path_y_right = +2.0 m at 50 m): lead ACTUALLY shifting LEFT (+1.0 m from center -> raw yRel = -1.0 m) -> MUST block!
  clock3, _, _, ov3, _ = build_system(mode=1, kick=True)
  for _ in range(70):
    clock3.step(0.05)
    out3 = ov3.update(
      carstate=make_carstate(clock3, vEgo=80.0 * KPH_TO_MS, vCruise=100.0),
      modeldata=make_curved_model(+2.0),
      radarstate=make_radar(lead_one=make_lead(status=True, dRel=50.0, vLead=78.0 * KPH_TO_MS, yRel=-1.0, vLat=0.0)),
      carrot_man=make_carrot_man(),
      lateral_active=True, long_active=True, lane_change_state="off",
      left_side=make_side(), right_side=make_side(), kick_supported=True,
    )
  assert out3.phase == PHASE_IDLE
  assert out3.reason == "lead_shifting_left"


def test_blink_policy_no_nav_arming_deadlock_fixed_and_stock_nav_cancel_preserved():
  """Policy stays armed when OvertakeV2Mode>0 without nav guidance even when local_observation=False, while cancelled stock nav holds drop immediately."""
  from pathlib import Path
  import sys
  repo = Path(__file__).resolve().parents[1]
  jetlink_dir = str(repo / "tools" / "jetlink")
  if jetlink_dir not in sys.path:
    sys.path.insert(0, jetlink_dir)
  from openpilot.selfdrive.controls.lib.overtake_signal import resolve_overtake_v2_blink
  from blink_policy import Policy

  # 1) No-nav IDLE (local_observation=False, auto_valid=False, ov_mode_enabled=True, has_hold=False) -> Policy stays armed!
  policy = Policy()
  for i in range(5):
    t = 100.0 + i * 0.05
    auto_i, pv_i = resolve_overtake_v2_blink(
      auto=None, ov_lane_active=False, lane=None,
      auto_valid_base=True, auto_valid=False,
      local_observation=False, auto_paused=False, ok=True, model_fresh=True,
      ov_mode_enabled=True, has_hold=(policy.hold is not None),
    )
    _, hold = policy.update(t, 2, True, [], 25.0, 0.0, "drive", False, automatic=auto_i, auto_valid=pv_i)
    assert hold is None
  assert policy.auto_armed is True and policy.suppressed is False

  # Next tick: OvertakeV2 starts PREBLINK_LEFT -> Policy immediately fires hold!
  auto_ov, pv_ov = resolve_overtake_v2_blink(
    auto=None, ov_lane_active=True, lane="left",
    auto_valid_base=True, auto_valid=False,
    local_observation=False, auto_paused=False, ok=True, model_fresh=True,
    ov_mode_enabled=True, has_hold=(policy.hold is not None),
  )
  _, hold_ov = policy.update(100.30, 2, True, [], 25.0, 0.0, "drive", False, automatic=auto_ov, auto_valid=pv_ov)
  assert hold_ov is not None and hold_ov["direction"] == "left" and hold_ov["source"] == "lane"

  # 2) Active stock nav hold (has_hold=True, ov_lane_active=False) when nav cancels (auto_valid=False) -> MUST drop hold immediately!
  _, pv_cancel = resolve_overtake_v2_blink(
    auto=None, ov_lane_active=False, lane=None,
    auto_valid_base=True, auto_valid=False,
    local_observation=False, auto_paused=False, ok=True, model_fresh=True,
    ov_mode_enabled=True, has_hold=True,
  )
  assert pv_cancel is False

  # 3) F16 ALL-OFF: ov_mode_enabled=False -> identical to stock (policy_valid=False)
  auto0, pv0 = resolve_overtake_v2_blink(
    auto=None, ov_lane_active=False, lane=None,
    auto_valid_base=True, auto_valid=False,
    local_observation=False, auto_paused=False, ok=True, model_fresh=True,
    ov_mode_enabled=False, has_hold=False,
  )
  assert auto0 is None and pv0 is False


def test_desire_log_records_overtake_v2_reason_only_when_enabled_and_empty():
  """apply_to_desire_helper logs OV2:<phase>:<reason> into empty desireLog only when mode > 0 (F16 OFF untouched)."""
  class FakeState:
    off = "off"
    preLaneChange = "preLaneChange"
    laneChangeStarting = "laneChangeStarting"
    laneChangeFinishing = "laneChangeFinishing"

  class FakeDir:
    none = "none"
    left = "left"
    right = "right"

  # 1) Mode == 0 (F16): desireLog untouched
  clock0, _, _, ov0, _ = build_system(mode=0, kick=True)
  dh0 = SimpleNamespace(
    lane_change_state="off", lane_change_direction="none", maneuver_type="none",
    lane_change_ll_prob=1.0, left=make_side(), right=make_side(),
    carrot_lane_change_count=0, turn_direction="none", laneChangeNeedTorque=0,
    kick_supported=True, desireLog="",
  )
  ov0.apply_to_desire_helper(
    dh0, make_carstate(clock0), make_model(), make_radar(), make_carrot_man(),
    lateral_active=True, long_active=True, driver_st=0, physical_stalk_press=0,
    atc_enabled=False, driver_enabled=False, below_lane_change_speed=False,
    lane_change_state_cls=FakeState, lane_change_dir_cls=FakeDir,
  )
  assert dh0.desireLog == ""

  # 2) Mode == 2 & empty desireLog -> populated with OV2:<phase>:<reason>
  clock2, _, _, ov2, _ = build_system(mode=2, kick=True)
  dh2 = SimpleNamespace(
    lane_change_state="off", lane_change_direction="none", maneuver_type="none",
    lane_change_ll_prob=1.0, left=make_side(), right=make_side(),
    carrot_lane_change_count=0, turn_direction="none", laneChangeNeedTorque=0,
    kick_supported=True, desireLog="",
  )
  ov2.apply_to_desire_helper(
    dh2, make_carstate(clock2), make_model(), make_radar(), make_carrot_man(),
    lateral_active=True, long_active=True, driver_st=0, physical_stalk_press=0,
    atc_enabled=False, driver_enabled=False, below_lane_change_speed=False,
    lane_change_state_cls=FakeState, lane_change_dir_cls=FakeDir,
  )
  assert dh2.desireLog.startswith("OV2:IDLE:")

  # 3) Mode == 2 & existing desireLog -> preserved, NOT overwritten
  dh2.desireLog = "TRAILER:MANEUVER_BLOCKED"
  clock2.step(0.05)
  ov2.apply_to_desire_helper(
    dh2, make_carstate(clock2), make_model(), make_radar(), make_carrot_man(),
    lateral_active=True, long_active=True, driver_st=0, physical_stalk_press=0,
    atc_enabled=False, driver_enabled=False, below_lane_change_speed=False,
    lane_change_state_cls=FakeState, lane_change_dir_cls=FakeDir,
  )
  assert dh2.desireLog == "TRAILER:MANEUVER_BLOCKED"


def test_real_k8_all_sample_rlogs_all_off_mode1_and_mode2_safety():
  """Replay ALL 4 real 2026 KIA_K8_HEV_PE sample rlogs across Mode 0 (F16), Mode 1, and Mode 2."""
  import os
  from pathlib import Path

  repo = Path(__file__).resolve().parents[1]
  samples = sorted((repo / "logs" / "samples").glob("*.zst"))
  if len(samples) < 4:
    pytest.skip("Full 4-segment K8 sample rlog set not present on this checkout")
  try:
    import capnp
    import zstandard
  except ImportError:
    pytest.skip("pycapnp/zstandard required for real rlog replay")

  prev_cwd = os.getcwd()
  try:
    os.chdir(str(repo))
    log_capnp = capnp.load(
      "openpilot/cereal/log.capnp",
      imports=["openpilot/cereal", "openpilot", ".", "openpilot/cereal/include", "opendbc_repo", "opendbc_repo/opendbc/car"],
    )
  finally:
    os.chdir(prev_cwd)

  class _ReplaySM:
    def __init__(self):
      self.data = {}
      self.seen = {}
      self.valid = {}
      self.alive = {}
      self.recv_time = {}

    def __getitem__(self, key):
      return self.data[key]

  total_frames = 0
  for sample in samples:
    chunks = []
    with open(sample, "rb") as f:
      reader = zstandard.ZstdDecompressor().stream_reader(f, read_across_frames=True)
      while True:
        buf = reader.read(1 << 20)
        if not buf:
          break
        chunks.append(buf)
    raw = b"".join(chunks)

    clock_box = [0.0, 0]
    runners = {}
    for mode_val in (0, 1, 2):
      p = FakeParams({
        "OvertakeV2Mode": mode_val,
        "OvertakeV2RightReturn": 1 if mode_val else 0,
        "OvertakeV2BoostKph": 10 if mode_val else 0,
        "OvertakeV2BlockLane1": 0,
        "AutoBlinkerControl": 2,
        "CanfdBlinkerKick": 1,
      })
      pm = FakeParams()
      ov = OvertakeV2(params=p, params_memory=pm, clock=lambda: clock_box[0], boottime_ns_fn=lambda: clock_box[1])
      bo = OvertakeBoost(params=p, params_memory=pm, clock=lambda: clock_box[0])
      runners[mode_val] = {"ov": ov, "bo": bo, "pm": pm, "phases": set(), "starts": 0, "all_off_muts": 0}

    latest = {}
    sm = _ReplaySM()
    seg_frames = 0
    try:
      it = log_capnp.Event.read_multiple_bytes(raw, traversal_limit_in_words=2**63 - 1)
    except (TypeError, OverflowError):
      it = log_capnp.Event.read_multiple_bytes(raw)

    for ev in it:
      try:
        which = ev.which()
      except Exception:
        continue
      if which not in ("carState", "modelV2", "radarState", "carrotMan", "carControl", "selfdriveState", "controlsState", "carrotNavi"):
        continue
      mono_ns = int(ev.logMonoTime)
      mono_s = mono_ns * 1e-9
      clock_box[0] = mono_s
      clock_box[1] = mono_ns
      msg = getattr(ev, which)
      latest[which] = msg
      sm.data[which] = msg
      sm.seen[which] = True
      sm.valid[which] = bool(ev.valid)
      sm.alive[which] = True
      sm.recv_time[which] = mono_s

      if which == "modelV2" and "carState" in latest and "radarState" in latest and "carrotMan" in latest:
        seg_frames += 1
        cs = latest["carState"]
        rs = latest["radarState"]
        cm = latest["carrotMan"]
        cc = latest.get("carControl")
        ss = latest.get("selfdriveState")
        lat_act = bool(getattr(cc, "latActive", False)) if cc is not None else False
        lng_act = bool(getattr(cc, "longActive", False)) if cc is not None else False
        en = bool(getattr(ss, "enabled", False)) if ss is not None else False
        lc_st = str(getattr(getattr(msg, "meta", None), "laneChangeState", "off"))

        for mode_val, r in runners.items():
          out = r["ov"].update(
            carstate=cs, modeldata=msg, radarstate=rs, carrot_man=cm,
            lateral_active=lat_act, long_active=lng_act, lane_change_state=lc_st,
            left_side=make_side(), right_side=make_side(), enabled=en, kick_supported=True,
          )
          r["phases"].add(out.phase)
          if out.request_start_dir != DIR_NONE:
            r["starts"] += 1
          if mode_val == 0 and (out.phase != PHASE_IDLE or out.auto_turn_signal_dir != DIR_NONE or out.request_start_dir != DIR_NONE or out.abort_lane_change):
            r["all_off_muts"] += 1
          if "controlsState" in latest and "selfdriveState" in latest:
            vc_kph = float(getattr(cs, "vCruise", 0.0))
            vc_ms = vc_kph * KPH_TO_MS
            carrot = SimpleNamespace(v_cruise=vc_ms, xState="cruise", trafficState="off", soft_hold_active=False, prepare_control_active=False, user_stop_distance=-1.0)
            k_out, m_out = r["bo"].apply(sm, carrot, vc_kph, vc_kph, vc_ms)
            if mode_val == 0 and (k_out != vc_kph or m_out != vc_ms or carrot.v_cruise != vc_ms):
              r["all_off_muts"] += 1

    total_frames += seg_frames
    assert seg_frames >= 1000, f"{sample.name}: unexpectedly short segment ({seg_frames} frames)"
    # Mode 0 (F16): 100% stock identity, 0 IPC writes, 0 errors
    assert runners[0]["all_off_muts"] == 0
    assert len(runners[0]["pm"].writes) == 0
    # Mode 1 (Highway only): 0 false triggers on these non-highway K8 segments
    assert runners[1]["phases"] == {PHASE_IDLE}
    assert runners[1]["starts"] == 0
    # Mode 2 (Highway + National): never starts an unverified LC without real blinkerLamp feedback (fail-closed)
    assert runners[2]["starts"] == 0
    assert runners[2]["phases"] <= {PHASE_IDLE, PHASE_PREBLINK_LEFT}
    if "--00--" in sample.name or "--06--" in sample.name:
      assert runners[2]["phases"] == {PHASE_IDLE}
    # Zero exceptions / circuit breaker trips across all modes
    for mode_val in (0, 1, 2):
      assert runners[mode_val]["ov"]._circuit_open is False
      assert len(runners[mode_val]["ov"]._error_times) == 0

  assert total_frames >= 4000


def test_overtake_v2_and_boost_realtime_cpu_budget_1000_ticks():
  """Comma 4 lightweight hot-loop guard: 1,000 active ticks must stay well below 20 Hz frame budget."""
  import time

  clock, _, _, ov, boost = build_system(mode=1, boost_kph=10, kick=True)
  lead_slow = make_radar(lead_one=make_lead(status=True, dRel=40.0, vLead=75.0 * KPH_TO_MS))
  cm = make_carrot_man()
  md = make_model()
  left_side = make_side()
  right_side = make_side()

  t0 = time.perf_counter()
  for i in range(1000):
    clock.step(0.05)
    cs = make_carstate(clock, blinkerLamp=(DIR_LEFT if i % 10 < 5 else 0))
    ov.update(
      carstate=cs, modeldata=md, radarstate=lead_slow, carrot_man=cm,
      lateral_active=True, long_active=True, lane_change_state="off",
      left_side=left_side, right_side=right_side, enabled=True, kick_supported=True,
    )
    sm = make_sm(clock, cs=cs, cm=cm)
    carrot = SimpleNamespace(
      v_cruise=100.0 * KPH_TO_MS,
      xState="cruise",
      trafficState="off",
      soft_hold_active=False,
      prepare_control_active=False,
      user_stop_distance=-1.0,
    )
    boost.apply(sm, carrot, 100.0, 100.0, 100.0 * KPH_TO_MS)
  elapsed_ms = (time.perf_counter() - t0) * 1000.0
  avg_ms = elapsed_ms / 1000.0
  assert avg_ms < 2.0, f"OvertakeV2 + OvertakeBoost too slow: {avg_ms:.3f} ms/tick (budget < 2.0 ms)"


def test_apply_to_desire_helper_with_real_int_pycapnp_enums_full_lifecycle():
  """Repro 00000586: pycapnp int enums (TurnDirection.none==0, LaneChangeState==0..3) must work end-to-end."""
  class IntState:
    off = 0
    preLaneChange = 1
    laneChangeStarting = 2
    laneChangeFinishing = 3

  class IntDir:
    none = 0
    left = 1
    right = 2

  class IntTurn:
    none = 0
    turnLeft = 1
    turnRight = 2

  clock, _, _, ov, _ = build_system(mode=1, right_return=True, boost_kph=10, kick=True)
  dh = SimpleNamespace(
    lane_change_state=IntState.off, lane_change_direction=IntDir.none, maneuver_type="none",
    lane_change_ll_prob=1.0, left=make_side(), right=make_side(),
    carrot_lane_change_count=0, turn_direction=IntTurn.none, laneChangeNeedTorque=0,
    kick_supported=True, desireLog="",
  )
  md = make_model()
  cm = make_carrot_man()
  rs = make_radar(lead_one=make_lead(status=True, dRel=40.0, vLead=75.0 * KPH_TO_MS))

  # 1) Warm up >2.5 s with turn_direction=0 (int!) -> must enter PREBLINK_LEFT, NOT external_lc_busy
  sig = IntDir.none
  for _ in range(55):
    clock.step(0.05)
    sig = ov.apply_to_desire_helper(
      dh, make_carstate(clock), md, rs, cm,
      lateral_active=True, long_active=True, driver_st=0, physical_stalk_press=0,
      atc_enabled=False, driver_enabled=False, below_lane_change_speed=False,
      lane_change_state_cls=IntState, lane_change_dir_cls=IntDir,
    )
    if ov.state.phase == PHASE_PREBLINK_LEFT:
      break
  assert ov.state.phase == PHASE_PREBLINK_LEFT, f"Blocked by int enum bug: {dh.desireLog}"
  assert sig == IntDir.left

  # 2) Complete 1.8 s physical blinkerLamp preblink -> DesireHelper enters IntState.laneChangeStarting (2)
  for _ in range(42):
    clock.step(0.05)
    ov.apply_to_desire_helper(
      dh, make_carstate(clock, blinkerLamp=DIR_LEFT), md, rs, cm,
      lateral_active=True, long_active=True, driver_st=0, physical_stalk_press=0,
      atc_enabled=False, driver_enabled=False, below_lane_change_speed=False,
      lane_change_state_cls=IntState, lane_change_dir_cls=IntDir,
    )
    if dh.lane_change_state == IntState.laneChangeStarting:
      break
  assert dh.lane_change_state == IntState.laneChangeStarting
  assert dh.lane_change_direction == IntDir.left

  # 3) Next tick with dh.lane_change_state == 2 -> must transition to PHASE_CHANGING_LEFT
  clock.step(0.05)
  ov.apply_to_desire_helper(
    dh, make_carstate(clock, blinkerLamp=DIR_LEFT), md, rs, cm,
    lateral_active=True, long_active=True, driver_st=0, physical_stalk_press=0,
    atc_enabled=False, driver_enabled=False, below_lane_change_speed=False,
    lane_change_state_cls=IntState, lane_change_dir_cls=IntDir,
  )
  assert ov.state.phase == PHASE_CHANGING_LEFT

  # 4) Finishing (3) -> off (0) after crossing out from behind slow lead must transition cleanly to PHASE_OVERTAKING
  dh.lane_change_state = IntState.laneChangeFinishing
  clock.step(0.05)
  ov.apply_to_desire_helper(
    dh, make_carstate(clock, blinkerLamp=DIR_LEFT), make_model(y_left=-0.7, y_right=2.8), rs, cm,
    lateral_active=True, long_active=True, driver_st=0, physical_stalk_press=0,
    atc_enabled=False, driver_enabled=False, below_lane_change_speed=False,
    lane_change_state_cls=IntState, lane_change_dir_cls=IntDir,
  )
  assert ov.state.saw_finishing is True

  dh.lane_change_state = IntState.off
  dh.lane_change_direction = IntDir.none
  clock.step(0.05)
  ov.apply_to_desire_helper(
    dh, make_carstate(clock, blinkerLamp=0), md, make_radar(), cm,
    lateral_active=True, long_active=True, driver_st=0, physical_stalk_press=0,
    atc_enabled=False, driver_enabled=False, below_lane_change_speed=False,
    lane_change_state_cls=IntState, lane_change_dir_cls=IntDir,
  )
  assert ov.state.phase == PHASE_OVERTAKING

  # 5) Real active turn_direction == 1 (turnLeft) MUST yield as external_lc_busy
  dh.turn_direction = IntTurn.turnLeft
  clock.step(0.05)
  ov.apply_to_desire_helper(
    dh, make_carstate(clock), md, rs, cm,
    lateral_active=True, long_active=True, driver_st=0, physical_stalk_press=0,
    atc_enabled=False, driver_enabled=False, below_lane_change_speed=False,
    lane_change_state_cls=IntState, lane_change_dir_cls=IntDir,
  )
  assert ov.state.phase == PHASE_IDLE
  assert dh.desireLog == "OV2:IDLE:external_lc_busy"


def test_k8_rear_radar_saturation_24_8_24_4_hysteresis_and_real_approach():
  """Repro 00000586--11/--14 & 00000584--27: newly appearing 24.85..25.0m rear car MUST block (far_approaching);
  receding past 24.85m (receded_out) MUST allow; F22 MUST NOT latch from saturated 24.85..25.0m."""
  clock, _, _, ov, _ = build_system(mode=1, right_return=True, kick=True)
  md = make_model()
  cm = make_carrot_man()
  rs = make_radar(lead_one=make_lead(status=True, dRel=40.0, vLead=75.0 * KPH_TO_MS))
  ls, rside = make_side(), make_side()

  # 1) Newly appearing 24.9..25.0m in adjacent lane (lrlat=2.9m) -> far_approaching MUST block overtake!
  sat_seq = (25.0, 25.0, 24.9, 25.0, 24.9, 25.0)
  out = None
  for i in range(60):
    clock.step(0.05)
    out = ov.update(
      carstate=make_carstate(clock, leftRearLongDist=sat_seq[i % len(sat_seq)], leftRearLatDist=2.9),
      modeldata=md, radarstate=rs, carrot_man=cm,
      lateral_active=True, long_active=True, lane_change_state="off",
      left_side=ls, right_side=rside, enabled=True, kick_supported=True,
    )
  assert out.phase == PHASE_IDLE, f"Newly appearing 25.0m approaching rear car must block: {out}"
  assert ov.radar.left_rear.far_approaching is True
  assert ov.radar.left_rear.receded_out is False

  # 2) Vehicle receding out past 24.85m (18.5 -> 20.5 -> 22.5 -> 24.4 -> 25.0m) -> receded_out MUST allow!
  for d in (18.5, 20.0, 21.5, 23.0, 24.4):
    clock.step(0.05)
    ov.update(
      carstate=make_carstate(clock, leftRearLongDist=d, leftRearLatDist=2.9),
      modeldata=md, radarstate=rs, carrot_man=cm,
      lateral_active=True, long_active=True, lane_change_state="off",
      left_side=ls, right_side=rside, enabled=True, kick_supported=True,
    )
  for i in range(60):
    clock.step(0.05)
    out = ov.update(
      carstate=make_carstate(clock, leftRearLongDist=25.0, leftRearLatDist=2.9),
      modeldata=md, radarstate=rs, carrot_man=cm,
      lateral_active=True, long_active=True, lane_change_state="off",
      left_side=ls, right_side=rside, enabled=True, kick_supported=True,
    )
    if out.phase == PHASE_PREBLINK_LEFT:
      break
  assert ov.radar.left_rear.receded_out is True
  assert out.phase == PHASE_PREBLINK_LEFT, f"Receded-out 25.0m car should allow overtake: {out}"

  # 3) Real approaching car leaving saturation (00000584--27: 25.0 -> 24.7 -> 24.4 -> 24.0 -> 23.6 m) MUST cancel & reset clear timer!
  for d in (25.0, 24.7, 24.4, 24.0, 23.6):
    clock.step(0.05)
    out = ov.update(
      carstate=make_carstate(clock, leftRearLongDist=d, leftRearLatDist=2.9, blinkerLamp=DIR_LEFT),
      modeldata=md, radarstate=rs, carrot_man=cm,
      lateral_active=True, long_active=True, lane_change_state="off",
      left_side=ls, right_side=rside, enabled=True, kick_supported=True,
    )
  assert ov.radar.left_rear.saturated is False
  assert ov.radar.left_side_clear_s == 0.0
  assert out.phase == PHASE_IDLE

  # 4) F22 pass-confirm must NOT latch seen_target_right from saturated 24.85..25.0 m
  ov.state.phase = PHASE_OVERTAKING
  ov.state.return_pending = True
  ov.state.seen_target_right = False
  ov.state.passed_confirmed = False
  ov.state.overtake_complete_mono = clock.now
  ov.state.return_pending_mono = clock.now
  for d in (25.0, 24.9, 24.85, 24.9, 25.0):
    clock.step(0.05)
    ov.update(
      carstate=make_carstate(clock, rightRearLongDist=d),
      modeldata=md, radarstate=make_radar(), carrot_man=cm,
      lateral_active=True, long_active=True, lane_change_state="off",
      left_side=ls, right_side=rside, enabled=True, kick_supported=True,
    )
  assert ov.state.seen_target_right is False


def test_desire_log_refreshes_ov2_and_clears_stale_alc_while_preserving_active_and_trailer():
  """Repro 00000586: stale 'right:ALC=False, ' & previous 'OV2:' refresh live when driver/ATC idle; trailer/active/F16 preserved."""
  class IntState:
    off = 0
    preLaneChange = 1
    laneChangeStarting = 2
    laneChangeFinishing = 3

  class IntDir:
    none = 0
    left = 1
    right = 2

  clock, _, _, ov, _ = build_system(mode=2, kick=True)
  dh = SimpleNamespace(
    lane_change_state=IntState.off, lane_change_direction=IntDir.none, maneuver_type="none",
    lane_change_ll_prob=1.0, left=make_side(), right=make_side(),
    carrot_lane_change_count=0, turn_direction=0, laneChangeNeedTorque=0,
    kick_supported=True, desireLog="right:ALC=False, ",
  )
  # 1) Driver blinker active -> preserve DesireHelper's active ALC log
  ov.apply_to_desire_helper(
    dh, make_carstate(clock), make_model(), make_radar(), make_carrot_man(),
    lateral_active=True, long_active=True, driver_st=2, physical_stalk_press=0,
    atc_enabled=False, driver_enabled=True, below_lane_change_speed=False,
    lane_change_state_cls=IntState, lane_change_dir_cls=IntDir,
  )
  assert dh.desireLog == "right:ALC=False, "

  # 2) Driver blinker OFF -> stale ALC string is replaced with live OV2:<phase>:<reason>
  clock.step(0.05)
  ov.apply_to_desire_helper(
    dh, make_carstate(clock), make_model(), make_radar(), make_carrot_man(),
    lateral_active=True, long_active=True, driver_st=0, physical_stalk_press=0,
    atc_enabled=False, driver_enabled=False, below_lane_change_speed=False,
    lane_change_state_cls=IntState, lane_change_dir_cls=IntDir,
  )
  assert dh.desireLog.startswith("OV2:IDLE:")
  first_ov_log = dh.desireLog

  # 3) Next tick with different reason (sensors_valid=False) -> OV2 log refreshes live!
  clock.step(0.05)
  ov.apply_to_desire_helper(
    dh, make_carstate(clock), make_model(), make_radar(), make_carrot_man(),
    lateral_active=True, long_active=True, driver_st=0, physical_stalk_press=0,
    atc_enabled=False, driver_enabled=False, below_lane_change_speed=False,
    sensors_valid=False, lane_change_state_cls=IntState, lane_change_dir_cls=IntDir,
  )
  assert dh.desireLog == "OV2:IDLE:sensors_stale"
  assert dh.desireLog != first_ov_log

  # 4) Trailer warning preserved
  dh.desireLog = "TRAILER:MANEUVER_BLOCKED"
  clock.step(0.05)
  ov.apply_to_desire_helper(
    dh, make_carstate(clock), make_model(), make_radar(), make_carrot_man(),
    lateral_active=True, long_active=True, driver_st=0, physical_stalk_press=0,
    atc_enabled=False, driver_enabled=False, below_lane_change_speed=False,
    lane_change_state_cls=IntState, lane_change_dir_cls=IntDir,
  )
  assert dh.desireLog == "TRAILER:MANEUVER_BLOCKED"


def test_real_k8_00000586_14_apply_to_desire_helper_int_enum_triggers_preblink():
  """Replay real 00000586--14 via apply_to_desire_helper with real int enums: Mode 2 enters PREBLINK_LEFT, Mode 0 F16 untouched."""
  import os
  from pathlib import Path

  repo = Path(__file__).resolve().parents[1]
  sample = repo / "logs" / "samples" / "00000586--c57cfe9f86--14--overtake_cand_lr25_manual--rlog.zst"
  if not sample.is_file():
    pytest.skip("00000586--14 sample rlog not present")
  try:
    import capnp
    import zstandard
  except ImportError:
    pytest.skip("pycapnp/zstandard required")

  prev_cwd = os.getcwd()
  try:
    os.chdir(str(repo))
    log_capnp = capnp.load(
      "openpilot/cereal/log.capnp",
      imports=["openpilot/cereal", "openpilot", ".", "openpilot/cereal/include", "opendbc_repo", "opendbc_repo/opendbc/car"],
    )
  finally:
    os.chdir(prev_cwd)

  class IntState:
    off = 0
    preLaneChange = 1
    laneChangeStarting = 2
    laneChangeFinishing = 3

  class IntDir:
    none = 0
    left = 1
    right = 2

  lc_str_to_int = {"off": 0, "preLaneChange": 1, "laneChangeStarting": 2, "laneChangeFinishing": 3}

  chunks = []
  with open(sample, "rb") as f:
    reader = zstandard.ZstdDecompressor().stream_reader(f, read_across_frames=True)
    while True:
      buf = reader.read(1 << 20)
      if not buf:
        break
      chunks.append(buf)
  raw = b"".join(chunks)

  evts = []
  try:
    it = log_capnp.Event.read_multiple_bytes(raw, traversal_limit_in_words=2**63 - 1)
  except (TypeError, OverflowError):
    it = log_capnp.Event.read_multiple_bytes(raw)
  for ev in it:
    try:
      w = ev.which()
    except Exception:
      continue
    if w in ("carState", "modelV2", "radarState", "carrotMan", "carControl", "selfdriveState"):
      evts.append((int(ev.logMonoTime), w, ev))
  evts.sort(key=lambda x: x[0])

  clock_box = [0.0, 0]
  p2 = FakeParams({"OvertakeV2Mode": 2, "OvertakeV2RightReturn": 1, "OvertakeV2BoostKph": 14,
                   "OvertakeV2BlockLane1": 0, "AutoBlinkerControl": 2, "CanfdBlinkerKick": 1})
  ov2 = OvertakeV2(params=p2, params_memory=FakeParams(), clock=lambda: clock_box[0], boottime_ns_fn=lambda: clock_box[1])
  dh2 = SimpleNamespace(
    lane_change_state=IntState.off, lane_change_direction=IntDir.none, maneuver_type="none",
    lane_change_ll_prob=1.0, left=make_side(), right=make_side(),
    carrot_lane_change_count=0, turn_direction=0, laneChangeNeedTorque=0,
    kick_supported=True, desireLog="right:ALC=False, ",
  )

  latest = {}
  preblink_seen = False
  ov_logs_seen = 0
  for mono_ns, w, ev in evts:
    clock_box[0] = mono_ns * 1e-9
    clock_box[1] = mono_ns
    latest[w] = getattr(ev, w)
    if w == "modelV2" and all(k in latest for k in ("carState", "radarState", "carrotMan", "carControl", "selfdriveState")):
      cs, md, rs, cm, cc, ss = latest["carState"], latest["modelV2"], latest["radarState"], latest["carrotMan"], latest["carControl"], latest["selfdriveState"]
      dh2.lane_change_state = lc_str_to_int.get(str(md.meta.laneChangeState), 0)
      dh2.left = make_side(
        lane_width=float(getattr(md.meta, "laneWidthLeft", 3.3) or 3.3),
        dist_to_edge=float(getattr(md.meta, "distanceToRoadEdgeLeft", 4.5) or 4.5),
        available=bool(getattr(md.meta, "laneChangeAvailableLeft", True)),
      )
      dh2.right = make_side(
        lane_width=float(getattr(md.meta, "laneWidthRight", 3.3) or 3.3),
        dist_to_edge=float(getattr(md.meta, "distanceToRoadEdgeRight", 4.5) or 4.5),
        available=bool(getattr(md.meta, "laneChangeAvailableRight", True)),
      )
      dst = 1 if cs.leftBlinker else (2 if cs.rightBlinker else 0)
      sig = ov2.apply_to_desire_helper(
        dh2, cs, md, rs, cm,
        lateral_active=bool(cc.latActive), long_active=bool(cc.longActive),
        driver_st=dst, physical_stalk_press=0, atc_enabled=False,
        driver_enabled=(dst != 0), below_lane_change_speed=(cs.vEgo < 30.0 * KPH_TO_MS),
        sensors_valid=True, lane_change_state_cls=IntState, lane_change_dir_cls=IntDir,
      )
      if dh2.desireLog.startswith("OV2:"):
        ov_logs_seen += 1
      if ov2.state.phase == PHASE_PREBLINK_LEFT and sig == IntDir.left:
        preblink_seen = True

  assert preblink_seen is True, "Mode 2 must enter PREBLINK_LEFT on real 00000586--14 slow-lead window"
  assert ov_logs_seen >= 500, f"desireLog must refresh live OV2 status (got {ov_logs_seen})"


def test_handoff_50ms_gas_pressed_preserves_blinker_and_abort_while_keeping_boost_off():
  """Audit Blocker #1: gasPressed on the 50 ms PREBLINK->laneChangeStarting handoff must NOT drop blinker or abort supervision,
  must keep boost OFF even if center is unreliable, and must still cancel immediately if DesireHelper stayed in 'off'."""
  clock, _, _, ov, _ = build_system(mode=1, right_return=True, boost_kph=12, kick=True)
  md = make_model()
  cm = make_carrot_man()
  rs = make_radar(lead_one=make_lead(status=True, dRel=40.0, vLead=75.0 * KPH_TO_MS))
  ls, rside = make_side(), make_side()

  # Warm up to PREBLINK_LEFT and advance through 2.0 s preblink until final_start_gate emits request_start_dir=DIR_LEFT
  out = warm_up_ready(clock, ov, duration_s=3.0, kick_supported=True)
  assert out.phase == PHASE_PREBLINK_LEFT
  for i in range(50):
    clock.step(0.05)
    lamp = DIR_LEFT if (i % 10) < 5 else DIR_NONE
    out = ov.update(
      carstate=make_carstate(clock, blinkerLamp=lamp), modeldata=md, radarstate=rs, carrot_man=cm,
      lateral_active=True, long_active=True, lane_change_state="off",
      left_side=ls, right_side=rside, enabled=True, kick_supported=True,
    )
    if out.request_start_dir == DIR_LEFT:
      break
  assert out.request_start_dir == DIR_LEFT
  assert ov.preblink.start_requested_mono > 0.0

  # Case A: Next tick (50 ms handoff) DesireHelper IS in laneChangeStarting AND driver presses gas (with unreliable center -> immediate crossed=True)
  clock.step(0.05)
  out_handoff = ov.update(
    carstate=make_carstate(clock, gasPressed=True, blinkerLamp=DIR_LEFT),
    modeldata=make_model(y_left=-1.75, y_right=1.75),
    radarstate=rs, carrot_man=cm,
    lateral_active=True, long_active=True, lane_change_state="laneChangeStarting",
    left_side=ls, right_side=rside, enabled=True, kick_supported=True,
  )
  assert out_handoff.phase == PHASE_CHANGING_LEFT, f"50ms handoff gasPressed must promote to CHANGING_LEFT: {out_handoff}"
  assert out_handoff.auto_turn_signal_dir == DIR_LEFT, "External blinker must stay lit during active lane change"
  assert out_handoff.boost_state == SIGNAL_STATE_OFF, "Boost must stay OFF while gasPressed=True"

  # Safety abort supervision must still be alive on the very next tick (e.g. leftBlindspot -> immediate safe abort before crossing!)
  clock.step(0.05)
  out_abort = ov.update(
    carstate=make_carstate(clock, gasPressed=True, leftBlindspot=True, blinkerLamp=DIR_LEFT),
    modeldata=make_model(y_left=-1.75, y_right=1.75),
    radarstate=rs, carrot_man=cm,
    lateral_active=True, long_active=True, lane_change_state="laneChangeStarting",
    left_side=ls, right_side=rside, enabled=True, kick_supported=True,
  )
  assert out_abort.abort_lane_change is True, f"Abort supervision lost after 50ms handoff gasPressed: {out_abort}"

  # Case B: Same 50 ms handoff with gasPressed=True while DesireHelper is STILL 'off' (did NOT start LC) -> must cancel preblink!
  clock2, _, _, ov2, _ = build_system(mode=1, right_return=True, boost_kph=12, kick=True)
  out2 = warm_up_ready(clock2, ov2, duration_s=3.0, kick_supported=True)
  assert out2.phase == PHASE_PREBLINK_LEFT
  for i in range(50):
    clock2.step(0.05)
    lamp = DIR_LEFT if (i % 10) < 5 else DIR_NONE
    out2 = ov2.update(
      carstate=make_carstate(clock2, blinkerLamp=lamp), modeldata=md, radarstate=rs, carrot_man=cm,
      lateral_active=True, long_active=True, lane_change_state="off",
      left_side=ls, right_side=rside, enabled=True, kick_supported=True,
    )
    if out2.request_start_dir == DIR_LEFT:
      break
  assert out2.request_start_dir == DIR_LEFT
  clock2.step(0.05)
  out2_cancel = ov2.update(
    carstate=make_carstate(clock2, gasPressed=True, blinkerLamp=DIR_LEFT),
    modeldata=md, radarstate=rs, carrot_man=cm,
    lateral_active=True, long_active=True, lane_change_state="off",
    left_side=ls, right_side=rside, enabled=True, kick_supported=True,
  )
  assert out2_cancel.phase == PHASE_IDLE
  assert out2_cancel.request_start_dir == DIR_NONE

  # Case C: Handoff with unreliable center (crossed_boundary=True immediately) + gasPressed=True -> boost MUST stay OFF!
  clock3, _, _, ov3, _ = build_system(mode=1, right_return=True, boost_kph=12, kick=True)
  out3 = warm_up_ready(clock3, ov3, duration_s=3.0, kick_supported=True)
  for i in range(50):
    clock3.step(0.05)
    lamp = DIR_LEFT if (i % 10) < 5 else DIR_NONE
    out3 = ov3.update(
      carstate=make_carstate(clock3, blinkerLamp=lamp), modeldata=md, radarstate=rs, carrot_man=cm,
      lateral_active=True, long_active=True, lane_change_state="off",
      left_side=ls, right_side=rside, enabled=True, kick_supported=True,
    )
    if out3.request_start_dir == DIR_LEFT:
      break
  clock3.step(0.05)
  out3_unrel = ov3.update(
    carstate=make_carstate(clock3, gasPressed=True, blinkerLamp=DIR_LEFT),
    modeldata=make_model(probs=(0.0, 0.05, 0.05, 0.0)),
    radarstate=rs, carrot_man=cm,
    lateral_active=True, long_active=True, lane_change_state="laneChangeStarting",
    left_side=ls, right_side=rside, enabled=True, kick_supported=True,
  )
  assert out3_unrel.phase == PHASE_CHANGING_LEFT
  assert ov3.state.crossed_boundary is True
  assert out3_unrel.boost_state == SIGNAL_STATE_OFF


def test_external_lc_busy_discards_return_pending_zero_orphan_flags():
  """Audit Minor #1: yielding to external_lc_busy during PHASE_OVERTAKING must discard return_pending (zero orphan flags)."""
  clock, _, _, ov, _ = build_system(mode=1, right_return=True, boost_kph=10, kick=True)
  enter_overtaking_phase(clock, ov, kick_supported=True)
  assert ov.state.phase == PHASE_OVERTAKING
  assert ov.state.return_pending is True

  clock.step(0.05)
  out = ov.update(
    carstate=make_carstate(clock),
    modeldata=make_model(),
    radarstate=make_radar(),
    carrot_man=make_carrot_man(),
    lateral_active=True, long_active=True, lane_change_state="laneChangeStarting",
    left_side=make_side(), right_side=make_side(),
    external_lc_busy=True, kick_supported=True,
  )
  assert out.phase == PHASE_IDLE
  assert out.reason == "external_lc_busy"
  assert out.abort_lane_change is False
  assert ov.state.return_pending is False


def test_adjacent_multi_tracks_side_by_side_and_abort_front_guard():
  """Repro log 32/09: leadsLeft 2.8m@123kph, dRel=-0.1m side-by-side, leadsCutIn, OnnxBSD, tbtRightRearBlocked, and abort front check."""
  clock, _, _, ov, _ = build_system(mode=1, right_return=True, kick=True)
  md = make_model()
  cm = make_carrot_man()
  ls, rside = make_side(), make_side()
  lead1 = make_lead(status=True, dRel=40.0, vLead=75.0 * KPH_TO_MS)

  # 1) Fast passer in leadsLeft (dRel=2.8m, v=123.7 kph, dPath=3.4m) while leadLeft is empty -> MUST block!
  rs_passer = make_radar(
    lead_one=lead1,
    leads_left=[make_lead(status=True, dRel=2.8, vLead=123.7 * KPH_TO_MS, vRel=39.6 * KPH_TO_MS, dPath=3.4, radarTrackId=1789)],
  )
  out = None
  for _ in range(60):
    clock.step(0.05)
    out = ov.update(
      carstate=make_carstate(clock), modeldata=md, radarstate=rs_passer, carrot_man=cm,
      lateral_active=True, long_active=True, lane_change_state="off",
      left_side=ls, right_side=rside, enabled=True, kick_supported=True,
    )
  assert out.phase == PHASE_IDLE
  assert "target_front_unsafe" in out.reason

  # 2) Side-by-side dRel=-0.1m on leadLeft -> MUST block (old code returned True for dRel <= 0)!
  rs_sbs = make_radar(
    lead_one=lead1,
    lead_left=make_lead(status=True, dRel=-0.1, vLead=98.0 * KPH_TO_MS, vRel=-0.5, dPath=3.5, radarTrackId=1792),
  )
  clock.step(0.05)
  out_sbs = ov.update(
    carstate=make_carstate(clock), modeldata=md, radarstate=rs_sbs, carrot_man=cm,
    lateral_active=True, long_active=True, lane_change_state="off",
    left_side=ls, right_side=rside, enabled=True, kick_supported=True,
  )
  assert out_sbs.phase == PHASE_IDLE
  assert "target_front_unsafe" in out_sbs.reason

  # 3) leftBlindspotOnnx -> MUST block side clear timer & entry!
  clock.step(0.05)
  out_onnx = ov.update(
    carstate=make_carstate(clock, leftBlindspotOnnx=True), modeldata=md, radarstate=make_radar(lead_one=lead1), carrot_man=cm,
    lateral_active=True, long_active=True, lane_change_state="off",
    left_side=ls, right_side=rside, enabled=True, kick_supported=True,
  )
  assert out_onnx.phase == PHASE_IDLE
  assert ov.radar.left_side_clear_s == 0.0

  # 4) During CHANGING_LEFT (before boundary cross, <= 1.0 s), a close vehicle appearing in leadsLeft at 12 m MUST abort!
  clock2, _, _, ov2, _ = build_system(mode=1, right_return=True, kick=True)
  warm_up_ready(clock2, ov2, duration_s=3.0, kick_supported=True)
  rs_clean = make_radar(lead_one=lead1)
  for i in range(50):
    clock2.step(0.05)
    lamp = DIR_LEFT if (i % 10) < 5 else DIR_NONE
    o = ov2.update(
      carstate=make_carstate(clock2, blinkerLamp=lamp), modeldata=md, radarstate=rs_clean, carrot_man=cm,
      lateral_active=True, long_active=True, lane_change_state="off",
      left_side=ls, right_side=rside, enabled=True, kick_supported=True,
    )
    if o.request_start_dir == DIR_LEFT:
      break
  clock2.step(0.05)
  o_start = ov2.update(
    carstate=make_carstate(clock2, blinkerLamp=DIR_LEFT), modeldata=md, radarstate=rs_clean, carrot_man=cm,
    lateral_active=True, long_active=True, lane_change_state="laneChangeStarting",
    left_side=ls, right_side=rside, enabled=True, kick_supported=True,
  )
  assert o_start.phase == PHASE_CHANGING_LEFT
  assert ov2.state.crossed_boundary is False

  rs_sudden = make_radar(
    lead_one=lead1,
    leads_left=[make_lead(status=True, dRel=12.0, vLead=80.0 * KPH_TO_MS, vRel=-5.5, dPath=3.2, radarTrackId=99)],
  )
  clock2.step(0.05)
  o_abort = ov2.update(
    carstate=make_carstate(clock2, blinkerLamp=DIR_LEFT), modeldata=md, radarstate=rs_sudden, carrot_man=cm,
    lateral_active=True, long_active=True, lane_change_state="laneChangeStarting",
    left_side=ls, right_side=rside, enabled=True, kick_supported=True,
  )
  assert o_abort.abort_lane_change is True
  assert "abort_adj_track" in o_abort.reason

  # 5) tbtRightRearBlocked=True -> MUST block right_side_clear_s!
  clock2.step(0.05)
  ov2.update(
    carstate=make_carstate(clock2, tbtRearInputsAvailable=True, tbtRightRearBlocked=True),
    modeldata=md, radarstate=make_radar(), carrot_man=cm,
    lateral_active=True, long_active=True, lane_change_state="off",
    left_side=ls, right_side=rside, enabled=True, kick_supported=True,
  )
  assert ov2.radar.right_side_clear_s == 0.0


def test_rear_ols_ttc_and_far_lane_lateral_filter():
  """OLS rear TTC blocks fast-closing car < 24.85m (5.5s @ >=95kph) and ignores far-lane lateral > 4.6m."""
  clock, _, _, ov, _ = build_system(mode=1, right_return=True, kick=True)
  md = make_model()
  cm = make_carrot_man()
  rs = make_radar(lead_one=make_lead(status=True, dRel=40.0, vLead=75.0 * KPH_TO_MS))
  ls, rside = make_side(), make_side()

  # 1) Far lane (lrlat=5.2m > 4.6m) at 25.0m must NOT trigger far_approaching false block
  for _ in range(60):
    clock.step(0.05)
    out = ov.update(
      carstate=make_carstate(clock, leftRearLongDist=25.0, leftRearLatDist=5.2),
      modeldata=md, radarstate=rs, carrot_man=cm,
      lateral_active=True, long_active=True, lane_change_state="off",
      left_side=ls, right_side=rside, enabled=True, kick_supported=True,
    )
    if out.phase == PHASE_PREBLINK_LEFT:
      break
  assert out.phase == PHASE_PREBLINK_LEFT

  # 2) Adjacent lane (lrlat=2.9m) fast-closing from 24.4m at -5 m/s (TTC ~4.4s < 5.5s @ 100kph) MUST block via OLS TTC!
  clock2, _, _, ov2, _ = build_system(mode=1, right_return=True, kick=True)
  d = 24.4
  for _ in range(10):
    clock2.step(0.05)
    ov2.update(
      carstate=make_carstate(clock2, vEgo=100.0 * KPH_TO_MS, leftRearLongDist=d, leftRearLatDist=2.9),
      modeldata=md, radarstate=rs, carrot_man=cm,
      lateral_active=True, long_active=True, lane_change_state="off",
      left_side=ls, right_side=rside, enabled=True, kick_supported=True,
    )
    d -= 0.25  # -5.0 m/s
  assert ov2.radar.left_rear.ttc_closing is True
  assert ov2.radar.left_rear.ttc_hold_s > 0.0
  assert ov2.radar.left_side_clear_s == 0.0


def test_f22_rejects_distant_trailing_rr_and_checks_rf_ahead():
  """Repro log 32 t=35.2s: trailing rr=15.8m while target rf=6.4m is still ahead MUST NOT confirm F22;
  actual pass (rf -> 0, rr=0.1..5.6m + rightBlindspotOem -> clear 2.6s) MUST confirm F22."""
  clock, _, _, ov, _ = build_system(mode=1, right_return=True, kick=True)
  enter_overtaking_phase(clock, ov, kick_supported=True)
  md = make_model()
  cm = make_carrot_man()
  ls, rside = make_side(), make_side()

  # Step 1: Another trailing car at rr=15.8m while overtaken target is still ahead at rf=6.4m (leadRight dropped)
  for _ in range(10):
    clock.step(0.05)
    ov.update(
      carstate=make_carstate(clock, rightLongDist=6.4, rightRearLongDist=15.8, rightBlindspotOem=False),
      modeldata=md, radarstate=make_radar(), carrot_man=cm,
      lateral_active=True, long_active=True, lane_change_state="off",
      left_side=ls, right_side=rside, enabled=True, kick_supported=True,
    )
  # Even if rr clears later while rf is still ahead (18m), passed_confirmed must stay False!
  for _ in range(60):
    clock.step(0.05)
    ov.update(
      carstate=make_carstate(clock, rightLongDist=18.0, rightRearLongDist=0.0, rightBlindspotOem=False),
      modeldata=md, radarstate=make_radar(), carrot_man=cm,
      lateral_active=True, long_active=True, lane_change_state="off",
      left_side=ls, right_side=rside, enabled=True, kick_supported=True,
    )
  assert ov.state.passed_confirmed is False

  # Step 2: Only distant trailing rr=15.8m (no rf, no OEM BSD) must NOT latch seen_target_right!
  ov.state.seen_target_right = False
  for _ in range(10):
    clock.step(0.05)
    ov.update(
      carstate=make_carstate(clock, rightLongDist=0.0, rightRearLongDist=15.8, rightBlindspotOem=False),
      modeldata=md, radarstate=make_radar(), carrot_man=cm,
      lateral_active=True, long_active=True, lane_change_state="off",
      left_side=ls, right_side=rside, enabled=True, kick_supported=True,
    )
  assert ov.state.seen_target_right is False

  # Step 3: Actual K8 pass sequence (rf 6.4->1.6->0.0, then rr=0.1..5.6m + rightBlindspotOem=True, then clear 2.6s)
  for rf_d in (6.4, 4.1, 2.6, 1.6):
    clock.step(0.05)
    ov.update(
      carstate=make_carstate(clock, rightLongDist=rf_d, rightRearLongDist=0.0, rightBlindspotOem=False),
      modeldata=md, radarstate=make_radar(), carrot_man=cm,
      lateral_active=True, long_active=True, lane_change_state="off",
      left_side=ls, right_side=rside, enabled=True, kick_supported=True,
    )
  for rr_d in (0.1, 1.5, 3.2, 5.6):
    clock.step(0.05)
    ov.update(
      carstate=make_carstate(clock, rightLongDist=0.0, rightRearLongDist=rr_d, rightBlindspotOem=True),
      modeldata=md, radarstate=make_radar(), carrot_man=cm,
      lateral_active=True, long_active=True, lane_change_state="off",
      left_side=ls, right_side=rside, enabled=True, kick_supported=True,
    )
  assert ov.state.seen_target_right is True
  for _ in range(55):
    clock.step(0.05)
    ov.update(
      carstate=make_carstate(clock, rightLongDist=0.0, rightRearLongDist=0.0, rightBlindspotOem=False),
      modeldata=md, radarstate=make_radar(), carrot_man=cm,
      lateral_active=True, long_active=True, lane_change_state="off",
      left_side=ls, right_side=rside, enabled=True, kick_supported=True,
    )
  assert ov.state.passed_confirmed is True


def test_preemptive_radar_track_id_md_stale_and_gas_cross_boost_guard():
  """Preemptive 55..95m requires radar=True & trackId>=0; trackId flip resets lead_slow_s;
  frozen mdMonoTime>0.30s fails closed; gasPressed on boundary cross / lc_complete never starts boost."""
  clock, _, _, ov, _ = build_system(mode=1, right_return=True, boost_kph=12, kick=True)
  md = make_model()
  cm = make_carrot_man()
  ls, rside = make_side(), make_side()

  # 1) Vision-only preemptive lead at 75m (radar=False) MUST be rejected!
  rs_vis = make_radar(lead_one=make_lead(status=True, dRel=75.0, vLead=75.0 * KPH_TO_MS, radar=False, radarTrackId=-1))
  out = None
  for _ in range(60):
    clock.step(0.05)
    out = ov.update(
      carstate=make_carstate(clock), modeldata=md, radarstate=rs_vis, carrot_man=cm,
      lateral_active=True, long_active=True, lane_change_state="off",
      left_side=ls, right_side=rside, enabled=True, kick_supported=True,
    )
  assert out.phase == PHASE_IDLE
  assert out.reason == "preempt_vision_only_lead"

  # 2) radarTrackId flip resets lead_slow_s so a brand-new lead cannot inherit the old car's slow timer!
  rs_id1 = make_radar(lead_one=make_lead(status=True, dRel=40.0, vLead=75.0 * KPH_TO_MS, radar=True, radarTrackId=10))
  for _ in range(40):
    clock.step(0.05)
    ov.update(
      carstate=make_carstate(clock), modeldata=md, radarstate=rs_id1, carrot_man=cm,
      lateral_active=True, long_active=True, lane_change_state="off",
      left_side=ls, right_side=rside, enabled=True, kick_supported=True,
    )
  assert ov.radar.lead_slow_s >= 1.5
  rs_id2 = make_radar(lead_one=make_lead(status=True, dRel=40.0, vLead=75.0 * KPH_TO_MS, radar=True, radarTrackId=20))
  clock.step(0.05)
  ov.update(
    carstate=make_carstate(clock), modeldata=md, radarstate=rs_id2, carrot_man=cm,
    lateral_active=True, long_active=True, lane_change_state="off",
    left_side=ls, right_side=rside, enabled=True, kick_supported=True,
  )
  assert ov.radar.lead_slow_s <= 0.1

  # 3) Frozen radarState.mdMonoTime (> 0.30 s without advancing) MUST set sensors_healthy=False!
  fixed_md_ns = 10_000_000_000
  rs_frozen = make_radar(lead_one=make_lead(status=True, dRel=40.0, vLead=75.0 * KPH_TO_MS), md_mono_time=fixed_md_ns)
  for _ in range(10):
    clock.step(0.05)
    ov.update(
      carstate=make_carstate(clock), modeldata=md, radarstate=rs_frozen, carrot_man=cm,
      lateral_active=True, long_active=True, lane_change_state="off",
      left_side=ls, right_side=rside, enabled=True, kick_supported=True,
    )
  assert ov.radar.sensors_healthy is False

  # 4) gasPressed=True on boundary-crossing tick inside CHANGING_LEFT must NOT start boost!
  clock2, _, _, ov2, _ = build_system(mode=1, right_return=True, boost_kph=12, kick=True)
  rs_ok = make_radar(lead_one=make_lead(status=True, dRel=40.0, vLead=75.0 * KPH_TO_MS))
  warm_up_ready(clock2, ov2, duration_s=3.0, kick_supported=True)
  for i in range(50):
    clock2.step(0.05)
    lamp = DIR_LEFT if (i % 10) < 5 else DIR_NONE
    o = ov2.update(
      carstate=make_carstate(clock2, blinkerLamp=lamp), modeldata=md, radarstate=rs_ok, carrot_man=cm,
      lateral_active=True, long_active=True, lane_change_state="off",
      left_side=ls, right_side=rside, enabled=True, kick_supported=True,
    )
    if o.request_start_dir == DIR_LEFT:
      break
  clock2.step(0.05)
  o_ch = ov2.update(
    carstate=make_carstate(clock2, blinkerLamp=DIR_LEFT), modeldata=md, radarstate=rs_ok, carrot_man=cm,
    lateral_active=True, long_active=True, lane_change_state="laneChangeStarting",
    left_side=ls, right_side=rside, enabled=True, kick_supported=True,
  )
  assert o_ch.phase == PHASE_CHANGING_LEFT and ov2.state.crossed_boundary is False

  # Now cross boundary while driver holds gasPressed=True -> boost MUST stay OFF!
  clock2.step(0.05)
  o_cross = ov2.update(
    carstate=make_carstate(clock2, gasPressed=True, blinkerLamp=DIR_LEFT),
    modeldata=make_model(y_left=-0.25, y_right=3.25),
    radarstate=rs_ok, carrot_man=cm,
    lateral_active=True, long_active=True, lane_change_state="laneChangeFinishing",
    left_side=ls, right_side=rside, enabled=True, kick_supported=True,
  )
  assert ov2.state.crossed_boundary is True
  assert o_cross.boost_state == SIGNAL_STATE_OFF

  # Complete LC while still gasPressed=True -> boost MUST still stay OFF!
  clock2.step(0.05)
  o_done = ov2.update(
    carstate=make_carstate(clock2, gasPressed=True),
    modeldata=md, radarstate=rs_ok, carrot_man=cm,
    lateral_active=True, long_active=True, lane_change_state="off",
    left_side=ls, right_side=rside, enabled=True, kick_supported=True,
  )
  assert o_done.phase == PHASE_OVERTAKING
  assert o_done.boost_state == SIGNAL_STATE_OFF


def test_audit_blocker1_rear_jitter_24_9_24_8_24_9_never_clears_far_approaching():
  """Audit Blocker 1: 0.1m jitter (24.9->24.8->24.9m) MUST keep saturated=True & far_approaching=True;
  single-tick dip to 24.3m and immediate bounce to 24.9m (zero recession gain) MUST NOT latch receded_out."""
  clock, _, _, ov, _ = build_system(mode=1, right_return=True, kick=True)
  md = make_model()
  cm = make_carrot_man()
  rs = make_radar(lead_one=make_lead(status=True, dRel=40.0, vLead=75.0 * KPH_TO_MS))
  ls, rside = make_side(), make_side()

  # 1) 24.9 -> 24.8 -> 24.9 m jitter (exact auditor repro) MUST stay saturated & blocked!
  for d in (24.9, 24.8, 24.9, 24.8, 24.9, 24.5, 24.9):
    clock.step(0.05)
    ov.update(
      carstate=make_carstate(clock, leftRearLongDist=d, leftRearLatDist=2.9),
      modeldata=md, radarstate=rs, carrot_man=cm,
      lateral_active=True, long_active=True, lane_change_state="off",
      left_side=ls, right_side=rside, enabled=True, kick_supported=True,
    )
    assert ov.radar.left_rear.saturated is True, f"24.8/24.5 jitter dropped saturation at d={d}"
    assert ov.radar.left_rear.far_approaching is True
    assert ov.radar.left_rear.receded_out is False
    assert ov.radar.left_side_clear_s == 0.0

  # Continue holding 24.9m for 2.5 s -> MUST remain blocked (never clear!)
  for _ in range(50):
    clock.step(0.05)
    out = ov.update(
      carstate=make_carstate(clock, leftRearLongDist=24.9, leftRearLatDist=2.9),
      modeldata=md, radarstate=rs, carrot_man=cm,
      lateral_active=True, long_active=True, lane_change_state="off",
      left_side=ls, right_side=rside, enabled=True, kick_supported=True,
    )
  assert out.phase == PHASE_IDLE
  assert ov.radar.left_side_clear_s == 0.0

  # 2) Single-tick dip below sat_exit_m (24.3 m) then bounce back to 24.9 m without >= +0.3 m recession gain -> STILL far_approaching!
  for d in (24.3, 24.9, 24.9):
    clock.step(0.05)
    ov.update(
      carstate=make_carstate(clock, leftRearLongDist=d, leftRearLatDist=2.9),
      modeldata=md, radarstate=rs, carrot_man=cm,
      lateral_active=True, long_active=True, lane_change_state="off",
      left_side=ls, right_side=rside, enabled=True, kick_supported=True,
    )
  assert ov.radar.left_rear.receded_out is False
  assert ov.radar.left_rear.far_approaching is True
  assert ov.radar.left_side_clear_s == 0.0


def test_audit_blocker2_handoff_50ms_opposite_torque_and_route_fork_propagate_abort():
  """Audit Blocker 2: on the 50 ms PREBLINK->laneChangeStarting handoff tick, opposite steering torque
  or 2 km route fork MUST propagate abort_lane_change=True to DesireHelper and release blinker & boost."""
  md = make_model()
  cm = make_carrot_man()
  rs = make_radar(lead_one=make_lead(status=True, dRel=40.0, vLead=75.0 * KPH_TO_MS))
  ls, rside = make_side(), make_side()

  # Case A: Opposite steering torque on 50 ms handoff tick -> abort_lane_change=True + 25 s driver cancel cooldown!
  clock, _, _, ov, _ = build_system(mode=1, right_return=True, boost_kph=10, kick=True)
  warm_up_ready(clock, ov, duration_s=3.0, kick_supported=True)
  for i in range(50):
    clock.step(0.05)
    lamp = DIR_LEFT if (i % 10) < 5 else DIR_NONE
    o = ov.update(
      carstate=make_carstate(clock, blinkerLamp=lamp), modeldata=md, radarstate=rs, carrot_man=cm,
      lateral_active=True, long_active=True, lane_change_state="off",
      left_side=ls, right_side=rside, enabled=True, kick_supported=True,
    )
    if o.request_start_dir == DIR_LEFT:
      break
  assert ov.state.phase == PHASE_PREBLINK_LEFT and ov.preblink.start_requested_mono > 0.0

  clock.step(0.05)
  out_opp = ov.update(
    carstate=make_carstate(clock, steeringPressed=True, steeringTorque=-1.5, blinkerLamp=DIR_LEFT),
    modeldata=md, radarstate=rs, carrot_man=cm,
    lateral_active=True, long_active=True, lane_change_state="laneChangeStarting",
    left_side=ls, right_side=rside, enabled=True, kick_supported=True,
  )
  assert out_opp.phase == PHASE_IDLE
  assert out_opp.abort_lane_change is True
  assert out_opp.auto_turn_signal_dir == DIR_NONE
  assert out_opp.boost_state == SIGNAL_STATE_OFF
  assert (ov.state.cooldown_until_mono - clock.now()) == pytest.approx(25.0, abs=0.2)

  # Case B: 2 km route fork appearing on 50 ms handoff tick -> abort_lane_change=True!
  clock2, _, _, ov2, _ = build_system(mode=1, right_return=True, boost_kph=10, kick=True)
  warm_up_ready(clock2, ov2, duration_s=3.0, kick_supported=True)
  for i in range(50):
    clock2.step(0.05)
    lamp = DIR_LEFT if (i % 10) < 5 else DIR_NONE
    o = ov2.update(
      carstate=make_carstate(clock2, blinkerLamp=lamp), modeldata=md, radarstate=rs, carrot_man=cm,
      lateral_active=True, long_active=True, lane_change_state="off",
      left_side=ls, right_side=rside, enabled=True, kick_supported=True,
    )
    if o.request_start_dir == DIR_LEFT:
      break
  assert ov2.state.phase == PHASE_PREBLINK_LEFT and ov2.preblink.start_requested_mono > 0.0

  clock2.step(0.05)
  out_fork = ov2.update(
    carstate=make_carstate(clock2, blinkerLamp=DIR_LEFT),
    modeldata=md, radarstate=rs,
    carrot_man=make_carrot_man(xTurnInfo=4, xDistToTurn=1800.0),
    lateral_active=True, long_active=True, lane_change_state="laneChangeStarting",
    left_side=ls, right_side=rside, enabled=True, kick_supported=True,
  )
  assert out_fork.phase == PHASE_IDLE
  assert out_fork.abort_lane_change is True
  assert out_fork.auto_turn_signal_dir == DIR_NONE


def test_audit_finding3_boost_145kph_ceiling_anti_windup_no_coast_deadband():
  """Audit Finding 3: clamping base_kph(140) + boost(15) at V_CRUISE_MAX_KPH(145) MUST sync current_boost_kph=5.0
  so COAST immediately reduces speed on the very first tick with zero deadband."""
  clock, _, pm, _, boost = build_system(mode=1, right_return=True, boost_kph=15, kick=True)
  writer = OvertakeSignalWriter(params_memory=pm, clock=clock)
  carrot = SimpleNamespace(xState="cruise", trafficState="off", soft_hold_active=False,
                           prepare_control_active=False, user_stop_distance=-1.0, v_cruise=140.0 * KPH_TO_MS)

  # Ramp boost for 5 s at base=140 kph (desired=155, clamped at 145 -> current_boost_kph must stay synced at 5.0!)
  for _ in range(100):
    clock.step(0.05)
    writer.publish(mode=1, state=SIGNAL_STATE_ACTIVE, session_id=1, session_start_mono=100.0, boost_kph=15.0, now=clock.now())
    sm = make_sm(clock, cs=make_carstate(clock, vEgo=140.0 * KPH_TO_MS, vCruise=140.0))
    vk, _ = boost.apply(sm, carrot, 140.0, 140.0, 140.0 * KPH_TO_MS, now=clock.now())
  assert vk == pytest.approx(145.0, abs=0.05)
  assert boost.current_boost_kph == pytest.approx(5.0, abs=0.05)

  # Transition to COAST -> very next tick (after IPC poll) MUST drop below 145.0 immediately (zero 4 s deadband!)
  clock.step(0.25)
  writer.publish(mode=1, state=SIGNAL_STATE_COAST, session_id=1, session_start_mono=100.0, boost_kph=15.0, force=True, now=clock.now())
  sm = make_sm(clock, cs=make_carstate(clock, vEgo=144.0 * KPH_TO_MS, vCruise=140.0))
  vk_coast, _ = boost.apply(sm, carrot, 140.0, 140.0, 140.0 * KPH_TO_MS, now=clock.now())
  assert vk_coast < 144.9, f"Deadband at 145 kph ceiling: vk_coast={vk_coast}, current_boost={boost.current_boost_kph}"


def test_uncrossed_left_lc_behind_same_target_discards_return_and_boost():
  """If model refuses a left LC and finishes in the original lane behind the same slow target
  with reliable centered lane lines (no physical crossing), OvertakeV2 MUST cancel return_pending & boost."""
  clock, _, _, ov, _ = build_system(mode=1, right_return=True, boost_kph=10, kick=True)
  slow_lead = make_lead(status=True, dRel=40.0, vLead=80.0 * KPH_TO_MS, radar=True, radarTrackId=77)
  rs = make_radar(lead_one=slow_lead)
  cm = make_carrot_man()
  ls, rside = make_side(), make_side()
  md_center = make_model(y_left=-1.75, y_right=1.75, probs=(0.8, 0.9, 0.9, 0.8))

  warm_up_ready(clock, ov, duration_s=3.0, kick_supported=True, rs=rs)
  for i in range(50):
    clock.step(0.05)
    lamp = DIR_LEFT if (i % 10) < 5 else DIR_NONE
    out = ov.update(
      carstate=make_carstate(clock, blinkerLamp=lamp), modeldata=md_center, radarstate=rs, carrot_man=cm,
      lateral_active=True, long_active=True, lane_change_state="off",
      left_side=ls, right_side=rside, enabled=True, kick_supported=True,
    )
    if out.request_start_dir == DIR_LEFT:
      break
  assert out.request_start_dir == DIR_LEFT

  # Enter laneChangeStarting -> laneChangeFinishing -> off WITHOUT crossing the line, same lead still ahead!
  for st in ("laneChangeStarting", "laneChangeStarting", "laneChangeFinishing", "laneChangeFinishing"):
    clock.step(0.05)
    out_mid = ov.update(
      carstate=make_carstate(clock, blinkerLamp=DIR_LEFT), modeldata=md_center, radarstate=rs, carrot_man=cm,
      lateral_active=True, long_active=True, lane_change_state=st,
      left_side=ls, right_side=rside, enabled=True, kick_supported=True,
    )
    assert out_mid.boost_state == SIGNAL_STATE_OFF
  clock.step(0.05)
  out_done = ov.update(
    carstate=make_carstate(clock, blinkerLamp=DIR_NONE), modeldata=md_center, radarstate=rs, carrot_man=cm,
    lateral_active=True, long_active=True, lane_change_state="off",
    left_side=ls, right_side=rside, enabled=True, kick_supported=True,
  )
  assert out_done.reason == "left_lc_not_crossed"
  assert out_done.phase == PHASE_IDLE
  assert ov.state.return_pending is False
  assert out_done.boost_state == SIGNAL_STATE_OFF
  assert (ov.state.cooldown_until_mono - clock.now()) == pytest.approx(6.0, abs=0.2)


def test_normal_crossed_left_lc_and_faint_line_left_lc_preserve_return_pending():
  """(A) Physically crossed left LC enters PHASE_OVERTAKING with return_pending=True even if another slow car is ahead;
  (B) Faint/unreliable lane lines mid-LC never falsely trigger left_lc_not_crossed."""
  slow_lead = make_lead(status=True, dRel=40.0, vLead=80.0 * KPH_TO_MS, radar=True, radarTrackId=77)
  rs_same = make_radar(lead_one=slow_lead)
  cm = make_carrot_man()
  ls, rside = make_side(), make_side()

  # Case A: genuine physical crossing (y_left=-0.6, y_right=2.9 -> center_y=+1.15 >= 0.85 m) -> return_pending=True
  clock, _, _, ov, _ = build_system(mode=1, right_return=True, boost_kph=10, kick=True)
  warm_up_ready(clock, ov, duration_s=3.0, kick_supported=True, rs=rs_same)
  for i in range(50):
    clock.step(0.05)
    lamp = DIR_LEFT if (i % 10) < 5 else DIR_NONE
    o = ov.update(
      carstate=make_carstate(clock, blinkerLamp=lamp), modeldata=make_model(), radarstate=rs_same,
      carrot_man=cm, lateral_active=True, long_active=True, lane_change_state="off",
      left_side=ls, right_side=rside, enabled=True, kick_supported=True,
    )
    if o.request_start_dir == DIR_LEFT:
      break
  md_cross = make_model(y_left=-0.25, y_right=3.25, probs=(0.8, 0.9, 0.9, 0.8))
  for st in ("laneChangeStarting", "laneChangeStarting", "laneChangeFinishing"):
    clock.step(0.05)
    ov.update(
      carstate=make_carstate(clock, blinkerLamp=DIR_LEFT), modeldata=md_cross, radarstate=rs_same, carrot_man=cm,
      lateral_active=True, long_active=True, lane_change_state=st,
      left_side=ls, right_side=rside, enabled=True, kick_supported=True,
    )
  clock.step(0.05)
  out_a = ov.update(
    carstate=make_carstate(clock, blinkerLamp=DIR_NONE), modeldata=make_model(), radarstate=rs_same, carrot_man=cm,
    lateral_active=True, long_active=True, lane_change_state="off",
    left_side=ls, right_side=rside, enabled=True, kick_supported=True,
  )
  assert out_a.reason == "overtake_lc_complete"
  assert out_a.phase == PHASE_OVERTAKING
  assert ov.state.return_pending is True

  # Case B: faint lane lines (probs=0.2 -> center_reliable=False) mid-LC -> never falsely blocked!
  clock2, _, _, ov2, _ = build_system(mode=1, right_return=True, boost_kph=10, kick=True)
  warm_up_ready(clock2, ov2, duration_s=3.0, kick_supported=True, rs=rs_same)
  for i in range(50):
    clock2.step(0.05)
    lamp = DIR_LEFT if (i % 10) < 5 else DIR_NONE
    o = ov2.update(
      carstate=make_carstate(clock2, blinkerLamp=lamp), modeldata=make_model(), radarstate=rs_same,
      carrot_man=cm, lateral_active=True, long_active=True, lane_change_state="off",
      left_side=ls, right_side=rside, enabled=True, kick_supported=True,
    )
    if o.request_start_dir == DIR_LEFT:
      break
  md_faint = make_model(y_left=-1.75, y_right=1.75, probs=(0.2, 0.2, 0.2, 0.2))
  for st in ("laneChangeStarting", "laneChangeStarting", "laneChangeFinishing"):
    clock2.step(0.05)
    ov2.update(
      carstate=make_carstate(clock2, blinkerLamp=DIR_LEFT), modeldata=md_faint, radarstate=rs_same, carrot_man=cm,
      lateral_active=True, long_active=True, lane_change_state=st,
      left_side=ls, right_side=rside, enabled=True, kick_supported=True,
    )
  clock2.step(0.05)
  out_b = ov2.update(
    carstate=make_carstate(clock2, blinkerLamp=DIR_NONE), modeldata=make_model(), radarstate=rs_same, carrot_man=cm,
    lateral_active=True, long_active=True, lane_change_state="off",
    left_side=ls, right_side=rside, enabled=True, kick_supported=True,
  )
  assert out_b.reason == "overtake_lc_complete"
  assert out_b.phase == PHASE_OVERTAKING
  assert ov2.state.return_pending is True


def test_preblink_lead_shifting_left_debounce_and_cancel():
  """During PREBLINK_LEFT: 3 ticks (0.15 s) of radar yRel jitter must NOT false-cancel,
  while >= 0.25 s (5 ticks) of sustained left drift MUST cancel (prevents simultaneous overtake)."""
  clock, _, _, ov, _ = build_system(mode=1, right_return=True, boost_kph=10, kick=True)
  normal_lead = make_lead(status=True, dRel=40.0, vLead=80.0 * KPH_TO_MS, yRel=0.0, vLat=0.0)
  drift_lead = make_lead(status=True, dRel=40.0, vLead=80.0 * KPH_TO_MS, yRel=0.85, vLat=0.5)
  cm = make_carrot_man()
  ls, rside = make_side(), make_side()
  md = make_model()

  out = warm_up_ready(clock, ov, duration_s=3.0, kick_supported=True, rs=make_radar(lead_one=normal_lead))
  assert out.phase == PHASE_PREBLINK_LEFT

  # 3 ticks (0.15 s) jitter -> must remain in PREBLINK_LEFT!
  for _ in range(3):
    clock.step(0.05)
    out = ov.update(
      carstate=make_carstate(clock, blinkerLamp=DIR_LEFT), modeldata=md, radarstate=make_radar(lead_one=drift_lead),
      carrot_man=cm, lateral_active=True, long_active=True, lane_change_state="off",
      left_side=ls, right_side=rside, enabled=True, kick_supported=True,
    )
    assert out.phase == PHASE_PREBLINK_LEFT

  # 1 normal tick resets debounce timer
  clock.step(0.05)
  out = ov.update(
    carstate=make_carstate(clock, blinkerLamp=DIR_LEFT), modeldata=md, radarstate=make_radar(lead_one=normal_lead),
    carrot_man=cm, lateral_active=True, long_active=True, lane_change_state="off",
    left_side=ls, right_side=rside, enabled=True, kick_supported=True,
  )
  assert out.phase == PHASE_PREBLINK_LEFT

  # 5 consecutive ticks (0.25 s) sustained left drift -> MUST cancel preblink!
  for _ in range(5):
    clock.step(0.05)
    out = ov.update(
      carstate=make_carstate(clock, blinkerLamp=DIR_LEFT), modeldata=md, radarstate=make_radar(lead_one=drift_lead),
      carrot_man=cm, lateral_active=True, long_active=True, lane_change_state="off",
      left_side=ls, right_side=rside, enabled=True, kick_supported=True,
    )
  assert out.phase == PHASE_IDLE
  assert out.reason == "preblink_lead_shifting_left"
  assert out.auto_turn_signal_dir == DIR_NONE


def test_preblink_cancels_on_dh_side_unavailable_and_need_torque_toggle():
  """During PREBLINK: SideState.lane_change_available=False or live LaneChangeNeedTorque>0 cancels immediately."""
  cm = make_carrot_man()
  md = make_model()
  rs = make_radar(lead_one=make_lead(status=True, dRel=40.0, vLead=80.0 * KPH_TO_MS))

  # Case A: left SideState drops unavailable mid-preblink -> immediate cancel
  clock, _, _, ov, _ = build_system(mode=1, right_return=True, boost_kph=10, kick=True)
  out = warm_up_ready(clock, ov, duration_s=3.0, kick_supported=True, rs=rs)
  assert out.phase == PHASE_PREBLINK_LEFT
  clock.step(0.05)
  out_dh = ov.update(
    carstate=make_carstate(clock, blinkerLamp=DIR_LEFT), modeldata=md, radarstate=rs, carrot_man=cm,
    lateral_active=True, long_active=True, lane_change_state="off",
    left_side=make_side(available=False), right_side=make_side(), enabled=True, kick_supported=True,
  )
  assert out_dh.phase == PHASE_IDLE
  assert out_dh.reason == "preblink_dh_left_unavailable"

  # Case B: LaneChangeNeedTorque toggled ON mid-preblink -> immediate cancel
  clock2, _, _, ov2, _ = build_system(mode=1, right_return=True, boost_kph=10, kick=True)
  out2 = warm_up_ready(clock2, ov2, duration_s=3.0, kick_supported=True, rs=rs)
  assert out2.phase == PHASE_PREBLINK_LEFT
  clock2.step(0.05)
  out_tq = ov2.update(
    carstate=make_carstate(clock2, blinkerLamp=DIR_LEFT), modeldata=md, radarstate=rs, carrot_man=cm,
    lateral_active=True, long_active=True, lane_change_state="off",
    left_side=make_side(), right_side=make_side(), lane_change_need_torque=1, enabled=True, kick_supported=True,
  )
  assert out_tq.phase == PHASE_IDLE
  assert out_tq.reason == "preblink_need_torque_enabled"


def test_audit_blocker1_small_in_lane_drift_does_not_latch_phys_crossed():
  """Audit Blocker 1: 21 cm drift in a 2.7 m lane (y_left=-1.14) or 50 cm drift in a 3.4 m lane (y_left=-1.20)
  latches anti-countersteer crossed_boundary, MUST NOT latch phys_crossed; refusing LC behind same slow lead
  must return left_lc_not_crossed with return_pending=False and boost OFF."""
  clock, _, _, ov, _ = build_system(mode=1, right_return=True, boost_kph=10, kick=True)
  slow_lead = make_lead(status=True, dRel=40.0, vLead=80.0 * KPH_TO_MS, radar=True, radarTrackId=91)
  rs = make_radar(lead_one=slow_lead)
  cm = make_carrot_man()
  ls, rside = make_side(), make_side()
  md_center = make_model(y_left=-1.35, y_right=1.35, probs=(0.8, 0.9, 0.9, 0.8))
  md_small_drift = make_model(y_left=-1.14, y_right=1.56, probs=(0.8, 0.9, 0.9, 0.8))  # 21 cm drift only!

  warm_up_ready(clock, ov, duration_s=3.0, kick_supported=True, rs=rs)
  for i in range(50):
    clock.step(0.05)
    lamp = DIR_LEFT if (i % 10) < 5 else DIR_NONE
    o = ov.update(
      carstate=make_carstate(clock, blinkerLamp=lamp), modeldata=md_center, radarstate=rs, carrot_man=cm,
      lateral_active=True, long_active=True, lane_change_state="off",
      left_side=ls, right_side=rside, enabled=True, kick_supported=True,
    )
    if o.request_start_dir == DIR_LEFT:
      break
  assert o.request_start_dir == DIR_LEFT

  for st in ("laneChangeStarting", "laneChangeStarting", "laneChangeFinishing"):
    clock.step(0.05)
    om = ov.update(
      carstate=make_carstate(clock, blinkerLamp=DIR_LEFT), modeldata=md_small_drift, radarstate=rs, carrot_man=cm,
      lateral_active=True, long_active=True, lane_change_state=st,
      left_side=ls, right_side=rside, enabled=True, kick_supported=True,
    )
    assert ov.state.crossed_boundary is True
    assert ov.state.phys_crossed is False
    assert om.boost_state == SIGNAL_STATE_OFF

  clock.step(0.05)
  out_done = ov.update(
    carstate=make_carstate(clock, blinkerLamp=DIR_NONE), modeldata=md_center, radarstate=rs, carrot_man=cm,
    lateral_active=True, long_active=True, lane_change_state="off",
    left_side=ls, right_side=rside, enabled=True, kick_supported=True,
  )
  assert out_done.reason == "left_lc_not_crossed"
  assert out_done.phase == PHASE_IDLE
  assert ov.state.return_pending is False
  assert out_done.boost_state == SIGNAL_STATE_OFF


def test_audit_blocker2_start_requested_retry_rechecks_final_gate_on_bsd():
  """Audit Blocker 2: if DesireHelper stays 'off' after request_start_dir and left BSD appears within 300 ms,
  OvertakeV2 MUST immediately reject & cancel preblink instead of blindly re-emitting request_start_dir."""
  clock, _, _, ov, _ = build_system(mode=1, right_return=True, boost_kph=10, kick=True)
  rs = make_radar(lead_one=make_lead(status=True, dRel=40.0, vLead=80.0 * KPH_TO_MS))
  cm = make_carrot_man()
  md = make_model()
  ls, rside = make_side(), make_side()

  warm_up_ready(clock, ov, duration_s=3.0, kick_supported=True, rs=rs)
  for i in range(50):
    clock.step(0.05)
    lamp = DIR_LEFT if (i % 10) < 5 else DIR_NONE
    o = ov.update(
      carstate=make_carstate(clock, blinkerLamp=lamp), modeldata=md, radarstate=rs, carrot_man=cm,
      lateral_active=True, long_active=True, lane_change_state="off",
      left_side=ls, right_side=rside, enabled=True, kick_supported=True,
    )
    if o.request_start_dir == DIR_LEFT:
      break
  assert ov.preblink.start_requested_mono > 0.0

  # Next tick: DesireHelper still 'off' AND leftBlindspot pops ON -> MUST reject immediately!
  clock.step(0.05)
  out_bsd = ov.update(
    carstate=make_carstate(clock, blinkerLamp=DIR_LEFT, leftBlindspot=True), modeldata=md, radarstate=rs, carrot_man=cm,
    lateral_active=True, long_active=True, lane_change_state="off",
    left_side=ls, right_side=rside, enabled=True, kick_supported=True,
  )
  assert out_bsd.request_start_dir == DIR_NONE
  assert out_bsd.phase == PHASE_IDLE
  assert out_bsd.reason.startswith("start_retry_reject:")


def test_audit_blocker3_clear_all_zero_idle_ipc_and_preserves_keep_blinker_across_atc():
  """Audit Blocker 3: (A) Mode>0 idle/MADS ticks MUST NOT spam 20Hz IPC writes;
  (B) sustained atc_busy after crossing boundary MUST preserve keep_ext_blinker_dir until lane_change_state=='off'."""
  clock, _, _, ov, _ = build_system(mode=1, right_return=True, boost_kph=10, kick=True)
  md, rs, cm = make_model(), make_radar(), make_carrot_man()
  ls, rside = make_side(), make_side()

  # (A) 40 idle ticks while MADS (long_active=False) -> 0 IPC writes!
  w0 = ov._signal_writer.write_count
  for _ in range(40):
    clock.step(0.05)
    ov.update(
      carstate=make_carstate(clock), modeldata=md, radarstate=rs, carrot_man=cm,
      lateral_active=True, long_active=False, lane_change_state="off",
      left_side=ls, right_side=rside, enabled=True, kick_supported=True,
    )
  assert ov._signal_writer.write_count == w0

  # (B) Crossed CHANGING_LEFT -> sustained atc_busy for 5 ticks -> keep_ext_blinker_dir stays DIR_LEFT until 'off'!
  ov.state.phase = PHASE_CHANGING_LEFT
  ov.state.crossed_boundary = True
  for _ in range(5):
    clock.step(0.05)
    out_atc = ov.update(
      carstate=make_carstate(clock), modeldata=md, radarstate=rs, carrot_man=cm,
      lateral_active=True, long_active=True, lane_change_state="laneChangeFinishing",
      left_side=ls, right_side=rside, atc_busy=True, enabled=True, kick_supported=True,
    )
    assert out_atc.auto_turn_signal_dir == DIR_LEFT
    assert ov.state.keep_ext_blinker_dir == DIR_LEFT

  # Once lane_change_state becomes 'off', keep_ext_blinker_dir clears immediately!
  clock.step(0.05)
  out_end = ov.update(
    carstate=make_carstate(clock), modeldata=md, radarstate=rs, carrot_man=cm,
    lateral_active=True, long_active=True, lane_change_state="off",
    left_side=ls, right_side=rside, atc_busy=True, enabled=True, kick_supported=True,
  )
  assert out_end.auto_turn_signal_dir == DIR_NONE
  assert ov.state.keep_ext_blinker_dir == DIR_NONE


def test_audit_issue4_and_5_manual_steer_kills_boost_and_f22_95m_guard():
  """Audit Issue 4 & 5: (A) >=0.5s manual steer during PHASE_OVERTAKING immediately exits to IDLE & cancels boost;
  (B) F22 slow_target_still_ahead blocks premature pass_confirm even when slow car is 75 m ahead in lane 2."""
  # (A) Manual steer >= 0.5 s during PHASE_OVERTAKING kills boost & return_pending immediately
  clock, _, _, ov, _ = build_system(mode=1, right_return=True, boost_kph=10, kick=True)
  enter_overtaking_phase(clock, ov, kick_supported=True)
  assert ov.state.phase == PHASE_OVERTAKING
  assert ov.state.boost_state == SIGNAL_STATE_ACTIVE
  for _ in range(11):  # 0.55 s steeringPressed
    clock.step(0.05)
    ov.update(
      carstate=make_carstate(clock, steeringPressed=True, steeringTorque=0.4),
      modeldata=make_model(), radarstate=make_radar(), carrot_man=make_carrot_man(),
      lateral_active=True, long_active=True, lane_change_state="off",
      left_side=make_side(), right_side=make_side(), enabled=True, kick_supported=True,
    )
  assert ov.state.phase == PHASE_IDLE
  assert ov.state.return_pending is False
  assert ov.state.boost_state == SIGNAL_STATE_OFF

  # (B) Slow target 75 m ahead in lane 2 (within 95 m preempt range) blocks premature passed_confirmed!
  clock2, _, _, ov2, _ = build_system(mode=1, right_return=True, boost_kph=10, kick=True)
  enter_overtaking_phase(clock2, ov2, kick_supported=True)
  ov2.state.overtake_target_v_ms = 80.0 * KPH_TO_MS
  ov2.state.seen_target_right = True
  slow_75m = make_lead(status=True, dRel=75.0, vLead=80.0 * KPH_TO_MS, dPath=-3.5)
  for _ in range(60):  # 3.0 s clear side, slow car still 75 m ahead in lane 2
    clock2.step(0.05)
    ov2.update(
      carstate=make_carstate(clock2), modeldata=make_model(), radarstate=make_radar(lead_right=slow_75m),
      carrot_man=make_carrot_man(), lateral_active=True, long_active=True, lane_change_state="off",
      left_side=make_side(), right_side=make_side(), enabled=True, kick_supported=True,
    )
  assert ov2.state.passed_confirmed is False


def test_calibrated_edge_jump_and_rear_25m_steady_5s_with_lat_reset():
  """Calibrations #6 & #7: (A) Far outer edge wobble (5.5->7.8m) does NOT trigger edge_jump_hold,
  while near taper (2.2->5.2m) DOES; (B) steady 25m rear car releases after 5.0s, but lat-jump resets timer."""
  clock, _, _, ov, _ = build_system(mode=1, right_return=True, boost_kph=10, kick=True)
  # (A) Far edge wobble 5.5 -> 7.8 m (min > 4.5 m) -> NO edge_jump_hold!
  for _ in range(15):
    clock.step(0.05)
    ov.update(
      carstate=make_carstate(clock), modeldata=make_model(), radarstate=make_radar(), carrot_man=make_carrot_man(),
      lateral_active=True, long_active=True, lane_change_state="off",
      left_side=make_side(dist_to_edge=5.5), right_side=make_side(dist_to_edge=5.5),
    )
  for _ in range(12):
    clock.step(0.05)
    ov.update(
      carstate=make_carstate(clock), modeldata=make_model(), radarstate=make_radar(), carrot_man=make_carrot_man(),
      lateral_active=True, long_active=True, lane_change_state="off",
      left_side=make_side(dist_to_edge=7.8), right_side=make_side(dist_to_edge=5.5),
    )
  assert ov.road.left_edge_hold_until <= clock.now()

  # Near taper 2.2 -> 5.2 m (min <= 4.5 m, EMA jump >= 1.8 m) -> MUST trigger edge_jump_hold!
  for _ in range(20):
    clock.step(0.05)
    ov.update(
      carstate=make_carstate(clock), modeldata=make_model(), radarstate=make_radar(), carrot_man=make_carrot_man(),
      lateral_active=True, long_active=True, lane_change_state="off",
      left_side=make_side(dist_to_edge=2.2), right_side=make_side(dist_to_edge=4.0),
    )
  for _ in range(12):
    clock.step(0.05)
    ov.update(
      carstate=make_carstate(clock), modeldata=make_model(), radarstate=make_radar(), carrot_man=make_carrot_man(),
      lateral_active=True, long_active=True, lane_change_state="off",
      left_side=make_side(dist_to_edge=5.2), right_side=make_side(dist_to_edge=4.0),
    )
  assert ov.road.left_edge_hold_until > clock.now()

  # (B) Rear 25.0 m steady release after 5.0 s, reset on lane-entry or lat jump > 1.5 m
  ch = ov.radar.left_rear
  ch.update(0.0, clock.now(), dt=0.05)
  # 6.0 s in far lane (lat=5.5 m) -> must NOT pre-charge sat_steady_s!
  for _ in range(120):
    clock.step(0.05)
    ch.update(25.0, clock.now(), lat=5.5, dt=0.05)
  assert ch.far_approaching is False
  # Switches into adjacent lane (lat=2.5 m) -> MUST block immediately as far_approaching!
  clock.step(0.05)
  ch.update(25.0, clock.now(), lat=2.5, dt=0.05)
  assert ch.far_approaching is True
  # Steady for 4.0 s -> STILL far_approaching; at 5.05 s steady -> releases!
  for _ in range(80):
    clock.step(0.05)
    ch.update(25.0, clock.now(), lat=2.5, dt=0.05)
  assert ch.far_approaching is True
  for _ in range(21):
    clock.step(0.05)
    ch.update(25.0, clock.now(), lat=2.5, dt=0.05)
  assert ch.far_approaching is False
  # Sudden lat jump > 1.5 m (2.5 -> 0.8 m, new target swapped at 25 m) -> re-arms far_approaching!
  clock.step(0.05)
  ch.update(25.0, clock.now(), lat=0.8, dt=0.05)
  assert ch.far_approaching is True


def test_r2_blocker1_preblink_cancels_on_manual_steer_unsignaled_jump_and_return_ttl():
  """Round-2 Blocker 1: during PHASE_PREBLINK_RIGHT, unsignaled manual return (center jump),
  >=0.5 s manual steer, or 75 s return_pending TTL expiry MUST immediately cancel preblink
  (never entering lane 3 after already returning to lane 2!)."""
  # (A) Unsignaled manual lane jump during PHASE_PREBLINK_RIGHT -> immediate cancel + 12 s cooldown!
  clock, _, _, ov, _ = build_system(mode=1, right_return=True, boost_kph=10, kick=True)
  enter_overtaking_phase(clock, ov, kick_supported=True)
  ov.state.phase = PHASE_PREBLINK_RIGHT
  ov.state.return_pending = True
  ov.state.return_pending_mono = clock.now()
  ov.preblink.direction = DIR_RIGHT
  ov.preblink.started_mono = clock.now()
  # Establish prev_center_y = 0.0, then jump +1.6 m (manual unsignaled return)
  clock.step(0.05)
  ov.update(
    carstate=make_carstate(clock, blinkerLamp=DIR_RIGHT), modeldata=make_model(y_left=-1.75, y_right=1.75),
    radarstate=make_radar(), carrot_man=make_carrot_man(),
    lateral_active=True, long_active=True, lane_change_state="off",
    left_side=make_side(), right_side=make_side(), enabled=True, kick_supported=True,
  )
  clock.step(0.05)
  out_jump = ov.update(
    carstate=make_carstate(clock, blinkerLamp=DIR_RIGHT), modeldata=make_model(y_left=-0.15, y_right=3.35),
    radarstate=make_radar(), carrot_man=make_carrot_man(),
    lateral_active=True, long_active=True, lane_change_state="off",
    left_side=make_side(), right_side=make_side(), enabled=True, kick_supported=True,
  )
  assert out_jump.phase == PHASE_IDLE
  assert out_jump.reason == "preblink_manual_override"
  assert ov.state.return_pending is False
  assert out_jump.auto_turn_signal_dir == DIR_NONE

  # (B) >=0.5 s same-direction manual steer during PHASE_PREBLINK_RIGHT -> immediate cancel!
  clock2, _, _, ov2, _ = build_system(mode=1, right_return=True, boost_kph=10, kick=True)
  enter_overtaking_phase(clock2, ov2, kick_supported=True)
  ov2.state.phase = PHASE_PREBLINK_RIGHT
  ov2.state.return_pending = True
  ov2.state.return_pending_mono = clock2.now()
  ov2.preblink.direction = DIR_RIGHT
  ov2.preblink.started_mono = clock2.now()
  for _ in range(11):  # 0.55 s steeringPressed (negative = RIGHT, same side as right return!)
    clock2.step(0.05)
    out_st = ov2.update(
      carstate=make_carstate(clock2, blinkerLamp=DIR_RIGHT, steeringPressed=True, steeringTorque=-0.5),
      modeldata=make_model(), radarstate=make_radar(), carrot_man=make_carrot_man(),
      lateral_active=True, long_active=True, lane_change_state="off",
      left_side=make_side(), right_side=make_side(), enabled=True, kick_supported=True,
    )
    if out_st.phase == PHASE_IDLE:
      break
  assert out_st.phase == PHASE_IDLE
  assert out_st.reason == "preblink_manual_override"
  assert ov2.state.return_pending is False

  # (C) 75 s return_pending TTL expires while in PHASE_PREBLINK_RIGHT -> immediate cancel!
  clock3, _, _, ov3, _ = build_system(mode=1, right_return=True, boost_kph=10, kick=True)
  enter_overtaking_phase(clock3, ov3, kick_supported=True)
  ov3.state.phase = PHASE_PREBLINK_RIGHT
  ov3.state.return_pending = True
  ov3.state.return_pending_mono = clock3.now() - 76.0  # Expired > 75 s!
  ov3.preblink.direction = DIR_RIGHT
  ov3.preblink.started_mono = clock3.now()
  clock3.step(0.05)
  out_ttl = ov3.update(
    carstate=make_carstate(clock3, blinkerLamp=DIR_RIGHT), modeldata=make_model(),
    radarstate=make_radar(), carrot_man=make_carrot_man(),
    lateral_active=True, long_active=True, lane_change_state="off",
    left_side=make_side(), right_side=make_side(), enabled=True, kick_supported=True,
  )
  assert out_ttl.phase == PHASE_IDLE
  assert out_ttl.reason == "preblink_return_invalidated"
  assert out_ttl.auto_turn_signal_dir == DIR_NONE


def test_r2_blocker2_lane_change_need_torque_minus_one_blocks_entry_and_preblink():
  """Round-2 Blocker 2: LaneChangeNeedTorque == -1 (auto lane change OFF) MUST block both entry & active preblink."""
  clock, _, _, ov, _ = build_system(mode=1, right_return=True, boost_kph=10, kick=True)
  rs = make_radar(lead_one=make_lead(status=True, dRel=40.0, vLead=80.0 * KPH_TO_MS))
  cm, md, ls, rside = make_carrot_man(), make_model(), make_side(), make_side()

  # Entry blocked when lane_change_need_torque == -1
  for _ in range(60):
    clock.step(0.05)
    out = ov.update(
      carstate=make_carstate(clock), modeldata=md, radarstate=rs, carrot_man=cm,
      lateral_active=True, long_active=True, lane_change_state="off",
      left_side=ls, right_side=rside, lane_change_need_torque=-1, enabled=True, kick_supported=True,
    )
  assert out.phase == PHASE_IDLE
  assert out.reason == "need_torque_enabled"

  # Live change 0 -> -1 during PREBLINK_LEFT immediately cancels!
  clock2, _, _, ov2, _ = build_system(mode=1, right_return=True, boost_kph=10, kick=True)
  out2 = warm_up_ready(clock2, ov2, duration_s=3.0, kick_supported=True, rs=rs)
  assert out2.phase == PHASE_PREBLINK_LEFT
  clock2.step(0.05)
  out_c = ov2.update(
    carstate=make_carstate(clock2, blinkerLamp=DIR_LEFT), modeldata=md, radarstate=rs, carrot_man=cm,
    lateral_active=True, long_active=True, lane_change_state="off",
    left_side=ls, right_side=rside, lane_change_need_torque=-1, enabled=True, kick_supported=True,
  )
  assert out_c.phase == PHASE_IDLE
  assert out_c.reason == "preblink_need_torque_enabled"


def test_r2_blocker3_keep_ext_blinker_and_coast_expiry_flush_ipc_immediately():
  """Round-2 Blocker 3: when keep_ext_blinker_dir clears on lane_change_state=='off' under sustained atc_busy,
  /dev/shm/params MUST immediately receive bdir=0 (zero 2.5 s stale bdir residual in OvertakeV2Signal)."""
  clock, _, pm, ov, _ = build_system(mode=1, right_return=True, boost_kph=10, kick=True)
  reader = OvertakeSignalReader(params_memory=pm, clock=clock)
  md, rs, cm = make_model(), make_radar(), make_carrot_man()
  ls, rside = make_side(), make_side()

  ov.state.phase = PHASE_CHANGING_LEFT
  ov.state.crossed_boundary = True
  clock.step(0.05)
  ov.update(
    carstate=make_carstate(clock), modeldata=md, radarstate=rs, carrot_man=cm,
    lateral_active=True, long_active=True, lane_change_state="laneChangeFinishing",
    left_side=ls, right_side=rside, atc_busy=True, enabled=True, kick_supported=True,
  )
  assert reader.read(clock.now(), force=True).blinker_dir == DIR_LEFT

  # Transition lane_change_state -> 'off' while atc_busy is STILL True -> IPC bdir MUST flush to 0 immediately!
  clock.step(0.05)
  ov.update(
    carstate=make_carstate(clock), modeldata=md, radarstate=rs, carrot_man=cm,
    lateral_active=True, long_active=True, lane_change_state="off",
    left_side=ls, right_side=rside, atc_busy=True, enabled=True, kick_supported=True,
  )
  assert reader.read(clock.now(), force=True).blinker_dir == DIR_NONE

  # Next idle ticks under atc_busy MUST emit 0 additional IPC writes!
  wc = ov._signal_writer.write_count
  for _ in range(10):
    clock.step(0.05)
    ov.update(
      carstate=make_carstate(clock), modeldata=md, radarstate=rs, carrot_man=cm,
      lateral_active=True, long_active=True, lane_change_state="off",
      left_side=ls, right_side=rside, atc_busy=True, enabled=True, kick_supported=True,
    )
  assert ov._signal_writer.write_count == wc


def test_r2_minor4_narrow_31m_lane_starts_boost_mid_lc_once_committed():
  """Round-2 Minor 4: on a 3.1 m lane where dist_to_target<=1.15m latches crossed_boundary at d_toward=0.40m,
  boost stays OFF at 0.40 m and starts smoothly mid-LC as soon as d_toward reaches >= 0.50 m (no 4 s delay)."""
  clock, _, _, ov, _ = build_system(mode=1, right_return=True, boost_kph=10, kick=True)
  rs = make_radar(lead_one=make_lead(status=True, dRel=40.0, vLead=80.0 * KPH_TO_MS))
  cm, ls, rside = make_carrot_man(), make_side(), make_side()
  md_center = make_model(y_left=-1.55, y_right=1.55, probs=(0.8, 0.9, 0.9, 0.8))  # 3.1 m lane
  warm_up_ready(clock, ov, duration_s=3.0, kick_supported=True, rs=rs)
  for i in range(50):
    clock.step(0.05)
    lamp = DIR_LEFT if (i % 10) < 5 else DIR_NONE
    o = ov.update(
      carstate=make_carstate(clock, blinkerLamp=lamp), modeldata=md_center, radarstate=rs, carrot_man=cm,
      lateral_active=True, long_active=True, lane_change_state="off",
      left_side=ls, right_side=rside, enabled=True, kick_supported=True,
    )
    if o.request_start_dir == DIR_LEFT:
      break
  # Tick 1 (handoff): y_left=-1.15, y_right=1.95 -> d_toward=0.40m (<0.50m) -> crossed_boundary=True, boost STILL OFF
  clock.step(0.05)
  o1 = ov.update(
    carstate=make_carstate(clock, blinkerLamp=DIR_LEFT),
    modeldata=make_model(y_left=-1.15, y_right=1.95, probs=(0.8, 0.9, 0.9, 0.8)),
    radarstate=rs, carrot_man=cm, lateral_active=True, long_active=True, lane_change_state="laneChangeStarting",
    left_side=ls, right_side=rside, enabled=True, kick_supported=True,
  )
  assert ov.state.crossed_boundary is True
  assert o1.boost_state == SIGNAL_STATE_OFF

  # Tick 2: car commits to y_left=-1.00, y_right=2.10 -> d_toward=0.55m >= 0.50m -> boost starts immediately mid-LC!
  clock.step(0.05)
  o2 = ov.update(
    carstate=make_carstate(clock, blinkerLamp=DIR_LEFT),
    modeldata=make_model(y_left=-1.00, y_right=2.10, probs=(0.8, 0.9, 0.9, 0.8)),
    radarstate=rs, carrot_man=cm, lateral_active=True, long_active=True, lane_change_state="laneChangeStarting",
    left_side=ls, right_side=rside, enabled=True, kick_supported=True,
  )
  assert o2.boost_state == SIGNAL_STATE_ACTIVE


def test_r3_minor_gas_cancel_no_boost_reignite_and_steer_timer_resets_during_lc():
  """Audit R3 Minor #1 & #2:
  (A) Mid-LC gas cancel does not re-ignite boost on overtake_lc_complete;
  (B) steering_pressed_s resets during PHASE_CHANGING so pre-LC 0.45 s touch + post-LC 0.05 s touch does not abort PHASE_OVERTAKING."""
  clock, _, _, ov, _ = build_system(mode=1, right_return=True, boost_kph=10, kick=True)
  rs_slow = make_radar(lead_one=make_lead(status=True, dRel=40.0, vLead=80.0 * KPH_TO_MS, radar=True, radarTrackId=91))
  rs_clear = make_radar(lead_one=make_lead(status=False))
  cm = make_carrot_man()
  ls, rside = make_side(), make_side()
  warm_up_ready(clock, ov, duration_s=3.0, kick_supported=True, rs=rs_slow)
  for i in range(50):
    clock.step(0.05)
    lamp = DIR_LEFT if (i % 10) < 5 else DIR_NONE
    o = ov.update(
      carstate=make_carstate(clock, blinkerLamp=lamp), modeldata=make_model(), radarstate=rs_slow, carrot_man=cm,
      lateral_active=True, long_active=True, lane_change_state="off",
      left_side=ls, right_side=rside, enabled=True, kick_supported=True,
    )
    if o.request_start_dir == DIR_LEFT:
      break
  # Handoff + physical cross -> boost starts ACTIVE
  md_cross = make_model(y_left=-0.25, y_right=3.25, probs=(0.8, 0.9, 0.9, 0.8))
  clock.step(0.05)
  o_start = ov.update(
    carstate=make_carstate(clock, blinkerLamp=DIR_LEFT), modeldata=md_cross, radarstate=rs_clear, carrot_man=cm,
    lateral_active=True, long_active=True, lane_change_state="laneChangeStarting",
    left_side=ls, right_side=rside, enabled=True, kick_supported=True,
  )
  assert o_start.boost_state == SIGNAL_STATE_ACTIVE
  assert ov.state.boost_started_this_lc is True

  # Simulate 0.45 s pre-LC carryover while now in PHASE_CHANGING_LEFT + gas press + light same-dir touch -> resets steering_pressed_s
  ov.road.steering_pressed_s = 0.45
  clock.step(0.05)
  ov.update(
    carstate=make_carstate(clock, blinkerLamp=DIR_LEFT, gasPressed=True, steeringPressed=True, steeringTorque=10.0),
    modeldata=md_cross, radarstate=rs_clear, carrot_man=cm,
    lateral_active=True, long_active=True, lane_change_state="laneChangeFinishing",
    left_side=ls, right_side=rside, enabled=True, kick_supported=True,
  )
  assert ov.state.boost_state == SIGNAL_STATE_OFF
  assert ov.road.steering_pressed_s == 0.0
  clock.step(0.05)
  o_done = ov.update(
    carstate=make_carstate(clock, blinkerLamp=DIR_NONE, gasPressed=False), modeldata=make_model(), radarstate=rs_clear, carrot_man=cm,
    lateral_active=True, long_active=True, lane_change_state="off",
    left_side=ls, right_side=rside, enabled=True, kick_supported=True,
  )
  assert o_done.reason == "overtake_lc_complete"
  assert o_done.boost_state == SIGNAL_STATE_OFF

  # 1 tick (0.05 s) light steering touch right after LC must NOT accumulate with pre-LC 0.45 s and abort PHASE_OVERTAKING
  clock.step(0.05)
  o_after = ov.update(
    carstate=make_carstate(clock, steeringPressed=True, steeringTorque=10.0), modeldata=make_model(), radarstate=rs_clear, carrot_man=cm,
    lateral_active=True, long_active=True, lane_change_state="off",
    left_side=ls, right_side=rside, enabled=True, kick_supported=True,
  )
  assert ov.state.phase == PHASE_OVERTAKING
  assert ov.state.return_pending is True
  assert o_after.phase == PHASE_OVERTAKING
