"""Real-class E2E integration tests for K8 NOA v4 Step 2 (K8LaneEscape).

Exercises the REAL production chain:
  Kakao JSON -> carrot_navi_cereal.build_carrot_navi_payload
  -> K8LaneHintPublisher -> Params('/dev/shm/params')['K8LaneHint']
  -> DesireHelper.update() (real FSM, atc_dashed_clear, auto_turn_signal)
  -> blink_policy.AutomaticSignals.update() (CanfdBlinkerKick lane signal)

Run with:
  python scripts/run_upstream_pytest.py --offline-shims openpilot/selfdrive/controls/tests/test_k8_lane_escape_e2e.py
"""
from __future__ import annotations

from pathlib import Path
import sys
import time
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[4]
if str(REPO) not in sys.path:
  sys.path.insert(0, str(REPO))
if str(REPO / "openpilot") not in sys.path:
  sys.path.insert(0, str(REPO / "openpilot"))
if str(REPO / "opendbc_repo") not in sys.path:
  sys.path.insert(0, str(REPO / "opendbc_repo"))
if str(REPO / "scripts") not in sys.path:
  sys.path.insert(0, str(REPO / "scripts"))
if sys.platform == "win32":
  import run_upstream_pytest as _rup
  _rup.install_windows_capnp_shim()
  _rup.install_offline_signal_shims()

from openpilot.cereal import log
from openpilot.selfdrive.carrot.carrot_navi_cereal import build_carrot_navi_payload
from openpilot.selfdrive.controls.lib.desire_helper import DesireHelper
from openpilot.selfdrive.controls.lib.k8_lane_escape import (
  K8_LANE_ESCAPE_PARAM,
  K8_LANE_HINT_KEY,
  K8LaneEscapeController,
  K8LaneHintPublisher,
)

if str(REPO / "tools" / "jetlink") not in sys.path:
  sys.path.insert(0, str(REPO / "tools" / "jetlink"))
from blink_policy import AutomaticSignals


class _MemParams:
  def __init__(self, initial=None):
    self.store = dict(initial or {})
    self.reads = 0

  def get_bool(self, key: str) -> bool:
    self.reads += 1
    return self.store.get(key, "0") in (True, 1, "1", b"1")

  def get(self, key: str):
    self.reads += 1
    return self.store.get(key, None)

  def put_nonblocking(self, key: str, val: str) -> None:
    self.store[key] = val

  def remove(self, key: str) -> None:
    self.store.pop(key, None)


def _to_ns(obj):
  if isinstance(obj, dict):
    return SimpleNamespace(**{k: _to_ns(v) for k, v in obj.items()})
  if isinstance(obj, list):
    return [_to_ns(v) for v in obj]
  return obj


class _FakeSM:
  def __init__(self, data, recv_time):
    self._data = data
    self.recv_time = recv_time
    self.alive = {k: True for k in data}
    self.valid = {k: True for k in data}

  def __getitem__(self, k):
    return self._data[k]


def _make_helper(enabled: bool, mem: _MemParams):
  params = _MemParams({K8_LANE_ESCAPE_PARAM: "1" if enabled else "0"})
  dh = DesireHelper()
  dh._update_params_periodic = lambda: None
  dh._process_sides = lambda car, model, radar: None
  dh._check_desire_state = lambda model, car, maneuver: None
  dh.laneChangeNeedTorque = 0
  dh.laneChangeBsd = 0
  dh.laneLineCheck = 1
  dh.k8_lane_escape = K8LaneEscapeController(params=params, params_memory=mem)

  # Ego in rightmost lane (3 of 3): right=solid 11 + edge 1.2m, left=white dashed 10 + clear
  dh.left.lane_available = True
  dh.left.edge_available = True
  dh.left.dist_to_edge = 6.0
  dh.left.dist_to_edge_far = 6.0
  dh.left.lane_change_available_geom = True
  dh.left.lane_change_available = True
  dh.left.side_object_detected = False
  dh.left.bsd_hold_counter = 0
  dh.left.lane_line_info_raw = 10
  dh.left.lane_line_info_mod = 0
  dh.left.lane_exist_count.counter = 10

  dh.right.lane_available = False
  dh.right.edge_available = False
  dh.right.dist_to_edge = 1.2
  dh.right.dist_to_edge_far = 1.2
  dh.right.lane_change_available_geom = False
  dh.right.lane_change_available = False
  dh.right.side_object_detected = False
  dh.right.bsd_hold_counter = 0
  dh.right.lane_line_info_raw = 11
  dh.right.lane_line_info_mod = 1
  dh.right.lane_exist_count.counter = 0
  return dh


def _make_cs(now_s: float, *, v_kph: float = 80.0, brake: bool = False):
  return SimpleNamespace(
    canValid=True,
    vehicleSensorsInvalid=False,
    leftBlinker=False,
    rightBlinker=False,
    leftBlindspot=False,
    rightBlindspot=False,
    leftBlindspotOem=False,
    rightBlindspotOem=False,
    tbtRightRearBlocked=False,
    tbtRearInputsAvailable=True,
    vEgo=v_kph / 3.6,
    aEgo=0.0,
    trailerConnected=False,
    steeringTorque=0.0,
    steeringPressed=False,
    steeringAngleDeg=0.0,
    brakePressed=brake,
    cruiseCancelState=False,
    steerFaultTemporary=False,
    steerFaultPermanent=False,
    gearShifter="drive",
    naviTunnel=False,
    naviRoundabout=False,
    rightLaneLine=11,
    leftLaneLine=10,
    laneLineInfoMonoTime=int((now_s - 0.05) * 1e9),
    turnSignalDriverValid=True,
    turnSignalDriverDirection=0,
  )


def _make_radar():
  empty = SimpleNamespace(status=False, dRel=255.0, vRel=0.0, yRel=0.0)
  return SimpleNamespace(
    radarErrors=SimpleNamespace(canError=False, radarFault=False, wrongConfig=False, radarUnavailableTemporary=False),
    leadOne=empty, leadTwo=empty, leadLeft=empty, leadRight=empty, leadsLeft=[], leadsRight=[],
  )


def _make_carrot_man():
  return SimpleNamespace(
    atcType="none",
    xDistToTurn=0,
    xTurnInfo=-1,
    carrotCmdIndex=0,
    carrotCmd="",
    carrotArg="",
    vehicleNaviAtcRequiresLong=True,
    vehicleNaviAtcBlocked=False,
  )


def _publish_kakao_overpass_hint(pub: K8LaneHintPublisher, now_s: float, *, guidance_active: bool = True, pocket: int = 0):
  rx_ns = int((now_s - 0.1) * 1e9)
  snap = {
    "connected": True,
    "session_id": "k8-v4-e2e",
    "generation": 1,
    "items": {
      "navigation_status": {
        "present": True, "sequence": 1, "received_mono_ns": rx_ns,
        "value": {"mode": "guidance" if guidance_active else "free_drive",
                  "guidance_active": guidance_active, "off_route": False, "route_present": guidance_active},
      },
      "lane_current": {
        "present": True, "sequence": 2, "received_mono_ns": rx_ns,
        "value": {
          "visible": True, "count": 3, "distance_m": 400,
          "available": [1, 2, 0], "turn_info": [1, 1, 4], "etc_info": [0, 0, pocket],
          "guide_line_color": 0, "road_category": 2,
        },
      },
    },
  }
  payload = _to_ns(build_carrot_navi_payload(snap, publish_mono_ns=int(now_s * 1e9)))
  sm = _FakeSM({"carrotNavi": payload}, {"carrotNavi": now_s - 0.05})
  pub.update(sm, now_s, enabled=True)


def test_e2e_overpass_escape_to_desire_and_blinker_and_mads_abort(monkeypatch):
  t_box = [1000.0]
  monkeypatch.setattr(time, "monotonic", lambda: t_box[0])
  if hasattr(time, "clock_gettime_ns"):
    monkeypatch.setattr(time, "clock_gettime_ns", lambda _clk: int(t_box[0] * 1e9))

  mem = _MemParams()
  pub = K8LaneHintPublisher(mem)
  dh = _make_helper(enabled=True, mem=mem)
  auto_sig = AutomaticSignals()
  cm = _make_carrot_man()
  radar = _make_radar()

  # Step 1: 0.50s debounce -> preLaneChange -> 0.25s atc_dashed_ready -> laneChangeStarting!
  reached_starting = False
  blinker_output = None
  for step in range(25):
    t_box[0] = 1000.0 + step * 0.05
    _publish_kakao_overpass_hint(pub, t_box[0], guidance_active=True, pocket=0)
    desire = dh.update(
      _make_cs(t_box[0]), SimpleNamespace(), True, 0.1, cm, radar,
      indicator_valid=True, long_active=True, assistant_valid=True, atc_valid=True,
    )
    if dh.lane_change_state == log.LaneChangeState.laneChangeStarting:
      reached_starting = True
      assert desire == log.Desire.laneChangeLeft
      assert dh.maneuver_type == "lane_change"
      assert dh.auto_turn_signal == log.LaneChangeDirection.left
      assert dh.auto_turn_signal_lane_change is True
      # Downstream blink_policy must emit ('lane', 'left')!
      blinker_output = auto_sig.update(
        t_box[0], 2, True, 0.0, "none", "none", str(desire), lane="left",
        speed=80.0 / 3.6, angle=0.0, use_travel=True,
      )
      break

  assert reached_starting, f"Expected laneChangeStarting, got {dh.lane_change_state}"
  assert blinker_output == ("lane", "left")

  # Step 2: Cruise drops OFF (MADS) mid-laneChangeStarting -> MUST immediately abort to off + clear signal!
  t_box[0] += 0.05
  desire_abort = dh.update(
    _make_cs(t_box[0]), SimpleNamespace(), True, 0.1, cm, radar,
    indicator_valid=True, long_active=False, assistant_valid=True, atc_valid=True,
  )
  assert dh.lane_change_state == log.LaneChangeState.off
  assert desire_abort == log.Desire.none
  assert dh.auto_turn_signal == log.LaneChangeDirection.none


def test_e2e_all_off_and_pocket_and_no_guidance_stay_stock(monkeypatch):
  t_box = [2000.0]
  monkeypatch.setattr(time, "monotonic", lambda: t_box[0])
  if hasattr(time, "clock_gettime_ns"):
    monkeypatch.setattr(time, "clock_gettime_ns", lambda _clk: int(t_box[0] * 1e9))

  cm = _make_carrot_man()
  radar = _make_radar()

  # Case A: K8LaneEscape=0 (ALL-OFF F16) -> zero RAM reads, stays off
  mem_off = _MemParams()
  pub_off = K8LaneHintPublisher(mem_off)
  _publish_kakao_overpass_hint(pub_off, t_box[0], guidance_active=True, pocket=0)
  dh_off = _make_helper(enabled=False, mem=mem_off)
  for i in range(25):
    t_box[0] = 2000.0 + i * 0.05
    dh_off.update(_make_cs(t_box[0]), SimpleNamespace(), True, 0.1, cm, radar,
                  indicator_valid=True, long_active=True, assistant_valid=True, atc_valid=True)
  assert dh_off.lane_change_state == log.LaneChangeState.off
  assert mem_off.reads == 0

  # Case B: Future pocket lane (pocket=1) -> NEVER triggers
  mem_p = _MemParams()
  pub_p = K8LaneHintPublisher(mem_p)
  dh_p = _make_helper(enabled=True, mem=mem_p)
  for i in range(25):
    t_box[0] = 2100.0 + i * 0.05
    _publish_kakao_overpass_hint(pub_p, t_box[0], guidance_active=True, pocket=1)
    dh_p.update(_make_cs(t_box[0]), SimpleNamespace(), True, 0.1, cm, radar,
                indicator_valid=True, long_active=True, assistant_valid=True, atc_valid=True)
  assert dh_p.lane_change_state == log.LaneChangeState.off

  # Case C: guidanceActive=False -> NEVER triggers
  mem_ng = _MemParams()
  pub_ng = K8LaneHintPublisher(mem_ng)
  dh_ng = _make_helper(enabled=True, mem=mem_ng)
  for i in range(25):
    t_box[0] = 2200.0 + i * 0.05
    _publish_kakao_overpass_hint(pub_ng, t_box[0], guidance_active=False, pocket=0)
    dh_ng.update(_make_cs(t_box[0]), SimpleNamespace(), True, 0.1, cm, radar,
                 indicator_valid=True, long_active=True, assistant_valid=True, atc_valid=True)
  assert dh_ng.lane_change_state == log.LaneChangeState.off


def test_e2e_cam_lane_index_4lane_overpass_l3_to_l2_and_r2_guard(monkeypatch):
  """Real K8CamLaneEstimator(1:0x362) -> DesireHelper.update() -> K8LaneEscapeController -> blink_policy E2E."""
  from opendbc.car.hyundai.k8_cam_lane import K8CamLaneEstimator, decode_cam_362_bytes

  t_box = [3000.0]
  monkeypatch.setattr(time, "monotonic", lambda: t_box[0])
  if hasattr(time, "clock_gettime_ns"):
    monkeypatch.setattr(time, "clock_gettime_ns", lambda _clk: int(t_box[0] * 1e9))

  # Step 1: Real 1:0x362 bytes for 4-lane L3 (ego L/R dashed 00, outer L dashed / outer R solid 10, qual 33)
  raw_l3_of_4 = bytes.fromhex("00000012120011331033" + "00" * 22)
  kL, kR, probs_ok = decode_cam_362_bytes(raw_l3_of_4)
  est = K8CamLaneEstimator(wrapped=False)
  est.set_enabled(True)
  confirmed = (0, 0)
  for i in range(16):
    confirmed = est.update_from_decoded(
      int((t_box[0] + i * 0.05) * 1e9), kL=kL, kR=kR, probs_ok=probs_ok, map_n=4,
      blinker_dir=0, steering_angle_deg=0.0, v_ego=80.0 / 3.6,
    )
  assert confirmed == (3, 4)

  def _publish_4lane_overpass(pub: K8LaneHintPublisher, now_s: float):
    rx_ns = int((now_s - 0.1) * 1e9)
    snap = {
      "connected": True,
      "session_id": "k8-v4-cam-e2e",
      "generation": 1,
      "items": {
        "navigation_status": {
          "present": True, "sequence": 1, "received_mono_ns": rx_ns,
          "value": {"mode": "guidance", "guidance_active": True, "off_route": False, "route_present": True},
        },
        "lane_current": {
          "present": True, "sequence": 2, "received_mono_ns": rx_ns,
          "value": {
            "visible": True, "count": 4, "distance_m": 450,
            "available": [1, 1, 0, 0], "turn_info": [1, 1, 1, 4], "etc_info": [0, 0, 0, 0],
            "guide_line_color": 0, "road_category": 2,
          },
        },
      },
    }
    payload = _to_ns(build_carrot_navi_payload(snap, publish_mono_ns=int(now_s * 1e9)))
    sm = _FakeSM({"carrotNavi": payload}, {"carrotNavi": now_s - 0.05})
    pub.update(sm, now_s, enabled=True)

  def _make_mid_lane_cs(now_s: float, lane: int, count: int):
    cs = _make_cs(now_s)
    cs.rightLaneLine = 10  # middle lane: both sides white dashed
    cs.leftLaneLine = 10
    cs.vehicleNaviCurrentLane = lane
    cs.vehicleNaviLaneCount = count
    return cs

  def _configure_middle_sides(dh, dL: float, dR: float):
    dh.left.lane_available = True
    dh.left.lane_change_available = True
    dh.left.lane_line_info_raw = 10
    dh.left.lane_line_info_mod = 0
    dh.left.dist_to_edge = dL
    dh.right.lane_available = True
    dh.right.lane_change_available = True
    dh.right.lane_line_info_raw = 10
    dh.right.lane_line_info_mod = 0
    dh.right.dist_to_edge = dR

  cm = _make_carrot_man()
  radar = _make_radar()

  # Step 2: R2 physical contradiction (claims L3/4, but dL=3.4m, dR=6.2m = actually L2/4!) -> BLOCKED!
  mem_blk = _MemParams()
  pub_blk = K8LaneHintPublisher(mem_blk)
  dh_blk = _make_helper(enabled=True, mem=mem_blk)
  _configure_middle_sides(dh_blk, dL=3.4, dR=6.2)
  for step in range(25):
    t_box[0] = 3100.0 + step * 0.05
    _publish_4lane_overpass(pub_blk, t_box[0])
    dh_blk.update(
      _make_mid_lane_cs(t_box[0], confirmed[0], confirmed[1]), SimpleNamespace(), True, 0.1, cm, radar,
      indicator_valid=True, long_active=True, assistant_valid=True, atc_valid=True,
    )
  assert dh_blk.lane_change_state == log.LaneChangeState.off
  assert dh_blk.auto_turn_signal == log.LaneChangeDirection.none

  # Step 3: Consistent L3/4 geometry (dL=5.7m, dR=3.5m) -> L3->L2 escape arms -> blink_policy emits ('lane','left')!
  mem_ok = _MemParams()
  pub_ok = K8LaneHintPublisher(mem_ok)
  dh_ok = _make_helper(enabled=True, mem=mem_ok)
  _configure_middle_sides(dh_ok, dL=5.7, dR=3.5)
  auto_sig = AutomaticSignals()
  reached = False
  blinker_out = None
  for step in range(25):
    t_box[0] = 3200.0 + step * 0.05
    _publish_4lane_overpass(pub_ok, t_box[0])
    desire = dh_ok.update(
      _make_mid_lane_cs(t_box[0], confirmed[0], confirmed[1]), SimpleNamespace(), True, 0.1, cm, radar,
      indicator_valid=True, long_active=True, assistant_valid=True, atc_valid=True,
    )
    if dh_ok.lane_change_state == log.LaneChangeState.laneChangeStarting:
      reached = True
      assert desire == log.Desire.laneChangeLeft
      assert dh_ok.auto_turn_signal == log.LaneChangeDirection.left
      blinker_out = auto_sig.update(
        t_box[0], 2, True, 0.0, "none", "none", str(desire), lane="left",
        speed=80.0 / 3.6, angle=0.0, use_travel=True,
      )
      break
  assert reached, f"Expected laneChangeStarting on L3/4 overpass, got {dh_ok.lane_change_state}"
  assert blinker_out == ("lane", "left")

  # Step 4: Cruise drops OFF (MADS) mid-escape -> immediate abort propagation
  t_box[0] += 0.05
  desire_ab = dh_ok.update(
    _make_mid_lane_cs(t_box[0], confirmed[0], confirmed[1]), SimpleNamespace(), True, 0.1, cm, radar,
    indicator_valid=True, long_active=False, assistant_valid=True, atc_valid=True,
  )
  assert dh_ok.lane_change_state == log.LaneChangeState.off
  assert desire_ab == log.Desire.none
  assert dh_ok.auto_turn_signal == log.LaneChangeDirection.none
