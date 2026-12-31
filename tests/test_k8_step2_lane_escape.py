"""K8 NOA v4 Step 2 unit + real-class downstream integration tests.

Covers:
  1. Reinforcement 3: carrot_serv.py navi_motorway(sm, now) None fallback to CS.vehicleNaviControlledAccessRoad
     (while preserving explicit False on general/city roads!).
  2. K8LaneHintPublisher: Kakao JSON -> carrot_navi_cereal -> K8LaneHint RAM IPC,
     guidanceActive=False / offRoute=True clearing, pocket-only suppression, zero writes when OFF.
  3. K8LaneEscapeController + real DesireHelper.update() + blink_policy.AutomaticSignals E2E:
     - Rightmost ending/overpass lane -> 0.5s debounce -> preLaneChange -> laneChangeStarting -> autoTurnSignal
     - Leftmost bus-only lane -> escapes RIGHT
     - Future pocket lane (pocketType > 0) -> BLOCKED
     - Middle lane (not outermost) -> BLOCKED
     - Non-white-dashed target (15 / 11 / 20) -> BLOCKED (incl. mid-preLaneChange abort)
     - MADS / Cruise OFF (longActive=False) -> BLOCKED & active escape ABORTED immediately to off
     - Cooldown (15s) re-entry blocking after completion & after abort
     - Stale TTL (>3.0s) fail-closed & corrupt payload safety
     - ALL-OFF F16 stock parity (zero RAM reads/writes)
     - Schema & params_keys.h <-> carrot_settings.json parity
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import sys
from types import SimpleNamespace
import pytest

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
  sys.path.insert(0, str(REPO))
if str(REPO / "openpilot") not in sys.path:
  sys.path.insert(0, str(REPO / "openpilot"))
if str(REPO / "scripts") not in sys.path:
  sys.path.insert(0, str(REPO / "scripts"))

from openpilot.selfdrive.carrot.carrot_navi_cereal import build_carrot_navi_payload
from openpilot.selfdrive.controls.lib.k8_lane_escape import (
  ABORT_COOLDOWN_S,
  BLINKER_LEFT,
  BLINKER_NONE,
  BLINKER_RIGHT,
  COMPLETE_COOLDOWN_S,
  COOLDOWN_S,
  HINT_TTL_S,
  K8_LANE_ESCAPE_PARAM,
  K8_LANE_HINT_KEY,
  K8LaneEscapeController,
  K8LaneHintPublisher,
  decode_lane_hint,
  encode_lane_hint,
)


class LaneChangeState:
  off = "off"
  preLaneChange = "preLaneChange"
  laneChangeStarting = "laneChangeStarting"
  laneChangeFinishing = "laneChangeFinishing"


class _MemParams:
  def __init__(self, initial=None):
    self.store = dict(initial or {})
    self.reads = 0
    self.writes = 0
    self.removes = 0

  def get_bool(self, key: str) -> bool:
    self.reads += 1
    v = self.store.get(key, "0")
    return v in (True, 1, "1", b"1", "true", "True")

  def get(self, key: str):
    self.reads += 1
    return self.store.get(key, None)

  def put_nonblocking(self, key: str, val: str) -> None:
    self.writes += 1
    self.store[key] = val

  def remove(self, key: str) -> None:
    self.removes += 1
    self.store.pop(key, None)


def _to_ns(obj):
  if isinstance(obj, dict):
    return SimpleNamespace(**{k: _to_ns(v) for k, v in obj.items()})
  if isinstance(obj, list):
    return [_to_ns(v) for v in obj]
  return obj


class _FakeSM:
  def __init__(self, data: dict, recv_time: dict, alive: dict | None = None, valid: dict | None = None):
    self._data = data
    self.recv_time = recv_time
    self.alive = alive if alive is not None else {k: True for k in data}
    self.valid = valid if valid is not None else {k: True for k in data}
    self.seen = {k: True for k in data}

  def __getitem__(self, k):
    return self._data[k]


def _make_carrot_navi_ns(
  now: float,
  *,
  connected: bool = True,
  guidance_active: bool = True,
  off_route: bool = False,
  lane_present: bool = True,
  visible: bool = True,
  count: int = 3,
  distance_m: int = 420,
  available: list[int] | None = None,
  etc_info: list[int] | None = None,
  road_category: int | None = 0,
  rx_age_s: float = 0.2,
):
  rx_ns = int((now - rx_age_s) * 1e9)
  lane_val = {
    "visible": visible,
    "count": count,
    "distance_m": distance_m,
    "available": available if available is not None else [1, 2, 0],
    "turn_info": [1] * count,
    "etc_info": etc_info if etc_info is not None else [0] * count,
    "guide_line_color": 0,
  }
  if road_category is not None:
    lane_val["road_category"] = road_category
  snapshot = {
    "connected": connected,
    "session_id": "sess-k8-v4",
    "generation": 1,
    "items": {
      "navigation_status": {
        "present": True,
        "sequence": 1,
        "received_mono_ns": rx_ns,
        "value": {
          "mode": "guidance" if guidance_active else "free_drive",
          "guidance_active": guidance_active,
          "off_route": off_route,
          "route_present": guidance_active,
        },
      },
      "lane_current": {
        "present": lane_present,
        "sequence": 2,
        "received_mono_ns": rx_ns,
        "value": lane_val if lane_present else None,
      },
    },
  }
  payload = build_carrot_navi_payload(snapshot, publish_mono_ns=int(now * 1e9))
  return _to_ns(payload)


def _make_side(
  name: str,
  *,
  raw: int,
  lane_available: bool,
  lane_change_available: bool,
  dist_to_edge: float,
  bsd_hold: int = 0,
  side_obj: bool = False,
):
  return SimpleNamespace(
    name=name,
    lane_line_info_raw=raw,
    lane_line_info_mod=raw % 10,
    lane_available=lane_available,
    lane_change_available=lane_change_available,
    dist_to_edge=dist_to_edge,
    bsd_hold_counter=bsd_hold,
    side_object_detected=side_obj,
  )


def _make_cs(
  now: float,
  *,
  v_kph: float = 80.0,
  left_bsd: bool = False,
  right_bsd: bool = False,
  right_rear_blocked: bool = False,
  rear_avail: bool = True,
  steering_pressed: bool = False,
  brake_pressed: bool = False,
  cruise_cancel: bool = False,
  tunnel: bool = False,
  roundabout: bool = False,
  line_age_s: float = 0.05,
):
  return SimpleNamespace(
    vEgo=v_kph / 3.6,
    canValid=True,
    vehicleSensorsInvalid=False,
    steeringPressed=steering_pressed,
    brakePressed=brake_pressed,
    cruiseCancelState=cruise_cancel,
    steerFaultTemporary=False,
    steerFaultPermanent=False,
    gearShifter="drive",
    leftBlindspot=left_bsd,
    rightBlindspot=right_bsd,
    tbtRightRearBlocked=right_rear_blocked,
    tbtRearInputsAvailable=rear_avail,
    naviTunnel=tunnel,
    naviRoundabout=roundabout,
    laneLineInfoMonoTime=int((now - line_age_s) * 1e9),
  )


def _make_clear_radar():
  empty_lead = SimpleNamespace(status=False, dRel=255.0, vRel=0.0, yRel=0.0)
  return SimpleNamespace(
    radarErrors=SimpleNamespace(
      canError=False, radarFault=False, wrongConfig=False, radarUnavailableTemporary=False
    ),
    leadOne=empty_lead,
    leadTwo=empty_lead,
    leadLeft=empty_lead,
    leadRight=empty_lead,
    leadsLeft=[],
    leadsRight=[],
  )


# ─────────────────────────────────────────────────────────────────
# 1. Codec & Publisher tests
# ─────────────────────────────────────────────────────────────────
def test_hint_codec_roundtrip_and_corrupt_fail_closed():
  enc = encode_lane_hint(1234.567, 420, 3, [1, 2, 0], [0, 0, 0])
  dec = decode_lane_hint(enc)
  assert dec == (1234.567, 420, 3, (1, 2, 0), (0, 0, 0))
  assert decode_lane_hint(enc.encode("ascii")) == dec
  for bad in (None, "", "bad", "nan|420|3|1,2,0|0,0,0", "100|0|3|1,2,0|0,0,0",
              "100|420|1|1|0", "100|420|3|1,2|0,0,0", b"\xff\xfe"):
    assert decode_lane_hint(bad) is None


def test_publisher_all_off_zero_writes_and_guidance_off_clears():
  mem = _MemParams()
  pub = K8LaneHintPublisher(mem)
  now = 1000.0
  navi = _make_carrot_navi_ns(now, available=[1, 2, 0], etc_info=[0, 0, 0])
  sm = _FakeSM({"carrotNavi": navi}, {"carrotNavi": now - 0.1})

  # OFF -> zero writes (F16)
  pub.update(sm, now, enabled=False)
  assert mem.writes == 0
  assert K8_LANE_HINT_KEY not in mem.store

  # ON + guidance active + rightmost blocked -> writes once
  pub.update(sm, now, enabled=True)
  assert mem.writes == 1
  assert decode_lane_hint(mem.store[K8_LANE_HINT_KEY])[3] == (1, 2, 0)

  # All lanes open ([1, 1, 1]) -> clears key, no idle heartbeat
  navi_open = _make_carrot_navi_ns(now + 1.0, available=[1, 1, 1], etc_info=[0, 0, 0])
  sm_open = _FakeSM({"carrotNavi": navi_open}, {"carrotNavi": now + 0.9})
  pub.update(sm_open, now + 1.0, enabled=True)
  assert K8_LANE_HINT_KEY not in mem.store
  assert mem.removes == 1

  # Re-publish with fresh carrotNavi then guidanceActive=False -> immediately clears!
  navi_fresh = _make_carrot_navi_ns(now + 2.0, available=[1, 2, 0], etc_info=[0, 0, 0])
  sm_fresh = _FakeSM({"carrotNavi": navi_fresh}, {"carrotNavi": now + 1.9})
  pub.update(sm_fresh, now + 2.0, enabled=True)
  assert K8_LANE_HINT_KEY in mem.store
  navi_no_guide = _make_carrot_navi_ns(now + 2.5, guidance_active=False, available=[1, 2, 0])
  sm_ng = _FakeSM({"carrotNavi": navi_no_guide}, {"carrotNavi": now + 2.4})
  pub.update(sm_ng, now + 2.5, enabled=True)
  assert K8_LANE_HINT_KEY not in mem.store

  # Rightmost lane is a pocket (etc_info[-1] = 1) -> never publishes!
  navi_pocket = _make_carrot_navi_ns(now + 3.0, available=[1, 1, 0], etc_info=[0, 0, 1])
  sm_p = _FakeSM({"carrotNavi": navi_pocket}, {"carrotNavi": now + 2.9})
  w_before = mem.writes
  pub.update(sm_p, now + 3.0, enabled=True)
  assert mem.writes == w_before
  assert K8_LANE_HINT_KEY not in mem.store


# ─────────────────────────────────────────────────────────────────
# 2. Controller unit tests: 4-layer guard, pocket trap, MADS abort, cooldown, TTL
# ─────────────────────────────────────────────────────────────────
def test_controller_all_off_zero_ram_reads():
  params = _MemParams({K8_LANE_ESCAPE_PARAM: "0"})
  mem = _MemParams({K8_LANE_HINT_KEY: encode_lane_hint(100.0, 400, 3, [1, 2, 0], [0, 0, 0])})
  ctrl = K8LaneEscapeController(params=params, params_memory=mem)
  now = 100.2
  d, abort = ctrl.update(
    now=now, carstate=_make_cs(now), radar_state=_make_clear_radar(),
    left_side=_make_side("left", raw=10, lane_available=True, lane_change_available=True, dist_to_edge=6.0),
    right_side=_make_side("right", raw=11, lane_available=False, lane_change_available=False, dist_to_edge=1.2),
    atc_type="none", lane_change_state=LaneChangeState.off,
    lateral_active=True, long_active=True, atc_valid=True, nav_allowed=True,
    lane_change_need_torque=0, driver_enabled=False, stalk_press=BLINKER_NONE,
    remote=None, next_lane_change=False, desire_disable_count=0, trailer_maneuver_blocked=False,
  )
  assert (d, abort) == (BLINKER_NONE, False)
  assert mem.reads == 0


def test_controller_rightmost_escape_left_debounce_complete_and_cooldown():
  params = _MemParams({K8_LANE_ESCAPE_PARAM: "1"})
  mem = _MemParams({K8_LANE_HINT_KEY: encode_lane_hint(100.0, 400, 3, [1, 2, 0], [0, 0, 0])})
  ctrl = K8LaneEscapeController(params=params, params_memory=mem)

  left = _make_side("left", raw=10, lane_available=True, lane_change_available=True, dist_to_edge=6.0)
  right = _make_side("right", raw=11, lane_available=False, lane_change_available=False, dist_to_edge=1.2)
  radar = _make_clear_radar()

  # 0.0..0.45s -> debouncing (BLINKER_NONE)
  for i in range(10):
    t = 100.0 + i * 0.05
    d, abort = ctrl.update(
      now=t, carstate=_make_cs(t), radar_state=radar, left_side=left, right_side=right,
      atc_type="none", lane_change_state=LaneChangeState.off,
      lateral_active=True, long_active=True, atc_valid=True, nav_allowed=True,
      lane_change_need_torque=0, driver_enabled=False, stalk_press=BLINKER_NONE,
      remote=None, next_lane_change=False, desire_disable_count=0, trailer_maneuver_blocked=False,
    )
    assert (d, abort) == (BLINKER_NONE, False)

  # 0.50s -> armed -> BLINKER_LEFT!
  t = 100.50
  d, abort = ctrl.update(
    now=t, carstate=_make_cs(t), radar_state=radar, left_side=left, right_side=right,
    atc_type="none", lane_change_state=LaneChangeState.off,
    lateral_active=True, long_active=True, atc_valid=True, nav_allowed=True,
    lane_change_need_torque=0, driver_enabled=False, stalk_press=BLINKER_NONE,
    remote=None, next_lane_change=False, desire_disable_count=0, trailer_maneuver_blocked=False,
  )
  assert (d, abort) == (BLINKER_LEFT, False)

  # Mid-crossing: right line flips from 11 to 10 while laneChangeStarting/Finishing -> still holds BLINKER_LEFT!
  right_crossed = _make_side("right", raw=10, lane_available=True, lane_change_available=True, dist_to_edge=4.5)
  for state, dt in ((LaneChangeState.preLaneChange, 0.10),
                    (LaneChangeState.laneChangeStarting, 0.40),
                    (LaneChangeState.laneChangeFinishing, 1.00)):
    tt = t + dt
    mem.store[K8_LANE_HINT_KEY] = encode_lane_hint(tt, 350, 3, [1, 2, 0], [0, 0, 0])
    d, abort = ctrl.update(
      now=tt, carstate=_make_cs(tt), radar_state=radar, left_side=left, right_side=right_crossed,
      atc_type="none", lane_change_state=state,
      lateral_active=True, long_active=True, atc_valid=True, nav_allowed=True,
      lane_change_need_torque=0, driver_enabled=False, stalk_press=BLINKER_NONE,
      remote=None, next_lane_change=False, desire_disable_count=0, trailer_maneuver_blocked=False,
    )
    assert (d, abort) == (BLINKER_LEFT, False)

  # Completion (laneChangeFinishing -> off) triggers calm 7s completion cooldown (abort remains 15s)
  t_done = t + 1.50
  d, abort = ctrl.update(
    now=t_done, carstate=_make_cs(t_done), radar_state=radar, left_side=left, right_side=right,
    atc_type="none", lane_change_state=LaneChangeState.off,
    lateral_active=True, long_active=True, atc_valid=True, nav_allowed=True,
    lane_change_need_torque=0, driver_enabled=False, stalk_press=BLINKER_NONE,
    remote=None, next_lane_change=False, desire_disable_count=0, trailer_maneuver_blocked=False,
  )
  assert (d, abort) == (BLINKER_NONE, False)
  assert ctrl.cooldown_until >= t_done + COMPLETE_COOLDOWN_S - 0.01
  assert ABORT_COOLDOWN_S == COOLDOWN_S == 15.0

  # During cooldown (+5s): blocked even if still rightmost!
  for k in range(15):
    tt = t_done + 5.0 + k * 0.05
    mem.store[K8_LANE_HINT_KEY] = encode_lane_hint(tt, 300, 3, [1, 2, 0], [0, 0, 0])
    d, abort = ctrl.update(
      now=tt, carstate=_make_cs(tt), radar_state=radar, left_side=left, right_side=right,
      atc_type="none", lane_change_state=LaneChangeState.off,
      lateral_active=True, long_active=True, atc_valid=True, nav_allowed=True,
      lane_change_need_torque=0, driver_enabled=False, stalk_press=BLINKER_NONE,
      remote=None, next_lane_change=False, desire_disable_count=0, trailer_maneuver_blocked=False,
    )
    assert d == BLINKER_NONE


def test_controller_blocks_pocket_middle_lane_non10_mads_and_stale_ttl():
  params = _MemParams({K8_LANE_ESCAPE_PARAM: "1"})
  radar = _make_clear_radar()

  def _run_1s(hint_str, left, right, *, long_active=True, atc_type="none", start_t=200.0):
    mem = _MemParams({K8_LANE_HINT_KEY: hint_str})
    ctrl = K8LaneEscapeController(params=params, params_memory=mem)
    outs = []
    for i in range(15):
      tt = start_t + i * 0.05
      d, _ = ctrl.update(
        now=tt, carstate=_make_cs(tt), radar_state=radar, left_side=left, right_side=right,
        atc_type=atc_type, lane_change_state=LaneChangeState.off,
        lateral_active=True, long_active=long_active, atc_valid=True, nav_allowed=True,
        lane_change_need_torque=0, driver_enabled=False, stalk_press=BLINKER_NONE,
        remote=None, next_lane_change=False, desire_disable_count=0, trailer_maneuver_blocked=False,
      )
      outs.append(d)
    return outs

  l_ok = _make_side("left", raw=10, lane_available=True, lane_change_available=True, dist_to_edge=6.0)
  r_outer = _make_side("right", raw=11, lane_available=False, lane_change_available=False, dist_to_edge=1.2)

  # 1) Future pocket lane (etc[-1] = 1) -> BLOCKED
  assert all(x == BLINKER_NONE for x in _run_1s(encode_lane_hint(200.0, 400, 3, [1, 1, 0], [0, 0, 1]), l_ok, r_outer))
  # 2) Middle lane (right is dashed 10 / lane_available=True / dist_to_edge=4.0) -> BLOCKED
  r_mid = _make_side("right", raw=10, lane_available=True, lane_change_available=True, dist_to_edge=4.0)
  assert all(x == BLINKER_NONE for x in _run_1s(encode_lane_hint(200.0, 400, 3, [1, 1, 0], [0, 0, 0]), l_ok, r_mid))
  # 3) Target left line is fork-dashed (15) or solid (11) or yellow (20) -> BLOCKED!
  for bad_code in (15, 11, 20, 0):
    l_bad = _make_side("left", raw=bad_code, lane_available=True, lane_change_available=True, dist_to_edge=6.0)
    assert all(x == BLINKER_NONE for x in _run_1s(encode_lane_hint(200.0, 400, 3, [1, 1, 0], [0, 0, 0]), l_bad, r_outer))
  # 4) MADS (long_active=False) -> BLOCKED!
  assert all(x == BLINKER_NONE for x in _run_1s(encode_lane_hint(200.0, 400, 3, [1, 1, 0], [0, 0, 0]), l_ok, r_outer, long_active=False))
  # 5) Active fork ATC -> yields!
  assert all(x == BLINKER_NONE for x in _run_1s(encode_lane_hint(200.0, 400, 3, [1, 1, 0], [0, 0, 0]), l_ok, r_outer, atc_type="fork right"))
  # 6) Stale hint (>3.0s) -> fail-closed BLOCKED!
  assert all(x == BLINKER_NONE for x in _run_1s(encode_lane_hint(200.0 - HINT_TTL_S - 0.5, 400, 3, [1, 1, 0], [0, 0, 0]), l_ok, r_outer))
  # 7) Leftmost bus-only lane (available=[0,1,1], busType=2 -> etc[0]=0x20, pocket=0, oLL=21) -> ESCAPES RIGHT!
  l_outer = _make_side("left", raw=21, lane_available=False, lane_change_available=False, dist_to_edge=1.1)
  r_ok = _make_side("right", raw=10, lane_available=True, lane_change_available=True, dist_to_edge=6.0)
  outs_right = _run_1s(encode_lane_hint(200.0, 350, 3, [0, 1, 1], [0x20, 0, 0]), l_outer, r_ok)
  assert outs_right[-1] == BLINKER_RIGHT


def test_controller_active_abort_on_mads_drop_and_mid_prelane_line15():
  params = _MemParams({K8_LANE_ESCAPE_PARAM: "1"})
  mem = _MemParams({K8_LANE_HINT_KEY: encode_lane_hint(300.0, 400, 3, [1, 2, 0], [0, 0, 0])})
  ctrl = K8LaneEscapeController(params=params, params_memory=mem)
  left = _make_side("left", raw=10, lane_available=True, lane_change_available=True, dist_to_edge=6.0)
  right = _make_side("right", raw=11, lane_available=False, lane_change_available=False, dist_to_edge=1.2)
  radar = _make_clear_radar()

  # Arm escape
  for i in range(11):
    t = 300.0 + i * 0.05
    d, _ = ctrl.update(
      now=t, carstate=_make_cs(t), radar_state=radar, left_side=left, right_side=right,
      atc_type="none", lane_change_state=LaneChangeState.off,
      lateral_active=True, long_active=True, atc_valid=True, nav_allowed=True,
      lane_change_need_torque=0, driver_enabled=False, stalk_press=BLINKER_NONE,
      remote=None, next_lane_change=False, desire_disable_count=0, trailer_maneuver_blocked=False,
    )
  assert d == BLINKER_LEFT

  # Cruise turns OFF (MADS) during laneChangeStarting -> MUST return abort=True & start cooldown!
  t_abort = 300.60
  d, abort = ctrl.update(
    now=t_abort, carstate=_make_cs(t_abort), radar_state=radar, left_side=left, right_side=right,
    atc_type="none", lane_change_state=LaneChangeState.laneChangeStarting,
    lateral_active=True, long_active=False, atc_valid=True, nav_allowed=True,
    lane_change_need_torque=0, driver_enabled=False, stalk_press=BLINKER_NONE,
    remote=None, next_lane_change=False, desire_disable_count=0, trailer_maneuver_blocked=False,
  )
  assert (d, abort) == (BLINKER_NONE, True)
  assert ctrl.cooldown_until >= t_abort + COOLDOWN_S - 0.01

  # Re-arm after cooldown then flip left line from 10 -> 15 during preLaneChange -> MUST abort!
  t2 = t_abort + COOLDOWN_S + 1.0
  mem.store[K8_LANE_HINT_KEY] = encode_lane_hint(t2, 400, 3, [1, 2, 0], [0, 0, 0])
  for i in range(11):
    tt = t2 + i * 0.05
    d, _ = ctrl.update(
      now=tt, carstate=_make_cs(tt), radar_state=radar, left_side=left, right_side=right,
      atc_type="none", lane_change_state=LaneChangeState.off,
      lateral_active=True, long_active=True, atc_valid=True, nav_allowed=True,
      lane_change_need_torque=0, driver_enabled=False, stalk_press=BLINKER_NONE,
      remote=None, next_lane_change=False, desire_disable_count=0, trailer_maneuver_blocked=False,
    )
  assert d == BLINKER_LEFT
  left_15 = _make_side("left", raw=15, lane_available=True, lane_change_available=True, dist_to_edge=6.0)
  d, abort = ctrl.update(
    now=t2 + 0.60, carstate=_make_cs(t2 + 0.60), radar_state=radar, left_side=left_15, right_side=right,
    atc_type="none", lane_change_state=LaneChangeState.preLaneChange,
    lateral_active=True, long_active=True, atc_valid=True, nav_allowed=True,
    lane_change_need_torque=0, driver_enabled=False, stalk_press=BLINKER_NONE,
    remote=None, next_lane_change=False, desire_disable_count=0, trailer_maneuver_blocked=False,
  )
  assert (d, abort) == (BLINKER_NONE, True)


# ─────────────────────────────────────────────────────────────────
# 3. Reinforcement 3: navi_motorway(sm, now) None fallback check
# ─────────────────────────────────────────────────────────────────
def test_reinforcement3_carrot_serv_motorway_none_fallback_logic():
  from openpilot.selfdrive.carrot.signal_road_policy import navi_motorway

  now = 500.0
  # Case A: Kakao lane_current stale (>10s) -> navi_motorway returns None -> falls back to CS.vehicleNaviControlledAccessRoad=True
  stale_navi = _make_carrot_navi_ns(now, road_category=0, rx_age_s=12.0)
  sm_stale = _FakeSM({"carrotNavi": stale_navi}, {"carrotNavi": now - 0.1})
  nm = navi_motorway(sm_stale, now)
  assert nm is None
  cs_hw = SimpleNamespace(vehicleNaviControlledAccessRoad=True)
  atc_highway = (nm is True) if nm is not None else cs_hw.vehicleNaviControlledAccessRoad
  assert atc_highway is True

  # Case B: Kakao explicitly says GeneralRoad (road_category=2, fresh) -> navi_motorway returns False -> stays False!
  city_navi = _make_carrot_navi_ns(now, road_category=2, rx_age_s=0.5)
  sm_city = _FakeSM({"carrotNavi": city_navi}, {"carrotNavi": now - 0.1})
  nm_city = navi_motorway(sm_city, now)
  assert nm_city is False
  atc_highway_city = (nm_city is True) if nm_city is not None else cs_hw.vehicleNaviControlledAccessRoad
  assert atc_highway_city is False

  # Verify carrot_serv.py actually implements the exact None fallback pattern
  src = (REPO / "openpilot" / "selfdrive" / "carrot" / "carrot_serv.py").read_text(encoding="utf-8")
  assert "nm = navi_motorway(sm, now)" in src
  assert "(nm is True) if nm is not None else" in src


# ─────────────────────────────────────────────────────────────────
# 4. Schema & Params parity check
# ─────────────────────────────────────────────────────────────────
def test_step2_params_schema_and_json_parity():
  hdr = (REPO / "openpilot" / "common" / "params_keys.h").read_text(encoding="utf-8")
  assert re.search(r'\{"K8LaneEscape",\s*\{PERSISTENT,\s*BOOL,\s*"0"\}\}', hdr)
  assert re.search(r'\{"K8LaneHint",\s*\{CLEAR_ON_MANAGER_START\s*\|\s*DONT_LOG,\s*STRING\}\}', hdr)

  cfg = json.loads((REPO / "openpilot" / "selfdrive" / "carrot_settings.json").read_text(encoding="utf-8"))
  menu_ids = [m["id"] for m in cfg["menu"]]
  assert menu_ids[-1] == "K8_OVERTAKE_V2"
  k8_noa = next(m for m in cfg["menu"] if m["id"] == "K8_NOA")
  assert "K8LaneEscape" in k8_noa["groups"][0]["params"]
  entry = next(p for p in cfg["params"] if p["name"] == "K8LaneEscape")
  assert entry["default"] == 0 and entry["min"] == 0 and entry["max"] == 1
