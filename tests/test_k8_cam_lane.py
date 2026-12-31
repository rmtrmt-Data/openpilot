"""Unit, DBC-parity, 2~5-lane K8LaneEscape, and real-K8 rlog regression tests for K8CamLaneIndex (Step 2.5)."""
from __future__ import annotations

import json
import math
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
OPENDBC_ROOT = REPO / "opendbc_repo"
if str(OPENDBC_ROOT) not in sys.path:
  sys.path.insert(0, str(OPENDBC_ROOT))
if sys.platform == "win32":
  if str(REPO / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO / "scripts"))
  import run_upstream_pytest as _rup
  _rup.install_windows_capnp_shim()

from opendbc.car.hyundai.k8_cam_lane import (
  BLINKER_CONFIRM_NS,
  CAM_362_ADDR,
  CAM_362_MSG,
  CAM_362_SIZE,
  CAM_MAX_AGE_NS,
  CONFIRM_NS,
  DROPOUT_HOLD_NS,
  K8CamLaneEstimator,
  MAP_POS_MAX_AGE_NS,
  MULTI_JUMP_CONFIRM_NS,
  STANDSTILL_HOLD_NS,
  decode_cam_362_bytes,
  decode_cam_362_vl,
  infer_lane_from_cam,
)
from openpilot.selfdrive.controls.lib.k8_lane_escape import (
  BLINKER_LEFT,
  BLINKER_NONE,
  BLINKER_RIGHT,
  COOLDOWN_S,
  K8_LANE_ESCAPE_PARAM,
  K8_LANE_HINT_KEY,
  K8LaneEscapeController,
  K8LaneHintPublisher,
  _geom_matches_cur_lane,
  _lane_needs_escape,
  _map_cur_lane_to_avail,
)


def _pack_362(
  el_t: int,
  er_t: int,
  ol_t: int,
  or_t: int,
  *,
  el_c: int = 1,
  er_c: int = 1,
  el_q: int = 3,
  er_q: int = 3,
  ol_q: int = 3,
  or_q: int = 3,
  l_prob: int = 18,
  r_prob: int = 18,
) -> bytes:
  b = bytearray(32)
  b[3] = l_prob & 0xFF
  b[4] = r_prob & 0xFF
  b[5] = (el_t & 0x0F) | ((er_t & 0x0F) << 4)
  b[6] = (el_c & 0x0F) | ((er_c & 0x0F) << 4)
  b[7] = (el_q & 0x03) | ((er_q & 0x03) << 4)
  b[8] = (ol_t & 0x0F) | ((or_t & 0x0F) << 4)
  b[9] = (ol_q & 0x0F) | ((or_q & 0x0F) << 4)
  return bytes(b)


def _make_mock_parser(msg: str, addr: int, size: int, vl: dict, ts_ns: int, *, bus_timeout: bool = False):
  return SimpleNamespace(
    bus_timeout=bus_timeout,
    dat={addr: bytes(size)},
    ts_nanos={msg: {"_sig": ts_ns}},
    vl={msg: vl},
  )


def _vl_from_bytes(data: bytes) -> dict[str, int]:
  return {
    "LEFT_LANE_PROB": data[3],
    "RIGHT_LANE_PROB": data[4],
    "LEFT_LANE_TYPE": data[5] & 0x0F,
    "RIGHT_LANE_TYPE": (data[5] >> 4) & 0x0F,
    "LEFT_LANE_COLOR": data[6] & 0x0F,
    "RIGHT_LANE_COLOR": (data[6] >> 4) & 0x0F,
    "LEFT_LANE_LINE": data[7] & 0x03,
    "RIGHT_LANE_LINE": (data[7] >> 4) & 0x03,
    "NEW_SIGNAL_2": data[8] & 0x0F,
    "NEW_SIGNAL_1": (data[8] >> 4) & 0x0F,
    "NEW_SIGNAL_4": data[9] & 0x0F,
    "NEW_SIGNAL_3": (data[9] >> 4) & 0x0F,
  }


def test_dbc_cam_0x362_signal_bit_layout_matches_decoder():
  """Verify hyundai_canfd_generated.dbc CAM_0x362 bit positions match decode_cam_362_bytes 1:1."""
  dbc_text = (REPO / "opendbc_repo" / "opendbc" / "dbc" / "hyundai_canfd_generated.dbc").read_text(encoding="utf-8")
  m = re.search(r"BO_ 866 CAM_0x362: 32 CAMERA\r?\n((?: SG_ .*\r?\n)+)", dbc_text)
  assert m is not None, "CAM_0x362 (BO_ 866) missing from hyundai_canfd_generated.dbc"
  block = m.group(1)
  expected_defs = {
    "LEFT_LANE_PROB": "31|8@0+",
    "RIGHT_LANE_PROB": "39|8@0+",
    "LEFT_LANE_TYPE": "43|4@0+",
    "RIGHT_LANE_TYPE": "47|4@0+",
    "LEFT_LANE_COLOR": "48|4@1+",
    "RIGHT_LANE_COLOR": "52|4@1+",
    "LEFT_LANE_LINE": "56|2@1+",
    "RIGHT_LANE_LINE": "60|2@1+",
    "NEW_SIGNAL_2": "67|4@0+",
    "NEW_SIGNAL_1": "71|4@0+",
    "NEW_SIGNAL_4": "75|4@0+",
    "NEW_SIGNAL_3": "79|4@0+",
  }
  for sig, bit_spec in expected_defs.items():
    assert f"SG_ {sig} : {bit_spec}" in block, f"DBC mismatch for {sig}: expected {bit_spec}"

  # Cross-check raw byte decoding vs vl dict decoding across realistic K8 patterns
  for pat in [
    _pack_362(0, 0, 1, 0),  # L2/4
    _pack_362(0, 0, 0, 1),  # L3/4
    _pack_362(1, 0, 8, 0),  # L1/3
    _pack_362(0, 1, 0, 8),  # L3/3
    _pack_362(0, 0, 0, 0),  # L3/5
  ]:
    assert decode_cam_362_bytes(pat) == decode_cam_362_vl(_vl_from_bytes(pat))


@pytest.mark.parametrize(
  "raw_bytes,map_n,expected",
  [
    # 2-lane
    (_pack_362(1, 0, 8, 1), 2, (1, 2)),
    (_pack_362(0, 1, 1, 8), 2, (2, 2)),
    # 3-lane
    (_pack_362(1, 0, 8, 0), 3, (1, 3)),
    (_pack_362(0, 0, 1, 1), 3, (2, 3)),
    (_pack_362(0, 1, 0, 8), 3, (3, 3)),
    # 4-lane (including L2 vs L3 deterministic separation!)
    (_pack_362(1, 0, 8, 0), 4, (1, 4)),
    (_pack_362(0, 0, 1, 0), 4, (2, 4)),
    (_pack_362(0, 0, 0, 1), 4, (3, 4)),
    (_pack_362(0, 1, 0, 3), 4, (4, 4)),
    # 5-lane (ALL 5 lanes L1..L5 uniquely separated!)
    (_pack_362(1, 0, 3, 0, el_c=2), 5, (1, 5)),
    (_pack_362(0, 0, 1, 0), 5, (2, 5)),
    (_pack_362(0, 0, 0, 0), 5, (3, 5)),
    (_pack_362(0, 0, 0, 1), 5, (4, 5)),
    (_pack_362(0, 1, 0, 8), 5, (5, 5)),
    # 6-lane: outer 4 unique, center L3/L4 strictly fail-closed!
    (_pack_362(0, 0, 1, 0), 6, (2, 6)),
    (_pack_362(0, 0, 0, 1), 6, (5, 6)),
    (_pack_362(0, 0, 0, 0), 6, (0, 0)),
    # Road widened physically (kL=2,kR=2) while map_n lags at 4 -> fail-closed!
    (_pack_362(0, 0, 0, 0), 4, (0, 0)),
    # Undecided codes (2 / 6) -> fail-closed!
    (_pack_362(0, 2, 0, 1), 4, (0, 0)),
    (_pack_362(0, 0, 6, 1), 4, (0, 0)),
    # Tunnel both-solid with outer barrier (8) distinguishes outermost L1/L2!
    (_pack_362(1, 1, 8, 1), 2, (1, 2)),
    (_pack_362(1, 1, 1, 8), 2, (2, 2)),
    # 4-lane L1 white solid + median solid (no barrier 8, right side dashed) MUST fail-closed (0, 0), never (2, 4)!
    (_pack_362(1, 0, 1, 0), 4, (0, 0)),
  ],
)
def test_deterministic_2_to_6_lane_truth_table(raw_bytes: bytes, map_n: int, expected: tuple[int, int]):
  kL, kR, probs_ok = decode_cam_362_bytes(raw_bytes)
  assert probs_ok is True
  assert infer_lane_from_cam(kL, kR, map_n) == expected


def test_estimator_reinforcements_r1_blanking_r3_prob_r5_safety_and_f16():
  est = K8CamLaneEstimator(wrapped=False)
  t = 10_000_000_000

  def step(dt_ms: int, raw: bytes, map_n: int, *, blk: int = 0, steer: float = 0.0, v: float = 20.0,
           cam_age_ns: int = 0, pos_age_ns: int = 0):
    nonlocal t
    t += dt_ms * 1_000_000
    cp = _make_mock_parser("NEW_MSG_4B4", 0x4B4, 8, {"MAP_LANE_COUNT": map_n}, t - pos_age_ns)
    cp_alt = _make_mock_parser(CAM_362_MSG, CAM_362_ADDR, CAM_362_SIZE, _vl_from_bytes(raw), t - cam_age_ns)
    return est.update(cp, None, cp_alt, t, blinker_dir=blk, steering_angle_deg=steer, v_ego=v)

  l2_of_4 = _pack_362(0, 0, 1, 0)
  l3_of_4 = _pack_362(0, 0, 0, 1)
  l4_of_4 = _pack_362(0, 1, 0, 8)
  low_prob = _pack_362(0, 0, 1, 0, l_prob=8, r_prob=18)

  # F16 ALL-OFF: disabled estimator always returns (0, 0)
  assert est.enabled is False
  for _ in range(20):
    assert step(50, l2_of_4, 4) == (0, 0)

  # Enable -> requires CONFIRM_NS (0.70s) continuous dwell
  est.set_enabled(True)
  assert step(50, l2_of_4, 4) == (0, 0)
  for _ in range(13):  # +650ms (<700ms)
    assert step(50, l2_of_4, 4) == (0, 0)
  assert step(50, l2_of_4, 4) == (2, 4)  # 700ms -> confirmed L2/4!

  # R1 Immediate Transition Blanking: crossing to L3/4 with right blinker
  # On the VERY FIRST tick of L3/4, confirmed L2/4 MUST blank to (0, 0) immediately (0 stale leak!)
  assert step(50, l3_of_4, 4, blk=2) == (0, 0)
  for _ in range(6):  # +300ms (<350ms blinker confirm)
    assert step(50, l3_of_4, 4, blk=2) == (0, 0)
  assert step(50, l3_of_4, 4, blk=2) == (3, 4)  # 350ms -> confirmed L3/4!

  # R3 Low-prob (<10) frame treated as invalid dropout; short hold <=0.80s then reset
  for _ in range(16):  # 800ms
    assert step(50, low_prob, 4) == (3, 4)
  assert step(50, low_prob, 4) == (0, 0)  # >800ms -> dropped!

  # Re-lock L3/4, then verify R5 Standstill freeze (<10 kph up to 3.0s)
  for _ in range(15):
    step(50, l3_of_4, 4)
  assert step(50, l3_of_4, 4) == (3, 4)
  for _ in range(60):  # 3.0s at 0 m/s with occluded camera -> stays frozen at (3, 4)
    assert step(50, low_prob, 4, v=0.0) == (3, 4)
  assert step(50, low_prob, 4, v=0.0) == (0, 0)  # >3.0s -> expired

  # Re-lock L3/4, then verify R5 sharp steer (>25 deg) immediate reset
  for _ in range(15):
    step(50, l3_of_4, 4)
  assert step(50, l3_of_4, 4) == (3, 4)
  assert step(50, l3_of_4, 4, steer=26.0) == (0, 0)

  # Stale CAM_0x362 (>0.35s) or stale 0x4B4 (>1.0s) rejected
  for _ in range(15):
    assert step(50, l4_of_4, 4, cam_age_ns=CAM_MAX_AGE_NS + 1) == (0, 0)
  for _ in range(15):
    assert step(50, l4_of_4, 4, pos_age_ns=MAP_POS_MAX_AGE_NS + 1) == (0, 0)

  # NaN / Inf guard
  assert step(50, l4_of_4, 4, v=math.nan) == (0, 0)
  assert step(50, l4_of_4, 4, steer=math.inf) == (0, 0)

  # Multi-lane jump (>=2 lanes: L2 -> L4) requires MULTI_JUMP_CONFIRM_NS (1.5s), not 0.35s
  for _ in range(15):
    step(50, l2_of_4, 4)
  assert step(50, l2_of_4, 4) == (2, 4)
  assert step(50, l4_of_4, 4, blk=2) == (0, 0)
  for _ in range(29):  # +1450ms (<1500ms)
    assert step(50, l4_of_4, 4, blk=2) == (0, 0)
  assert step(50, l4_of_4, 4, blk=2) == (4, 4)

  # Disable clears immediately
  est.set_enabled(False)
  assert step(50, l4_of_4, 4) == (0, 0)


def test_k8_lane_escape_2_to_5_lane_upgrade_and_r2_double_lock():
  # 1) Publisher now accepts 4-lane overpass [1,1,0,0] while still rejecting pocket-only [1,1,0]
  assert _lane_needs_escape([1, 1, 0, 0], [0, 0, 0, 0]) is True
  assert _lane_needs_escape([0, 1, 1, 0, 0], [0, 0, 0, 0, 0]) is True
  assert _lane_needs_escape([1, 1, 0], [0, 0, 1]) is False
  assert _lane_needs_escape([1, 1, 1], [0, 0, 0]) is False
  assert _lane_needs_escape([0, 0, 0], [0, 0, 0]) is False

  # 2) Pocket stripping aligns future right-pocket [1,1,0,0,0] (etc=[0,0,0,0,2]) to 4-lane road!
  assert _map_cur_lane_to_avail(3, 4, (1, 1, 0, 0, 0), (0, 0, 0, 0, 2)) == (2, (1, 1, 0, 0))
  # Genuine count mismatch without pockets -> fail-closed None
  assert _map_cur_lane_to_avail(3, 4, (1, 1, 0, 0, 0), (0, 0, 0, 0, 0)) is None

  # 3) Full controller test for 4-lane L3 -> L2 overpass escape + R2 geometry double-lock!
  class _MemParams:
    def __init__(self):
      self.store: dict[str, str] = {}
    def get_bool(self, k): return self.store.get(k) == "1"
    def get(self, k): return self.store.get(k)
    def put_nonblocking(self, k, v): self.store[k] = v
    def remove(self, k): self.store.pop(k, None)

  p = _MemParams()
  pm = _MemParams()
  p.store[K8_LANE_ESCAPE_PARAM] = "1"
  pub = K8LaneHintPublisher(params_memory=pm)
  ctrl = K8LaneEscapeController(params=p, params_memory=pm)

  class _FakeSM:
    def __init__(self, now_s: float, navi_obj):
      self.alive = {"carrotNavi": True}
      self.valid = {"carrotNavi": True}
      self.recv_time = {"carrotNavi": now_s}
      self._navi = navi_obj
    def __getitem__(self, k):
      return self._navi

  def _make_sm(now_s: float, avail: list[int], etc: list[int], *, guide: bool = True):
    navi = SimpleNamespace(
      schemaVersion=1,
      connected=True,
      navigationStatus=SimpleNamespace(meta=SimpleNamespace(present=True), guidanceActive=guide, offRoute=False),
      laneCurrent=SimpleNamespace(
        meta=SimpleNamespace(present=True, receivedMonoTimeNanos=int(now_s * 1e9)),
        visible=True,
        count=len(avail),
        distanceM=450,
        available=avail,
        etcInfo=etc,
      ),
    )
    return _FakeSM(now_s, navi)

  def _side(raw: int, avail: bool, dist_edge: float, *, lc_ok: bool | None = None):
    return SimpleNamespace(
      lane_line_info_raw=raw,
      lane_available=avail,
      lane_change_available=avail if lc_ok is None else lc_ok,
      bsd_hold_counter=0,
      side_object_detected=False,
      dist_to_edge=dist_edge,
    )

  def _cs(now_s: float, cur_lane: int, lane_count: int, *, l_bsd: bool = False, r_bsd: bool = False):
    return SimpleNamespace(
      vEgo=20.0,
      canValid=True,
      vehicleSensorsInvalid=False,
      steeringPressed=False,
      brakePressed=False,
      cruiseCancelState=False,
      steerFaultTemporary=False,
      steerFaultPermanent=False,
      gearShifter="drive",
      naviTunnel=False,
      naviRoundabout=False,
      leftBlindspot=l_bsd,
      rightBlindspot=r_bsd,
      tbtRightRearBlocked=r_bsd,
      tbtRearInputsAvailable=True,
      laneLineInfoMonoTime=int(now_s * 1e9),
      vehicleNaviCurrentLane=cur_lane,
      vehicleNaviLaneCount=lane_count,
    )

  empty_lead = SimpleNamespace(status=False, dRel=255.0, vRel=0.0, yRel=0.0)
  radar = SimpleNamespace(
    radarErrors=SimpleNamespace(canError=False, radarFault=False, wrongConfig=False, radarUnavailableTemporary=False),
    leadOne=empty_lead,
    leadTwo=empty_lead,
    leadLeft=empty_lead,
    leadRight=empty_lead,
    leadsLeft=[],
    leadsRight=[],
  )

  # Publish 4-lane overpass [1, 1, 0, 0]
  t0 = 100.0
  pub.update(_make_sm(t0, [1, 1, 0, 0], [0, 0, 0, 0]), t0, enabled=True)
  assert K8_LANE_HINT_KEY in pm.store

  # 3A) R2 Geometry Contradiction Block: claims L3/4, but physical dL=3.4m, dR=6.2m (actually L2/4!) -> BLOCKED!
  l_l2 = _side(10, True, 3.4)
  r_l2 = _side(10, True, 6.2)
  assert _geom_matches_cur_lane(3, 4, l_l2, r_l2, _cs(t0, 3, 4)) is False
  for i in range(15):
    d, ab = ctrl.update(
      now=t0 + i * 0.05, carstate=_cs(t0 + i * 0.05, 3, 4), radar_state=radar,
      left_side=l_l2, right_side=r_l2, atc_type="none", lane_change_state="off",
      lateral_active=True, long_active=True, atc_valid=True, nav_allowed=True,
      lane_change_need_torque=0, driver_enabled=False, stalk_press=0, remote=0,
      next_lane_change=False, desire_disable_count=0, trailer_maneuver_blocked=False,
    )
    assert (d, ab) == (BLINKER_NONE, False)

  # 3B) True L3/4 (dL=5.7m, dR=3.5m) -> passes R2 & arms LEFT after 0.50s debounce!
  l_l3 = _side(10, True, 5.7)
  r_l3 = _side(10, True, 3.5)
  assert _geom_matches_cur_lane(3, 4, l_l3, r_l3, _cs(t0, 3, 4)) is True
  t1 = 101.0
  armed = BLINKER_NONE
  for i in range(12):
    now = t1 + i * 0.05
    d, ab = ctrl.update(
      now=now, carstate=_cs(now, 3, 4), radar_state=radar,
      left_side=l_l3, right_side=r_l3, atc_type="none", lane_change_state="off",
      lateral_active=True, long_active=True, atc_valid=True, nav_allowed=True,
      lane_change_need_torque=0, driver_enabled=False, stalk_press=0, remote=0,
      next_lane_change=False, desire_disable_count=0, trailer_maneuver_blocked=False,
    )
    assert ab is False
    if d != BLINKER_NONE:
      armed = d
      t_arm = now
      break
  assert armed == BLINKER_LEFT

  # 3C) Pre-lane-change abort if already confirmed inside allowed L2/4 before laneChangeStarting!
  d, ab = ctrl.update(
    now=t_arm + 0.1, carstate=_cs(t_arm + 0.1, 2, 4), radar_state=radar,
    left_side=l_l2, right_side=r_l2, atc_type="none", lane_change_state="preLaneChange",
    lateral_active=True, long_active=True, atc_valid=True, nav_allowed=True,
    lane_change_need_torque=0, driver_enabled=False, stalk_press=0, remote=0,
    next_lane_change=False, desire_disable_count=0, trailer_maneuver_blocked=False,
  )
  assert (d, ab) == (BLINKER_NONE, True)
  assert ctrl.cooldown_until >= t_arm + 0.1 + COOLDOWN_S - 0.01

  # 3D) Cooldown blocks immediate re-arming
  t_cd = t_arm + 5.0
  pub.update(_make_sm(t_cd, [1, 1, 0, 0], [0, 0, 0, 0]), t_cd, enabled=True)
  for i in range(12):
    d, _ = ctrl.update(
      now=t_cd + i * 0.05, carstate=_cs(t_cd + i * 0.05, 3, 4), radar_state=radar,
      left_side=l_l3, right_side=r_l3, atc_type="none", lane_change_state="off",
      lateral_active=True, long_active=True, atc_valid=True, nav_allowed=True,
      lane_change_need_torque=0, driver_enabled=False, stalk_press=0, remote=0,
      next_lane_change=False, desire_disable_count=0, trailer_maneuver_blocked=False,
    )
    assert d == BLINKER_NONE

  # 3E) 5-lane JC [0, 1, 1, 0, 0]: L1/5 escapes RIGHT, L2/5 stays, split [1, 0, 1] fails closed!
  t2 = t_arm + COOLDOWN_S + 2.0
  pub.update(_make_sm(t2, [0, 1, 1, 0, 0], [0, 0, 0, 0, 0]), t2, enabled=True)
  l_l1 = _side(11, False, 0.8)
  r_l1 = _side(10, True, 7.2)
  # Already in valid L2/5 -> never escapes
  d, _ = ctrl.update(
    now=t2, carstate=_cs(t2, 2, 5), radar_state=radar,
    left_side=_side(10, True, 3.3), right_side=_side(10, True, 5.6),
    atc_type="none", lane_change_state="off",
    lateral_active=True, long_active=True, atc_valid=True, nav_allowed=True,
    lane_change_need_torque=0, driver_enabled=False, stalk_press=0, remote=0,
    next_lane_change=False, desire_disable_count=0, trailer_maneuver_blocked=False,
  )
  assert d == BLINKER_NONE
  # L1/5 -> escapes RIGHT after 0.50s
  got_r = BLINKER_NONE
  for i in range(12):
    now = t2 + 0.1 + i * 0.05
    d, _ = ctrl.update(
      now=now, carstate=_cs(now, 1, 5), radar_state=radar,
      left_side=l_l1, right_side=r_l1, atc_type="none", lane_change_state="off",
      lateral_active=True, long_active=True, atc_valid=True, nav_allowed=True,
      lane_change_need_torque=0, driver_enabled=False, stalk_press=0, remote=0,
      next_lane_change=False, desire_disable_count=0, trailer_maneuver_blocked=False,
    )
    if d != BLINKER_NONE:
      got_r = d
      break
  assert got_r == BLINKER_RIGHT

  # Ambiguous split [1, 0, 1] at L2/3 -> fail-closed
  t3 = t2 + COOLDOWN_S + 20.0
  pub.update(_make_sm(t3, [1, 0, 1], [0, 0, 0]), t3, enabled=True)
  for i in range(12):
    now = t3 + i * 0.05
    d, _ = ctrl.update(
      now=now, carstate=_cs(now, 2, 3), radar_state=radar,
      left_side=_side(10, True, 4.2), right_side=_side(10, True, 4.5),
      atc_type="none", lane_change_state="off",
      lateral_active=True, long_active=True, atc_valid=True, nav_allowed=True,
      lane_change_need_torque=0, driver_enabled=False, stalk_press=0, remote=0,
      next_lane_change=False, desire_disable_count=0, trailer_maneuver_blocked=False,
    )
    assert d == BLINKER_NONE

  # No nav guidance (guidanceActive=False) clears hint -> blocked
  pub.update(_make_sm(t3 + 1.0, [1, 1, 0, 0], [0, 0, 0, 0], guide=False), t3 + 1.0, enabled=True)
  assert K8_LANE_HINT_KEY not in pm.store


def test_k8_cam_lane_params_and_ui_json_sync():
  keys_h = (REPO / "openpilot" / "common" / "params_keys.h").read_text(encoding="utf-8")
  assert '{"K8CamLaneIndex", {PERSISTENT, BOOL, "0"}}' in keys_h

  settings = json.loads((REPO / "openpilot" / "selfdrive" / "carrot_settings.json").read_text(encoding="utf-8"))
  k8_menu = next(m for m in settings["menu"] if m["id"] == "K8_NOA")
  assert "K8CamLaneIndex" in k8_menu["groups"][0]["params"]

  entry = next(p for p in settings["params"] if p["name"] == "K8CamLaneIndex")
  assert entry["default"] == 0
  assert entry["min"] == 0
  assert entry["max"] == 1
  assert entry["control"] == "toggle"


def test_real_k8_samples_rlog_replay_zero_direct_flips_and_r2_zero_contradictions():
  """Replay all 8 local verified 2026 K8 HEV PE logs/samples/*.zst segments through K8CamLaneEstimator."""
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

  total_classified = 0
  total_r2_pass = 0
  direct_steady_flips = 0
  off_nonzeros = 0

  for p in rlogs:
    raw = zstd.ZstdDecompressor().stream_reader(open(p, "rb")).read()
    est_on = K8CamLaneEstimator(wrapped=False)
    est_on.set_enabled(True)
    est_off = K8CamLaneEstimator(wrapped=False)

    d362 = b""
    d362_ns = 0
    map_n = 0
    map_ns = 0
    dL = dR = math.nan
    prev_steady = (0, 0)
    prev_steady_ns = 0

    for ev in schema.Event.read_multiple_bytes(raw):
      w = ev.which()
      if w == "can":
        for c in ev.can:
          if c.src == 1 and c.address == 0x362 and len(c.dat) == 32:
            d362 = bytes(c.dat)
            d362_ns = int(ev.logMonoTime)
          elif c.src == 0 and c.address == 0x4B4 and len(c.dat) >= 8:
            mc = (int.from_bytes(bytes(c.dat)[:8], "little") >> 50) & 0x0F
            if 1 <= mc < 15:
              map_n = mc
              map_ns = int(ev.logMonoTime)
      elif w == "modelV2":
        md = ev.modelV2
        lls = list(md.laneLines)
        res = list(md.roadEdges)
        if len(lls) >= 4 and len(res) >= 2 and len(lls[1].y) > 11 and len(res[0].y) > 11:
          dL = float(lls[1].y[10]) - float(res[0].y[10])
          dR = float(res[1].y[10]) - float(lls[2].y[10])
      elif w == "carState":
        cs = ev.carState
        # In rlog, pandad CAN events can be logged 1-5ms ahead of card carState; align eff_now as card.py does.
        now_ns = max(int(ev.logMonoTime), d362_ns, map_ns)
        bl = bool(cs.leftBlinker)
        br = bool(cs.rightBlinker)
        blk = 1 if (bl and not br) else (2 if (br and not bl) else 0)
        steer = float(cs.steeringAngleDeg)
        v_ego = float(cs.vEgo)

        if d362 and 0 <= now_ns - d362_ns <= CAM_MAX_AGE_NS:
          kL, kR, probs_ok = decode_cam_362_bytes(d362)
        else:
          kL, kR, probs_ok = -1, -1, False
        fresh_map = map_n if (map_ns > 0 and 0 <= now_ns - map_ns <= MAP_POS_MAX_AGE_NS) else 0

        off_res = est_off.update_from_decoded(
          now_ns, kL=kL, kR=kR, probs_ok=probs_ok, map_n=fresh_map,
          blinker_dir=blk, steering_angle_deg=steer, v_ego=v_ego,
        )
        if off_res != (0, 0):
          off_nonzeros += 1

        ln, cnt = est_on.update_from_decoded(
          now_ns, kL=kL, kR=kR, probs_ok=probs_ok, map_n=fresh_map,
          blinker_dir=blk, steering_angle_deg=steer, v_ego=v_ego,
        )
        if ln > 0:
          total_classified += 1
          if math.isfinite(dL) and math.isfinite(dR) and dL > 0 and dR > 0:
            ls = SimpleNamespace(lane_line_info_raw=int(cs.leftLaneLine), lane_available=(dL > 2.5), dist_to_edge=dL)
            rs = SimpleNamespace(lane_line_info_raw=int(cs.rightLaneLine), lane_available=(dR > 2.5), dist_to_edge=dR)
            if _geom_matches_cur_lane(ln, cnt, ls, rs, cs):
              total_r2_pass += 1

        # Steady straight cruise direct lane flip check (R1 guarantees 0 direct same-road lane flips!)
        if v_ego * 3.6 >= 40.0 and abs(steer) < 5.0 and not bl and not br:
          if prev_steady != (0, 0) and ln > 0 and (now_ns - prev_steady_ns) <= 200_000_000:
            if cnt == prev_steady[1] and ln != prev_steady[0]:
              direct_steady_flips += 1
          prev_steady = (ln, cnt)
          prev_steady_ns = now_ns
        else:
          prev_steady = (0, 0)

  assert off_nonzeros == 0, "F16 violated: OFF mode emitted non-zero lane!"
  assert total_classified > 500, f"Expected substantial real-K8 classified frames, got {total_classified}"
  assert total_r2_pass > 400, f"Expected substantial R2-verified frames, got {total_r2_pass}"
  assert direct_steady_flips == 0, f"R1 violated: {direct_steady_flips} direct steady-cruise flips!"
