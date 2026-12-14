from dataclasses import replace
from unittest.mock import Mock

import pytest

from opendbc.can import CANPacker
from opendbc.car import Bus, interfaces, structs
from opendbc.car.hyundai import carstate, hyundaicanfd
from opendbc.car.hyundai.interface import CarInterface
from opendbc.car.hyundai.values import CAR, HyundaiFlags
from opendbc.car.stock_can.profiles import STOCK_CAN_PROFILES, StockCanProfile


STAMP = 1_000_000_000
PROFILE = STOCK_CAN_PROFILES[CAR.KIA_K8_HEV_PE].lane_geometry
# PE route 534/008. Quality 3 on both, left at signed raw -511, right at +366.
CLIPPED = bytes.fromhex("b09a9223c0af1f00001b4911c32dc01fa41e4ef3000000000000000000000000")


def vehicle_interface(monkeypatch, vehicle, hda2=False, panda_count=1):
  params = Mock()
  params.get_int.return_value = 0
  params.get_bool.side_effect = lambda key: key == "ControlsReady"
  params.get.return_value = str({bus: {} for bus in range(4 * panda_count)})
  monkeypatch.setattr(carstate, "Params", lambda: params)
  monkeypatch.setattr(hyundaicanfd, "Params", lambda: params)
  monkeypatch.setattr(interfaces, "Params", lambda: params)
  monkeypatch.setattr(CarInterface, "CarController", Mock())
  flags = HyundaiFlags.CANFD | (HyundaiFlags.EV if vehicle == CAR.KIA_EV6 else HyundaiFlags.HYBRID)
  if hda2:
    flags |= HyundaiFlags.CANFD_HDA2
  cp = structs.CarParams(carFingerprint=vehicle, flags=int(flags), safetyConfigs=[{}] * panda_count)
  return CarInterface(cp)


@pytest.mark.parametrize("pandas", [1, 2])
def test_geometry_respects_bus_offset_and_excludes_original(monkeypatch, pandas):
  legacy = vehicle_interface(monkeypatch, CAR.KIA_K8_HEV_1ST_GEN, True, pandas)
  assert legacy.CS.stock_lane_geometry is None
  pe = vehicle_interface(monkeypatch, CAR.KIA_K8_HEV_PE, True, pandas)
  bus = (pandas - 1) * 4
  state = pe.update([STAMP, [(0x1B5, CLIPPED, bus)]])
  assert state.stockLaneGeometry.receivedMonoTime == STAMP
  assert not state.stockLaneGeometry.leftValid and state.stockLaneGeometry.rightValid


def test_received_length_crc_and_age(monkeypatch):
  ci = vehicle_interface(monkeypatch, CAR.KIA_K8_HEV_PE)

  def read(stamp, frames):
    return ci.update([(stamp, frames)]).stockLaneGeometry

  assert not read(STAMP, [(0x1B5, CLIPPED, 2)]).receivedMonoTime
  assert not read(STAMP, [(0x1B5, CLIPPED[:16], 0)]).receivedMonoTime
  assert not read(0, [(0x1B5, CLIPPED, 0)]).receivedMonoTime
  broken = bytes([CLIPPED[0] ^ 1]) + CLIPPED[1:]
  assert not read(STAMP, [(0x1B5, broken, 0)]).receivedMonoTime
  result = read(STAMP, [(0x1B5, CLIPPED, 0)])
  assert result.receivedMonoTime == STAMP
  assert result.leftQuality == result.rightQuality == 3
  assert not result.leftValid and result.leftPositionM == 0 and not result.leftShapeValid
  assert result.rightValid and result.rightPositionM == pytest.approx(366 * .0039625)
  assert result.rightShapeValid
  assert abs(result.rightHeadingRad) < PROFILE.heading_saturation_rad
  assert abs(result.rightCurvatureInvM) < PROFILE.curvature_saturation_inv_m
  assert not read(STAMP - 1, []).receivedMonoTime
  assert read(STAMP + PROFILE.max_age_ns, []).receivedMonoTime == STAMP
  assert not read(STAMP + PROFILE.max_age_ns + 1, [(0x1B5, broken, 0)]).receivedMonoTime
  assert not read(STAMP - 1, [(0x1B5, CLIPPED, 0)]).receivedMonoTime


def test_stuck_counter_does_not_extend_age_or_block_recovery(monkeypatch):
  ci = vehicle_interface(monkeypatch, CAR.KIA_K8_HEV_PE)
  packer = CANPacker(ci.CS.stock_lane_geometry.parser.dbc_name)

  def frame(counter, left):
    return packer.make_can_msg(PROFILE.message, 0, {
      "COUNTER": counter, "LEFT_QUAL": 3, "LEFT_POSITION": left, "RIGHT_QUAL": 3, "RIGHT_POSITION": 1.55,
    })

  first = frame(255, -1.55)
  duplicate = frame(255, -1.05)
  geometry = ci.update([(STAMP, [first]), (STAMP + 50_000_000, [duplicate])]).stockLaneGeometry
  assert geometry.receivedMonoTime == STAMP and geometry.leftPositionM == pytest.approx(-1.55, abs=.002)
  assert ci.update([(STAMP + 80_000_000, [])]).stockLaneGeometry.receivedMonoTime == STAMP
  for delta in (160_000_000, 320_000_000):
    assert not ci.update([(STAMP + delta, [first])]).stockLaneGeometry.receivedMonoTime
  recovered = ci.update([(STAMP + 400_000_000, [frame(0, -1.35)])]).stockLaneGeometry
  assert recovered.receivedMonoTime == STAMP + 400_000_000 and recovered.leftValid
  # Dropped intermediate frames do not disarm the independent receiver.
  for n in range(1, 9):
    stamp = STAMP + 400_000_000 + n * 100_000_000
    assert ci.update([(stamp, [frame(2 * n, -1.3)])]).stockLaneGeometry.receivedMonoTime == stamp


@pytest.mark.parametrize("lq,lp,rq,rp,valid", [
  (2, -1.5, 3, 1.6, (True, True)), (1, -1.5, 7, 1.7, (False, False)),
  (3, 0.15, 2, 1.4, (False, True)), (3, -1.5, 3, -0.1, (True, False)),
  (3, -2.2, 0, 0.0, (False, False)), (3, 0, 3, PROFILE.saturation_m, (False, False)),
])
def test_quality_and_range_independent_on_other_profile(monkeypatch, lq, lp, rq, rp, valid):
  # Generic opt-in on another bus and an opposite DBC sign convention.
  prof = replace(PROFILE, bus=1, positive_right=False)
  monkeypatch.setitem(STOCK_CAN_PROFILES, CAR.KIA_EV6, StockCanProfile(lane_geometry=prof))
  ci = vehicle_interface(monkeypatch, CAR.KIA_EV6)
  parser = ci.CS.stock_lane_geometry.parser
  assert all(0x1B5 not in p.addresses for p in ci.can_parsers.values() if p is not None)
  frame = CANPacker(parser.dbc_name).make_can_msg(prof.message, 1, {
    "LEFT_QUAL": lq, "RIGHT_QUAL": rq, "LEFT_POSITION": -lp, "RIGHT_POSITION": -rp,
  })
  geometry = ci.update([(STAMP, [frame])]).stockLaneGeometry
  assert geometry.receivedMonoTime == STAMP
  assert (geometry.leftQuality, geometry.rightQuality) == (lq, rq)
  assert (geometry.leftValid, geometry.rightValid) == valid
  assert geometry.leftPositionM == pytest.approx(lp if valid[0] else 0, abs=.002)
  assert geometry.rightPositionM == pytest.approx(rp if valid[1] else 0, abs=.002)


def test_shape_heading_curvature_sign_saturation_and_position_only_fallback(monkeypatch):
  # Opposite DBC sign convention on another vehicle profile verifies heading/curvature sign handling.
  prof = replace(PROFILE, bus=1, positive_right=False)
  monkeypatch.setitem(STOCK_CAN_PROFILES, CAR.KIA_EV6, StockCanProfile(lane_geometry=prof))
  ci = vehicle_interface(monkeypatch, CAR.KIA_EV6)
  packer = CANPacker(ci.CS.stock_lane_geometry.parser.dbc_name)
  frame = packer.make_can_msg(prof.message, 1, {
    "COUNTER": 1, "LEFT_QUAL": 3, "LEFT_POSITION": 1.6, "LEFT_HEADING": -0.02, "LEFT_CURVATURE": -0.005,
    "RIGHT_QUAL": 3, "RIGHT_POSITION": -1.5, "RIGHT_HEADING": 0.03, "RIGHT_CURVATURE": 0.008,
  })
  geom = ci.update([(STAMP, [frame])]).stockLaneGeometry
  assert geom.leftValid and geom.leftShapeValid
  assert geom.leftPositionM == pytest.approx(-1.6, abs=.005)
  assert geom.leftHeadingRad == pytest.approx(0.02, abs=.002)
  assert geom.leftCurvatureInvM == pytest.approx(0.005, abs=1e-5)
  assert geom.rightValid and geom.rightShapeValid
  assert geom.rightPositionM == pytest.approx(1.5, abs=.005)
  assert geom.rightHeadingRad == pytest.approx(-0.03, abs=.002)
  assert geom.rightCurvatureInvM == pytest.approx(-0.008, abs=1e-5)

  # Saturated heading or curvature drops only shape validity, preserving valid near-car position.
  clipped = packer.make_can_msg(prof.message, 1, {
    "COUNTER": 2, "LEFT_QUAL": 3, "LEFT_POSITION": 1.6, "LEFT_HEADING": 511 * 0.000976563, "LEFT_CURVATURE": 0.0,
    "RIGHT_QUAL": 3, "RIGHT_POSITION": -1.5, "RIGHT_HEADING": 0.0, "RIGHT_CURVATURE": 32767 * 1e-6,
  })
  geom_clipped = ci.update([(STAMP + 50_000_000, [clipped])]).stockLaneGeometry
  assert geom_clipped.leftValid and not geom_clipped.leftShapeValid
  assert geom_clipped.rightValid and not geom_clipped.rightShapeValid

  # Position-only profile leaves shape flags false without requiring heading/curvature signals.
  pos_only = replace(PROFILE, heading_signals=None, curvature_signals=None)
  monkeypatch.setitem(STOCK_CAN_PROFILES, CAR.KIA_EV6, StockCanProfile(lane_geometry=pos_only))
  ci_pos = vehicle_interface(monkeypatch, CAR.KIA_EV6)
  f_pos = CANPacker(ci_pos.CS.stock_lane_geometry.parser.dbc_name).make_can_msg(pos_only.message, 0, {
    "COUNTER": 1, "LEFT_QUAL": 3, "LEFT_POSITION": -1.6, "RIGHT_QUAL": 3, "RIGHT_POSITION": 1.6,
  })
  geom_pos = ci_pos.update([(STAMP, [f_pos])]).stockLaneGeometry
  assert geom_pos.leftValid and geom_pos.rightValid
  assert not geom_pos.leftShapeValid and not geom_pos.rightShapeValid


@pytest.mark.parametrize("vehicle,hda2,panda_count", [
  (CAR.KIA_K8_HEV_PE, False, 1), (CAR.KIA_K8_HEV_PE, True, 2), (CAR.KIA_K8_HEV_1ST_GEN, False, 1)])
def test_display_lamps_follow_physical_bus_and_expire(monkeypatch, vehicle, hda2, panda_count):
  ci = vehicle_interface(monkeypatch, vehicle, hda2, panda_count)
  bus = (panda_count - 1) * 4
  packer = CANPacker(ci.can_parsers[Bus.pt].dbc_name)
  t0 = 1_000_000_000
  def packet(msg, values, src):
    return packer.make_can_msg(msg, src, values)

  def lamps(ms, frames):
    state = ci.update([(t0 + ms * 1_000_000, frames)])
    l = state.rearLamps
    return l.available, l.leftTurn, l.rightTurn, l.brake

  hazard = {"LEFT_LAMP_ALT": 1, "RIGHT_LAMP": 1}
  braking = {"DISPLAY_STOP_LAMP": 1, "DISPLAY_STOP_LAMP_CONFIRM": 1}
  assert lamps(0, [packet("BLINKERS", hazard, bus + 2)]) == (False,) * 4
  on = lamps(10, [packet("BLINKERS", hazard, bus), packet("BRAKE_LIGHT_412", braking, bus)])
  if vehicle != CAR.KIA_K8_HEV_PE:
    assert on == (False,) * 4
    return
  assert on == (True,) * 4
  assert lamps(30, [packet("BLINKERS", {}, bus)]) == (True, False, False, True)
  assert lamps(40, [packet("BRAKE_LIGHT_412", {"STOP_LAMP": 1, "DISPLAY_STOP_LAMP": 1}, bus)]) == (True, False, False, False)
  assert lamps(541, []) == (False,) * 4


@pytest.mark.parametrize("vehicle,pandas", [(CAR.KIA_K8_HEV_PE, 1), (CAR.KIA_K8_HEV_PE, 2), (CAR.KIA_K8_HEV_1ST_GEN, 1)])
def test_display_icons_bus_class_distance_expiry_and_clear(monkeypatch, vehicle, pandas):
  ci = vehicle_interface(monkeypatch, vehicle, True, pandas)
  bus = 2 + (pandas - 1) * 4
  packer = CANPacker(ci.can_parsers[Bus.pt].dbc_name)
  def icon(counter, src, code):
    return packer.make_can_msg("CCNC_0x162", src, {"COUNTER": counter, "RF_DETECT": code,
                               "RF_DETECT_DISTANCE": 13.2, "RF_DETECT_LATERAL": 2.9})
  def update(ms, frames):
    return ci.update([(STAMP + ms * 1_000_000, frames)])
  assert not update(0, [icon(1, bus - 2, 5)]).stockDisplayIcons
  state = update(5, [icon(2, bus, 5)])
  if vehicle == CAR.KIA_K8_HEV_1ST_GEN:
    assert not state.stockDisplayIcons and state.stockDisplayIconMonoTime == 0
    return
  assert [(v.zone, str(v.kind), v.forwardDm, v.lateralDm) for v in state.stockDisplayIcons] == [(3, "truck", 132, 29)]
  assert update(11, []).stockDisplayIconAgeMs == 6
  assert not update(106, []).stockDisplayIcons
  assert update(120, [icon(3, bus, 5)]).stockDisplayIcons
  clear = update(140, [icon(4, bus, 0)])
  assert clear.stockDisplayIconMonoTime > 0 and not clear.stockDisplayIcons


def test_display_count_is_available_without_a_current_lane(monkeypatch):
  ci = vehicle_interface(monkeypatch, CAR.KIA_K8_HEV_PE, True)
  pt = ci.can_parsers[Bus.pt].bus
  pos = (0x4B4, bytes([0] * 6 + [3 << 2, 0]), pt)
  cam = (0x1EA, bytes([255] * 32), 2)
  result = ci.update([STAMP, [pos, cam]])
  assert result.stockMapLaneCount == 3
  assert (result.vehicleNaviCurrentLane, result.vehicleNaviLaneCount) == (0, 0)
  assert ci.update([STAMP + 1_100_000_000, [cam]]).stockMapLaneCount == 0
