from types import SimpleNamespace

import pytest

from opendbc.car import Bus, structs
from opendbc.car.hyundai.navi_bump import RouteBumps
from opendbc.car.hyundai.navi_profiles import profile_for
from opendbc.car.hyundai.tests.test_speed_camera import _make_real_canfd_navi
from opendbc.car.hyundai.values import CAR


SEC = 1_000_000_000


def vehicle():
  return structs.CarState(gearShifter="drive", vEgo=10., vehicleNaviTurnInfo=2,
                          vehicleNaviTurnDistance=160., vehicleNaviTurnSource=2)


def fixture():
  tracker = RouteBumps(8)
  event = dict(target=100.)
  tracker.remember(event, SEC, 100)
  turn = SimpleNamespace(path=8, reset_time=0, route_time=2 * SEC, explicit_tbt_seen=False,
                         points=[dict(target=180.)], intersections=[180.])
  cs = vehicle()
  tracker.update(5 * SEC, 35., cs, turn, live=True)
  assert tracker.active is event
  return tracker, cs, turn


def test_profile_scope():
  assert [c for c in CAR if profile_for(c).sparse_bump_path is not None] == [CAR.KIA_K8_HEV_PE]


@pytest.mark.parametrize('cause', [
  'path', 'reset', 'position', 'explicit_tbt', 'stalk', 'opposite_lamp', 'cancelled', 'yaw', 'reverse',
  'steering', 'time', 'clock_reset', 'odometer', 'nan', 'turn_before', 'junction', 'lost_turn', 'overspeed',
])
def test_drops_are_permanent(cause):
  tracker, cs, turn = fixture()
  t, distance = 5 * SEC + 10_000_000, 35.1
  if cause == 'path':
    turn.path = 9
  elif cause == 'reset':
    turn.reset_time = 3 * SEC
  elif cause == 'explicit_tbt':
    turn.explicit_tbt_seen = True
  elif cause == 'stalk':
    cs.blinkerLever = 1
  elif cause == 'opposite_lamp':
    cs.leftBlinker = True
  elif cause == 'cancelled':
    tracker.active['cancelled'] = True
  elif cause == 'yaw':
    cs.yawRate = .07
  elif cause == 'reverse':
    cs.gearShifter = 'reverse'
  elif cause == 'steering':
    cs.steeringAngleDeg = 83.
  elif cause == 'time':
    t += SEC
  elif cause == 'clock_reset':
    t -= SEC
  elif cause == 'odometer':
    distance = 10.
  elif cause == 'nan':
    cs.vEgo = float('nan')
  elif cause == 'turn_before':
    turn.points[0]['target'] = 84.
  elif cause == 'junction':
    turn.intersections.append(80.)
  elif cause == 'lost_turn':
    cs.vehicleNaviTurnInfo = -1
  elif cause == 'overspeed':
    cs.vEgo = 19.
  tracker.update(t, distance, cs, turn, live=cause != 'position')
  assert not tracker.pending and tracker.active is None
  tracker.update(t + 10_000_000, 35.2, vehicle(), fixture()[2], live=True)
  assert tracker.active is None


def test_same_direction_lamp_alone_does_not_cancel_but_accumulated_yaw_does():
  tracker, cs, turn = fixture()
  cs.rightBlinker = True
  cs.yawRate = .03
  for i in range(1, 21):
    tracker.update(5 * SEC + i * SEC // 10, 35. + i, cs, turn, live=True)
    if i < 17:
      assert tracker.active is not None
  assert not tracker.pending


def test_never_start_late_or_before_intersection_or_without_reconfirmation():
  _, cs, turn = fixture()
  for remaining, route, intersections, elapsed in [(25, 2, [], 10), (70, 2, [50], 10), (70, 1, [], 10), (70, 2, [], 62)]:
    tracker = RouteBumps(8)
    event = dict(target=100.)
    tracker.remember(event, SEC, 100)
    tracker.remember(event, 59 * SEC, 100)
    turn.intersections = intersections
    turn.route_time = route * SEC
    tracker.update(elapsed * SEC, 100 - remaining, cs, turn, live=True)
    assert tracker.active is None
  tracker = RouteBumps(8)
  tracker.remember(dict(target=600.), SEC, 501)
  assert not tracker.pending


def test_sparse_route_retains_only_confirmed_bump_and_clears_on_recalculation(monkeypatch):
  cs, parsers = _make_real_canfd_navi(monkeypatch, CAR.KIA_K8_HEV_PE)
  cs.vehicleNaviCanControl = 2
  cs.controls_ready_count = 122
  pt = parsers[Bus.pt]
  def frame(addr, raw):
    return addr, raw.to_bytes(8, 'little'), pt.bus
  def step(i, frames=()):
    now = i * 100_000_000
    pt.update([(now, [frame(0x4A3, 0), frame(0x4B4, 8 << 13), *frames])])
    cs.monitor_fingerprint(parsers, True)
    cs.totalDistance = float(i)
    state = vehicle()
    cs._update_vehicle_navi_events(pt, state, False)
    cs._apply_speedcam_bump_cancel(state, False, False)
    return state

  route = frame(0x4B9, 300 | 8 << 13 | 1 << 22 | 5 << 24)
  bump = frame(0x4BE, 6 | 90 << 32 | 8 << 48 | 16 << 54)
  stub = frame(0x4BF, 160 | 8 << 13 | 0xA9 << 24 | 8 << 32 | 64 << 40)
  step(1)
  step(2, [route])
  assert step(3, [bump, stub]).speedBumpDistance == 90.
  step(4, [route, frame(0x4B9, (1 << 64) - 1)])
  for i in range(5, 36):
    state = step(i)
  assert cs.vehicleNaviRouteState == 0
  assert not cs.vehicleNaviEvents
  assert state.speedBumpRouteManaged and state.speedBumpDistance == 58.
  # No new admission from an unconfirmed route, even if it is closer.
  assert step(36, [frame(0x4BE, 6 | 20 << 32 | 8 << 48 | 16 << 54)]).speedBumpDistance == 57.
  assert step(37, [frame(0x4B9, 2 << 22), route]).speedBumpDistance == 0.
  assert step(38, [route]).speedBumpDistance == 0.
