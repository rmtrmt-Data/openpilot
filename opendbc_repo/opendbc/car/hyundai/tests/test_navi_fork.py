from types import SimpleNamespace

import pytest

from opendbc.car import Bus, structs
from opendbc.car.hyundai.interface import CarInterface
from opendbc.car.hyundai.navi_fork import ForkObserver, SEC
from opendbc.car.hyundai.navi_profiles import LEGACY_FORK, profile_for
from opendbc.car.hyundai.tests.test_speed_camera import _make_real_canfd_navi
from opendbc.car.hyundai.values import CAR
from opendbc.car.interfaces import CarInterfaceBase, get_torque_params
from opendbc.car.selected_car import get_selected_car_platform


P = LEGACY_FORK


def frame(addr, value, bus=0):
  return addr, value.to_bytes(8, "little"), bus


def live():
  return [frame(P.hda, 2), frame(P.position, 12)]


def fork(offset=500, reverse=False):
  # Two branches of the same junction. SEGMENT carries road attributes in B4, STUB in B6.
  angles, roads = ((-7, 2), (0x15, 0x25)) if reverse else ((2, -7), (0x25, 0x15))
  path = offset | (P.path << 13)
  return [
    frame(P.segment, path | (1 << 22) | (roads[0] << 32)),
    frame(P.alt_segment, offset | (P.alt_path << 13) | (roads[1] << 32)),
    frame(P.stub, path | (169 << 24) | (1 << 35) | ((angles[0] & 255) << 40) | (roads[0] << 48)),
    frame(P.stub, path | (1 << 21) | (73 << 24) | (1 << 35) | ((angles[1] & 255) << 40) | (roads[1] << 48)),
  ]


def step(observer, frames, now=SEC, **overrides):
  opts = dict(bus=0, speed=20, distance=0, driving=True, valid=True, explicit_tbt=False)
  opts.update(overrides)
  return observer.update([(now, live() + frames)], **opts)


def test_profile_manual_and_isolated(monkeypatch):
  pe, original = CAR.KIA_K8_HEV_PE, CAR.KIA_K8_HEV_1ST_GEN
  assert get_selected_car_platform(pe.config.car_docs[0].name) == pe
  assert get_selected_car_platform(original.config.car_docs[0].name) == original
  assert get_torque_params()[pe] == get_torque_params()[original]
  assert profile_for(pe).fork == P
  assert all(profile_for(car).fork is None for car in CAR if car != pe)
  for car in (original, pe):
    state, _ = _make_real_canfd_navi(monkeypatch, car)
    assert state.navi_fork is None
    state.op_params.get_bool.side_effect = lambda key: key == "VehicleNaviForkShadow"
    state._read_vehicle_navi_curve_params()
    assert (state.navi_fork is not None) == (car == pe)
    state.op_params.get_bool.side_effect = lambda key: False
    state._read_vehicle_navi_curve_params()
    assert state.navi_fork is None


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("order", [(0, 1, 2, 3), (3, 2, 1, 0), (1, 0, 3, 2)])
def test_fork_burst(reverse, order):
  obs = ForkObserver(P)
  parts = fork(reverse=reverse)
  got = step(obs, [parts[i] for i in order])
  assert got.side == ("left" if reverse else "right")
  assert got.distance == 500 and abs(got.delta) == 12.65625
  assert obs.transition(got)
  assert obs.transition(step(obs, [], 2 * SEC, distance=15)) is None


@pytest.mark.parametrize("missing", range(4))
def test_partial_never_fires(missing):
  parts = fork()
  parts.pop(missing)
  assert step(ForkObserver(P), parts) is None


@pytest.mark.parametrize("opts", [dict(valid=False), dict(driving=False), dict(explicit_tbt=True), dict(distance=float("nan"))])
def test_invalid_state_clears(opts):
  obs = ForkObserver(P)
  assert step(obs, fork())
  assert step(obs, [], 2 * SEC, **opts) is None
  assert step(obs, [], 3 * SEC) is None


@pytest.mark.parametrize("invalid", [
  frame(P.segment, 8 << 13), frame(P.segment, 2 << 22), frame(P.segment, (1 << 22) | (9 << 13)),
  frame(P.segment, 8191 | (1 << 22) | (8 << 13)), frame(P.position, 511 << 21),
  frame(P.hda, 7), (P.stub, bytes(7), 0), frame(P.stub, (8 << 13) | (169 << 24)),
])
def test_reset_inside_burst_never_restores_previous_route(invalid):
  obs = ForkObserver(P)
  assert step(obs, fork())
  assert step(obs, [invalid, fork()[0]], 2 * SEC) is None
  assert step(obs, [], 3 * SEC) is None


def test_distance_order_timeouts_and_parking():
  obs = ForkObserver(P)
  assert step(obs, fork(1800) + fork(150, True), speed=0) is None
  assert step(obs, [], 2 * SEC, speed=3.9) is None
  assert step(obs, [], 3 * SEC, distance=15).side == "left"
  assert step(obs, [], 4 * SEC, distance=181).side == "right"
  assert step(obs, [], 5 * SEC, distance=0) is None
  assert step(obs, fork(), 6 * SEC)
  assert step(obs, [], 8 * SEC) is None


def empty_read(obs, packets, **overrides):
  opts = dict(bus=0, distance=0, speed=20, driving=True, valid=True, explicit_tbt=False)
  return obs.update(packets, **(opts | overrides))


@pytest.mark.parametrize("timestamped", [False, True])
def test_short_empty_read_keeps_completed_fork_without_publishing(monkeypatch, timestamped):
  rx = 5 * SEC
  monkeypatch.setattr("opendbc.car.hyundai.navi_fork.monotonic_ns", lambda: rx)
  obs = ForkObserver(P)
  step(obs, fork())
  before = step(obs, [], 2 * SEC)
  assert before.atc_eligible and obs.transition(before)
  for ms in (20, 40):
    rx = 5 * SEC + ms * 1_000_000
    packets = [(2 * SEC + ms * 1_000_000, [])] if timestamped else []
    assert empty_read(obs, packets) is None
    assert obs.transition(None) is None
  rx = 5 * SEC + 46_500_000
  recovered = step(obs, [], 2 * SEC + 46_500_000, distance=1)
  assert (recovered.side, recovered.distance, recovered.atc_eligible) == ("right", 499, True)
  assert obs.transition(recovered) is None


@pytest.mark.parametrize("receipt_gap,packet_gap,keep", [(99, 99, True), (100, 60, False), (60, 100, False), (60, 0, False)])
def test_empty_reads_never_extend_grace(monkeypatch, receipt_gap, packet_gap, keep):
  rx = SEC
  monkeypatch.setattr("opendbc.car.hyundai.navi_fork.monotonic_ns", lambda: rx)
  obs = ForkObserver(P)
  step(obs, fork())
  for ms in (20, 45):
    rx = SEC + ms * 1_000_000
    assert empty_read(obs, []) is None
  rx = SEC + receipt_gap * 1_000_000
  assert (step(obs, [], SEC + packet_gap * 1_000_000) is not None) == keep


def test_continuous_empty_reads_clear_on_expiry(monkeypatch):
  rx = SEC
  monkeypatch.setattr("opendbc.car.hyundai.navi_fork.monotonic_ns", lambda: rx)
  obs = ForkObserver(P)
  assert obs.transition(step(obs, fork()))
  rx += 99_000_000
  assert empty_read(obs, []) is None and obs.transition(None) is None
  rx += 1_000_000
  assert empty_read(obs, []) is None
  assert obs.transition(None) == "VehicleNaviForkShadow cleared"
  assert step(obs, [], SEC + 101_000_000) is None


@pytest.mark.parametrize("overrides", [dict(valid=False), dict(driving=False), dict(explicit_tbt=True), dict(distance=0)])
def test_invalid_state_during_empty_read_cancels_fork(monkeypatch, overrides):
  monkeypatch.setattr("opendbc.car.hyundai.navi_fork.monotonic_ns", lambda: SEC)
  obs = ForkObserver(P)
  assert step(obs, fork(), distance=5)
  assert empty_read(obs, [], **(dict(distance=5) | overrides)) is None
  assert step(obs, [], SEC + 20_000_000, distance=5) is None


def test_empty_read_discards_partial_burst_and_honors_route_cancel(monkeypatch):
  monkeypatch.setattr("opendbc.car.hyundai.navi_fork.monotonic_ns", lambda: SEC)
  obs = ForkObserver(P)
  parts = fork()
  assert step(obs, parts[:3]) is None
  assert empty_read(obs, []) is None
  assert step(obs, parts[3:], SEC + 30_000_000) is None
  assert step(obs, parts, SEC + 300_000_000)
  assert empty_read(obs, []) is None
  assert step(obs, [frame(P.segment, 8 << 13)], SEC + 340_000_000) is None
  assert step(obs, [], SEC + 350_000_000) is None


def test_wrong_bus_padding_conflict_and_mismatched_metadata():
  obs = ForkObserver(P)
  assert step(obs, [(a, b, 1) for a, b, _ in fork()]) is None
  invalid = fork()
  invalid[1] = frame(P.alt_segment, 500 | (9 << 13) | (0x25 << 32))
  assert step(obs, invalid, 2 * SEC) is None
  assert step(obs, fork(), 3 * SEC)
  stamp = obs.route
  assert step(obs, [(P.segment, bytes([255]) * 8, 0)], 4 * SEC)
  assert stamp == obs.route
  assert step(obs, fork(reverse=True), 5 * SEC) is None


def test_profile_radii_are_not_swapped():
  obs = ForkObserver(P)
  def curve(addr, path, code):
    return frame(addr, 560 | path << 13 | 20 << 23 | code << 33 | 1 << 53)
  got = step(obs, fork() + [curve(P.alt_curve, 9, 454), curve(P.curve, 8, 471), curve(P.curve, 9, 500)])
  assert (got.selected_radius, got.other_radius) == (-152.0, -216.6)


def test_interface_logs_without_modifying_car_state(monkeypatch):
  state = structs.CarState(canValid=True, vEgo=18, gearShifter="drive", vehicleNaviTurnSource=2, vehicleNaviTurnDistance=94)
  def snapshot():
    result = state.to_bytes()
    state.clear_write_flag()
    return result
  before = snapshot()
  monkeypatch.setattr(CarInterfaceBase, "update", lambda self, packets: state)
  ci = CarInterface.__new__(CarInterface)
  ci.CS = SimpleNamespace(navi_fork=None, totalDistance=0)
  ci.can_parsers = {Bus.pt: SimpleNamespace(bus=0)}
  packets = [(SEC, live() + fork())]
  assert ci.update(packets) is state
  assert snapshot() == before
  ci.CS.navi_fork = ForkObserver(P)
  assert ci.update(packets) is state
  assert snapshot() == before
  assert ci.CS.navi_fork.reported[1] == "right"


@pytest.mark.parametrize("reverse", [False, True])
def test_fork_atc_live_interface(monkeypatch, reverse):
  ci = CarInterface.__new__(CarInterface)
  ci.can_parsers = {Bus.pt: SimpleNamespace(bus=0)}
  ci.CS = SimpleNamespace(navi_fork=ForkObserver(P), navi_fork_atc=True, navi_fork_log=False,
                          navi_turn=SimpleNamespace(explicit_tbt_seen=False), totalDistance=0, vehicleNaviCurvePathIndex=8)
  def receive(_, packets):
    return structs.CarState(canValid=True, gearShifter="drive", vEgo=18., vehicleNaviTurnSource=2, vehicleNaviTurnInfo=-1,
                            vehicleNaviCurveRouteState=1, vehicleNaviCurveRouteActive=True, vehicleNaviCurveRoadAllowed=True)
  monkeypatch.setattr(CarInterfaceBase, "update", receive)
  assert ci.update([(SEC, live() + fork(reverse=reverse))]).vehicleNaviTurnInfo == -1
  ci.CS.totalDistance = 21
  ret = ci.update([(2 * SEC, live())])
  assert (ret.vehicleNaviTurnSource, ret.vehicleNaviTurnInfo, ret.vehicleNaviTurnDistance) == (3, 3 if reverse else 4, 479)
  assert ret.vehicleNaviTurnDisplayType == 0
  assert ci.CS.navi_fork.reported is None
  ci.CS.navi_turn.explicit_tbt_seen = True
  assert ci.update([(3 * SEC, live())]).vehicleNaviTurnInfo == -1
  ci.CS.navi_turn.explicit_tbt_seen = False
  assert ci.update([(4 * SEC, live() + [frame(P.segment, 8 << 13)])]).vehicleNaviTurnInfo == -1


def test_fork_settings_are_independent_and_do_not_promote_shadow_cache(monkeypatch):
  enabled = {"VehicleNaviForkShadow"}
  for car in (CAR.KIA_K8_HEV_1ST_GEN, CAR.KIA_K8_HEV_PE):
    state, _ = _make_real_canfd_navi(monkeypatch, car)
    state.op_params.get_bool.side_effect = enabled.__contains__
    state._read_vehicle_navi_curve_params()
    initial = state.navi_fork
    enabled.add("VehicleNaviForkAtc")
    state._read_vehicle_navi_curve_params()
    assert not state.navi_fork_atc
    enabled.add("VehicleNaviRouteDrive")
    state._read_vehicle_navi_curve_params()
    assert state.navi_fork_atc == (car == CAR.KIA_K8_HEV_PE)
    if car == CAR.KIA_K8_HEV_PE:
      assert state.navi_fork is not None and state.navi_fork is not initial
    else:
      assert state.navi_fork is None
    enabled.difference_update(("VehicleNaviForkAtc", "VehicleNaviRouteDrive"))


def test_screen_8_observation_does_not_enable_atc_or_prime_it(monkeypatch):
  for car in (CAR.KIA_K8_HEV_1ST_GEN, CAR.KIA_K8_HEV_PE):
    state, _ = _make_real_canfd_navi(monkeypatch, car)
    state.op_params.get_int.side_effect = lambda key: 8 if key == "ClusterHudScreenMode" else 0
    state._read_vehicle_navi_curve_params()
    assert state.navi_fork_display == (car == CAR.KIA_K8_HEV_PE)
    assert not state.navi_fork_atc
    if state.navi_fork_display:
      original = state.navi_fork
      step(original, fork())
      state.op_params.get_bool.side_effect = {"VehicleNaviForkAtc", "VehicleNaviRouteDrive"}.__contains__
      state._read_vehicle_navi_curve_params()
      assert state.navi_fork is not original and not state.navi_fork.points


def display_curves(offset=60):
  return [frame(address, (offset + delta) | (path << 13) | (30 << 23) | (value << 33) | (1 << 53))
          for address, path, value in ((P.curve, P.path, 411), (P.alt_curve, P.alt_path, 611)) for delta in (0, 40)]


@pytest.mark.parametrize("reverse", [False, True])
def test_display_pair_serialized_without_changing_control(monkeypatch, reverse):
  ci = CarInterface.__new__(CarInterface)
  ci.can_parsers = {Bus.pt: SimpleNamespace(bus=0)}
  ci.CS = SimpleNamespace(navi_fork=ForkObserver(P), navi_fork_atc=False, navi_fork_log=False, navi_fork_display=True,
                          navi_turn=SimpleNamespace(explicit_tbt_seen=False), totalDistance=0.)
  def receive(_, packets):
    return structs.CarState(canValid=True, gearShifter="drive", vEgo=18., vehicleNaviTurnSource=2, vehicleNaviTurnInfo=-1,
                            vehicleNaviCurveRouteState=3, speedBumpDistance=44.)
  monkeypatch.setattr(CarInterfaceBase, "update", receive)
  first = ci.update([(SEC, live() + fork(60, reverse) + display_curves())])
  assert not first._has("stockDisplayFork")
  ci.CS.totalDistance = 12.
  ret = ci.update([(2 * SEC, live() + [frame(P.segment, 2**64-1)])])
  with structs.CarState.from_bytes(ret.to_bytes()) as cs:
    branch = cs.stockDisplayFork
    assert branch.distanceM == 48. and (branch.selectedDeg < branch.otherDeg) == reverse
    assert list(branch.selectedCurve) == [263] * 10 and list(branch.otherCurve) == [-263] * 10
    assert (cs.vehicleNaviTurnSource, cs.vehicleNaviTurnInfo, cs.vehicleNaviTurnDistance) == (2, -1, 0.)
    assert cs.speedBumpDistance == 44.
  ci.CS.navi_turn.explicit_tbt_seen = True
  assert not ci.update([(3 * SEC, live())])._has("stockDisplayFork")
  ci.CS.navi_turn.explicit_tbt_seen = False
  assert not ci.update([(4 * SEC, live() + [frame(P.segment, (P.path << 13) | (2 << 22))])])._has("stockDisplayFork")
  assert not ci.update([(5 * SEC, live())])._has("stockDisplayFork")


def test_no_display_geometry_from_one_curve_or_from_a_previous_route():
  obs = ForkObserver(P)
  curves = display_curves()
  step(obs, fork(60) + curves[:2])
  assert obs.display_curves(step(obs, [], 2 * SEC)) is None
  assert obs.display_curves(step(obs, curves[2:], 3 * SEC)) is not None
  step(obs, [], 4 * SEC, valid=False)
  step(obs, fork(60), 5 * SEC)
  assert obs.display_curves(step(obs, [], 6 * SEC)) is None


def test_fork_atc_no_late_or_ambiguous_guidance():
  obs = ForkObserver(P)
  assert not step(obs, fork()).atc_eligible
  assert step(obs, [], 2 * SEC).atc_eligible
  assert not step(obs, [], 3 * SEC, distance=500).atc_eligible
  obs = ForkObserver(P)
  step(obs, fork() + fork(545, True))
  assert not step(obs, [], 2 * SEC).atc_eligible
  obs = ForkObserver(P)
  step(obs, fork())
  for t in range(2, 123):
    got = step(obs, [], t * SEC)
  assert not got.atc_eligible
  for bit in (40, 48):
    frames = fork()
    # Both branches point left, or the road type is outside the validated profile.
    if bit == 40:
      frames[2] = frame(P.stub, int.from_bytes(frames[2][1], "little") ^ (0xff << 40))
    else:
      for index, shift in ((2, 48), (0, 32)):
        frames[index] = frame(frames[index][0], int.from_bytes(frames[index][1], "little") ^ (1 << shift))
    obs = ForkObserver(P)
    step(obs, frames)
    assert not step(obs, [], 2 * SEC).atc_eligible
