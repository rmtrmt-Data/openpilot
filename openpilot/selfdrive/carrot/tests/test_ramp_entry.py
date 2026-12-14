from types import SimpleNamespace as NS

import pytest

from opendbc.car.stock_can.profiles import get_stock_can_profile
from openpilot.selfdrive.controls.lib.ramp_entry import RampEntryGuard, SOFT_CAP


def state(**overrides):
  values = dict(canValid=True, canTimeout=False, gasPressed=False, brakePressed=False, softHoldActive=0,
                vehicleNaviCurveRoadAllowed=True, vehicleNaviCurveRouteActive=True, vehicleNaviCurveRouteState=1,
                vehicleNaviActive=False, vehicleNaviSectionActive=False, vehicleNaviCurveIsRamp=False,
                vehicleNaviTurnInfo=-1, vEgo=15., vehicleNaviCurveDistance=145., vehicleNaviCurveCurvature=-.005,
                vehicleNaviCurveTargetSpeed=64., vehicleNaviControlledAccessRoad=True, vehicleNaviJunctionType=1,
                vehicleNaviJunctionDistance=10., vehicleNaviFrwInfo=2, speedLimit=100.)
  return NS(**(values | overrides))


def connector(**overrides):
  return state(**(dict(vehicleNaviControlledAccessRoad=False, vehicleNaviJunctionType=2,
                       vehicleNaviFrwInfo=0, speedLimit=40.) | overrides))


LEAD = NS(status=True, dRel=21.)
EMPTY = NS(status=False, dRel=0.)


def follow(guard, cs, frames=20):
  for i in range(frames):
    assert guard.update(i * .05, cs, LEAD, 'lead0', -.15, enabled=True) == -.15


def after_loss(guard, cs, end=65):
  for i in range(20, end):
    target = guard.update(i * .05, state() if i < 50 else cs, EMPTY, 'cruise', .65, enabled=True)
    if i < 55:
      assert target == .65
  return target


def test_vehicle_opt_in():
  assert get_stock_can_profile('KIA_K8_HEV_PE').ramp_entry_guard
  assert not getattr(get_stock_can_profile('KIA_K8_HEV_1ST_GEN'), 'ramp_entry_guard', False)


def test_confirmed_exit_slews_down_holds_then_releases():
  guard = RampEntryGuard()
  follow(guard, state())
  assert after_loss(guard, connector(), 55) == .65
  series = [.65] + [guard.update(i * .05, connector(), EMPTY, 'cruise', .65, enabled=True) for i in range(55, 151)]
  assert min(series) == SOFT_CAP
  assert max(abs(b-a) for a, b in zip(series, series[1:])) <= .05001
  assert series[-1] == .65


@pytest.mark.parametrize('road', [
  state(), state(vehicleNaviFrwInfo=0, vehicleNaviJunctionType=0), connector(vehicleNaviControlledAccessRoad=True),
  connector(vehicleNaviCurveCurvature=.006), connector(speedLimit=100.), connector(speedLimit=0.),
  connector(vehicleNaviCurveDistance=400.), connector(vehicleNaviCurveRouteState=2),
  connector(vehicleNaviCurveRouteActive=False), connector(vehicleNaviCurveRoadAllowed=False),
  connector(vehicleNaviActive=True), connector(vehicleNaviSectionActive=True), connector(vehicleNaviCurveIsRamp=True),
  connector(vehicleNaviTurnInfo=9), connector(vehicleNaviCurveTargetSpeed=float('nan')),
])
def test_mainline_or_ambiguous_exit_never_changes_accel(road):
  guard = RampEntryGuard()
  follow(guard, state())
  assert after_loss(guard, road, 95) == .65


@pytest.mark.parametrize('change', [
  dict(gasPressed=True), dict(brakePressed=True), dict(canTimeout=True), dict(canValid=False),
  dict(vehicleNaviControlledAccessRoad=True), dict(vehicleNaviCurveRouteState=2), dict(softHoldActive=1),
])
def test_override_or_loss_of_evidence_clears_immediately(change):
  guard = RampEntryGuard()
  follow(guard, state())
  assert after_loss(guard, connector()) < .65
  assert guard.update(3.25, connector(**change), EMPTY, 'cruise', .65, enabled=True) == .65
  assert guard.update(3.3, connector(), EMPTY, 'cruise', .65, enabled=True) == .65


@pytest.mark.parametrize('pause,enabled,lead,source', [
  (.05, False, EMPTY, 'cruise'), (.4, True, EMPTY, 'cruise'), (.05, True, LEAD, 'lead0'), (.05, True, EMPTY, 'lead1'),
])
def test_interruptions_do_not_rearm(pause, enabled, lead, source):
  guard = RampEntryGuard()
  follow(guard, state())
  assert after_loss(guard, connector()) < .65
  assert guard.update(3.2 + pause, connector(), lead, source, .65, enabled=enabled) == .65
  assert guard.update(3.25 + pause, connector(), EMPTY, 'cruise', .65, enabled=True) == .65


def test_no_extension_and_no_braking_changes():
  guard = RampEntryGuard()
  follow(guard, state())
  assert after_loss(guard, connector()) < .65
  for i, request in enumerate((-.6, -2.5, 0., .02)):
    assert guard.update(3.25 + i * .05, connector(), EMPTY, 'cruise', request, enabled=True) == request


def test_lead_must_be_recent_close_and_sustained():
  for cs, frames in [(state(), 0), (state(), 8), (state(vehicleNaviJunctionDistance=125.), 20), (state(vehicleNaviFrwInfo=0), 20)]:
    guard = RampEntryGuard()
    follow(guard, cs, frames)
    assert after_loss(guard, connector(), 100) == .65
  guard = RampEntryGuard()
  follow(guard, state())
  assert after_loss(guard, state(), 90) == .65
  for i in range(90, 120):
    assert guard.update(i * .05, connector(), EMPTY, 'cruise', .65, enabled=True) == .65
