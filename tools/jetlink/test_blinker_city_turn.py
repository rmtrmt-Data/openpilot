from types import SimpleNamespace as NS

import pytest

from blink_city_turn import CityTurnLead, lead_distance
from blink_policy import Policy


@pytest.fixture
def approach():
  values = dict(VehicleNaviAtcAngleSignal=True, VehicleNaviAtcSignalShallow=70,
                VehicleNaviAtcSignalNormal=85, VehicleNaviAtcSignalSharp=100)
  params = NS(get_int=values.__getitem__, get_bool=values.__getitem__)
  nav = NS(atcType='atc right', vehicleNaviAtcActive=True, externalRouteActive=False, xTurnInfo=2)
  cs = NS(vehicleNaviTurnSource=2, vehicleNaviTurnInfo=2, vehicleNaviTurnAngle=94.21875,
          vehicleNaviControlledAccessRoad=False, naviMotorway=False, naviTunnel=False, naviRoundabout=False,
          canValid=True, canTimeout=False, gearShifter='drive', brakePressed=False, steerFaultTemporary=False,
          steerFaultPermanent=False, turnSignalDriverValid=True, blinkerLever=0, turnSignalDriverDirection=0,
          blinkerLamp=0, leftBlinker=False, rightBlinker=False, vehicleNaviCurrentLane=0, vehicleNaviLaneCount=0,
          vehicleNaviJunctionType=0, vehicleNaviExitPoints=[], steeringPressed=False, steeringTorque=0.,
          steeringAngleDeg=0., vEgo=10.)
  # A completed lane signal may leave its type set while the direction is already none.
  meta = NS(autoTurnSignalLaneChange=True, autoTurnSignal='none', cityLaneSignalRequestMonoTime=0, laneChangeState='off')
  lead, policy = CityTurnLead(), Policy()

  def step(t, distance, allowed=True, ready=True, offset=0., epoch=0):
    cs.vehicleNaviTurnDistance = nav.xDistToTurn = distance
    auto = lead.update(t, params, cs, nav, meta, (epoch, 200 - distance + offset),
                       allowed=allowed, hold=policy.hold, peer_ready=ready)
    return policy.update(t, 2, True, [], cs.vEgo, 0., 'drive', False, auto, True)[1]
  return NS(cs=cs, nav=nav, meta=meta, params=params, values=values, step=step, policy=policy)


@pytest.mark.parametrize('angle,meters', [(-45., 70), (64.99, 70), (-65., 85), (105., 85), (-106., 100),
                                           (135., 100), (136., 0), (18., 0), (float('nan'), 0)])
def test_distance_bands(approach, angle, meters):
  assert lead_distance(approach.params, angle, 10.) == meters


def test_speed_and_setting_limits(approach):
  a = approach
  assert lead_distance(a.params, 90., 16.) == 96.
  assert lead_distance(a.params, 90., 24.) == 120.
  a.values['VehicleNaviAtcSignalNormal'] = 95
  assert lead_distance(a.params, 90., 8.) == 95.
  a.values['VehicleNaviAtcSignalNormal'] = 200
  assert not lead_distance(a.params, 90., 8.)


@pytest.mark.parametrize('left', [False, True])
def test_stable_approach_then_genuine_turn_uses_one_lamp(approach, left):
  a = approach
  direction = 'left' if left else 'right'
  if left:
    a.cs.vehicleNaviTurnAngle = -88.59375
    a.cs.vehicleNaviTurnInfo = a.nav.xTurnInfo = 1
    a.nav.atcType = 'atc left'
  assert a.step(10., 86.) is None
  hold = a.step(10.1, 85.)
  assert hold['source'] == 'turn' and hold['direction'] == direction
  a.cs.blinkerLamp = a.cs.vehicleNaviTurnInfo
  for i in range(1, 43):
    assert a.step(10.1 + .1 * i, 85. - i, ready=False)['id'] == hold['id']
  a.nav.atcType = 'turn ' + direction
  assert a.step(14.4, 42., ready=False)['id'] == hold['id']
  # The existing turn detector takes over without a second physical request.
  assert a.policy.update(14.45, 2, True, [], 10., 0., 'drive', False, ('turn', direction), True)[1]['id'] == hold['id']


@pytest.mark.parametrize('reason', ['brake', 'lever', 'invalid', 'route', 'angle', 'lane', 'priority', 'signal',
                                    'fork', 'outage', 'off', 'roundabout', 'epoch', 'jump', 'junction', 'earlier', 'motorway'])
def test_cancel_no_restart_inside_window(approach, reason):
  a = approach
  assert not a.step(10., 86.)
  assert a.step(10.1, 85.)
  if reason == 'brake':
    a.cs.brakePressed = True
  elif reason == 'lever':
    a.cs.turnSignalDriverDirection = 2
  elif reason == 'invalid':
    a.cs.turnSignalDriverValid = False
  elif reason == 'route':
    a.nav.externalRouteActive = True
  elif reason == 'angle':
    a.cs.vehicleNaviTurnAngle = -90.
  elif reason == 'lane':
    a.meta.laneChangeState = 'laneChangeStarting'
  elif reason == 'signal':
    a.meta.autoTurnSignal = 'right'
  elif reason == 'priority':
    a.meta.cityLaneSignalRequestMonoTime = 10
  elif reason == 'fork':
    a.cs.vehicleNaviTurnSource = 3
  elif reason == 'off':
    a.values['VehicleNaviAtcAngleSignal'] = False
  elif reason == 'roundabout':
    a.cs.naviRoundabout = True
  elif reason == 'junction':
    a.cs.vehicleNaviJunctionType, a.cs.vehicleNaviJunctionDistance = 1, 52.
  elif reason == 'earlier':
    a.cs.vehicleNaviExitPoints = [NS(distance=25.)]
  elif reason == 'motorway':
    a.cs.naviMotorway = True
  assert not a.step(10.2, 84., allowed=reason != 'outage', epoch=int(reason == 'epoch'), offset=15. if reason == 'jump' else 0.)
  assert not a.step(10.3, 83.)


def test_no_join_or_adoption_of_manual_lamp(approach):
  a = approach
  assert not a.step(10., 80.)
  assert not a.step(10.05, 79.)
  a.cs.rightBlinker = True
  assert not a.step(10.1, 86.)
  assert not a.step(10.2, 85.)
  a.cs.rightBlinker = False
  assert not a.step(10.3, 84.)


def test_no_relight_when_previous_lane_attempt_was_cancelled(approach):
  a = approach
  a.meta.cityLaneSignalRequestMonoTime = 1
  assert not a.step(10., 100.)
  a.meta.cityLaneSignalRequestMonoTime = 0
  assert not a.step(11.4, 86.)
  assert not a.step(11.5, 85.)
  assert not a.step(13.5, 65.)


def test_handover_does_not_wait_forever_for_a_missing_cue(approach):
  a = approach
  assert not a.step(10., 86.)
  assert a.step(10.1, 85.)
  a.nav.atcType = 'turn right'
  assert a.step(10.2, 84.)
  assert a.step(10.4, 82.)
  assert not a.step(10.6, 80.)


@pytest.mark.parametrize('enabled,braking', [(False, False), (True, False), (True, True)])
def test_native_worker_only_advances_physical_turn_hold(approach, monkeypatch, enabled, braking):
  import json
  import sys
  from contextlib import nullcontext
  from test_blinker import Vehicle
  import blink_source as source
  from openpilot.selfdrive.carrot.bluetooth import model
  from opendbc.car.hyundai.values import HyundaiSafetyFlags

  a = approach
  sm, sent, received = Vehicle(speed=10.), [], set()
  sm['carState'] = a.cs
  a.cs.latEnabled = True
  a.nav.vehicleNaviAtcRequiresLong = True
  sm['carrotMan'] = a.nav
  a.meta.desire = 'none'
  sm['modelV2'] = NS(meta=a.meta)
  sm['livePose'] = NS(inputsOK=True, sensorsOK=True, posenetOK=True, orientationNED=NS(valid=True, z=0.))
  sm.services = list(sm)
  sm.valid, sm.alive = dict.fromkeys(sm, True), dict.fromkeys(sm, True)
  a.values.update(AutoBlinkerControl=2, VehicleNaviAtcMode=2, VehicleNaviAtcSeparateSettings=True,
                  VehicleNaviAtcAngleSignal=enabled, IsOnroad=True, CanfdBlinkerKick=True)
  params = NS(get=lambda _: b'cp', get_int=lambda key: int(a.values.get(key, 0)), get_bool=lambda key: bool(a.values.get(key)))
  car = NS(carFingerprint='KIA_K8_HEV_PE', brand='hyundai', passive=False,
           safetyConfigs=[NS(safetyParam=HyundaiSafetyFlags.CANFD_BLINKER_KICK)])
  monkeypatch.setitem(sys.modules, 'openpilot.common.params', NS(Params=lambda: params))
  monkeypatch.setitem(sys.modules, 'openpilot.cereal', NS(messaging=NS(SubMaster=lambda _: sm),
                      car=NS(CarParams=NS(from_bytes=lambda _: nullcontext(car)))))
  clock = [10.]

  def tick(_):
    i = len(sent)
    clock[0] = 10. + i * .05
    sm.recv_time = dict.fromkeys(sm, clock[0])
    a.cs.vehicleNaviTurnDistance = a.nav.xDistToTurn = 87 - i * .5
    sm['selfdriveState'].atcTurnStartMonoTime = 0
    sm['selfdriveState'].atcTurnDirection = 'none'
    if braking and i >= 6:
      a.cs.brakePressed = True

  def receive(_):
    i = len(sent)
    received.add(i)
    if i == 9:
      return b''
    hold = sent[-1]['hold'] if sent else None
    return json.dumps(dict(stamp=clock[0], state='ready', accepted_id=hold['id'] if hold else None)).encode()

  sm.update = tick
  sock = NS(setblocking=lambda _: None, recv=receive, send=lambda raw: sent.append(json.loads(raw)))
  monkeypatch.setattr(source.socket, 'socket', lambda **kwargs: sock)
  monkeypatch.setattr(source.select, 'select', lambda *args: ([sock] if len(sent) not in received else [], [], []))
  monkeypatch.setattr(source.time, 'monotonic', lambda: clock[0])
  monkeypatch.setattr(source.time, 'sleep', lambda _: None)
  monkeypatch.setattr(model, 'read_json', lambda *args: {})
  monkeypatch.setattr(model, 'config', dict)
  monkeypatch.setattr(model, 'atomic_json', lambda *args: None)
  source.main(0, kick=True)
  assert len(sent) == 9
  for i, packet in enumerate(sent):
    assert packet['tbt_lane_request'] is None
    assert bool(packet['hold']) == (enabled and i >= 4 and not (braking and i >= 6))
    if packet['hold']:
      assert packet['indicator_origin'] == 'turn' and packet['hold']['direction'] == 'right'
      assert packet['long_required_id'] == packet['hold']['id']
  assert a.nav.atcType == 'atc right' and sm['selfdriveState'].atcTurnStartMonoTime == 0
