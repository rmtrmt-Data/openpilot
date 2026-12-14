import ast
import math
import time
from functools import partial
from numbers import Number
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from openpilot.cereal import car, log
from openpilot.common.realtime import DT_CTRL
from openpilot.common.constants import CV
from openpilot.selfdrive.car.voice_indicator import set_lane_change_blinkers
from openpilot.selfdrive.carrot.carrot_man_input import get_carrot_man
from openpilot.selfdrive.selfdrived.vehicle_faults import inhibit_faulted_controls
from opendbc.car.vehicle_model import VehicleModel
from opendbc.car.interfaces import CarInterfaceBase
from openpilot.selfdrive.controls.lib.drive_helpers import clip_curvature, get_lag_adjusted_curvature, laneless_curvature_smooth_tau, read_lat_accel_limits
from openpilot.selfdrive.controls.lib.lane_boundary_clamp import LaneBoundaryClamp, clamp_maneuver_active
from openpilot.selfdrive.controls.lib.lane_boundary_profiles import ClampProfile, VEHICLE_PROFILES
from openpilot.selfdrive.controls.lib.latcontrol import MIN_LATERAL_CONTROL_SPEED
from openpilot.selfdrive.controls.lib.latcontrol_torque import LatControlTorque
from openpilot.selfdrive.controls.lib.lateral_readiness import LateralStartupGate, lateral_vehicle_parameters
from openpilot.selfdrive.controls.lib.steer_ratio import resolve_vehicle_model_steer_ratio
from openpilot.selfdrive.controls.tests.test_lateral_readiness import Messages


def control_fixture(*, fingerprint='', clamp_enabled=False, clock=time):
  # Execute the complete production state_control and actual torque controller,
  # replacing only IPC/settings, the longitudinal loop and hardware construction.
  path = Path(__file__).parents[1] / 'controlsd.py'
  tree = ast.parse(path.read_text(encoding='utf8'))
  cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'Controls')
  names = {'lateral_control_allowed', 'state_control'}
  nodes = [n for n in tree.body + cls.body if isinstance(n, ast.FunctionDef) and n.name in names]
  ns = {'math': math, 'np': np, 'Number': Number, 'car': car, 'DT_CTRL': DT_CTRL, 'CV': CV,
        'MIN_LATERAL_CONTROL_SPEED': MIN_LATERAL_CONTROL_SPEED, 'LaneChangeState': log.LaneChangeState,
        'LaneChangeDirection': log.LaneChangeDirection, 'ACTUATOR_FIELDS': tuple(car.CarControl.Actuators.schema.fields),
        'clip_curvature': clip_curvature, 'get_lag_adjusted_curvature': get_lag_adjusted_curvature,
        'laneless_curvature_smooth_tau': laneless_curvature_smooth_tau, 'read_lat_accel_limits': read_lat_accel_limits,
        'time': clock, 'get_carrot_man': get_carrot_man, 'clamp_maneuver_active': clamp_maneuver_active,
        'resolve_vehicle_model_steer_ratio': resolve_vehicle_model_steer_ratio,
        'lateral_vehicle_parameters': lateral_vehicle_parameters,
        'set_lane_change_blinkers': set_lane_change_blinkers,
        'inhibit_faulted_controls': inhibit_faulted_controls,
        'cloudlog': NS(error=lambda msg: pytest.fail(msg))}
  exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), ns)
  cp = car.CarParams.new_message(brand='hyundai', carFingerprint=fingerprint, steerRatio=12.81, wheelbase=2.84, mass=1600,
                                 rotationalInertia=2700, centerToFront=1.136,
                                 tireStiffnessFront=100000, tireStiffnessRear=100000)
  torque = cp.lateralTuning.init('torque')
  torque.kp = 1.0
  torque.ki = 0.1
  torque.kf = 1.0
  torque.latAccelFactor = 2.963873863
  torque.friction = 0.07813665
  torque.useSteeringAngle = True
  cp = cp.as_reader()
  ci = NS(use_nnff=False, use_nnff_lite=False,
          torque_from_lateral_accel=lambda: partial(CarInterfaceBase.torque_from_lateral_accel_linear, None),
          get_pid_accel_limits=lambda *args: (-3.0, 2.0))
  sm = Messages()
  sm.update(longitudinalPlan=NS(), radarState=NS(), carrotMan=NS(vTurnSpeed=100), liveDelay=NS(lateralDelay=0.1))
  sm.frame = 1
  sm.recv_frame = {'longitudinalPlan': 1}
  sm.seen['carrotMan'] = False
  sm.logMonoTime = {'modelV2': clock.monotonic_ns()}
  sm['carState'].gearShifter = 'drive'
  sm['carState'].latEnabled = True
  settings = {'AlwaysLateral': True, 'SteerRatioRate': 88, 'CustomSR': 0, 'LatSmoothSec': 13, 'ClampEnable': clamp_enabled}
  params = NS(get=lambda key, default=None, **kw: settings.get(key, default),
              get_float=lambda k: float(settings.get(k, 0)), get_int=lambda k: int(settings.get(k, 0)),
              get_bool=lambda k: bool(settings.get(k, False)))
  control = NS(CP=cp, CI=ci, sm=sm, params=params, VM=VehicleModel(cp), LaC=LatControlTorque(cp, ci),
               LoC=NS(reset=lambda: None, update=lambda *args: (0.0, 0.0, 0.0), long_control_state='off'),
               carrot_controls=NS(lat_suspend_control=lambda cs, active: active), is_vw_meb=False,
               desired_curvature=0.0, lateral_startup=LateralStartupGate(), lateral_started=False,
               boundary_clamp=LaneBoundaryClamp.for_vehicle(cp.carFingerprint, params),
               steer_limited_by_safety=False)
  return control, lambda: ns['state_control'](control)


@pytest.mark.parametrize('fault', ['pandaCanFault', 'stockSccFault'])
def test_confirmed_vehicle_fault_blocks_always_lateral_in_full_control_loop(fault):
  control, step = control_fixture()
  control.sm['selfdriveState'].enabled = control.sm['selfdriveState'].active = True
  step()
  control.sm['onroadEvents'] = [log.OnroadEvent.new_message(name=fault)]
  cc, _ = step()
  assert not cc.enabled and not cc.latActive and not cc.longActive
  assert cc.actuators.torque == 0


@pytest.mark.parametrize('enabled', [False, True])
def test_full_control_loop_waits_only_for_first_readiness(enabled):
  control, step = control_fixture()
  sm = control.sm
  sm['selfdriveState'].enabled = sm['selfdriveState'].active = enabled
  live = sm['liveParameters']
  sm['liveParameters'] = log.LiveParametersData.new_message()
  sm.seen['liveParameters'] = sm.seen['modelV2'] = False
  for _ in range(1500):  # longer than either initialization timeout
    cc, state = step()
    assert not cc.latActive and cc.actuators.torque == 0
    assert control.VM.sR == pytest.approx(12.81 * 0.88, rel=1e-6)
    assert abs(control.curvature) < 0.01
  sm['liveParameters'] = live
  sm.seen['liveParameters'] = sm.seen['modelV2'] = True
  control.desired_curvature = -0.15  # previous geometry/activation must not leak through
  cc, state = step()
  assert cc.latActive
  assert math.isfinite(cc.actuators.torque)
  assert abs(cc.actuators.curvature - control.curvature) < 0.001
  control.LaC.pid.i = 0.8
  sm.alive['modelV2'] = False
  cc, state = step()
  assert cc.latActive and control.LaC.pid.i > 0.7
  # Neither disengagement nor later invalidity rearms startup or nominal fallback.
  sm['carState'].latEnabled = False
  sm.valid['liveParameters'] = False
  live.steerRatio = 15.5
  cc, _ = step()
  assert not cc.latActive
  assert control.VM.sR == pytest.approx(15.5 * 0.88, rel=1e-6)
  assert control.LaC.pid.i > 0.7
  sm['carState'].latEnabled = True
  control.desired_curvature = 0.01
  cc, _ = step()
  assert cc.latActive and control.lateral_startup.ready
  assert cc.actuators.curvature > 0.005  # no new measured-curvature reset on reengagement


def test_normal_torque_reset_preserves_existing_integral_and_nn_history():
  control, _ = control_fixture()
  from collections import deque
  lac = control.LaC
  lac.use_nnff = True
  for name in ('lateral_accel_desired_deque', 'roll_deque', 'error_deque'):
    setattr(lac, name, deque([100.0] * 30, maxlen=30))
  lac.pid.i = 0.8
  lac.reset()
  assert lac.pid.i == 0.8
  assert len(lac.roll_deque) == len(lac.error_deque) == len(lac.lateral_accel_desired_deque) == 30


@pytest.mark.parametrize('meb', [False, True])
@pytest.mark.parametrize('active,lane,points', [(False, True, True), (True, False, True), (True, True, False), (True, True, True)])
def test_lane_tuning_reads_only_when_used_and_remains_live(active, lane, points, meb):
  control, step = control_fixture()
  control.lateral_startup.ready = True
  control.is_vw_meb = meb
  control.calibrated_pose = None
  control.meb_curvature_pid = NS(reset=lambda: None, update=lambda *a, **kw: 0.)
  reads = []
  original = control.params.get_float
  control.params.get_float = lambda key: (reads.append(key), original(key))[1]
  control.sm['carState'].latEnabled = active
  plan = control.sm['lateralPlan']
  plan.useLaneLines = lane
  if points:
    plan.psis = [0.] * 17
    plan.curvatures = [0.001] * 17
    plan.distances = list(range(17))
  for _ in range(2):
    reads.clear()
    step()
    for key in ('LatSmoothSec', 'SteerActuatorDelay'):
      assert reads.count(key) == int(active and lane and points)
    assert 'SteerRatioRate' in reads and 'CustomSR' in reads


def test_live_curvature_limits_keep_defaults_and_follow_settings():
  values = {}
  params = NS(get=lambda k, *, return_default: values.get(k))
  defaults = read_lat_accel_limits(params)
  assert defaults == (4.5, 3., 5.)
  for v in (4., 80 / 3.6, 100 / 3.6, 120 / 3.6, 40.):
    assert clip_curvature(v, .01, .05, .01) == clip_curvature(v, .01, .05, .01, *defaults)
  values.update(LatAccelMaxLow=40, LatAccelMaxHigh=20, LatJerkMax=30)
  limits = read_lat_accel_limits(params)
  assert limits == (4., 2., 3.)
  for kph, expected in ((80., 4.), (100., 3.), (120., 2.)):
    speed = kph / 3.6
    for side in (-1., 1.):
      result, limited = clip_curvature(speed, side * .05, side * .05, 0., *limits)
      assert limited
      assert result * speed ** 2 == pytest.approx(side * expected)
  assert clip_curvature(10., 0., .1, 0., *limits)[0] == pytest.approx(3. * DT_CTRL / 100.)
  values.update(LatAccelMaxLow=math.nan, LatAccelMaxHigh=math.inf, LatJerkMax='bad')
  assert read_lat_accel_limits(params) == defaults


def test_laneless_low_speed_smooth_tau_damps_straight_wobble_only():
  assert laneless_curvature_smooth_tau(30.0 / 3.6, 0.001, 0.001) == pytest.approx(0.10)
  assert laneless_curvature_smooth_tau(25.0, 0.001, 0.001) == pytest.approx(0.10)
  assert laneless_curvature_smooth_tau(3.0, 0.002, 0.001) == pytest.approx(0.26)
  mid_tau = laneless_curvature_smooth_tau(20.0 / 3.6, 0.002, 0.002)
  assert 0.15 < mid_tau < 0.22
  assert laneless_curvature_smooth_tau(3.0, 0.020, 0.005) == pytest.approx(0.10)
  assert laneless_curvature_smooth_tau(3.0, 0.002, -0.020) == pytest.approx(0.10)


@pytest.mark.parametrize('fingerprint,enabled,side,override,expected_active', [
  ('KIA_K8_HEV_PE', False, 'right', 'steeringPressed', False),
  ('UNREGISTERED', True, 'left', 'leftBlinker', False),
  ('KIA_K8_HEV_PE', True, 'right', 'rightBlinker', True),
  ('KIA_K8_HEV_PE', True, 'left', 'steeringPressed', True),
  ('TEST_SEDAN', True, 'left', 'steeringPressed', True),
])
def test_laneless_clamp_enters_before_original_smoothing_and_limits_then_yields(monkeypatch, fingerprint, enabled, side, override, expected_active):
  monkeypatch.setitem(VEHICLE_PROFILES, 'TEST_SEDAN', ClampProfile(lane_cm=120, edge_cm=95, steer_gain_tenths=8))
  now = 1_000_000_000
  control, step = control_fixture(fingerprint=fingerprint, clamp_enabled=enabled, clock=NS(monotonic_ns=lambda: now))
  cs, md = control.sm['carState'], control.sm['modelV2']
  cs.vEgo = 16.0
  cs.steeringAngleDeg = 0.0
  md.position.x, md.position.y = [0., 40.], [0., 0.]
  sign = 1 if side == 'left' else -1
  lane = md.init('laneLines', 4)[1 if side == 'left' else 2]
  lane.x, lane.y = [0., 40.], [-sign * .75] * 2
  md.laneLineProbs = [0., float(side == 'left'), float(side == 'right'), 0.]
  md.laneLineStds = [1., .05, .05, 1.]
  control.lateral_startup.ready = True
  prev = 0.
  clip_observed = False
  assisted_clip_observed = False
  for frame in range(24):
    # Reuse each 20 Hz model across five real 100 Hz state_control cycles.
    if frame % 5 == 0:
      control.sm.logMonoTime['modelV2'] = now
    setattr(cs, override, frame >= 20)
    md.action.desiredCurvature = .025 if frame in (0, 4) else 0.
    # At 16 m lookahead the path at y=0 intrudes by at least 0.45 m. During these 20
    # ticks the 0.01/m/s slew rate dominates the pure-pursuit and accel caps.
    offset = sign * .01 * (frame * DT_CTRL) if expected_active and frame < 20 else 0.
    target = md.action.desiredCurvature + offset
    tau = laneless_curvature_smooth_tau(cs.vEgo, target, prev)
    smooth = prev + (target - prev) * (1. - math.exp(-DT_CTRL / tau))
    expected, _ = clip_curvature(cs.vEgo, prev, smooth, 0.)
    clip_observed |= abs(expected - smooth) > 1e-6
    assisted_clip_observed |= offset != 0 and abs(expected - smooth) > 1e-6
    cc, _ = step()
    assert cc.latActive
    assert cc.actuators.curvature == pytest.approx(expected, abs=1e-9)
    if expected_active and frame == 19:
      assert sign * cc.actuators.curvature > .0005
    prev = expected
    now += 10_000_000
  assert clip_observed  # The path through the stock curvature limiter was exercised.
  assert assisted_clip_observed == expected_active
