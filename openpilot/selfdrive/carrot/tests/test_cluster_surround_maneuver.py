"""Tests for navigation illustration only. No GL window, GPS, or controls."""
from dataclasses import replace
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cluster"))

import cluster_renderer as cr
import cluster_scene as sc
from cluster_live import standby_state
from cluster_models import ModelPathPoint
from cluster_stock_guidance import StockFork, StockTurn, stock_turn
from cluster_surround_maneuver import ManeuverRoad


def state_for(info, icon=0, **fields):
  cue = SimpleNamespace(canValid=True, vehicleNaviTurnSource=1, vehicleNaviTurnDisplayType=icon,
                        vehicleNaviTurnInfo=info, vehicleNaviTurnDistance=28.)
  turn = stock_turn(cue, valid=True, age=.05, path_fresh=True)
  points = tuple(ModelPathPoint(x, 0.) for x in range(0, 95, 2))
  state = replace(standby_state(), gear_text="D", onroad=True, lane_change_phase="idle", lanes=(), model_path=points, stock_turn=turn)
  return replace(state, **fields)


def paint(state, now=1., road=None, dark=True):
  scene = sc.build_cluster_scene(state, surround=True)
  return (road or ManeuverRoad()).markings(state, scene, dark, now)


@pytest.mark.parametrize("info,icon,sign", (
  (1, 0x46, -1), (2, 0x43, 1), (1, 0x47, -1), (2, 0x51, 1), (3, 0x41, -1), (4, 0x42, 1),
  (4, 0xA1, 1), (4, 0xA4, 1), (7, 0x48, -1), (10, 0x43, 1), (10, 0x44, 1), (10, 0x45, -1),
))
@pytest.mark.parametrize("dark", (True, False))
def test_direction_and_bounded_geometry(info, icon, sign, dark):
  state = state_for(info, icon)
  marks = paint(state, dark=dark)
  assert 1 < len(marks) < 50
  for mark in marks:
    assert 2 <= len(mark.left) == len(mark.right) <= 48
    assert all(math.isfinite(c) for p in (*mark.left, *mark.right) for c in (p.x, p.y, p.z))
  tip = marks[-1].left[-1]
  assert tip.x * sign > 2.
  if info == 7:
    assert tip.y < marks[-1].left[0].y
  assert state.stock_turn.distance_m == 28.


@pytest.mark.parametrize("info,icon", ((6, 0x30), (8, 0x70), (10, 0x60), (10, 0x69), (10, 0x66)))
def test_notifications_and_roundabout_without_invented_exit(info, icon):
  shapes = paint(state_for(info, icon))
  assert shapes
  assert max(abs(p.x) for strip in shapes for p in (*strip.left, *strip.right)) < 5.


def test_city_angle_only_when_matching_and_available():
  def parse(angle):
    cs = SimpleNamespace(canValid=True, vehicleNaviTurnSource=2, vehicleNaviTurnInfo=2, vehicleNaviTurnAngle=angle,
                         vehicleNaviTurnDistance=28., vehicleNaviCurveRouteActive=True, vehicleNaviCurveRouteState=1)
    return stock_turn(cs, valid=True, age=0., path_fresh=True)
  for bad in (-80., 0., 160., math.nan):
    assert parse(bad).angle_deg == 0.
  assert parse(68.).angle_deg == 68.
  ends = [paint(state_for(2, stock_turn=parse(a)))[-1].left[-1] for a in (68., 90., 110.)]
  assert ends[0].y > ends[1].y > ends[2].y


@pytest.mark.parametrize("fields", (
  dict(external_nav_active=True), dict(onroad=False), dict(gear_text="P"), dict(gear_text="R"),
  dict(left_signal=True), dict(lane_change_phase="changing"), dict(model_path=()),
  dict(stock_turn=None), dict(stock_turn=StockTurn(2, 20., path_fresh=False)), dict(stock_turn=StockTurn(2, 91., path_fresh=True)),
  dict(model_path=(ModelPathPoint(0., 0.), ModelPathPoint(5., math.nan))),
))
def test_suppress_missing_or_conflicting_inputs(fields):
  assert not paint(state_for(2, **fields))


def test_completed_turn_does_not_restart_before_distance_clears():
  road = ManeuverRoad()
  bend = tuple(ModelPathPoint(x, x * x * .026) for x in range(17))
  turning = state_for(2, model_path=bend, steering_angle_deg=-75.)
  assert paint(turning, 1., road)
  assert road.entered
  # Less curvature while unwinding the wheel must not cause a second schematic.
  easing = tuple(ModelPathPoint(x, x * .18) for x in range(17))
  assert paint(replace(turning, model_path=easing), 1.05, road)
  straight = state_for(2, steering_angle_deg=0.)
  assert not paint(straight, 1.1, road)
  assert not paint(straight, 1.4, road)
  assert not paint(turning, 1.5, road)
  assert paint(state_for(1), 1.6, road)
  assert not paint(state_for(9), 1.7, road)
  assert paint(straight, 1.8, road)


def test_keep_paired_fork_exclusive_and_show_one_cue_if_no_curve_samples():
  pair = StockFork(2.8, -9.8, (100,) * 10, (-50,) * 10)
  turn = StockTurn(4, 28., path_fresh=True, fork=pair)
  assert not paint(state_for(4, stock_turn=turn))
  unshaped = replace(turn, fork=StockFork(2.8, -9.8))
  assert paint(state_for(4, stock_turn=unshaped))[-1].left[-1].x > 0.


def test_turn_uses_real_distance_even_in_same_display_bucket():
  a = paint(state_for(1, stock_turn=StockTurn(1, 37., path_fresh=True)))
  b = paint(state_for(1, stock_turn=StockTurn(1, 54., path_fresh=True)))
  assert a[-1].left[-1].y < b[-1].left[-1].y


def test_preparing_matching_turn_does_not_blink_off_when_indicator_comes_on():
  s = state_for(2, lane_change="right", right_signal=True, lane_change_progress=0., lane_change_phase="preparing")
  assert paint(s)
  assert not paint(replace(s, lane_change="left"))
  assert not paint(replace(s, lane_change_progress=.3))
  assert not paint(replace(s, lane_change_phase="changing"))


def test_horizon_does_not_invent_uturn_from_unsupported_code():
  cs = SimpleNamespace(canValid=True, vehicleNaviCurveRouteState=1, vehicleNaviCurveRouteActive=True,
                       vehicleNaviTurnSource=2, vehicleNaviTurnInfo=7, vehicleNaviTurnDistance=33.)
  assert stock_turn(cs, valid=True, age=.01, path_fresh=True) is None


def test_mode8_only_and_no_leak_between_cached_scenes(monkeypatch):
  renderer = cr.ClusterUiRenderer(screen_mode=8)
  frames = []
  renderer._draw_scene = lambda scene, *_args, **_kw: frames.append(scene)
  monkeypatch.setattr(cr.rl, "clear_background", lambda _: None)
  state = state_for(7, 0x48)
  renderer._render_world(state, (False, False))
  assert frames[-1].maneuver_path and not frames[-1].fork_path
  for info in (9, 0, 5, 11):
    renderer._render_world(state_for(info), (False, False))
    assert not frames[-1].maneuver_path
  renderer.screen_mode = 0
  renderer._render_world(state, (False, False))
  assert not frames[-1].maneuver_path
