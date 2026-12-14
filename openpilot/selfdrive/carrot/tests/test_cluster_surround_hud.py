"""Display-only checks for screen 8. Use the normal route parser without opening a window."""
from dataclasses import replace
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cluster"))

import cluster_surround_hud as hud
from cluster_config import DARK_CLUSTER_THEME, LIGHT_CLUSTER_THEME
from cluster_live import standby_state
from cluster_models import DetectedVehicle, LaneMarking, ModelPathPoint
from cluster_surround_fork import ForkRoad
import cluster_scene as scene
from cluster_stock_guidance import StockLaneDisplay, StockLanes, StockTurn, stock_turn
from cluster_renderer import ClusterUiRenderer
from cluster_route_replay import RouteLogParser, blend_frames, frame_to_state


def test_assistance_tracks_valid_controls_in_timestamp_order():
  parser = RouteLogParser(recompute_cutins=False)
  cs = SimpleNamespace(canValid=True)
  steering = SimpleNamespace(latActive=True, longActive=False)
  both = SimpleNamespace(latActive=True, longActive=True)
  parser._update_car_control(steering, 1.)
  parser._update_car_control(both, 1.1)
  assert parser._frame_from_car_state(cs, .99).assist_activity is None
  a = parser._frame_from_car_state(cs, 1.07)
  b = parser._frame_from_car_state(cs, 1.12)
  assert frame_to_state(a).assist_activity == (True, False)
  assert frame_to_state(b).assist_activity == (True, True)
  assert blend_frames(a, b, .95).assist_activity == (True, False)
  assert blend_frames(a, b, 1.).assist_activity == (True, True)
  assert parser._frame_from_car_state(cs, 1.12, car_state_valid=False).assist_activity is None
  assert parser._frame_from_car_state(cs, 1.12, display_time=1.5).assist_activity is None
  assert parser._frame_from_car_state(cs, 1.41).assist_activity is None
  parser._update_car_control(steering, 1.13, valid=False)
  assert parser._frame_from_car_state(cs, 1.14).assist_activity is None
  parser._update_car_control(both, 1.15)
  assert parser._frame_from_car_state(SimpleNamespace(canValid=False), 1.16).assist_activity is None


@pytest.fixture
def readouts(monkeypatch):
  monkeypatch.setattr(hud, "rl", MagicMock())

  def render(state, theme=DARK_CLUSTER_THEME, metric=True):
    renderer = ClusterUiRenderer(language="ko", screen_mode=8, is_metric=metric)
    labels = {}
    bars = []
    renderer._draw_text = lambda text, x, y, *_args, **_kwargs: labels.update({text: (x, y)})
    renderer._measure_text = lambda *_: (50., 30.)
    renderer._rounded_rect = lambda _x, _y, w, h, _r, fill: bars.append(fill) if (w, h) == (29, 12) else None
    renderer._draw_clean_slowdown_badge = MagicMock(return_value=260.)
    renderer._draw_clean_safety_chip = MagicMock()
    hud.draw_surround_hud(renderer, state, theme, (False, False))
    renderer._draw_clean_safety_chip.assert_called_once_with(state, theme, 260.)
    return labels, bars
  return render


@pytest.mark.parametrize("activity", (None, (True, False), (False, True), (True, True), (False, False)))
def test_cruise_setting_does_not_imply_activity(readouts, activity):
  state = replace(standby_state(), cruise_kph=95, cruise_display_state="engaged", lfa_active=True,
                  assist_activity=activity, ev_mode_active=True, ev_mode_valid=False, gear_text="6")
  labels, _ = readouts(state)
  assert "D6" in labels and "EV" not in labels and "95" in labels
  assert ("조향" in labels) == bool(activity and activity[0])
  assert ("가감속" in labels) == bool(activity and activity[1])


@pytest.mark.parametrize("metric", (True, False))
def test_day_and_night_show_the_same_primary_lead_and_gap(readouts, metric):
  state = replace(standby_state(), cruise_kph=90, cruise_display_state="engaged", cruise_gap=2,
                  ev_mode_active=True, ev_mode_valid=True, right_blindspot=True,
                  detected_vehicles=(DetectedVehicle("RF", 5., 3.), DetectedVehicle("L1", 32., 0., primary=True)))
  light, bars = readouts(state, LIGHT_CLUSTER_THEME, metric)
  dark, _ = readouts(state, DARK_CLUSTER_THEME, metric)
  assert light == dark
  assert {"앞차 거리", "차간 단계", "EV", "우측 사각지대"}.issubset(light)
  assert ({"32", "m"} if metric else {"105", "ft"}).issubset(light)
  assert len(bars) == 4 and bars[0] == bars[1] != bars[2] == bars[3]
  inactive = replace(state, cruise_display_state="off", blindspot_data_valid=False, detected_vehicles=state.detected_vehicles[:1])
  labels, bars = readouts(inactive, metric=metric)
  assert not {"차간 단계", "우측 사각지대", "m", "ft"}.intersection(labels)
  assert not bars


def test_stock_turn_source_and_freshness():
  cs = SimpleNamespace(canValid=True, vehicleNaviTurnSource=2, vehicleNaviTurnInfo=2,
                       vehicleNaviTurnDistance=22., vehicleNaviCurveRouteActive=True, vehicleNaviCurveRouteState=1)

  def parse(valid=True, age=.03, **changes):
    sample = SimpleNamespace(**(vars(cs) | changes))
    return stock_turn(sample, valid=valid, age=age, path_fresh=True)

  assert parse() == StockTurn(2, 22., path_fresh=True)
  for distance in (0., -1., float("inf"), float("nan"), None):
    assert parse(vehicleNaviTurnDistance=distance) is None
  assert parse(age=-.1) is None and parse(age=.31) is None and parse(valid=False) is None
  assert parse(canTimeout=True) is None and parse(canValid=False) is None
  assert parse(vehicleNaviCurveRouteActive=False) is None and parse(vehicleNaviCurveRouteState=2) is None
  assert parse(vehicleNaviTurnSource=0, vehicleNaviJunctionLane=4) is None
  assert parse(vehicleNaviTurnSource=3) is None and parse(vehicleNaviTurnInfo=4) is None
  assert parse(vehicleNaviTurnSource=3, vehicleNaviTurnInfo=4).info == 4
  assert parse(vehicleNaviTurnSource=1, vehicleNaviCurveRouteActive=False).info == 2
  parser = RouteLogParser(recompute_cutins=False)
  assert frame_to_state(parser._frame_from_car_state(cs, 1.)).stock_turn == StockTurn(2, 22.)
  assert parser._frame_from_car_state(cs, 1., display_time=1.4).stock_turn is None


def test_stock_card_without_a_matching_bend_still_shows_direction(readouts, monkeypatch):
  monkeypatch.setattr(hud, "_draw_stock_arrow", MagicMock())
  state = replace(standby_state(), stock_turn=StockTurn(2, 22.))
  labels, _ = readouts(state)
  assert {"20", "m", "우회전"}.issubset(labels)
  assert state.stock_turn.distance_m == 22.
  assert "우회전" not in readouts(replace(state, external_nav_active=True))[0]
  assert "우회전" not in readouts(replace(state, stock_turn=None))[0]


@pytest.mark.parametrize("distance,number,unit", (
  (0.1, "5", "m"), (5, "5", "m"), (7.5, "10", "m"), (29.9, "30", "m"),
  (30, "50", "m"), (74.9, "50", "m"), (75, "100", "m"), (449, "450", "m"),
  (499.9, "500", "m"), (500, "500", "m"), (549, "500", "m"), (550, "600", "m"),
  (999, "1000", "m"), (1000, "1.0", "km"), (1100, "1.1", "km"), (1150, "1.2", "km"),
  (10250, "10.3", "km"),
))
def test_surround_turn_distance_steps(distance, number, unit):
  assert hud.turn_distance_parts(distance, True) == (number, unit)


def test_surround_turn_distance_keeps_imperial_units():
  assert hud.turn_distance_parts(22., False) == ("72", "ft")
  assert hud.turn_distance_parts(1609., False) == ("1.0", "mi")


@pytest.mark.parametrize("sign,info", ((1, 2), (-1, 1)))
def test_ground_markings_only_follow_visible_matching_model_path(sign, info):
  turn = StockTurn(info, 22., path_fresh=True)
  points = tuple(ModelPathPoint(x, sign * .025 * x * x) for x in range(19))
  state = replace(standby_state(), stock_turn=turn, model_path=points, lanes=(), lane_change_phase="idle")
  path = scene.surround_path_strips(state, 3.6, (), LIGHT_CLUSTER_THEME)
  assert hud.stock_route_markings(state, path, False)
  assert not hud.stock_route_markings(state, (), False)
  for other in (None, replace(turn, info=3-info), replace(turn, distance_m=46.), replace(turn, path_fresh=False)):
    assert not hud.stock_route_markings(replace(state, stock_turn=other), path, True)
  for change in (dict(external_nav_active=True), dict(lane_change_phase="starting"),
                 dict(left_signal=sign > 0, right_signal=sign < 0), dict(model_path=()),
                 dict(model_path=tuple(ModelPathPoint(x, 0.) for x in range(19))),
                 dict(right_road_edge_points=points) if sign == 1 else dict(left_road_edge_points=points)):
    assert not hud.stock_route_markings(replace(state, **change), path, False)


def _map_state(t, count=3, left=21, right=10, **overrides):
  ts = round(t * 1e9)
  geom = SimpleNamespace(receivedMonoTime=ts, leftValid=True, rightValid=True, leftPositionM=-1.6, rightPositionM=1.7)
  fields = {"canValid": True, "gearShifter": "drive", "stockMapLaneCount": count, "leftLaneLine": left, "rightLaneLine": right,
            "laneLineInfoMonoTime": ts, "stockLaneGeometry": geom, "vEgo": 15.0, "steeringAngleDeg": 0.}
  return SimpleNamespace(**{**fields, **overrides})


def test_verified_position_wins_and_never_interpolates():
  parser = RouteLogParser(recompute_cutins=False)
  def sample(t, current, count, **kwargs):
    cs = _map_state(t, vehicleNaviCurrentLane=current, vehicleNaviLaneCount=count, **kwargs)
    return parser._frame_from_car_state(cs, t)
  a, b = sample(1., 2, 3), sample(1.1, 3, 3)
  assert frame_to_state(a).stock_lanes == StockLanes(3, 2)
  assert blend_frames(a, b, .99).stock_lanes == a.stock_lanes
  assert blend_frames(a, b, 1.).stock_lanes == b.stock_lanes
  assert sample(1.2, 2, 4).stock_lanes == StockLanes(3)
  assert sample(1.3, 4, 3).stock_lanes == StockLanes(3)
  assert sample(1.4, 1, 3, canValid=False).stock_lanes is None
  assert sample(1.5, 1, 3, canTimeout=True).stock_lanes is None
  assert sample(1.6, 1, 3, gearShifter="reverse").stock_lanes is None
  assert sample(1.7, 1, 3, gearShifter="park").stock_lanes is None
  assert sample(1.8, 0, 0, stockMapLaneCount=15).stock_lanes is None
  legacy = SimpleNamespace(canValid=True, vehicleNaviCurrentLane=2, vehicleNaviLaneCount=4, gearShifter="drive")
  assert parser._frame_from_car_state(legacy, 1.9).stock_lanes == StockLanes(4, 2)


@pytest.mark.parametrize("left,right,expected", [(24, 10, 1), (21, 10, 1), (10, 18, 3), (10, 13, 3), (10, 10, 0),
                                                (21, 11, 0), (24, 13, 0), (11, 10, 0), (10, 11, 0)])
def test_display_only_boundary_position(left, right, expected):
  parser = RouteLogParser(recompute_cutins=False)
  for i in range(10):
    t = 2. + i / 10
    cs = _map_state(t, left=left, right=right, vehicleNaviJunctionLane=2)
    result = parser._frame_from_car_state(cs, t).stock_lanes
    assert not hasattr(cs, "vehicleNaviCurrentLane")
    if i < 7:
      assert result == StockLanes(3)
  assert result == StockLanes(3, expected, bool(expected))


def test_map_lane_display_releases_on_signal_loss_and_restart():
  tracker = StockLaneDisplay()
  def sample(t, **kwargs):
    return tracker.read(_map_state(t, **kwargs), valid=True, event_t=t, hud_t=t)
  for i in range(10):
    current = sample(1. + i / 10)
  assert current == StockLanes(3, 1, True)
  assert sample(2., rightBlinker=True) == StockLanes(3)
  assert sample(2.1) == StockLanes(3)
  assert sample(2.2, count=4) == StockLanes(4)
  assert sample(2.3, count=0) is None
  assert sample(2.4, count=1) == StockLanes(1)
  assert sample(1.) == StockLanes(3)
  assert sample(4.) == StockLanes(3)
  assert tracker.read(_map_state(4.), valid=True, event_t=4., hud_t=4.35) is None
  for kw in ({"vEgo": 0.}, {"steeringAngleDeg": 48.}, {"stockLaneGeometry": None},
             {"laneLineInfoMonoTime": 1}, {"steeringAngleDeg": float("nan")}):
    for i in range(11):
      assert sample(5. + i / 10, **kw) == StockLanes(3)


def test_path_buffer_reuses_memory_without_stale_vertices_or_cache_eviction(monkeypatch):
  import cluster_renderer as renderer_module
  renderer = ClusterUiRenderer(screen_mode=8)
  draws = []

  def record(points, count, color):
    draws.append([(points[i].x, points[i].y, points[i].z) for i in range(count)])

  def strip(n, origin):
    left = tuple(scene.Vec3(origin, i, 1.) for i in range(n))
    right = tuple(scene.Vec3(origin + 2, i, 1.) for i in range(n))
    return scene.MeshStrip(left, right, (20, 180, 140, 255))

  monkeypatch.setattr(renderer_module.rl, "draw_triangle_strip_3d", record)
  road = strip(4, 0)
  renderer._draw_strip(road)
  renderer._draw_strip(strip(2, 1), transient=True)
  small = renderer._surround_path_points
  renderer._draw_strip(strip(3, 2), transient=True)
  assert renderer._surround_path_points is small
  assert draws[-1] == [(x, i, 1.) for i in range(3) for x in (2., 4.)]
  renderer._draw_strip(strip(100, 3), transient=True)
  assert len(draws[-1]) == 200
  renderer._draw_strip(strip(2, 5), transient=True)
  assert draws[-1] == [(x, i, 1.) for i in range(2) for x in (5., 7.)]
  renderer._draw_strip(road)
  assert draws[0] == draws[-1] and len(renderer._triangle_strip_point_cache) == 1


def _fork_message(side=4, **changes):
  fork = SimpleNamespace(distanceM=36., selectedDeg=3. if side == 4 else -10., otherDeg=-10. if side == 4 else 3.,
                         selectedCurve=[0] * 10, otherCurve=[0] * 10)
  fields = dict(canValid=True, gearShifter="drive", vehicleNaviTurnSource=2, vehicleNaviTurnInfo=-1,
                vehicleNaviCurveRouteActive=True, vehicleNaviCurveRouteState=1, stockDisplayFork=fork)
  return SimpleNamespace(**(fields | changes))


def _fork_state(cs):
  path = tuple(ModelPathPoint(i, 0.) for i in range(0, 101, 5))
  lanes = tuple(LaneMarking(side * .5, model_points=tuple(replace(p, lateral_m=side * 1.75) for p in path)) for side in (-1, 1))
  return replace(standby_state(), onroad=True, gear_text="D", lane_change_phase="idle", lanes=lanes, model_path=path,
                 stock_turn=stock_turn(cs, valid=True, age=0., path_fresh=True))


@pytest.mark.parametrize("side", (3, 4))
@pytest.mark.parametrize("theme", (DARK_CLUSTER_THEME, LIGHT_CLUSTER_THEME))
def test_mode_8_draws_selected_stock_branch_and_releases_it(monkeypatch, side, theme):
  import cluster_renderer as cr
  now, frames = [1.], []
  monkeypatch.setattr(cr, "time", SimpleNamespace(monotonic=lambda: now[0]))
  monkeypatch.setattr(cr.rl, "clear_background", lambda _: None)
  state = _fork_state(_fork_message(side))
  renderer = ClusterUiRenderer(screen_mode=8)
  renderer._current_theme = lambda: theme
  renderer._draw_scene = lambda scene, *_args, **_kw: frames.append(scene)
  for t in (1., 1.2, 1.4):
    now[0] = t
    renderer._render_world(state, (False, False))
  assert not frames[0].fork_path and frames[-1].fork_path
  primary = (10, 181, 156) if theme.is_dark else (0, 143, 124)
  for color, sign in ((primary, 1 if side == 4 else -1), ((118, 139, 160), -1 if side == 4 else 1)):
    ends = [s.left[-1] for s in frames[-1].planned_path if s.color[:3] == color]
    assert sign * max(ends, key=lambda p: p.y).x > 4.
  assert len(frames[-1].planned_path) < 160
  renderer._render_world(replace(state, stock_turn=None), (False, False))
  assert not frames[-1].fork_path
  renderer.screen_mode = 0
  renderer._render_world(state, (False, False))
  assert not frames[-1].fork_path


def test_stock_fork_precedence_and_freshness():
  def read(cs, age=.01, fresh=True):
    return stock_turn(cs, valid=True, age=age, path_fresh=fresh)
  for route in (0, 2):
    assert read(_fork_message(vehicleNaviCurveRouteState=route)) is None
  assert read(_fork_message(vehicleNaviCurveRouteState=3, vehicleNaviCurveRouteActive=False)).fork
  assert read(_fork_message(), age=.31) is None
  assert read(_fork_message(canTimeout=True)) is None
  for source in (1, 2):
    regular = read(_fork_message(vehicleNaviTurnSource=source, vehicleNaviTurnInfo=1, vehicleNaviTurnDistance=123.))
    assert regular.info == 1 and regular.fork is None
  assert read(_fork_message(vehicleNaviTurnSource=3, vehicleNaviTurnInfo=3, vehicleNaviTurnDistance=36.)).fork is None
  assert read(_fork_message(vehicleNaviTurnSource=3, vehicleNaviTurnInfo=4, vehicleNaviTurnDistance=36.)).fork
  cs = _fork_message()
  cs.stockDisplayFork.selectedDeg = float("nan")
  assert read(cs) is None
  cs = _fork_message()
  cs.stockDisplayFork.otherCurve = []
  assert read(cs).fork.other_curve == ()
  assert not read(_fork_message(), fresh=False).path_fresh


def test_no_fork_paint_when_confidence_lost_or_changing_lanes():
  state = _fork_state(_fork_message())
  for changes in (dict(lanes=()), dict(model_path=()), dict(gear_text="R"), dict(gear_text="P"),
                  dict(external_nav_active=True), dict(left_signal=True), dict(lane_change_phase="changing"),
                  dict(stock_turn=replace(state.stock_turn, path_fresh=False)),
                  dict(stock_turn=replace(state.stock_turn, distance_m=130.)),
                  dict(lanes=(state.lanes[0], replace(state.lanes[1], visible=False)))):
    road = ForkRoad()
    assert road.update(state, 1.) is None
    assert road.update(state, 1.25) is not None
    assert road.update(replace(state, **changes), 1.30) is None
    assert road.update(state, 1.35) is None


def test_lane_strip_labels_and_turn_coexist(readouts, monkeypatch):
  monkeypatch.setattr(hud, "_draw_stock_arrow", MagicMock())
  state = replace(standby_state(), gear_text="D", stock_lanes=StockLanes(4, 2), stock_turn=StockTurn(2, 120.))
  for theme in (DARK_CLUSTER_THEME, LIGHT_CLUSTER_THEME):
    labels, _ = readouts(state, theme)
    assert {"우회전", "2차로", "총 4차로"} <= labels.keys()
    assert "1차로 추정" in readouts(replace(state, stock_lanes=StockLanes(4, 1, True)), theme)[0]
    assert "현재 미확인" in readouts(replace(state, stock_lanes=StockLanes(4)), theme)[0]
    assert "총 4차로" not in readouts(replace(state, external_nav_active=True), theme)[0]


def test_lane_snapshot_shared_only_until_display_changes():
  tracker = StockLaneDisplay()
  def sample(t, **kwargs):
    return tracker.read(_map_state(t, **kwargs), valid=True, event_t=t, hud_t=t)

  first = sample(1.)
  for i in range(1, 7):
    assert sample(1. + i / 10) is first
  estimated = sample(1.8)
  assert estimated == StockLanes(3, 1, True)
  assert sample(1.9) is estimated
  assert sample(2., count=4) == StockLanes(4)
  assert sample(2.1, vehicleNaviCurrentLane=1, vehicleNaviLaneCount=3) == StockLanes(3, 1)
  assert sample(2.2) == StockLanes(3)
  assert first == StockLanes(3)
  assert estimated == StockLanes(3, 1, True)


def test_lane_geometry_scratch_is_constant_and_labels_refresh(monkeypatch):
  renderer = ClusterUiRenderer(language="ko", screen_mode=8)
  renderer._measure_text = lambda *_: (50., 30.)
  renderer._draw_text = renderer._rounded_rect = lambda *args, **kwargs: None
  draws = MagicMock()
  draws.Vector2.side_effect = lambda x, y: SimpleNamespace(x=x, y=y)
  monkeypatch.setattr(hud, "rl", draws)
  def draw(lanes, dark=True, turn=False):
    hud._draw_stock_lanes(renderer, lanes, dark, (0, 0, 0), (127, 127, 127), turn)
    return renderer._lane_strip

  assert renderer._lane_strip is None
  lanes = StockLanes(4, 1, True)
  strip = draw(lanes)
  label = strip.position
  assert draw(lanes, turn=True).position is label
  assert draw(StockLanes(14, 14)).position == "14차로"
  renderer.language = "en"
  assert draw(lanes).position == "Est. 1"
  renderer.language = "ko"
  assert draw(lanes).position == "1차로 추정"
  assert draws.Vector2.call_count == 4
  assert draws.Color.call_count == 5
  assert draw(lanes, dark=False) is not strip
  assert draw(StockLanes(2), dark=False).position == "현재 미확인"
  assert draws.Vector2.call_count == 8
