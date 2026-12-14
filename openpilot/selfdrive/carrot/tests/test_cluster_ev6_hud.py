"""Cluster vehicle identity, gear transitions, dormant driving UI and GPU ownership."""
import math
from dataclasses import replace
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from openpilot.selfdrive.carrot.deceleration_source import deceleration_source_presentation

CLUSTER = Path(__file__).resolve().parents[1] / "cluster"
sys.path.insert(0, str(CLUSTER))

import cluster_renderer as renderer_module
import cluster_scene
from cluster_config import CLUSTER_CAMERA_VIEW_MODE_ROAD_CAMERA, CLUSTER_SCREEN_MODE_SURROUND
from cluster_k8_lamps import K8RearLampAnimation
from cluster_live import standby_state
from cluster_models import DetectedVehicle, LaneMarking, ModelPathPoint
from cluster_renderer import ClusterUiRenderer
from cluster_route_replay import RouteLogParser, blend_frames, frame_to_state
from cluster_vehicle_models import EGO_MODEL_FINGERPRINTS, K8_EGO_SCALE, ego_model_name


@pytest.fixture(autouse=True)
def device_flags(monkeypatch, tmp_path):
  monkeypatch.setattr(renderer_module, "EV6_PARK_SCREEN_OFF_FLAG", str(tmp_path / "park-off"))
  monkeypatch.setattr(renderer_module, "EV6_REVERSE_SCREEN_OFF_FLAG", str(tmp_path / "reverse-off"))


@pytest.mark.parametrize(("source", "is_dark", "expected_label", "expected_color"), (
  ("hda_curve", True, "커브", (196, 160, 255)),
  ("hda_ramp", False, "램프", (196, 160, 255)),
  ("vturn", True, "커브", renderer_module.AMBER),
))
def test_slowdown_badge_draws_the_selected_source(monkeypatch, source, is_dark, expected_label, expected_color):
  renderer = ClusterUiRenderer()
  calls = []
  monkeypatch.setattr(renderer, "_measure_text", lambda *_: (60., 20.))
  monkeypatch.setattr(renderer, "_rounded_rect", lambda *_: None)
  monkeypatch.setattr(renderer, "_draw_text", lambda text, _x, _y, _size, color, **_: calls.append((text, color)))
  monkeypatch.setattr(renderer, "_draw_text_with_stroke", lambda text, _x, _y, _size, color, *_, **_kw: calls.append((text, color)))

  label, color_mode = deceleration_source_presentation(source)
  state = replace(standby_state(), cruise_kph=80, cruise_display_state="engaged", cruise_override_kph=55,
                  cruise_override_label=label, cruise_override_color_mode=color_mode)
  theme = renderer_module.DARK_CLUSTER_THEME if is_dark else renderer_module.LIGHT_CLUSTER_THEME
  renderer._draw_clean_slowdown_badge(state, theme)

  assert calls == [(expected_label, expected_color), ("55", expected_color)]


@pytest.mark.parametrize("override", [None, "0", "1"])
def test_imported_driving_layout_cannot_be_enabled_by_environment(monkeypatch, override):
  if override is None:
    monkeypatch.delenv("EV6_HUD_CLEAN", raising=False)
  else:
    monkeypatch.setenv("EV6_HUD_CLEAN", override)
  assert not cluster_scene.clean_ui_enabled()
  renderer = ClusterUiRenderer()
  state = replace(standby_state(), onroad=True, gear_text="P")
  assert renderer._ev6_park_screen_active(state)
  assert renderer._ev6_reverse_screen_active(replace(state, gear_text="R"))


@pytest.mark.parametrize("fingerprint,name", list(EGO_MODEL_FINGERPRINTS.items()) + [
  ("KIA_EV6", "ev6"), ("KIA_EV6_PE", "ev6"), ("HYUNDAI_IONIQ_6", "ev6"), ("", "ev6"), ("unknown", "ev6"),
])
def test_only_k8_park_identity_replaces_the_driving_ego(fingerprint, name):
  parser = RouteLogParser(recompute_cutins=False)
  parser._update_car_params(SimpleNamespace(brand="hyundai", carFingerprint=fingerprint))
  frame = parser._frame_from_car_state(SimpleNamespace(), 1.0)
  state = frame_to_state(frame)
  assert state.car_fingerprint == fingerprint
  assert ego_model_name(state.car_fingerprint) == name
  ego = next(v for v in cluster_scene.build_cluster_scene(state).vehicles if not v.source)
  if name == "k8":
    assert ego.model_name == "k8"
    assert (ego.width_m, ego.length_m, ego.height_m) == pytest.approx(tuple(dimension * 0.85 for dimension in K8_EGO_SCALE))
  else:
    assert ego.model_name == "cybertruck"
    assert ego.length_m != cluster_scene.EV6_EGO_LENGTH_M


def test_k8_keeps_the_driving_model_front_bumper_anchor():
  state = replace(standby_state(), onroad=True, steering=0.2)
  stock = cluster_scene.build_cluster_scene(state).vehicles[0]
  k8 = cluster_scene.build_cluster_scene(replace(state, car_fingerprint="KIA_K8_HEV_PE")).vehicles[0]

  def bumper(ego):
    return (ego.center.x + ego.forward_x * ego.length_m * 0.5,
            ego.center.y + ego.forward_y * ego.length_m * 0.5)

  assert k8.model_name == "k8"
  assert bumper(k8) == pytest.approx(bumper(stock))
  assert (k8.center.z - k8.height_m * 0.5) == pytest.approx(stock.center.z - stock.height_m * 0.5)


@pytest.mark.parametrize("gear", ("P", "R"))
def test_k8_park_and_reverse_keep_the_existing_model_scale(gear):
  state = replace(standby_state(), onroad=True, gear_text=gear, car_fingerprint="KIA_K8_HEV_PE")
  ego = next(v for v in cluster_scene.build_cluster_scene(state).vehicles if not v.source)
  assert (ego.width_m, ego.length_m, ego.height_m) == K8_EGO_SCALE


def test_identity_changes_invalidate_scene_cache():
  first = replace(standby_state(), car_fingerprint="HYUNDAI_IONIQ_5")
  second = replace(first, car_fingerprint="unknown")
  assert cluster_scene.cluster_scene_state_key(first) != cluster_scene.cluster_scene_state_key(second)


@pytest.mark.parametrize("screen_mode", range(-1, CLUSTER_SCREEN_MODE_SURROUND + 1))
def test_gear_transitions_restore_selected_mode_and_keep_alerts(monkeypatch, screen_mode):
  from openpilot.common import indicator_display

  renderer = ClusterUiRenderer()
  renderer.screen_mode = screen_mode
  calls = []
  for method, label in (("_ev6_draw_park_screen", "P"), ("_ev6_draw_reverse_screen", "R"),
                        ("_render_world", "world"), ("_clear_world", "clear"), ("_draw_hud", "hud")):
    monkeypatch.setattr(renderer, method, lambda *_, label=label: calls.append(label))
  monkeypatch.setattr(indicator_display, "draw", lambda *_: calls.append("indicator"))
  alert = object()
  monkeypatch.setattr(renderer, "_draw_alert_overlay", lambda value, *, full_width: calls.append((value, full_width)))
  world = "clear" if screen_mode in (renderer_module.CLUSTER_SCREEN_MODE_DEBUG_GRAPH,
                                    renderer_module.CLUSTER_SCREEN_MODE_NAVI) else "world"
  for gear, onroad in (("D", True), ("P", True), ("R", True), ("D", True), ("N", True),
                       ("L", True), ("B", True), ("?", True), ("P", False), ("R", False)):
    calls.clear()
    state = replace(standby_state(), onroad=onroad, gear_text=gear, alert=alert)
    renderer.render(state, signal_lights=(False, False))
    expected = [gear] if onroad and gear in ("P", "R") else [world, "hud"]
    full_width = screen_mode == CLUSTER_SCREEN_MODE_SURROUND and expected == ["world", "hud"]
    assert calls == [*expected, "indicator", (alert, full_width)]
    assert renderer.screen_mode == screen_mode


def test_surround_uses_the_live_scene_and_a_short_model_path():
  state = replace(
    standby_state(), onroad=True, gear_text="D", car_fingerprint="KIA_K8_HEV_PE", lfa_active=True,
    model_path=tuple(ModelPathPoint(float(x), 0.0) for x in range(0, 60, 2)),
    detected_vehicles=(DetectedVehicle("L1", 19.0, 0.0, primary=True),),
  )
  normal = cluster_scene.build_cluster_scene(state)
  surround = cluster_scene.build_cluster_scene(state, surround=True)
  assert surround.vehicles == normal.vehicles
  assert surround.camera != normal.camera
  (ribbon,) = surround.planned_path
  assert ribbon.left[-1].y < next(v.center.y for v in surround.vehicles if v.primary)
  assert ribbon.right[-1].x - ribbon.left[-1].x < ribbon.right[0].x - ribbon.left[0].x
  assert not cluster_scene.build_cluster_scene(replace(state, model_path=()), surround=True).planned_path


def test_surround_cues_only_run_in_the_onroad_driving_view(monkeypatch):
  from openpilot.common import indicator_display

  renderer = ClusterUiRenderer(screen_mode=CLUSTER_SCREEN_MODE_SURROUND)
  calls = []
  monkeypatch.setattr(renderer, "_lead_start_cue", SimpleNamespace(
    update=lambda state, now, *, enabled: calls.append(("lead", enabled)) or (0.0 if enabled else None),
  ))
  monkeypatch.setattr(renderer._surround_blindspot_cue, "reset", lambda: calls.append(("bsd", False)))
  for method in ("_ev6_draw_park_screen", "_ev6_draw_reverse_screen", "_render_world", "_draw_hud",
                 "_draw_alert_overlay"):
    monkeypatch.setattr(renderer, method, lambda *args, **kwargs: None)
  monkeypatch.setattr(indicator_display, "draw", lambda *_: None)
  driving = replace(standby_state(), onroad=True, gear_text="D")

  for state in (driving, replace(driving, gear_text="P"), replace(driving, gear_text="R"),
                replace(driving, gear_text="N"), replace(driving, onroad=False),
                replace(driving, camera_view_mode=CLUSTER_CAMERA_VIEW_MODE_ROAD_CAMERA)):
    calls.clear()
    renderer.render(state, signal_lights=(False, False))
    active = state is driving
    assert calls == ([("lead", True)] if active else [("lead", False), ("bsd", False)])
    assert (renderer._surround_cue_frame_time is not None) == active
    assert (renderer._lead_start_age is not None) == active

  calls.clear()
  renderer.screen_mode = renderer_module.CLUSTER_SCREEN_MODE_DEFAULT
  renderer.render(driving, signal_lights=(False, False))
  assert calls == [("lead", False), ("bsd", False)]


def test_surround_amber_cue_replaces_only_its_own_default_blindspot_lane_tint():
  driving = replace(standby_state(), onroad=True, gear_text="D", left_blindspot=True)
  normal = cluster_scene.build_cluster_scene(driving)
  surround = cluster_scene.build_cluster_scene(driving, surround=True)

  assert any(strip.color[:3] == cluster_scene.RED for strip in normal.lane_markings)
  assert all(strip.color[:3] != cluster_scene.RED for strip in surround.lane_markings)


@pytest.mark.parametrize("screen_mode", (8, 9, "9"))
def test_surround_preserves_an_explicit_road_camera_selection(screen_mode):
  renderer = ClusterUiRenderer(screen_mode=screen_mode)
  state = replace(standby_state(), onroad=True, gear_text="D")
  assert renderer._effective_screen_mode(state) == 8
  assert renderer._effective_screen_mode(replace(state, camera_view_mode=CLUSTER_CAMERA_VIEW_MODE_ROAD_CAMERA)) != CLUSTER_SCREEN_MODE_SURROUND


def test_rear_lamps_follow_raw_states_without_using_held_signals():
  replay = RouteLogParser(recompute_cutins=False)
  replay.car_fingerprint = "KIA_K8_HEV_PE"
  state = SimpleNamespace(canValid=True, leftBlinker=True, rightBlinker=False, brakeLights=True)
  first = replay._frame_from_car_state(state, 1.0)
  assert frame_to_state(first).rear_lamps is None

  state.rearLamps = SimpleNamespace(available=True, leftTurn=False, rightTurn=True, brake=False)
  second = replay._frame_from_car_state(state, 2.0)
  assert frame_to_state(second).rear_lamps == (False, True, False)
  assert blend_frames(first, second, 0.9).rear_lamps is None
  assert blend_frames(first, second, 1.0).rear_lamps == (False, True, False)

  state.canValid = False
  assert frame_to_state(replay._frame_from_car_state(state, 3.0)).rear_lamps is None


def test_k8_lamps_reset_sequence_as_soon_as_raw_can_goes_dark():
  lamps = K8RearLampAnimation()
  assert lamps.update((True, True, True), 10.0) == (1, 1, True)
  assert lamps.indicator_elapsed(10.0) == (0.0, 0.0)
  assert lamps.update((True, True, True), 10.22) == (4, 4, True)
  assert lamps.update((False, True, True), 10.23) == (0, 4, True)
  left, right = lamps.indicator_elapsed(10.23)
  assert left is None
  assert right == pytest.approx(0.23)
  assert lamps.update(None, 10.24) == (0, 0, False)
  assert lamps.indicator_elapsed(10.24) == (None, None)
  assert lamps.update((True, True, False), 10.26) == (1, 1, False)
  assert lamps.indicator_elapsed(10.26) == (0.0, 0.0)


@pytest.mark.parametrize("surround,vehicle_changes,levels,expected", (
  (True, {}, (0, 1, True), ["glow", "shadow", "model"]),
  (False, {}, (0, 1, True), ["shadow", "model"]),
  (True, {}, (0, 0, False), ["shadow", "model"]),
  (True, {"model_name": "cybertruck"}, (0, 1, True), ["shadow", "model"]),
  (True, {"source": "radarState"}, (0, 1, True), ["marker"]),
))
def test_k8_ground_lights_are_drawn_under_the_ego_model_only_in_surround(monkeypatch, surround, vehicle_changes, levels, expected):
  state = replace(standby_state(), onroad=True, gear_text="D", car_fingerprint="KIA_K8_HEV_PE")
  ego = cluster_scene.build_cluster_scene(state).vehicles[0]
  vehicle = replace(ego, **vehicle_changes)
  renderer = ClusterUiRenderer()
  renderer._k8_vehicle_model = object()
  renderer._vehicle_model = object()
  renderer._k8_rear_lamp_levels = levels
  calls = []

  def record_ground_lights(box, lamp_levels, road_z):
    assert (box, lamp_levels, road_z) == (ego, levels, renderer_module.GROUND_Z_M)
    calls.append("glow")

  monkeypatch.setattr(renderer_module, "draw_k8_ground_lights", record_ground_lights)
  monkeypatch.setattr(renderer, "_draw_vehicle_shadow", lambda *_, **__: calls.append("shadow"))
  monkeypatch.setattr(renderer, "_draw_vehicle_model", lambda *_, **__: calls.append("model"))
  monkeypatch.setattr(renderer, "_draw_vehicle_marker", lambda *_, **__: calls.append("marker"))

  renderer._draw_vehicle(vehicle, surround=surround)
  assert calls == expected


@pytest.mark.parametrize("bend", (-1, 0, 1))
def test_surround_car_heading_follows_each_part_of_a_curve(bend):
  def lateral(forward_m):
    return bend * 0.004 * forward_m ** 2

  lanes = tuple(
    LaneMarking(offset, model_points=tuple(
      ModelPathPoint(x, lateral(x) + offset * 3.6) for x in range(0, 61, 4)
    ))
    for offset in (-1.5, -0.5, 0.5, 1.5)
  )
  detected = (
    DetectedVehicle("near", 9.0, lateral(9.0), absolute_speed_kph=60.0),
    DetectedVehicle("far", 25.0, lateral(25.0) + 3.6, absolute_speed_kph=60.0),
    DetectedVehicle("oncoming", 20.0, lateral(20.0) - 3.6, absolute_speed_kph=-60.0),
    DetectedVehicle("crossing", 16.0, lateral(16.0) - 3.6, absolute_speed_kph=30.0, lateral_speed_mps=2.5),
    DetectedVehicle("cut-in", 15.0, lateral(15.0), cut_in=True),
  )
  state = replace(standby_state(), lanes=lanes, lane_width_m=3.6, detected_vehicles=detected)
  normal = cluster_scene.build_cluster_scene(state)
  surround = cluster_scene.build_cluster_scene(state, surround=True)
  assert surround.vehicles[0] == normal.vehicles[0]
  original = {vehicle.label: vehicle for vehicle in normal.vehicles[1:]}
  turned = {vehicle.label: vehicle for vehicle in surround.vehicles[1:]}
  assert original.keys() == turned.keys()

  def angle(vehicle):
    return math.degrees(math.atan2(vehicle.forward_x, vehicle.forward_y))

  near_angle = angle(turned["near"])
  far_angle = angle(turned["far"])
  if bend == 0:
    assert near_angle == far_angle == 0.0
  else:
    assert near_angle == pytest.approx(bend * 8.2, abs=0.4)
    assert far_angle == pytest.approx(bend * 21.8, abs=0.4)
  assert all(turned[label].center == original[label].center for label in original)
  for label in ("oncoming", "crossing", "cut-in"):
    assert turned[label] == original[label]


def test_surround_heading_eases_updates_for_the_same_track():
  state = replace(standby_state(), detected_vehicles=(DetectedVehicle("L1", 19.0, 0.0, primary=True),))
  vehicle = cluster_scene.build_cluster_scene(state).vehicles[1]
  straight = cluster_scene.vehicle_box_with_road_heading(vehicle, 0.0)
  turn = cluster_scene.vehicle_box_with_road_heading(vehicle, math.radians(26.0))
  renderer = ClusterUiRenderer(screen_mode=CLUSTER_SCREEN_MODE_SURROUND)

  assert renderer._surround_display_vehicles((straight,), now=1.0) == [straight]
  (entering,) = renderer._surround_display_vehicles((turn,), now=1.08)
  (in_curve,) = renderer._surround_display_vehicles((turn,), now=1.30)
  assert 0.0 < entering.forward_x < in_curve.forward_x < turn.forward_x
  assert entering.center == in_curve.center == vehicle.center

  # A vanished or differently identified target starts at its own configured angle.
  assert renderer._surround_display_vehicles((), now=1.32) == []
  assert renderer._surround_display_vehicles((turn,), now=1.36) == [turn]


@pytest.mark.parametrize("gear,onroad", [("D", True), ("N", True), ("L", True), ("", True), ("P", False), ("R", False)])
def test_driving_does_not_load_or_prepare_park_resources(monkeypatch, gear, onroad):
  renderer = ClusterUiRenderer()
  def unexpected(*_):
    pytest.fail("P/R resources must not be prepared by the driving path")
  for method in ("_load_park_vehicle_models", "_prepare_park_model_texture", "_ev6_prepare_reverse_sprite"):
    monkeypatch.setattr(renderer, method, unexpected)
  monkeypatch.setattr(renderer, "_effective_screen_mode", lambda _: -1)
  renderer._prepare_trip_report_cache(replace(standby_state(), gear_text=gear, onroad=onroad))


@pytest.mark.parametrize("gear,expected", [
  ("P", ["park_model"]),
  ("R", ["reverse_png"]),
  ("D", ["load_k8"]),
])
def test_k8_park_prepares_the_3d_model(monkeypatch, gear, expected):
  renderer = ClusterUiRenderer()
  calls = []
  monkeypatch.setattr(renderer, "_load_k8_vehicle_model", lambda: calls.append("load_k8"))
  monkeypatch.setattr(renderer, "_prepare_park_model_texture", lambda _: calls.append("park_model"))
  monkeypatch.setattr(renderer, "_prepare_k8_reverse_image", lambda: calls.append("reverse_png") or True)
  monkeypatch.setattr(renderer, "_effective_screen_mode", lambda _: -1)
  state = replace(standby_state(), onroad=True, gear_text=gear, car_fingerprint="KIA_K8_HEV_PE")

  renderer._prepare_trip_report_cache(state)
  assert calls == expected


def test_k8_park_caches_its_own_preview_if_its_mesh_failed(monkeypatch):
  renderer = ClusterUiRenderer()
  renderer._window_open = True
  renderer._park_vehicle_model = object()
  attempts = []
  fallback = object()
  shadow = object()
  loaded = []
  shadow_uploads = []

  def load_preview(path, *, mipmaps):
    loaded.append((path, mipmaps))
    return fallback

  monkeypatch.setattr(renderer, "_load_k8_gear_texture", load_preview)
  monkeypatch.setattr(renderer_module, "load_k8_park_shadow_texture", lambda: shadow_uploads.append(shadow) or shadow)
  monkeypatch.setattr(renderer_module.rl, "load_model", lambda path: attempts.append(path))
  monkeypatch.setattr(renderer_module.rl, "load_render_texture", lambda *_: pytest.fail("Wrong vehicle would render"))
  state = replace(standby_state(), onroad=True, gear_text="P", car_fingerprint="KIA_K8_HEV_PE")

  renderer._prepare_park_model_texture(state)
  renderer._prepare_park_model_texture(state)
  assert renderer._park_model_texture is fallback
  assert renderer._park_model_key == "k8"
  assert attempts == [str(renderer_module.K8_PARK_MODEL_PATH)]
  assert loaded == [(renderer_module.K8_PARK_PREVIEW_PATH, False)]
  assert renderer._k8_park_shadow_texture is shadow
  assert shadow_uploads == [shadow]


def test_obj_texture_coordinates_are_loaded_in_face_order(monkeypatch, tmp_path):
  renderer = ClusterUiRenderer()
  mesh_path = tmp_path / "test.obj"
  mesh_path.write_text(
    "v 0 0 0\nv 1 0 0\nv 0 1 0\nvt 0.1 0.2\nvt 0.3 0.4\nvt 0.5 0.6\nf 1/3 2/1 3/2\n", encoding="ascii",
  )
  ffi = renderer_module.rl.ffi
  allocations = []

  def allocate(size):
    allocations.append(ffi.new("unsigned char[]", size))
    return allocations[-1]

  monkeypatch.setattr(renderer_module.rl, "mem_alloc", allocate)
  mesh = renderer._load_obj_mesh(mesh_path, use_texcoords=True)

  assert list(ffi.unpack(mesh.texcoords, 6)) == pytest.approx([0.5, 0.4, 0.1, 0.8, 0.3, 0.6])
  assert renderer._load_obj_mesh(mesh_path).texcoords == ffi.NULL


def test_loaded_park_models_never_replace_driving_models(monkeypatch):
  renderer = ClusterUiRenderer()
  renderer._vehicle_model = object()
  renderer._park_vehicle_model = object()
  renderer._other_vehicle_models = [object()]
  draws = []
  monkeypatch.setattr(renderer_module.rl, "draw_model_ex", lambda model, *_: draws.append(model))
  monkeypatch.setattr(renderer_module.rl, "rl_disable_backface_culling", lambda: None)
  monkeypatch.setattr(renderer_module.rl, "rl_enable_backface_culling", lambda: None)
  for source, primary, cut_in in (("", False, False), ("radarState", True, False),
                                 ("radarState", True, True), ("cornerRadar", False, False)):
    vehicle = cluster_scene.vehicle_box(0.0, 20.0, 0.0, 3.6, (255, 255, 255), False,
                                       source=source, primary=primary, cut_in=cut_in)
    assert not renderer._uses_other_model(vehicle)
    renderer._draw_vehicle_model(vehicle)
  assert draws == [renderer._vehicle_model] * 4


def test_missing_model_falls_back_and_shared_model_paint_is_reset(monkeypatch):
  renderer = ClusterUiRenderer()
  renderer._park_vehicle_model = object()
  renderer._other_vehicle_models = [object()]
  renderer._other_vehicle_names = ["ioniq5"]
  paints = []
  monkeypatch.setattr(renderer, "_set_other_paint", lambda *args: paints.append(args))
  assert renderer._ego_model("ioniq5") == (renderer._other_vehicle_models[0], "ioniq5")
  assert paints == [(0, None)]
  assert renderer._ego_model("ev9") == (renderer._park_vehicle_model, "ev6")


@pytest.mark.parametrize("onroad,gear,expected", [(True, "P", True), (True, "D", False),
                                                 (True, "R", False), (False, "P", False)])
def test_park_and_reverse_screen_selection(monkeypatch, tmp_path, onroad, gear, expected):
  monkeypatch.setattr(renderer_module, "EV6_PARK_SCREEN_OFF_FLAG", str(tmp_path / "off"))
  monkeypatch.setattr(renderer_module, "EV6_REVERSE_SCREEN_OFF_FLAG", str(tmp_path / "reverse-off"))
  renderer = ClusterUiRenderer()
  assert renderer._ev6_reverse_screen_active(replace(standby_state(), onroad=onroad, gear_text=gear)) is (onroad and gear == "R")
  assert renderer._ev6_park_screen_active(replace(standby_state(), onroad=onroad, gear_text=gear)) is expected


def test_individual_screen_disable_files_preserve_the_other_gear(monkeypatch):
  renderer = ClusterUiRenderer()
  state = replace(standby_state(), onroad=True)
  monkeypatch.setattr(renderer_module.time, "monotonic", lambda: 100.0)
  Path(renderer_module.EV6_PARK_SCREEN_OFF_FLAG).touch()
  assert not renderer._ev6_park_screen_active(replace(state, gear_text="P"))
  assert renderer._ev6_reverse_screen_active(replace(state, gear_text="R"))
  Path(renderer_module.EV6_PARK_SCREEN_OFF_FLAG).unlink()
  Path(renderer_module.EV6_REVERSE_SCREEN_OFF_FLAG).touch()
  monkeypatch.setattr(renderer_module.time, "monotonic", lambda: 102.0)
  assert renderer._ev6_park_screen_active(replace(state, gear_text="P"))
  assert not renderer._ev6_reverse_screen_active(replace(state, gear_text="R"))


def test_reverse_reference_bends_with_steering():
  straight = ClusterUiRenderer.ev6_reverse_path(0.0)
  left = ClusterUiRenderer.ev6_reverse_path(160.0)
  right = ClusterUiRenderer.ev6_reverse_path(-160.0)
  assert all(point[0] == 0.0 for point in straight)
  assert left[-1][0] < 0.0 < right[-1][0]
  assert left[-1][0] == pytest.approx(-right[-1][0])
  assert left[-1][1] == pytest.approx(right[-1][1])


@pytest.mark.parametrize("fraction,expected", [(0.0, "0%"), (0.1, "10%"), (0.765, "76%"), (1.0, "100%")])
def test_park_battery_uses_the_existing_normalized_vehicle_value(monkeypatch, fraction, expected):
  renderer = ClusterUiRenderer()
  labels = []
  monkeypatch.setattr(renderer, "_rounded_rect", lambda *_: None)
  monkeypatch.setattr(renderer_module.rl, "draw_rectangle_rounded", lambda *_: None)
  renderer._ev6_draw_battery(fraction, 0.0, 0.0, renderer_module.EV6_PARK_COLORS_DARK,
                             lambda text, *_: labels.append(text))
  assert labels == [expected]


@pytest.mark.parametrize("interrupted", [False, True])
def test_park_texture_cleanup_releases_all_handles_and_can_repeat(monkeypatch, interrupted):
  renderer = ClusterUiRenderer()
  renderer._ev6_park_textures = ["light", "dark"]
  renderer._park_model_texture = "model"
  renderer._park_model_key = "k8"
  renderer._k8_park_shadow_texture = "shadow"
  renderer._ev6_reverse_sprite = ("reverse", (0, 0, 1, 1))
  renderer._ev6_reverse_sprite_key = ("ioniq5", 1920, 462)
  renderer._park_model_retry_t = 1000.0
  unloaded = []

  def unload(texture):
    unloaded.append(texture)
    if interrupted and texture == "light":
      raise KeyboardInterrupt()

  monkeypatch.setattr(renderer_module.rl, "unload_texture", unload)
  if interrupted:
    with pytest.raises(KeyboardInterrupt):
      renderer._close_park_textures()
  else:
    renderer._close_park_textures()
  assert unloaded == ["light", "dark", "model", "shadow", "reverse"]
  assert renderer._ev6_park_textures is None
  assert renderer._park_model_texture is None and renderer._park_model_key is None
  assert renderer._k8_park_shadow_texture is None
  assert renderer._ev6_reverse_sprite is None and renderer._ev6_reverse_sprite_key is None
  assert renderer._park_model_retry_t == renderer._ev6_park_retry_t == 0.0
  renderer._close_park_textures()
  assert unloaded == ["light", "dark", "model", "shadow", "reverse"]


def test_normal_renderer_close_clears_park_handles_before_window(monkeypatch):
  renderer = ClusterUiRenderer()
  renderer._window_open = True
  renderer._ev6_park_textures = ["photo"]
  renderer._park_model_texture = "model"
  calls = []
  monkeypatch.setattr(renderer_module.rl, "unload_texture", lambda t: calls.append(t))
  monkeypatch.setattr(renderer_module.rl, "close_window", lambda: calls.append("window"))
  renderer.close()
  assert calls == ["photo", "model", "window"]
  renderer.close()
  assert calls == ["photo", "model", "window"]


def test_partial_photo_upload_releases_images_and_uploaded_texture(monkeypatch, tmp_path):
  renderer = ClusterUiRenderer()
  photo = tmp_path / "photo.png"
  photo.touch()
  monkeypatch.setenv("EV6_PARK_CAR_IMAGE", str(photo))
  ffi = renderer_module.rl.ffi
  image = SimpleNamespace(width=1, height=1, data=ffi.new("unsigned char[]", [1, 2, 3, 255]))
  dark = SimpleNamespace(width=1, height=1, data=ffi.new("unsigned char[]", [1, 2, 3, 255]))
  freed = []
  rl = renderer_module.rl
  monkeypatch.setattr(rl, "load_image", lambda _: image)
  monkeypatch.setattr(rl, "image_format", lambda *_: None)
  monkeypatch.setattr(rl, "image_copy", lambda _: dark)
  monkeypatch.setattr(rl, "load_texture_from_image", lambda _: "partial")
  monkeypatch.setattr(rl, "gen_texture_mipmaps", lambda _: (_ for _ in ()).throw(RuntimeError("upload failed")))
  monkeypatch.setattr(rl, "unload_image", lambda i: freed.append(i))
  monkeypatch.setattr(rl, "unload_texture", lambda t: freed.append(t))
  assert renderer._ev6_park_car_texture(False) is None
  assert freed == [image, dark, "partial"]
  assert renderer._ev6_park_textures is None


def test_park_preview_failure_unwinds_render_target_and_image(monkeypatch, tmp_path):
  renderer = ClusterUiRenderer()
  renderer._park_vehicle_model = object()
  monkeypatch.setattr(renderer_module, "EV6_PARK_SCREEN_OFF_FLAG", str(tmp_path / "off"))
  rl = renderer_module.rl
  calls = []
  target = SimpleNamespace(texture="target")
  image = object()
  monkeypatch.setattr(renderer, "_crop_car_image", lambda _: True)
  monkeypatch.setattr(rl, "load_render_texture", lambda *_: target)
  monkeypatch.setattr(rl, "begin_texture_mode", lambda *_: calls.append("begin_target"))
  monkeypatch.setattr(rl, "end_texture_mode", lambda: calls.append("end_target"))
  monkeypatch.setattr(rl, "begin_mode_3d", lambda *_: calls.append("begin_3d"))
  monkeypatch.setattr(rl, "end_mode_3d", lambda: calls.append("end_3d"))
  for name in ("clear_background", "rl_disable_backface_culling", "rl_enable_backface_culling", "draw_model_ex"):
    monkeypatch.setattr(rl, name, lambda *_: None)
  monkeypatch.setattr(rl, "load_image_from_texture", lambda _: image)
  monkeypatch.setattr(rl, "image_flip_vertical", lambda _: None)
  monkeypatch.setattr(rl, "load_texture_from_image", lambda _: (_ for _ in ()).throw(RuntimeError("upload failed")))
  monkeypatch.setattr(rl, "unload_image", lambda _: calls.append("free_image"))
  monkeypatch.setattr(rl, "unload_render_texture", lambda _: calls.append("free_target"))
  renderer._prepare_park_model_texture(replace(standby_state(), onroad=True, gear_text="P"))
  assert calls == ["begin_target", "begin_3d", "end_3d", "end_target", "free_image", "free_target"]
  assert renderer._park_model_texture is None and renderer._park_model_key is None


def test_park_preview_switches_to_fallback_without_a_retry_delay(monkeypatch, tmp_path):
  renderer = ClusterUiRenderer()
  renderer._park_vehicle_model = object()
  renderer._other_vehicle_models = [object()]
  renderer._other_vehicle_names = ["ioniq5"]
  rl = renderer_module.rl
  target = SimpleNamespace(texture="target")
  freed = []
  uploads = iter(["ioniq5-texture", "ev6-texture"])
  monkeypatch.setattr(renderer_module, "EV6_PARK_SCREEN_OFF_FLAG", str(tmp_path / "off"))
  monkeypatch.setattr(renderer_module.time, "monotonic", lambda: 100.0)
  monkeypatch.setattr(renderer, "_crop_car_image", lambda _: True)
  monkeypatch.setattr(rl, "load_render_texture", lambda *_: target)
  monkeypatch.setattr(rl, "load_image_from_texture", lambda _: object())
  monkeypatch.setattr(rl, "load_texture_from_image", lambda _: next(uploads))
  monkeypatch.setattr(rl, "unload_texture", lambda t: freed.append(t))
  for name in ("begin_texture_mode", "end_texture_mode", "begin_mode_3d", "end_mode_3d", "clear_background",
               "rl_disable_backface_culling", "rl_enable_backface_culling", "draw_model_ex", "image_flip_vertical",
               "gen_texture_mipmaps", "set_texture_filter", "unload_image", "unload_render_texture"):
    monkeypatch.setattr(rl, name, lambda *_: None)
  state = replace(standby_state(), onroad=True, gear_text="P", car_fingerprint="HYUNDAI_IONIQ_5")
  renderer._prepare_park_model_texture(state)
  renderer._prepare_park_model_texture(replace(state, car_fingerprint="unknown"))
  assert freed == ["ioniq5-texture"]
  assert renderer._park_model_texture == "ev6-texture"
  assert renderer._park_model_key == "ev6"


def test_reverse_path_uses_configured_wheelbase_and_steering_ratio():
  from cluster_route_replay import RouteLogParser
  parser = RouteLogParser()
  parser._update_car_params(SimpleNamespace(carFingerprint="KIA_K8_HEV_PE", wheelbase=2.895, steerRatio=13.27))
  path = ClusterUiRenderer.ev6_reverse_path
  assert abs(path(160, parser.reverse_kinematics)[-1][0]) > abs(path(160)[-1][0])
  parser._update_car_params(SimpleNamespace(carFingerprint="KIA_EV6", wheelbase=0, steerRatio=0))
  assert parser.reverse_kinematics is None
