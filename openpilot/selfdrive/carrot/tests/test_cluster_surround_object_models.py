from dataclasses import replace
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cluster"))

import cluster_k8_lamps as lamps
import cluster_renderer as render
import cluster_scene as scene
from cluster_config import LIGHT_CLUSTER_THEME
from cluster_models import LaneMarking, ModelPathPoint
from cluster_live import standby_state
from cluster_renderer import ClusterUiRenderer, SURROUND_OBJECT_MODELS_DIR
from cluster_scene import build_cluster_scene
from cluster_vehicle_models import SURROUND_OBJECT_SIZES


@pytest.mark.parametrize(("kind", "surround", "source", "expected"), [
  ("truck", True, "cornerRadar", "typed"), ("person", True, "carState", "typed"),
  ("truck", False, "cornerRadar", "marker"), ("car", True, "cornerRadar", "marker"),
  ("", True, "cornerRadar", "marker"), ("cone", True, "", "sedan"),
])
def test_surround_models_only_replace_classified_neighbours(monkeypatch, kind, surround, source, expected):
  ego = build_cluster_scene(replace(standby_state(), onroad=True, gear_text="D")).vehicles[0]
  vehicle = replace(ego, source=source, object_kind=kind)
  renderer = ClusterUiRenderer()
  drawn = []
  monkeypatch.setattr(renderer, "_draw_surround_object", lambda _: drawn.append("typed") or True)
  monkeypatch.setattr(renderer, "_draw_vehicle_marker", lambda *_a, **_k: drawn.append("marker"))
  monkeypatch.setattr(renderer, "_draw_vehicle_sedan", lambda *_a, **_k: drawn.append("sedan"))
  renderer._draw_vehicle(vehicle, surround=surround)
  assert drawn == [expected]


def test_failed_mesh_load_uses_existing_display_without_repeated_disk_access(monkeypatch):
  renderer = ClusterUiRenderer()
  ego = build_cluster_scene(replace(standby_state(), onroad=True, gear_text="D")).vehicles[0]
  truck = replace(ego, source="cornerRadar", object_kind="truck")
  attempts, fallback = [], []

  def missing(path):
    attempts.append(path.name)
    raise FileNotFoundError(path)

  monkeypatch.setattr(renderer, "_load_shaded_vehicle_model", missing)
  monkeypatch.setattr(renderer, "_draw_vehicle_marker", lambda *_a, **_k: fallback.append(True))
  for _ in range(2):
    renderer._draw_vehicle(truck, surround=True)
  assert attempts == ["truck.obj"]
  assert fallback == [True, True]


@pytest.mark.parametrize("native", [False, True])
def test_sedan_reuses_shape_but_updates_pose_and_colors(monkeypatch, native):
  renderer = ClusterUiRenderer()
  monkeypatch.setattr(renderer, "_draw_vehicle_shadow", lambda *a, **kw: None)
  monkeypatch.setattr(renderer, "_draw_selected_vehicle_outline", lambda *a: None)
  actual = []
  lines = []

  def color(*rgba):
    nonlocal current
    current = rgba

  def vertex(*xyz):
    actual.append((xyz, current))

  current = None
  bindings = SimpleNamespace(rlVertex3f=vertex, rlColor4ub=color) if native else None

  def fallback(*_):
    pytest.fail("native batch was bypassed")

  api = SimpleNamespace(raylib=bindings, RL_QUADS=7, rl_begin=lambda _: None, rl_end=lambda: None,
                        rl_vertex3f=fallback if native else vertex, rl_color4ub=fallback if native else color,
                        Vector3=lambda *xyz: xyz, draw_line_3d=lambda a, b, _: lines.append((a, b)))
  monkeypatch.setattr(render, "rl", api)
  monkeypatch.setattr(render, "rl_color", lambda c: c)
  render._sedan_mesh.cache_clear()
  first = scene.vehicle_box(0., 8., 0., 3.6, (110, 100, 90), False, source="cornerRadar")
  moved = scene.vehicle_box_with_road_heading(replace(first, center=scene.Vec3(-3., 6.)), -.32)
  for car in (first, moved, replace(moved, primary=True), replace(moved, cut_in=True, body_color=(255, 90, 0, 190))):
    actual.clear()
    lines.clear()
    renderer._draw_vehicle_sedan(car, surround=True)
    faces, edges = scene.glass_dome_sedan_geometry(car)
    assert actual == [((p.x, p.y, p.z), rgba) for *verts, rgba in faces for p in verts]
    assert lines == [((a.x, a.y, a.z), (b.x, b.y, b.z)) for a, b in edges]
  assert render._sedan_mesh.cache_info().hits == 1
  render._sedan_mesh.cache_clear()


@pytest.mark.parametrize("style", ["solid", "dashed"])
@pytest.mark.parametrize("use_model", [False, True])
def test_only_surround_skips_unused_lane_backing(style, use_model):
  points = tuple(ModelPathPoint(i, 1.8) for i in range(40)) if use_model else ()
  state = replace(standby_state(), gear_text="D", onroad=True, lanes=(LaneMarking(.5, style=style, model_points=points),))
  surround = build_cluster_scene(state, surround=True)
  regular = build_cluster_scene(state)
  assert len(surround.lane_markings) == 1
  assert surround.lane_markings[0].color != LIGHT_CLUSTER_THEME.lane_marking_border
  assert len(regular.lane_markings) == 2
  assert regular.lane_markings[0].color == LIGHT_CLUSTER_THEME.lane_marking_border


def test_glow_shares_rings_without_leaking_signal_colors(monkeypatch):
  car = scene.vehicle_box_with_road_heading(scene.vehicle_box(0., 8., 0., 3.6, (110, 100, 90), False), .23)
  colors = []
  vertices = []

  def vertex(*xyz):
    vertices.append((xyz, colors[-1]))

  api = SimpleNamespace(RL_TRIANGLES=4, rl_begin=lambda _: None, rl_end=lambda: None,
                        rl_vertex3f=vertex, rl_color4ub=lambda *color: colors.append(color))
  monkeypatch.setattr(lamps, "rl", api)
  for rgb, alpha in (((255, 51, 64), 144), ((255, 157, 30), 128)):
    vertices.clear()
    lamps._draw_ground_glow(car, .011, (.5, -2.), (.81, .79), rgb, alpha)
    assert len(vertices) == 40 * (3 + 6 * 3)
    assert all(c[:3] == rgb for _, c in vertices)
    assert [c[3] for _, c in vertices[:3]] == [alpha, round(alpha * .77), round(alpha * .77)]
    assert vertices[2] == vertices[4]
    assert vertices[1] == vertices[120]
    assert vertices[-2][1][3] == 0


def test_class_model_assets_fit_nominal_metric_footprints():
  for kind, dimensions in SURROUND_OBJECT_SIZES.items():
    path = SURROUND_OBJECT_MODELS_DIR / f"{kind}.obj"
    positions = [tuple(map(float, line.split()[1:])) for line in path.read_text().splitlines() if line.startswith("v ")]
    assert min(p[2] for p in positions) >= -0.001
    for i, size in enumerate(dimensions):
      extent = max(p[i] for p in positions) - min(p[i] for p in positions)
      assert .78 * size <= extent <= 1.15 * size, (kind, i, extent)
