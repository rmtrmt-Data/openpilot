"""Blind-spot cue gating, radar fallback, and mirrored road geometry."""
from dataclasses import replace
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

CLUSTER = Path(__file__).resolve().parents[1] / "cluster"
sys.path.insert(0, str(CLUSTER))

import cluster_surround_blindspot as blindspot
from cluster_models import SimulatorInput
from cluster_scene import Vec3, build_cluster_scene
from cluster_simulator import ClusterSimulator


@pytest.fixture
def road_scene():
  state = replace(ClusterSimulator().update(SimulatorInput(), 0.05), gear_text="D", onroad=True)
  return state, build_cluster_scene(state, surround=True)


@pytest.fixture
def draws(monkeypatch):
  recorded = []
  renderer_calls = SimpleNamespace(RL_TRIANGLES=0)
  for name in ("rl_draw_render_batch_active", "rl_disable_depth_mask", "rl_enable_depth_mask", "rl_begin", "rl_end"):
    setattr(renderer_calls, name, lambda *_: None)
  monkeypatch.setattr(blindspot, "rl", renderer_calls)
  monkeypatch.setattr(blindspot, "_draw_wash", lambda _state, _width, side, center, alpha, _z: recorded.append((side, center, alpha)))
  return recorded


def test_radar_track_requires_one_plausible_neighbor_on_the_warning_side(road_scene):
  state, scene = road_scene
  ego = scene.vehicles[0]
  x, y, z = ego.center.x, ego.center.y, ego.center.z
  width = state.lane_width_m
  track = replace(ego, center=Vec3(x + width, y + 2.0, z), source="cornerRadar")
  distant = replace(track, center=Vec3(x + width, y - 14.0, z))
  wrong_side = replace(track, center=Vec3(x - width, y + 1.0, z))
  visual_only = replace(track, source="modelV2.leadsV3")
  assert blindspot._cue_center((track, distant), x, y, width, 1) == y + 2.0
  assert blindspot._cue_center((track, distant, visual_only), x, y, width, -1) == y + .75
  assert blindspot._cue_center((wrong_side, track), x, y, width, -1) == y + 1.0
  conflict = replace(track, center=Vec3(x + width, y - 1.2, z))
  assert blindspot._cue_center((track, conflict), x, y, width, 1) == y + .75


def test_fades_and_boosts_for_same_side_even_without_a_radar_track(road_scene, draws):
  state, scene = road_scene
  cue = blindspot.SurroundBlindSpotCue()
  both = replace(state, left_blindspot=True, right_blindspot=True)
  cue.draw(scene, both, now=0.0, ground_z=-.03)
  assert not draws
  cue.draw(scene, both, now=.14, ground_z=-.03)
  assert [side for side, _, _ in draws] == [-1, 1]
  assert 0.0 < draws[0][2] < 124.0

  draws.clear()
  cue.draw(scene, replace(both, left_signal=True, right_signal=True), now=.62, ground_z=-.03)
  assert [alpha for _, _, alpha in draws] == pytest.approx([124.0, 124.0])
  draws.clear()
  cue.draw(scene, replace(both, right_signal=True), now=1.0, ground_z=-.03)
  assert [alpha for _, _, alpha in draws] == pytest.approx([124.0, 216.0])
  for _, center, _ in draws:
    assert center == pytest.approx(scene.vehicles[0].center.y + .75)

  draws.clear()
  cue.draw(scene, state, now=1.4, ground_z=-.03)
  assert 0.0 < draws[0][2] < 124.0
  assert 0.0 < draws[1][2] < 124.0
  draws.clear()
  cue.draw(scene, state, now=1.8, ground_z=-.03)
  assert not draws

  cue.reset()
  cue.draw(scene, both, now=1.82, ground_z=-.03)
  assert not draws


def test_invalid_blindspot_data_clear_a_visible_warning_and_fresh_data_fade_in(road_scene, draws):
  state, scene = road_scene
  cue = blindspot.SurroundBlindSpotCue()
  right = replace(state, right_blindspot=True, right_signal=True)
  cue.draw(scene, right, now=0.0, ground_z=-.03)
  cue.draw(scene, right, now=.50, ground_z=-.03)
  assert [alpha for _, _, alpha in draws] == pytest.approx([216.0])

  draws.clear()
  cue.draw(scene, replace(right, blindspot_data_valid=False), now=.51, ground_z=-.03)
  assert not draws
  cue.draw(scene, right, now=.54, ground_z=-.03)
  assert not draws
  cue.draw(scene, right, now=.70, ground_z=-.03)
  assert len(draws) == 1 and 0.0 < draws[0][2] < 124.0


def test_left_and_right_wash_are_mirrored_and_front_facing(monkeypatch, road_scene):
  state, _ = road_scene
  state = replace(state, lanes=(), ego_lane_offset=0.0, steering=0.0)
  vertices = []
  monkeypatch.setattr(blindspot, "rl", SimpleNamespace(rl_color4ub=lambda *_: None, rl_vertex3f=lambda *v: vertices.append(v)))
  blindspot._draw_wash(state, state.lane_width_m, -1, 2.0, 124.0, -.03)
  left = tuple(vertices)
  vertices.clear()
  blindspot._draw_wash(state, state.lane_width_m, 1, 2.0, 124.0, -.03)
  assert set(left) == {(-x, y, z) for x, y, z in vertices}

  for mesh in (left, vertices):
    for a, b, c in zip(mesh[::3], mesh[1::3], mesh[2::3], strict=True):
      assert (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]) > 0.0
