"""USB presentation resources must preserve the 3D scene and new Korean text."""
import sys
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cluster"))

import cluster_renderer as cr
from cluster_live import standby_state
from cluster_models import ClusterAlert, NaviGuidanceInfo, NaviItemMeta, NaviLiveState


def test_dynamic_font_prepares_nav_and_alert_before_drawing(monkeypatch):
  renderer = cr.ClusterUiRenderer()
  renderer._font = object()
  renderer._korean_font = original = object()
  renderer._korean_codepoints = frozenset(renderer._navi_font_codepoints())
  loader = Mock(side_effect=[object(), None, object()])
  monkeypatch.setattr(renderer, "_load_korean_font", loader)
  monkeypatch.setattr(cr.rl, "rl_draw_render_batch_active", Mock())
  release = Mock()
  monkeypatch.setattr(cr.rl, "unload_font", release)
  clock = [10.0]
  monkeypatch.setattr(cr.time, "monotonic", lambda: clock[0])
  info = NaviGuidanceInfo(NaviItemMeta(1, 0, 0), 500, 25, 1, road_name="쌍문역길 ㄴ")
  state = replace(standby_state(), alert=ClusterAlert("낯선 휠 경고"), navi_live=NaviLiveState(1, "", current=info))

  renderer._prepare_korean_font(state)
  assert set(map(ord, "쌍문역길낯휠ㄴ")) <= renderer._korean_codepoints
  assert len(renderer._korean_codepoints) < cr.KOREAN_FONT_MAX_CODEPOINTS
  release.assert_called_once_with(original)
  renderer._prepare_korean_font(state)
  assert loader.call_count == 1

  previous = renderer._font_for_text("힣")
  assert loader.call_count == 1 and ord("힣") not in renderer._korean_codepoints
  renderer._prepare_korean_font(state)
  assert renderer._korean_font is previous and release.call_count == 1
  renderer._font_for_text("힣")
  renderer._prepare_korean_font(state)
  assert loader.call_count == 2
  clock[0] += 6
  renderer._font_for_text("힣")
  renderer._prepare_korean_font(state)
  assert ord("힣") in renderer._korean_codepoints
  assert renderer._korean_font is not previous


@pytest.mark.parametrize("texture,complete", [(2, True), (2, False), (0, False)])
def test_usb_color_target_and_allocation_fallback(monkeypatch, texture, complete):
  rl = cr.rl
  for name, value in (("rl_load_framebuffer", 1), ("rl_enable_framebuffer", None), ("rl_load_texture", texture),
                      ("rl_framebuffer_attach", None), ("rl_framebuffer_complete", complete), ("rl_disable_framebuffer", None),
                      ("rl_unload_texture", None), ("rl_unload_framebuffer", None), ("load_render_texture", object())):
    monkeypatch.setattr(rl, name, Mock(return_value=value))
  target = cr.load_color_render_texture(16, 8)
  rl.rl_disable_framebuffer.assert_called_once()
  assert rl.rl_framebuffer_attach.call_count == int(bool(texture))
  if complete:
    assert (target.id, target.texture.id, target.depth.id) == (1, 2, 0)
    rl.load_render_texture.assert_not_called()
  else:
    rl.rl_unload_framebuffer.assert_called_once_with(1)
    assert rl.rl_unload_texture.call_count == int(bool(texture))
    rl.load_render_texture.assert_called_once_with(16, 8)
    assert target is rl.load_render_texture.return_value
