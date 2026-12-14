"""Exercise the real rate policy without creating an OpenGL window."""
import argparse
import ast
import sys
import types
from pathlib import Path

import pytest


def load_policy(monkeypatch, active=False, device=True):
  params = types.ModuleType('openpilot.common.params')
  state = {'active': active, 'ClusterHudScreenMode': 0, 'ClusterHudCameraViewMode': 0, 'ClusterHudSurroundFps': 15}
  params.Params = lambda: types.SimpleNamespace(get_bool=lambda key: state['active'], get_int=state.__getitem__)
  monkeypatch.setitem(sys.modules, 'openpilot.common.params', params)
  path = Path(__file__).resolve().parents[1] / 'cluster/main.py'
  tree = ast.parse(path.read_text(encoding='utf8'))
  names = {'ClusterUsbFpsReader', 'resolved_usb_display_fps', 'resolved_h264_encoder_fps', 'resolve_usb_output_rate'}
  nodes = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in names]
  sys_path = str(path.parent)
  monkeypatch.syspath_prepend(sys_path)
  import cluster_config as config
  scope = {key: getattr(config, key) for key in ('CLUSTER_SCREEN_MODE_PARAM', 'CLUSTER_CAMERA_VIEW_MODE_PARAM', 'CLUSTER_SURROUND_FPS_PARAM', 'cluster_live_usb_fps')}
  scope.update(argparse=argparse, TICI=device)
  exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), 'exec'), scope)
  return scope, state


@pytest.mark.parametrize('codec', ['h264', 'jpeg', 'png'])
@pytest.mark.parametrize('active,expected', [(False, 10), (True, 5)])
def test_device_live_rate_overrides_cli_and_old_environment(monkeypatch, codec, active, expected):
  monkeypatch.setenv('CLUSTER_AUTORUN_FPS', '60')
  scope, state = load_policy(monkeypatch, active)
  args = argparse.Namespace(screen_mode=None, camera_view_mode=None, fps=60, fps_from_cli=True, output='usb', input='live', usb_codec=codec,
                            usb_h264_fps=30, usb_display_fps=60)
  fps, source, reader, controller_fps, auto = scope['resolve_usb_output_rate'](args)
  assert fps == controller_fps == expected and auto
  assert scope['resolved_h264_encoder_fps'](fps, 30) == expected
  assert source == 'live USB layout policy'
  state['active'] = not active
  assert reader.read() == (10 if active else 5)


def test_desktop_diagnostic_fps_stays_explicit(monkeypatch):
  scope, _ = load_policy(monkeypatch, device=False)
  args = argparse.Namespace(screen_mode=None, camera_view_mode=None, fps=30, fps_from_cli=True, output='usb', input='route', usb_codec='h264',
                            usb_h264_fps=20, usb_display_fps=0)
  fps, _, reader, controller, auto = scope['resolve_usb_output_rate'](args)
  assert (fps, reader, controller, auto) == (30, None, 0, False)


def test_missing_params_uses_ten_fps(monkeypatch):
  scope, _ = load_policy(monkeypatch)
  reader = scope['ClusterUsbFpsReader']()
  reader._params = None
  assert reader.read() == 10


@pytest.mark.parametrize('configured,limited', [(15, 10), (10, 10), (4, 4)])
def test_wifi_rate_allows_ten_fps_with_live_egpu_cap(monkeypatch, configured, limited):
  scope, state = load_policy(monkeypatch)
  reader = scope['ClusterUsbFpsReader'](configured, egpu_max_fps=10)
  assert reader.read() == configured
  state['active'] = True
  assert reader.read() == limited
  state['active'] = False
  assert reader.read() == configured


@pytest.mark.parametrize('codec', ['h264', 'jpeg', 'png'])
@pytest.mark.parametrize('active', [True, False])
def test_surround_rate_switches_with_layout_and_camera(monkeypatch, codec, active):
  scope, state = load_policy(monkeypatch, active)
  state['ClusterHudScreenMode'] = 8
  args = argparse.Namespace(fps=10, fps_from_cli=True, output='usb', input='live', usb_codec=codec,
                            screen_mode=None, camera_view_mode=None, usb_h264_fps=10, usb_display_fps=10)
  fps, _, reader, panel, auto = scope['resolve_usb_output_rate'](args)
  assert (fps, panel, auto) == (15, 15, True)
  assert scope['resolved_h264_encoder_fps'](fps, 10) == 15
  for selected, expected in ((5, 5), (20, 20), (30, 30), (50, 30), (2, 5), (0, 15)):
    state['ClusterHudSurroundFps'] = selected
    assert reader.read() == expected
  state['ClusterHudSurroundFps'] = 27
  state['ClusterHudCameraViewMode'] = 2
  assert reader.read() == (5 if active else 10)
  state.update(ClusterHudCameraViewMode=0, ClusterHudScreenMode=9)
  assert reader.read() == 27
  state['ClusterHudScreenMode'] = 0
  assert reader.read() == (5 if active else 10)
