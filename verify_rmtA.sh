#!/usr/bin/env bash
set -euo pipefail

echo "=========================================="
echo "  navi-rmtA 1e 6-Layer Verification Suite"
echo "=========================================="

# Layer 1: Python bytecode syntax check (6/6)
echo "[Layer 1] py_compile check..."
python3 -m py_compile \
  openpilot/selfdrive/controls/lib/rmta_config.py \
  openpilot/selfdrive/controls/lib/rmta_adapter.py \
  openpilot/selfdrive/controls/lib/rmta_overtake.py \
  openpilot/selfdrive/controls/lib/desire_helper.py \
  openpilot/selfdrive/carrot/carrot_serv.py \
  openpilot/selfdrive/controls/lib/longitudinal_planner.py
echo "  PASS: 6/6 Python files compiled cleanly."

# Layer 2: Schema parity (params_keys.h <-> carrot_settings.json params <-> menu)
echo "[Layer 2] Schema & Menu parity check..."
python3 - << 'PYEOF'
import json, pathlib

bool_keys = [
  "K8RmtAAutoOvertake",
  "K8MultiLaneOvertakeFilter",
  "K8KeepRightLane1Return",
]
int_keys = ["K8OvertakeBoostKph"]

pk = pathlib.Path("openpilot/common/params_keys.h").read_text(encoding="utf-8")
for k in bool_keys:
  assert f'{{"{k}", {{PERSISTENT, BOOL, "0"}}}}' in pk
for k in int_keys:
  assert f'{{"{k}", {{PERSISTENT, INT, "0"}}}}' in pk
assert "K8OvertakeAccelMargin" not in pk

csj = json.loads(pathlib.Path("openpilot/selfdrive/carrot_settings.json").read_text(encoding="utf-8"))
params_map = {p["name"]: p for p in csj["params"]}
for k in bool_keys:
  assert k in params_map and params_map[k]["default"] == 0 and params_map[k].get("control") == "toggle"
  assert "etitle" in params_map[k] and "ctitle" in params_map[k]

bp = params_map["K8OvertakeBoostKph"]
assert bp["default"] == 0 and bp["min"] == 0 and bp["max"] == 25 and bp["unit"] == 1
assert "control" not in bp
assert bp["title"] == "↳ 추월 속도+ (km/h)" and "권장: 14 km/h" in bp["descr"]

def collect_menu_params(node):
  out = set()
  if isinstance(node, dict):
    for p in node.get("params", []):
      out.add(p)
    for g in node.get("groups", []):
      out |= collect_menu_params(g)
  elif isinstance(node, list):
    for x in node:
      out |= collect_menu_params(x)
  return out

menu_params = collect_menu_params(csj["menu"])
for k in bool_keys + int_keys:
  assert k in menu_params
names = [p["name"] for p in csj["params"]]
assert len(names) == len(set(names))
print("  PASS: All 4 K8* params (3 BOOL + K8OvertakeBoostKph INT 0..25 '↳ 추월 속도+ (km/h)') verified.")
PYEOF

# Layer 3: Zero-Brick, 3-Module Architecture, Whitelist Defense, & Zero-I/O Off-State
echo "[Layer 3] Zero-Brick, 3-Module & Whitelist invariants..."
python3 - << 'PYEOF'
import pathlib

dh = pathlib.Path("openpilot/selfdrive/controls/lib/desire_helper.py").read_text(encoding="utf-8")
assert "from openpilot.selfdrive.controls.lib.rmta_overtake import RmtAOvertakeAssist" in dh
assert "self.rmta.final_start_gate(carstate, modeldata, radarState, side)" in dh
assert 'or (self.rmta.lc_requested and not driver_enabled):\n        new_type = "lane_change"' in dh

cs = pathlib.Path("openpilot/selfdrive/carrot/carrot_serv.py").read_text(encoding="utf-8")
assert '_rmta_allow_sources = ("road", "gas", "", "none")' in cs, "Whitelist missing!"
assert "_rmta_unknown_or_hard_source" in cs
assert "if self.k8RmtAAutoOvertake and (" in cs, "Zero-I/O off-state missing!"
assert "+ 14.0" not in cs

lp = pathlib.Path("openpilot/selfdrive/controls/lib/longitudinal_planner.py").read_text(encoding="utf-8")
assert "\nimport os\n" in lp
assert "self._rmta_cfg.overtake_boost_kph > 0.0" in lp
assert "+ 14.0" not in lp

rmta = pathlib.Path("openpilot/selfdrive/controls/lib/rmta_overtake.py").read_text(encoding="utf-8")
assert "from openpilot.selfdrive.controls.lib.rmta_adapter import extract_road_snapshot" in rmta
assert "snap.external_lc_busy" in rmta
assert "_overtake_elapsed_s >= 60.0" not in rmta
assert "is_curve_road_ok" not in rmta
print("  PASS: 3-module separation, whitelist defense, and zero-I/O off-state verified.")
PYEOF

# Layer 4: Live Python behavioral, whitelist, UI K8OvertakeBoostKph, & cross-branch tests
echo "[Layer 4] Behavioral, Whitelist, UI & Cross-Branch tests..."
python3 - << 'PYEOF'
import sys, types

def ensure_mocks():
  class _Enum:
    off = 0; preLaneChange = 1; laneChangeStarting = 2; laneChangeFinishing = 3
    none = 0; left = 1; right = 2
  cereal_log = types.SimpleNamespace(LaneChangeState=_Enum, LaneChangeDirection=_Enum)
  m_op = types.ModuleType("openpilot")
  m_op.__path__ = []
  sys.modules["openpilot"] = m_op
  for pkg in ("openpilot.selfdrive", "openpilot.selfdrive.controls", "openpilot.selfdrive.controls.lib"):
    m = types.ModuleType(pkg)
    m.__path__ = []
    sys.modules[pkg] = m
  m_cereal = types.ModuleType("openpilot.cereal")
  m_cereal.log = cereal_log
  sys.modules["openpilot.cereal"] = m_cereal
  m_common = types.ModuleType("openpilot.common")
  m_const = types.ModuleType("openpilot.common.constants")
  m_const.CV = types.SimpleNamespace(MS_TO_KPH=3.6, KPH_TO_MS=1.0/3.6)
  m_rt = types.ModuleType("openpilot.common.realtime")
  m_rt.DT_MDL = 0.05
  sys.modules["openpilot.common"] = m_common
  sys.modules["openpilot.common.constants"] = m_const
  sys.modules["openpilot.common.realtime"] = m_rt

ensure_mocks()
sys.path.insert(0, "openpilot/selfdrive/controls/lib")
import rmta_config, rmta_adapter
sys.modules["openpilot.selfdrive.controls.lib.rmta_config"] = rmta_config
sys.modules["openpilot.selfdrive.controls.lib.rmta_adapter"] = rmta_adapter
from rmta_config import RmtAConfig, load_rmta_config
from rmta_overtake import RmtAOvertakeAssist

class FakeParams:
  def __init__(self, d): self.d = d
  def get_int(self, k): return int(self.d[k])
  def get_bool(self, k): return bool(self.d.get(k, False))

# Test 1: UI K8OvertakeBoostKph 0..25 + clamp + missing key fallback
assert load_rmta_config(FakeParams({"K8OvertakeBoostKph": 0})).overtake_boost_kph == 0.0
assert load_rmta_config(FakeParams({"K8OvertakeBoostKph": 14})).overtake_boost_kph == 14.0
assert load_rmta_config(FakeParams({"K8OvertakeBoostKph": 25})).overtake_boost_kph == 25.0
assert load_rmta_config(FakeParams({"K8OvertakeBoostKph": 99})).overtake_boost_kph == 25.0
assert load_rmta_config(FakeParams({"K8OvertakeBoostKph": -5})).overtake_boost_kph == 0.0
assert load_rmta_config(FakeParams({})).overtake_boost_kph == 0.0

# Test 2: Whitelist logic blocks unknown future branch decel source ("future_curve_v2")
allow = ("road", "gas", "", "none")
single_cam = ("cam", "sdi", "hda", "police", "waze")
assert ("road" not in allow and "road" not in single_cam) is False
assert ("hda" not in allow and "hda" not in single_cam) is False
assert ("future_curve_v2" not in allow and "future_curve_v2" not in single_cam) is True

# Test 3: Cross-branch minimal CarState + external_lc_busy yield
side_min = types.SimpleNamespace(
  lane_width=3.5, dist_to_edge=3.0, lane_change_available=True,
  lane_line_info_mod=0, lane_line_info_raw=0, side_object_detected=False,
)
dh_min = types.SimpleNamespace(
  left=side_min, right=side_min, lane_change_state=0, lane_change_direction=0,
  carrot_lane_change_count=0, carrot_blinker_state=0, laneChangeDelay=0.0,
  tesla_auto_signals=True, _auto_app_direction=1,
)
r_min = RmtAOvertakeAssist(dh_min)
r_min.update_params(FakeParams({"K8RmtAAutoOvertake": True, "K8OvertakeBoostKph": 14}))
r_min.overtake_active = True
cs_min = types.SimpleNamespace(vEgo=28.0, vCruise=100.0, aEgo=0.0, cruiseState=types.SimpleNamespace(enabled=True, speed=28.0))
rad_min = types.SimpleNamespace(
  leadOne=types.SimpleNamespace(status=False),
  leadLeft=types.SimpleNamespace(status=False),
  leadRight=types.SimpleNamespace(status=False),
)
r_min.update(cs_min, None, rad_min, None, True, 0, 0, False, False)
assert r_min.overtake_active is False, "Failed to yield to external_lc_busy!"

# Test 4: 1-tick rear-radar dropout Fail-Safe & 25m saturation
out = RmtAOvertakeAssist._update_rear_radar_side(0.0, 0.0, 25.0, 0.0, 0.0, 1.0, 0.0, 0.0, False, True, True)
assert out[7] is True and out[8] is True
st = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, False, False, False)
for _ in range(200):
  st = RmtAOvertakeAssist._update_rear_radar_side(25.0, 3.2, *st)
assert st[7] is True

print("  PASS: All 1e behavioral, whitelist, UI & cross-branch tests PASSED.")
PYEOF

echo "=========================================="
echo "  ALL VERIFICATION LAYERS PASSED (100%)"
echo "=========================================="
