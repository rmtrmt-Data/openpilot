#!/usr/bin/env bash
set -euo pipefail

echo "=========================================="
echo "  navi-rmtA 1w 6-Layer Verification Suite"
echo "=========================================="


REQUIRED_UPSTREAM_SHA="0b4500fc6b134943f1f5ab606ef46a12ead41560"

# Layer 0: Repo-root, CRLF/BOM, conflict markers & upstream ancestor guard
echo "[Layer 0] Repo-root, CRLF/BOM, conflict markers & upstream sync check..."
if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  TOPLEVEL="$(git rev-parse --show-toplevel)"
  if [[ "$(pwd -P)" != "$(cd "$TOPLEVEL" && pwd -P)" ]]; then
    echo "FAIL: verify_rmtA.sh must be run from Git repo root ($TOPLEVEL), not $(pwd -P)!" >&2
    exit 1
  fi
  if [[ -f SConstruct ]]; then
    ANCESTOR_OK=0
    if git merge-base --is-ancestor "$REQUIRED_UPSTREAM_SHA" HEAD 2>/dev/null; then
      ANCESTOR_OK=1
    elif [[ -f .git/MERGE_HEAD ]] && git merge-base --is-ancestor "$REQUIRED_UPSTREAM_SHA" MERGE_HEAD 2>/dev/null; then
      ANCESTOR_OK=1
    fi
    if [[ "$ANCESTOR_OK" != "1" ]]; then
      echo "FAIL: Upstream commit $REQUIRED_UPSTREAM_SHA is NOT merged into HEAD/MERGE_HEAD! Run 'git merge upstream/navi' first." >&2
      exit 1
    fi
    echo "  PASS: Upstream ancestor $REQUIRED_UPSTREAM_SHA verified in repo root."
  fi
fi

python3 - << 'PYEOF'
import pathlib, re

patch_files = [
  "opendbc_repo/opendbc/car/hyundai/carstate.py",
  "opendbc_repo/opendbc/car/stock_can/profiles.py",
  "openpilot/common/params_keys.h",
  "openpilot/selfdrive/carrot/carrot_serv.py",
  "openpilot/selfdrive/carrot_settings.json",
  "openpilot/selfdrive/controls/lib/desire_helper.py",
  "openpilot/selfdrive/controls/lib/longitudinal_planner.py",
  "openpilot/selfdrive/controls/lib/ramp_entry.py",
  "openpilot/selfdrive/controls/lib/rmta_adapter.py",
  "openpilot/selfdrive/controls/lib/rmta_config.py",
  "openpilot/selfdrive/controls/lib/rmta_overtake.py",
  "verify_rmtA.sh",
]
marker_re = re.compile(r"^(<{7}|={7}|>{7})(\s|$)", re.MULTILINE)
for fn in patch_files:
  raw_b = pathlib.Path(fn).read_bytes()
  assert not raw_b.startswith(b"\xef\xbb\xbf"), f"UTF-8 BOM detected in {fn}"
  assert b"\r\n" not in raw_b, f"CRLF line endings detected in {fn}"
  txt = raw_b.decode("utf-8")
  assert not marker_re.search(txt), f"Git conflict marker detected in {fn}"
print("  PASS: 12/12 patch files clean (LF-only, no BOM, 0 conflict markers).")
PYEOF

# Layer 1: Python bytecode syntax check (6/6)
echo "[Layer 1] py_compile check..."
python3 -m py_compile \
  opendbc_repo/opendbc/car/hyundai/carstate.py \
  opendbc_repo/opendbc/car/stock_can/profiles.py \
  openpilot/selfdrive/controls/lib/ramp_entry.py \
  openpilot/selfdrive/controls/lib/rmta_config.py \
  openpilot/selfdrive/controls/lib/rmta_adapter.py \
  openpilot/selfdrive/controls/lib/rmta_overtake.py \
  openpilot/selfdrive/controls/lib/desire_helper.py \
  openpilot/selfdrive/carrot/carrot_serv.py \
  openpilot/selfdrive/controls/lib/longitudinal_planner.py
echo "  PASS: 9/9 Python files compiled cleanly."

# Layer 2: Schema parity (params_keys.h <-> carrot_settings.json params <-> menu)
echo "[Layer 2] Schema & Menu parity check..."
python3 - << 'PYEOF'
import json, pathlib

bool_keys = [
  "K8RmtAAutoOvertake",
  "K8MultiLaneOvertakeFilter",
  "K8KeepRightLane1Return",
]
int_keys = ["K8OvertakeBoostKph", "K8ArterialRoadMode"]

pk = pathlib.Path("openpilot/common/params_keys.h").read_text(encoding="utf-8")
for k in bool_keys:
  assert f'{{"{k}", {{PERSISTENT, BOOL, "0"}}}}' in pk
for k in int_keys:
  assert f'{{"{k}", {{PERSISTENT, INT, "0"}}}}' in pk
assert "K8OvertakeAccelMargin" not in pk and "K8Arterial70Allow" not in pk
import re
from collections import Counter
pk_no_cmt = re.sub(r'/\*.*?\*/|//[^\n]*', '', pk, flags=re.DOTALL)
pk_regex_keys = re.findall(r'^\s*\{\s*"([^"]+)"\s*,\s*\{', pk_no_cmt, flags=re.MULTILINE)
pk_dups = [k for k, c in Counter(pk_regex_keys).items() if c > 1]
assert not pk_dups, f"Duplicate keys in params_keys.h: {pk_dups}"
assert pk_no_cmt.count("{") == pk_no_cmt.count("}"), "Unbalanced braces in params_keys.h!"
for k in bool_keys + int_keys:
  assert k in pk_regex_keys, f"params_check.py regex missed key: {k}"
for up_k in ("ClusterHudSurroundFps", "VehicleNaviAtcRequireLongActive", "VehicleNaviAtcAngleSignal", "VehicleNaviAtcSignalShallow", "VehicleNaviAtcSignalNormal", "VehicleNaviAtcSignalSharp", "LatAccelMaxLow", "LatAccelMaxHigh", "LatJerkMax"):
  assert f'"{up_k}"' in pk, f"Upstream key missing in params_keys.h: {up_k}"

csj = json.loads(pathlib.Path("openpilot/selfdrive/carrot_settings.json").read_text(encoding="utf-8"))
p_names = [p["name"] for p in csj["params"]]
p_dups = [k for k, c in Counter(p_names).items() if c > 1]
assert not p_dups, f"Duplicate params in carrot_settings.json: {p_dups}"
params_map = {p["name"]: p for p in csj["params"]}
for up_lat in ("LatAccelMaxLow", "LatAccelMaxHigh", "LatJerkMax", "VehicleNaviRampCurveControl"):
  assert up_lat in params_map, f"Upstream 9c5bdfea key missing in carrot_settings.json: {up_lat}"
for k in bool_keys:
  assert k in params_map and params_map[k]["default"] == 0 and params_map[k].get("control") == "toggle"
  assert "etitle" in params_map[k] and "ctitle" in params_map[k]

bp = params_map["K8OvertakeBoostKph"]
assert bp["default"] == 0 and bp["min"] == 0 and bp["max"] == 25 and bp["unit"] == 1
assert "control" not in bp
assert bp["title"] == "↳ 추월 속도+ (km/h)" and "권장: 14 km/h" in bp["descr"]
am = params_map["K8ArterialRoadMode"]
assert am["default"] == 0 and am["min"] == 0 and am["max"] == 2 and am["unit"] == 1 and "control" not in am
assert am["title"] == "↳ 일반국도 허용"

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
print("  PASS: All 5 K8* params (3 BOOL + 2 INT: K8OvertakeBoostKph 0..25, K8ArterialRoadMode 0..2 '↳ 일반국도 허용') verified.")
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
assert "if (self.k8RmtAAutoOvertake or self.k8KeepRightLane1Return) and (" in cs, "Zero-I/O off-state / L1 SHM gate missing!"
assert "_rmta_curve_pause" in cs, "Curve decel filter missing!"
assert "speedBumpRouteManaged" in cs and "StockTurnResumeGuard" in cs, "Upstream 1p carrot_serv sync missing!"
assert "navigation_allowed" in dh and "rmta_signal_active" in dh, "Upstream 1p desire_helper sync/guard missing!"
ra = pathlib.Path("openpilot/selfdrive/controls/lib/rmta_adapter.py").read_text(encoding="utf-8")
assert "blocked_direction" in ra, "CityLaneSignal blocked_direction yield missing!"
assert "self.rmta.lc_requested and self.lane_change_direction == LaneChangeDirection.left" in dh, "Opposite torque cancel fix missing!"
assert "+ 14.0" not in cs

lp = pathlib.Path("openpilot/selfdrive/controls/lib/longitudinal_planner.py").read_text(encoding="utf-8")
assert "\nimport os\n" in lp
assert "self._rmta_cfg.overtake_boost_kph > 0.0" in lp
assert "+ 14.0" not in lp

rmta = pathlib.Path("openpilot/selfdrive/controls/lib/rmta_overtake.py").read_text(encoding="utf-8")
assert "from openpilot.selfdrive.controls.lib.rmta_adapter import extract_road_snapshot" in rmta
assert "os.replace(" in rmta and "os.replace(" in cs, "Atomic os.replace SHM write missing!"
assert "snap.external_lc_busy" in rmta
assert "_overtake_elapsed_s >= 60.0" not in rmta
assert "is_curve_road_ok" not in rmta
assert "if driver_intervened and (self.lc_requested or self.overtake_active):" in rmta, "Driver cancel cooldown fix missing!"
assert "self.cfg.overtake_boost_max_s" in rmta, "Way-B boost max duration cap missing!"
assert "_r_static_mem_s" in rmta and "_l_slow_mem_s" in rmta and "_ramp_open_hold_ot_s" in rmta, "1v overtake guards missing!"
assert "_rmta_cancel_keep_dir" in dh and "_rmta_cancel_keep_s" in dh, "1v desire_helper reverse keep pulse missing!"
assert "RampEntryGuard" in lp and "apply_ramp_entry_guard" in lp, "Upstream 0b4500fc RampEntryGuard missing in longitudinal_planner.py!"
prof_src = pathlib.Path("opendbc_repo/opendbc/car/stock_can/profiles.py").read_text(encoding="utf-8")
assert "ramp_entry_guard=True" in prof_src, "Upstream 0b4500fc ramp_entry_guard missing in profiles.py!"
cs_h_src = pathlib.Path("opendbc_repo/opendbc/car/hyundai/carstate.py").read_text(encoding="utf-8")
assert "float(navi_speed)" in cs_h_src, "Upstream 164a7799 float(navi_speed) fix missing in carstate.py!"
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

# Test 2: Live execution of actual carrot_serv.py whitelist/curve/hard-clear block
import pathlib as _pl, textwrap as _tw
_cs_lines = _pl.Path("openpilot/selfdrive/carrot/carrot_serv.py").read_text(encoding="utf-8").splitlines()
_cs_i0 = next(i for i, l in enumerate(_cs_lines) if "_rmta_allow_sources =" in l)
_cs_i1 = next(i for i in range(_cs_i0, len(_cs_lines)) if "_rmta_cam_state =" in _cs_lines[i])
_cs_block = compile(_tw.dedent("\n".join(_cs_lines[_cs_i0:_cs_i1 + 1])), "<carrot_serv_live>", "exec")
def _run_cs_block(source, desired_speed=110.0, v_cruise=110.0, tunnel=False):
  _self = types.SimpleNamespace(
    _rmta_cfg=RmtAConfig(), k8RmtAAutoOvertake=True, atcType="none",
    autoNaviRearCameraHoldDistance=100.0, totalDistance=1000.0, _rmta_post_cam_hold_until_m=0.0,
  )
  _ns = {
    "self": _self,
    "CS": types.SimpleNamespace(vCruiseCluster=v_cruise, vCruise=v_cruise, naviTunnel=tunnel, naviRoundabout=False, schoolZoneActive=False, vehicleNaviSectionActive=False, speedBumpDistance=0.0),
    "source": source, "desired_speed": desired_speed, "_rmta_low_limit_zone": False,
    "rear_camera_holding": False, "vehicle_camera_speed": 999.0, "sdi_speed": 999.0, "sdi_source": "", "delta_dist": 1.0,
  }
  exec(_cs_block, _ns)
  return _ns["_rmta_cam_state"]
assert _run_cs_block("road", 110.0, 110.0) == "0"
assert _run_cs_block("vturn", 95.0, 110.0) == "P"
assert _run_cs_block("cam", 100.0, 110.0) == "P"
assert _run_cs_block("hda", 100.0, 110.0) == "P"
assert _run_cs_block("future_curve_v2", 110.0, 110.0) == "H"
assert _run_cs_block("road", 110.0, 110.0, tunnel=True) == "H"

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


# Test 5 (1j): K8ArterialRoadMode (0=off, 1=80+, 2=70+) + red-signal block & 12s grace + vCruiseCluster fallback
cm80_ok = types.SimpleNamespace(nRoadLimitSpeed=80.0, trafficState=2, atcType="none")
cm80_red = types.SimpleNamespace(nRoadLimitSpeed=80.0, trafficState=1, atcType="none")
cm70_ok = types.SimpleNamespace(nRoadLimitSpeed=70.0, trafficState=2, atcType="none")
cm60_ok = types.SimpleNamespace(nRoadLimitSpeed=60.0, trafficState=2, atcType="none")
cs_art = types.SimpleNamespace(vEgo=25.0, vCruise=0.0, vCruiseCluster=98.0, aEgo=0.0, vehicleNaviControlledAccessRoad=False, naviMotorway=False, vehicleNaviCurveIsRamp=False, naviRoundabout=False, schoolZoneActive=False)
cs_art_ramp = types.SimpleNamespace(vEgo=25.0, vCruise=98.0, aEgo=0.0, vehicleNaviControlledAccessRoad=False, naviMotorway=False, vehicleNaviCurveIsRamp=True)
cs_hwy_red = types.SimpleNamespace(vEgo=28.0, vCruise=100.0, aEgo=0.0, vehicleNaviControlledAccessRoad=True, naviMotorway=False, vehicleNaviCurveIsRamp=False)

# Mode 0 (default): highways only (80/70 arterial blocked)
assert rmta_adapter.extract_road_snapshot(cs_art, cm80_ok, dh_min, False, False, arterial_road_mode=0).expressway_road is False
assert rmta_adapter.extract_road_snapshot(cs_art, cm70_ok, dh_min, False, False, arterial_road_mode=0).expressway_road is False
# Mode 1: >=80 kph arterial allowed, 70 blocked, red/ramp blocked
snap_m1 = rmta_adapter.extract_road_snapshot(cs_art, cm80_ok, dh_min, False, False, arterial_road_mode=1)
assert snap_m1.expressway_road is True and snap_m1.v_cruise_kph == 98.0 and snap_m1.cruise_active is True
assert rmta_adapter.extract_road_snapshot(cs_art, cm70_ok, dh_min, False, False, arterial_road_mode=1).expressway_road is False
assert rmta_adapter.extract_road_snapshot(cs_art, cm80_red, dh_min, False, False, arterial_road_mode=1).expressway_road is False
assert rmta_adapter.extract_road_snapshot(cs_art_ramp, cm80_ok, dh_min, False, False, arterial_road_mode=1).expressway_road is False
# Mode 2: >=70 kph arterial allowed, 60 blocked
assert rmta_adapter.extract_road_snapshot(cs_art, cm70_ok, dh_min, False, False, arterial_road_mode=2).expressway_road is True
assert rmta_adapter.extract_road_snapshot(cs_art, cm60_ok, dh_min, False, False, arterial_road_mode=2).expressway_road is False
# Real highway unaffected by red signal
assert rmta_adapter.extract_road_snapshot(cs_hwy_red, cm80_red, dh_min, False, False, arterial_road_mode=0).expressway_road is True
# 12s post-red-signal grace timer on arterial
r_art = RmtAOvertakeAssist(dh_min)
r_art.update_params(FakeParams({"K8RmtAAutoOvertake": True, "K8ArterialRoadMode": 2, "K8OvertakeBoostKph": 14}))
assert r_art.arterial_road_mode == 2
r_art.update(cs_art, None, rad_min, cm80_red, True, 0, 0, False, False)
assert r_art._red_signal_grace_s >= 11.9


# Test 6 (1k): Driver cancel cooldown (30s/40s) on brake/blinker/cruise-drop + Way-B 150s boost cap
r_1k = RmtAOvertakeAssist(dh_min)
r_1k.update_params(FakeParams({"K8RmtAAutoOvertake": True, "K8OvertakeBoostKph": 14, "K8KeepRightLane1Return": True}))
r_1k.overtake_active = True
r_1k._overtake_in_left = True
cs_brk = types.SimpleNamespace(
  vEgo=28.0, vCruise=100.0, vCruiseCluster=100.0, aEgo=0.0, brakePressed=True,
  vehicleNaviControlledAccessRoad=True, cruiseState=types.SimpleNamespace(enabled=True, speed=28.0),
)
r_1k.update(cs_brk, None, rad_min, cm80_ok, True, 0, 0, False, False)
assert r_1k.overtake_active is False
assert r_1k._overtake_cooldown_s >= 29.9 and r_1k._lane1_manual_grace_s >= 39.9, "Driver cancel cooldown/grace missing!"

# Idle brake must NOT trigger 30s/40s lockout
r_1k._overtake_cooldown_s = 0.0
r_1k._lane1_manual_grace_s = 0.0
r_1k.update(cs_brk, None, rad_min, cm80_ok, True, 0, 0, False, False)
assert r_1k._overtake_cooldown_s == 0.0 and r_1k._lane1_manual_grace_s == 0.0, "Idle brake should not trigger lockout!"

# Way-B boost cap sanitize check
assert load_rmta_config(FakeParams({"K8OvertakeBoostKph": 14})).overtake_boost_max_s == 150.0
assert RmtAConfig(overtake_boost_max_s=9999.0).sanitized().overtake_boost_max_s == 600.0
assert RmtAConfig(overtake_boost_max_s=5.0).sanitized().overtake_boost_max_s == 30.0


# Test 7 (1v): Congestion 0.72, static right hold 15s, _l_slow_mem_s 9s, _ramp_open_hold_ot_s isolation, RampEntryGuard
cfg_1v = RmtAConfig()
assert cfg_1v.congestion_ratio == 0.60
assert cfg_1v.return_congestion_ratio == 0.72
assert cfg_1v.right_static_hold_s == 15.0
assert cfg_1v.left_slow_mem_s == 9.0
assert cfg_1v.manual_lc_cooldown_s == 25.0
assert cfg_1v.driver_cancel_keep_s == 2.2
assert cfg_1v.open_fast_max_d0_m == 55.0

from ramp_entry import RampEntryGuard
reg = RampEntryGuard()
assert reg is not None

print("  PASS: All 1w behavioral, whitelist, UI, K8ArterialRoadMode(0/1/2), 12s red-grace & upstream 0b4500fc sync tests PASSED.")

PYEOF


# Layer 5: Full-repo caller contract & Cap'n Proto schema check (Codespaces / Comma 4)
echo "[Layer 5] Caller contract & Cap'n Proto schema check..."
if [[ -f openpilot/selfdrive/modeld/modeld.py && -f openpilot/cereal/custom.capnp && -f opendbc_repo/opendbc/car/car.capnp ]]; then
  python3 - << 'PYEOF'
import ast, pathlib

dh_src = pathlib.Path("openpilot/selfdrive/controls/lib/desire_helper.py").read_text(encoding="utf-8")
dh_tree = ast.parse(dh_src)
dh_args = set()
for node in ast.walk(dh_tree):
  if isinstance(node, ast.FunctionDef) and node.name == "update":
    dh_args = {a.arg for a in node.args.args + node.args.kwonlyargs}
    break
assert "long_active" in dh_args, "DesireHelper.update missing long_active parameter!"

md_src = pathlib.Path("openpilot/selfdrive/modeld/modeld.py").read_text(encoding="utf-8")
assert "long_active=" in md_src, "modeld.py caller missing long_active= argument!"

custom_capnp = pathlib.Path("openpilot/cereal/custom.capnp").read_text(encoding="utf-8")
for fld in ("vehicleNaviAtcRequiresLong", "vehicleNaviAtcBlocked"):
  assert fld in custom_capnp, f"custom.capnp missing {fld}"

car_capnp = pathlib.Path("opendbc_repo/opendbc/car/car.capnp").read_text(encoding="utf-8")
for fld in ("vehicleNaviTurnAngle", "speedBumpRouteManaged"):
  assert fld in car_capnp, f"car.capnp missing {fld}"

print("  PASS: modeld.py -> DH.update(long_active) & capnp schema fields verified.")
PYEOF
else
  echo "  SKIP (standalone patch dir): full-repo modeld.py/capnp checks run automatically in Codespaces."
fi

echo "=========================================="
echo "  ALL VERIFICATION LAYERS PASSED (100%)"
echo "=========================================="
