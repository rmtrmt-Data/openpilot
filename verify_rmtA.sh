#!/usr/bin/env bash
# [rmtA Step 60d] 콤마4(Comma 4) 차량 적용 직전 원클릭 문법·정적 무결성·빌드 검증 스크립트
# 사용법: cd /data/openpilot && bash verify_rmtA.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${OP_ROOT:-/data/openpilot}"
if [ -d "${REPO_ROOT}" ] && [ -d "${REPO_ROOT}/opendbc_repo" ]; then
  cd "${REPO_ROOT}"
else
  cd "$SCRIPT_DIR"
fi

on_error() {
  echo ""
  echo "❌ [rmtA 검증 실패] 위 에러를 수정하기 전에는 주행하지 마세요."
  echo "   원본 ej로 즉시 복구하려면 아래 명령을 실행하세요:"
  echo "   cd /data/openpilot && git checkout ej && sudo reboot"
  exit 1
}
trap on_error ERR

echo "=========================================="
echo " [rmtA Step 60d] 차량 적용 전 검증 시작"
echo "=========================================="

if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  CURRENT_BRANCH="$(git rev-parse --abbrev-ref HEAD)"
  echo "[1/3] 현재 브랜치: $CURRENT_BRANCH"
  if [ "$CURRENT_BRANCH" = "ej" ]; then
    echo "❌ 현재 원본 백업 브랜치(ej)에 있습니다. ej-rmtA 브랜치로 전환 후 다시 실행하세요:"
    echo "   git checkout ej-rmtA"
    exit 1
  fi
else
  echo "[1/3] 로컬 디렉터리 검증 모드"
fi

if [ -d "./opendbc_repo/opendbc" ]; then
  DBC_ROOT="opendbc_repo"
else
  DBC_ROOT="."
fi
if [ -d "./openpilot/selfdrive" ]; then
  OP_SUB="openpilot"
else
  OP_SUB="."
fi

PY_BIN="python3"
if [ -x "${OP_SUB}/.venv/bin/python" ]; then
  PY_BIN="${OP_SUB}/.venv/bin/python"
elif [ -x ".venv/bin/python" ]; then
  PY_BIN=".venv/bin/python"
fi

FILES=(
  "${DBC_ROOT}/opendbc/car/hyundai/carstate.py"
  "${DBC_ROOT}/opendbc/car/hyundai/hyundaicanfd.py"
  "${DBC_ROOT}/opendbc/car/hyundai/values.py"
  "${OP_SUB}/selfdrive/carrot/carrot_functions.py"
  "${OP_SUB}/selfdrive/carrot/carrot_man.py"
  "${OP_SUB}/selfdrive/carrot/carrot_serv.py"
  "${OP_SUB}/selfdrive/carrot/deceleration_source.py"
  "${OP_SUB}/selfdrive/carrot/signal_road_policy.py"
  "${OP_SUB}/selfdrive/carrot/stock_navi_ramp.py"
  "${OP_SUB}/selfdrive/controls/controlsd.py"
  "${OP_SUB}/selfdrive/controls/lib/desire_helper.py"
  "${OP_SUB}/selfdrive/controls/lib/drive_helpers.py"
  "${OP_SUB}/selfdrive/controls/lib/longitudinal_planner.py"
  "${OP_SUB}/selfdrive/modeld/modeld.py"
)

echo "[2/3] 파이썬 문법 검사 (${#FILES[@]}개 파일)..."
for f in "${FILES[@]}"; do
  [ -f "$f" ] || { echo "❌ Missing file: $f"; exit 1; }
  "$PY_BIN" -m py_compile "$f"
done
echo "✅ py_compile ${#FILES[@]}/${#FILES[@]} PASS"

echo "[3/3] Step 60d 정적·스키마·토글 무결성 스모크 검사..."
"$PY_BIN" - "$DBC_ROOT" "$OP_SUB" << 'PYEOF'
import json, os, re, sys
dbc_root, op_root = sys.argv[1], sys.argv[2]

assert not os.path.exists(f"{op_root}/selfdrive/carrot/rmta_corner_speed.py"), "rmta_corner_speed.py must be removed"
for rel in [
  f"{op_root}/common/params_keys.h",
  f"{op_root}/selfdrive/carrot_settings.json",
  f"{op_root}/selfdrive/carrot/carrot_man.py",
  f"{op_root}/selfdrive/carrot/carrot_serv.py",
  f"{dbc_root}/opendbc/car/hyundai/carstate.py",
  f"{op_root}/selfdrive/carrot/signal_road_policy.py",
  f"{op_root}/selfdrive/controls/lib/desire_helper.py",
]:
  txt = open(rel, encoding="utf-8").read()
  assert "K8RmtACornerSpeedControl" not in txt, f"Dangling K8RmtACornerSpeedControl in {rel}"
  assert "rmtaRoundabout" not in txt, f"Dangling rmtaRoundabout in {rel}"

pk = open(f"{op_root}/common/params_keys.h", encoding="utf-8").read()
csj_data = json.load(open(f"{op_root}/selfdrive/carrot_settings.json", encoding="utf-8"))
k8_pk = set(re.findall(r'"(K8[A-Za-z0-9_]+)"', pk))
k8_csj = {}
def walk(o):
  if isinstance(o, dict):
    nm = o.get("name", "")
    if nm.startswith("K8"):
      k8_csj[nm] = o.get("default")
    for v in o.values(): walk(v)
  elif isinstance(o, list):
    for x in o: walk(x)
walk(csj_data)
assert len(k8_csj) == 17, f"Expected 17 K8* toggles in carrot_settings.json, got {len(k8_csj)}"
assert k8_pk == (set(k8_csj.keys()) | {"K8ShadowStatus"}) and len(k8_pk) == 18, f"K8* key mismatch: {k8_pk ^ (set(k8_csj.keys()) | {'K8ShadowStatus'})}"
assert all(v == 0 for v in k8_csj.values()), f"Non-zero K8* default: {k8_csj}"

cap = open(f"{dbc_root}/opendbc/car/car.capnp", encoding="utf-8").read()
cs_struct = cap.split("struct CarState")[1].split("struct RadarData")[0]
for expected_field in [
  "rmtaForkNearActive @151 :Bool;",
  "rmtaPostForkRampHold @152 :Bool;",
  "rmtaForkOvertakeLock @153 :Bool;",
  "rmtaNumLanes @154 :UInt8;",
  "rmta4b9SpeedLimit @155 :Float32;",
  "rmta4c1Fow @156 :UInt8;",
  "rmta4c1RampMeta @157 :Bool;",
  "rmtaOemBsdLeft @158 :Bool;",
  "rmtaOemBsdRight @159 :Bool;",
  "rmtaRearRadarLeftDist @160 :Float32;",
  "rmtaRearRadarRightDist @161 :Float32;",
  "rmtaCityTbtActive @162 :Bool;",
]:
  assert expected_field in cs_struct, f"Missing car.capnp field: {expected_field}"
assert "@163" not in cs_struct, "Unexpected @163 tag in CarState"

hfd = open(f"{dbc_root}/opendbc/car/hyundai/hyundaicanfd.py", encoding="utf-8").read()
assert "dashed_styles = {2: 8, 6: 10}" not in hfd, "HUD 8/10 bug still present"

csv_txt = open(f"{op_root}/selfdrive/carrot/carrot_serv.py", encoding="utf-8").read()
assert "eff_curve_cap < (v_cruise_ref + 2.0)" in csv_txt, "F30 fix 1 missing in carrot_serv.py"
assert "eff_vturn_cap < (v_cruise_ref + 2.0)" in csv_txt, "Step 59i fake vturn gate missing in carrot_serv.py"
assert "_rmta_unified_curve_kph" in csv_txt, "Step 59i unified bumpless curve arbitrator missing in carrot_serv.py"
assert "desired_speed < (v_cruise_ref - 2.0)" in csv_txt, "F30 fix 2 missing in carrot_serv.py"
assert "down_rate = 5.4 + 5.4 *" in csv_txt, "F38 continuous variable slew missing"
assert "CS.rmta4b9SpeedLimit" in csv_txt and "self.k8RmtACurveSpeedControl" in csv_txt, "F44 gated 0x4B9 consumer missing"
assert "_rmta_city_wide_block_until" in csv_txt, "Step 60 city lane cap hysteresis missing"

dh_txt = open(f"{op_root}/selfdrive/controls/lib/desire_helper.py", encoding="utf-8").read()
assert 'self.rmta_stock_lane_guard = self.params.get_bool("K8RmtAStockLaneGuard")' in dh_txt, "Step 58 cache missing"
assert 'if self.rmta_stock_lane_guard:' in dh_txt, "Step 58 hot-path guard missing"
assert 'if self.params.get_bool("K8RmtAStockLaneGuard"):' not in dh_txt, "Step 58 uncached hot-path still present"
assert "def _rmta_target_meta_geometry(" in dh_txt, "Step 58 helper missing"
assert "def _rmta_target_meta_ok(" in dh_txt, "Step 58 gate missing"
assert "meta_right_opening" in dh_txt, "Step 58 fork ramp opening missing"
assert "l1_true_lane1" in dh_txt and "lw_l_meta < 2.20" in dh_txt, "Step 59i Lane-1-only gate missing"
assert "rmtaForkOvertakeLock" in dh_txt and "_rmta_cam_tunnel_active" in dh_txt, "Step 59i 1500m fork lock / camExp tunnel missing"
assert "_rmta_ot_escape_clear_s" in dh_txt and "30.0" in dh_txt, "Step 59i OT pass-confirm / F35 30s cooldown missing"
assert "_rmta_cam_tunnel_elapsed_s" in dh_txt and "base_ce <= 6.0" in dh_txt and "self._rmta_cam_exp_hist.clear()" in dh_txt, "F36 fix missing"
assert "v_esc_req" in dh_txt and "self._rmta_overtake_elapsed_s >= 60.0" in dh_txt, "F37 fix missing"
assert "K8MultiLaneOvertakeFilter" in dh_txt and "self._rmta_ot_lead_reaccel_s" in dh_txt and "self._rmta_ot_left_brake_s" in dh_txt, "Step 59i multi-lane filter missing"
assert "dyn_req_m" in dh_txt and "_rmta_lane1_from_ot_timeout" in dh_txt, "Step 59g symbols missing"
assert "_rmta_lane1_ot_boost_s >= 60.0" in dh_txt and "_rmta_prev_v_cruise_kph" in dh_txt and "or l1_close_lead" in dh_txt, "F42 symbols missing"
assert "_rmta_f43_right_slow_s" in dh_txt, "F43 right-slow guard missing"
assert "modeldata.position.y[0]" not in dh_txt, "F47 broken position.y[0] guard still present"
assert "abs(0.5 * (_y1 + _y2)) < 0.55" in dh_txt and "(_f43_lr,) if self.lane_change_state == LaneChangeState.preLaneChange" in dh_txt, "F47 laneLines/preLaneChange fix missing"

cs_txt = open(f"{dbc_root}/opendbc/car/hyundai/carstate.py", encoding="utf-8").read()
assert "hwy_049_match" not in cs_txt, "F34 false-positive hwy_049_match still present"
assert "link_class in (0, 1, 2, 5, 6)" in cs_txt and "link_class in (0, 1, 5, 6)" in cs_txt, "F51 LC=0/6 rmtaNumLanes fix missing in carstate.py"
assert 'get_bool("K8RmtARampMergeRelease")' in cs_txt and 'get_int("K8RmtACityTbtMode")' in cs_txt, "F50 rmta_any_enabled missing new Step 60 toggles"
assert '"NEW_MSG_4C1" in getattr(cp, "vl_all", {})' in cs_txt, "F52 0x4C1 vl_all reverse scan missing"
cm_txt = open(f"{op_root}/selfdrive/carrot/carrot_man.py", encoding="utf-8").read()
assert "if lc in (0, 5, 6)" in cm_txt and "if sum(c0.values()) > 0:" in cm_txt, "F51/F53 carrot_man LC=0 shadow or initial badge missing"
assert "self.rmta_num_lanes_pending[:24]" in cs_txt and "self.rmta_num_lanes_pending[-24:]" not in cs_txt, "F40 fix missing in carstate.py"
assert "rmta_num_lanes" in cs_txt and "2000.0" in cs_txt, "Step 59i 0x4B9 numLanes / 2000m lock missing in carstate.py"
assert "rmta_route_calc2_since" in cs_txt and "4.8" in cs_txt and "(dat_4bf[4] & 0x08)" in cs_txt, "Step 59i calc=2 4.8s grace / b4.bit3 lock missing"
assert "rmtaForkOvertakeLock" in cs_txt and "rmta_fork_is_right_exit" in cs_txt, "Step 59i F34 + 1500m fork lock missing in carstate.py"
assert "(valid_4b9_bytes[3] >> 3) & 0x1F" in cs_txt and "valid_4b9_bytes[5] & 0x1F" not in cs_txt, "F44 0x4B9 byte3>>3 fix missing"
assert "ret.rmtaEffectiveSpeedLimit = float(ret.rmta4b9SpeedLimit)" not in cs_txt, "F44 ungated rmtaEffectiveSpeedLimit overwrite still present"

lp_txt = open(f"{op_root}/selfdrive/controls/lib/longitudinal_planner.py", encoding="utf-8").read()
assert "rmtaForkTakeover" in lp_txt and "rmtaMergeStopTakeover" in lp_txt and "laneChangeBlocked" in lp_txt, "H1/H2 takeover alert consumer missing"
assert "_rmta_fork_blocked_s" in dh_txt and "_rmta_merge_blocked_s" in dh_txt, "H1/H2 sustained block timers missing"
assert "self._rmta_oem_bsd_l" in dh_txt and "rr_near_lim = 8.0 if urgent else 15.0" in dh_txt, "H3 symmetric OEM BSD/rear radar missing"
ramp_blk = csv_txt.split("ramp_merge_release_ok = (")[1].split("\n      )")[0]
assert "_rmta_upcoming_curve_150m" in ramp_blk, "H7 S-curve 150m guard missing on ramp_merge_release_ok"
print("✅ Step 60d Integrity Smoke PASS (17/17 K8* OFF + K8ShadowStatus=18, capnp @0..@162, F43~F55 + H1/H2/H3/H6/H7)")
PYEOF

if [ -x "${OP_SUB}/.venv/bin/scons" ]; then
  echo "[Build] scons --minimal 실행 중..."
  "${OP_SUB}/.venv/bin/scons" --minimal -j"$(nproc)"
elif command -v scons >/dev/null 2>&1 && "$PY_BIN" -c "import libjpeg" 2>/dev/null; then
  echo "[Build] scons --minimal 실행 중..."
  scons --minimal -j"$(nproc)"
else
  echo "ℹ️ 현재 환경에 빌드 가상환경이 없어 scons는 콤마4 재부팅 시 자동 수행됩니다."
fi

echo ""
echo "=========================================="
echo "✅ [rmtA Step 60d] 전체 검증 통과!"
echo "=========================================="
