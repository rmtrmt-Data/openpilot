#!/usr/bin/env bash
# [rmtA Step 58] 콤마4(Comma 4) 차량 적용 직전 원클릭 문법·정적 무결성·빌드 검증 스크립트
# 사용법: cd /data/openpilot && bash verify_rmtA.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ -d "/data/openpilot" ] && [ -d "/data/openpilot/opendbc_repo" ]; then
  cd "/data/openpilot"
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
echo " [rmtA Step 58] 차량 적용 전 검증 시작"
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
  OP_ROOT="openpilot"
else
  OP_ROOT="."
fi

PY_BIN="python3"
if [ -x "/data/openpilot/.venv/bin/python" ]; then
  PY_BIN="/data/openpilot/.venv/bin/python"
elif [ -x ".venv/bin/python" ]; then
  PY_BIN=".venv/bin/python"
fi

FILES=(
  "${DBC_ROOT}/opendbc/car/hyundai/carstate.py"
  "${DBC_ROOT}/opendbc/car/hyundai/hyundaicanfd.py"
  "${DBC_ROOT}/opendbc/car/hyundai/values.py"
  "${OP_ROOT}/selfdrive/carrot/carrot_functions.py"
  "${OP_ROOT}/selfdrive/carrot/carrot_man.py"
  "${OP_ROOT}/selfdrive/carrot/carrot_serv.py"
  "${OP_ROOT}/selfdrive/carrot/deceleration_source.py"
  "${OP_ROOT}/selfdrive/carrot/signal_road_policy.py"
  "${OP_ROOT}/selfdrive/carrot/stock_navi_ramp.py"
  "${OP_ROOT}/selfdrive/controls/controlsd.py"
  "${OP_ROOT}/selfdrive/controls/lib/desire_helper.py"
  "${OP_ROOT}/selfdrive/controls/lib/drive_helpers.py"
  "${OP_ROOT}/selfdrive/controls/lib/longitudinal_planner.py"
  "${OP_ROOT}/selfdrive/modeld/modeld.py"
)

echo "[2/3] 파이썬 문법 검사 (${#FILES[@]}개 파일)..."
for f in "${FILES[@]}"; do
  [ -f "$f" ] || { echo "❌ Missing file: $f"; exit 1; }
  "$PY_BIN" -m py_compile "$f"
done
echo "✅ py_compile ${#FILES[@]}/${#FILES[@]} PASS"

echo "[3/3] Step 58 정적·스키마·토글 무결성 스모크 검사..."
"$PY_BIN" - "$DBC_ROOT" "$OP_ROOT" << 'PYEOF'
import json, os, re, sys
dbc_root, op_root = sys.argv[1], sys.argv[2]

assert not os.path.exists(f"{op_root}/selfdrive/carrot/rmta_corner_speed.py"), "rmta_corner_speed.py must be removed (run: git rm -f openpilot/selfdrive/carrot/rmta_corner_speed.py)"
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
assert k8_pk == set(k8_csj.keys()) and len(k8_pk) == 12, f"K8* key mismatch: {k8_pk ^ set(k8_csj.keys())}"
assert all(v == 0 for v in k8_csj.values()), f"Non-zero K8* default: {k8_csj}"

cap = open(f"{dbc_root}/opendbc/car/car.capnp", encoding="utf-8").read()
assert "rmtaForkNearActive @151 :Bool;" in cap and "rmtaPostForkRampHold @152 :Bool;" in cap
assert "@153" not in cap.split("struct CarState")[1].split("struct RadarData")[0]

hfd = open(f"{dbc_root}/opendbc/car/hyundai/hyundaicanfd.py", encoding="utf-8").read()
assert "dashed_styles = {2: 8, 6: 10}" not in hfd, "HUD 8/10 bug still present"

csv_txt = open(f"{op_root}/selfdrive/carrot/carrot_serv.py", encoding="utf-8").read()
assert "eff_curve_cap < (v_cruise_ref + 2.0)" in csv_txt, "F30 fix 1 missing in carrot_serv.py"
assert "desired_speed < (v_cruise_ref - 2.0)" in csv_txt, "F30 fix 2 missing in carrot_serv.py"

dh_txt = open(f"{op_root}/selfdrive/controls/lib/desire_helper.py", encoding="utf-8").read()
assert 'self.rmta_stock_lane_guard = self.params.get_bool("K8RmtAStockLaneGuard")' in dh_txt, "Step 58 cache missing"
assert 'if self.rmta_stock_lane_guard:' in dh_txt, "Step 58 hot-path guard missing"
assert 'if self.params.get_bool("K8RmtAStockLaneGuard"):' not in dh_txt, "Step 58 uncached hot-path still present"

assert "def _rmta_target_meta_geometry(" in dh_txt, "Step 58 helper missing"
assert "def _rmta_target_meta_ok(" in dh_txt, "Step 58 gate missing"
assert "meta_right_opening" in dh_txt, "Step 58 fork ramp opening missing"
print("✅ Step 58 Integrity Smoke PASS (12/12 K8* OFF, contiguous capnp @152, zero dangling refs, HUD 1684bb8 + F30 + Step 57 cache + Step 58 meta laneWidth/roadEdge gate)")
PYEOF

if [ -x "/data/openpilot/.venv/bin/scons" ]; then
  echo "[Build] scons --minimal 실행 중..."
  /data/openpilot/.venv/bin/scons --minimal -j"$(nproc)"
elif command -v scons >/dev/null 2>&1 && "$PY_BIN" -c "import libjpeg" 2>/dev/null; then
  echo "[Build] scons --minimal 실행 중..."
  scons --minimal -j"$(nproc)"
else
  echo "ℹ️ 현재 환경에 빌드 가상환경이 없어 scons는 콤마4 재부팅 시 자동 수행됩니다."
fi
echo ""
echo "=========================================="
echo "✅ [rmtA Step 58] 전체 검증 통과!"
echo "=========================================="
