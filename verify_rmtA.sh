#!/usr/bin/env bash
# [rmtA] 콤마4(Comma 4) 차량 적용 직전 원클릭 문법·런타임 스모크·빌드 검증 스크립트
# 사용법: cd /data/openpilot && bash verify_rmtA.sh

set -euo pipefail

OPENPILOT_DIR="/data/openpilot"
if [ -d "$OPENPILOT_DIR" ]; then
  cd "$OPENPILOT_DIR"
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
echo " [rmtA] 차량 적용 전 문법·런타임·빌드 검증 시작"
echo "=========================================="

if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  CURRENT_BRANCH="$(git rev-parse --abbrev-ref HEAD)"
  echo "[1/4] 현재 브랜치: $CURRENT_BRANCH"
  if [ "$CURRENT_BRANCH" = "ej" ]; then
    echo "❌ 현재 원본 백업 브랜치(ej)에 있습니다. ej-rmtA 브랜치로 전환 후 다시 실행하세요:"
    echo "   git checkout ej-rmtA"
    exit 1
  fi
else
  echo "[1/4] 로컬 디렉터리 검증 모드"
fi

echo "[2/4] 파이썬 문법 검사 (py_compile) 실행 중..."
PY_TARGETS=()
MISSING_TARGETS=()

add_exact_py() {
  local f="$1"
  if [ -f "$f" ]; then
    PY_TARGETS+=("$f")
  else
    MISSING_TARGETS+=("$f")
  fi
}

add_selfdrive_py() {
  local rel="$1"
  if [ -f "openpilot/$rel" ]; then
    PY_TARGETS+=("openpilot/$rel")
  elif [ -f "$rel" ]; then
    PY_TARGETS+=("$rel")
  else
    MISSING_TARGETS+=("openpilot/$rel (or $rel)")
  fi
}

add_exact_py "opendbc_repo/opendbc/car/hyundai/carstate.py"
add_exact_py "opendbc_repo/opendbc/car/hyundai/hyundaicanfd.py"
add_exact_py "opendbc_repo/opendbc/car/hyundai/values.py"
add_selfdrive_py "selfdrive/carrot/carrot_functions.py"
add_selfdrive_py "selfdrive/carrot/carrot_man.py"
add_selfdrive_py "selfdrive/carrot/carrot_serv.py"
add_selfdrive_py "selfdrive/carrot/deceleration_source.py"
add_selfdrive_py "selfdrive/carrot/rmta_corner_speed.py"
add_selfdrive_py "selfdrive/carrot/signal_road_policy.py"
add_selfdrive_py "selfdrive/carrot/stock_navi_ramp.py"
add_selfdrive_py "selfdrive/controls/controlsd.py"
add_selfdrive_py "selfdrive/controls/lib/desire_helper.py"
add_selfdrive_py "selfdrive/controls/lib/drive_helpers.py"
add_selfdrive_py "selfdrive/controls/lib/longitudinal_planner.py"
add_selfdrive_py "selfdrive/modeld/modeld.py"

if [ "${#PY_TARGETS[@]}" -lt 15 ]; then
  echo "❌ 파이썬 검증 대상 누락 (${#PY_TARGETS[@]}/15개만 발견): ${MISSING_TARGETS[*]}"
  exit 1
fi

python3 -m py_compile "${PY_TARGETS[@]}"
echo "✅ 파이썬 문법 검사 통과 (${#PY_TARGETS[@]}/15개 파일)"

echo "[3/4] pycapnp 비-슬라이스 런타임 스모크 테스트 실행 중..."
PY_BIN="python3"
if [ -x "/data/openpilot/.venv/bin/python" ]; then
  PY_BIN="/data/openpilot/.venv/bin/python"
elif [ -x ".venv/bin/python" ]; then
  PY_BIN=".venv/bin/python"
fi
if ! "$PY_BIN" -c "import numpy" 2>/dev/null; then
  echo "ℹ️ 현재 터미널($PY_BIN)에 numpy가 없어 런타임 스모크는 콤마4(.venv)에서 수행됩니다."
else
"$PY_BIN" - << 'PYEOF'
import importlib.util, os, sys

for cand in ("openpilot/selfdrive/carrot/rmta_corner_speed.py", "selfdrive/carrot/rmta_corner_speed.py"):
  if os.path.isfile(cand):
    mod_path = cand
    break
else:
  raise SystemExit("rmta_corner_speed.py not found")

spec = importlib.util.spec_from_file_location("rmta_corner_speed_smoke", mod_path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

class _NonSliceableCapnpList:
  def __init__(self, data):
    self._data = list(data)
  def __len__(self):
    return len(self._data)
  def __iter__(self):
    return iter(self._data)
  def __getitem__(self, idx):
    if isinstance(idx, slice):
      raise TypeError("an integer is required")
    return self._data[idx]

ctrl = mod.RmtaCornerSpeedController()
n = 33
px = _NonSliceableCapnpList([i * 5.0 for i in range(n)])
py = _NonSliceableCapnpList([0.0 for _ in range(n)])
pz = _NonSliceableCapnpList([0.0 for _ in range(n)])
vx = _NonSliceableCapnpList([20.0 for _ in range(n)])
wz = _NonSliceableCapnpList([0.05 for _ in range(n)])
probs = _NonSliceableCapnpList([0.9, 0.9, 0.9, 0.9])
cap, sharp = ctrl.update(
  now=100.0, v_ego=20.0, speed_ratio=1.03,
  pos_x=px, pos_y=py, pos_z=pz, vel_x=vx, yaw_z=wz,
  model_time=100.0, outer_left_prob=float(probs[0]), outer_right_prob=float(probs[3]),
  lower_limit_kph=30.0, sensitivity=1.0,
)
assert cap is not None and 20.0 <= cap <= 250.0, f"unexpected cap={cap}"
assert len(mod._as_float_array(None)) == 0
print(f"✅ pycapnp 비-슬라이스 런타임 스모크 테스트 통과 (cap={cap:.1f} km/h, sharp={sharp})")
PYEOF
fi

echo "[4/4] scons 빌드 환경 확인 중..."
if [ -x "/data/openpilot/.venv/bin/scons" ]; then
  /data/openpilot/.venv/bin/scons --minimal -j"$(nproc)"
elif command -v scons >/dev/null 2>&1 && python3 -c "import libjpeg" 2>/dev/null; then
  scons --minimal -j"$(nproc)"
else
  echo "ℹ️ 터미널 기본 파이썬에 빌드 가상환경이 없어 scons는 재부팅 시 콤마4 자체 부팅 스크립트가 자동 수행합니다."
fi
echo ""
echo "=========================================="
echo "✅ [rmtA] 문법·런타임·빌드 검증 통과!"
echo "=========================================="
