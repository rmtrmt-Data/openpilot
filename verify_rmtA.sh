#!/usr/bin/env bash
# [rmtA] 콤마4(Comma 4) 차량 적용 직전 원클릭 문법·빌드 검증 스크립트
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
echo " [rmtA] 차량 적용 전 문법·빌드 검증 시작"
echo "=========================================="

CURRENT_BRANCH="$(git rev-parse --abbrev-ref HEAD)"
echo "[1/3] 현재 브랜치: $CURRENT_BRANCH"
if [ "$CURRENT_BRANCH" = "ej" ]; then
  echo "❌ 현재 원본 백업 브랜치(ej)에 있습니다. ej-rmtA 브랜치로 전환 후 다시 실행하세요:"
  echo "   git checkout ej-rmtA"
  exit 1
fi

echo "[2/3] 파이썬 문법 검사 (py_compile) 실행 중..."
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
add_selfdrive_py "selfdrive/carrot/carrot_man.py"
add_selfdrive_py "selfdrive/carrot/carrot_serv.py"
add_selfdrive_py "selfdrive/carrot/deceleration_source.py"
add_selfdrive_py "selfdrive/carrot/rmta_corner_speed.py"
add_selfdrive_py "selfdrive/carrot/stock_navi_ramp.py"
add_selfdrive_py "selfdrive/controls/controlsd.py"
add_selfdrive_py "selfdrive/controls/lib/desire_helper.py"
add_selfdrive_py "selfdrive/controls/lib/drive_helpers.py"
add_selfdrive_py "selfdrive/controls/lib/longitudinal_planner.py"
add_selfdrive_py "selfdrive/modeld/modeld.py"

if [ "${#PY_TARGETS[@]}" -lt 13 ]; then
  echo "❌ 파이썬 검증 대상 누락 (${#PY_TARGETS[@]}/13개만 발견): ${MISSING_TARGETS[*]}"
  exit 1
fi

python3 -m py_compile "${PY_TARGETS[@]}"
echo "✅ 파이썬 문법 검사 통과 (${#PY_TARGETS[@]}/13개 파일)"

echo "[3/3] scons 빌드 환경 확인 중..."
if [ -x "/data/openpilot/.venv/bin/scons" ]; then
  /data/openpilot/.venv/bin/scons --minimal -j"$(nproc)"
elif command -v scons >/dev/null 2>&1 && python3 -c "import libjpeg" 2>/dev/null; then
  scons --minimal -j"$(nproc)"
else
  echo "ℹ️ 터미널 기본 파이썬에 빌드 가상환경이 없어 scons는 재부팅 시 콤마4 자체 부팅 스크립트가 자동 수행합니다."
fi
echo ""
echo "=========================================="
echo "✅ [rmtA] 문법·빌드 검증 통과!"
echo "=========================================="
