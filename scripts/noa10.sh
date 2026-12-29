#!/usr/bin/env bash
set -euo pipefail
cd /data/openpilot
PYTHONPATH=/data/openpilot:/data/openpilot/openpilot:/data/openpilot/opendbc_repo \
  python3 -m openpilot.selfdrive.carrot.noa_bridge --duration-min 10
