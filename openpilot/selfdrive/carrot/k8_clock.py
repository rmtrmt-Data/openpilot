# k8:100hz
"""Clock-domain helper converting Linux CLOCK_BOOTTIME ns stamps to CLOCK_MONOTONIC seconds.

On Comma 4 (Linux), C++ pandad stamps `can.logMonoTime` with `CLOCK_BOOTTIME`
(`nanos_since_boot()`), which flows via `CANParser.ts_nanos` into
`carState.vehicleGps.sampleMonoTime` and `carState.laneLineInfoMonoTime`.
Python consumers (`carrot_serv.py`, `desire_helper.py`, `desire_lib/*`) compare
those fields against `time.monotonic()` (`CLOCK_MONOTONIC`). After AGNOS deep
sleep, `CLOCK_BOOTTIME` advances ahead of `CLOCK_MONOTONIC` by hours, causing
freshness checks (`0 <= now - stamp < timeout`) to reject every live K8 CAN GPS
and lane-line packet.

Callers that already compare against `CLOCK_BOOTTIME` (e.g., `overtake_v2.py`)
must NOT be shifted at the producer; instead, each `time.monotonic()` consumer
converts through `boottime_ns_to_monotonic_s()`.
"""
from __future__ import annotations

import math
import time

_CLOCK_BOOTTIME = getattr(time, "CLOCK_BOOTTIME", None)
_CLOCK_MONOTONIC = getattr(time, "CLOCK_MONOTONIC", None)
_CLOCK_GETTIME = getattr(time, "clock_gettime", None)
_SYNTHETIC_CLOCK_TOL_S = 1.0


def _read_boot_mono_pair() -> tuple[float, float] | None:
  """Return (CLOCK_BOOTTIME_s, CLOCK_MONOTONIC_s) bracketed to minimize preemption skew."""
  if _CLOCK_BOOTTIME is None or _CLOCK_MONOTONIC is None or _CLOCK_GETTIME is None:
    return None
  m1 = _CLOCK_GETTIME(_CLOCK_MONOTONIC)
  bt = _CLOCK_GETTIME(_CLOCK_BOOTTIME)
  m2 = _CLOCK_GETTIME(_CLOCK_MONOTONIC)
  return bt, 0.5 * (m1 + m2)


def boottime_ns_to_monotonic_s(stamp_ns, now_mono_s: float) -> float:
  """Convert a CLOCK_BOOTTIME nanosecond timestamp to CLOCK_MONOTONIC seconds.

  Fail-closed: returns 0.0 for None, bool, non-finite, non-positive, or
  underflowing inputs so downstream `stamp > 0 and 0 <= now - stamp < ttl`
  guards reject invalid/stale samples.

  Unit-test safety: if `CLOCK_BOOTTIME` is unavailable (e.g., Windows) or
  `now_mono_s` deviates from real `CLOCK_MONOTONIC` by > 1.0 s (synthetic
  monkeypatched test clock), returns `stamp_ns * 1e-9` unshifted.
  """
  if stamp_ns is None or isinstance(stamp_ns, bool):
    return 0.0
  try:
    stamp_s = float(stamp_ns) / 1e9
    now_s = float(now_mono_s)
  except (TypeError, ValueError, OverflowError):
    return 0.0
  if not (math.isfinite(stamp_s) and stamp_s > 0.0 and math.isfinite(now_s)):
    return 0.0

  pair = _read_boot_mono_pair()
  if pair is None:
    return stamp_s
  real_boot, real_mono = pair
  if not (math.isfinite(real_boot) and math.isfinite(real_mono)):
    return stamp_s
  if abs(now_s - real_mono) > _SYNTHETIC_CLOCK_TOL_S:
    return stamp_s

  boot_offset = real_boot - real_mono
  if boot_offset <= 0.0:
    return stamp_s

  converted = stamp_s - boot_offset
  if not math.isfinite(converted) or converted <= 0.0:
    return 0.0
  return converted
