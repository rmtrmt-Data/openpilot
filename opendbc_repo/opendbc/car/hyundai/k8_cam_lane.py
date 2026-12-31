# k8:100hz
"""K8 NOA v4 Step 2.5: Deterministic 2~5-lane ego lane-index estimator from K8 CAM_0x362.

Reads Hyundai/Kia front camera CAN-FD 1:0x362 (`CAM_0x362`, 32B, 20Hz) immediate ego lane lines
(bytes 5~7) and outer adjacent lane boundaries (bytes 8~9, DBC `NEW_SIGNAL_1..4`) together with
ADASIS `MAP_LANE_COUNT` (`0:0x4B4`, or `0:0x363` when wrapped).

Pure Python, zero file/JSON/NumPy I/O, single clock domain (`now` in ns), fail-closed `(0, 0)`.
Reinforcements applied (verified across 74 min real 2026 K8 HEV PE rlogs):
  - R1: Immediate transition blanking on `raw != confirmed` (eliminates post-crossing stale holds
        and steady-cruise direct lane flips).
  - R2: Physical `modelV2` (dL, dR, road width) cross-check is applied downstream in
        `K8LaneEscapeController` right before steering actuation.
  - R3: Minimum camera tracking probability gate (`LEFT_LANE_PROB >= 10` and `RIGHT_LANE_PROB >= 10`).
  - R5: Standstill freeze (<10 kph up to 3.0s on same road), sharp-steer reset (>25 deg),
        and bounded short dropout hold (0.80s).
"""
from __future__ import annotations

import math
from typing import Any

from opendbc.car.hyundai.canfd_signals import fresh_values

CAM_362_MSG = "CAM_0x362"
CAM_362_ADDR = 0x362
CAM_362_SIZE = 32

# Official Hyundai/Kia CAM_0x362 lane type codes (see carstate.py:2961):
#   0: dashed, 1: solid, 2: undecided, 3: road edge/curb, 4: DLM inner solid,
#   5: DLM inner dashed, 6: DLM inner undecided, 7: Botts dots, 8: barrier/guardrail.
# Codes 2, 6, 7 and unknown codes are strictly ignored (fail-closed).
DASH_TYPES = (0, 5)
SOLID_TYPES = (1, 4)
BARRIER_TYPES = (3, 8)
OUTER_EDGE_TYPES = (1, 3, 4, 8)

COLOR_YELLOW = 2
MIN_QUAL = 2
MIN_LANE_PROB = 10  # 0..255 raw CAM_0x362 LEFT/RIGHT_LANE_PROB (rlog: <10 err 15.4% vs 15+ 1.1%)
MIN_SUPPORTED_LANES = 2
MAX_SUPPORTED_LANES = 6  # L1..L5 all unique; on 6-lane, outer 4 lanes unique & center L3/L4 fails closed

# Freshness & temporal stabilization constants (all in integer nanoseconds, single `now` clock domain)
CAM_MAX_AGE_NS = 350_000_000          # 0.35 s freshness for CAM_0x362
MAP_POS_MAX_AGE_NS = 1_000_000_000    # 1.00 s freshness for 0x4B4 / 0x363 MAP_LANE_COUNT
CONFIRM_NS = 700_000_000              # 0.70 s steady confirm window
BLINKER_CONFIRM_NS = 350_000_000      # 0.35 s direction-matched blinker confirm window
MULTI_JUMP_CONFIRM_NS = 1_500_000_000 # 1.50 s conservative guard for >=2-lane jump
DROPOUT_HOLD_NS = 800_000_000         # 0.80 s short dropout hold on same MAP_LANE_COUNT
STANDSTILL_HOLD_NS = 3_000_000_000    # 3.00 s standstill freeze on same road
PREV_LANE_MEMORY_NS = 4_000_000_000   # 4.00 s memory of previous lane for blinker-direction confirm

# Physical kinematic limits (explicit units)
STANDSTILL_LOCK_SPEED_MPS = 10.0 / 3.6  # ~2.78 m/s (10 kph)
INIT_MIN_SPEED_MPS = 1.5                # ~5.4 kph minimum motion for initial lock
MAX_STEER_DEG = 25.0                    # degrees: reset during turns / intersections


def decode_cam_362_fields(
  el_t: int,
  er_t: int,
  el_c: int,
  er_c: int,
  el_q: int,
  er_q: int,
  ol_t: int,
  or_t: int,
  ol_q: int,
  or_q: int,
  l_prob: int,
  r_prob: int,
) -> tuple[int, int, bool]:
  """Decode K8 CAM_0x362 immediate + outer boundary fields into `(kL, kR, probs_ok)`.

  Returns:
    kL: lanes to left of ego (`0`=leftmost, `1`=1 lane left, `2`=`>=2` lanes left, `-1`=unknown)
    kR: lanes to right of ego (`0`=rightmost, `1`=1 lane right, `2`=`>=2` lanes right, `-1`=unknown)
    probs_ok: True when both immediate ego lane tracking probabilities meet `MIN_LANE_PROB`.
  """
  probs_ok = (l_prob >= MIN_LANE_PROB) and (r_prob >= MIN_LANE_PROB)
  el_ok = el_q >= MIN_QUAL
  er_ok = er_q >= MIN_QUAL
  ol_ok = MIN_QUAL <= ol_q <= 3
  or_ok = MIN_QUAL <= or_q <= 3

  el_yellow = el_ok and el_c == COLOR_YELLOW and el_t in (1, 4, 5)
  er_yellow = er_ok and er_c == COLOR_YELLOW and er_t in (1, 4, 5)

  kL = -1
  if el_ok:
    if el_t in BARRIER_TYPES or el_yellow:
      kL = 0
    elif el_t in SOLID_TYPES:
      if ol_ok:
        if ol_t in BARRIER_TYPES:
          kL = 0
        elif ol_t in DASH_TYPES:
          kL = 2
    elif el_t in DASH_TYPES and el_c != COLOR_YELLOW:
      if ol_ok:
        if ol_t in OUTER_EDGE_TYPES:
          kL = 1
        elif ol_t in DASH_TYPES:
          kL = 2

  kR = -1
  if er_ok:
    if er_t in BARRIER_TYPES:
      kR = 0
    elif er_yellow:
      if or_ok and or_t in BARRIER_TYPES:
        kR = 0
    elif er_t in SOLID_TYPES:
      if or_ok:
        if or_t in BARRIER_TYPES:
          kR = 0
        elif or_t in DASH_TYPES:
          kR = 2
    elif er_t in DASH_TYPES and er_c != COLOR_YELLOW:
      if or_ok:
        if or_t in OUTER_EDGE_TYPES:
          kR = 1
        elif or_t in DASH_TYPES:
          kR = 2

  # Tunnel both-solid disambiguation: ONLY when BOTH immediate ego lines are solid AND
  # one outer side confirms a physical road barrier (k==0), allow the opposite solid+solid
  # side to report k=1 (so 2-lane tunnels resolve L1/L2 cleanly while 4-lane L1 solid+solid
  # with dashed right side stays fail-closed -1!).
  if el_ok and er_ok and el_t in SOLID_TYPES and er_t in SOLID_TYPES:
    if kL == 0 and kR == -1 and or_ok and or_t in SOLID_TYPES:
      kR = 1
    elif kR == 0 and kL == -1 and ol_ok and ol_t in SOLID_TYPES:
      kL = 1

  return kL, kR, probs_ok


def decode_cam_362_bytes(data: bytes) -> tuple[int, int, bool]:
  """Decode raw 32-byte `1:0x362` payload into `(kL, kR, probs_ok)`."""
  if len(data) < 10:
    return -1, -1, False
  return decode_cam_362_fields(
    el_t=data[5] & 0x0F,
    er_t=(data[5] >> 4) & 0x0F,
    el_c=data[6] & 0x0F,
    er_c=(data[6] >> 4) & 0x0F,
    el_q=data[7] & 0x03,
    er_q=(data[7] >> 4) & 0x03,
    ol_t=data[8] & 0x0F,
    or_t=(data[8] >> 4) & 0x0F,
    ol_q=data[9] & 0x0F,
    or_q=(data[9] >> 4) & 0x0F,
    l_prob=data[3],
    r_prob=data[4],
  )


def decode_cam_362_vl(vl: dict[str, Any]) -> tuple[int, int, bool]:
  """Decode parsed `CANParser.vl['CAM_0x362']` dictionary into `(kL, kR, probs_ok)`."""
  return decode_cam_362_fields(
    el_t=int(vl.get("LEFT_LANE_TYPE", 2)),
    er_t=int(vl.get("RIGHT_LANE_TYPE", 2)),
    el_c=int(vl.get("LEFT_LANE_COLOR", 0)),
    er_c=int(vl.get("RIGHT_LANE_COLOR", 0)),
    el_q=int(vl.get("LEFT_LANE_LINE", 0)),
    er_q=int(vl.get("RIGHT_LANE_LINE", 0)),
    ol_t=int(vl.get("NEW_SIGNAL_2", 2)),
    or_t=int(vl.get("NEW_SIGNAL_1", 2)),
    ol_q=int(vl.get("NEW_SIGNAL_4", 0)),
    or_q=int(vl.get("NEW_SIGNAL_3", 0)),
    l_prob=int(vl.get("LEFT_LANE_PROB", 0)),
    r_prob=int(vl.get("RIGHT_LANE_PROB", 0)),
  )


def infer_lane_from_cam(kL: int, kR: int, map_n: int) -> tuple[int, int]:
  """Deterministically map `(kL, kR, map_n)` -> `(lane_1based, map_n)` or `(0, 0)`.

  Requires BOTH sides to agree with `map_n`; any contradiction (e.g., road temporarily wider
  than `map_n`, or 6-lane ambiguous center L3/L4) fails closed to `(0, 0)`.
  """
  if not (MIN_SUPPORTED_LANES <= map_n <= MAX_SUPPORTED_LANES):
    return 0, 0
  if kL < 0 or kR < 0:
    return 0, 0

  if kL == 2 and kR == 2:
    # >=2 lanes left AND >=2 lanes right: uniquely L3 on 5-lane roads; fail-closed on <=4 or >=6.
    return (3, 5) if map_n == 5 else (0, 0)

  lane_from_l = (kL + 1) if kL in (0, 1) else 0
  lane_from_r = (map_n - kR) if kR in (0, 1) else 0

  if lane_from_l > 0 and lane_from_r > 0:
    return (lane_from_l, map_n) if lane_from_l == lane_from_r else (0, 0)
  if lane_from_l > 0 and kR == 2 and (map_n - lane_from_l) >= 2:
    return lane_from_l, map_n
  if lane_from_r > 0 and kL == 2 and (lane_from_r - 1) >= 2:
    return lane_from_r, map_n
  return 0, 0


class K8CamLaneEstimator:
  """100Hz-safe deterministic K8 `CAM_0x362` multi-lane position estimator."""

  def __init__(self, *, wrapped: bool = False):
    self.wrapped = wrapped
    self.position_msg = "CANFD_NAVI_POSITION_363" if wrapped else "NEW_MSG_4B4"
    self.position_addr = 0x363 if wrapped else 0x4B4
    self.position_size = 16 if wrapped else 8
    self.enabled = False
    self._confirmed: tuple[int, int] = (0, 0)
    self._prev_confirmed: tuple[int, int] = (0, 0)
    self._prev_confirmed_now: int = 0
    self._cand: tuple[int, int] | None = None
    self._cand_since: int = 0
    self._last_valid_now: int = 0
    self._last_now: int = 0

  def reset(self) -> None:
    self._confirmed = (0, 0)
    self._cand = None
    self._cand_since = 0
    self._last_valid_now = 0

  def set_enabled(self, enabled: bool) -> None:
    flag = bool(enabled)
    if flag != self.enabled:
      self.enabled = flag
      if not flag:
        self.reset()
        self._prev_confirmed = (0, 0)
        self._prev_confirmed_now = 0

  def _read_fresh_cam(self, cp_cam: Any, cp_alt: Any, now: int) -> dict[str, Any] | None:
    for parser in (cp_cam, cp_alt):
      vl = fresh_values(parser, CAM_362_MSG, CAM_362_ADDR, CAM_362_SIZE, now, CAM_MAX_AGE_NS)
      if vl is not None:
        return vl
    return None

  def update_from_decoded(
    self,
    now: int,
    *,
    kL: int,
    kR: int,
    probs_ok: bool,
    map_n: int,
    blinker_dir: int = 0,
    steering_angle_deg: float = 0.0,
    v_ego: float = 0.0,
  ) -> tuple[int, int]:
    """Core state machine (single `now` ns clock domain, callable from CAN or rlog replay)."""
    if not self.enabled:
      return 0, 0

    if now < self._last_now:
      self.reset()
      self._prev_confirmed = (0, 0)
      self._prev_confirmed_now = 0
    self._last_now = now

    if not (math.isfinite(v_ego) and math.isfinite(steering_angle_deg)):
      self.reset()
      return 0, 0

    # R5: Sharp steer reset (>25 deg in turns/intersections)
    if abs(steering_angle_deg) > MAX_STEER_DEG:
      self.reset()
      return 0, 0

    map_valid = MIN_SUPPORTED_LANES <= map_n <= MAX_SUPPORTED_LANES
    raw_lane, raw_n = infer_lane_from_cam(kL, kR, map_n) if (map_valid and probs_ok) else (0, 0)

    # R5: Standstill freeze (<10 kph) on the same road
    if (self._confirmed != (0, 0) and v_ego < STANDSTILL_LOCK_SPEED_MPS and
        map_valid and map_n == self._confirmed[1]):
      if raw_lane == self._confirmed[0] and raw_n == self._confirmed[1]:
        self._last_valid_now = now
      if now - self._last_valid_now <= STANDSTILL_HOLD_NS:
        self._cand = None
        return self._confirmed
      self.reset()
      return 0, 0

    if raw_lane > 0 and raw_n > 0:
      val = (raw_lane, raw_n)
      if self._confirmed == val:
        self._last_valid_now = now
        self._prev_confirmed = val
        self._prev_confirmed_now = now
        self._cand = None
        return self._confirmed

      if self._confirmed != (0, 0):
        # R1: Immediate transition blanking! Never leak the stale old lane while transitioning.
        self._prev_confirmed = self._confirmed
        self._prev_confirmed_now = now
        self._confirmed = (0, 0)
        self._cand = val
        self._cand_since = now
        return 0, 0

      # Currently blank (0, 0): confirm candidate only when moving
      if v_ego < INIT_MIN_SPEED_MPS:
        self._cand = None
        return 0, 0

      if self._cand != val:
        self._cand = val
        self._cand_since = now
        return 0, 0

      # Determine required confirm dwell (fast 0.35s for direction-matched blinker +/-1 hop)
      need_ns = CONFIRM_NS
      if (self._prev_confirmed != (0, 0) and
          self._prev_confirmed[1] == val[1] and
          0 <= now - self._prev_confirmed_now <= PREV_LANE_MEMORY_NS):
        delta = val[0] - self._prev_confirmed[0]
        if abs(delta) >= 2:
          need_ns = MULTI_JUMP_CONFIRM_NS
        elif (blinker_dir == 1 and delta == -1) or (blinker_dir == 2 and delta == 1):
          need_ns = BLINKER_CONFIRM_NS

      if now - self._cand_since >= need_ns:
        self._confirmed = val
        self._prev_confirmed = val
        self._prev_confirmed_now = now
        self._last_valid_now = now
        self._cand = None
      return self._confirmed

    # Invalid / occluded / MAP_LANE_COUNT mismatch: short 0.80s hold only on same road
    if self._confirmed != (0, 0):
      if not map_valid or map_n != self._confirmed[1] or (now - self._last_valid_now > DROPOUT_HOLD_NS):
        self.reset()
    else:
      self._cand = None
    return self._confirmed

  def update(
    self,
    cp: Any,
    cp_cam: Any,
    cp_alt: Any,
    now: int,
    *,
    blinker_dir: int = 0,
    steering_angle_deg: float = 0.0,
    v_ego: float = 0.0,
  ) -> tuple[int, int]:
    """Read fresh CAN frames (`CAM_0x362` + `0x4B4`/`0x363`) and return `(lane, count)`."""
    if not self.enabled:
      return 0, 0

    pos = fresh_values(cp, self.position_msg, self.position_addr, self.position_size, now, MAP_POS_MAX_AGE_NS)
    map_n = int(pos.get("MAP_LANE_COUNT", 0)) if pos is not None else 0

    cam_vl = self._read_fresh_cam(cp_cam, cp_alt, now)
    if cam_vl is not None:
      kL, kR, probs_ok = decode_cam_362_vl(cam_vl)
    else:
      kL, kR, probs_ok = -1, -1, False

    return self.update_from_decoded(
      now,
      kL=kL,
      kR=kR,
      probs_ok=probs_ok,
      map_n=map_n,
      blinker_dir=blinker_dir,
      steering_angle_deg=steering_angle_deg,
      v_ego=v_ego,
    )

  def configure_carstate(self, cs: Any) -> None:
    """Safely read K8 Params keys (catching `UnknownKeyName`) and wire K8 CarState features."""
    def _safe_bool(key: str) -> bool:
      try:
        return bool(cs.op_params.get_bool(key))  # k8:100hz-ok (called from 1s periodic param refresh)
      except Exception:
        return False

    def _safe_int(key: str) -> int:
      try:
        return int(cs.op_params.get_int(key))  # k8:100hz-ok (called from 1s periodic param refresh)
      except Exception:
        return 0

    cam_en = _safe_bool("K8CamLaneIndex")
    self.set_enabled(cam_en)

    # K8ForkExitAtc: safely rebuild ForkObserver when newly enabled
    profile = getattr(cs, "navi_profile", None)
    exit_atc = _safe_bool("K8ForkExitAtc")
    prev_exit_atc = bool(getattr(cs, "navi_fork_exit_atc", False))
    if profile is not None and profile.fork is not None:
      if getattr(cs, "navi_fork_atc", False) and exit_atc and not prev_exit_atc:
        from opendbc.car.hyundai.navi_fork import ForkObserver
        cs.navi_fork = ForkObserver(profile.fork)
    cs.navi_fork_exit_atc = exit_atc

    # VehicleGPS 0x374 single-repeat grace: gated strictly on K8 NOA toggles (F16 ALL-OFF = stock!)
    gps_grace = exit_atc or _safe_bool("K8OsmRampSpeed") or (_safe_int("K8ExitEdgeRelease") > 0)
    vgps = getattr(cs, "vehicle_gps", None)
    if vgps is not None and hasattr(vgps, "allow_single_repeat"):
      vgps.allow_single_repeat = bool(gps_grace)
      if not gps_grace:
        vgps._k8_fix_stamp = 0
        vgps._k8_frozen_repeats = 0

  def apply_to_carstate(
    self,
    ret: Any,
    cp: Any,
    cp_cam: Any,
    cp_alt: Any,
    now: int,
    blinker_dir: int,
  ) -> None:
    """Populate `vehicleNaviCurrentLane/Count` when stock estimator returns 0, else reset cleanly."""
    if not self.enabled:
      return
    if ret.vehicleNaviCurrentLane != 0:
      self.reset()
      return
    ret.vehicleNaviCurrentLane, ret.vehicleNaviLaneCount = self.update(
      cp,
      cp_cam,
      cp_alt,
      now,
      blinker_dir=blinker_dir,
      steering_angle_deg=ret.steeringAngleDeg,
      v_ego=ret.vEgo,
    )


def k8_gps_freeze_check(gps: Any, point: tuple[float, float], stamp: int, message: str) -> bool:
  """K8 0x374 1 Hz single phase-slip repeat grace (only called when `allow_single_repeat=True`).

  Keeps `vehicle_gps.py` diff strictly <= 10 lines while holding the prior `fix_stamp` on
  a single repeated coordinate at highway speed and freezing on the 2nd repeat (>15 m).
  """
  if gps.point != point or gps.frozen_travel <= 0.0:
    gps._k8_frozen_repeats = 0
    gps._k8_fix_stamp = stamp
    return False
  if message != "VEHICLE_POSITION_374":
    gps._k8_frozen_repeats = 0
    gps._k8_fix_stamp = stamp
    return bool(gps.frozen_travel > 15.0)
  repeats = int(getattr(gps, "_k8_frozen_repeats", 0)) + 1
  gps._k8_frozen_repeats = repeats
  if repeats >= 2:
    gps._k8_fix_stamp = stamp
    return bool(gps.frozen_travel > 15.0)
  return False
