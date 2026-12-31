# k8:100hz
"""K8 NOA v4 Step 3 (Performance ③ + Audit Fix #4): Gentle -8 kph gap-yield regen decel.

When approaching a highway/motorway fork (250..1200 m) with Cruise ON (`long_active=True`),
if the car is not yet in the target outermost lane (target side line is white dashed `== 10`
AND `K8CamLaneIndex` does not confirm already outermost) and adjacent traffic blocks the
target side continuously for >= 2.0 s, ramps target speed smoothly down from physical `vEgo`
(`F25` bumpless, `F26` monotonic) by up to -8 kph (-2.0 kph/s, floor 46 kph, max 10 s hold,
+3.0 kph/s smooth release, 15 s cooldown) via `carrot_serv.py` `speed_n_sources` `min`.

Pure Python, zero file/JSON/NumPy/Params I/O, F16 ALL-OFF = 250.0 kph (zero intervention).
"""
from __future__ import annotations

import math
from typing import Any

from openpilot.selfdrive.carrot.k8_clock import boottime_ns_to_monotonic_s

SENTINEL_SPEED_KPH = 250.0
WHITE_DASHED = 10
LINE_STAMP_MAX_AGE_S = 0.35
LINE_FLICKER_GRACE_S = 0.25       # tolerate brief 1-4 frame camera flicker during ACTIVE before smooth release

# Physical thresholds & hysteresis (explicit units)
MIN_DIST_M = 250.0            # m: stop yielding inside 250m (too close to fork)
MAX_DIST_M = 1200.0           # m: start watching for blocked gap within 1.2 km
MIN_ENTRY_SPEED_KPH = 50.0    # kph: entry threshold
MIN_EXIT_SPEED_KPH = 46.0     # kph: exit threshold (4 kph hysteresis)
FLOOR_SPEED_KPH = 46.0        # kph: absolute minimum yield speed
YIELD_DELTA_KPH = 8.0         # kph: max gentle regen slowdown below entry speed
BLOCKED_HOLD_S = 2.0          # s: continuous target-side block required before yielding
RAMP_DOWN_KPH_S = 2.0         # kph/s: gentle regen decel ramp rate
RAMP_UP_KPH_S = 3.0           # kph/s: smooth release ramp rate
MAX_ACTIVE_S = 10.0           # s: hard cap on active yield duration
COOLDOWN_S = 15.0             # s: cooldown after release or abort
MAX_DT_S = 0.5                # s: dt clamp against pauses
SIDE_RADAR_BACK_M = -45.0     # m: rear adjacent radar block window
SIDE_RADAR_FRONT_M = 25.0     # m: front adjacent radar block window


def _side_radar_blocked(radar_state: Any, *, left: bool) -> bool:
  if radar_state is None:
    return False
  lead = getattr(radar_state, "leadLeft" if left else "leadRight", None)
  if lead is not None and bool(getattr(lead, "status", False)):
    d = float(getattr(lead, "dRel", 999.0))
    if math.isfinite(d) and SIDE_RADAR_BACK_M <= d <= SIDE_RADAR_FRONT_M:
      return True
  leads = getattr(radar_state, "leadsLeft" if left else "leadsRight", None)
  if leads is not None:
    for obj in list(leads):
      if bool(getattr(obj, "status", True)):
        d = float(getattr(obj, "dRel", 999.0))
        if math.isfinite(d) and SIDE_RADAR_BACK_M <= d <= SIDE_RADAR_FRONT_M:
          return True
  return False


class K8GapYieldController:
  """20Hz-lightweight Cruise-ON gentle -8 kph gap-yield controller."""

  def __init__(self) -> None:
    self._state = "IDLE"          # "IDLE" | "ACTIVE" | "RELEASING"
    self._prev_now: float | None = None
    self._blocked_since: float | None = None
    self._active_since: float = 0.0
    self._entry_kph: float = 0.0
    self._floor_kph: float = FLOOR_SPEED_KPH
    self._target_kph: float = SENTINEL_SPEED_KPH
    self._line_lost_since: float | None = None
    self.cooldown_until: float = -1e9

  def _hard_reset(self, now: float, *, cooldown: bool) -> float:
    self._state = "IDLE"
    self._blocked_since = None
    self._line_lost_since = None
    self._entry_kph = 0.0
    self._floor_kph = FLOOR_SPEED_KPH
    self._target_kph = SENTINEL_SPEED_KPH
    if cooldown:
      self.cooldown_until = max(self.cooldown_until, now + COOLDOWN_S)
    return SENTINEL_SPEED_KPH

  def update(
    self,
    *,
    now: float,
    enabled: bool,
    long_active: bool,
    controlled_access: bool,
    atc_paused: bool,
    x_turn_info: int,
    x_dist_to_turn_m: float,
    carstate: Any,
    radar_state: Any,
    atc_active: bool = True,
    radar_fresh: bool = True,
  ) -> float:
    """Return gap-yield speed target in kph, or `250.0` (no intervention)."""
    if not enabled:
      self._prev_now = now
      return self._hard_reset(now, cooldown=False)

    if self._prev_now is None or now < self._prev_now:
      dt = 0.0
    else:
      dt = min(MAX_DT_S, max(0.0, now - self._prev_now))
    self._prev_now = now

    if carstate is None:
      return self._hard_reset(now, cooldown=(self._state != "IDLE"))

    v_ego_mps = float(getattr(carstate, "vEgo", 0.0) or 0.0)
    if not (math.isfinite(v_ego_mps) and math.isfinite(x_dist_to_turn_m)):
      return self._hard_reset(now, cooldown=(self._state != "IDLE"))
    v_kph = v_ego_mps * 3.6

    # Hard safety / driver override / Cruise-ON invariants (immediate yield on override!)
    hard_ok = (
      long_active
      and controlled_access
      and not atc_paused
      and bool(getattr(carstate, "canValid", False))
      and not bool(getattr(carstate, "vehicleSensorsInvalid", True))
      and not bool(getattr(carstate, "gasPressed", False))
      and not bool(getattr(carstate, "brakePressed", False))
      and not bool(getattr(carstate, "steeringPressed", False))
      and str(getattr(carstate, "gearShifter", "")) == "drive"
      and v_kph > MIN_EXIT_SPEED_KPH
    )
    if not hard_ok:
      return self._hard_reset(now, cooldown=(self._state != "IDLE"))

    # Sensor freshness & rear input availability (prevents empty-highway BSD-dropout phantom decel!)
    rear_inputs_ok = bool(getattr(carstate, "tbtRearInputsAvailable", False))
    line_ns = int(getattr(carstate, "laneLineInfoMonoTime", 0) or 0)
    line_stamp = boottime_ns_to_monotonic_s(line_ns, now) if line_ns > 0 else 0.0
    line_fresh = (line_stamp > 0.0 and 0.0 <= now - line_stamp < LINE_STAMP_MAX_AGE_S)

    in_window = atc_active and x_turn_info in (3, 4) and (MIN_DIST_M <= x_dist_to_turn_m <= MAX_DIST_M)
    target_left = (x_turn_info == 3)
    target_line = int(getattr(carstate, "leftLaneLine" if target_left else "rightLaneLine", 0) or 0)
    line_ok = line_fresh and (target_line == WHITE_DASHED)

    # Audit Fix #4: Cross-check K8CamLaneIndex (if confirmed already outermost, never yield!)
    cur_lane = int(getattr(carstate, "vehicleNaviCurrentLane", 0) or 0)
    lane_cnt = int(getattr(carstate, "vehicleNaviLaneCount", 0) or 0)
    already_outermost = (
      1 <= cur_lane <= lane_cnt < 15
      and ((target_left and cur_lane <= 1) or (not target_left and cur_lane >= lane_cnt))
    )

    sensors_ok = rear_inputs_ok and radar_fresh
    target_bsd = (
      bool(getattr(carstate, "leftBlindspot", False))
      if target_left else
      (bool(getattr(carstate, "rightBlindspot", False)) or bool(getattr(carstate, "tbtRightRearBlocked", False)))
    ) if rear_inputs_ok else False
    side_blocked = sensors_ok and (target_bsd or _side_radar_blocked(radar_state, left=target_left))

    # State 1: ACTIVE gentle -8 kph yield (smoothly transitions to RELEASING on 250m boundary or sustained line loss!)
    if self._state == "ACTIVE":
      if line_ok:
        self._line_lost_since = None
      elif self._line_lost_since is None:
        self._line_lost_since = now
      line_sustained_lost = (self._line_lost_since is not None and (now - self._line_lost_since) >= LINE_FLICKER_GRACE_S)
      if (
        not in_window
        or already_outermost
        or not sensors_ok
        or line_sustained_lost
        or not side_blocked
        or (now - self._active_since) >= MAX_ACTIVE_S
      ):
        self._state = "RELEASING"
        self._line_lost_since = None
        self._target_kph = min(self._entry_kph, max(self._floor_kph, self._target_kph))
      else:
        # F25/F26 monotonic ramp down from physical v_entry at -2.0 kph/s
        self._target_kph = max(self._floor_kph, self._target_kph - RAMP_DOWN_KPH_S * dt)
        return self._target_kph

    # State 2: RELEASING smoothly at +3.0 kph/s (never 1-frame jump to 250.0 kph at 250m boundary!)
    if self._state == "RELEASING":
      self._target_kph = min(SENTINEL_SPEED_KPH, self._target_kph + RAMP_UP_KPH_S * dt)
      if self._target_kph >= self._entry_kph - 0.1:
        return self._hard_reset(now, cooldown=True)
      return self._target_kph

    # State 0: IDLE -> require all entry conditions + cooldown on EVERY entry path
    if (
      not in_window
      or already_outermost
      or not line_ok
      or not sensors_ok
      or now < self.cooldown_until
      or v_kph < MIN_ENTRY_SPEED_KPH
    ):
      self._blocked_since = None
      return SENTINEL_SPEED_KPH

    if not side_blocked:
      self._blocked_since = None
      return SENTINEL_SPEED_KPH

    if self._blocked_since is None:
      self._blocked_since = now
      return SENTINEL_SPEED_KPH

    if (now - self._blocked_since) < BLOCKED_HOLD_S:
      return SENTINEL_SPEED_KPH

    # Armed! F25 bumpless start directly from physical v_kph (never sentinel 250.0)
    self._state = "ACTIVE"
    self._active_since = now
    self._blocked_since = None
    self._entry_kph = v_kph
    self._floor_kph = max(FLOOR_SPEED_KPH, v_kph - YIELD_DELTA_KPH)
    self._target_kph = max(self._floor_kph, v_kph - RAMP_DOWN_KPH_S * dt)
    return self._target_kph
