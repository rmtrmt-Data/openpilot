"""Limit positive cruise rebound after losing a lead at a confirmed motorway exit."""

import math


FOLLOW_TIME = 0.4
EXIT_WINDOW = 2.5
CONFIRM_TIME = 0.25
HOLD_TIME = 3.0
RELEASE_TIME = 1.0
ACCEL_SLEW = 1.0  # m/s³
SOFT_CAP = 0.12  # m/s², leave some room for downstream speed-error feedback


class RampEntryGuard:
  def __init__(self):
    self.last_time = None
    self.last_target = 0.
    self._clear()

  def _clear(self):
    self.follow_since = None
    self.last_follow = None
    self.entered = None
    self.road_limit = 0.
    self.curvature = 0.

  def update(self, now, cs, lead, source, target, *, enabled):
    """Return an upper bound on positive acceleration. Never request braking."""
    dt = now - self.last_time if self.last_time is not None else 0.
    self.last_time = now
    previous = self.last_target
    self.last_target = target
    if not (enabled and 0. < dt <= .2 and cs.canValid and not cs.canTimeout and
            math.isfinite(target) and math.isfinite(previous) and
            not cs.gasPressed and not cs.brakePressed and not cs.softHoldActive and
            cs.vehicleNaviCurveRoadAllowed and cs.vehicleNaviCurveRouteActive and cs.vehicleNaviCurveRouteState == 1 and
            not cs.vehicleNaviActive and not cs.vehicleNaviSectionActive and not cs.vehicleNaviCurveIsRamp and
            cs.vehicleNaviTurnInfo == -1 and 10. < cs.vEgo < 40. and
            0. < cs.vehicleNaviCurveDistance <= min(250., 12. * cs.vEgo) and
            0. < abs(cs.vehicleNaviCurveCurvature) < .1 and 0. < cs.vehicleNaviCurveTargetSpeed < 250.):
      self._clear()
      return target

    if lead.status:
      if (source == 'lead0' and 0. < lead.dRel <= 2.5 * cs.vEgo and cs.vehicleNaviControlledAccessRoad and
          cs.vehicleNaviJunctionType == 1 and 0. <= cs.vehicleNaviJunctionDistance <= 60. and
          cs.vehicleNaviFrwInfo in (1, 2, 3, 4) and 70. <= cs.speedLimit <= 130.):
        if self.follow_since is None or self.entered is not None:
          self.follow_since = now
        self.last_follow = now
        self.entered = None
        self.road_limit = cs.speedLimit
        self.curvature = cs.vehicleNaviCurveCurvature
      else:
        self._clear()
      return target

    if self.last_follow is None:
      return target
    if (self.last_follow - self.follow_since < FOLLOW_TIME or source not in ('lead0', 'cruise') or
        self.curvature * cs.vehicleNaviCurveCurvature <= 0.):
      self._clear()
      return target

    # On opted-in receivers RoadAllowed requires a fresh HDA LinkClass in {1, 2, 3}.
    # ControlledAccessRoad includes every class 1 link. Its loss alone is insufficient.
    on_connector = (not cs.vehicleNaviControlledAccessRoad and cs.vehicleNaviFrwInfo == 0 and
                    30. <= cs.speedLimit <= self.road_limit - 20. and cs.speedLimit < cs.vEgo * 3.6 and
                    cs.vehicleNaviCurveTargetSpeed < self.road_limit)
    if self.entered is None:
      if now - self.last_follow > EXIT_WINDOW:
        self._clear()
      elif on_connector:
        self.entered = now
      return target
    elapsed = now - self.entered - CONFIRM_TIME
    if not on_connector or elapsed > HOLD_TIME + RELEASE_TIME:
      self._clear()
      return target
    if elapsed < 0. or source != 'cruise':
      return target

    # Ease out positive demand at 1 m/s³. Leave an existing deceleration untouched.
    # Restore room for acceleration over the final second without extending the hold.
    cap = max(previous - ACCEL_SLEW * dt, SOFT_CAP + max(0., elapsed - HOLD_TIME) * ACCEL_SLEW)
    self.last_target = min(target, cap)
    return self.last_target
