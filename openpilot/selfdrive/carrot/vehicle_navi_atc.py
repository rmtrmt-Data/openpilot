"""Vehicle-independent navigation speed, ramp and turn policy."""
import math
import time

import numpy as np

from openpilot.selfdrive.navigation.vehicle_navi_route import turn_side

# Adaptive ATC speed on freeways and their IC/JC ramps (used when no fixed highway ATC speed is set).
# A fork used to take the posted limit as its target, i.e. the ramp's 40 km/h sign: 00000380/0000039c/000003a2
# dropped 68-79 km/h to 40-50 km/h at forks whose road afterwards was nearly straight (max lateral accel
# 0.3-1.2 m/s^2). The fork itself now keeps most of the approach speed; the geometry after it is slowed by the
# curve sources (vNAVI 0x094/0x098 curve and ramp speeds, vision vturn), which use the real radius.
ATC_ADAPTIVE_KEEP_RATIO = 0.8        # keep at least 80% of the approach speed through the maneuver
ATC_ADAPTIVE_MIN_KPH = 50.0          # never target below this on controlled-access roads
# The floor also scales with the main road's posted limit seen before the maneuver, so an expressway fork (100-110)
# is taken faster than a motorway-only road fork (70-90): 110 -> 66, 100 -> 60, 90 -> 54, <=83 -> 50 km/h.
ATC_ADAPTIVE_MAIN_LIMIT_RATIO = 0.6
ATC_APPROACH_LATCH_DIST_M = 400.0    # approach speed is frozen inside this distance (before ATC braking starts)
ATC_SLIGHT_TURN_MIN_KPH = 40.0       # stock/CarPlay 0x47/0x0D slight left & 0x42/0x51/0x2C slight right are not 90 deg corners
ATC_SLIGHT_TURN_DISPLAY_TYPES = (0x47, 0x42, 0x51, 0x2C, 0x0D)
ATC_OFF_RAMP_DISPLAY_TYPES = (0xA4, 0x11, 0x51, 0x93, 0x95)  # stock/CarPlay highway off-ramp exits (never raise back to mainline limit)
ATC_EXIT_TAPER_TBT_MAX_GAP_M = 200.0  # Match the vehicle navigation ramp-arm tolerance.
CITY_LANE_LOOKAHEAD_S = 3.5
CITY_LANE_LOOKAHEAD_MAX_M = 55.0
# A freeway "fork left" whose diverging road stock navi places on the right keeps the route on the mainline:
# 000003c7 2026-12-04 17:42 slowed 105 -> 85 km/h there and the driver had to press the accelerator.
# City turns follow the real junction angle mapsd measures on the Mapbox road graph (stock navi only):
# >= SHARP keeps the configured turn speed, SHARP..MODERATE eases toward MODERATE_KPH, and below SHALLOW the car
# barely slows (KEEP_RATIO of its approach speed). No measurement keeps the configured speed.
ATC_TURN_SHARP_DEG = 70.0
# Ramp curves from the Mapbox road graph (mapsd) for exits where stock navi has no usable curve data
# (route state 3, e.g. CarPlay guidance). Same radius -> speed table as the stock vNAVI curves.
MAP_RAMP_STATUS_MAX_AGE_S = 2.0
MAP_RAMP_READ_INTERVAL_S = 0.2
MAP_RAMP_HOLD_M = 150.0  # keep the last fresh curves through short map gaps (not long enough to brake for a skipped exit)
OBSTACLE_DECEL_LEAD_SEC = 2.0
MAP_RAMP_PASSED_M = 10.0
CURVE_LOOKUP_BP = (
  0.0, 1.0 / 800.0, 1.0 / 670.0, 1.0 / 560.0, 1.0 / 440.0, 1.0 / 360.0,
  1.0 / 265.0, 1.0 / 190.0, 1.0 / 135.0, 1.0 / 85.0, 1.0 / 55.0, 1.0 / 30.0, 1.0 / 25.0,
)
CURVE_LOOKUP_VALS = (300.0, 150.0, 120.0, 110.0, 100.0, 90.0, 80.0, 70.0, 60.0, 50.0, 40.0, 15.0, 5.0)


def curve_speed_for_radius(radius_m):
  return float(np.interp(1.0 / max(radius_m, 1.0), CURVE_LOOKUP_BP, CURVE_LOOKUP_VALS))


ATC_TURN_MODERATE_DEG = 30.0
ATC_TURN_SHALLOW_DEG = 15.0
ATC_TURN_MODERATE_KPH = 40.0
ATC_TURN_STATUS_MAX_AGE_S = 2.0
ATC_TURN_STATUS_MAX_DIST_ERR_M = 60.0
ATC_TURN_STATUS_READ_INTERVAL_S = 0.2


def atc_city_turn_speed(angle_deg, turn_speed, road_speed, approach_kph):
  """ATC target for a city turn whose junction angle is angle_deg (None = unknown)."""
  if angle_deg is None or angle_deg >= ATC_TURN_SHARP_DEG:
    return turn_speed
  if angle_deg >= ATC_TURN_MODERATE_DEG:
    target = float(np.interp(angle_deg, [ATC_TURN_MODERATE_DEG, ATC_TURN_SHARP_DEG], [ATC_TURN_MODERATE_KPH, turn_speed]))
  else:
    near = max(ATC_TURN_MODERATE_KPH, ATC_ADAPTIVE_KEEP_RATIO * approach_kph)
    target = float(np.interp(angle_deg, [ATC_TURN_SHALLOW_DEG, ATC_TURN_MODERATE_DEG], [near, ATC_TURN_MODERATE_KPH]))
  if road_speed > 0:
    target = min(target, road_speed)
  return max(turn_speed, target)


class StockTurnResumeGuard:
  """Do not join a close intersection turn when longitudinal control returns mid-steer."""
  NEAR_M = 30.
  TURN_ANGLE_DEG = 45.
  GAP_S = 1.
  NEW_TURN_M = 40.

  def __init__(self):
    self.was_active = False
    self.blocked_side = 0
    self.last_seen = -math.inf

  def blocked(self, now, required, active, side, distance, angle):
    if not required:
      self.was_active = False
      self.blocked_side = 0
      return False
    near = side in (1, 2) and math.isfinite(distance) and 0 <= distance <= self.NEAR_M
    # Brief missing TBT packets and steering returning to center do not create a new maneuver.
    new_turn = side > 0 and (side != self.blocked_side or distance > self.NEW_TURN_M)
    if self.blocked_side and (new_turn or not 0 <= now - self.last_seen <= self.GAP_S):
      self.blocked_side = 0
    if near and active and not self.was_active and abs(angle) >= self.TURN_ANGLE_DEG:
      self.blocked_side = side
    self.was_active = active
    if self.blocked_side and side == self.blocked_side:
      self.last_seen = now
    return not active or bool(self.blocked_side)


class VehicleNaviAtc:
  """The host supplies current map snapshots and normal Carrot speed settings."""

  @staticmethod
  def _vehicle_navi_curve_available(CS):
    if CS is None:
      return False
    road_allowed = bool(getattr(CS, "vehicleNaviCurveRoadAllowed", False))
    reference_speed = float(getattr(CS, "vehicleNaviCurveSpeed", 0.0))
    curvature = float(getattr(CS, "vehicleNaviCurveCurvature", 0.0))
    route_active = bool(getattr(CS, "vehicleNaviCurveRouteActive", False))
    route_state = int(getattr(CS, "vehicleNaviCurveRouteState", 1 if route_active else 3))
    handed_off_ramp = route_state == 2 and bool(getattr(CS, "vehicleNaviCurveIsRamp", False))
    return road_allowed and (route_active or route_state in (0, 1) or handed_off_ramp) and reference_speed > 0.0 and abs(curvature) >= 1e-7

  def _vehicle_navi_curve_enabled(self, CS):
    keep_under_ext = bool(getattr(self, "k8OsmRampSpeed", False))
    if (self.external_navigation_active and not keep_under_ext) or not self._vehicle_navi_curve_available(CS):
      return False
    is_ramp = bool(getattr(CS, "vehicleNaviCurveIsRamp", False))
    if is_ramp:
      if not self.vehicleNaviRampCurveControl:
        return False
    elif not self.vehicleNaviCurveControl:
      return False
    route_active = bool(getattr(CS, "vehicleNaviCurveRouteActive", False))
    route_state = int(getattr(CS, "vehicleNaviCurveRouteState", 1 if route_active else 3))
    return route_active or (self.vehicleNaviCurveMppControl and (route_state == 0 or (is_ramp and route_state == 2)))

  def _vehicle_navi_curve_calculated_speed(self, CS):
    keep_under_ext = bool(getattr(self, "k8OsmRampSpeed", False))
    if (self.external_navigation_active and not keep_under_ext) or not self._vehicle_navi_curve_available(CS):
      return 0.0
    if bool(getattr(CS, "vehicleNaviCurveIsRamp", False)) and not self.vehicleNaviRampCurveControl:
      return 0.0
    reference_speed = float(getattr(CS, "vehicleNaviCurveSpeed", 0.0))
    target_speed = max(self.autoCurveSpeedLowerLimit, reference_speed * self.vehicleNaviCurveSpeedFactor)
    return self.calculate_current_speed(float(getattr(CS, "vehicleNaviCurveDistance", 0.0)),
                                        target_speed, self.vehicleNaviCurveControlEnd, self.autoNaviSpeedDecelRate)

  def _vehicle_navi_curve_speed(self, CS):
    if not self._vehicle_navi_curve_enabled(CS):
      return 250.0
    return self._vehicle_navi_curve_calculated_speed(CS)

  def _vehicle_navi_curve_display_speed(self, CS):
    speed = min(250.0, max(0.0, self._vehicle_navi_curve_calculated_speed(CS)))
    if speed <= 0.0 or speed >= 250.0:
      return 0.0
    v_ego_kph = max(0.0, float(getattr(CS, "vEgo", 0.0)) * 3.6)
    cruise_state = getattr(CS, "cruiseState", None)
    cruise_kph = max(0.0, float(getattr(cruise_state, "speedCluster", 0.0)) * 3.6)
    if v_ego_kph > 5.0 and speed > max(v_ego_kph, cruise_kph) + 20.0:
      return 0.0
    return speed

  def _vehicle_navi_junction_display(self, CS):
    if self.external_navigation_active or CS is None:
      return 0, 0, 0
    jtype = int(getattr(CS, "vehicleNaviJunctionType", 0))
    if jtype not in (1, 2):
      return 0, 0, 0
    jside = int(getattr(CS, "vehicleNaviJunctionSide", 0))
    jdist = max(0, int(round(float(getattr(CS, "vehicleNaviJunctionDistance", 0.0)))))
    return jtype, jside, jdist

  def _use_vehicle_navi_atc_settings(self):
    return self.vehicle_navi_tbt_active and getattr(self, "vehicleNaviAtcSeparateSettings", False)

  def _atc_approach_speed(self, x_turn_info, x_dist_to_turn, v_ego_kph, latch):
    # Speed the car carried into the maneuver, frozen once it is close enough that ATC braking may have begun,
    # so the target does not chase the car's own deceleration down to the floor.
    # The main road's posted limit is latched the same way (it changes to the ramp's sign once the car exits).
    road = float(self.nRoadLimitSpeed)
    if not latch:
      return v_ego_kph, road
    prev = self.atc_approach
    if prev is None or prev[0] != x_turn_info or x_dist_to_turn <= 0 or x_dist_to_turn > prev[1] + 50.0:
      self.atc_approach = [x_turn_info, x_dist_to_turn, v_ego_kph, road]
    else:
      prev[1] = x_dist_to_turn
      if x_dist_to_turn > ATC_APPROACH_LATCH_DIST_M:
        prev[2] = v_ego_kph
        prev[3] = max(prev[3], road)
      else:
        # Never chase deceleration downward once inside the latch distance, but still track acceleration
        # (e.g., accelerating out of an IC tollgate into a fork that first appears < 350 m ahead).
        prev[2] = max(prev[2], v_ego_kph)
        prev[3] = max(prev[3], road)
    return self.atc_approach[2], self.atc_approach[3]

  def _atc_city_turn_angle(self, x_turn_info, x_dist_to_turn, now=None):
    """Sharpest junction angle mapsd measured for the current stock-navi city turn, latched for the approach."""
    now = time.monotonic() if now is None else now
    if now - self.atc_turn_status_read >= ATC_TURN_STATUS_READ_INTERVAL_S or now < self.atc_turn_status_read:
      self.atc_turn_status = self._read_turn_status()
      self.atc_turn_status_read = now
    prev = self.atc_turn_angle
    if prev is None or prev[0] != x_turn_info or x_dist_to_turn > prev[1] + 50.0:
      prev = self.atc_turn_angle = [x_turn_info, x_dist_to_turn, None]
    prev[1] = x_dist_to_turn
    status = self.atc_turn_status
    try:
      fresh = (status is not None and status.get('angle') is not None and
               0 <= now - float(status['mono']) <= ATC_TURN_STATUS_MAX_AGE_S and
               turn_side(status['type'], status['modifier']) == (1 if x_turn_info == 2 else -1) and
               abs(float(status['distance']) - x_dist_to_turn) <= ATC_TURN_STATUS_MAX_DIST_ERR_M)
      angle = float(status['angle']) if fresh else None
    except (KeyError, TypeError, ValueError):
      angle = None
    if angle is not None and math.isfinite(angle):
      prev[2] = angle if prev[2] is None else max(prev[2], angle)
    return prev[2]

  def _update_map_ramp_curves(self, CS, v_ego, now=None):
    """Track mapsd's Mapbox ramp curves on this process's odometer; active only without stock curve data."""
    now = time.monotonic() if now is None else now
    v_ego = max(0.0, float(v_ego))
    if self.map_ramp_time is not None:
      self.map_ramp_odo += v_ego * min(max(0.0, now - self.map_ramp_time), 1.0)
    self.map_ramp_time = now
    if now - self.map_ramp_read >= MAP_RAMP_READ_INTERVAL_S or now < self.map_ramp_read:
      self.map_ramp_status = self._read_ramp_status()
      self.map_ramp_read = now
    status = self.map_ramp_status
    try:
      age = now - float(status['mono']) if status is not None else math.inf
      if 0 <= age <= MAP_RAMP_STATUS_MAX_AGE_S:
        self.map_ramp_apexes = [(self.map_ramp_odo + float(d) - v_ego * age, float(r)) for d, r in status['curves']]
        self.map_ramp_fresh_odo = self.map_ramp_odo
    except (KeyError, TypeError, ValueError):
      pass
    # Steering away from the fork (ATC canceled) means the exit is not taken: drop its ramp curves.
    if (self.map_ramp_fresh_odo is None or self.map_ramp_odo - self.map_ramp_fresh_odo > MAP_RAMP_HOLD_M or
        getattr(self, "atc_paused", False)):
      self.map_ramp_apexes = []
    self.map_ramp_apexes = [(odo, r) for odo, r in self.map_ramp_apexes if odo >= self.map_ramp_odo - MAP_RAMP_PASSED_M]
    enabled = (CS is not None and self.vehicleNaviRampCurveControl and not self.external_navigation_active and
               self.vehicle_navi_tbt_active and bool(getattr(CS, "vehicleNaviCurveRoadAllowed", False)) and
               not self._vehicle_navi_curve_available(CS))
    self.map_ramp_curves = [
      (max(0.0, odo - self.map_ramp_odo), max(self.autoCurveSpeedLowerLimit, curve_speed_for_radius(r) * self.vehicleNaviCurveSpeedFactor))
      for odo, r in self.map_ramp_apexes] if enabled else []
    return self.map_ramp_curves

  def _map_ramp_curve_speed(self):
    speeds = [self.calculate_current_speed(dist, target, self.vehicleNaviCurveControlEnd, self.autoNaviSpeedDecelRate)
              for dist, target in getattr(self, "map_ramp_curves", [])]
    return min(speeds) if speeds else 250.0

  def _atc_ramp_fork_speed(self, sm, x_turn_info, x_dist_to_turn, approach_kph, *, highway=False):
    """Speed at a freeway fork that still reaches the exit ramp's curve target, from stock-navi 0x098 ramp curves.

    A gentle ramp keeps the approach speed through the fork, a loop right behind it slows the car before the fork.
    Once known for this maneuver it is kept if the ramp profile drops out, so the target does not jump back to the
    fixed/adaptive fork speed. None when stock navi has no armed ramp curve for this exit (or ramp control is off).

    The ramp profile is only emitted once armed for the TBT exit side, so its curves may also lie before the TBT
    point: the stock 0x2A3 distance counts to the gore, ~150 m past where the deceleration lane and the 0x098
    profile start (0000035d s139: armed at 430 m, controlling 84 km/h curve 250 m before the TBT point).
    Such a curve sets the fork speed to its own target.
    """
    prev = self.atc_ramp_fork
    if prev is None or prev[0] != x_turn_info or x_dist_to_turn <= 0 or x_dist_to_turn > prev[1] + 50.0:
      prev = self.atc_ramp_fork = [x_turn_info, x_dist_to_turn, None]
    prev[1] = x_dist_to_turn
    CS = sm["carState"]
    curve_dist = max(0.0, float(getattr(CS, "vehicleNaviCurveDistance", 0.0)))
    curve_speed = float(getattr(CS, "vehicleNaviCurveSpeed", 0.0))
    is_ramp_curve = bool(getattr(CS, "vehicleNaviCurveIsRamp", False))
    # On an IC/JC ramp link (not on the mainline highway), or on an active stock-navi route (routeState==1),
    # stock navi publishes the route's own upcoming curve on path 8 (vehicleNaviCurveIsRamp=False). When that curve
    # lies past the fork, use it for the fork speed just like armed path-9 ramp curves under MPP/CarPlay TBT.
    route_active_curve = bool(getattr(CS, "vehicleNaviCurveRouteActive", False))
    upcoming_path8_curve = ((not highway or route_active_curve) and not is_ramp_curve and
                            curve_speed > 0.0 and curve_dist > x_dist_to_turn)
    if (self.vehicle_navi_tbt_active and x_dist_to_turn > 0 and (is_ramp_curve or upcoming_path8_curve) and
        self._vehicle_navi_curve_enabled(CS)):
      target = max(self.autoCurveSpeedLowerLimit, curve_speed * self.vehicleNaviCurveSpeedFactor)
      at_fork = self.calculate_current_speed(max(0.0, curve_dist - x_dist_to_turn), target,
                                             self.vehicleNaviCurveControlEnd, self.autoNaviSpeedDecelRate)
      prev[2] = min(max(approach_kph, target), at_fork)
    elif self.vehicle_navi_tbt_active and x_dist_to_turn > 0 and getattr(self, "map_ramp_curves", []):
      # No stock ramp profile: the Mapbox ramp curves (link roads on the route through this fork) stand in.
      targets = [target for _, target in self.map_ramp_curves]
      at_fork = min(self.calculate_current_speed(max(0.0, dist - x_dist_to_turn), target,
                                                 self.vehicleNaviCurveControlEnd, self.autoNaviSpeedDecelRate)
                    for dist, target in self.map_ramp_curves)
      prev[2] = min(max(approach_kph, min(targets)), at_fork)
    return prev[2]

  def _atc_confirmed_exit_taper(self, CS, x_turn_info, tbt_distance):
    if (not getattr(CS, "canValid", False) or x_turn_info not in (3, 4) or
        not getattr(CS, "vehicleNaviCurveIsRamp", False) or not self._vehicle_navi_curve_enabled(CS) or
        getattr(CS, "vehicleNaviJunctionType", 0) != 1 or
        getattr(CS, "vehicleNaviJunctionSide", 0) != x_turn_info - 2):
      return False
    taper_dist = CS.vehicleNaviJunctionDistance
    if not (0 <= tbt_distance - taper_dist <= ATC_EXIT_TAPER_TBT_MAX_GAP_M and
            0 <= taper_dist < CS.vehicleNaviCurveDistance):
      return False
    lane, count, exit_lane = CS.vehicleNaviCurrentLane, CS.vehicleNaviLaneCount, CS.vehicleNaviJunctionLane
    if not 1 <= lane <= count < 15:
      return False
    if x_turn_info == 3:
      return lane <= 2 and exit_lane == 1
    return exit_lane in (count, count + 1) and exit_lane - lane <= 1

  def _atc_keep_left_mainline(self, CS, x_turn_info, x_dist_to_turn, on_mainline):
    """Freeway fork left while stock navi reports the diverging road on the right, near this TBT point.

    The route then simply stays on the mainline; only a ramp would need the fork slowdown (ramp curves keep their
    own curve slowing). Only on the freeway mainline itself: a split on an IC/JC ramp (000003d0 21:00:56) keeps it. Latched for this guidance so a later unknown junction side does not brake at the gore.
    """
    latch = getattr(self, "atc_keep_mainline", None)
    if latch is None or latch[0] != x_turn_info or x_dist_to_turn <= 0 or x_dist_to_turn > latch[1] + 50.0:
      latch = self.atc_keep_mainline = [x_turn_info, x_dist_to_turn, False]
    latch[1] = x_dist_to_turn
    if x_turn_info != 3 or not on_mainline or not getattr(CS, "canValid", False):
      latch[2] = False
      return False
    jtype = getattr(CS, "vehicleNaviJunctionType", 0)
    jside = getattr(CS, "vehicleNaviJunctionSide", 0)
    if jtype == 1 and jside == 1:
      latch[2] = False  # the diverging road turned out to be on our side
    elif (not latch[2] and jtype == 1 and jside == 2 and not getattr(CS, "vehicleNaviCurveIsRamp", False) and
          0 <= x_dist_to_turn - getattr(CS, "vehicleNaviJunctionDistance", -1e9) <= ATC_EXIT_TAPER_TBT_MAX_GAP_M):
      latch[2] = True
    return latch[2]

  def update_auto_turn(self, v_ego_kph, sm, x_turn_info, x_dist_to_turn, check_steer=False, *, highway=False,
                       controlled_access=None):
    use_stock_settings = self._use_vehicle_navi_atc_settings()
    turn_speed = self.vehicleNaviAtcTurnSpeed if use_stock_settings else self.autoTurnControlSpeedTurn
    turn_end = self.vehicleNaviAtcTurnEnd if use_stock_settings else self.autoTurnControlTurnEnd
    map_change = self.vehicleNaviAtcMapChange if use_stock_settings else self.autoTurnMapChange
    road_speed = self.nRoadLimitSpeed
    fork_speed = road_speed
    controlled_access = highway if controlled_access is None else (controlled_access or highway)
    highway_speed = (getattr(self, "vehicleNaviAtcHighwaySpeed", 0) if use_stock_settings
                     else getattr(self, "autoTurnControlHighwaySpeed", 0))
    ramp_fork_speed = None
    if controlled_access and x_turn_info in (1, 2, 3, 4) and check_steer:
      approach, _ = self._atc_approach_speed(x_turn_info, x_dist_to_turn, v_ego_kph, True)
      ramp_fork_speed = self._atc_ramp_fork_speed(sm, x_turn_info, x_dist_to_turn, approach, highway=highway)
    if ramp_fork_speed is not None:
      turn_speed = fork_speed = ramp_fork_speed
    elif highway and highway_speed > 0:
      turn_speed = fork_speed = highway_speed
    elif controlled_access and x_turn_info in (1, 2, 3, 4):
      approach, main_limit = self._atc_approach_speed(x_turn_info, x_dist_to_turn, v_ego_kph, check_steer)
      floor = max(ATC_ADAPTIVE_MIN_KPH, ATC_ADAPTIVE_MAIN_LIMIT_RATIO * main_limit)
      adaptive = max(floor, ATC_ADAPTIVE_KEEP_RATIO * approach)
      disp_type = getattr(self, "vehicle_navi_tbt_display_type", 0)
      is_off_ramp_exit = (
        self.vehicle_navi_tbt_active
        and (disp_type in ATC_OFF_RAMP_DISPLAY_TYPES or (disp_type == 0x2C and x_turn_info in (2, 4)))
      )
      turn_speed = fork_speed = adaptive if is_off_ramp_exit else max(road_speed, adaptive)
    elif x_turn_info in (1, 2) and self.vehicle_navi_tbt_active:
      configured = turn_speed
      if getattr(self, "vehicle_navi_tbt_display_type", 0) in ATC_SLIGHT_TURN_DISPLAY_TYPES:
        turn_speed = max(turn_speed, min(road_speed, ATC_SLIGHT_TURN_MIN_KPH))
      if check_steer:
        approach, _ = self._atc_approach_speed(x_turn_info, x_dist_to_turn, v_ego_kph, True)
        angle = self._atc_city_turn_angle(x_turn_info, x_dist_to_turn)
        if angle is not None:
          turn_speed = max(turn_speed, atc_city_turn_speed(angle, configured, road_speed, approach))
    stop_speed = 1
    tg_speed = 0 if getattr(self, "useHiPass", False) else road_speed
    turn_dist_for_speed = turn_end * turn_speed / 3.6 # 5
    fork_dist_for_speed = turn_end * fork_speed / 3.6 # 5
    stop_dist_for_speed = 5
    start_fork_dist = np.interp(self.nRoadLimitSpeed, [30, 50, 100], [160, 200, 350])
    start_turn_dist = np.interp(self.nTBTNextRoadWidth, [5, 10], [43, 60])
    turn_info_mapping = {
        1: {"type": "turn left", "speed": turn_speed, "dist": turn_dist_for_speed, "start": start_fork_dist},
        2: {"type": "turn right", "speed": turn_speed, "dist": turn_dist_for_speed, "start": start_fork_dist},
        5: {"type": "straight", "speed": turn_speed, "dist": turn_dist_for_speed, "start": start_turn_dist},
        3: {"type": "fork left", "speed": fork_speed, "dist": fork_dist_for_speed, "start": start_fork_dist},
        4: {"type": "fork right", "speed": fork_speed, "dist": fork_dist_for_speed, "start": start_fork_dist},
        6: {"type": "straight", "speed": tg_speed, "dist": turn_end * tg_speed / 3.6, "start": start_fork_dist},
        7: {"type": "straight", "speed": stop_speed, "dist": stop_dist_for_speed, "start": 1000},
        8: {"type": "straight", "speed": stop_speed, "dist": stop_dist_for_speed, "start": 1000},
    }

    default_mapping = {"type": "none", "speed": 0, "dist": 0, "start": 1000}

    mapping = turn_info_mapping.get(x_turn_info, default_mapping)

    atc_type = mapping["type"]
    atc_speed = mapping["speed"]
    atc_dist = mapping["dist"]
    atc_start_dist = mapping["start"]

    if x_dist_to_turn > atc_start_dist:
      atc_type += " prepare"
      if check_steer:
        self.atc_activate_count = min(0, self.atc_activate_count - 1)
    else:
      if check_steer:
        self.atc_activate_count = max(0, self.atc_activate_count + 1)
      if atc_type in ["turn left", "turn right"] and x_dist_to_turn > start_turn_dist:
        atc_type = "atc left" if atc_type == "turn left" else "atc right"

    if (check_steer and atc_type in ("turn left prepare", "turn right prepare") and
        self.vehicle_navi_tbt_active and self.stock_city_pre_lane and not controlled_access and
        sm.valid["carState"] and sm["carState"].canValid and not sm["carState"].naviMotorway):
      # Advance lane preparation only. Keep the speed profile, map switch and intersection turn at their original distances.
      lookahead_m = min(CITY_LANE_LOOKAHEAD_MAX_M, max(0.0, road_speed) / 3.6 * CITY_LANE_LOOKAHEAD_S)
      cs = sm["carState"]
      # An identified ego lane already uses the 500 m preparation path and its last-lane / repeat checks.
      has_lane_position = 1 <= cs.vehicleNaviCurrentLane <= cs.vehicleNaviLaneCount < 15
      if not has_lane_position and not cs.naviTunnel and not cs.naviRoundabout and x_dist_to_turn <= atc_start_dist + lookahead_m:
        atc_type = "atc left" if x_turn_info == 1 else "atc right"

    if map_change > 0 and check_steer:
      #print(f"x_dist_to_turn: {x_dist_to_turn}, atc_start_dist: {atc_start_dist}")
      #print(f"atc_activate_count: {self.atc_activate_count}")
      if self.atc_activate_count == 2:
        self.carrotCmdIndex += 100
        self.carrotCmd = "DISPLAY";
        self.carrotArg = "MAP";
      elif self.atc_activate_count == -50:
        self.carrotCmdIndex += 100
        self.carrotCmd = "DISPLAY";
        self.carrotArg = "ROAD";

    if check_steer:
      if 0 <= x_dist_to_turn < atc_start_dist and atc_type in ["fork left", "fork right"]:
        if not self.atc_paused:
          steering_pressed = sm["carState"].steeringPressed
          steering_torque = sm["carState"].steeringTorque
          if steering_pressed and steering_torque < 0 and atc_type in ["fork left", "atc left"]:
            self.atc_paused = True
          elif steering_pressed and steering_torque > 0 and atc_type in ["fork right", "atc right"]:
            self.atc_paused = True
      else:
        self.atc_paused = False

      if self.atc_paused:
        atc_type += " canceled"

    atc_desired = 250
    keep_mainline = check_steer and self._atc_keep_left_mainline(sm["carState"], x_turn_info, x_dist_to_turn, highway)
    if atc_speed > 0 and x_dist_to_turn > 0 and not (check_steer and self.atc_paused) and not keep_mainline:
      decel = self.autoNaviSpeedDecelRate
      safe_sec = 2.0
      approach_dist = x_dist_to_turn - atc_dist
      if (check_steer and ramp_fork_speed is not None and
          self._atc_confirmed_exit_taper(sm["carState"], x_turn_info, x_dist_to_turn)):
        # The TBT point is after the exit lane opens. Allow for the speed
        # controller's response time on the confirmed approach to the taper.
        approach_dist -= max(0.0, v_ego_kph / 3.6) * OBSTACLE_DECEL_LEAD_SEC
      atc_desired = min(atc_desired, self.calculate_current_speed(approach_dist, atc_speed, safe_sec, decel))


    return atc_desired, atc_type, atc_speed, atc_dist
