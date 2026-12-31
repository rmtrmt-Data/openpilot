"""Shared highway and city ATC lane selection. Execution stays in DesireHelper."""
import time

from openpilot.selfdrive.carrot.k8_clock import boottime_ns_to_monotonic_s
from openpilot.selfdrive.controls.lib.desire_lib.atc_gap import target_front_clear
from openpilot.selfdrive.controls.lib.desire_lib.constants import BLINKER_LEFT, BLINKER_NONE, BLINKER_RIGHT

EARLIER_EXIT_ROUTE_WINDOW_M = 250.0  # route exit stub may sit this far from the TBT point (logs: -109..+14 m)
EARLIER_EXIT_MIN_GAP_M = 100.0
EARLIER_EXIT_MARGIN_M = 30.0
EARLIER_EXIT_TAPER_SEARCH_M = 450.0
ATC_PRE_LANE_MAX_DIST_M = 2000.0
CITY_PRE_LANE_MAX_DIST_M = 500.0
ATC_LANE_CHANGE_TYPES = ("fork left", "fork right", "atc left", "atc right")


class AtcLanePolicy:
  @staticmethod
  def _controlled_access_road(carstate):
    return bool(getattr(carstate, "vehicleNaviControlledAccessRoad", False) or getattr(carstate, "naviMotorway", False) or
                getattr(carstate, "vehicleNaviCurveRoadAllowed", False))

  @staticmethod
  def _earlier_exit_zones(points, xd, side):
    """Car-relative [start, end] zones of same-side exits that leave before the route exit, or None without stock data.

    Stubs carry the real branch point and side: the route exit is the stub nearest the TBT point and any same-side
    stub more than EARLIER_EXIT_MIN_GAP_M before it is an earlier exit, blocked from its taper start until just past
    its branch. Without stubs fall back to taper order (the taper ending nearest TBT is the route lane)."""
    stubs = [p for p in points if p.source == 1 and p.side in (0, side) and -60.0 < p.distance <= xd + EARLIER_EXIT_ROUTE_WINDOW_M]
    tapers = [p for p in points if p.source == 2 and p.distance + p.length > -60.0]

    def zone(branch):
      near = [t.distance for t in tapers if branch - EARLIER_EXIT_TAPER_SEARCH_M <= t.distance <= branch + 20.0]
      start = max(near) if near else branch - EARLIER_EXIT_TAPER_SEARCH_M
      return start - EARLIER_EXIT_MARGIN_M, branch + EARLIER_EXIT_MARGIN_M

    if stubs:
      route = min(stubs, key=lambda p: abs(p.distance - xd))
      earlier = [p.distance for p in stubs if p is not route and p.distance < route.distance - EARLIER_EXIT_MIN_GAP_M]
      # Route stub not received yet: an exit taper starting past this stub and ending near TBT is the route lane.
      if route.distance < xd - EARLIER_EXIT_ROUTE_WINDOW_M and any(
          t.distance > route.distance + EARLIER_EXIT_MARGIN_M and abs(t.distance + t.length - xd) < 300.0 for t in tapers):
        earlier.append(route.distance)
      return [zone(d) for d in earlier]
    if tapers:
      route = min(tapers, key=lambda t: abs(t.distance + t.length - xd))
      if abs(route.distance + route.length - xd) > 400.0:
        return None
      return [(t.distance - EARLIER_EXIT_MARGIN_M, min(t.distance + t.length + 150.0, route.distance - 10.0)) for t in tapers
              if t is not route and t.distance + t.length < route.distance + route.length - EARLIER_EXIT_MIN_GAP_M]
    return None

  @staticmethod
  def _into_exit_lane(cs, side):
    """Whether the move toward `side` targets the outermost (exit) lane; unknown lane data counts as yes."""
    line = int(getattr(cs, "rightLaneLine" if side == 2 else "leftLaneLine", 0))
    if line in (15, 25):
      return True
    lane, count = int(getattr(cs, "vehicleNaviCurrentLane", 0) or 0), int(getattr(cs, "vehicleNaviLaneCount", 0) or 0)
    if not 1 <= lane <= count < 15:
      return True
    return lane + 1 >= count if side == 2 else lane - 1 <= 1

  def _earlier_exit(self, cs, nav):
    if not getattr(cs, "vehicleNaviExitPoints", None) or nav.atcType not in ("fork right prepare", "fork left prepare", "fork right", "fork left"):
      return False
    if not self._controlled_access_road(cs):
      return False
    side = 2 if "right" in nav.atcType else 1
    zones = self._earlier_exit_zones(list(getattr(cs, "vehicleNaviExitPoints", None) or []), float(nav.xDistToTurn), side)
    if zones is None:
      # No stock stub/taper positions: legacy pointer heuristic.
      blocked = (cs.vehicleNaviJunctionType == 1 and cs.vehicleNaviJunctionSide in (0, side) and
                 0 <= cs.vehicleNaviJunctionDistance <= 250 and nav.xDistToTurn - cs.vehicleNaviJunctionDistance > 100)
    else:
      blocked = any(start <= 0.0 <= end for start, end in zones)
    return blocked and self._into_exit_lane(cs, side)

  def _atc_pre_lane_direction(self, carstate, carrotMan, lateral_active, pre_lane_enabled):
    """Side to move toward ahead of a freeway fork/exit, or BLINKER_NONE once already in the last lane there."""
    if not pre_lane_enabled or not lateral_active or not self._controlled_access_road(carstate):
      return BLINKER_NONE
    atc_type = str(getattr(carrotMan, "atcType", ""))
    if atc_type.endswith(" canceled"):
      return BLINKER_NONE
    base = atc_type[:-len(" prepare")] if atc_type.endswith(" prepare") else atc_type
    if base not in ATC_LANE_CHANGE_TYPES:
      return BLINKER_NONE
    if not 0 < float(getattr(carrotMan, "xDistToTurn", 0) or 0) <= ATC_PRE_LANE_MAX_DIST_M:
      return BLINKER_NONE
    left = base in ("fork left", "atc left")
    lane = getattr(carstate, "vehicleNaviCurrentLane", 0)
    count = getattr(carstate, "vehicleNaviLaneCount", 0)
    if getattr(carstate, "canValid", False) and 1 <= lane <= count < 15 and lane == (1 if left else count):
      return BLINKER_NONE
    if self._is_last_lane(self.left if left else self.right):
      return BLINKER_NONE
    return BLINKER_LEFT if left else BLINKER_RIGHT

  def _city_pre_lane_direction(self, cs, nav, radar, enabled):
    turn = getattr(nav, "atcType", "")
    if turn not in ("turn left prepare", "turn right prepare"):
      self.city_pre_lane_start = 0
      return BLINKER_NONE
    left = turn == "turn left prepare"
    direction = BLINKER_LEFT if left else BLINKER_RIGHT
    lane, count = getattr(cs, "vehicleNaviCurrentLane", 0), getattr(cs, "vehicleNaviLaneCount", 0)
    if not (enabled and cs.canValid and not self._controlled_access_road(cs) and
            getattr(nav, "xTurnInfo", 0) == direction and 0 < nav.xDistToTurn <= CITY_PRE_LANE_MAX_DIST_M and
            1 <= lane <= count < 15 and lane != (1 if left else count)):
      return BLINKER_NONE

    # Another move in this direction requires progress beyond the lane that started the last one.
    if (left and self.city_pre_lane_start < 0 and lane >= -self.city_pre_lane_start or
        not left and self.city_pre_lane_start > 0 and lane <= self.city_pre_lane_start):
      return BLINKER_NONE
    side = self._get_selected_side(direction)
    now = time.monotonic()
    line_time = boottime_ns_to_monotonic_s(cs.laneLineInfoMonoTime, now)
    blindspot = cs.leftBlindspot if left else (cs.rightBlindspot or cs.tbtRightRearBlocked)
    if (not cs.tbtRearInputsAvailable or blindspot or side.bsd_hold_counter or side.side_object_detected or
        not side.lane_available or not side.lane_change_available or side.lane_line_info_raw not in (10, 15) or
        line_time <= 0 or not 0 <= now - line_time < .35 or not target_front_clear(radar, left=left) or
        cs.naviTunnel or cs.naviRoundabout or cs.steeringPressed or cs.cruiseCancelState or
        cs.steerFaultTemporary or cs.steerFaultPermanent or str(cs.gearShifter) != "drive"):
      return BLINKER_NONE
    return direction
