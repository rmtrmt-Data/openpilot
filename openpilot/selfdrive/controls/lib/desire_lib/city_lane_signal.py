"""Wait for the current stock-navigation city maneuver's native indicator."""
import math

from openpilot.selfdrive.carrot.k8_clock import boottime_ns_to_monotonic_s
from openpilot.selfdrive.controls.lib.desire_lib.atc_lanes import AtcLanePolicy, CITY_PRE_LANE_MAX_DIST_M


OCCUPIED_LANE_SIGNAL_LOOKAHEAD_S = 16.
SIGNAL_EDGE_MEMORY_S = .35
SIGNAL_WIDTH_MEMORY_S = .4
SIGNAL_WIDTH_FLOOR_M = 2.35


def city_signal_direction(cs, nav, pre_lane_enabled):
  if (not getattr(nav, 'vehicleNaviAtcActive', False) or getattr(nav, 'externalRouteActive', False) or
      AtcLanePolicy._controlled_access_road(cs)):
    return 0
  side = getattr(nav, 'xTurnInfo', 0)
  distance = getattr(nav, 'xDistToTurn', 0.)
  if side not in (1, 2) or not math.isfinite(distance) or distance <= 0.:
    return 0
  name = 'left' if side == 1 else 'right'
  if nav.atcType == 'atc ' + name:
    return side
  if pre_lane_enabled and nav.atcType == 'turn ' + name + ' prepare' and distance <= CITY_PRE_LANE_MAX_DIST_M:
    lane, count = cs.vehicleNaviCurrentLane, cs.vehicleNaviLaneCount
    if 1 <= lane <= count < 15 and lane != (1 if side == 1 else count):
      return side
  return 0


class CityLaneSignal:
  def __init__(self):
    self.request_ns = 0
    self.direction = 0
    self.blocked_direction = 0
    self.hold_id = None
    self.first_light = self.last_light = self.last_update = self.last_speed = self.distance = 0.
    self.last_traffic = -math.inf
    self.last_open_edge = self.last_open_lane = -math.inf
    self.turn_distance = self.turn_source = 0

  def end(self, *, cancelled):
    if cancelled:
      self.blocked_direction = self.direction
    self.request_ns = self.direction = 0
    self.hold_id = None
    self.first_light = self.last_light = self.distance = 0.
    self.last_traffic = -math.inf
    self.last_open_edge = self.last_open_lane = -math.inf

  def update(self, now, direction, cs, isolation, feedback, turn_distance):
    if self.blocked_direction == direction:
      return False
    lamps = int(cs.leftBlinker) | (int(cs.rightBlinker) << 1)
    if not self.request_ns:
      # Never inherit an indication already in progress, even on the same side.
      if lamps or cs.blinkerLamp:
        return False
      self.direction = direction
      self.request_ns = int(now * 1e9)
      self.last_update, self.last_speed = now, cs.vEgo
      self.turn_distance, self.turn_source = turn_distance, cs.vehicleNaviTurnSource
      return False

    dt = now - self.last_update
    self.last_update = now
    if (not 0 <= dt <= .2 or now - self.request_ns * 1e-9 >= 8. or self.direction != direction or
        turn_distance > self.turn_distance + 30. or cs.vehicleNaviTurnSource != self.turn_source or
        lamps not in (0, direction) or cs.blinkerLamp not in (0, direction)):
      self.end(cancelled=True)
      return False
    self.turn_distance = turn_distance

    record = feedback if isinstance(feedback, dict) else {}
    stamp, receipt = record.get('stamp'), record.get('city_lane_signal')
    confirmed = (type(stamp) in (int, float) and 0 <= now - stamp < .2 and record.get('mode') == 2 and
                 isinstance(receipt, dict) and type(receipt.get('request')) is int and receipt['request'] == self.request_ns and
                 receipt.get('direction') == ('left' if direction == 1 else 'right') and isinstance(receipt.get('id'), str) and
                 0 < len(receipt['id']) <= 100 and isolation & direction)
    if self.hold_id and (not confirmed or receipt['id'] != self.hold_id):
      self.end(cancelled=True)
      return False
    if confirmed:
      self.hold_id = receipt['id']
      if cs.blinkerLamp == direction:
        self.last_light = now
        if not self.first_light:
          self.first_light = now
      if self.first_light and now - self.last_light >= 1.:
        self.end(cancelled=True)
        return False
      if self.first_light and now > self.first_light:
        self.distance += .5 * (self.last_speed + cs.vEgo) * dt
    self.last_speed = cs.vEgo
    return bool(self.first_light and now - self.first_light >= 2. and self.distance >= 30.)

  def candidate(self, cs, side, direction, now, turn_distance, front_clear, near):
    """Physical indication may precede the gap opening. Steering checks its full admission separately."""
    lane, count = cs.vehicleNaviCurrentLane, cs.vehicleNaviLaneCount
    outermost = 1 <= lane <= count < 15 and lane == (1 if direction == 1 else count)
    bsd = (cs.leftBlindspot or cs.leftBlindspotOem) if direction == 1 else (
      cs.rightBlindspot or cs.rightBlindspotOem or cs.tbtRightRearBlocked)
    line_time = boottime_ns_to_monotonic_s(cs.laneLineInfoMonoTime, now)
    # Traffic alongside can obscure the far boundary. Only use it to announce intent near the turn,
    # with positive target-side geometry, a current white dashed boundary and corroborating traffic.
    traffic = side.object_detected_count > 0 or front_clear is False
    if traffic:
      self.last_traffic = now
    same_request = self.request_ns and self.direction == direction
    # Only bridge a small width dip after physical light confirmation, never arm or steer on memory.
    if same_request and side.lane_available and side.lane_change_available_geom:
      self.last_open_lane = now
    width_dip = (same_request and self.first_light and not side.lane_available and side.lane_change_available_geom and
                 0 <= now - self.last_open_lane <= SIGNAL_WIDTH_MEMORY_S and
                 SIGNAL_WIDTH_FLOOR_M <= side.lane_width < math.inf)
    # A departing object and the adjacent boundary use different filters. Bridge their brief handoff
    # only while this request still has fresh geometry and the same dashed boundary.
    traffic_clearing = same_request and 0 <= now - self.last_traffic <= .4
    obscured_lane = (near and turn_distance <= min(200., OCCUPIED_LANE_SIGNAL_LOOKAHEAD_S * cs.vEgo) and
                     side.lane_line_info_raw in (10, 15) and (traffic or traffic_clearing))
    # The adjacent vehicle can briefly mask the model's road edge. During an existing indication,
    # keep it through a short loss or the edge filter's recovery while that vehicle is still detected.
    # This exception requires an unavailable lane and hence cannot satisfy the steering admission.
    near_edge, far_edge = side.dist_to_edge, side.dist_to_edge_far
    usable_edges = 0 < near_edge < math.inf and 0 < far_edge < math.inf
    if side.lane_change_available_geom or (usable_edges and min(near_edge, far_edge) > 2.5):
      self.last_open_edge = now
    keep_lamp = (same_request and obscured_lane and usable_edges and not side.lane_available and side.object_detected_count > 0 and
                 0 <= now - self.last_open_edge <= SIGNAL_EDGE_MEMORY_S)
    return (0 < turn_distance and cs.canValid and math.isfinite(cs.vEgo) and str(cs.gearShifter) == 'drive' and
            cs.turnSignalDriverValid and cs.turnSignalDriverDirection == 0 and not cs.blinkerLever and not cs.steeringPressed and
            not cs.steerFaultTemporary and not cs.steerFaultPermanent and not cs.cruiseCancelState and
            not cs.naviTunnel and not cs.naviRoundabout and cs.tbtRearInputsAvailable and not bsd and
            not outermost and (side.lane_available or obscured_lane or width_dip) and (side.lane_change_available_geom or keep_lamp) and
            side.lane_line_info_raw in (10, 15, 30, 35) and
            line_time > 0 and 0 <= now - line_time < .35)
