"""Bounded continuation of confirmed speed bumps on sparse SEGMENT streams."""
import math

from opendbc.car import structs


# Keep offsets only for a short urban horizon. Neither padding, POSITION nor
# another route announcement renews a profile's original receipt.
MAX_PREVIEW_M = 500.
MAX_AGE_NS = 60_000_000_000
APPROACH_M = 80.
TURN_MARGIN_M = 20.


class RouteBumps:
  def __init__(self, path):
    self.path = path
    self.clear()

  def clear(self):
    self.last_time = self.last_distance = None
    self.approach_heading = 0.
    self.pending = []
    self.active = None
    self.heading = self.low = self.high = 0.

  def remember(self, event, timestamp, offset):
    if offset > MAX_PREVIEW_M or event is None:
      return
    # Keep references so cancelling a live event also cancels its continuation.
    # Duplicate profiles cannot extend the lifetime or undo driver cancellation.
    if any(old is event for _, old in self.pending):
      return
    self.pending = [(ts, old) for ts, old in self.pending if abs(old['target'] - event['target']) >= 20.]
    self.pending.append((timestamp, event))
    self.pending.sort(key=lambda pair: pair[1]['target'])
    del self.pending[16:]

  def update(self, now, distance, cs, turn, *, live):
    previous, odo = self.last_time, self.last_distance
    self.last_time, self.last_distance = now, distance
    if not self.pending:
      return
    dt = 0. if previous is None else (now - previous) * 1e-9
    if (not live or turn.path != self.path or turn.explicit_tbt_seen or not 0 <= dt <= 0.25 or
        not all(math.isfinite(x) for x in (cs.vEgo, distance, cs.yawRate, cs.steeringAngleDeg)) or
        (odo is not None and not -0.5 <= distance - odo <= 1. + 30. * dt) or
        cs.gearShifter != structs.CarState.GearShifter.drive or cs.vEgo < -0.1 or cs.vEgo > 60 / 3.6 or
        cs.blinkerLever or abs(cs.steeringAngleDeg) > 75 or abs(cs.yawRate) > 0.30 or
        # A lamp alone can be ATC preparing for the selected turn after the bump.
        (cs.leftBlinker and cs.vehicleNaviTurnInfo != 1) or (cs.rightBlinker and cs.vehicleNaviTurnInfo != 2)):
      self.clear()
      return

    self.heading += cs.yawRate * dt
    self.low, self.high = min(self.low, self.heading), max(self.high, self.heading)
    if self.high - self.low > math.radians(55):
      self.clear()
      return

    # A reset and reselection of the same numeric path still starts a new trip.
    # Never project a bump past the first selected turn or an exit.
    stop = min((p['target'] - TURN_MARGIN_M for p in turn.points), default=math.inf)
    for point in cs.vehicleNaviExitPoints:
      if point.distance >= -5.:
        stop = min(stop, distance + point.distance - TURN_MARGIN_M)
    if cs.vehicleNaviJunctionType:
      stop = min(stop, distance + cs.vehicleNaviJunctionDistance - TURN_MARGIN_M)
    self.pending = [(ts, e) for ts, e in self.pending if turn.reset_time < ts and 0 <= now - ts <= MAX_AGE_NS
                    and not e.get('cancelled') and distance < e['target'] < stop]
    old, self.active = self.active, None
    if not self.pending:
      self.clear()
      return

    ts, nearest = self.pending[0]
    remaining = nearest['target'] - distance
    if remaining > APPROACH_M:
      return

    # Only a subsequent real SEGMENT and a known selected maneuver beyond
    # the bump corroborate the path. Wait out intervening junctions. Do not
    # suddenly introduce a missed target in the last few car lengths.
    if (turn.route_time <= ts or cs.vehicleNaviTurnSource != 2 or cs.vehicleNaviTurnInfo not in (1, 2) or
        cs.vehicleNaviTurnDistance <= remaining + TURN_MARGIN_M or
        any(node <= nearest['target'] for node in turn.intersections)):
      if old is nearest:
        self.clear()
      return
    if old is not nearest and remaining < max(30., cs.vEgo * 3.5):
      self.pending.pop(0)
      if not self.pending:
        self.clear()
      return

    # Do not follow a diverging car through a junction while waiting for a
    # reroute. Reject even a gentle sustained change in the final approach.
    if old is not nearest:
      self.approach_heading = self.heading
    if abs(cs.yawRate) > math.radians(2.5) or abs(self.heading - self.approach_heading) > math.radians(3):
      self.clear()
      return
    self.active = nearest
