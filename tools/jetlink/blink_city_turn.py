"""Optional, lamp-only lead for an approaching stock-navigation city turn."""
from collections import namedtuple
import math


_Approach = namedtuple('_Approach', 'time epoch target angle distance limit')


def lead_distance(params, angle, speed):
  magnitude = abs(angle)
  if not 45 <= magnitude <= 135 or not math.isfinite(speed):
    return 0.
  band = 'Shallow' if magnitude < 65 else 'Normal' if magnitude <= 105 else 'Sharp'
  meters = params.get_int('VehicleNaviAtcSignal' + band)
  if not 60 <= meters <= 120:
    return 0.
  # Six seconds at the current approach speed, bounded by the city-only lookahead.
  return min(120., max(float(meters), 6. * speed))


class CityTurnLead:
  """Only announce a threshold crossing. The genuine ATC cue still owns the turn."""
  def __init__(self):
    self.previous = None
    self.started = self.handover = None
    self.quiet_until = 0.
    self.last_target = None

  def update(self, now, params, cs, nav, meta, travel, *, allowed, hold, peer_ready):
    prev, self.previous = self.previous, None
    started, self.started = self.started, None
    handover, self.handover = self.handover, None
    if not params.get_bool('VehicleNaviAtcAngleSignal'):
      return None
    # Do not relight immediately after a manual or city lane signal was withdrawn.
    if (cs.blinkerLever or cs.turnSignalDriverDirection or (meta is not None and meta.cityLaneSignalRequestMonoTime) or
        (started is None and (hold or cs.blinkerLamp or cs.leftBlinker or cs.rightBlinker))):
      self.quiet_until = now + 3.
    if not allowed or travel is None:
      return None
    side = cs.vehicleNaviTurnInfo
    angle = getattr(cs, 'vehicleNaviTurnAngle', 0.)
    distance = cs.vehicleNaviTurnDistance
    if (not nav.vehicleNaviAtcActive or nav.externalRouteActive or cs.vehicleNaviTurnSource != 2 or
        side not in (1, 2) or nav.xTurnInfo != side or (angle < 0) != (side == 1) or
        not 45 <= abs(angle) <= 135 or not 0 < distance <= 250 or
        not math.isfinite(nav.xDistToTurn) or abs(nav.xDistToTurn - distance) > 10. or
        cs.vehicleNaviControlledAccessRoad or cs.naviMotorway or cs.naviTunnel or cs.naviRoundabout or
        not cs.canValid or cs.canTimeout or str(cs.gearShifter) != 'drive' or cs.brakePressed or
        cs.steerFaultTemporary or cs.steerFaultPermanent or not cs.turnSignalDriverValid or
        cs.blinkerLever or cs.turnSignalDriverDirection or cs.blinkerLamp not in (0, side) or
        (cs.rightBlinker if side == 1 else cs.leftBlinker) or
        meta.cityLaneSignalRequestMonoTime or str(meta.autoTurnSignal) != 'none' or
        str(meta.laneChangeState) not in ('off', 'preLaneChange')):
      return None
    lane, count = cs.vehicleNaviCurrentLane, cs.vehicleNaviLaneCount
    if 1 <= lane <= count < 15 and lane != (1 if side == 1 else count):
      return None
    if ((cs.vehicleNaviJunctionType and 0 <= cs.vehicleNaviJunctionDistance < distance - 15.) or
        any(-5 < p.distance < distance - 15. for p in cs.vehicleNaviExitPoints)):
      return None
    direction = 'left' if side == 1 else 'right'
    if nav.atcType != 'atc ' + direction:
      # The normal turn cue travels via selfdriveState one or more cycles after carrotMan.
      # Bridge only a live same-direction lamp; a delayed cue cannot start this signal.
      if started is None or nav.atcType != 'turn ' + direction:
        return None
      self.handover = now if handover is None else handover
      if now - self.handover >= .35:
        return None
    elif handover is not None:
      return None
    limit = lead_distance(params, angle, cs.vEgo)
    if not limit:
      return None
    epoch, travelled = travel
    target = travelled + distance
    if not math.isfinite(target) or not math.isfinite(cs.steeringAngleDeg):
      return None
    self.previous = _Approach(now, epoch, target, angle, distance, limit)
    if (prev is None or not 0 < now - prev.time <= .35 or epoch != prev.epoch or
        abs(target - prev.target) > 5. or prev.angle != angle):
      return None

    if started is None:
      # No late join on restart, stale data, manual signal, or engagement inside the window.
      if self.last_target and epoch == self.last_target[0] and abs(target - self.last_target[1]) < 15.:
        return None
      if (now < self.quiet_until or not peer_ready or hold or cs.leftBlinker or cs.rightBlinker or cs.blinkerLamp or
          cs.steeringPressed or abs(cs.steeringAngleDeg) >= 30 or cs.vEgo < 1. or
          not (prev.distance > prev.limit and distance <= limit and distance < prev.distance)):
        return None
      self.started = (now, target)
      self.last_target = epoch, target
    else:
      if (not hold or hold.get('source') != 'turn' or hold.get('direction') != direction or
          now - started[0] >= 30. or abs(target - started[1]) > 10. or
          (cs.steeringPressed and cs.steeringTorque * (1 if side == 1 else -1) < 0)):
        return None
      self.started = started
    return 'turn', direction
