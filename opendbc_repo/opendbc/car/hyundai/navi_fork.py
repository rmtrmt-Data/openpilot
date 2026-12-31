"""Decode paired ADASIS branches and qualify optional stock navigation guidance."""
import math
from collections import deque
from dataclasses import dataclass
from statistics import median
from time import monotonic_ns
from typing import NamedTuple

SEC = 1_000_000_000
EMPTY_READ_GRACE = SEC // 10
MAX_OFFSET = 2500
PAIR_WINDOW = 8 * SEC
NODE_MARGIN = 20.0
ATC_MIN_AGE = SEC  # let nearby and contradictory records arrive
ATC_MAX_AGE = 120 * SEC
ATC_MAX_DISTANCE = 2000.0


@dataclass(frozen=True)
class ForkProtocol:
  hda: int
  position: int
  segment: int
  alt_segment: int
  stub: int
  curve: int
  alt_curve: int
  path: int
  alt_path: int
  atc_fow: int | None = None  # validated form of way for both branches
  display_exit_fow: tuple[int, int] | None = None  # selected exit, straight alternative


@dataclass(frozen=True)
class Observation:
  node: float
  distance: float
  side: str
  delta: float
  selected_radius: float | None
  other_radius: float | None
  atc_eligible: bool = False
  selected_angle: float = 0.
  display_exit: bool = False

  def can_display(self, state):
    if self.atc_eligible:
      return True
    # A straight-through alternative is a screen-only hint. Do not retain it
    # during reroutes or use it to decorate an existing turn instruction.
    return (self.display_exit and state.vehicleNaviControlledAccessRoad and
            state.vehicleNaviCurveRouteActive and state.vehicleNaviCurveRouteState == 1 and
            ((state.vehicleNaviTurnSource == 2 and state.vehicleNaviTurnInfo == -1) or state.vehicleNaviTurnSource == 3))


class _ForkPoint(NamedTuple):
  node: float
  delta: float
  stamp: int
  atc: bool
  angle: float
  display_exit: bool


@dataclass(frozen=True)
class Part:
  stamp: int
  node: float
  kind: str
  road: int  # FOW and lane count, packed in the same order in SEGMENT and STUB
  angle: float = 0.0


class ForkObserver:
  """Match two branches against their own segment records in travelled metres."""

  def __init__(self, protocol: ForkProtocol):
    self.p = protocol
    self.addresses = frozenset((protocol.hda, protocol.position, protocol.segment, protocol.alt_segment,
                                protocol.stub, protocol.curve, protocol.alt_curve))
    self.last_time = self.hda = self.position = 0
    self.last_receive_ns = 0
    self.distance = 0.0
    self.parts = deque(maxlen=64)
    self.points = deque(maxlen=16)
    self.curves = deque(maxlen=192)
    self.seen = {}
    self.reported = None
    self._clear()

  def _clear(self):
    self._display_node = None
    self._display_curves = None
    self._display_until = 0
    self.waiting_for_can = False
    self.route = 0
    self.parts.clear()
    self.points.clear()
    self.curves.clear()
    self.seen.clear()

  def _within_read_grace(self, received, stamp):
    return (0 <= received - self.last_receive_ns < EMPTY_READ_GRACE and
            0 <= stamp - self.last_time < EMPTY_READ_GRACE)

  def _empty_read(self, received, stamp, distance):
    if self.points and distance + 1 >= self.distance and self._within_read_grace(received, stamp):
      # Keep completed forks only. Require a whole new burst to form another pair.
      self.parts.clear()
      self.seen.clear()
      self.waiting_for_can = True
    else:
      self._clear()
      self.hda = self.position = 0

  def _pair(self, part):
    self.parts.append(part)
    pieces = {}
    for old in reversed(self.parts):
      if part.stamp - old.stamp > PAIR_WINDOW:
        break
      if abs(old.node - part.node) < NODE_MARGIN:
        pieces.setdefault(old.kind, old)
    if len(pieces) != 4 or not self.route:
      return
    a, b = pieces["selected"], pieces["other"]
    if any(x.road >> 4 in (0, 15) or x.road & 15 == 15 for x in pieces.values()):
      return
    if (max(x.node for x in pieces.values()) - min(x.node for x in pieces.values()) >= NODE_MARGIN or
        a.road != pieces["segment"].road or b.road != pieces["alt_segment"].road):
      return
    delta = a.angle - b.angle
    if max(abs(a.angle), abs(b.angle)) > 60 or not 5 <= abs(delta) <= 75:
      return
    # A relative angle alone can describe two bends on the same side. Only
    # use a shallow split straddling straight ahead on the verified road type.
    eligible = ((a.road & 15) == (b.road & 15) == self.p.atc_fow and a.angle * b.angle < 0 and abs(delta) < 45)
    # Both STUBs have matched their respective SEGMENTs above. Only show
    # a selected exit, never invert a through-route into a turn instruction.
    exit_pair = ((a.road & 15, b.road & 15) == self.p.display_exit_fow and b.angle == 0 and abs(delta) < 45)
    for idx, point in enumerate(self.points):
      if abs(point.node - a.node) < NODE_MARGIN:
        # Repetition cannot drag a target forward or restore a conflicted direction.
        if delta * point.delta <= 0:
          self.points[idx] = point._replace(delta=0., atc=False, display_exit=False)
        elif (point.atc and not eligible) or (point.display_exit and not exit_pair):
          self.points[idx] = point._replace(atc=False, display_exit=False)
        return
    self.points.append(_ForkPoint(a.node, delta, part.stamp, eligible, a.angle, exit_pair))

  def _frame(self, stamp, addr, data):
    p = self.p
    if len(data) != 8:
      self._clear()
      self.hda = self.position = 0
      return
    raw = int.from_bytes(data, "little")
    offset, path = raw & 8191, (raw >> 13) & 63
    if addr == p.hda:
      self.hda = stamp if raw & 7 != 7 else 0
      if not self.hda:
        self._clear()
      return
    if addr == p.position:
      self.position = stamp if offset != 8191 and (raw >> 21) & 511 < 510 else 0
      if not self.position:
        self._clear()
      return
    if raw == 0xffffffffffffffff:  # padding, never evidence of route liveness
      return
    if addr == p.segment:
      if (raw >> 22) & 3 != 1 or path != p.path or offset == 8191:
        self._clear()
        return
      self.route = stamp
    if offset > MAX_OFFSET:
      return
    key = (addr, raw)
    if key in self.seen and stamp - self.seen[key] < SEC // 5:
      return
    if len(self.seen) >= 128:
      self.seen.pop(next(iter(self.seen)))
    self.seen[key] = stamp
    node = self.distance + offset
    if addr == p.segment:
      self._pair(Part(stamp, node, "segment", data[4]))
    elif addr == p.alt_segment and path == p.alt_path and (raw >> 22) & 3 == 0:
      self._pair(Part(stamp, node, "alt_segment", data[4]))
    elif addr == p.stub and path == p.path:
      kind = {(169, 0): "selected", (73, 1): "other"}.get((data[3], (raw >> 21) & 7))
      if kind is None:
        return
      if not data[4] & 8:
        self._clear()
        return
      angle = ((data[5] ^ 128) - 128) * 1.40625
      self._pair(Part(stamp, node, kind, data[6], angle))
    elif (addr, path) in ((p.curve, p.path), (p.alt_curve, p.alt_path)) and (raw >> 53) & 31 == 1:
      code, span = (raw >> 33) & 1023, ((raw >> 23) & 1023) * 2
      radius = round((code - 511) * 3.8, 1)
      if 0 < code < 1023 and 10 <= span <= 500 and 25 <= abs(radius) <= 1800:
        self.curves.append((node, path, radius, stamp))
        self._display_until = 0

  def update(self, packets, *, bus, distance, speed, driving, valid, explicit_tbt):
    if not (valid and driving and math.isfinite(distance) and math.isfinite(speed)) or explicit_tbt:
      self._clear()
      self.hda = self.position = 0
      return None
    received = monotonic_ns()
    if not packets:
      self._empty_read(received, self.last_time, distance)
      return None
    if not isinstance(packets[0], (list, tuple)):
      packets = (packets,)
    now = packets[-1][0]
    if now <= 0 or now < self.last_time or now - self.last_time > SEC or distance + 1 < self.distance:
      self._clear()
      self.hda = self.position = self.last_time = 0
      self.distance = distance
    self.distance = max(self.distance, distance)
    for stamp, frames in packets:
      if stamp < self.last_time or not 0 < stamp <= now or now - stamp > SEC:
        self._clear()
        self.hda = self.position = 0
        return None
      if not frames:
        self._empty_read(received, stamp, distance)
        continue
      if self.waiting_for_can and (stamp <= self.last_time or not self._within_read_grace(received, stamp)):
        self._clear()
        self.hda = self.position = 0
      self.waiting_for_can = False
      self.last_receive_ns = received
      self.last_time = stamp
      if (self.hda and stamp - self.hda > 2 * SEC) or (self.position and stamp - self.position > SEC):
        self._clear()
      for addr, data, src in frames:
        if src == bus and addr in self.addresses:
          self._frame(stamp, addr, data)
    if not packets[-1][1]:
      return None
    if not (self.hda and self.position and now - self.hda <= 2 * SEC and now - self.position <= SEC):
      self._clear()
      return None
    if self.route and now - self.route > 600 * SEC:
      self._clear()
    if speed < 15 / 3.6 or not self.route or not self.points:
      return None
    best = min((pt for pt in self.points if pt.node >= self.distance - 30 and now - pt.stamp <= 600 * SEC), default=None)
    if best is None or not best.delta:
      return None
    node, delta = best.node, best.delta
    ready = (ATC_MIN_AGE <= now - best.stamp <= ATC_MAX_AGE and 0 < node - self.distance <= ATC_MAX_DISTANCE
             and not any(0 < abs(pt.node - node) < 60 for pt in self.points))

    def radius(path):
      return min((r for goal, p, r, ts in self.curves if p == path and -30 <= goal - node < 190 and now - ts <= 600 * SEC),
                 key=abs, default=None)

    return Observation(node, node - self.distance, "right" if delta > 0 else "left", delta, radius(self.p.path), radius(self.p.alt_path),
                       best.atc and ready, best.angle, best.display_exit and ready)

  def display_curves(self, obs):
    """Two bounded display profiles from the same confirmed node, in selected/other order."""
    if obs is None or not (obs.atc_eligible or obs.display_exit) or not 0 < obs.distance <= 110:
      return None
    if self._display_node == obs.node and self.last_time < self._display_until:
      return self._display_curves

    groups = {self.p.path: {}, self.p.alt_path: {}}
    self._display_node = obs.node
    self._display_curves = None
    self._display_until = self.last_time + ATC_MAX_AGE
    for node, path, radius, stamp in self.curves:
      offset = node - obs.node
      if -7.5 <= offset <= 128 and 0 <= self.last_time - stamp < ATC_MAX_AGE:
        groups[path].setdefault(round(offset), []).append(-100000. / radius)
        self._display_until = min(self._display_until, stamp + ATC_MAX_AGE)

    profiles = []
    for group in groups.values():
      if not group or min(group) > 32 or max(group) < 23:
        return None
      knots = sorted((x, median(values)) for x, values in group.items())
      samples = []
      i = 0
      for x in range(0, 91, 10):
        while i + 1 < len(knots) and knots[i + 1][0] <= x:
          i += 1
        x0, value = knots[i]
        if x > x0 and i + 1 < len(knots):
          x1, next_value = knots[i + 1]
          value += (next_value - value) * (x - x0) / (x1 - x0)
        samples.append(round(value))
      profiles.append(samples)
    self._display_curves = tuple(profiles)
    return self._display_curves

  def atc_turn(self, obs, state, route_path, *, allow_display_exit=False):
    """Only fill an otherwise empty horizon instruction. No synthetic exit icon or lane index."""
    admitted = obs is not None and (obs.atc_eligible or (allow_display_exit and obs.display_exit and state.vehicleNaviControlledAccessRoad))
    if (not admitted or route_path != self.p.path or not state.vehicleNaviCurveRoadAllowed or
        not state.vehicleNaviCurveRouteActive or state.vehicleNaviCurveRouteState != 1 or
        state.vehicleNaviTurnSource != 2 or state.vehicleNaviTurnInfo != -1):
      return None
    return (3 if obs.side == "left" else 4), obs.distance

  def transition(self, obs):
    """Only log a new node, direction or radius, not a 100 Hz stream."""
    if obs is None and self.waiting_for_can:
      return None
    key = (obs.node, obs.side, obs.selected_radius, obs.other_radius) if obs else None
    if key != self.reported:
      self.reported = key
      if obs is None:
        return "VehicleNaviForkShadow cleared"
      return (f"VehicleNaviForkShadow side={obs.side} distance_m={obs.distance:.1f} delta_deg={obs.delta:.2f} "
              f"selected_radius_m={obs.selected_radius} other_radius_m={obs.other_radius}")
    return None
