"""K8 stock navigation curve and right-exit speed previews."""

from collections import deque
from math import isfinite, sqrt
from typing import NamedTuple

from openpilot.selfdrive.carrot.server.services.stock_navi_probe import MOTION_GAP_NS, NS, PADDING, SEGMENT, STUB
from openpilot.selfdrive.carrot.stock_curve_forks import StockCurveForks
from openpilot.selfdrive.carrot.stock_navi_shadow import PASSED_TOLERANCE_M


ROAD, POSITION, PROFILE, BRANCH_PROFILE = 0x4A3, 0x4B4, 0x4BA, 0x4DC
RAMP_ADDRESSES = frozenset((ROAD, POSITION, PROFILE, BRANCH_PROFILE, SEGMENT, STUB))
MOTION_TIMEOUT_NS = 200_000_000
ROAD_TIMEOUT_NS = 2 * NS
PROFILE_TIMEOUT_NS = 240 * NS
ROUTE_TIMEOUT_S = 90
FORK_TIMEOUT_S = 150
FORK_LOOKAHEAD_M = 500
EXIT_MATCH_M = 60  # A taper start and the gore are distinct map anchors.
ENTRY_MATCH_M = 40
ENTRY_CONFIRM_M = 90
RAMP_LOOKAHEAD_M = 210
RAMP_HOLD_NS = 18 * NS
CAMERA_HOLD_NS = 600_000_000

# EV4's existing CAN curve speed table, restricted to observed K8 ramp radii.
CURVE_RADII = (360, 265, 190, 135, 85, 55)
CURVE_SPEEDS = (90, 80, 70, 60, 50, 40)
PREVIEW_RADII = (800, 670, 560, 440, *CURVE_RADII, 30, 25)
PREVIEW_SPEEDS = (150, 120, 110, 100, *CURVE_SPEEDS, 15, 5)
PREVIEW_MAX_DISTANCE_M = 500
PREVIEW_DECEL_LIMIT = 0.8  # m/s² used for the approach envelope, not a brake command
PREVIEW_TARGET_LEAD_S = 3.0  # EV4 preview reaches the target before the curve
PREVIEW_LINKS = (1, 2, 3)
RMTA_PREVIEW_LINKS = (0, 1, 2, 3, 5, 6)
RMTA_ROUTE_TIMEOUT_S = 240
RMTA_POSITION_TIMEOUT_NS = 2_500_000_000
RMTA_TARGET_LAT_ACCEL = 1.90
RMTA_PREVIEW_DECEL_LIMIT = 0.95
RMTA_PREVIEW_TARGET_LEAD_S = 1.5
PROFILE_MATCH_M = 35  # Path-9 and re-issued path-8 anchors use independent offsets.


class Motion(NamedTuple):
  ns: int
  speed: float
  distance: float


class Profile(NamedTuple):
  ns: int
  anchor: float
  span: float
  code: int


class Road(NamedTuple):
  ns: int
  link: int
  fork: int


class ConfirmedCurve(NamedTuple):
  profile: Profile
  received_at_m: float
  end_m: float


class StockNaviRamp:
  """Combine route geometry, a live road hint, and independent driver/path intent."""

  def __init__(self):
    self._allow_link5 = False
    self.reset()

  def set_allow_link5(self, allow: bool):
    self._allow_link5 = bool(allow)

  def _preview_links(self):
    return RMTA_PREVIEW_LINKS if self._allow_link5 else PREVIEW_LINKS

  def has_upcoming_curve(self, now_ns, lookahead_m=150.0):
    """Step 60: True if another curve anchor lies within lookahead_m (prevents S-curve Apex-Unwind hunting)."""
    if not self._motion or not 0 <= now_ns - self._motion[-1].ns <= MOTION_TIMEOUT_NS:
      return False
    sample = self._motion[-1]
    distance = sample.distance + sample.speed * (now_ns - sample.ns) / NS
    for r in self._preview_curves:
      if 0 <= now_ns - r.ns <= PROFILE_TIMEOUT_NS and distance + 5.0 < r.anchor <= distance + lookahead_m:
        if abs(r.code - 511) >= 6:
          return True
    for c in self._confirmed:
      r = c.profile
      if 0 <= now_ns - r.ns <= PROFILE_TIMEOUT_NS and distance + 5.0 < r.anchor <= distance + lookahead_m:
        return True
    return False

  def reset(self):
    self._motion = deque(maxlen=128)
    self._pending = deque(maxlen=32)
    self._last_frame = {}
    self._road = None
    self._route_key = None
    self._exits = deque(maxlen=16)
    self._curves = deque(maxlen=64)
    self._preview_curves = deque(maxlen=128)
    self._preview_route_ns = None
    self._position_ns = None
    self._branch_profiles = deque(maxlen=64)
    self._confirmed = deque(maxlen=16)
    self._forks = StockCurveForks()
    self._profile_route_key = None
    self._profile_route_ns = None
    self._refresh_started = None
    self._clear_preview_fork()
    self._clear_intent()

  def _clear_intent(self):
    self._exit = None
    self._entered = None
    self._last_camera_ns = None

  def _clear_preview_fork(self):
    self._preview_fork = None
    self._preview_entered_fork = None
    self.preview_missed_fork = False

  def _reset_motion(self):
    # An invalid motion sample does not establish a new navigation route.
    missed_fork = self.preview_missed_fork
    self.reset()
    self.preview_missed_fork = missed_fork

  def update_motion(self, ns, speed_mps, valid):
    previous = self._motion[-1] if self._motion else None
    if ns < 0 or not valid or not isfinite(speed_mps) or not -0.01 <= speed_mps <= 100:
      self._reset_motion()
      return
    if previous is not None and ns <= previous.ns:
      return
    if previous is not None and ns - previous.ns > MOTION_GAP_NS:
      self._reset_motion()
      previous = None
    speed = max(0., speed_mps)
    distance = previous.distance + (speed + previous.speed) * (ns - previous.ns) / (2 * NS) if previous else 0.
    self._motion.append(Motion(ns, speed, distance))
    while self._pending and self._pending[0][0] <= ns:
      self._consume(*self._pending.popleft())

  def update_frame(self, ns, address, bus, data):
    if ns < 0 or bus != 0 or address not in RAMP_ADDRESSES or len(data) != 8 or data == PADDING:
      return
    previous = self._last_frame.get(address)
    if previous is not None and ns < previous:
      return
    self._last_frame[address] = ns
    if self._motion and ns <= self._motion[-1].ns:
      self._consume(ns, address, data)
    elif len(self._pending) < self._pending.maxlen:
      self._pending.append((ns, address, data))
    else:
      self._reset_motion()

  def _distance_at(self, ns):
    if not self._motion or ns < self._motion[0].ns:
      return None
    following = self._motion[-1]
    for sample in reversed(self._motion):
      if sample.ns == ns:
        return sample.distance
      if sample.ns < ns:
        return sample.distance + (following.distance - sample.distance) * (ns - sample.ns) / (following.ns - sample.ns)
      following = sample
    return None

  def _consume(self, ns, address, data):
    distance = self._distance_at(ns)
    if distance is None:
      return
    if address == STUB:
      self._forks.update(ns, distance, data)
      if self._confirmed:
        self._limit_confirmed_curves(ns)
      return
    if address == ROAD:
      road = Road(ns, data[0] & 7, data[0] >> 3 & 7)
      previous = self._road
      self._road = road
      if (road.link, road.fork) != (2, 0) or previous is None or ns - previous.ns > ROAD_TIMEOUT_NS:
        self._confirmed.clear()
      if not self._allow_link5:
        if road.fork or road.link not in self._preview_links() or (
          previous is not None and (previous.fork or previous.link != road.link or ns - previous.ns > ROAD_TIMEOUT_NS)
        ):
          # Avoid carrying a pre-fork profile through a road/path transition.
          self._preview_curves.clear()
      elif road.link not in self._preview_links() or (previous is not None and ns - previous.ns > ROAD_TIMEOUT_NS):
        self._preview_curves.clear()
      if (self._preview_fork is not None and road.link == 2 and previous is not None
          and (previous.link, previous.fork) in ((0, 1), (1, 2)) and ns - previous.ns <= ROAD_TIMEOUT_NS
          and abs(distance - self._preview_fork) <= ENTRY_MATCH_M):
        self._preview_entered_fork = self._preview_fork
        self._preview_fork = None
      if road.link == 2 and previous and previous.link == 1 and previous.fork == 2 and ns - previous.ns <= ROAD_TIMEOUT_NS:
        if self._exit is not None and abs(distance - self._exit) <= ENTRY_MATCH_M:
          self._entered = ns
      elif road.link != 2:
        self._entered = self._last_camera_ns = None
      return

    bits = int.from_bytes(data, 'little')
    offset, path = bits & 8191, bits >> 13 & 63
    if address == POSITION:
      if offset != 8191 and (path & 31) == 8:
        self._position_ns = ns
      return
    if address == SEGMENT:
      key = (path, bits >> 22 & 3)
      if offset != 8191 and path in (0, 8):
        self._update_profile_route(ns, key)
      if offset == 8191 or key not in ((8, 0), (8, 1), (0, 2)):
        if offset != 8191 and path in (0, 8):
          self._preview_route_ns = None
          self._preview_curves.clear()
          if self._allow_link5:
            self._route_key = None
        return
      if key != self._route_key:
        self._clear_intent()
        self._exits.clear()
        self._curves.clear()
        self._preview_curves.clear()
        self._route_key = key
      if key != (8, 1):
        self._clear_preview_fork()
      self._preview_route_ns = ns if key == (8, 1) else None
      return
    if offset > 2500:
      return
    kind, code = bits >> 53 & 31, bits >> 33 & 1023
    span = (bits >> 23 & 1023) * 2
    row = Profile(ns, distance + offset, span, code)
    if address == PROFILE and path == 8 and kind == 1 and self._confirmed:
      # A new curvature or length at the same path station replaces the old map entry.
      self._confirmed = deque((c for c in self._confirmed if abs(c.profile.anchor - row.anchor) > 3 or
                               (c.profile.code, c.profile.span) == (code, span)), maxlen=self._confirmed.maxlen)
    if address == BRANCH_PROFILE and path == 9 and kind == 1 and self._branch_profiles:
      # Even a replacement straight segment supersedes the old child at this station.
      self._branch_profiles = deque((p for p in self._branch_profiles if abs(p.anchor - row.anchor) > 3),
                                    maxlen=self._branch_profiles.maxlen)
    if (kind == 1 and 80 <= span <= 500 and 30 <= 3.8 * abs(511 - code) <= 120
        and self._profile_route_ns is not None and 0 <= ns - self._profile_route_ns <= ROUTE_TIMEOUT_S * NS):
      if address == BRANCH_PROFILE and path == 9:
        self._branch_profiles.append(row)
      elif address == PROFILE and path == 8:
        self._confirm_profile(row, distance)
    if self._allow_link5 and self._route_key == (8, 1) and address == PROFILE and path == 8:
      if (kind == 1 and 10 <= span <= 500 and 0 < code < 1023 and 25 <= 3.8 * abs(code - 511) < 800
          and self._preview_route_ns is not None and 0 <= ns - self._preview_route_ns <= RMTA_ROUTE_TIMEOUT_S * NS):
        self._remember(self._preview_curves, row)
    if address != PROFILE or self._route_key != (8, 1) or path != 8:
      return
    if kind == 16 and code == 1 and 10 <= span <= 250:
      self._remember(self._exits, row)
    elif kind == 1 and 10 <= span <= 250 and 55 <= 3.8 * (511 - code) <= 300:
      self._remember(self._curves, row)
    if (not self._allow_link5 and not self.preview_missed_fork and kind == 1 and 10 <= span <= 250 and 0 < code < 1023
        and 25 <= 3.8 * abs(code - 511) < 800
        and self._preview_route_ns is not None and 0 <= ns - self._preview_route_ns <= ROUTE_TIMEOUT_S * NS
        and self._road is not None and self._road.link in self._preview_links() and not self._road.fork
        and 0 <= ns - self._road.ns <= ROAD_TIMEOUT_NS):
      self._remember(self._preview_curves, row)

  def _update_profile_route(self, ns, key):
    # The K8 can announce (0,2) briefly while rebuilding the horizon at a
    # fork. Only inert observations survive it; a fresh parent must confirm.
    if key == (0, 2):
      self._confirmed.clear()
      if self._profile_route_ns is not None and ns - self._profile_route_ns > ROUTE_TIMEOUT_S * NS:
        self._branch_profiles.clear()
      self._profile_route_ns = None
      if self._refresh_started is None:
        self._refresh_started = ns
      return
    valid = key in ((8, 0), (8, 1))
    if self._profile_route_key is not None and (not valid or self._profile_route_key != key):
      self._forks = StockCurveForks()
    if (not valid or key != self._profile_route_key
        or (self._refresh_started is not None and ns - self._refresh_started > ROAD_TIMEOUT_NS)
        or (self._profile_route_ns is not None and ns - self._profile_route_ns > ROUTE_TIMEOUT_S * NS)):
      self._branch_profiles.clear()
      self._confirmed.clear()
    self._refresh_started = None
    self._profile_route_key = key if valid else None
    self._profile_route_ns = ns if valid else None

  def _confirm_profile(self, parent, distance):
    road = self._road
    if (road is None or (road.link, road.fork) != (2, 0) or not 0 <= parent.ns - road.ns <= ROAD_TIMEOUT_NS
        or not 0 <= parent.anchor - distance <= PREVIEW_MAX_DISTANCE_M):
      return
    if not any(0 < parent.ns - child.ns <= PROFILE_TIMEOUT_NS and parent.code == child.code and parent.span == child.span
               and abs(parent.anchor - child.anchor) <= PROFILE_MATCH_M for child in self._branch_profiles):
      return
    end = self._forks.limit_end(parent.ns, distance, parent.anchor, parent.anchor + parent.span)
    if end is None or end <= parent.anchor:
      return
    for old in self._confirmed:
      if old.profile.code == parent.code and old.profile.span == parent.span and abs(old.profile.anchor - parent.anchor) <= 3:
        return
    self._confirmed.append(ConfirmedCurve(parent, distance, end))

  def _limit_confirmed_curves(self, ns):
    # A late fork message must still fence an already published map horizon.
    clipped = deque(maxlen=self._confirmed.maxlen)
    for curve in self._confirmed:
      end = self._forks.limit_end(ns, curve.received_at_m, curve.profile.anchor, curve.end_m)
      if end is not None and end > curve.profile.anchor:
        clipped.append(curve._replace(end_m=min(end, curve.end_m)))
    self._confirmed = clipped

  @staticmethod
  def _remember(rows, row):
    for i, old in enumerate(rows):
      if old.code == row.code and abs(old.anchor - row.anchor) <= 3:
        rows[i] = row
        return
    rows.append(row)

  @staticmethod
  def _paired_fork(candidate):
    if (not candidate or candidate['marker'] != 169 or candidate['path'] != 8 or candidate['direction'] != 'right'
        or not 4. <= candidate['angleDeg'] <= 45. or candidate['routeBit'] != 1 or candidate['routeStateAtReception'] != 1
        or not 0 <= candidate['ageS'] <= FORK_TIMEOUT_S or not 0 <= candidate['remainingM'] <= FORK_LOOKAHEAD_M):
      return False
    alternatives = candidate['alternatives']
    return len(alternatives) == 1 and (alternatives[0]['marker'] == 73 and alternatives[0]['routeBit'] == 1
                                       and alternatives[0]['direction'] == 'straight' and alternatives[0]['child'] is not None)

  def _match_exit(self, now_ns, distance, shadow):
    starts = [r.anchor for r in self._exits if 0 <= now_ns - r.ns <= PROFILE_TIMEOUT_NS]
    forks = [distance + row['remainingM'] for row in (shadow['candidate'], *shadow['otherTurns']) if self._paired_fork(row)]
    matches = [fork for fork in forks if any(abs(fork - start) <= EXIT_MATCH_M for start in starts)]
    if not matches or max(matches) - min(matches) > 15:
      return None
    return min(matches)

  @staticmethod
  def _curve_kph(radius, radii=CURVE_RADII, speeds=CURVE_SPEEDS):
    if radius >= radii[0]:
      return speeds[0]
    for i, lower in enumerate(radii[1:], start=1):
      if radius >= lower:
        # The source table is linear in curvature, not radius.
        fraction = (1 / radius - 1 / radii[i - 1]) / (1 / lower - 1 / radii[i - 1])
        return speeds[i - 1] + fraction * (speeds[i] - speeds[i - 1])
    return speeds[-1]

  def _track_preview_fork(self, distance, shadow):
    # Path 8 can contain both branches. Keep the nearest fork position after its
    # stubs expire so an unchanged route heartbeat cannot reintroduce its curves.
    if self._preview_fork is not None and distance > self._preview_fork + PASSED_TOLERANCE_M:
      self._preview_curves.clear()
      self.preview_missed_fork = True
      return
    for row in (shadow.get('candidate'), shadow.get('nearestStub'), *shadow.get('otherTurns', ())):
      if not (row and row['path'] == 8 and row['alternatives'] and 0 <= row['remainingM'] <= PREVIEW_MAX_DISTANCE_M):
        continue
      anchor = distance + row['remainingM']
      if self._preview_entered_fork is not None and abs(anchor - self._preview_entered_fork) <= PASSED_TOLERANCE_M:
        continue
      if self._preview_fork is None or anchor < self._preview_fork:
        self._preview_fork = anchor

  def preview_speed_cap(self, now_ns, shadow, *, enabled, ramp_enabled=False, decel_rate, minimum_kph, post_fork_active=False):
    """Distance envelope for current-route curves and re-confirmed ramp curves."""
    if not self._motion or not 0 <= now_ns - self._motion[-1].ns <= MOTION_TIMEOUT_NS:
      return None
    sample = self._motion[-1]
    distance = sample.distance + sample.speed * (now_ns - sample.ns) / NS
    if not self._allow_link5 and self._route_key == (8, 1) and not self.preview_missed_fork:
      self._track_preview_fork(distance, shadow)
    road = self._road
    if not ((enabled or ramp_enabled) and isfinite(decel_rate) and 0. < decel_rate <= 4.
            and isfinite(minimum_kph) and 0. < minimum_kph < 250.
            and road is not None and road.link in self._preview_links()
            and 0 <= now_ns - road.ns <= ROAD_TIMEOUT_NS):
      return None
    if not self._allow_link5 and (self.preview_missed_fork or road.fork):
      return None
    if self._allow_link5 and self._position_ns is not None and not (0 <= now_ns - self._position_ns <= RMTA_POSITION_TIMEOUT_NS):
      return None
    allow_past_fork = self._allow_link5 or bool(post_fork_active) or (road.link == 2)
    outer = distance + (350.0 if self._allow_link5 else PREVIEW_MAX_DISTANCE_M)
    if self._preview_fork is not None and not allow_past_fork:
      outer = min(outer, self._preview_fork)
    route_ttl_ns = (RMTA_ROUTE_TIMEOUT_S if self._allow_link5 else ROUTE_TIMEOUT_S) * NS
    active_route = enabled and self._preview_route_ns is not None and 0 <= now_ns - self._preview_route_ns <= route_ttl_ns
    nearby = [r for r in self._preview_curves if active_route and 0 <= now_ns - r.ns <= PROFILE_TIMEOUT_NS
              and distance <= r.anchor + r.span and r.anchor <= outer
              and (allow_past_fork or self._preview_fork is None or r.anchor + r.span <= self._preview_fork)]
    eff_decel = min(decel_rate, RMTA_PREVIEW_DECEL_LIMIT if self._allow_link5 else PREVIEW_DECEL_LIMIT)
    eff_lead = RMTA_PREVIEW_TARGET_LEAD_S if self._allow_link5 else PREVIEW_TARGET_LEAD_S
    caps = []
    if (ramp_enabled and road.link == 2 and self._profile_route_ns is not None and
        0 <= now_ns - self._profile_route_ns <= ROUTE_TIMEOUT_S * NS):
      for curve in self._confirmed:
        row = curve.profile
        if (0 <= now_ns - row.ns <= PROFILE_TIMEOUT_NS and distance < curve.end_m and row.anchor <= outer
            and (self._preview_fork is None or curve.end_m <= self._preview_fork)):
          target = max(minimum_kph, self._curve_kph(3.8 * abs(row.code - 511))) / 3.6
          caps.append(self._approach_kph(target, row.anchor - distance, eff_decel))
    for row in nearby:
      radius = 3.8 * abs(row.code - 511)
      # Tight bends and short map knots need nearby evidence of the same sign.
      # Repeated copies and isolated corner nodes do not count as a second point.
      if (row.span < 40 or radius < 135) and not any(
        5 <= abs(row.anchor - other.anchor) <= 100 and (row.code - 511) * (other.code - 511) > 0
        and .5 <= abs(other.code - 511) / abs(row.code - 511) <= 2 for other in nearby
      ):
        continue
      if self._allow_link5:
        target = max(minimum_kph / 3.6, sqrt(RMTA_TARGET_LAT_ACCEL * radius))
        braking_distance = max(0., row.anchor - distance - eff_lead * target)
        caps.append(3.6 * sqrt(target ** 2 + 2. * eff_decel * braking_distance))
      else:
        target = max(minimum_kph, self._curve_kph(radius, PREVIEW_RADII, PREVIEW_SPEEDS)) / 3.6
        caps.append(self._approach_kph(target, row.anchor - distance, eff_decel))
    result = min(caps, default=250.)
    return result if result < 250. else None

  @staticmethod
  def _approach_kph(target_mps, remaining_m, decel_rate):
    braking_distance = max(0., remaining_m - PREVIEW_TARGET_LEAD_S * target_mps)
    return 3.6 * sqrt(target_mps**2 + 2 * decel_rate * braking_distance)

  def _curve_cap(self, now_ns, distance, decel_rate):
    nearby = [(r, 3.8 * (511 - r.code)) for r in self._curves if 0 <= now_ns - r.ns <= PROFILE_TIMEOUT_NS
              and self._exit + 12 <= r.anchor <= self._exit + RAMP_LOOKAHEAD_M]
    available = []
    for row, radius in nearby:
      if distance > row.anchor + row.span:
        continue
      # Adjacent right-curvature samples guard against an isolated erroneous radius.
      if not any(5 <= abs(row.anchor - other.anchor) <= 48 and .5 <= other_radius / radius <= 2
                 for other, other_radius in nearby):
        continue
      target = self._curve_kph(radius) / 3.6
      distance_to_brake = max(0., row.anchor - distance - 2 * target)
      available.append(3.6 * sqrt(target**2 + 2 * decel_rate * distance_to_brake))
    return min(available, default=None)

  def speed_cap(self, now_ns, shadow, *, enabled, manual_right, manual_left, camera_right, ego_kph, decel_rate):
    if not enabled:
      self._clear_intent()
      return None
    route_age = shadow.get('routeAgeS')
    if self._route_key != (8, 1) or shadow.get('routeState') != 1 or route_age is None or not 0 <= route_age <= ROUTE_TIMEOUT_S:
      self._clear_intent()
      return None
    road = self._road
    if (manual_left or not isfinite(ego_kph) or not isfinite(decel_rate) or not 0. < decel_rate <= 4.
        or not self._motion or not 0 <= now_ns - self._motion[-1].ns <= MOTION_TIMEOUT_NS
        or road is None or not 0 <= now_ns - road.ns <= ROAD_TIMEOUT_NS):
      self._clear_intent()
      return None

    sample = self._motion[-1]
    distance = sample.distance + sample.speed * (now_ns - sample.ns) / NS
    if road.link == 1 and road.fork == 2:
      match = self._match_exit(now_ns, distance, shadow)
      if match is None or (self._exit is not None and abs(match - self._exit) > 15):
        self._clear_intent()
        return None
      self._exit = match
      if not manual_right:
        return None
    elif (road.link == 2 and self._exit is not None and self._entered is not None
          and 0 <= now_ns - self._entered <= RAMP_HOLD_NS and -ENTRY_MATCH_M <= distance - self._exit <= RAMP_LOOKAHEAD_M):
      if distance < self._exit:
        return None
      if camera_right and (distance - self._exit <= ENTRY_CONFIRM_M or self._last_camera_ns is not None):
        self._last_camera_ns = now_ns
      if self._last_camera_ns is None or now_ns - self._last_camera_ns > CAMERA_HOLD_NS:
        return None
    else:
      self._clear_intent()
      return None
    return self._curve_cap(now_ns, distance, decel_rate)
