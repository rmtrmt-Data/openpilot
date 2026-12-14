"""Read-only turn guidance for the external display. Never promote a junction to a route."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math


@dataclass(frozen=True, slots=True)
class StockFork:
    selected_deg: float
    other_deg: float
    selected_curve: tuple[int, ...] = ()
    other_curve: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class StockTurn:
    info: int
    distance_m: float
    display_type: int = 0
    path_fresh: bool = False
    fork: StockFork | None = None
    angle_deg: float = 0.  # Signed selected city turn, positive right. Zero means unavailable.


@dataclass(frozen=True, slots=True)
class StockLanes:
    total: int
    current: int = 0  # one-based from left; 0 means unknown
    estimated: bool = False  # boundary inference in the display, never an ATC input


class StockLaneDisplay:
    """Read-only lane strip. The navigation count alone says nothing about the car's lane."""
    __slots__ = ("_last_t", "_candidate", "_since", "_last")

    def __init__(self):
        self._last_t = -math.inf
        self._candidate = 0
        self._since = 0.
        self._last: StockLanes | None = None

    def _snapshot(self, total: int, current: int = 0, estimated: bool = False) -> StockLanes:
        # Replay frames can share the same frozen value until the displayed lane changes.
        last = self._last
        if last is None or last.total != total or last.current != current or last.estimated != estimated:
            self._last = last = StockLanes(total, current, estimated)
        return last

    @staticmethod
    def _boundary_lane(cs, total: int, now: float) -> int:
        # An edge can identify only the first/last lane. A white solid line can be interior.
        speed, steer = getattr(cs, "vEgo", 0.), getattr(cs, "steeringAngleDeg", 0.)
        if (getattr(cs, "leftBlinker", False) or getattr(cs, "rightBlinker", False)
                or not (2.8 <= speed < math.inf and abs(steer) < 30)):
            return 0
        stamp = getattr(cs, "laneLineInfoMonoTime", 0)
        if not stamp or not 0 <= now - stamp / 1_000_000_000. <= .25:
            return 0
        geom = getattr(cs, "stockLaneGeometry", None)
        stamp = getattr(geom, "receivedMonoTime", 0)
        if not stamp or not 0 <= now - stamp / 1_000_000_000. <= .25:
            return 0
        if not (geom.leftValid and geom.rightValid):
            return 0
        left, right = geom.leftPositionM, geom.rightPositionM
        if not (left < 0 < right and 2.4 <= right - left <= 4.6 and abs(left + right) <= 1.2):
            return 0
        ll, rr = getattr(cs, "leftLaneLine", 0), getattr(cs, "rightLaneLine", 0)
        left_edge = ll in (21, 24) or ll % 10 in (3, 8)
        right_edge = rr % 10 in (3, 8)
        # A split with solid lines on both sides can look like the inner lane of the through road.
        # For an estimate require an adjacent dashed white divider on the other side.
        if left_edge and rr == 10:
            return 1
        if right_edge and ll == 10:
            return total
        return 0

    def read(self, cs, *, valid: bool, event_t: float, hud_t: float, can_clock_offset: float = 0.) -> StockLanes | None:
        if not 0 <= event_t - self._last_t <= .30:
            self._candidate = 0
        self._last_t = event_t
        if (not valid or not 0 <= hud_t - event_t <= .30 or not getattr(cs, "canValid", False)
                or getattr(cs, "canTimeout", False)):
            self._candidate = 0
            return None
        lane = getattr(cs, "vehicleNaviCurrentLane", 0)
        count = getattr(cs, "vehicleNaviLaneCount", 0)
        total = getattr(cs, "stockMapLaneCount", 0)
        if 1 <= lane <= count < 15 and (not total or count == total):
            self._candidate = 0
            return self._snapshot(count, lane)
        if not 1 <= total < 15:
            self._candidate = 0
            return None
        # Never reinterpret a conflicting or malformed estimate as a valid lane.
        edge = 0 if lane or count or total == 1 else self._boundary_lane(cs, total, hud_t + can_clock_offset)
        if edge != self._candidate or self._last is None or self._last.total != total:
            self._candidate = edge
            self._since = event_t
        if edge and event_t - self._since >= .7:
            return self._snapshot(total, edge, estimated=True)
        return self._snapshot(total)


def _display_fork(cs, info: int, path_fresh: bool) -> StockTurn | None:
    fork = getattr(cs, "stockDisplayFork", None)
    if fork is None or not 0 < fork.distanceM <= 2000:
        return None
    a, b = fork.selectedDeg, fork.otherDeg
    side = 3 if a < b else 4
    if not (a * b < 0 and 5 <= abs(a - b) < 45 and info in (-1, side)):
        return None
    if info == side and not (0 < cs.vehicleNaviTurnDistance and abs(cs.vehicleNaviTurnDistance - fork.distanceM) < 1.):
        return None
    shape = StockFork(a, b)
    if path_fresh and len(fork.selectedCurve) == len(fork.otherCurve) == 10:
        chosen, other = tuple(fork.selectedCurve), tuple(fork.otherCurve)
        if all(abs(v) <= 4000 for series in (chosen, other) for v in series):
            shape = StockFork(a, b, chosen, other)
    return StockTurn(side, fork.distanceM, path_fresh=path_fresh, fork=shape)


def stock_turn(car_state, *, valid: bool, age: float, path_fresh: bool) -> StockTurn | None:
    if (not valid or not 0 <= age <= .30 or not getattr(car_state, "canValid", False)
            or getattr(car_state, "canTimeout", False)):
        return None
    source = getattr(car_state, "vehicleNaviTurnSource", 0)
    info = getattr(car_state, "vehicleNaviTurnInfo", -1)
    # The display pair comes from its own calculated-route receiver. A curve speed
    # source can be unavailable (3) between sparse segment messages.
    if source == 2 and info == -1:
        route = getattr(car_state, "vehicleNaviCurveRouteState", 0)
        if route == 3 or (route == 1 and getattr(car_state, "vehicleNaviCurveRouteActive", False)):
            return _display_fork(car_state, info, path_fresh)
        return None
    if source in (2, 3):
        # ADASIS city turns and selected branches both need a calculated route.
        # vehicleNaviActive can drop between unrelated camera/bump announcements.
        if (not getattr(car_state, "vehicleNaviCurveRouteActive", False)
                or getattr(car_state, "vehicleNaviCurveRouteState", 0) != 1):
            return None
        if source == 3 and info in (3, 4):
            branch = _display_fork(car_state, info, path_fresh)
            if branch is not None:
                return branch
        if info not in ((1, 2) if source == 2 else (3, 4)):
            return None
    elif source != 1 or info not in (1, 2, 3, 4, 6, 7, 8, 9, 10):
        return None
    distance = getattr(car_state, "vehicleNaviTurnDistance", None)
    # The controller may retain a turn for 35 m past the node. Don't show a passed turn.
    if distance is None or not math.isfinite(distance) or distance <= 0:
        return None
    display_type = getattr(car_state, "vehicleNaviTurnDisplayType", 0) if source == 1 else 0
    angle = getattr(car_state, "vehicleNaviTurnAngle", 0.) if source == 2 and info in (1, 2) else 0.
    signed = angle if info == 2 else -angle
    return StockTurn(info, distance, display_type, path_fresh, angle_deg=angle if 45. <= signed <= 135. else 0.)


@lru_cache(maxsize=64)
def turn_label(info: int, display_type: int, korean: bool) -> str:
    # Keep explicit HU icons consistent with the Carrot routing labels.
    from openpilot.selfdrive.carrot.vehicle_navi_guidance import ROUNDABOUT_GUIDANCE, VehicleNaviGuidance
    if info == 9:
        return "직진" if korean else "Straight"
    language = "ko" if korean else "en"
    if info == 10:
        item = ROUNDABOUT_GUIDANCE.get(display_type)
        return item[1][language] if item else ("회전교차로" if korean else "Roundabout")
    labels = VehicleNaviGuidance()
    labels.lang = language
    return labels._vehicle_navi_tbt_label(display_type, info)
