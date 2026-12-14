"""Display-only stock maneuvers for screen 8. All distances remain in metres."""
from __future__ import annotations

import math

from cluster_config import cluster_camera_view_is_road_camera
from cluster_models import ClusterUiState
from cluster_scene import ClusterScene, EGO_FORWARD_M, MeshStrip, Vec3, longitudinal_render_distance_scale, strip_from_centerline
from cluster_stock_guidance import StockTurn
from cluster_surround_hud import stock_route_markings

# Positive angles point right. An icon gives a direction, not an intersection radius.
_TYPES = (1, 2, 3, 4, 6, 7, 8, 10)
_Z = .156


def _angle(turn: StockTurn) -> float:
    if turn.info == 7:
        return -180.
    if turn.info in (1, 2):
        if turn.angle_deg:
            return turn.angle_deg
        gentle = turn.display_type in (0x47, 0x0D, 0x42, 0x51, 0x2C)
        return (-1 if turn.info == 1 else 1) * (35. if gentle else 90.)
    if turn.info in (3, 4):
        return -28. if turn.info == 3 else 28.
    if turn.info == 10:
        return {0x43: 60., 0x44: 35., 0x45: -70.}.get(turn.display_type, 0.)
    return 0.


def _trace(state, distance, side, scale):
    """Take a bounded prefix of a live path. Do not extrapolate a road round a blind corner."""
    points = [(0., 0.)]
    matched = False
    for p in state.model_path:
        x, y = p.lateral_m, p.forward_m
        if not math.isfinite(x) or not math.isfinite(y):
            return (), False
        px, py = points[-1]
        if y <= py + .1:
            continue
        if y > distance:
            x = px + (x - px) * (distance - py) / (y - py)
            y = distance
        if abs(x) > 6. + .095 * y:
            break
        points.append((x, y))
        if side and 3. < y < 36. and side * x > 2. and side * (x - px) > .38 * (y - py):
            matched = True
        if y >= distance or len(points) >= 36:
            break
    return [(x, y * scale) for x, y in points], matched


def _arc(x, y, heading, sweep, radius):
    sign = 1 if sweep > 0 else -1
    steps = max(6, math.ceil(abs(sweep) * 7))
    return [(x + sign * radius * (math.cos(heading) - math.cos(heading + sweep * i / steps)),
             y + sign * radius * (math.sin(heading + sweep * i / steps) - math.sin(heading)))
            for i in range(steps + 1)]


class ManeuverRoad:
    """Small per-renderer latch so a late distance countdown cannot draw the same turn twice."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.info = 0
        self.distance = 0.
        self.last_time = -math.inf
        self.entered = self.finished = False
        self.straight_since = None

    def markings(self, state: ClusterUiState, scene: ClusterScene, dark: bool, now: float) -> tuple[MeshStrip, ...]:
        turn = state.stock_turn
        if (turn is None or turn.info not in _TYPES or not state.onroad
                or (turn.fork is not None and turn.fork.selected_curve)
                or state.external_nav_active or state.surround_view_active or state.gear_text in ("P", "R", "N")
                or cluster_camera_view_is_road_camera(state.camera_view_mode) or not 0. < turn.distance_m <= 90.):
            self.reset()
            return ()
        dist = turn.distance_m
        if (self.info != turn.info or not 0 <= now - self.last_time < .5 or dist > self.distance + 12.):
            self.reset()
        self.last_time, self.info, self.distance = now, turn.info, dist
        angle = _angle(turn)
        side = 1 if angle > 0 else -1 if angle < 0 else 0
        # A turn signal can put the lane-change display into preparation before
        # an ordinary turn. Keep its cue until actual lateral movement begins.
        preparing_turn = (state.lane_change_phase == "preparing" and state.lane_change_progress == 0.
                          and turn.info in (1, 2, 7) and state.lane_change == ("left" if side < 0 else "right"))
        if self.finished or not turn.path_fresh or not state.model_path or (state.lane_change_phase != "idle" and not preparing_turn):
            self.straight_since = None
            return ()
        if (side > 0 and state.left_signal) or (side < 0 and state.right_signal):
            return ()

        scale = longitudinal_render_distance_scale(state)
        end = max(4.5, dist * scale)
        trace, matched = _trace(state, max(16., dist), side, scale)
        if len(trace) < 2 or trace[-1][1] < 1.:
            return ()

        # A legacy receiver may still report positive distance after the car has turned.
        # Require both the measured steering and a consistent model bend before latching.
        steering = state.steering_angle_deg
        if turn.info in (1, 2, 7) and steering is not None and math.isfinite(steering):
            if matched and dist <= 55. and -side * steering >= 35.:
                self.entered = True
            if self.entered and -side * steering >= 25. and side * trace[-1][0] > 1.:
                matched = True
            if self.entered and not matched and abs(steering) < 25.:
                if self.straight_since is None:
                    self.straight_since = now
                elif now - self.straight_since >= .25:
                    self.finished = True
                return ()
            self.straight_since = None

        # A model bend replaces the schematic once it is visible. Never append a
        # second 90-degree bend to a path that has already taken that turn.
        follow = matched and (turn.info in (1, 2, 3, 4) or self.entered) and dist < 58.
        if self.entered and not matched:
            return ()
        if follow:
            measured = stock_route_markings(state, scene.planned_path, dark)
            return measured or _paint(trace, (), turn, dark, now, scene.scene_shift_x_m, 1.)

        size = min(1.35, .67 + end / 42.)
        radius = (2.65 if turn.info == 7 else 3.5) * size
        start = max(4., end - (min(1., abs(angle) / 90.) * radius))
        prefix = [(x, y) for x, y in trace if y < start]
        if not prefix:
            return ()
        if trace[-1][1] >= start:
            x0, y0 = prefix[-1]
            x1, y1 = trace[len(prefix)]
            prefix.append((x0 + (x1 - x0) * (start - y0) / (y1 - y0), start))
        x, y = prefix[-1]
        bx, by = next(((a, b) for a, b in reversed(prefix) if b <= y - 4.), prefix[0])
        heading = max(-.5, min(.5, math.atan2(x - bx, y - by)))
        # Lane paint often ends at intersections. Beyond the last observed point
        # draw only a broken direction cue, never extra lane boundaries.
        future = [(x, y)]
        if y < start:
            x += (start - y) * math.tan(heading)
            y = start
            future.append((x, y))
        if angle:
            sweep = math.radians(angle)
            future.extend(_arc(x, y, heading, sweep, radius)[1:])
            tail = (2.3 if turn.info == 7 else 4.1) * size
            x, y = future[-1]
            future.append((x + tail * math.sin(heading + sweep), y + tail * math.cos(heading + sweep)))
        return _paint(prefix, future, turn, dark, now, scene.scene_shift_x_m, size)


def _paint(prefix, future, turn, dark, now, x_offset, size):
    """Solid along the model, dashes along the inferred direction; no full-screen textures."""
    result = []
    base = (9, 176, 151) if dark else (0, 132, 114)
    tip = (117, 255, 221) if dark else (0, 95, 84)

    def point(x, y, z=_Z):
        return Vec3(x - x_offset, EGO_FORWARD_M + y, z)

    def band(points, width, rgb=base, alpha=233):
        if len(points) >= 2:
            result.append(strip_from_centerline(tuple(point(*p) for p in points), width, (*rgb, alpha)))

    def arrow(x, y, heading, length, width, rgb):
        u, v = math.sin(heading), math.cos(heading)
        t = point(x + u * length, y + v * length, _Z + .02)
        a = point(x - v * width, y + u * width, _Z + .02)
        b = point(x + v * width, y - u * width, _Z + .02)
        result.append(MeshStrip((a, t), (b, t), (*rgb, 255)))

    band(prefix, 1.34, base, 213)
    # White chevrons flow along the measured portion.
    left = 2. + (now * 3.) % 6.
    for (x0, y0), (x1, y1) in zip(prefix, prefix[1:]):
        span = math.hypot(x1 - x0, y1 - y0)
        while left < span:
            ratio = left / span
            arrow(x0 + ratio * (x1 - x0), y0 + ratio * (y1 - y0),
                  math.atan2(x1 - x0, y1 - y0), .84, .48, (230, 255, 249))
            left += 6.
        left -= span

    if len(future) >= 2:
        band(future, 1.42 * size, base, 62)
        # Subdivide by arc length, not by frame count or by the CAN update rate.
        unit = 1.85 * size
        phase = 0.
        run = [future[0]]
        for (x0, y0), (x1, y1) in zip(future, future[1:]):
            span = math.hypot(x1 - x0, y1 - y0)
            done = 0.
            while done < span - 1e-6:
                stop = unit * .72 if run else unit
                step = min(span - done, stop - phase)
                done += step
                phase += step
                fraction = done / span
                p = (x0 + (x1 - x0) * fraction, y0 + (y1 - y0) * fraction)
                if run:
                    run.append(p)
                if phase >= stop - 1e-6:
                    if run:
                        band(run, 1.30 * size, base)
                        run = []
                    else:
                        run = [p]
                        phase = 0.
        band(run, 1.30 * size, base)

    path = future if len(future) > 1 else prefix
    x, y = path[-1]
    if turn.info == 6:
        for i in (-1, 0, 1):
            band([(x - 2.3 * size, y + i * .63), (x + 2.3 * size, y + i * .63)], .32, tip)
    elif turn.info == 8:
        band(_arc(x, y - 1.28 * size, math.pi / 2, -math.tau, 1.28 * size), .54, tip)
        band([(x, y - .47), (x, y + .47)], .94)
    elif turn.info == 10 and not _angle(turn):
        # Enter/continue: the signal gives no exit number. Leave the ring open.
        ring = _arc(x, y, math.pi / 2, -1.6 * math.pi, 2.6 * size)
        band(ring, 1.02)
        x, y = ring[-1]
        arrow(x, y, -1.1 * math.pi, 1.48 * size, 1.15 * size, tip)
    else:
        a, b = path[-2]
        arrow(x, y, math.atan2(x - a, y - b), 2.1 * size, 1.6 * size, tip)
    return tuple(result)
