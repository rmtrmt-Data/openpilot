"""Screen 8 only. Illustrate a confirmed, paired fork. Never infer a target lane."""
from __future__ import annotations

from dataclasses import dataclass, replace
import math

import numpy as np

from cluster_config import cluster_camera_view_is_road_camera
from cluster_models import ClusterUiState, ModelPathPoint
from cluster_scene import ClusterScene, EGO_FORWARD_M, MeshStrip, Vec3, longitudinal_render_distance_scale
from cluster_stock_guidance import StockFork

_GRID = np.arange(94.)
_LEG = np.arange(0., 82., 2.)
_KNOTS = np.arange(0., 91., 10.)


def _fade(value: float) -> float:
    u = min(1., max(0., value))
    return u * u * (3. - 2. * u)


def _line(points, shift=0.):
    if len(points) < 2 or points[0].forward_m > 4. or points[-1].forward_m < 24.:
        return None
    x = [p.forward_m for p in points]
    y = [p.lateral_m + shift for p in points]
    if not all(map(math.isfinite, x)) or not all(map(math.isfinite, y)) or any(a >= b for a, b in zip(x, x[1:])):
        return None
    return np.interp(_GRID, x, y)


def _corridor(state: ClusterUiState):
    # Inner lane offsets are relative to the ego lane, even during view panning.
    left = next((l for l in state.lanes if l.visible and -.8 < l.offset < -.2), None)
    right = next((l for l in state.lanes if l.visible and .2 < l.offset < .8), None)
    if left is None or right is None:
        return None
    a = _line(left.model_points, left.model_lateral_shift_m)
    b = _line(right.model_points, right.model_lateral_shift_m)
    path = _line(state.model_path)
    if a is None or b is None or path is None:
        return None
    mid = (a + b) * .5
    width = b - a
    end = min(93., left.model_points[-1].forward_m, right.model_points[-1].forward_m,
              state.model_path[-1].forward_m) - 2.
    invalid = np.flatnonzero((width < 2.5) | (width > 4.65) | (np.abs(mid) > 24.))
    if invalid.size:
        end = min(end, float(invalid[0]) - 1.)
    if end < 24. or abs(mid[3]) >= .91 or abs(mid[14] - path[14]) >= .95:
        return None
    mid[:16] += np.clip((path[:16] - mid[:16]) * .35, -.18, .18) * (1. - _GRID[:16] / 15.)
    return mid, end


class ForkRoad:
    """Only retain the incoming tangent and confirmation time, never an old route."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.last = -math.inf
        self.side = 0
        self.since = self.distance = self.slope = 0.

    def update(self, state: ClusterUiState, now: float) -> ForkProjection | None:
        turn = state.stock_turn
        if (turn is None or turn.fork is None or not turn.path_fresh or not turn.fork.selected_curve
                or not state.onroad or state.gear_text in ("P", "R", "N") or state.external_nav_active
                or state.surround_view_active or cluster_camera_view_is_road_camera(state.camera_view_mode)
                or state.lane_change_phase != "idle" or (state.left_signal and turn.info == 4)
                or (state.right_signal and turn.info == 3) or not 0 < turn.distance_m <= 105.):
            self.reset()
            return None
        corridor = _corridor(state)
        if corridor is None:
            self.reset()
            return None
        mid, limit = corridor
        dist = turn.distance_m
        dt = now - self.last
        fresh = (not 0 <= dt < .35 or turn.info != self.side or
                 not -max(5., dt * 60.) <= dist - self.distance <= 2.)
        self.last, self.side, self.distance = now, turn.info, dist
        join = min(limit, dist)
        before = max(0., join - 12.)
        after = join if join >= 12. else join + 6.
        slope = float((np.interp(after, _GRID, mid) - np.interp(before, _GRID, mid)) / (after - before))
        slope = max(-.27, min(.27, slope))
        if fresh:
            self.since, self.slope = now, slope
        self.slope += min(1., dt * 6.) * (slope - self.slope)
        if now - self.since < .16 or dist > limit:
            return None
        alpha = _fade((limit - dist) / 14.) * _fade(dist / 8.) * _fade((now - self.since - .16) / .28)
        if alpha < .015:
            return None
        return ForkProjection(turn.fork, dist, mid, math.atan(self.slope), alpha, now, longitudinal_render_distance_scale(state))


@dataclass(slots=True)
class ForkProjection:
    fork: StockFork
    distance: float
    mid: np.ndarray
    tangent: float
    alpha: float
    now: float
    scale: float

    def approach(self, state: ClusterUiState) -> ClusterUiState:
        # Do not extend measured lane paint across the schematic beyond the split.
        stop = self.distance + (1. - self.alpha) * max(0., 91. - self.distance)

        def trim(points):
            if not points or points[-1].forward_m <= stop:
                return points
            kept = tuple(p for p in points if p.forward_m < stop)
            if not kept:
                return ()
            lat = np.interp(stop, [p.forward_m for p in points], [p.lateral_m for p in points])
            return kept + (ModelPathPoint(stop, float(lat)),)

        lanes = tuple(replace(lane, model_points=trim(lane.model_points)) for lane in state.lanes)
        return replace(state, lanes=lanes, left_road_edge_points=trim(state.left_road_edge_points),
                       right_road_edge_points=trim(state.right_road_edge_points))

    def _leg(self, side: int, samples: tuple[int, ...]):
        a, b = self.fork.selected_deg, self.fork.other_deg
        spread = math.radians(max(8., min(18., abs(a - b) * .68)))
        # Diagrammatic separation for readability. Sampled curvature is +right.
        curve = np.interp(_LEG, _KNOTS, samples) * .00001
        heading = self.tangent + (side * spread + math.radians((a + b) * .12)) * np.minimum(_LEG / 8., 1.)
        heading = np.clip(heading + np.cumsum(curve) * 2., -.66, .66)
        start = np.interp(self.distance, _GRID, self.mid)
        x = start + np.r_[0., np.cumsum(np.sin(heading[:-1])) * 2.]
        d = self.distance + np.r_[0., np.cumsum(np.cos(heading[:-1])) * 2.]
        return x, d

    def draw(self, scene: ClusterScene, dark: bool) -> ClusterScene:
        paths = []
        dx = -scene.scene_shift_x_m
        selected = 1 if self.fork.selected_deg > self.fork.other_deg else -1
        chosen = self._leg(selected, self.fork.selected_curve)
        other = self._leg(-selected, self.fork.other_curve)
        ink = (10, 181, 156) if dark else (0, 143, 124)
        rim = (102, 255, 217) if dark else (0, 106, 93)
        road = (19, 31, 42) if dark else (215, 223, 228)
        border = (136, 162, 181) if dark else (121, 138, 150)
        extent = max(25., min(80., 111. - self.distance))

        def band(line, start, end, lo, hi, color, opacity, z):
            if end <= start or opacity < 1:
                return
            xs, ds = line
            xs = xs[start:end + 1].tolist()
            ys = (EGO_FORWARD_M + ds[start:end + 1] * self.scale).tolist()

            def edge(offset):
                return tuple(Vec3(x + offset, y, z) for x, y in zip(xs, ys))

            paths.append(MeshStrip(edge(lo), edge(hi), (*color, round(opacity)), dx))

        def arrow(line, at, size, strength):
            x, d = line
            if strength < .02 or not 2. < at < len(x) - 2:
                return
            i = int(at)
            f = at - i
            vx, vy = x[i + 1] - x[i], (d[i + 1] - d[i]) * self.scale
            length = max(.01, math.hypot(vx, vy))
            cx, cy = x[i] + f * vx, EGO_FORWARD_M + d[i] * self.scale + f * vy
            vx, vy = vx / length, vy / length

            def pair(side):
                return tuple(Vec3(float(cx + size * (side * vy + u * vx)), float(cy + size * (u * vy - side * vx)), .145)
                             for u in (-.45 - abs(side) * 1.25, .45 - abs(side) * 1.25))

            tip = pair(0)
            color = (223, 255, 245, round(253 * strength))
            paths.extend((MeshStrip(pair(-1), tip, color, dx), MeshStrip(tip, pair(1), color, dx)))

        def ribbon(line, i, j, alpha):
            band(line, i, j, -.95, .95, ink, 249 * alpha, .092)
            for side in (-1, 1):
                band(line, i, j, side - .06, side + .06, rim, 247 * alpha, .092)
                band(line, i, j, side * 1.17 - .10, side * 1.17 + .10, rim, 32 * alpha, .092)

        # Batch equal-opacity spans per layer. Only the roads need a break where
        # the two inner borders separate. Never retain previous-frame geometry.
        def runs(rise=0., lead=0., road_line=None):
            start, prev = 0, None
            for i in range(0, 41, 2):
                opacity = self.alpha * _fade((extent - 2 * i) / 22.)
                if rise:
                    opacity *= _fade((2 * i + lead) / rise)
                value = (round(255 * opacity), road_line is not None and road_line[1][i] - self.distance >= 16.)
                if prev is not None and (value != prev or i == 40):
                    if prev[0] > 2:
                        yield start, i, prev[0] / 255.
                    start = i
                prev = value

        for line, side in ((other, -selected), (chosen, selected)):
            for i, j, opacity in runs(9., 3., line):
                band(line, i, j, -1.78, 1.78, road, 243 * opacity, .060)
                for edge in (-1, 1):
                    if edge == side or line[1][i] - self.distance >= 16.:
                        band(line, i, j, edge * 1.81 - .03, edge * 1.81 + .03, border, 164 * opacity, .060)
        for i, j, opacity in runs(10., 2.):
            band(other, i, j, -.96, .96, (118, 139, 160), 164 * opacity, .077)
            for side in (-1, 1):
                band(other, i, j, side - .04, side + .04, border, 190 * opacity, .077)
        for i, j, opacity in runs():
            ribbon(chosen, i, j, opacity)
        for m in (15., 35., 55.):
            power = self.alpha * _fade((extent - m) / 20.) * (.84 + .16 * math.sin(self.now * 4.7 - m * .1))
            arrow(chosen, m / 2., .76, power)
            arrow(chosen, (m - 3.) / 2., .74, power * .57)

        d = np.linspace(0., self.distance, max(3, int(self.distance / 2.) + 1))
        stem = np.interp(d, _GRID, self.mid), d
        ribbon(stem, 0, len(d) - 1, 1.)
        for m in range(0, 100, 27):
            pos = m + (self.now * 9.) % 27.
            if 6. < pos < self.distance - 5.:
                power = _fade((self.distance - pos) / 12.) * _fade((pos - 6.) / 5.)
                arrow(stem, pos * (len(d) - 1) / self.distance, .60, power)
                arrow(stem, (pos - 2.6) * (len(d) - 1) / self.distance, .57, power * .53)
        return replace(scene, planned_path=tuple(paths), fork_path=True)
