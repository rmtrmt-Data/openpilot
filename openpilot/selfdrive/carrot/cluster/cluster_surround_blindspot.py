"""Animate blind-spot warnings on the road surface of the surround display."""
from __future__ import annotations

from dataclasses import dataclass
import math

import pyray as rl

from cluster_config import DEFAULT_LANE_WIDTH_M
from cluster_models import ClusterUiState
from cluster_scene import (
    EGO_VEHICLE_CENTER_FORWARD_M,
    ClusterScene,
    VehicleBox,
    longitudinal_render_distance_scale,
    model_line_lateral_at_forward,
    render_relative_forward_m_from_scene,
    road_world_x,
    vehicle_source_is_adas,
    vehicle_source_is_radar_track,
)
from cluster_utils import clamp, smoothstep


_WASH_PROFILE = ((-.04, 0.0), (.08, .13), (.16, 1.0), (.22, .48), (.38, .22), (.64, .09), (.91, 0.0))
_WASH_SEGMENTS = tuple(zip(_WASH_PROFILE, _WASH_PROFILE[1:]))


@dataclass(slots=True)
class _SideCue:
    visibility: float = 0.0
    urgency: float = 0.0
    center_y: float | None = None

    def update(self, active: bool, signaling: bool, target_y: float, elapsed: float) -> float:
        was_visible = self.visibility > 0.0
        visibility_delta = elapsed / .47 if active else -elapsed / .70
        urgency_delta = elapsed / .30 if active and signaling else -elapsed / .40
        self.visibility = clamp(self.visibility + visibility_delta, 0.0, 1.0)
        self.urgency = clamp(self.urgency + urgency_delta, 0.0, 1.0)
        if not was_visible or self.center_y is None:
            self.center_y = target_y
        elif active:
            self.center_y += (target_y - self.center_y) * -math.expm1(-elapsed / .18)
        return smoothstep(self.visibility) * (124.0 + 92.0 * smoothstep(self.urgency))


def _cue_center(vehicles: tuple[VehicleBox, ...], ego_x: float, ego_y: float, lane_width: float, direction: int) -> float:
    plausible = [
        vehicle.center.y for vehicle in vehicles
        if (vehicle_source_is_adas(vehicle.source) or vehicle_source_is_radar_track(vehicle.source))
        and not vehicle.primary and not vehicle.cut_in and vehicle.confidence >= .6
        and .55 * lane_width <= direction * (vehicle.center.x - ego_x) <= 1.5 * lane_width
        and -3.5 <= vehicle.center.y - ego_y <= 4.0
    ]
    if len(plausible) != 1:
        return ego_y + .75
    return clamp(plausible[0], ego_y - 1.8, ego_y + 3.1)


def _draw_wash(state: ClusterUiState, lane_width: float, direction: int, center_y: float,
               opacity: float, ground_z: float) -> None:
    offset = clamp(state.ego_lane_offset, -1.25, 1.25) + direction * .5
    lane = min((mark for mark in state.lanes if mark.visible and abs(mark.offset - offset) < .45),
               key=lambda mark: abs(mark.offset - offset), default=None)
    scale = longitudinal_render_distance_scale(state)
    start, end = center_y - 2.35, center_y + 3.15

    def row(y: float) -> tuple[float, float, float]:
        distance = max(0.0, render_relative_forward_m_from_scene(y, scale))
        x = model_line_lateral_at_forward(lane.model_points, distance, lane.model_lateral_shift_m) if lane else None
        fade = smoothstep((y - start) / .94) * smoothstep((end - y) / 1.1)
        return x if x is not None else road_world_x(offset, y, state.steering, lane_width), y, fade

    def vertex(sample: tuple[float, float, float], section: tuple[float, float]) -> None:
        x, y, fade = sample
        lateral_offset, falloff = section
        rl.rl_color4ub(231, 152, 66, round(opacity * fade * falloff))
        rl.rl_vertex3f(x + direction * lateral_offset, y, ground_z + .010)

    rows = tuple(row(start + (end - start) * step / 16.0) for step in range(17))
    for near, far in zip(rows, rows[1:]):
        for inner, outer in _WASH_SEGMENTS:
            # Keep the left and right triangles front-facing from above.
            left, right = (inner, outer) if direction > 0 else (outer, inner)
            vertex(near, left)
            vertex(near, right)
            vertex(far, right)
            vertex(near, left)
            vertex(far, right)
            vertex(far, left)


class SurroundBlindSpotCue:
    """Retains independent fades for the two vehicle blind-spot flags."""

    def __init__(self) -> None:
        self._last_update: float | None = None
        self._sides = (_SideCue(), _SideCue())

    def reset(self) -> None:
        if self._last_update is not None:
            self._last_update = None
            self._sides = (_SideCue(), _SideCue())

    def draw(self, scene: ClusterScene, state: ClusterUiState, *, now: float, ground_z: float) -> None:
        if not state.blindspot_data_valid:
            self.reset()
            return
        elapsed = now - self._last_update if self._last_update is not None else 0.0
        if not 0.0 <= elapsed <= 1.0:
            self.reset()
            elapsed = 0.0
        self._last_update = now
        if not (state.left_blindspot or state.right_blindspot or any(side.visibility for side in self._sides)):
            return

        lane_width = clamp(state.lane_width_m or DEFAULT_LANE_WIDTH_M, 2.4, 4.6)
        ego = next((vehicle for vehicle in scene.vehicles if not vehicle.source), None)
        ego_x = ego.center.x if ego is not None else -scene.scene_shift_x_m
        ego_y = ego.center.y if ego is not None else EGO_VEHICLE_CENTER_FORWARD_M
        signals = (state.left_signal and not state.right_signal, state.right_signal and not state.left_signal)
        zones = []
        for direction, cue, active, signal in zip((-1, 1), self._sides, (state.left_blindspot, state.right_blindspot), signals):
            if not active and cue.visibility == 0.0:
                continue
            center = _cue_center(scene.vehicles, ego_x, ego_y, lane_width, direction) if active else ego_y + .75
            opacity = cue.update(active, signal, center, elapsed)
            if opacity >= 1.0 and cue.center_y is not None:
                zones.append((direction, cue.center_y, opacity))
        if not zones:
            return

        rl.rl_draw_render_batch_active()
        rl.rl_disable_depth_mask()
        try:
            rl.rl_begin(rl.RL_TRIANGLES)
            try:
                for direction, center, opacity in zones:
                    _draw_wash(state, lane_width, direction, center, opacity, ground_z)
            finally:
                rl.rl_end()
        finally:
            rl.rl_draw_render_batch_active()
            rl.rl_enable_depth_mask()
