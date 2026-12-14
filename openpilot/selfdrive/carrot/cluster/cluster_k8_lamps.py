from __future__ import annotations

import math
from typing import TYPE_CHECKING

import pyray as rl

from cluster_scene import Vec3, VehicleBox
from cluster_utils import batch_vertex_functions

if TYPE_CHECKING:
    from cluster_renderer import ClusterUiRenderer


# K8 mesh coordinates for the bent brake lamp and horizontal indicator.
_LEFT_BRAKE_TIP = ((-.403, -.479, .678), (-.420, -.471, .643),
                   (-.435, -.463, .606), (-.449, -.459, .568))
_LEFT_INDICATOR = ((-.235, -.497, .693), (-.275, -.496, .693), (-.315, -.495, .694),
                   (-.355, -.491, .694), (-.395, -.487, .695))
_LEFT_BRAKE_STRIP = ((-.071, -.492, .677), (-.257, -.492, .678), (-.405, -.480, .679))
# Fit the repeaters to the rear-facing edge of the mirror housing and the lower bumper trim.
_LEFT_MIRROR_REPEATER = ((-.475, .130, .765), (-.494, .126, .765), (-.513, .123, .765),
                         (-.535, .124, .763), (-.551, .126, .759), (-.562, .132, .751))
_LEFT_BUMPER_REPEATER = ((-.247, -.500, .283), (-.287, -.495, .283),
                         (-.329, -.487, .283), (-.368, -.477, .285))
_SEQUENCE_STEP_SECONDS = 0.065
_GROUND_GLOW_RIM = tuple((math.cos(i * math.tau / 40), math.sin(i * math.tau / 40)) for i in range(41))
_GROUND_GLOW_FALLOFF = ((0.0, 1.0), (.27, .77), (.54, .39), (.78, .13), (1.0, 0.0))


def _mirror(points: tuple[tuple[float, float, float], ...]) -> tuple[tuple[float, float, float], ...]:
    return tuple((-x, y, z) for x, y, z in points)


_BRAKE_TIPS = (_LEFT_BRAKE_TIP, _mirror(_LEFT_BRAKE_TIP))
_INDICATORS = (_LEFT_INDICATOR, _mirror(_LEFT_INDICATOR))
_BRAKE_STRIPS = (_LEFT_BRAKE_STRIP, _mirror(_LEFT_BRAKE_STRIP))
_REPEATERS = (
    (_LEFT_MIRROR_REPEATER, _LEFT_BUMPER_REPEATER),
    (_mirror(_LEFT_MIRROR_REPEATER), _mirror(_LEFT_BUMPER_REPEATER)),
)


class K8RearLampAnimation:
    def __init__(self) -> None:
        self._started_at: list[float | None] = [None, None]

    def update(self, lamps: tuple[bool, bool, bool] | None, now: float) -> tuple[int, int, bool]:
        left, right, braking = lamps or (False, False, False)
        steps = [0, 0]
        for side, active in enumerate((left, right)):
            if not active:
                self._started_at[side] = None
                continue
            started_at = self._started_at[side]
            if started_at is None:
                started_at = self._started_at[side] = now
            elapsed = max(0.0, now - started_at)
            steps[side] = min(len(_LEFT_INDICATOR) - 1, 1 + int(elapsed / _SEQUENCE_STEP_SECONDS))
        return steps[0], steps[1], braking

    def indicator_elapsed(self, now: float) -> tuple[float | None, float | None]:
        left, right = self._started_at
        return (max(0.0, now - left) if left is not None else None,
                max(0.0, now - right) if right is not None else None)


def _draw_ground_glow(vehicle: VehicleBox, z: float, center: tuple[float, float],
                      radii: tuple[float, float], color: tuple[int, int, int], alpha: int) -> None:
    center_x, center_y = center
    radius_x, radius_y = radii
    vertex, set_color = batch_vertex_functions(rl)

    def ring(radius: float):
        # Adjacent triangles and the next band share these coordinates.
        points = []
        for dx, dy in _GROUND_GLOW_RIM:
            x = center_x + dx * radius * radius_x
            y = center_y + dy * radius * radius_y
            points.append((vehicle.center.x + vehicle.right_x * x + vehicle.forward_x * y,
                           vehicle.center.y + vehicle.right_y * x + vehicle.forward_y * y, z))
        return points

    inner = [(vehicle.center.x + vehicle.right_x * center_x + vehicle.forward_x * center_y,
              vehicle.center.y + vehicle.right_y * center_x + vehicle.forward_y * center_y, z)] * len(_GROUND_GLOW_RIM)
    inner_color = (*color, alpha)
    rl.rl_begin(rl.RL_TRIANGLES)
    try:
        for band, (radius, opacity) in enumerate(_GROUND_GLOW_FALLOFF[1:]):
            outer = ring(radius)
            outer_color = (*color, round(alpha * opacity))
            for i in range(len(outer) - 1):
                set_color(*inner_color)
                vertex(*inner[i])
                set_color(*outer_color)
                vertex(*outer[i])
                vertex(*outer[i + 1])
                if band:
                    set_color(*inner_color)
                    vertex(*inner[i])
                    set_color(*outer_color)
                    vertex(*outer[i + 1])
                    set_color(*inner_color)
                    vertex(*inner[i + 1])
            inner, inner_color = outer, outer_color
    finally:
        rl.rl_end()


def draw_k8_ground_lights(vehicle: VehicleBox, levels: tuple[int, int, bool], road_z: float) -> None:
    left, right, braking = levels
    rear = -vehicle.length_m * .5
    z = road_z + .011

    # Let both translucent colors blend on the road and leave the depth buffer to the scene.
    rl.rl_draw_render_batch_active()
    rl.rl_disable_depth_mask()
    try:
        if braking:
            _draw_ground_glow(vehicle, z, (0.0, rear + .42), (1.38, .80), (255, 51, 64), 144)
        for side, step in ((-1, left), (1, right)):
            if step:
                _draw_ground_glow(vehicle, z, (side * vehicle.width_m * .51, rear + .40),
                                  (.81, .79), (255, 157, 30), 119 + 9 * step)
    finally:
        rl.rl_draw_render_batch_active()
        rl.rl_enable_depth_mask()


def draw_k8_rear_lamps(renderer: ClusterUiRenderer, vehicle: VehicleBox, levels: tuple[int, int, bool], *,
                      surround: bool = False) -> None:
    left, right, braking = levels
    yaw = math.atan2(-vehicle.forward_x, vehicle.forward_y)
    cosine, sine = math.cos(yaw), math.sin(yaw)

    def world(x: float, y: float, z: float) -> Vec3:
        lateral, forward = x * vehicle.width_m, y * vehicle.length_m
        return Vec3(vehicle.center.x + cosine * lateral - sine * forward,
                    vehicle.center.y + sine * lateral + cosine * forward,
                    0.035 + z * vehicle.height_m)

    def draw_strip(points: tuple[tuple[float, float, float], ...], width_x: float, width_z: float,
                   color: tuple[int, int, int, int], depth: float = 0.0) -> None:
        for (x1, y1, z1), (x2, y2, z2) in zip(points, points[1:]):
            renderer._draw_quad(
                world(x1 - width_x, y1 + depth, z1 - width_z), world(x2 - width_x, y2 + depth, z2 - width_z),
                world(x2 + width_x, y2 + depth, z2 + width_z), world(x1 + width_x, y1 + depth, z1 + width_z), color,
            )

    # The mirrored strips have opposite winding. Flush while culling is disabled.
    rl.rl_draw_render_batch_active()
    rl.rl_disable_backface_culling()
    try:
        if braking:
            for strip in _BRAKE_STRIPS:
                draw_strip(strip, 0.0, .026, (255, 23, 38, 55), .001)
                draw_strip(strip, 0.0, .014, (255, 40, 49, 242))
                draw_strip(strip, 0.0, .0065, (255, 114, 118, 255), -.001)
            for tip in _BRAKE_TIPS:
                draw_strip(tip, .027, 0.0, (255, 26, 39, 100), .001)
                draw_strip(tip, .016, 0.0, (255, 75, 78, 247), -.001)
        for step, indicator, repeaters in zip((left, right), _INDICATORS, _REPEATERS, strict=True):
            if step:
                bar = indicator[:step + 1]
                draw_strip(bar, 0.0, .030, (255, 139, 13, 85), .001)
                draw_strip(bar, 0.0, .016, (255, 162, 22, 255))
                draw_strip(bar, 0.0, .007, (255, 223, 124, 255), -.001)
                if surround:
                    for strip in repeaters:
                        draw_strip(strip, 0.0, .020, (255, 144, 28, 93), .001)
                        draw_strip(strip, 0.0, .011, (255, 170, 46, 255))
                        draw_strip(strip, 0.0, .005, (255, 222, 136, 255), -.001)
    finally:
        rl.rl_draw_render_batch_active()
        rl.rl_enable_backface_culling()
