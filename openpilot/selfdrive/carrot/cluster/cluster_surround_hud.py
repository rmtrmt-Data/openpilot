from __future__ import annotations

import math
import time
from dataclasses import replace
from typing import TYPE_CHECKING

import pyray as rl

from cluster_config import (
    AMBER, DESIGN_HEIGHT, DESIGN_WIDTH, MAX_SPEED_KPH, RED, TURN_SIGNAL_BLINK_ON_SECONDS, TURN_SIGNAL_BLINK_PERIOD_SECONDS,
    WHITE, ClusterTheme,
)
from cluster_display import CLUSTER_LANGUAGE_KO, display_speed, format_navi_distance, format_radar_distance, speed_unit
from cluster_models import ClusterUiState
from cluster_scene import (
    MeshStrip, Vec3, longitudinal_render_distance_scale, model_line_lateral_at_forward,
    model_path_lateral_at_forward, render_relative_forward_m_from_scene, strip_from_centerline,
)
from cluster_stock_guidance import StockLanes, StockTurn, turn_label
from cluster_utils import blend_color, smoothstep
from cluster_vehicle_models import ego_model_name

if TYPE_CHECKING:
    from cluster_renderer import ClusterUiRenderer


_LEFT = 60.0
_RIGHT = DESIGN_WIDTH - 64.0
_RAW_TURN_CUE_SWEEP_SECONDS = 0.35
SURROUND_LIGHT_MUTED_TEXT = (55, 60, 64)


def _draw_turn_cue(direction: int, progress: float, dark: bool) -> None:
    center_x = DESIGN_WIDTH / 2.0 + direction * 200.0
    center_y = 350.0
    muted, highlighted = ((156, 108, 55), (246, 194, 122)) if dark else ((125, 85, 48), (82, 41, 12))
    for index in range(3):
        # Emphasize the chevrons from the center of the display outward.
        weight = smoothstep(1.0 - abs(index - progress * 2.0))
        color = rl.Color(*blend_color(muted, highlighted, weight), 255)
        x = center_x + direction * (index - 1) * 19.0
        top = rl.Vector2(x - direction * 5.5, center_y - 9.0)
        point = rl.Vector2(x + direction * 5.5, center_y)
        bottom = rl.Vector2(top.x, center_y + 9.0)
        width = 3.6 + 1.7 * weight
        rl.draw_line_ex(top, point, width, color)
        rl.draw_line_ex(point, bottom, width, color)
        for joint in (top, point, bottom):
            rl.draw_circle_v(joint, width * 0.5, color)


def _draw_side_shading(dark: bool, guidance: bool) -> None:
    # Fade only behind the readouts. Keep the road, lamps and center warnings clear.
    rgb = (12, 20, 30) if dark else (244, 248, 251)
    edge = rl.Color(*rgb, 220)
    inner = rl.Color(*rgb, 160)
    clear = rl.Color(*rgb, 0)
    fade = 535 if guidance else 310
    for x, width, start, end in (
        (0, fade, edge, inner), (fade, 204 if guidance else 300, inner, clear),
        (DESIGN_WIDTH - 610, 300, clear, inner), (DESIGN_WIDTH - 310, 310, inner, edge),
    ):
        rl.draw_rectangle_gradient_h(x, 0, width, DESIGN_HEIGHT, start, end)


def _assist_icon(x: float, y: float, steering: bool, color: tuple[int, int, int]) -> None:
    ink = rl.Color(*color, 255)
    center = rl.Vector2(x, y)
    if steering:
        rl.draw_ring(center, 14, 17, 0, 360, 36, ink)
        rl.draw_line_ex(rl.Vector2(x - 15, y - 3), rl.Vector2(x + 15, y - 3), 3, ink)
        rl.draw_line_ex(center, rl.Vector2(x, y + 15), 4, ink)
        rl.draw_circle_v(center, 5, ink)
    else:
        rl.draw_ring(center, 14, 17, 145, 395, 32, ink)
        rl.draw_line_ex(rl.Vector2(x - 13, y + 9), rl.Vector2(x + 13, y + 9), 3, ink)
        rl.draw_line_ex(center, rl.Vector2(x + 8, y - 9), 3, ink)
        rl.draw_circle_v(center, 4, ink)


def _draw_assist(renderer: ClusterUiRenderer, state: ClusterUiState, accent, muted) -> None:
    # Cruise set speed alone is not evidence that openpilot is controlling speed.
    if state.assist_activity is None:
        return
    steering, longitudinal = state.assist_activity
    korean = renderer.language == CLUSTER_LANGUAGE_KO
    if not (steering or longitudinal):
        if state.cruise_display_state == "paused":
            renderer._draw_text("보조 대기" if korean else "Assist standby", _RIGHT, 58, 26, muted, anchor="right")
        return
    x = _RIGHT
    for active, wheel, label in ((longitudinal, False, "가감속" if korean else "Speed"),
                                 (steering, True, "조향" if korean else "Steering")):
        if active:
            renderer._draw_text(label, x, 58, 27, accent, anchor="right")
            x -= renderer._measure_text(label, 27)[0] + 29
            _assist_icon(x, 58, wheel, accent)
            x -= 52


def _draw_follow(renderer: ClusterUiRenderer, state: ClusterUiState, text, muted, accent, track) -> None:
    # Only L1 supplies the distance. Adjacent targets and raw radar points never substitute for it.
    korean = renderer.language == CLUSTER_LANGUAGE_KO
    lead = next((v for v in state.detected_vehicles if v.primary and v.label.upper() == "L1"
                 and math.isfinite(v.longitudinal_m) and v.longitudinal_m > 0.0), None)
    draw = renderer._draw_text
    draw("앞차 거리" if korean else "Lead distance", _RIGHT, 165, 26, muted, anchor="right")
    if lead is not None:
        distance, unit = format_radar_distance(lead.longitudinal_m, renderer.is_metric).split(maxsplit=1)
        draw(unit, _RIGHT, 256, 30, muted, anchor="right")
        x = _RIGHT - renderer._measure_text(unit, 30)[0] - 12
        draw(distance, x, 231, 100, text, anchor="right")
    else:
        renderer._rounded_rect(_RIGHT - 57, 230, 57, 6, 6, track)

    gap = state.cruise_gap
    if gap is not None and 1 <= gap <= 4 and renderer._cruise_set_visible(state):
        draw("차간 단계" if korean else "Set gap", _RIGHT - 165, 350, 26, muted, anchor="right")
        for i in range(4):
            renderer._rounded_rect(_RIGHT - 143 + 38 * i, 344, 29, 12, 7, accent if i < gap else track)


def _draw_stock_arrow(renderer: ClusterUiRenderer, turn: StockTurn, cx: float, cy: float, ink) -> None:
    """Use the same direction convention as vehicle guidance, including forks."""
    def point(x: float, y: float) -> rl.Vector2:
        return rl.Vector2(cx + x, cy + y)

    def line(a, b) -> None:
        renderer._draw_navi_round_line(point(*a), point(*b), 11, ink)

    if turn.info in (1, 2, 3, 4):
        d = -1 if turn.info in (1, 3) else 1
        if turn.info in (3, 4) or turn.display_type in (0x47, 0x0D, 0x51, 0x2C):
            line((-20 * d, 36), (-20 * d, 9))
            line((-20 * d, 9), (26 * d, -37))
            line((26 * d, -37), (-3 * d, -37))
            line((26 * d, -37), (26 * d, -8))
        else:
            line((-28 * d, 38), (-28 * d, 4))
            center = point(-5 * d, 4)
            start = 180 if d > 0 else 270
            rl.draw_ring(center, 17.5, 28.5, start, start + 90, 16, rl.Color(*ink, 255))
            line((-5 * d, -19), (35 * d, -19))
            line((35 * d, -19), (13 * d, -41))
            line((35 * d, -19), (13 * d, 3))
    elif turn.info == 8:
        rl.draw_ring(point(0, -14), 17, 27, 0, 360, 32, rl.Color(*ink, 255))
        line((-19, 2), (0, 34))
        line((19, 2), (0, 34))
    elif turn.info == 9:
        line((0, 37), (0, -37))
        line((0, -37), (-24, -13))
        line((0, -37), (24, -13))
    else:
        renderer._draw_navi_turn_icon({6: 153, 7: 14, 10: 131}[turn.info], cx, cy, 83)


def stock_route_markings(state: ClusterUiState, path: tuple[MeshStrip, ...], dark: bool) -> tuple[MeshStrip, ...]:
    """Accent a matching bend on the displayed model ribbon. Never infer a destination lane."""
    turn = state.stock_turn
    if (turn is None or turn.fork is not None or state.external_nav_active or not turn.path_fresh or turn.info not in (1, 2, 3, 4)
            or not 0 < turn.distance_m <= 45 or state.lane_change_phase != "idle" or not path):
        return ()
    side = -1 if turn.info in (1, 3) else 1
    if (state.left_signal and side > 0) or (state.right_signal and side < 0):
        return ()

    # Measure in physical metres before the surround camera's forward compression.
    # A slight offset, a departing lane change or an opposite bend is insufficient.
    near = model_path_lateral_at_forward(state, 3.)
    mid = model_path_lateral_at_forward(state, 7.)
    far = model_path_lateral_at_forward(state, 12.)
    if (near is None or mid is None or far is None or not all(map(math.isfinite, (near, mid, far)))
            or side * (mid - near) < .12 or side * (far - mid) < 1.2):
        return ()

    # Reuse the actual clipped ribbon so markers cannot extend past its lead-car cutoff.
    # Stop short of a rendered edge or visible stripe. A bend may leave the
    # camera's corridor before it reaches the navigation turn point.
    scale = longitudinal_render_distance_scale(state)
    boundaries = [(state.left_road_edge_points, state.left_road_edge_lateral_shift_m, -1),
                  (state.right_road_edge_points, state.right_road_edge_lateral_shift_m, 1)]
    boundaries.extend((lane.model_points, lane.model_lateral_shift_m, 1 if lane.offset > state.ego_lane_offset else -1)
                      for lane in state.lanes if lane.visible and lane.model_points)
    centers = []
    length = 0.
    for p, q in zip(path[0].left, path[0].right, strict=True):
        point = Vec3((p.x + q.x) * .5, (p.y + q.y) * .5, p.z + .016)
        forward = max(0., render_relative_forward_m_from_scene(point.y, scale))
        if any((x := model_line_lateral_at_forward(points, forward, shift)) is not None
               and sign * (x - point.x) < .70 for points, shift, sign in boundaries):
            break
        if centers:
            a = centers[-1]
            span = math.hypot(point.x - a.x, point.y - a.y)
            if length + span > 9.0:
                f = (9.0 - length) / span
                centers.append(Vec3(a.x + f * (point.x - a.x), a.y + f * (point.y - a.y), a.z))
                break
            length += span
        centers.append(point)
    if len(centers) < 2:
        return ()
    arrows = []
    target, length = 3.25, 0.
    for a, b in zip(centers, centers[1:]):
        dx, dy = b.x - a.x, b.y - a.y
        span = math.hypot(dx, dy)
        if span < .001:
            continue
        while target <= length + span:
            u, v = dx / span, dy / span
            x, y = a.x + u * (target - length), a.y + v * (target - length)
            tip = Vec3(x, y, a.z + .015)
            wings = (Vec3(x - u * .48 - v * .34, y - v * .48 + u * .34, tip.z), tip,
                     Vec3(x - u * .48 + v * .34, y - v * .48 - u * .34, tip.z))
            arrows.append(strip_from_centerline(wings, .16, (239, 255, 252, 250)))
            target += 2.15
        length += span
    if len(arrows) < 2:
        return ()
    body = (30, 195, 168, 211) if dark else (0, 126, 111, 231)
    strip = strip_from_centerline(tuple(centers), 1.04, body)
    return (replace(strip, left=(*strip.left[:-1], centers[-1]), right=(*strip.right[:-1], centers[-1])), *arrows)


def turn_distance_parts(distance_m: float, is_metric: bool) -> tuple[str, str]:
    """Round only the mode 8 guidance readout. Keep the actual turn position in metres."""
    if not is_metric:
        number, unit = format_navi_distance(max(1.0, distance_m), False).split()
        return number, unit
    step = 5 if distance_m < 30 else 50 if distance_m < 500 else 100
    metres = max(1, math.floor(distance_m / step + 0.5)) * step
    if distance_m >= 1000:
        return f"{metres / 1000:.1f}", "km"
    return str(metres), "m"


def _draw_stock_turn(renderer: ClusterUiRenderer, turn: StockTurn, dark: bool, text) -> None:
    korean = renderer.language == CLUSTER_LANGUAGE_KO
    ink = (89, 229, 204) if dark else (0, 89, 81)
    cx = 505
    distance, unit = turn_distance_parts(turn.distance_m, renderer.is_metric)
    if turn.fork is not None:
        muted = (130, 150, 166) if dark else (91, 109, 124)
        renderer._draw_text("순정 내비" if korean else "Navigation", cx, 36, 22, muted, anchor="center")
        for angle, width, color in ((turn.fork.other_deg, 7, muted), (turn.fork.selected_deg, 12, ink)):
            dx = math.copysign(29 + min(abs(angle) * 2.75, 44), angle)
            prev = rl.Vector2(cx, 169)
            for j in range(11):
                t = j / 10.
                end = rl.Vector2(cx + dx * t * t * (1.5 - .5 * t), 141 - 75 * t)
                renderer._draw_navi_round_line(prev, end, width, color)
                prev = end
            for sign in (-1, 1):
                heading = math.atan2(dx * 1.5, 75.) + sign * .77
                tip = rl.Vector2(cx + dx - 23 * math.sin(heading), 66 + 23 * math.cos(heading))
                renderer._draw_navi_round_line(prev, tip, width, color)
        renderer._draw_text(f"{distance} {unit}", cx, 220, 47, text, anchor="center")
        label = ("왼쪽 분기" if turn.info == 3 else "오른쪽 분기") if korean else ("Keep left" if turn.info == 3 else "Keep right")
        renderer._draw_text(label, cx, 270, 29, ink, anchor="center")
        return
    _draw_stock_arrow(renderer, turn, cx, 130, ink)
    size = 53 if len(distance) <= 3 else 45
    width = renderer._measure_text(distance, size)[0]
    left = cx - (width + 8 + renderer._measure_text(unit, 26)[0]) / 2
    renderer._draw_text(distance, left, 220, size, text)
    renderer._draw_text(unit, left + width + 8, 220 + (size - 26) * .37, 26, text)
    label = turn_label(turn.info, turn.display_type, korean)
    renderer._draw_text(label, cx, 273, min(27, 27 * 202 / max(1., renderer._measure_text(label, 27)[0])),
                        ink, anchor="center")


class LaneStrip:
    """One small scratch buffer per active HUD. Raylib consumes each point by value."""
    __slots__ = ("dark", "accent", "glass", "divider", "line", "base", "active", "highlight", "points",
                 "lanes", "korean", "position", "total")

    def __init__(self, dark: bool, muted):
        self.dark = dark
        self.accent = (89, 229, 204) if dark else (0, 106, 94)
        self.glass = (18, 56, 62) if dark else (217, 250, 246)
        self.divider = rl.Color(*muted, 120)
        self.line = rl.Color(*muted, 190)
        self.base = rl.Color(192, 217, 237, 35) if dark else rl.Color(45, 71, 91, 35)
        self.active = rl.Color(*self.accent, 85 if dark else 60)
        self.highlight = rl.Color(*self.accent, 255)
        self.points = tuple(rl.Vector2(0., 0.) for _ in range(4))
        self.lanes: StockLanes | None = None
        self.korean = False
        self.position = self.total = ""

    def update_labels(self, lanes: StockLanes, korean: bool) -> None:
        if self.lanes is lanes and self.korean == korean:
            return
        self.lanes, self.korean = lanes, korean
        current = lanes.current
        if not 1 <= current <= lanes.total:
            self.position = "현재 미확인" if korean else "Lane -"
        elif lanes.estimated:
            self.position = f"{current}차로 추정" if korean else f"Est. {current}"
        else:
            self.position = f"{current}차로" if korean else f"Lane {current}"
        self.total = f"총 {lanes.total}차로" if korean else f"of {lanes.total}"


def _draw_stock_lanes(renderer: ClusterUiRenderer, lanes: StockLanes, dark: bool, text, muted, with_turn: bool) -> None:
    """The highlighted slot is the ego lane, never a turn instruction."""
    count, current = lanes.total, lanes.current
    if not 1 <= count < 15:
        return
    strip = renderer._lane_strip
    if strip is None or strip.dark != dark:
        renderer._lane_strip = strip = LaneStrip(dark, muted)
    strip.update_labels(lanes, renderer.language == CLUSTER_LANGUAGE_KO)
    cx, y = 505., 345. if with_turn else 190.
    size = 23
    split = cx + (renderer._measure_text(strip.position, size)[0] - renderer._measure_text(strip.total, size)[0]) / 2
    ink = strip.accent if 1 <= current <= count else muted
    renderer._draw_text(strip.position, split - 11, y - 28, size, ink, anchor="right")
    renderer._draw_text(strip.total, split + 11, y - 28, size, text)
    rl.draw_rectangle(int(split), int(y - 37), 2, 18, strip.divider)

    # Reuse the right edge of one lane as the left edge of the next.
    pitch = min(59., 216. / count)
    half = count * .5
    a, b, c, d = strip.points
    a.y = d.y = y
    b.y = c.y = y + 49
    a.x, b.x = cx - half * pitch * .78, cx - half * pitch
    for index in range(1, count + 1):
        offset = (index - half) * pitch
        c.x, d.x = cx + offset, cx + offset * .78
        color = strip.active if index == current else strip.base
        rl.draw_triangle(a, b, c, color)
        rl.draw_triangle(a, c, d, color)
        if index == current:
            rl.draw_line_ex(b, c, 3., strip.highlight)
            # A roof and two windows distinguish the car from the turn arrow.
            center_x = cx + (index - .5 - half) * pitch * (.78 + .22 * .52)
            center_y = y + 49 * .52
            w = min(17., pitch * .55)
            renderer._rounded_rect(center_x - w / 2, center_y - 16, w, 32, w * .55, strip.accent)
            for dy, height in ((-10, 6), (6, 4)):
                renderer._rounded_rect(center_x - w * .37, center_y + dy, w * .74, height, 2, strip.glass)
        a, b, c, d = d, c, b, a

    for j in range(count + 1):
        offset = (j - half) * pitch
        if j == 0 or j == count:
            a.x, a.y = cx + offset * .78, y
            b.x, b.y = cx + offset, y + 49
            rl.draw_line_ex(a, b, 2., strip.line)
        else:
            for depth in (.04, .40, .76):
                a.x, a.y = cx + offset * (.78 + .22 * depth), y + 49 * depth
                b.x, b.y = cx + offset * (.78 + .22 * (depth + .20)), y + 49 * (depth + .20)
                rl.draw_line_ex(a, b, 1.7, strip.line)


def draw_surround_hud(
    renderer: ClusterUiRenderer,
    state: ClusterUiState,
    theme: ClusterTheme,
    signal_lights: tuple[bool, bool] | None = None,
) -> None:
    """Draw the surround driving readouts in the renderer's HUD coordinates."""
    korean = renderer.language == CLUSTER_LANGUAGE_KO
    dark = theme.is_dark
    text = (245, 249, 252) if dark else (20, 32, 44)
    muted = (187, 202, 216) if dark else SURROUND_LIGHT_MUTED_TEXT
    assist = (111, 220, 232) if dark else (0, 87, 102)
    track = (78, 93, 108) if dark else (142, 157, 166)
    draw = renderer._draw_text
    measure = renderer._measure_text
    show_turn = state.stock_turn is not None and not state.external_nav_active
    lanes = state.stock_lanes if not state.external_nav_active and state.gear_text not in ("P", "R", "N") else None
    _draw_side_shading(dark, show_turn or lanes is not None)

    gear = (state.gear_text or "").strip().upper()[:2]
    if len(gear) == 1 and gear in "12345678":
        gear = "D" + gear
    if gear:
        renderer._rounded_rect(_LEFT, 36, 64, 44, 21, text)
        draw(gear, _LEFT + 32, 58, 27, (22, 31, 41) if dark else WHITE, anchor="center")
    clock = state.center_clock_text or ""
    draw(clock, _LEFT + 85, 58, 30, text)
    if state.ev_mode_valid and state.ev_mode_active:
        ev_color = (106, 227, 179) if dark else (0, 101, 75)
        draw("EV", _LEFT + 111 + measure(clock, 30)[0], 58, 28, ev_color)

    for x in (_LEFT, _RIGHT - 290):
        rl.draw_rectangle(int(x), 294, 290, 2, rl.Color(*muted, 90))

    metric = renderer.is_metric
    kph = display_speed(state.display_speed_kph if state.display_speed_kph is not None else state.speed_kph, True)
    speed_value = round(display_speed(min(MAX_SPEED_KPH, max(0.0, kph)), metric))
    speed = str(speed_value)
    speed_font = 188.0 if len(speed) <= 2 else 147.0
    limit = round(display_speed(state.speed_limit_kph or 0, metric))
    if limit > 0 and speed_value > limit:
        over_limit_color = (255, 190, 79) if dark else (119, 64, 0)
        speed_color = RED if speed_value >= limit + display_speed(10.0, metric) else over_limit_color
    else:
        speed_color = text
    draw(speed, _LEFT - 5, 195, speed_font, speed_color)
    draw(speed_unit(metric), _LEFT + measure(speed, speed_font)[0] + 7, 183 + speed_font * .36, 25, muted)

    if limit > 0:
        center = rl.Vector2(_LEFT + 35, 350)
        rl.draw_circle_v(center, 35, rl.Color(*RED, 255))
        rl.draw_circle_v(center, 29, rl.Color(*WHITE, 255))
        draw(str(limit), center.x, center.y, 34 if limit < 100 else 26, (29, 34, 40), anchor="center")
    if renderer._cruise_set_visible(state):
        paused = state.cruise_display_state == "paused"
        label = ("대기" if korean else "Hold") if paused else ("설정" if korean else "Set")
        draw(label, _LEFT + 98, 350, 27, muted)
        draw(renderer._cruise_set_speed_text(state), _LEFT + 290, 348, 54, muted if paused else assist, anchor="right")

    if show_turn:
        _draw_stock_turn(renderer, state.stock_turn, dark, text)
    if lanes is not None:
        _draw_stock_lanes(renderer, lanes, dark, text, muted, show_turn)
    _draw_assist(renderer, state, assist, muted)
    _draw_follow(renderer, state, text, muted, assist, track)

    if state.blindspot_data_valid and (state.left_blindspot or state.right_blindspot):
        if state.left_blindspot and state.right_blindspot:
            label = "양쪽 사각지대" if korean else "Blind spots: both sides"
        elif state.left_blindspot:
            label = "좌측 사각지대" if korean else "Left blind spot"
        else:
            label = "우측 사각지대" if korean else "Right blind spot"
        draw(label, _RIGHT, 429, 29, AMBER if dark else (119, 64, 0), anchor="right")

    if state.rear_lamps is not None and ego_model_name(state.car_fingerprint) == "k8":
        elapsed = renderer._k8_rear_lamp_animation.indicator_elapsed(time.monotonic())
        sweep_seconds = _RAW_TURN_CUE_SWEEP_SECONDS
    else:
        lights = renderer._turn_signal_lights(state) if signal_lights is None else signal_lights
        now = time.perf_counter()
        hazard_start = renderer._hazard_signal_started_at
        starts = (renderer._left_turn_signal_started_at, renderer._right_turn_signal_started_at)
        if hazard_start is not None:
            starts = (hazard_start, hazard_start)
        elapsed = tuple(
            (max(0.0, now - start) % TURN_SIGNAL_BLINK_PERIOD_SECONDS if start is not None else 0.0) if lit else None
            for lit, start in zip(lights, starts, strict=True)
        )
        sweep_seconds = TURN_SIGNAL_BLINK_ON_SECONDS
    for direction, age in zip((-1, 1), elapsed, strict=True):
        if age is not None:
            _draw_turn_cue(direction, min(1.0, age / sweep_seconds), theme.is_dark)

    # Keep existing slowdown and speed-camera cues in the lower left strip.
    rl.rl_push_matrix()
    rl.rl_translatef(_LEFT - 140.0, 241.0, 0.0)
    try:
        next_x = renderer._draw_clean_slowdown_badge(state, theme) or 140.0
        renderer._draw_clean_safety_chip(state, theme, next_x)
    finally:
        rl.rl_pop_matrix()
