"""Lead departure cue for the surround display."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import pyray as rl

from cluster_config import DESIGN_WIDTH
from cluster_display import CLUSTER_LANGUAGE_KO
from cluster_k8_lamps import _draw_ground_glow
from cluster_utils import smoothstep

if TYPE_CHECKING:
    from cluster_models import ClusterUiState, LeadStartSample
    from cluster_renderer import ClusterUiRenderer
    from cluster_scene import VehicleBox


_MAX_SAMPLE_AGE_S = 0.30
_MAX_EGO_SPEED_KPH = 0.6
_DRIVE_GEARS = ("D", "1", "2", "3", "4", "5", "6", "7", "8")
_STOP_SPEED_MPS = 0.25
_STOP_DISTANCE_TOLERANCE_M = 0.35
_STOP_TIME_S = 0.65
_DEPARTURE_SPEED_MPS = 0.55
_DEPARTURE_TIME_S = 0.15
_DEPARTURE_GAP_INCREASE_M = 0.45
_DEPARTURE_PROGRESS_M = 0.15
_DEPARTURE_STEP_M = 0.025
_CUE_DURATION_S = 2.6


class LeadStartCue:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._previous: LeadStartSample | None = None
        self._stopped_from: LeadStartSample | None = None
        self._stopped_samples = 0
        self._armed_distance_m: float | None = None
        self._departing_from: LeadStartSample | None = None
        self._departure_peak_m = 0.0
        self._departure_steps = 0
        self._cue_start_s: float | None = None

    def update(self, state: ClusterUiState, now_s: float, *, enabled: bool) -> float | None:
        sample = state.lead_start_sample
        if (
            not enabled or not state.onroad or state.gear_text not in _DRIVE_GEARS
            or not abs(state.speed_kph) <= _MAX_EGO_SPEED_KPH
            or sample is None or not math.isfinite(now_s)
            or not 0.0 <= now_s - sample.time_s <= _MAX_SAMPLE_AGE_S
            or not 1.0 <= sample.distance_m <= 45.0
            or not math.isfinite(sample.relative_speed_mps)
            or sample.track_id < 0
            or not any(
                lead.primary and lead.label == "L1" and lead.source == "radarState"
                and lead.radar_track_id == sample.track_id for lead in state.detected_vehicles
            )
        ):
            self.reset()
            return None

        previous = self._previous
        if previous is not None:
            elapsed_s = sample.time_s - previous.time_s
            if sample.track_id != previous.track_id or elapsed_s > _MAX_SAMPLE_AGE_S:
                self.reset()
            elif elapsed_s <= 0.0:
                if sample != previous:
                    self.reset()
                return self._cue_age(now_s)
            else:
                expected_step_m = (sample.relative_speed_mps + previous.relative_speed_mps) * elapsed_s * 0.5
                distance_step_m = sample.distance_m - previous.distance_m
                # Ignore abrupt reassociations even if the radar reuses a track ID.
                if abs(distance_step_m - expected_step_m) > 0.45:
                    self.reset()

        self._previous = sample
        if abs(sample.relative_speed_mps) <= _STOP_SPEED_MPS:
            self._observe_stop(sample)
        else:
            self._stopped_from = None
            self._stopped_samples = 0
            self._observe_movement(sample, now_s)
        return self._cue_age(now_s)

    def _observe_stop(self, sample: LeadStartSample) -> None:
        self._departing_from = None
        start = self._stopped_from
        if start is None or abs(sample.distance_m - start.distance_m) > _STOP_DISTANCE_TOLERANCE_M:
            if start is not None:
                self._armed_distance_m = None
            self._stopped_from = sample
            self._stopped_samples = 1
            return
        self._stopped_samples += 1
        if self._stopped_samples >= 3 and sample.time_s - start.time_s >= _STOP_TIME_S:
            self._armed_distance_m = sample.distance_m

    def _observe_movement(self, sample: LeadStartSample, now_s: float) -> None:
        armed_distance = self._armed_distance_m
        if armed_distance is None:
            return
        if sample.relative_speed_mps < -_STOP_SPEED_MPS:
            self._armed_distance_m = None
        if sample.relative_speed_mps < _DEPARTURE_SPEED_MPS:
            self._departing_from = None
            return

        start = self._departing_from
        if start is None or sample.distance_m < start.distance_m - 0.1:
            self._departing_from = sample
            self._departure_peak_m = sample.distance_m
            self._departure_steps = 0
            return

        if sample.distance_m > self._departure_peak_m + _DEPARTURE_STEP_M:
            self._departure_peak_m = sample.distance_m
            self._departure_steps += 1
        # Two new distance advances corroborate the reported motion despite quantized radar range.
        if (
            self._departure_steps >= 2
            and sample.time_s - start.time_s >= _DEPARTURE_TIME_S
            and sample.distance_m - armed_distance >= _DEPARTURE_GAP_INCREASE_M
            and sample.distance_m - start.distance_m >= _DEPARTURE_PROGRESS_M
        ):
            self._cue_start_s = now_s
            self._armed_distance_m = None
            self._departing_from = None

    def _cue_age(self, now_s: float) -> float | None:
        if self._cue_start_s is None:
            return None
        age_s = now_s - self._cue_start_s
        if 0.0 <= age_s < _CUE_DURATION_S:
            return age_s
        self._cue_start_s = None
        return None


def _cue_opacity(age_s: float) -> float:
    return smoothstep(age_s / 0.25) * smoothstep((_CUE_DURATION_S - age_s) / 0.55)


def draw_lead_start_badge(renderer: ClusterUiRenderer, age_s: float) -> None:
    opacity = _cue_opacity(age_s)
    if opacity <= 0.0:
        return
    label = "앞차 출발" if renderer.language == CLUSTER_LANGUAGE_KO else "Lead moving"
    font_size = 25.0
    width = renderer._measure_text(label, font_size)[0] + 63.0
    x = DESIGN_WIDTH - 64.0 - width
    y = 94.0 + 7.0 * (1.0 - smoothstep(age_s / 0.25))
    dark = renderer._current_theme().is_dark
    fill = (30, 53, 52) if dark else (221, 238, 231)
    edge = (112, 216, 196) if dark else (61, 114, 104)
    ink = (203, 247, 230) if dark else (29, 75, 64)
    renderer._rounded_rect(x, y, width, 48.0, 30.0, (*fill, round(240 * opacity)),
                           (*edge, round(180 * opacity)), 1.3)

    cx, cy = x + 23.0, y + 24.0
    arrow = rl.Color(*edge, round(255 * opacity))
    tip = rl.Vector2(cx, cy - 7.0)
    for start in (rl.Vector2(cx - 5.0, cy - 2.0), rl.Vector2(cx + 5.0, cy - 2.0), rl.Vector2(cx, cy + 7.0)):
        rl.draw_line_ex(start, tip, 2.2, arrow)
    renderer._draw_text(label, x + 42.0, cy, font_size, (*ink, round(255 * opacity)))


def draw_lead_start_glow(vehicle: VehicleBox, road_z: float, age_s: float) -> None:
    intensity = _cue_opacity(age_s) * (1.0 - 0.6 * smoothstep((age_s - 0.65) / 1.75))
    if intensity <= 0.0:
        return
    spread = smoothstep(age_s / 1.5)
    rl.rl_draw_render_batch_active()
    rl.rl_disable_depth_mask()
    try:
        _draw_ground_glow(vehicle, road_z + 0.018, (0.0, -vehicle.length_m * 0.44),
                          (1.42 + 0.22 * spread, 1.06 + 0.3 * spread), (49, 205, 176), round(218 * intensity))
    finally:
        rl.rl_draw_render_batch_active()
        rl.rl_enable_depth_mask()
