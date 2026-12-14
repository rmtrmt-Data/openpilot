from dataclasses import replace
from pathlib import Path
import sys

import pytest

CLUSTER = Path(__file__).resolve().parents[1] / "cluster"
sys.path.insert(0, str(CLUSTER))

from cluster_live import standby_state
from cluster_models import DetectedVehicle, LeadStartSample
from cluster_surround_lead_start import LeadStartCue


def observe(cue, time_s, distance_m=8.0, speed_mps=0.0, track_id=31, *, enabled=True, **changes):
  sample = LeadStartSample(track_id, time_s, distance_m, speed_mps)
  lead = DetectedVehicle("L1", distance_m, 0.0, source="radarState", primary=True, radar_track_id=track_id)
  fields = dict(onroad=True, gear_text="D", lead_start_sample=sample, detected_vehicles=(lead,))
  fields.update(changes)
  return cue.update(replace(standby_state(), **fields), time_s, enabled=enabled)


def observe_stop(cue, start_s=10.0, distance_m=8.0, **changes):
  return [observe(cue, start_s + step / 10.0, distance_m, **changes) for step in range(8)]


def observe_departure(cue, start_s=10.8, distance_m=8.0, **changes):
  return [observe(cue, start_s + step / 10.0, distance_m + (step + 1) * 0.12, 1.2, **changes) for step in range(4)]


@pytest.mark.parametrize("gear_text, speed_kph", [("D", 0.0), ("1", -0.05)])
def test_cue_requires_stopped_lead_then_confirmed_forward_movement(gear_text, speed_kph):
  cue = LeadStartCue()
  assert all(age is None for age in observe_stop(cue, gear_text=gear_text, speed_kph=speed_kph))
  assert observe_departure(cue, gear_text=gear_text, speed_kph=speed_kph) == [None, None, None, 0.0]

  for step in range(1, 26):
    time_s = 11.1 + step / 10.0
    assert observe(cue, time_s, 8.48 + step * 0.12, 1.2, gear_text=gear_text,
                   speed_kph=speed_kph) == pytest.approx(step / 10.0)
  assert observe(cue, 13.8, 11.72, 1.2, gear_text=gear_text) is None

  assert all(age is None for age in observe_stop(cue, 13.9, 11.75, gear_text=gear_text))
  assert observe_departure(cue, 14.7, 11.75, gear_text=gear_text) == [None, None, None, 0.0]


@pytest.mark.parametrize("changes", [
  {"enabled": False}, {"onroad": False}, {"gear_text": "P"}, {"gear_text": "R"}, {"gear_text": "N"},
  {"speed_kph": 1.0}, {"lead_start_sample": None},
  {"detected_vehicles": (DetectedVehicle("L1", 8.0, 0.0, source="modelV2", primary=True, radar_track_id=31),)},
  {"detected_vehicles": (DetectedVehicle("L1", 8.0, 0.0, source="radarState", primary=True, radar_track_id=32),)},
])
def test_eligibility_loss_disarms_and_hides_cue(changes):
  cue = LeadStartCue()
  observe_stop(cue)
  assert observe(cue, 10.75, **changes) is None
  assert all(age is None for age in observe_departure(cue))

  observe_stop(cue, 11.2, 8.48)
  assert observe_departure(cue, 12.0, 8.48)[-1] == 0.0
  assert observe(cue, 12.35, 9.02, 1.2, **changes) is None
  assert observe(cue, 12.4, 9.08, 1.2) is None


@pytest.mark.parametrize("track_id, start_s, distance_m", [(32, 10.8, 8.0), (31, 11.2, 8.0), (31, 10.8, 10.0)])
def test_track_switch_data_gap_or_discontinuous_distance_requires_a_new_stop(track_id, start_s, distance_m):
  cue = LeadStartCue()
  observe_stop(cue)
  assert all(age is None for age in observe_departure(cue, start_s, distance_m, track_id=track_id))


def test_duplicate_frames_and_distance_without_motion_do_not_count_as_samples():
  cue = LeadStartCue()
  observe_stop(cue)
  observe(cue, 10.8, 8.19, 1.2)
  for step in range(15):
    repeated = LeadStartSample(31, 10.9, 8.47, 1.2)
    assert observe(cue, 10.9 + step / 100.0, 8.47, 1.2, lead_start_sample=repeated) is None

  for step in range(6):
    assert observe(cue, 11.05 + step / 20.0, 8.47, 1.2) is None


def test_stale_radar_sample_hides_active_cue_immediately():
  cue = LeadStartCue()
  observe_stop(cue)
  assert observe_departure(cue)[-1] == 0.0
  held = LeadStartSample(31, 10.8 + 3 / 10.0, 8.0 + 4 * 0.12, 1.2)
  assert observe(cue, 11.25, 8.48, 1.2, lead_start_sample=held) == pytest.approx(0.15)
  assert observe(cue, 11.41, 8.48, 1.2, lead_start_sample=held) is None
  assert observe(cue, 11.45, 8.9, 1.2) is None


def test_stationary_jitter_and_brief_velocity_spike_do_not_show_cue():
  cue = LeadStartCue()
  observe_stop(cue)
  assert observe(cue, 10.8, 8.31, 1.5) is None
  for step in range(1, 10):
    assert observe(cue, 10.8 + step / 10.0, 8.0 + 0.13 * (step % 2), 0.1) is None
