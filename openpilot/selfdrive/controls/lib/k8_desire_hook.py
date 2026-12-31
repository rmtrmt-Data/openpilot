# k8:100hz
"""K8 NOA v4 Tier-3 unified DesireHelper adapter (`k8_desire_hook.py`).

Consolidates all K8 hooks (`K8CalmPreLaneHelper`, `K8LaneEscapeController`,
`K8ExitEdgeReleaseController`, `OvertakeV2`) so Tier-2 `desire_helper.py` stays
strictly minimal (<= 10 lines vs `origin/navi`) and enforces F16 ALL-OFF parity.
"""
from __future__ import annotations

import time
from typing import Any

from openpilot.selfdrive.carrot.k8_clock import boottime_ns_to_monotonic_s
from openpilot.selfdrive.controls.lib.desire_lib.constants import (
  BLINKER_NONE,
  LaneChangeDirection,
  LaneChangeState,
)
from openpilot.selfdrive.controls.lib.k8_exit_edge_release import (
  K8CalmPreLaneHelper,
  K8ExitEdgeReleaseController,
)
from openpilot.selfdrive.controls.lib.k8_lane_escape import K8LaneEscapeController
from openpilot.selfdrive.controls.lib.overtake_v2 import (
  OvertakeV2,
  PHASE_CHANGING_LEFT,
  PHASE_CHANGING_RIGHT,
  PHASE_PREBLINK_LEFT,
  PHASE_PREBLINK_RIGHT,
)

_OVERTAKE_LATERAL_ACTIVE_PHASES = (
  PHASE_PREBLINK_LEFT,
  PHASE_PREBLINK_RIGHT,
  PHASE_CHANGING_LEFT,
  PHASE_CHANGING_RIGHT,
)


class K8DesireHook:
  """Single Tier-3 orchestrator attached to `DesireHelper`."""

  def __init__(self, dh: Any) -> None:
    self._dh = dh
    self.overtake_v2 = OvertakeV2()
    self.k8_lane_escape = K8LaneEscapeController(dh.params)
    self.k8_exit_edge_release = K8ExitEdgeReleaseController(dh.params)
    self.k8_calm_pre_lane = K8CalmPreLaneHelper(dh.params)
    # Expose existing attributes on DesireHelper for backward compatibility
    dh.overtake_v2 = self.overtake_v2
    dh.k8_lane_escape = self.k8_lane_escape
    dh.k8_exit_edge_release = self.k8_exit_edge_release
    dh.k8_calm_pre_lane = self.k8_calm_pre_lane
    self._k8_escape_dir = BLINKER_NONE
    self._k8_exit_started = False
    self._ov_signal = LaneChangeDirection.none
    self._prev_ov_signal = LaneChangeDirection.none

  @staticmethod
  def line_stamp(carstate: Any) -> float:
    return boottime_ns_to_monotonic_s(getattr(carstate, "laneLineInfoMonoTime", 0), time.monotonic())

  def _overtake_lateral_busy(self) -> bool:
    phase = getattr(getattr(self._dh.overtake_v2, "state", None), "phase", "IDLE")
    return phase in _OVERTAKE_LATERAL_ACTIVE_PHASES

  def before_atc(
    self,
    now: float,
    carstate: Any,
    radar_state: Any,
    carrot_man: Any,
    pre_lane_direction: int,
    lateral_active: bool,
    long_active: bool,
    atc_valid: bool,
    nav_allowed: bool,
    driver_enabled: bool,
    stalk_press: int,
    remote: Any,
    trailer_maneuver_blocked: bool,
  ) -> int:
    dh = self._dh
    controlled_access = dh._controlled_access_road(carstate)
    pre_lane_direction = dh.k8_calm_pre_lane.filter_direction(
      now=now,
      pre_lane_direction=pre_lane_direction,
      carstate=carstate,
      carrot_man=carrot_man,
      controlled_access=controlled_access,
      lane_change_state=dh.lane_change_state,
      atc_pre_lane_move=dh.atc_pre_lane_move,
      driver_enabled=driver_enabled,
    )
    k8_escape_dir, k8_escape_abort = dh.k8_lane_escape.update(
      now=now,
      carstate=carstate,
      radar_state=radar_state,
      left_side=dh.left,
      right_side=dh.right,
      atc_type=str(getattr(carrot_man, "atcType", "")),
      lane_change_state=dh.lane_change_state,
      crossing_since=float(getattr(getattr(dh, "crossing", None), "since", -1.0)),
      lateral_active=lateral_active,
      long_active=long_active,
      atc_valid=atc_valid,
      nav_allowed=nav_allowed,
      lane_change_need_torque=dh.laneChangeNeedTorque,
      driver_enabled=driver_enabled,
      stalk_press=stalk_press,
      remote=remote,
      next_lane_change=dh.next_lane_change,
      desire_disable_count=dh.desire_disable_count,
      trailer_maneuver_blocked=trailer_maneuver_blocked,
      overtake_busy=self._overtake_lateral_busy(),
    )
    self._k8_escape_dir = k8_escape_dir
    if k8_escape_abort and dh.lane_change_state in (LaneChangeState.preLaneChange, LaneChangeState.laneChangeStarting):
      dh.lane_change_state = LaneChangeState.off
      dh.lane_change_direction = LaneChangeDirection.none
      esc_driver_override = (
        driver_enabled
        or stalk_press != BLINKER_NONE
        or bool(remote)
        or bool(getattr(carstate, "brakePressed", False))
        or bool(getattr(carstate, "steeringPressed", False))
        or bool(getattr(carstate, "cruiseCancelState", False))
      )
      if not esc_driver_override:
        dh.prev_desire_enabled = False
    if pre_lane_direction == BLINKER_NONE and k8_escape_dir != BLINKER_NONE:
      pre_lane_direction = k8_escape_dir
    return pre_lane_direction

  def after_fsm(
    self,
    now: float,
    carstate: Any,
    modeldata: Any,
    radar_state: Any,
    carrot_man: Any,
    lateral_active: bool,
    long_active: bool,
    driver_st: int,
    physical_stalk_press: int,
    atc_enabled: bool,
    driver_enabled: bool,
    below_lane_change_speed: bool,
    indicator_valid: bool,
    atc_valid: bool,
    nav_allowed: bool,
    blinker_state: int,
    atc_lane_change_only: bool,
    earlier_exit: bool,
    stalk_press: int,
    remote: Any,
    trailer_maneuver_blocked: bool,
    prev_lane_change_state: Any,
  ) -> None:
    dh = self._dh
    self._k8_exit_started = False

    # 1) Step 4 K8ExitEdgeRelease: runs post-FSM so it bypasses LaneLineCheck=1/2,
    #    1.0s ATC_SOLID_HOLD_S, and AtcPreLaneChange+laneLineProbs[3] deadlock cleanly
    #    without ever hijacking driver-torque starts!
    k8_exit_release, k8_exit_abort = dh.k8_exit_edge_release.update(
      now=now,
      carstate=carstate,
      modeldata=modeldata,
      radar_state=radar_state,
      carrot_man=carrot_man,
      right_side=dh.right,
      atc_type=dh.atc_type,
      blinker_state=blinker_state,
      atc_lane_change_only=atc_lane_change_only,
      earlier_exit=earlier_exit,
      controlled_access=dh._controlled_access_road(carstate),
      lane_change_state=dh.lane_change_state,
      prev_lane_change_state=prev_lane_change_state,
      crossing_since=float(getattr(getattr(dh, "crossing", None), "since", -1.0)),
      lateral_active=lateral_active,
      long_active=long_active,
      atc_valid=atc_valid,
      indicator_valid=indicator_valid,
      nav_allowed=nav_allowed,
      lane_change_need_torque=dh.laneChangeNeedTorque,
      driver_enabled=driver_enabled,
      stalk_press=stalk_press,
      remote=remote,
      next_lane_change=dh.next_lane_change,
      atc_repeat_crossed=dh.atc_repeat_crossed,
      desire_disable_count=dh.desire_disable_count,
      trailer_maneuver_blocked=trailer_maneuver_blocked,
      overtake_busy=self._overtake_lateral_busy(),
    )
    if k8_exit_abort and dh.lane_change_state in (LaneChangeState.preLaneChange, LaneChangeState.laneChangeStarting):
      dh.lane_change_state = LaneChangeState.off
      dh.lane_change_direction = LaneChangeDirection.none
      exit_driver_override = (
        driver_enabled
        or stalk_press != BLINKER_NONE
        or bool(remote)
        or bool(getattr(carstate, "brakePressed", False))
        or bool(getattr(carstate, "steeringPressed", False))
        or bool(getattr(carstate, "cruiseCancelState", False))
      )
      if not exit_driver_override:
        # Non-driver abort (BSD/radar/timeout/toggle-OFF): allow stock fork-right ATC to re-enter
        # preLaneChange on the next tick instead of deadlocking at off while K8ExitEdgeRelease cools down 15 s.
        dh.prev_desire_enabled = False
    elif (
      k8_exit_release
      and dh.lane_change_state == LaneChangeState.preLaneChange
      and not below_lane_change_speed
      and not driver_enabled
    ):
      dh.maneuver_type = "lane_change"
      dh.lane_change_state = LaneChangeState.laneChangeStarting
      dh.lane_change_direction = LaneChangeDirection.right
      dh.lane_change_ll_prob = 1.0
      dh.k8_exit_edge_release.confirm_started(now)
      self._k8_exit_started = True

    # 2) OvertakeV2 hook
    self._prev_ov_signal = self._ov_signal
    self._ov_signal = dh.overtake_v2.apply_to_desire_helper(
      dh,
      carstate,
      modeldata,
      radar_state,
      carrot_man,
      lateral_active=lateral_active,
      long_active=long_active,
      driver_st=driver_st,
      physical_stalk_press=physical_stalk_press,
      atc_enabled=atc_enabled,
      driver_enabled=driver_enabled,
      below_lane_change_speed=below_lane_change_speed,
      sensors_valid=bool(indicator_valid and atc_valid),
      core_sensors_valid=bool(indicator_valid),
      lane_change_state_cls=LaneChangeState,
      lane_change_dir_cls=LaneChangeDirection,
    )

  def after_signal(self, atc_enabled: bool, driver_enabled: bool, nav_allowed: bool) -> None:
    dh = self._dh
    # Clear orphaned OvertakeV2 auto_turn_signal on same-side driver lever takeover
    if self._ov_signal == LaneChangeDirection.none and self._prev_ov_signal != LaneChangeDirection.none and (
      driver_enabled or not atc_enabled
    ):
      dh.auto_turn_signal = LaneChangeDirection.none
      dh.auto_turn_signal_lane_change = False

    # Promote auto_turn_signal for K8LaneEscape, K8ExitEdgeRelease, and (ONLY when K8 NOA ON -> F16!)
    # highway AtcPreLaneChange moves so they always illuminate the physical turn signal.
    if dh.auto_turn_signal == LaneChangeDirection.none and atc_enabled and not driver_enabled and dh.atc_active == 1 and nav_allowed:
      if dh.lane_change_state == LaneChangeState.laneChangeStarting and (
        self._k8_escape_dir != BLINKER_NONE
        or self._k8_exit_started
        or (dh.atc_pre_lane_move and dh.k8_calm_pre_lane.enabled)
      ):
        dh.auto_turn_signal = dh.lane_change_direction
        dh.auto_turn_signal_lane_change = True

    if self._ov_signal != LaneChangeDirection.none:
      dh.auto_turn_signal = self._ov_signal
      dh.auto_turn_signal_lane_change = True
