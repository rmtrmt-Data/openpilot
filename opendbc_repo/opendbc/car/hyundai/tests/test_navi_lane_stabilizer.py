"""Unit and stress tests for 5-stage NaviLaneEstimator."""
from opendbc.can import CANPacker, CANParser
from opendbc.car.hyundai.navi_lane import NaviLaneEstimator

DBC = "hyundai_canfd_generated"


def _make_parsers():
  pt = CANParser(DBC, [("NEW_MSG_4B4", 0)], 0)
  cam = CANParser(DBC, [("ADRV_0x1ea", 0)], 2)
  return pt, cam, CANPacker(DBC)


def test_cross_validation_and_frozen_count_fail_closed():
  pt, cam, packer = _make_parsers()
  est = NaviLaneEstimator(wrapped=False, ev4_trusted=False)

  def feed(t_s, byte15, map_cnt):
    ts = int(round(t_s * 1e9))
    pt.update([(ts, [packer.make_can_msg("NEW_MSG_4B4", 0, {"POS_OFFSET": 0, "MAP_LANE_COUNT": map_cnt})])])
    cam.update([(ts, [packer.make_can_msg("ADRV_0x1ea", 2, {"SET_ME_FF": byte15})])])
    return est.update(pt, cam, ts, v_ego=25.0)

  # Requires 1.0 s continuous confirmation before initial output
  assert feed(1.0, 0x13, 3) == (0, 0)
  for i in range(1, 19):
    assert feed(1.0 + i * 0.05, 0x13, 3) == (0, 0)
  assert feed(2.0, 0x13, 3) == (1, 3)

  # Frozen 0x1EA count=3 on 4-lane city road or 1-lane garage -> fail-closed immediately
  assert feed(2.1, 0x23, 4) == (0, 0)
  assert feed(2.2, 0x33, 1) == (0, 0)
  assert feed(2.3, 0xFF, 3) == (0, 0)

  # EV4 trusted mode keeps original direct pass-through
  ev4 = NaviLaneEstimator(wrapped=True, ev4_trusted=True)
  cam.update([(2_400_000_000, [packer.make_can_msg("ADRV_0x1ea", 2, {"SET_ME_FF": 0x24})])])
  assert ev4.update(pt, cam, 2_400_000_000) == (2, 4)


def test_five_stage_stabilization_stress_scenarios():
  pt, cam, packer = _make_parsers()
  est = NaviLaneEstimator(wrapped=False, ev4_trusted=False)

  def run_for(t_start, dur_s, byte15, map_cnt=3, *, blinker=0, steer=0.0, v_ego=25.0, ll=0, rl=0):
    res = (0, 0)
    steps = max(1, int(round(dur_s / 0.05)))
    for i in range(steps + 1):
      ts = int(round((t_start + i * 0.05) * 1e9))
      pt.update([(ts, [packer.make_can_msg("NEW_MSG_4B4", 0, {"POS_OFFSET": 0, "MAP_LANE_COUNT": map_cnt})])])
      cam.update([(ts, [packer.make_can_msg("ADRV_0x1ea", 2, {"SET_ME_FF": byte15})])])
      res = est.update(pt, cam, ts, blinker_dir=blinker, steering_angle_deg=steer,
                       v_ego=v_ego, left_lane_line=ll, right_lane_line=rl)
    return res

  # S1. Stopped (< 1.5 m/s) cannot confirm initial lane; moving confirms (2, 3) over 1.05 s
  assert run_for(0.5, 1.2, 0x23, v_ego=0.5) == (0, 0)
  assert run_for(1.8, 1.05, 0x23, v_ego=25.0) == (2, 3)

  # S2. Short 0.85 s bounce to (1, 3) must NOT switch
  assert run_for(2.9, 0.85, 0x13) == (2, 3)
  assert run_for(3.8, 1.0, 0x23) == (2, 3)

  # S3. Opposite blinker must NOT speed up transition
  assert run_for(4.85, 0.75, 0x33, blinker=1) == (2, 3)
  assert run_for(5.65, 1.0, 0x23) == (2, 3)

  # S4. Direction-matched right blinker speeds up (2, 3) -> (3, 3) to 0.7 s
  assert run_for(6.7, 0.75, 0x33, blinker=2) == (3, 3)

  # S5. Standstill lock (< 2.8 m/s) ignores passing-car jitter, still clears on road count change
  assert run_for(7.5, 3.0, 0x23, v_ego=1.0) == (3, 3)
  assert run_for(10.55, 0.1, 0x23, map_cnt=4, v_ego=1.0) == (0, 0)

  # S6. Camera hard-boundary contradiction blocks physically impossible lanes
  assert run_for(10.7, 1.05, 0x13, ll=21) == (1, 3)
  assert run_for(11.8, 2.5, 0x23, ll=21) == (1, 3)
  assert run_for(14.35, 1.0, 0x13, ll=10) == (1, 3)
  assert run_for(15.4, 2.5, 0x23, rl=13) == (1, 3)

  # S7. 2-lane jump (1 -> 3) requires >= 3.0 s
  assert run_for(18.0, 2.0, 0x33) == (1, 3)
  assert run_for(20.05, 1.1, 0x33) == (3, 3)

  # S8. Momentary 0x03 dropout holds up to 2.0 s, then clears
  assert run_for(21.2, 1.5, 0x03) == (3, 3)
  assert run_for(22.75, 0.6, 0x03) == (0, 0)

  # S9. Sharp turn (> 45 deg) during dropout clears immediately
  assert run_for(23.4, 1.05, 0x23) == (2, 3)
  assert run_for(24.5, 0.1, 0x03, steer=55.0) == (0, 0)

  # S10. Clock rollback resets cleanly
  assert run_for(24.7, 1.05, 0x13) == (1, 3)
  assert run_for(5.0, 0.1, 0x13) == (0, 0)
