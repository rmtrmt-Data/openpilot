"""Vehicle-agnostic Hyundai/Kia CAN-FD current-lane stabilizer.

Reads 0x1EA byte 15 (ADRV_0x1ea SET_ME_FF) and applies a 5-stage stabilization
pipeline for non-EV4 CAN-FD vehicles:
  1. Hard cross-check against fresh ADASIS MAP_LANE_COUNT (0x4B4 / 0x363),
     failing closed immediately when 0x1EA is absent (0xFF) or frozen on a stale road count.
  2. Standstill / crawl lock (v_ego < 2.8 m/s): freezes transitions on the same road
     so passing cars at red lights cannot cause lane flicker; blocks initial lock below 1.5 m/s.
  3. Camera hard-boundary contradiction guard (0x362 / 0x2A4 leftLaneLine / rightLaneLine):
     blocks transitions to lane > 1 when left line is solid yellow (21/24) or road-edge/barrier,
     and blocks transitions to lane < count when right line is road-edge/barrier.
  4. Temporal mode (>=80% in 2.0 s window) + continuous hold hysteresis:
     1.0 s initial confirm, 1.5 s normal +/-1 lane, 0.7 s direction-matched blinker,
     3.0 s for >=2-lane jump.
  5. Bounded dropout hold (up to 2.0 s) across momentary 0/15 glitches on the same road,
     releasing immediately if MAP_LANE_COUNT changes or steering exceeds 45 deg.

On verified EV4 (ev4_trusted=True), 0x1EA byte 15 keeps its original direct behavior.
"""
from collections import deque

from opendbc.car.hyundai.canfd_signals import ev4_lane_position, fresh_values


class NaviLaneEstimator:
  WINDOW_NS = 2_000_000_000
  INIT_HOLD_NS = 1_000_000_000
  CHANGE_HOLD_NS = 1_500_000_000
  BLINKER_HOLD_NS = 700_000_000
  MULTI_JUMP_HOLD_NS = 3_000_000_000
  DROPOUT_HOLD_NS = 2_000_000_000
  MODE_RATIO_MIN = 0.80
  MAX_STEER_DEG_HOLD = 45.0
  STANDSTILL_LOCK_SPEED_MS = 2.8   # ~10 km/h: freeze lane switches while stopped/crawling
  INIT_MIN_SPEED_MS = 1.5          # ~5.4 km/h: require motion before initial lane lock

  def __init__(self, *, wrapped: bool = False, ev4_trusted: bool = False):
    self.wrapped = wrapped
    self.ev4_trusted = ev4_trusted
    self.display_count = 0
    self.position_msg = "CANFD_NAVI_POSITION_363" if wrapped else "NEW_MSG_4B4"
    self.position_addr = 0x363 if wrapped else 0x4B4
    self.position_size = 16 if wrapped else 8
    self._confirmed = (0, 0)
    self._cand = None
    self._cand_since = 0
    self._last_valid_now = 0
    self._last_now = 0
    self._window = deque()  # (now_ns, (lane, count))

  def reset(self):
    self._confirmed = (0, 0)
    self._cand = None
    self._cand_since = 0
    self._last_valid_now = 0
    self._window.clear()

  @staticmethod
  def _camera_edge_contradicts(lane: int, count: int, left_lane_line: int, right_lane_line: int) -> bool:
    if left_lane_line > 0:
      l_typ = left_lane_line % 10
      # Solid yellow centerline (21/24) or road-edge/barrier (type 3/8) on left -> must be lane 1
      if (left_lane_line in (21, 24) or l_typ in (3, 8)) and lane > 1:
        return True
    if right_lane_line > 0:
      r_typ = right_lane_line % 10
      # Road-edge/barrier (type 3/8) on right -> must be outermost lane (count)
      if r_typ in (3, 8) and lane < count:
        return True
    return False

  def update(self, cp, cp_cam, now: int, *, blinker_dir: int = 0, steering_angle_deg: float = 0.0,
             v_ego: float = 10.0, left_lane_line: int = 0, right_lane_line: int = 0) -> tuple[int, int]:
    lane, count = ev4_lane_position(cp_cam, now)
    if self.ev4_trusted:
      return (lane, count) if (lane > 0 and count > 0) else (0, 0)

    if now < self._last_now:
      self.reset()
    self._last_now = now

    pos = fresh_values(cp, self.position_msg, self.position_addr, self.position_size, now, 1_000_000_000)
    map_count = int(pos.get("MAP_LANE_COUNT", 0)) if pos is not None else 0
    map_valid = 1 <= map_count < 15
    # Keep map-only information out of the verified lane pair consumed by ATC.
    self.display_count = map_count if map_valid else 0
    valid = (lane > 0 and count > 0 and map_valid and count == map_count)

    while self._window and now - self._window[0][0] > self.WINDOW_NS:
      self._window.popleft()

    # Standstill/crawl lock on the same road: ignore sensor jitter from passing vehicles
    if (self._confirmed != (0, 0) and v_ego < self.STANDSTILL_LOCK_SPEED_MS and
        map_valid and map_count == self._confirmed[1] and abs(steering_angle_deg) <= self.MAX_STEER_DEG_HOLD):
      if valid:
        self._last_valid_now = now
      if now - self._last_valid_now <= self.DROPOUT_HOLD_NS:
        self._cand = None
        return self._confirmed

    if valid:
      val = (lane, count)
      self._last_valid_now = now
      self._window.append((now, val))
      edge_contra = self._camera_edge_contradicts(lane, count, left_lane_line, right_lane_line)

      if self._confirmed == (0, 0):
        if edge_contra or v_ego < self.INIT_MIN_SPEED_MS:
          self._cand = None
        elif self._cand != val:
          self._cand = val
          self._cand_since = now
        elif now - self._cand_since >= self.INIT_HOLD_NS:
          self._confirmed = val
          self._cand = None
      elif val == self._confirmed:
        self._cand = None
      elif edge_contra:
        self._cand = None
      else:
        if self._cand != val:
          self._cand = val
          self._cand_since = now
        delta = val[0] - self._confirmed[0]
        blinker_matches = (blinker_dir == 1 and delta < 0) or (blinker_dir == 2 and delta > 0)
        if abs(delta) >= 2:
          need_ns = self.MULTI_JUMP_HOLD_NS
          need_ratio = self.MODE_RATIO_MIN
        elif blinker_matches:
          need_ns = self.BLINKER_HOLD_NS
          need_ratio = 0.0
        else:
          need_ns = self.CHANGE_HOLD_NS
          need_ratio = self.MODE_RATIO_MIN

        if now - self._cand_since >= need_ns:
          if need_ratio <= 0.0:
            self._confirmed = val
            self._cand = None
          else:
            ratio = sum(1 for _, v in self._window if v == val) / max(1, len(self._window))
            if ratio >= need_ratio:
              self._confirmed = val
              self._cand = None
      return self._confirmed

    # Invalid reading or MAP_LANE_COUNT mismatch: hold briefly only on the same road
    # without sharp steering, otherwise fail closed immediately.
    if self._confirmed != (0, 0):
      same_road = map_valid and map_count == self._confirmed[1]
      sharp_turn = abs(steering_angle_deg) > self.MAX_STEER_DEG_HOLD
      if not same_road or sharp_turn or (now - self._last_valid_now > self.DROPOUT_HOLD_NS):
        self.reset()
    else:
      self._cand = None
      self._window.clear()
    return self._confirmed
