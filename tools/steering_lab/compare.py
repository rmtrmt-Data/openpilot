"""Offline, angle-only counterfactuals. Never import this module into a control process."""
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from math import copysign, isfinite
from types import SimpleNamespace

from opendbc.car.hyundai.carcontroller import apply_steer_angle_limits_physics


@dataclass(frozen=True, slots=True)
class Sample:
  t: float  # seconds relative to the first qcamera frame
  speed: float  # m/s
  wheel: float  # steering wheel degrees, positive to the left
  rate: float
  pressed: bool
  target: float
  active: bool
  valid: bool
  left: float
  right: float
  inner_std: float
  path_std: float
  command: float  # original carOutput, before CAN rounding
  sent: float
  authority: int
  before: float
  wheelbase: float
  ratio: float

  def limit(self, target: float, previous: float) -> float:
    model = SimpleNamespace(position=SimpleNamespace(yStd=[self.path_std] * 11))
    return float(apply_steer_angle_limits_physics(target, previous, self.speed, self.wheel, self.active,
                                                 self.wheelbase, self.ratio, 175., model))

  def usable(self) -> bool:
    return (self.valid and self.active and 0 <= self.left <= 1 and 0 <= self.right <= 1 and self.inner_std >= 0 and
            self.path_std >= 0 and self.wheelbase > 0 and self.ratio > 0 and
            all(isfinite(k) for k in (self.t, self.speed, self.wheel, self.rate, self.target, self.command, self.before,
                                      self.inner_std, self.path_std, self.wheelbase, self.ratio, self.sent)))


@dataclass(frozen=True, slots=True)
class Comparison:
  sample: Sample
  hold: float
  release: float
  combined: float


class Turn:
  """Track one continuous low-speed turn. All three candidates use the same recorded feedback."""
  def __init__(self):
    self.side = 0.
    self.weak_since = None
    self.gap_since = None
    self.gap_reference = 0.
    self.cap = 0.
    self.cap_since = 0.
    self.last_hold = self.last_pressed = self.confirmed = self.armed = -float("inf")
    self.history: deque[Sample] = deque()
    self.bias = 0.

  def hold_target(self, row: Sample, previous: float) -> float:
    # A weak lane estimate alone never triggers a change.
    side = copysign(1., row.wheel)
    if side != self.side:
      self.side = side
      self.weak_since = self.gap_since = None
      self.cap = 0.
      self.last_hold = self.last_pressed = self.confirmed = self.armed = -float("inf")
      self.history.clear()
      self.bias = 0.
    if row.pressed:
      self.last_pressed = row.t
    if row.left >= .10 or row.right >= .10 or row.inner_std <= 1.:
      self.weak_since = None
    elif self.weak_since is None:
      self.weak_since = row.t

    sharp = 15 <= row.speed * 3.6 <= 35 and abs(row.wheel) >= 85
    if self.cap:
      if sharp and row.t - self.cap_since < 1.5 and side * row.target > self.cap > abs(row.wheel) + 5:
        return side * self.cap
      self.cap = 0.
      self.gap_since = None

    weak = self.weak_since is not None and row.t - self.weak_since >= .30
    if not (sharp and weak and row.pressed and side * previous - abs(row.wheel) >= 15.):
      self.gap_since = None
    elif self.gap_since is None:
      self.gap_since = row.t
      self.gap_reference = side * previous
    elif (row.t - self.gap_since >= .10 and abs(row.rate) <= 40 and side * previous - self.gap_reference > 3 and
          side * row.target > side * previous >= 165.):
      self.cap, self.cap_since = abs(previous), row.t
      return previous
    return row.target

  def release_bias(self, row: Sample, fading: Callable[[float, float], bool]) -> float:
    # Use the hold event as a prerequisite even in the release-only comparison.
    side = self.side
    self.history.append(row)
    while len(self.history) > 1 and row.t - self.history[1].t >= .10:
      self.history.popleft()
    old = self.history[0]
    dt = row.t - old.t
    low_speed = 15 <= row.speed * 3.6 <= 35
    if (self.weak_since is not None and row.t - self.weak_since >= .30 and low_speed and
        side * row.command >= 150 and abs(row.wheel) >= 85 and row.t - self.last_pressed < .60):
      self.armed = row.t
    if not low_speed or row.t - self.armed > 1. or side * row.target <= 0 or abs(row.wheel) < 30:
      self.armed = self.confirmed = -float("inf")
      self.bias = 0.
      return 0.

    drop = side * (old.target - row.target)
    back = side * (old.wheel - row.wheel)
    if (.10 <= dt <= .14 and row.t - self.last_hold < .50 and drop >= 4 and back >= 1 and side * row.rate <= -16 and
        side * (row.command - row.wheel) >= 6 and fading(row.t, side)):
      self.confirmed = row.t
    if row.t - self.confirmed < .22 and .10 <= dt <= .14 and drop > 0 and back > 0 and side * row.rate <= 0:
      # Ease in, with no extrapolation beyond the measured wheel position.
      self.bias = max(0., min(10., self.bias + .6, max(self.bias, drop * .15 / dt), side * (row.target - row.wheel)))
    else:
      self.bias = 0.
    return self.bias

  def apply_release(self, row: Sample, old: float, base: float, goal: float) -> float:
    if not self.bias and abs(old - row.before) < .0001 and abs(base - row.command) < .0001:
      return base
    side = self.side
    if self.bias:
      goal = side * min(side * goal, side * row.target - self.bias)
    # Rejoin the unmodified request as it approaches zero. Do not cross neutral earlier.
    b = side * base
    if side * old >= 0 and b < 85 and side * goal < side * old:
      goal = side * max(side * goal, b - max(0., (b - 25.) * .25))
    if side * old >= 0 and side * goal > side * old and side * old < b <= side * row.before:
      goal = old
    return row.limit(goal, old)


def compare(rows: Iterable[Sample], fading: Callable[[float, float], bool]) -> Iterator[Comparison]:
  """Stream a segment without retaining state across invalid samples or gaps in the log."""
  state = Turn()
  prior = None
  last_time = None
  for row in rows:
    if not row.usable():
      prior = last_time = None
      yield Comparison(row, row.command, row.command, row.command)
      continue
    if last_time is None or not 0 < row.t - last_time < .035 or prior is None or abs(row.before - prior.sample.command) > .05:
      state = Turn()
      prior = None
    last_time = row.t
    old_hold, old_release, old_joint = (prior.hold, prior.release, prior.combined) if prior else (row.before,) * 3
    goal = state.hold_target(row, old_hold)
    if abs(goal - row.target) > .1:
      state.last_hold = row.t
    if goal == row.target and abs(old_hold - row.before) < .0001:
      hold = row.command
    else:
      hold = row.limit(goal, old_hold)
    state.release_bias(row, fading)
    release = state.apply_release(row, old_release, row.command, row.target)
    combined = state.apply_release(row, old_joint, hold, goal)
    prior = Comparison(row, hold, release, combined)
    yield prior
