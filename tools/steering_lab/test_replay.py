"""Synthetic wheel-angle traces, with no private log data."""
import pytest
from dataclasses import replace
from math import nan

from .compare import Sample, compare
from .replay import forecast_fading, summarize


def turn(side):
  prior = 128. * side
  for i in range(270):
    goal = side * (185. if i < 60 else max(-15., 175. - (i - 60) * .8))
    wheel = side * (142. if i < 60 else max(0., 142. - (i - 60) * .7))
    row = Sample(i / 100., 6., wheel, 0. if i < 60 else -70. * side, i < 60, goal, True, True,
                 .02, .03, 1.3, .1, 0., 0., 25, prior, 2.9, 14.)
    prior = row.limit(goal, prior)
    yield replace(row, command=prior, sent=round(prior, 1))


def fading(t, side):
  return True


class TestTurnReplay:
  def test_hold_then_release_symmetry(self):
    left, right = [list(compare(turn(side), fading)) for side in (1., -1.)]
    assert any(r.hold < r.sample.command - .05 for r in left)
    assert any(r.combined < r.hold - .05 for r in left)
    for a, b in zip(left, right, strict=True):
      assert a.combined == pytest.approx(-b.combined)
      assert a.release == pytest.approx(-b.release)
      assert a.hold == pytest.approx(-b.hold)
      assert a.combined * a.sample.command >= 0.
      assert abs(a.combined) <= abs(a.sample.command) + 1e-4
      if a.sample.command <= 25:
        assert a.sample.command == pytest.approx(a.combined, abs=1e-4)

  @pytest.mark.parametrize("change", [
    {"pressed": False}, {"valid": False}, {"active": False}, {"left": .55}, {"inner_std": .4},
    {"path_std": nan}, {"speed": 11.}, {"speed": 2.},
  ])
  def test_missing_evidence(self, change):
    trace = [replace(r, **change) for r in turn(1.)]
    assert all(r.combined == r.sample.command for r in compare(trace, fading))

  def test_missing_forecast_blocks_release_only(self):
    trace = list(compare(turn(-1.), lambda t, side: False))
    assert any(abs(r.hold - r.sample.command) > .05 for r in trace)
    assert all(abs(r.combined - r.hold) < 1e-4 for r in trace)

  def test_no_history_after_interruption(self):
    rows = list(turn(1.))
    for trace in (rows[:60] + rows[65:], rows[:60] + [replace(rows[60], valid=False)] + rows[61:]):
      for r in list(compare(trace, fading))[60:]:
        assert r.sample.command == r.combined

  def test_limiter_mismatch(self):
    trace = list(compare(turn(1.), fading))
    r = next(v for v in trace if v.combined < v.sample.command - .05)
    with pytest.raises(ValueError):
      summarize([replace(r, sample=replace(r.sample, command=r.sample.command + 2.))])

  def test_fading_uses_only_previous_predictions(self):
    strong = (.1,) * 9
    weak = (.1, .1, .09, .07, .06, .05, .04, .03, .02)
    frames = [(.68, strong), (.73, strong), (.93, weak), (.98, weak), (.995, None), (1.01, None)]
    fade = forecast_fading({"forecast": frames, "begin": 0.})
    assert fade(1., -1.)
    assert not fade(1., 1.)
    assert not fade(1.02, -1.)
    assert not fade(1.4, -1.)
    assert not fade(.90, -1.)
