"""Compare recorded K8 PE turn commands with three offline alternatives.

Run from a built checkout, one or more independent segments:
  python -m tools.steering_lab.replay /path/to/rlog.zst [--csv /tmp/angles.csv]

All angles are steering wheel degrees, left positive. Vehicle motion, driver input
and assist authority are recorded, not resimulated. No control messages are sent.
"""
import argparse
import bisect
import csv
import math
from collections import defaultdict
from pathlib import Path

import capnp
import zstandard

from openpilot.cereal import log
from .compare import Sample, compare

EPS = .05  # half a CAN angle tick


def past(items, time):
  return bisect.bisect_right(items, time, key=lambda item: item[0]) - 1


def decode(path: Path) -> dict:
  signals = defaultdict(list)
  with path.open("rb") as stream, zstandard.ZstdDecompressor().stream_reader(stream) as reader:
    data = reader.read()
  try:
    for event in log.Event.read_multiple_bytes(data, traversal_limit_in_words=2**27):
      name = event.which()
      t = event.logMonoTime * 1e-9
      if name == "carParams":
        cp = event.carParams
        signals["carParams"] = cp.wheelbase, cp.steerRatio, cp.carFingerprint
      elif name == "qRoadEncodeIdx" and "begin" not in signals:
        signals["begin"] = event.qRoadEncodeIdx.timestampEof * 1e-9
      elif name == "carState":
        cs = event.carState
        signals["cs"].append((t, cs.steeringAngleDeg, cs.steeringPressed, cs.vEgoRaw, cs.steeringRateDeg,
                              event.valid and cs.canValid and not cs.steerFaultTemporary and not cs.steerFaultPermanent))
      elif name == "carControl":
        cc = event.carControl
        signals["cc"].append((t, cc.actuators.steeringAngleDeg, cc.actuators.curvature, cc.latActive, event.valid))
      elif name == "carOutput":
        co = event.carOutput.actuatorsOutput
        signals["co"].append((t, co.steeringAngleDeg, co.curvature, event.valid))
      elif name == "modelV2":
        model = event.modelV2
        probs, edges, std = model.laneLineProbs, model.roadEdgeStds, model.position.yStd
        if len(probs) >= 3 and len(edges) >= 2 and len(std) > 10:
          signals["md"].append((t, probs[1], probs[2], edges[0], edges[1], std[10], event.valid))
        else:
          signals["md"].append((t, 0., 0., 0., 0., 0., False))
        speed, yaw = model.velocity.x, model.orientationRate.z
        prediction = None
        if event.valid and min(len(speed), len(yaw)) >= 15:
          prediction = tuple(yaw[i] / speed[i] if speed[i] > 2 else None for i in (0, 6, 8, 9, 10, 11, 12, 13, 14))
        signals["forecast"].append((t, prediction))
      elif name == "sendcan" and event.valid:
        for frame in event.sendcan:
          if frame.src == 0 and frame.address == 0xCB and len(frame.dat) >= 7:
            raw = int.from_bytes(frame.dat, "little")
            angle = (raw >> 32) & 0x3FFF
            if angle & 0x2000:
              angle -= 0x4000
            signals["can"].append((t, angle / 10., (raw >> 28) & 3, (raw >> 48) & 255))
  except capnp.KjException as exc:
    if "ends prematurely" not in str(exc):
      raise
    signals["truncated"] = True
  missing = [key for key in ("cs", "co", "cc", "md", "can", "carParams") if not signals.get(key)]
  if missing:
    raise ValueError(f"Missing full rlog inputs: {missing}")
  if signals["carParams"][2] != "KIA_K8_HEV_PE":
    raise ValueError("Only the K8 HEV PE angle message has been verified")
  signals.setdefault("begin", signals["cs"][0][0])
  return signals


def samples(signals: dict):
  states, outs, controls, models, bus = (signals[k] for k in ("cs", "co", "cc", "md", "can"))
  wheelbase, ratio, _ = signals["carParams"]
  for ts, wheel, pressed, speed, rate, ok in states[:-1]:
    oi = past(outs, ts) + 1
    mi = past(models, ts)
    bi = bisect.bisect_left(bus, ts, key=lambda item: item[0])
    if not 0 < oi < len(outs) or mi < 0 or bi >= len(bus):
      continue
    to, command, curvature, out_ok = outs[oi]
    t, sent, request, authority = bus[bi]
    if t > to or to - ts > .035:
      continue
    # Match the control actually consumed, not a newer request with another curvature.
    ci = past(controls, ts)
    while ci >= 0 and controls[ci][0] >= ts - .06 and controls[ci][2] != curvature:
      ci -= 1
    if ci < 0 or controls[ci][0] < ts - .06:
      continue
    _, target, _, active, ctrl_ok = controls[ci]
    tm, left, right, edge_l, edge_r, std, model_ok = models[mi]
    valid = ok and out_ok and ctrl_ok and model_ok and ts - tm < .15 and (request == 2) == active and abs(sent - command) < .051
    yield Sample(t - signals["begin"], speed, wheel, rate, pressed, target, active, valid, left, right,
                 edge_l if wheel > 0 else edge_r, std, command, sent, authority, outs[oi - 1][1], wheelbase, ratio)


def forecast_fading(signals: dict):
  frames = signals["forecast"]

  def pair(time):
    # Leave a 12 ms guard before the send timestamp. No future driver/vehicle samples.
    i = past(frames, time - .012)
    if i < 1 or time - frames[i][0] > .15 or not 0 < frames[i][0] - frames[i - 1][0] < .09:
      return ()
    two = frames[i - 1][1], frames[i][1]
    if any(frame is None or any(v is None or not math.isfinite(v) for v in frame) for frame in two):
      return ()
    return two

  def fading(time, side):
    now = time + signals["begin"]
    old, new = pair(now - .25), pair(now)
    if not old or not new or not all(-side * f[2] > -side * f[5] >= 0 for f in new):
      return False
    # Positive yaw in the model frame is opposite to steering wheel sign.
    return -side * (sum(f[4] for f in old) - sum(f[4] for f in new)) * .5 >= .015

  return fading


def summarize(results):
  changed = [v for v in results if abs(v.combined - v.sample.command) > EPS]
  release = [v for v in results if abs(v.combined - v.hold) > EPS]
  residual = max((abs(v.sample.limit(v.sample.target, v.sample.before) - v.sample.command) for v in changed), default=0.)
  if residual > EPS:
    raise ValueError("Recorded angle limiter could not be reproduced in the comparison window")
  print(f"samples={len(results)} hold={sum(abs(v.hold - v.sample.command) > EPS for v in results)}",
        f"release={len(release)} combined={len(changed)} limiter_error={residual:.4f}")
  if changed:
    print(f"peak reduction={max(abs(v.sample.command) - abs(v.combined) for v in changed):.2f} deg",
          f"larger={sum(abs(v.combined) > abs(v.sample.command) + EPS for v in changed)}",
          f"opposite={sum(v.combined * v.sample.command < 0 for v in changed)}")
  if release:
    print(f"release window={release[0].sample.t:.3f}..{release[-1].sample.t:.3f} s",
          f"reduction={max(abs(v.hold) - abs(v.combined) for v in release):.2f} deg",
          f"pressed={sum(v.sample.pressed for v in release)}")


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("segments", type=Path, nargs="+")
  parser.add_argument("--csv", type=Path)
  parser.add_argument("--at", type=float, action="append", default=[], help="report the last sample at or before this second, repeatable")
  args = parser.parse_args()
  # Exclusive creation protects input logs and previous reports.
  output = args.csv.open("x", newline="", encoding="utf-8") if args.csv else None
  try:
    if output:
      writer = csv.writer(output)
      writer.writerow("segment,t_s,usable,steering_pressed,wheel_deg,target_deg,can_deg,hold_deg,release_deg,combined_deg,authority_raw".split(","))
    for index, path in enumerate(args.segments, start=1):
      signals = decode(path)
      results = list(compare(samples(signals), forecast_fading(signals)))
      if not results:
        raise ValueError("No synchronized steering messages found")
      print(f"segment={index} partial_tail={bool(signals.get('truncated'))}")
      summarize(results)
      for time in args.at:
        i = bisect.bisect_right(results, time, key=lambda entry: entry.sample.t) - 1
        if i < 0 or time - results[i].sample.t >= .035 or not results[i].sample.usable():
          print(f"t={time:.3f} no synchronized active sample")
          continue
        v = results[i]
        r = v.sample
        print(f"t={r.t:.4f} wheel={r.wheel:.1f} target={r.target:.1f} CAN={r.sent:.1f}",
              f"hold={v.hold:.1f} release={v.release:.1f} both={v.combined:.1f}")
      if output:
        for v in results:
          r = v.sample
          writer.writerow((index, round(r.t, 6), int(r.usable()), int(r.pressed), r.wheel, r.target, r.sent, v.hold, v.release, v.combined, r.authority))
  finally:
    if output:
      output.close()


if __name__ == "__main__":
  main()
