"""NOA v2.2 C4 Read-Only Branch Adapter for 26MY Kia K8 HEV PE (k8_overtake_v2 / k8_noa_v2_2).

Isolates all fork-specific cereal/CAN field reads from noa_bridge.py:
- Normalizes modelV2 lateral coordinates (Right +) -> NOA v2.2 canonical (Left +, Right -) via -y (G1).
- Computes 26MY K8 0x1EA rear corner OLS TTC closing alerts for lca_l / lca_r (G2).
- Captures raw 0:0x2AF 8-byte hex (without modifying steering_touch.py in Step 1, G3).
- Extracts liveTracks.points (dRel, yRel, vRel, aRel) as primary adj_tracks source (G4).
- Extracts 26MY K8 OEM camera lane codes (0x1B5/0x362: carState.leftLaneLine / rightLaneLine).
- Enforces gps_acc = 999.0 fail-closed when GNSS hasFix is False (G9).
- Enforces 100% stock passthrough when actuation_enabled=false / use_noa_longitudinal=false (F16).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
from typing import Any

# 26MY K8 0x1EA rear corner OLS TTC parameters (aligned with verified overtake_v2 calibration)
REAR_CORNER_INVALID_DIST_M = 0.05
REAR_SAT_ENTER_M = 24.85
REAR_SAT_EXIT_M = 24.40
REAR_TTC_WINDOW_SAMPLES = 11
REAR_TTC_MIN_SAMPLES = 6
REAR_TTC_JUMP_RESET_M = 4.0
REAR_TTC_MAX_GAP_S = 0.35
REAR_TTC_CLOSING_MIN_MS = 2.0
REAR_TTC_RECEDE_RELEASE_MS = 0.3
REAR_TTC_LIMIT_LOW_S = 3.0
REAR_TTC_LIMIT_HIGH_S = 3.5
REAR_TTC_HIGH_SPEED_MS = 22.22  # 80 km/h
REAR_TTC_HOLD_S = 0.40

GPS_NO_FIX_ACC_M = 999.0
MAX_ADJ_TRACKS = 16


def _finite(val: Any, default: float = 0.0) -> float:
  try:
    f = float(val)
    return f if math.isfinite(f) else default
  except (TypeError, ValueError):
    return default


def _interp_1d(xs: list[float], ys: list[float], x_target: float) -> float:
  if not xs or not ys or len(xs) != len(ys):
    return 0.0
  if x_target <= xs[0]:
    return _finite(ys[0], 0.0)
  if x_target >= xs[-1]:
    return _finite(ys[-1], 0.0)
  for i in range(len(xs) - 1):
    x0, x1 = xs[i], xs[i + 1]
    if x0 <= x_target <= x1:
      dx = x1 - x0
      if abs(dx) < 1e-6:
        return _finite(ys[i], 0.0)
      t = (x_target - x0) / dx
      return _finite(ys[i], 0.0) + t * (_finite(ys[i + 1], 0.0) - _finite(ys[i], 0.0))
  return _finite(ys[-1], 0.0)


def normalize_model_y(raw_y: float) -> float:
  """Convert openpilot modelV2 lateral y (Right +, Left -) to NOA v2.2 canonical (Left +, Right -)."""
  f = _finite(raw_y, 0.0)
  return -f if f != 0.0 else 0.0


class RearOlsLcaTracker:
  """Pure-Python 26MY K8 0x1EA rear corner OLS closing-TTC tracker (left/right symmetric)."""

  def __init__(self) -> None:
    self.hist: deque[tuple[float, float]] = deque(maxlen=REAR_TTC_WINDOW_SAMPLES)
    self.saturated: bool = False
    self.ttc_closing: bool = False
    self.ttc_hold_s: float = 0.0
    self.min_ttc_s: float = 999.0

  @property
  def active(self) -> bool:
    return self.ttc_closing or self.ttc_hold_s > 0.0

  def reset(self) -> None:
    self.hist.clear()
    self.ttc_closing = False
    self.ttc_hold_s = 0.0
    self.min_ttc_s = 999.0

  def update(self, dist_m: float, now_s: float, *, v_ego_ms: float = 0.0, dt: float = 0.05) -> bool:
    d = _finite(dist_m, 0.0)
    safe_dt = max(0.0, min(0.25, _finite(dt, 0.05)))
    in_sat = (d >= REAR_SAT_ENTER_M) or (self.saturated and d > REAR_SAT_EXIT_M)
    if d <= REAR_CORNER_INVALID_DIST_M or in_sat:
      self.saturated = d >= REAR_SAT_ENTER_M or (self.saturated and d > REAR_SAT_EXIT_M)
      self.hist.clear()
      self.ttc_closing = False
      self.ttc_hold_s = max(0.0, self.ttc_hold_s - safe_dt)
      if not self.active:
        self.min_ttc_s = 999.0
      return self.active

    self.saturated = False
    if self.hist:
      last_t, last_d = self.hist[-1]
      if abs(last_d - d) >= REAR_TTC_JUMP_RESET_M or now_s < last_t or (now_s - last_t) > REAR_TTC_MAX_GAP_S:
        self.hist.clear()
    if not self.hist or now_s > self.hist[-1][0]:
      self.hist.append((now_s, d))

    n = len(self.hist)
    if n >= REAR_TTC_MIN_SAMPLES:
      t0 = self.hist[0][0]
      ts = [pt[0] - t0 for pt in self.hist]
      ds = [pt[1] for pt in self.hist]
      t_mean = sum(ts) / n
      d_mean = sum(ds) / n
      num = sum((tk - t_mean) * (dk - d_mean) for tk, dk in zip(ts, ds))
      den = sum((tk - t_mean) * (tk - t_mean) for tk in ts)
      if den > 1e-6:
        slope = num / den
        ttc_limit = REAR_TTC_LIMIT_HIGH_S if v_ego_ms >= REAR_TTC_HIGH_SPEED_MS else REAR_TTC_LIMIT_LOW_S
        if (-slope) >= REAR_TTC_CLOSING_MIN_MS:
          ttc_s = d / (-slope)
          if ttc_s < ttc_limit:
            self.ttc_closing = True
            self.ttc_hold_s = REAR_TTC_HOLD_S
            self.min_ttc_s = min(self.min_ttc_s, ttc_s)
            return True
        if slope > REAR_TTC_RECEDE_RELEASE_MS:
          self.ttc_closing = False
          self.ttc_hold_s = 0.0
          self.min_ttc_s = 999.0
          return False

    self.ttc_closing = False
    self.ttc_hold_s = max(0.0, self.ttc_hold_s - safe_dt)
    if not self.active:
      self.min_ttc_s = 999.0
    return self.active


@dataclass
class BranchSensorSnapshot:
  t_mono_ms: int = 0
  cruise_enabled: bool = False
  gas_pressed: bool = False
  steer_pressed: bool = False
  hod_touched: bool = False
  v_ego: float = 0.0  # m/s
  v_cruise_kph: float = 0.0
  yaw_rate: float = 0.0  # rad/s
  lat: float = 0.0
  lon: float = 0.0
  alt: float = 0.0
  heading: float = 0.0
  gps_acc: float = GPS_NO_FIX_ACC_M
  lane_y: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0])
  lane_prob: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0])
  lane_std: list[float] = field(default_factory=lambda: [9.9, 9.9, 9.9, 9.9])
  edge_dist_l: float = 0.0
  edge_dist_r: float = 0.0
  edge_std_l: float = 9.9
  edge_std_r: float = 9.9
  wall_dist_l: float = 0.0
  wall_dist_r: float = 0.0
  path_y_at_10m: float = 0.0
  path_y_at_30m: float = 0.0
  path_y_at_60m: float = 0.0
  bsm_l: bool = False
  bsm_r: bool = False
  lca_l: bool = False
  lca_r: bool = False
  lca_ttc_l: float = 999.0
  lca_ttc_r: float = 999.0
  oem_lane_code_l: int = 0
  oem_lane_code_r: int = 0
  raw_0x2af_hex: str = ""
  desire_state: str = "OFF"
  overtake_active: bool = False
  driver_blinker: str = "NONE"
  adj_tracks: list[dict[str, float]] = field(default_factory=list)


def _map_desire_state(raw_state: Any) -> str:
  s = str(raw_state or "").strip()
  if s in ("off", "OFF", "0", ""):
    return "OFF"
  if s in ("preLaneChange", "laneChangeStarting", "laneChangeFinishing"):
    return s
  return s


def _map_driver_blinker(cs: Any) -> str:
  drv_dir = int(getattr(cs, "turnSignalDriverDirection", 0) or 0)
  if drv_dir == 1:
    return "LEFT"
  if drv_dir == 2:
    return "RIGHT"
  left = bool(getattr(cs, "leftBlinker", False))
  right = bool(getattr(cs, "rightBlinker", False))
  if left and not right:
    return "LEFT"
  if right and not left:
    return "RIGHT"
  return "NONE"


class K8BranchAdapter:
  """Read-only adapter bridging my_k8_fork cereal messages to NOA v2.2 canonical schema."""

  def __init__(self, config: Any) -> None:
    self.config = config
    self.rear_lca_l = RearOlsLcaTracker()
    self.rear_lca_r = RearOlsLcaTracker()
    self._last_update_s: float | None = None
    self._last_0x2af_hex: str = ""

  def ingest_can_messages(self, can_msgs: Any) -> None:
    """Record raw Bus 0 addr 0x2AF (8B) without touching steering_touch.py (Step 1 G3)."""
    if not can_msgs:
      return
    for msg in list(can_msgs):
      if int(getattr(msg, "src", -1)) == 0 and int(getattr(msg, "address", -1)) == 0x2AF:
        dat = bytes(getattr(msg, "dat", b""))
        if len(dat) == 8:
          self._last_0x2af_hex = dat.hex()

  def extract_snapshot(
    self,
    *,
    now_s: float,
    t_mono_ms: int,
    car_state: Any = None,
    model_v2: Any = None,
    live_tracks: Any = None,
    gps_msg: Any = None,
    gps_valid: bool = False,
  ) -> BranchSensorSnapshot:
    dt = 0.05 if self._last_update_s is None else max(0.0, min(0.25, now_s - self._last_update_s))
    self._last_update_s = now_s
    snap = BranchSensorSnapshot(t_mono_ms=int(t_mono_ms), raw_0x2af_hex=self._last_0x2af_hex)

    # 1. carState
    if car_state is not None:
      cruise_state = getattr(car_state, "cruiseState", None)
      snap.cruise_enabled = bool(getattr(cruise_state, "enabled", False)) if cruise_state is not None else False
      snap.v_cruise_kph = _finite(getattr(cruise_state, "speed", 0.0), 0.0) * 3.6 if cruise_state is not None else 0.0
      snap.gas_pressed = bool(getattr(car_state, "gasPressed", False))
      snap.steer_pressed = bool(getattr(car_state, "steeringPressed", False))
      st_touch = getattr(car_state, "steeringTouch", None)
      snap.hod_touched = bool(getattr(st_touch, "valid", False) and getattr(st_touch, "touched", False)) if st_touch is not None else False
      snap.v_ego = max(0.0, _finite(getattr(car_state, "vEgo", 0.0), 0.0))
      snap.yaw_rate = _finite(getattr(car_state, "yawRate", 0.0), 0.0)
      snap.bsm_l = bool(getattr(car_state, "leftBlindspot", False))
      snap.bsm_r = bool(getattr(car_state, "rightBlindspot", False))
      snap.driver_blinker = _map_driver_blinker(car_state)
      snap.oem_lane_code_l = int(getattr(car_state, "leftLaneLine", 0) or 0)
      snap.oem_lane_code_r = int(getattr(car_state, "rightLaneLine", 0) or 0)

      # G2: 0x1EA rear corner OLS TTC (left/right symmetric)
      lr_dist = _finite(getattr(car_state, "leftRearLongDist", 0.0), 0.0)
      rr_dist = _finite(getattr(car_state, "rightRearLongDist", 0.0), 0.0)
      snap.lca_l = self.rear_lca_l.update(lr_dist, now_s, v_ego_ms=snap.v_ego, dt=dt)
      snap.lca_r = self.rear_lca_r.update(rr_dist, now_s, v_ego_ms=snap.v_ego, dt=dt)
      snap.lca_ttc_l = round(self.rear_lca_l.min_ttc_s, 3)
      snap.lca_ttc_r = round(self.rear_lca_r.min_ttc_s, 3)

    # 2. GPS (G9: fail-closed gps_acc = 999.0 when hasFix == False)
    if gps_msg is not None and gps_valid and bool(getattr(gps_msg, "hasFix", False)):
      acc = _finite(getattr(gps_msg, "horizontalAccuracy", GPS_NO_FIX_ACC_M), GPS_NO_FIX_ACC_M)
      snap.lat = _finite(getattr(gps_msg, "latitude", 0.0), 0.0)
      snap.lon = _finite(getattr(gps_msg, "longitude", 0.0), 0.0)
      snap.alt = _finite(getattr(gps_msg, "altitude", 0.0), 0.0)
      snap.heading = _finite(getattr(gps_msg, "bearingDeg", 0.0), 0.0)
      snap.gps_acc = acc if acc > 0.0 else GPS_NO_FIX_ACC_M
    else:
      snap.gps_acc = GPS_NO_FIX_ACC_M

    # 3. modelV2 (G1: negate ALL lateral y values -> Left +, Right -)
    if model_v2 is not None:
      meta = getattr(model_v2, "meta", None)
      if meta is not None:
        snap.desire_state = _map_desire_state(getattr(meta, "laneChangeState", "OFF"))
        desire_log = str(getattr(meta, "desireLog", "") or "")
        snap.overtake_active = desire_log.startswith("OV2:")

      pos = getattr(model_v2, "position", None)
      path_xs = [float(v) for v in list(getattr(pos, "x", ()))[:33]] if pos is not None else []
      path_ys = [normalize_model_y(v) for v in list(getattr(pos, "y", ()))[:33]] if pos is not None else []
      path_y_0 = path_ys[0] if path_ys else 0.0
      snap.path_y_at_10m = round(_interp_1d(path_xs, path_ys, 10.0), 4)
      snap.path_y_at_30m = round(_interp_1d(path_xs, path_ys, 30.0), 4)
      snap.path_y_at_60m = round(_interp_1d(path_xs, path_ys, 60.0), 4)

      lane_lines = list(getattr(model_v2, "laneLines", ()))
      lane_probs = list(getattr(model_v2, "laneLineProbs", ()))
      lane_stds = list(getattr(model_v2, "laneLineStds", ()))
      lane_y_out = [0.0, 0.0, 0.0, 0.0]
      lane_prob_out = [0.0, 0.0, 0.0, 0.0]
      lane_std_out = [9.9, 9.9, 9.9, 9.9]
      for i in range(min(4, len(lane_lines))):
        ys = list(getattr(lane_lines[i], "y", ()))
        lane_y_out[i] = round(normalize_model_y(ys[0]) if ys else 0.0, 4)
      for i in range(min(4, len(lane_probs))):
        lane_prob_out[i] = round(max(0.0, min(1.0, _finite(lane_probs[i], 0.0))), 4)
      for i in range(min(4, len(lane_stds))):
        lane_std_out[i] = round(max(0.0, _finite(lane_stds[i], 9.9)), 4)
      snap.lane_y = lane_y_out
      snap.lane_prob = lane_prob_out
      snap.lane_std = lane_std_out

      road_edges = list(getattr(model_v2, "roadEdges", ()))
      road_edge_stds = list(getattr(model_v2, "roadEdgeStds", ()))
      if len(road_edges) >= 2:
        el_xs = [float(v) for v in list(getattr(road_edges[0], "x", ()))[:33]]
        el_ys = [normalize_model_y(v) for v in list(getattr(road_edges[0], "y", ()))[:33]]
        er_xs = [float(v) for v in list(getattr(road_edges[1], "x", ()))[:33]]
        er_ys = [normalize_model_y(v) for v in list(getattr(road_edges[1], "y", ()))[:33]]
        snap.edge_dist_l = round(max(0.0, (el_ys[0] if el_ys else 0.0) - path_y_0), 4)
        snap.edge_dist_r = round(max(0.0, path_y_0 - (er_ys[0] if er_ys else 0.0)), 4)

        # Curve-corrected signed physical wall clearance average over x in [10m, 20m] (§5.3.1; Left+, Right-)
        sample_xs = (10.0, 15.0, 20.0)
        wl_vals = [_interp_1d(el_xs, el_ys, xq) - _interp_1d(path_xs, path_ys, xq) for xq in sample_xs]
        wr_vals = [_interp_1d(path_xs, path_ys, xq) - _interp_1d(er_xs, er_ys, xq) for xq in sample_xs]
        snap.wall_dist_l = round(sum(wl_vals) / len(wl_vals), 4)
        snap.wall_dist_r = round(sum(wr_vals) / len(wr_vals), 4)
      if len(road_edge_stds) >= 2:
        snap.edge_std_l = round(max(0.0, _finite(road_edge_stds[0], 9.9)), 4)
        snap.edge_std_r = round(max(0.0, _finite(road_edge_stds[1], 9.9)), 4)

    # 4. liveTracks.points (G4: already Left + / Right - in Hyundai RadarInterface)
    if live_tracks is not None:
      pts = list(getattr(live_tracks, "points", ()))
      tracks = []
      for p in pts:
        d_rel = _finite(getattr(p, "dRel", math.nan), math.nan)
        y_rel = _finite(getattr(p, "yRel", math.nan), math.nan)
        v_rel = _finite(getattr(p, "vRel", 0.0), 0.0)
        a_rel = _finite(getattr(p, "aRel", 0.0), 0.0)
        if not (math.isfinite(d_rel) and math.isfinite(y_rel)) or d_rel <= 0.0:
          continue
        tracks.append({
          "d_rel": round(d_rel, 3),
          "y_rel": round(y_rel, 3),
          "v_rel": round(v_rel, 3),
          "a_rel": round(a_rel, 3),
        })
      tracks.sort(key=lambda t: t["d_rel"])
      snap.adj_tracks = tracks[:MAX_ADJ_TRACKS]

    return snap

  def apply_actuation_passthrough(self, decision: Any) -> dict[str, Any]:
    """Step 1 safety lock (F16): when actuation_enabled=false / use_noa_longitudinal=false,
    guarantee 100% stock passthrough with zero control intervention."""
    act_on = bool(getattr(self.config, "actuation_enabled", False))
    long_on = bool(getattr(self.config, "use_noa_longitudinal", False))
    return {
      "mode": str(getattr(decision, "effective_mode", "PASSIVE")) if act_on else "PASSIVE",
      "noa_long_active": bool(getattr(decision, "effective_noa_long_active", False)) if long_on else False,
    }
