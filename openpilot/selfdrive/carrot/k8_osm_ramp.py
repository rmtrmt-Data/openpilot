# k8:100hz
"""K8 NOA v4 Step 3: Nationwide OSM 10m ramp curvature decel & Step 4 bifurcation start-node lookup.

Reads `openpilot/selfdrive/carrot/data/k8_osm_kr.bin.zlib` (compiled by `tools/build_k8_osm_db.py`)
lazily ONCE when enabled (zero disk/RAM overhead when `K8OsmRampSpeed` is OFF -> F16 parity).
Pure Python, zero NumPy, O(1) 0.01-deg spatial grid lookup, single monotonic clock domain.

Features:
  - Lookahead Mode (`xTurnInfo in (3, 4)` & `0 < xDistToTurn <= 500 m`): matches upcoming ramp
    start node within heading/corridor tolerance so decel starts smoothly before the gore.
  - On-Ramp Tracing Mode (up to 350 m past gore): odometer + anchor tracking around tight/cloverleaf loops.
  - Tunnel / Underpass Dead Reckoning (up to 4.0 s): integrates `v_ego * dt` if GPS drops while latched.
  - Anti-Mainline Phantom Brake Lock: requires active fork/exit OR confirmed ramp entry (`<=22 m` cross
    & `<=30 deg` heading diff while on ramp/exiting); resets immediately on `atc_paused`.
  - Shared `find_nearby_link_start(...)` API for Step 4 Mode 2 Anti-Bus-Bay Lock A.
"""
from __future__ import annotations

from collections import defaultdict
import math
from pathlib import Path
import struct
import zlib

MAGIC = b"K8OSMR01"
DEFAULT_DB_PATH = Path(__file__).resolve().parent / "data" / "k8_osm_kr.bin.zlib"

KIND_MOTORWAY_LINK = 0
KIND_TRUNK_LINK = 1

DEG_TO_RAD = math.pi / 180.0
EARTH_R_M = 6371000.0
GRID_SCALE = 100.0  # 0.01 deg cells (~1.1 km N-S x ~0.88 km E-W in Korea)

# Exact same radius -> kph table as vehicle_navi_atc.py (pure-Python lookup, zero NumPy)
CURVE_LOOKUP_BP = (
  0.0, 1.0 / 800.0, 1.0 / 670.0, 1.0 / 560.0, 1.0 / 440.0, 1.0 / 360.0,
  1.0 / 265.0, 1.0 / 190.0, 1.0 / 135.0, 1.0 / 85.0, 1.0 / 55.0, 1.0 / 30.0, 1.0 / 25.0,
)
CURVE_LOOKUP_VALS = (300.0, 150.0, 120.0, 110.0, 100.0, 90.0, 80.0, 70.0, 60.0, 50.0, 40.0, 15.0, 5.0)

# Physical gating constants (explicit units)
KOREA_LAT_MIN = 33.0
KOREA_LAT_MAX = 39.0
KOREA_LON_MIN = 124.0
KOREA_LON_MAX = 132.0
MIN_SPEED_MPS = 2.0               # ~7.2 kph minimum motion
LOOKAHEAD_MAX_DIST_M = 500.0      # m: max distance to start pre-gore ramp lookahead
LOOKAHEAD_DIST_TOL_M = 130.0      # m: tolerance around xDistToTurn for start node match
LOOKAHEAD_MAX_CROSS_M = 70.0      # m: corridor width on curved highway approach
LOOKAHEAD_WRONG_SIDE_M = 8.0      # m: reject ramps branching to opposite side of fork direction
LOOKAHEAD_WRONG_HDG_DEG = 12.0    # deg: signed divergence guard (prevents keep-left latching right ramp!)
LOOKAHEAD_MAX_HDG_DEG = 45.0      # deg: exit gore divergence angle tolerance
ON_RAMP_MAX_CROSS_M = 22.0        # m: lateral lock to matched ramp anchor
ON_RAMP_MIN_ALONG_M = -35.0       # m: behind anchor tolerance
ON_RAMP_MAX_ALONG_M = 75.0        # m: ahead of anchor tolerance
ON_RAMP_MAX_HDG_DEG = 30.0        # deg: tight heading lock on ramp (anti-parallel-road)
MAX_ON_RAMP_TRACE_M = 350.0       # m: trace curve apexes up to 350m past gore
APEX_PASSED_MARGIN_M = 15.0       # m: keep apex target briefly while clearing apex
TBT_DROPOUT_HOLD_S = 5.0          # s: bridge K8_CAN_SPEC 3.8 pre-fork TBT dropout (2.9..4.6s @ 40..80m)
DR_MAX_S = 4.0                    # s: max wheel-speed dead reckoning during tunnel GPS loss
MAX_DT_S = 0.5                    # s: dt clamp against process pauses
MIN_PV_RAMP_KPH_S = 10.8          # kph/s (3.0 m/s^2): F25 bumpless start without starving late-detected sharp ramps
SENTINEL_SPEED_KPH = 250.0

# Shared /dev/shm/params IPC for Step 4 Mode 2 (zero OSM DB load in 20Hz modeld!)
K8_OSM_EXIT_HINT_KEY = "K8OsmExitHint"
OSM_EXIT_HINT_TTL_S = 1.0
OSM_EXIT_HINT_PUBLISH_INTERVAL_S = 0.2
OSM_EXIT_HINT_CLOCK_TOL_S = 0.05
RIGHT_EXIT_MIN_CROSS_M = -6.0     # m: allow centered/rightward decel lane, reject left-side ramps
RIGHT_EXIT_MIN_SIGNED_HDG_DEG = -10.0  # deg: reject leftward merging ramps
RIGHT_EXIT_MAX_SIGNED_HDG_DEG = 35.0   # deg: allow rightward exit divergence

_DB_CACHE: dict[Path, "K8OsmRampDB | None"] = {}


def interp_curve_speed_kph(radius_m: float) -> float:
  """Pure-Python exact equivalent of `vehicle_navi_atc.curve_speed_for_radius(radius_m)`."""
  if not math.isfinite(radius_m) or radius_m <= 0.0:
    return SENTINEL_SPEED_KPH
  inv_r = 1.0 / max(radius_m, 1.0)
  bp = CURVE_LOOKUP_BP
  vals = CURVE_LOOKUP_VALS
  if inv_r <= bp[0]:
    return vals[0]
  if inv_r >= bp[-1]:
    return vals[-1]
  for i in range(1, len(bp)):
    if inv_r <= bp[i]:
      span = bp[i] - bp[i - 1]
      frac = (inv_r - bp[i - 1]) / span if span > 0.0 else 0.0
      return vals[i - 1] + frac * (vals[i] - vals[i - 1])
  return vals[-1]


def calculate_approach_speed_kph(
  dist_m: float,
  target_kph: float,
  ctrl_end_s: float,
  decel_rate_mps2: float,
) -> float:
  """Exact kinematic decel profile matching `CarrotServ.calculate_current_speed` (F25/F26 monotonic)."""
  if not (math.isfinite(dist_m) and math.isfinite(target_kph) and math.isfinite(decel_rate_mps2)):
    return SENTINEL_SPEED_KPH
  if target_kph >= SENTINEL_SPEED_KPH:
    return SENTINEL_SPEED_KPH
  safe_spd = max(0.0, target_kph) / 3.6
  decel_dist = dist_m - safe_spd * max(0.0, ctrl_end_s)
  if decel_dist <= 0.0:
    return max(0.0, min(SENTINEL_SPEED_KPH, target_kph))
  decel = max(0.1, decel_rate_mps2)
  v2 = safe_spd * safe_spd + 2.0 * decel * decel_dist
  spd_kph = math.sqrt(v2) * 3.6 if v2 > 0.0 else target_kph
  return max(target_kph, min(SENTINEL_SPEED_KPH, spd_kph))


def _signed_angle_diff_deg(origin_deg: float, target_deg: float) -> float:
  """Signed bearing change `target - origin` in `(-180, +180]` deg (`+` = right/CW, `-` = left/CCW)."""
  return ((target_deg - origin_deg + 180.0) % 360.0) - 180.0


def _angle_diff_deg(a: float, b: float) -> float:
  return abs(_signed_angle_diff_deg(a, b))


def encode_osm_exit_hint(ts_mono: float, hit: bool) -> str:
  return f"{ts_mono:.3f}|{1 if hit else 0}"


def decode_osm_exit_hint(raw: object) -> tuple[float, bool] | None:
  if raw is None:
    return None
  if isinstance(raw, bytes):
    try:
      text = raw.decode("ascii")
    except UnicodeDecodeError:
      return None
  elif isinstance(raw, str):
    text = raw
  else:
    return None
  parts = text.strip().split("|")
  if len(parts) != 2:
    return None
  try:
    ts_mono = float(parts[0])
    flag = int(parts[1])
  except (TypeError, ValueError):
    return None
  if not math.isfinite(ts_mono) or ts_mono <= 0.0 or flag not in (0, 1):
    return None
  return ts_mono, bool(flag)


def _project_along_cross_m(
  origin_lat: float,
  origin_lon: float,
  origin_hdg_deg: float,
  target_lat: float,
  target_lon: float,
) -> tuple[float, float]:
  """Project `target` into `origin` heading frame -> `(along_m, cross_right_m)`."""
  mlat = 0.5 * (origin_lat + target_lat) * DEG_TO_RAD
  east = (target_lon - origin_lon) * DEG_TO_RAD * math.cos(mlat) * EARTH_R_M
  north = (target_lat - origin_lat) * DEG_TO_RAD * EARTH_R_M
  rad = origin_hdg_deg * DEG_TO_RAD
  sin_h = math.sin(rad)
  cos_h = math.cos(rad)
  along = east * sin_h + north * cos_h
  cross_right = east * cos_h - north * sin_h
  return along, cross_right


class K8OsmRampDB:
  """In-memory O(1) spatial grid of Korean motorway_link & trunk_link starts, anchors, and apexes."""

  def __init__(self, links: list[tuple[int, int, tuple[tuple[float, float, float, float], ...], tuple[tuple[float, float], ...]]]):
    # Each link: (kind, total_len_m, anchors[(lat, lon, hdg_deg, s_m)], apexes[(s_m, radius_m)])
    self.links = links
    self.start_grid: dict[tuple[int, int], list[int]] = defaultdict(list)
    self.anchor_grid: dict[tuple[int, int], list[tuple[int, int]]] = defaultdict(list)
    for li, (_, _, anchors, _) in enumerate(links):
      if not anchors:
        continue
      s_lat, s_lon, _, _ = anchors[0]
      self.start_grid[(int(s_lat * GRID_SCALE), int(s_lon * GRID_SCALE))].append(li)
      for ai, (alat, alon, _, _) in enumerate(anchors):
        self.anchor_grid[(int(alat * GRID_SCALE), int(alon * GRID_SCALE))].append((li, ai))

  @classmethod
  def load(cls, path: Path = DEFAULT_DB_PATH) -> "K8OsmRampDB":
    raw = zlib.decompress(path.read_bytes())  # k8:100hz-ok (one-time lazy load)
    if len(raw) < 12 or raw[:8] != MAGIC:
      raise ValueError(f"Invalid K8 OSM DB magic in {path}")
    (num_links,) = struct.unpack_from("<I", raw, 8)
    off = 12
    links = []
    for _ in range(num_links):
      kind, n_anc, n_apx, total_len_m = struct.unpack_from("<BBBH", raw, off)
      off += 5
      anchors = []
      for _ in range(n_anc):
        lat_e6, lon_e6, hdg_d10, s_m = struct.unpack_from("<iiHH", raw, off)
        off += 12
        anchors.append((lat_e6 * 1e-6, lon_e6 * 1e-6, hdg_d10 * 0.1, float(s_m)))
      apexes = []
      for _ in range(n_apx):
        s_m, r_m = struct.unpack_from("<HH", raw, off)
        off += 4
        apexes.append((float(s_m), float(r_m)))
      links.append((kind, total_len_m, tuple(anchors), tuple(apexes)))
    return cls(links)

  def _grid_cells(self, lat: float, lon: float, radius_cells: int = 1) -> list[tuple[int, int]]:
    cy = int(lat * GRID_SCALE)
    cx = int(lon * GRID_SCALE)
    return [(cy + dy, cx + dx) for dy in range(-radius_cells, radius_cells + 1)
            for dx in range(-radius_cells, radius_cells + 1)]

  def find_nearby_link_start(
    self,
    lat: float,
    lon: float,
    heading_deg: float,
    *,
    kind_filter: tuple[int, ...] | None = None,
    min_along_m: float = -15.0,
    max_along_m: float = 45.0,
    max_cross_m: float = 22.0,
    max_hdg_diff_deg: float = 30.0,
    max_anchor_s_m: float = 0.0,
    require_right_exit: bool = False,
  ) -> tuple[float, float, int] | None:
    """Find nearest bifurcation link start/entry anchor (shared with Step 4 Mode 2 Anti-Bus-Bay Lock A).

    Returns `(along_m, cross_right_m, kind)` or `None`.
    When `max_anchor_s_m > 0`, also inspects 80 m `anchor_grid` nodes with `s_m <= max_anchor_s_m`
    (handles stitched OSM bridges/decel lanes tagged `trunk_link` upstream of the physical opening).
    When `require_right_exit=True`, enforces rightward/parallel divergence and rejects left-side ramps.
    """
    if not (math.isfinite(lat) and math.isfinite(lon) and math.isfinite(heading_deg)):
      return None
    if not (KOREA_LAT_MIN <= lat <= KOREA_LAT_MAX and KOREA_LON_MIN <= lon <= KOREA_LON_MAX):
      return None

    best: tuple[float, float, float, int] | None = None
    cells = self._grid_cells(lat, lon, radius_cells=1)
    for cell in cells:
      for li in self.start_grid.get(cell, ()):
        kind, _, anchors, _ = self.links[li]
        if kind_filter is not None and kind not in kind_filter:
          continue
        s_lat, s_lon, s_hdg, _ = anchors[0]
        sd = _signed_angle_diff_deg(heading_deg, s_hdg)
        if abs(sd) > max_hdg_diff_deg:
          continue
        if require_right_exit and not (RIGHT_EXIT_MIN_SIGNED_HDG_DEG <= sd <= RIGHT_EXIT_MAX_SIGNED_HDG_DEG):
          continue
        along, cross = _project_along_cross_m(lat, lon, heading_deg, s_lat, s_lon)
        if not (min_along_m <= along <= max_along_m and abs(cross) <= max_cross_m):
          continue
        if require_right_exit and cross < RIGHT_EXIT_MIN_CROSS_M:
          continue
        score = math.hypot(along, cross)
        if best is None or score < best[0]:
          best = (score, along, cross, kind)
      if max_anchor_s_m > 0.0:
        for li, ai in self.anchor_grid.get(cell, ()):
          if ai == 0:
            continue
          kind, _, anchors, _ = self.links[li]
          if kind_filter is not None and kind not in kind_filter:
            continue
          a_lat, a_lon, a_hdg, s_m = anchors[ai]
          if s_m > max_anchor_s_m:
            continue
          sd = _signed_angle_diff_deg(heading_deg, a_hdg)
          if abs(sd) > max_hdg_diff_deg:
            continue
          if require_right_exit and not (RIGHT_EXIT_MIN_SIGNED_HDG_DEG <= sd <= RIGHT_EXIT_MAX_SIGNED_HDG_DEG):
            continue
          along, cross = _project_along_cross_m(lat, lon, heading_deg, a_lat, a_lon)
          if not (-45.0 <= along <= 55.0 and abs(cross) <= max_cross_m):
            continue
          if require_right_exit and cross < RIGHT_EXIT_MIN_CROSS_M:
            continue
          score = math.hypot(along, cross)
          if best is None or score < best[0]:
            best = (score, along, cross, kind)
    if best is None:
      return None
    return best[1], best[2], best[3]


def get_k8_osm_db(path: Path = DEFAULT_DB_PATH) -> K8OsmRampDB | None:
  """Singleton lazy loader for `k8_osm_kr.bin.zlib` (never raises; returns None if missing/corrupt)."""
  if path in _DB_CACHE:
    return _DB_CACHE[path]
  try:
    db = K8OsmRampDB.load(path)
  except Exception:
    db = None
  _DB_CACHE[path] = db
  return db


class K8OsmRampController:
  """20Hz-lightweight nationwide OSM ramp curvature speed controller with 4.0s tunnel DR."""

  def __init__(self, db_path: Path = DEFAULT_DB_PATH, *, db: K8OsmRampDB | None = None):
    self._db_path = db_path
    self._db: K8OsmRampDB | None = db
    self._db_loaded = db is not None
    self._prev_now: float | None = None
    self._odo_m = 0.0
    self._dr_elapsed_s = 0.0
    self._tbt_lost_s = 0.0
    self._ramped_kph = SENTINEL_SPEED_KPH
    # Active latch: (link_idx, odo_at_s0, latched_from_lookahead)
    self._latch: tuple[int, float, bool] | None = None
    self.last_match_kind: int = -1
    self.last_s_cur_m: float = 0.0
    self.last_target_kph: float = SENTINEL_SPEED_KPH

  def reset(self) -> None:
    self._latch = None
    self._dr_elapsed_s = 0.0
    self._tbt_lost_s = 0.0
    self._ramped_kph = SENTINEL_SPEED_KPH
    self.last_match_kind = -1
    self.last_s_cur_m = 0.0
    self.last_target_kph = SENTINEL_SPEED_KPH

  def _ensure_db(self) -> K8OsmRampDB | None:
    if not self._db_loaded:
      self._db_loaded = True
      self._db = get_k8_osm_db(self._db_path)
    return self._db

  def _match_on_ramp_anchor(
    self,
    db: K8OsmRampDB,
    lat: float,
    lon: float,
    heading_deg: float,
    *,
    only_link_idx: int | None = None,
  ) -> tuple[int, float] | None:
    best: tuple[float, int, float] | None = None
    for cell in db._grid_cells(lat, lon, radius_cells=1):
      for li, ai in db.anchor_grid.get(cell, ()):
        if only_link_idx is not None and li != only_link_idx:
          continue
        _, total_len_m, anchors, apexes = db.links[li]
        if not apexes:
          continue
        alat, alon, ahdg, s_m = anchors[ai]
        if _angle_diff_deg(heading_deg, ahdg) > ON_RAMP_MAX_HDG_DEG:
          continue
        along, cross = _project_along_cross_m(alat, alon, ahdg, lat, lon)
        if not (ON_RAMP_MIN_ALONG_M <= along <= ON_RAMP_MAX_ALONG_M and abs(cross) <= ON_RAMP_MAX_CROSS_M):
          continue
        s_cur = max(0.0, min(float(total_len_m), s_m + along))
        if s_cur > MAX_ON_RAMP_TRACE_M + 20.0:
          continue
        score = abs(cross) + 0.25 * abs(along)
        if best is None or score < best[0]:
          best = (score, li, s_cur)
    if best is None:
      return None
    return best[1], best[2]

  def _match_lookahead_start(
    self,
    db: K8OsmRampDB,
    lat: float,
    lon: float,
    heading_deg: float,
    x_turn_info: int,
    x_dist_m: float,
  ) -> tuple[int, float] | None:
    """Match upcoming ramp start node along `[0 .. x_dist_m + tol]` -> `(link_idx, along_to_start_m)`."""
    rad = heading_deg * DEG_TO_RAD
    cos_lat = max(0.1, math.cos(lat * DEG_TO_RAD))
    # Collect grid cells at ego + mid + turn point (covers up to 500m cleanly)
    cells: set[tuple[int, int]] = set()
    for step_d in (0.0, 0.5 * x_dist_m, x_dist_m):
      dlat = (step_d * math.cos(rad)) / EARTH_R_M / DEG_TO_RAD
      dlon = (step_d * math.sin(rad)) / (EARTH_R_M * cos_lat) / DEG_TO_RAD
      cells.update(db._grid_cells(lat + dlat, lon + dlon, radius_cells=1))

    min_along = max(0.0, x_dist_m - LOOKAHEAD_DIST_TOL_M)
    max_along = min(LOOKAHEAD_MAX_DIST_M + LOOKAHEAD_DIST_TOL_M, x_dist_m + LOOKAHEAD_DIST_TOL_M)
    best: tuple[float, int, float] | None = None

    for cell in cells:
      for li in db.start_grid.get(cell, ()):
        _, _, anchors, apexes = db.links[li]
        if not apexes:
          continue
        s_lat, s_lon, s_hdg, _ = anchors[0]
        sd0 = _signed_angle_diff_deg(heading_deg, s_hdg)
        if abs(sd0) > LOOKAHEAD_MAX_HDG_DEG:
          continue
        # Inspect ramp departure direction (signed heading change & lateral side)
        dep_sd = sd0
        if len(anchors) >= 2:
          a1_lat, a1_lon, a1_hdg, _ = anchors[1]
          sd1 = _signed_angle_diff_deg(heading_deg, a1_hdg)
          if abs(sd1) > abs(dep_sd):
            dep_sd = sd1
          _, dep_cross = _project_along_cross_m(s_lat, s_lon, heading_deg, a1_lat, a1_lon)
        else:
          dep_cross = 0.0
        along, cross = _project_along_cross_m(lat, lon, heading_deg, s_lat, s_lon)
        if not (min_along <= along <= max_along and abs(cross) <= LOOKAHEAD_MAX_CROSS_M):
          continue
        # Strictly reject ramps diverging to the OPPOSITE side of fork direction!
        if x_turn_info == 4 and (cross < -LOOKAHEAD_WRONG_SIDE_M or dep_sd < -LOOKAHEAD_WRONG_HDG_DEG or dep_cross < -6.0):
          continue
        if x_turn_info == 3 and (cross > LOOKAHEAD_WRONG_SIDE_M or dep_sd > LOOKAHEAD_WRONG_HDG_DEG or dep_cross > 6.0):
          continue
        score = abs(along - x_dist_m) + 0.5 * abs(cross)
        if best is None or score < best[0]:
          best = (score, li, along)
    if best is None:
      return None
    return best[1], best[2]

  def update(
    self,
    *,
    now: float,
    lat: float,
    lon: float,
    heading_deg: float,
    gps_fresh: bool,
    v_ego_mps: float,
    x_turn_info: int,
    x_dist_to_turn_m: float,
    on_ramp_can: bool,
    atc_paused: bool,
    speed_factor: float = 1.0,
    lower_limit_kph: float = 30.0,
    ctrl_end_s: float = 3.0,
    decel_rate_mps2: float = 1.2,
    enabled: bool = False,
  ) -> float:
    """Return conservative ramp curve speed target in kph, or `250.0` (no intervention)."""
    if not enabled:
      self.reset()
      self._prev_now = now
      return SENTINEL_SPEED_KPH

    if self._prev_now is None or now < self._prev_now:
      dt = 0.0
    else:
      dt = min(MAX_DT_S, max(0.0, now - self._prev_now))
    self._prev_now = now

    if (atc_paused or not math.isfinite(v_ego_mps) or v_ego_mps < MIN_SPEED_MPS or
        not math.isfinite(speed_factor) or not math.isfinite(lower_limit_kph)):
      self.reset()
      return SENTINEL_SPEED_KPH

    db = self._ensure_db()
    if db is None:
      self.reset()
      return SENTINEL_SPEED_KPH

    self._odo_m += v_ego_mps * dt
    has_fork = (x_turn_info in (3, 4)) and math.isfinite(x_dist_to_turn_m) and (0.0 < x_dist_to_turn_m <= LOOKAHEAD_MAX_DIST_M)
    near_fork = (x_turn_info in (3, 4)) and math.isfinite(x_dist_to_turn_m) and (-50.0 <= x_dist_to_turn_m <= 120.0)

    gps_ok = (
      gps_fresh
      and math.isfinite(lat) and math.isfinite(lon) and math.isfinite(heading_deg)
      and KOREA_LAT_MIN <= lat <= KOREA_LAT_MAX
      and KOREA_LON_MIN <= lon <= KOREA_LON_MAX
    )

    if gps_ok:
      self._dr_elapsed_s = 0.0
      matched = False

      # 1) On-ramp anchor tracking:
      #    While latched from pre-gore lookahead on mainline (`from_la=True` & not `on_ramp_can`),
      #    ONLY refine against the SAME latched link ID so parallel links/merge ramps never hijack!
      if on_ramp_can:
        anc_hit = self._match_on_ramp_anchor(db, lat, lon, heading_deg)
        if anc_hit is not None:
          li, s_cur = anc_hit
          self._latch = (li, self._odo_m - s_cur, False)
          self._tbt_lost_s = 0.0
          matched = True
      elif self._latch is not None:
        latched_li, _, from_la = self._latch
        anc_hit = self._match_on_ramp_anchor(db, lat, lon, heading_deg, only_link_idx=latched_li)
        if anc_hit is not None:
          li, s_cur = anc_hit
          self._latch = (li, self._odo_m - s_cur, from_la and s_cur < 0.0)
          matched = True
      elif near_fork:
        anc_hit = self._match_on_ramp_anchor(db, lat, lon, heading_deg)
        if anc_hit is not None:
          li, s_cur = anc_hit
          # Verify directional side before latching near_fork without on_ramp_can
          _, _, ancs, _ = db.links[li]
          sd0 = _signed_angle_diff_deg(heading_deg, ancs[0][2])
          side_ok = (x_turn_info == 4 and sd0 >= -LOOKAHEAD_WRONG_HDG_DEG) or (x_turn_info == 3 and sd0 <= LOOKAHEAD_WRONG_HDG_DEG)
          if side_ok:
            self._latch = (li, self._odo_m - s_cur, False)
            matched = True

      # 2) Pre-gore lookahead along active fork guidance (<= 500m)
      if not matched and has_fork:
        self._tbt_lost_s = 0.0
        la_hit = self._match_lookahead_start(db, lat, lon, heading_deg, x_turn_info, x_dist_to_turn_m)
        if la_hit is not None:
          li, along_to_start = la_hit
          # s_cur = -along_to_start (negative means still approaching start node!)
          self._latch = (li, self._odo_m + along_to_start, True)
          matched = True

      # Handle pre-gore TBT dropout (K8_CAN_SPEC 3.8: 2.9..4.6s dropout at 40..80m before fork!)
      if not matched and self._latch is not None:
        _, odo_s0, from_la = self._latch
        s_cur = self._odo_m - odo_s0
        if has_fork:
          self._tbt_lost_s = 0.0
        elif from_la:
          if -120.0 <= s_cur <= 40.0:
            self._tbt_lost_s += dt
            if self._tbt_lost_s > TBT_DROPOUT_HOLD_S:
              self.reset()
              return SENTINEL_SPEED_KPH
          elif s_cur < -120.0 or (s_cur > 40.0 and not on_ramp_can):
            self.reset()
            return SENTINEL_SPEED_KPH
        elif not on_ramp_can and not near_fork and s_cur > 60.0:
          # Left the matched ramp cleanly
          self.reset()
          return SENTINEL_SPEED_KPH
    else:
      # Tunnel / underpass wheel-speed DR (up to 4.0s while latched)
      if self._latch is None:
        return SENTINEL_SPEED_KPH
      self._dr_elapsed_s += dt
      if self._dr_elapsed_s > DR_MAX_S:
        self.reset()
        return SENTINEL_SPEED_KPH

    if self._latch is None:
      return SENTINEL_SPEED_KPH

    li, odo_s0, _ = self._latch
    kind, total_len_m, _, apexes = db.links[li]
    s_cur = self._odo_m - odo_s0
    max_trace = min(float(total_len_m), MAX_ON_RAMP_TRACE_M) + APEX_PASSED_MARGIN_M
    if s_cur > max_trace or s_cur < -(LOOKAHEAD_MAX_DIST_M + LOOKAHEAD_DIST_TOL_M):
      self.reset()
      return SENTINEL_SPEED_KPH

    best_kph = SENTINEL_SPEED_KPH
    sf = min(3.0, max(0.5, speed_factor))
    low = max(10.0, lower_limit_kph)
    for apx_s, apx_r in apexes:
      if apx_s < s_cur - APEX_PASSED_MARGIN_M:
        continue
      if apx_s > MAX_ON_RAMP_TRACE_M:
        continue
      dist_m = max(0.0, apx_s - s_cur)
      tgt_kph = max(low, interp_curve_speed_kph(apx_r) * sf)
      spd = calculate_approach_speed_kph(dist_m, tgt_kph, ctrl_end_s, decel_rate_mps2)
      if spd < best_kph:
        best_kph = spd

    # F25 Bumpless Transfer: start ramp from physical vEgo (PV), never 1-tick step drop from 250.0,
    # and never lag above physical vEgo when the vehicle slows naturally!
    if best_kph < SENTINEL_SPEED_KPH:
      v_kph = v_ego_mps * 3.6
      pv_floor = max(best_kph, v_kph)
      max_step = max(MIN_PV_RAMP_KPH_S, max(0.5, decel_rate_mps2) * 3.6) * dt
      if self._ramped_kph >= SENTINEL_SPEED_KPH - 0.1:
        self._ramped_kph = pv_floor
      else:
        if self._ramped_kph > pv_floor:
          self._ramped_kph = pv_floor
        if best_kph < self._ramped_kph:
          self._ramped_kph = max(best_kph, self._ramped_kph - max_step)
        else:
          self._ramped_kph = best_kph
      out_kph = self._ramped_kph
    else:
      self._ramped_kph = SENTINEL_SPEED_KPH
      out_kph = SENTINEL_SPEED_KPH

    self.last_match_kind = kind
    self.last_s_cur_m = s_cur
    self.last_target_kph = out_kph
    return out_kph


class K8OsmExitHintPublisher:
  """Single-writer in `carrot_serv.py` publishing Mode-2 OSM right-exit match to `/dev/shm/params`.

  Eliminates 1.1 MB OSM DB loading inside 20Hz `modeld` (zero freeze / zero 35 MB RAM duplication).
  When `K8ExitEdgeRelease < 2` or no match, writes zero idle heartbeats (`F16`).
  """

  def __init__(self, params_mem: object = None, *, db_path: Path = DEFAULT_DB_PATH, db: K8OsmRampDB | None = None) -> None:
    self._params_mem = params_mem
    self._db_path = db_path
    self._db: K8OsmRampDB | None = db
    self._db_loaded = db is not None
    self._last_pub_mono = -1e9
    self._last_hit = False

  def _ensure_db(self) -> K8OsmRampDB | None:
    if not self._db_loaded:
      self._db_loaded = True
      self._db = get_k8_osm_db(self._db_path)
    return self._db

  def _write(self, payload: str, now: float, hit: bool) -> None:
    if self._params_mem is None:
      return
    try:
      self._params_mem.put(K8_OSM_EXIT_HINT_KEY, payload)  # k8:100hz-ok (5Hz rate-limited /dev/shm)
      self._last_pub_mono = now
      self._last_hit = hit
    except Exception:
      pass

  def update(
    self,
    *,
    now: float,
    enabled_mode: int,
    controlled_access: bool,
    x_turn_info: int,
    x_dist_to_turn_m: float,
    lat: float,
    lon: float,
    heading_deg: float,
    gps_fresh: bool,
  ) -> bool:
    if enabled_mode < 2:
      if self._last_hit:
        self._write(encode_osm_exit_hint(now, False), now, False)
      return False
    if controlled_access or x_turn_info != 4 or not math.isfinite(x_dist_to_turn_m) or not (0.0 < x_dist_to_turn_m <= 150.0):
      if self._last_hit:
        self._write(encode_osm_exit_hint(now, False), now, False)
      return False
    if not gps_fresh:
      if self._last_hit:
        self._write(encode_osm_exit_hint(now, False), now, False)
      return False
    db = self._ensure_db()
    if db is None:
      return False
    hit = db.find_nearby_link_start(
      lat, lon, heading_deg,
      min_along_m=-15.0,
      max_along_m=45.0,
      max_cross_m=22.0,
      max_hdg_diff_deg=30.0,
      max_anchor_s_m=250.0,
      require_right_exit=True,
    ) is not None
    if hit and ((now - self._last_pub_mono) >= OSM_EXIT_HINT_PUBLISH_INTERVAL_S or now < self._last_pub_mono or not self._last_hit):
      self._write(encode_osm_exit_hint(now, True), now, True)
    elif not hit and self._last_hit:
      self._write(encode_osm_exit_hint(now, False), now, False)
    return hit
