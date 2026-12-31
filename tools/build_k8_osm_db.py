#!/usr/bin/env python3
"""Build compact nationwide Korea OSM ramp curvature & bifurcation start-node DB (`k8_osm_kr.bin.zlib`).

Reads `osm_korea_hw_cache.pkl` (extracted from South Korea OSM PBF: `motorway_link` & `trunk_link`),
stitches consecutive single-degree one-way link segments (same kind, heading diff <= 45 deg),
computes 10m-resampled Menger curvature apexes (radius <= 260m), and writes a zlib-compressed
binary DB (`K8OSMR01`) used by:
  - Step 3: `openpilot/selfdrive/carrot/k8_osm_ramp.py` (lookahead <= 500m + on-ramp curve tracing + 4s DR)
  - Step 4: `K8ExitEdgeRelease` Mode 2 Lock A (anti-bus-bay bifurcation start-node verification)
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import math
from pathlib import Path
import pickle
import struct
import zlib

MAGIC = b"K8OSMR01"
DEG_TO_RAD = math.pi / 180.0
RAD_TO_DEG = 180.0 / math.pi
EARTH_R_M = 6371000.0

KIND_MOTORWAY_LINK = 0
KIND_TRUNK_LINK = 1

RESAMPLE_STEP_M = 10.0
ANCHOR_STEP_M = 80.0
MAX_APEX_RADIUS_M = 260.0
MIN_APEX_RADIUS_M = 12.0
APEX_MERGE_DIST_M = 25.0
MAX_STITCH_LEN_M = 1500.0
MAX_STITCH_HDG_DIFF_DEG = 45.0
MIN_LINK_LEN_M = 25.0


def _haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
  dlat = (lat2 - lat1) * DEG_TO_RAD
  dlon = (lon2 - lon1) * DEG_TO_RAD
  mlat = 0.5 * (lat1 + lat2) * DEG_TO_RAD
  dx = dlon * math.cos(mlat) * EARTH_R_M
  dy = dlat * EARTH_R_M
  return math.hypot(dx, dy)


def _bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
  mlat = 0.5 * (lat1 + lat2) * DEG_TO_RAD
  dx = (lon2 - lon1) * DEG_TO_RAD * math.cos(mlat) * EARTH_R_M
  dy = (lat2 - lat1) * DEG_TO_RAD * EARTH_R_M
  if abs(dx) < 1e-6 and abs(dy) < 1e-6:
    return 0.0
  return (math.atan2(dx, dy) * RAD_TO_DEG) % 360.0


def _angle_diff_deg(a: float, b: float) -> float:
  d = abs((a - b) % 360.0)
  return 360.0 - d if d > 180.0 else d


def _resample_polyline(pts: list[tuple[float, float]], step_m: float = RESAMPLE_STEP_M) -> list[tuple[float, float, float]]:
  """Resample `(lat, lon)` polyline at uniform `step_m` -> list of `(lat, lon, s_m)`."""
  if len(pts) < 2:
    return []
  cum = [0.0]
  for i in range(1, len(pts)):
    cum.append(cum[-1] + _haversine_m(pts[i - 1][0], pts[i - 1][1], pts[i][0], pts[i][1]))
  total = cum[-1]
  if total < MIN_LINK_LEN_M:
    return []

  out: list[tuple[float, float, float]] = [(pts[0][0], pts[0][1], 0.0)]
  s = step_m
  seg_i = 0
  while s < total:
    while seg_i + 1 < len(cum) - 1 and cum[seg_i + 1] < s:
      seg_i += 1
    s0, s1 = cum[seg_i], cum[seg_i + 1]
    frac = (s - s0) / max(1e-6, s1 - s0)
    lat = pts[seg_i][0] + frac * (pts[seg_i + 1][0] - pts[seg_i][0])
    lon = pts[seg_i][1] + frac * (pts[seg_i + 1][1] - pts[seg_i][1])
    out.append((lat, lon, s))
    s += step_m
  out.append((pts[-1][0], pts[-1][1], total))
  return out


def _menger_radius_m(p0: tuple[float, float], p1: tuple[float, float], p2: tuple[float, float]) -> float:
  """Circumradius of 3 lat/lon points in local tangent plane (meters); inf if collinear."""
  mlat = p1[0] * DEG_TO_RAD
  cos_lat = math.cos(mlat)
  x0 = (p0[1] - p1[1]) * DEG_TO_RAD * cos_lat * EARTH_R_M
  y0 = (p0[0] - p1[0]) * DEG_TO_RAD * EARTH_R_M
  x2 = (p2[1] - p1[1]) * DEG_TO_RAD * cos_lat * EARTH_R_M
  y2 = (p2[0] - p1[0]) * DEG_TO_RAD * EARTH_R_M
  a = math.hypot(x0, y0)
  b = math.hypot(x2, y2)
  c = math.hypot(x2 - x0, y2 - y0)
  area2 = abs(x0 * y2 - y0 * x2)
  if area2 < 1e-3 or a < 1.0 or b < 1.0 or c < 1.0:
    return math.inf
  return (a * b * c) / (2.0 * area2)


def _extract_apexes(resamp: list[tuple[float, float, float]]) -> list[tuple[int, int]]:
  """Compute 20m-chord Menger curvature radii at each 10m sample and keep merged local sharp apexes."""
  n = len(resamp)
  if n < 5:
    return []
  # Use +/-2 sample window (+/-20m chord) to suppress single-node OSM digitization jitter!
  radii: list[tuple[float, float]] = []
  for i in range(2, n - 2):
    r20 = _menger_radius_m((resamp[i - 2][0], resamp[i - 2][1]),
                           (resamp[i][0], resamp[i][1]),
                           (resamp[i + 2][0], resamp[i + 2][1]))
    r10 = _menger_radius_m((resamp[i - 1][0], resamp[i - 1][1]),
                           (resamp[i][0], resamp[i][1]),
                           (resamp[i + 1][0], resamp[i + 1][1]))
    # Take conservative max of 10m & 20m chord to ignore single-vertex spikes while keeping real tight loops
    r = max(r20, r10 * 0.85)
    if MIN_APEX_RADIUS_M <= r <= MAX_APEX_RADIUS_M:
      radii.append((resamp[i][2], r))
  if not radii:
    return []

  # Greedy cluster merge within APEX_MERGE_DIST_M keeping sharpest radius in each curve
  radii.sort(key=lambda x: x[1])
  kept: list[tuple[float, float]] = []
  for s_m, r_m in radii:
    if all(abs(s_m - ks) >= APEX_MERGE_DIST_M for ks, _ in kept):
      kept.append((s_m, r_m))
      if len(kept) >= 32:
        break
  kept.sort(key=lambda x: x[0])
  return [(min(65535, int(round(s))), min(65535, max(12, int(round(r))))) for s, r in kept]


def _extract_anchors(resamp: list[tuple[float, float, float]]) -> list[tuple[int, int, int, int]]:
  """Build anchor points `(lat_e6, lon_e6, hdg_d10, s_m)` at s=0 and every ~80m along the link."""
  n = len(resamp)
  if n < 2:
    return []
  indices = [0]
  last_s = 0.0
  for i in range(1, n - 1):
    if resamp[i][2] - last_s >= ANCHOR_STEP_M:
      indices.append(i)
      last_s = resamp[i][2]
      if len(indices) >= 24:
        break

  anchors: list[tuple[int, int, int, int]] = []
  for idx in indices:
    # Heading over 20m ahead (or to end) for stable direction even at curved gores
    j = min(n - 1, idx + 2)
    if j == idx:
      j = max(0, idx - 1)
      hdg = _bearing_deg(resamp[j][0], resamp[j][1], resamp[idx][0], resamp[idx][1])
    else:
      hdg = _bearing_deg(resamp[idx][0], resamp[idx][1], resamp[j][0], resamp[j][1])
    lat, lon, s_m = resamp[idx]
    anchors.append((
      int(round(lat * 1e6)),
      int(round(lon * 1e6)),
      int(round((hdg % 360.0) * 10.0)) % 3600,
      min(65535, int(round(s_m))),
    ))
  return anchors


def _stitch_links(raw_links: list[tuple[int, list[int]]], node_coords: dict[int, tuple[float, float]]) -> list[tuple[int, list[tuple[float, float]]]]:
  """Stitch consecutive 1-to-1 same-kind link ways (e.g. split at bridge/tunnel tags) into full ramps."""
  by_start: dict[int, list[int]] = defaultdict(list)
  in_deg: dict[int, int] = defaultdict(int)
  for idx, (kind, nds) in enumerate(raw_links):
    if len(nds) >= 2:
      by_start[nds[0]].append(idx)
      in_deg[nds[-1]] += 1

  used = [False] * len(raw_links)
  stitched: list[tuple[int, list[tuple[float, float]]]] = []

  def _node_hdg(nds: list[int], at_end: bool) -> float:
    a, b = (nds[-2], nds[-1]) if at_end else (nds[0], nds[1])
    p0, p1 = node_coords[a], node_coords[b]
    return _bearing_deg(p0[0], p0[1], p1[0], p1[1])

  # Start chains from true ramp entrances (in_deg == 0 or branching nodes) first
  order = sorted(range(len(raw_links)), key=lambda i: (in_deg[raw_links[i][1][0]] == 1, i))
  for i in order:
    if used[i]:
      continue
    kind, nds = raw_links[i]
    if len(nds) < 2:
      used[i] = True
      continue
    used[i] = True
    chain = list(nds)
    cur_len = sum(_haversine_m(*node_coords[chain[k]], *node_coords[chain[k + 1]]) for k in range(len(chain) - 1))

    while cur_len < MAX_STITCH_LEN_M:
      end_node = chain[-1]
      cands = [j for j in by_start.get(end_node, ()) if not used[j] and raw_links[j][0] == kind]
      # Stitch only unambiguous 1-to-1 continuations (preserve real splits as separate start nodes!)
      if len(cands) != 1 or in_deg[end_node] != 1:
        break
      nxt = cands[0]
      nxt_nds = raw_links[nxt][1]
      if nxt_nds[-1] in chain:
        break
      hdg_end = _node_hdg(chain, True)
      hdg_nxt = _node_hdg(nxt_nds, False)
      if _angle_diff_deg(hdg_end, hdg_nxt) > MAX_STITCH_HDG_DIFF_DEG:
        break
      add_len = sum(_haversine_m(*node_coords[nxt_nds[k]], *node_coords[nxt_nds[k + 1]]) for k in range(len(nxt_nds) - 1))
      if cur_len + add_len > MAX_STITCH_LEN_M:
        break
      used[nxt] = True
      chain.extend(nxt_nds[1:])
      cur_len += add_len

    pts = [node_coords[nid] for nid in chain]
    stitched.append((kind, pts))

  return stitched


def build_db(cache_pkl: Path, out_path: Path) -> dict[str, int]:
  data = pickle.load(open(cache_pkl, "rb"))
  ways = data["ways"]
  node_coords = data["node_coords"]

  raw_links: list[tuple[int, list[int]]] = []
  for w in ways:
    # Tuple format: (way_id, highway, name, ref, maxspeed, oneway, node_ids)
    hw = w[1]
    if hw == "motorway_link":
      kind = KIND_MOTORWAY_LINK
    elif hw == "trunk_link":
      kind = KIND_TRUNK_LINK
    else:
      continue
    oneway = str(w[5] or "").lower()
    nds = [nid for nid in w[6] if nid in node_coords]
    if len(nds) < 2:
      continue
    if oneway == "-1":
      raw_links.append((kind, list(reversed(nds))))
    else:
      raw_links.append((kind, nds))
      if oneway == "no":
        raw_links.append((kind, list(reversed(nds))))

  stitched = _stitch_links(raw_links, node_coords)

  buf = bytearray()
  link_count = 0
  motorway_cnt = 0
  trunk_cnt = 0
  apex_total = 0
  anchor_total = 0

  body = bytearray()
  for kind, pts in stitched:
    resamp = _resample_polyline(pts)
    if not resamp:
      continue
    total_len_m = min(65535, int(round(resamp[-1][2])))
    anchors = _extract_anchors(resamp)
    if not anchors:
      continue
    apexes = _extract_apexes(resamp)

    body.extend(struct.pack("<BBBH", kind, len(anchors), len(apexes), total_len_m))
    for lat_e6, lon_e6, hdg_d10, s_m in anchors:
      body.extend(struct.pack("<iiHH", lat_e6, lon_e6, hdg_d10, s_m))
    for s_m, r_m in apexes:
      body.extend(struct.pack("<HH", s_m, r_m))

    link_count += 1
    if kind == KIND_MOTORWAY_LINK:
      motorway_cnt += 1
    else:
      trunk_cnt += 1
    anchor_total += len(anchors)
    apex_total += len(apexes)

  buf.extend(MAGIC)
  buf.extend(struct.pack("<I", link_count))
  buf.extend(body)

  compressed = zlib.compress(bytes(buf), level=9)
  out_path.parent.mkdir(parents=True, exist_ok=True)
  out_path.write_bytes(compressed)

  return {
    "raw_links": len(raw_links),
    "stitched_links": link_count,
    "motorway_links": motorway_cnt,
    "trunk_links": trunk_cnt,
    "anchors": anchor_total,
    "apexes": apex_total,
    "raw_bytes": len(buf),
    "zlib_bytes": len(compressed),
  }


def main() -> None:
  ap = argparse.ArgumentParser(description="Build K8 nationwide OSM ramp curvature & bifurcation DB.")
  ap.add_argument("--cache", type=Path, required=True, help="Path to osm_korea_hw_cache.pkl")
  ap.add_argument(
    "--out",
    type=Path,
    default=Path(__file__).resolve().parents[1] / "openpilot" / "selfdrive" / "carrot" / "data" / "k8_osm_kr.bin.zlib",
    help="Output .bin.zlib path",
  )
  args = ap.parse_args()
  stats = build_db(args.cache, args.out)
  print(f"Built {args.out}:")
  for k, v in stats.items():
    print(f"  {k}: {v:,}")
  print(f"  size_mb: {stats['zlib_bytes'] / (1024 * 1024):.3f} MB")


if __name__ == "__main__":
  main()
