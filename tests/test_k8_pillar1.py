"""Unit, downstream integration, and real-K8 rlog regression tests for K8 NOA Pillar 1.

Covers:
  1) k8_clock.boottime_ns_to_monotonic_s (deep-sleep drift, stale/future rejection,
     small-drift anti-loophole, synthetic test clock preservation, fail-closed inputs)
  2) K8AtcRequireLongActive (MADS passive lock for BOTH stock navi & external Kakao :7714,
     Cruise ON pass, brake abort, mid-turn resume guard, F16 ALL-OFF stock parity)
  3) K8ForkExitAtc (highway display_exit admission, non-highway rejection, F16 OFF parity,
     ForkObserver reset on enable, real K8 sample rlog replay regression)
  4) Params & UI schema parity (params_keys.h <-> carrot_settings.json)
"""
from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
import sys
import types
from types import SimpleNamespace as NS

import pytest

from openpilot.selfdrive.carrot import k8_clock
from openpilot.common.tbt_signal import navigation_allowed
from openpilot.selfdrive.controls.lib.desire_lib.boundary_lane import adjacent_lane


REPO_ROOT = Path(__file__).resolve().parents[1]
_CACHED_LOG_SCHEMA = None


def _load_log_schema_once():
  global _CACHED_LOG_SCHEMA
  if _CACHED_LOG_SCHEMA is None:
    scripts_dir = str(REPO_ROOT / "scripts")
    if scripts_dir not in sys.path:
      sys.path.insert(0, scripts_dir)
    import extract_rlog
    _CACHED_LOG_SCHEMA = extract_rlog.load_capnp_schema(extract_rlog.find_log_capnp())
  return _CACHED_LOG_SCHEMA


def _load_navi_fork_module():
  """Load production navi_fork.py directly without triggering opendbc.car.structs capnp on Windows."""
  path = REPO_ROOT / "opendbc_repo" / "opendbc" / "car" / "hyundai" / "navi_fork.py"
  spec = importlib.util.spec_from_file_location("_k8_test_navi_fork", path)
  mod = importlib.util.module_from_spec(spec)
  assert spec is not None and spec.loader is not None
  spec.loader.exec_module(mod)
  return mod


def _legacy_fork_protocol(nf):
  return nf.ForkProtocol(
    hda=0x4A3, position=0x4B4, segment=0x4B9, alt_segment=0x4C1, stub=0x4BF,
    curve=0x4BA, alt_curve=0x4DC, path=8, alt_path=9, atc_fow=5, display_exit_fow=(5, 2),
  )


def _ensure_cereal_log_windows_safe():
  if "openpilot.cereal" not in sys.modules and sys.platform == "win32":
    schema = _load_log_schema_once()
    pkg = types.ModuleType("openpilot.cereal")
    pkg.log = schema
    sys.modules["openpilot.cereal"] = pkg
    sys.modules["openpilot.cereal.log"] = schema


# ---------------------------------------------------------------------------
# 1. k8_clock: CLOCK_BOOTTIME -> CLOCK_MONOTONIC conversion & fail-closed tests
# ---------------------------------------------------------------------------

def test_k8_clock_8h_deep_sleep_fresh_stale_and_future(monkeypatch):
  real_mono = 1200.0
  boot_offset = 8 * 3600.0  # 8 hours Comma 4 deep sleep
  real_boot = real_mono + boot_offset
  monkeypatch.setattr(k8_clock, "_read_boot_mono_pair", lambda: (real_boot, real_mono))

  # Fresh CAN frame (20 ms old in CLOCK_BOOTTIME)
  fresh_ns = int((real_boot - 0.02) * 1e9)
  converted_fresh = k8_clock.boottime_ns_to_monotonic_s(fresh_ns, real_mono)
  assert converted_fresh == pytest.approx(real_mono - 0.02, abs=1e-6)
  assert 0.0 <= real_mono - converted_fresh < 0.35

  # Stale CAN frame (500 ms old in CLOCK_BOOTTIME) must remain stale
  stale_ns = int((real_boot - 0.50) * 1e9)
  converted_stale = k8_clock.boottime_ns_to_monotonic_s(stale_ns, real_mono)
  assert converted_stale == pytest.approx(real_mono - 0.50, abs=1e-6)
  assert not (0.0 <= real_mono - converted_stale < 0.35)

  # Future/corrupt CAN frame (+500 ms ahead of CLOCK_BOOTTIME) must remain future
  future_ns = int((real_boot + 0.50) * 1e9)
  converted_future = k8_clock.boottime_ns_to_monotonic_s(future_ns, real_mono)
  assert converted_future == pytest.approx(real_mono + 0.50, abs=1e-6)
  assert real_mono - converted_future < 0.0


def test_k8_clock_small_sleep_drift_never_accepts_stale_packet(monkeypatch):
  """Regression test: 0.5 s sleep drift + 0.8 s stale packet must NOT look 0.3 s fresh."""
  real_mono = 500.0
  real_boot = real_mono + 0.5
  monkeypatch.setattr(k8_clock, "_read_boot_mono_pair", lambda: (real_boot, real_mono))

  stale_ns = int((real_boot - 0.8) * 1e9)
  converted = k8_clock.boottime_ns_to_monotonic_s(stale_ns, real_mono)
  assert converted == pytest.approx(real_mono - 0.8, abs=1e-6)
  assert real_mono - converted >= 0.35


def test_k8_clock_preserves_synthetic_clock_and_no_sleep_parity(monkeypatch):
  # Synthetic test clock (now=10.0 while host real_mono=50000.0) -> unshifted
  monkeypatch.setattr(k8_clock, "_read_boot_mono_pair", lambda: (78800.0, 50000.0))
  assert k8_clock.boottime_ns_to_monotonic_s(9_950_000_000, 10.0) == pytest.approx(9.95, abs=1e-9)

  # Windows / platform without CLOCK_BOOTTIME -> unshifted
  monkeypatch.setattr(k8_clock, "_read_boot_mono_pair", lambda: None)
  assert k8_clock.boottime_ns_to_monotonic_s(10_000_000_000, 10.0) == pytest.approx(10.0, abs=1e-9)

  # Fresh boot with zero sleep drift -> unshifted
  monkeypatch.setattr(k8_clock, "_read_boot_mono_pair", lambda: (1200.0, 1200.0))
  assert k8_clock.boottime_ns_to_monotonic_s(1_199_900_000_000, 1200.0) == pytest.approx(1199.9, abs=1e-6)

  # Exact IEEE-754 boundary: 10_100_000_000 / 1e9 == 10.1 (must not exceed now=10.1 by 1 ULP)
  monkeypatch.setattr(k8_clock, "_read_boot_mono_pair", lambda: None)
  exact_stamp = k8_clock.boottime_ns_to_monotonic_s(10_100_000_000, 10.1)
  assert exact_stamp == 10.1
  assert 0.0 <= 10.1 - exact_stamp <= 0.25


@pytest.mark.parametrize("bad_stamp", [None, 0, -100, True, False, float("nan"), float("inf"), float("-inf"), "bad"])
def test_k8_clock_fail_closed_invalid_inputs(monkeypatch, bad_stamp):
  monkeypatch.setattr(k8_clock, "_read_boot_mono_pair", lambda: (30000.0, 1200.0))
  assert k8_clock.boottime_ns_to_monotonic_s(bad_stamp, 1200.0) == 0.0


def test_k8_clock_fail_closed_underflow_and_nonfinite_now(monkeypatch):
  monkeypatch.setattr(k8_clock, "_read_boot_mono_pair", lambda: (30000.0, 1200.0))
  # Pre-sleep ancient stamp smaller than boot_offset (28800 s) -> 0.0 (never negative)
  assert k8_clock.boottime_ns_to_monotonic_s(int(100.0 * 1e9), 1200.0) == 0.0
  assert k8_clock.boottime_ns_to_monotonic_s(int(29999.9 * 1e9), float("nan")) == 0.0


# ---------------------------------------------------------------------------
# 2. Downstream desire_lib clock-domain integration under 8h sleep drift
# ---------------------------------------------------------------------------

def test_boundary_lane_left_uses_k8_clock_under_8h_sleep(monkeypatch):
  real_mono = 2000.0
  real_boot = real_mono + 28800.0
  monkeypatch.setattr(k8_clock, "_read_boot_mono_pair", lambda: (real_boot, real_mono))

  md = NS()
  cs_fresh = NS(laneLineInfoMonoTime=int((real_boot - 0.05) * 1e9), leftLaneLine=10)
  assert adjacent_lane(cs_fresh, md, 1, real_mono) is True

  cs_stale = NS(laneLineInfoMonoTime=int((real_boot - 0.35) * 1e9), leftLaneLine=10)
  assert adjacent_lane(cs_stale, md, 1, real_mono) is False

  cs_future = NS(laneLineInfoMonoTime=int((real_boot + 0.10) * 1e9), leftLaneLine=10)
  assert adjacent_lane(cs_future, md, 1, real_mono) is False


def test_city_lane_signal_uses_k8_clock_under_8h_sleep(monkeypatch):
  _ensure_cereal_log_windows_safe()
  from openpilot.selfdrive.controls.lib.desire_lib.city_lane_signal import CityLaneSignal

  real_mono = 2000.0
  real_boot = real_mono + 28800.0
  monkeypatch.setattr(k8_clock, "_read_boot_mono_pair", lambda: (real_boot, real_mono))

  sig = CityLaneSignal()
  side = NS(
    object_detected_count=0,
    lane_available=True,
    lane_change_available_geom=True,
    lane_width=3.4,
    lane_line_info_raw=10,
    dist_to_edge=5.0,
    dist_to_edge_far=5.0,
  )

  def _make_cs(stamp_s):
    return NS(
      vehicleNaviCurrentLane=2,
      vehicleNaviLaneCount=3,
      leftBlindspot=False,
      leftBlindspotOem=False,
      rightBlindspot=False,
      rightBlindspotOem=False,
      tbtRightRearBlocked=False,
      laneLineInfoMonoTime=int(stamp_s * 1e9),
      canValid=True,
      vEgo=15.0,
      gearShifter="drive",
      turnSignalDriverValid=True,
      turnSignalDriverDirection=0,
      blinkerLever=False,
      steeringPressed=False,
      steerFaultTemporary=False,
      steerFaultPermanent=False,
      cruiseCancelState=False,
      naviTunnel=False,
      naviRoundabout=False,
      tbtRearInputsAvailable=True,
    )

  assert sig.candidate(_make_cs(real_boot - 0.05), side, 2, real_mono, 120.0, True, True) is True
  assert sig.candidate(_make_cs(real_boot - 0.50), side, 2, real_mono, 120.0, True, True) is False


# ---------------------------------------------------------------------------
# 3. K8AtcRequireLongActive & GPSSources clock integration
# ---------------------------------------------------------------------------

def test_gps_sources_with_k8_clock_under_8h_sleep(monkeypatch):
  from openpilot.selfdrive.carrot.gps_sources import GPSSources

  real_mono = 3000.0
  real_boot = real_mono + 28800.0
  monkeypatch.setattr(k8_clock, "_read_boot_mono_pair", lambda: (real_boot, real_mono))

  sources = GPSSources()
  fresh_stamp = k8_clock.boottime_ns_to_monotonic_s(int((real_boot - 0.2) * 1e9), real_mono)
  sources.put("vehicle", 35.145, 126.820, 90.0, 22.0, fresh_stamp)
  src, fix = sources.select(real_mono)
  assert src == "vehicle" and fix is not None

  stale_stamp = k8_clock.boottime_ns_to_monotonic_s(int((real_boot - 3.0) * 1e9), real_mono)
  sources.put("vehicle", 35.145, 126.820, 90.0, 22.0, stale_stamp)
  src2, fix2 = sources.select(real_mono)
  assert src2 == "none" and fix2 is None


def test_k8_atc_require_long_active_blocks_external_kakao_in_mads_and_passes_on_cruise():
  """Verify K8AtcRequireLongActive gates BOTH external Kakao (:7714) and stock navi via navigation_allowed."""
  from openpilot.selfdrive.carrot.vehicle_navi_atc import StockTurnResumeGuard

  guard = StockTurnResumeGuard()

  def _eval(k8_req, stock_req, last_from_stock, long_active, brake=False, turn_info=4, dist=150.0, steer=0.0, now=100.0):
    requires_long = (stock_req and last_from_stock) or k8_req
    live_long = requires_long and long_active and not brake
    blocked = guard.blocked(now, requires_long, live_long, turn_info, dist, steer if live_long else 0.0)
    atc_type = "none" if blocked else "fork right"
    nav = NS(vehicleNaviAtcRequiresLong=requires_long, vehicleNaviAtcBlocked=blocked, atcType=atc_type)
    cs = NS(brakePressed=brake)
    return atc_type, nav, navigation_allowed(nav, cs, long_active)

  # F16 ALL-OFF: external Kakao (:7714) works in MADS exactly as stock
  atc, nav, allowed = _eval(False, False, False, long_active=False)
  assert atc == "fork right" and not nav.vehicleNaviAtcRequiresLong and allowed is True

  # K8AtcRequireLongActive=ON + external Kakao (:7714) + MADS (Cruise OFF) -> 100% blocked
  atc, nav, allowed = _eval(True, False, False, long_active=False, now=101.0)
  assert atc == "none" and nav.vehicleNaviAtcRequiresLong is True and nav.vehicleNaviAtcBlocked is True
  assert allowed is False

  # K8AtcRequireLongActive=ON + external Kakao (:7714) + Cruise ON -> allowed!
  atc, nav, allowed = _eval(True, False, False, long_active=True, now=102.0)
  assert atc == "fork right" and nav.vehicleNaviAtcRequiresLong is True and nav.vehicleNaviAtcBlocked is False
  assert allowed is True

  # Brake override during Cruise ON -> immediately blocked
  atc, nav, allowed = _eval(True, False, False, long_active=True, brake=True, now=103.0)
  assert atc == "none" and nav.vehicleNaviAtcBlocked is True and allowed is False

  # Stock navi with VehicleNaviAtcRequireLongActive=OFF but K8AtcRequireLongActive=ON -> still blocked in MADS
  atc, nav, allowed = _eval(True, False, True, long_active=False, now=104.0)
  assert atc == "none" and allowed is False

  # Mid-turn Cruise resume (<= 30m & steer >= 45 deg) -> StockTurnResumeGuard blocks until turn clears
  guard2 = StockTurnResumeGuard()
  guard2.blocked(200.0, True, False, 2, 20.0, 0.0)
  assert guard2.blocked(200.1, True, True, 2, 18.0, 50.0) is True
  assert guard2.blocked(200.2, True, True, 2, 15.0, 10.0) is True


# ---------------------------------------------------------------------------
# 4. K8ForkExitAtc: navi_fork.atc_turn & real K8 sample rlog replay
# ---------------------------------------------------------------------------

def test_navi_fork_atc_turn_display_exit_flag_and_guards():
  nf = _load_navi_fork_module()
  proto = _legacy_fork_protocol(nf)
  obs_engine = nf.ForkObserver(proto)
  exit_obs = nf.Observation(
    node=2000, distance=650.0, side="right", delta=22.5,
    selected_radius=60.0, other_radius=None,
    atc_eligible=False, selected_angle=22.5, display_exit=True,
  )
  highway_state = NS(
    vehicleNaviControlledAccessRoad=True,
    vehicleNaviCurveRoadAllowed=True,
    vehicleNaviCurveRouteActive=True,
    vehicleNaviCurveRouteState=1,
    vehicleNaviTurnSource=2,
    vehicleNaviTurnInfo=-1,
  )

  # F16 OFF (default allow_display_exit=False) -> 100% stock None
  assert obs_engine.atc_turn(exit_obs, highway_state, proto.path) is None
  assert obs_engine.atc_turn(exit_obs, highway_state, proto.path, allow_display_exit=False) is None

  # K8ForkExitAtc ON on controlled-access highway -> right fork (4, 650.0)
  assert obs_engine.atc_turn(exit_obs, highway_state, proto.path, allow_display_exit=True) == (4, 650.0)

  # Non-highway road -> strictly rejected even when K8ForkExitAtc=ON
  city_state = NS(**{**highway_state.__dict__, "vehicleNaviControlledAccessRoad": False})
  assert obs_engine.atc_turn(exit_obs, city_state, proto.path, allow_display_exit=True) is None

  # Wrong route state / existing turn info / non-horizon source / wrong path -> strictly rejected
  for bad_overrides in (
    {"vehicleNaviCurveRoadAllowed": False},
    {"vehicleNaviCurveRouteActive": False},
    {"vehicleNaviCurveRouteState": 3},
    {"vehicleNaviTurnSource": 1},
    {"vehicleNaviTurnInfo": 2},
  ):
    bad_state = NS(**{**highway_state.__dict__, **bad_overrides})
    assert obs_engine.atc_turn(exit_obs, bad_state, proto.path, allow_display_exit=True) is None
  assert obs_engine.atc_turn(exit_obs, highway_state, proto.alt_path, allow_display_exit=True) is None


# ---------------------------------------------------------------------------
# 5. Params & UI Schema Parity
# ---------------------------------------------------------------------------

def test_k8_pillar1_params_and_ui_schema_parity():
  params_keys_text = (REPO_ROOT / "openpilot" / "common" / "params_keys.h").read_text(encoding="utf-8")
  assert '{"K8AtcRequireLongActive", {PERSISTENT, BOOL, "0"}}' in params_keys_text
  assert '{"K8ForkExitAtc", {PERSISTENT, BOOL, "0"}}' in params_keys_text

  settings = json.loads((REPO_ROOT / "openpilot" / "selfdrive" / "carrot_settings.json").read_text(encoding="utf-8"))
  menu = settings["menu"]
  # Preserve OvertakeV2 at menu[-1], place K8_NOA at menu[-2]
  assert menu[-1]["id"] == "K8_OVERTAKE_V2"
  assert menu[-2]["id"] == "K8_NOA"
  assert {"K8AtcRequireLongActive", "K8ForkExitAtc"}.issubset(set(menu[-2]["groups"][0]["params"]))

  by_name = {item["name"]: item for item in settings["params"]}
  for key in ("K8AtcRequireLongActive", "K8ForkExitAtc"):
    item = by_name[key]
    assert item["min"] == 0
    assert item["max"] == 1
    assert item["default"] == 0
    assert item["unit"] == 1
    assert item["control"] == "toggle"
    assert item["group"] == "K8 고속도로 NOA"


# ---------------------------------------------------------------------------
# 6. Real K8 rlog.zst Replay Regression (logs/samples/*.zst -> 0 false exits)
# ---------------------------------------------------------------------------

def test_real_k8_sample_rlogs_fork_exit_atc_zero_false_positives():
  zstd = pytest.importorskip("zstandard")
  nf = _load_navi_fork_module()
  proto = _legacy_fork_protocol(nf)

  samples_dir = REPO_ROOT / "logs" / "samples"
  zst_files = sorted(samples_dir.glob("*.zst"))
  if not zst_files:
    pytest.skip("No local logs/samples/*.zst available")

  schema = _load_log_schema_once()
  cur_ns = [0]
  nf.monotonic_ns = lambda: cur_ns[0]
  for zst_path in zst_files:
    with open(zst_path, "rb") as f:
      raw = zstd.ZstdDecompressor().stream_reader(f).read()
    obs = nf.ForkObserver(proto)
    dist_m = 0.0
    last_cs_t = None
    can_batch = []
    false_hits = 0
    for ev in schema.Event.read_multiple_bytes(raw):
      w = ev.which()
      if w == "can":
        frames = [(c.address, bytes(c.dat), c.src) for c in ev.can]
        can_batch.append((ev.logMonoTime, frames))
        cur_ns[0] = ev.logMonoTime
      elif w == "carState":
        cs = ev.carState
        t = ev.logMonoTime / 1e9
        if last_cs_t is not None and 0.0 < t - last_cs_t < 1.0:
          dist_m += max(0.0, float(cs.vEgo)) * (t - last_cs_t)
        last_cs_t = t
        if not can_batch:
          continue
        out = obs.update(
          can_batch,
          bus=0,
          distance=dist_m,
          speed=float(cs.vEgo),
          driving=str(cs.gearShifter) == "drive",
          valid=bool(cs.canValid and not cs.canTimeout),
          explicit_tbt=(cs.vehicleNaviTurnSource == 1),
        )
        can_batch = []
        if out is not None and out.display_exit:
          turn = obs.atc_turn(out, cs, proto.path, allow_display_exit=True)
          if turn is not None:
            false_hits += 1
    assert false_hits == 0, f"Unexpected display_exit ATC trigger in sample {zst_path.name}: {false_hits}"


# ---------------------------------------------------------------------------
# 7. VehicleGPS 0x374 single-repeat phase-slip fix (K8 16s highway blackout)
# ---------------------------------------------------------------------------

def test_vehicle_gps_single_repeat_highway_survives_and_double_repeat_freezes():
  """K8 ccNC 0x374 repeats one coordinate every ~16 s; must stay valid on 1st repeat and freeze on 2nd."""
  vg_path = REPO_ROOT / "opendbc_repo" / "opendbc" / "car" / "hyundai" / "vehicle_gps.py"
  spec = importlib.util.spec_from_file_location("_k8_test_vehicle_gps", vg_path)
  vg = importlib.util.module_from_spec(spec)
  assert spec is not None and spec.loader is not None
  spec.loader.exec_module(vg)

  def _frame(lat, lon):
    return int(round(lat * 1e6)).to_bytes(4, "little") + int(round(lon * 1e6)).to_bytes(4, "little")

  class _FakeCP:
    def __init__(self):
      sig_lat = NS(start_bit=0, size=32, is_little_endian=True, is_signed=False, factor=1e-6, offset=0)
      sig_lon = NS(start_bit=32, size=32, is_little_endian=True, is_signed=False, factor=1e-6, offset=0)
      self.dbc = NS(name_to_msg={vg.MESSAGE: NS(address=0x374, size=8, sigs={"LATITUDE": sig_lat, "LONGITUDE": sig_lon})})
      self.vl = {vg.MESSAGE: {"LATITUDE": 0.0, "LONGITUDE": 0.0}}
      self.dat = {}
      self.ts_nanos = {vg.MESSAGE: {"LATITUDE": 0}}
      self.bus_timeout = False
      self._last_update_nanos = 0

    def push(self, t_s, lat, lon):
      ns = int(round(t_s * 1e9))
      self._last_update_nanos = ns
      self.dat[0x374] = _frame(lat, lon)
      self.ts_nanos[vg.MESSAGE]["LATITUDE"] = ns

  # A) F16 ALL-OFF stock default (allow_single_repeat=False): freezes immediately on 1st >15m repeat
  cp_stock = _FakeCP()
  gps_stock = vg.VehicleGPS()
  assert gps_stock.allow_single_repeat is False
  for i in range(4):
    cp_stock.push(10.0 + i, 35.140 + i * 0.000275, 126.830)
    st_s = gps_stock.update(cp_stock, speed=30.5)
  assert st_s["valid"] and st_s["headingValid"]
  cp_stock.push(14.0, 35.140 + 3 * 0.000275, 126.830)
  assert gps_stock.update(cp_stock, speed=30.5)["valid"] is False

  # B) K8 NOA enabled (allow_single_repeat=True): survives 1st phase-slip repeat and freezes on 2nd!
  cp = _FakeCP()
  gps = vg.VehicleGPS()
  gps.allow_single_repeat = True
  # Acquire at 110 km/h (~30.5 m/s -> ~0.000275 deg lat per second)
  for i in range(4):
    cp.push(10.0 + i, 35.140 + i * 0.000275, 126.830)
    st = gps.update(cp, speed=30.5)
  assert st["valid"] and st["headingValid"]
  last_real_stamp = st["sampleMonoTime"]

  # Single 1-frame K8 phase-slip repeat at 110 km/h (30.5 m > 15 m): MUST remain valid & hold fix_stamp!
  cp.push(14.0, 35.140 + 3 * 0.000275, 126.830)
  st_rep1 = gps.update(cp, speed=30.5)
  assert st_rep1["valid"] is True
  assert st_rep1["headingValid"] is True
  assert st_rep1["sampleMonoTime"] == last_real_stamp

  # Next frame advances cleanly (2 seconds of travel = ~61 m): stays valid and refreshes sampleMonoTime
  cp.push(15.0, 35.140 + 5 * 0.000275, 126.830)
  st_next = gps.update(cp, speed=30.5)
  assert st_next["valid"] is True
  assert st_next["headingValid"] is True
  assert st_next["sampleMonoTime"] == 15_000_000_000

  # Real freeze (2 consecutive repeated coordinates while moving): MUST fail closed!
  cp.push(16.0, 35.140 + 5 * 0.000275, 126.830)
  assert gps.update(cp, speed=30.5)["valid"] is True
  cp.push(17.0, 35.140 + 5 * 0.000275, 126.830)
  st_frozen = gps.update(cp, speed=30.5)
  assert st_frozen["valid"] is False
  assert st_frozen["headingValid"] is False

