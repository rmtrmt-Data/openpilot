"""Stock camera CAN layouts. Opt in only after verifying the vehicle and bus."""
from dataclasses import dataclass


@dataclass(frozen=True, kw_only=True)
class DisplayIconProfile:
  bus: int
  message: str
  slots: tuple[tuple[int, str, str, str], ...]  # zone, icon enum, longitudinal metres, lateral metres
  max_age_ns: int = 100_000_000
  kind_overrides: tuple[tuple[str, str], ...] = ()  # exact DBC label, StockDisplayIcon.Kind name


@dataclass(frozen=True, kw_only=True)
class LaneGeometryProfile:
  bus: int
  message: str
  counter_signal: str
  quality_signals: tuple[str, str]  # left, right
  position_signals: tuple[str, str]  # left, right in metres
  valid_qualities: tuple[int, ...]
  saturation_m: float  # clipped value is excluded, even when quality is high
  positive_right: bool = True
  max_age_ns: int = 150_000_000
  heading_signals: tuple[str, str] | None = None  # optional left, right dy/dx in radians
  curvature_signals: tuple[str, str] | None = None  # optional left, right d2y/dx2 in 1/m
  heading_saturation_rad: float = 511 * 0.000976563
  curvature_saturation_inv_m: float = 32767 * 1e-6


@dataclass(frozen=True, kw_only=True)
class StockCanProfile:
  display_icons: DisplayIconProfile | None = None
  rear_lamp_bus: int | None = None
  lane_geometry: LaneGeometryProfile | None = None
  ramp_entry_guard: bool = False


CCNC_DISPLAY_ICONS = DisplayIconProfile(bus=2, message="CCNC_0x162", slots=(
  (0, "FF_DETECT", "FF_DISTANCE", "FF_LATERAL"),
  (1, "FF_DETECT_ALT", "FF_DISTANCE_ALT", "FF_LATERAL_ALT"),
  (2, "LF_DETECT", "LF_DETECT_DISTANCE", "LF_DETECT_LATERAL"),
  (3, "RF_DETECT", "RF_DETECT_DISTANCE", "RF_DETECT_LATERAL"),
  (4, "LR_DETECT", "LR_DETECT_DISTANCE", "LR_DETECT_LATERAL"),
  (5, "RR_DETECT", "RR_DETECT_DISTANCE", "RR_DETECT_LATERAL"),
))

STOCK_CAN_PROFILES: dict[str, StockCanProfile] = {
  "KIA_K8_HEV_PE": StockCanProfile(
    ramp_entry_guard=True,
    display_icons=CCNC_DISPLAY_ICONS, rear_lamp_bus=0,
    lane_geometry=LaneGeometryProfile(bus=0, message="CCNC_0x1B5", counter_signal="COUNTER", quality_signals=("LEFT_QUAL", "RIGHT_QUAL"),
                                      position_signals=("LEFT_POSITION", "RIGHT_POSITION"), valid_qualities=(2, 3),
                                      saturation_m=511 * 0.0039625,
                                      heading_signals=("LEFT_HEADING", "RIGHT_HEADING"),
                                      curvature_signals=("LEFT_CURVATURE", "RIGHT_CURVATURE")),
  ),
}


def get_stock_can_profile(fingerprint: str) -> StockCanProfile | None:
  return STOCK_CAN_PROFILES.get(fingerprint)
