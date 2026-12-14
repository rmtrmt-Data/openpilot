"""
navi-rmtA 1p 브랜치 호환 신호 어댑터 (Cross-Branch Adapter).

서로 다른 CarrotPilot/openpilot 브랜치(navi, ej, carrot-wip 등)의 CarState, CarrotMan,
DesireHelper 필드 차이를 한 곳에서 표준화해 rmta_overtake.py에 전달합니다.
- 있는 센서/신호는 100% 활용 (navi의 0x1B5, 코너레이더, 순정 ATC 등)
- 없는 필드는 크래시 없이 안전한 Fail-Closed 기본값으로 폴백
- 타 자동 차선변경 기능(ATC, 테슬라 자동깜빡이, 어시스턴트 차선변경 등) 활성 여부를 통합 감지
- 1j: K8ArterialRoadMode (0=꺼짐/고속도로·전용도로만, 1=80km/h+ 국도, 2=70km/h+ 국도)
  안전 게이트(비램프/비회전교차로/비스쿨존/비적색신호 + 5초 확인 + 적색신호 후 12초 유예) 지원
"""
from dataclasses import dataclass
from openpilot.common.constants import CV


@dataclass(frozen=True)
class RmtARoadSnapshot:
  v_ego: float
  v_ego_kph: float
  a_ego: float
  v_cruise_kph: float
  cruise_active: bool
  steer_deg: float
  gas_pressed: bool
  brake_pressed: bool
  steering_pressed: bool
  hazard: bool
  trailer_connected: bool
  is_motorway: bool
  is_controlled: bool
  is_ramp: bool
  expressway_road: bool
  traffic_red: bool
  tunnel: bool
  roundabout: bool
  jtype: int
  jdist: float
  frw_info: int
  road_limit_kph: float
  section_active: bool
  school_zone: bool
  speed_bump_dist: float
  atc_busy: bool
  external_lc_busy: bool
  num_lanes: int
  crossing_since: float


def extract_road_snapshot(
  carstate,
  carrotMan,
  dh,
  atc_enabled: bool,
  atc_pre_lane_move: bool,
  *,
  arterial_road_mode: int = 0,
) -> RmtARoadSnapshot:
  v_ego = float(getattr(carstate, "vEgo", 0.0))
  v_ego_kph = v_ego * CV.MS_TO_KPH
  a_ego = float(getattr(carstate, "aEgo", 0.0))
  cs_cruise = getattr(carstate, "cruiseState", None)
  vc_raw = float(getattr(carstate, "vCruise", 0.0))
  vc_clu = float(getattr(carstate, "vCruiseCluster", 0.0))
  vc_eff = vc_raw if (10.0 <= vc_raw < 250.0) else (vc_clu if (10.0 <= vc_clu < 250.0) else 0.0)
  cs_enabled = bool(getattr(cs_cruise, "enabled", False)) if cs_cruise is not None else False
  cs_speed = float(getattr(cs_cruise, "speed", 0.0)) if cs_cruise is not None else 0.0
  cruise_active = bool(cs_enabled or (10.0 <= vc_eff < 250.0))
  v_cruise_kph = vc_eff if (10.0 <= vc_eff < 250.0) else (cs_speed * CV.MS_TO_KPH)

  steer_deg = float(getattr(carstate, "steeringAngleDeg", 0.0))
  gas_pressed = bool(getattr(carstate, "gasPressed", False))
  brake_pressed = bool(getattr(carstate, "brakePressed", False))
  steering_pressed = bool(getattr(carstate, "steeringPressed", False))
  hazard = bool(getattr(carstate, "leftBlinker", False) and getattr(carstate, "rightBlinker", False))
  trailer_connected = bool(getattr(carstate, "trailerConnected", False))

  is_motorway = bool(getattr(carstate, "naviMotorway", False))
  is_controlled = bool(getattr(carstate, "vehicleNaviControlledAccessRoad", False))
  is_ramp = bool(getattr(carstate, "vehicleNaviCurveIsRamp", False))

  tunnel = bool(getattr(carstate, "naviTunnel", False))
  roundabout = bool(getattr(carstate, "naviRoundabout", False))
  jtype = int(getattr(carstate, "vehicleNaviJunctionType", 0))
  jdist = float(getattr(carstate, "vehicleNaviJunctionDistance", 9999.0))
  frw_info = int(getattr(carstate, "vehicleNaviFrwInfo", 0))
  road_limit_kph = float(getattr(carrotMan, "nRoadLimitSpeed", 0.0)) if carrotMan is not None else 0.0
  section_active = bool(getattr(carstate, "vehicleNaviSectionActive", False))
  school_zone = bool(getattr(carstate, "schoolZoneActive", False))
  speed_bump_dist = float(getattr(carstate, "speedBumpDistance", 0.0))
  num_lanes = int(getattr(carstate, "vehicleNaviLaneCount", 0))

  # 1j: K8ArterialRoadMode (0=off/highways only, 1=>=80 kph arterial, 2=>=70 kph arterial)
  traffic_state = int(getattr(carrotMan, "trafficState", 0)) if carrotMan is not None else 0
  traffic_red = (traffic_state == 1)
  mode = int(arterial_road_mode) if arterial_road_mode else 0
  arterial_min_limit = 80.0 if mode == 1 else (70.0 if mode >= 2 else 999.0)
  is_arterial = (
    (mode > 0)
    and (road_limit_kph >= arterial_min_limit)
    and (not is_ramp)
    and (not roundabout)
    and (not school_zone)
    and (not traffic_red)
  )
  expressway_road = (is_motorway or is_controlled or is_arterial) and (not is_ramp)

  atc_type = str(getattr(carrotMan, "atcType", "none")) if carrotMan is not None else "none"
  atc_busy = bool(
    atc_enabled
    or atc_pre_lane_move
    or atc_type not in ("", "none", "none prepare", "straight", "straight prepare")
  )

  # Yield immediately to any other branch's auto lane-change feature (Tesla auto signals, assistant_lane, etc.)
  tesla_auto_busy = bool(getattr(dh, "tesla_auto_signals", False) and getattr(dh, "_auto_app_direction", 0))
  assistant_lane = getattr(dh, "assistant_lane", None)
  assistant_busy = bool(assistant_lane is not None and getattr(assistant_lane, "active", None))
  city_signal = getattr(dh, "city_lane_signal", None)
  city_signal_busy = bool(city_signal is not None and (getattr(city_signal, "request_ns", 0) or getattr(city_signal, "blocked_direction", 0)))
  external_lc_busy = tesla_auto_busy or assistant_busy or city_signal_busy

  crossing_since = float(getattr(getattr(dh, "crossing", None), "since", -1.0))

  return RmtARoadSnapshot(
    v_ego=v_ego,
    v_ego_kph=v_ego_kph,
    a_ego=a_ego,
    v_cruise_kph=v_cruise_kph,
    cruise_active=cruise_active,
    steer_deg=steer_deg,
    gas_pressed=gas_pressed,
    brake_pressed=brake_pressed,
    steering_pressed=steering_pressed,
    hazard=hazard,
    trailer_connected=trailer_connected,
    is_motorway=is_motorway,
    is_controlled=is_controlled,
    is_ramp=is_ramp,
    expressway_road=expressway_road,
    traffic_red=traffic_red,
    tunnel=tunnel,
    roundabout=roundabout,
    jtype=jtype,
    jdist=jdist,
    frw_info=frw_info,
    road_limit_kph=road_limit_kph,
    section_active=section_active,
    school_zone=school_zone,
    speed_bump_dist=speed_bump_dist,
    atc_busy=atc_busy,
    external_lc_busy=external_lc_busy,
    num_lanes=num_lanes,
    crossing_since=crossing_since,
  )
