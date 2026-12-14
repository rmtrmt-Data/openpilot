"""
navi-rmtA 1n 중앙 설정 모듈 (Single Source of Truth + 자동 관계식 안전 보정 + 화이트리스트 예외 훅).
"""
import math
from dataclasses import dataclass, replace


def _clamp(val: float, lo: float, hi: float, fallback: float | None = None) -> float:
  if hi < lo:
    hi = lo
  try:
    v = float(val)
  except (TypeError, ValueError):
    v = lo if fallback is None else float(fallback)
  if not math.isfinite(v):
    v = lo if fallback is None else float(fallback)
  return max(lo, min(hi, v))


@dataclass(frozen=True)
class RmtAConfig:
  # ── 1. 추월 속도+ & 부드러운 코스팅 ──
  overtake_boost_kph: float = 0.0         # UI K8OvertakeBoostKph 연동 (0=꺼짐, 1~25 km/h, 권장 14)
  overtake_boost_max_s: float = 150.0     # Way-B 부스트 장기 안전 상한 (초, 30~600; 초과 시 부스트만 해제, 복귀 대기는 유지)
  overtake_max_hold_s: float = 180.0      # 3~4차로 유령상태 영구잔존 방지 최대 추월유지 상한 (초, 60~600, >= boost_max)
  coast_decel_kph_s: float = 2.5          # 추월/가속 해제 후 부드러운 감속률 (km/h/s, 0.5~6.0)
  coast_min_excess_kph: float = 2.0       # 코스팅 개시 최소 초과속도 (km/h, 0.5~10.0)
  extra_allow_sources: tuple = ()         # 타 브랜치 무해한 표시용 source 예외 허용 목록 (기본 빈 튜플)

  # ── 2. 최저 속도 · 정체 · 톨게이트/공사구간 · 터널 · 분기 잠금 ──
  min_cruise_kph: float = 70.0            # 추월 진입 & 정체 판정 최소 설정속도 (km/h, 55~120)
  road_ok_min_kph: float = 60.0           # 고속도로/전용도로 확인 최소 주행속도 (km/h, 50~min_cruise)
  hard_clear_min_kph: float = 55.0        # 강제 해제 / 진입 직전 최소 주행속도 (km/h, 45~road_ok_min)
  congestion_ratio: float = 0.60          # 전역 정체 판정 비율 (실주행 < 설정속도 * 비율, 0.40~0.75; 트럭 추월 보존)
  return_congestion_ratio: float = 0.72   # 추월 복귀(overtake_return) 전용 서행/공사 정체 차단 비율 (congestion_ratio~0.85)
  low_limit_zone_kph: float = 60.0        # 본선 톨게이트·공사구간 제한속도 차단 상한 (km/h, 30~80)
  low_limit_debounce_s: float = 1.5       # 제한속도 차단 디바운스 (초, 0.3~5.0)
  tunnel_exit_hold_s: float = 3.0         # 터널 출구 화이트아웃 안정화 대기 (초, 0.0~10.0)
  fork_block_dist_m: float = 1500.0       # 분기/교차로 앞 추월·복귀 양보 거리 (m, 300~3000)
  merge_block_dist_m: float = 300.0       # 합류부 감지 거리 (m, 100~800)
  merge_hold_s: float = 5.0               # 합류부 통과 후 대기시간 (초, 1~15)

  # ── 3. 앞차 저속 감지 & 추월 진입 타이밍 ──
  lead_slow_pct: float = 0.93             # 일반(2차로) 앞차 저속 비율 (0.70~0.98)
  ml_lead_slow_pct: float = 0.88          # 다중차로(3차로+) 앞차 저속 비율 (0.65~lead_slow_pct)
  lead_min_speed_kph: float = 35.0        # 추월 대상 앞차 최소 속도 (km/h, 20~60)
  mid_speed_diff_kph: float = 8.0         # 중간 추월 발동 속도차 (km/h, 4~25)
  preempt_speed_diff_kph: float = 12.0    # 선제 추월 발동 속도차 (km/h, > mid_speed_diff_kph)
  low_speed_lead_s: float = 4.5           # 일반 저속 앞차 지속 확인시간 (초, 1.5~12.0)
  mid_speed_lead_s: float = 3.0           # 중간 속도차 지속 확인시간 (초, 1.0~low_speed_lead_s)
  preempt_lead_s: float = 1.2             # 선제 추월 지속 확인시간 (초, 0.5~mid_speed_lead_s)
  left_clear_confirm_s: float = 1.2       # 좌측 차선 안전 확인 유지시간 (초, 0.5~4.0)
  left_slow_mem_s: float = 9.0            # 좌측 차로 저속/정체 차량 기억시간 (초, 2.0~25.0; 1v 레이더 순단 추월 방지)
  right_static_hold_s: float = 15.0       # 우측 정지/초저속 물체 1틱 포착 시 복귀 차단 시간 (초, 5.0~30.0; 1v)
  right_static_max_kph: float = 15.0      # 우측 정지/초저속 물체 속도 상한 (km/h, 5.0~30.0; 1v)

  # ── 4. 추월 완료 & 대형차 복귀 여유 (1m 2-트랙 조기복귀 & 분기로/유령상태 방어) ──
  pass_confirm_clear_s: float = 1.3       # 후측방 15m 해제 후 추가 여유 (초, 0.6~4.0)
  pass_confirm_min_stay_s: float = 3.0    # Pass-Confirm 확인 시 1차로 최소 체류시간 (초, 2.0~6.0)
  open_fast_min_stay_s: float = 7.0       # 우측 개방 조기복귀(Track-2) 최소 체류시간 (초, 5.0~15.0)
  open_fast_clear_s: float = 2.5          # 우측 개방 조기복귀 우측 클리어 연속시간 (초, 1.5~6.0)
  open_fast_margin_m: float = 30.0        # 우측 개방 조기복귀 보수적 상대전진 여유거리 (m, 15~60)
  open_fast_unseen_accel_ms: float = 2.0  # 미감지 대상차 가속 여유 (m/s, ~7.2 km/h, 0.5~6.0)
  open_fast_lead_r_min_m: float = 120.0   # 우측 개방 조기복귀 우측 선행차 최소 거리 (m, 90~180)
  open_fast_max_d0_m: float = 55.0        # 원거리 추월 시 Track-2 상대전진 기준 d0 상한 (m, 35~100; 1v overtake_return 전용)
  right_return_clear_s: float = 0.9       # 우측 복귀 조건 연속 확인시간 (초, 0.3~3.0; 1n 플리커 방어)
  escape_elapsed_s: float = 20.0          # Pass-Confirm 미감지 시 탈출 복귀 대기시간 (초, 10~60)
  escape_clear_s: float = 5.0             # 탈출 복귀 우측 클리어 유지시간 (초, 2~15)
  right_slow_mem_ot_s: float = 7.0        # 추월 복귀 시 우측 저속차 기억시간 (초, 2~20)
  right_slow_mem_l1_s: float = 15.0       # 1차로 복귀 시 우측 저속차 기억시간 (초, 5~40)
  right_clear_confirm_s: float = 1.5      # 우측 저속차 사라진 뒤 확인시간 (초, 0.5~5.0)
  ramp_narrow_edge_m: float = 2.2         # 최우측 차로 좁은 도로경계 판정 기준 (m, 1.5~2.8)
  ramp_narrow_hold_s: float = 5.0         # 좁은 우측 도로경계 기억시간 (초, 2.0~12.0)
  ramp_jump_window_s: float = 3.0         # 우측 도로경계 급확장 감시 윈도우 (초, 1.5~6.0)
  ramp_jump_delta_m: float = 0.85         # 우측 도로경계 급확장 판정 변화량 (m, 0.5~1.5)
  ramp_open_hold_s: float = 12.0          # 분기로 급확장 감지 시 자동복귀 차단 래치 (초, 5.0~25.0)
  ramp_lc_settle_s: float = 1.5           # 차선변경 완료 후 우측 도로경계 이력 안정화 유예 (초, 0.5~4.0)
  ramp_post_lc_stable_s: float = 1.0      # 안정화 유예 후 정상 우측도로경계 확인시간 (초, 0.5~3.0; 1n 블라인드스팟 제거)
  ramp_max_lw_m: float = 4.35             # 우측 복귀 진입 허용 최대 우측차선폭 (m, 3.8~5.0; 분기 쐐기 차단)
  ramp_max_lw_abort_m: float = 4.55       # 우측 복귀 중 중단 허용 최대 우측차선폭 (m, >= ramp_max_lw_m)
  l1_latch_confirm_s: float = 1.0         # 1차로 진입 래치 확정시간 (초, 0.5~3.0)
  l1_latch_clear_s: float = 2.5           # 좌측 백색점선 완전차로 전환 시 유령상태 해제시간 (초, 1.5~5.0)
  preblink_orl15_debounce_s: float = 0.20 # preLaneChange 중 oRL=15 깜빡임 노이즈 디바운스 (초, 0.0~0.5)

  # ── 5. 1차로 장기주행 자동 복귀 ──
  lane1_dwell_s: float = 18.0             # 1차로 정속 주행 복귀 대기시간 (초, 6~60)
  lane1_clear_s: float = 1.1              # 평상시 우측 클리어 확인시간 (초, 0.5~4.0)
  lane1_busy_clear_s: float = 2.2         # 우측 혼잡 직후 클리어 확인시간 (초, >= lane1_clear_s)
  lane1_right_busy_mem_s: float = 15.0    # 우측 혼잡 기억시간 (초, 5~40)
  lane1_manual_grace_s: float = 40.0      # 운전자 수동 취소 후 1차로 복귀 유예 (초, 10~120)

  # ── 6. 쿨다운 & 안전 가드 ──
  overtake_cooldown_s: float = 10.0       # 추월 완료/중단 후 재진입 쿨다운 (초, 3~60)
  driver_cancel_cooldown_s: float = 30.0  # 운전자 수동 개입 취소 후 쿨다운 (초, 10~120)
  manual_lc_cooldown_s: float = 25.0      # 운전자 수동 차선변경 완료 후 자동추월 쿨다운 (초, 5~60; 1v)
  driver_cancel_keep_s: float = 2.2       # 반토크 취소 후 modeld 차선변경 관성 차단 역방향 keep 펄스 시간 (초, 0.5~4.0; 1v)
  return_retry_cooldown_s: float = 2.0    # 복귀 중단 후 재시도 쿨다운 (초, 0.5~10.0)
  gas_grace_s: float = 3.0                # 가속 페달 개입 후 자동판단 유예 (초, 0.5~10.0)
  lc_starting_abort_max_s: float = 1.2    # 차선변경 초기 긴급복귀 허용시간 (초, 0.5~1.8)
  steer_cancel_s: float = 0.30            # 운전자 조향 개입 취소 확정시간 (초, 0.15~0.80; 1n 빠른 취소)
  wiper_high_confirm_s: float = 5.0       # 폭우(와이퍼 고속) 차단 확정시간 (초, 2~15)
  wiper_calm_release_s: float = 25.0      # 와이퍼 해제 후 복귀 대기시간 (초, 10~60)
  shm_ot_ttl_s: float = 1.0               # 추월 활성 IPC 유효시간 (초, 0.5~3.0)
  shm_cam_ttl_s: float = 1.5              # 카메라/구역 IPC 유효시간 (초, 0.5~3.0)

  def sanitized(self) -> "RmtAConfig":
    boost = _clamp(self.overtake_boost_kph, 0.0, 25.0, fallback=0.0)
    ot_boost_max = _clamp(self.overtake_boost_max_s, 30.0, 600.0, fallback=150.0)
    ot_max_hold = _clamp(self.overtake_max_hold_s, max(60.0, ot_boost_max), 600.0, fallback=180.0)
    coast_decel = _clamp(self.coast_decel_kph_s, 0.5, 6.0, fallback=2.5)
    coast_excess = _clamp(self.coast_min_excess_kph, 0.5, 10.0, fallback=2.0)
    extra_allow = tuple(str(x) for x in (self.extra_allow_sources or ()))

    min_cruise = _clamp(self.min_cruise_kph, 55.0, 120.0, fallback=70.0)
    road_ok_min = _clamp(self.road_ok_min_kph, 50.0, min_cruise, fallback=60.0)
    hard_clear_min = _clamp(self.hard_clear_min_kph, 45.0, road_ok_min, fallback=55.0)

    congestion = _clamp(self.congestion_ratio, 0.40, 0.75, fallback=0.60)
    return_congestion = _clamp(self.return_congestion_ratio, congestion, 0.85, fallback=0.72)
    low_lim_kph = _clamp(self.low_limit_zone_kph, 30.0, 80.0, fallback=60.0)
    low_lim_deb = _clamp(self.low_limit_debounce_s, 0.3, 5.0, fallback=1.5)
    tunnel_hold = _clamp(self.tunnel_exit_hold_s, 0.0, 10.0, fallback=3.0)
    fork_dist = _clamp(self.fork_block_dist_m, 300.0, 3000.0, fallback=1500.0)
    merge_dist = _clamp(self.merge_block_dist_m, 100.0, 800.0, fallback=300.0)
    merge_hold = _clamp(self.merge_hold_s, 1.0, 15.0, fallback=5.0)

    lead_pct = _clamp(self.lead_slow_pct, 0.70, 0.98, fallback=0.93)
    ml_lead_pct = _clamp(self.ml_lead_slow_pct, 0.65, lead_pct, fallback=0.88)
    lead_min_spd = _clamp(self.lead_min_speed_kph, 20.0, min(60.0, hard_clear_min), fallback=35.0)
    mid_diff = _clamp(self.mid_speed_diff_kph, 4.0, 25.0, fallback=8.0)
    preempt_diff = _clamp(self.preempt_speed_diff_kph, mid_diff + 1.0, 35.0, fallback=12.0)

    low_s = _clamp(self.low_speed_lead_s, 1.5, 12.0, fallback=4.5)
    mid_s = _clamp(self.mid_speed_lead_s, 1.0, low_s, fallback=3.0)
    preempt_s = _clamp(self.preempt_lead_s, 0.5, mid_s, fallback=1.2)
    left_clr_s = _clamp(self.left_clear_confirm_s, 0.5, 4.0, fallback=1.2)
    left_slow_m = _clamp(self.left_slow_mem_s, 2.0, 25.0, fallback=9.0)
    r_stat_h = _clamp(self.right_static_hold_s, 5.0, 30.0, fallback=15.0)
    r_stat_kph = _clamp(self.right_static_max_kph, 5.0, 30.0, fallback=15.0)

    pass_clr = _clamp(self.pass_confirm_clear_s, 0.6, 4.0, fallback=1.3)
    pass_min_stay = _clamp(self.pass_confirm_min_stay_s, 2.0, 6.0, fallback=3.0)
    of_min_stay = _clamp(self.open_fast_min_stay_s, 5.0, 15.0, fallback=7.0)
    of_clr = _clamp(self.open_fast_clear_s, 1.5, 6.0, fallback=2.5)
    of_margin = _clamp(self.open_fast_margin_m, 15.0, 60.0, fallback=30.0)
    of_unseen = _clamp(self.open_fast_unseen_accel_ms, 0.5, 6.0, fallback=2.0)
    of_lr_min = _clamp(self.open_fast_lead_r_min_m, 90.0, 180.0, fallback=120.0)
    of_max_d0 = _clamp(self.open_fast_max_d0_m, 35.0, 100.0, fallback=55.0)
    r_ret_clr = _clamp(self.right_return_clear_s, 0.3, 3.0, fallback=0.9)
    rmp_narrow_m = _clamp(self.ramp_narrow_edge_m, 1.5, 2.8, fallback=2.2)
    rmp_narrow_s = _clamp(self.ramp_narrow_hold_s, 2.0, 12.0, fallback=5.0)
    rmp_jump_w = _clamp(self.ramp_jump_window_s, 1.5, 6.0, fallback=3.0)
    rmp_jump_d = _clamp(self.ramp_jump_delta_m, 0.5, 1.5, fallback=0.85)
    rmp_open_s = _clamp(self.ramp_open_hold_s, 5.0, 25.0, fallback=12.0)
    rmp_lc_stl = _clamp(self.ramp_lc_settle_s, 0.5, 4.0, fallback=1.5)
    rmp_post_st = _clamp(self.ramp_post_lc_stable_s, 0.5, 3.0, fallback=1.0)
    rmp_max_lw = _clamp(self.ramp_max_lw_m, 3.8, 5.0, fallback=4.35)
    rmp_max_lw_ab = _clamp(self.ramp_max_lw_abort_m, rmp_max_lw, 5.5, fallback=4.55)
    l1_l_conf = _clamp(self.l1_latch_confirm_s, 0.5, 3.0, fallback=1.0)
    l1_l_clr = _clamp(self.l1_latch_clear_s, 1.5, 5.0, fallback=2.5)
    pb_orl15 = _clamp(self.preblink_orl15_debounce_s, 0.0, 0.5, fallback=0.20)
    esc_elap = _clamp(self.escape_elapsed_s, 10.0, 60.0, fallback=20.0)
    esc_clr = _clamp(self.escape_clear_s, 2.0, 15.0, fallback=5.0)
    r_mem_ot = _clamp(self.right_slow_mem_ot_s, 2.0, 20.0, fallback=7.0)
    r_mem_l1 = _clamp(self.right_slow_mem_l1_s, 5.0, 40.0, fallback=15.0)
    r_clr_conf = _clamp(self.right_clear_confirm_s, 0.5, 5.0, fallback=1.5)

    l1_dwell = _clamp(self.lane1_dwell_s, 6.0, 60.0, fallback=18.0)
    l1_clr = _clamp(self.lane1_clear_s, 0.5, 4.0, fallback=1.1)
    l1_busy_clr = _clamp(self.lane1_busy_clear_s, l1_clr, 6.0, fallback=2.2)
    l1_busy_mem = _clamp(self.lane1_right_busy_mem_s, 5.0, 40.0, fallback=15.0)
    l1_grace = _clamp(self.lane1_manual_grace_s, 10.0, 120.0, fallback=40.0)

    ot_cd = _clamp(self.overtake_cooldown_s, 3.0, 60.0, fallback=10.0)
    drv_cd = _clamp(self.driver_cancel_cooldown_s, max(ot_cd, 10.0), 120.0, fallback=30.0)
    man_lc_cd = _clamp(self.manual_lc_cooldown_s, 5.0, 60.0, fallback=25.0)
    drv_keep_s = _clamp(self.driver_cancel_keep_s, 0.5, 4.0, fallback=2.2)
    ret_cd = _clamp(self.return_retry_cooldown_s, 0.5, 10.0, fallback=2.0)
    gas_g = _clamp(self.gas_grace_s, 0.5, 10.0, fallback=3.0)
    lc_abort = _clamp(self.lc_starting_abort_max_s, 0.5, 1.8, fallback=1.2)
    st_cancel = _clamp(self.steer_cancel_s, 0.15, 0.80, fallback=0.30)
    w_hi = _clamp(self.wiper_high_confirm_s, 2.0, 15.0, fallback=5.0)
    w_calm = _clamp(self.wiper_calm_release_s, 10.0, 60.0, fallback=25.0)
    shm_ot = _clamp(self.shm_ot_ttl_s, 0.5, 3.0, fallback=1.0)
    shm_cam = _clamp(self.shm_cam_ttl_s, 0.5, 3.0, fallback=1.5)

    return replace(
      self,
      overtake_boost_kph=boost,
      overtake_boost_max_s=ot_boost_max,
      overtake_max_hold_s=ot_max_hold,
      coast_decel_kph_s=coast_decel,
      coast_min_excess_kph=coast_excess,
      extra_allow_sources=extra_allow,
      min_cruise_kph=min_cruise,
      road_ok_min_kph=road_ok_min,
      hard_clear_min_kph=hard_clear_min,
      congestion_ratio=congestion,
      return_congestion_ratio=return_congestion,
      low_limit_zone_kph=low_lim_kph,
      low_limit_debounce_s=low_lim_deb,
      tunnel_exit_hold_s=tunnel_hold,
      fork_block_dist_m=fork_dist,
      merge_block_dist_m=merge_dist,
      merge_hold_s=merge_hold,
      lead_slow_pct=lead_pct,
      ml_lead_slow_pct=ml_lead_pct,
      lead_min_speed_kph=lead_min_spd,
      mid_speed_diff_kph=mid_diff,
      preempt_speed_diff_kph=preempt_diff,
      low_speed_lead_s=low_s,
      mid_speed_lead_s=mid_s,
      preempt_lead_s=preempt_s,
      left_clear_confirm_s=left_clr_s,
      left_slow_mem_s=left_slow_m,
      right_static_hold_s=r_stat_h,
      right_static_max_kph=r_stat_kph,
      pass_confirm_clear_s=pass_clr,
      pass_confirm_min_stay_s=pass_min_stay,
      open_fast_min_stay_s=of_min_stay,
      open_fast_clear_s=of_clr,
      open_fast_margin_m=of_margin,
      open_fast_unseen_accel_ms=of_unseen,
      open_fast_lead_r_min_m=of_lr_min,
      open_fast_max_d0_m=of_max_d0,
      right_return_clear_s=r_ret_clr,
      ramp_narrow_edge_m=rmp_narrow_m,
      ramp_narrow_hold_s=rmp_narrow_s,
      ramp_jump_window_s=rmp_jump_w,
      ramp_jump_delta_m=rmp_jump_d,
      ramp_open_hold_s=rmp_open_s,
      ramp_lc_settle_s=rmp_lc_stl,
      ramp_post_lc_stable_s=rmp_post_st,
      ramp_max_lw_m=rmp_max_lw,
      ramp_max_lw_abort_m=rmp_max_lw_ab,
      l1_latch_confirm_s=l1_l_conf,
      l1_latch_clear_s=l1_l_clr,
      preblink_orl15_debounce_s=pb_orl15,
      escape_elapsed_s=esc_elap,
      escape_clear_s=esc_clr,
      right_slow_mem_ot_s=r_mem_ot,
      right_slow_mem_l1_s=r_mem_l1,
      right_clear_confirm_s=r_clr_conf,
      lane1_dwell_s=l1_dwell,
      lane1_clear_s=l1_clr,
      lane1_busy_clear_s=l1_busy_clr,
      lane1_right_busy_mem_s=l1_busy_mem,
      lane1_manual_grace_s=l1_grace,
      overtake_cooldown_s=ot_cd,
      driver_cancel_cooldown_s=drv_cd,
      manual_lc_cooldown_s=man_lc_cd,
      driver_cancel_keep_s=drv_keep_s,
      return_retry_cooldown_s=ret_cd,
      gas_grace_s=gas_g,
      lc_starting_abort_max_s=lc_abort,
      steer_cancel_s=st_cancel,
      wiper_high_confirm_s=w_hi,
      wiper_calm_release_s=w_calm,
      shm_ot_ttl_s=shm_ot,
      shm_cam_ttl_s=shm_cam,
    )


def load_rmta_config(params=None, base: RmtAConfig | None = None) -> RmtAConfig:
  cfg = base if base is not None else RmtAConfig()
  if params is not None:
    try:
      boost_kph = float(params.get_int("K8OvertakeBoostKph"))
    except Exception:
      boost_kph = 0.0
    cfg = replace(cfg, overtake_boost_kph=boost_kph)
  return cfg.sanitized()


RMTA_CFG = load_rmta_config()
