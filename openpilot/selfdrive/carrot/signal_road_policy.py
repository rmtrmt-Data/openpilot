"""Suspend signal-specific control on fresh vNavi motorways or (when K8PhantomBrakeFilter=1) K8 stock CAN motorways."""
import time

from openpilot.common.constants import CV
from openpilot.common.params import Params

NAVI_TIMEOUT = 2.0
ROAD_TIMEOUT = 10.0  # v2 JSON stream's advertised stale_timeout_ms
CARSTATE_TIMEOUT = 2.0
_PARAM_CACHE_TTL = 1.0

# K8 LinkClass=5 expressway latch timeouts & Schmitt hysteresis (F14 audit fix)
# - eff == 70 (real urban arterial / national road transition): release after 20.0s
# - eff <= 60 (ramp-sign 40/50/60 misread or missing limit): cap at 65.0s (covers 60s SEG 53-54 misread without infinite latch)
# - velocity hysteresis while latched on eff < 80: enter >= 72.0 kph, release <= 67.0 kph (zero 50ms chatter)
LC5_EFF70_LATCH_TIMEOUT = 20.0
LC5_LOW_EFF_LATCH_TIMEOUT = 65.0
LC5_LATCH_V_ENTER_KPH = 72.0
LC5_LATCH_V_EXIT_KPH = 67.0

_params_instance = None
_phantom_filter_cached = False
_phantom_filter_cache_ts = -1e9

# K8 LinkClass=5 expressway cruise latch state
_k8_lc5_expressway_latch = False
_k8_lc5_low_eff_since = None
_k8_lc5_latch_hold_active = False
_k8_policy_prev_now = None


def _reset_k8_policy_state():
  global _k8_lc5_expressway_latch, _k8_lc5_low_eff_since, _k8_lc5_latch_hold_active, _k8_policy_prev_now
  _k8_lc5_expressway_latch = False
  _k8_lc5_low_eff_since = None
  _k8_lc5_latch_hold_active = False
  _k8_policy_prev_now = None


def _clear_lc5_latch():
  global _k8_lc5_expressway_latch, _k8_lc5_low_eff_since, _k8_lc5_latch_hold_active
  _k8_lc5_expressway_latch = False
  _k8_lc5_low_eff_since = None
  _k8_lc5_latch_hold_active = False


def _k8_phantom_filter_enabled(now: float) -> bool:
  global _params_instance, _phantom_filter_cached, _phantom_filter_cache_ts
  if _phantom_filter_cache_ts > now or (now - _phantom_filter_cache_ts) >= _PARAM_CACHE_TTL:
    try:
      if _params_instance is None:
        _params_instance = Params()
      _phantom_filter_cached = bool(_params_instance.get_bool("K8PhantomBrakeFilter"))
    except Exception:
      _phantom_filter_cached = False
    _phantom_filter_cache_ts = now
  return _phantom_filter_cached


def signal_detection_suspended(sm, now=None):
  global _k8_lc5_expressway_latch, _k8_lc5_low_eff_since, _k8_lc5_latch_hold_active, _k8_policy_prev_now
  now = time.monotonic() if now is None else now

  # 1) External vNavi (carrotNavi) always has strict priority when connected & fresh.
  try:
    if sm.seen['carrotNavi'] and sm.valid['carrotNavi'] and sm.alive['carrotNavi']:
      if 0 <= now - sm.recv_time['carrotNavi'] <= NAVI_TIMEOUT:
        navi = sm['carrotNavi']
        if navi.schemaVersion == 1 and navi.connected and navi.sessionId:
          _reset_k8_policy_state()
          if navi.navigationStatus.meta.present and navi.navigationStatus.offRoute:
            return False
          lane = navi.laneCurrent
          # roadCategory defaults to zero in old messages and when the source omits it.
          # Neither case is evidence of a motorway.
          return bool(lane.meta.present and lane.roadCategoryValid and lane.roadCategory in (0, 1)
                      and lane.meta.receivedMonoTimeNanos > 0
                      and 0 <= now - lane.meta.receivedMonoTimeNanos / 1e9 <= ROAD_TIMEOUT)
  except (AttributeError, KeyError, TypeError):
    pass

  # 2) K8 stock CAN motorway fallback (strictly gated on K8PhantomBrakeFilter=1; 0 preserves pure ej)
  if not _k8_phantom_filter_enabled(now):
    _reset_k8_policy_state()
    return False

  try:
    if _k8_policy_prev_now is not None and (now < _k8_policy_prev_now or (now - _k8_policy_prev_now) > CARSTATE_TIMEOUT):
      _clear_lc5_latch()
    _k8_policy_prev_now = now

    if not (sm.seen['carState'] and sm.valid['carState'] and sm.alive['carState']):
      _clear_lc5_latch()
      return False
    if not (0 <= now - sm.recv_time['carState'] <= CARSTATE_TIMEOUT):
      _clear_lc5_latch()
      return False

    cs = sm['carState']
    lc = int(getattr(cs, 'rmtaLinkClass', 0))
    eff = float(getattr(cs, 'rmtaEffectiveSpeedLimit', 0.0))
    v_ego_kph = float(getattr(cs, 'vEgo', 0.0)) * CV.MS_TO_KPH
    a_ego = float(getattr(cs, 'aEgo', 0.0))
    brake = bool(getattr(cs, 'brakePressed', False))
    toll = bool(getattr(cs, 'rmtaNaviToll', False))
    fork_near = bool(getattr(cs, 'rmtaForkNearActive', False))
    near_decel = fork_near and (a_ego < -0.2 or v_ego_kph < 70.0)
    rnd_near = bool(getattr(cs, 'naviRoundabout', False))

    # LinkClass=1 (Highway): suspend signal detection except tollgate, brake, <60 kph, or leaving highway.
    # Do NOT drop on fcd/fk (avoids phantom stops 350m before IC/JC while rmta_fork slows 100->75 kph).
    if lc == 1:
      _clear_lc5_latch()
      return not (toll or brake or v_ego_kph < 60.0)

    # LinkClass=5 (Expressway): require vk>=65 and eff>=80, or bounded cruise latch with 72/67 kph hysteresis.
    if lc == 5:
      if toll or brake or v_ego_kph < 60.0 or near_decel or rnd_near:
        _clear_lc5_latch()
        return False
      if eff >= 80.0:
        _k8_lc5_low_eff_since = None
        if v_ego_kph >= 65.0:
          _k8_lc5_expressway_latch = True
          _k8_lc5_latch_hold_active = (v_ego_kph >= LC5_LATCH_V_EXIT_KPH)
          return True
        _k8_lc5_latch_hold_active = False
        return False
      # eff < 80.0 while latched: apply bounded timeout (20s for eff>=65/70kph road, 65s for eff<=60 ramp misread) + 72/67 hysteresis
      if _k8_lc5_expressway_latch:
        if _k8_lc5_low_eff_since is None:
          _k8_lc5_low_eff_since = now
        timeout_s = LC5_EFF70_LATCH_TIMEOUT if eff >= 65.0 else LC5_LOW_EFF_LATCH_TIMEOUT
        if (now - _k8_lc5_low_eff_since) >= timeout_s:
          _clear_lc5_latch()
          return False
        if v_ego_kph >= LC5_LATCH_V_ENTER_KPH:
          _k8_lc5_latch_hold_active = True
        elif v_ego_kph <= LC5_LATCH_V_EXIT_KPH:
          _k8_lc5_latch_hold_active = False
        return _k8_lc5_latch_hold_active and v_ego_kph >= 65.0
      return False

    _clear_lc5_latch()
    return False
  except (AttributeError, KeyError, TypeError):
    _clear_lc5_latch()
    return False
