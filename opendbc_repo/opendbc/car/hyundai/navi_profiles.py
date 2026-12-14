"""Register a CAN layout once. Model identity is not part of the guidance policy."""
import math
from dataclasses import dataclass

from opendbc.car.hyundai import navi_defs as msg
from opendbc.car.hyundai.navi_fork import ForkProtocol


@dataclass(frozen=True)
class NaviProfile:
  wrapped: bool = False
  legacy_segment: bool = False
  fork: ForkProtocol | None = None
  sparse_bump_path: int | None = None

  def configure(self, state):
    # Keep the existing state flags for the separate camera and speed-zone receivers.
    state.canfd_wrapped_navi = self.wrapped and self.legacy_segment
    state.canfd_wrapped_navi_full = self.wrapped and not self.legacy_segment
    state.hda_info_msg = msg.CANFD_HDA_INFO_MSG if self.wrapped else "HDA_INFO_4A3"
    state.navi_position_msg = msg.CANFD_NAVI_POSITION_MSG if self.wrapped else "NEW_MSG_4B4"
    state.navi_segment_msg = msg.CANFD_NAVI_SEGMENT_MSG if state.canfd_wrapped_navi_full else "NEW_MSG_4B9"
    state.navi_profile_msg = msg.CANFD_NAVI_PROFILE_MSG if self.wrapped else "NEW_MSG_4BE"
    state.navi_proshort_msg = msg.CANFD_NAVI_PROSHORT_MSG if self.wrapped else msg.LEGACY_NAVI_PROSHORT_MSG
    state.navi_ramp_msg = msg.CANFD_NAVI_RAMP_MSG if self.wrapped else None
    state.navi_stub_msg = msg.CANFD_NAVI_STUB_MSG if self.wrapped else msg.LEGACY_NAVI_STUB_MSG

  def messages(self):
    if self.wrapped:
      names = [msg.CANFD_HDA_INFO_MSG, msg.CANFD_NAVI_POSITION_MSG, msg.CANFD_NAVI_SEGMENT_MSG,
               msg.CANFD_NAVI_PROFILE_MSG, msg.CANFD_NAVI_PROSHORT_MSG, msg.CANFD_NAVI_RAMP_MSG,
               msg.CANFD_NAVI_STUB_MSG, msg.CANFD_NAVI_TBT_MSG]
      alt = [msg.CANFD_NAVI_STATUS_MSG]
    else:
      names = ["HDA_INFO_4A3", "NEW_MSG_4B4", "NEW_MSG_4B9", "NEW_MSG_4BE",
               msg.LEGACY_NAVI_SEGMENT_4B5_MSG, msg.LEGACY_NAVI_POSITION_4DE_MSG, msg.LEGACY_NAVI_PROSHORT_MSG,
               msg.LEGACY_NAVI_PROSHORT_4B7_MSG, msg.LEGACY_NAVI_RAMP_4B0_MSG, msg.LEGACY_NAVI_STUB_MSG]
      alt = []
    return [(n, math.nan) for n in names], [(n, math.nan) for n in alt]


DEFAULT = NaviProfile()
WRAPPED = NaviProfile(wrapped=True)
MIXED = NaviProfile(wrapped=True, legacy_segment=True)
LEGACY_FORK = ForkProtocol(hda=0x4A3, position=0x4B4, segment=0x4B9, alt_segment=0x4C1, stub=0x4BF,
                           curve=0x4BA, alt_curve=0x4DC, path=8, alt_path=9, atc_fow=5)
PROFILES = {
  "KIA_EV4": WRAPPED,
  "KIA_PV5": MIXED,
  "KIA_K8_HEV_PE": NaviProfile(fork=LEGACY_FORK, sparse_bump_path=LEGACY_FORK.path),
}


def profile_for(fingerprint):
  return PROFILES.get(fingerprint, DEFAULT)
