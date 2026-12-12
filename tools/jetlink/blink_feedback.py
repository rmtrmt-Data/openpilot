"""Comma-side transmission context and bounded early lamp evidence."""
from blink_protocol import fresh


class CityLaneSignal:
  """Bind the model's city pre-signal to one new native Kick hold."""
  def __init__(self):
    self.saw_idle = False
    self.last_request = self.pending = 0
    self.clear()

  def clear(self):
    self.request, self.hold_id, self.direction, self.lit = 0, None, None, False

  def select(self, now, meta, cs, peer, policy, *, allowed, automatic):
    request = getattr(meta, 'cityLaneSignalRequestMonoTime', 0)
    side = str(getattr(meta, 'autoTurnSignal', 'none'))
    phase = str(getattr(meta, 'laneChangeState', 'off'))
    held = policy.hold
    owns = bool(held and self.hold_id == held['id'] and held['source'] == 'lane')
    peer_fresh = fresh(peer.get('stamp'), now, .2)
    peer_ready = peer_fresh and peer.get('state') == 'ready'
    neutral = (getattr(cs, 'turnSignalDriverValid', False) and cs.turnSignalDriverDirection == 0 and
               not cs.blinkerLever)
    eligible = (allowed and neutral and automatic is None and phase == 'preLaneChange' and
                getattr(meta, 'autoTurnSignalLaneChange', False) and side in ('left', 'right') and
                str(getattr(meta, 'laneChangeDirection', 'none')) == side and
                not (cs.rightBlinker if side == 'left' else cs.leftBlinker))
    accepted = peer.get('accepted_id')
    isolation = getattr(meta, 'indicatorIsolationMask', 0) & (1 if self.direction == 'left' else 2)
    if self.request and (not eligible or not peer_ready or request != self.request or side != self.direction or not owns or
                         accepted not in (None, self.hold_id) or self.lit and (accepted != self.hold_id or not isolation)):
      # Keep the same physical indication only for the model's admitted start.
      # Cancellation or a different producer must never inherit this hold's ID.
      continuing = (allowed and peer_ready and neutral and not request and self.lit and isolation and accepted == self.hold_id and
                    phase in ('laneChangeStarting', 'laneChangeFinishing') and automatic == ('lane', self.direction))
      if owns and not continuing:
        policy.hold = None
      self.clear()
    if meta is not None and not request:
      self.saw_idle = True
    if request > self.last_request:
      self.last_request = request
      self.pending = request if self.saw_idle else 0
    if self.pending:
      # Allow one worker polling delay before the first clean ready report.
      # A busy source, physical intervention, or expired edge consumes the request.
      if (request != self.pending or not eligible or not fresh(request / 1e9, now) or held is not None or
          cs.leftBlinker or cs.rightBlinker or cs.blinkerLamp or peer_fresh and
          (accepted is not None or peer.get('state') not in ('ready', 'waiting'))):
        self.pending = 0
      elif peer_ready:
        self.request, self.direction, self.pending = request, side, 0
    return ('lane', self.direction) if self.request else None

  def report(self, now, hold, cs, peer, meta, submitted):
    if not self.request:
      return {}
    if not hold or hold['source'] != 'lane' or hold['direction'] != self.direction:
      self.clear()
      return {}
    if self.hold_id is None:
      self.hold_id = hold['id']
    first_sent = peer.get('first_sent')
    bit = 1 if self.direction == 'left' else 2
    if (not submitted or not getattr(meta, 'indicatorIsolationMask', 0) & bit or
        self.hold_id != hold['id'] or not fresh(peer.get('stamp'), now, .2) or
        peer.get('state') != 'ready' or peer.get('accepted_id') != self.hold_id or
        not fresh(first_sent, now, 30.) or first_sent < self.request / 1e9):
      return {}
    # Once lit, dark half-cycles keep their exact-ID ACK. A new attempt starts dark.
    self.lit |= cs.blinkerLamp == bit
    if self.lit:
      return {'city_lane_signal': {'request': self.request, 'direction': self.direction, 'id': self.hold_id}}
    return {}


class ObservationFeedback:
  def __init__(self):
    self.ident = None
    self.tap = None
    self.value = {}
    self.seen = None

  def prepare(self, now, hold, meta, cs):
    self.prepare_tap(now, hold if hold and hold['source'] == 'observation' else None,
                     getattr(meta, 'observedIndicatorMonoTime', 0)/1e9, cs)

  def prepare_tap(self, now, hold, request_time, cs):
    ident = hold['id'] if hold else None
    if ident != self.ident:
      self.ident, self.tap, self.value, self.seen = ident, None, {}, None
      if ident and not cs.blinkerLever and not cs.leftBlinker and not cs.rightBlinker:
        direction = {'left':1, 'right':2}[hold['direction']]
        counts = [getattr(cs, 'leftBlinkerStalkCount', None), getattr(cs, 'rightBlinkerStalkCount', None)]
        if all(type(x) is int and 0 <= x < 256 for x in counts):
          self.tap = {'id':ident, 'direction':direction, 'request':request_time,
                      'start':now, 'counts':counts}

  def sent(self, now, peer, ok):
    # Published only after successful local socket submission. Never extend the
    # initial 0.6 s window, including reconnects or a queued receiver command.
    healthy = fresh(peer.get('stamp'), now, .35) and peer.get('state') in ('ready', 'sending', 'waiting', 'waiting_previous_signal')
    self.value = {'stamp':now, 'tap':self.tap} if ok and healthy and self.tap and 0 <= now-self.tap['start'] < .6 else {}
    return self.value.get('tap')

  def activation(self, now, hold, cs, peer, acknowledged, activated_id, ok):
    if not hold or hold['source'] != 'observation':
      self.seen = None
      return activated_id
    healthy = ok and fresh(peer.get('stamp'), now, .35) and peer.get('state') in ('ready', 'sending', 'waiting', 'waiting_previous_signal')
    opposite = cs.rightBlinker if hold['direction'] == 'left' else cs.leftBlinker
    lamp = cs.leftBlinker if hold['direction'] == 'left' else cs.rightBlinker
    if not healthy or opposite or self.ident != hold['id']:
      self.seen = None
      return None
    if lamp:
      self.seen = now
    # Lamp feedback may precede the receiver's completed-send ACK. Remember it
    # briefly, but never enable the physical hold before that exact-ID ACK.
    if acknowledged and (activated_id == hold['id'] or self.seen is not None and 0 <= now-self.seen < .75):
      return hold['id']
    return None
