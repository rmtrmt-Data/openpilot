"""Receive-only external cluster inputs. Physical bus numbers are relative to the vehicle Panda."""
import math

from opendbc.can import CANDefine, CANParser
from opendbc.car.hyundai.canfd_signals import fresh_values
from opendbc.car.stock_can.display_icons import StockDisplayIcons


def publish_rear_lamps(state, parser, now):
  turn = fresh_values(parser, "BLINKERS", 0x413, 8, now, 500_000_000)
  stop = fresh_values(parser, "BRAKE_LIGHT_412", 0x412, 8, now, 500_000_000)
  if stop is not None and stop["DISPLAY_STOP_LAMP"] != stop["DISPLAY_STOP_LAMP_CONFIRM"]:
    stop = None
  if turn is not None or stop is not None:
    lamps = state.rearLamps
    lamps.available = True
    lamps.leftTurn = bool(turn and (turn["LEFT_LAMP"] or turn["LEFT_LAMP_ALT"]))
    lamps.rightTurn = bool(turn and (turn["RIGHT_LAMP"] or turn["RIGHT_LAMP_ALT"]))
    lamps.brake = bool(stop and stop["DISPLAY_STOP_LAMP"])


class StockClusterDisplay:
  def __init__(self, profile, dbc_name, panda_offset):
    self.parsers = {}
    self.inputs = {}
    self.icons = self.lamp_parser = None

    def subscribe(bus, name):
      bus += panda_offset
      if bus not in self.parsers:
        self.parsers[bus] = CANParser(dbc_name, [], bus)
      parser = self.parsers[bus]
      parser._add_message(name, math.nan)
      msg = parser.dbc.name_to_msg[name]
      self.inputs[(bus, msg.address)] = msg.size
      return parser

    if profile.display_icons is not None:
      icons = profile.display_icons
      self.icon_parser = subscribe(icons.bus, icons.message)
      self.icons = StockDisplayIcons(icons, self.icon_parser.dbc, CANDefine(dbc_name).dv[icons.message])
    if profile.rear_lamp_bus is not None:
      self.lamp_parser = subscribe(profile.rear_lamp_bus, "BLINKERS")
      subscribe(profile.rear_lamp_bus, "BRAKE_LIGHT_412")

  def publish(self, state, batches, now):
    # Skip unrelated traffic before DBC decoding; preserve receive timestamps and order.
    for stamp, frames in batches:
      selected = {}
      for addr, data, bus in frames:
        if self.inputs.get((bus, addr)) == len(data):
          selected.setdefault(bus, []).append((addr, data, bus))
      for bus, packets in selected.items():
        self.parsers[bus].update([(stamp, packets)])
    if self.icons is not None:
      self.icons.publish(state, self.icon_parser, now)
    if self.lamp_parser is not None:
      publish_rear_lamps(state, self.lamp_parser, now)
