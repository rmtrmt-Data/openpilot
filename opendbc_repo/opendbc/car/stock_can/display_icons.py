"""Read per-zone stock display objects using DBC enum labels and metric distances."""

from opendbc.can.dbc import DBC
from opendbc.car.hyundai.canfd_signals import fresh_values
from opendbc.car.stock_can.profiles import DisplayIconProfile


SHAPES = {"BOX": "unknown", "CAR": "car", "TRUCK": "truck", "PERSON": "person",
          "BICYCLE": "bicycle", "MOTORCYCLE": "motorcycle", "CONE": "cone"}


class StockDisplayIcons:
  def __init__(self, profile: DisplayIconProfile, dbc: DBC, definitions: dict[str, dict[int, str]]):
    self.message = dbc.name_to_msg[profile.message]
    self.max_age_ns = profile.max_age_ns
    self.slots = []
    overrides = dict(profile.kind_overrides)
    for zone, tag, longitudinal, lateral in profile.slots:
      # DBC enum labels include the colour, e.g. WHITE_CAR. HIDDEN has no shape.
      kinds = {code: overrides.get(label, SHAPES.get(label.rsplit("_", 1)[-1])) for code, label in definitions[tag].items()}
      self.slots.append((zone, tag, longitudinal, lateral, kinds))
    self.last_payload = None
    self.icons = None

  def publish(self, state, parser, now_ns: int) -> None:
    message = self.message
    values = fresh_values(parser, message.name, message.address, message.size, now_ns, self.max_age_ns)
    if values is None:
      return

    stamp = max(parser.ts_nanos[message.name].values())
    state.stockDisplayIconMonoTime = stamp
    state.stockDisplayIconAgeMs = (now_ns - stamp) // 1_000_000
    payload = parser.dat[message.address]
    if payload != self.last_payload:
      rows = []
      for zone, tag, distance, lateral, kinds in self.slots:
        code = int(values[tag])
        kind = kinds.get(code)
        if kind is not None:
          rows.append({"zone": zone, "code": code, "kind": kind,
                       "forwardDm": round(values[distance] * 10), "lateralDm": round(values[lateral] * 10)})
      self.last_payload = payload
      self.icons = None
      if rows:
        state.stockDisplayIcons = rows
        # CarState is rebuilt every tick, including between stock frames.
        self.icons = state.as_reader().stockDisplayIcons
    elif self.icons is not None:
      state.stockDisplayIcons = self.icons
