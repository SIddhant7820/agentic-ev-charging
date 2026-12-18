import math
from dataclasses import dataclass
from typing import Optional

from evcharge.optimization.power_allocator import allocate


@dataclass
class Session:
    remaining_kwh: float
    max_kw: float
    dwell_left: Optional[float] = None   # steps until the driver leaves (set by the scheduling step)


class Station:
    """One charging station with slots, a queue, and an optional shared power limit."""

    def __init__(self, station_id, x, y, slots, power_kw, dt_hours,
                 power_limit_kw=None, policy="energy"):
        self.id = station_id
        self.x, self.y = x, y
        self.slots = slots
        self.power_kw = power_kw              # max rate of one charger
        self.dt = dt_hours
        self.power_limit_kw = power_limit_kw  # None = no cap
        self.policy = policy
        self.price = 1.0
        self.active = []
        self.queue = []
        self.last_power_kw = 0.0

    def reset(self):
        self.active, self.queue = [], []
        self.price = 1.0
        self.last_power_kw = 0.0

    def duration_steps(self, energy_kwh):
        return max(1, math.ceil(energy_kwh / (self.power_kw * self.dt)))

    def distance_to(self, x, y):
        return math.hypot(self.x - x, self.y - y)

    def _nominal_rate(self):
        if self.power_limit_kw is None:
            return self.power_kw
        return min(self.power_kw, self.power_limit_kw / self.slots)

    def est_wait_steps(self):
        if len(self.active) < self.slots and not self.queue:
            return 0.0
        per_step = max(self._nominal_rate() * self.dt, 1e-6)
        rem = [s.remaining_kwh for s in self.active]
        soonest = min(rem) / per_step if rem else 0.0
        mean_active = (sum(rem) / len(rem)) / per_step if rem else 1.0
        return soonest + len(self.queue) * mean_active / self.slots

    def add_ev(self, energy_kwh, max_kw=None, dwell_steps=None):
        s = Session(float(energy_kwh), float(max_kw or self.power_kw), dwell_steps)
        if len(self.active) < self.slots:
            self.active.append(s)
        else:
            self.queue.append(s)

    def _weights(self):
        if self.policy == "equal":
            return [1.0] * len(self.active)
        if self.policy == "urgency":
            return [s.remaining_kwh / max(s.dwell_left, 1.0) if s.dwell_left is not None
                    else s.remaining_kwh for s in self.active]
        return [s.remaining_kwh for s in self.active]   # "energy"

    def tick(self):
        """Advance one time step: share power, deliver energy, admit queued EVs."""
        delivered = 0.0
        if self.active:
            max_kw = [min(s.max_kw, self.power_kw) for s in self.active]
            limit = self.power_limit_kw if self.power_limit_kw is not None else sum(max_kw)
            alloc = allocate(limit, max_kw, self._weights())
            for s, p in zip(self.active, alloc):
                e = min(s.remaining_kwh, p * self.dt)
                s.remaining_kwh -= e
                delivered += e
                if s.dwell_left is not None:
                    s.dwell_left -= 1
        self.last_power_kw = delivered / self.dt
        self.active = [s for s in self.active if s.remaining_kwh > 1e-6]
        while self.queue and len(self.active) < self.slots:
            self.active.append(self.queue.pop(0))
        return delivered

    @property
    def occupancy(self):
        return len(self.active) / self.slots
