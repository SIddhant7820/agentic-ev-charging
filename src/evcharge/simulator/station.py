import math


class Station:
    def __init__(self, station_id, x, y, slots, power_kw, dt_hours):
        self.id = station_id
        self.x, self.y = x, y
        self.slots = slots
        self.power_kw = power_kw
        self.dt = dt_hours
        self.price = 1.0
        
        self.active = []
        self.queue = []

    def reset(self):
        self.active, self.queue = [], []
        self.price = 1.0

    def duration_steps(self, energy_kwh):
        return max(1, math.ceil(energy_kwh / (self.power_kw * self.dt)))

    def distance_to(self, x, y):
        return math.hypot(self.x - x, self.y - y)

    def est_wait_steps(self):
        if len(self.active) < self.slots and not self.queue:
            return 0.0
        mean_active = sum(self.active) / len(self.active) if self.active else 1.0
        return min(self.active, default=0) + len(self.queue) * mean_active / self.slots

    def add_ev(self, energy_kwh):
        steps = self.duration_steps(energy_kwh)
        if len(self.active) < self.slots:
            self.active.append(steps)
        else:
            self.queue.append(steps)

    def tick(self):
        self.active = [r - 1 for r in self.active if r - 1 > 0]
        while self.queue and len(self.active) < self.slots:
            self.active.append(self.queue.pop(0))

    @property
    def occupancy(self):
        return len(self.active) / self.slots
