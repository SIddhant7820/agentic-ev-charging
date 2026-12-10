# creates cars that arrive randomly more arrivals in 
# morning and evening with battery level and location

import math
from dataclasses import dataclass
import numpy as np


@dataclass
class EV:
    x: float
    y: float
    soc: float
    energy_kwh: float


class EVGenerator:
    """Poisson EV arrivals with a daily demand pattern."""

    def __init__(self, cfg, rng):
        self.cfg = cfg
        self.rng = rng
        self.area_km = cfg.get("area_km", 20.0)
        self.target_soc = cfg.get("target_soc", 0.8)

    def arrival_rate(self, step):
        base = self.cfg["arrival_rate_per_step"]
        T = self.cfg["episode_steps"]
        pattern = 1.0 + 0.6 * math.sin(2 * math.pi * (step / T) * 2 - math.pi / 2)
        return max(0.1, base * pattern)

    def generate(self, step):
        n = self.rng.poisson(self.arrival_rate(step))
        evs = []
        for _ in range(n):
            soc = float(np.clip(self.rng.beta(2.0, 4.0), 0.05, 0.7))
            need = max(1.0, self.cfg["battery_kwh"] * (self.target_soc - soc))
            evs.append(EV(
                x=float(self.rng.uniform(0, self.area_km)),
                y=float(self.rng.uniform(0, self.area_km)),
                soc=soc,
                energy_kwh=need,
            ))
        return evs
