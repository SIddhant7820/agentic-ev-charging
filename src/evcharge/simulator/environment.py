import numpy as np
import yaml
import gymnasium as gym
from gymnasium import spaces

from evcharge.simulator.ev_generator import EVGenerator
from evcharge.simulator.station import Station


def load_config(path="configs/sim_config.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


class ChargingEnv(gym.Env):
    """Agent sets one price per station each step. EVs choose a station or abandon.

    NOTE: the choice rule below is a placeholder logit. It will be replaced by
    user_model.choice_model once the synthetic survey is built.
    """

    def __init__(self, cfg=None, config_path="configs/sim_config.yaml"):
        super().__init__()
        self.cfg = cfg or load_config(config_path)
        self.n = self.cfg["n_stations"]
        self.T = self.cfg["episode_steps"]
        self.dt = 24.0 / self.T
        self.pmin, self.pmax = self.cfg["price_min"], self.cfg["price_max"]
        self.seed_value = self.cfg.get("seed", 0)

        self.action_space = spaces.Box(-1.0, 1.0, shape=(self.n,), dtype=np.float32)
        self.observation_space = spaces.Box(
            -np.inf, np.inf, shape=(2 + 3 * self.n,), dtype=np.float32)

        self.rng = np.random.default_rng(self.seed_value)
        self._build_stations()
        self.gen = EVGenerator(self.cfg, self.rng)
        self.t = 0

    def _build_stations(self):
        area = self.cfg.get("area_km", 20.0)
        pos = self.rng.uniform(0.15 * area, 0.85 * area, size=(self.n, 2))
        self.stations = [
            Station(i, pos[i, 0], pos[i, 1], self.cfg["slots_per_station"],
                    self.cfg["station_power_kw"], self.dt)
            for i in range(self.n)
        ]

    def electricity_price(self, step):
        frac = (step % self.T) / self.T
        peak = (0.30 < frac < 0.50) or (0.70 < frac < 0.90)
        return 1.0 if peak else 0.6

    def _obs(self):
        feats = [self.t / self.T, self.electricity_price(self.t)]
        for s in self.stations:
            feats += [s.occupancy, len(s.queue) / 10.0,
                      (s.price - self.pmin) / (self.pmax - self.pmin)]
        return np.array(feats, dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
            self.gen.rng = self.rng
        self.t = 0
        for s in self.stations:
            s.reset()
        return self._obs(), {}

    def _choose(self, ev):
        utils = []
        for s in self.stations:
            u = (-1.2 * s.price
                 - 0.15 * s.distance_to(ev.x, ev.y)
                 - 0.10 * s.est_wait_steps() * self.dt * 60 / 15)
            utils.append(u)
        utils.append(-3.0)
        utils = np.array(utils)
        p = np.exp(utils - utils.max())
        p /= p.sum()
        k = int(self.rng.choice(len(p), p=p))
        return None if k == self.n else k

    def step(self, action):
        prices = self.pmin + (np.clip(action, -1, 1) + 1) / 2 * (self.pmax - self.pmin)
        for s, p in zip(self.stations, prices):
            s.price = float(p)

        evs = self.gen.generate(self.t)
        revenue = cost = 0.0
        served = abandoned = 0
        pe = self.electricity_price(self.t)
        for ev in evs:
            k = self._choose(ev)
            if k is None:
                abandoned += 1
                continue
            st = self.stations[k]
            revenue += st.price * ev.energy_kwh
            cost += pe * ev.energy_kwh
            st.add_ev(ev.energy_kwh)
            served += 1

        for s in self.stations:
            s.tick()

        self.t += 1
        reward = revenue - cost
        terminated = self.t >= self.T
        info = {"revenue": revenue, "cost": cost, "served": served,
                "abandoned": abandoned,
                "loads": [s.occupancy for s in self.stations]}
        return self._obs(), reward, terminated, False, info
