import numpy as np
import yaml
import gymnasium as gym
from gymnasium import spaces

from evcharge.simulator.ev_generator import EVGenerator
from evcharge.simulator.station import Station
from evcharge.user_model.choice_model import load_choice_model


def load_config(path="configs/sim_config.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


class ChargingEnv(gym.Env):
    """Agent sets a price per station each step (and optionally a nudge per station).

    Each arriving EV is offered three options (nearest, cheapest, most free slots)
    and chooses using the trained choice model, or abandons.
    choice_model: "auto" loads models/choice_model.joblib if it exists,
    None forces the simple placeholder rule, or pass a ChoiceModel object.
    """

    def __init__(self, cfg=None, config_path="configs/sim_config.yaml", choice_model="auto"):
        super().__init__()
        self.cfg = cfg or load_config(config_path)
        self.n = self.cfg["n_stations"]
        self.T = self.cfg["episode_steps"]
        self.dt = 24.0 / self.T
        self.pmin, self.pmax = self.cfg["price_min"], self.cfg["price_max"]
        self.seed_value = self.cfg.get("seed", 0)
        self.use_nudges = bool(self.cfg.get("use_nudges", False))
        self.radius = float(self.cfg.get("search_radius_km", 10.0))

        act_dim = 2 * self.n if self.use_nudges else self.n
        self.action_space = spaces.Box(-1.0, 1.0, shape=(act_dim,), dtype=np.float32)
        self.observation_space = spaces.Box(
            -np.inf, np.inf, shape=(2 + 3 * self.n,), dtype=np.float32)

        self.rng = np.random.default_rng(self.seed_value)
        self._build_stations()
        self.gen = EVGenerator(self.cfg, self.rng)
        self.choice_model = load_choice_model() if isinstance(choice_model, str) else choice_model
        self.nudge_def = np.zeros(self.n)
        self.nudge_dec = np.zeros(self.n)
        self.t = 0

    def _build_stations(self):
        area = self.cfg.get("area_km", 20.0)
        pos = self.rng.uniform(0.15 * area, 0.85 * area, size=(self.n, 2))
        self.pos = pos
        self.stations = [
            Station(i, pos[i, 0], pos[i, 1], self.cfg["slots_per_station"],
                    self.cfg["station_power_kw"], self.dt,
                    power_limit_kw=self.cfg.get("station_power_limit_kw"),
                    policy=self.cfg.get("power_policy", "energy"))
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
        self.nudge_def = np.zeros(self.n)
        self.nudge_dec = np.zeros(self.n)
        for s in self.stations:
            s.reset()
        return self._obs(), {}

    def _decode_nudges(self, a):
        # Zhang et al. Eq. 8: value in [0,3]; <=1 none, 1-2 info disclosure, >2 default + info
        v = (np.clip(a, -1, 1) + 1) / 2 * 3
        self.nudge_dec = (v > 1).astype(float)
        self.nudge_def = (v > 2).astype(float)

    def _choice_features(self, ev, free, prices):
        d = np.hypot(self.pos[:, 0] - ev.x, self.pos[:, 1] - ev.y)
        near = np.where(d <= self.radius)[0]
        if len(near) == 0:
            return None
        i1 = near[np.argmin(d[near])]
        i2 = near[np.lexsort((d[near], prices[near]))[0]]
        i3 = near[np.lexsort((d[near], -free[near]))[0]]
        idx = [i1, i2, i3]
        dfl = [float(self.nudge_def[i]) for i in idx]
        dcl = [float(self.nudge_dec[i]) for i in idx]
        seen = False
        for k in range(3):          # at most one default option per EV
            if dfl[k]:
                if seen:
                    dfl[k] = 0.0
                seen = True
        x = [ev.soc, *[d[i] for i in idx], *[free[i] for i in idx],
             *[prices[i] for i in idx], *dfl, *dcl]
        return x, idx

    def _choose_placeholder(self, ev):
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

    def _choose_all(self, evs):
        if not evs:
            return []
        if self.choice_model is None:
            return [self._choose_placeholder(ev) for ev in evs]
        prices = np.array([s.price for s in self.stations])
        free = np.array([max(0, s.slots - len(s.active)) for s in self.stations], dtype=float)
        out = [None] * len(evs)
        rows, X, opts = [], [], []
        for j, ev in enumerate(evs):
            r = self._choice_features(ev, free, prices)
            if r is None:
                continue            # no station within range: EV does not charge
            rows.append(j)
            X.append(r[0])
            opts.append(r[1])
        if rows:
            P = self.choice_model.predict_proba(np.array(X))
            for j, p, idx in zip(rows, P, opts):
                p = p / p.sum()
                k = int(self.rng.choice(4, p=p))
                out[j] = None if k == 3 else int(idx[k])
        return out

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        prices = self.pmin + (np.clip(action[:self.n], -1, 1) + 1) / 2 * (self.pmax - self.pmin)
        for s, p in zip(self.stations, prices):
            s.price = float(p)
        if self.use_nudges:
            self._decode_nudges(action[self.n:2 * self.n])

        evs = self.gen.generate(self.t)
        choices = self._choose_all(evs)

        revenue = cost = 0.0
        served = abandoned = 0
        pe = self.electricity_price(self.t)
        for ev, k in zip(evs, choices):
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
                "loads": [s.occupancy for s in self.stations],
                "powers_kw": [s.last_power_kw for s in self.stations]}
        return self._obs(), reward, terminated, False, info

