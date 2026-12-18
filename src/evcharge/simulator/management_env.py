import numpy as np
from gymnasium import spaces

from evcharge.simulator.environment import ChargingEnv
from evcharge.simulator.tariff import Tariff
from evcharge.optimization.feasibility import make_option
from evcharge.optimization.deterministic_ranker import rank


class ManagementEnv(ChargingEnv):
    """Station management simulator for the Indian-tariff design.

    - Prices are fixed inputs: time-of-day energy tariff + a fixed service fee per station.
    - The agent action is one bias per station in [-1, 1] that promotes or demotes that
      station in the recommender's ranking. All zeros = plain deterministic recommender.
    - Each EV is shown three options (nearest, cheapest, most free slots). The recommender
      highlights one of them with a nudge. The driver still chooses with the choice model.
    - Station margin = service fee x energy actually delivered.
    - Reward = margin - waiting cost - cost of drivers lost (never joined, or gave up waiting).
    """

    def __init__(self, cfg=None, config_path="configs/sim_config.yaml",
                 choice_model="auto", ranker=None, nudge_mode=None):
        super().__init__(cfg=cfg, config_path=config_path, choice_model=choice_model)
        if self.choice_model is None:
            raise RuntimeError("No choice model found. Run: python -m evcharge.user_model.choice_model")
        c = self.cfg
        self.tariff = Tariff(c)
        fees = c.get("station_fees_inr_per_kwh")
        if not fees or len(fees) != self.n:
            fees = [self.tariff.service_fee] * self.n
        self.fees = [float(f) for f in fees]
        if max(self.fees) > self.tariff.cap:
            raise ValueError("a station service fee exceeds the configured cap")
        self.ranker = ranker or c.get("ranker", "least_wait")
        self.nudge_mode = nudge_mode or c.get("nudge_mode", "default")
        self.bias_scale = float(c.get("bias_scale_min", 20.0))
        self.price_ref = float(c.get("choice_price_ref_inr", 12.5))
        self.price_ref_model = float(c.get("choice_price_ref_model", 1.3))
        self.w_wait = float(c.get("wait_cost_inr_per_ev_min", 2.0))
        self.w_abandon = float(c.get("abandon_cost_inr", 100.0))
        mw = c.get("max_wait_min")
        for s in self.stations:
            s.max_wait_steps = None if mw is None else float(mw) / (self.dt * 60.0)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(self.n,), dtype=np.float32)
        self.observation_space = spaces.Box(
            -np.inf, np.inf, shape=(2 + 3 * self.n,), dtype=np.float32)
        self._bias = np.zeros(self.n)
        self._pending = np.zeros(self.n)
        rate = max(self.stations[0]._nominal_rate(), 1e-6)
        self._session_min = 0.6 * c["battery_kwh"] / rate * 60.0   # typical session length

    def _set_prices(self):
        te = self.tariff.energy_tariff(self.t)
        for s, fee in zip(self.stations, self.fees):
            s.price = te + fee

    def _obs(self):
        feats = [self.t / self.T, self.tariff.energy_tariff(self.t) / self.tariff.base]
        for s in self.stations:
            feats += [s.occupancy, len(s.queue) / 10.0, s.price / self.price_ref]
        return np.array(feats, dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed, options=options)
        self._bias = np.zeros(self.n)
        self._pending = np.zeros(self.n)
        self._set_prices()
        return self._obs(), {}

    def _wait_min(self, i):
        s = self.stations[i]
        free = max(0, s.slots - len(s.active))
        extra = max(0.0, self._pending[i] - free) * self._session_min / s.slots
        return s.est_wait_steps() * self.dt * 60.0 + extra

    def _recommend(self, ev, idx, d):
        if self.ranker == "none":
            return None
        stations = sorted(set(int(i) for i in idx))
        if self.ranker == "random":
            best = int(self.rng.choice(stations))
        else:
            opts = [make_option(i, d[i], self._wait_min(i),
                                max(0, self.stations[i].slots - len(self.stations[i].active)),
                                self.stations[i].price) for i in stations]
            bias = {i: float(self._bias[i]) for i in stations}
            best = rank(opts, self.ranker, bias)[0]["station"]
        self._pending[best] += 1     # assume the driver follows, so the next EV sees a busier station
        return best

    def _choice_features(self, ev, free, prices):
        d = np.hypot(self.pos[:, 0] - ev.x, self.pos[:, 1] - ev.y)
        near = np.where(d <= self.radius)[0]
        if len(near) == 0:
            return None
        i1 = near[np.argmin(d[near])]
        i2 = near[np.lexsort((d[near], prices[near]))[0]]
        i3 = near[np.lexsort((d[near], -free[near]))[0]]
        idx = [int(i1), int(i2), int(i3)]
        rec = self._recommend(ev, idx, d)
        dfl, dcl = [0.0] * 3, [0.0] * 3
        if rec is not None:
            first = True
            for k, i in enumerate(idx):
                if i == rec:
                    dcl[k] = 1.0                       # information disclosure
                    if self.nudge_mode == "default" and first:
                        dfl[k] = 1.0                   # default option (at most one)
                        first = False
        pm = [prices[i] / self.price_ref * self.price_ref_model for i in idx]
        x = [ev.soc, *[d[i] for i in idx], *[free[i] for i in idx], *pm, *dfl, *dcl]
        return x, idx

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=np.float32).reshape(-1)[:self.n], -1.0, 1.0)
        self._bias = a * self.bias_scale
        self._pending = np.zeros(self.n)
        self._set_prices()
        te = self.tariff.energy_tariff(self.t)

        evs = self.gen.generate(self.t)
        choices = self._choose_all(evs)
        joined = abandoned = 0
        for ev, k in zip(evs, choices):
            if k is None:
                abandoned += 1
                continue
            self.stations[k].add_ev(ev.energy_kwh)
            joined += 1

        revenue = cost = 0.0
        reneged = 0
        for s in self.stations:
            d = s.tick()                 # energy actually delivered this step
            revenue += s.price * d
            cost += te * d
            reneged += s.reneged_last

        queued_ev_min = sum(len(s.queue) for s in self.stations) * self.dt * 60.0
        margin = revenue - cost
        reward = margin - self.w_wait * queued_ev_min - self.w_abandon * (abandoned + reneged)

        self.t += 1
        terminated = self.t >= self.T
        info = {"revenue": revenue, "cost": cost, "margin": margin,
                "served": joined, "abandoned": abandoned, "reneged": reneged,
                "loads": [s.occupancy for s in self.stations],
                "powers_kw": [s.last_power_kw for s in self.stations]}
        return self._obs(), float(reward), terminated, False, info
