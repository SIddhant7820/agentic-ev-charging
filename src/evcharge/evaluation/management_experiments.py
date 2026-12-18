import copy

import numpy as np
import pandas as pd

from evcharge.simulator.environment import load_config
from evcharge.simulator.management_env import ManagementEnv
from evcharge.user_model.choice_model import load_choice_model
from evcharge.evaluation.metrics import run_episode

SETTINGS = [
    ("free_choice",        "none",       "default"),
    ("random_default",     "random",     "default"),
    ("nearest_info",       "nearest",    "info"),
    ("nearest_default",    "nearest",    "default"),
    ("least_wait_info",    "least_wait", "info"),
    ("least_wait_default", "least_wait", "default"),
]
SHOW = ["avg_wait_min", "p95_wait_min", "abandon_rate", "renege_rate",
        "load_imbalance", "avg_queue", "profit", "avg_station_kw", "cap_violation_steps"]


def run(n_seeds=20, tod=True, arrival_rate=None):
    model = load_choice_model()
    seeds = list(range(100, 100 + n_seeds))
    means, ses = {}, {}
    for label, ranker, nudge in SETTINGS:
        cfg = copy.deepcopy(load_config())
        cfg["tariff"]["tod_enabled"] = tod
        if arrival_rate is not None:
            cfg["arrival_rate_per_step"] = arrival_rate
        env = ManagementEnv(cfg=cfg, choice_model=model, ranker=ranker, nudge_mode=nudge)
        zero = lambda obs, n=env.n: np.zeros(n, dtype=np.float32)
        df = pd.DataFrame([run_episode(env, zero, s) for s in seeds])
        means[label] = df.mean()
        ses[label] = df.std(ddof=1) / np.sqrt(len(df))
    return pd.DataFrame(means).T, pd.DataFrame(ses).T


def show(mean, se):
    out = pd.DataFrame(index=mean.index)
    for c in SHOW:
        out[c] = [f"{m:.3f}+-{s:.3f}" if abs(m) < 10 else f"{m:.1f}+-{s:.1f}"
                  for m, s in zip(mean[c], se[c])]
    return out


if __name__ == "__main__":
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", None)
    for tod, name in [(True, "tod"), (False, "flat")]:
        mean, se = run(tod=tod)
        print(f"\nTariff scenario: {name} (mean +- standard error over 20 days)")
        print(show(mean, se).T)
        mean.to_csv(f"results/management_baselines_{name}.csv")
        se.to_csv(f"results/management_baselines_{name}_se.csv")
