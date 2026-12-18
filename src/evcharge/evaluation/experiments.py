import copy
import time

import pandas as pd

from evcharge.simulator.environment import ChargingEnv, load_config
from evcharge.baselines.fixed_fee import make_fixed_fee_policy
from evcharge.baselines.greedy import make_greedy_policy, make_random_policy
from evcharge.evaluation.metrics import evaluate


def run_baselines(n_seeds=10):
    env = ChargingEnv()
    print("Driver model:", "trained random forest" if env.choice_model else "placeholder rule")
    seeds = list(range(100, 100 + n_seeds))
    policies = {
        "random": make_random_policy(env),
        "fixed_fee": make_fixed_fee_policy(env, fee=1.0),
        "greedy_load": make_greedy_policy(env),
    }
    start = time.time()
    rows = {name: evaluate(env, pol, seeds) for name, pol in policies.items()}
    per_episode = (time.time() - start) / (len(policies) * n_seeds)
    print(f"Average time per simulated day: {per_episode:.2f} s")
    return pd.DataFrame(rows).T.round(3)


def run_power_cap_comparison(n_seeds=5):
    """Same pricing policy, different station power caps."""
    seeds = list(range(100, 100 + n_seeds))
    rows = {}
    for label, limit in [("no_cap", None), ("cap_120kw", 120), ("cap_80kw", 80)]:
        cfg = copy.deepcopy(load_config())
        cfg["station_power_limit_kw"] = limit
        env = ChargingEnv(cfg=cfg)
        rows[label] = evaluate(env, make_fixed_fee_policy(env, fee=1.0), seeds)
    return pd.DataFrame(rows).T.round(3)


if __name__ == "__main__":
    df = run_baselines()
    print(df)
    df.to_csv("results/baselines.csv")
    cmp = run_power_cap_comparison()
    print(cmp)
    cmp.to_csv("results/power_cap_comparison.csv")
