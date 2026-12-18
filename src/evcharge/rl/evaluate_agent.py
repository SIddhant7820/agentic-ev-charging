import argparse

import pandas as pd
from stable_baselines3 import TD3

from evcharge.rl.train_price_agent import make_env
from evcharge.baselines.fixed_fee import make_fixed_fee_policy
from evcharge.baselines.greedy import make_greedy_policy, make_random_policy
from evcharge.evaluation.metrics import evaluate


def compare(name="td3_price", use_nudges=False, n_seeds=10):
    env = make_env(use_nudges)
    model = TD3.load(f"models/{name}")
    seeds = list(range(100, 100 + n_seeds))   # same test days as the baselines
    policies = {
        "random": make_random_policy(env),
        "fixed_fee": make_fixed_fee_policy(env, fee=1.0),
        "greedy_load": make_greedy_policy(env),
        "td3_agent": lambda obs: model.predict(obs, deterministic=True)[0],
    }
    rows = {k: evaluate(env, p, seeds) for k, p in policies.items()}
    return pd.DataFrame(rows).T.round(3)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--nudges", action="store_true")
    p.add_argument("--name", default="td3_price")
    a = p.parse_args()
    df = compare(a.name, a.nudges)
    print(df)
    df.to_csv(f"results/rl_vs_baselines_{a.name}.csv")
