import argparse

import numpy as np
import pandas as pd
from stable_baselines3 import TD3

from evcharge.rl.train_bias_agent import make_env
from evcharge.evaluation.metrics import run_episode

SHOW = ["avg_wait_min", "abandon_rate", "load_imbalance", "avg_queue", "profit"]


def collect(env, policy, seeds):
    return pd.DataFrame([run_episode(env, policy, s) for s in seeds])


def compare(name="td3_bias", n_seeds=20):
    model = TD3.load(f"models/{name}")
    seeds = list(range(100, 100 + n_seeds))     # test days, never used for training
    zero = lambda obs: np.zeros(5, dtype=np.float32)
    agent = lambda obs: model.predict(obs, deterministic=True)[0]
    dfs = {
        "free_choice": collect(make_env(ranker="none", nudge_mode="default"), zero, seeds),
        "random_default": collect(make_env(ranker="random", nudge_mode="default"), zero, seeds),
        "least_wait_default": collect(make_env(ranker="least_wait", nudge_mode="default"), zero, seeds),
        "td3_bias": collect(make_env(ranker="least_wait", nudge_mode="default"), agent, seeds),
    }
    table = pd.DataFrame({
        k: [f"{d[m].mean():.3f}+-{d[m].std(ddof=1) / np.sqrt(len(d)):.3f}" for m in SHOW]
        for k, d in dfs.items()}, index=SHOW)
    diff = dfs["td3_bias"][SHOW] - dfs["least_wait_default"][SHOW]
    paired = pd.DataFrame({
        "mean_diff": diff.mean(),
        "std_err": diff.std(ddof=1) / np.sqrt(len(diff))})
    return table, paired, dfs


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="td3_bias")
    a = p.parse_args()
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", None)
    table, paired, dfs = compare(a.name)
    print(table)
    print("\nPaired difference, agent minus least_wait_default (same 20 days):")
    print(paired.round(4))
    table.to_csv(f"results/rl_bias_{a.name}.csv")
    paired.to_csv(f"results/rl_bias_{a.name}_paired.csv")
