import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from stable_baselines3 import TD3

from evcharge.rl.train_bias_agent import make_env
from evcharge.evaluation.metrics import run_episode

SHOW = ["avg_wait_min", "abandon_rate", "load_imbalance", "avg_queue", "profit"]


def collect(env, policy, seeds):
    return pd.DataFrame([run_episode(env, policy, s) for s in seeds])


def bias_scale_of(name):
    p = Path(f"models/{name}.json")
    return json.loads(p.read_text())["bias_scale"] if p.exists() else 20.0   # first run used 20


def compare(names, n_seeds=20):
    seeds = list(range(100, 100 + n_seeds))     # test days, never used for training
    zero = lambda obs: np.zeros(5, dtype=np.float32)
    dfs = {
        "free_choice": collect(make_env(ranker="none", nudge_mode="default"), zero, seeds),
        "random_default": collect(make_env(ranker="random", nudge_mode="default"), zero, seeds),
        "least_wait_default": collect(make_env(ranker="least_wait", nudge_mode="default"), zero, seeds),
    }
    paired = {}
    for name in names:
        model = TD3.load(f"models/{name}")
        env = make_env(bias_scale_of(name), ranker="least_wait", nudge_mode="default")
        agent = lambda obs, m=model: m.predict(obs, deterministic=True)[0]
        dfs[name] = collect(env, agent, seeds)
        diff = dfs[name][SHOW] - dfs["least_wait_default"][SHOW]
        paired[name] = pd.DataFrame({
            "mean_diff": diff.mean(), "std_err": diff.std(ddof=1) / np.sqrt(len(diff))})
    table = pd.DataFrame({
        k: [f"{d[m].mean():.3f}+-{d[m].std(ddof=1) / np.sqrt(len(d)):.3f}" for m in SHOW]
        for k, d in dfs.items()}, index=SHOW)
    return table, paired


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--names", nargs="+", default=["td3_bias"])
    a = p.parse_args()
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", None)
    table, paired = compare(a.names)
    print(table)
    for name, df in paired.items():
        print(f"\nPaired difference, {name} minus least_wait_default (same 20 days):")
        print(df.round(4))
        df.to_csv(f"results/rl_paired_{name}.csv")
    table.to_csv("results/rl_bias_table_" + "_".join(a.names) + ".csv")
