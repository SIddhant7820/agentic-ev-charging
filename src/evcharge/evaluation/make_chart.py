import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

PANELS = [("avg_wait_min", "Average wait (min)"),
          ("abandon_rate", "Abandon rate"),
          ("load_imbalance", "Load imbalance")]


def make(scenario="tod"):
    mean = pd.read_csv(f"results/management_baselines_{scenario}.csv", index_col=0)
    se = pd.read_csv(f"results/management_baselines_{scenario}_se.csv", index_col=0)
    names = list(mean.index)
    colors = ["#1f3a5f" if n == "least_wait_default" else "#b8c2d0" for n in names]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4))
    for ax, (col, title) in zip(axes, PANELS):
        ax.bar(range(len(names)), mean[col], yerr=se[col], color=colors, capsize=3)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, rotation=35, ha="right", fontsize=8)
        ax.set_title(title + " (lower is better)")
    fig.suptitle(f"Recommendation strategies, {scenario} tariff scenario "
                 "(mean +- standard error over 20 simulated days)")
    fig.tight_layout()
    out = f"results/fig_baselines_{scenario}.png"
    fig.savefig(out, dpi=150)
    print("saved", out)


if __name__ == "__main__":
    for sc in (sys.argv[1:] or ["tod", "flat"]):
        make(sc)
