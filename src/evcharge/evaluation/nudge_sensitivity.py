"""How much does the recommender's gain depend on the assumed default-option effect?"""
import functools

import pandas as pd

from evcharge.user_model import synthetic_survey as survey
from evcharge.user_model.choice_model import train
from evcharge.evaluation import management_experiments as me

TARGETS = [1.2542, 1.5, 1.75, 2.0562]   # 1.2542 = same as information only
KEEP = {"free_choice", "least_wait_default"}


def main():
    original = survey.calibrate_nudge_effects
    me.SETTINGS = [s for s in me.SETTINGS if s[0] in KEEP]
    rows = []
    for target in TARGETS:
        survey.calibrate_nudge_effects = functools.partial(original, target_both=target)
        model = train(save=False)          # your saved model is not overwritten
        me.load_choice_model = lambda m=model: m
        mean, se = me.run(n_seeds=20, tod=True)
        free, ours = mean.loc["free_choice"], mean.loc["least_wait_default"]
        rows.append({
            "nudge_target": target,
            "free_wait_min": free["avg_wait_min"],
            "ours_wait_min": ours["avg_wait_min"],
            "wait_reduction_pct": 100 * (1 - ours["avg_wait_min"] / free["avg_wait_min"]),
            "free_abandon": free["abandon_rate"],
            "ours_abandon": ours["abandon_rate"],
        })
        print(f"finished target x{target}", flush=True)
    survey.calibrate_nudge_effects = original
    df = pd.DataFrame(rows).round(3)
    print(df.to_string(index=False))
    df.to_csv("results/nudge_sensitivity.csv", index=False)


if __name__ == "__main__":
    main()
