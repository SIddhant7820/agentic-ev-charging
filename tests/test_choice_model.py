import numpy as np

from evcharge.simulator.environment import ChargingEnv, load_config
from evcharge.user_model.synthetic_survey import generate_survey
from evcharge.user_model.choice_model import train


def test_survey_respects_constraints():
    df, (g_dec, g_def) = generate_survey(n=500, seed=1)
    assert (df["d1"] <= df["d2"]).all() and (df["d1"] <= df["d3"]).all()
    assert (df["p2"] <= df["p1"]).all() and (df["p2"] <= df["p3"]).all()
    assert (df["a1"] <= df["a3"]).all() and (df["a2"] <= df["a3"]).all()
    assert (df[["def1", "def2", "def3"]].sum(axis=1) <= 1).all()
    for k in "123":
        assert (df[f"def{k}"] <= df[f"dec{k}"]).all()
    assert g_dec > 0 and g_def > 0


def test_env_with_model_and_nudges():
    model = train(n_samples=2000, n_trees=20, save=False)
    cfg = load_config()
    cfg["use_nudges"] = True
    env = ChargingEnv(cfg=cfg, choice_model=model)
    env.reset(seed=0)
    done = False
    total = 0.0
    while not done:
        _, r, done, _, _ = env.step(env.action_space.sample())
        total += r
    assert env.action_space.shape == (2 * env.n,)
    assert np.isfinite(total)
