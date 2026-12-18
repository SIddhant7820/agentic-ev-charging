import copy

import numpy as np
import pytest

from evcharge.simulator.environment import load_config
from evcharge.simulator.management_env import ManagementEnv
from evcharge.optimization.feasibility import feasible_options, make_option
from evcharge.optimization.deterministic_ranker import rank
from evcharge.user_model.choice_model import train
from evcharge.evaluation.metrics import run_episode


@pytest.fixture(scope="module")
def model():
    return train(n_samples=2000, n_trees=20, save=False)


def test_ranker_modes():
    near = make_option(0, 1.0, 40.0, 0, 10.0)
    far = make_option(1, 5.0, 0.0, 3, 10.0)
    assert rank([near, far], "nearest")[0]["station"] == 0
    assert rank([near, far], "least_wait")[0]["station"] == 1


def test_bias_can_flip_ranking():
    a = make_option(0, 1.0, 5.0, 1, 10.0)
    b = make_option(1, 1.0, 10.0, 1, 10.0)
    assert rank([a, b], "least_wait")[0]["station"] == 0
    assert rank([a, b], "least_wait", bias={1: 20.0})[0]["station"] == 1


def test_feasible_options(model):
    env = ManagementEnv(choice_model=model)
    env.reset(seed=0)
    opts = feasible_options(env, 10.0, 10.0, radius_km=100.0)
    assert len(opts) == env.n
    assert all(o["wait_min"] >= 0 for o in opts)


@pytest.mark.parametrize("ranker", ["none", "random", "nearest", "least_wait"])
def test_episode_runs_and_respects_cap(model, ranker):
    env = ManagementEnv(choice_model=model, ranker=ranker)
    assert env.action_space.shape == (env.n,)
    m = run_episode(env, lambda obs: np.zeros(env.n, dtype=np.float32), seed=0)
    assert np.isfinite(m["profit"])
    assert m["cap_violation_steps"] == 0
    assert m["avg_wait_min"] >= 0


def test_fee_above_cap_rejected(model):
    cfg = copy.deepcopy(load_config())
    cfg["station_fees_inr_per_kwh"] = [cfg["tariff"]["service_fee_cap_inr_per_kwh"] + 1] * cfg["n_stations"]
    with pytest.raises(ValueError):
        ManagementEnv(cfg=cfg, choice_model=model)


def test_prices_ignore_agent_action(model):
    env = ManagementEnv(choice_model=model)
    env.reset(seed=0)
    env.step(np.ones(env.n, dtype=np.float32))
    a = [s.price for s in env.stations]
    env.reset(seed=0)
    env.step(-np.ones(env.n, dtype=np.float32))
    b = [s.price for s in env.stations]
    assert a == b
