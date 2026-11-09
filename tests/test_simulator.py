import numpy as np
from evcharge.simulator.environment import ChargingEnv


def test_episode_runs():
    env = ChargingEnv()
    obs, _ = env.reset(seed=0)
    total = 0.0
    done = False
    while not done:
        obs, r, done, _, info = env.step(env.action_space.sample())
        total += r
    assert env.t == env.T
    assert np.isfinite(total)
