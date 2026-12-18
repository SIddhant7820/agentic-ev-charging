import argparse
from pathlib import Path

import numpy as np
import gymnasium as gym
from stable_baselines3 import TD3
from stable_baselines3.common.noise import NormalActionNoise

from evcharge.simulator.environment import ChargingEnv, load_config


class ScaledReward(gym.RewardWrapper):
    """Scale rewards so the networks see values near 1 instead of ~50."""

    def __init__(self, env, scale=0.01):
        super().__init__(env)
        self.scale = scale

    def reward(self, reward):
        return reward * self.scale


def make_env(use_nudges=False):
    cfg = load_config()
    cfg["use_nudges"] = use_nudges
    return ChargingEnv(cfg=cfg)


def train(timesteps=30000, use_nudges=False, name="td3_price"):
    env = ScaledReward(make_env(use_nudges))
    n = env.action_space.shape[0]
    noise = NormalActionNoise(mean=np.zeros(n), sigma=0.3 * np.ones(n))
    model = TD3(
        "MlpPolicy", env, action_noise=noise, gamma=0.99, batch_size=128,
        learning_starts=1000, seed=0, verbose=1,
    )
    model.learn(total_timesteps=timesteps)
    Path("models").mkdir(exist_ok=True)
    model.save(f"models/{name}")
    print(f"Saved models/{name}.zip")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=30000)
    p.add_argument("--nudges", action="store_true")
    p.add_argument("--name", default="td3_price")
    a = p.parse_args()
    train(a.steps, a.nudges, a.name)
