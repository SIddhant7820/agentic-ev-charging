import argparse
from pathlib import Path

import numpy as np
import gymnasium as gym
from stable_baselines3 import TD3
from stable_baselines3.common.noise import NormalActionNoise

from evcharge.simulator.environment import load_config
from evcharge.simulator.management_env import ManagementEnv


class ScaledReward(gym.RewardWrapper):
    """Scale rewards so the networks see values near 1."""

    def __init__(self, env, scale=0.01):
        super().__init__(env)
        self.scale = scale

    def reward(self, reward):
        return reward * self.scale


def make_env(**kwargs):
    return ManagementEnv(cfg=load_config(), **kwargs)


def train(timesteps=20000, name="td3_bias", seed=0):
    env = ScaledReward(make_env())
    n = env.action_space.shape[0]
    noise = NormalActionNoise(mean=np.zeros(n), sigma=0.2 * np.ones(n))
    model = TD3("MlpPolicy", env, action_noise=noise, gamma=0.99, batch_size=128,
                learning_starts=1000, seed=seed, verbose=1)
    model.learn(total_timesteps=timesteps)
    Path("models").mkdir(exist_ok=True)
    model.save(f"models/{name}")
    print(f"Saved models/{name}.zip")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--name", default="td3_bias")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    train(a.steps, a.name, a.seed)
