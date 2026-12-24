import argparse
import json
from pathlib import Path

import numpy as np
import torch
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


def make_env(bias_scale=None, **kwargs):
    cfg = load_config()
    if bias_scale is not None:
        cfg["bias_scale_min"] = float(bias_scale)
    return ManagementEnv(cfg=cfg, **kwargs)


def zero_init_actor(model):
    """Make the untrained policy output zero bias, i.e. the plain least-wait recommender."""
    last = [m for m in model.actor.mu if isinstance(m, torch.nn.Linear)][-1]
    torch.nn.init.zeros_(last.weight)
    torch.nn.init.zeros_(last.bias)
    model.actor_target.load_state_dict(model.actor.state_dict())


def train(timesteps=60000, name="td3_res", seed=0, bias_scale=8.0, noise=0.1, zero_init=True):
    env = ScaledReward(make_env(bias_scale))
    n = env.action_space.shape[0]
    action_noise = NormalActionNoise(mean=np.zeros(n), sigma=noise * np.ones(n))
    model = TD3("MlpPolicy", env, action_noise=action_noise, gamma=0.99, batch_size=128,
                learning_starts=1000, seed=seed, verbose=1)
    if zero_init:
        zero_init_actor(model)
    model.learn(total_timesteps=timesteps)
    Path("models").mkdir(exist_ok=True)
    model.save(f"models/{name}")
    Path(f"models/{name}.json").write_text(json.dumps(
        {"bias_scale": bias_scale, "noise": noise, "zero_init": zero_init,
         "steps": timesteps, "seed": seed}))
    print(f"Saved models/{name}.zip")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=60000)
    p.add_argument("--name", default="td3_res")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--bias-scale", type=float, default=8.0)
    p.add_argument("--noise", type=float, default=0.1)
    p.add_argument("--no-zero-init", action="store_true")
    a = p.parse_args()
    train(a.steps, a.name, a.seed, a.bias_scale, a.noise, not a.no_zero_init)
