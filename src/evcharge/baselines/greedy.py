import numpy as np
from evcharge.baselines.fixed_fee import _to_action, full_action


def make_greedy_policy(env, markup=0.6, load_gain=0.8, queue_gain=0.05):
    """Simple heuristic: busy stations get pricier, quiet stations get cheaper."""
    def policy(obs):
        pe = env.electricity_price(env.t)
        price = np.array([
            pe + markup + load_gain * (s.occupancy - 0.5) + queue_gain * len(s.queue)
            for s in env.stations
        ])
        return full_action(env, _to_action(env, price))
    return policy


def make_random_policy(env):
    def policy(obs):
        return env.action_space.sample()
    return policy
