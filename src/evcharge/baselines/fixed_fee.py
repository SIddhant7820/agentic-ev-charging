import numpy as np


def _to_action(env, price):
    p = np.clip(price, env.pmin, env.pmax)
    return (2 * (p - env.pmin) / (env.pmax - env.pmin) - 1).astype(np.float32)


def full_action(env, price_action):
    """Pad a price-only action with zero nudges when the env expects nudge actions too."""
    if env.use_nudges:
        return np.concatenate([price_action, np.full(env.n, -1.0, dtype=np.float32)])
    return price_action


def make_fixed_fee_policy(env, fee=1.0):
    """Electricity price + a fixed service fee at every station (like FSF in Zhang et al.)."""
    def policy(obs):
        price = np.full(env.n, env.electricity_price(env.t) + fee)
        return full_action(env, _to_action(env, price))
    return policy
