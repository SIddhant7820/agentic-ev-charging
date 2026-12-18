import numpy as np


def run_episode(env, policy, seed):
    """Run one simulated day and return summary metrics."""
    obs, _ = env.reset(seed=seed)
    revenue = cost = 0.0
    served = abandoned = 0
    loads, queues, powers = [], [], []
    done = False
    while not done:
        obs, _, done, _, info = env.step(policy(obs))
        revenue += info["revenue"]
        cost += info["cost"]
        served += info["served"]
        abandoned += info["abandoned"]
        loads.append(info["loads"])
        powers.append(info["powers_kw"])
        queues.append(sum(len(s.queue) for s in env.stations))
    loads = np.array(loads)
    powers = np.array(powers)
    limit = env.cfg.get("station_power_limit_kw")
    violations = int((powers > limit + 1e-6).any(axis=1).sum()) if limit is not None else 0
    arrivals = served + abandoned
    return {
        "profit": revenue - cost,
        "revenue": revenue,
        "served": served,
        "abandon_rate": abandoned / arrivals if arrivals else 0.0,
        "avg_queue": float(np.mean(queues)),
        # std of each station's average load: lower = more evenly spread
        "load_imbalance": float(loads.mean(axis=0).std()),
        "peak_station_kw": float(powers.max()),
        "avg_station_kw": float(powers.mean()),
        "cap_violation_steps": violations,
    }


def evaluate(env, policy, seeds):
    rows = [run_episode(env, policy, s) for s in seeds]
    keys = rows[0].keys()
    return {k: float(np.mean([r[k] for r in rows])) for k in keys}
