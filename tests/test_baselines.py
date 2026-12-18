from evcharge.simulator.environment import ChargingEnv
from evcharge.baselines.fixed_fee import make_fixed_fee_policy
from evcharge.evaluation.metrics import run_episode


def test_baseline_metrics():
    env = ChargingEnv()
    m = run_episode(env, make_fixed_fee_policy(env), seed=0)
    assert m["served"] > 0
    assert 0.0 <= m["abandon_rate"] <= 1.0
