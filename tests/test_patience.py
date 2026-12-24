import numpy as np
import pytest

from evcharge.simulator.station import Station
from evcharge.simulator.management_env import ManagementEnv
from evcharge.user_model.choice_model import train


def test_reneging_removes_long_waiters():
    s = Station(0, 0.0, 0.0, slots=1, power_kw=10, dt_hours=0.25, max_wait_steps=2)
    s.add_ev(1000.0)   # occupies the only slot for a very long time
    s.add_ev(5.0)      # has to wait
    for _ in range(4):
        s.tick()
    assert len(s.queue) == 0
    assert len(s.reneged_waits) == 1


def test_info_reports_reneging():
    model = train(n_samples=2000, n_trees=20, save=False)
    env = ManagementEnv(choice_model=model)
    env.reset(seed=0)
    _, _, _, _, info = env.step(np.zeros(env.n, dtype=np.float32))
    assert "reneged" in info


def test_driver_leaves_exactly_at_patience_limit():
    s = Station(0, 0.0, 0.0, slots=1, power_kw=10, dt_hours=0.25, max_wait_steps=3)
    s.add_ev(1000.0)
    s.add_ev(5.0)
    s.tick()
    s.tick()
    assert len(s.queue) == 1    # 30 min: still waiting
    s.tick()
    assert s.queue == []        # 45 min: gives up
    assert s.reneged_waits == [3]
