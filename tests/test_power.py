import copy

import pytest

from evcharge.optimization.power_allocator import allocate
from evcharge.simulator.station import Station
from evcharge.simulator.environment import ChargingEnv, load_config
from evcharge.evaluation.metrics import run_episode
from evcharge.baselines.fixed_fee import make_fixed_fee_policy


def make_station(limit):
    return Station(0, 0.0, 0.0, slots=4, power_kw=60, dt_hours=0.25, power_limit_kw=limit)


def test_allocate_respects_limit_and_caps():
    a = allocate(100, [60, 60, 60], [1, 2, 3])
    assert sum(a) <= 100 + 1e-9
    assert all(x <= 60 + 1e-9 for x in a)
    assert a[0] <= a[1] <= a[2]


def test_allocate_full_power_when_limit_is_large():
    assert allocate(500, [60, 30], [1, 1]) == pytest.approx([60, 30])


def test_allocate_passes_on_unused_share():
    a = allocate(100, [10, 100], [1, 1])
    assert a[0] == pytest.approx(10) and a[1] == pytest.approx(90)


def test_allocate_empty():
    assert allocate(100, []) == []


def test_station_cap_shares_power():
    s = make_station(120)
    for _ in range(4):
        s.add_ev(45.0)
    s.tick()
    assert s.last_power_kw == pytest.approx(120)
    assert sum(x.remaining_kwh for x in s.active) == pytest.approx(4 * 45 - 120 * 0.25)


def test_station_without_cap_matches_old_behaviour():
    s = make_station(None)
    s.add_ev(45.0)        # 60 kW * 0.25 h = 15 kWh per step -> 3 steps
    s.tick()
    s.tick()
    assert len(s.active) == 1
    s.tick()
    assert len(s.active) == 0


def test_env_never_exceeds_cap():
    cfg = copy.deepcopy(load_config())
    cfg["station_power_limit_kw"] = 100
    env = ChargingEnv(cfg=cfg)
    m = run_episode(env, make_fixed_fee_policy(env), seed=0)
    assert m["cap_violation_steps"] == 0
    assert m["peak_station_kw"] <= 100 + 1e-6
