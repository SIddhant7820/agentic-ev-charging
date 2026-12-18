import copy
import pytest
from evcharge.simulator.environment import load_config
from evcharge.simulator.tariff import Tariff


def test_time_of_day_bands():
    t = Tariff(load_config())
    noon, evening = 48, 80      # step 48 = 12:00, step 80 = 20:00 with 96 steps per day
    assert t.is_solar(noon) and not t.is_solar(evening)
    assert t.energy_tariff(noon) < t.energy_tariff(evening)
    assert t.user_price(noon) == pytest.approx(t.energy_tariff(noon) + t.service_fee)


def test_flat_scenario():
    cfg = copy.deepcopy(load_config())
    cfg["tariff"]["tod_enabled"] = False
    t = Tariff(cfg)
    assert t.energy_tariff(10) == t.energy_tariff(80) == t.base


def test_service_fee_cap_enforced():
    cfg = copy.deepcopy(load_config())
    cfg["tariff"]["service_fee_inr_per_kwh"] = cfg["tariff"]["service_fee_cap_inr_per_kwh"] + 1
    with pytest.raises(ValueError):
        Tariff(cfg)
