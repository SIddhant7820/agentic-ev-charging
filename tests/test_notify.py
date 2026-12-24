import copy

from evcharge.notify import build_notifications, cheaper_hours_tip
from evcharge.optimization.feasibility import make_option
from evcharge.simulator.environment import load_config
from evcharge.simulator.tariff import Tariff


def test_crowd_alert_and_recommendation():
    near = make_option(0, 1.0, 40.0, 0, 10.0)
    far = make_option(1, 5.0, 0.0, 3, 10.0)
    text = " ".join(build_notifications([near, far], far))
    assert "Station 1 is crowded" in text
    assert "Recommended: Station 2" in text
    assert "saves" in text


def test_no_options():
    assert "No charging station" in build_notifications([], None)[0]


def test_cheaper_hours_tip():
    cfg = copy.deepcopy(load_config())
    assert "09:00" in cheaper_hours_tip(Tariff(cfg), 48)
    cfg["tariff"]["tod_enabled"] = False
    assert cheaper_hours_tip(Tariff(cfg), 48) is None
