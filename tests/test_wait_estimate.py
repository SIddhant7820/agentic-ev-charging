from evcharge.simulator.station import Station


def test_queue_of_fresh_cars_gives_long_wait():
    s = Station(0, 0.0, 0.0, slots=4, power_kw=60, dt_hours=0.25, power_limit_kw=120)
    for _ in range(4):
        s.add_ev(3.0)     # four cars almost finished
    for _ in range(5):
        s.add_ev(27.0)    # five fresh cars waiting
    assert s.est_wait_steps() * 0.25 * 60 > 40
