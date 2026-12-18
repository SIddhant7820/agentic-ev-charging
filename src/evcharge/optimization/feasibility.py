SPEED_KMPH = 30.0   # ASSUMPTION: average urban driving speed used for travel-time estimates


def make_option(station, distance_km, wait_min, free_slots, price):
    """One candidate station as seen by a driver."""
    return {
        "station": int(station),
        "distance_km": float(distance_km),
        "travel_min": float(distance_km) / SPEED_KMPH * 60.0,
        "wait_min": float(wait_min),
        "free_slots": int(free_slots),
        "price": float(price),
    }


def feasible_options(env, x, y, radius_km=None):
    """All stations within reach of a location, with distance, wait, free slots and price."""
    r = radius_km if radius_km is not None else env.radius
    out = []
    for s in env.stations:
        d = s.distance_to(x, y)
        if d <= r:
            out.append(make_option(
                s.id, d, s.est_wait_steps() * env.dt * 60.0,
                max(0, s.slots - len(s.active)), s.price))
    return out
