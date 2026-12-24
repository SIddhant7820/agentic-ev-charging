from evcharge.optimization.deterministic_ranker import rank

CROWD_WAIT_MIN = 20.0   # ASSUMPTION: a station is called crowded above this wait, or when it has no free slot


def label(station_id):
    return f"Station {station_id + 1}"


def total_min(o):
    return o["wait_min"] + o["travel_min"]


def build_notifications(options, recommended=None, crowd_wait_min=CROWD_WAIT_MIN):
    """Plain-language messages built only from the simulator's numbers (no LLM)."""
    if not options:
        return ["No charging station within reach of your location."]
    msgs = []
    for o in sorted(options, key=lambda o: o["station"]):
        if o["free_slots"] == 0 or o["wait_min"] >= crowd_wait_min:
            msgs.append(f"{label(o['station'])} is crowded: about {o['wait_min']:.0f} min wait, "
                        f"{o['free_slots']} free slots.")
    if recommended is None:
        msgs.append("No recommendation is active (free choice).")
        return msgs
    r = recommended
    msgs.append(f"Recommended: {label(r['station'])}, {r['distance_km']:.1f} km away "
                f"({r['travel_min']:.0f} min drive), about {r['wait_min']:.0f} min wait, "
                f"{r['free_slots']} free slots.")
    nearest = min(options, key=lambda o: o["distance_km"])
    if nearest["station"] != r["station"] and total_min(nearest) - total_min(r) >= 1.0:
        msgs.append(f"{label(nearest['station'])} is closer, but you would wait longer. "
                    f"{label(r['station'])} saves about {total_min(nearest) - total_min(r):.0f} min in total.")
    others = [o for o in options if o["station"] != r["station"] and o["wait_min"] < crowd_wait_min]
    if others:
        a = min(others, key=total_min)
        msgs.append(f"Alternative: {label(a['station'])}, {a['distance_km']:.1f} km away, "
                    f"about {a['wait_min']:.0f} min wait.")
    return msgs


def cheaper_hours_tip(tariff, step):
    """Rule-based tip for the time-of-day tariff scenario. Not evaluated in the simulation."""
    if not tariff.tod_enabled:
        return None
    low = tariff.base * tariff.solar_mult
    high = tariff.base * tariff.nonsolar_mult
    s0, s1 = tariff.solar_start, tariff.solar_end
    if tariff.is_solar(step):
        return (f"You are in the cheaper band ({s0:02.0f}:00-{s1:02.0f}:00): energy tariff about "
                f"{low:.1f} INR/kWh instead of {high:.1f}.")
    return (f"Charging between {s0:02.0f}:00 and {s1:02.0f}:00 is cheaper: energy tariff about "
            f"{low:.1f} INR/kWh instead of {high:.1f} (scenario values, not verified).")
