def score(option, mode):
    """Lower is better."""
    if mode == "nearest":
        return option["distance_km"]
    if mode == "least_wait":
        return option["wait_min"] + option["travel_min"]
    raise ValueError(f"unknown ranking mode: {mode}")


def rank(options, mode, bias=None):
    """Sort options best-first. bias maps station -> minutes subtracted from its score
    (a positive bias promotes that station)."""
    bias = bias or {}
    return sorted(options, key=lambda o: (score(o, mode) - bias.get(o["station"], 0.0),
                                          o["distance_km"]))
