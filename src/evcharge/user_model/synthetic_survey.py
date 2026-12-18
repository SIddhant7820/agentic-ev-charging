import numpy as np
import pandas as pd

FEATURES = [
    "soc", "d1", "d2", "d3", "a1", "a2", "a3", "p1", "p2", "p3",
    "def1", "def2", "def3", "dec1", "dec2", "dec3",
]

# Fixed utility weights. These are ASSUMPTIONS (see docs/assumptions.md).
BASE_OPTION = 1.0
W_PRICE = 1.6       # per CNY/kWh
W_DIST = 0.25       # per km, scaled up when SOC is low
W_SLOTS = 0.12      # per free slot (capped at 6)
ABANDON_BASE = -4.5
ABANDON_SOC = 2.0   # drivers with high SOC are more willing to skip charging


def sample_scenarios(n, rng, nudges=True):
    """Random questionnaire scenarios. Option I = nearest, II = cheapest, III = most free slots."""
    soc = rng.uniform(0.1, 0.9, n)
    d1 = rng.uniform(0.5, 5.0, n)
    d2 = d1 + rng.uniform(0, 6, n)
    d3 = d1 + rng.uniform(0, 6, n)
    p2 = rng.uniform(0.6, 2.0, n)
    p1 = p2 + rng.uniform(0, 1.0, n)
    p3 = p2 + rng.uniform(0, 1.0, n)
    a3 = rng.integers(0, 11, n)
    a1 = rng.integers(0, a3 + 1)
    a2 = rng.integers(0, a3 + 1)

    defs = np.zeros((n, 3))
    decs = np.zeros((n, 3))
    if nudges:
        decs = (rng.random((n, 3)) < 0.4).astype(float)
        has_def = rng.random(n) < 0.4
        k = rng.integers(0, 3, n)
        rows = np.where(has_def)[0]
        defs[rows, k[rows]] = 1.0     # at most one default option
        decs[rows, k[rows]] = 1.0     # a default option always discloses information
    return np.column_stack([soc, d1, d2, d3, a1, a2, a3, p1, p2, p3, defs, decs])


def true_choice_probs(X, g_dec, g_def):
    """Ground-truth multinomial logit used to generate the synthetic survey."""
    soc = X[:, 0]
    d, a, p = X[:, 1:4], X[:, 4:7], X[:, 7:10]
    df, dc = X[:, 10:13], X[:, 13:16]
    urgency = 1.0 + 1.5 * (1.0 - soc)[:, None]
    u_opt = (BASE_OPTION - W_PRICE * p - W_DIST * urgency * d
             + W_SLOTS * np.minimum(a, 6) + g_dec * dc + g_def * df)
    u_ab = (ABANDON_BASE + ABANDON_SOC * soc)[:, None]
    u = np.hstack([u_opt, u_ab])
    e = np.exp(u - u.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def calibrate_nudge_effects(rng, target_id=1.2542, target_both=2.0562, n=5000):
    """Find nudge strengths so P(choose CSI) rises by the factors Zhang et al. report
    (x1.25 with Information Disclosure, x2.06 with ID + Default Option)."""
    X = sample_scenarios(n, rng, nudges=False)
    base = true_choice_probs(X, 0.0, 0.0)[:, 0].mean()

    def mean_p1(dec1, def1, g_dec, g_def):
        Z = X.copy()
        Z[:, 13] = dec1
        Z[:, 10] = def1
        return true_choice_probs(Z, g_dec, g_def)[:, 0].mean()

    def bisect(f, target, lo=0.0, hi=6.0):
        for _ in range(40):
            mid = (lo + hi) / 2
            if f(mid) < target:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2

    g_dec = bisect(lambda g: mean_p1(1, 0, g, 0.0) / base, target_id)
    g_def = bisect(lambda g: mean_p1(1, 1, g_dec, g) / base, target_both)
    return g_dec, g_def


def generate_survey(n=14370, seed=0):
    rng = np.random.default_rng(seed)
    g_dec, g_def = calibrate_nudge_effects(rng)
    X = sample_scenarios(n, rng)
    P = true_choice_probs(X, g_dec, g_def)
    r = rng.random((n, 1))
    y = np.minimum((r > P.cumsum(axis=1)).sum(axis=1), 3)
    df = pd.DataFrame(X, columns=FEATURES)
    df["choice"] = y   # 0 = CSI, 1 = CSII, 2 = CSIII, 3 = abandon
    return df, (g_dec, g_def)
