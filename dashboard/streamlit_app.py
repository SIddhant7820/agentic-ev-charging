import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from evcharge.user_model.choice_model import MODEL_PATH, train
from evcharge.simulator.environment import load_config
from evcharge.simulator.management_env import ManagementEnv
from evcharge.optimization.feasibility import feasible_options
from evcharge.optimization.deterministic_ranker import rank
from evcharge.evaluation.metrics import run_episode
from evcharge.notify import build_notifications, cheaper_hours_tip, label

st.set_page_config(page_title="EV charging management demo", layout="wide")
st.title("AI-based smart EV charging station management (simulation demo)")
st.caption("Simulated data. Tariff, service fee and power-cap values are placeholders "
           "(see docs/assumptions.md). Run this app from the repository root.")

@st.cache_resource(show_spinner="Training the driver model (first run only)...")
def ensure_model():
    if not MODEL_PATH.exists():
        train()


ensure_model()
cfg0 = load_config()
T = int(cfg0["episode_steps"])
area = float(cfg0.get("area_km", 20.0))

with st.sidebar:
    st.header("Settings")
    ranker = st.selectbox("Recommender", ["least_wait", "nearest"])
    nudge = st.selectbox("Nudge", ["default", "info"])
    tod = st.checkbox("Time-of-day tariff scenario", value=True)
    seed = st.number_input("Simulated day (seed)", 0, 10000, 100)
    hour = st.slider("Time of day (hour)", 0.0, 23.75, 8.0, 0.25)
    x = st.slider("Your x position (km)", 0.0, area, area / 2)
    y = st.slider("Your y position (km)", 0.0, area, area / 2)
step = min(T - 1, int(round(hour / 24 * T)))


def build_env():
    cfg = load_config()
    cfg["tariff"]["tod_enabled"] = bool(tod)
    return ManagementEnv(cfg=cfg, ranker=ranker, nudge_mode=nudge)


try:
    env = build_env()
except RuntimeError as e:
    st.error(f"{e}")
    st.stop()

env.reset(seed=int(seed))
zero = np.zeros(env.n, dtype=np.float32)
for _ in range(step):
    env.step(zero)
env._set_prices()

st.subheader(f"Network state at {int(step * 24 / T):02d}:{int((step * 24 / T % 1) * 60):02d}")
rows = []
for s in env.stations:
    rows.append({"Station": label(s.id),
                 "Occupancy": f"{s.occupancy:.0%}",
                 "Queue": len(s.queue),
                 "Est. wait (min)": round(s.est_wait_steps() * env.dt * 60, 1),
                 "Power now (kW)": round(s.last_power_kw, 1),
                 "Price (INR/kWh)": round(s.price, 2),
                 "Service fee (INR/kWh)": env.fees[s.id]})
st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

opts = feasible_options(env, x, y)
rec = rank(opts, ranker)[0] if opts else None

left, right = st.columns([1, 1])
with left:
    fig, ax = plt.subplots(figsize=(5.5, 5))
    occ = [s.occupancy for s in env.stations]
    sc = ax.scatter([s.x for s in env.stations], [s.y for s in env.stations], c=occ,
                    cmap="RdYlGn_r", vmin=0, vmax=1, s=300, edgecolors="black")
    for s in env.stations:
        ax.annotate(str(s.id + 1), (s.x, s.y), ha="center", va="center", fontsize=9, fontweight="bold")
    ax.scatter([x], [y], marker="*", s=320, c="blue", label="You")
    if rec is not None:
        rs = env.stations[rec["station"]]
        ax.scatter([rs.x], [rs.y], s=800, facecolors="none", edgecolors="blue",
                   linewidths=2, label="Recommended")
    ax.add_patch(plt.Circle((x, y), env.radius, fill=False, linestyle="--", color="grey"))
    ax.set_xlim(0, area)
    ax.set_ylim(0, area)
    ax.set_aspect("equal")
    ax.set_xlabel("km")
    ax.set_ylabel("km")
    fig.colorbar(sc, ax=ax, label="Occupancy")
    ax.legend(loc="upper right")
    st.pyplot(fig)
with right:
    st.subheader("Messages for the driver")
    for m in build_notifications(opts, rec):
        st.info(m)
    tip = cheaper_hours_tip(env.tariff, step)
    if tip:
        st.success(tip)
    st.caption("Messages are generated from templates and the simulator's numbers. "
               "The cheaper-hours tip is a rule and is not evaluated in the simulation.")

st.divider()
if st.button("Run the whole day with these settings and show metrics"):
    env2 = build_env()
    m = run_episode(env2, lambda obs: np.zeros(env2.n, dtype=np.float32), int(seed))
    keep = ["avg_wait_min", "abandon_rate", "load_imbalance", "avg_queue", "profit",
            "peak_station_kw", "cap_violation_steps"]
    st.dataframe(pd.DataFrame({"value": {k: round(m[k], 3) for k in keep}}))
