# Architecture

One simulated day is 96 steps of 15 minutes.

1. `simulator/ev_generator.py` creates arriving EVs.
2. `simulator/tariff.py` sets the fixed energy tariff; each station adds its service fee.
3. `optimization/deterministic_ranker.py` picks the recommended station.
4. `user_model/choice_model.py` predicts which station the driver chooses, or whether they give up.
5. `simulator/station.py` handles slots, queues and patience, and `optimization/power_allocator.py` shares capped power.
6. `evaluation/metrics.py` summarises the day.

`simulator/management_env.py` ties these together. `dashboard/streamlit_app.py` is the demo,
and `rl/` holds the RL experiments.
