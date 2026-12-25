# AI-Based Smart EV Charging Station Management and Optimization System

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://agentic-ev-charging.streamlit.app/)

🚀 **Live Demo:** https://agentic-ev-charging.streamlit.app/

A simulation-based decision-support system for EV charging stations under Indian-style tariff rules.  
Electricity tariff and service fee are **fixed inputs**. The system does not change prices. It recommends the most suitable station to each driver, nudges drivers away from crowded stations, and shares each station's limited power among the cars charging there.

> All results come from a simulation with synthetic driver behaviour. Tariff, service-fee and power-cap values are placeholders (see "Assumptions and limitations"). This is a research and portfolio project, not a deployable product.

## 🚀 Live Demo

Try the deployed application:

👉 [AI-Based Smart EV Charging Station Management System](https://agentic-ev-charging.streamlit.app/)

## Key result

20 simulated days per strategy, time-of-day tariff scenario, mean +- standard error.  
Lower is better for wait, abandon rate and load imbalance; higher is better for profit.

| Strategy | Avg wait (min) | Abandon rate | Load imbalance | Station margin (INR/day) |
|---|---|---|---|---|
| free choice (no recommendation) | 14.3 +- 0.6 | 0.288 +- 0.007 | 0.243 +- 0.005 | 22,604 +- 196 |
| random recommendation + default option | 13.6 +- 0.4 | 0.235 +- 0.005 | 0.229 +- 0.006 | 23,859 +- 219 |
| nearest station + information only | 14.2 +- 0.6 | 0.269 +- 0.005 | 0.231 +- 0.004 | 23,104 +- 183 |
| nearest station + default option | 14.5 +- 0.5 | 0.226 +- 0.006 | 0.222 +- 0.005 | 24,638 +- 169 |
| least-wait + information only | 12.9 +- 0.6 | 0.272 +- 0.006 | 0.232 +- 0.005 | 23,020 +- 178 |
| **least-wait + default option (our recommender)** | **10.4 +- 0.5** | **0.192 +- 0.005** | **0.180 +- 0.006** | **25,935 +- 187** |
| least-wait + learned RL bias (TD3, see below) | 10.8 +- 0.5 | 0.195 +- 0.005 | 0.191 +- 0.005 | 25,578 +- 169 |

![Strategy comparison](results/fig_baselines_tod.png)

What this shows, in this simulation:

- The least-wait recommender with a default-option nudge cuts average wait by about 27% against free choice (and about 24% against random recommendations), and lowers abandonment from 28.8% to 19.2%.
- Smart ranking matters, not only showing a default: random and least-wait use the same nudge, and least-wait is clearly better.
- Recommending the nearest station does not reduce waiting. Everyone is sent to the same close stations.
- Station margin rises because fewer drivers are lost, not because anything got more expensive.
- Station power never exceeded the cap in any run (`cap_violation_steps` = 0).
- A flat-tariff scenario gives the same picture (average wait 15.2 min for free choice, 11.6 min for our recommender).

The size of the default-option benefit depends on an assumed nudge strength (see limitations).

## What the system does

| Function | How it is implemented | Status |
|---|---|---|
| Station recommendation | Ranks stations within 10 km by estimated waiting time plus travel time, using free slots and queue length | Done, evaluated |
| Load management | Each station has a power cap (120 kW assumed) that is shared among charging cars; the cap is never exceeded (tested) | Done, evaluated |
| Congestion management | The recommender steers arrivals away from crowded stations; drivers who wait more than 45 minutes give up | Done, evaluated |
| User nudges | Information disclosure and default option in the simulation; plain-language crowd alerts and alternatives in the dashboard | Done |
| Smart scheduling | Rule-based tip suggesting cheaper solar-hour charging in the time-of-day scenario. **Not simulated or evaluated** | Tip only |
| Learned component | Random-forest driver-choice model; an RL experiment (negative result, below) | Done |

## Indian tariff design

- Charging cost has separate parts: electricity tariff passed through per kWh, a service fee, and taxes. Both the tariff and the service fee are fixed inputs in `configs/sim_config.yaml`. The service fee is checked against a cap at start-up.
- Two tariff scenarios are reported: a flat tariff, and a time-of-day tariff with solar and non-solar multipliers modelled on the central guideline (Ministry of Power, 2024).
- Station margin is the service fee times the energy actually delivered, so it can only grow by serving more drivers well.
- The first version of this project used congestion-based price changes, adapted from a Chinese study. We moved away from it because it does not fit a fixed time-of-day tariff with capped service charges. We did not conclude that it is illegal. That code is kept as a legacy experiment.
- **Unverified:** the exact current Maharashtra EV tariff, whether a time-of-day tariff applies to EV stations there, and the service-charge cap. The config values are placeholders. Check the guideline and the current state regulator order before relying on any number.

## How one simulated day works

96 steps of 15 minutes. At each step:

1. The tariff gives the energy price; each station adds its fixed service fee.
2. New cars arrive with a battery level and a location (peaks in the morning and evening).
3. Each car sees three stations within 10 km: nearest, cheapest, and most free slots.
4. The recommender highlights one of them with a nudge.
5. A random-forest model gives the probability that the driver takes each option or gives up.
6. Cars join a free slot or the queue; each station shares its power cap among charging cars.
7. Drivers queueing longer than 45 minutes leave.
8. Margin and reward are computed. Reward = margin - 2 INR per waiting car-minute - 100 INR per lost driver.

Metrics: `avg_wait_min` (cars still queued at day end and cars that gave up are included), `abandon_rate` (never joined plus gave up), `load_imbalance` (spread of average load across stations), `profit` (station margin), `cap_violation_steps`.

## Repository layout

~~~
configs/sim_config.yaml            all settings
src/evcharge/
  simulator/                       ev_generator, station, tariff, management_env (current),
                                   environment (legacy price-control env, still used as a base)
  user_model/                      synthetic_survey, choice_model (random forest)
  optimization/                    power_allocator, feasibility, deterministic_ranker
  evaluation/                       metrics, management_experiments, make_chart,
                                   experiments (legacy)
  rl/                              train_bias_agent, evaluate_bias_agent,
                                   train_price_agent, evaluate_agent (legacy)
  baselines/                       legacy price-control baselines
  notify.py                        template-based driver messages
dashboard/streamlit_app.py         interactive demo
tests/                             29 automated tests
docs/assumptions.md                every assumption, with what is synthetic
results/                           saved tables and charts
~~~

## Setup and run

Python 3.10 or newer is recommended.

~~~
python -m venv .venv
.venv\Scripts\Activate.ps1          (Windows PowerShell)
pip install -r requirements.txt
pip install -e .
python -m evcharge.user_model.choice_model     # trains the driver model; run once (models/ is not in git)
pytest -q                                      # 29 tests
python -m evcharge.evaluation.management_experiments   # main comparison, takes a few minutes
python -m evcharge.evaluation.make_chart       # saves results/fig_baselines_*.png
streamlit run dashboard/streamlit_app.py       # run from the repository root
~~~

The RL experiment needs a long run (about 3 hours for 30,000 steps on a laptop CPU):

~~~
python -m evcharge.rl.train_bias_agent --steps 30000 --name td3_res_s0
python -m evcharge.rl.evaluate_bias_agent --names td3_res_s0
~~~

## RL experiment (negative result)

We trained a TD3 agent to adjust a per-station ranking bias (+- 8 minutes) on top of the least-wait recommender, starting from zero bias so it begins as the plain recommender. After 30,000 steps (about 312 simulated days, 3.3 hours on CPU) it did **not** improve on the heuristic. On 20 paired test days its profit was about 1.4% lower (-357 +- 74 INR/day) and its load balance and average wait were slightly worse; the abandon rate showed no clear difference. It was clearly better than free choice and random recommendations. We therefore use the deterministic recommender. This is one seed and one budget, so the conclusion is limited to this setting. RL could be revisited with more compute or a richer action space such as power-allocation weights.

## Assumptions and limitations

- All data is simulated. The driver-choice model is trained on **synthetic** survey data generated from a formula with hand-picked weights. The published survey data behind the original study is not public.
- The nudge effect is assumed. Its strength is calibrated to the factors reported in the original study (about 1.25x for information, 2.06x for information plus default option), not measured on Indian drivers. The trained forest reproduced about 1.14x and 2.04x.
- Placeholders: base tariff 9.5 INR/kWh, time-of-day multipliers 0.7 and 1.3, service fees 2.5 to 4.0 INR/kWh, fee cap 5.0 INR/kWh, station power cap 120 kW, driver patience 45 minutes, travel speed 30 km/h, reward weights (2 and 100 INR). See `docs/assumptions.md`.
- One 5-station layout in a 20 x 20 km area, one arrival pattern, 20 test days per strategy. Other layouts, demand levels and weights are not yet tested.
- The cheaper-hours tip is a rule and is not evaluated. The recommender is a rule-based decision layer, not a learned model.
- Early experiments with demand above station capacity showed that no routing can fix an overloaded network, so the final setting uses demand near 70% of capacity on average.

## Source papers

- Z. Zhang et al., "Advancing urban electric vehicle charging stations: AI-driven day-ahead optimization of pricing and Nudge strategies utilizing multi-agent deep reinforcement learning", eTransportation 22 (2024) 100352.
- J. Dutta, "Agentic AI for Dynamic EV Charging: Explainable Coordination of Fixed Charging Stations and Mobile Charging Vehicles", IEEE Network (2026).

## Author and license

Siddhant Arun Ghogare. MIT License, see `LICENSE`.