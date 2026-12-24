# Assumptions

Everything here is simulated. No real charging or survey data is used.

## Driver-choice model (synthetic survey)
- Zhang et al. (2024) trained their model on a real questionnaire that is not public.
  Here, survey answers are generated from a multinomial logit with hand-picked weights
  (price, distance, free slots, battery level) in `user_model/synthetic_survey.py`.
- Nudge strengths are calibrated so the probability of choosing the nudged station
  rises by the factors reported in the paper (x1.25 with information disclosure,
  x2.06 with information disclosure + default option). The paper's numbers are
  calibration targets, not independent confirmation of the effect.
- The paper's Eq. 1 prints d2, d3 <= d1, which contradicts its text (CSI is the
  closest station). This project follows the text: d1 <= d2, d3.
- A random forest is trained on the synthetic answers (the paper combines four binary
  forests with a softmax; this project uses one multi-class forest).

## Simulator
- 5 stations in a 20 x 20 km area, 4 slots each, 60 kW, prices between 0.5 and 2.5.
- Each EV is offered the nearest, cheapest and most-free-slots station within 10 km.
- All EVs arriving in one step see the same station state when choosing.
- Electricity price has two peak periods; arrivals follow a Poisson process with
  morning and evening peaks.

## Indian regulatory context (pivot away from price control)
- The AI does not control any price. Electricity tariff and service fee are fixed inputs.
- Tariff structure follows the Ministry of Power "Guidelines for Installation and Operation of
  EV Charging Infrastructure, 2024" (17 Sep 2024): single-part tariff, solar / non-solar
  multipliers (0.7x / 1.3x of average cost of supply), capped service charges.
  Source: PIB / Ministry of Power. The primary PDF was not read in full.
- Case-study state: Maharashtra (MERC). The EV tariff is approximately Rs 9-9.5 per unit
  according to the order tables and press reports. The exact figure for the current year
  has not been verified. MERC solar window is 9:00-17:00.
- UNVERIFIED: whether MERC applies a time-of-day tariff to EV stations, and the value of
  any service-charge cap. Both are placeholders in configs/sim_config.yaml.
- Two tariff scenarios are reported: flat tariff, and time-of-day multipliers.
- The old price-control agent (Zhang et al. setting, Chinese tariff units) is kept only as a
  research experiment, not a deployable design.

## Station power limit and sharing
- ASSUMPTION: each station has a grid-connection cap of 120 kW (4 slots x 60 kW could draw 240 kW).
  Real caps depend on the sanctioned load of each site. The value is a placeholder.
- The cap is shared by weighted water-filling (`optimization/power_allocator.py`). No EV gets more
  than its charger's max rate, and total station power never exceeds the cap (checked by tests).
- Policies: equal, energy (default), urgency. Urgency needs driver deadlines, added in the
  scheduling step.

## Recommender, management simulator and reward (ManagementEnv)
- Prices are fixed: time-of-day energy tariff + a fixed service fee per station (2.5-4.0 INR/kWh,
  PLACEHOLDERS below the placeholder cap). The AI controls no price.
- Station profit is the service fee x kWh served, so it can only grow by serving more EVs.
- Each EV is shown the nearest, cheapest and most-free-slots stations (within 10 km). The recommender
  highlights one of these three with a nudge. Drivers still choose using the random-forest choice model.
- Prices are rescaled (12.5 INR -> 1.3) into the price range the choice model was trained on.
  The choice model itself was trained on synthetic data and has not been retrained for INR.
- All EVs arriving in one step see the same station state. A pending counter makes the recommender
  assume each recommended EV follows, so it does not send everyone to one station.
- Travel time uses an assumed average speed of 30 km/h.
- Waiting time is measured per EV. EVs still queued at the end of the day are counted at their
  current wait, so waits are not under-reported.
- Reward = margin - 2 INR x queued EV-minutes - 100 INR x abandoned drivers. The 2 and 100 are design
  weights, not measured values. Results should be checked against other weights.
- The agent's action is a per-station ranking bias (+/- 8 minutes by default in training; bias_scale_min in the config is 20). Zero bias is the plain recommender.
- The earlier price-control environment and baselines are kept as a legacy research experiment.

## Recalibration after the first management experiment
- The first run had demand above capacity (about 17 MWh accepted per day against about 11.6 MWh delivered
  and about 14.4 MWh of cap), so queues grew all day and waits reached about 4 hours. Routing cannot fix
  that, so strategies looked almost identical.
- Arrival rate lowered from 10 to 5 EVs per step (about 70% of capacity on average, above capacity in
  the morning and evening peaks). Chosen from the capacity arithmetic, not tuned to favour a strategy.
  A rate of 10 is kept only as a stress scenario.
- Driver patience added: a queued driver gives up after 45 minutes (ASSUMPTION).
- Station margin is now booked on energy actually delivered, not when a driver joins.
- Waits include EVs still queued at the end of the day and EVs that gave up.
