# Agentic EV Charging

Simulation project combining reinforcement-learning pricing with a bounded,
explainable LLM coordination layer for EV charging stations.

Inspired by two papers:
- Zhang et al., 2024, "AI-driven day-ahead optimization of pricing and Nudge
  strategies utilizing multi-agent deep reinforcement learning", eTransportation 22.
- Dutta, 2026, "Agentic AI for Dynamic EV Charging: Explainable Coordination of
  Fixed Charging Stations and Mobile Charging Vehicles", IEEE Network.

## Status
Work in progress. The simulator is built first, then baselines, the user-choice
model, the RL price agent, and finally the LLM layer.

## Planned components
- Gymnasium simulator: stations, EV arrivals, queues, SOC
- Synthetic user-choice model with nudge effects (default option, information disclosure)
- Baselines: fixed service fee, greedy pricing
- RL price agent (TD3 / SAC via Stable-Baselines3)
- Bounded LLM coordination and explanation layer with a validator and fallback
- Evaluation: revenue, wait time, load balance, invalid-output rate

## Important limitations
- All results come from simulation, not real charging data.
- The survey data used in the original paper is not public, so user-choice data
  here is synthetic. Assumptions are listed in docs/assumptions.md.

## Setup
    python -m venv .venv
    .venv\Scripts\Activate.ps1
    pip install -r requirements.txt
    pip install -e .
    pytest -q

## License
MIT
