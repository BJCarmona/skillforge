# Skill Forge

AI that schedules what to study next — balance review vs new — to maximize long‑term mastery across many topics under real time constraints.

## Overview
- Problem: Fixed plans drift into two traps — endless review (no breadth) or endless novelty (no retention). We target expected mastery over a horizon, not perfection in one slice.
- Idea: Track per‑topic memory stability and value of actions. At each step, pick the highest value between REVIEW(topic) and NEW(topic) subject to time, fatigue, and floors.

## Core Concepts
- Understanding: first‑pass comprehension (short‑term).
- Learning: repeated exposure until durable retention.
- Mastery: weighted sum of retained topics crossing a threshold.

## Repo Structure
- `study_env.py` — Gymnasium env for RL experiments (PPO/A2C/DQN).
- `course_data.py` — topics with difficulty and weights.
- `train_*.py` — SB3 training scripts.
- `test_*.py` — simple evaluation scripts.
- `greedy_scheduler.py` — heuristic anytime scheduler (v0).
- `run_greedy_sim.py` — CLI simulation over 14 sessions with plots.
- `requirements.txt` — dependencies.
- `.gitignore` — ignore caches and large artifacts.

## Quickstart
- Create venv and install core
  - Windows: `python -m venv .venv && .venv/Scripts/activate`
  - macOS/Linux: `python -m venv .venv && source .venv/bin/activate`
  - Install core: `pip install numpy matplotlib`

- Greedy demo (v0)
  - From baked data: `python run_greedy_sim.py --days 14 --daily_minutes 60`
  - From CSV: `python run_greedy_sim.py --days 14 --daily_minutes 60 --topics_csv topics.sample.csv`
  - Saves plot to `outputs/mastery.png`.

- RL training (optional)
  - `pip install gymnasium stable-baselines3`
  - `python train_ppo.py` (or `train_a2c.py` / `train_dqn.py`), then `python test_ppo.py`

## Approach
- Retention: stability increases with spaced, successful reviews; forgetting follows an exponential curve with user‑tuned rate.
- Decision: score REVIEW by preventing imminent decay on high‑weight topics; score NEW by adding stability to high‑weight unseen topics; normalize by time cost.

## Evaluation
- Offline sims with synthetic learners compare: Greedy vs Uniform vs Review‑only vs New‑only.
- Metrics: weighted mastery, coverage, stability distribution, time‑to‑threshold.

## Roadmap
- v0: Greedy scheduler + CLI sim + plot (this repo).
- v1: Contextual bandit + simple web UI.
- v2: RL policy + real telemetry + Notion/Brilliant import hooks.

Note: This is a personal project prototype to illustrate the idea and hands‑on AI work.
