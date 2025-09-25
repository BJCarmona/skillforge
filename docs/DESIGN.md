# Skill Forge — Design Notes

Goal: maximize weighted long‑term mastery over a fixed horizon by balancing REVIEW vs NEW actions under time and fatigue constraints.

Key definitions:
- Understanding: first‑pass comprehension (short‑term)
- Learning: repeated exposure until durable retention
- Mastery: Σ w_topic * stability_topic

State per topic:
- seen, reps, stability (0..1), last_seen_days, difficulty, weight

Dynamics:
- Forgetting: p(recall) ≈ exp(-λ * Δt / stability)
- Review: stability += f(difficulty, spacing)
- New: initialize stability0(difficulty)

Policy options:
- Greedy (v0): score REVIEW by preventing imminent decay and NEW by adding initial stability; pick best per time cost.
- Bandit (v1): contextual features = (weight, difficulty, stability, Δt, time_left), reward = next‑probe retention gain.
- RL (v2): finite‑horizon policy over Gymnasium env.

Constraints:
- Minimum review floor on critical topics, max novelty ratio, cooldown after immediate review.

Evaluation:
- Offline sims vs baselines: Uniform, Review‑only, New‑only
- Metrics: weighted mastery, coverage, stability distribution, time‑to‑threshold

