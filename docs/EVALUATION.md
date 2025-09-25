# Evaluation Plan

Offline Simulation
- Synthetic learners with varied difficulties and weights.
- Compare policies: Greedy, Uniform, Review‑only, New‑only.

Metrics
- Weighted mastery: Σ w * stability_end
- Coverage: fraction of topics seen
- Stability distribution: median, 10th percentile
- Time‑to‑threshold: reach Σ w * stability ≥ τ

Ablations
- Remove weights → measure drop
- Remove spacing → measure decay
- Remove review floor → observe catastrophic forgetting

Artifacts
- `outputs/mastery.png` — trajectory plot from CLI sim
- Logs (optional): JSON per day with actions and mastery

