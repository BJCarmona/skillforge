from dataclasses import dataclass
from typing import Optional, List, Tuple
import math
import os
import matplotlib.pyplot as plt


@dataclass
class TopicState:
    topic_id: str
    weight: float  # 0..1
    difficulty: float  # 0..1 (higher = harder)
    seen: bool = False
    reps: int = 0
    stability: float = 0.0  # 0..1
    last_seen_days: int = 0  # days since last interaction


def forgetting_prob(delta_days: int, lamb: float, stability_scale: float = 1.0) -> float:
    return math.exp(-lamb * delta_days / max(stability_scale, 1e-6))


def stability_gain_on_review(difficulty: float, spacing_days: int) -> float:
    base = 0.20 * (1.0 - 0.5 * difficulty)
    spacing_bonus = math.log1p(max(spacing_days, 0)) / 5.0
    return max(0.0, min(1.0, base + spacing_bonus))


def init_stability_on_new(difficulty: float) -> float:
    return max(0.05, 0.25 * (1.0 - difficulty) + 0.05)


def time_cost_minutes(difficulty: float, base: int = 12) -> int:
    return int(round(base * (1.0 + 0.5 * difficulty)))


class GreedyScheduler:
    def __init__(self, topics: List[TopicState], daily_minutes: int = 60, lamb: float = 0.08,
                 max_new_ratio: float = 0.6):
        self.topics = topics
        self.daily_minutes = daily_minutes
        self.lamb = lamb
        self.max_new_ratio = max_new_ratio

    def value_review(self, t: TopicState) -> float:
        if not t.seen:
            return -1.0
        p_recall = forgetting_prob(t.last_seen_days, self.lamb, max(t.stability, 1e-3))
        imminent_decay = (1.0 - p_recall)  # risk
        gain = stability_gain_on_review(t.difficulty, t.last_seen_days)
        cost = time_cost_minutes(t.difficulty)
        return (t.weight * imminent_decay * gain) / max(cost, 1e-6)

    def value_new(self, t: TopicState) -> float:
        if t.seen:
            return -1.0
        gain = init_stability_on_new(t.difficulty)
        cost = time_cost_minutes(t.difficulty)
        return (t.weight * gain) / max(cost, 1e-6)

    def choose(self, minutes_left: int, new_used: int, total_used: int) -> Optional[Tuple[str, str]]:
        # Respect novelty ratio
        allow_new = (total_used == 0) or (new_used / max(total_used, 1) <= self.max_new_ratio)

        rev_candidates = [(self.value_review(t), ("REVIEW", t)) for t in self.topics if t.seen]
        new_candidates = [(self.value_new(t), ("NEW", t)) for t in self.topics if not t.seen and allow_new]
        candidates = [c for c in rev_candidates + new_candidates if c[0] > 0]
        if not candidates:
            return None
        candidates.sort(key=lambda x: x[0], reverse=True)
        action, topic = candidates[0][1]
        cost = time_cost_minutes(topic.difficulty)
        if cost > minutes_left:
            return None
        return action, topic.topic_id

    def step(self, action: str, topic_id: str):
        t = next(x for x in self.topics if x.topic_id == topic_id)
        # Advance time for all topics
        for x in self.topics:
            x.last_seen_days += 1
        if action == "NEW":
            t.seen = True
            t.stability = max(t.stability, init_stability_on_new(t.difficulty))
            t.reps = 1
            t.last_seen_days = 0
        else:
            gain = stability_gain_on_review(t.difficulty, t.last_seen_days)
            t.stability = min(1.0, t.stability + gain)
            t.reps += 1
            t.last_seen_days = 0

    def weighted_mastery(self) -> float:
        return sum(t.weight * t.stability for t in self.topics)


def plot_mastery(trajectory: List[float], path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    plt.figure(figsize=(6, 3))
    plt.plot(trajectory, label="Weighted Mastery")
    plt.xlabel("Day")
    plt.ylabel("Σ w * stability")
    plt.ylim(0, 1)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path)

