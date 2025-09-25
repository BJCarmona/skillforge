import csv
from typing import List
from greedy_scheduler import TopicState


def load_topics_csv(path: str) -> List[TopicState]:
    topics: List[TopicState] = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required = {"id", "weight", "difficulty"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Missing columns in CSV: {missing}")
        for row in reader:
            topics.append(
                TopicState(
                    topic_id=str(row["id"]),
                    weight=float(row["weight"]),
                    difficulty=float(row["difficulty"]),
                )
            )
    # normalize weights if they don't sum to 1
    s = sum(t.weight for t in topics) or 1.0
    for t in topics:
        t.weight = t.weight / s
    return topics

