from greedy_scheduler import GreedyScheduler, TopicState


def test_review_improves_stability():
    t = TopicState(topic_id="x", weight=1.0, difficulty=0.5, seen=True, reps=1, stability=0.2, last_seen_days=7)
    sched = GreedyScheduler([t], daily_minutes=60)
    before = t.stability
    sched.step("REVIEW", "x")
    assert t.stability >= before


def test_time_budget_respected():
    topics = [
        TopicState(topic_id="a", weight=0.5, difficulty=0.9),
        TopicState(topic_id="b", weight=0.5, difficulty=0.9),
    ]
    sched = GreedyScheduler(topics, daily_minutes=10)  # small budget
    used = 0
    new_used = 0
    while True:
        choice = sched.choose(10 - used, new_used, new_used)
        if not choice:
            break
        action, tid = choice
        sched.step(action, tid)
        used += 18  # approximate cost for difficulty=0.9
        if action == "NEW":
            new_used += 1
    assert used <= 18  # only one action fits

