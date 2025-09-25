import argparse
from greedy_scheduler import GreedyScheduler, TopicState, plot_mastery
from course_data import COURSE_MATRIX
from data_io import load_topics_csv


def build_topics_from_course_matrix():
    topics = []
    for idx, row in enumerate(COURSE_MATRIX):
        difficulty = float(row[0])
        weight = float(row[1])
        topics.append(TopicState(topic_id=f"topic_{idx}", weight=weight, difficulty=difficulty))
    return topics


def main():
    parser = argparse.ArgumentParser(description="Run a greedy Skill Forge simulation")
    parser.add_argument("--days", type=int, default=14)
    parser.add_argument("--daily_minutes", type=int, default=60)
    parser.add_argument("--new_ratio", type=float, default=0.6)
    parser.add_argument("--topics_csv", type=str, default=None, help="CSV with columns: id,weight,difficulty")
    args = parser.parse_args()

    if args.topics_csv:
        topics = load_topics_csv(args.topics_csv)
    else:
        topics = build_topics_from_course_matrix()
    sched = GreedyScheduler(topics, daily_minutes=args.daily_minutes, max_new_ratio=args.new_ratio)

    trajectory = []
    for day in range(args.days):
        minutes_left = args.daily_minutes
        new_used = 0
        total_used = 0
        while True:
            choice = sched.choose(minutes_left, new_used, total_used)
            if choice is None:
                break
            action, topic_id = choice
            sched.step(action, topic_id)
            # spend time
            t = next(x for x in topics if x.topic_id == topic_id)
            minutes_left -= max(1, int(round(12 * (1 + 0.5 * t.difficulty))))
            total_used += 1
            if action == "NEW":
                new_used += 1
        trajectory.append(sched.weighted_mastery())

    print("Weighted mastery by day:")
    for i, v in enumerate(trajectory, 1):
        print(f"Day {i:2d}: {v:.4f}")

    plot_mastery(trajectory, "outputs/mastery.png")
    print("Saved plot to outputs/mastery.png")


if __name__ == "__main__":
    main()
