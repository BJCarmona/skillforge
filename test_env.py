"""
This is a simple test script to demonstrate how to use the StudyEnvironment class.
"""
import numpy as np
from study_env import StudyEnvironment

# Create the environment
env = StudyEnvironment(total_blocks=2, q=0.3)

# Reset the environment
state, _ = env.reset()
print("Initial State:")
print(state)

# Run simulation for 50 weeks; take total_blocks scalar actions per week
num_weeks = 50
for week in range(1, num_weeks + 1):
    actions = []
    for _ in range(env.total_blocks):
        a = np.random.randint(0, env.num_courses)
        actions.append(a)
        next_state, reward, done, _, _ = env.step(a)
        if done:
            break

    if week % 5 == 0:
        print(f"\nWeek {week}:")
        print("Actions Taken:", actions)
        print("Current Reward:", reward)

# Print final understanding levels for all courses
print("\nFinal Understanding Levels:")
print(next_state[:, 0])  # Only print the first column (understanding levels)
