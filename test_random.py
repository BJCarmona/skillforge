"""
This script tests the environment with random choices for 50 weeks.
"""
import numpy as np
from study_env import StudyEnvironment

# Create a new environment
env = StudyEnvironment(total_blocks=2, q=0.3)

# Run one full test episode (100 weeks) with RANDOM scalar actions per block
state, _ = env.reset()
for week in range(100):
    weekly_actions = []
    for _ in range(env.total_blocks):
        action = env.action_space.sample()
        state, reward, done, _, _ = env.step(action)
        weekly_actions.append(action)
        if done:
            break

    print(f"Week {week+1}:")
    print(f"  Actions Taken: {weekly_actions}")
    print(f"  Reward: {reward:.4f}")

    if done:
        break

# Final state (Understanding Levels)
print("\nFinal Understanding Levels:")
print(state[:, 0])  # Print understanding levels
