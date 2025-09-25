"""
This script tests the trained DQN model against a random agent in the study environment.
"""
# import gymnasium as gym
# import numpy as np
import os
from stable_baselines3 import DQN
from study_env import StudyEnvironment

# Load the trained DQN model if available
if os.path.exists("dqn_study_model.zip"):
    model = DQN.load("dqn_study_model")
else:
    raise FileNotFoundError("dqn_study_model.zip not found. Train with train_dqn.py first.")

# Create test environments
env_dqn = StudyEnvironment(total_blocks=2, q=0.3)
env_random = StudyEnvironment(total_blocks=2, q=0.3)

# Track rewards
dqn_rewards = []
random_rewards = []

# Run one full test episode (100 weeks)
state_dqn, _ = env_dqn.reset()
state_random, _ = env_random.reset()

for week in range(100):
    print(f"Week {week+1}:")

    dqn_weekly_reward = 0
    random_weekly_reward = 0

    for _ in range(env_dqn.total_blocks):  # Both AI and Random pick multiple courses per week
        # DQN Agent Action
        action_dqn, _ = model.predict(state_dqn)
        state_dqn, reward_dqn, done_dqn, _, _ = env_dqn.step(action_dqn)
        dqn_weekly_reward += reward_dqn

        # Random Action
        action_random = env_random.action_space.sample()
        state_random, reward_random, done_random, _, _ = env_random.step(action_random)
        random_weekly_reward += reward_random

    dqn_rewards.append(dqn_weekly_reward)
    random_rewards.append(random_weekly_reward)

    print(f"  DQN Reward: {dqn_weekly_reward:.4f}  |  Random Reward: {random_weekly_reward:.4f}")

    if done_dqn or done_random:
        break  # Stop if episode ends early

# Final Understanding Levels
print("\nFinal Understanding Levels (DQN):")
print(state_dqn[:, 0])  # Print first column (Understanding levels)

print("\nFinal Understanding Levels (Random):")
print(state_random[:, 0])  # Print first column (Understanding levels)

# Compare final total rewards
print(f"\nTotal Reward (DQN): {sum(dqn_rewards):.4f}")
print(f"Total Reward (Random): {sum(random_rewards):.4f}")
