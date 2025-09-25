"""
This script tests the trained DQN model on a test environment.
"""
# import gymnasium as gym
from stable_baselines3 import DQN
from study_env import StudyEnvironment

# Load trained DQN model
model = DQN.load("dqn_study_model")

# Create environment
env = StudyEnvironment()
obs, _ = env.reset()

print("\n--- DQN ACTIONS & STATE TRACKER ---\n")

for week in range(10):  # First 10 weeks for debugging
    actions = []
    for _ in range(env.total_blocks):
        action, _ = model.predict(obs)  # Get AI's decision
        actions.append(int(action))
        obs, reward, done, _, _ = env.step(action)  # Apply action
        if done:
            break

    print(f"Week {week + 1}:")
    print(f"  DQN Actions Taken: {actions}")
    print(f"  Reward: {reward}")
    if done:
        break  # Stop if environment reaches the max weeks

env.close()
