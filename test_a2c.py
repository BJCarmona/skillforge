"""
This script tests the trained A2C model on a test environment.
"""
# import gymnasium as gym
from stable_baselines3 import A2C
from study_env import StudyEnvironment

# Load the trained A2C model
model = A2C.load("a2c_study_model")

# Create a test environment
env = StudyEnvironment(total_blocks=2, q=0.3)

# Run one full test episode (100 weeks); take total_blocks actions per week
state, _ = env.reset()
for week in range(100):
    actions = []
    for _ in range(env.total_blocks):
        action, _ = model.predict(state)
        state, reward, done, _, _ = env.step(action)
        actions.append(int(action))
        if done:
            break

    print(f"Week {week+1}:")
    print(f"  Actions Taken: {actions}")
    print(f"  Reward: {reward:.4f}")

    if done:
        break  # Stop if the episode ends early

# Final state (Understanding Levels)
print("\nFinal Understanding Levels:")
print(state[:, 0])  # Print the first column (Understanding levels)
