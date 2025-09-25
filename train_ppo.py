"""
This script trains a PPO model to learn the optimal study schedule for a student.
"""
# import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from study_env import StudyEnvironment

# Create the environment
env = StudyEnvironment(total_blocks=2, q=0.3)  # Training with 2 blocks per week & q=0.3

# Define PPO hyperparameters for more stable learning
model = PPO(
    "MlpPolicy",
    env,
    verbose=1,
    learning_rate=0.0001,  # Smaller learning rate for better long-term learning
    batch_size=128,  # Larger batch size for more stable updates
    n_steps=2048,  # More steps per update to learn from more data
    gamma=0.99,  # Discount factor (long-term reward importance)
)

# Callback to save model progress every 10,000 steps
checkpoint = CheckpointCallback(save_freq=50000, save_path="./", name_prefix="ppo_checkpoint")

# Train for 100,000 steps (10x longer training)
model.learn(total_timesteps=200000, callback=checkpoint)

# Save final model
model.save("ppo_study_model")

print("Training complete. Model saved as 'ppo_study_model_v2'.")
