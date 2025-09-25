"""
This script trains a DQN model on a study environment.
"""
# import gymnasium as gym
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import CheckpointCallback
from study_env import StudyEnvironment

# Create the environment
env = StudyEnvironment(total_blocks=2, q=0.3)

# Define DQN hyperparameters
model = DQN(
    "MlpPolicy",
    env,
    verbose=1,
    learning_rate=0.0005,  # Higher learning rate for faster adaptation
    buffer_size=10000,  # Replay buffer to store past experiences
    learning_starts=1000,  # Start training after collecting 1000 experiences
    batch_size=64,  # Number of samples per training step
    tau=1.0,  # Target network update rate (for stability)
    gamma=0.99,  # Discount factor (long-term reward importance)
    exploration_fraction=0.1,  # Percentage of training spent exploring
    exploration_final_eps=0.02,  # Minimum exploration rate
    train_freq=4,  # Train every 4 steps
)

# Callback to save model progress every 50,000 steps
checkpoint = CheckpointCallback(save_freq=50000, save_path="./", name_prefix="dqn_checkpoint")

# Train for 200,000 steps
model.learn(total_timesteps=200000, callback=checkpoint)

# Save final model
model.save("dqn_study_model")

print("Training complete. Model saved as 'dqn_study_model'.")
