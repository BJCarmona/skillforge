"""
This script trains an A2C model to learn the optimal study schedule for a student.
"""
# import gymnasium as gym
from stable_baselines3 import A2C
from stable_baselines3.common.callbacks import CheckpointCallback
from study_env import StudyEnvironment

# Create the environment
env = StudyEnvironment(total_blocks=2, q=0.3)  # Training with 2 blocks per week & q=0.3

# Define A2C hyperparameters
model = A2C(
    "MlpPolicy",
    env,
    verbose=1,
    learning_rate=0.0003,  # Adaptive learning rate
    gamma=0.99,  # Long-term reward discount
    n_steps=5,  # A2C requires shorter steps than PPO
    ent_coef=0.01,  # Encourage exploration
)

# Callback to save model progress every 10,000 steps
checkpoint = CheckpointCallback(save_freq=50000, save_path="./", name_prefix="a2c_checkpoint")

# Train for 100,000 steps
model.learn(total_timesteps=200000, callback=checkpoint)

# Save final model
model.save("a2c_study_model")

print("Training complete. Model saved as 'a2c_study_model'.")
