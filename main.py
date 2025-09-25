from study_env import StudyEnvironment

# Minimal sanity check for StudyEnvironment
env = StudyEnvironment(total_blocks=2, q=0.3, horizon_weeks=10)
obs, _ = env.reset()

print("StudyEnvironment created.")
print("Initial understanding (first 5 rows):")
print(obs[:5, :])

for week in range(3):
    # choose first course repeatedly as a smoke test
    obs, reward, done, _, _ = env.step(0)
    print(f"Week {week+1}: reward={reward:.4f}")
    if done:
        break
