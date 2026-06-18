from stable_baselines3 import PPO

model = PPO.load(
    "oil/pretrained/oil_seed_1_oracle_upgrade_dense_dataset/rl_model_10000000_steps.zip"
)

print("MODEL LOADED")
print(model)