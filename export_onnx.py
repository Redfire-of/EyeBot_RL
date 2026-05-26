#!/usr/bin/env python
#
# Exports the most recent PPO checkpoint in models/Angular/ to ONNX (~2 MB),
# ready to be copied to deploy/ and shipped to the Raspberry Pi.

import os
import numpy as np
import torch
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack

MODELS_DIR = "models/Angular"
OUTPUT_NAME = "angular_model_final.onnx"


class DummyEyeSimEnv(gym.Env):
    """Stub env that matches the training observation / action shapes."""

    def __init__(self):
        super().__init__()
        self.action_space = gym.spaces.Box(
            low=np.array([0.0, -1.0], dtype=np.float32),
            high=np.array([1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )
        obs_dim = (320 * 3) + (120 // 3) + 40   # 960 + 40 + 40 = 1040
        self.observation_space = gym.spaces.Box(
            low=0.0, high=1.0, shape=(obs_dim,), dtype=np.float32
        )

    def reset(self, seed=None, options=None):
        return np.zeros(self.observation_space.shape, dtype=np.float32), {}

    def step(self, action):
        return (np.zeros(self.observation_space.shape, dtype=np.float32),
                0.0, False, False, {})


def main():
    if not os.path.exists(MODELS_DIR):
        print(f"Error: {MODELS_DIR} not found.")
        return

    files = [f for f in os.listdir(MODELS_DIR)
             if f.startswith("angular_model_") and f.endswith(".zip")]
    if not files:
        print("No checkpoints found.")
        return

    try:
        latest = max(files, key=lambda x: int(x.split("_")[2].split(".")[0]))
    except (ValueError, IndexError):
        print("Checkpoint filename format error.")
        return

    model_path = os.path.join(MODELS_DIR, latest)
    print(f"Loading latest checkpoint: {latest}")

    env = DummyEyeSimEnv()
    env = DummyVecEnv([lambda: env])
    env = VecFrameStack(env, n_stack=4)

    # Force CPU so the export is portable to the Raspberry Pi runtime.
    try:
        model = PPO.load(model_path, env=env, device="cpu")
    except Exception as e:
        print(f"Load failed: {e}")
        return

    policy = model.policy
    policy.to("cpu")

    obs_dim = env.observation_space.shape[0]      # 4160 (1040 * 4 frame stack)
    dummy_input = torch.randn(1, obs_dim, device="cpu")
    print(f"Input shape: {dummy_input.shape}")

    print(f"Exporting to {OUTPUT_NAME} ...")
    torch.onnx.export(
        policy,
        dummy_input,
        OUTPUT_NAME,
        opset_version=11,
        input_names=["input"],
        output_names=["action", "value", "log_prob"],
        dynamic_axes={"input": {0: "batch_size"}, "action": {0: "batch_size"}},
    )

    print(f"ONNX model saved to: {os.path.abspath(OUTPUT_NAME)}")


if __name__ == "__main__":
    main()
