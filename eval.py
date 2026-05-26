#!/usr/bin/env python
#
# Loads the latest PPO checkpoint from models/Angular/ and runs it inside
# EyeSim for closed-loop evaluation. Used standalone (1 robot) or via
# Sims/Test.sim (5 robots running the same policy concurrently).

from eye import *
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack
import numpy as np
import os

MODELS_DIR = "models/Angular"
CAM_SETTING = QVGA
CAMWIDTH = QVGA_X
CAMHEIGHT = QVGA_Y
DESIRED_CAMHEIGHT = CAMHEIGHT // 2

LINEAR_SPEED_MAX = 500
ANGULAR_SPEED_MAX = 100
MAX_PSD_DIST = 1000.0

# In-sim safety net (training had no clamps; these are deployment-style guards).
EMERGENCY_STOP_DIST = 150
MIN_LINEAR_ACTION = 0.2


class EyeSimEnv(gym.Env):
    """Mirror of the training env, but inference-only: no rewards, no resets."""

    def __init__(self):
        super(EyeSimEnv, self).__init__()
        # Must match the training action space exactly: linear ∈ [0, 1], angular ∈ [-1, 1].
        self.action_space = gym.spaces.Box(
            low=np.array([0.0, -1.0], dtype=np.float32),
            high=np.array([1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )

        img_dim = (CAMWIDTH * 3) + (DESIRED_CAMHEIGHT // 3)
        psd_dim = 40
        self.observation_space = gym.spaces.Box(
            low=0.0, high=1.0, shape=(img_dim + psd_dim,), dtype=np.float32
        )

    def reset(self, *, seed=None, options=None):
        return self.get_obs(), {}

    def step(self, action):
        dist_mm = PSDGet(1)

        raw_lin = float(action[0])
        raw_ang = float(action[1])

        # Force a small forward creep so the policy can never deadlock at v=0.
        if 0.0 <= raw_lin < MIN_LINEAR_ACTION:
            raw_lin = MIN_LINEAR_ACTION

        lin_cmd = raw_lin * LINEAR_SPEED_MAX
        ang_cmd = raw_ang * ANGULAR_SPEED_MAX

        # Front-PSD emergency brake.
        if 0 < dist_mm < EMERGENCY_STOP_DIST:
            lin_cmd = 0

        VWSetSpeed(int(lin_cmd), int(ang_cmd))

        return self.get_obs(), 0.0, False, False, {}

    def get_obs(self):
        image = CAMGetGray()
        img_arr = np.asarray(image, dtype=np.uint8).reshape((CAMHEIGHT, CAMWIDTH))
        cropped = img_arr[DESIRED_CAMHEIGHT:, :]

        h_seg = cropped.shape[0] // 3
        top = cropped[0:h_seg, :]
        mid = cropped[h_seg:2 * h_seg, :]
        bot = cropped[2 * h_seg:, :]

        norm_col = 255.0 * h_seg
        col_vec = np.concatenate([
            np.sum(top, axis=0) / norm_col,
            np.sum(mid, axis=0) / norm_col,
            np.sum(bot, axis=0) / norm_col,
        ])

        norm_row = 255.0 * CAMWIDTH
        row_vec = np.sum(bot, axis=1) / norm_row

        dist = min(PSDGet(1), MAX_PSD_DIST) / MAX_PSD_DIST
        psd_vec = np.full(40, dist, dtype=np.float32)

        return np.concatenate([col_vec, row_vec, psd_vec]).astype(np.float32)


def _pick_latest_checkpoint():
    if not os.path.exists(MODELS_DIR):
        print(f"Error: {MODELS_DIR} not found. Train a model first.")
        return None

    files = [f for f in os.listdir(MODELS_DIR)
             if f.startswith("angular_model_") and f.endswith(".zip")]
    if not files:
        print("No checkpoints found in", MODELS_DIR)
        return None

    try:
        return max(files, key=lambda x: int(x.split("_")[2].split(".")[0]))
    except (ValueError, IndexError):
        print("Checkpoint filename format error.")
        return None


def main():
    CAMInit(CAM_SETTING)

    latest = _pick_latest_checkpoint()
    if latest is None:
        return

    model_path = os.path.join(MODELS_DIR, latest)
    print(f"Loading: {latest}")
    try:
        model = PPO.load(model_path, device="cpu")
    except Exception as e:
        print(f"Load failed: {e}")
        return

    env_id = "EyeSim_Eval"
    if env_id not in gym.registry:
        gym.register(id=env_id, entry_point="__main__:EyeSimEnv")
    env = gym.make(env_id)
    env = DummyVecEnv([lambda: env])
    env = VecFrameStack(env, n_stack=4)

    obs = env.reset()
    print("RUNNING — Ctrl+C to stop.")

    try:
        while True:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, _, _ = env.step(action)
    except KeyboardInterrupt:
        VWSetSpeed(0, 0)
        print("\nStopped.")


if __name__ == "__main__":
    main()
