#!/usr/bin/env python3
#
# On-robot inference loop.
# Pipeline:
#   raw QVGA grayscale frame
#     -> CLAHE                (local contrast normalisation, kills uneven lighting)
#     -> Gaussian blur        (suppress amplified sensor noise)
#     -> Adaptive thresholding (robust binary track extraction)
#     -> Morphological close + open (remove residual speckle / holes)
#     -> centre crop + horizontal stretch back to 320 px
#     -> lower-half ROI, top 1/6 blacked out (physical mask for ceiling glare)
#     -> 1D projection features identical to training
#     -> 4-frame stack
#     -> ONNX policy
#     -> (linear, angular) clamped + |w| <= v kinematic guard + PSD AEB

import os
import ctypes
import numpy as np
import cv2
import onnxruntime as ort
from eye import *

MODEL_PATH = "angular_model_final.onnx"

CAMWIDTH = 320
CAMHEIGHT = 240
DESIRED_CAMHEIGHT = 120

# Lighting compensation
CLAHE_LIMIT = 2.0
CLAHE_GRID = (8, 8)
ADAPTIVE_BLOCK_SIZE = 41
ADAPTIVE_C = -10

# Centre-crop the QVGA frame and stretch back to the full width — discards
# lens distortion at the edges where the track rarely appears.
CROP_WIDTH = 240
CROP_START_X = (CAMWIDTH - CROP_WIDTH) // 2

# Physical-robot speed mappings (different units from the simulator's 500/100).
LINEAR_SPEED_MAX = 40
ANGULAR_SPEED_MAX = 40

# PSD upper bound and emergency-brake distance, in millimetres.
MAX_PSD_DIST = 2000.0
EMERGENCY_STOP_DIST = 200
MIN_LINEAR_ACTION = 0.2

OBS_DIM = (320 * 3) + (DESIRED_CAMHEIGHT // 3) + 40
STACK_SIZE = 4

clahe = cv2.createCLAHE(clipLimit=CLAHE_LIMIT, tileGridSize=CLAHE_GRID)


class FrameStacker:
    """Rolling buffer that reproduces SB3's VecFrameStack ordering."""

    def __init__(self, obs_dim, stack_size):
        self.obs_dim = obs_dim
        self.stack_size = stack_size
        self.stacked_obs = np.zeros((1, obs_dim * stack_size), dtype=np.float32)

    def reset(self, initial_obs):
        for _ in range(self.stack_size):
            self.update(initial_obs)

    def update(self, new_obs):
        self.stacked_obs[0, :-self.obs_dim] = self.stacked_obs[0, self.obs_dim:]
        self.stacked_obs[0, -self.obs_dim:] = new_obs
        return self.stacked_obs


def get_single_observation():
    raw_bytes = CAMGetGray()
    if isinstance(raw_bytes, (bytes, bytearray)):
        img_arr = np.frombuffer(raw_bytes, dtype=np.uint8).reshape((CAMHEIGHT, CAMWIDTH))
    else:
        img_arr = np.asarray(raw_bytes, dtype=np.uint8).reshape((CAMHEIGHT, CAMWIDTH))

    enhanced = clahe.apply(img_arr)
    blurred = cv2.GaussianBlur(enhanced, (5, 5), 0)
    binary = cv2.adaptiveThreshold(
        blurred, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        ADAPTIVE_BLOCK_SIZE, ADAPTIVE_C,
    )
    kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    closed = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel_close)
    kernel_open = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    img_processed = cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel_open)

    # Centre-crop horizontally then stretch back so the network sees the same
    # field of view it was trained on.
    center_crop = img_processed[:, CROP_START_X:CROP_START_X + CROP_WIDTH]
    img_corrected = cv2.resize(
        center_crop, (CAMWIDTH, CAMHEIGHT), interpolation=cv2.INTER_LINEAR
    )

    cropped = img_corrected[DESIRED_CAMHEIGHT:, :].copy()

    # Force-black the top 1/6 of the ROI to kill ceiling reflections that
    # adaptive thresholding sometimes lets through.
    blackout_height = cropped.shape[0] // 6
    cropped[0:blackout_height, :] = 0

    # Best-effort LCD preview — silently ignore any LCD I/O error.
    try:
        cropped_display = cropped if cropped.flags["C_CONTIGUOUS"] else np.ascontiguousarray(cropped)
        LCDImageGray(cropped_display.ctypes.data_as(ctypes.POINTER(ctypes.c_byte)))
    except Exception:
        pass

    h_seg = cropped.shape[0] // 3
    top_seg = cropped[0:h_seg, :]
    mid_seg = cropped[h_seg:2 * h_seg, :]
    bot_seg = cropped[2 * h_seg:, :]

    norm_col = 255.0 * h_seg
    col_vec = np.concatenate([
        np.sum(top_seg, axis=0) / norm_col,
        np.sum(mid_seg, axis=0) / norm_col,
        np.sum(bot_seg, axis=0) / norm_col,
    ])

    norm_row = 255.0 * CAMWIDTH
    row_vec = np.sum(bot_seg, axis=1) / norm_row

    # PSD: invalid / out-of-range readings collapse to the maximum distance,
    # so the network sees "no obstacle" instead of garbage.
    try:
        raw_dist = PSDGet(1)
    except Exception:
        raw_dist = MAX_PSD_DIST

    if raw_dist <= 0 or raw_dist > MAX_PSD_DIST:
        raw_dist = MAX_PSD_DIST

    dist_norm = raw_dist / MAX_PSD_DIST
    psd_vec = np.full(40, dist_norm, dtype=np.float32)

    return np.concatenate([col_vec, row_vec, psd_vec]).astype(np.float32), raw_dist


def execute_action(action, raw_dist_mm):
    raw_lin = float(np.clip(action[0], 0.0, 1.0))
    raw_ang = float(np.clip(action[1], -1.0, 1.0))

    # Never command exactly v=0 — guarantees the policy can keep correcting.
    if 0.0 <= raw_lin < MIN_LINEAR_ACTION:
        raw_lin = MIN_LINEAR_ACTION

    lin_cmd = raw_lin * LINEAR_SPEED_MAX
    ang_cmd = raw_ang * ANGULAR_SPEED_MAX

    # Hardware-side anti-slip clamp: never let |angular| exceed linear.
    # The reward shaping already pushes the policy this way; this is just a
    # safety net for any residual policy mistake on the physical chassis.
    if abs(ang_cmd) > lin_cmd:
        ang_cmd = lin_cmd if ang_cmd > 0 else -lin_cmd

    # Automatic Emergency Brake based on the front PSD.
    if 0 < raw_dist_mm <= EMERGENCY_STOP_DIST:
        print(f"STOP! Dist={raw_dist_mm}")
        lin_cmd = 0
        ang_cmd = 0

    VWSetSpeed(int(lin_cmd), int(ang_cmd))
    print(f"Act: L={raw_lin:.2f} A={raw_ang:.2f} | "
          f"Cmd: Lin={int(lin_cmd)} Ang={int(ang_cmd)} | Dist={raw_dist_mm}")


def main():
    print(">>> Initializing...")
    CAMInit(QVGA)
    LCDImageStart(0, 0, CAMWIDTH, DESIRED_CAMHEIGHT)

    if not os.path.exists(MODEL_PATH):
        print(f"Error: {MODEL_PATH} not found!")
        return

    print(f">>> Loading ONNX: {MODEL_PATH}")
    try:
        session = ort.InferenceSession(MODEL_PATH)
        input_name = session.get_inputs()[0].name
        output_name = session.get_outputs()[0].name
    except Exception as e:
        print(f"Load failed: {e}")
        return

    stacker = FrameStacker(obs_dim=OBS_DIM, stack_size=STACK_SIZE)
    first_obs, _ = get_single_observation()
    stacker.reset(first_obs)

    print("\n>>> RUNNING — Ctrl+C to stop.\n")

    try:
        while True:
            current_obs, dist_mm = get_single_observation()
            input_data = stacker.update(current_obs)
            outputs = session.run([output_name], {input_name: input_data})
            action = outputs[0][0]
            execute_action(action, dist_mm)
            OSWait(200)
    except KeyboardInterrupt:
        print("\nStopped.")
        VWSetSpeed(0, 0)


if __name__ == "__main__":
    main()
