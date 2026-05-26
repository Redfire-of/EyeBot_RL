#!/usr/bin/env python

# IMPORTS ------------------------------------------------------------------------------------------------------------

from eye import *
import gymnasium as gym
from helpers import *
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack
import math
import random
import numpy as np
import os
import ctypes
import cv2

# GLOBAL VARIABLES ---------------------------------------------------------------------------------------------------

# Constants for camera settings
CAM_SETTING = QVGA
CAMWIDTH = QVGA_X
CAMHEIGHT = QVGA_Y

LCD_Right_Print = 52

# Whether to use binary or RGB image processing
binary = False 

# Directory paths for saving models and logs
if binary: models_dir = f"models/Binary_Angular"
else: models_dir = f"models/Angular"
if binary: logdir = f"logs/Binary_Angular"
else: logdir = f"logs/Angular"

# Check if the models directory exists, if not create it
if not os.path.exists(models_dir):
    os.makedirs(models_dir)

# Check if the logs directory exists, if not create it
if not os.path.exists(logdir):
    os.makedirs(logdir)

# Algorithm used for training
algorithm = "PPO" 
policy_network = "MlpPolicy" 

# Training parameters
learning_rate = 0.0003 
n_steps = 4096         
batch_size = 128       

# Speed parameters (mm/s and deg/s respectively)
LINEAR_SPEED_MAX = 500
ANGULAR_SPEED_MAX = 100

# Safety Distance for Lead Vehicle Training (mm)
SAFETY_DISTANCE = 300  

# Camera processing parameters
threshold = 110
DESIRED_CAMHEIGHT = CAMHEIGHT // 2 # 120 pixels high

# Only the front (index 1) PSD is used as a feature.
NUM_PSD_SENSORS = 6
MAX_PSD_DIST = 1000.0

# --- Visual Domain Randomization ---
# During training we inject random white-pixel noise into the simulated ROI to
# mimic the residual specular reflections that survive the on-robot CLAHE +
# adaptive-threshold pipeline. This forces the MLP to ignore local feature
# glitches and is critical for Zero-Shot Sim-to-Real transfer.
DR_NOISE_ENABLED = True          # turn off only for debugging the clean image
DR_SALT_PROB = 0.015             # per-pixel probability of being forced to 255
DR_GAUSS_STD = 8.0               # std of additive Gaussian brightness noise
DR_BLOB_COUNT_RANGE = (0, 4)     # number of larger circular highlight blobs / frame
DR_BLOB_RADIUS_RANGE = (2, 6)    # blob radius range, in pixels

# TRACK COMMUNICATION FUNCTION ---------------------------------------------------------------------------------------

def update_track_file(track_name):
    try:
        with open("current_track.txt", "w") as f:
            f.write(track_name)
    except Exception as e:
        print(f"Error writing track file: {e}")

# INITIALISING TRACK ---------------------------------------------------------------------------------------------------

left_lane = []
left_centroids = []
right_lane = []
right_centroids = []

total_tracks = 2

def set_track(track=1):
    global left_lane
    global left_centroids
    global right_lane
    global right_centroids
    
    track_name_prefix = ""

    if track == 1:
        left_lane = load_map_points("Map_points/Track_1/left_lane.txt")
        left_centroids = load_map_points("Map_points/Track_1/left_centroids.txt")
        right_lane = load_map_points("Map_points/Track_1/right_lane.txt")
        right_centroids = load_map_points("Map_points/Track_1/right_centroids.txt")
        track_name_prefix = "T1"

    elif track == 2:
        left_lane = load_map_points("Map_points/Track_2/left_lane.txt")
        left_centroids = load_map_points("Map_points/Track_2/left_centroids.txt")
        right_lane = load_map_points("Map_points/Track_2/right_lane.txt")
        right_centroids = load_map_points("Map_points/Track_2/right_centroids.txt")
        track_name_prefix = "T2"

        for name in ["left_lane", "right_lane"]:
            globals()[name] = [(x + 4875, y) for (x, y) in globals()[name]]
        for name in ["left_centroids", "right_centroids"]:
            globals()[name] = [(x + 4875, y, phi) for (x, y, phi) in globals()[name]]
    
    update_track_file(f"{track_name_prefix}_LEFT")

set_track()


# GYMNASIUM ENVIRONMENT --------------------------------------------------------------------------------------------------------

class EyeSimEnv(gym.Env):
    
    def __init__(self):
        super(EyeSimEnv, self).__init__()
        low = np.array([0.0, -1.0], dtype=np.float32)
        high = np.array([1.0, 1.0], dtype=np.float32)

        self.action_space = gym.spaces.Box(low=low, high=high, dtype=np.float32) 

        # Observation = column sums of three vertical bands (3 * 320 = 960)
        #             + row sums of the bottom band (120/3 = 40)
        #             + the front PSD reading broadcast 40 times (40)
        # Total = 1040 floats per frame; VecFrameStack stacks 4 frames → 4160.
        self.img_col_dim = CAMWIDTH * 3
        self.img_row_dim = DESIRED_CAMHEIGHT // 3
        self.psd_input_dim = 1
        self.psd_repeat = 40
        self.obs_dim = self.img_col_dim + self.img_row_dim + (self.psd_input_dim * self.psd_repeat)
        
        self.observation_space = gym.spaces.Box(low=0.0, high=1.0, shape=(self.obs_dim,), dtype=np.float32)
        
        self.current_centroid = 0
        self.next_centroid = 0
        self.current_polygon = np.array([])
        self.next_polygon = np.array([])
        self.current_lane = left_lane
        self.current_centroids = left_centroids
        self.update_polygon()
        self.finish_centroid = len(self.current_centroids) - 1 
        self.current_track = 1
        self.lap_count = 0
        
        # Previous-frame action, used to compute the smoothness penalty.
        self.previous_raw_action = np.zeros(2, dtype=np.float32)
        
        self.total_resets = 0

        self.new_reset_point = (self.current_centroids[self.current_centroid][0],
                            self.current_centroids[self.current_centroid][1],
                            self.current_centroids[self.current_centroid][2],
                            self.current_centroid) 
        self.reset_point = (self.current_centroids[self.current_centroid][0],
                            self.current_centroids[self.current_centroid][1],
                            self.current_centroids[self.current_centroid][2],
                            self.current_centroid) 
        self.timesteps = 0
        self.prev_dist_to_next = 0.0
        
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed, options=options)
        self.eyesim_reset()
        observation = self.eyesim_get_observation_vector() 
        info = {}
        return observation, info

    def step(self, action):
        self.timesteps += 1

        linear_action = action[0]
        angular_action = action[1]

        current_position, next_position = self.eyesim_get_position() 
        self.eyesim_set_robot_speed(linear_action, angular_action) 

        observation = self.eyesim_get_observation_vector() 

        # --- DISTANCE CHECK ---
        [r1x, r1y, _, _] = SIMGetRobot(1)
        [r2x, r2y, _, _] = SIMGetRobot(2)
        dist_to_lead = math.sqrt((r1x.value - r2x.value)**2 + (r1y.value - r2y.value)**2)
        
        too_close = False
        if dist_to_lead < SAFETY_DISTANCE:
            too_close = True

        nx, ny, _ = self.current_centroids[self.next_centroid]
        dist_to_current_target = math.sqrt((r1x.value - nx)**2 + (r1y.value - ny)**2)

        if too_close:
            reward = -20.0
            done = True
            self.total_resets += 1 
        else:
            reward = self.calculate_drive_reward(current_position, next_position, action, dist_to_lead, dist_to_current_target) 
            done = self.is_done(current_position, next_position)

        truncated = False
        
        [r1x, r1y, _, _] = SIMGetRobot(1) 
        nx_new, ny_new, _ = self.current_centroids[self.next_centroid]
        self.prev_dist_to_next = math.sqrt((r1x.value - nx_new)**2 + (r1y.value - ny_new)**2)

        kinematic_excess_dbg = max(0.0, abs(float(action[1])) - float(action[0]))
        info = {"Reward": reward,
                "Current_Centroid": self.current_centroid,
                "Current_Lane": "left_lane" if self.current_lane == left_lane else "right_lane",
                "reset_point": self.reset_point,
                "new_reset_point": self.new_reset_point,
                "dist_to_lead": dist_to_lead,
                "kinematic_excess": kinematic_excess_dbg}

        if self.timesteps >= n_steps:
            self.timesteps = 0
            VWSetSpeed(0,0)

        # Copy (not alias) so the smoothness penalty next step is correct
        # even if SB3 reuses the buffer.
        self.previous_raw_action = np.array(action, dtype=np.float32, copy=True)

        return observation, reward, done, truncated, info

    def calculate_drive_reward(self, current_position, next_position, action, dist_to_lead, dist_to_current_target):
        progress = self.prev_dist_to_next - dist_to_current_target
        reward_progress = progress * 0.02 

        reward_speed = action[0] * 0.02
        reward_time = -0.01 
        
        TARGET_MIN = 500
        TARGET_MAX = 900
        reward_dist_keep = 0.0
        
        if dist_to_lead < SAFETY_DISTANCE: 
            reward_dist_keep = -0.1
        elif TARGET_MIN <= dist_to_lead <= TARGET_MAX:
            reward_dist_keep = 0.1 
        elif dist_to_lead > TARGET_MAX:
            reward_dist_keep = 0.1 * math.exp(-(dist_to_lead - TARGET_MAX) / 1000.0)
        else: 
            ratio = (dist_to_lead - SAFETY_DISTANCE) / (TARGET_MIN - SAFETY_DISTANCE)
            ratio = max(0.0, min(1.0, ratio))            
            penalty = -0.1 * (1.0 - ratio)
            reward_dist_keep = penalty

        # R_smoothness = -0.1 * L1(action_t - action_{t-1})
        # Suppresses high-frequency oscillation (weaving on straights).
        action_diff = np.abs(action - self.previous_raw_action).sum()
        reward_smooth = -0.1 * action_diff

        # R_kinematic = -0.05 * max(0, |A_angular| - A_linear)
        # The differential-drive chassis loses grip when commanded angular
        # velocity exceeds forward velocity, so we penalise that excess.
        # The network ends up learning "sharp turns need forward momentum".
        kinematic_excess = max(0.0, abs(float(action[1])) - float(action[0]))
        reward_kinematic = -0.05 * kinematic_excess

        total_dense_reward = (reward_progress + reward_speed + reward_time
                              + reward_dist_keep + reward_smooth + reward_kinematic)
        
        if next_position > 0:
            reward = 5.0
            if self.new_reset_point[3] < self.current_centroid: 
                self.reset_point = self.new_reset_point
                self.new_reset_point = (SIMGetRobot(1)[0].value, SIMGetRobot(1)[1].value, abs(360 - SIMGetRobot(1)[3].value)-180, self.current_centroid)
                self.total_resets = 0
            elif self.new_reset_point[3] == self.current_centroid: 
                self.new_reset_point = (SIMGetRobot(1)[0].value, SIMGetRobot(1)[1].value, abs(360 - SIMGetRobot(1)[3].value)-180, self.current_centroid)

            if self.total_resets >= 5:
                self.new_reset_point = (self.current_centroids[self.current_centroid][0], self.current_centroids[self.current_centroid][1], self.current_centroids[self.current_centroid][2], self.current_centroid)
                self.reset_point = self.new_reset_point
                self.total_resets = 0

            self.current_centroid = self.current_centroid + 1

            if self.current_centroid == len(self.current_centroids) - 1: reward += 5.0
            self.update_polygon()

            return reward + total_dense_reward
        
        elif current_position < 0 and next_position < 0: 
            return -10.0
        
        else:
            return total_dense_reward

    def is_done(self, current_position, next_position):
        if (current_position == -1 and next_position == -1) or self.lap_check(): 
            self.total_resets += 1
            return True
        else: 
            return False

    def lap_check(self):
        if self.current_centroid == self.finish_centroid:
            self.lap_count += 1
            if self.lap_count == 2:
                if self.current_track == 1:
                    LCDSetPrintf(2,LCD_Right_Print,"setting track 2      ")
                    set_track(2)
                    self.current_track = 2
                else:
                    LCDSetPrintf(2,LCD_Right_Print,"setting track 1      ")
                    set_track(1)
                    self.current_track = 1
                self.lap_count = 0
            return True
        else:
            return False

    def eyesim_set_robot_speed(self, linear_action, angular_action): 
        VWSetSpeed(round(LINEAR_SPEED_MAX*linear_action),round(ANGULAR_SPEED_MAX*angular_action)) 

    def eyesim_get_observation_vector(self):
        # 1. Grab the latest grayscale frame and keep only the lower half
        #    (the upper half is wall / horizon).
        image = CAMGetGray()
        img_arr = np.asarray(image, dtype=np.uint8).reshape((CAMHEIGHT, CAMWIDTH))
        cropped = img_arr[DESIRED_CAMHEIGHT:, :]

        # 1b. Domain randomization: inject white noise + reflective blobs in
        #     simulation so the policy is robust to the residual specular
        #     speckle the real-robot CV pipeline cannot fully remove.
        if DR_NOISE_ENABLED:
            cropped = self._apply_domain_randomization(cropped)

        LCDImageGray(cropped.ctypes.data_as(ctypes.POINTER(ctypes.c_byte)))

        h_segment = cropped.shape[0] // 3   # 40
        top_seg = cropped[0:h_segment, :]
        mid_seg = cropped[h_segment:2 * h_segment, :]
        bot_seg = cropped[2 * h_segment:, :]

        # 2. Column sums of each band, normalised to [0, 1] (3 * 320 = 960 dims).
        norm_factor_col = 255.0 * h_segment
        top_sum = np.sum(top_seg, axis=0) / norm_factor_col
        mid_sum = np.sum(mid_seg, axis=0) / norm_factor_col
        bot_sum = np.sum(bot_seg, axis=0) / norm_factor_col
        image_col_vector = np.concatenate((top_sum, mid_sum, bot_sum))

        # 3. Row sums of the bottom band → 40-dim vector capturing
        #    starting lines / intersection bars.
        norm_factor_row = 255.0 * CAMWIDTH
        bot_row_sum = np.sum(bot_seg, axis=1) / norm_factor_row

        # 4. Front PSD distance, normalised and broadcast 40× so it isn't
        #    swallowed by the much larger visual feature block.
        dist_mm = PSDGet(1)
        norm_dist = min(dist_mm, MAX_PSD_DIST) / MAX_PSD_DIST
        psd_repeated_vector = np.full(self.psd_repeat, norm_dist, dtype=np.float32)

        # 5. Concatenate: [ cols(960) | rows(40) | psd_x40(40) ] = 1040 dims.
        full_observation = np.concatenate((image_col_vector, bot_row_sum, psd_repeated_vector))
        return full_observation.astype(np.float32)

    def _apply_domain_randomization(self, gray_img):
        # Apply three independent perturbations to the 120×320 grayscale ROI:
        #   1) Additive Gaussian brightness noise — mimics camera base noise
        #   2) Salt noise (random pixels forced to 255) — fine specular speckle
        #   3) Random filled circles at 255 — larger reflective blobs
        img = gray_img.astype(np.int16)
        h, w = img.shape

        if DR_GAUSS_STD > 0:
            gauss = np.random.normal(0.0, DR_GAUSS_STD, size=(h, w))
            img = img + gauss.astype(np.int16)

        if DR_SALT_PROB > 0:
            salt_mask = np.random.random((h, w)) < DR_SALT_PROB
            img[salt_mask] = 255

        n_blobs = np.random.randint(DR_BLOB_COUNT_RANGE[0], DR_BLOB_COUNT_RANGE[1] + 1)
        for _ in range(n_blobs):
            cx = np.random.randint(0, w)
            cy = np.random.randint(0, h)
            r = np.random.randint(DR_BLOB_RADIUS_RANGE[0], DR_BLOB_RADIUS_RANGE[1] + 1)
            cv2.circle(img, (cx, cy), r, 255, thickness=-1)

        np.clip(img, 0, 255, out=img)
        return np.ascontiguousarray(img.astype(np.uint8))

    def update_polygon(self):
        self.current_polygon = np.array([
            self.current_lane[self.current_centroid*2],
            self.current_lane[self.current_centroid*2+1],
            self.current_lane[(self.current_centroid*2+3)],
            self.current_lane[(self.current_centroid*2+2)]
        ], np.int32)

        self.next_centroid = (self.current_centroid + 1) % len(self.current_centroids)

        self.next_polygon = np.array([
            self.current_lane[self.next_centroid*2],
            self.current_lane[self.next_centroid*2+1],
            self.current_lane[(self.next_centroid*2+3)],
            self.current_lane[(self.next_centroid*2+2)]
        ], np.int32)

    def eyesim_get_position(self): 
        [x,y,_,_] = SIMGetRobot(1)
        point = (x.value, y.value)
        self.current_polygon = self.current_polygon.reshape((-1, 1, 2))
        self.next_polygon = self.next_polygon.reshape((-1, 1, 2))
        current_result = cv2.pointPolygonTest(self.current_polygon, point, False)
        next_result = cv2.pointPolygonTest(self.next_polygon, point, False)
        return current_result, next_result

    def eyesim_reset(self):
        VWSetSpeed(0, 0)

        # Clear the smoothness-penalty history at the start of each episode.
        self.previous_raw_action = np.zeros(2, dtype=np.float32)
        
        current_track_name = f"T{self.current_track}_LEFT" 
        
        if self.current_centroid == self.finish_centroid: 
            if self.current_lane == left_lane:
                self.current_lane = right_lane
                self.current_centroids = right_centroids
                current_track_name = f"T{self.current_track}_RIGHT" 
            else:
                self.current_lane = left_lane
                self.current_centroids = left_centroids
                current_track_name = f"T{self.current_track}_LEFT" 

            self.current_centroid = 0 
            self.finish_centroid = len(self.current_centroids) - 1 

            self.reset_point = (self.current_centroids[self.current_centroid][0],
                                self.current_centroids[self.current_centroid][1],
                                self.current_centroids[self.current_centroid][2],
                                self.current_centroid)
            
            self.new_reset_point = (self.current_centroids[self.current_centroid][0],
                                self.current_centroids[self.current_centroid][1],
                                self.current_centroids[self.current_centroid][2],
                                self.current_centroid)
            
            update_track_file(current_track_name)
        
        x, y, phi, reset_centroid = self.reset_point
        self.current_centroid = reset_centroid
        SIMSetRobot(1, x, y, 10, phi + 180) 

        gap = random.randint(2, 4) 
        lead_index = (self.current_centroid + gap) % len(self.current_centroids)
        lx, ly, lphi = self.current_centroids[lead_index]
        SIMSetRobot(2, lx, ly, 10, lphi + 180) 

        self.update_polygon()
        
        [r1x, r1y, _, _] = SIMGetRobot(1)
        nx, ny, _ = self.current_centroids[self.next_centroid]
        self.prev_dist_to_next = math.sqrt((r1x.value - nx)**2 + (r1y.value - ny)**2)

# INITIALIZE ----------------------------------------------------------------------------------------------------------------

env_id = "gymnasium_env/AngularEnv"

if env_id not in gym.registry:
    gym.register(
        id=env_id,
        entry_point="__main__:EyeSimEnv",   # __main__ so the script name can change freely
    )

def make_stacked_env():
    env = gym.make(env_id)
    env = DummyVecEnv([lambda: env]) 
    env = VecFrameStack(env, n_stack=4) 
    return env

# TEST ----------------------------------------------------------------------------------------------------------------

def test(): 
    test_env = make_stacked_env()
    obs = test_env.reset()
    
    while True:
        LCDMenu("-", "-", "-", "Stop")
        key = KEYRead()
        
        action = [test_env.action_space.sample()] 
        obs, reward, done, info = test_env.step(action)
        
        current_info = info[0]
        
        print(f"R: {reward[0]:.2f}, Act: {action[0]}, Dist: {int(current_info['dist_to_lead'])}")

        if done[0]: 
            pass

        if key == KEY4:
            VWSetSpeed(0,0)
            LCDClear()
            test_env.close() 
            break

# TRAIN ---------------------------------------------------------------------------------------------------------------

def train(): 
    env = make_stacked_env()

    model = PPO(policy_network, env=env, verbose=1, tensorboard_log=logdir, 
                n_steps=n_steps, batch_size=batch_size,
                learning_rate=learning_rate, 
                ent_coef=0.01, 
                gamma=0.995,
                use_sde=False) 

    new_iteration = 0
    training_count = 1
    while True:
        LCDMenu("Train", "Set Training", "-", "Back")
        key = KEYRead()
        if key == KEY1:
            for i in range (0,training_count):
                new_iteration += 1
                LCDSetPrintf(10,LCD_Right_Print,f"New Model = {new_iteration}     ")
                LCDSetPrintf(11,LCD_Right_Print,f"Remaining = {training_count-i}     ")
                model.learn(total_timesteps=25*n_steps, progress_bar=True, reset_num_timesteps=False)
                new_model = f"angular_model_{new_iteration}"
                model.save(f"{models_dir}/{new_model}")
        if key == KEY2:
            print(f"Training count: {training_count     }")
            LCDSetPrintf(12,LCD_Right_Print,f"Training count = {training_count}     ")
            while True:
                LCDMenu("Up", "Down", "-", "Back")
                LCDSetPrintf(12,LCD_Right_Print,f"Training count = {training_count}     ")
                key = KEYRead()
                if key == KEY1:
                    training_count += 1
                    print(f"Training count: {training_count}     ")
                elif key == KEY2:
                    if training_count > 1: training_count -= 1
                    print(f"Training count: {training_count}     ")
                elif key == KEY4:
                    break
        elif key == KEY4:
            env.close()
            break
            
# LOAD ---------------------------------------------------------------------------------------------------------------- 

def load_test(model_name): 
    LCDSetPrintf(3,LCD_Right_Print,f"Loading model:     ")
    LCDSetPrintf(4,LCD_Right_Print,f"{model_name[:-4]}     ")

    model_path = f"{models_dir}/{model_name}"
    
    loaded_model = PPO.load(model_path)
    
    test_env = make_stacked_env()
    obs = test_env.reset()

    LCDSetPrintf(3,LCD_Right_Print,f"Loaded model:      ")
    LCDSetPrintf(4,LCD_Right_Print,f"{model_name[:-4]}     ")
    
    while True:
        LCDMenu("-", "-", "-", "Stop")
        key = KEYRead()

        action, _ = loaded_model.predict(obs) 
        
        obs, reward, done, info = test_env.step(action)
        
        current_action = action[0]
        LCDSetPrintf(5,LCD_Right_Print,f"Linear: {round(float(current_action[0]),2)}       ")
        LCDSetPrintf(6,LCD_Right_Print,f"Angular: {round(float(current_action[1]),2)}       ")
        
        if key == KEY4: 
            LCDClear()
            VWSetSpeed(0,0)
            test_env.close()
            break
    
def load_train(model_name, iteration): 
    print(f"Loading model: {model_name}")
    model_path = f"{models_dir}/{model_name}"
    
    env = make_stacked_env()
    
    custom_objects = {
        "learning_rate": learning_rate,
        "n_steps": n_steps,
        "batch_size": batch_size,
        "ent_coef": 0.01,
        "use_sde": False
    }
    
    model = PPO.load(model_path, env=env, tensorboard_log=logdir, custom_objects=custom_objects)
    
    new_iteration = iteration
    training_count = 1
    while True:
        LCDMenu("Train", "Set Training", "-", "Back")
        key = KEYRead()
        if key == KEY1:
            for i in range (0,training_count):
                new_iteration += 1
                LCDSetPrintf(10,LCD_Right_Print,f"New Model = {new_iteration}")
                LCDSetPrintf(11,LCD_Right_Print,f"Remaining = {training_count-i}")
                model.learn(total_timesteps=51200, progress_bar=True, reset_num_timesteps=False, tb_log_name=f"{algorithm}")
                new_model = f"angular_model_{new_iteration}"
                model.save(f"{models_dir}/{new_model}")
        if key == KEY2:
            print(f"Training count: {training_count}")
            LCDSetPrintf(12,LCD_Right_Print,f"Training count = {training_count}")
            while True:
                LCDMenu("Up", "Down", "-", "Back")
                LCDSetPrintf(12,LCD_Right_Print,f"Training count = {training_count}")
                key = KEYRead()
                if key == KEY1:
                    training_count += 1
                    print(f"Training count: {training_count}")
                elif key == KEY2:
                    if training_count > 1: training_count -= 1
                    print(f"Training count: {training_count}")
                elif key == KEY4:
                    break
        elif key == KEY4:
            env.close()
            break

def main():
    CAMInit(CAM_SETTING)
    global binary
    # Lock the LCD preview to the cropped ROI size so it matches what the
    # network actually sees.
    LCDImageStart(0, 0, CAMWIDTH, DESIRED_CAMHEIGHT)
    LCDSetPrintf(0, LCD_Right_Print, "Angular Control")
    while True:
        LCDMenu("Train", "Test", "Load", "Quit")
        key = KEYRead()
        if key == KEY1: 
            train()
        elif key == KEY2: 
            while True:
                LCDMenu("Env", "Images", "Toggle Binary", "Back")
                key = KEYRead()
                if key == KEY1: 
                    test()
                elif key == KEY2:
                    LCDClear()
                    # The observation is a 1D vector now; the LCD is already
                    # refreshed every step inside the env, no extra call needed.
                    print("Observation is now vector based. Check LCD during Train/Test.")
                elif key == KEY3:
                    binary = not binary
                elif key == KEY4: 
                    break 
        elif key == KEY3: 
            model = "None"
            model_number = 0
            while True:
                LCDMenu("Test", "Train", "Select", "Back")
                key = KEYRead()
                if key == KEY1: 
                    if model != "None": load_test(model)
                    else: print("Please select model before testing.")
                elif key == KEY2: 
                    if model != "None": load_train(model, model_number)
                    else: print("Please select model before additional training.")
                elif key == KEY3:
                    model_list, most_recent_model = find_latest_model(models_dir)
                    if len(model_list) != 0: 
                        while(True):
                            LCDMenu("Up", "Down", "Latest", "Back")
                            key = KEYRead()
                            LCDSetPrintf(20,LCD_Right_Print,f"Selected Model = {model_number}")
                            if key == KEY1:
                                if model_number < len(model_list): 
                                    model_number +=1
                                    model = f"angular_model_{model_number}.zip"
                                LCDSetPrintf(20,LCD_Right_Print,f"Selected Model = {model_number}")
                            elif key == KEY2:
                                if model_number > 1: 
                                    model_number -= 1
                                    model = f"angular_model_{model_number}.zip"
                                LCDSetPrintf(20,LCD_Right_Print,f"Selected Model = {model_number}")
                            elif key == KEY3:
                                model_number = most_recent_model
                                model = f"angular_model_{model_number}.zip"
                                LCDSetPrintf(20,LCD_Right_Print,f"Selected Model = {model_number}")
                            elif key == KEY4:
                                break
                    else:
                        print("No models available, please train one to select.")
                elif key == KEY4: 
                    VWSetSpeed(0,0)
                    LCDClear()
                    break
        elif key == KEY4:
            break

main()