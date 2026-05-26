#!/usr/bin/env python

# Adversarial lead vehicle for the line-following RL training environment.
# - Drives Robot 2 around the loaded track using a simple waypoint P-controller.
# - Randomly switches between FAST / NORMAL / SLOW / STOP behaviours
#   (probabilities and durations per the thesis) so the trailing agent must
#   learn adaptive cruise control and emergency braking.
# - Does NOT teleport itself; the training script (train.py) drops it into a
#   random waypoint at every episode reset. This script just keeps driving
#   from wherever it lands.

from eye import *
from helpers import load_map_points
import math
import time
import random
import os

# ================= CONFIGURATION =================

# Behavior Parameters
BEHAVIOR_SWITCH_INTERVAL = (1.0, 3.5)  

# Speed Settings
SPEED_MODES = {
    "NORMAL": {"linear": 300, "angular": 100},
    "FAST":   {"linear": 500, "angular": 150},
    "SLOW":   {"linear": 100, "angular": 60},
    "STOP":   {"linear": 0,   "angular": 0}
}


MODE_PROBABILITIES = {
    "NORMAL": 0.3,
    "FAST":   0.1,
    "SLOW":   0.3, 
    "STOP":   0.3  
}

# Control Gains
KP_LINEAR = 1.2
KP_ANGULAR = 2.5

# Navigation Settings
ARRIVAL_THRESHOLD = 200 
ROBOT_ID = 2 
TRACK_FILE = "current_track.txt" 

# ================= TRACK DATA =================
tracks = {}

def load_all_tracks():
    # Track 1
    t1_left = load_map_points("Map_points/Track_1/left_centroids.txt")
    t1_right = load_map_points("Map_points/Track_1/right_centroids.txt")
    
    # Track 2 (Apply offset)
    t2_raw_left = load_map_points("Map_points/Track_2/left_centroids.txt")
    t2_raw_right = load_map_points("Map_points/Track_2/right_centroids.txt")
    t2_left = [(x + 4875, y, phi) for (x, y, phi) in t2_raw_left]
    t2_right = [(x + 4875, y, phi) for (x, y, phi) in t2_raw_right]
    
    tracks["T1_LEFT"] = t1_left
    tracks["T1_RIGHT"] = t1_right
    tracks["T2_LEFT"] = t2_left
    tracks["T2_RIGHT"] = t2_right
    
    print("All tracks loaded.")

# ================= HELPER FUNCTIONS =================

def normalize_angle(angle):
    while angle > 180: angle -= 360
    while angle < -180: angle += 360
    return angle

def get_robot_pose():
    [x, y, _, phi] = SIMGetRobot(ROBOT_ID)
    return x.value, y.value, phi.value

def get_designated_track():

    default_track = "T1_LEFT"
    try:
        if os.path.exists(TRACK_FILE):
            with open(TRACK_FILE, "r") as f:
                content = f.read().strip()
                if content in tracks:
                    return content
                else:
                    # print(f"Unknown track in file: {content}, using default.")
                    return default_track
    except Exception as e:
        print(f"Error reading track file: {e}")
    
    return default_track

def find_closest_waypoint_and_track(rx, ry, rphi, search_only_track=None):
    """
    Scans loaded tracks to find the best target waypoint.
    If search_only_track is provided, ONLY searches that specific track.
    Prioritizes points that are close AND in front of the robot.
    """
    best_track_name = None
    best_index = 0
    min_score = float('inf') 
    
    r_rad = math.radians(rphi)
    r_vec_x = math.cos(r_rad)
    r_vec_y = math.sin(r_rad)

    items_to_search = tracks.items()
    if search_only_track and search_only_track in tracks:
        items_to_search = [(search_only_track, tracks[search_only_track])]

    for name, points in items_to_search:
        for i, (wx, wy, _) in enumerate(points):
            dx = wx - rx
            dy = wy - ry
            dist = math.sqrt(dx**2 + dy**2)
            
            if dist > 3000: continue

            # Dot product: >0 in front, <0 behind
            dot = (dx * r_vec_x) + (dy * r_vec_y)
            
            penalty = 0
            if dot < 0:
                penalty = 5000 # Penalize points behind
            
            score = dist + penalty
            
            if score < min_score:
                min_score = score
                best_track_name = name
                best_index = i
                
    return best_track_name, best_index, min_score

def get_next_behavior():
    modes = list(MODE_PROBABILITIES.keys())
    probs = list(MODE_PROBABILITIES.values())
    selected_mode = random.choices(modes, weights=probs, k=1)[0]
    duration = random.uniform(BEHAVIOR_SWITCH_INTERVAL[0], BEHAVIOR_SWITCH_INTERVAL[1])
    return selected_mode, duration

# ================= MAIN LOGIC =================

def main():
    load_all_tracks()
    
    current_mode, time_remaining = get_next_behavior()
    last_time = time.time()
    
    current_track_name = None
    current_index = 0
    
    last_rx, last_ry = 0, 0 
    reset_cooldown_frames = 0 
    
    designated_track = get_designated_track()
    print(f"Initial Designated Track: {designated_track}")
    
    print("Lead Vehicle (Robot 2) Active - Waiting for position updates...")
    time.sleep(0.5)

    while True:
        new_designated_track = get_designated_track()
        if new_designated_track != designated_track:
            print(f"Track Change Detected: {designated_track} -> {new_designated_track}")
            designated_track = new_designated_track
            current_track_name = None 
            VWSetSpeed(0,0)

        # 1. Get Pose
        rx, ry, rphi = get_robot_pose()
        
        # 2. Localization & Reset Detection
        needs_localization = False
        
        # Calculate distance moved in one frame
        frame_dist = math.sqrt((rx - last_rx)**2 + (ry - last_ry)**2)
        
        if reset_cooldown_frames > 0:
            reset_cooldown_frames -= 1
        else:
            if current_track_name is None:
                needs_localization = True
            elif frame_dist > 100 and last_rx != 0: 
                print(f"!!! Reset Detected (Jump: {int(frame_dist)}mm) !!!")
                needs_localization = True
                reset_cooldown_frames = 5
            else:

                target_x, target_y, _ = tracks[current_track_name][current_index]
                dist_to_target = math.sqrt((target_x - rx)**2 + (target_y - ry)**2)
                
                if dist_to_target > 1200: 
                    needs_localization = True
        

        last_rx, last_ry = rx, ry
        
        if needs_localization:
            search_track = designated_track
            
            t_name, idx, score = find_closest_waypoint_and_track(rx, ry, rphi, search_only_track=search_track)
            
            if t_name is not None:
                if t_name != current_track_name:
                    print(f"Localized to {t_name} at index {idx}. Targeting {idx+2}.")
                
                current_track_name = t_name
                current_index = (idx + 2) % len(tracks[t_name]) 
            else:
                VWSetSpeed(0, 0)
                continue

        # 3. Behavior Logic
        now = time.time()
        dt = now - last_time
        last_time = now
        time_remaining -= dt

        if time_remaining <= 0:
            current_mode, time_remaining = get_next_behavior()

        # 4. Navigation Control
        if current_track_name:
            target_list = tracks[current_track_name]
            if current_index >= len(target_list): current_index = 0
                
            target_x, target_y, _ = target_list[current_index]

            dx = target_x - rx
            dy = target_y - ry
            dist = math.sqrt(dx * dx + dy * dy)

            # Check Arrival
            if dist < ARRIVAL_THRESHOLD:
                current_index = (current_index + 1) % len(target_list)
                continue

            # Calculate Heading
            desired_heading = math.degrees(math.atan2(dy, dx)) 
            heading_error = normalize_angle(desired_heading - rphi)
            
            if reset_cooldown_frames == 0 and abs(heading_error) > 100:
                 current_track_name = None 
                 VWSetSpeed(0,0)
                 continue

            # Calculate Speeds
            target_params = SPEED_MODES[current_mode]
            base_lin_speed = target_params["linear"]
            base_ang_speed = target_params["angular"]

            # Angular P-Control
            angular_vel = heading_error * KP_ANGULAR
            angular_vel = max(min(angular_vel, base_ang_speed), -base_ang_speed)

            # Linear Control
            if current_mode == "STOP":
                linear_vel = 0
                angular_vel = 0
            else:
                turn_penalty = abs(heading_error) / 90.0
                linear_vel = base_lin_speed * (1.0 - min(turn_penalty, 0.8))
                linear_vel = max(min(linear_vel, base_lin_speed), 0)

            if current_mode != "STOP":
                noise = random.uniform(0.9, 1.1)
                linear_vel *= noise
                angular_vel *= noise

            # Send Command
            VWSetSpeed(int(linear_vel), int(angular_vel))
        
        time.sleep(0.02)

if __name__ == "__main__":
    main()