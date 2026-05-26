# EyeBot RL — Ultra-Lightweight Visual PPO for Cooperative Line Following

A decentralized, edge-deployable Deep Reinforcement Learning navigation stack
for the **EyeBot-8** platform on top of the **EyeSim** simulator.

The agent trains in EyeSim using a **1D grayscale projection** as the visual
front-end and a lightweight **MLP** policy network trained with Proximal Policy
Optimization (PPO). The exported ONNX model is ~2 MB and runs at **≥ 20 FPS** on
a stock Raspberry Pi — no GPU, no CNN.

---

## 1. Repository layout

```
EyeBot_RL_Release/
├── README.md
├── .gitignore
├── train.py          # PPO training agent  (Robot 1 in EyeSim)
├── leader.py         # Adversarial lead vehicle (Robot 2 in EyeSim)
├── eval.py           # Loads latest PPO .zip and runs it inside EyeSim
├── export_onnx.py    # Converts latest PPO .zip → angular_model_final.onnx
├── helpers.py        # File / map helpers (load_map_points, find_latest_model)
├── eye.py            # EyeSim Python binding (loads libeyesim.so / cygeyesim.dll)
│
├── Sims/
│   ├── Train.sim     # Two-robot training scene (auto-launches train.py + leader.py)
│   ├── Test.sim      # Five-robot evaluation scene (all running eval.py)
│   └── ...           # Additional reference scenes
│
├── Worlds/           # EyeSim .wld world files and track PNG textures
├── Map_points/
│   ├── Track_1/      # left_lane / left_centroids / right_lane / right_centroids
│   └── Track_2/      # Track 2 receives a +4875 mm X-offset applied in code
│
└── deploy/           # Copy this entire folder onto the EyeBot Raspberry Pi
    ├── run.py        # CLAHE + adaptive-threshold preprocessing + ONNX inference
    ├── eye.py
    └── onnxruntime-1.16.0-cp39-cp39-linux_armv7l.whl
```

The trained ONNX model is **not** included — produce your own by training first
(see Section 4) and exporting via `export_onnx.py`.

---

## 2. Algorithmic highlights

The training script implements every reward and randomization component used in
the underlying research:

| Concept | Code anchor |
| --- | --- |
| 1D grayscale projection: 3 × column-sum bands (960 D) + bottom row-sum (40 D) + PSD broadcast (40 D), with `VecFrameStack(n_stack=4)` | `EyeSimEnv.eyesim_get_observation_vector` |
| `R_progress = 0.02 * (d_{t-1} - d_t)` (potential-based shaping) | `calculate_drive_reward` → `reward_progress` |
| `R_speed = 0.02 * A_linear`, `R_time = -0.01` | `reward_speed`, `reward_time` |
| `R_following`: piecewise — sweet spot (500–900 mm) +0.1, exponential decay > 900, linear penalty 300–500, collision cut-off < 300 mm | `reward_dist_keep` block |
| `R_smoothness = -0.1 * L1(action_t - action_{t-1})` — kills weaving on straights | `reward_smooth` |
| **`R_kinematic = -0.05 * max(0, |A_angular| - A_linear)`** — anti-slip term that teaches "sharp turns need forward momentum" | `reward_kinematic` |
| Terminal rewards: -20 collision, -10 off-track, +5 waypoint, +5 final waypoint | terminal branches |
| Adversarial leader: FAST 10 % / NORMAL 30 % / SLOW 30 % / STOP 30 %, durations 1.0–3.5 s, random 2–4 grid spawn gap | `leader.py` + `eyesim_reset` |
| **Visual Domain Randomization** — Gaussian brightness noise + salt-pepper white pixels + random highlight blobs, applied to the ROI before 1D projection | `_apply_domain_randomization` (toggle `DR_NOISE_ENABLED`) |
| Real-side preprocessing: CLAHE → Gaussian blur → adaptive Gaussian threshold → morphological close + open | `deploy/run.py` |

---

## 3. Dependencies

**Simulation host (PC)**

- EyeSim with the Python binding (`eye.py` only works because EyeSim's
  `libeyesim.so` / `cygeyesim.dll` is on the loader path).
- Python 3.9 (match whichever version EyeSim was built against).
- `pip install stable-baselines3[extra] gymnasium torch numpy opencv-python tensorboard`

**Raspberry Pi (EyeBot-8)**

- Raspberry Pi OS (32-bit ARMv7), Python 3.9.
- Install the bundled ONNX Runtime wheel:
  ```bash
  pip3 install ./onnxruntime-1.16.0-cp39-cp39-linux_armv7l.whl
  ```
- `pip3 install numpy opencv-python`

---

## 4. Training

1. Open **`Sims/Train.sim`** in EyeSim. The scene auto-launches:
   - Robot 1 → `train.py` (the learning agent).
   - Robot 2 → `leader.py` (the adversarial leader).
2. On Robot 1's LCD, pick `Train`. Each "training step" runs
   `25 * n_steps = 102 400` env steps; checkpoints are saved as
   `models/Angular/angular_model_<N>.zip`.
3. TensorBoard logs go to `logs/Angular/`. Launch with:
   ```bash
   tensorboard --logdir logs/Angular
   ```
4. Domain randomization is **on by default**. Only disable
   `DR_NOISE_ENABLED` at the top of `train.py` for visual debugging — never for
   the run you intend to deploy.

> Train.sim and leader.py synchronize over `current_track.txt`, a one-line
> text file that just stores the active track label (e.g. `T1_LEFT`).
> It is created on the fly; do not delete it while either script is running.

---

## 5. Evaluation in simulation

- **Single-robot replay:** in `train.py`'s LCD menu choose
  `Load → Select → Test`. EyeSim will replay the selected `.zip` policy.
- **Multi-robot stress test:** open `Sims/Test.sim` in EyeSim. The scene
  spawns **five** robots all running `eval.py`, which loads the most recent
  `models/Angular/angular_model_*.zip`. Use this to confirm that the policy is
  collision-free across the full track topology before exporting.

---

## 6. Deployment to a physical EyeBot

1. On the PC, export the latest PPO checkpoint:
   ```bash
   python export_onnx.py
   ```
   This writes `angular_model_final.onnx` (≈ 2 MB) to the current directory.

2. Copy the following files to the EyeBot Raspberry Pi (any location, but
   keep them together in the same directory):
   - `deploy/run.py`
   - `deploy/eye.py`
   - `deploy/onnxruntime-1.16.0-cp39-cp39-linux_armv7l.whl`
   - The freshly exported `angular_model_final.onnx`

3. On the Pi, install the runtime once:
   ```bash
   pip3 install ./onnxruntime-1.16.0-cp39-cp39-linux_armv7l.whl
   ```

4. Launch the inference loop:
   ```bash
   python3 run.py
   ```
   Single-frame end-to-end latency is < 50 ms (≥ 20 FPS). `Ctrl+C` cleanly
   stops the wheels.

`run.py` applies the full Sim-to-Real preprocessing pipeline (CLAHE → Gaussian
blur → adaptive Gaussian threshold → morphological open/close), then enforces
the kinematic guard `|ω| ≤ v` and a PSD-triggered Automatic Emergency Brake.

---

## 7. Track / world reference

- `Worlds/Track_1-2.wld` — canonical training world: Track 1 and Track 2
  composed side-by-side with a +4875 mm X-offset on Track 2.
- `Worlds/Track_1.wld`, `Worlds/Track_2.wld` — individual tracks for ablations.
- `Worlds/Multi_Track.wld`, `Worlds/Realistic_Track.wld`, `Worlds/Straight.wld` —
  additional evaluation environments.
- `Map_points/Track_*/left_lane.txt`, `right_lane.txt` — quadrilateral lane
  boundaries used for on-/off-track detection via `cv2.pointPolygonTest`.
- `Map_points/Track_*/left_centroids.txt`, `right_centroids.txt` —
  `(x, y, phi)` waypoints driving the progress reward and the leader's
  waypoint P-controller.

To add a new track: drop a new `.wld` file in `Worlds/`, add a matching
`Map_points/Track_<N>/` folder, then extend the `set_track()` switch in
`train.py` and the `load_all_tracks()` switch in `leader.py`.
