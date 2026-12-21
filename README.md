# Learned radar-inertial odometry: learned Doppler translation + gyro rotation

Odometry on the [ColoRadar](https://arpg.colorado.edu/coloradar/) cascade-radar heatmaps
and IMU. Two ways of getting translation from radar are compared on runs never seen in
training, and rotation comes from the gyroscope:

* a **stacked-pair 3D CNN** (after Kramer's scan-alignment network, 9.4M parameters): two
  polar heatmaps resampled to Cartesian voxels on the GPU, regressed to the 6-DoF pose change;
* a **learned Doppler velocity model** (proposed, 26k parameters): a PointNet weights each
  radar return, and velocity is the differentiable weighted least-squares solution of the
  Doppler equation d = −u·v, from a single frame;
* **rotation from the integrated gyroscope** (`radar_odom/imu.py`), because Doppler cannot
  see rotation: for a static reflector the rotational term u·(ω×p) is zero.

**Result:** learned Doppler translation chained with gyro rotation, with no ground truth
anywhere in the loop, gives 2.45 m trajectory error over 102 m (hallway) and 2.56 m over
95 m (lab), the same as with ground-truth rotation (2.45 m / 2.57 m). The gyro's rotation
error is 0.41° / 0.31° per radar step, against 3.69° / 4.05° for the CNN, which is no
better than predicting no rotation (3.67° / 3.74°). With the same rotation, the learned
Doppler model halves the CNN's trajectory error in the hallway (2.45 m vs 4.74 m) and
beats it in the lab (2.56 m vs 2.66 m).

## Results in pictures

All on two runs never seen in training. Nothing below uses ground truth to build the
estimate; it is only the black reference line.

<p align="center"><img src="docs/figures/before_after.png" width="900"
alt="Top view of the estimated paths before and after, against ground truth"></p>

**Before and after.** Dotted blue: the CNN alone (its own translation and rotation).
Red: learned Doppler translation + gyro rotation. Trajectory error drops from 14.4 m to
2.4 m (hallway) and from 5.9 m to 2.6 m (lab).

<p align="center"><img src="docs/figures/summary_bars.png" width="900"
alt="Bar charts of rotation error per step and trajectory error per method"></p>

**Every method side by side.** Left: the gyro's rotation error is about a tenth of the
CNN's, which is no better than assuming no rotation. Right: with gyro rotation the result
equals the one with true rotation (last two groups).

<p align="center"><img src="docs/figures/gyro_vs_truth.png" width="900"
alt="Turn rate over time: gyro and CNN against ground truth"></p>

**Turn rate over time.** The gyro (red) sits on the ground truth (black); the CNN (blue)
does not follow it.

<p align="center"><img src="docs/figures/position_error.png" width="900"
alt="Position error over time per method"></p>

**Position error along the run**, after aligning each path to ground truth.

<p align="center"><img src="docs/figures/learned_weights.gif" width="640"
alt="Radar returns from above, coloured by learned trust weight, with true and estimated velocity"></p>

| | |
|---|---|
| ![Trajectories](docs/figures/trajectories_gyro.png) | ![Velocity](docs/figures/velocity.png) |
| Unseen runs, full odometry: each method's translation chained with gyro rotation (no ground truth) | Single-frame velocity vs ground truth on an unseen run |
| ![Doppler physics](docs/figures/doppler_physics.png) | ![Lidar check](docs/figures/lidar_check.png) |
| Measured vs physics-predicted Doppler: quantized in 0.165 m/s steps and cut off near −1.15 m/s, while the rig moves at ~1.25 m/s (a ceiling for any Doppler method) | Geometry check: lidar (red) moved into the radar frame lines up with radar returns; best match at exactly 0° yaw |

<p align="center"><img src="docs/figures/rotation.png" width="900"
alt="Error of the chained orientation over time for gyro, CNN and no rotation"></p>

Error of the chained orientation on the two unseen runs (log scale above 5°): the gyro
stays within 3.7° / 2.6°; the CNN's rotation is as far off as assuming no rotation.

Figures: `python scripts/make_figures.py --config configs/coloradar_4runs.yaml` and
`scripts/compare_methods.py` (trajectories, rotation), `scripts/make_imu_figures.py`
(results in pictures).

## Background

This project began as my 2022 fellowship work at the
[Autonomous Systems Lab (ASL), ETH Zürich](https://asl.ethz.ch/), in the original repository
[ethz-asl/asldoc-2022-RobotX-Nada-Learning-Radar-Odometry](https://github.com/ethz-asl/asldoc-2022-RobotX-Nada-Learning-Radar-Odometry).
This repository is a ground-up rewrite of that work: the original pipeline's reported
accuracy came from a model no better than a constant guess, and here the learning problem,
data handling and evaluation are rebuilt, verified, and compared against a new method. See
[What changed and why](#what-changed-and-why).

## Install

```bash
pip install -e ".[test]"
pytest
```

Python ≥ 3.9, PyTorch, NumPy, SciPy. No ROS needed.

## Layout

```
radar_odom/
  geometry.py        SE(3): relative poses, twists, composition, SLERP, Umeyama
  encoding.py        polar -> Cartesian trilinear resampling (grid_sample, real bin angles)
  model.py           stacked-pair 3D CNN
  doppler.py         Doppler least squares and the learned Doppler velocity model
  imu.py             gyro bias from the initial standstill, gyro integration between radar frames
  train.py           training (split by sequence, early stopping on validation)
  evaluate.py        chained trajectories, RPE / ATE / drift vs zero & constant baselines
  data/
    store.py         processed sequence format (polar.npy, stamps.npy, poses.npy)
    sync.py          radar <-> ground-truth association by timestamp (interpolated)
    dataset.py       (k, k+s) pairs within a sequence, body-frame labels
    coloradar.py     reader for ColoRadar plain files
    synthetic.py     synthetic scenes with exact motion (pipeline check)
configs/             synthetic.yaml, coloradar.yaml
scripts/             make_synthetic.py, prepare_coloradar.py, check_coloradar.py,
                     fetch_coloradar_imu.py, prepare_imu.py, compare_methods.py, make_figures.py,
                     make_imu_figures.py
tests/               geometry, encoding, sync, dataset, doppler, imu
```

## Quick start (synthetic, ~1 GB, minutes on a laptop GPU)

```bash
python scripts/make_synthetic.py --config configs/synthetic.yaml
python -m radar_odom.train --config configs/synthetic.yaml
python -m radar_odom.evaluate --run runs/synthetic
```

Synthetic data checks the pipeline end to end with exact ground truth. Its numbers say
nothing about accuracy on real radar.

## ColoRadar

1. Download sequences (one zip each) from the dataset page:
   <https://arpg.colorado.edu/coloradar/>, which links to the file share. Also get the
   `calib` folder. Skip the `longboard` runs (much faster motion than the rest).
2. Convert:
   ```bash
   python scripts/prepare_coloradar.py --raw /path/to/coloradar --calib /path/to/coloradar/calib \
       --out data/coloradar 12_21_2020_ec_hallways_run0 ...
   ```
3. **Check one sequence before converting everything:**
   ```bash
   python scripts/check_coloradar.py --config configs/coloradar.yaml --seq 12_21_2020_ec_hallways_run0 --frame 100
   ```
   Walls must look straight in the Cartesian top view. The reader in
   `radar_odom/data/coloradar.py` follows the paper (heatmap = elevation × azimuth ×
   range × [intensity, Doppler], float32) but file names and calib formats were written
   without the data at hand. Fix them there if the check fails.
4. Rotation from the gyro: each sequence zip has `imu/imu_data.txt` (ax ay az gx gy gz)
   and `imu/timestamps.txt`. If you did not keep them, this reads only those two files
   out of the remote zips (about 1 MB per run instead of 3–5 GB):
   ```bash
   python scripts/fetch_coloradar_imu.py --out data/coloradar_raw 12_21_2020_ec_hallways_run4 ...
   python scripts/prepare_imu.py --raw data/coloradar_raw --calib data/coloradar_raw/calib \
       --root data/coloradar 12_21_2020_ec_hallways_run4 ...
   ```
   `prepare_imu.py` writes `gyro_rot.npy` (rotation between consecutive radar frames) next
   to each processed sequence and prints its error against ground truth.
5. Put the sequence names in `configs/coloradar.yaml` (split by sequence, ideally hold out
   whole runs of each environment for test), then train and evaluate as above.

### Synthetic run (pipeline check, not a radar result)

10 training / 2 validation / 2 test sequences of 300 frames, stride-1 evaluation
(`runs/synthetic/`). Best validation loss 0.18 against 0.99 for the constant predictor.

| test seq | method | RPE trans [m] | RPE rot [deg] | ATE RMSE [m] |
|---|---|---|---|---|
| seq_12 | model | 0.031 | 0.46 | 1.28 |
| seq_12 | constant | 0.054 | 1.75 | 2.98 |
| seq_13 | model | 0.060 | 0.79 | 4.19 |
| seq_13 | constant | 0.094 | 1.78 | 5.98 |

Per-step errors are well below the baselines, so the labels, pairing and encoding are
consistent. Chained trajectories still drift (37–58 % end-point drift), and the gap
between training (0.06) and validation loss shows overfitting with only 10 sequences.

### ColoRadar, first look (one run, not a result)

Geometry verified on `12_21_2020_ec_hallways_run0`: lidar scans moved into the radar
frame with the calib transforms line up best with the radar image at exactly 0° yaw
(`scripts/check_lidar_overlay.py`; score 0.68 vs −0.35 at 90°).

Training on time chunks of that single run (343 / 68 / 69 frames; `configs/coloradar_run0_chunks.yaml`):

| run | train loss | best val loss | constant (val) | test RPE trans / rot | constant |
|---|---|---|---|---|---|
| per-frame max scaling | 1.00 | 1.39 | 1.39 | 0.212 m / 5.95° | 0.158 m / 5.58° |
| noise floor removed (`runs/coloradar_run0_floor`) | 0.45 | 1.25 | 1.39 | 0.203 m / 5.86° | 0.158 m / 5.58° |

Removing the noise floor lets the network fit the training pairs, but it overfits 683
pairs and does not beat the constant predictor on the test chunk.

### ColoRadar, split by run (`configs/coloradar_4runs.yaml`)

Train: `ec_hallways_run0`, `arpg_lab_run0` (first 85 %; last 15 % = validation).
Test: `ec_hallways_run4`, `arpg_lab_run4`, never seen in training.

A least-squares fit of ego-velocity to the Doppler of the brightest 1 % of cells (no
learning) correlates 0.86–0.97 with ground-truth vx/vy on the test runs, so the motion
signal is in the data. The CNN only used it once Doppler was weighted by the
floor-removed intensity (Doppler is random in noise cells).

| test run | method | RPE trans [m] | RPE rot [deg] | ATE RMSE [m] |
|---|---|---|---|---|
| ec_hallways_run4 | model, raw Doppler | 0.233 | 3.65 | 11.1 |
| ec_hallways_run4 | **model, intensity-weighted Doppler** | **0.111** | 3.69 | 14.4 |
| ec_hallways_run4 | constant | 0.131 | 3.68 | 13.9 |
| ec_hallways_run4 | zero | 0.239 | 3.67 | 11.5 |
| arpg_lab_run4 | model, raw Doppler | 0.137 | 3.74 | 7.3 |
| arpg_lab_run4 | **model, intensity-weighted Doppler** | **0.088** | 4.05 | 5.9 |
| arpg_lab_run4 | constant | 0.167 | 3.74 | 16.9 |
| arpg_lab_run4 | zero | 0.138 | 3.74 | 8.1 |

Translation per step now beats both baselines on unseen runs (−15 % and −36 % vs
the better baseline). Rotation is not learned (≈ baselines), so heading errors build up
and chained trajectories drift (`runs/coloradar_4runs_dopmask/trajectories_test.png`).
Note: the test runs are loops, so "end drift" favours the zero predictor; use RPE/ATE.

## CNN vs learned Doppler (proposed)

`python scripts/compare_methods.py --config configs/coloradar_4runs.yaml --cnn runs/coloradar_4runs_dopmask --doppler runs/doppler_net`

**Why the stacked-pair CNN is the wrong tool here.** For a static reflector the radar
measures d = −u·v; the rotational term u·(ω×p) vanishes because p ∥ u
(`tests/test_doppler.py` checks this). The strongest motion cue in the data therefore
carries no rotation at all, so rotation must come from matching two coarse radar
volumes, which the CNN does not learn (rotation error = baselines), or from a sensor that
measures it directly: the gyroscope (next section). For translation, the
CNN must rediscover a linear physical law from 1.8k pairs with 9.4M parameters.

**Proposed: learned robust Doppler velocity** (`radar_odom/doppler.py`). Per frame, take
the 512 strongest returns as a point set (direction, range, Doppler, intensity). A small
PointNet scores each return's reliability (moving objects, multipath, noise), and the
velocity is the closed-form weighted least-squares solution of d = −u·v, in two rounds
(the second sees residuals: a learned IRLS). One frame, 26k parameters, physics built in.
Trained with yaw augmentation (rotating u and v together leaves Doppler unchanged).

Unseen test runs, translation per step and trajectories with **ground-truth rotation**
for every method (isolates translation; rotation must come from elsewhere, e.g. a gyro):

| test run | method | step error [cm] | ATE [m] | ATE [% path] |
|---|---|---|---|---|
| ec_hallways_run4 (102 m) | zero | 23.9 | 11.51 | 11.2 |
| | constant | 13.1 | 4.52 | 4.4 |
| | CNN | 11.1 | 4.73 | 4.6 |
| | Doppler least squares (no learning) | 8.8 | 2.75 | 2.7 |
| | **learned Doppler** | **8.5** | **2.45** | **2.4** |
| arpg_lab_run4 (95 m) | zero | 13.8 | 8.13 | 8.5 |
| | constant | 16.7 | 13.29 | 14.0 |
| | CNN | 8.7 | 2.67 | 2.8 |
| | Doppler least squares (no learning) | 7.5 | 2.76 | 2.9 |
| | **learned Doppler** | **7.2** | **2.57** | **2.7** |

Rotation per step: CNN 3.69° / 4.05° vs zero 3.67° / 3.74°. With its own rotation the
CNN's ATE is 14.4 m / 5.9 m.

## Rotation from the gyroscope: full odometry without ground truth

`radar_odom/imu.py`, `scripts/prepare_imu.py`. The rig's IMU measures the angular velocity
that Doppler cannot see. Per run:

1. **Bias.** Every run starts with the rig at rest for about 2 s; the mean gyro reading
   over the first second is the bias (about 0.003 rad/s here, the same in all four runs).
   The code refuses if the readings are not at rest.
2. **Frame.** Readings are rotated into the radar frame with the calibration
   (`base_to_imu`, `base_to_cascade`): the IMU's y and z axes point opposite to the radar's.
3. **Integration.** R(t+dt) = R(t)·Exp(ω·dt) over the ~20 IMU samples (100 Hz) between two
   radar frames (5 Hz), with the rate interpolated at the radar timestamps.

No ground truth is used; it only scores the result. Unseen test runs:

| test run | rotation error per step: gyro | CNN | no rotation | chained orientation error, max: gyro | CNN |
|---|---|---|---|---|---|
| ec_hallways_run4 (87 s) | **0.41°** | 3.69° | 3.67° | **3.7°** | 180° |
| arpg_lab_run4 (139 s) | **0.31°** | 4.05° | 3.74° | **2.6°** | 180° |

Trajectory error (ATE) when each method's translation is chained with gyro rotation
instead of ground-truth rotation:

| test run | method | ATE, ground-truth rotation [m] | ATE, gyro rotation [m] | [% path] |
|---|---|---|---|---|
| ec_hallways_run4 (102 m) | CNN | 4.73 | 4.74 | 4.6 |
| | Doppler least squares (no learning) | 2.75 | 2.75 | 2.7 |
| | **learned Doppler + gyro** | 2.45 | **2.45** | **2.4** |
| arpg_lab_run4 (95 m) | CNN | 2.67 | 2.66 | 2.8 |
| | Doppler least squares (no learning) | 2.76 | 2.75 | 2.9 |
| | **learned Doppler + gyro** | 2.57 | **2.56** | **2.7** |

Gyro rotation costs nothing against ground-truth rotation (differences of 1 cm are
noise), so rotation is no longer what limits the trajectory. What is left is translation:
the estimated paths are too short, because this radar's Doppler is cut off near
−1.15 m/s while the rig moves at ~1.25 m/s (figure above), plus weak vertical velocity.

<p align="center"><img src="docs/figures/bias_ablation.png" width="900"
alt="Chained orientation error with and without gyro bias removal"></p>

Without the bias step (orange) the orientation error at the end of the test runs is
5.8° / 15.2° instead of 2.4° / 1.3°.

Caveats: two test runs, one seed. ColoRadar's ground truth is itself a pose graph built
from lidar, loop closures and this same IMU (Kramer et al., 2021, "Groundtruth"), so the
gyro's rotation error is not measured against a fully independent reference and may be
slightly optimistic. Gyro and radar are combined open loop (no filter): the
bias is estimated once and assumed constant, fine for 1.5–2.5 minute runs but it would
drift on long ones, and the accelerometer is not used. The gyro bias needs a standstill
at the start. The learned model beats plain least squares by only
3–4 % per step (the physics does most of the work); vertical motion (~4.3 cm/step of
the error for every method) is poorly observable because the radar resolves elevation
weakly.

## Reading results

`evaluate` writes `results_test.md`, `metrics_test.json`, `trajectories_test.png` and
`loss.png` into the run folder. Every metric is shown next to:

* **zero**: predicts no motion;
* **constant**: predicts the average training motion for every pair.

Unless the model clearly beats **constant**, it has not learned anything from the radar.
`train` prints the exact constant-predictor validation loss at the start for the same reason.

## What changed and why

| Old pipeline | Problem | Now |
|---|---|---|
| label `p2 - p1` (world frame), `q1·q2⁻¹` | depends on the absolute heading, which a sensor-frame image pair cannot see, so it can't be learned | `T_1_2 = T_w1⁻¹ T_w2`; test checks invariance to the world frame |
| all pairs `i<j` within 0.8 m | includes revisits, not odometry; each frame in dozens of pairs | `(k, k+s)` within one sequence, `s` in `data.strides` |
| random split over pairs | the same frames end up in train and validation | split by whole sequence, checked at start |
| training reshape `(2,64,128,64)` of a `(64,128,64,2)` array | input channels scrambled | channels kept explicit, Doppler used |
| Cartesian grid from 0 on every axis; angles mapped over 360°/180° | only one octant; wrong geometry | centred grid, real bin angles, out-of-FOV = 0; tests place points left/right/below |
| polar reshape `(N_r, N_a, N_e)` | ColoRadar stores `(N_e, N_a, N_r, 2)` | layout explicit (`--layout`) |
| pose file named by `list_b[i]`, paired by sorted index | poses can be attached to the wrong images | one array per sequence, interpolated at each heatmap time |
| trajectory = sum of 6-vectors | not a trajectory, even for ground truth | SE(3) composition, RPE/ATE/drift |
| loss counted twice, LR schedule driven by an `epoch` argument, early stop on train loss | misleading curves | fixed |
| text files per frame, Python triple loop | slow, huge | float16 `.npy` memmaps, encoding on GPU |
