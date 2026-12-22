# Development log

How the project got here, in order, with the full tables. The [main page](../README.md)
has the short version.

<p class="jump" align="center">
<a href="#what-changed-from-the-2022-pipeline">What changed</a> ·
<a href="#synthetic-pipeline-check">Synthetic check</a> ·
<a href="#first-coloradar-runs">First runs</a> ·
<a href="#cnn-vs-learned-doppler">CNN vs Doppler</a> ·
<a href="#gyro-rotation">Gyro rotation</a> ·
<a href="#eight-unseen-runs-three-seeds">Eight runs</a>
</p>

## What changed from the 2022 pipeline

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

## Synthetic pipeline check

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

## First ColoRadar runs

### One run, time chunks (not a result)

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

### Split by run (`configs/coloradar_4runs.yaml`)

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
and chained trajectories drift .
Note: the test runs are loops, so "end drift" favours the zero predictor; use RPE/ATE.

## CNN vs learned Doppler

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

## Gyro rotation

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

<p align="center"><img src="figures/bias_ablation.png" width="900"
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

## Eight unseen runs, three seeds

`scripts/evaluate_all.py`, numbers in `runs/evaluation/`. Rotation is the gyro's for every
method except "CNN alone". Trajectory error is ATE as a percentage of the path length;
the last column is mean ± standard deviation over three training seeds.

| run | environment seen in training | path [m] | rotation err/step: gyro [deg] | CNN [deg] | ATE % path: CNN alone | CNN + gyro | least squares + gyro | learned + gyro (seeds) |
|---|---|---|---|---|---|---|---|---|
| ec_hallways_run4 | yes | 102 | 0.41 | 3.69 | 14.1 | 4.6 | 2.7 | 2.4 ± 0.0 |
| ec_hallways_run1 | yes | 182 | 0.18 | 5.50 | 11.3 | 5.6 | 4.9 | 4.4 ± 0.2 |
| arpg_lab_run4 | yes | 95 | 0.31 | 4.05 | 6.2 | 2.8 | 2.9 | 2.5 ± 0.2 |
| arpg_lab_run1 | yes | 88 | 0.15 | 5.68 | 9.2 | 4.5 | 3.3 | 3.0 ± 0.1 |
| arpg_lab_run2 | yes | 68 | 0.15 | 4.80 | 9.3 | 4.0 | 3.3 | 2.8 ± 0.2 |
| aspen_run0 | no | 46 | 0.20 | 4.94 | 11.0 | 4.3 | 3.0 | 3.2 ± 0.1 |
| edgar_classroom_run0 | no | 187 | 0.31 | 3.99 | 15.2 | 4.8 | 3.6 | 3.5 ± 0.0 |
| outdoors_run0 | no | 116 | 0.29 | 4.27 | 11.0 | 5.3 | 4.9 | 4.5 ± 0.2 |

The outdoor run is scored after multiplying its Doppler channel by 1000 (see Limits on
the main page). Before that correction, Doppler least squares and the learned model both
gave 9.6 % there, the same as predicting no motion at all.

## Doppler scale correction

Everything above this section was measured before this correction.

The estimated paths had the right shape but were only 62–78 % as long as the true ones.
Comparing each return's stored Doppler with the value predicted from the true velocity
showed a constant factor, not a cut-off: stored values are about 0.73× the expected ones
in every run.

The stored Doppler comes in steps of 0.1647 m/s. The waveform in
`calib/cascade/waveform_cfg.txt` (77 GHz, 12 transmitters in turn, 16 chirps per frame,
5 µs idle + 40 µs ramp) gives λ / (2 · 16 · 12 · 45 µs) = 0.2253 m/s per step, a ratio
of 1.368. That file has garbled units (`adc_start_time 6.0`, `ramp_end_time 4e-11`), so
45 µs is a reading of it; an [open issue](https://github.com/azinke/coloradar/issues/7)
on a third-party ColoRadar tool makes the same reading and gets the same 0.225 m/s. The
dataset paper lists 0.254 m/s (ramp time only, no idle time).

`scripts/prepare_points.py` now multiplies the stored Doppler by 1.368, and the learned
model was retrained with three seeds (validation loss 0.289 / 0.283 / 0.280, before
0.353 / 0.348 / 0.344). The CNN baseline was not retrained: a constant input scale does
not change what it can learn.

| run | environment seen in training | path [m] | rotation err/step: gyro [deg] | CNN [deg] | ATE % path: CNN alone | CNN + gyro | least squares + gyro | learned + gyro (seeds) |
|---|---|---|---|---|---|---|---|---|
| ec_hallways_run4 | yes | 102 | 0.41 | 3.69 | 14.1 | 4.6 | 1.4 | 1.8 ± 0.1 |
| ec_hallways_run1 | yes | 182 | 0.18 | 5.50 | 11.3 | 5.6 | 2.2 | 2.4 ± 0.0 |
| arpg_lab_run4 | yes | 95 | 0.31 | 4.05 | 6.2 | 2.8 | 1.4 | 1.2 ± 0.0 |
| arpg_lab_run1 | yes | 88 | 0.15 | 5.68 | 9.2 | 4.5 | 1.3 | 1.5 ± 0.0 |
| arpg_lab_run2 | yes | 68 | 0.15 | 4.80 | 9.3 | 4.0 | 1.9 | 1.4 ± 0.0 |
| aspen_run0 | no | 46 | 0.20 | 4.94 | 11.0 | 4.3 | 2.7 | 3.0 ± 0.1 |
| edgar_classroom_run0 | no | 187 | 0.31 | 3.99 | 15.2 | 4.8 | 1.9 | 2.6 ± 0.2 |
| outdoors_run0 | no | 116 | 0.29 | 4.27 | 11.0 | 5.3 | 5.0 | 4.6 ± 0.1 |

Mean trajectory error: learned + gyro 3.3 % → 2.3 %, least squares + gyro 3.6 % → 2.2 %.
Path length against the true one: 0.70 → 0.88 on average (0.79–0.94 per run). The learned
model no longer beats least squares on trajectory error (lower in three of eight runs);
it is still slightly better per step (5.3–8.5 cm against 6.0–9.1 cm). Outdoors and
`aspen` barely change. The remaining 12 % is not explained; the coarse Doppler
resolution (16 levels) is the main suspect.
