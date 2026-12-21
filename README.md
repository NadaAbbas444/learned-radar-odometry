# Learned radar-inertial odometry

Where is the robot, using only a radar and a gyroscope? Radar Doppler gives the
**translation** (learned), the IMU gyroscope gives the **rotation**, and chaining the two
gives the path. Tested on [ColoRadar](https://arpg.colorado.edu/coloradar/) runs never
seen in training.

<p class="jump" align="center">
<a href="#the-idea">The idea</a> ·
<a href="#method">Method</a> ·
<a href="#results">Results</a> ·
<a href="#setup">Setup</a> ·
<a href="#background">Background</a>
</p>

<p align="center"><img src="docs/figures/before_after.png" width="900"
alt="Top view of the estimated paths before and after, against ground truth"></p>

Black: ground truth. Red: this method. Dotted blue: a 9.4M-parameter CNN on its own.

- **2.4–2.7 % of the path** trajectory error (2.45 m over 102 m, 2.56 m over 95 m), with no ground truth in the loop
- **0.3–0.4° per step** rotation error from the gyro, against 3.7–4.1° for the CNN
- **26k parameters** in the learned Doppler model, against 9.4M for the CNN

---

## The idea

<p align="center"><img src="docs/figures/pipeline.png" width="900"
alt="Pipeline: radar Doppler branch gives translation, gyroscope branch gives rotation, then the steps are chained"></p>

Two branches, joined at the end. The reason there are two is in the next picture.

<p align="center"><img src="docs/figures/doppler_concept.png" width="900"
alt="Moving forward creates Doppler along each line of sight; turning on the spot creates none"></p>

**Doppler sees translation, not rotation.** When the radar moves, every static point
closes in along its line of sight, and hundreds of points pin down the velocity. When it
only turns, points slide sideways and nothing approaches: Doppler stays zero. So rotation
has to come from a sensor that measures it directly, the gyroscope.

<p align="center"><img src="docs/figures/learned_weights.gif" width="640"
alt="Radar returns from above, coloured by learned trust weight, with true and estimated velocity"></p>

**What is learned.** Not every return obeys the physics: moving objects, reflections and
noise do not. A small network scores how far each return can be trusted (colour), and the
velocity is solved from the trusted ones.

---

## Method

### Translation: learned Doppler velocity

1. Take the 512 strongest returns of one radar frame (direction, range, Doppler, intensity).
2. A PointNet gives each return a trust weight between 0 and 1.
3. Velocity is the weighted least-squares solution of `d = −u·v`, solved in closed form, twice (the second pass sees each return's residual).
4. Velocity × time between frames = translation.

Code: `radar_odom/doppler.py`, `radar_odom/train_doppler.py`.

### Rotation: gyroscope

1. **Bias.** Each run starts at rest; the mean gyro reading over the first second is the bias (about 0.2 °/s). The code refuses if the rig is not at rest.
2. **Frame.** Readings are rotated into the radar's axes with the calibration.
3. **Integration.** `R ← R · Exp(ω·dt)` over the ~20 gyro samples between two radar frames.

Code: `radar_odom/imu.py`.

<p align="center"><img src="docs/figures/bias_ablation.png" width="900"
alt="Chained orientation error with and without gyro bias removal"></p>

Why the bias step matters: without it (orange) the heading drifts steadily.

### Baseline: stacked-pair 3D CNN

Two radar frames resampled to Cartesian voxels and regressed to the 6-DoF pose change
(after Kramer's scan-alignment network, 9.4M parameters). Code: `radar_odom/model.py`.

### Data and scoring

- **Train:** `ec_hallways_run0`, `arpg_lab_run0`. **Test:** `ec_hallways_run4`, `arpg_lab_run4`, whole runs never seen in training.
- **Rotation error per step:** angle between estimated and true rotation between two radar frames (0.2 s).
- **Trajectory error (ATE):** RMS distance between the chained path and ground truth after rigid alignment.
- Ground truth is used for training the networks and for scoring. The gyro branch never sees it.

---

## Results

<p align="center"><img src="docs/figures/summary_bars.png" width="900"
alt="Bar charts of rotation error per step and trajectory error per method"></p>

**Every method side by side.** Left: the gyro's rotation error is about a tenth of the
CNN's, which is no better than assuming no rotation. Right: with gyro rotation the
trajectory is as good as with true rotation (last two groups).

<p align="center"><img src="docs/figures/gyro_vs_truth.png" width="900"
alt="Turn rate over time: gyro and CNN against ground truth"></p>

**Rotation.** The gyro (red) sits on the ground truth (black). The CNN (blue) does not follow it.

<p align="center"><img src="docs/figures/rotation.png" width="900"
alt="Error of the chained orientation over time for gyro, CNN and no rotation"></p>

**Heading over a whole run** (log scale above 5°). The gyro stays within 3.7° and 2.6°.

<p align="center"><img src="docs/figures/velocity.png" width="900"
alt="Single-frame radar velocity against ground truth on an unseen run"></p>

**Translation.** Velocity from a single radar frame against ground truth.

<p align="center"><img src="docs/figures/position_error.png" width="900"
alt="Position error over time per method"></p>

**Position error along the run**, after aligning each path to ground truth.

<p align="center"><img src="docs/figures/doppler_physics.png" width="520"
alt="Measured Doppler against Doppler predicted from ground-truth velocity"></p>

**What limits it now.** This radar's Doppler is cut off near −1.15 m/s while the rig
moves at about 1.25 m/s, so the fastest returns are missing and the estimated paths come
out slightly too short. Translation, not rotation, is the remaining error.

### Limits

- Two test runs, one training seed.
- The learned model beats plain Doppler least squares by only 3–4 % per step; the physics does most of the work.
- Gyro and radar are combined open loop: no filter, constant bias, no accelerometer. Fine for these 1.5–2.5 minute runs, it would drift on long ones.
- ColoRadar's ground truth was itself built from lidar, loop closures and this same IMU (Kramer et al., 2021), so the gyro's rotation error is not scored against a fully independent reference.

All numbers and tables: [development log](docs/development-log.md).

---

## Setup

### Install

```bash
pip install -e ".[test]"
pytest
```

Python ≥ 3.9, PyTorch, NumPy, SciPy. No ROS.

### Get the data

Download sequence zips and the `calib` folder from the
[ColoRadar page](https://arpg.colorado.edu/coloradar/), then convert:

```bash
python scripts/prepare_coloradar.py --raw data/coloradar_raw --calib data/coloradar_raw/calib \
    --out data/coloradar 12_21_2020_ec_hallways_run0 12_21_2020_ec_hallways_run4
```

If you only need the IMU files (about 1 MB per run instead of 3–5 GB), this reads just
those out of the remote zips:

```bash
python scripts/fetch_coloradar_imu.py --out data/coloradar_raw 12_21_2020_ec_hallways_run4
```

Check one sequence before converting everything (walls must look straight):

```bash
python scripts/check_coloradar.py --config configs/coloradar.yaml --seq 12_21_2020_ec_hallways_run0 --frame 100
```

### Run

```bash
# translation: learned Doppler model, and the CNN baseline
python -m radar_odom.train_doppler --config configs/coloradar_4runs.yaml
python -m radar_odom.train --config configs/coloradar_4runs.yaml

# rotation: integrate the gyro between radar frames
python scripts/prepare_imu.py --raw data/coloradar_raw --calib data/coloradar_raw/calib \
    --root data/coloradar 12_21_2020_ec_hallways_run4 12_21_2020_arpg_lab_run4

# compare everything on the test runs, then draw the figures
python scripts/compare_methods.py --config configs/coloradar_4runs.yaml \
    --cnn runs/coloradar_4runs_dopmask --doppler runs/doppler_net
python scripts/make_imu_figures.py --config configs/coloradar_4runs.yaml \
    --cnn runs/coloradar_4runs_dopmask --doppler runs/doppler_net \
    --raw data/coloradar_raw --calib data/coloradar_raw/calib
```

No data yet? A synthetic set checks the pipeline in minutes:

```bash
python scripts/make_synthetic.py --config configs/synthetic.yaml
python -m radar_odom.train --config configs/synthetic.yaml
python -m radar_odom.evaluate --run runs/synthetic
```

### Where things are

```
radar_odom/
  doppler.py         Doppler least squares and the learned Doppler velocity model
  imu.py             gyro bias, gyro integration between radar frames
  model.py           stacked-pair 3D CNN (baseline)
  geometry.py        SE(3): relative poses, composition, alignment
  encoding.py        polar -> Cartesian resampling
  train.py, train_doppler.py, evaluate.py
  data/              ColoRadar reader, timestamp sync, processed format, pair dataset, synthetic scenes
scripts/             data preparation, checks, comparison, figures
configs/             synthetic.yaml, coloradar*.yaml
tests/               geometry, encoding, data, doppler, imu
```

---

## Background

This project began as my 2022 fellowship work at the
[Autonomous Systems Lab (ASL), ETH Zürich](https://asl.ethz.ch/), in
[ethz-asl/asldoc-2022-RobotX-Nada-Learning-Radar-Odometry](https://github.com/ethz-asl/asldoc-2022-RobotX-Nada-Learning-Radar-Odometry).
This repository is a ground-up rewrite: the original pipeline's reported accuracy came
from a model no better than a constant guess. What was wrong and how it was fixed, plus
every intermediate result, is in the [development log](docs/development-log.md).
