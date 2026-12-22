"""Integrate the ColoRadar gyroscope between radar frames of processed sequences.

python scripts/prepare_imu.py --raw data/coloradar_raw --calib data/coloradar_raw/calib \
    --root data/coloradar 12_21_2020_ec_hallways_run4 ...

Needs <raw>/<seq>/imu/{imu_data,timestamps}.txt (scripts/fetch_coloradar.py --what imu gets just
these). Writes <root>/<seq>/gyro_rot.npy: (N-1, 3, 3) radar-frame rotations R_k_k+1, from
the gyro only. Ground truth is used here only to print the error.
"""
import argparse
from pathlib import Path

import numpy as np

from radar_odom.data.coloradar import read_transform
from radar_odom.data.store import load_sequence
from radar_odom.geometry import relative, rotation_angle
from radar_odom.imu import gyro_rotations, heading_error_deg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--calib", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("sequences", nargs="+")
    a = ap.parse_args()
    tf = Path(a.calib) / "transforms"
    T_base_radar = read_transform(tf / "base_to_cascade.txt")
    T_base_imu = read_transform(tf / "base_to_imu.txt")
    for name in a.sequences:
        s = load_sequence(Path(a.root) / name)
        R, bias = gyro_rotations(Path(a.raw) / name, T_base_radar, T_base_imu, s.stamps)
        np.save(Path(a.root) / name / "gyro_rot.npy", R)
        R_gt = relative(s.poses[:-1], s.poses[1:])[:, :3, :3]
        step = np.rad2deg(rotation_angle(np.swapaxes(R, 1, 2) @ R_gt))
        drift = heading_error_deg(R, s.poses)
        print(f"{name}: bias {np.round(bias, 4)} rad/s, rotation error per step {step.mean():.2f} deg "
              f"(no rotation: {np.rad2deg(rotation_angle(R_gt)).mean():.2f}), "
              f"orientation error max {drift.max():.1f} deg, end {drift[-1]:.1f} deg", flush=True)


if __name__ == "__main__":
    main()
