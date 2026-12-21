"""Rotation from the IMU gyroscope.

Doppler gives the radar's linear velocity but no rotation (see doppler.py). The gyroscope
measures exactly the missing quantity: the angular velocity w of the rigid sensor rig.
Integrating it between two radar timestamps gives the rotation R_k_k+1 of the radar frame,

    R(t + dt) = R(t) Exp(w dt),        w expressed in the radar frame,

and no ground truth is involved. Two things are needed besides the raw samples:

* the fixed rotation R_radar_imu from the calibration (the IMU axes are not the radar's);
* the gyro bias, a slowly varying offset. ColoRadar runs start with the rig at rest, so
  the bias is the mean reading over that standstill (a causal estimate: it uses only
  data from before the motion starts).

Accelerometer readings are loaded but not used: heading (yaw) is not observable from
gravity, and over these 1.5-2.5 minute runs gyro drift in roll/pitch is small.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .geometry import relative


def read_imu(seq_dir: str | Path):
    """ColoRadar <seq>/imu -> (stamps (M,), accel (M,3) m/s^2, gyro (M,3) rad/s), IMU frame."""
    d = Path(seq_dir) / "imu"
    t = np.loadtxt(d / "timestamps.txt")
    v = np.loadtxt(d / "imu_data.txt", ndmin=2)
    if v.shape != (len(t), 6):
        raise ValueError(f"{d}: {v.shape} samples for {len(t)} timestamps (expected ax ay az gx gy gz)")
    if np.any(np.diff(t) <= 0):
        raise ValueError(f"{d}: IMU timestamps must be strictly increasing")
    return t, v[:, :3], v[:, 3:]


def standstill_bias(stamps: np.ndarray, gyro: np.ndarray, window: float = 1.0,
                    max_rate: float = 0.05) -> np.ndarray:
    """Gyro bias = mean reading over the first `window` seconds, if the rig is at rest.

    Raises if the readings spread more than `max_rate` rad/s around their mean, i.e. the
    sequence does not start at rest and the mean would mix bias with real motion.
    """
    g = gyro[stamps <= stamps[0] + window]
    bias = g.mean(0)
    if np.abs(g - bias).max() > max_rate:
        raise ValueError("sequence does not start at rest: cannot estimate the gyro bias")
    return bias


def integrate_gyro(stamps: np.ndarray, gyro: np.ndarray, t_query: np.ndarray) -> np.ndarray:
    """Relative rotations between consecutive query times: (N,) times -> (N-1, 3, 3) R_k_k+1.

    The angular velocity is taken as piecewise linear between samples; each sub-interval
    contributes Exp(mean rate * dt) (midpoint rule), composed in time order. Interval ends
    that fall between two samples use the linearly interpolated rate, so nothing is lost
    or counted twice at the radar timestamps. `gyro` must already be bias-corrected and
    expressed in the frame whose rotation is wanted.
    """
    t_query = np.asarray(t_query, dtype=np.float64)
    if t_query[0] < stamps[0] or t_query[-1] > stamps[-1]:
        raise ValueError("query times outside the IMU time span")
    # one merged time line: IMU samples plus the query times
    t = np.union1d(stamps, t_query)
    t = t[(t >= t_query[0]) & (t <= t_query[-1])]
    w = np.stack([np.interp(t, stamps, gyro[:, i]) for i in range(3)], 1)
    dt = np.diff(t)[:, None]
    steps = Rotation.from_rotvec(0.5 * (w[:-1] + w[1:]) * dt)
    edges = np.searchsorted(t, t_query)
    out = np.empty((len(t_query) - 1, 3, 3))
    for k in range(len(t_query) - 1):
        R = Rotation.identity()
        for j in range(edges[k], edges[k + 1]):
            R = R * steps[j]
        out[k] = R.as_matrix()
    return out


def gyro_rotations(seq_raw_dir: str | Path, T_base_radar: np.ndarray, T_base_imu: np.ndarray,
                   radar_stamps: np.ndarray):
    """Radar-frame rotations R_k_k+1 between radar frames from the gyro alone.

    Returns (R (N-1,3,3), bias (3,) in the IMU frame).
    """
    t, _, gyro = read_imu(seq_raw_dir)
    bias = standstill_bias(t, gyro)
    R_radar_imu = T_base_radar[:3, :3].T @ T_base_imu[:3, :3]
    return integrate_gyro(t, (gyro - bias) @ R_radar_imu.T, radar_stamps), bias


def heading_error_deg(R_rel: np.ndarray, poses: np.ndarray) -> np.ndarray:
    """Angle between the chained estimated orientation and ground truth at every frame (deg)."""
    R_est, R_gt = np.eye(3), np.eye(3)
    out = [0.0]
    for k, Rk in enumerate(R_rel):
        R_est = R_est @ Rk
        R_gt = R_gt @ relative(poses[k], poses[k + 1])[:3, :3]
        c = (np.trace(R_est.T @ R_gt) - 1.0) / 2.0
        out.append(float(np.rad2deg(np.arccos(np.clip(c, -1.0, 1.0)))))
    return np.asarray(out)
