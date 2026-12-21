"""Synthetic radar sequences with exactly known motion.

This is a *pipeline check*, not a substitute for real data: a static scene of point
reflectors (corridor walls, floor, clutter objects) is rendered into polar heatmaps
(intensity + Doppler) along a smooth random trajectory. Because the ground truth is
exact, any failure to learn here is a bug in the pipeline rather than a property of
the sensor. Numbers obtained on this data say nothing about real-radar accuracy.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial.transform import Rotation

from ..config import PolarGridCfg
from ..geometry import pose_from_pq, inv


def make_trajectory(n: int, dt: float, rng: np.random.Generator) -> np.ndarray:
    """(n, 4, 4) T_world_radar: ground-robot-like motion, x forward, z up."""
    v = rng.uniform(0.4, 1.2)
    yaw, yaw_rate = rng.uniform(-np.pi, np.pi), 0.0
    pos = np.array([0.0, 0.0, 0.5])
    ph = rng.uniform(0, 2 * np.pi, 3)
    T = []
    for k in range(n):
        t = k * dt
        roll = np.deg2rad(2.0) * np.sin(0.7 * t + ph[0])
        pitch = np.deg2rad(2.5) * np.sin(0.5 * t + ph[1])
        R = Rotation.from_euler("ZYX", [yaw, pitch, roll])
        T.append(pose_from_pq(pos.copy(), R.as_quat()))
        v = np.clip(v + rng.normal(0, 0.08), 0.2, 1.5)
        yaw_rate = np.clip(0.9 * yaw_rate + rng.normal(0, 0.08), -0.5, 0.5)
        yaw += yaw_rate * dt
        pos = pos + R.apply([v * dt, 0.0, 0.0])
        pos[2] = 0.5 + 0.05 * np.sin(0.3 * t + ph[2])
    return np.stack(T)


def make_scene(traj: np.ndarray, rng: np.random.Generator):
    """Reflectors around the path: two walls, floor/ceiling speckle, clutter objects."""
    p = traj[:, :3, 3]
    fwd = traj[:, :3, 0]
    left = np.cross([0, 0, 1.0], fwd)
    left /= np.linalg.norm(left, axis=1, keepdims=True)
    # resample path every ~0.15 m and extend beyond both ends
    seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    s = np.arange(-6.0, seg[-1] + 14.0, 0.15)
    sc = np.clip(s, 0, seg[-1])
    base = np.stack([np.interp(sc, seg, p[:, i]) for i in range(3)], 1)
    f = np.stack([np.interp(sc, seg, fwd[:, i]) for i in range(3)], 1)
    lf = np.stack([np.interp(sc, seg, left[:, i]) for i in range(3)], 1)
    base = base + f * (s - sc)[:, None]
    pts, refl = [], []
    for side in (1, -1):
        w = rng.uniform(1.6, 3.0) + 0.3 * np.sin(s / rng.uniform(3, 8))
        for z in np.arange(-0.5, 2.6, 0.3):
            q = base + side * lf * w[:, None]
            q[:, 2] = z
            keep = rng.random(len(q)) < 0.5  # gaps, doors, texture
            pts.append(q[keep])
            refl.append(rng.lognormal(0, 0.6, keep.sum()))
    # floor / ceiling speckle in a band around the path
    m = 4000
    i = rng.integers(0, len(base), m)
    off = rng.uniform(-3, 3, m)
    q = base[i] + lf[i] * off[:, None]
    q[:, 2] = rng.choice([-0.5, 2.6], m)
    pts.append(q)
    refl.append(rng.lognormal(-1.0, 0.5, m))
    # clutter objects (strong, compact clusters)
    for _ in range(int(seg[-1] / 1.5) + 10):
        c = base[rng.integers(len(base))] + np.r_[rng.normal(0, 2.0, 2), rng.uniform(-0.3, 1.8)]
        k = rng.integers(5, 25)
        pts.append(c + rng.normal(0, 0.12, (k, 3)))
        refl.append(rng.lognormal(1.0, 0.5, k))
    return np.concatenate(pts), np.concatenate(refl)


def body_velocities(traj: np.ndarray, dt: float):
    """Linear (radar frame) and angular velocity at each pose by central differences."""
    n = len(traj)
    v, w = np.zeros((n, 3)), np.zeros((n, 3))
    for k in range(n):
        a, b = max(k - 1, 0), min(k + 1, n - 1)
        Tab = inv(traj[a]) @ traj[b]
        h = (b - a) * dt
        v[k] = Tab[:3, 3] / h
        w[k] = Rotation.from_matrix(Tab[:3, :3]).as_rotvec() / h
    return v, w


def render(points_w, refl, T_wr, v, w, grid: PolarGridCfg, rng, noise: float = 0.02):
    """Polar heatmap (2, E, A, R): intensity and Doppler (radial velocity, m/s)."""
    Ti = inv(T_wr)
    p = points_w @ Ti[:3, :3].T + Ti[:3, 3]
    r = np.linalg.norm(p, axis=1)
    az = np.arctan2(p[:, 1], p[:, 0])
    el = np.arctan2(p[:, 2], np.hypot(p[:, 0], p[:, 1]))
    az_c, el_c, r_c = grid.azimuths(), grid.elevations(), grid.ranges()
    ok = (r > r_c[0]) & (r < r_c[-1]) & (az > az_c[0]) & (az < az_c[-1]) & (el > el_c[0]) & (el < el_c[-1])
    p, r, az, el, a = p[ok], r[ok], az[ok], el[ok], refl[ok]
    amp = a / (1.0 + (r / 4.0) ** 2)
    u = p / r[:, None]
    dop = np.einsum("ij,ij->i", u, -(v[None] + np.cross(w[None], p)))

    fi = [np.interp(el, el_c, np.arange(len(el_c))),
          np.interp(az, az_c, np.arange(len(az_c))),
          np.interp(r, r_c, np.arange(len(r_c)))]
    shape = grid.shape
    I = np.zeros(shape)
    D = np.zeros(shape)
    lo = [np.floor(x).astype(int) for x in fi]
    fr = [x - l for x, l in zip(fi, lo)]
    for de in (0, 1):
        for da in (0, 1):
            for dr in (0, 1):
                idx = [np.clip(lo[0] + de, 0, shape[0] - 1), np.clip(lo[1] + da, 0, shape[1] - 1),
                       np.clip(lo[2] + dr, 0, shape[2] - 1)]
                wt = ((fr[0] if de else 1 - fr[0]) * (fr[1] if da else 1 - fr[1]) * (fr[2] if dr else 1 - fr[2]))
                np.add.at(I, tuple(idx), wt * amp)
                np.add.at(D, tuple(idx), wt * amp * dop)
    sig = (0.8, 1.0, 0.7)  # point-spread function in bins (el, az, range)
    I = gaussian_filter(I, sig)
    D = gaussian_filter(D, sig)
    D = np.where(I > 1e-3, D / np.maximum(I, 1e-6), 0.0)
    I = I * rng.exponential(1.0, shape) ** 0.5 + rng.exponential(noise, shape)  # speckle + floor
    D = D + rng.normal(0, 0.05, shape) * (I > 1e-3)
    return np.stack([I, D]).astype(np.float32)


def make_sequence(n_frames: int, grid: PolarGridCfg, seed: int, dt: float = 0.2):
    rng = np.random.default_rng(seed)
    traj = make_trajectory(n_frames, dt, rng)
    pts, refl = make_scene(traj, rng)
    v, w = body_velocities(traj, dt)
    polar = np.stack([render(pts, refl, traj[k], v[k], w[k], grid, rng) for k in range(n_frames)])
    stamps = 1.6e9 + dt * np.arange(n_frames)
    return polar, stamps, traj
