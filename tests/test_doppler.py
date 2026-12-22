import numpy as np
import torch

from radar_odom.doppler import (COLORADAR_DOPPLER_GAIN, COLORADAR_STORED_DOPPLER_BIN, DopplerVelocityNet,
                                doppler_bin_width, extract_points, lsq_velocity)
from radar_odom.config import PolarGridCfg


def static_scene_points(v, w, n=400, seed=0):
    """Doppler of static reflectors seen by a radar moving with linear v, angular w."""
    rng = np.random.default_rng(seed)
    u = rng.normal(size=(n, 3)); u[:, 0] = np.abs(u[:, 0]); u /= np.linalg.norm(u, axis=1, keepdims=True)
    r = rng.uniform(1, 7, n)
    p = u * r[:, None]
    d = np.einsum("ij,ij->i", u, -(v + np.cross(w, p)))
    return np.concatenate([u, r[:, None], d[:, None], np.ones((n, 1))], 1).astype(np.float32)


def test_doppler_recovers_velocity_and_is_blind_to_rotation():
    v = np.array([0.8, -0.3, 0.1])
    a = static_scene_points(v, np.zeros(3))
    b = static_scene_points(v, np.array([0.0, 0.2, 1.5]))  # same v, fast rotation
    np.testing.assert_allclose(a[:, 4], b[:, 4], atol=1e-6)  # identical Doppler: rotation unobservable
    np.testing.assert_allclose(lsq_velocity(a, keep_frac=1.0, ridge=0), v, atol=1e-5)


def test_doppler_net_shapes_and_physics_solve():
    net = DopplerVelocityNet()
    p = torch.from_numpy(np.stack([static_scene_points(np.array([0.5, 0.2, 0.0]), np.zeros(3), seed=i)
                                   for i in range(4)]))
    v, w = net(p)
    assert v.shape == (4, 3) and w.shape == (4, 400)
    # any positive weights solve the noise-free system exactly (up to the small ridge)
    np.testing.assert_allclose(v.detach().numpy(), np.tile([0.5, 0.2, 0.0], (4, 1)), atol=0.02)


def test_coloradar_doppler_gain_follows_from_the_waveform():
    # 77 GHz, 12 TX in turn, 16 chirps, 45 us per chirp -> 0.2253 m/s per bin, not the stored 0.1647
    assert abs(doppler_bin_width() - 0.2253) < 2e-4
    assert abs(doppler_bin_width() / COLORADAR_STORED_DOPPLER_BIN - COLORADAR_DOPPLER_GAIN) < 0.005


def test_extract_points_applies_doppler_gain():
    grid = PolarGridCfg(num_range_bins=8, range_bin_width=0.5, azimuth_bins=[-0.2, 0.0, 0.2], elevation_bins=[0.0])
    rng = np.random.default_rng(0)
    stored = rng.normal(size=(2, 1, 3, 8)).astype(np.float32)
    a, b = extract_points(stored, grid, k=5), extract_points(stored, grid, k=5, doppler_gain=COLORADAR_DOPPLER_GAIN)
    np.testing.assert_allclose(b[:, 4], a[:, 4] * COLORADAR_DOPPLER_GAIN, rtol=1e-6)
    np.testing.assert_allclose(np.delete(b, 4, 1), np.delete(a, 4, 1))
