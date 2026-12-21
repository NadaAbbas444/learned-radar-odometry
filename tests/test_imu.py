import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from radar_odom.geometry import rotation_angle
from radar_odom.imu import heading_error_deg, integrate_gyro, standstill_bias


def test_constant_rate_gives_exact_rotation_at_unaligned_times():
    w = np.array([0.1, -0.2, 0.7])
    t = np.arange(0, 5, 0.01)
    q = np.array([0.503, 0.7, 1.2345, 4.01])  # query times between IMU samples
    R = integrate_gyro(t, np.tile(w, (len(t), 1)), q)
    for k in range(len(q) - 1):
        expected = Rotation.from_rotvec(w * (q[k + 1] - q[k])).as_matrix()
        np.testing.assert_allclose(R[k], expected, atol=1e-9)


def test_varying_rate_matches_known_orientation():
    # orientation R(t) = Rz(yaw(t)) Ry(pitch(t)); body rate from finite differences of R
    t = np.arange(0, 4, 0.005)
    Rt = Rotation.from_euler("ZY", np.stack([0.8 * np.sin(t), 0.3 * t], 1))
    rel = (Rt[:-1].inv() * Rt[1:]).as_rotvec() / np.diff(t)[:, None]  # rate at midpoints
    gyro = np.vstack([rel[:1], 0.5 * (rel[:-1] + rel[1:]), rel[-1:]])
    q = np.array([0.5, 1.5, 3.5])
    R = integrate_gyro(t, gyro, q)
    for k in range(2):
        expected = (Rt[np.searchsorted(t, q[k])].inv() * Rt[np.searchsorted(t, q[k + 1])]).as_matrix()
        assert np.rad2deg(rotation_angle(R[k].T @ expected)) < 0.05


def test_bias_from_standstill_and_refusal_when_moving():
    rng = np.random.default_rng(0)
    t = np.arange(0, 3, 0.01)
    bias = np.array([0.001, -0.003, 0.002])
    g = bias + rng.normal(0, 0.002, (len(t), 3))
    np.testing.assert_allclose(standstill_bias(t, g), bias, atol=5e-4)
    g[:50] += np.array([0.0, 0.0, 0.5])  # turning during the window
    with pytest.raises(ValueError):
        standstill_bias(t, g)


def test_uncorrected_bias_shows_up_as_drift():
    t = np.arange(0, 100, 0.01)
    q = np.arange(1, 99, 0.2)
    bias = np.array([0.0, 0.0, 0.003])  # rad/s, the size seen in ColoRadar
    R = integrate_gyro(t, np.tile(bias, (len(t), 1)), q)
    poses = np.tile(np.eye(4), (len(q), 1, 1))  # truth: no rotation
    drift = heading_error_deg(R, poses)
    assert drift[0] == 0
    np.testing.assert_allclose(drift[-1], np.rad2deg(0.003 * (q[-1] - q[0])), rtol=1e-6)


def test_query_outside_imu_span_is_rejected():
    t = np.arange(0, 1, 0.01)
    with pytest.raises(ValueError):
        integrate_gyro(t, np.zeros((len(t), 3)), np.array([0.5, 1.5]))
