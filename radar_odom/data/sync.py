"""Associate radar frames with ground-truth poses by timestamp."""
from __future__ import annotations

import numpy as np

from ..geometry import interpolate_poses


def synchronise(radar_stamps: np.ndarray, gt_stamps: np.ndarray, gt_poses: np.ndarray,
                max_gap: float = 0.2):
    """Interpolate ground truth at each radar timestamp.

    Returns (keep_mask, poses_for_kept_frames). A radar frame is dropped when it falls
    outside the ground-truth time span or when the bracketing ground-truth samples are
    more than `max_gap` seconds apart (interpolating across a tracking dropout).
    Matching is by value, never by list position or filename order.
    """
    radar_stamps = np.asarray(radar_stamps, dtype=np.float64)
    order = np.argsort(gt_stamps)
    gt_stamps, gt_poses = np.asarray(gt_stamps, dtype=np.float64)[order], gt_poses[order]
    inside = (radar_stamps >= gt_stamps[0]) & (radar_stamps <= gt_stamps[-1])
    j = np.clip(np.searchsorted(gt_stamps, radar_stamps), 1, len(gt_stamps) - 1)
    gap = gt_stamps[j] - gt_stamps[j - 1]
    keep = inside & (gap <= max_gap)
    poses = interpolate_poses(radar_stamps[keep], gt_stamps, gt_poses) if keep.any() else np.zeros((0, 4, 4))
    return keep, poses
