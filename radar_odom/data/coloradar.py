"""Reader for the ColoRadar dataset in its plain-file ("devkit") layout.

Expected layout (one sequence, plus the shared calib folder):

    <seq>/groundtruth/groundtruth_poses.txt   x y z qx qy qz qw   (T_world_base)
    <seq>/groundtruth/timestamps.txt
    <seq>/cascade/heatmaps/data/heatmap_<i>.bin   float32
    <seq>/cascade/heatmaps/timestamps.txt
    <calib>/transforms/base_to_cascade.txt     7 numbers: x y z qx qy qz qw
    <calib>/cascade/heatmap_cfg.txt            key value... lines (bins, bin width)

NOT YET VERIFIED AGAINST REAL FILES (no ColoRadar data was available while writing this).
Before training, run `scripts/check_coloradar.py` on one sequence and look at the plot:
walls should be straight in the Cartesian slice. The heatmap memory layout is
configurable (`layout`) because getting it wrong silently scrambles every image.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from ..config import PolarGridCfg
from ..geometry import pose_from_pq
from .sync import synchronise


def _floats(path: Path) -> np.ndarray:
    return np.array([float(v) for v in re.split(r"[\s,]+", path.read_text().strip()) if v])


def read_heatmap_cfg(path: Path) -> PolarGridCfg:
    kv: dict[str, list[str]] = {}
    for line in path.read_text().splitlines():
        parts = line.replace(":", " ").split()
        if parts:
            kv[parts[0]] = parts[1:]
    cfg = PolarGridCfg(
        num_range_bins=int(kv["num_range_bins"][0]),
        range_bin_width=float(kv["range_bin_width"][0]),
        azimuth_bins=[float(v) for v in kv["azimuth_bins"]],
        elevation_bins=[float(v) for v in kv["elevation_bins"]],
    )
    cfg.num_azimuth_bins = len(cfg.azimuth_bins)
    cfg.num_elevation_bins = len(cfg.elevation_bins)
    return cfg


def read_transform(path: Path) -> np.ndarray:
    v = _floats(path)
    if len(v) != 7:
        raise ValueError(f"{path}: expected 7 numbers (x y z qx qy qz qw), got {len(v)}")
    return pose_from_pq(v[:3], v[3:])


def read_poses(path: Path) -> np.ndarray:
    text = path.read_text()
    v = np.loadtxt(path, delimiter="," if "," in text[:500] else None, ndmin=2)
    return pose_from_pq(v[:, :3], v[:, 3:7])


def read_heatmap(path: Path, grid: PolarGridCfg, layout: str = "EARC") -> np.ndarray:
    """Return (C=2, El, Az, R) float32. `layout` is the on-disk axis order of
    E(levation), A(zimuth), R(ange), C(hannel)."""
    n_e, n_a, n_r = grid.shape
    sizes = {"E": n_e, "A": n_a, "R": n_r, "C": 2}
    raw = np.fromfile(path, dtype=np.float32)
    expected = n_e * n_a * n_r * 2
    if raw.size != expected:
        raise ValueError(f"{path}: {raw.size} floats, expected {expected} for grid {grid.shape}x2")
    arr = raw.reshape([sizes[c] for c in layout])
    return np.transpose(arr, [layout.index(c) for c in "CEAR"])


def load_sequence_raw(seq_dir: str | Path, calib_dir: str | Path, layout: str = "EARC",
                      max_gap: float = 0.2):
    """Read one ColoRadar sequence -> (polar (N,2,E,A,R), stamps, T_world_radar, grid)."""
    seq, calib = Path(seq_dir), Path(calib_dir)
    grid = read_heatmap_cfg(calib / "cascade" / "heatmap_cfg.txt")
    T_base_radar = read_transform(calib / "transforms" / "base_to_cascade.txt")
    gt_t = np.loadtxt(seq / "groundtruth" / "timestamps.txt")
    gt_T = read_poses(seq / "groundtruth" / "groundtruth_poses.txt")
    hm_dir = seq / "cascade" / "heatmaps"
    hm_t = np.loadtxt(hm_dir / "timestamps.txt")
    files = sorted((hm_dir / "data").glob("heatmap_*.bin"), key=lambda p: int(p.stem.split("_")[-1]))
    if len(files) != len(hm_t):
        raise ValueError(f"{len(files)} heatmaps but {len(hm_t)} timestamps in {hm_dir}")

    keep, T_world_base = synchronise(hm_t, gt_t, gt_T, max_gap=max_gap)
    polar = np.stack([read_heatmap(f, grid, layout) for f, k in zip(files, keep) if k])
    return polar, hm_t[keep], T_world_base @ T_base_radar, grid
