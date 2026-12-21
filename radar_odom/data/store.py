"""On-disk format of one processed sequence (a directory):

    polar.npy   (N, C, El, Az, R) float16   radar heatmaps, C = [log1p(intensity), doppler]
    stamps.npy  (N,) float64                heatmap timestamps (s)
    poses.npy   (N, 4, 4) float64           T_world_radar at each heatmap timestamp
    meta.json   free-form provenance

One image <-> one pose by construction (same index), so images and labels cannot drift
apart the way separate per-file folders could.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Sequence:
    name: str
    polar: np.ndarray  # memmap
    stamps: np.ndarray
    poses: np.ndarray

    def __len__(self) -> int:
        return len(self.stamps)


def save_sequence(out_dir: str | Path, polar: np.ndarray, stamps: np.ndarray, poses: np.ndarray,
                  meta: dict | None = None) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    assert polar.ndim == 5 and len(polar) == len(stamps) == len(poses)
    assert np.all(np.diff(stamps) > 0), "timestamps must be strictly increasing"
    # Raw intensities reach ~1e6 (float16 max is 65504): store log1p(intensity) instead.
    stored = np.empty(polar.shape, np.float16)
    stored[:, 0] = np.log1p(np.maximum(polar[:, 0], 0))
    stored[:, 1:] = polar[:, 1:]
    np.save(out / "polar.npy", stored)
    meta = dict(meta or {}, intensity="log1p")
    np.save(out / "stamps.npy", stamps.astype(np.float64))
    np.save(out / "poses.npy", poses.astype(np.float64))
    (out / "meta.json").write_text(json.dumps(meta, indent=2))


def load_sequence(path: str | Path) -> Sequence:
    p = Path(path)
    return Sequence(
        name=p.name,
        polar=np.load(p / "polar.npy", mmap_mode="r"),
        stamps=np.load(p / "stamps.npy"),
        poses=np.load(p / "poses.npy"),
    )
