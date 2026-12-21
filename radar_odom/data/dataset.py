"""Pair dataset: (frame k, frame k+s) from the SAME sequence, label = T_k_(k+s) in frame k.

Splits are made by whole sequence (see config), so no radar frame used for training ever
appears in validation or test.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Sequence as Seq

import numpy as np
import torch
from torch.utils.data import Dataset

from ..geometry import inv, relative, to_twist
from .store import Sequence, load_sequence


def load_split(root: str | Path, names: Seq[str]) -> List[Sequence]:
    return [load_sequence(Path(root) / n) for n in names]


def make_pairs(seqs: List[Sequence], strides: Seq[int]) -> np.ndarray:
    """(M, 3) int array of (sequence index, k, k+s)."""
    out = []
    for si, s in enumerate(seqs):
        for st in strides:
            k = np.arange(len(s) - st)
            out.append(np.stack([np.full_like(k, si), k, k + st], 1))
    return np.concatenate(out) if out else np.zeros((0, 3), int)


def pair_labels(seqs: List[Sequence], pairs: np.ndarray) -> np.ndarray:
    return np.stack([to_twist(relative(seqs[i].poses[a], seqs[i].poses[b])) for i, a, b in pairs])


def normalise_frame(polar: np.ndarray, use_doppler: bool, doppler_scale: float) -> np.ndarray:
    """(C, E, A, R) stored -> network input.

    Stored intensity is log1p. The per-frame median (the noise floor, which fills most of
    a real radar frame) is subtracted and the result scaled to [0, 1], so returns stand
    out against an empty background instead of sitting on a ~0.5 floor.
    """
    inten = np.maximum(polar[0].astype(np.float32), 0)
    floor = float(np.median(inten))
    inten = np.clip((inten - floor) / max(float(inten.max()) - floor, 1e-6), 0, 1)
    if not use_doppler:
        return inten[None]
    # Doppler is random in noise cells (most of a real frame): weight it by the
    # floor-removed intensity so only actual returns carry velocity.
    dop = np.clip(polar[1].astype(np.float32) / doppler_scale, -1, 1) * inten
    return np.stack([inten, dop])


class PairDataset(Dataset):
    def __init__(self, seqs: List[Sequence], strides: Seq[int], label_mean: np.ndarray, label_std: np.ndarray,
                 use_doppler: bool = True, doppler_scale: float = 2.0, reverse_aug: bool = False):
        self.seqs = seqs
        self.pairs = make_pairs(seqs, strides)
        self.labels = pair_labels(seqs, self.pairs) if len(self.pairs) else np.zeros((0, 6))
        self.mean = np.asarray(label_mean, dtype=np.float32)
        self.std = np.asarray(label_std, dtype=np.float32)
        self.use_doppler = use_doppler
        self.doppler_scale = doppler_scale
        self.reverse_aug = reverse_aug

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, i):
        si, a, b = self.pairs[i]
        s = self.seqs[si]
        T = relative(s.poses[a], s.poses[b])
        if self.reverse_aug and np.random.rand() < 0.5:
            a, b, T = b, a, inv(T)
        x = np.concatenate([normalise_frame(s.polar[a], self.use_doppler, self.doppler_scale),
                            normalise_frame(s.polar[b], self.use_doppler, self.doppler_scale)])
        y = (to_twist(T).astype(np.float32) - self.mean) / self.std
        return torch.from_numpy(x), torch.from_numpy(y)


def label_stats(seqs: List[Sequence], strides: Seq[int], reverse_aug: bool):
    lab = pair_labels(seqs, make_pairs(seqs, strides))
    if reverse_aug:  # the inverted pairs are part of the training distribution too
        P = make_pairs(seqs, strides)
        lab = np.concatenate([lab, np.stack([to_twist(relative(seqs[i].poses[b], seqs[i].poses[a]))
                                             for i, a, b in P])])
    return lab.mean(0), lab.std(0) + 1e-6
