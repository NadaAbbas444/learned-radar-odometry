"""Extract the strongest radar returns of each frame (points.npy) and velocity labels (velocity.npy).

python scripts/prepare_points.py --config configs/coloradar_4runs.yaml 12_21_2020_ec_hallways_run4 ...

Needed by the Doppler methods (least squares and the learned model). Run after
prepare_coloradar.py (and after split_sequence.py for the training chunks).

--doppler-gain defaults to the ColoRadar correction: the cascade heatmaps store Doppler
1.368x too small for the waveform they were recorded with (see radar_odom/doppler.py).
Use 1 for data whose Doppler is already in m/s.
"""
import argparse
from pathlib import Path

from radar_odom.config import load_config
from radar_odom.doppler import COLORADAR_DOPPLER_GAIN, precompute


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--doppler-gain", type=float, default=COLORADAR_DOPPLER_GAIN)
    ap.add_argument("--k", type=int, default=512)
    ap.add_argument("sequences", nargs="+")
    a = ap.parse_args()
    cfg = load_config(a.config)
    for name in a.sequences:
        precompute(Path(cfg.data.root) / name, cfg.polar, a.k, a.doppler_gain)
        print(f"{name}: points.npy, velocity.npy (Doppler x {a.doppler_gain})", flush=True)


if __name__ == "__main__":
    main()
