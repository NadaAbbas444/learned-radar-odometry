"""Convert ColoRadar sequences (plain-file layout) to the processed format.

python scripts/prepare_coloradar.py --raw /path/to/coloradar --calib /path/to/coloradar/calib \
    --out data/coloradar hallways_run0 hallways_run1 ...

Run scripts/check_coloradar.py on the first output before converting everything.
"""
import argparse
from pathlib import Path

from radar_odom.data.coloradar import load_sequence_raw
from radar_odom.data.store import save_sequence


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--calib", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layout", default="EARC", help="on-disk axis order of a heatmap .bin")
    ap.add_argument("--doppler-unit-scale", type=float, default=1.0,
                    help="multiply the Doppler channel by this. The 2_28_2021 outdoors heatmaps store "
                         "Doppler 1000x smaller than the other runs (+-0.0013 instead of +-1.3): use 1000")
    ap.add_argument("sequences", nargs="+")
    a = ap.parse_args()
    for name in a.sequences:
        polar, stamps, poses, grid = load_sequence_raw(Path(a.raw) / name, a.calib, layout=a.layout)
        polar[:, 1] *= a.doppler_unit_scale
        save_sequence(Path(a.out) / name, polar, stamps, poses,
                      {"source": "coloradar", "layout": a.layout, "polar_grid": grid.__dict__,
                       "doppler_unit_scale": a.doppler_unit_scale})
        print(f"{name}: {len(stamps)} frames, grid {grid.shape}, range bin {grid.range_bin_width} m", flush=True)


if __name__ == "__main__":
    main()
