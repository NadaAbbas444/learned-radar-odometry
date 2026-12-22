"""Evaluate every method on many unseen runs and several training seeds.

python scripts/evaluate_all.py --config configs/coloradar_4runs.yaml --cnn runs/coloradar_4runs_dopmask \
    --doppler runs/doppler_net runs/doppler_net_seed1 runs/doppler_net_seed2 \
    --test 12_21_2020_ec_hallways_run4 12_21_2020_arpg_lab_run4 2_24_2021_aspen_run0 ...

Each test run needs polar.npy, points.npy and gyro_rot.npy (prepare_coloradar.py,
radar_odom.doppler.precompute, prepare_imu.py). Rotation is the gyro's for every method
except "CNN alone". Writes runs/evaluation/{metrics.json,results.md} and
docs/figures/{all_runs_trajectories,all_runs_bars}.png.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from radar_odom.config import Config, _build, load_config
from radar_odom.data.dataset import PairDataset, load_split
from radar_odom.doppler import DopplerVelocityNet, lsq_velocity
from radar_odom.evaluate import predict
from radar_odom.geometry import compose_trajectory, from_twist, rotation_angle, umeyama_se3
from radar_odom.imu import heading_error_deg
from radar_odom.model import RadarOdomNet

TRAIN_ENVS = ("ec_hallways", "arpg_lab")  # environments present in the training runs
C = {"CNN": "C0", "lsq": "C2", "learned": "C3", "none": "0.6"}


def align(P, G):
    A = umeyama_se3(P, G)
    return P @ A[:3, :3].T + A[:3, 3]


def ate(P, G):
    return float(np.sqrt(((align(P, G) - G) ** 2).sum(1).mean()))


def chain(R, t):
    T = np.tile(np.eye(4), (len(t), 1, 1))
    T[:, :3, :3], T[:, :3, 3] = R, t
    return compose_trajectory(T)[:, :3, 3]


def short(name):
    return name.split("_", 3)[3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--cnn", required=True)
    ap.add_argument("--doppler", nargs="+", required=True, help="one run folder per training seed")
    ap.add_argument("--test", nargs="+", required=True)
    ap.add_argument("--out", default="runs/evaluation")
    ap.add_argument("--figs", default="docs/figures")
    a = ap.parse_args()
    out, figs = Path(a.out), Path(a.figs)
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_config(a.config)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(Path(a.cnn) / "best.pt", map_location="cpu", weights_only=False)
    ccfg: Config = _build(Config, ck["config"])
    cnn = RadarOdomNet(ccfg.polar, ccfg.cartesian, 4, base=ccfg.train.base_channels).to(dev)
    cnn.load_state_dict(ck["model"])
    nets = []
    for d in a.doppler:
        dk = torch.load(Path(d) / "best.pt", map_location="cpu", weights_only=False)
        net = DopplerVelocityNet(dk["doppler_scale"]).eval()
        net.load_state_dict(dk["model"])
        nets.append(net)

    rep, plots = {}, []
    for seq in load_split(cfg.data.root, a.test):
        d = Path(cfg.data.root) / seq.name
        ds = PairDataset([seq], [1], ck["mean"], ck["std"], ccfg.data.use_doppler, ccfg.data.doppler_scale)
        T_gt = from_twist(ds.labels)
        R_gt, t_gt = T_gt[:, :3, :3], T_gt[:, :3, 3]
        G = compose_trajectory(T_gt)[:, :3, 3]
        length = float(np.linalg.norm(np.diff(G, axis=0), axis=1).sum())
        n = len(t_gt)
        cnn_T = from_twist(predict(cnn, ds, dev))
        pts = np.load(d / "points.npy")
        dt = np.diff(seq.stamps)[:, None]
        R_gyro = np.load(d / "gyro_rot.npy")
        integ = lambda v: dt * (v[:-1] + v[1:]) / 2
        t_lsq = integ(np.stack([lsq_velocity(p) for p in pts]))
        with torch.no_grad():
            t_net = [integ(net(torch.from_numpy(pts))[0].numpy()) for net in nets]
        step = lambda t: float(100 * np.linalg.norm(t - t_gt, axis=1).mean())
        rot = lambda R: float(np.rad2deg(rotation_angle(np.swapaxes(R, 1, 2) @ R_gt)).mean())
        pct = lambda P: 100 * ate(P, G) / length
        learned = [pct(chain(R_gyro, t)) for t in t_net]
        rep[seq.name] = {
            "environment_in_training": short(seq.name).rsplit("_run", 1)[0] in TRAIN_ENVS,
            "path_m": length, "duration_s": float(seq.stamps[-1] - seq.stamps[0]), "frames": n + 1,
            "mean_speed_mps": float(length / (seq.stamps[-1] - seq.stamps[0])),
            "step_err_cm": {"CNN": step(cnn_T[:, :3, 3]), "lsq": step(t_lsq),
                            "learned_per_seed": [step(t) for t in t_net]},
            "ate_pct_path": {"CNN alone": pct(chain(cnn_T[:, :3, :3], cnn_T[:, :3, 3])),
                             "CNN + gyro": pct(chain(R_gyro, cnn_T[:, :3, 3])),
                             "lsq + gyro": pct(chain(R_gyro, t_lsq)),
                             "learned + gyro per seed": learned,
                             "learned + true rotation": pct(chain(R_gt, t_net[0]))},
            "rot_err_deg_per_step": {"gyro": rot(R_gyro), "CNN": rot(cnn_T[:, :3, :3]),
                                     "none": rot(np.repeat(np.eye(3)[None], n, 0))},
            "orientation_err_max_deg": float(heading_error_deg(R_gyro, seq.poses).max()),
        }
        plots.append((seq.name, G, align(chain(R_gyro, t_net[0]), G),
                      align(chain(cnn_T[:, :3, :3], cnn_T[:, :3, 3]), G), length, float(np.mean(learned))))
        print(seq.name, json.dumps(rep[seq.name]["ate_pct_path"]), flush=True)
    (out / "metrics.json").write_text(json.dumps(rep, indent=2))

    names = list(rep)
    md = ["| run | environment seen in training | path [m] | rotation err/step: gyro [deg] | CNN [deg] | "
          "ATE % path: CNN alone | CNN + gyro | least squares + gyro | learned + gyro (seeds) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for s in names:
        r = rep[s]; A = r["ate_pct_path"]; L = A["learned + gyro per seed"]
        md.append(f"| {short(s)} | {'yes' if r['environment_in_training'] else 'no'} | {r['path_m']:.0f} | "
                  f"{r['rot_err_deg_per_step']['gyro']:.2f} | {r['rot_err_deg_per_step']['CNN']:.2f} | "
                  f"{A['CNN alone']:.1f} | {A['CNN + gyro']:.1f} | {A['lsq + gyro']:.1f} | "
                  f"{np.mean(L):.1f} ± {np.std(L):.1f} |")
    (out / "results.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))

    # figure 1: every run from above
    k = len(plots); cols = min(4, k); rows = int(np.ceil(k / cols))
    fig, axs = plt.subplots(rows, cols, figsize=(4.3 * cols, 4.2 * rows), squeeze=False)
    for ax in axs.ravel()[k:]:
        ax.axis("off")
    for ax, (s, G, P, Pc, length, p) in zip(axs.ravel(), plots):
        ax.plot(G[:, 0], G[:, 1], "k", lw=2.6, label="ground truth")
        ax.plot(Pc[:, 0], Pc[:, 1], C["CNN"], lw=1, ls=":", label="CNN alone")
        ax.plot(P[:, 0], P[:, 1], C["learned"], lw=1.6, label="learned Doppler + gyro")
        new = "" if rep[s]["environment_in_training"] else "new environment\n"
        ax.set_title(f"{short(s)}\n{new}{length:.0f} m, error {p:.1f} % of path", fontsize=10,
                     color="k" if rep[s]["environment_in_training"] else "#005792")
        ax.axis("equal"); ax.set_xticks([]); ax.set_yticks([])
    axs[0, 0].legend(fontsize=8, loc="best")
    fig.tight_layout(); fig.savefig(figs / "all_runs_trajectories.png", dpi=130); plt.close(fig)

    # figure 2: bars per run
    x = np.arange(len(names)); lab = [short(s).replace("_run", "\nrun ") for s in names]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(max(9, 1.5 * len(names)), 7.4))
    w = 0.27
    for i, (key, name) in enumerate([("none", "no rotation"), ("CNN", "CNN"), ("gyro", "gyro")]):
        a1.bar(x + (i - 1) * w, [rep[s]["rot_err_deg_per_step"][key] for s in names], w, color=C.get(key, C["learned"]),
               edgecolor="k", lw=0.4, label=name)
    a1.set_xticks(x); a1.set_xticklabels(lab, fontsize=8.5)
    a1.set_ylabel("rotation error per step [deg]"); a1.set_title("Rotation, every test run (lower is better)")
    a1.legend(fontsize=8.5, ncol=3)
    w = 0.2
    series = [("CNN alone", C["CNN"], "//"), ("CNN + gyro", C["CNN"], ""), ("lsq + gyro", C["lsq"], "")]
    for i, (key, col, hatch) in enumerate(series):
        a2.bar(x + (i - 1.5) * w, [rep[s]["ate_pct_path"][key] for s in names], w, color=col, hatch=hatch,
               alpha=0.55 if hatch else 1, edgecolor="k", lw=0.4,
               label=key.replace("lsq", "Doppler least squares"))
    L = np.array([rep[s]["ate_pct_path"]["learned + gyro per seed"] for s in names])
    a2.bar(x + 1.5 * w, L.mean(1), w, yerr=[L.mean(1) - L.min(1), L.max(1) - L.mean(1)], capsize=3,
           color=C["learned"], edgecolor="k", lw=0.4, label=f"learned Doppler + gyro ({L.shape[1]} seeds, min–max)")
    for xi, v in zip(x, L.mean(1)):
        a2.text(xi + 1.5 * w, v + 0.35, f"{v:.1f}", ha="center", fontsize=8)
    a2.set_xticks(x); a2.set_xticklabels(lab, fontsize=8.5)
    for t, s in zip(a2.get_xticklabels(), names):
        if not rep[s]["environment_in_training"]:
            t.set_color("#005792")
    for t, s in zip(a1.get_xticklabels(), names):
        if not rep[s]["environment_in_training"]:
            t.set_color("#005792")
    top = max(12.0, 1.25 * max(max(rep[s]["ate_pct_path"][k] for k in ("CNN + gyro", "lsq + gyro")) for s in names))
    a2.set_ylim(0, top)
    for xi, s in zip(x, names):
        v = rep[s]["ate_pct_path"]["CNN alone"]
        if v > top:
            a2.text(xi - 1.5 * w, top * 0.96, f"{v:.0f}", ha="center", va="top", fontsize=8, color="k")
    a2.set_ylabel("trajectory error [% of path]")
    a2.set_title("Trajectory, every test run (blue labels: environment never seen in training)")
    a2.legend(fontsize=8.5, ncol=2)
    fig.tight_layout(); fig.savefig(figs / "all_runs_bars.png", dpi=130); plt.close(fig)


if __name__ == "__main__":
    main()
