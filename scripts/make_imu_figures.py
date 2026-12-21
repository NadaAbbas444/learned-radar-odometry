"""Result figures for gyro rotation and the full odometry (README).

python scripts/make_imu_figures.py --config configs/coloradar_4runs.yaml \
    --cnn runs/coloradar_4runs_dopmask --doppler runs/doppler_net \
    --raw data/coloradar_raw --calib data/coloradar_raw/calib

Writes to docs/figures/:
  before_after.png     top view: ground truth, CNN alone, learned Doppler + gyro
  gyro_vs_truth.png    turn rate per radar step: gyro vs ground truth
  summary_bars.png     rotation error per step and trajectory error, per method
  position_error.png   position error along the run, per method (gyro rotation)
  bias_ablation.png    chained orientation error with and without the bias step
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from radar_odom.config import Config, _build, load_config
from radar_odom.data.coloradar import read_transform
from radar_odom.data.dataset import PairDataset, load_split
from radar_odom.doppler import DopplerVelocityNet, lsq_velocity
from radar_odom.evaluate import predict
from radar_odom.geometry import compose_trajectory, from_twist, rotation_angle, umeyama_se3
from radar_odom.imu import heading_error_deg, integrate_gyro, read_imu, standstill_bias
from radar_odom.model import RadarOdomNet

COL = {"truth": "k", "CNN": "C0", "lsq": "C2", "learned": "C3", "none": "0.6"}


def align(P, G):
    A = umeyama_se3(P, G)
    return P @ A[:3, :3].T + A[:3, 3]


def rmse(P, G):
    return float(np.sqrt(((align(P, G) - G) ** 2).sum(1).mean()))


def chain(R, t):
    T = np.tile(np.eye(4), (len(t), 1, 1))
    T[:, :3, :3], T[:, :3, 3] = R, t
    return compose_trajectory(T)[:, :3, 3]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--cnn", required=True)
    ap.add_argument("--doppler", required=True)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--calib", required=True)
    ap.add_argument("--out", default="docs/figures")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cfg = load_config(a.config)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(Path(a.cnn) / "best.pt", map_location="cpu", weights_only=False)
    ccfg: Config = _build(Config, ck["config"])
    cnn = RadarOdomNet(ccfg.polar, ccfg.cartesian, 4, base=ccfg.train.base_channels).to(dev)
    cnn.load_state_dict(ck["model"])
    dk = torch.load(Path(a.doppler) / "best.pt", map_location="cpu", weights_only=False)
    dnet = DopplerVelocityNet(dk["doppler_scale"]).eval()
    dnet.load_state_dict(dk["model"])
    tf = Path(a.calib) / "transforms"
    R_radar_imu = read_transform(tf / "base_to_cascade.txt")[:3, :3].T @ read_transform(tf / "base_to_imu.txt")[:3, :3]

    runs = []
    for seq in load_split(cfg.data.root, cfg.data.test):
        d = Path(cfg.data.root) / seq.name
        ds = PairDataset([seq], [1], ck["mean"], ck["std"], ccfg.data.use_doppler, ccfg.data.doppler_scale)
        T_gt = from_twist(ds.labels)
        R_gt = T_gt[:, :3, :3]
        cnn_T = from_twist(predict(cnn, ds, dev))
        pts = np.load(d / "points.npy")
        dt = np.diff(seq.stamps)[:, None]
        with torch.no_grad():
            v_net = dnet(torch.from_numpy(pts))[0].numpy()
        v_lsq = np.stack([lsq_velocity(p) for p in pts])
        R_gyro = np.load(d / "gyro_rot.npy")
        ti, _, g = read_imu(Path(a.raw) / seq.name)
        R_nobias = integrate_gyro(ti, g @ R_radar_imu.T, seq.stamps)
        runs.append(dict(
            name=seq.name.replace("12_21_2020_", ""), t=seq.stamps - seq.stamps[0], dt=dt[:, 0], poses=seq.poses,
            G=compose_trajectory(T_gt)[:, :3, 3], R_gt=R_gt, R_gyro=R_gyro, R_nobias=R_nobias, R_cnn=cnn_T[:, :3, :3],
            t_cnn=cnn_T[:, :3, 3], t_lsq=dt * (v_lsq[:-1] + v_lsq[1:]) / 2, t_net=dt * (v_net[:-1] + v_net[1:]) / 2,
            bias=standstill_bias(ti, g)))
    n = len(runs)
    step = lambda R, r: np.rad2deg(rotation_angle(np.swapaxes(R, 1, 2) @ r["R_gt"]))

    # 1. before / after, top view
    fig, axs = plt.subplots(1, n, figsize=(6.6 * n, 5.6), squeeze=False)
    for ax, r in zip(axs[0], runs):
        G = r["G"]
        before = chain(r["R_cnn"], r["t_cnn"])
        after = chain(r["R_gyro"], r["t_net"])
        ax.plot(G[:, 0], G[:, 1], "k", lw=3, label="ground truth")
        ax.plot(*align(before, G)[:, :2].T, COL["CNN"], lw=1.5, ls=":",
                label=f"before: CNN translation + CNN rotation ({rmse(before, G):.1f} m)")
        ax.plot(*align(after, G)[:, :2].T, COL["learned"], lw=2,
                label=f"now: learned Doppler + gyro ({rmse(after, G):.1f} m)")
        ax.plot(G[0, 0], G[0, 1], "ko", ms=7)
        ax.set_title(f"{r['name']} (unseen, {np.linalg.norm(np.diff(G, axis=0), axis=1).sum():.0f} m)")
        ax.axis("equal"); ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]"); ax.grid(alpha=0.3)
        ax.legend(fontsize=8.5, loc="best")
    fig.suptitle("Estimated path, aligned to ground truth (no ground truth used to build it)", fontsize=11)
    fig.tight_layout(); fig.savefig(out / "before_after.png", dpi=130); plt.close(fig)

    # 2. turn rate: gyro vs ground truth (yaw component, per radar step)
    fig, axs = plt.subplots(n, 1, figsize=(11, 2.9 * n), squeeze=False)
    for ax, r in zip(axs[:, 0], runs):
        yaw = lambda R: np.rad2deg(Rotation.from_matrix(R).as_rotvec()[:, 2] / r["dt"])
        wg, wt, wc = yaw(r["R_gyro"]), yaw(r["R_gt"]), yaw(r["R_cnn"])
        ax.plot(r["t"][1:], wt, "k", lw=2.4, label="ground truth")
        ax.plot(r["t"][1:], wc, COL["CNN"], lw=0.9, alpha=0.8, label=f"CNN (r = {np.corrcoef(wc, wt)[0, 1]:.2f})")
        ax.plot(r["t"][1:], wg, COL["learned"], lw=1.1, label=f"gyro (r = {np.corrcoef(wg, wt)[0, 1]:.3f})")
        ax.set_ylabel("turn rate (yaw) [deg/s]"); ax.set_title(r["name"], fontsize=10); ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="upper right", ncol=3)
    axs[-1, 0].set_xlabel("time [s]")
    fig.tight_layout(); fig.savefig(out / "gyro_vs_truth.png", dpi=130); plt.close(fig)

    # 3. bars
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [1, 1.5]})
    w = 0.8 / n
    rot = [("no rotation", lambda r: np.repeat(np.eye(3)[None], len(r["R_gt"]), 0), COL["none"]),
           ("CNN", lambda r: r["R_cnn"], COL["CNN"]), ("gyro", lambda r: r["R_gyro"], COL["learned"])]
    for i, r in enumerate(runs):
        vals = [step(f(r), r).mean() for _, f, _ in rot]
        b = a1.bar(np.arange(len(rot)) + i * w, vals, w, color=[c for *_, c in rot],
                   alpha=1 - 0.4 * i, edgecolor="k", lw=0.5)
        a1.bar_label(b, fmt="%.2f°", fontsize=8)
    a1.set_xticks(np.arange(len(rot)) + w * (n - 1) / 2); a1.set_xticklabels([k for k, *_ in rot])
    a1.set_ylabel("rotation error per radar step [deg]"); a1.set_title("Rotation (lower is better)")
    traj = [("CNN\n+ CNN rotation", lambda r: chain(r["R_cnn"], r["t_cnn"]), COL["CNN"]),
            ("CNN\n+ gyro", lambda r: chain(r["R_gyro"], r["t_cnn"]), COL["CNN"]),
            ("Doppler least squares\n+ gyro", lambda r: chain(r["R_gyro"], r["t_lsq"]), COL["lsq"]),
            ("learned Doppler\n+ gyro", lambda r: chain(r["R_gyro"], r["t_net"]), COL["learned"]),
            ("learned Doppler\n+ true rotation", lambda r: chain(r["R_gt"], r["t_net"]), "0.35")]
    for i, r in enumerate(runs):
        vals = [rmse(f(r), r["G"]) for _, f, _ in traj]
        b = a2.bar(np.arange(len(traj)) + i * w, vals, w, color=[c for *_, c in traj],
                   alpha=1 - 0.4 * i, edgecolor="k", lw=0.5)
        a2.bar_label(b, fmt="%.1f", fontsize=8)
    a2.set_xticks(np.arange(len(traj)) + w * (n - 1) / 2); a2.set_xticklabels([k for k, *_ in traj], fontsize=8)
    a2.set_ylabel("trajectory error (ATE) [m]"); a2.set_title("Trajectory (lower is better)")
    fig.text(0.5, 0.01, "solid: " + runs[0]["name"] + (f"     lighter: {runs[1]['name']}" if n > 1 else ""),
             ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(out / "summary_bars.png", dpi=130); plt.close(fig)

    # 4. position error along the run
    fig, axs = plt.subplots(1, n, figsize=(6.6 * n, 3.8), squeeze=False)
    for ax, r in zip(axs[0], runs):
        G = r["G"]
        for lab, P, c, ls in [("CNN + CNN rotation", chain(r["R_cnn"], r["t_cnn"]), COL["CNN"], ":"),
                              ("CNN + gyro", chain(r["R_gyro"], r["t_cnn"]), COL["CNN"], "-"),
                              ("Doppler least squares + gyro", chain(r["R_gyro"], r["t_lsq"]), COL["lsq"], "-"),
                              ("learned Doppler + gyro", chain(r["R_gyro"], r["t_net"]), COL["learned"], "-")]:
            ax.plot(r["t"], np.linalg.norm(align(P, G) - G, axis=1), color=c, ls=ls, lw=1.6, label=lab)
        ax.set_title(r["name"], fontsize=10); ax.set_xlabel("time [s]"); ax.set_ylabel("position error [m]")
        ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "position_error.png", dpi=130); plt.close(fig)

    # 5. bias ablation
    fig, axs = plt.subplots(1, n, figsize=(6.6 * n, 3.6), squeeze=False)
    for ax, r in zip(axs[0], runs):
        e1, e0 = heading_error_deg(r["R_gyro"], r["poses"]), heading_error_deg(r["R_nobias"], r["poses"])
        ax.plot(r["t"], e0, "C1", lw=1.6, label=f"raw gyro (end {e0[-1]:.1f}°)")
        ax.plot(r["t"], e1, COL["learned"], lw=1.6, label=f"bias removed (end {e1[-1]:.1f}°)")
        ax.set_title(f"{r['name']}: bias {np.rad2deg(np.linalg.norm(r['bias'])):.2f} deg/s", fontsize=10)
        ax.set_xlabel("time [s]"); ax.set_ylabel("orientation error [deg]"); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "bias_ablation.png", dpi=130); plt.close(fig)
    print("wrote", sorted(p.name for p in out.iterdir()))


if __name__ == "__main__":
    main()
