"""Concept diagrams for the README: python scripts/make_concept_figures.py

Writes to docs/figures/:
  pipeline.png         the two branches (radar -> translation, gyro -> rotation) and how they join
  doppler_concept.png  why Doppler measures translation but is blind to rotation
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Wedge

RADAR, GYRO, JOIN, INK = "#c44545", "#005792", "#2f6f69", "#061e2d"


def box(ax, x, y, w, h, title, sub, color, fill=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12", lw=1.8,
                                edgecolor=color, facecolor=color if fill else "white"))
    c = "white" if fill else INK
    ax.text(x + w / 2, y + h * 0.63, title, ha="center", va="center", fontsize=10.5, weight="bold", color=c)
    ax.text(x + w / 2, y + h * 0.27, sub, ha="center", va="center", fontsize=8.5, color=c, alpha=0.9)


def arrow(ax, a, b, color=INK, rad=0.0):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=14, lw=1.6, color=color,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2))


def pipeline(out):
    fig, ax = plt.subplots(figsize=(13, 4.6))
    ax.set_xlim(0, 13); ax.set_ylim(0, 4.6); ax.axis("off")
    w, h = 2.2, 1.05
    xs = [0.15, 2.7, 5.25, 7.8]
    top = [("Radar frame", "5 Hz heatmap"), ("512 strongest returns", "direction, range, Doppler"),
           ("PointNet", "trust weight per return"), ("Weighted least squares", "solve d = −u·v")]
    bot = [("Gyroscope", "100 Hz angular rate"), ("Remove bias", "mean while standing still"),
           ("Radar frame axes", "calibration rotation"), ("Integrate", "between radar frames")]
    for row, y, col in ((top, 3.1, RADAR), (bot, 0.45, GYRO)):
        for i, (t, s) in enumerate(row):
            box(ax, xs[i], y, w, h, t, s, col)
            if i:
                arrow(ax, (xs[i - 1] + w, y + h / 2), (xs[i], y + h / 2), col)
    ax.text(10.15, 3.95, "velocity v\n→ translation", ha="left", fontsize=9.5, color=RADAR, weight="bold")
    ax.text(10.15, 0.28, "rotation R", ha="left", fontsize=9.5, color=GYRO, weight="bold")
    box(ax, 10.45, 1.72, 2.45, 1.15, "Chain the steps", "pose ← pose · (R, t)  =  trajectory", JOIN, fill=True)
    arrow(ax, (xs[3] + w, 3.1 + h / 2), (11.7, 2.87), RADAR, rad=-0.25)
    arrow(ax, (xs[3] + w, 0.45 + h / 2), (11.7, 1.72), GYRO, rad=0.25)
    ax.text(0.15, 4.35, "TRANSLATION  from radar Doppler (learned)", fontsize=10, color=RADAR, weight="bold")
    ax.text(0.15, 1.7, "ROTATION  from the IMU gyroscope (no learning)", fontsize=10, color=GYRO, weight="bold")
    fig.tight_layout(pad=0.3); fig.savefig(out / "pipeline.png", dpi=140); plt.close(fig)


def doppler_concept(out):
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.6))
    ang = np.deg2rad(np.linspace(-65, 65, 9))
    r = 4.0
    pts = np.c_[r * np.sin(ang), r * np.cos(ang)]  # x right, y forward
    for ax, mode in zip(axs, ("move", "turn")):
        ax.add_patch(Wedge((0, 0), 4.6, 22, 158, color="#e3f1f2", zorder=0))
        ax.plot(pts[:, 0], pts[:, 1], "o", color=INK, ms=7, zorder=3)
        for p in pts:
            ax.plot([0, p[0]], [0, p[1]], color="#9fbcbf", lw=0.8, ls="--", zorder=1)
        ax.plot(0, 0, "s", color=INK, ms=13, zorder=4)
        ax.text(0, -0.42, "radar", ha="center", fontsize=10)
        if mode == "move":
            ax.annotate("", (0, 1.5), (0, 0.15), arrowprops=dict(arrowstyle="-|>", color=JOIN, lw=3))
            ax.text(0.15, 0.9, "moving forward", color=JOIN, fontsize=10, weight="bold")
            for p in pts:
                u = p / np.linalg.norm(p)
                d = 1.3 * u[1]  # closing speed = u . v
                ax.annotate("", p - u * d, p, arrowprops=dict(arrowstyle="-|>", color=RADAR, lw=2.4))
            ax.set_title("Moving: every static point closes in along its line of sight\n"
                         "Doppler = −u·v   →   3 unknowns, hundreds of points: solve for v", fontsize=10.5)
            ax.text(0, 5.05, "fastest straight ahead, zero to the side", ha="center", color=RADAR, fontsize=9.5)
        else:
            ax.add_patch(FancyArrowPatch((0.75, 0.1), (-0.75, 0.1), connectionstyle="arc3,rad=0.9",
                                         arrowstyle="-|>", mutation_scale=16, lw=3, color=JOIN))
            ax.text(0.9, 0.55, "turning on the spot", color=JOIN, fontsize=10, weight="bold")
            for p in pts:
                u = p / np.linalg.norm(p)
                t = np.array([u[1], -u[0]])  # sideways across the line of sight
                ax.annotate("", p + t * 1.0, p, arrowprops=dict(arrowstyle="-|>", color=GYRO, lw=2.4))
            ax.set_title("Turning: points slide sideways, across the line of sight\n"
                         "nothing moves toward the radar   →   Doppler = 0, rotation is invisible", fontsize=10.5)
            ax.text(0, 5.05, "so rotation has to come from the gyroscope", ha="center", color=GYRO, fontsize=9.5)
        ax.set_xlim(-5.4, 5.4); ax.set_ylim(-0.7, 5.3); ax.set_aspect("equal"); ax.axis("off")
    fig.tight_layout(); fig.savefig(out / "doppler_concept.png", dpi=140); plt.close(fig)


if __name__ == "__main__":
    out = Path("docs/figures"); out.mkdir(parents=True, exist_ok=True)
    pipeline(out); doppler_concept(out)
    print("wrote pipeline.png, doppler_concept.png")
