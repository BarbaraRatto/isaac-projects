#!/usr/bin/env python3
"""Plot a run's odometry trajectory in a local coordinate frame."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import Normalize
from matplotlib.ticker import MultipleLocator
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Run directory under results/")
    parser.add_argument("--goal-aligned", action="store_true",
                        help="Place the start at the origin and the goal on the positive Y axis")
    args = parser.parse_args()
    run = args.run

    with (run / "trajectory.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        parser.error("trajectory.csv contains no trajectory samples")
    summary_file = run / "summary.json"
    summary = json.loads(summary_file.read_text()) if summary_file.is_file() else {}
    profile = summary.get("profile")
    config_file = run / "config.json"
    if profile is None and config_file.is_file():
        profile = json.loads(config_file.read_text()).get("arguments", {}).get("profile")

    x, y, t, yaw, distance = (
        np.array([float(row[key]) for row in rows])
        for key in ("x_m", "y_m", "elapsed_s", "yaw_rad", "distance_m")
    )
    points = np.column_stack((x, y))
    start = np.asarray(summary.get("start_odom", points[0]))[:2]
    goal = summary.get("goal_odom", [float(rows[0]["goal_x_m"]), float(rows[0]["goal_y_m"])])[:2]
    start_label = "Partenza" if "start_odom" in summary else "Primo punto registrato"
    closest = int(np.argmin(distance))
    arrival_radius_m = 0.55
    start_margin_m = 0.50

    # The CSV records heading, while start_odom contains position (x, y, z).
    if args.goal_aligned:
        goal_offset = np.asarray(goal) - start
        if np.linalg.norm(goal_offset) < 1e-9:
            parser.error("The goal-aligned frame requires distinct start and goal positions")
        rotation = np.pi / 2 - np.arctan2(goal_offset[1], goal_offset[0])
    else:
        rotation = np.pi / 2 - yaw[0]
    cos_rotation, sin_rotation = np.cos(rotation), np.sin(rotation)
    odom_to_plot = np.array([[cos_rotation, -sin_rotation], [sin_rotation, cos_rotation]])
    points = (points - start) @ odom_to_plot.T
    goal = (np.asarray(goal) - start) @ odom_to_plot.T
    x, y = points.T
    yaw = yaw + rotation

    figsize = (6.6, 8.6) if args.goal_aligned else (8.6, 7.6)
    fig, ax = plt.subplots(figsize=figsize, layout="constrained")
    if args.goal_aligned:
        ax.plot([0, goal[0]], [0, goal[1]], color="#8492a1", linestyle=":",
                linewidth=1.2, label="Percorso diretto")
    ax.add_patch(plt.Circle(
        goal, arrival_radius_m, color="#a05223", fill=False, linestyle="--",
        linewidth=1.2, alpha=0.7, label="Soglia di arrivo (0,55 m)",
    ))

    segments = np.stack((points[:-1], points[1:]), axis=1)
    path = LineCollection(
        segments, cmap="viridis", norm=Normalize(0, max(t[-1], 1e-6)),
        linewidths=3.5, zorder=3,
    )
    path.set_array((t[:-1] + t[1:]) / 2)
    ax.add_collection(path)

    # Sample the heading at intervals along the run, including its endpoints.
    marks = np.unique(np.argmin(np.abs(t[:, None] - np.linspace(0, t[-1], 6)), axis=0))
    ax.quiver(
        x[marks], y[marks], 0.095 * np.cos(yaw[marks]), 0.095 * np.sin(yaw[marks]),
        angles="xy", scale_units="xy", scale=1, width=0.005, color="#263548",
        zorder=4, label="Orientamento di Spot",
    )
    ax.scatter(0, 0, s=84, c="#188461", edgecolor="white", linewidth=1,
               zorder=5, label=start_label)
    ax.scatter(*goal, s=195, c="#c55520", marker="*", zorder=5, label="Goal")
    closest_label = f"{distance[closest]:.2f}".replace(".", ",")
    ax.scatter(*points[closest], s=88, facecolor="white", edgecolor="#654393",
               linewidth=1.6, zorder=5, label=f"Punto più vicino ({closest_label} m)")
    ax.scatter(*points[-1], s=76, c="#232631", marker="X", zorder=5,
               label="Ultimo punto registrato")

    ax.set_xlim(min(x.min() - 0.15, -start_margin_m, goal[0] - arrival_radius_m - 0.15),
                max(x.max() + 0.15, start_margin_m, goal[0] + arrival_radius_m + 0.15))
    ax.set_ylim(min(y.min() - 0.15, -start_margin_m, goal[1] - arrival_radius_m - 0.15),
                max(y.max() + 0.15, start_margin_m, goal[1] + arrival_radius_m + 0.15))
    if args.goal_aligned:
        ax.set_xlim(min(-0.75, x.min() - 0.15), max(0.75, x.max() + 0.15))
    ax.set_aspect("equal", adjustable="box")
    ax.xaxis.set_major_locator(MultipleLocator(0.25))
    ax.yaxis.set_major_locator(MultipleLocator(0.25))
    ax.grid(color="#cbd5e1", alpha=0.65)
    ax.set_axisbelow(True)
    if args.goal_aligned:
        ax.set(xlabel="X (m) · destra positiva", ylabel="Y (m) · verso il goal")
    else:
        ax.set(xlabel="Laterale (m)", ylabel="Avanti (m)")
    ax.set_title("Percorso stimato da odometria", loc="left", fontsize=10, pad=12)
    title = f"Traiettoria di Spot · {profile}" if profile else "Traiettoria di Spot"
    if args.goal_aligned:
        time_id = run.name.split("_")[1] if "_" in run.name else run.name
        title += f" · {time_id[:2]}:{time_id[2:4]}" if time_id.isdigit() else f" · {time_id}"
    fig.suptitle(title, fontsize=17 if args.goal_aligned else 20, fontweight="bold")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2,
              frameon=False, fontsize=9)
    fig.colorbar(path, ax=ax, shrink=0.78, label="Tempo dalla partenza (s)")

    output = run / ("percorso_odom_goal_aligned.png" if args.goal_aligned else "percorso_odom.png")
    fig.savefig(output, dpi=190)
    plt.close(fig)
    print(output)


if __name__ == "__main__":
    main()
