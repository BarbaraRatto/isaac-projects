#!/usr/bin/env python3
"""Plot the real Test 12 trajectories grouped by cardboard position."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, Rectangle
import numpy as np

RESULTS = Path(__file__).resolve().parents[1] / "results_best"
GROUPS = (
    ("senza_cartoncino", "Senza cartoncino", "#515A64",
     ("1209", "1452", "1454", "1455", "1456", "1457"), None),
    ("cartoncino_destra", "Cartoncino a destra", "#D66812",
     ("1204", "1502", "1504", "1505", "1507", "1510"), 0.15),
    ("cartoncino_centro", "Cartoncino al centro", "#BC2282",
     ("1514", "1516", "1518", "1519", "1520", "1522"), -0.35),
    ("cartoncino_sinistra", "Cartoncino a sinistra", "#167AAE",
     ("1531", "1532", "1539", "1540", "1542", "1544"), -0.85),
)
LIGHTS_ON = {"1452", "1510", "1514"}
THESIS_SELECTION = {
    "senza_cartoncino": ("nocart", ("1209", "1452", "1454", "1455", "1457")),
    "cartoncino_destra": ("dx", ("1204", "1502", "1504", "1507", "1510")),
    "cartoncino_centro": ("centro", ("1514", "1516", "1518", "1519", "1520")),
    "cartoncino_sinistra": ("sx", ("1531", "1532", "1540", "1542", "1544")),
}
SHADE_ENDPOINTS = {
    "senza_cartoncino": ("#C5C5C5", "#000000"),
    "cartoncino_destra": ("#E9DA17", "#D3530A"),
    "cartoncino_centro": ("#F2A7C9", "#60218C"),
    "cartoncino_sinistra": ("#79CEF2", "#103E9C"),
}
# Approximate half-length of Spot plus the measured gap from its nose.
CARDBOARD_NEAR_EDGE_M = 0.55 + 1.0
LINE_STYLES = ("-", "--", "-.", ":", (0, (6, 2)), (0, (2, 2)),
               (0, (5, 2, 1, 2)), (0, (8, 3, 2, 3)))


def load_path(run):
    summary = json.loads((run / "summary.json").read_text())
    with (run / "trajectory.csv").open(newline="") as stream:
        points = np.array([(float(r["x_m"]), float(r["y_m"])) for r in csv.DictReader(stream)])
    start = np.asarray(summary["start_odom"][:2])
    forward = np.asarray(summary["goal_odom"][:2]) - start
    distance = np.linalg.norm(forward)
    if not np.isclose(distance, 3.0, atol=1e-4) or not len(points) or not np.isfinite(points).all():
        raise ValueError(f"Unexpected goal distance or invalid trajectory in {run.name}")
    forward /= distance
    right = np.array((forward[1], -forward[0]))
    return (points - start) @ np.column_stack((right, forward)), summary["outcome"]


def lateral_at_first_crossing(path, forward_positions):
    """Interpolate the lateral coordinate at the first forward crossing."""
    path = np.vstack(([0., 0.], path))
    lateral, forward = path.T
    result = np.zeros_like(forward_positions)
    steps = np.flatnonzero(forward_positions > 0)
    crossings = forward[1:, None] >= forward_positions[steps]
    if not crossings.any(axis=0).all():
        raise ValueError("A requested forward position was not reached")
    before = np.argmax(crossings, axis=0)
    after = before + 1
    fraction = (forward_positions[steps] - forward[before]) / (forward[after] - forward[before])
    result[steps] = lateral[before] + fraction * (lateral[after] - lateral[before])
    return result


def plot_selected_overlay(runs, show_mean=False, show_deviation=True):
    fig, ax = plt.subplots(figsize=(5.4, 8.2), constrained_layout=True)
    ax.plot([0, 0], [0, 3], color="#A1A7AF", linestyle=":", linewidth=1, zorder=1)
    ax.add_patch(Circle((0, 3), .55, fill=False, linestyle="--",
                        edgecolor="#A1A7AF", linewidth=1, zorder=2))
    paths = {
        name: [load_path(runs[episode])[0] for episode in episodes]
        for name, (_, episodes) in THESIS_SELECTION.items()
    }
    if show_mean:
        common_end = min(path[:, 1].max() for group in paths.values() for path in group)
        forward_positions = np.linspace(0, common_end, 250)
    for name, title, color, _, _ in GROUPS:
        group = paths[name]
        label = f"{title} ({len(group)})"
        if show_mean:
            samples = np.array([lateral_at_first_crossing(path, forward_positions) for path in group])
            mean = samples.mean(axis=0)
            if show_deviation:
                deviation = samples.std(axis=0, ddof=1)
                ax.fill_betweenx(forward_positions, mean - deviation, mean + deviation,
                                 color=color, alpha=.17, linewidth=0, zorder=2)
            ax.plot(mean, forward_positions, color=color, linewidth=2, label=label, zorder=3)
        else:
            for index, path in enumerate(group):
                ax.plot(*path.T, color=color, linewidth=1.8, alpha=.75, zorder=3,
                        label=label if index == 0 else None)

    ax.scatter(0, 0, color="#273343", s=36, zorder=5)
    ax.scatter(0, 3, color="#273343", marker="*", s=115, zorder=5)
    ax.annotate("Partenza", (0, 0), xytext=(-7, -9), textcoords="offset points",
                ha="right", va="top", fontsize=9)
    ax.annotate("Goal", (0, 3), xytext=(8, 3), textcoords="offset points", fontsize=9)
    ax.set(xlim=(-1, 1), ylim=(-.2, 3.65), aspect="equal",
           xlabel="X [m] · destra positiva", ylabel="Y [m] · verso il goal")
    ax.set_xticks(np.arange(-1, 1.01, .25))
    ax.set_yticks(np.arange(0, 3.51, .5))
    ax.tick_params(labelsize=9)
    ax.grid(color="#DCE1E6", linewidth=.65)
    ax.set_axisbelow(True)
    title = "Traiettorie medie per categoria" if show_mean else "Traiettorie delle 20 prove selezionate"
    ax.set_title(title, fontsize=19, pad=8)
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.12), ncol=2, frameon=False,
              fontsize=9, handlelength=2.8)
    if show_mean and show_deviation:
        fig.supxlabel("Fascia: ±1 deviazione standard laterale · 5 prove per gruppo",
                      fontsize=9, color="#535D69")
    if show_mean:
        filename = "exp_traiettorie_medie.png" if show_deviation else "exp_traiettorie_solo_medie.png"
    else:
        filename = "exp_traiettorie_tutte.png"
    output = RESULTS / filename
    fig.savefig(output, dpi=200, facecolor="white")
    plt.close(fig)
    print(output)


def draw_scene_axes(ax, start_label):
    marker_fontsize = 14
    ax.scatter(0, 0, color="#273343", s=36, zorder=5)
    ax.scatter(0, 3, color="#273343", marker="*", s=115, zorder=5)
    ax.annotate(start_label, (0, 0), xytext=(-7, -9), textcoords="offset points",
                ha="right", va="top", fontsize=marker_fontsize)
    ax.annotate("Goal", (0, 3), xytext=(8, 3), textcoords="offset points", fontsize=marker_fontsize)
    ax.set(xlim=(-1, 1), ylim=(-.2, 3.65), aspect="equal",
           xlabel="X [m] · destra positiva", ylabel="Y [m] · verso il goal")
    ax.set_xticks(np.arange(-1, 1.01, .5))
    ax.set_yticks(np.arange(0, 3.51, .5))
    ax.tick_params(labelsize=14)
    ax.xaxis.label.set_size(15)
    ax.yaxis.label.set_size(15)
    ax.grid(color="#DCE1E6", linewidth=.65)
    ax.set_axisbelow(True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shades", action="store_true",
                        help="Export solid trajectories in shades of each category color")
    parser.add_argument("--group", choices=[group[0] for group in GROUPS],
                        help="Export only the selected category")
    parser.add_argument("--selected", action="store_true",
                        help="Export the five selected episodes per category in shades")
    parser.add_argument("--overlay", action="store_true",
                        help="Overlay all selected episodes using one color per category")
    parser.add_argument("--mean", action="store_true",
                        help="Plot selected group means and lateral standard deviations")
    parser.add_argument("--mean-only", action="store_true",
                        help="Plot selected group means without standard deviation bands")
    parser.add_argument("--layout-only", action="store_true",
                        help="Export the four scene layouts as PDFs")
    args = parser.parse_args()
    use_shades = args.shades or args.selected
    runs = {run.name.split("_")[1][:4]: run for run in RESULTS.glob("*_test12_motion")}
    if args.overlay or args.mean or args.mean_only:
        plot_selected_overlay(runs, show_mean=args.mean or args.mean_only,
                              show_deviation=not args.mean_only)
        return
    for filename, title, color, episodes, cardboard_x in GROUPS:
        if args.group is not None and filename != args.group:
            continue
        if args.selected:
            short_name, episodes = THESIS_SELECTION[filename]
            output = RESULTS / f"exp_traiettorie_{short_name}.png"
        else:
            suffix = "_sfumature" if use_shades else ""
            output = RESULTS / f"traiettorie_{filename}{suffix}.png"
        thesis_panel = args.layout_only or args.selected
        if thesis_panel:
            fig = plt.figure(figsize=(5.4, 7.3))
            ax = fig.add_axes((.16, .155, .82, .765))
        else:
            fig, ax = plt.subplots(figsize=(5.4, 8.2), constrained_layout=True)
        if cardboard_x is not None:
            ax.add_patch(Rectangle((cardboard_x, CARDBOARD_NEAR_EDGE_M), .70, 1.0,
                                   facecolor="#D8EFD2", edgecolor="#9ABF8E", linewidth=1, zorder=0))
        draw_scene_axes(ax, "Start" if args.layout_only else "Partenza")
        if args.layout_only:
            ax.set_title(title, fontsize=19, pad=8)
            short_name = THESIS_SELECTION[filename][0]
            layout_path = RESULTS / f"exp_schema_{short_name}.pdf"
            fig.savefig(layout_path, facecolor="white")
            plt.close(fig)
            print(layout_path)
            continue
        ax.plot([0, 0], [0, 3], color="#A1A7AF", linestyle=":", linewidth=1, zorder=1)
        ax.add_patch(Circle((0, 3), .55, fill=False, linestyle="--",
                            edgecolor="#9B7E66", linewidth=1, zorder=2))
        if use_shades:
            palette = LinearSegmentedColormap.from_list(filename, SHADE_ENDPOINTS[filename])
            line_colors = palette(np.linspace(0, 1, len(episodes)))
        else:
            line_colors = [color] * len(episodes)
        for index, (episode, line_color) in enumerate(zip(episodes, line_colors)):
            path, outcome = load_path(runs[episode])
            if args.selected:
                label = f"Episodio {index + 1}"
            else:
                label = episode + (" (luci accese)" if episode in LIGHTS_ON else "")
            style = "-" if use_shades else LINE_STYLES[index]
            ax.plot(*path.T, color=line_color, linestyle=style, linewidth=1.8,
                    alpha=1 if use_shades else .86, label=label, zorder=3)
            if outcome != "goal":
                ax.scatter(*path[-1], marker="x", color=line_color, s=29, zorder=4)

        ax.set_title(f"{title} · {len(episodes)} episodi", fontsize=18 if thesis_panel else 14, pad=8)
        if args.selected:
            fig.legend(loc="lower center", bbox_to_anchor=(.54, .002), ncol=3, frameon=False,
                       fontsize=15, columnspacing=.7, handlelength=1, handletextpad=.3,
                       labelspacing=.12, borderaxespad=0)
        else:
            ax.legend(loc="upper center", bbox_to_anchor=(.5, -.12), ncol=2, frameon=False,
                      fontsize=9, handlelength=2.0)
        if not args.selected:
            fig.supxlabel("Prove raggruppate senza distinguere l’illuminazione", fontsize=9, color="#535D69")
        fig.savefig(output, dpi=200, facecolor="white")
        if args.selected:
            fig.savefig(output.with_suffix(".pdf"), facecolor="white")
        plt.close(fig)
        print(output)


if __name__ == "__main__":
    main()
