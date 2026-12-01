"""Render the archived case 1.2 trajectories as thesis figures."""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
NAVIGATION = HERE.parents[2] / "spot_rl_energy_navigation"
MEDIUM = NAVIGATION / "medium_distance_choice"
STYLE = NAVIGATION / "analysis_thesis_experiments/case_1_3_general_terrain/experiments/distance_12"
sys.path[:0] = [str(MEDIUM), str(STYLE)]
from plot_trajectories import load_evaluation
from plot_selected import STYLES, COLORS

START = (24.0, 3.0)
GOAL = (0.0, 15.0)
EXTRA_COLORS = [
    "#006A4E", "#9C4F00", "#57369B", "#A02B36", "#087EE0",
    "#A00068", "#5F6724", "#273440", "#A87000", "#673B2A",
]


def draw_routes(grid, traces, episodes, successes, summaries, title, output, color_by_outcome=False):
    figure, axis = plt.subplots(figsize=(18, 9), constrained_layout=True, facecolor="white")
    axis.set_facecolor("white")
    for (row, col), terrain in grid.items():
        label, color = STYLES[terrain]
        x, y = 6 * col - 3, 3 * row - 1.5
        axis.add_patch(Rectangle((x, y), 6, 3, facecolor=color, edgecolor="white", lw=1.1))
        axis.text(x + .2, y + 2.6, f"{row},{col}", fontsize=12, color="#4F5356", va="top")
        axis.text(x + 3, y + 1.5, label, fontsize=18, color="#3F4141", ha="center", va="center")

    handles = {}
    for episode in sorted(episodes, key=lambda n: n not in successes):
        failed = episode not in successes
        if color_by_outcome:
            color = "#CF354C" if failed else "#168247"
        else:
            color = (COLORS + EXTRA_COLORS)[episode - 1]
        _, x, y = zip(*traces[episode])
        label = f"E{episode}"
        if failed:
            reason = summaries[episode]["reason"]
            reason_label = {"unsafe": "Unsafe termination", "timeout": "Timeout"}.get(reason, reason)
            # These four falls were confirmed by reviewing the evaluation.
            if episode in {5, 7, 11, 20} and reason == "unsafe":
                reason_label = "Fall"
            label += f" ({reason_label})"
        line, = axis.plot(x, y, color=color, lw=2.4, alpha=.88,
                          linestyle="-", label=label, zorder=4)
        handles[episode] = line
        if failed:
            axis.scatter(x[-1], y[-1], marker="x", s=95, color=color, lw=2.4, zorder=6)

    for (x, y), marker, size, label in [(START, "o", 75, "Start"), (GOAL, "*", 220, "Goal")]:
        axis.scatter(x, y, marker=marker, s=size, color="#454B50", edgecolor="white", zorder=7)
        axis.annotate(label, (x, y), xytext=(8, 8), textcoords="offset points", fontsize=14,
                      bbox=dict(facecolor="white", edgecolor="none", pad=2), zorder=8)

    axis.legend(handles=[handles[n] for n in sorted(handles)], loc="upper left",
                bbox_to_anchor=(1.02, 1), frameon=False, ncols=1 if color_by_outcome else 2,
                fontsize=13 if color_by_outcome else 14,
                labelspacing=.35 if color_by_outcome else 1.0, handlelength=2.1, columnspacing=1.1)
    axis.set(xlim=(-3, 39), ylim=(-1.5, 19.5), aspect="equal", xlabel="X [m]", ylabel="Y [m]")
    axis.set_xticks(range(0, 40, 6))
    axis.set_yticks(range(0, 20, 3))
    axis.tick_params(labelsize=14)
    axis.xaxis.label.set_size(16)
    axis.yaxis.label.set_size(16)
    axis.set_title(title, fontsize=21, pad=18)
    figure.savefig(output, bbox_inches="tight", facecolor="white")
    plt.close(figure)


def main():
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "DejaVu Serif"],
                         "pdf.fonttype": 42})
    stem = "medium_eval_20261007_114130"
    summaries, traces, grid = load_evaluation(MEDIUM / "results" / f"{stem}.csv")
    episodes = sorted(summaries)
    successes = {n for n in episodes if int(summaries[n]["success"])}
    draw_routes(grid, traces, episodes, successes, summaries, "All episodes",
                HERE / f"{stem}_routes_outcomes.pdf", color_by_outcome=True)
    draw_routes(grid, traces, sorted(successes), successes, summaries, "Successful episodes",
                HERE / f"{stem}_routes_successes.pdf")


if __name__ == "__main__":
    main()
