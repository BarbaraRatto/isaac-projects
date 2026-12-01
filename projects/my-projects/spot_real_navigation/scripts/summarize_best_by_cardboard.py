#!/usr/bin/env python3
"""Summarize the selected real Test 12 runs by cardboard position."""

import csv
import json
from statistics import mean

import numpy as np

from plot_best_by_cardboard import (
    CARDBOARD_NEAR_EDGE_M, GROUPS, RESULTS, THESIS_SELECTION,
    lateral_at_first_crossing, load_path,
)

CHECKPOINT_M = CARDBOARD_NEAR_EDGE_M + 0.50
FIELDS = ("time_s", "speed_m_s", "distance_m", "max_heading_deviation_deg", "lateral_cm")


def episode_metrics(run):
    path, outcome = load_path(run)
    if outcome != "goal":
        raise ValueError(f"Expected a completed run: {run.name}")
    summary = json.loads((run / "summary.json").read_text())
    with (run / "trajectory.csv").open(newline="") as stream:
        navigation_yaw = np.array([float(row["yaw_rad"]) for row in csv.DictReader(stream)
                                   if row["phase"] == "navigation"])
    dx, dy = np.asarray(summary["goal_odom"][:2]) - np.asarray(summary["start_odom"][:2])
    yaw_delta = navigation_yaw - np.arctan2(dy, dx)
    heading = np.rad2deg(np.abs(np.arctan2(np.sin(yaw_delta), np.cos(yaw_delta))))
    time = summary["elapsed_s"]
    distance = summary["path_m"]
    lateral = lateral_at_first_crossing(path, np.array([CHECKPOINT_M]))[0]
    return time, distance / time, distance, heading.max(), 100 * lateral


def main():
    runs = {run.name.split("_")[1][:4]: run for run in RESULTS.glob("*_test12_motion")}
    output = RESULTS / "exp_riepilogo_categorie.csv"
    with output.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("category", "episodes", "lateral_checkpoint_m", *FIELDS))
        for name, _, _, _, _ in GROUPS:
            _, episodes = THESIS_SELECTION[name]
            values = [mean(column) for column in zip(*(episode_metrics(runs[e]) for e in episodes))]
            writer.writerow((name, " ".join(episodes), CHECKPOINT_M, *(f"{v:.4f}" for v in values)))
    print(output.read_text(), end="")


if __name__ == "__main__":
    main()
