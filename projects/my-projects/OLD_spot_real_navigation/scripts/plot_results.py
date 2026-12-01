#!/usr/bin/env python3
"""Create PDF/PNG plots and an episode table without ROS or a chat session."""
from pathlib import Path
import argparse
import csv
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run', type=Path, help='single result directory containing trajectory.csv')
    args = parser.parse_args()
    directory = args.run
    summary = json.loads((directory/'summary.json').read_text())
    with (directory/'trajectory.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise SystemExit('No trajectory samples. See summary.json/errors.log; input-only checks have no trajectory.')
    def col(key):
        return np.array([float(row[key]) for row in rows])
    t, x, y = col('elapsed_s'), col('x_m'), col('y_m')
    goal = [col('goal_x_m')[0], col('goal_y_m')[0]]
    start = summary.get('start_odom', [x[0], y[0]])
    end = summary.get('final_position_odom', [x[-1], y[-1]])
    fig, ax = plt.subplots(figsize=(7, 7))
    ax.plot(x, y, color='tab:blue', label='Percorso misurato')
    ax.scatter(*start[:2], s=90, marker='o', c='green', label='Start', zorder=3)
    ax.scatter(*goal, s=180, marker='*', c='red', label='Goal', zorder=3)
    ax.scatter(*end[:2], s=70, marker='x', c='black', label='Fine', zorder=3)
    ax.add_patch(plt.Circle(goal, .55, fill=False, color='red', linestyle='--'))
    ax.set(xlabel='x odom [m]', ylabel='y odom [m]',
           title=f'{summary["profile"]} — {summary["outcome"]}')
    ax.axis('equal')
    ax.grid(alpha=.3)
    ax.legend()
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(directory/f'percorso.{ext}', dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(3, 1, figsize=(10, 8), sharex=True)
    for key, label in [('linear_x_m_s', 'vx misurata'), ('requested_vx_m_s', 'vx proposta RL'),
                       ('published_vx_m_s', 'vx pubblicata')]:
        axes[0].plot(t, col(key), label=label)
    axes[0].set_ylabel('m/s')
    for key, label in [('angular_z_rad_s', 'wz misurata'), ('requested_wz_rad_s', 'wz proposta RL'),
                       ('published_wz_rad_s', 'wz pubblicata')]:
        axes[1].plot(t, col(key), label=label)
    axes[1].set_ylabel('rad/s')
    axes[2].plot(t, col('energy_j'), label='Lavoro meccanico assoluto')
    axes[2].set(xlabel='Tempo [s]', ylabel='J')
    for ax in axes:
        ax.grid(alpha=.3)
        ax.legend()
    fig.tight_layout()
    for ext in ('png', 'pdf'):
        fig.savefig(directory/f'velocita_energia.{ext}', dpi=180)
    plt.close(fig)
    report = ('| Profilo | Modalità | Esito | Tempo [s] | Percorso [m] | Energia [J] | Distanza finale [m] |\n'
              '|---|---|---|---:|---:|---:|---:|\n'
              f'| {summary["profile"]} | {"movimento" if summary["motion_enabled"] else "senza movimento"} '
              f'| {summary["outcome"]} | {summary.get("elapsed_s", t[-1]):.1f} '
              f'| {summary.get("path_m", 0):.2f} | {summary.get("energy_j", col("energy_j")[-1]):.1f} '
              f'| {summary.get("final_distance_m", col("distance_m")[-1]):.2f} |\n\n'
              'Coordinate nel frame odom. Nessuna mappa globale presupposta. '
              'Un dry-run non misura la qualità della navigazione.\n')
    (directory/'REPORT.md').write_text(report)
    print(report)
    print('Saved percorso.{png,pdf}, velocita_energia.{png,pdf}, REPORT.md in', directory)


if __name__ == '__main__':
    main()
