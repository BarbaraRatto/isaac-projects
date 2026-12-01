#!/usr/bin/env python3
"""Plot saved acquisition in odom/body coordinates to review camera calibration."""
import argparse
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from spot_real.perception import backproject, world_to_local
from spot_real.core import yaw_of

parser = argparse.ArgumentParser()
parser.add_argument('run', type=Path)
args = parser.parse_args()
frame = np.load(args.run/'rgbd.npz', allow_pickle=False)
points, _ = backproject(frame['depth'], frame['intrinsic'], frame['camera_position'], frame['camera_q_wxyz'])
local = world_to_local(points, frame['base_position'], yaw_of(frame['base_q_wxyz']))
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
axes[0].imshow(frame['rgb'])
axes[0].set_title('RGB rettificata')
image = axes[1].imshow(frame['depth'], vmin=.2, vmax=5, cmap='viridis')
axes[1].set_title('Depth Z ottica [m]')
fig.colorbar(image, ax=axes[1])
scatter = axes[2].scatter(local[:, 0], local[:, 1], c=local[:, 2], s=1, vmin=-1, vmax=.5)
axes[2].scatter([0], [0], marker='x', c='red', label='Spot')
axes[2].set(xlim=(-2.5, 5), ylim=(-4, 4), xlabel='Avanti [m]', ylabel='Sinistra [m]',
            title='Proiezione: colore = altezza rispetto alla base [m]')
axes[2].set_aspect('equal')
axes[2].legend()
fig.colorbar(scatter, ax=axes[2])
fig.tight_layout()
fig.savefig(args.run/'controllo_rgbd.png', dpi=160)
print(args.run/'controllo_rgbd.png')
print('Su pavimento piano, i punti del pavimento devono stare circa a meno l’altezza della base.')
