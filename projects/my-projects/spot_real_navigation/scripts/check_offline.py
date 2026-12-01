#!/usr/bin/env python3
"""Verify portable models without ROS, hardware, internet or Isaac Sim."""
import argparse
from pathlib import Path
import sys
import json
import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from spot_real.settings import load_profile
from spot_real.policy import Actor
from spot_real.perception import FrozenPCA


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--with-dino', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    reports = []
    for profile in ('test12', 'test13'):
        _, directory, manifest = load_profile(profile)
        actor = Actor.load(directory/'actor.pt', args.device)
        reference = np.load(directory/'reference.npz', allow_pickle=False)
        with torch.inference_mode():
            actions = actor(torch.as_tensor(reference['observations'], device=args.device)).cpu().numpy()
        error = float(np.abs(actions-reference['actions']).max())
        np.testing.assert_allclose(actions, reference['actions'], atol=2e-5, rtol=2e-5)
        pca = FrozenPCA.load(directory/'pca32.npz')
        report = dict(profile=profile, checkpoint_transitions=manifest['transitions'],
                      max_actor_error=error, pca_shape=list(pca.components.shape), device=args.device)
        if args.with_dino:
            from spot_real.vision import Vision
            vision = Vision(ROOT/'models/dinov2', directory/'pca32.npz', args.device)
            rgb = np.load(ROOT/'models/dino_reference.npz', allow_pickle=False)['rgb']
            features = vision.features(rgb)
            expected = np.load(directory/'vision_reference.npz', allow_pickle=False)['features']
            report['max_feature_error'] = float(np.abs(features-expected).max())
            # CPU/GPU kernels need not be bitwise equal. A version change above
            # these limits must be examined before running the robot.
            np.testing.assert_allclose(features, expected, atol=.003, rtol=.003)
        reports.append(report)
        print(json.dumps(report), flush=True)
    print('OFFLINE CHECK PASSED: model identity and frozen inference. No robot commands sent.')


if __name__ == '__main__':
    main()
