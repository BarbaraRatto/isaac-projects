#!/usr/bin/env python3
"""Maintenance: regression image using the ORIGINAL training extractor."""
import importlib
from pathlib import Path
import sys
import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
sys.path.insert(0, str(ROOT.parent/'spot_rl_energy_navigation'))
from spot_real.perception import FrozenPCA
from spot_real.vision import Vision
from spot_real.settings import load_profile, digest
import json

torch.set_num_threads(2)
rgb = np.random.default_rng(918).integers(0, 256, (360, 640, 3), dtype=np.uint8)
np.savez_compressed(ROOT/'models/dino_reference.npz', rgb=rgb)
module = importlib.import_module('train_general_big_map_test13_SAC_Re.dino_feature_extractor')
original = module.DinoFeatureExtractor(str(ROOT/'models/dinov2'), 'cpu', 518)
raw = original.extract(rgb).reshape(-1, 384)
for profile in ('test12', 'test13'):
    _, directory, _ = load_profile(profile)
    pca = FrozenPCA.load(directory/'pca32.npz')
    # Training used torch PCA, not NumPy BLAS; retain that precise operation.
    expected = ((torch.from_numpy(raw)-torch.from_numpy(pca.mean))@torch.from_numpy(pca.components).T).numpy()
    actual = Vision(ROOT/'models/dinov2', directory/'pca32.npz', 'cpu').features(rgb)
    np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-5)
    np.savez_compressed(directory/'vision_reference.npz', features=expected)
    path = directory/'manifest.json'
    manifest = json.loads(path.read_text())
    manifest['files']['vision_reference.npz'] = digest(directory/'vision_reference.npz')
    manifest['verification']['max_feature_error'] = float(np.abs(actual-expected).max())
    path.write_text(json.dumps(manifest, indent=2)+'\n')
    print(profile, 'original/new DINO+PCA max error', np.abs(actual-expected).max(), flush=True)
