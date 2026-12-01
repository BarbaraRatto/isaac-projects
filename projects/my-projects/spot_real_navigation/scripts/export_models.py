#!/usr/bin/env python3
"""Maintenance only: export the two trusted local checkpoints selected by evaluation.

The experiment PC only needs the resulting models/, not this repository.
Never run torch.load(weights_only=False) on an untrusted downloaded checkpoint.
"""
import importlib
import json
from pathlib import Path
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
sys.path.insert(0, str(ROOT.parent/'spot_rl_energy_navigation'))
from spot_real.policy import Actor
from spot_real.settings import digest

SOURCES = {
    'test12': ('train_general_big_map_test12_SAC_Re', 'general_map_test12_sac_re_20261109_203415_65592',
               'new_map_eval_01_20261113_004658_779030'),
    'test13': ('train_general_big_map_test13_SAC_Re', 'general_map_test13_sac_re_20261110_104043_247976',
               'new_map_eval_01_20261113_005856_846789'),
}


def main():
    torch.set_num_threads(2)
    generator = np.random.default_rng(24617)
    for name, (experiment, run, evaluation) in SOURCES.items():
        source = ROOT.parent/'spot_rl_energy_navigation'/experiment
        checkpoint = source/'runs'/run/'policy_best.pt'
        record = json.loads((source/'results'/evaluation/'evaluation_config.json').read_text())
        assert digest(checkpoint) == record['checkpoint_sha256'], 'Unexpected checkpoint'
        state = torch.load(checkpoint, map_location='cpu', weights_only=False)
        assert state['learner']['transitions'] == record['checkpoint_transitions']
        keys = Actor().state_dict()
        weights = {k: state['learner']['policy'][k].detach().cpu().clone() for k in keys}
        actor = Actor().eval()
        actor.load_state_dict(weights, strict=True)
        original = importlib.import_module(experiment+'.networks')
        policy = original.SACPolicy().eval()
        policy.load_state_dict(state['learner']['policy'], strict=True)
        raw = generator.normal(0, .4, (32, 3255)).astype(np.float32)
        raw[:, :2] *= 10
        raw[:, 13] = generator.uniform(50, 400, 32)
        raw[:, 14] = generator.uniform(0, 1, 32)
        cells = raw[:, 15:].reshape(32, 81, 40)
        cells[..., 36:38] = generator.integers(0, 2, (32, 81, 2))
        cells[..., 38:40] = generator.uniform(0, 1, (32, 81, 2))
        with torch.no_grad():
            expected = original.ExportedActor(policy)(torch.from_numpy(raw))
            actual = actor(torch.from_numpy(raw))
        torch.testing.assert_close(expected, actual, rtol=0, atol=0)
        directory = ROOT/'models'/name
        torch.save({'schema': 1, 'state_dict': weights}, directory/'actor.pt')
        pca = state['pca']
        np.savez_compressed(directory/'pca32.npz', mean=pca['mean'], components=pca['components'],
                            explained=pca['explained'], metadata=json.dumps(pca['metadata']))
        np.savez_compressed(directory/'reference.npz', observations=raw, actions=expected.numpy())
        manifest = dict(schema=1, profile=name, source_checkpoint=str(checkpoint.relative_to(ROOT.parent)),
                        source_sha256=digest(checkpoint), transitions=state['learner']['transitions'],
                        reference_evaluation=evaluation, signature=state['signature'],
                        dino=record['training_identity']['dino'],
                        files={n: digest(directory/n) for n in ('actor.pt', 'pca32.npz', 'reference.npz')},
                        verification={'samples': len(raw), 'max_actor_error': float((expected-actual).abs().max())})
        (directory/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
        print(name, manifest['transitions'], manifest['verification'])


if __name__ == '__main__':
    main()
