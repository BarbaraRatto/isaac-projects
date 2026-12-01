"""Exact deterministic actor and frozen training normalization (no critics)."""
from pathlib import Path
import numpy as np
import torch
from torch import nn


class FrozenMoments(nn.Module):
    def __init__(self, size):
        super().__init__()
        for name, value in (('mean', 0.), ('var', 1.), ('count', 1e-4)):
            self.register_buffer(name, torch.full((size,), value, dtype=torch.float64))

    def forward(self, x):
        return ((x-self.mean.float())/torch.sqrt(self.var.float()+1e-6)).clamp(-10, 10)


class FrozenNormalizer(nn.Module):
    def __init__(self):
        super().__init__()
        self.state = FrozenMoments(7)
        self.visual = FrozenMoments(32)
        self.geometry = FrozenMoments(4)

    def forward(self, raw):
        state = raw[:, :15].clone()
        norm = self.state(torch.cat((raw[:, 2:8], raw[:, 13:14]), dim=1))
        state[:, :2] = raw[:, :2]/10.
        state[:, 2:8] = norm[:, :6]
        state[:, 13:14] = norm[:, 6:7]
        cells = raw[:, 15:].reshape(-1, 81, 40)
        grid = torch.cat((self.visual(cells[..., :32])*cells[..., 36:37],
                          self.geometry(cells[..., 32:36])*cells[..., 37:38],
                          cells[..., 36:38], cells[..., 38:40].clamp(0, 1)*cells[..., 36:38]), dim=-1)
        return torch.cat((state, grid.flatten(1)), dim=1)


def layers(input_size, widths, last_linear=False):
    modules = []
    for i, size in enumerate(widths):
        modules.append(nn.Linear(input_size, size))
        if not (last_linear and i == len(widths)-1):
            modules.append(nn.ELU())
        input_size = size
    return nn.Sequential(*modules)


class SplitActor(nn.Module):
    def __init__(self):
        super().__init__()
        self.state_encoder = layers(15, (64, 32))
        self.map_encoder = layers(3240, (1024, 512, 256, 128))
        self.fusion = layers(160, (128, 64, 4), last_linear=True)

    def forward(self, x):
        return self.fusion(torch.cat((self.state_encoder(x[:, :15]),
                                      self.map_encoder(x[:, 15:])), dim=1))


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.normalizer = FrozenNormalizer()
        self.actor = SplitActor()

    def forward(self, raw):
        return self.actor(self.normalizer(raw))[:, :2].tanh()

    @classmethod
    def load(cls, path, device='cpu'):
        saved = torch.load(Path(path), map_location='cpu', weights_only=True)
        if saved['schema'] != 1:
            raise ValueError('Unknown exported actor schema')
        model = cls()
        model.load_state_dict(saved['state_dict'], strict=True)
        model.to(device).eval().requires_grad_(False)
        return model

    @torch.inference_mode()
    def action(self, raw):
        array = np.asarray(raw, dtype=np.float32)
        if array.shape != (3255,) or not np.isfinite(array).all():
            raise ValueError('Expected finite raw actor observation (3255,)')
        tensor = torch.as_tensor(array[None], device=next(self.parameters()).device)
        output = self(tensor)[0].cpu().numpy()
        if not np.isfinite(output).all():
            raise ValueError('Non-finite policy output')
        return output
