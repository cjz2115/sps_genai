import torch
import torch.nn as nn


class EnergyNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 5, 2, 2), nn.SiLU(),     # 16x16
            nn.Conv2d(32, 64, 3, 2, 1), nn.SiLU(),    # 8x8
            nn.Conv2d(64, 128, 3, 2, 1), nn.SiLU(),   # 4x4
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 64), nn.SiLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.net(x)


def sample_ebm(model, n=1, steps=60, step_size=10.0, noise_std=0.005, x=None):
    if x is None:
        x = torch.rand(n, 3, 32, 32) * 2 - 1
    x = x.detach().clone().requires_grad_(True)   # the image needs gradients
    for p in model.parameters():
        p.requires_grad_(False)                   # the weights do not
    for _ in range(steps):
        with torch.no_grad():
            x += noise_std * torch.randn_like(x)
            x.clamp_(-1, 1)
        energy = model(x).sum()
        grad = torch.autograd.grad(energy, x)[0]
        with torch.no_grad():
            x -= step_size * grad
            x.clamp_(-1, 1)
    for p in model.parameters():
        p.requires_grad_(True)
    return x.detach()
