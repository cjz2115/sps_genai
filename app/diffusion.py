import math
import torch
import torch.nn as nn
import torch.nn.functional as F

T = 300
betas = torch.linspace(1e-4, 0.02, T)
alphas = 1 - betas
alpha_bars = torch.cumprod(alphas, dim=0)


def sinusoidal_embedding(t, dim=64):
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    args = t[:, None].float() * freqs[None, :]
    return torch.cat([args.sin(), args.cos()], dim=1)


class Block(nn.Module):
    def __init__(self, cin, cout, tdim):
        super().__init__()
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.n1 = nn.GroupNorm(8, cout)
        self.n2 = nn.GroupNorm(8, cout)
        self.t = nn.Linear(tdim, cout)

    def forward(self, x, te):
        h = F.silu(self.n1(self.c1(x)))
        h = h + self.t(te)[:, :, None, None]
        h = F.silu(self.n2(self.c2(h)))
        return h


class UNet(nn.Module):
    def __init__(self, base=32, tdim=64):
        super().__init__()
        self.tdim = tdim
        self.t_mlp = nn.Sequential(nn.Linear(tdim, tdim), nn.SiLU(), nn.Linear(tdim, tdim))
        self.d1 = Block(3, base, tdim)                  # 32x32
        self.down1 = nn.Conv2d(base, base, 3, 2, 1)     # -> 16x16
        self.d2 = Block(base, base * 2, tdim)
        self.down2 = nn.Conv2d(base * 2, base * 2, 3, 2, 1)  # -> 8x8
        self.mid = Block(base * 2, base * 4, tdim)      # bottleneck
        self.u2 = Block(base * 4 + base * 2, base * 2, tdim)
        self.u1 = Block(base * 2 + base, base, tdim)
        self.out = nn.Conv2d(base, 3, 1)

    def forward(self, x, t):
        te = self.t_mlp(sinusoidal_embedding(t, self.tdim))
        h1 = self.d1(x, te)
        h2 = self.d2(self.down1(h1), te)
        m = self.mid(self.down2(h2), te)
        u = F.interpolate(m, scale_factor=2)
        u = self.u2(torch.cat([u, h2], dim=1), te)
        u = F.interpolate(u, scale_factor=2)
        u = self.u1(torch.cat([u, h1], dim=1), te)
        return self.out(u)


def add_noise(x0, t, noise):
    ab = alpha_bars.to(x0.device)[t].view(-1, 1, 1, 1)
    return ab.sqrt() * x0 + (1 - ab).sqrt() * noise


@torch.no_grad()
def sample(model, n=1, device="cpu"):
    x = torch.randn(n, 3, 32, 32, device=device)
    for t in reversed(range(T)):
        tt = torch.full((n,), t, dtype=torch.long, device=device)
        eps = model(x, tt)
        a = alphas[t].item()
        ab = alpha_bars[t].item()
        b = betas[t].item()
        x = (x - b / math.sqrt(1 - ab) * eps) / math.sqrt(a)
        if t > 0:
            x = x + math.sqrt(b) * torch.randn_like(x)
    return x.clamp(-1, 1)
