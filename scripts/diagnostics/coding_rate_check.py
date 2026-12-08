import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path.cwd()))
from physics_jepa.model import ClipCodingRate

torch.manual_seed(0)
n, c = 256, 128
cr = ClipCodingRate(queue_size=0)
iso = torch.randn(n, c)
low = torch.randn(n, 4) @ torch.randn(4, c)
low *= iso.pow(2).sum().sqrt() / low.pow(2).sum().sqrt()
with torch.no_grad():
    for name, z in (("isotropic", iso), ("rank-4, same total var", low),
                    ("isotropic x0.1", 0.1 * iso), ("collapsed x1e-3", 1e-3 * iso)):
        print(f"{name:<24} rate {cr._rate(z, 'x').item():.4f}")
