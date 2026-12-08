"""CPU checks for the new criteria: values on collapsed vs healthy inputs, gradients, queue, EMA."""
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from omegaconf import OmegaConf

sys.path.insert(0, str(Path.cwd()))
from physics_jepa.model import (sigreg_token_loss, cross_correlation_loss, ClipCodingRate,
                                loss_with_coding_rate, vicreg_loss_3d)
from physics_jepa.train import Trainer
from physics_jepa.utils.model_utils import ConvEncoder

torch.manual_seed(0)
B, C, H, W = 8, 128, 14, 14
healthy = torch.randn(B, C, 1, H, W)
collapsed = 1e-3 * torch.randn(B, C, 1, H, W)
target = healthy + 0.3 * torch.randn_like(healthy)

# Token SIGReg: near zero for N(0, 1) tokens, large for collapsed ones; fresh directions each call.
state = [0]
for name, x in (("healthy", healthy), ("collapsed", collapsed), ("scaled x5", 5 * healthy)):
    out = sigreg_token_loss(x, x.clone(), sim_coeff=2, bcs_coeff=1, num_slices=256, generator_state=state)
    print(f"sigreg_tokens {name:<10} bcs {out['bcs_loss'].item():.4f}")
print("generator calls:", state[0])
x = collapsed.clone().requires_grad_()
sigreg_token_loss(x, target, 2, 1, 256, [0])["loss"].backward()
print("sigreg_tokens grad finite:", torch.isfinite(x.grad).all().item(), "norm", f"{x.grad.norm():.3g}")

# Cross-correlation: ~0 diag loss when prediction == target, larger when unrelated.
for name, (a, b) in {"identical": (healthy, healthy), "noisy": (healthy, target),
                     "unrelated": (healthy, torch.randn_like(healthy))}.items():
    out = cross_correlation_loss(a, b)
    print(f"cross_corr {name:<10} on {out['on_diag_loss'].item():8.3f} off {out['off_diag_loss'].item():8.3f}")
x = collapsed.clone().requires_grad_()
cross_correlation_loss(x, target)["loss"].backward()
print("cross_corr grad finite:", torch.isfinite(x.grad).all().item())

# Coding rate: higher for spread embeddings than collapsed / low-rank ones; queue fills to 248.
cr = ClipCodingRate(queue_size=248)
low_rank = torch.randn(B, 4) @ torch.randn(4, C)
print("coding rate (no queue, eval):")
with torch.no_grad():
    for name, x in (("healthy", healthy), ("collapsed", collapsed),
                    ("rank-4", low_rank[:, :, None, None, None].expand(B, C, 1, H, W))):
        print(f"  {name:<10} {ClipCodingRate(queue_size=0)(x, x).item():.4f}")
base = lambda a, b: vicreg_loss_3d(a, b, sim_coeff=2, std_coeff=0, cov_coeff=0, n_chunks=5)
for _ in range(40):
    x = torch.randn(B, C, 1, H, W).requires_grad_()
    out = loss_with_coding_rate(x, x + 0.1, base, cr, coding_rate_coeff=20)
out["loss"].backward()
print("queue rows:", cr.queues["x"].shape[0], "queue requires grad:", cr.queues["x"].requires_grad,
      "grad finite:", torch.isfinite(x.grad).all().item())
with torch.no_grad():
    before = cr.queues["x"].clone()
    loss_with_coding_rate(healthy, healthy, base, cr, 20)
print("no-grad call leaves queue unchanged:", torch.equal(before, cr.queues["x"]))

# EMA: momentum schedule and update rule, using the trainer's method on a stand-in object.
enc = ConvEncoder(in_chans=11, dims=[16, 32, 64, 128], num_res_blocks=[1, 1, 1, 1], num_frames=4)
stub = SimpleNamespace(train_cfg=OmegaConf.create({"ema_momentum": 0.98, "ema_momentum_end": 1.0}),
                       ema_updates=0)
import copy
stub.target_encoder = copy.deepcopy(enc).requires_grad_(False)
first = next(enc.parameters())
with torch.no_grad():
    first.add_(1.0)
Trainer._update_target_encoder(stub, enc, total_updates=304)
diff = (next(stub.target_encoder.parameters()) - (first - 1.0)).abs().mean().item()
print(f"EMA step 0 moved target by {diff:.4f} (expected 0.02)")
stub.ema_updates = 304
print("target requires grad:", any(p.requires_grad for p in stub.target_encoder.parameters()))
