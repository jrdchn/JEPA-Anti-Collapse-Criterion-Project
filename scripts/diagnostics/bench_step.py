"""Time one JEPA training step on this GPU with synthetic batches.

Mirrors the repo's training step (fp32, AdamW, same model, same loss, same
determinism flags). Data loading from disk is NOT included.

Usage: python bench_step.py <repo_root>
"""
import sys
import time
import types
from pathlib import Path

import torch

repo = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(repo))
layers = types.ModuleType("timm.models.layers")
layers.DropPath = torch.nn.Identity
for name, module in (("timm", types.ModuleType("timm")),
                     ("timm.models", types.ModuleType("timm.models")),
                     ("timm.models.layers", layers)):
    sys.modules[name] = module


def rearrange(x, pattern):
    # Only the two patterns the losses use.
    if pattern == "b c t h w -> (b t h w) c":
        return x.permute(0, 2, 3, 4, 1).reshape(-1, x.shape[1])
    if pattern == "b c t h w -> b (t h w c)":
        return x.permute(0, 2, 3, 4, 1).reshape(x.shape[0], -1)
    raise ValueError(pattern)


einops = types.ModuleType("einops")
einops.rearrange = rearrange
sys.modules["einops"] = einops

from functools import partial  # noqa: E402
from physics_jepa.model import get_model_and_loss_cnn, vicreg_loss_bcs  # noqa: E402

torch.backends.cudnn.benchmark = False
torch.use_deterministic_algorithms(True, warn_only=True)
device = torch.device("cuda")
B, C, T, RES = 8, 11, 4, 224
DIMS, BLOCKS = [16, 32, 64, 128, 128], [3, 3, 3, 9, 3]


def bench(loss_name, steps=60, warmup=10):
    torch.manual_seed(42)
    encoder, predictor, loss_fn = get_model_and_loss_cnn(
        DIMS, BLOCKS, T, in_chans=C, sim_coeff=2, std_coeff=40, cov_coeff=2)
    if loss_name == "sigreg":
        loss_fn = partial(vicreg_loss_bcs, sim_coeff=2, bcs_coeff=1, num_slices=1024)
    encoder.to(device).train()
    predictor.to(device).train()
    params = list(encoder.parameters()) + list(predictor.parameters())
    optimizer = torch.optim.AdamW(params, lr=1e-3, weight_decay=0.05, betas=(0.9, 0.95))
    torch.cuda.reset_peak_memory_stats()
    for step in range(steps + warmup):
        if step == warmup:
            torch.cuda.synchronize()
            start = time.perf_counter()
        ctx = torch.randn(B, C, T, RES, RES, device=device)
        tgt = torch.randn(B, C, T, RES, RES, device=device)
        ctx_embed, tgt_embed = encoder(ctx), encoder(tgt)
        pred = predictor(ctx_embed)
        loss = loss_fn(pred.unsqueeze(2), tgt_embed.unsqueeze(2))["loss"] / 32
        loss.backward()
        if step % 32 == 0:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    train_s = (time.perf_counter() - start) / steps
    peak = torch.cuda.max_memory_allocated() / 2**30

    encoder.eval()
    predictor.eval()
    with torch.no_grad():
        for step in range(steps + warmup):
            if step == warmup:
                torch.cuda.synchronize()
                start = time.perf_counter()
            ctx = torch.randn(B, C, T, RES, RES, device=device)
            tgt = torch.randn(B, C, T, RES, RES, device=device)
            pred = predictor(encoder(ctx))
            loss_fn(pred.unsqueeze(2), encoder(tgt).unsqueeze(2))
        torch.cuda.synchronize()
    val_s = (time.perf_counter() - start) / steps
    print(f"{loss_name}: train {train_s:.3f} s/step, val {val_s:.3f} s/step, "
          f"peak GPU memory {peak:.1f} GB (batch {B})", flush=True)


print(torch.cuda.get_device_name(0), flush=True)
for name in ("vicreg", "sigreg"):
    bench(name)
