"""Time one JEPA micro-batch (batch 8) under several speed settings.

Usage: python bench_modes.py <repo_root>
"""
import sys
import time
from pathlib import Path

import torch

repo = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(repo))
from physics_jepa.model import get_model_and_loss_cnn  # noqa: E402

device = torch.device("cuda")
B, C, T, RES = 8, 11, 4, 224


def bench(label, deterministic, bf16, channels_last, steps=25, warmup=8):
    torch.backends.cudnn.benchmark = not deterministic
    torch.use_deterministic_algorithms(deterministic, warn_only=True)
    torch.manual_seed(42)
    encoder, predictor, loss_fn = get_model_and_loss_cnn(
        [16, 32, 64, 128, 128], [3, 3, 3, 9, 3], T, in_chans=C, sim_coeff=2, std_coeff=40, cov_coeff=2,
        zscore_for_cov=True)
    encoder.to(device).train()
    predictor.to(device).train()
    if channels_last:
        encoder.to(memory_format=torch.channels_last_3d)
    params = list(encoder.parameters()) + list(predictor.parameters())
    optimizer = torch.optim.AdamW(params, lr=1e-3, weight_decay=0.05, betas=(0.9, 0.95))
    ctx = torch.randn(B, C, T, RES, RES, device=device)
    tgt = torch.randn(B, C, T, RES, RES, device=device)
    if channels_last:
        ctx = ctx.contiguous(memory_format=torch.channels_last_3d)
        tgt = tgt.contiguous(memory_format=torch.channels_last_3d)
    torch.cuda.reset_peak_memory_stats()
    for step in range(steps + warmup):
        if step == warmup:
            torch.cuda.synchronize()
            start = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            z_ctx, z_tgt = encoder(ctx), encoder(tgt)
            pred = predictor(z_ctx)
        loss = loss_fn(pred.float().unsqueeze(2), z_tgt.float().unsqueeze(2))["loss"] / 32
        loss.backward()
        if step % 32 == 0:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    per_step = (time.perf_counter() - start) / steps
    peak = torch.cuda.max_memory_allocated() / 2**30
    print(f"{label:<44} {per_step:.3f} s/step  -> {per_step * 1618 / 60:5.1f} min/epoch (train only)  "
          f"peak {peak:.1f} GB", flush=True)


print(torch.cuda.get_device_name(0), torch.__version__, flush=True)
bench("fp32, deterministic (current repo setting)", True, False, False)
bench("fp32, cudnn autotune", False, False, False)
bench("bf16 autocast, deterministic", True, True, False)
bench("bf16 autocast, cudnn autotune", False, True, False)
bench("bf16 autocast, autotune, channels_last", False, True, True)
