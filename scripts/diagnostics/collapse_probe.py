"""Probe the shared checkpoints with synthetic inputs (no dataset needed).

Question: is the variance that VICReg sees coming from differences between
clips, or from differences between spatial positions that every clip shares?

Usage: python collapse_probe.py <repo_root>
"""
import sys
import types
from pathlib import Path

import numpy as np
import torch
import yaml

repo = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(repo))

# timm / einops are not installed here; the code paths used below never call them.
layers = types.ModuleType("timm.models.layers")
layers.DropPath = torch.nn.Identity
for name, module in (("timm", types.ModuleType("timm")),
                     ("timm.models", types.ModuleType("timm.models")),
                     ("timm.models.layers", layers)):
    sys.modules[name] = module
einops = types.ModuleType("einops")
einops.rearrange = None
sys.modules["einops"] = einops

from physics_jepa.utils.model_utils import ConvEncoder, ConvPredictor  # noqa: E402
from physics_jepa.model import vicreg_loss  # noqa: E402
from evaluate import embedding_diagnostics  # noqa: E402

device = torch.device("cuda")
N_CLIPS, C_IN, T, RES = 64, 11, 4, 224


def smooth_fields(generator, amplitude):
    """Periodic random fields whose correlation length differs per clip.

    Returns context, target (a slightly advected copy) and the per-clip
    correlation length, a stand-in for a global simulation parameter.
    """
    freq = torch.fft.fftfreq(RES) * RES
    k2 = freq[:, None] ** 2 + freq[None, :] ** 2
    lengths = torch.empty(N_CLIPS).uniform_(4.0, 40.0, generator=generator)
    white = torch.randn(N_CLIPS, C_IN, RES, RES, generator=generator)
    filt = torch.exp(-k2[None, None] * (lengths[:, None, None, None] / RES) ** 2 * 2)
    field = torch.fft.ifft2(torch.fft.fft2(white) * filt).real
    field = field / field.std(dim=(-2, -1), keepdim=True) * amplitude
    frames = [torch.roll(field, shifts=(s, s), dims=(-2, -1)) for s in range(2 * T)]
    video = torch.stack(frames, dim=2)  # (B, C, 2T, H, W)
    return video[:, :, :T], video[:, :, T:], lengths


@torch.inference_mode()
def encode(module, x):
    out = [module(x[i:i + 8].to(device)).float().cpu() for i in range(0, len(x), 8)]
    return torch.cat(out)


def decompose(z):
    """Split token variance (what VICReg measures) into three parts."""
    z = z.double()  # (B, C, H, W)
    grand = z.mean(dim=(0, 2, 3), keepdim=True)
    position = z.mean(dim=0, keepdim=True) - grand          # shared by all clips
    clip = z.mean(dim=(2, 3), keepdim=True) - grand         # what pooled probes see
    residual = z - grand - position - clip                  # clip-specific local content
    total = (z - grand).pow(2).mean(dim=(0, 2, 3)).sum()
    parts = [t.pow(2).expand_as(z).mean(dim=(0, 2, 3)).sum() / total
             for t in (position, clip, residual)]
    token_std = (z - grand).pow(2).mean(dim=(0, 2, 3)).sqrt().median()
    return [p.item() for p in parts], token_std.item()


def knn_r2(features, labels):
    """5-NN leave-one-out R^2 for recovering the per-clip parameter."""
    features = (features - features.mean(0)) / features.std(0).clamp_min(1e-8)
    dist = torch.cdist(features, features)
    dist.fill_diagonal_(float("inf"))
    pred = labels[dist.topk(5, largest=False).indices].mean(1)
    return 1 - ((pred - labels) ** 2).mean().item() / labels.var(unbiased=False).item()


def load(run):
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    encoder = ConvEncoder(in_chans=C_IN, dims=cfg["model"]["dims"],
                          num_res_blocks=cfg["model"]["num_res_blocks"], num_frames=T)
    predictor = ConvPredictor(dims=list(reversed(cfg["model"]["dims"]))[:2])
    encoder.load_state_dict(torch.load(run / "ConvEncoder_5.pth", map_location="cpu", weights_only=True))
    predictor.load_state_dict(torch.load(run / "ConvPredictor_5.pth", map_location="cpu", weights_only=True))
    return encoder.eval().to(device), predictor.eval().to(device), cfg


runs = sorted((repo / "checkpoints").iterdir())
models = {}
for run in runs:
    label = run.name.split("jepa-")[1].split("-6ep")[0]
    models[label] = load(run)
torch.manual_seed(0)
cfg0 = models["vicreg"][2]
models["random-init"] = (
    ConvEncoder(in_chans=C_IN, dims=cfg0["model"]["dims"],
                num_res_blocks=cfg0["model"]["num_res_blocks"], num_frames=T).eval().to(device),
    ConvPredictor(dims=list(reversed(cfg0["model"]["dims"]))[:2]).eval().to(device), cfg0)

g = torch.Generator().manual_seed(0)
inputs = {}
for amplitude in (0.1, 1.0, 10.0):
    ctx, tgt, lengths = smooth_fields(g, amplitude)
    inputs[f"clean fields, amp {amplitude}"] = (ctx, tgt, lengths)
    inputs[f"fields amp {amplitude} + N(0,1) noise"] = (
        ctx + torch.randn(ctx.shape, generator=g), tgt + torch.randn(tgt.shape, generator=g), lengths)
noise = torch.randn(N_CLIPS, C_IN, T, RES, RES, generator=g)
inputs["pure N(0,1) noise"] = (noise, torch.randn(noise.shape, generator=g), None)

header = (f"{'input':<34}{'tok std':>8}{'%pos':>7}{'%clip':>7}{'%resid':>8}"
          f"{'pool std':>10}{'pool erank':>11}{'flat std':>10}{'kNN R2':>8}"
          f"{'repr':>8}{'std_l':>7}{'cov_l':>8}")
for label, (encoder, predictor, cfg) in models.items():
    print(f"\n=== {label}  (std_coeff={cfg['train']['std_coeff']}, cov_coeff={cfg['train']['cov_coeff']}, "
          f"loss={cfg['model'].get('loss', 'vicreg')}) ===")
    zero = encode(encoder, torch.zeros(1, C_IN, T, RES, RES))[0]
    print(f"zero-input grid: spatial std per channel (median) = {zero.std(dim=(1, 2)).median():.4f}")
    print(header)
    for name, (ctx, tgt, lengths) in inputs.items():
        z_ctx, z_tgt = encode(encoder, ctx), encode(encoder, tgt)
        pred = encode(predictor, z_ctx)
        (f_pos, f_clip, f_res), token_std = decompose(z_ctx)
        pooled = z_ctx.mean(dim=(2, 3))
        diag_pool = embedding_diagnostics(pooled.numpy())
        diag_flat = embedding_diagnostics(z_ctx.flatten(1).numpy())
        r2 = knn_r2(pooled, lengths) if lengths is not None else float("nan")
        x = pred.permute(0, 2, 3, 1).reshape(-1, pred.shape[1])
        y = z_tgt.permute(0, 2, 3, 1).reshape(-1, z_tgt.shape[1])
        _, repr_loss, std_loss, cov_loss, *_ = vicreg_loss(x, y, 1, 1, 1, num_groups=1)
        # How much of the mean grid is just the zero-input positional pattern?
        print(f"{name:<34}{token_std:>8.3f}{100 * f_pos:>7.1f}{100 * f_clip:>7.1f}{100 * f_res:>8.1f}"
              f"{diag_pool['median_feature_std']:>10.4f}{diag_pool['centered_effective_rank']:>11.2f}"
              f"{diag_flat['median_feature_std']:>10.4f}{r2:>8.2f}"
              f"{repr_loss.item():>8.3f}{std_loss.item():>7.3f}{cov_loss.item():>8.3f}")
