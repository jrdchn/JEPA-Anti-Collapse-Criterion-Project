"""What do the fixed SIGReg projections in vicreg_loss_bcs actually constrain?

Usage: python sigreg_projections.py <repo_root> <active_matter_dir>
"""
import sys
from pathlib import Path

import torch
import yaml
from einops import rearrange

repo = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(repo))
from physics_jepa.model import BCS, vicreg_loss_bcs  # noqa: E402
from physics_jepa.utils.model_utils import ConvEncoder, ConvPredictor  # noqa: E402
from physics_jepa.data import WellDatasetForJEPA  # noqa: E402

device = torch.device("cuda")
B, C, H = 8, 128, 14
D, SLICES = C * H * H, 1024


def flat(z):
    return rearrange(z.unsqueeze(2), "b c t h w -> b (t h w c)")


def fixed_directions():
    """Rebuild the matrix BCS draws when its step counter is 0."""
    g = torch.Generator(device=device)
    g.manual_seed(0)
    A = torch.randn((D, SLICES), device=device, generator=g)
    return A / A.norm(p=2, dim=0)


def bcs_with(A, x, y):
    views = torch.stack([x, y])
    return sum(BCS.epps_pulley(v).mean() for v in views @ A) / 2


def resampled(x, y, seeds=range(1, 6)):
    """Same statistic with fresh directions, as a persistent BCS would use at later steps."""
    out = []
    for seed in seeds:
        bcs = BCS(num_slices=SLICES)
        bcs.step = seed
        out.append(bcs(x, y))
    return torch.stack(out).mean()


torch.manual_seed(0)
A = fixed_directions()
print("=== 1. Are the directions the same on every call? ===")
x5, y5 = torch.randn(B, C, 1, H, H, device=device), torch.randn(B, C, 1, H, H, device=device)
first = vicreg_loss_bcs(x5, y5, 2, 1)["bcs_loss"].item()
second = vicreg_loss_bcs(x5, y5, 2, 1)["bcs_loss"].item()
manual = bcs_with(A, flat(x5.squeeze(2)), flat(y5.squeeze(2))).item()
persistent = BCS(num_slices=SLICES)
p1 = persistent(flat(x5.squeeze(2)), flat(y5.squeeze(2))).item()
p2 = persistent(flat(x5.squeeze(2)), flat(y5.squeeze(2))).item()
print(f"repo loss, call 1 / call 2 on the same input : {first:.6f} / {second:.6f}")
print(f"recomputed with the seed-0 matrix             : {manual:.6f}")
print(f"one persistent BCS object, call 1 / call 2    : {p1:.6f} / {p2:.6f}")

print("\n=== 2. Reference values of the statistic (batch of 8 clips) ===")
gauss = [bcs_with(A, torch.randn(B, D, device=device), torch.randn(B, D, device=device)).item() for _ in range(20)]
zeros = torch.zeros(B, D, device=device)
print(f"ideal unit Gaussian embeddings : {sum(gauss) / len(gauss):.4f}")
print(f"fully collapsed (all equal)    : {bcs_with(A, zeros, zeros).item():.4f}")
tiny = 1e-4 * torch.randn(B, D, device=device)
print(f"scale-collapsed (std 1e-4)     : {bcs_with(A, tiny, tiny).item():.4f}")

print("\n=== 3. Blind spot: variation outside the 1024 fixed directions ===")
Q, _ = torch.linalg.qr(A)
x, y = torch.randn(B, D, device=device), torch.randn(B, D, device=device)
inside = lambda v: (v @ Q) @ Q.T
x_out, y_out = x - inside(x), y - inside(y)
print(f"share of a random vector's variance inside the fixed span: {SLICES / D:.2%}")
print(f"Gaussian embeddings                     fixed: {bcs_with(A, x, y).item():.4f}   resampled: {resampled(x, y).item():.4f}")
print(f"same, with the in-span part removed     fixed: {bcs_with(A, x_out, y_out).item():.4f}   resampled: {resampled(x_out, y_out).item():.4f}")
print(f"only the in-span part kept (rest = 0)   fixed: {bcs_with(A, inside(x), inside(y)).item():.4f}   resampled: {resampled(inside(x), inside(y)).item():.4f}")

print("\n=== 4. The trained checkpoints on real training-style clips ===")
torch.manual_seed(0)
dataset = WellDatasetForJEPA(data_dir=sys.argv[2], num_frames=4, split="train",
                             resolution=(224, 224), stride=1, noise_std=1.0)
picks = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(0))[:40 * B].tolist()
batches = []
for i in range(0, len(picks), B):
    items = [dataset[j] for j in picks[i:i + B]]
    batches.append((torch.stack([it["context"] for it in items]).float(),
                    torch.stack([it["target"] for it in items]).float()))

for run in sorted((repo / "checkpoints").iterdir()):
    if not run.is_dir():
        continue
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    encoder = ConvEncoder(in_chans=11, dims=cfg["model"]["dims"],
                          num_res_blocks=cfg["model"]["num_res_blocks"], num_frames=4)
    predictor = ConvPredictor(dims=list(reversed(cfg["model"]["dims"]))[:2])
    encoder.load_state_dict(torch.load(run / "ConvEncoder_5.pth", map_location="cpu", weights_only=True))
    predictor.load_state_dict(torch.load(run / "ConvPredictor_5.pth", map_location="cpu", weights_only=True))
    encoder.eval().to(device)
    predictor.eval().to(device)
    rows = []
    with torch.inference_mode():
        for ctx, tgt in batches:
            z_ctx, z_tgt = encoder(ctx.to(device)), encoder(tgt.to(device))
            xf, yf = flat(predictor(z_ctx)), flat(z_tgt)
            yc = yf - yf.mean(0)
            rows.append(torch.stack([
                torch.nn.functional.mse_loss(xf, yf),
                bcs_with(A, xf, yf),
                resampled(xf, yf),
                yf.std(0).median(),
                (yc @ Q).pow(2).sum() / yc.pow(2).sum(),
            ]))
    sim, fixed, fresh, std, share = torch.stack(rows).mean(0).tolist()
    label = run.name.split("jepa-")[1].split("-6ep")[0]
    print(f"{label:<16} sim_loss {sim:.2e} | bcs fixed {fixed:.4f} | bcs resampled {fresh:.4f} | "
          f"per-feature std across clips {std:.2e} | variance inside fixed span {share:.2%}")
