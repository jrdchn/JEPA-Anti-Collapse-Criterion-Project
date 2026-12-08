"""Signal vs noise share of encoder features on real validation clips.

Same clean clip, two independent N(0, 1) noise draws -> z1, z2. The part of the feature
variance that the two draws share is set by the clip; the rest is noise passed through.
Usage: python real_noise_share.py <repo_root> <active_matter_dir>
"""
import sys
from pathlib import Path

import torch
import yaml

repo = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(repo))
from physics_jepa.utils.model_utils import ConvEncoder  # noqa: E402
from physics_jepa.data import WellDatasetForJEPA  # noqa: E402

device = torch.device("cuda")
N_CLIPS = 256


@torch.inference_mode()
def encode(module, x):
    return torch.cat([module(x[i:i + 8].to(device)).float().cpu() for i in range(0, len(x), 8)])


def tokens(z):
    return z.permute(0, 2, 3, 1).reshape(-1, z.shape[1]).double()


def effective_rank(t):
    eig = torch.linalg.eigvalsh(torch.cov(t.T)).clamp_min(0)
    p = eig / eig.sum()
    p = p[p > 0]
    return torch.exp(-(p * p.log()).sum()).item()


def signal_share(a, b):
    a, b = a - a.mean(0), b - b.mean(0)
    shared = (a * b).mean(0).sum()
    total = 0.5 * (a.pow(2).mean(0).sum() + b.pow(2).mean(0).sum())
    return (shared / total).item()


models = {}
for run in sorted((repo / "checkpoints").iterdir()):
    if not run.is_dir():
        continue
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    encoder = ConvEncoder(in_chans=11, dims=cfg["model"]["dims"],
                          num_res_blocks=cfg["model"]["num_res_blocks"], num_frames=4)
    encoder.load_state_dict(torch.load(run / "ConvEncoder_5.pth", map_location="cpu", weights_only=True))
    models[run.name.split("jepa-")[1].split("-6ep")[0]] = encoder.eval().to(device)
torch.manual_seed(0)
models["random-init"] = ConvEncoder(in_chans=11, dims=cfg["model"]["dims"],
                                    num_res_blocks=cfg["model"]["num_res_blocks"], num_frames=4).eval().to(device)

dataset = WellDatasetForJEPA(data_dir=sys.argv[2], num_frames=4, split="val",
                             resolution=(224, 224), stride=1, noise_std=0.0)
picks = torch.linspace(0, len(dataset) - 1, N_CLIPS).long().tolist()
clean = torch.stack([dataset[i]["context"] for i in picks]).float()
g = torch.Generator().manual_seed(0)
noisy1 = clean + torch.randn(clean.shape, generator=g)
noisy2 = clean + torch.randn(clean.shape, generator=g)
print(f"{N_CLIPS} validation clips, evenly spaced over {len(dataset)}", flush=True)

print(f"{'model':<17}{'token signal%':>14}{'pooled signal%':>16}{'tok std noisy':>15}{'tok std clean':>15}"
      f"{'erank noisy':>13}{'erank clean':>13}{'clean/noisy cos':>17}")
for label, encoder in models.items():
    gc, g1, g2 = (encode(encoder, x) for x in (clean, noisy1, noisy2))
    zc, z1, z2 = tokens(gc), tokens(g1), tokens(g2)
    pooled = signal_share(g1.mean(dim=(2, 3)).double(), g2.mean(dim=(2, 3)).double())
    cos = torch.nn.functional.cosine_similarity(zc - zc.mean(0), z1 - z1.mean(0), dim=1).mean().item()
    print(f"{label:<17}{100 * signal_share(z1, z2):>14.1f}{100 * pooled:>16.1f}{z1.std(0).median().item():>15.3g}"
          f"{zc.std(0).median().item():>15.3g}{effective_rank(z1):>13.1f}{effective_rank(zc):>13.1f}{cos:>17.3f}", flush=True)
