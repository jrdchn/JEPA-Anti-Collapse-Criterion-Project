"""How much of each encoder's feature variance is driven by the injected noise?

Same clean clip, two independent N(0,1) noise draws -> z1, z2.
Per-channel correlation between z1 and z2 is the share of token variance
that comes from the signal; the rest is noise passed through the encoder.

Usage: python noise_share.py <repo_root> [per-channel std, comma separated]
"""
import sys
import types
from pathlib import Path

import torch
import yaml

repo = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(repo))
layers = types.ModuleType("timm.models.layers")
layers.DropPath = torch.nn.Identity
for name, module in (("timm", types.ModuleType("timm")),
                     ("timm.models", types.ModuleType("timm.models")),
                     ("timm.models.layers", layers)):
    sys.modules[name] = module
from physics_jepa.utils.model_utils import ConvEncoder  # noqa: E402

device = torch.device("cuda")
N_CLIPS, C_IN, T, RES = 64, 11, 4, 224


def smooth_fields(generator, amplitude):
    freq = torch.fft.fftfreq(RES) * RES
    k2 = freq[:, None] ** 2 + freq[None, :] ** 2
    lengths = torch.empty(N_CLIPS).uniform_(4.0, 40.0, generator=generator)
    white = torch.randn(N_CLIPS, C_IN, RES, RES, generator=generator)
    filt = torch.exp(-k2[None, None] * (lengths[:, None, None, None] / RES) ** 2 * 2)
    field = torch.fft.ifft2(torch.fft.fft2(white) * filt).real
    field = field / field.std(dim=(-2, -1), keepdim=True)
    field = field * torch.as_tensor(amplitude, dtype=torch.float32).reshape(1, -1, 1, 1)
    return torch.stack([torch.roll(field, shifts=(s, s), dims=(-2, -1)) for s in range(T)], dim=2)


@torch.inference_mode()
def encode(module, x):
    return torch.cat([module(x[i:i + 8].to(device)).float().cpu() for i in range(0, len(x), 8)])


def tokens(z):
    return z.permute(0, 2, 3, 1).reshape(-1, z.shape[1]).double()


def effective_rank(t):
    """Entropy effective rank of the channel covariance over tokens (max 128)."""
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
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    encoder = ConvEncoder(in_chans=C_IN, dims=cfg["model"]["dims"],
                          num_res_blocks=cfg["model"]["num_res_blocks"], num_frames=T)
    encoder.load_state_dict(torch.load(run / "ConvEncoder_5.pth", map_location="cpu", weights_only=True))
    models[run.name.split("jepa-")[1].split("-6ep")[0]] = encoder.eval().to(device)
torch.manual_seed(0)
models["random-init"] = ConvEncoder(in_chans=C_IN, dims=cfg["model"]["dims"],
                                    num_res_blocks=cfg["model"]["num_res_blocks"],
                                    num_frames=T).eval().to(device)

sweeps = [("amp %g" % a, a) for a in (0.03, 0.1, 0.3, 1.0, 3.0, 10.0)]
if len(sys.argv) > 2:
    sweeps.append(("real per-channel std", [float(v) for v in sys.argv[2].split(",")]))
MEANS = torch.tensor([float(v) for v in sys.argv[3].split(",")]).reshape(1, -1, 1, 1, 1) if len(sys.argv) > 3 else None

g = torch.Generator().manual_seed(0)
cases = []
for label, amplitude in sweeps:
    clean = smooth_fields(g, amplitude)
    if MEANS is not None and not isinstance(amplitude, float):
        clean = clean + MEANS
    cases.append((label, clean, clean + torch.randn(clean.shape, generator=g),
                  clean + torch.randn(clean.shape, generator=g)))

print("signal% = share of token variance (training-style noisy input) that is set by the signal, not the noise")
print("erank   = effective rank of the 128-channel token covariance")
print("clean/noisy cos = how similar clean-input features are to noisy-input features of the same clip\n")
for label, encoder in models.items():
    print(f"=== {label} ===")
    print(f"{'signal scale':<22}{'signal%':>9}{'std noisy':>11}{'std clean':>11}"
          f"{'erank noisy':>13}{'erank clean':>13}{'clean/noisy cos':>17}")
    for name, clean, noisy1, noisy2 in cases:
        zc, z1, z2 = (tokens(encode(encoder, x)) for x in (clean, noisy1, noisy2))
        share = signal_share(z1, z2)
        cos = torch.nn.functional.cosine_similarity(zc - zc.mean(0), z1 - z1.mean(0), dim=1).mean().item()
        print(f"{name:<22}{100 * share:>9.1f}{z1.std(0).median().item():>11.3f}{zc.std(0).median().item():>11.3f}"
              f"{effective_rank(z1):>13.1f}{effective_rank(zc):>13.1f}{cos:>17.3f}")
    print()
