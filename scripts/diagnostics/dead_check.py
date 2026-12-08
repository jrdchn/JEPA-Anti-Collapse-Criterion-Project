"""Check whether a collapsed run's encoder is dead (constant output) and why."""
import sys
from pathlib import Path

import torch
from omegaconf import OmegaConf

sys.path.insert(0, str(Path.cwd()))
from physics_jepa.data import WellDatasetForJEPA
from physics_jepa.utils.model_utils import ConvEncoder

run = Path(sys.argv[1])
data_dir = sys.argv[2]
cfg = OmegaConf.load(run / "config.yaml")
for ckpt in sorted(run.glob("ConvEncoder_*.pth")):
    w = torch.load(ckpt, map_location="cpu", weights_only=True)
    bad = [k for k, v in w.items() if v.is_floating_point() and not torch.isfinite(v).all()]
    big = max((v.abs().max().item(), k) for k, v in w.items() if v.is_floating_point())
    print(ckpt.name, "non-finite tensors:", len(bad), "largest |w|:", f"{big[0]:.3g}", big[1])

enc = ConvEncoder(in_chans=cfg.dataset.num_chans, dims=list(cfg.model.dims),
                  num_res_blocks=list(cfg.model.num_res_blocks), num_frames=cfg.dataset.num_frames)
w = torch.load(sorted(run.glob("ConvEncoder_*.pth"))[0], map_location="cpu", weights_only=True)
enc.load_state_dict({k.removeprefix("module."): v for k, v in w.items()})
enc.eval()
ds = WellDatasetForJEPA(data_dir=data_dir, num_frames=cfg.dataset.num_frames, split="val",
                        resolution=(224, 224), noise_std=0.0, channel_stats=cfg.dataset.get("channel_stats"))
x = torch.stack([ds[i]["context"] for i in range(0, len(ds), max(1, len(ds) // 8))][:8])
print("input per-channel std (8 clips):", [f"{s:.2f}" for s in x.std(dim=(0, 2, 3, 4)).tolist()])
print("input abs max:", f"{x.abs().max().item():.1f}")
acts = {}
for name, mod in enc.named_children():
    mod.register_forward_hook(lambda m, i, o, name=name: acts.__setitem__(name, o))
with torch.no_grad():
    z = enc(x)
for name, a in acts.items():
    if torch.is_tensor(a):
        print(f"{name:<20} shape {tuple(a.shape)} std across clips {a.std(dim=0).mean().item():.3g} overall std {a.std().item():.3g}")
print("output std across clips:", z.std(dim=0).mean().item(), "overall:", z.std().item())
