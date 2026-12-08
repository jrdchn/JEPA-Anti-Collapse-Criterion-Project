"""Recompute the JEPA validation loss of each shared checkpoint.

Mirrors Trainer.val: val split, the run's own noise_std, batch 8, the run's own loss.
Usage: python val_loss.py <repo_root> <active_matter_dir>
"""
import sys
from collections import defaultdict
from functools import partial
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

repo = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(repo))
from physics_jepa.model import get_model_and_loss_cnn, vicreg_loss_bcs  # noqa: E402
from physics_jepa.data import WellDatasetForJEPA  # noqa: E402

device = torch.device("cuda")
torch.manual_seed(42)

models = {}
noise = set()
for run in sorted((repo / "checkpoints").iterdir()):
    if not run.is_dir():
        continue
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    train = cfg["train"]
    noise.add(train["noise_std"])
    label = run.name.split("jepa-")[1].split("-6ep")[0]
    for epoch in (5,):
        encoder, predictor, loss_fn = get_model_and_loss_cnn(
            cfg["model"]["dims"], cfg["model"]["num_res_blocks"], cfg["dataset"]["num_frames"],
            in_chans=cfg["dataset"]["num_chans"], sim_coeff=train["sim_coeff"],
            std_coeff=train["std_coeff"], cov_coeff=train["cov_coeff"],
            zscore_for_cov=train.get("zscore_for_cov", False))
        if cfg["model"].get("loss") == "gaussian_matching":
            loss_fn = partial(vicreg_loss_bcs, sim_coeff=train["sim_coeff"],
                              bcs_coeff=train["bcs_coeff"], num_slices=train["num_slices"])
        encoder.load_state_dict(torch.load(run / f"ConvEncoder_{epoch}.pth", map_location="cpu", weights_only=True))
        predictor.load_state_dict(torch.load(run / f"ConvPredictor_{epoch}.pth", map_location="cpu", weights_only=True))
        models[(label, epoch)] = (encoder.eval().to(device), predictor.eval().to(device), loss_fn)

assert len(noise) == 1, noise
dataset = WellDatasetForJEPA(data_dir=sys.argv[2], num_frames=4, split="val",
                             resolution=(224, 224), stride=1, noise_std=noise.pop())
loader = DataLoader(dataset, batch_size=8, shuffle=False, drop_last=True)
print(f"{len(dataset)} validation clips, {len(loader)} batches", flush=True)

totals = {key: defaultdict(float) for key in models}
with torch.no_grad():
    for index, batch in enumerate(loader, start=1):
        ctx = batch["context"].to(device=device, dtype=torch.float32)
        tgt = batch["target"].to(device=device, dtype=torch.float32)
        for key, (encoder, predictor, loss_fn) in models.items():
            pred = predictor(encoder(ctx))
            for name, value in loss_fn(pred.unsqueeze(2), encoder(tgt).unsqueeze(2)).items():
                totals[key][name] += value.item()
        if index % 50 == 0:
            print(f"{index}/{len(loader)}", flush=True)

for (label, epoch), sums in totals.items():
    parts = "  ".join(f"{name} {total / len(loader):.6g}" for name, total in sums.items())
    print(f"{label:<16} checkpoint _{epoch}: {parts}")
