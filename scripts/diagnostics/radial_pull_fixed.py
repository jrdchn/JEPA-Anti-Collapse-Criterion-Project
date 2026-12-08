"""Same scale-push measurement for a correlation term whose normaliser is not detached (CPU)."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root
RESULTS = os.environ.get("JEPA_WORK_DIR", "D:/jepa_local") + "/results"
import sys
import numpy as np
import torch

torch.manual_seed(0)
for name in sys.argv[1:]:
    data = np.load(f"{RESULTS}/{name}/emb_train.npz")
    key = [k for k in data.files if data[k].ndim == 2 and data[k].shape[1] == 128][0]
    feats = torch.tensor(data[key], dtype=torch.float32)
    rows = feats[torch.randperm(len(feats))[:256]].clone().requires_grad_(True)
    centered = rows - rows.mean(dim=0)
    for eps in (1e-4, 1e-10):
        std = torch.sqrt(centered.var(dim=0, unbiased=False) + eps)
        scaled = centered / std                      # gradient flows through the normaliser
        corr = (scaled.T @ scaled) / (scaled.shape[0] - 1)
        off = corr - torch.diag_embed(torch.diagonal(corr))
        corr_loss = off.pow(2).sum() / scaled.shape[1]
        (grad,) = torch.autograd.grad(2.0 * corr_loss, rows, retain_graph=True)
        print(f"{name}: eps {eps:g}  corr_loss {float(corr_loss):.3f}  scale push of correlation term (x2): {float((centered.detach() * grad).sum()):+.4f}")
