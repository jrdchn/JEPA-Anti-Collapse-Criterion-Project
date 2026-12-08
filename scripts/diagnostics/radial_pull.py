"""Which way does each clip-level term push the overall feature scale? (CPU, saved embeddings)

For a loss L(z), d L(s*z)/d ln s at s=1 equals sum(z_centered * dL/dz): positive means the
gradient step shrinks the features, negative means it grows them.
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root
RESULTS = os.environ.get("JEPA_WORK_DIR", "D:/jepa_local") + "/results"
import sys
import numpy as np
import torch
from physics_jepa.model import ClipVarianceCorrelation

torch.manual_seed(0)
for name in sys.argv[1:]:
    data = np.load(f"{RESULTS}/{name}/emb_train.npz")
    key = [k for k in data.files if data[k].ndim == 2 and data[k].shape[1] == 128][0]
    feats = torch.tensor(data[key], dtype=torch.float32)
    rows = feats[torch.randperm(len(feats))[:256]].clone().requires_grad_(True)
    terms = ClipVarianceCorrelation(queue_size=0)
    std_loss, corr_loss = terms._penalties(rows, "k")
    centered = (rows - rows.mean(dim=0)).detach()
    out = {}
    for label, loss, weight in (("variance", std_loss, 40.0), ("correlation", corr_loss, 2.0)):
        (grad,) = torch.autograd.grad(weight * loss, rows, retain_graph=True)
        out[label] = float((centered * grad).sum())
    true_std = rows.detach().std(dim=0, unbiased=False)
    print(f"{name}: clip-level std median {true_std.median():.4f}  std_loss {float(std_loss):.4f}  corr_loss {float(corr_loss):.3f}")
    print(f"    scale push per view  variance term (x40): {out['variance']:+.3f}   correlation term (x2): {out['correlation']:+.3f}"
          f"   ratio {abs(out['correlation'] / out['variance']):.0f}x")
