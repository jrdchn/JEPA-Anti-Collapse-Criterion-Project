"""CPU checks for clip_corr_through_std.

1. Flag off: values and scale pushes are the same as before the edit.
2. Flag on: the correlation term no longer pushes the feature scale (real saved features).
3. Flag on + full_gradient: the gradient accumulated over 32 micro-batches equals the full-batch one.
4. The wrapper paths used by the four queued runs run, give finite losses and gradients.
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # repository root
RESULTS = os.environ.get("JEPA_WORK_DIR", "D:/jepa_local") + "/results"
import numpy as np
import torch
import torch.nn.functional as F
from physics_jepa.model import ClipVarianceCorrelation, loss_with_clip_terms

torch.manual_seed(0)
print("== scale push on saved features (positive = gradient step shrinks the features)")
for name in ("untrained_raw_seed42", "clip-only-fixed_raw-n1.0_seed42", "ema_raw-n1.0_seed42"):
    data = np.load(f"{RESULTS}/{name}/emb_train.npz")
    key = [k for k in data.files if data[k].ndim == 2 and data[k].shape[1] == 128][0]
    feats = torch.tensor(data[key], dtype=torch.float32)
    picked = feats[torch.randperm(len(feats), generator=torch.Generator().manual_seed(0))[:256]]
    for flag in (False, True):
        rows = picked.clone().requires_grad_(True)
        std_loss, corr_loss = ClipVarianceCorrelation(queue_size=0, corr_through_std=flag)._penalties(rows, "k")
        centered = (rows - rows.mean(dim=0)).detach()
        push = {}
        for label, loss, weight in (("var", std_loss, 40.0), ("corr", corr_loss, 2.0)):
            (grad,) = torch.autograd.grad(weight * loss, rows, retain_graph=True)
            push[label] = float((centered * grad).sum())
            assert torch.isfinite(grad).all()
        print(f"  {name:34} through_std={flag!s:5} std_loss {float(std_loss):.4f} corr_loss {float(corr_loss):8.3f}"
              f"  push var {push['var']:+.3f}  corr {push['corr']:+.4f}")

print("== accumulated vs full-batch gradient, 32 micro-batches of 8, loss / 32")
clips, batch, channels, inputs, accum = 256, 8, 16, 12, 32
data = torch.randn(clips, inputs, 1, 3, 3)
embed = lambda weight, rows: 0.02 * torch.einsum("cd,bdthw->bcthw", weight, rows)
value_of = lambda term, z: (lambda s, c: 40.0 * s + 2.0 * c)(*term.single(z))
for full in (False, True):
    weight = torch.randn(channels, inputs, requires_grad=True)
    term = ClipVarianceCorrelation(queue_size=clips - batch, full_gradient=full, corr_through_std=True)
    for start in range(0, clips, batch):
        value_of(term, embed(weight, data[start:start + batch]))
    weight.grad = None
    values = []
    for start in range(0, clips, batch):
        value = value_of(term, embed(weight, data[start:start + batch]))
        (value / accum).backward()
        values.append(value.item())
    ref_w = weight.detach().clone().requires_grad_(True)
    ref = value_of(ClipVarianceCorrelation(queue_size=0, corr_through_std=True), embed(ref_w, data))
    ref.backward()
    ratio = (weight.grad * ref_w.grad).sum() / (ref_w.grad * ref_w.grad).sum()
    cosine = F.cosine_similarity(weight.grad.flatten(), ref_w.grad.flatten(), dim=0)
    print(f"  full_gradient={full!s:5} accumulated/full-batch = {ratio:.4f} (cosine {cosine:.4f})"
          f"  value {sum(values) / len(values):.4f} vs {ref.item():.4f}")

print("== wrapper paths, training shapes (8, 128, 1, 14, 14), small features, two calls each (second uses the queue)")
base = lambda x, y: {"loss": 2.0 * F.mse_loss(x, y), "repr_loss": F.mse_loss(x, y)}
make = lambda grad: (0.05 * torch.randn(8, 128, 1, 14, 14)).requires_grad_(grad)
for label, kwargs, y_grad in (("clip-only / token-clip", {}, True), ("clip-pred", {"clip_sim_coeff": 20.0}, True),
                              ("ema-clip (context)", {"context": True}, False)):
    terms = ClipVarianceCorrelation(queue_size=248, full_gradient=True, corr_through_std=True)
    for call in range(2):
        x, y, context = make(True), make(y_grad), make(True)
        kw = dict(kwargs)
        if kw.get("context"):
            kw["context"] = context
        out = loss_with_clip_terms(x, y, base, terms, 40.0, 2.0, **kw)
        out["loss"].backward()
        leaf = context if "context" in kw else x
        assert torch.isfinite(out["loss"]) and torch.isfinite(leaf.grad).all() and leaf.grad.abs().sum() > 0
    with torch.no_grad():
        val = loss_with_clip_terms(make(False), make(False), base, terms, 40.0, 2.0,
                                   **({"context": make(False)} if "context" in kwargs else kwargs))
    print(f"  {label:24} train loss {float(out['loss']):.3f} clip_std {float(out['clip_std_loss']):.4f}"
          f" clip_corr {float(out['clip_corr_loss']):.3f} | val loss finite {bool(torch.isfinite(val['loss']))}"
          f" | queue rows {[len(q) for q in terms.queues.values()]}")
# A feature that is exactly constant must not produce NaN.
z = torch.randn(256, 8) * 0.03
z[:, 0] = 0.5
z.requires_grad_(True)
s, c = ClipVarianceCorrelation(queue_size=0, corr_through_std=True)._penalties(z, "k")
(40 * s + 2 * c).backward()
print("== constant feature: loss finite", bool(torch.isfinite(s + c)), "| grad finite", bool(torch.isfinite(z.grad).all()))
