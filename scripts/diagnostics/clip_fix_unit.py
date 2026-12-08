"""CPU checks for the corrected clip-level terms and the two new loss options.

1. With full_gradient, the gradient accumulated over 32 micro-batches of 8 clips (each loss
   divided by 32, as the training loop does) equals the gradient of the same statistic computed
   once over all 256 clips. Without it, the accumulated gradient is 32 times smaller.
2. The reported loss values are unchanged by the gradient scaling.
3. The context-only mode and the clip-level prediction term run and give gradients where expected.
"""
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path.cwd()))
from physics_jepa.model import (ClipCodingRate, ClipVarianceCorrelation, loss_with_clip_terms,
                                loss_with_coding_rate)

torch.manual_seed(0)
clips, batch, channels, inputs, accum = 256, 8, 16, 12, 32
data = torch.randn(clips, inputs, 1, 3, 3)                       # (clips, D, t, h, w) fake inputs


def embed(weight, rows):
    # A linear "encoder": (B, D, t, h, w) -> (B, C, t, h, w), small scale so the hinge is active.
    return 0.2 * torch.einsum("cd,bdthw->bcthw", weight, rows)


def accumulated(term_factory, value_of):
    weight = torch.randn(channels, inputs, requires_grad=True)
    term = term_factory()
    for start in range(0, clips, batch):                         # warm-up pass fills the queue
        value_of(term, embed(weight, data[start:start + batch]))
    weight.grad = None
    values = []
    for start in range(0, clips, batch):
        value = value_of(term, embed(weight, data[start:start + batch]))
        (value / accum).backward()
        values.append(value.item())
    return weight, weight.grad.clone(), sum(values) / len(values)


def full_batch(weight, value_of_full):
    w = weight.detach().clone().requires_grad_(True)
    value = value_of_full(embed(w, data))
    value.backward()
    return w.grad, value.item()


def std_corr_value(term, z):
    std, corr = term.single(z)
    return 20.0 * std + 2.0 * corr


def std_corr_full(z):
    std, corr = ClipVarianceCorrelation(queue_size=0).single(z)
    return 20.0 * std + 2.0 * corr


for full in (False, True):
    weight, grad, value = accumulated(lambda: ClipVarianceCorrelation(queue_size=clips - batch, full_gradient=full),
                                      std_corr_value)
    ref_grad, ref_value = full_batch(weight, std_corr_full)
    ratio = (grad * ref_grad).sum() / (ref_grad * ref_grad).sum()
    cosine = F.cosine_similarity(grad.flatten(), ref_grad.flatten(), dim=0)
    print(f"variance+correlation  full_gradient={full!s:5}  accumulated/full-batch gradient = {ratio:.4f} "
          f"(cosine {cosine:.4f})  value {value:.4f} vs full-batch {ref_value:.4f}")


def rate_value(term, z):
    return -term._rate(z.mean(dim=(2, 3, 4)), "x")


def rate_full(z):
    return -ClipCodingRate(queue_size=0)._rate(z.mean(dim=(2, 3, 4)), "x")


for full in (False, True):
    weight, grad, value = accumulated(lambda: ClipCodingRate(queue_size=clips - batch, full_gradient=full), rate_value)
    ref_grad, ref_value = full_batch(weight, rate_full)
    ratio = (grad * ref_grad).sum() / (ref_grad * ref_grad).sum()
    cosine = F.cosine_similarity(grad.flatten(), ref_grad.flatten(), dim=0)
    print(f"coding rate           full_gradient={full!s:5}  accumulated/full-batch gradient = {ratio:.4f} "
          f"(cosine {cosine:.4f})  value {value:.4f} vs full-batch {ref_value:.4f}")

# New options through the wrapper, with shapes as in training: (B, C, 1, H, W).
base = lambda x, y: {"loss": 2.0 * F.mse_loss(x, y), "repr_loss": F.mse_loss(x, y)}
x = torch.randn(8, 16, 1, 14, 14, requires_grad=True)
y = torch.randn(8, 16, 1, 14, 14)                                 # EMA-style target: no gradient
context = torch.randn(8, 16, 1, 14, 14, requires_grad=True)
terms = ClipVarianceCorrelation(queue_size=248, full_gradient=True)
out = loss_with_clip_terms(x, y, base, terms, 40.0, 2.0, context=context)
out["loss"].backward()
print("context mode keys:", sorted(out), "| context grad nonzero:", bool(context.grad.abs().sum() > 0),
      "| queue keys:", sorted(terms.queues))
x2 = torch.randn(8, 16, 1, 14, 14, requires_grad=True)
y2 = torch.randn(8, 16, 1, 14, 14, requires_grad=True)
out = loss_with_clip_terms(x2, y2, base, ClipVarianceCorrelation(248, full_gradient=True), 40.0, 2.0, clip_sim_coeff=20.0)
expected = F.mse_loss(x2.mean(dim=(2, 3, 4)), y2.mean(dim=(2, 3, 4)))
print("clip prediction term:", float(out["clip_sim_loss"]), "expected", float(expected), "| keys:", sorted(out))
out = loss_with_coding_rate(x, y, lambda a, b, context=None: loss_with_clip_terms(a, b, base, terms, 40.0, 2.0, context=context),
                            ClipCodingRate(248, full_gradient=True), 20.0, context=context)
print("coding rate wrapper with context keys:", sorted(out))
with torch.no_grad():
    val = loss_with_clip_terms(x, y, base, terms, 40.0, 2.0, context=context)
print("validation call (no grad) loss finite:", bool(torch.isfinite(val["loss"])))
