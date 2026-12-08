import copy
import torch
import torch.nn.functional as F
import torch.distributed as dist
from functools import partial
from einops import rearrange
from collections import defaultdict

from physics_jepa.utils.model_utils import ConvEncoder, ConvPredictor, ConvDecoder

def get_model_and_loss_cnn(
    dims, num_res_blocks, num_frames, in_chans=2, sim_coeff=25, std_coeff=25,
    cov_coeff=1, zscore_for_cov=False,
):
    encoder = ConvEncoder(
        dims=dims,
        in_chans=in_chans,
        num_res_blocks=num_res_blocks,
        num_frames=num_frames,
    )
    loss = partial(vicreg_loss_3d,
                sim_coeff=sim_coeff,
                std_coeff=std_coeff,
                cov_coeff=cov_coeff,
                # Keep feature scaling confined to the redundancy penalty.
                zscore_for_cov=zscore_for_cov,
                n_chunks=5)
    predictor = ConvPredictor(dims=list(reversed(encoder.dims))[:2])
    
    return encoder, predictor, loss

def vicreg_loss_3d(
    x, y, sim_coeff, std_coeff, cov_coeff, n_chunks=10,
    num_groups=1,
    fp32_stats=False,
    zscore_for_cov=False,
    adaptive_cov_scale=False
):
    """
    x,y: (B, C, T, H, W)
    """

    # Flatten to (N, C) where N = B*T*H*W
    x = rearrange(x, 'b c t h w -> (b t h w) c')
    y = rearrange(y, 'b c t h w -> (b t h w) c')

    N = x.shape[0]

    # Shuffle rows to decorrelate neighborhoods, then chunk
    shuffle_idx = torch.randperm(N, device=x.device)
    x_shuffled = x[shuffle_idx]
    y_shuffled = y[shuffle_idx]

    # Ensure chunks are valid (keep chunks >=1 and not smaller than ~C_group*8)
    n_chunks = max(1, int(n_chunks))
    x_chunks = x_shuffled.chunk(n_chunks, dim=0)
    y_chunks = y_shuffled.chunk(n_chunks, dim=0)

    # Return mean over chunks
    losses = defaultdict(list)
    for x_chunk, y_chunk in zip(x_chunks, y_chunks):
        out = vicreg_loss(
            x_chunk, y_chunk, sim_coeff, std_coeff, cov_coeff,
            num_groups=num_groups, fp32_stats=fp32_stats,
            zscore_for_cov=zscore_for_cov, adaptive_cov_scale=adaptive_cov_scale
        )
        (loss, repr_loss, std_loss, cov_loss,
         std_loss_x, std_loss_y, cov_loss_x, cov_loss_y) = out

        losses['loss'].append(loss)
        losses['repr_loss'].append(repr_loss)
        losses['std_loss'].append(std_loss)
        losses['cov_loss'].append(cov_loss)
        losses['std_loss_x'].append(std_loss_x)
        losses['std_loss_y'].append(std_loss_y)
        losses['cov_loss_x'].append(cov_loss_x)
        losses['cov_loss_y'].append(cov_loss_y)

    return {k: torch.stack(v).mean() for k, v in losses.items()}


def vicreg_loss(
    x, y, sim_coeff, std_coeff, cov_coeff,
    num_groups=8, fp32_stats=True, zscore_for_cov=False, adaptive_cov_scale=False
):
    """
    x, y: (N, C)
    Group-wise covariance penalty for stability when N << C.
    """
    N, C = x.shape
    assert C % num_groups == 0, f"C={C} must be divisible by num_groups={num_groups}"
    Cg = C // num_groups

    def off_diagonal(m):
        n, m_ = m.shape
        assert n == m_
        return m.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()

    # ---- representation loss (keep in original dtype) ----
    repr_loss = F.mse_loss(x, y)

    # For stats, optionally upcast to fp32 for stability
    xs = x.float() if fp32_stats else x
    ys = y.float() if fp32_stats else y

    # Center
    xs = xs - xs.mean(dim=0)
    ys = ys - ys.mean(dim=0)

    # ---- variance (same as your impl) ----
    std_x = torch.sqrt(xs.var(dim=0, unbiased=False) + 1e-4)
    std_y = torch.sqrt(ys.var(dim=0, unbiased=False) + 1e-4)
    std_loss_x = torch.mean(F.relu(1.0 - std_x)) / 2.0
    std_loss_y = torch.mean(F.relu(1.0 - std_y)) / 2.0
    std_loss = std_loss_x + std_loss_y

    # ---- (optional) z-score before covariance so cov ~ correlations ----
    if zscore_for_cov:
        sx = std_x.detach().clamp_min(1e-3)
        sy = std_y.detach().clamp_min(1e-3)
        xs = xs / sx
        ys = ys / sy

    # ---- group-wise covariance ----
    cov_loss_x = xs.new_tensor(0.0)
    cov_loss_y = ys.new_tensor(0.0)

    # Optional: adapt cov weight when N is small relative to Cg
    # scale ~ 1 when N >= 8*Cg, smaller otherwise
    if adaptive_cov_scale:
        scale = min(1.0, float(N) / float(8 * Cg))
    else:
        scale = 1.0

    for g in range(num_groups):
        xg = xs[:, g*Cg:(g+1)*Cg]
        yg = ys[:, g*Cg:(g+1)*Cg]

        # covariance within group (unbiased=False to match above var)
        cov_xg = (xg.T @ xg) / max(1, (N - 1))
        cov_yg = (yg.T @ yg) / max(1, (N - 1))

        cov_loss_x = cov_loss_x + off_diagonal(cov_xg).pow_(2).sum().div(Cg)
        cov_loss_y = cov_loss_y + off_diagonal(cov_yg).pow_(2).sum().div(Cg)

    cov_loss_x = cov_loss_x / num_groups
    cov_loss_y = cov_loss_y / num_groups
    cov_loss = scale * (cov_loss_x + cov_loss_y)

    total_loss = (
        sim_coeff * repr_loss
        + std_coeff * std_loss
        + cov_coeff * cov_loss
    )

    return total_loss, repr_loss, std_loss, cov_loss, std_loss_x, std_loss_y, cov_loss_x, cov_loss_y

# randall's method: match distribution of embeddings to isotropic Gaussian
class BCS(torch.nn.Module):
    def __init__(self, num_slices=1024):
        super().__init__()
        self.num_slices = num_slices
        self.step = 0

    @staticmethod
    def epps_pulley(x):
        def all_reduce(x, op):
            if dist.is_available() and dist.is_initialized():
                op = dist.nn.ReduceOp.__dict__[op]
                dist.nn.all_reduce(x, op=op)
                return x
            else:
                return x

        # integration points
        t = torch.linspace(-4, 4, 17, device=x.device)
        # theoretical CF for N(0, 1)
        exp_f = torch.exp(-0.5 * t**2)
        # ECF
        x_t = x.unsqueeze(2) * t  # (N, M, T)
        ecf = (1j * x_t).exp().mean(0)
        ecf = all_reduce(ecf, op="AVG")
        # weighted L2 distance
        err = exp_f * (ecf - exp_f).abs() ** 2
        T = torch.trapz(err, t, dim=1)
        return T

    def forward(self, x, y):
        views = torch.cat([x.unsqueeze(0), y.unsqueeze(0)], dim=0)
        with torch.no_grad():
            dev = views.device
            g = torch.Generator(device=dev)
            g.manual_seed(self.step)
            proj_shape = (views.size(2), self.num_slices)
            A = torch.randn(proj_shape, device=dev, generator=g)
            A /= A.norm(p=2, dim=0)
        views_A = views @ A
        self.step += 1
        return sum(self.epps_pulley(v).mean() for v in views_A) / len(views)

def vicreg_loss_bcs(x, y, sim_coeff, bcs_coeff, num_slices=1024, bcs=None):
    # A fresh BCS starts its step counter at 0 on every call, so every call reuses the
    # same random directions. Pass one persistent BCS instance to resample them each call.
    if bcs is None:
        bcs = BCS(num_slices=num_slices)

    # Flatten to (N, C) where N = B*T*H*W
    x = rearrange(x, 'b c t h w -> b (t h w c)')
    y = rearrange(y, 'b c t h w -> b (t h w c)')

    sim_loss = F.mse_loss(x, y)
    bcs_loss = bcs(x, y)

    loss_dict = {
        'loss': sim_coeff * sim_loss + bcs_coeff * bcs_loss,
        'sim_loss': sim_loss,
        'bcs_loss': bcs_loss,
    }
    return loss_dict

def _scale_gradient(value, scale):
    """Return the same value with its gradient multiplied by scale."""
    return value.detach() + scale * (value - value.detach())


class ClipVarianceCorrelation:
    """VICReg-style variance and correlation penalties on per-clip embeddings.

    The token-level VICReg terms pool statistics over every spatial position of every
    clip, so within-clip variation can satisfy them even when clips look alike. This
    term averages each embedding over (t, h, w) first, so only differences between
    clips count. A micro-batch holds few clips (8 by default), so the statistics also
    use a queue of detached per-clip embeddings from the preceding micro-batches.
    With gradient accumulation those were computed with the same weights until the
    next optimizer step, so the queue mainly recovers the effective batch.

    Only the fresh rows carry gradient, so with 8 fresh rows among 256 a term weighs
    8/256 of its coefficient once the accumulated micro-batch losses are averaged.
    full_gradient=True multiplies the gradient (not the value) by rows / fresh rows, so the
    accumulated gradient equals that of the full statistic at the stated coefficient.

    By default the correlation term divides by a detached standard deviation. Its value is
    then a correlation, but its gradient is that of a covariance penalty, which shrinking
    the features lowers: on clip-level features that pull is a few hundred times the
    variance term's push at coefficients 2 and 40. corr_through_std=True lets the gradient
    see the normaliser, so the term no longer acts on the feature scale.
    """

    def __init__(self, queue_size=248, gamma=1.0, full_gradient=False, corr_through_std=False):
        self.queue_size = int(queue_size)
        self.gamma = float(gamma)
        self.full_gradient = bool(full_gradient)
        self.corr_through_std = bool(corr_through_std)
        self.queues = {}

    def _penalties(self, z, key):
        # z: (B, C) per-clip embeddings that carry gradients.
        queue = self.queues.get(key)
        use_queue = torch.is_grad_enabled() and queue is not None and self.queue_size > 0
        stats_rows = torch.cat([z.float(), queue]) if use_queue else z.float()

        centered = stats_rows - stats_rows.mean(dim=0)
        std = torch.sqrt(centered.var(dim=0, unbiased=False) + 1e-4)
        std_loss = F.relu(self.gamma - std).mean() / 2.0

        if self.corr_through_std:
            # Clip-level variances are about 1e-5 to 1e-3, so the 1e-4 floor above would let
            # shrinking lower the term; this floor is far below them.
            scaled = centered / torch.sqrt(centered.var(dim=0, unbiased=False) + 1e-8)
        else:
            # A correlation in value only: the detached normaliser hides it from the gradient.
            scaled = centered / std.detach().clamp_min(1e-3)
        n, c = scaled.shape
        corr = (scaled.T @ scaled) / max(1, n - 1)
        off_diagonal = corr - torch.diag_embed(torch.diagonal(corr))
        corr_loss = off_diagonal.pow(2).sum() / c

        if self.full_gradient and use_queue:
            scale = stats_rows.shape[0] / z.shape[0]
            std_loss = _scale_gradient(std_loss, scale)
            corr_loss = _scale_gradient(corr_loss, scale)

        # Only training batches enter the queue; validation calls leave it untouched.
        if torch.is_grad_enabled() and self.queue_size > 0:
            fresh = z.detach().float()
            queue = fresh if queue is None else torch.cat([fresh, queue])
            self.queues[key] = queue[:self.queue_size]
        return std_loss, corr_loss

    def __call__(self, x, y):
        # x, y: (B, C, T, H, W) predictions and target embeddings.
        std_x, corr_x = self._penalties(x.mean(dim=(2, 3, 4)), "x")
        std_y, corr_y = self._penalties(y.mean(dim=(2, 3, 4)), "y")
        return std_x + std_y, corr_x + corr_y

    def single(self, z, key="context"):
        # z: (B, C, T, H, W) embeddings of one view; same per-view weight as in __call__.
        return self._penalties(z.mean(dim=(2, 3, 4)), key)


def loss_with_clip_terms(x, y, base_loss_fn, clip_terms, clip_std_coeff, clip_cov_coeff,
                         clip_sim_coeff=0.0, context=None):
    """Add per-clip variance and correlation penalties to any JEPA loss returning a dict.

    context: if given, the penalties act on this one embedding (the online encoder's output
    for the context frames) instead of on the prediction and the target. Use it with an EMA
    target, whose embeddings carry no gradient.
    clip_sim_coeff: weight of a clip-level prediction error, the MSE between the prediction
    and the target after each is averaged over (t, h, w).
    """
    losses = dict(base_loss_fn(x, y))
    if context is not None:
        clip_std_loss, clip_corr_loss = clip_terms.single(context)
    else:
        clip_std_loss, clip_corr_loss = clip_terms(x, y)
    losses["loss"] = losses["loss"] + clip_std_coeff * clip_std_loss + clip_cov_coeff * clip_corr_loss
    losses["clip_std_loss"] = clip_std_loss
    losses["clip_corr_loss"] = clip_corr_loss
    if clip_sim_coeff:
        clip_sim_loss = F.mse_loss(x.mean(dim=(2, 3, 4)).float(), y.mean(dim=(2, 3, 4)).float())
        losses["loss"] = losses["loss"] + clip_sim_coeff * clip_sim_loss
        losses["clip_sim_loss"] = clip_sim_loss
    return losses


def sigreg_token_loss(x, y, sim_coeff, bcs_coeff, num_slices=256, generator_state=None):
    """SIGReg applied to token embeddings instead of flattened clips.

    vicreg_loss_bcs flattens each clip into one 25,088-dim vector, so a micro-batch gives the
    test 8 samples in 25,088 dimensions. Here every spatio-temporal position is a sample:
    (B*T*H*W, C) = (1568, 128) tokens per micro-batch, projected on fresh random directions
    every call and compared with N(0, 1) by the same Epps-Pulley statistic as BCS.
    generator_state is a one-element list holding the call counter (the direction seed).
    """
    tokens_x = rearrange(x, 'b c t h w -> (b t h w) c').float()
    tokens_y = rearrange(y, 'b c t h w -> (b t h w) c').float()
    sim_loss = F.mse_loss(x, y)

    with torch.no_grad():
        g = torch.Generator(device=tokens_x.device)
        step = 0
        if generator_state is not None:
            step = generator_state[0]
            generator_state[0] += 1
        g.manual_seed(step)
        directions = torch.randn(tokens_x.shape[1], num_slices, device=tokens_x.device, generator=g)
        directions /= directions.norm(p=2, dim=0)
        t = torch.linspace(-4, 4, 17, device=tokens_x.device)
        gaussian_cf = torch.exp(-0.5 * t**2)

    def epps_pulley(tokens):
        projected = (tokens @ directions).unsqueeze(2) * t  # (N, slices, points)
        # Real and imaginary parts of the empirical characteristic function.
        real = torch.cos(projected).mean(0)
        imag = torch.sin(projected).mean(0)
        err = gaussian_cf * ((real - gaussian_cf) ** 2 + imag ** 2)
        return torch.trapz(err, t, dim=1).mean()

    bcs_loss = (epps_pulley(tokens_x) + epps_pulley(tokens_y)) / 2
    return {
        'loss': sim_coeff * sim_loss + bcs_coeff * bcs_loss,
        'sim_loss': sim_loss,
        'bcs_loss': bcs_loss,
    }


def cross_correlation_loss(x, y, offdiag_coeff=0.005, eps=1e-5):
    """Barlow Twins-style loss between predicted and target token embeddings.

    Each feature is standardized over the tokens of the micro-batch, then the cross-correlation
    matrix between prediction and target is pushed to the identity. The diagonal term is a
    scale-free prediction error (the MSE between standardized features equals 2 - 2 * C_ii);
    the off-diagonal term decorrelates features. sim_loss is the raw MSE, logged for reference.
    """
    tokens_x = rearrange(x, 'b c t h w -> (b t h w) c').float()
    tokens_y = rearrange(y, 'b c t h w -> (b t h w) c').float()
    n, c = tokens_x.shape
    zx = (tokens_x - tokens_x.mean(0)) / (tokens_x.std(0, unbiased=False) + eps)
    zy = (tokens_y - tokens_y.mean(0)) / (tokens_y.std(0, unbiased=False) + eps)
    corr = zx.T @ zy / n
    diagonal = torch.diagonal(corr)
    on_diag = (1 - diagonal).pow(2).sum()
    off_diag = (corr - torch.diag_embed(diagonal)).pow(2).sum()
    return {
        'loss': on_diag + offdiag_coeff * off_diag,
        'on_diag_loss': on_diag,
        'off_diag_loss': off_diag,
        'sim_loss': F.mse_loss(x, y).detach(),
    }


class ClipCodingRate:
    """Total coding rate of per-clip embeddings: R = 1/2 logdet(I + C / eps^2 * Cov).

    Embeddings are averaged over (t, h, w) as in ClipVarianceCorrelation, with the same queue
    of detached per-clip embeddings from preceding micro-batches. Maximizing R spreads variance
    over all directions; its gradient on an eigenvalue l is about 1/l, so the weakest
    directions are pushed hardest. R is divided by C so the term is a per-dimension average.
    full_gradient works as in ClipVarianceCorrelation.
    """

    def __init__(self, queue_size=248, eps_sq=0.5, full_gradient=False):
        self.queue_size = int(queue_size)
        self.eps_sq = float(eps_sq)
        self.full_gradient = bool(full_gradient)
        self.queues = {}

    def _rate(self, z, key):
        queue = self.queues.get(key)
        use_queue = torch.is_grad_enabled() and queue is not None and self.queue_size > 0
        rows = torch.cat([z.float(), queue]) if use_queue else z.float()
        n, c = rows.shape
        centered = rows - rows.mean(dim=0)
        cov = centered.T @ centered / max(1, n - 1)
        identity = torch.eye(c, device=rows.device)
        rate = 0.5 * torch.logdet(identity + (c / self.eps_sq) * cov) / c
        if self.full_gradient and use_queue:
            rate = _scale_gradient(rate, n / z.shape[0])
        if torch.is_grad_enabled() and self.queue_size > 0:
            fresh = z.detach().float()
            queue = fresh if queue is None else torch.cat([fresh, queue])
            self.queues[key] = queue[:self.queue_size]
        return rate

    def __call__(self, x, y):
        return self._rate(x.mean(dim=(2, 3, 4)), "x") + self._rate(y.mean(dim=(2, 3, 4)), "y")


def loss_with_coding_rate(x, y, base_loss_fn, coding_rate, coding_rate_coeff, context=None):
    """Subtract a per-clip coding-rate bonus from any JEPA loss returning a dict."""
    losses = dict(base_loss_fn(x, y) if context is None else base_loss_fn(x, y, context=context))
    rate = coding_rate(x, y)
    losses["loss"] = losses["loss"] - coding_rate_coeff * rate
    losses["coding_rate"] = rate
    return losses


def get_decoder(dims):
    return ConvDecoder(dims=dims)

def get_autoencoder(dims, in_chans=2):
    encoder = ConvEncoder(dims=dims, in_chans=in_chans)
    decoder = ConvDecoder(dims=list(reversed(dims)), out_chans=in_chans)
    return encoder, decoder