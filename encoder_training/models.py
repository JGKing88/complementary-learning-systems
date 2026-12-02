"""Grid cell encoder architectures: MLP and CNN.

Both produce L2-normalized embeddings on the unit sphere.
Input: flattened grid one-hot vectors (B, sum(l^2 for l in lambdas)).
Output: (B, out_dim), unit-norm.
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import EncoderModelConfig


class GridEncoder(nn.Module):
    """MLP encoder for flattened grid one-hot codes."""

    def __init__(self, lambdas: list[int], hidden_dim: int = 512,
                 num_hidden_layers: int = 2, out_dim: int = 128,
                 nonlinearity: str = "gelu", output_nonlinearity: str = "tanh",
                 gain: float = 1.0, in_dim: int | None = None,
                 sparse_active: float = 0.1, output_center: bool = False):
        super().__init__()
        if in_dim is None:
            in_dim = sum(l * l for l in lambdas)
        self.out_dim = out_dim
        self.output_nonlinearity = output_nonlinearity
        self.gain = gain
        # relu_sparse: standardise the out_dim pre-activations of each input to mean 0 and
        # sd 1, subtract the standard-normal quantile that leaves `sparse_active` above it
        # (1.2816 for 0.1), rectify. A fixed share of units fires at every input whatever
        # the weights do, as in the sparse ideal code (hopfield_probe ideal_encoder active=).
        from statistics import NormalDist
        self.sparse_active = float(sparse_active)
        self.sparse_thresh = NormalDist().inv_cdf(1.0 - self.sparse_active)
        # relu_rank: the forward value of each code is fixed up to a permutation of units.
        # The unit with the k-th largest pre-activation takes the k-th value of the sparse
        # ideal's profile relu(Phi^-1(1 - (k - 1/2) / out_dim) - thresh), unit norm, so exactly
        # the top sparse_active share fire with the ideal's graded values and no unit can
        # dominate. Sorting has no gradient, so the backward pass is relu_sparse's
        # (straight-through: z = soft + (hard - soft).detach()).
        nd = NormalDist()
        prof = [max(nd.inv_cdf(1.0 - (k + 0.5) / out_dim) - self.sparse_thresh, 0.0) for k in range(out_dim)]
        prof = torch.tensor(prof, dtype=torch.float32)
        self.register_buffer("rank_profile", prof / prof.norm(), persistent=False)
        # output_center (relu_sparse / relu_rank / relu_rank_homeo): subtract each code's mean
        # across units before the final unit norm. For the rank forms that mean is one constant,
        # the profile's, so this is the uniform inhibition of ideal_threshold
        # (y = (u - theta)_+ - m_theta): the cosine of two codes becomes their Pearson
        # correlation and its far value is ~0 without disjoint supports.
        self.output_center = bool(output_center)
        prof_c = prof - prof.mean()
        self.register_buffer("rank_profile_c", prof_c / prof_c.norm(), persistent=False)
        # relu_rank_homeo: relu_rank with a per-unit threshold offset set by a homeostatic rule,
        # not by gradient. After each training forward pass every unit's offset moves by
        # homeo_eta * (its share of the batch's codes it is active in - sparse_active), so each
        # unit fires in about sparse_active of all inputs, not only each input having that
        # share of active units. Saved with the weights; frozen in eval mode.
        # signed_rank_homeo: the same with signs kept, the control for sparsity without
        # non-negativity. The top sparse_active share of units by |pre-activation| are non-zero,
        # each taking the profile sign(g) relu(|g| - Phi^-1(1 - sparse_active / 2)) by rank of |z|.
        # w69 used eta 0.01 from the first step and stalled at 10% active: early codes barely
        # depend on position, so fast thresholds decided the winners and the codes flickered.
        # Since w70 the rule is slow and starts after homeo_warmup training forward passes.
        self.homeo_eta = 1e-3
        self.homeo_warmup = 10000
        self._homeo_calls = 0
        if "homeo" in output_nonlinearity:     # registered only here, so older checkpoints load
            self.register_buffer("homeo_bias", torch.zeros(out_dim))
        else:
            self.homeo_bias = None
        self.signed_thresh = nd.inv_cdf(1.0 - self.sparse_active / 2)
        sprof = [max(nd.inv_cdf(1.0 - (k + 0.5) / (2 * out_dim)) - self.signed_thresh, 0.0) for k in range(out_dim)]
        sprof = torch.tensor(sprof, dtype=torch.float32)
        self.register_buffer("signed_profile", sprof / sprof.norm(), persistent=False)

        act = {"relu": nn.ReLU, "gelu": nn.GELU, "tanh": nn.Tanh}.get(
            nonlinearity.lower(), nn.GELU)

        layers: list[nn.Module] = [nn.Linear(in_dim, hidden_dim), act()]
        for _ in range(num_hidden_layers - 1):
            layers += [nn.Linear(hidden_dim, hidden_dim), act()]
        layers.append(nn.Linear(hidden_dim, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, gain: float | None = None) -> torch.Tensor:
        squeeze_time = x.dim() == 3
        if squeeze_time:
            B, T, D = x.shape
            x = x.reshape(B * T, D)

        z = self.net(x)
        g = gain if gain is not None else self.gain
        if self.output_nonlinearity == "tanh":
            z = torch.tanh(g * z)
        elif self.output_nonlinearity == "sigmoid":
            z = torch.sigmoid(g * z)
        elif self.output_nonlinearity == "relu":
            # No gain: relu commutes with a positive scale and the L2
            # normalisation below removes it, so gain would do nothing.
            z = F.relu(z)
        elif self.output_nonlinearity == "signed_rank_homeo":
            z = (z - z.mean(-1, keepdim=True)) / z.std(-1, keepdim=True, unbiased=False).clamp_min(1e-6)
            sgn, mag = torch.sign(z), z.abs() - self.homeo_bias
            soft = F.normalize(sgn * F.relu(mag - self.signed_thresh), p=2, dim=-1)
            order = mag.argsort(dim=-1, descending=True)
            hard = torch.zeros_like(z).scatter_(
                -1, order, self.signed_profile.to(z.dtype).expand_as(z).contiguous()) * sgn
            if self.training:
                self._homeo_calls += 1
                if self._homeo_calls > self.homeo_warmup:
                    with torch.no_grad():
                        rate = (hard != 0).float().mean(0)
                        self.homeo_bias += self.homeo_eta * (rate - self.sparse_active)
            z = soft + (hard - soft).detach()
        elif self.output_nonlinearity in ("relu_sparse", "relu_rank", "relu_rank_homeo"):
            # No gain either: the standardisation removes any scale.
            z = (z - z.mean(-1, keepdim=True)) / z.std(-1, keepdim=True, unbiased=False).clamp_min(1e-6)
            if self.output_nonlinearity == "relu_rank_homeo":
                z = z - self.homeo_bias
            soft = F.relu(z - self.sparse_thresh)
            if self.output_center:
                soft = soft - soft.mean(-1, keepdim=True)
            soft = F.normalize(soft, p=2, dim=-1)
            if self.output_nonlinearity == "relu_sparse":
                z = soft
            else:
                order = z.argsort(dim=-1, descending=True)
                prof = self.rank_profile_c if self.output_center else self.rank_profile
                hard = torch.zeros_like(z).scatter_(
                    -1, order, prof.to(z.dtype).expand_as(z).contiguous())
                if self.output_nonlinearity == "relu_rank_homeo" and self.training:
                    self._homeo_calls += 1
                    if self._homeo_calls > self.homeo_warmup:
                        with torch.no_grad():
                            floor = prof.min().to(hard.dtype)
                            rate = (hard > floor).float().mean(0)
                            self.homeo_bias += self.homeo_eta * (rate - self.sparse_active)
                z = soft + (hard - soft).detach()
        z = F.normalize(z, p=2, dim=-1)

        if squeeze_time:
            z = z.reshape(B, T, -1)
        return z


class GridEncoderCNN(nn.Module):
    """CNN encoder that reshapes flat grid codes into 2D per-module channels."""

    def __init__(self, lambdas: list[int], hidden_channels: int = 128,
                 num_conv_layers: int = 3, kernel_size: int = 3,
                 num_hidden_layers: int = 1, hidden_dim: int = 128,
                 out_dim: int = 128, nonlinearity: str = "gelu",
                 output_nonlinearity: str = "tanh", gain: float = 1.0):
        super().__init__()
        self.lambdas = lambdas
        self.out_dim = out_dim
        self.output_nonlinearity = output_nonlinearity
        self.gain = gain
        self.num_modules = len(lambdas)
        self.max_lambda = max(lambdas)

        # Precompute module slicing ranges
        self.module_ranges: list[tuple[int, int, int]] = []
        start = 0
        for l in lambdas:
            end = start + l * l
            self.module_ranges.append((start, end, l))
            start = end

        act_fn = {"relu": nn.ReLU, "gelu": nn.GELU, "tanh": nn.Tanh}.get(
            nonlinearity.lower(), nn.GELU)

        # Conv stack
        conv_layers: list[nn.Module] = []
        in_ch = self.num_modules
        for _ in range(num_conv_layers):
            conv_layers += [nn.Conv2d(in_ch, hidden_channels,
                                      kernel_size=kernel_size,
                                      padding=kernel_size // 2),
                            act_fn()]
            in_ch = hidden_channels
        self.convs = nn.Sequential(*conv_layers)
        self.pool = nn.AdaptiveAvgPool2d((4, 4))

        # MLP head
        mlp: list[nn.Module] = []
        if num_hidden_layers == 0:
            mlp.append(nn.Linear(hidden_channels * 16, out_dim))
        else:
            mlp += [nn.Linear(hidden_channels * 16, hidden_dim), act_fn()]
            for _ in range(num_hidden_layers - 1):
                mlp += [nn.Linear(hidden_dim, hidden_dim), act_fn()]
            mlp.append(nn.Linear(hidden_dim, out_dim))
        self.mlp = nn.Sequential(*mlp)

    def reshape_to_2d(self, x: torch.Tensor) -> torch.Tensor:
        """(B, sum(l^2)) -> (B, num_modules, max_l, max_l), zero-padded."""
        B = x.shape[0]
        out = x.new_zeros(B, self.num_modules, self.max_lambda, self.max_lambda)
        for m_idx, (start, end, l) in enumerate(self.module_ranges):
            pad = self.max_lambda - l
            top = pad // 2
            left = pad // 2
            out[:, m_idx, top:top + l, left:left + l] = x[:, start:end].view(B, l, l)
        return out

    def forward(self, x: torch.Tensor, gain: Optional[float] = None) -> torch.Tensor:
        squeeze_time = x.dim() == 3
        if squeeze_time:
            B, T, D = x.shape
            x = x.reshape(B * T, D)

        features = self.pool(self.convs(self.reshape_to_2d(x))).flatten(1)
        z = self.mlp(features)

        g = gain if gain is not None else self.gain
        if self.output_nonlinearity == "tanh":
            z = torch.tanh(g * z)
        elif self.output_nonlinearity == "sigmoid":
            z = torch.sigmoid(g * z)
        elif self.output_nonlinearity == "relu":
            # No gain: relu commutes with a positive scale and the L2
            # normalisation below removes it, so gain would do nothing.
            z = F.relu(z)
        z = F.normalize(z, p=2, dim=-1)

        if squeeze_time:
            z = z.reshape(B, T, -1)
        return z


class SigmaPiNet(nn.Module):
    """Grid code to ``out_dim`` pre-activations through products across modules.

    Hidden unit k is ``prod_m (a_km . g_m + b_km)``, where ``g_m`` is module m's block of the
    grid code (lambda_m^2 numbers). Each factor is an arbitrary function of that module's phase
    (any harmonic costs the same), and a product of one harmonic per module is one plane wave of
    the arena, so the ideal code's waves are in reach: this is the grid wave network's L1 x L2
    with learnable weights (docs/EXPERIMENTS_IDEAL_ENCODER.md section 20, section 27 option a).
    Every function it makes repeats with the grid code (period 1716), so non-integer
    frequencies, which seamed IdealNet (section 13), cannot arise. A linear layer mixes the
    ``hidden`` products into ``out_dim`` units.

    Init: each factor has unit variance over positions (weights scaled by the module block's
    norm), with a bias of 1 so that early products are not vanishingly small.

    ``complex_units``: each factor is complex (two real readouts) and the product is complex, so
    one hidden unit can be exactly one plane wave exp(i (t1 + t2 + t3)); its real and imaginary
    parts both go to the mix. A real unit needs four products for one cosine, so 512 waves take
    4096 real units but 512 complex ones.
    """

    def __init__(self, lambdas: list[int], hidden: int, out_dim: int, complex_units: bool = False):
        super().__init__()
        self.sizes = [int(l) * int(l) for l in lambdas]
        self.complex_units = bool(complex_units)
        width = 2 * hidden if self.complex_units else hidden
        self.factors = nn.ModuleList(nn.Linear(n, width) for n in self.sizes)
        for lin in self.factors:
            nn.init.normal_(lin.weight, std=1.0)
            nn.init.ones_(lin.bias)
            if self.complex_units:
                with torch.no_grad():
                    lin.bias[hidden:] = 0.0          # factor starts near 1 + 0i
        self.mix = nn.Linear(width, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        re = im = None
        for lin, g in zip(self.factors, torch.split(x, self.sizes, dim=-1)):
            # Each module block is scaled to unit norm, so a_km . g_m has the init's unit
            # variance whatever the bump width.
            f = lin(g / g.norm(dim=-1, keepdim=True).clamp_min(1e-8))
            if not self.complex_units:
                re = f if re is None else re * f
                continue
            fr, fi = f.chunk(2, dim=-1)
            if re is None:
                re, im = fr, fi
            else:
                re, im = re * fr - im * fi, re * fi + im * fr
        return self.mix(re if im is None else torch.cat([re, im], dim=-1))


def create_encoder(cfg: EncoderModelConfig, device: str | None = None) -> GridEncoder | GridEncoderCNN:
    """Factory: build encoder from config."""
    if cfg.encoder_type == "mlp":
        enc = GridEncoder(
            lambdas=cfg.lambdas, hidden_dim=cfg.hidden_dim,
            num_hidden_layers=cfg.num_hidden_layers, out_dim=cfg.out_dim,
            nonlinearity=cfg.nonlinearity, output_nonlinearity=cfg.output_nonlinearity,
            gain=cfg.gain, sparse_active=getattr(cfg, "sparse_active", 0.1),
            output_center=getattr(cfg, "output_center", False),
        )
    elif cfg.encoder_type in ("sigma_pi", "sigma_pi_complex"):
        # Per-module linear readouts multiplied across modules, then a linear mix to out_dim
        # (SigmaPiNet). Output forms as for "mlp".
        enc = GridEncoder(
            lambdas=cfg.lambdas, hidden_dim=cfg.hidden_dim, num_hidden_layers=1,
            out_dim=cfg.out_dim, nonlinearity=cfg.nonlinearity,
            output_nonlinearity=cfg.output_nonlinearity, gain=cfg.gain,
            sparse_active=getattr(cfg, "sparse_active", 0.1),
            output_center=getattr(cfg, "output_center", False),
        )
        enc.net = SigmaPiNet(cfg.lambdas, cfg.hidden_dim, cfg.out_dim,
                             complex_units=cfg.encoder_type == "sigma_pi_complex")
    elif cfg.encoder_type == "cnn":
        enc = GridEncoderCNN(
            lambdas=cfg.lambdas, hidden_channels=cfg.hidden_channels,
            num_conv_layers=cfg.num_conv_layers, kernel_size=cfg.kernel_size,
            num_hidden_layers=cfg.num_hidden_layers, hidden_dim=cfg.hidden_dim,
            out_dim=cfg.out_dim, nonlinearity=cfg.nonlinearity,
            output_nonlinearity=cfg.output_nonlinearity, gain=cfg.gain,
        )
    elif cfg.encoder_type == "equivariant":
        # §8.1. Exactly translation-equivariant by construction, so
        # cos(z(x), z(y)) depends only on the offset and r_min == r_median.
        # out_dim/hidden_dim/gain are ignored: the character table determines
        # the output size, and any pointwise nonlinearity would break the
        # equivariance (tanh does not commute with a rotation of the
        # (Re, Im) pair a character contributes).
        from encoder_training.equivariant import EquivariantCharacterEncoder
        enc = EquivariantCharacterEncoder(
            lambdas=cfg.lambdas, p_max=cfg.char_p_max, m_max=cfg.char_m_max,
        )
    elif cfg.encoder_type == "ideal_net":
        # The ideal encoder as a network with a trainable integer layer
        # (analysis/hopfield_probe/ideal_net.py). Layers 1-2 are fixed.
        from analysis.hopfield_probe.ideal_net import IdealNet

        class _IdealNetEncoder(IdealNet):
            def forward(self, x, gain=None):          # gain does not apply
                return super().forward(x).float()

        enc = _IdealNetEncoder(r=cfg.ideal_r, n_freq=cfg.ideal_n_freq,
                               seed=cfg.ideal_seed, lambdas=cfg.lambdas,
                               trainable_harmonics=True, init=cfg.ideal_init)
    elif cfg.encoder_type == "ideal_threshold":
        # The ideal code, a fixed rotation, a threshold, mean rate removed.
        from analysis.hopfield_probe.ideal_threshold import from_config
        enc = from_config(cfg)
    else:
        raise ValueError(f"Unknown encoder_type: {cfg.encoder_type}")
    if device is not None:
        enc = enc.to(device)
    return enc
