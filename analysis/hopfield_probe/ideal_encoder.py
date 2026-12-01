"""An analytic "ideal" encoder: 2D random Fourier features, read off the grid code.

Target: a code whose similarity is a Gaussian kernel of scaffold displacement,

    <z(p), z(q)>  ~=  k(p - q) = exp(-|p - q|^2 / 2 r^2)      on the Npos^2 torus,

at D = 1024 and exactly unit norm. Random Fourier features give it: draw
``n_freq`` integer frequency vectors ``n = (n_x, n_y)`` with each component
``round(Normal(0, sigma))``, ``sigma = Npos / (2 pi r)`` (so ``omega = 2 pi n /
Npos`` has sd ``1/r``), reduced to ``(-Npos/2, Npos/2]``, and emit

    z(p) = n_freq^-1/2 [cos(omega_i . p), sin(omega_i . p)]_{i=1..n_freq}

Every row has norm exactly 1, and ``z(p).z(q) = mean_i cos(omega_i . (p - q))``,
whose expectation over the draw is ``k`` and whose far-field spread is
``1/sqrt(2 n_freq) = 1/sqrt(D)``.

It is computed FROM THE GRID CODE, not from (x, y), so it is a drop-in encoder
``(N, sum lambda^2) -> (N, 2 n_freq)`` for the probe harness:

1. per module ``m`` (period ``l``) and axis, decode the phase: marginalise the
   ``l x l`` block over the other axis, then take the circular mean over the
   ``l`` cells, ``phi = 2 pi (p mod l) / l``. The wrapped Gaussian bump
   (``encode.grid_codes``) is symmetric about the integer phase, so this is
   exact, not an estimate; the unsmoothed one-hot code decodes too.
2. By the Chinese remainder theorem, with ``c_m = Npos / l_m`` and harmonics
   ``j_m = n * c_m^{-1} mod l_m`` (for 11, 12, 13: ``j = (6n, -n, 7n)``),
   ``sum_m c_m j_m == n (mod Npos)``, so

       2 pi n p / Npos  ==  sum_m j_m phi_m        (mod 2 pi)

   per axis. The angle for frequency ``(n_x, n_y)`` is the sum over modules
   and both axes.
3. Emit ``cos`` and ``sin`` of it, over ``sqrt(n_freq)``.

``gain`` is carried only because ``run.py`` and ``controls.py`` read
``field.gain`` as the default Hopfield beta. It never touches the code (and
below beta ~ D^1.5 the recall divides beta out anyway -- THEORY Sec 1.3). Set
it to the reference encoder's so the recall regime is the same.

``binary=True`` (spec ``binary=1``) binarises the output, ``z -> sign(z) /
sqrt(D)``: the "saturated encoder" arm, the analogue of running a tanh encoder
at gain 1e6. Each coordinate becomes +-1/sqrt(D), rows stay exactly unit norm.
Its kernel is no longer Gaussian. For one wave, averaging over its phase,
``E sign(cos a) sign(cos(a + d)) = 1 - 2|d|/pi = (2/pi) arcsin(cos d)``, so

    <z_b(p), z_b(p + D)>  ~=  mean_i (2/pi) arcsin(cos(omega_i . D)),

which is linear in |D| near 0 (a cusp) -- the "diffusive" binary profile. It
is close to, but not exactly, the Gaussian-vector arc-sine law ``(2/pi)
arcsin(k(D))`` (the slope at 0 differs by sqrt(2/pi)), and it is translation
invariant only on average over the wave phases. Zeros of cos/sin (which occur
exactly, e.g. ``sin(0)``) are sent to +1 through a 1e-9 tie band, so the module
and ``closed_form`` agree bit-for-bit on the sign. Per-frequency ``weights``
are ignored by the sign (every coordinate gets the same magnitude).

``relu_mix=True`` (spec ``relu_mix=1``) makes the code non-negative: the 1024 units are remixed by
a fixed orthogonal matrix ``Q = H D3 H D2 H D1 / D^1.5`` (``H`` the Sylvester Walsh-Hadamard
matrix, ``D_t`` random signs from ``np.random.default_rng(rot_seed)``, the same rotation as the
tuning viewer's "Ideal, rotated"), rectified and renormalised: ``relu(Q z) / |relu(Q z)|``. Each
unit mixes every wave, so across units ``(Q z)(p)`` and ``(Q z)(q)`` behave like Gaussians with
correlation ``k(p - q)`` and the similarity is the arc-cosine transform
``(sqrt(1 - k^2) + (pi - arccos k) k) / pi = 1/pi + k/2 + k^2/(2 pi) + ...``: a floor of 1/pi plus a
near-Gaussian peak. ``center=True`` (spec ``center=1``, needs ``relu_mix``) then subtracts the
code's mean vector ``mu`` (each unit's mean over 65,536 random scaffold cells) and renormalises.
For the linear probe memory this is the same as keeping the activity non-negative and removing
the mean in the memory (covariance storage ``sum (z - mu)(z - mu)^T``, a cue minus ``mu``, and
readouts against ``z - mu``), up to the final renormalisation. ``center_global=True`` subtracts one
constant, the mean of ``mu`` over units, from every unit instead (uniform inhibition).
``active=f`` raises the threshold to ``t = Phi^-1(1 - f) / sqrt(D)``: every position's ``Q z`` has
mean square exactly ``1/D`` over units and is close to Gaussian, so about a fraction ``f`` of units
are active at each place (``f = 0.5`` is the plain ReLU).

``fast=a, r_fast=rs`` gives the kernel a second, faster scale: the last ``round(a * n_freq)``
frequencies are drawn with sd ``Npos / (2 pi rs)`` (their own stream, so ``fast=0`` is the
original draw). With equal weights a share ``a`` of the code's power sits on the fast waves and
the expected kernel is ``(1 - a) exp(-d^2/2r^2) + a exp(-d^2/2rs^2)``.

``grid_fast=a`` (needs ``relu_mix``) adds a direct input from the grid code before the threshold:
unit u's drive is ``sqrt(1 - a) (Q z)_u + sqrt(a) g_u``, with ``g = W (grid code)`` a fixed random
projection (``grid_seed``), each unit centred and scaled to variance ``1/D`` over 16,384 random
scaffold cells. ``grid_units=f`` instead gives a share ``f`` of the units the grid input alone
(``a = 1``) and leaves the rest untouched: the same fast input split across units instead of
within them.

Layout convention: block row ``i * l + j`` with ``i`` the x phase, ``j`` the y
phase, as ``encode.grid_codes`` builds it.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

import numpy as np
import torch

DEFAULT_LAMBDAS = (11, 12, 13)


def crt_harmonics(n: np.ndarray, lambdas) -> np.ndarray:
    """``(len(lambdas), *n.shape)`` int: ``j_m = n * (Npos/l_m)^{-1} mod l_m``."""
    lambdas = [int(l) for l in lambdas]
    npos = int(np.prod(lambdas))
    n = np.asarray(n, dtype=np.int64)
    out = []
    for l in lambdas:
        c = npos // l
        inv = pow(c % l, -1, l)                # needs pairwise-coprime lambdas
        out.append(np.mod(n * inv, l))
    return np.stack(out, axis=0)


def draw_frequencies(r: float, n_freq: int, seed: int, npos: int,
                     nmin: float = 0.0, fast: float = 0.0, r_fast: float = 2.0) -> np.ndarray:
    """``(n_freq, 2)`` int64 frequency vectors in ``(-npos/2, npos/2]``.

    ``nmin > 0`` removes the slow waves: candidates with ``|n| < nmin`` are rejected and the
    draw continues from the same stream until ``n_freq`` are kept, so the kept set is the
    ``nmin = 0`` set's fast waves plus faster replacements. ``nmin = 0`` is the original draw.
    """
    n_fast = int(round(float(fast) * int(n_freq)))
    if n_fast > 0:
        slow = draw_frequencies(r, int(n_freq) - n_fast, seed, npos, nmin)
        quick = draw_frequencies(r_fast, n_fast, int(seed) + 1000003, npos)
        return np.concatenate([slow, quick])
    sigma = npos / (2.0 * math.pi * float(r))
    rng = np.random.RandomState(int(seed))
    half = npos // 2
    kept, total = [], 0
    while total < int(n_freq):
        n = np.rint(rng.normal(0.0, sigma, size=(int(n_freq), 2))).astype(np.int64)
        # Reduce mod npos into (-half, half] (npos even here; odd works too).
        n = np.mod(n + half - 1, npos) - (half - 1)
        if nmin > 0:
            n = n[np.hypot(n[:, 0], n[:, 1]) >= nmin]
        kept.append(n)
        total += len(n)
    return np.concatenate(kept)[:int(n_freq)]


@dataclass
class IdealModelConfig:
    """Duck-types the ``EncoderModelConfig`` fields the probe harness reads."""
    lambdas: list = field(default_factory=lambda: list(DEFAULT_LAMBDAS))
    out_dim: int = 1024
    encoder_type: str = "ideal_rff"
    output_nonlinearity: str = "none"
    hidden_dim: int = 0
    num_hidden_layers: int = 0
    gain: float = 100.0

    @property
    def in_dim(self) -> int:
        return sum(l * l for l in self.lambdas)


class IdealEncoder(torch.nn.Module):
    """Grid code ``(N, sum l^2)`` -> Gaussian-kernel RFF ``(N, 2 n_freq)``."""

    def __init__(self, r: float, n_freq: int = 512, seed: int = 0,
                 lambdas=DEFAULT_LAMBDAS, gain: float = 100.0,
                 weights: str | np.ndarray | None = None,
                 freqs: str | np.ndarray | None = None,
                 binary: bool = False, symmetric: bool = False,
                 relu_mix: bool = False, center: bool = False, rot_seed: int = 0,
                 center_global: bool = False, active: float = 0.5, nmin: float = 0.0,
                 fast: float = 0.0, r_fast: float = 2.0, grid_fast: float = 0.0,
                 grid_units: float = 0.0, grid_seed: int = 0, grid_fwhm: float = 0.25):
        super().__init__()
        self.binary = bool(binary)
        self.relu_mix = bool(relu_mix)
        self.center = bool(center)
        self.rot_seed = int(rot_seed)
        self.center_global = bool(center_global)
        self.active = float(active)
        self.nmin = float(nmin)
        self.fast = float(fast)
        self.r_fast = float(r_fast)
        self.grid_fast = float(grid_fast)
        self.grid_units = float(grid_units)
        self.grid_seed = int(grid_seed)
        self.grid_fwhm = float(grid_fwhm)
        self.has_grid = bool(self.grid_fast or self.grid_units)
        if self.has_grid and not relu_mix:
            raise ValueError("grid_fast and grid_units need relu_mix=1")
        if self.grid_fast and self.grid_units:
            raise ValueError("grid_fast and grid_units are alternatives")
        if (self.center or self.center_global or self.active != 0.5) and not self.relu_mix:
            raise ValueError("center, center_global and active need relu_mix=1")
        if self.center and self.center_global:
            raise ValueError("center and center_global are alternatives")
        if not 0.0 < self.active < 1.0:
            raise ValueError("active must be a fraction in (0, 1)")
        if self.binary and self.relu_mix:
            raise ValueError("binary and relu_mix are separate arms")
        # symmetric: use the harmonic representative j - l for j > l/2, so each
        # decoded phase is multiplied by |j| <= l/2 instead of up to l - 1. The
        # clean code is identical (the phases are exact multiples of 2 pi / l);
        # phase noise is amplified about half as much. Off by default so older
        # results reproduce.
        self.symmetric = bool(symmetric)
        # Optional per-frequency weights a_i >= 0 (e.g. a least-squares fit for
        # this draw): wave i is scaled by sqrt(a_i / sum a), so z.z' =
        # sum_i a_i cos(omega_i . Delta) / sum a. None = equal weights.
        self.weights_path = weights if isinstance(weights, str) else None
        if weights is None:
            a = np.ones(int(n_freq))
        else:
            a = np.load(weights) if isinstance(weights, str) else np.asarray(weights)
            a = np.clip(np.asarray(a, dtype=np.float64), 0.0, None)
            if a.shape != (int(n_freq),):
                raise ValueError(f"weights shape {a.shape} != ({n_freq},)")
        self.register_buffer("amp", torch.from_numpy(np.sqrt(a / a.sum())))
        self.r = float(r)
        self.n_freq = int(n_freq)
        self.seed = int(seed)
        self.lambdas = [int(l) for l in lambdas]
        self.npos = int(np.prod(self.lambdas))
        self.gain = float(gain)

        # Optional explicit (n_freq, 2) integer frequency list (e.g. a chosen
        # subset of a larger table) in place of the Gaussian draw.
        self.freqs_path = freqs if isinstance(freqs, str) else None
        if freqs is None:
            freqs = draw_frequencies(self.r, self.n_freq, self.seed, self.npos, self.nmin,
                                     self.fast, self.r_fast)
        else:
            freqs = np.load(freqs) if isinstance(freqs, str) else np.asarray(freqs)
            freqs = np.rint(freqs).astype(np.int64)
            if freqs.shape != (self.n_freq, 2):
                raise ValueError(f"freqs shape {freqs.shape} != ({self.n_freq}, 2)")
        jx = crt_harmonics(freqs[:, 0], self.lambdas)       # (M, n_freq)
        jy = crt_harmonics(freqs[:, 1], self.lambdas)
        # Rows ordered (m0 x, m0 y, m1 x, m1 y, ...) to match _phases.
        J = np.empty((2 * len(self.lambdas), self.n_freq), dtype=np.float64)
        J[0::2] = jx
        J[1::2] = jy
        if self.symmetric:
            for row in range(J.shape[0]):
                l = self.lambdas[row // 2]
                J[row] = np.where(J[row] > l / 2, J[row] - l, J[row])
        self.register_buffer("freqs", torch.from_numpy(freqs))
        self.register_buffer("harmonics", torch.from_numpy(J))

        offs, off = [], 0
        for l in self.lambdas:
            offs.append(off)
            off += l * l
        self._offsets = offs
        self.in_dim = off

        if self.relu_mix:
            D = self.out_dim
            signs = np.random.default_rng(self.rot_seed).choice([-1, 1], size=(3, D))
            self.register_buffer("rot", torch.from_numpy(hadamard_rotation(signs)))
            self.register_buffer("mu", torch.zeros(D, dtype=torch.float64))
            from statistics import NormalDist
            self.thresh = NormalDist().inv_cdf(1.0 - self.active) / math.sqrt(D)
            if self.has_grid:
                from .encode import grid_codes
                gr = np.random.default_rng(self.grid_seed + 777)
                W = gr.standard_normal((D, self.in_dim))
                xs, ys = gr.integers(0, self.npos, 16384), gr.integers(0, self.npos, 16384)
                u = grid_codes(self.lambdas, xs, ys, self.grid_fwhm).astype(np.float64) @ W.T
                scale = 1.0 / (u.std(0) * math.sqrt(D))
                if self.grid_units:
                    a = (np.arange(D) < round(self.grid_units * D)).astype(np.float64)
                else:
                    a = np.full(D, self.grid_fast)
                self.register_buffer("grid_w", torch.from_numpy(
                    W * (scale * np.sqrt(a))[:, None]))
                self.register_buffer("grid_b", torch.from_numpy(u.mean(0) * scale * np.sqrt(a)))
                self.register_buffer("slow_amp", torch.from_numpy(np.sqrt(1.0 - a)))
            if self.center or self.center_global:
                # mu = mean of the uncentred code relu(Q z - t)/|.| over random scaffold cells
                saved = (self.center, self.center_global)
                self.center = self.center_global = False
                g = np.random.default_rng(12345)
                xs, ys = g.integers(0, self.npos, 65536), g.integers(0, self.npos, 65536)
                acc = np.zeros(D)
                for i in range(0, len(xs), 8192):
                    acc += self._nonneg(self._waves_np(xs[i:i + 8192], ys[i:i + 8192]),
                                        self._grid_np(xs[i:i + 8192], ys[i:i + 8192])).sum(0)
                mu = acc / len(xs)
                self.mu_unit_spread = float(mu.std() / mu.mean())
                self.mu = torch.from_numpy(np.full(D, mu.mean()) if saved[1] else mu)
                self.center, self.center_global = saved

    @property
    def out_dim(self) -> int:
        return 2 * self.n_freq

    def model_config(self) -> IdealModelConfig:
        return IdealModelConfig(lambdas=list(self.lambdas), out_dim=self.out_dim,
                                gain=self.gain)

    def _phases(self, codes: torch.Tensor) -> torch.Tensor:
        """``(N, 2M)`` float64 phases in radians, ``(m0 x, m0 y, m1 x, ...)``."""
        codes = codes.to(torch.float64)
        cols = []
        for l, off in zip(self.lambdas, self._offsets):
            block = codes[:, off:off + l * l].reshape(-1, l, l)   # [N, i=x, j=y]
            ang = 2.0 * math.pi * torch.arange(
                l, dtype=torch.float64, device=codes.device) / l
            c, s = torch.cos(ang), torch.sin(ang)
            for marg in (block.sum(dim=2), block.sum(dim=1)):     # x, then y
                cols.append(torch.atan2(marg @ s, marg @ c))
        return torch.stack(cols, dim=1)

    def _grid_np(self, xs, ys):
        """Grid codes for ``closed_form`` when the code has a direct grid input, else None."""
        if not self.has_grid:
            return None
        from .encode import grid_codes
        return grid_codes(self.lambdas, xs, ys, self.grid_fwhm).astype(np.float64)

    def drive(self, z, g=None):
        """Each unit's input before the threshold: ``Q z``, plus the grid input if any."""
        if isinstance(z, torch.Tensor):
            y = z @ self.rot.to(z).T
            if self.has_grid:
                y = y * self.slow_amp.to(y) + g.to(y) @ self.grid_w.to(y).T - self.grid_b.to(y)
            return y
        y = z @ self.rot.cpu().numpy().T
        if self.has_grid:
            y = y * self.slow_amp.cpu().numpy() + g @ self.grid_w.cpu().numpy().T \
                - self.grid_b.cpu().numpy()
        return y

    def _nonneg(self, z, g=None):
        """``relu(drive - t) / |.|``, then ``- mu`` and renormalised if ``center`` (numpy or torch)."""
        sub = self.center or self.center_global
        if isinstance(z, torch.Tensor):
            y = torch.clamp(self.drive(z, g) - self.thresh, min=0.0)
            y = y / torch.linalg.norm(y, dim=1, keepdim=True).clamp_min(1e-12)
            if sub:
                y = y - self.mu.to(y)
                y = y / torch.linalg.norm(y, dim=1, keepdim=True).clamp_min(1e-12)
            return y
        y = np.maximum(self.drive(z, g) - self.thresh, 0.0)
        y = y / np.maximum(np.linalg.norm(y, axis=1, keepdims=True), 1e-12)
        if sub:
            y = y - self.mu.cpu().numpy()
            y = y / np.maximum(np.linalg.norm(y, axis=1, keepdims=True), 1e-12)
        return y

    def forward(self, codes: torch.Tensor) -> torch.Tensor:
        if codes.shape[-1] != self.in_dim:
            raise ValueError(f"expected (N, {self.in_dim}) grid codes, got "
                             f"{tuple(codes.shape)}")
        theta = self._phases(codes) @ self.harmonics.to(codes.device)
        out = torch.cat([torch.cos(theta), torch.sin(theta)], dim=1)
        out = out * torch.cat([self.amp, self.amp]).to(out)
        if self.binary:
            out = _binarize(out)
        if self.relu_mix:
            out = self._nonneg(out, codes.to(torch.float64))
        return out.to(codes.dtype if codes.is_floating_point()
                      else torch.float32)

    def _waves_np(self, xs, ys) -> np.ndarray:
        """The signed code ``cos/sin(2 pi n . p / Npos) * amp`` straight from (x, y)."""
        n = self.freqs.cpu().numpy()
        p = np.stack([np.asarray(xs), np.asarray(ys)], axis=1).astype(np.int64)
        # Integer phase mod Npos first: exact, no float blow-up at large n.p.
        k = np.mod(p @ n.T, self.npos).astype(np.float64)
        theta = 2.0 * math.pi * k / self.npos
        amp = self.amp.cpu().numpy()
        return np.concatenate([np.cos(theta), np.sin(theta)], axis=1) \
            * np.concatenate([amp, amp])

    def closed_form(self, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
        """``cos/sin(2 pi n . p / Npos) / sqrt(n_freq)`` straight from (x, y)."""
        out = self._waves_np(xs, ys)
        if self.binary:
            return _binarize(out)
        return self._nonneg(out, self._grid_np(xs, ys)) if self.relu_mix else out


def hadamard_rotation(signs: np.ndarray) -> np.ndarray:
    """``Q = H D_k ... H D_1 / D^(k/2)``: ``H`` Sylvester (natural order), ``D_t = diag(signs[t])``.

    Same matrix as ``analysis/tuning_viewer/export.py`` (branch worktree-tuning-viewer).
    """
    D = signs.shape[1]
    H = np.array([[1.0]])
    while H.shape[0] < D:
        H = np.block([[H, H], [H, -H]])
    Q = np.eye(D)
    for s in signs:
        Q = H @ (s[:, None] * Q)
    return Q / D ** (len(signs) / 2)


# Below this |value| a coordinate counts as a zero of cos/sin and goes to +1.
# The module's angle carries ~1e-14 of float error, so without the band an
# exact zero (sin 0) could take either sign in the module vs the closed form.
_TIE = 1e-9


def _binarize(z):
    """``sign(z) / sqrt(D)`` with ties (|z| < 1e-9) sent to +1."""
    d = z.shape[-1]
    if isinstance(z, torch.Tensor):
        return torch.where(z >= -_TIE, 1.0, -1.0).to(z) / math.sqrt(d)
    return np.where(z >= -_TIE, 1.0, -1.0) / math.sqrt(d)


# --- probe-harness hook ------------------------------------------------------
#
# ``load_probe_encoder`` treats a ``--ckpt`` of the form
#     ideal:r=4[,n_freq=512][,seed=0][,gain=100][,binary=1]
# as this encoder, so every existing script that takes a checkpoint path runs
# it unchanged.

IDEAL_PREFIX = "ideal:"


def is_ideal_spec(path) -> bool:
    return isinstance(path, str) and path.startswith(IDEAL_PREFIX)


def parse_ideal_spec(spec: str) -> dict:
    body = spec[len(IDEAL_PREFIX):]
    kw: dict = {}
    for part in filter(None, re.split(r"[,;]", body)):
        k, _, v = part.partition("=")
        k = k.strip()
        if k in ("weights", "freqs"):
            kw[k] = v.strip()
            continue
        if k == "binary":
            kw[k] = bool(int(v))
            continue
        if k == "sym":
            kw["symmetric"] = bool(int(v))
            continue
        if k in ("relu_mix", "center", "center_global"):
            kw[k] = bool(int(v))
            continue
        if k in ("active", "nmin", "fast", "r_fast", "grid_fast", "grid_units", "grid_fwhm"):
            kw[k] = float(v)
            continue
        if k in ("rot_seed", "grid_seed"):
            kw[k] = int(v)
            continue
        if k == "lambdas":                       # grid modules, e.g. lambdas=11-15-23
            kw[k] = tuple(int(x) for x in v.split("-"))
            continue
        if k not in ("r", "n_freq", "seed", "gain"):
            raise ValueError(f"unknown ideal-encoder key {k!r} in {spec!r}")
        kw[k] = int(v) if k in ("n_freq", "seed") else float(v)
    if "r" not in kw:
        raise ValueError(f"{spec!r} needs r=<kernel width>")
    return kw


def load_ideal_encoder(spec: str, *, device="cpu",
                       fwhm_override=None, fwhm_fallback=None):
    """Same return shape as ``harness.load_probe_encoder``.

    The phase decode is exact at any smoothing width, so ``fwhm_ratio`` only
    decides which grid code is fed in; it defaults to production's 0.25.
    """
    kw = parse_ideal_spec(spec)
    enc = IdealEncoder(**kw).to(device).eval()
    fwhm = (fwhm_override if fwhm_override is not None else
            fwhm_fallback if fwhm_fallback is not None else 0.25)
    cfg = enc.model_config()
    header = {
        "path": spec, "name": spec, "coverage": None, "n_patches": None,
        "patch_sizes": None, "gain": enc.gain, "fwhm_ratio": float(fwhm),
        "fwhm_was_overridden": fwhm_override is not None,
        "lambdas": list(enc.lambdas), "out_dim": enc.out_dim,
        "hidden_dim": 0, "num_hidden_layers": 0,
        "encoder_type": cfg.encoder_type,
        "output_nonlinearity": cfg.output_nonlinearity,
        "n_params": 0, "epoch": None, "val_nav_acc": None,
        "unique_radius": None,
        "ideal": {"r": enc.r, "n_freq": enc.n_freq, "seed": enc.seed,
                  "weights": enc.weights_path, "freqs": enc.freqs_path},
    }
    if enc.binary:              # only when set, so existing headers are unchanged
        header["ideal"]["binary"] = True
        cfg.output_nonlinearity = "sign"
    if enc.nmin > 0:
        header["ideal"]["nmin"] = enc.nmin
    if enc.relu_mix:
        header["ideal"].update(relu_mix=True, center=enc.center, rot_seed=enc.rot_seed,
                               center_global=enc.center_global, active=enc.active)
        cfg.output_nonlinearity = ("relu_mix_centered" if enc.center or enc.center_global
                                   else "relu_mix")
    return enc, cfg, enc.gain, float(fwhm), header


__all__ = ["IdealEncoder", "IdealModelConfig", "crt_harmonics",
           "draw_frequencies", "is_ideal_spec", "load_ideal_encoder",
           "parse_ideal_spec"]
