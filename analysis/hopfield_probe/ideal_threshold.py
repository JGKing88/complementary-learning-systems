"""The paper's thresholded code as an encoder the agent can load.

Three steps, as in ``paper/embedding`` (``emb.py``):

1. the ideal code ``z(p)`` of ``ideal_encoder.IdealEncoder``: ``n_freq`` plane
   waves with a Gaussian kernel of width ``r`` cells, read off the grid code;
2. a fixed Haar rotation ``Q`` of the ``N = 2 n_freq`` units, the same matrix as
   ``emb.haar_rotation(N, rot_seed)``. Each unit of ``u = sqrt(N) Q z`` has unit
   variance over positions;
3. a threshold at ``theta`` standard deviations, with the mean rate removed:

       y(p) = (u(p) - theta)_+ - m_theta,   m_theta = phi(theta) - theta Qt(theta),

   then ``y / |y|``. Subtracting one constant from every unit is the uniform
   inhibition of the paper, so the cosine of two outputs is the paper's
   similarity ``(G(rho) - m^2) / (G(1) - m^2)`` and its half-width is
   ``w = c(theta) r`` (``emb.ThresholdMap(theta).w_over_r()``).

The output is signed and has unit norm, which is what ``hopfield.Hopfield``
stores and recalls. ``gain`` never touches the code. ``load_encoder`` returns it
as the default Hopfield beta, as for every other encoder.

A checkpoint is a file ``hopfield_nav.encoder_io.load_encoder`` reads:
``model_config`` with ``encoder_type = "ideal_threshold"``, the buffers
(frequencies, harmonics, rotation) in ``model_state_dict``, and ``gain``.

    python -m analysis.hopfield_probe.ideal_threshold \
        --r 5.0 --theta 0.64 --out <dir>/encoder_final.pt
"""
from __future__ import annotations

import argparse
import math
import os
from dataclasses import asdict

import numpy as np
import torch
import torch.nn.functional as F

from .ideal_encoder import DEFAULT_LAMBDAS, IdealEncoder

ENCODER_TYPE = "ideal_threshold"


def upper_tail(theta: float) -> float:
    """Standard normal upper tail: the active share at threshold ``theta``."""
    return 0.5 * math.erfc(theta / math.sqrt(2.0))


def mean_rate(theta: float) -> float:
    """``E (u - theta)_+`` for a standard normal ``u``."""
    pdf = math.exp(-0.5 * theta * theta) / math.sqrt(2.0 * math.pi)
    return pdf - theta * upper_tail(theta)


def haar_rotation(n: int, seed: int = 0) -> np.ndarray:
    """Orthogonal ``(n, n)`` Haar matrix. Same rule as ``emb.haar_rotation``."""
    a = np.random.default_rng(seed).standard_normal((n, n))
    q, r = np.linalg.qr(a)
    return q * np.sign(np.diag(r))


class IdealThresholdEncoder(IdealEncoder):
    """Grid code ``(B, sum l^2)`` to the thresholded code ``(B, 2 n_freq)``."""

    def __init__(self, r: float, theta: float, n_freq: int = 512, seed: int = 0,
                 rot_seed: int = 0, lambdas=DEFAULT_LAMBDAS, gain: float = 100.0):
        super().__init__(r=r, n_freq=n_freq, seed=seed, lambdas=lambdas, gain=gain)
        self.theta = float(theta)
        self.rot_seed = int(rot_seed)
        self.mean_rate = mean_rate(self.theta)
        self.register_buffer(
            "rot", torch.from_numpy(haar_rotation(self.out_dim, self.rot_seed)))

    def drive(self, codes: torch.Tensor) -> torch.Tensor:
        """``u = sqrt(N) Q z``, float64: the units before the threshold."""
        if codes.shape[-1] != self.in_dim:
            raise ValueError(f"expected (B, {self.in_dim}) grid codes, got "
                             f"{tuple(codes.shape)}")
        angle = self._phases(codes) @ self.harmonics.to(codes.device)
        z = torch.cat([torch.cos(angle), torch.sin(angle)], dim=1)
        z = z * torch.cat([self.amp, self.amp]).to(z)
        return math.sqrt(self.out_dim) * (z @ self.rot.to(z).T)

    def forward(self, codes: torch.Tensor, gain: float | None = None) -> torch.Tensor:
        y = F.relu(self.drive(codes) - self.theta) - self.mean_rate
        out = F.normalize(y, p=2, dim=-1)
        return out.to(codes.dtype if codes.is_floating_point() else torch.float32)


def model_config(r: float, theta: float, n_freq: int = 512, seed: int = 0,
                 rot_seed: int = 0, lambdas=DEFAULT_LAMBDAS, gain: float = 100.0):
    from encoder_training.config import EncoderModelConfig
    return EncoderModelConfig(
        encoder_type=ENCODER_TYPE, lambdas=[int(l) for l in lambdas],
        out_dim=2 * int(n_freq), output_nonlinearity="threshold", gain=float(gain),
        hidden_dim=0, num_hidden_layers=0,
        ideal_r=float(r), ideal_n_freq=int(n_freq), ideal_seed=int(seed),
        ideal_theta=float(theta), ideal_rot_seed=int(rot_seed))


def from_config(cfg) -> IdealThresholdEncoder:
    return IdealThresholdEncoder(
        r=cfg.ideal_r, theta=cfg.ideal_theta, n_freq=cfg.ideal_n_freq,
        seed=cfg.ideal_seed, rot_seed=cfg.ideal_rot_seed, lambdas=cfg.lambdas,
        gain=cfg.gain)


def save_checkpoint(path: str, cfg) -> None:
    """Write a checkpoint ``load_encoder`` reads. Refuses to replace a file:
    the scaffold cache is keyed by the encoder's path, so a different code at
    an old path would be served the old scaffold."""
    if os.path.exists(path):
        raise FileExistsError(f"{path} exists; choose a new path")
    enc = from_config(cfg)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save({
        "model_config": asdict(cfg),
        "model_state_dict": enc.state_dict(),
        "gain": float(cfg.gain),
        "ideal_threshold": {
            "r": enc.r, "theta": enc.theta, "active": upper_tail(enc.theta),
            "mean_rate": enc.mean_rate, "n_freq": enc.n_freq, "seed": enc.seed,
            "rot_seed": enc.rot_seed, "rotation": "haar",
        },
    }, path)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--r", type=float, required=True, help="kernel width, cells")
    p.add_argument("--theta", type=float, required=True,
                   help="threshold in standard deviations of a unit")
    p.add_argument("--n_freq", type=int, default=512, help="waves; units = 2 n_freq")
    p.add_argument("--seed", type=int, default=0, help="frequency draw")
    p.add_argument("--rot_seed", type=int, default=0, help="rotation draw")
    p.add_argument("--gain", type=float, default=100.0,
                   help="default Hopfield beta for loaders (not used by the code)")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    cfg = model_config(a.r, a.theta, a.n_freq, a.seed, a.rot_seed, gain=a.gain)
    save_checkpoint(a.out, cfg)
    print(f"wrote {a.out}: r={a.r:g} theta={a.theta:g} "
          f"active={upper_tail(a.theta):.3f} units={2 * a.n_freq}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
