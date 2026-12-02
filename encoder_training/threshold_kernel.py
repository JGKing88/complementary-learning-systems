"""Similarity against distance of the thresholded ideal code, as a training target.

The code ``ideal_threshold`` (analysis/hopfield_probe/ideal_threshold.py) has units
``y = (u - theta)_+ - m_theta`` where each unit ``u`` is a standard normal field with
correlation ``rho(d) = exp(-d^2 / 2 r^2)`` between positions ``d`` cells apart. The cosine of
two codes is then, in expectation,

    K(d) = (G(rho) - m^2) / (G(1) - m^2),   G(rho) = E (u - theta)_+ (v - theta)_+

which is ``paper/embedding/emb.py``'s ``ThresholdMap.pearson``. G is tabulated the same way:
``dG/drho`` is the orthant probability ``P(u > theta, v > theta)``, integrated on
``rho = sin a``.

``parse_spec("threshold:r=7.5,theta=0.64")`` gives the table ``LossConfig.graded_kernel``
names; ``KernelTable(...)(dist)`` evaluates it on a torch tensor of distances.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from scipy import integrate
from scipy.special import ndtr


def upper_tail(theta: float) -> float:
    return float(ndtr(-theta))


def mean_rate(theta: float) -> float:
    """``E (u - theta)_+`` for a standard normal ``u``."""
    return math.exp(-0.5 * theta * theta) / math.sqrt(2 * math.pi) - theta * upper_tail(theta)


def mean_square(theta: float) -> float:
    """``E (u - theta)_+^2``."""
    pdf = math.exp(-0.5 * theta * theta) / math.sqrt(2 * math.pi)
    return (1.0 + theta * theta) * upper_tail(theta) - theta * pdf


def threshold_similarity(rho: np.ndarray, theta: float, n: int = 4001) -> np.ndarray:
    """Mean-removed cosine of two thresholded units whose inputs correlate at ``rho``."""
    a = np.linspace(0.0, np.pi / 2, n)
    dens = np.exp(-theta ** 2 / (1.0 + np.sin(a))) / (2.0 * np.pi)
    orth = upper_tail(theta) ** 2 + integrate.cumulative_trapezoid(dens, a, initial=0.0)
    m2 = mean_rate(theta) ** 2
    G = m2 + integrate.cumulative_trapezoid(orth * np.cos(a), a, initial=0.0)
    return (np.interp(rho, np.sin(a), G) - m2) / (mean_square(theta) - m2)


def parse_spec(spec: str) -> dict:
    """``"threshold:r=7.5,theta=0.64"`` to ``{"kind": "threshold", "r": 7.5, "theta": 0.64}``.
    ``"gauss:r=7.5"`` is the unthresholded kernel exp(-d^2 / 2 r^2)."""
    kind, _, rest = spec.partition(":")
    out = {"kind": kind}
    for item in filter(None, rest.split(",")):
        k, v = item.split("=")
        out[k] = float(v)
    if kind not in ("threshold", "gauss") or "r" not in out:
        raise ValueError(f"bad kernel spec {spec!r}; want threshold:r=..,theta=.. or gauss:r=..")
    if kind == "threshold" and "theta" not in out:
        raise ValueError(f"threshold kernel needs theta: {spec!r}")
    return out


class KernelTable:
    """Target similarity against distance, tabulated every ``step`` cells up to ``d_max``.

    Distances beyond ``d_max`` get the table's last value (0 to 1e-12 for any r < d_max / 8).
    Pass distances already wrapped onto the torus (``wrapped_dist``): the wrap is per axis,
    so it cannot be done on a Euclidean distance.
    """

    def __init__(self, spec: str, d_max: float = 200.0, step: float = 0.02):
        p = parse_spec(spec)
        self.spec, self.params, self.step = spec, p, float(step)
        d = np.arange(0.0, d_max + step, step)
        rho = np.exp(-d ** 2 / (2.0 * p["r"] ** 2))
        k = rho if p["kind"] == "gauss" else threshold_similarity(rho, p["theta"])
        self.d = d
        self.values = torch.tensor(k, dtype=torch.float32)

    def half_width(self) -> float:
        v = self.values.numpy()
        i = int(np.argmax(v < 0.5))
        return float(np.interp(0.5, [v[i], v[i - 1]], [self.d[i], self.d[i - 1]]))

    def __call__(self, dist: torch.Tensor) -> torch.Tensor:
        idx = (dist / self.step).round().long().clamp_(0, len(self.values) - 1)
        return self.values.to(dist.device)[idx]


def wrapped_dist(coords: torch.Tensor, period: float | None = 1716.0) -> torch.Tensor:
    """Pairwise Euclidean distance on the torus of side ``period`` (plain if None)."""
    diff = (coords[:, None, :] - coords[None, :, :]).abs()
    if period is not None:
        diff = torch.minimum(diff, period - diff)
    return diff.square().sum(-1).sqrt()
