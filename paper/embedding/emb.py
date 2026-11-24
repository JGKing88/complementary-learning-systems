"""Definitions shared by the figures of the embedding section.

Everything here is self-contained numpy so the figures can be regenerated
without checkpoints. The one exception is ``fig4_grid_to_code.py``, which
imports the repo's ``IdealNet`` to run the network on the grid code.

Notation follows ``embedding.tex``:

    L        side of the scaffold torus in cells (11 * 12 * 13 = 1716)
    M        number of plane waves; the code has N = 2 M units
    r        standard deviation of the Gaussian kernel, in cells
    theta    threshold in units of a unit's standard deviation
    f        active share, f = Q(theta), Q the standard normal upper tail
    R        distance at which the similarity falls to one half
"""
from __future__ import annotations

import numpy as np
from scipy import fft as sfft
from scipy import integrate, ndimage, optimize, stats

PERIODS = (11, 12, 13)
L = int(np.prod(PERIODS))           # 1716
LAM = 12.0                          # reference grid period, cells
LAM_MAX = 13.0

Q = stats.norm.sf
PHI = stats.norm.pdf
QINV = stats.norm.isf


# ----------------------------------------------------------------------------
# The ideal code
# ----------------------------------------------------------------------------

def draw_frequencies(M: int, r: float, seed: int = 0, L: int = L) -> np.ndarray:
    """``(M, 2)`` integer frequency vectors, each component ``round(N(0, s))``
    with ``s = L / (2 pi r)``, so ``omega = 2 pi n / L`` has sd ``1 / r``.

    Same rule as ``analysis.hopfield_probe.ideal_encoder.draw_frequencies``.
    The standard normal draws depend on the seed alone, so two values of ``r``
    with one seed give the same pattern at two scales.
    """
    g = np.random.RandomState(int(seed)).normal(0.0, 1.0, size=(int(M), 2))
    return np.rint(g * L / (2.0 * np.pi * float(r))).astype(np.int64)


def ideal_code(n: np.ndarray, X: np.ndarray, L: int = L) -> np.ndarray:
    """``z(x) = M^-1/2 [cos(omega_k . x), sin(omega_k . x)]`` for positions
    ``X`` of shape ``(P, 2)``. Returns ``(P, 2 M)`` float32 with unit rows."""
    k = np.mod(np.asarray(X, dtype=np.int64) @ n.T, L).astype(np.float64)
    th = 2.0 * np.pi * k / L
    return (np.concatenate([np.cos(th), np.sin(th)], axis=1)
            / np.sqrt(n.shape[0])).astype(np.float32)


def kernel_map(n: np.ndarray, L: int = L) -> np.ndarray:
    """``K_M(Delta) = mean_k cos(omega_k . Delta)`` for every displacement on
    the torus, ``(L, L)``, by one FFT of the frequency histogram."""
    H = np.zeros((L, L))
    np.add.at(H, (np.mod(n[:, 0], L), np.mod(n[:, 1], L)), 1.0)
    return sfft.fft2(H, workers=1).real / n.shape[0]


def wave_sum_map(n: np.ndarray, a: np.ndarray, b: np.ndarray,
                 L: int = L) -> np.ndarray:
    """``sum_k a_k cos(omega_k . x) + b_k sin(omega_k . x)`` at every ``x`` on
    the torus, ``(L, L)``, by one FFT. With ``(a, b)`` a row of the rotation
    divided by ``sqrt(M)`` this is one rotated unit's tuning."""
    C = np.zeros((L, L), dtype=np.complex128)
    np.add.at(C, (np.mod(n[:, 0], L), np.mod(n[:, 1], L)), a - 1j * b)
    # Re sum_k (a - i b) exp(+i omega x) = sum a cos + b sin
    return sfft.ifft2(C, workers=1).real * (L * L)


def unit_map(n: np.ndarray, q: np.ndarray, L: int = L) -> np.ndarray:
    """Tuning of the rotated unit with row ``q`` (length ``2 M``) over the whole
    torus, scaled to unit variance when ``|q| = 1`` (multiplied by sqrt(2M))."""
    M = n.shape[0]
    s = np.sqrt(2.0 * M) / np.sqrt(M)
    return wave_sum_map(n, q[:M] * s, q[M:] * s, L)


def haar_rotation(N: int, seed: int = 0) -> np.ndarray:
    """Orthogonal ``(N, N)`` matrix from the Haar measure (QR of a Gaussian
    matrix with the sign fix)."""
    A = np.random.default_rng(seed).standard_normal((N, N))
    Qm, Rm = np.linalg.qr(A)
    return Qm * np.sign(np.diag(Rm))


# ----------------------------------------------------------------------------
# Threshold theory: a standard bivariate normal pair (u, v) with correlation
# rho, each cut at theta
# ----------------------------------------------------------------------------

def mean_rate(theta):
    """``m = E (u - theta)_+``."""
    return PHI(theta) - theta * Q(theta)


def mean_square(theta):
    """``E (u - theta)_+^2``."""
    return (1.0 + theta ** 2) * Q(theta) - theta * PHI(theta)


class ThresholdMap:
    """``G(rho) = E (u - theta)_+ (v - theta)_+`` tabulated on ``rho = sin a``.

    ``dG/drho`` is the orthant probability ``P(u > theta, v > theta)`` and its
    derivative is the bivariate density at ``(theta, theta)``; both integrals
    are smooth in ``a``.
    """

    def __init__(self, theta: float, n: int = 4001):
        self.theta = float(theta)
        a = np.linspace(0.0, np.pi / 2, n)
        dens = np.exp(-self.theta ** 2 / (1.0 + np.sin(a))) / (2.0 * np.pi)
        orth = Q(self.theta) ** 2 + integrate.cumulative_trapezoid(
            dens, a, initial=0.0)
        G = mean_rate(self.theta) ** 2 + integrate.cumulative_trapezoid(
            orth * np.cos(a), a, initial=0.0)
        self._rho, self._G, self._orth = np.sin(a), G, orth
        self.m2 = mean_rate(self.theta) ** 2
        self.G1 = float(mean_square(self.theta))

    def G(self, rho):
        return np.interp(rho, self._rho, self._G)

    def pearson(self, rho):
        """Similarity after subtracting the mean rate (uniform inhibition)."""
        return (self.G(rho) - self.m2) / (self.G1 - self.m2)

    def cosine(self, rho):
        return self.G(rho) / self.G1

    def rho_half(self, kind: str = "pearson") -> float:
        f = self.pearson if kind == "pearson" else self.cosine
        return float(optimize.brentq(lambda x: f(x) - 0.5, 1e-9, 1 - 1e-9))

    def R_over_r(self, kind: str = "pearson") -> float:
        """Half-height distance of the rectified kernel in units of r."""
        return float(np.sqrt(-2.0 * np.log(self.rho_half(kind))))


def R_over_r_linear() -> float:
    """Half-height distance of the unthresholded Gaussian kernel, over r."""
    return float(np.sqrt(2.0 * np.log(2.0)))


def field_density(theta):
    """Expected Euler characteristic of the excursion set per ``r^2`` (2D).
    Counts fields when theta is high enough that fields have no holes."""
    return theta * np.exp(-theta ** 2 / 2.0) / (2.0 * np.pi) ** 1.5


def field_area(theta):
    """Mean field area over ``r^2``: coverage over density."""
    return Q(theta) / field_density(theta)


def field_diameter(theta):
    """Diameter of the disc with the mean field area, over ``r``."""
    return 2.0 * np.sqrt(field_area(theta) / np.pi)


def field_length_1d(theta):
    """Mean length of a field along a line, over ``r`` (Rice)."""
    return 2.0 * np.pi * Q(theta) * np.exp(theta ** 2 / 2.0)


def field_spacing(theta):
    """``density^-1/2`` over ``r``: side of the square holding one field."""
    return field_density(theta) ** -0.5


# ----------------------------------------------------------------------------
# Measurement
# ----------------------------------------------------------------------------

def label_torus(mask: np.ndarray):
    """4-connected components of a boolean map on a torus. Returns the areas
    of the components."""
    lab, nlab = ndimage.label(mask)
    parent = np.arange(nlab + 1)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for u, v in ((lab[0, :], lab[-1, :]), (lab[:, 0], lab[:, -1])):
        for a, b in zip(u, v):
            if a and b:
                ra, rb = find(a), find(b)
                if ra != rb:
                    parent[ra] = rb
    roots = np.array([find(i) for i in range(nlab + 1)])
    areas = np.bincount(roots[lab.ravel()], minlength=nlab + 1)[1:]
    return areas[areas > 0]


def pearson_rows(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Pearson correlation across units between matching rows of A and B."""
    A = A - A.mean(1, keepdims=True)
    B = B - B.mean(1, keepdims=True)
    return (A * B).sum(1) / np.sqrt((A * A).sum(1) * (B * B).sum(1))


def cosine_rows(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    return (A * B).sum(1) / np.sqrt((A * A).sum(1) * (B * B).sum(1))


def pooled_similarity(A: np.ndarray, B: np.ndarray):
    """Similarity of the population vectors in matching rows of A and B, with
    sums pooled over the row pairs before the ratio is taken. Returns
    ``(cosine, mean removed)``. Pooling avoids the bias of a per-pair ratio
    when few units are active at a place."""
    ab, aa, bb = (A * B).mean(), (A * A).mean(), (B * B).mean()
    ma, mb = A.mean(), B.mean()
    cos = ab / np.sqrt(aa * bb)
    cen = (ab - ma * mb) / np.sqrt((aa - ma * ma) * (bb - mb * mb))
    return float(cos), float(cen)


def ring_offsets(d: float, k: int, rng) -> np.ndarray:
    """``k`` integer displacements of length close to ``d`` in random
    directions."""
    a = rng.uniform(0, 2 * np.pi, k)
    return np.rint(np.stack([d * np.cos(a), d * np.sin(a)], 1)).astype(np.int64)
