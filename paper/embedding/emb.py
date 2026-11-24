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
    w        half-height distance: similarity falls to one half at w
    A        expected largest similarity among far positions on the torus
    R        radius: the distance at which the expected similarity equals A,
             so nearer places are more similar to a place than any far one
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

    def w_over_r(self, kind: str = "pearson") -> float:
        """Half-height distance of the rectified kernel in units of r."""
        return float(np.sqrt(-2.0 * np.log(self.rho_half(kind))))

    def curvature(self) -> float:
        """``f / V``: the mean-removed kernel is ``1 - curvature d^2 / 2 r^2``
        near zero, so this is its second spectral moment in units of 1/r^2."""
        return float(Q(self.theta) / (self.G1 - self.m2))


def w_over_r_linear() -> float:
    """Half-height distance of the unthresholded Gaussian kernel, over r."""
    return float(np.sqrt(2.0 * np.log(2.0)))


# ----------------------------------------------------------------------------
# The radius R: where the expected similarity meets the far-field maximum
# ----------------------------------------------------------------------------

def excursion_level(area_over_r2: float, lam2: float = 1.0) -> float:
    """Level ``u`` at which a unit-variance Gaussian field with second
    spectral moment ``lam2 / r^2`` has one expected excursion on the given
    area: ``area lam2 (2 pi)^-3/2 u exp(-u^2 / 2) = 1``, upper root. The
    expected maximum of the field is close to ``u`` standard deviations."""
    c = area_over_r2 * lam2 / (2.0 * np.pi) ** 1.5
    if c * np.exp(-0.5) <= 1.0:
        return 1.0
    return float(optimize.brentq(lambda u: c * u * np.exp(-u * u / 2) - 1,
                                 1.0, 15.0))


def radius_linear(N: int, r: float, eta: float = 0.0, L: int = L) -> dict:
    """Far-field maximum ``A`` and radius of the unthresholded code with
    ``N = 2 M`` units and unit noise ``eta``. The frozen error is even in the
    displacement, so it has half the torus of independent values; the noise
    is not, so with noise the whole torus counts."""
    area = (L * L / 2.0 if eta == 0 else float(L * L)) / r ** 2
    u = excursion_level(area)
    A = u * np.sqrt(1.0 / N + eta ** 2)
    R = float(np.sqrt(2.0 * np.log(1.0 / A))) if A < 1 else 0.0
    return dict(u=u, A=float(A), R_over_r=R)


def _log_mgf_rate(s, theta):
    """``log E exp(s (u - theta)_+)`` for a standard normal ``u``:
    ``log[Phi(theta) + exp(s^2 / 2 - s theta) Q(theta - s)]``."""
    return np.logaddexp(stats.norm.logcdf(theta),
                        s * s / 2.0 - s * theta + stats.norm.logsf(theta - s))


def far_max_threshold(theta: float, N: int, r: float, L: int = L,
                      gaussian: bool = False, eta: float = 0.0) -> dict:
    """Expected largest far similarity ``A`` of the thresholded code, mean
    rate removed, for ``N`` units on the whole torus.

    The similarity of a far place ``x`` to a goal is
    ``S = sum_i (a_i(x) - m)(b_i - m) / (N V)`` with ``b_i`` the goal's rates.
    It has standard deviation ``1 / sqrt(N)`` and the kernel's own correlation
    function, so the number of far places above a level ``s`` is the number of
    independent patches, ``L^2 (f / V r^2) u^2 / 2 pi`` with ``u = s sqrt(N)``,
    times the tail probability ``P(S > s)``. ``A`` is the level with one
    expected place.

    ``gaussian=True`` uses the normal tail, which is the limit of many units
    active at both places. Otherwise the tail comes from a saddle point of
    the sum over units, with the goal's inputs at the ``N`` quantiles of a
    normal (a typical goal). The two agree when ``f^2 N`` is large; for sparse
    codes few units are active at both places and the true tail is heavier.

    ``eta`` is unit noise on the stored pattern, in units where the
    mean-removed code has unit length (the same convention as the
    unthresholded code). It adds a Gaussian term of variance ``eta^2`` with
    the kernel's correlation function to the far similarity, which is a
    quadratic term in the cumulant generating function.
    """
    tm = ThresholdMap(theta, n=8001)
    m, V = float(np.sqrt(tm.m2)), tm.G1 - tm.m2
    lam2, area = tm.curvature(), L * L / r ** 2
    if gaussian:
        u = excursion_level(area, lam2)
        return dict(A=float(u * np.sqrt(1.0 / N + eta ** 2)), u=u)
    n_q = min(int(N), 20000)
    c = np.maximum(stats.norm.ppf((np.arange(n_q) + 0.5) / n_q) - theta, 0) - m
    scale = N / n_q

    noise_var = (eta * N * V) ** 2           # of the unnormalised sum

    def K(t):
        return (scale * np.sum(_log_mgf_rate(t * c, theta) - t * c * m)
                + 0.5 * noise_var * t * t)

    def derivs(t):
        h = 1e-4 * max(1.0, abs(t))
        k0, kp, km = K(t), K(t + h), K(t - h)
        return k0, (kp - km) / (2 * h), (kp - 2 * k0 + km) / h ** 2

    sd = V * np.sqrt(N) * np.sqrt(1.0 + N * eta ** 2)   # of the unnormalised sum

    def log_count(y):
        hi = 1.0
        while derivs(hi)[1] < y:
            hi *= 2.0
        t = optimize.brentq(lambda tt: derivs(tt)[1] - y, 1e-9, hi)
        k0, _, k2 = derivs(t)
        log_tail = k0 - t * y - np.log(t * np.sqrt(2 * np.pi * k2))
        return np.log(area * lam2 * (y / sd) ** 2 / (2 * np.pi)) + log_tail

    y = optimize.brentq(log_count, 1.5 * sd, 0.999 * N * V + 60 * sd)
    return dict(A=float(y / (N * V)), u=float(y / sd))


def radius_threshold(theta: float, N: int, r: float, L: int = L,
                     gaussian: bool = False, eta: float = 0.0) -> dict:
    """Far-field maximum and radius of the thresholded code, similarity with
    the mean rate removed: the distance at which the mean similarity
    ``kappa(k(R))`` equals the far maximum ``A``."""
    tm = ThresholdMap(theta, n=20001)
    fm = far_max_threshold(theta, N, r, L=L, gaussian=gaussian, eta=eta)
    A = fm["A"]
    if A >= 1:
        R = 0.0
    else:
        rho = optimize.brentq(lambda x: tm.pearson(x) - A, 1e-12, 1 - 1e-9)
        R = float(np.sqrt(-2.0 * np.log(rho)))
    return dict(u=fm["u"], A=float(A), R_over_r=R, w_over_r=tm.w_over_r())


def r_for_radius(R: float, N: int, theta: float | None = None,
                 L: int = L) -> float:
    """The ``r`` (cells) that gives radius ``R`` (cells). ``theta = None`` is
    the unthresholded code. The ratio R / r depends on r through the number
    of far positions, so this is solved, not divided."""
    def gap(r):
        d = radius_linear(N, r, L=L) if theta is None else \
            radius_threshold(theta, N, r, L=L)
        return r * d["R_over_r"] - R
    return float(optimize.brentq(gap, R / 6.0, R * 2.0))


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
