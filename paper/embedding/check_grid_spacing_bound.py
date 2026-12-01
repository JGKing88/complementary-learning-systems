"""Check: a mean-removed code that is periodic on a lattice of spacing lam has
correlation length sigma = sqrt(-rho(0)/rho''(0)) of at most
  sqrt(2) lam / (2 pi) = 0.225 lam   for a square lattice,
  sqrt(3) lam / (2 sqrt(2) pi) = 0.195 lam   for a hexagonal lattice,
with equality when every cell's tuning has only the lowest harmonics."""
import numpy as np

lam = 60


def sigma_from_kernel(K):
    """Isotropic correlation length from second differences at the origin."""
    d2x = K[0, 1] + K[0, -1] - 2 * K[0, 0]
    d2y = K[1, 0] + K[-1, 0] - 2 * K[0, 0]
    lam2 = -(d2x + d2y) / 2 / K[0, 0]
    return 1 / np.sqrt(lam2)


print("square module, Gaussian bumps:")
xs = np.arange(lam)
for fw in (0.15, 0.25, 0.35, 0.5, 0.8, 1.2):
    sd = fw * lam / 2.355
    bump = np.zeros((lam, lam))
    for a in range(-5, 6):
        for b in range(-5, 6):
            bump += np.exp(-((xs[:, None] + a * lam) ** 2 + (xs[None, :] + b * lam) ** 2) / (2 * sd ** 2))
    F = np.abs(np.fft.fft2(bump)) ** 2
    F[0, 0] = 0
    K = np.real(np.fft.ifft2(F))
    print(f"  bump fwhm {fw:4.2f}: sigma / lam = {sigma_from_kernel(K) / lam:.4f}   (bound {np.sqrt(2) / (2 * np.pi):.4f})")

print("hexagonal lattice, bumps on a fine grid:")
# hexagonal lattice of spacing s, sampled on a rectangular cell of s by sqrt(3) s
s = 64
nx, ny = s, int(round(np.sqrt(3) * s))
X, Y = np.meshgrid(np.arange(nx), np.arange(ny), indexing="xy")
for fw in (0.2, 0.35, 0.6, 1.0):
    sd = fw * s / 2.355
    bump = np.zeros((ny, nx))
    for cx, cy in ((0, 0), (s / 2, ny / 2)):
        for a in range(-4, 5):
            for b in range(-4, 5):
                bump += np.exp(-((X - cx + a * nx) ** 2 + (Y - cy + b * ny) ** 2) / (2 * sd ** 2))
    F = np.abs(np.fft.fft2(bump)) ** 2
    F[0, 0] = 0
    K = np.real(np.fft.ifft2(F))
    print(f"  bump fwhm {fw:4.2f}: sigma / spacing = {sigma_from_kernel(K) / s:.4f}   "
          f"(bound {np.sqrt(3) / (2 * np.sqrt(2) * np.pi):.4f})")

print("mean field length of a thresholded Gaussian process, as a share of the hexagonal spacing, at the bound:")
from scipy.stats import norm
for f in (0.5, 0.26, 0.1, 0.05, 0.01):
    th = norm.isf(f)
    print(f"  {f:.0%} active: {2 * np.pi * 0.1949 * f * np.exp(th ** 2 / 2):.3f}")
