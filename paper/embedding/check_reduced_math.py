"""Independent numerical checks of the formulas and numbers in
paper/embedding/embedding_reduced.tex. Uses only numpy/scipy, not emb.py,
so that an error in emb.py would show up as a disagreement."""
import numpy as np
from scipy import integrate, optimize
from scipy.stats import norm

rng = np.random.default_rng(0)
Q, phi = norm.sf, norm.pdf
ok_all = True


def check(name, got, want, tol):
    global ok_all
    rel = abs(got - want) / max(abs(want), 1e-12)
    flag = "ok " if rel <= tol else "BAD"
    if rel > tol:
        ok_all = False
    print(f"  [{flag}] {name}: got {got:.5g}, text {want:.5g} (rel {rel:.2%})")


print("1. kernel of the ideal code")
r, M = 16.0, 512
for d in (8.0, 16.0, 40.0):
    w = rng.standard_normal((200000, 2)) / r
    c = np.cos(w[:, 0] * d)
    k = np.exp(-d ** 2 / (2 * r ** 2))
    check(f"E cos at d={d}", c.mean(), k, 0.02)
    check(f"Var cos at d={d} vs (1-k^2)^2/2", c.var(), (1 - k ** 2) ** 2 / 2, 0.03)
check("half-width / r", np.sqrt(2 * np.log(2)), 1.18, 0.003)
check("far s.d. at M=512", 1 / np.sqrt(2 * 512), 0.03, 0.05)
L = 1716
check("sinc factor at |d|=3r, r=16 (worst case, along an axis)", np.sinc(48 / L), 1.0, 0.002)

print("2. rotated units")
N = 1024
g = rng.standard_normal((20000, N))
check("s.d. of gamma at N=1024", (np.sqrt(N) / np.linalg.norm(g, axis=1)).std(), 0.02, 0.12)
for Mk in (32, 512):
    Nk = 2 * Mk
    q = rng.standard_normal((4000, Nk))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    rho4 = ((q[:, :Mk] ** 2 + q[:, Mk:] ** 2) ** 2).sum(1).mean()
    check(f"sum E rho^4 at M={Mk} vs 2/(M+1)", rho4, 2 / (Mk + 1), 0.03)
    # direct: kurtosis of sqrt2 * sum rho cos(U - phase) with independent uniform phases
    # one unit at a time, so that no array exceeds a few MB
    m2 = m4 = 0.0
    n_units = 300
    for qq in q[:n_units]:
        amp = np.sqrt(qq[:Mk] ** 2 + qq[Mk:] ** 2)
        u = np.sqrt(2) * (amp * np.cos(rng.uniform(0, 2 * np.pi, (1000, Mk)))).sum(-1)
        m2 += (u ** 2).mean() / n_units
        m4 += (u ** 4).mean() / n_units
    kurt = m4 / m2 ** 2 - 3
    print(f"       excess kurtosis M={Mk}: simulated {kurt:+.4f}, formula {-3 / (Mk + 1):+.4f}")
for rho in (0.0, 0.5, 1.0):
    z = rng.standard_normal((400000, 2))
    u, v = z[:, 0], rho * z[:, 0] + np.sqrt(1 - rho ** 2) * z[:, 1]
    check(f"Var(uv) at rho={rho} vs 1+rho^2", (u * v).var(), 1 + rho ** 2, 0.03)

print("3. threshold map")


def Lam(s, th):
    f = lambda t: np.exp(-th ** 2 / (1 + t)) / (2 * np.pi * np.sqrt(1 - t ** 2))
    return Q(th) ** 2 + integrate.quad(f, 0, s)[0]


def G(rho, th):
    m = phi(th) - th * Q(th)
    return m ** 2 + integrate.quad(lambda s: Lam(s, th), 0, rho)[0]


def G_direct(rho, th):
    """Direct 2D quadrature of E[(u-th)+ (v-th)+]."""
    def inner(u):
        # v | u ~ N(rho u, 1-rho^2); E (v-th)+ in closed form
        s = np.sqrt(1 - rho ** 2)
        a = (rho * u - th) / s
        return (u - th) * (s * phi(a) + (rho * u - th) * norm.cdf(a)) * phi(u)
    return integrate.quad(inner, th, np.inf)[0]


for th in (0.0, 0.84, 1.28, 2.05):
    for rho in (0.2, 0.6, 0.9):
        check(f"G formula vs direct, theta={th}, rho={rho}", G(rho, th), G_direct(rho, th), 1e-5)
    G1 = (1 + th ** 2) * Q(th) - th * phi(th)
    check(f"G(1) closed form, theta={th}", G(0.999999, th), G1, 1e-4)
rho = 0.7
check("G_0 closed form (arc-cosine kernel)", G(rho, 0.0),
      (np.sqrt(1 - rho ** 2) + rho * (np.pi - np.arccos(rho))) / (2 * np.pi), 1e-6)


def consts(f):
    th = norm.isf(f)
    m = phi(th) - th * Q(th)
    G1 = (1 + th ** 2) * Q(th) - th * phi(th)
    kap = lambda rho: (G(rho, th) - m ** 2) / (G1 - m ** 2) - 0.5
    rh = optimize.brentq(kap, 0.01, 0.999)
    return th, np.sqrt(2 * np.log(1 / rh)), m ** 2 / G1


table = {0.5: (0.00, 1.05, 0.318), 0.2: (0.84, 0.91, 0.118), 0.1: (1.28, 0.82, 0.057),
         0.05: (1.64, 0.75, 0.028), 0.02: (2.05, 0.67, 0.011), 0.01: (2.33, 0.62, 0.005)}
C = {}
for f, (th_t, c_t, fl_t) in table.items():
    th, c, fl = consts(f)
    C[f] = (th, c)
    check(f"c at {f:.0%}", c, c_t, 0.008)
    check(f"floor at {f:.0%}", fl, fl_t, 0.1)      # the table gives one digit at 1%

print("4. field statistics (Table 1), lengths over r")
tab = {0.2: (2.61, 1.79, 5.16, 1.44, 0.99, 2.8), 0.1: (1.89, 1.43, 5.29, 1.15, 0.87, 3.2),
       0.05: (1.54, 1.22, 6.09, 1.03, 0.81, 4.1), 0.02: (1.27, 1.04, 7.95, 0.95, 0.77, 5.9),
       0.01: (1.14, 0.94, 10.07, 0.91, 0.75, 8.1)}
nu = lambda th: th * np.exp(-th ** 2 / 2) / (2 * np.pi) ** 1.5
for f, t in tab.items():
    th, c = C[f]
    D = 2 * np.sqrt(Q(th) / nu(th) / np.pi)
    ell = 2 * np.pi * Q(th) * np.exp(th ** 2 / 2)
    sp = nu(th) ** -0.5
    for name, got, want in zip(("D/r", "len/r", "spacing/r", "D/2w", "len/2w", "spacing/2w"),
                               (D, ell, sp, D / (2 * c), ell / (2 * c), sp / (2 * c)), t):
        check(f"{name} at {f:.0%}", got, want, 0.02)
check("len/r at 50%", np.pi, 3.14, 0.002)
check("len/2w at 50%", np.pi / (2 * C[0.5][1]), 1.49, 0.01)

print("5. sparse limit of D/2w")
gh_x, gh_w = np.polynomial.hermite_e.hermegauss(200)
gh_w = gh_w / gh_w.sum()


def sim_half(s):
    b = s - np.sqrt(2 * s) * gh_x
    gb = np.where(b >= 0, np.exp(-np.clip(b, 0, None)) * (2 + b), 2 - b)
    return (gh_w * gb).sum() / 2 - 0.5


s_star = optimize.brentq(sim_half, 0.05, 20)
print(f"       s* = {s_star:.4f}; c*theta -> {np.sqrt(2 * s_star):.3f}; D/2w -> {1 / np.sqrt(s_star):.3f}; "
      f"len/2w -> {np.sqrt(2 * np.pi) / (2 * np.sqrt(2 * s_star)):.3f}")
for f in (0.01, 1e-3, 1e-5, 1e-8):
    th, c, _ = consts(f)
    D = 2 * np.sqrt(Q(th) / nu(th) / np.pi)
    print(f"       f={f:g}: theta={th:.2f} c*theta={c * th:.3f} D/2w={D / (2 * c):.3f}")

print("6. field counts in a finite environment, family at w = E/4 and E/6")
for rule, k in (("E/4", 4), ("E/6", 6)):
    for f in (0.5, 0.2, 0.1, 0.05, 0.01):
        th, c = C[f]
        rr = 1 / (k * c)  # r in units of E
        length = 2 * np.pi * rr * Q(th) * np.exp(th ** 2 / 2)
        count = np.exp(-th ** 2 / 2) / (2 * np.pi * rr) + f
        print(f"       {rule} track {f:.0%}: length {length:.3f} E, fields per cell {count:.3f}")
for f in (0.3, 0.01):
    th, c, _ = consts(f)
    rr = 1 / (4 * c)
    s = 1 / np.sqrt(2)
    D = 2 * np.sqrt(Q(th) / nu(th) / np.pi) * rr
    count = nu(th) / rr ** 2 * s ** 2 + 2 * (s / rr) * np.exp(-th ** 2 / 2) / (2 * np.pi) + f
    print(f"       E/4 arena {f:.0%}: diameter {D:.3f} E, fields per cell {count:.3f}")
th, c, _ = consts(0.4)
rr = 1 / (4 * c)
print(f"       E/4 track 40%: length {2 * np.pi * rr * 0.4 * np.exp(th ** 2 / 2):.3f} E, "
      f"count {np.exp(-th ** 2 / 2) / (2 * np.pi * rr) + 0.4:.3f}")

print("7. Monte Carlo of the finite-environment counts (1D track)")
# stationary Gaussian process on a line with Gaussian covariance, r = 1
rr, E, dx = 1.0, 6.0, 0.02
n = 2 ** 15
kfreq = 2 * np.pi * np.fft.rfftfreq(n, dx)
spec = np.sqrt(2 * np.pi) * rr * np.exp(-(kfreq * rr) ** 2 / 2)
nseg = int(E / dx)
for f in (0.2, 0.05):
    th = norm.isf(f)
    counts, lens = [], []
    for _ in range(120):
        wn = rng.standard_normal(n)
        h = np.fft.irfft(np.fft.rfft(wn) * np.sqrt(spec / dx), n)
        h /= h.std()
        for start in range(0, n - nseg, nseg):
            a = h[start:start + nseg] > th
            counts.append(int(a[0]) + int(np.sum(~a[:-1] & a[1:])))
        a = h > th
        up = np.sum(~a[:-1] & a[1:])
        lens.append(a.sum() * dx / max(up, 1))
    pred = E * np.exp(-th ** 2 / 2) / (2 * np.pi * rr) + f
    check(f"fields on a track of 6r at {f:.0%}", np.mean(counts), pred, 0.04)
    check(f"mean field length at {f:.0%}", np.mean(lens), 2 * np.pi * rr * f * np.exp(th ** 2 / 2), 0.04)

print("8. recordings (Table 2)")


def from_track(length, rate):
    f = length * rate
    th = norm.isf(f)
    return f, th, length / (2 * np.pi * f * np.exp(th ** 2 / 2))


f, th, rr = from_track(0.65, 0.074)
c = consts(f)[1]
check("Rich: active share", f, 0.048, 0.01)
check("Rich: theta", th, 1.66, 0.005)
check("Rich: r", rr, 0.54, 0.01)
check("Rich: fields per cell", 48 * 0.074 + f, 3.6, 0.01)
check("Rich: w/E", c * rr / 48, 0.008, 0.06)
ztp = lambda mean: optimize.brentq(lambda lam: lam / (1 - np.exp(-lam)) - mean, 1e-6, 20)
for name, length, mean_n, t in (("dorsal", 0.98, 1.5, (0.9, 0.81, 1.66, 0.037, 0.60)),
                                ("intermediate", 3.73, 1.7, (1.2, 2.0, 0.78, 0.11, 1.85)),
                                ("ventral", 5.52, 1.6, (1.0, 2.8, 0.65, 0.16, 2.61))):
    lam = ztp(mean_n)
    f = lam / (16.5 / length + 1)
    th = norm.isf(f)
    rr = length / (2 * np.pi * f * np.exp(th ** 2 / 2))
    c = consts(f)[1]
    print(f"       CA3 {name}: fields/cell {lam:.2f}, f {f:.3f}, theta {th:.3f}, r {rr:.3f}, "
          f"w {c * rr:.3f} m, w/E {c * rr / 16.5:.4f}, length/E {length / 16.5:.3f}   "
          f"(formula route; the table uses the fit of analysis/recorded_kernels/ca3_track_fit.py)")
# Rows from the fits of Mainali et al.: the table gives a range from r equal to their
# reported length to sqrt(2) times it. Both ends are recomputed here.
for name, E, sig, th, t in (("bat 6 m", 6, 1.0, 2.4, "0.15-0.22, 0.05-0.06, 0.10-0.14"),
                            ("bat 130 m", 130, 2.2, 1.2, "0.025-0.036, 3.4-4.7, 0.014-0.020"),
                            ("bat 200 m", 200, 2.4, 1.1, "0.019-0.026, 5.3-7.4, 0.010-0.015")):
    f = Q(th)
    c = consts(f)[1]
    vals = []
    for r_ in (sig, np.sqrt(2) * sig):
        vals.append((2 * np.pi * r_ * f * np.exp(th ** 2 / 2) / E,
                     E * np.exp(-th ** 2 / 2) / (2 * np.pi * r_) + f, c * r_ / E))
    (l0, n0, w0), (l1, n1, w1) = vals
    print(f"       {name}: length/E {l0:.3f}-{l1:.3f}, fields {n1:.2f}-{n0:.2f}, w/E {w0:.3f}-{w1:.3f}   table {t}")
for area, (a_, b_), sig, th, t in ((0.5, (0.9, 0.6), 0.1, 2.2, "0.11-0.16, 0.5-0.9, 0.060-0.084"),
                                   (2.2, (1.8, 1.2), 0.2, 1.6, "0.15-0.21, 1.3-2.2, 0.070-0.099"),
                                   (8.2, (3.5, 2.35), 0.3, 1.2, "0.14-0.20, 2.9-5.0, 0.059-0.084"),
                                   (18.6, (5.3, 3.5), 0.4, 1.2, "0.13-0.18, 3.5-6.1, 0.053-0.074")):
    E = np.hypot(a_, b_)
    f = Q(th)
    c = consts(f)[1]
    vals = []
    for r_ in (sig, np.sqrt(2) * sig):
        D = 2 * np.sqrt(f / nu(th) / np.pi) * r_
        count = nu(th) / r_ ** 2 * a_ * b_ + (a_ + b_) / r_ * np.exp(-th ** 2 / 2) / (2 * np.pi) + f
        vals.append((D / E, count, c * r_ / E))
    (d0, n0, w0), (d1, n1, w1) = vals
    print(f"       arena {area} m2: E {E:.2f}, D/E {d0:.3f}-{d1:.3f}, fields {n1:.2f}-{n0:.2f}, "
          f"w/E {w0:.3f}-{w1:.3f}   table {t}")

print("9. grid to code")
P = (11, 12, 13)
Ltot = 11 * 12 * 13
j = [pow(Ltot // p, -1, p) for p in P]
print(f"       inverses of L/lambda mod lambda: {j} (text: 6, -1 = 11 mod 12, 7)")
bad = 0
for nn in range(1, 400):
    for x in range(0, Ltot, 37):
        lhs = (nn * x / Ltot) % 1
        rhs = sum((nn * jj % p) * x / p for jj, p in zip(j, P)) % 1
        dd = abs(lhs - rhs)
        bad += min(dd, 1 - dd) > 1e-9
print(f"       CRT identity violations: {bad}")
check("beat wavelength of periods 12 and 13", 1 / (1 / 12 - 1 / 13), 156, 1e-9)
gq = np.abs(rng.standard_normal(400000))
nint = np.rint(gq * Ltot / (2 * np.pi * 22))
wl = Ltot / nint[nint > 0] / 12
print(f"       wavelength quartiles at r=22 (periods): {np.percentile(wl, [25, 50, 75]).round(1)} (text 10, 16, 36)")
th, c = C[0.1]
D = 2 * np.sqrt(Q(th) / nu(th) / np.pi)
check("w at r=22, 10% (periods)", c * 22 / 12, 1.5, 0.01)
check("field diameter at r=22, 10% (cells)", D * 22, 41.5, 0.005)
check("fields per 100 square periods", nu(th) / 22 ** 2 * 144 * 100, 1.07, 0.01)

print("10. one grid module: half-width of the mean-removed kernel against bump width")
lam = 48  # cells per period, fine lattice
xs = np.arange(lam)
dxm = np.minimum(xs, lam - xs)
dist = np.hypot(dxm[:, None], dxm[None, :])
for fw in (0.15, 0.25, 0.35, 0.5, 0.8, 1.5, 4.0):
    sd = fw * lam / 2.355
    # periodised Gaussian bump on the sheet
    bump = np.zeros((lam, lam))
    for a in range(-6, 7):
        for b in range(-6, 7):
            bump += np.exp(-((xs[:, None] + a * lam) ** 2 + (xs[None, :] + b * lam) ** 2) / (2 * sd ** 2))
    F = np.abs(np.fft.fft2(bump)) ** 2
    F[0, 0] = 0.0  # remove the mean rate
    K = np.real(np.fft.ifft2(F))
    K /= K[0, 0]
    ax = K[0, :lam // 2 + 1]
    i = np.argmax(ax < 0.5)
    w_axis = (i - 1 + (ax[i - 1] - 0.5) / (ax[i - 1] - ax[i])) / lam
    dg = np.array([K[t, t] for t in range(lam // 2 + 1)])
    i = np.argmax(dg < 0.5)
    w_diag = (i - 1 + (dg[i - 1] - 0.5) / (dg[i - 1] - dg[i])) * np.sqrt(2) / lam
    print(f"       bump fwhm {fw:4.2f} period: w along axis {w_axis:.3f}, along diagonal {w_diag:.3f} of a period")

print("ALL OK" if ok_all else "SOME CHECKS FAILED")
