"""Far-field similarity and radius R of the thresholded code, on the whole torus.

Run from the repo root (about ten minutes on one core for M = 512, the
default; time grows in proportion to M):
    python paper/embedding/sim_threshold_radius.py [M]

For one draw of the code (r = 16 cells, M = 512, a Haar rotation) and several
goal positions, this builds the similarity of every position on the torus to
the goal, with the mean rate removed,

    S(x) = sum_i (a_i(x) - m)(a_i(g) - m) / (N V),

and measures what the theory in ``embedding.tex`` predicts: the far-field
standard deviation (1 / sqrt(N)), the far-field maximum A, and the radius R at
which the mean similarity comes down to A. It also records, for each distance,
the share of positions that are more similar to the goal than every far
position. With unit noise eta on the stored pattern (rate noise
of s.d. eta sqrt(N V) per unit, so that the similarity read has noise eta, as
for the unthresholded code) the similarity becomes S(x) + eta T(x) with
T(x) = sum_i (a_i(x) - m) g_i / sqrt(N V) and g_i standard normal, and the same
quantities are measured for each eta. Results go to figures/threshold_radius_N<2M>.json, which
``fig2_place_fields.py`` reads.

Each unit's tuning over the whole torus comes from one FFT. Only units active
at a goal contribute to the product term, so the cost is one FFT per unit plus
a few array operations.
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import emb
import figstyle as fs

L = emb.L
M = int(sys.argv[1]) if len(sys.argv) > 1 else 512
R0 = 16.0
N = 2 * M
F_SET = [0.5, 0.2, 0.1, 0.05, 0.02]
N_GOALS = 8 if M <= 512 else 6
ETA_SET = [0.05, 0.1]
rng = np.random.default_rng(0)
rng_noise = np.random.default_rng(1)

n = emb.draw_frequencies(M, R0, seed=0)
Qrot = emb.haar_rotation(N, seed=0)
goals = rng.integers(0, L, size=(N_GOALS, 2))
thetas = {f: emb.QINV(f) for f in F_SET}

pop = {f: np.zeros((L, L), dtype=np.float32) for f in F_SET}
acc = {f: np.zeros((N_GOALS, L, L), dtype=np.float32) for f in F_SET}
# one noise draw per goal: wsum[f][j] = sum_i g_ij a_i(x)
gnoise = rng_noise.standard_normal((N, N_GOALS)).astype(np.float32)
wsum = {f: np.zeros((N_GOALS, L, L), dtype=np.float32) for f in F_SET}
for i in range(N):
    u = emb.unit_map(n, Qrot[i]).astype(np.float32)
    for f in F_SET:
        a = np.maximum(u - np.float32(thetas[f]), 0)
        pop[f] += a
        for j, (gx, gy) in enumerate(goals):
            ag = a[gx, gy]
            if ag > 0:
                acc[f][j] += ag * a
            wsum[f][j] += gnoise[i, j] * a

ax = np.minimum(np.arange(L), L - np.arange(L))
dist = np.hypot(ax[:, None], ax[None, :])
rad = np.rint(dist).astype(np.int64)
DMAX = 80
kgauss = np.exp(-dist ** 2 / (2 * R0 ** 2))
far = dist > 4 * R0
ring_n = np.bincount(rad.ravel(), minlength=DMAX + 1)[:DMAX + 1]


def ring_mean(Z):
    return np.bincount(rad.ravel(), weights=Z.ravel(),
                       minlength=DMAX + 1)[:DMAX + 1] / ring_n


def first_below(y, level):
    i = int(np.argmax(y < level))
    return i - 1 + (y[i - 1] - level) / (y[i - 1] - y[i])


out = {"r": R0, "M": M, "L": L, "n_goals": N_GOALS, "codes": {}}

# the unthresholded code of the same draw, for reference
K = emb.kernel_map(n)
A0 = float((K - kgauss).max())
share0 = np.bincount(rad.ravel(), weights=(K > A0).ravel().astype(float),
                     minlength=DMAX + 1)[:DMAX + 1] / ring_n
pred = emb.radius_linear(N, R0)
out["codes"]["none"] = dict(
    A=A0, A_pred=pred["A"], far_sd=float(K[far].std()), far_sd_pred=N ** -0.5,
    R_over_r=first_below(ring_mean(K), A0) / R0, R_over_r_pred=pred["R_over_r"],
    share_above_far_max=share0.tolist())

for f in F_SET:
    tm = emb.ThresholdMap(thetas[f], n=20001)
    m, V = np.sqrt(tm.m2), tm.G1 - tm.m2
    mean_sim = tm.pearson(kgauss)
    A, sd, peak, Rm, shares = [], [], [], [], []
    A_eta = {eta: [] for eta in ETA_SET}
    R_eta = {eta: [] for eta in ETA_SET}
    T_sd = []
    for j, (gx, gy) in enumerate(goals):
        S = (acc[f][j] / N - m * pop[f] / N - m * pop[f][gx, gy] / N + m * m) / V
        S = np.roll(S, (-gx, -gy), axis=(0, 1))
        a_j = float((S - mean_sim).max())
        A.append(a_j)
        sd.append(float(S[far].std()))
        peak.append(float(S[0, 0]))
        Rm.append(first_below(ring_mean(S), a_j) / R0)
        T = (wsum[f][j] - m * gnoise[:, j].sum()) / np.sqrt(N * V)
        T = np.roll(T, (-gx, -gy), axis=(0, 1))
        T_sd.append(float(T[far].std()))
        prof = ring_mean(S)
        for eta in ETA_SET:
            a_e = float((S + eta * T - mean_sim).max())
            A_eta[eta].append(a_e)
            R_eta[eta].append(first_below(prof, a_e) / R0 if a_e < prof[0] else 0.0)
        shares.append(np.bincount(rad.ravel(), weights=(S > a_j).ravel().astype(float),
                                  minlength=DMAX + 1)[:DMAX + 1] / ring_n)
    pred = emb.radius_threshold(thetas[f], N, R0)
    gauss = emb.radius_threshold(thetas[f], N, R0, gaussian=True)
    out["codes"][str(f)] = dict(
        A=float(np.mean(A)), A_sd=float(np.std(A)), A_pred=pred["A"],
        A_gauss=gauss["A"], R_over_r_gauss=gauss["R_over_r"],
        far_sd=float(np.mean(sd)), far_sd_pred=N ** -0.5,
        peak=float(np.mean(peak)),
        R_over_r=float(np.mean(Rm)), R_over_r_sd=float(np.std(Rm)),
        R_over_r_pred=pred["R_over_r"], w_over_r_pred=tm.w_over_r(),
        share_above_far_max=np.mean(shares, axis=0).tolist())
    n_eff = {eta: N / (1.0 + N * eta ** 2) for eta in ETA_SET}
    out["codes"][str(f)]["noise"] = {
        str(eta): dict(
            A=float(np.mean(A_eta[eta])), A_sd=float(np.std(A_eta[eta])),
            R_over_r=float(np.mean(R_eta[eta])), R_over_r_sd=float(np.std(R_eta[eta])),
            # full estimate: the noise as a Gaussian term in the saddle point
            A_pred=emb.radius_threshold(thetas[f], N, R0, eta=eta)["A"],
            R_over_r_pred=emb.radius_threshold(thetas[f], N, R0, eta=eta)["R_over_r"],
            # shortcut: a noiseless code with N / (1 + N eta^2) units
            n_eff=n_eff[eta],
            A_pred_n_eff=emb.radius_threshold(thetas[f], max(int(round(n_eff[eta])), 8), R0)["A"],
            R_over_r_pred_n_eff=emb.radius_threshold(
                thetas[f], max(int(round(n_eff[eta])), 8), R0)["R_over_r"],
            noise_field_sd=float(np.mean(T_sd)))
        for eta in ETA_SET}
    for eta in ETA_SET:
        print("   eta", eta, {k: round(v, 3) for k, v in
                              out["codes"][str(f)]["noise"][str(eta)].items()}, flush=True)
    print(f, {k: (round(v, 4) if isinstance(v, float) else v)
              for k, v in out["codes"][str(f)].items() if k != "share_above_far_max"},
          flush=True)

fs.FIGDIR.mkdir(exist_ok=True)
(fs.FIGDIR / f"threshold_radius_N{N}.json").write_text(json.dumps(out, indent=1))
print({k: v for k, v in out["codes"]["none"].items() if k != "share_above_far_max"})
