"""Figure S1: accuracy results and the kernel-width check that the main text
does not use.

Run from the repo root:
    python paper/embedding/figS1_supplement.py

Panels
  a  position error of the maximum-similarity decoder against unit noise,
     with the share of far errors
  b  error of the direction to a goal against distance, four noise levels
  c  field size against the full width at half height of the
     population-vector kernel, for the recordings that report both on a
     track, with the code's band and half the largest grid period
The numbers quoted in the text are written to figures/figS1_numbers.json.
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import emb
import figstyle as fs

L = emb.L
rng = np.random.default_rng(0)
out = {}

# -- a: decoder under unit noise ----------------------------------------------
ETAS = np.array([0.025, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4])
dec = {}
for r in (8.0, 16.0):
    n = emb.draw_frequencies(512, r, seed=0)
    M = n.shape[0]
    K = emb.kernel_map(n)
    loc, glob = [[] for _ in ETAS], np.zeros(len(ETAS))
    T = 150
    for t in range(T):
        g = rng.standard_normal((2, M)) / np.sqrt(M)
        F = emb.wave_sum_map(n, g[0], g[1])
        for i, eta in enumerate(ETAS):
            S = K + eta * F
            ix, iy = np.unravel_index(np.argmax(S), S.shape)
            ex = (ix + L // 2) % L - L // 2
            ey = (iy + L // 2) % L - L // 2
            if np.hypot(ex, ey) > 3 * r:
                glob[i] += 1
                continue
            # sub-cell refinement: a parabola through three points per axis
            sub = []
            for axis in (0, 1):
                a = S[(ix - 1) % L, iy] if axis == 0 else S[ix, (iy - 1) % L]
                c = S[(ix + 1) % L, iy] if axis == 0 else S[ix, (iy + 1) % L]
                b = S[ix, iy]
                sub.append(0.5 * (a - c) / (a - 2 * b + c))
            loc[i].append((ex + sub[0], ey + sub[1]))
    rms = np.array([np.sqrt(np.mean(np.square(v))) if len(v) else np.nan
                    for v in loc])
    dec[r] = dict(rms=rms, glob=glob / T)
out["a_rms_over_eta_r"] = {str(r): (dec[r]["rms"] / (ETAS * r)).tolist() for r in dec}
out["a_far_errors"] = {str(r): dec[r]["glob"].tolist() for r in dec}
out["a_etas"] = ETAS.tolist()


def p_far(eta, r):
    """Chance that some far position beats the true one (excursion count of
    the noise field above 1/eta + F(0), averaged over F(0))."""
    g = np.linspace(-6, 6, 2001)
    u = np.maximum(1.0 / eta + g, 0.0)
    nexc = (L * L) / (r * r * (2 * np.pi) ** 1.5) * u * np.exp(-u * u / 2)
    return float(np.trapezoid((1 - np.exp(-nexc)) * emb.PHI(g), g))


# -- b: direction to a goal ----------------------------------------------------
ETA_DIR = [0.0, 0.05, 0.1, 0.2]
rho_dir = np.array([0.25, 0.5, 0.75, 1, 1.5, 2, 2.5, 3, 3.5, 4])
r = 16.0
# The frozen error is correlated over a distance r, so one ring around the
# goal holds few independent samples of it. Average over several draws.
N_DRAWS, N_POS = 8, 200
acc = {eta: np.zeros(len(rho_dir)) for eta in ETA_DIR}
for seed in range(N_DRAWS):
    n = emb.draw_frequencies(512, r, seed=seed)
    z0 = emb.ideal_code(n, np.zeros((1, 2), dtype=np.int64))[0].astype(np.float64)
    for j, q in enumerate(rho_dir):
        X = emb.ring_offsets(q * r, N_POS, rng)
        bx = (emb.ideal_code(n, X + [1, 0]).astype(np.float64)
              - emb.ideal_code(n, X - [1, 0])) / 2
        by = (emb.ideal_code(n, X + [0, 1]).astype(np.float64)
              - emb.ideal_code(n, X - [0, 1])) / 2
        true = np.arctan2(-X[:, 1], -X[:, 0])
        for eta in ETA_DIR:
            goal = z0[None, :] + eta * rng.standard_normal(bx.shape)
            gx, gy = (goal * bx).sum(1), (goal * by).sum(1)
            d = np.angle(np.exp(1j * (np.arctan2(gy, gx) - true)))
            acc[eta][j] += np.degrees(np.mean(np.abs(d))) / N_DRAWS
out["b_dir_err_deg"] = {str(e): [float(x) for x in v] for e, v in acc.items()}
out["b_rho"] = rho_dir.tolist()


def dir_theory(q, eta, M=512, n_mc=200000):
    s = q * np.exp(-q * q / 2)
    k = np.exp(-q * q / 2)
    # the frozen error's gradient across the line to the goal has variance
    # (1 - k^4) / (2 M r^2); unit noise adds eta^2 / r^2
    noise = np.sqrt(eta ** 2 + (1 - k ** 4) / (2 * M))
    g = np.random.default_rng(5).standard_normal((n_mc, 2))
    return np.degrees(np.mean(np.abs(np.arctan2(noise * g[:, 1],
                                                s + noise * g[:, 0]))))


# -- c: field size against kernel width ---------------------------------------
# name: kernel full width at 0.5 (lo, hi), field size (lo, hi) in metres, region.
PAIRS = {
    # Kjelstrup et al. 2008, 18 m track: mean +- s.e.m. field length; kernel
    # full widths 0.8 (dorsal, 0.5 at about 0.4 m), 3.71 and 6.66 m
    "CA3 ventral": dict(fw=(6.66, 6.66), size=(4.98, 6.06), region="CA3"),
    "CA3 intermediate": dict(fw=(3.71, 3.71), size=(3.30, 4.16), region="CA3"),
    "CA3 dorsal": dict(fw=(0.8, 0.8), size=(0.95, 1.01), region="CA3"),
    # Resnik et al. 2012, mouse, 1.4 m track: 0.5 at 9.0 cm, median field 19 cm
    "CA1 Resnik": dict(fw=(0.18, 0.18), size=(0.19, 0.19), region="CA1"),
    # Mao et al. 2017, mouse, 1.5 m belt: 0.5 at 13.4 cm; fields 37.0 +- 0.8 cm
    "CA1 Mao": dict(fw=(0.268, 0.268), size=(0.362, 0.378), region="CA1"),
    # Mao et al. 2017, retrosplenial cortex: 0.5 at 13.2 cm; fields 39.6 +- 1.2 cm
    "RSC Mao": dict(fw=(0.264, 0.264), size=(0.384, 0.408), region="RSC"),
}
REGION_COL = {"CA3": fs.INK, "CA1": fs.BLUE, "RSC": fs.AQUA}
REGION_NAME = {"CA3": "CA3, three levels", "CA1": "dorsal CA1", "RSC": "retrosplenial"}
LAM_MAX = (2.69, 3.70)      # largest grid spacing on the 18 m track (Brun 2008)
ratio = {f: emb.field_length_1d(emb.QINV(f)) / (2 * emb.ThresholdMap(emb.QINV(f)).w_over_r())
         for f in (0.01, 0.1, 0.5)}
out["c_model_ratio"] = {str(k): v for k, v in ratio.items()}
out["c_observed_ratio"] = {k: [v["size"][0] / v["fw"][1], v["size"][1] / v["fw"][0]]
                           for k, v in PAIRS.items()}

# -- draw ----------------------------------------------------------------------
fs.apply()
fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.45))
plt.subplots_adjust(left=0.07, right=0.995, bottom=0.18, top=0.9, wspace=0.45)
ramp3 = fs.ramp(fs.ORANGE, 3)

ax = axs[0]
cols = {8.0: ramp3[0], 16.0: ramp3[1]}
for r_ in dec:
    ok = dec[r_]["glob"] < 0.5
    ax.plot(ETAS[ok], dec[r_]["rms"][ok], "o", ms=3, color=cols[r_], label=f"r = {r_:g}")
    ee = np.linspace(0, 0.42, 50)
    ax.plot(ee, ee * r_, color=cols[r_], lw=0.9)
ax.set_xlabel(r"unit noise $\eta$")
ax.set_ylabel("position error (cells)")
ax.set_xlim(0, 0.42)
ax.set_ylim(0, None)
ax.legend(loc="upper left", borderaxespad=0.1)
ins = ax.inset_axes([0.62, 0.12, 0.36, 0.34])
for r_ in dec:
    ins.plot(ETAS, dec[r_]["glob"], "o", ms=2, color=cols[r_])
    ee = np.linspace(0.05, 0.42, 60)
    ins.plot(ee, [p_far(e, r_) for e in ee], color=cols[r_], lw=0.8)
ins.set_title("far errors", fontsize=6.5, pad=2)
ins.tick_params(labelsize=6, length=2)
ins.set_xlim(0, 0.42)
ins.set_ylim(-0.03, 1.03)
fs.panel_label(ax, "a", dx=-0.18)

ax = axs[1]
cols4 = fs.ramp(fs.ORANGE, 4, lo=0.75)
qq = np.linspace(0.15, 4, 60)
for eta, c in zip(ETA_DIR, cols4):
    ax.plot(rho_dir, acc[eta], "o", ms=2.5, color=c, label=fr"$\eta$ = {eta:g}")
    ax.plot(qq, [dir_theory(q, eta) for q in qq], color=c, lw=0.9)
ax.axhline(90, color=fs.RULE, lw=0.6, zorder=0)
ax.set_xlabel(r"distance to goal $/\ r$")
ax.set_ylabel("direction error (deg)")
ax.set_xlim(0, 4)
ax.set_ylim(0, 128)
ax.set_yticks([0, 30, 60, 90])
ax.legend(loc="upper left", borderaxespad=0.1, ncol=2, columnspacing=0.8,
          handletextpad=0.3)
fs.panel_label(ax, "b", dx=-0.18)

ax = axs[2]
x = np.geomspace(0.1, 20, 50)
ax.fill_between(x, ratio[0.01] * x, ratio[0.5] * x, color=fs.ORANGE, alpha=0.22, lw=0)
ax.plot(x, ratio[0.1] * x, color=fs.ORANGE, lw=0.9)
ax.axvspan(LAM_MAX[0] / 2, LAM_MAX[1] / 2, color=fs.RULE, alpha=0.7, lw=0)
ax.text(np.sqrt(LAM_MAX[0] * LAM_MAX[1]) / 2 * 0.93, 0.125,
        "half the largest\ngrid period", fontsize=6, ha="right", va="bottom",
        color=fs.INK_2)
seen = set()
for name, v in PAIRS.items():
    fw, sz = v["fw"], v["size"]
    xm, ym = np.sqrt(fw[0] * fw[1]), np.sqrt(sz[0] * sz[1])
    col = REGION_COL[v["region"]]
    ax.plot([xm, xm], [sz[0], sz[1]], color=col, lw=0.9)
    ax.plot([xm], [ym], "o", ms=4, color=col, mec="white", mew=0.6, zorder=5,
            label=None if v["region"] in seen else REGION_NAME[v["region"]])
    seen.add(v["region"])
for lx, ly, s in ((1.0, 0.68, "dorsal"), (4.6, 2.6, "intermediate"),
                  (7.9, 4.3, "ventral")):
    ax.text(lx, ly, s, fontsize=6.5, ha="left", va="center")
ax.fill_between([], [], [], color=fs.ORANGE, alpha=0.22, lw=0,
                label="code, 1 to 50% active")
ax.legend(loc="upper left", borderaxespad=0.0, fontsize=6.5, handletextpad=0.4,
          labelspacing=0.3)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(0.1, 20)
ax.set_ylim(0.1, 20)
ax.set_xticks([0.1, 1, 10])
ax.set_xticklabels(["0.1", "1", "10"])
ax.set_yticks([0.1, 1, 10])
ax.set_yticklabels(["0.1", "1", "10"])
ax.set_xlabel(r"kernel full width, $2w$ (m)")
ax.set_ylabel("field size (m)")
fs.panel_label(ax, "c", dx=-0.18)

fs.save(fig, "figS1_supplement")
(fs.FIGDIR / "figS1_numbers.json").write_text(json.dumps(out, indent=1))
print("done")
