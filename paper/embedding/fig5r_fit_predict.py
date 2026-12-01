"""Figure 5 of the reduced draft: fit two numbers, predict the rest.

Run from the repo root:
    python paper/embedding/fig5r_fit_predict.py

Rat CA1 in a 3.5 x 2.5 m arena (Tanni et al. 2022, four rats). For each rat the
length scale r and the threshold theta were fitted by simulation so that model
populations, processed like the recordings, match the mean field area and the
mean number of fields per cell (analysis/recorded_kernels/fit_predict*.py).
Nothing shown here was fitted.

Panels
  a  population-vector correlation against distance, each cell z-scored over
     places, first half of the session against the second, divided by its
     value at zero distance. Recordings (blue) and model (orange); lines are
     means over the four rats and bands the range over rats.
  b  the same with rates in Hz
  c  distribution of field diameter, pooled over rats
  d  share of cells with 0, 1, 2, ... fields, pooled over rats

The source is the analysis output on the pool. A compact copy is kept in
figures/fig5r_fit_predict_data.json and used when the source is absent.
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import figstyle as fs

SOURCE = Path("/orcd/pool/003/jackking/cls_runs/data/recorded_kernels/results/fit_predict/"
              "tanni_fit_predict.json")
COMPACT = fs.FIGDIR / "fig5r_fit_predict_data.json"

if SOURCE.exists():
    src = json.loads(SOURCE.read_text())
    rng = np.random.default_rng(0)
    compact = {}
    for rat, both in src["rats"].items():
        p = both["primary"]
        sw = p["shared_waves"]
        md = np.array(sw["field_size"]["model_diameters_cm"])
        compact[rat] = dict(
            n_cells=p["n_cells"], r_m=p["fit"]["r_m"], theta=p["fit"]["theta"],
            active_share=p["fit"]["active_share"],
            similarity={k: {a: sw["similarity"][k][a] for a in
                            ("distance_cm", "data", "model_mean", "model_p5", "model_p95")}
                        for k in ("zcell", "pearson")},
            data_diameters_cm=sw["field_size"]["data_diameters_cm"],
            model_diameters_cm=np.sort(rng.choice(md, size=min(md.size, 3000), replace=False)).round(1).tolist(),
            fields_per_cell={a: sw["fields_per_cell"][a] for a in ("values", "data_share", "model_share")})
    COMPACT.write_text(json.dumps(compact))
else:
    compact = json.loads(COMPACT.read_text())

rats = list(compact)
grid = np.arange(0.0, 252.0, 4.0)
out = {"rats": {r: {k: compact[r][k] for k in ("n_cells", "r_m", "theta", "active_share")} for r in rats}}


def on_grid(rat, kind, key):
    s = compact[rat]["similarity"][kind]
    return np.interp(grid, s["distance_cm"], s[key])


def first_below(y, level):
    i = int(np.argmax(y < level))
    return float(grid[i - 1] + (y[i - 1] - level) / (y[i - 1] - y[i]) * (grid[i] - grid[i - 1]))


fs.apply()
fig, axs = plt.subplots(1, 4, figsize=(7.0, 2.05))
plt.subplots_adjust(left=0.065, right=0.995, bottom=0.2, top=0.88, wspace=0.42)

for ax, kind, title, lab in ((axs[0], "zcell", "each cell z-scored", "a"),
                             (axs[1], "pearson", "rates in Hz", "b")):
    D = np.array([on_grid(r, kind, "data") for r in rats])
    Mm = np.array([on_grid(r, kind, "model_mean") for r in rats])
    for Y, col, name in ((Mm, fs.ORANGE, "model"), (D, fs.BLUE, "recordings")):
        ax.fill_between(grid, Y.min(0), Y.max(0), color=col, alpha=0.2, lw=0)
        ax.plot(grid, Y.mean(0), color=col, lw=1.3, label=name)
    ax.axhline(0, color=fs.RULE, lw=0.6, zorder=0)
    ax.set_xlim(0, 250)
    ax.set_ylim(-0.2, 1.02)
    ax.set_xticks([0, 100, 200])
    ax.set_xlabel("distance (cm)")
    ax.set_ylabel("population-vector correlation")
    ax.set_title(title, loc="left", pad=3)
    ax.legend(loc="upper right", fontsize=6.5, borderaxespad=0.1, handlelength=1.2)
    fs.panel_label(ax, lab, dx=-0.3, dy=1.1)
    out[f"{kind}_half_width_cm"] = dict(data=first_below(D.mean(0), 0.5), model=first_below(Mm.mean(0), 0.5))
    out[f"{kind}_at_25_100_cm"] = dict(
        data=[float(np.interp(v, grid, D.mean(0))) for v in (25, 100)],
        model=[float(np.interp(v, grid, Mm.mean(0))) for v in (25, 100)])
    out[f"{kind}_far_level_200_250cm"] = dict(data=float(D.mean(0)[grid >= 200].mean()),
                                              model=float(Mm.mean(0)[grid >= 200].mean()))

ax = axs[2]
dd = np.concatenate([compact[r]["data_diameters_cm"] for r in rats])
mm = np.concatenate([compact[r]["model_diameters_cm"] for r in rats])
bins = np.linspace(0, 260, 27)
hd, _ = np.histogram(dd, bins=bins, density=True)
hm, _ = np.histogram(mm, bins=bins, density=True)
ax.stairs(hm * 100, bins, color=fs.ORANGE, lw=1.2, label="model")
ax.stairs(hd * 100, bins, color=fs.BLUE, lw=1.2, label="recordings")
ax.set_xlim(0, 260)
ax.set_ylim(0, None)
ax.set_xticks([0, 100, 200])
ax.set_xlabel("field diameter (cm)")
ax.set_ylabel("share of fields per cm (%)")
ax.legend(loc="upper right", fontsize=6.5, borderaxespad=0.1, handlelength=1.2)
fs.panel_label(ax, "c", dx=-0.3, dy=1.1)
out["field_diameter_cm"] = dict(
    n_data=int(dd.size), median=[float(np.median(dd)), float(np.median(mm))],
    p90=[float(np.percentile(dd, 90)), float(np.percentile(mm, 90))],
    share_under_30cm=[float(np.mean(dd < 30)), float(np.mean(mm < 30))])

ax = axs[3]
kmax = 7
w_cells = np.array([compact[r]["n_cells"] for r in rats], float)


def pooled_share(key):
    tot = np.zeros(kmax + 1)
    for r, wc in zip(rats, w_cells):
        v = compact[r]["fields_per_cell"]
        for k, s in zip(v["values"], v[key]):
            tot[min(int(k), kmax)] += s * wc
    return tot / w_cells.sum()


sd, sm = pooled_share("data_share"), pooled_share("model_share")
k = np.arange(kmax + 1)
ax.bar(k - 0.2, sm * 100, width=0.36, color=fs.ORANGE, label="model")
ax.bar(k + 0.2, sd * 100, width=0.36, color=fs.BLUE, label="recordings")
ax.set_xticks(k)
ax.set_xticklabels([str(v) for v in k[:-1]] + [f"{kmax}+"])
ax.set_xlabel("fields per cell")
ax.set_ylabel("share of cells (%)")
ax.legend(loc="upper right", fontsize=6.5, borderaxespad=0.1, handlelength=1.0)
fs.panel_label(ax, "d", dx=-0.3, dy=1.1)
out["fields_per_cell_share"] = dict(data=sd.round(4).tolist(), model=sm.round(4).tolist())

fs.save(fig, "fig5r_fit_predict")
(fs.FIGDIR / "fig5r_numbers.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
