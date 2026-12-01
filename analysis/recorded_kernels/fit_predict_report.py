"""Merge the parts of `fit_predict.py` into one JSON, draw one figure per rat
and print the tables.

Usage: python -I fit_predict_report.py OUT_DIR

Reads OUT_DIR/parts/*.json. Writes OUT_DIR/tanni_fit_predict.json and
OUT_DIR/tanni_<rat>_fit_predict.png. The primary analysis is 4 cm bins with
8 cm smoothing and expected counts (no spiking noise); every other part is
stored under "robustness".
"""
import glob
import json
import os
import sys

import numpy as np
from scipy import stats

PRIMARY = "bin4_sigma8_none_common"
FAR_CM = 200.0


def first_crossing(d, c, level):
    below = np.flatnonzero(c <= level)
    if len(below) == 0:
        return float("nan")
    i = int(below[0])
    if i == 0:
        return 0.0
    return float(d[i - 1] + (c[i - 1] - level) * (d[i] - d[i - 1]) / (c[i - 1] - c[i]))


def numbers(d, c, n):
    far = d > FAR_CM
    return dict(half_width_cm=first_crossing(d, c, 0.5),
                tenth_cm=first_crossing(d, c, 0.1),
                zero_crossing_cm=first_crossing(d, c, 0.0),
                far_level=float((c[far] * n[far]).sum() / n[far].sum()))


def pooled_block(parts, source):
    """Pool the rats: mean of the curves, and the distributions concatenated."""
    grid = np.arange(0.0, 424.1, 4.0)
    out = {}
    for kind in ("zcell", "pearson"):
        rows = {k: [] for k in ("data", "model_mean", "model_sd", "analytic", "n")}
        for p in parts:
            blk = p[source]["similarity"][kind]
            d = np.array(blk["distance_cm"])
            rows["n"].append(np.interp(grid, d, blk["n_pairs"]))
            for k in ("data", "model_mean", "model_sd", "analytic"):
                if k in blk:
                    rows[k].append(np.interp(grid, d, blk[k]))
        n = np.mean(rows["n"], 0)
        data, mean = np.mean(rows["data"], 0), np.mean(rows["model_mean"], 0)
        # Populations of different rats are independent, so the variances add.
        sd = np.sqrt(np.sum(np.square(rows["model_sd"]), 0)) / len(parts)
        blk = dict(distance_cm=grid.tolist(), data=data.tolist(),
                   model_mean=mean.tolist(),
                   model_p5=(mean - 1.645 * sd).tolist(),
                   model_p95=(mean + 1.645 * sd).tolist(),
                   band="normal approximation from the per-rat spreads",
                   data_numbers=numbers(grid, data, n),
                   model_numbers=numbers(grid, mean, n))
        if rows["analytic"]:
            an_ = np.mean(rows["analytic"], 0)
            blk.update(analytic=an_.tolist(), analytic_numbers=numbers(grid, an_, n))
        blk["at_distance"] = [
            dict(distance_cm=x, data=float(np.interp(x, grid, data)),
                 model_mean=float(np.interp(x, grid, mean)),
                 model_p5=float(np.interp(x, grid, mean - 1.645 * sd)),
                 model_p95=float(np.interp(x, grid, mean + 1.645 * sd)))
            for x in (25, 50, 75, 100, 125, 150, 200, 250, 300)]
        wd, wm = blk["data_numbers"]["half_width_cm"], blk["model_numbers"]["half_width_cm"]
        blk["in_own_half_widths"] = [
            dict(multiple=m, data=float(np.interp(m * wd, grid, data)),
                 model=float(np.interp(m * wm, grid, mean)))
            for m in (0.5, 1.5, 2.0, 2.5, 3.0, 4.0)]
        g = np.arange(wd, 150.0 + 1e-9, 1.0)
        blk["area_half_width_to_150cm_ratio"] = float(
            np.interp(g, grid, data).sum() / np.interp(g, grid, mean).sum())
        out[kind] = blk

    qs = (0.1, 0.25, 0.5, 0.75, 0.9)
    for key, values in (("field_size", ("data_diameters_cm", "model_diameters_cm")),
                        ("coverage_per_cell", ("data_values", "model_values"))):
        data = np.concatenate([p[source][key][values[0]] for p in parts])
        model = np.concatenate([p[source][key][values[1]] for p in parts])
        ks = stats.ks_2samp(data, model)
        dq, mq = np.quantile(data, qs), np.quantile(model, qs)
        out[key] = dict(n_data=int(len(data)), n_model=int(len(model)),
                        ks=float(ks.statistic), ks_p=float(ks.pvalue),
                        quantiles=list(qs), data=dq.tolist(), model=mq.tolist(),
                        ratio_data_over_model=(dq / np.where(mq > 0, mq, np.nan)).tolist(),
                        mean=dict(data=float(data.mean()), model=float(model.mean())))
    out["field_size"]["area_ratio_data_over_model"] = (
        np.array(out["field_size"]["ratio_data_over_model"]) ** 2).tolist()
    kmax = max(len(p[source]["fields_per_cell"]["values"]) for p in parts)
    hd, hm, total = np.zeros(kmax), np.zeros(kmax), 0
    for p in parts:
        f = p[source]["fields_per_cell"]
        hd[:len(f["values"])] += np.array(f["data_share"]) * p["n_cells"]
        hm[:len(f["values"])] += np.array(f["model_share"]) * p["n_cells"]
        total += p["n_cells"]
    hd, hm = hd / total, hm / total
    k = np.arange(kmax)
    out["fields_per_cell"] = dict(
        values=k.tolist(), data_share=hd.tolist(), model_share=hm.tolist(),
        total_variation=float(0.5 * np.abs(hd - hm).sum()),
        mean=dict(data=float((k * hd).sum()), model=float((k * hm).sum())),
        variance=dict(data=float((k * k * hd).sum() - (k * hd).sum() ** 2),
                      model=float((k * k * hm).sum() - (k * hm).sum() ** 2)))
    return out


def ecdf(ax, values, **kw):
    v = np.sort(np.asarray(values))
    ax.step(v, np.arange(1, len(v) + 1) / len(v), where="post", **kw)


def plot_rat(rat, prim, extra, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, grid, axis, surface = "#0b0b0b", "#6b6b6b", "#e7e7e7", "#c2c2c2", "#ffffff"
    blue, orange, aqua = "#257de0", "#f47230", "#00b894"
    sw, ind = prim["shared_waves"], prim.get("independent_cells")
    fig, axes = plt.subplots(2, 3, figsize=(16, 9.5), facecolor=surface)

    def style(ax, title, xlabel, ylabel):
        ax.set_facecolor(surface)
        ax.set_title(title, fontsize=10.5, color=ink, loc="left")
        ax.set_xlabel(xlabel, color=ink)
        ax.set_ylabel(ylabel, color=ink)
        ax.grid(True, color=grid, lw=0.6)
        ax.tick_params(colors=muted)
        for name, sp in ax.spines.items():
            sp.set_color(axis)
            sp.set_visible(name in ("left", "bottom"))

    def curves(ax, kind, title, with_extra=False):
        blk = sw["similarity"][kind]
        d = np.array(blk["distance_cm"])
        ax.axhline(0, color=axis, lw=1)
        ax.fill_between(d, blk["model_p5"], blk["model_p95"], color=blue, alpha=0.2,
                        lw=0, label="model, 5th to 95th percentile of populations")
        ax.plot(d, blk["model_mean"], color=blue, lw=2, label="model, shared waves, mean")
        if ind is not None:
            ax.plot(d, ind["similarity"][kind]["model_mean"], color=orange, lw=2,
                    ls=(0, (4, 2)), label="model, independent cells, mean")
        if with_extra and extra is not None:
            eb = extra["shared_waves"]["similarity"][kind]
            ax.plot(eb["distance_cm"], eb["model_mean"], color=aqua, lw=2,
                    ls=(0, (1, 1.5)),
                    label="model with the recorded cells' mean rates as gains")
        if "analytic" in blk:
            ax.plot(d, blk["analytic"], color=muted, lw=1.2, ls=(0, (2, 2)),
                    label="formula, no smoothing, infinite arena")
        ax.plot(d, blk["data"], color=ink, lw=2, label="data")
        ax.set_xlim(0, 300)
        style(ax, title, "Distance between the two places (cm)",
              "Similarity / its value at zero distance")
        ax.legend(frameon=False, fontsize=8, labelcolor=ink, loc="upper right")

    curves(axes[0, 0], "zcell",
           "a. Population-vector correlation, each cell z-scored over places")
    ax = axes[0, 1]
    blk = sw["similarity"]["zcell"]
    d = np.array(blk["distance_cm"])
    mean = np.array(blk["model_mean"])
    ax.axhline(0, color=axis, lw=1)
    ax.fill_between(d, np.array(blk["model_p5"]) - mean, np.array(blk["model_p95"]) - mean,
                    color=blue, alpha=0.2, lw=0,
                    label="model populations, 5th to 95th percentile")
    ax.plot(d, np.array(blk["data"]) - mean, color=ink, lw=2, label="data")
    ax.set_xlim(0, 300)
    style(ax, "a. The same, data minus the model's mean curve",
          "Distance between the two places (cm)", "Difference in similarity")
    ax.legend(frameon=False, fontsize=8, labelcolor=ink, loc="upper right")
    curves(axes[0, 2], "pearson",
           "a. Pearson across cells of rates in Hz (cell means kept)", True)

    ax = axes[1, 0]
    fs = sw["field_size"]
    ecdf(ax, fs["model_diameters_cm"], color=blue, lw=2, label="model, shared waves")
    if ind is not None:
        ecdf(ax, ind["field_size"]["model_diameters_cm"], color=orange, lw=2,
             ls=(0, (4, 2)), label="model, independent cells")
    ecdf(ax, fs["data_diameters_cm"], color=ink, lw=2, label="data")
    style(ax, f"b. Field size (KS {fs['ks']:.2f}; model populations "
              f"{fs['ks_model_populations_p5_p50_p95'][0]:.2f} to "
              f"{fs['ks_model_populations_p5_p50_p95'][2]:.2f})",
          "Diameter of the disc with the field's area (cm)", "Share of fields below")
    ax.legend(frameon=False, fontsize=8, labelcolor=ink, loc="lower right")

    ax = axes[1, 1]
    fc = sw["fields_per_cell"]
    k = np.array(fc["values"])
    ax.bar(k - 0.2, fc["data_share"], width=0.36, color=ink, label="data")
    ax.bar(k + 0.2, fc["model_share"], width=0.36, color=blue,
           label="model, shared waves (line: 5th to 95th percentile)")
    ax.vlines(k + 0.2, fc["model_share_p5"], fc["model_share_p95"], color="#0e3d7e", lw=1.5)
    if ind is not None:
        ki = np.array(ind["fields_per_cell"]["values"])
        ax.plot(ki + 0.2, ind["fields_per_cell"]["model_share"], "o", ms=6,
                mfc=orange, mec=surface, mew=1.5, label="model, independent cells")
    style(ax, "c. Fields per cell", "Number of fields", "Share of cells")
    ax.grid(False, axis="x")
    ax.set_ylim(0, 1.45 * max(max(fc["data_share"]), max(fc["model_share_p95"])))
    ax.legend(frameon=False, fontsize=8, labelcolor=ink, loc="upper right")

    ax = axes[1, 2]
    cv = sw["coverage_per_cell"]
    ecdf(ax, cv["model_values"], color=blue, lw=2, label="model, shared waves")
    if ind is not None:
        ecdf(ax, ind["coverage_per_cell"]["model_values"], color=orange, lw=2,
             ls=(0, (4, 2)), label="model, independent cells")
    ecdf(ax, cv["data_values"], color=ink, lw=2, label="data")
    style(ax, f"d. Share of the arena inside the cell's fields (KS {cv['ks']:.2f})",
          "Summed field area / arena area", "Share of cells below")
    ax.legend(frameon=False, fontsize=8, labelcolor=ink, loc="lower right")

    f = prim["fit"]
    fig.suptitle(
        f"{rat}: {prim['n_cells']} cells, {prim['bin_cm']:g} cm bins, "
        f"{prim['sigma_cm']:g} cm smoothing. Fitted to the mean field area and the "
        f"fields per cell: r = {f['r_m']:.2f} m, theta = {f['theta']:.2f}. "
        f"Model: {prim['n_populations']} populations.",
        fontsize=11.5, color=ink, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(path, dpi=120)
    plt.close(fig)


def r3(v):
    return "nan" if v is None or not np.isfinite(v) else f"{v:.3g}"


def print_tables(rats, pooled):
    print("\nFITTED PARAMETERS (primary: 4 cm bins, 8 cm smoothing, expected counts)")
    print("rat cells | r_m [2.5,97.5] theta [2.5,97.5] share | area data/model "
          "| fields per cell data/model | analytic r theta -> simulated area, fpc")
    for rat, blk in rats.items():
        p = blk["primary"]
        f, fn, b = p["fit"], p["shared_waves"]["fitted_numbers"], p["fit"]["bootstrap_over_cells"]
        a = f["analytic_inversion"]
        print(rat, p["n_cells"], "|", f"{f['r_m']:.3f}",
              [round(v, 3) for v in b["r_m_p2_5_p97_5"]], f"{f['theta']:.3f}",
              [round(v, 2) for v in b["theta_p2_5_p97_5"]], f"{f['active_share']:.3f}",
              "|", f"{fn['mean_field_area_cm2']['data']:.0f}/"
              f"{fn['mean_field_area_cm2']['model_pooled']:.0f}",
              "|", f"{fn['fields_per_cell']['data']:.3f}/"
              f"{fn['fields_per_cell']['model_mean']:.3f}",
              "|", f"{a['r_m']:.3f} {a['theta']:.3f} -> "
              f"{a['simulated_mean_field_area_cm2']:.0f}, "
              f"{a['simulated_fields_per_cell']:.2f}",
              "| coarse minima", [(m["r_m"], m["theta"]) for m in f["coarse_minima"]])

    def curve_rows(kind):
        print(f"\nSIMILARITY ({kind}), normalised by the zero-distance value")
        print("rat source | c0 | half-width cm | tenth cm | zero crossing cm | far level")
        for rat, blk in rats.items():
            for name, part in [("primary", blk["primary"])] + sorted(blk["robustness"].items()):
                for src in ("shared_waves", "independent_cells"):
                    if src not in part:
                        continue
                    s = part[src]["similarity"][kind]
                    if src == "shared_waves":
                        dn = s["data_numbers"]
                        print(rat, name, "data |", r3(dn["c0"]), "|", r3(dn["half_width_cm"]),
                              "|", r3(dn["tenth_cm"]), "|", r3(dn["zero_crossing_cm"]),
                              "|", r3(dn["far_level"]))
                    mn = s["model_numbers"]
                    print(rat, name, src, "|", r3(mn["c0"]["mean"]), "|",
                          *[f"{r3(mn[k]['mean'])} [{r3(mn[k]['p5'])},{r3(mn[k]['p95'])}] |"
                            for k in ("half_width_cm", "tenth_cm", "zero_crossing_cm")],
                          f"{r3(mn['far_level']['mean'])} [{r3(mn['far_level']['p5'])},"
                          f"{r3(mn['far_level']['p95'])}]",
                          "| no tenth crossing in", r3(mn["tenth_cm"]["share_without_crossing"]))
                    if "analytic_numbers" in s and src == "shared_waves":
                        an_ = s["analytic_numbers"]
                        print(rat, name, "formula |", "1 |", r3(an_["half_width_cm"]), "|",
                              r3(an_["tenth_cm"]), "|", r3(an_["zero_crossing_cm"]), "|",
                              r3(an_["far_level"]))
        pb = pooled["shared_waves"][kind]
        print("pooled data |", {k: r3(v) for k, v in pb["data_numbers"].items()})
        print("pooled model |", {k: r3(v) for k, v in pb["model_numbers"].items()})
        if "analytic_numbers" in pb:
            print("pooled formula |", {k: r3(v) for k, v in pb["analytic_numbers"].items()})

    curve_rows("zcell")
    curve_rows("pearson")

    print("\nTAIL (zcell, primary): data, model mean [p5, p95], difference in model sd")
    for rat, blk in rats.items():
        t = blk["primary"]["shared_waves"]["similarity"]["zcell"]["tail"]
        for row in t["at_distance"]:
            print(rat, row["distance_cm"], "cm:", f"{row['data']:.3f}",
                  f"{row['model_mean']:.3f} [{row['model_p5']:.3f},{row['model_p95']:.3f}]",
                  f"{row['in_model_sd']:+.1f} sd", f"formula {row['analytic']:.3f}")
        print(rat, "own half-widths:", [(q["multiple"], round(q["data"], 3),
                                         round(q["model"], 3))
                                        for q in t["in_own_half_widths"]])
        print(rat, "area from the half-width to 150 cm:", t["area_half_width_to_150cm"])
        print(rat, "above the model's 95th percentile at (cm):",
              t["distances_above_model_p95_cm"])
        print(rat, "below the model's 5th percentile at (cm):",
              t["distances_below_model_p5_cm"])
        print(rat, "largest excess:", t["largest_excess"])
    pz = pooled["shared_waves"]["zcell"]
    for row in pz["at_distance"]:
        print("pooled", row["distance_cm"], "cm:", f"{row['data']:.3f}",
              f"{row['model_mean']:.3f} [{row['model_p5']:.3f},{row['model_p95']:.3f}]")
    print("pooled own half-widths:", [(q["multiple"], round(q["data"], 3),
                                       round(q["model"], 3))
                                      for q in pz["in_own_half_widths"]])
    print("pooled area ratio from the half-width to 150 cm:",
          round(pz["area_half_width_to_150cm_ratio"], 3))

    for src in ("shared_waves", "independent_cells"):
        print(f"\nFIELD SIZE, equivalent diameter ({src}, primary)")
        for rat, blk in rats.items():
            if src not in blk["primary"]:
                continue
            fs = blk["primary"][src]["field_size"]
            q = fs["diameter"]
            print(rat, f"n {fs['n_data']}/{fs['n_model']}", f"KS {fs['ks']:.3f} p {fs['ks_p']:.2g}",
                  "model pops KS", [round(v, 3) for v in fs["ks_model_populations_p5_p50_p95"]],
                  "| median d/m", f"{q['data'][2]:.1f}/{q['model'][2]:.1f} = "
                  f"{q['ratio_data_over_model'][2]:.2f}",
                  "| p90 d/m", f"{q['data'][4]:.1f}/{q['model'][4]:.1f} = "
                  f"{q['ratio_data_over_model'][4]:.2f}",
                  "| area ratios median, p90",
                  f"{fs['area']['ratio_data_over_model'][2]:.2f}",
                  f"{fs['area']['ratio_data_over_model'][4]:.2f}",
                  "| under 30 cm", f"{fs['share_of_fields_at_minimum_size_to_30cm']['data']:.2f}/"
                  f"{fs['share_of_fields_at_minimum_size_to_30cm']['model']:.2f}")
        pf = pooled[src]["field_size"] if src in pooled else None
        if pf:
            print("pooled", f"n {pf['n_data']}/{pf['n_model']} KS {pf['ks']:.3f} p {pf['ks_p']:.2g}",
                  "quantiles", pf["quantiles"], "data", [round(v, 1) for v in pf["data"]],
                  "model", [round(v, 1) for v in pf["model"]],
                  "ratio", [round(v, 2) for v in pf["ratio_data_over_model"]],
                  "area ratio", [round(v, 2) for v in pf["area_ratio_data_over_model"]])

        print(f"\nFIELDS PER CELL ({src}, primary)")
        for rat, blk in rats.items():
            if src not in blk["primary"]:
                continue
            fc = blk["primary"][src]["fields_per_cell"]
            print(rat, "data", [round(v, 3) for v in fc["data_share"]])
            print(rat, "model", [round(v, 3) for v in fc["model_share"]])
            print(rat, f"TV {fc['total_variation']:.3f}", "model pops TV",
                  [round(v, 3) for v in fc["total_variation_model_populations_p5_p50_p95"]],
                  "| no field d/m", f"{fc['share_without_field']['data']:.3f}/"
                  f"{fc['share_without_field']['model']:.3f} "
                  f"[{fc['share_without_field']['model_p5']:.3f},"
                  f"{fc['share_without_field']['model_p95']:.3f}]",
                  "| variance d/m", f"{fc['variance']['data']:.2f}/{fc['variance']['model']:.2f}",
                  "| largest", fc["largest"])
        if src in pooled:
            pc = pooled[src]["fields_per_cell"]
            print("pooled data", [round(v, 3) for v in pc["data_share"]])
            print("pooled model", [round(v, 3) for v in pc["model_share"]])
            print("pooled TV", round(pc["total_variation"], 3), "variance", pc["variance"])

        print(f"\nCOVERAGE PER CELL ({src}, primary)")
        for rat, blk in rats.items():
            if src not in blk["primary"]:
                continue
            cv = blk["primary"][src]["coverage_per_cell"]
            q = cv["quantile"]
            print(rat, f"KS {cv['ks']:.3f} p {cv['ks_p']:.2g}", "model pops KS",
                  [round(v, 3) for v in cv["ks_model_populations_p5_p50_p95"]],
                  "| mean d/m", f"{cv['mean']['data']:.3f}/{cv['mean']['model']:.3f}",
                  "| sd d/m", f"{cv['sd']['data']:.3f}/{cv['sd']['model']:.3f}",
                  "| median d/m", f"{q['data'][2]:.3f}/{q['model'][2]:.3f}",
                  "| p90 d/m", f"{q['data'][4]:.3f}/{q['model'][4]:.3f}",
                  "| above half d/m", f"{cv['share_above_half']['data']:.3f}/"
                  f"{cv['share_above_half']['model']:.3f}")
        if src in pooled:
            pv = pooled[src]["coverage_per_cell"]
            print("pooled", f"KS {pv['ks']:.3f} p {pv['ks_p']:.2g}", "quantiles",
                  pv["quantiles"], "data", [round(v, 3) for v in pv["data"]],
                  "model", [round(v, 3) for v in pv["model"]], "mean", pv["mean"])

    print("\nROBUSTNESS: fitted parameters and fitted numbers in the other parts")
    for rat, blk in rats.items():
        for name, part in sorted(blk["robustness"].items()):
            f, fn = part["fit"], part["shared_waves"]["fitted_numbers"]
            fsz = part["shared_waves"]["field_size"]
            fc = part["shared_waves"]["fields_per_cell"]
            print(rat, name, "| r", f"{f['r_m']:.3f}", "theta", f"{f['theta']:.3f}",
                  "fixed" if f.get("fixed_not_fitted") else
                  f"ci r {[round(v, 3) for v in f['bootstrap_over_cells']['r_m_p2_5_p97_5']]}",
                  "| area d/m", f"{fn['mean_field_area_cm2']['data']:.0f}/"
                  f"{fn['mean_field_area_cm2']['model_pooled']:.0f}",
                  "| fpc d/m", f"{fn['fields_per_cell']['data']:.3f}/"
                  f"{fn['fields_per_cell']['model_mean']:.3f}",
                  "| analytic", f"{f['analytic_inversion']['r_m']:.3f} "
                  f"{f['analytic_inversion']['theta']:.3f}",
                  "| field KS", f"{fsz['ks']:.3f}", "median ratio",
                  f"{fsz['diameter']['ratio_data_over_model'][2]:.2f}", "p90 ratio",
                  f"{fsz['diameter']['ratio_data_over_model'][4]:.2f}",
                  "| no field d/m", f"{fc['share_without_field']['data']:.3f}/"
                  f"{fc['share_without_field']['model']:.3f}")


def main():
    out_dir = sys.argv[1]
    rats = {}
    for path in sorted(glob.glob(os.path.join(out_dir, "parts", "*.json"))):
        with open(path) as fh:
            part = json.load(fh)
        rat = part["label"].split("_")[1]
        name = os.path.basename(path)[len(part["label"]) + 1:-len(".json")]
        blk = rats.setdefault(rat, dict(primary=None, robustness={}))
        if name == PRIMARY:
            blk["primary"] = part
        else:
            blk["robustness"][name] = part
    prim = [blk["primary"] for blk in rats.values()]
    pooled = dict(shared_waves=pooled_block(prim, "shared_waves"))
    if all("independent_cells" in p for p in prim):
        pooled["independent_cells"] = pooled_block(prim, "independent_cells")
    res = dict(
        description=(
            "Thresholded Gaussian-process place code fitted to the mean field area and "
            "the fields per cell of each rat, then compared on what was not fitted. "
            "See analysis/recorded_kernels/fit_predict.py."),
        conventions=dict(
            primary=PRIMARY,
            curves="each similarity curve is divided by its value at zero distance",
            similarity_kinds=dict(
                zcell="each cell z-scored over valid places within its half, then "
                      "Pearson across cells, first half at one place against second "
                      "half at the other",
                pearson="Pearson across cells of the rates in Hz, same pairs"),
            distance_bins="rint(distance / bin size); the axis is the mean distance "
                          "of the pairs in each bin",
            far_level="pair-weighted mean of the normalised curve beyond 200 cm",
            half_width="first distance at half the zero-distance value",
            tenth="first distance at a tenth of the zero-distance value",
            field_size="diameter of the disc with the field's area",
            coverage="summed area of the cell's fields over the valid arena area",
            model_band="5th to 95th percentile over the simulated populations"),
        rats=rats, pooled=pooled)
    with open(os.path.join(out_dir, "tanni_fit_predict.json"), "w") as fh:
        json.dump(res, fh)
    for rat, blk in rats.items():
        extra = blk["robustness"].get("bin4_sigma8_none_percell_at_primary_fit")
        plot_rat(rat, blk["primary"], extra,
                 os.path.join(out_dir, f"tanni_{rat}_fit_predict.png"))
    print_tables(rats, pooled)


if __name__ == "__main__":
    main()
