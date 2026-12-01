"""Place fields and population-vector similarity against distance in an arena.

Usage:
    python -I analyze_arena.py EXTRACT.npz OUT_DIR --label NAME --emb-dir DIR

EXTRACT.npz comes from `extract_tanni.py`. The script writes
OUT_DIR/NAME.json (all numbers) and OUT_DIR/NAME_<config>.png (the curves).
DIR is the folder that holds the paper's `emb.py`, used for the model formulas.

Definitions
-----------
Cells. Clusters of the curated sorting, without the noise cluster, with a
trough-to-peak time of at least 0.45 ms on the largest channel and a session
mean rate of at most 4 Hz ("putative pyramidal"). The "stable" subset also has a
half-against-half rate-map correlation of at least 0.25 and at least one field.

Rate maps. Position samples with running speed above `--speed` cm/s. Spike
counts and occupancy go into square bins and each is smoothed by a Gaussian
before the ratio. A bin is valid when its smoothed occupancy passes a floor.

Halves. Alternate one-minute blocks of the session.

Fields. Connected (4-neighbour) valid bins above a threshold, with an area of
at least 160 cm^2 and a peak of at least 1 Hz. Thresholds: 10% and 20% of the
cell's peak rate (cells peaking under 1 Hz have no field), a fixed 1 Hz floor
(field peak at least 2 Hz), and the larger of 20% of the peak and 1 Hz.

Similarity. Three versions, each between the population vector at one place in
one half and at another place in the other half:
    pearson  Pearson correlation across cells of the rates in Hz
    model    one mean rate (over all cells and places) subtracted, then the
             normalised dot product
    zcell    each cell's map z-scored over places within its half, then the
             Pearson correlation across cells
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy import ndimage

BLOCK_S = 60.0
MIN_FIELD_CM2 = 160.0


def load_session(path):
    z = np.load(path)
    pos = z["pos"]
    t, x, y = pos[:, 0], pos[:, 1].copy(), pos[:, 2].copy()
    bad = ~np.isfinite(x) | ~np.isfinite(y)
    if bad.any():
        good = np.flatnonzero(~bad)
        x[bad] = np.interp(np.flatnonzero(bad), good, x[good])
        y[bad] = np.interp(np.flatnonzero(bad), good, y[good])
    width, height = (float(v) for v in z["arena_size"])
    x = np.clip(x, 0, width - 1e-6)
    y = np.clip(y, 0, height - 1e-6)
    dt = float(np.median(np.diff(t)))
    xs = ndimage.gaussian_filter1d(x, 0.1 / dt)
    ys = ndimage.gaussian_filter1d(y, 0.1 / dt)
    speed = np.hypot(np.gradient(xs), np.gradient(ys)) / dt
    return dict(t=t, x=x, y=y, dt=dt, speed=speed, width=width, height=height,
                spike_times=z["spike_times"], spike_unit=z["spike_unit"],
                unit_cluster=z["unit_cluster"], unit_tetrode=z["unit_tetrode"],
                unit_n=z["unit_n"], unit_wave=z["unit_wave"],
                experiment=bytes(z["experiment_id"]).decode())


def trough_to_peak_ms(wave, rate_hz=30000.0):
    """Time from the trough to the following maximum on the largest channel."""
    ch = int(np.argmax(wave.max(1) - wave.min(1)))
    w = wave[ch]
    fine = np.interp(np.arange(0, len(w) - 1 + 1e-9, 0.1), np.arange(len(w)), w)
    i0 = int(np.argmin(fine))
    if i0 >= len(fine) - 2:
        return 0.0
    i1 = i0 + int(np.argmax(fine[i0:]))
    return (i1 - i0) * 0.1 / rate_hz * 1e3


def select_units(s):
    duration = s["t"][-1] - s["t"][0]
    rate = s["unit_n"] / duration
    ttp = np.array([trough_to_peak_ms(w) for w in s["unit_wave"]])
    not_noise = s["unit_cluster"] != 1
    keep = not_noise & (ttp >= 0.45) & (rate <= 4.0)
    info = dict(n_clusters=int(not_noise.sum()),
                n_narrow_or_fast=int((not_noise & ~keep).sum()),
                n_putative_pyramidal=int(keep.sum()))
    return np.flatnonzero(keep), rate, ttp, info


def bin_maps(s, units, bin_cm, speed_min, block_s=BLOCK_S):
    """Spike counts (half, cell, bin) and occupancy seconds (half, bin)."""
    nx = int(np.ceil(s["width"] / bin_cm))
    ny = int(np.ceil(s["height"] / bin_cm))
    sb = (s["x"] // bin_cm).astype(np.int64) * ny + (s["y"] // bin_cm).astype(np.int64)
    half = (((s["t"] - s["t"][0]) // block_s) % 2).astype(np.int64)
    moving = s["speed"] > speed_min
    occ = np.zeros((2, nx * ny))
    for h in (0, 1):
        occ[h] = np.bincount(sb[moving & (half == h)], minlength=nx * ny) * s["dt"]
    remap = -np.ones(len(s["unit_n"]), dtype=np.int64)
    remap[units] = np.arange(len(units))
    u = remap[s["spike_unit"]]
    idx = np.clip(np.searchsorted(s["t"], s["spike_times"]), 0, len(s["t"]) - 1)
    ok = (u >= 0) & moving[idx]
    u, idx = u[ok], idx[ok]
    counts = np.zeros((2, len(units), nx * ny))
    for h in (0, 1):
        sel = half[idx] == h
        flat = u[sel] * (nx * ny) + sb[idx[sel]]
        counts[h] = np.bincount(flat, minlength=len(units) * nx * ny).reshape(
            len(units), nx * ny)
    return counts, occ, nx, ny


def smooth_rate(counts, occ, nx, ny, sigma_bins, occ_floor):
    """Rate map (cells, bins) and the valid-bin mask."""
    if sigma_bins > 0:
        occ_s = ndimage.gaussian_filter(occ.reshape(nx, ny), sigma_bins,
                                        mode="constant").ravel()
        cnt_s = ndimage.gaussian_filter(
            counts.reshape(-1, nx, ny), (0, sigma_bins, sigma_bins),
            mode="constant").reshape(len(counts), -1)
    else:
        occ_s, cnt_s = occ, counts
    valid = occ_s >= occ_floor
    rate = np.zeros_like(cnt_s)
    rate[:, valid] = cnt_s[:, valid] / occ_s[valid]
    return rate, valid


def detect_fields(rate, valid, nx, ny, bin_cm, mode, halves=None):
    """Per-cell list of field areas (cm^2) for one threshold rule.

    With `halves = (rate_a, rate_b)` a field also needs a mean rate above the
    threshold inside its bins in each half of the session on its own."""
    min_bins = int(np.ceil(MIN_FIELD_CM2 / bin_cm ** 2))
    areas = []
    for i_cell, m in enumerate(rate):
        peak = m[valid].max() if valid.any() else 0.0
        if mode == "floor1":
            thr, min_peak = 1.0, 2.0
        else:
            frac = 0.1 if mode == "peak10" else 0.2
            thr, min_peak = frac * peak, 1.0
            if mode == "peak20_floor1":
                thr = max(thr, 1.0)
            if peak < 1.0:
                areas.append([])
                continue
        mask = ((m > thr) & valid).reshape(nx, ny)
        lab, n = ndimage.label(mask)
        cell = []
        if n:
            idx = np.arange(1, n + 1)
            size = ndimage.sum(mask, lab, idx)
            top = ndimage.maximum(m.reshape(nx, ny), lab, idx)
            both = np.ones(n, dtype=bool)
            if halves is not None:
                for h in halves:
                    both &= ndimage.mean(h[i_cell].reshape(nx, ny), lab, idx) > thr
            for a, p, ok in zip(size, top, both):
                if a >= min_bins and p >= min_peak and ok:
                    cell.append(float(a) * bin_cm ** 2)
        areas.append(cell)
    return areas


def field_summary(areas, valid_area_cm2, emb, subset=None):
    if subset is not None:
        areas = [areas[i] for i in subset]
    n_cells = len(areas)
    flat = np.array([a for cell in areas for a in cell])
    out = dict(n_cells=n_cells, n_fields=int(len(flat)),
               cells_with_field=int(sum(1 for c in areas if c)))
    if len(flat) == 0 or n_cells == 0:
        return out
    mean_area = float(flat.mean())
    per_cell = len(flat) / n_cells
    share = float(flat.sum() / (n_cells * valid_area_cm2))
    diam = 2.0 * np.sqrt(mean_area / np.pi)
    out.update(mean_field_area_cm2=mean_area,
               median_field_area_cm2=float(np.median(flat)),
               field_diameter_cm=float(diam),
               mean_of_field_diameters_cm=float(
                   np.mean(2.0 * np.sqrt(flat / np.pi))),
               fields_per_cell=float(per_cell),
               fields_per_m2_per_cell=float(per_cell / valid_area_cm2 * 1e4),
               active_share=share)
    if 0 < share < 0.5:
        theta = float(emb.QINV(share))
        r = float(diam / emb.field_diameter(theta))
        out.update(theta=theta, r_cm=r,
                   model_w_over_r=float(emb.ThresholdMap(theta).w_over_r()))
    return out


def prepare(a, b, kind):
    """Column-normalised matrices so that `a.T @ b` is the similarity."""
    a, b = a.astype(np.float64), b.astype(np.float64)
    if kind == "zcell":
        a = (a - a.mean(1, keepdims=True)) / (a.std(1, keepdims=True) + 1e-12)
        b = (b - b.mean(1, keepdims=True)) / (b.std(1, keepdims=True) + 1e-12)
    if kind == "model":
        mu = 0.5 * (a.mean() + b.mean())
        a, b = a - mu, b - mu
    else:
        a = a - a.mean(0, keepdims=True)
        b = b - b.mean(0, keepdims=True)
    na, nb = np.linalg.norm(a, axis=0), np.linalg.norm(b, axis=0)
    good = (na > 0) & (nb > 0)
    a = a / np.where(na > 0, na, 1.0)
    b = b / np.where(nb > 0, nb, 1.0)
    return a.astype(np.float32), b.astype(np.float32), good


class Geometry:
    """Pair distances between the valid bins of a map."""

    def __init__(self, valid, nx, ny, bin_cm):
        ix, iy = np.divmod(np.flatnonzero(valid), ny)
        xy = np.stack([ix, iy], 1).astype(np.float32) * bin_cm
        d = np.sqrt(((xy[:, None, :] - xy[None, :, :]) ** 2).sum(-1))
        self.dist = d
        self.kbin = np.rint(d / bin_cm).astype(np.int32)
        self.nk = int(self.kbin.max()) + 1
        self.bin_cm = bin_cm

    def curve(self, c, good):
        w = (good[:, None] & good[None, :]).ravel().astype(np.float64)
        k = self.kbin.ravel()
        n = np.bincount(k, weights=w, minlength=self.nk)
        s = np.bincount(k, weights=c.ravel() * w, minlength=self.nk)
        dm = np.bincount(k, weights=self.dist.ravel() * w, minlength=self.nk)
        ok = n > 0
        return dm[ok] / n[ok], s[ok] / n[ok], n[ok]

    def far_max(self, c, good, cutoff):
        """Largest similarity among far places, three ways.

        `c[i, j]` compares place i in the first half with place j in the
        second, so `c[j, i]` is a second estimate of the same pair from the
        other two half-maps, with independent noise.

        A        mean over reference places of the largest far similarity.
                 Estimation noise raises it.
        A_check  the second estimate read at the place the first one picked.
                 Noise does not raise it, but the pick is partly by noise, so
                 it sits below the largest noise-free similarity.
        A_signal far mean + u * (sd of the noise-free far similarity), with
                 the sd from the covariance of the two estimates and u the
                 number of total sds that A sits above the far mean.
        """
        far = (self.dist > cutoff) & good[:, None] & good[None, :]
        cm = np.where(far, c, -np.inf)
        rows = np.flatnonzero(far.any(1))
        j1 = cm[rows].argmax(1)
        i2 = cm[:, rows].argmax(0)
        naive = np.concatenate([cm[rows, j1], cm[i2, rows]])
        check = np.concatenate([c[j1, rows], c[rows, i2]])
        v1, v2 = c[far], c.T[far]
        mean = float(v1.mean())
        total_sd = float(v1.std())
        cov = float(((v1 - mean) * (v2 - mean)).mean())
        signal_sd = float(np.sqrt(max(cov, 0.0)))
        a = float(naive.mean())
        u = (a - mean) / total_sd
        return dict(A=a, A_sd_over_places=float(naive.std()),
                    A_check=float(check.mean()), A_signal=mean + u * signal_sd,
                    u=u, far_mean=mean, far_total_sd=total_sd,
                    far_signal_sd=signal_sd, n_far=int(far.sum(1).mean()))


def first_crossing(d, c, level):
    """Smallest distance at which the curve is at or below `level`."""
    below = np.flatnonzero(c <= level)
    if len(below) == 0:
        return float("nan")
    i = int(below[0])
    if i == 0:
        return 0.0
    return float(d[i - 1] + (c[i - 1] - level) * (d[i] - d[i - 1]) / (c[i - 1] - c[i]))


def curve_stats(d, c, extent):
    c0 = float(c[0])
    band = (d >= 0.35 * extent) & (d <= 0.7 * extent)
    floor = float(c[band].mean())
    return dict(zero_distance_value=c0, floor=floor,
                w_cm=first_crossing(d, c, 0.5 * c0),
                w_above_floor_cm=first_crossing(d, c, 0.5 * (c0 + floor)),
                zero_crossing_cm=first_crossing(d, c, 0.0),
                cutoff_cm=first_crossing(d, c, floor + 0.05 * (c0 - floor)),
                minimum=float(c.min()))


def similarity_block(ra, rb, geom, extent, kind, rng, n_draws, fractions):
    """Curve, far maximum and radius for all cells and for random subsets."""
    n_cells = ra.shape[0]
    a, b, good = prepare(ra, rb, kind)
    c = a.T @ b
    d, cur, npair = geom.curve(c, good)
    stats = curve_stats(d, cur, extent)
    cutoff = stats["cutoff_cm"]
    out = dict(curve=dict(distance_cm=d.tolist(), similarity=cur.tolist(),
                          n_pairs=npair.tolist()), **stats)
    by_n = []
    for frac in fractions:
        k = max(2, int(round(frac * n_cells)))
        draws = 1 if k == n_cells else n_draws
        rows = []
        for _ in range(draws):
            sel = np.arange(n_cells) if k == n_cells else np.sort(
                rng.choice(n_cells, k, replace=False))
            a, b, good = prepare(ra[sel], rb[sel], kind)
            c = a.T @ b
            dd, cc, _ = geom.curve(c, good)
            fm = geom.far_max(c, good, cutoff)
            st = curve_stats(dd, cc, extent)
            c0 = st["zero_distance_value"]
            rows.append(dict(c0=c0, w=st["w_cm"], **fm,
                             R=first_crossing(dd, cc, fm["A"]),
                             R_check=first_crossing(dd, cc, fm["A_check"]),
                             R_signal=first_crossing(dd, cc, fm["A_signal"]),
                             sd_times_root_n=fm["far_signal_sd"] / c0 * np.sqrt(k),
                             curve=cc.tolist(), d=dd.tolist()))
        agg = dict(n_cells=k, n_draws=draws, n_far_places=rows[0]["n_far"])
        for key in ("c0", "w", "A", "A_check", "A_signal", "R", "R_check",
                    "R_signal", "u", "far_mean", "far_total_sd",
                    "far_signal_sd", "sd_times_root_n"):
            vals = np.array([r[key] for r in rows], dtype=float)
            agg[key] = float(np.nanmean(vals))
            agg[key + "_sd"] = float(np.nanstd(vals))
        agg["A_sd_over_places"] = float(np.mean([r["A_sd_over_places"] for r in rows]))
        agg["mean_curve"] = np.mean([r["curve"] for r in rows], 0).tolist() \
            if len({len(r["curve"]) for r in rows}) == 1 else rows[0]["curve"]
        agg["d"] = rows[0]["d"]
        by_n.append(agg)
    out["by_cell_count"] = by_n
    return out


def plot_session(res, cfg_name, path, label):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, grid, surface = "#0b0b0b", "#898781", "#e1e0d9", "#fcfcfb"
    shades = ["#86b6ef", "#2a78d6", "#0d366b"]
    kinds = [("pearson", "Pearson across cells, rates in Hz"),
             ("model", "One mean rate removed, normalised dot product"),
             ("zcell", "Each cell z-scored over places, then Pearson")]
    fig, axes = plt.subplots(1, 3, figsize=(15, 6.2), facecolor=surface)
    cfg = res["configs"][cfg_name]
    for ax, (kind, title) in zip(axes, kinds):
        blk = cfg["similarity"][kind]
        ax.set_facecolor(surface)
        ax.axhline(0, color="#c3c2b7", lw=1)
        for shade, row in zip(shades, blk["by_cell_count"]):
            d, c = np.array(row["d"]), np.array(row["mean_curve"])
            ax.plot(d, c, color=shade, lw=2,
                    label=f"{row['n_cells']} cells: A = {row['A']:.2f}, "
                          f"R = {row['R']:.0f} cm; noise removed "
                          f"A = {row['A_signal']:.2f}, R = {row['R_signal']:.0f} cm")
            ax.plot([blk["cutoff_cm"], d.max()], [row["A"], row["A"]],
                    color=shade, lw=1, ls=(0, (4, 3)))
            if np.isfinite(row["R"]):
                ax.plot([row["R"]], [row["A"]], "o", ms=8, color=shade,
                        mec=surface, mew=2, zorder=5)
            if np.isfinite(row["R_signal"]):
                ax.plot([row["R_signal"]], [row["A_signal"]], "o", ms=8,
                        mfc=surface, mec=shade, mew=2, zorder=5)
        c0, w = blk["zero_distance_value"], blk["w_cm"]
        if np.isfinite(w):
            ax.plot([w, w], [0, 0.5 * c0], color=ink, lw=1)
            ax.plot([0, w], [0.5 * c0, 0.5 * c0], color=ink, lw=1)
            ax.annotate(f"w = {w:.0f} cm", (w, 0), xytext=(4, 5),
                        textcoords="offset points", color=ink, fontsize=10)
        ax.set_title(title, fontsize=11, color=ink, loc="left")
        ax.set_xlabel("Distance between the two places (cm)", color=ink)
        ax.set_xlim(0, 0.75 * res["E_cm"])
        ax.grid(True, color=grid, lw=0.6)
        ax.tick_params(colors=muted)
        for sp in ax.spines.values():
            sp.set_color("#c3c2b7")
        ax.legend(frameon=False, fontsize=8.5, loc="upper left",
                  bbox_to_anchor=(0.0, -0.16), labelcolor=ink)
    axes[0].set_ylabel("Similarity between halves of the session", color=ink)
    fig.suptitle(
        f"{label}: {cfg['bin_cm']:g} cm bins, Gaussian smoothing "
        f"{cfg['sigma_cm']:g} cm, speed above {res['speed_min_cm_s']:g} cm/s\n"
        "Dashed: far maximum A as measured, drawn from the far cutoff. "
        "Filled dot: radius R as measured. Open dot: R with the far maximum "
        "after its noise part is removed.",
        fontsize=11, color=ink, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("extract")
    ap.add_argument("out_dir")
    ap.add_argument("--label", required=True)
    ap.add_argument("--emb-dir", required=True)
    ap.add_argument("--speed", type=float, default=10.0)
    ap.add_argument("--draws", type=int, default=10)
    ap.add_argument("--configs", default="4:8,4:4,10:0")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--block-s", type=float, default=BLOCK_S,
                    help="length of the alternating time blocks that make the halves")
    ap.add_argument("--replot", action="store_true",
                    help="redraw the figures from OUT_DIR/LABEL.json and stop")
    args = ap.parse_args()
    if args.replot:
        with open(os.path.join(args.out_dir, f"{args.label}.json")) as fh:
            res = json.load(fh)
        for name in res["configs"]:
            plot_session(res, name, os.path.join(
                args.out_dir, f"{args.label}_{name}.png"), args.label)
        return
    sys.path.insert(0, args.emb_dir)
    import emb

    rng = np.random.default_rng(args.seed)
    s = load_session(args.extract)
    units, rate, ttp, unit_info = select_units(s)
    extent = float(np.hypot(s["width"], s["height"]))
    res = dict(label=args.label, experiment=s["experiment"],
               arena_cm=[s["width"], s["height"]], E_cm=extent,
               duration_min=float((s["t"][-1] - s["t"][0]) / 60),
               moving_share=float((s["speed"] > args.speed).mean()),
               speed_min_cm_s=args.speed, block_s=args.block_s, units=unit_info,
               configs={})
    res["units"]["mean_rate_hz_quartiles"] = np.quantile(
        rate[units], [0.25, 0.5, 0.75]).round(3).tolist()

    for spec in args.configs.split(","):
        bin_cm, sigma_cm = (float(v) for v in spec.split(":"))
        name = f"bin{bin_cm:g}_sigma{sigma_cm:g}"
        counts, occ, nx, ny = bin_maps(s, units, bin_cm, args.speed, args.block_s)
        sig = sigma_cm / bin_cm
        # Occupancy floor: 0.1 s per half within a 10 cm square, scaled to the bin.
        floor_half = 0.1 * (bin_cm / 10.0) ** 2 if sig > 0 else 0.3
        full, valid_full = smooth_rate(counts.sum(0), occ.sum(0), nx, ny, sig,
                                       2 * floor_half)
        ra, va = smooth_rate(counts[0], occ[0], nx, ny, sig, floor_half)
        rb, vb = smooth_rate(counts[1], occ[1], nx, ny, sig, floor_half)
        valid = va & vb & valid_full
        valid_area = float(valid.sum() * bin_cm ** 2)
        cfg = dict(bin_cm=bin_cm, sigma_cm=sigma_cm,
                   valid_share_of_arena=float(valid.mean()),
                   valid_area_m2=valid_area / 1e4,
                   median_occupancy_s_per_bin_per_half=float(
                       np.median(occ[:, valid])))

        za = ra[:, valid] - ra[:, valid].mean(1, keepdims=True)
        zb = rb[:, valid] - rb[:, valid].mean(1, keepdims=True)
        den = np.sqrt((za ** 2).sum(1) * (zb ** 2).sum(1))
        stab = np.where(den > 0, (za * zb).sum(1) / np.where(den > 0, den, 1), 0.0)
        cfg["half_map_correlation_quartiles"] = np.quantile(
            stab, [0.25, 0.5, 0.75]).round(3).tolist()

        if sig > 0:
            fields = {}
            for mode in ("peak20", "peak10", "floor1", "peak20_floor1"):
                areas = detect_fields(full, valid, nx, ny, bin_cm, mode, (ra, rb))
                loose = detect_fields(full, valid, nx, ny, bin_cm, mode)
                stable = [i for i in range(len(units))
                          if stab[i] >= 0.25 and areas[i]]
                fields[mode] = dict(
                    all_cells=field_summary(areas, valid_area, emb),
                    all_cells_one_map=field_summary(loose, valid_area, emb),
                    stable_cells=field_summary(areas, valid_area, emb, stable))
                if mode == "peak20":
                    stable_main = np.array(stable, dtype=int)
            cfg["fields"] = fields
        else:
            stable_main = np.flatnonzero(stab >= 0.25)
        cfg["n_stable_cells"] = int(len(stable_main))

        geom = Geometry(valid, nx, ny, bin_cm)
        sim = {}
        for kind in ("pearson", "model", "zcell"):
            sim[kind] = similarity_block(ra[:, valid], rb[:, valid], geom, extent,
                                         kind, rng, args.draws, (0.25, 0.5, 1.0))
        cfg["similarity"] = sim
        cfg["similarity_stable_cells"] = {
            kind: similarity_block(ra[stable_main][:, valid],
                                   rb[stable_main][:, valid], geom, extent, kind,
                                   rng, 1, (1.0,))
            for kind in ("pearson", "zcell")} if len(stable_main) >= 8 else {}

        # Model prediction for this arena from the field statistics.
        if sig > 0:
            for mode, blk in cfg["fields"].items():
                fs = blk["all_cells"]
                if "theta" not in fs:
                    continue
                pred = []
                for row in sim["model"]["by_cell_count"]:
                    try:
                        p = emb.radius_threshold(fs["theta"], row["n_cells"],
                                                 fs["r_cm"], L=np.sqrt(valid_area))
                        pred.append(dict(n_cells=row["n_cells"], A=p["A"],
                                         R_cm=p["R_over_r"] * fs["r_cm"]))
                    except Exception as exc:
                        pred.append(dict(n_cells=row["n_cells"], error=str(exc)))
                fs["model_w_cm"] = fs["model_w_over_r"] * fs["r_cm"]
                fs["model_radius"] = pred
        res["configs"][name] = cfg
        del geom

    os.makedirs(args.out_dir, exist_ok=True)
    for name in res["configs"]:
        plot_session(res, name, os.path.join(args.out_dir, f"{args.label}_{name}.png"),
                     args.label)
    with open(os.path.join(args.out_dir, f"{args.label}.json"), "w") as fh:
        json.dump(res, fh)
    print(json.dumps({k: v for k, v in res.items() if k != "configs"}))
    for name, cfg in res["configs"].items():
        print(name, "valid share", round(cfg["valid_share_of_arena"], 3),
              "stable", cfg["n_stable_cells"])
        for mode, blk in cfg.get("fields", {}).items():
            fs = blk["all_cells"]
            keys = ("n_fields", "cells_with_field", "field_diameter_cm",
                    "median_field_area_cm2", "fields_per_cell", "active_share",
                    "theta", "r_cm", "model_w_cm")
            print("  fields", mode, [round(fs.get(k, float("nan")), 2) for k in keys],
                  "model A,R", [(round(q.get("A", float("nan")), 2),
                                 round(q.get("R_cm", float("nan")), 1))
                                for q in fs.get("model_radius", [])])
        for kind, blk in cfg["similarity"].items():
            print("  sim", kind, {k: round(v, 2) for k, v in blk.items()
                                  if isinstance(v, float)})
            for row in blk["by_cell_count"]:
                keys = ("n_cells", "c0", "w", "A", "A_check", "A_signal", "R",
                        "R_check", "R_signal", "sd_times_root_n")
                print("     ", [round(row[k], 2) for k in keys])


if __name__ == "__main__":
    main()
