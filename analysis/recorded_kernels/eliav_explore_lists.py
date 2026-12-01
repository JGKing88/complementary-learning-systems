"""Checks on how the public Eliav et al. (2021) lists are built.

Usage: python -I eliav_explore_lists.py DATA_DIR

DATA_DIR holds Fig_2.mat, Fig_3.mat and Fig_4.mat (Zenodo record 4646727).
The script prints, and writes nothing:

1. whether the pooled field-size list splits into cell-directions (it tests
   the split against the published coverage per cell-direction);
2. what the published field size and gap are, tested on the example cells of
   Fig. 2A, which come with a rate map, spike positions and field edges.
"""
import os
import sys

import numpy as np
from scipy.io import loadmat


def load(data_dir):
    f2 = loadmat(os.path.join(data_dir, "Fig_2.mat"))["fig_data"][0, 0]
    f3 = loadmat(os.path.join(data_dir, "Fig_3.mat"))["fig_data"][0, 0]
    f4 = loadmat(os.path.join(data_dir, "Fig_4.mat"))["fig_data"][0, 0]
    return f2, f3, f4


def edges_at(fr, peak_ix, href):
    """Eliav's fields_calc_width_edges in bin units (0-based), NaN-aware."""
    peak = fr[peak_ix]
    lvl = peak * href
    right = fr[peak_ix + 1:]
    ind = np.flatnonzero(right - lvl <= 0)
    if ind.size:
        i = peak_ix + 1 + ind[0]
        loc_r = (i - 1) + (lvl - fr[i - 1]) / (fr[i] - fr[i - 1])
    else:
        ok = np.flatnonzero(~np.isnan(right))
        loc_r = peak_ix + 1 + (ok[-1] if ok.size else 0)
    left = fr[:peak_ix]
    ind = np.flatnonzero(left - lvl <= 0)
    if ind.size:
        i = ind[-1]
        loc_l = i + (lvl - fr[i]) / (fr[i + 1] - fr[i])
    else:
        ok = np.flatnonzero(~np.isnan(left))
        loc_l = ok[0] if ok.size else peak_ix - 1
    return loc_l, loc_r


def main():
    data_dir = sys.argv[1]
    f2, f3, f4 = load(data_dir)
    nf2 = f2["panel_G"][0, 0]["number_of_fields_per_direction"].ravel().astype(int)
    size = f2["panel_H"][0, 0]["fields_size"].ravel()
    cov_m = f2["panel_D"][0, 0]["coverage_in_meters"].ravel()
    gaps = f3["panel_C"][0, 0]["gaps_between_fields"].ravel()
    nf4 = f4["panel_B"][0, 0]["number_of_fields_per_direction"][0, 0].ravel().astype(int)
    size4 = f4["panel_C"][0, 0]["fields_size"][0, 0].ravel()
    ratio = f2["panel_J"][0, 0]["fields_size_ratio_largest_to_smallest"].ravel()
    ratio1 = f4["panel_D"][0, 0]["fields_size_ratio_including_single_fields"][0, 0].ravel()

    print("== 1. do the lists split into cell-directions? ==")
    print("fields", size.size, "sum nf2", nf2.sum(), "sum nf4", nf4.sum(),
          "Fig2 and Fig4 size lists equal:", np.array_equal(size, size4))
    print("nf2 head", nf2[:12].tolist())
    print("nf4 head", nf4[:12].tolist())
    print("same multiset of counts:", np.array_equal(np.sort(nf2), np.sort(nf4)))
    for name, nf in (("Fig2 order", nf2), ("Fig4 order", nf4)):
        parts = np.split(size, np.cumsum(nf)[:-1])
        sums = np.array([p.sum() for p in parts])
        err = np.abs(np.sort(sums) - np.sort(cov_m))
        print(f"split by {name}: sorted sum of sizes against sorted coverage, "
              f"max abs diff {err.max():.4f} m, median {np.median(err):.4f} m; "
              f"first sums {np.round(sums[:4], 3).tolist()} coverage head "
              f"{np.round(cov_m[:4], 3).tolist()}")
    print("ratio list: n", ratio.size, "incl. single", ratio1.size)
    for name, nf in (("Fig2 order", nf2), ("Fig4 order", nf4)):
        parts = np.split(size, np.cumsum(nf)[:-1])
        rr = np.array([p.max() / p.min() for p in parts if p.size >= 2])
        print(f"split by {name}: cell-directions with >=2 fields {rr.size}; "
              f"ratio head {np.round(rr[:6], 3).tolist()} "
              f"published head {np.round(ratio[:6], 3).tolist()}")

    print("== 2. what are the published field size and gap? ==")
    print("gaps: n", gaps.size, "= fields - cell-directions:", size.size - nf2.size,
          "min", gaps.min(), "max", gaps.max(), "mean", round(gaps.mean(), 3))
    q = gaps / 0.2
    print("gaps are multiples of 0.2 m: max |g/0.2 - round|",
          float(np.abs(q - np.rint(q)).max()))
    q = size / 0.2
    print("sizes are multiples of 0.2 m: share within 1e-6",
          float((np.abs(q - np.rint(q)) < 1e-6).mean()))
    cells = f2["panel_A"][0, 0]["cells"].ravel()
    for ic, c in enumerate(cells):
        for d in range(2):
            ed = c["fields_edges"].ravel()[d]
            if ed.size == 0:
                print(f"cell {ic} dir {d}: no fields")
                continue
            ed = np.atleast_2d(ed)
            m = c["maps"].ravel()[d]
            pos, fr = m["position"].ravel(), m["FR"].ravel()
            spk = c["rasters"].ravel()[d]["position"].ravel()
            w = ed[:, 1] - ed[:, 0]
            found = [bool(np.any(np.abs(size - x) < 1e-3)) for x in w]
            egap = ed[1:, 0] - ed[:-1, 1]
            pk, w20, w595 = [], [], []
            for a, b in ed:
                ix = np.flatnonzero((pos >= a) & (pos <= b))
                if ix.size == 0:
                    pk.append(np.nan); w20.append(np.nan); w595.append(np.nan)
                    continue
                p = ix[np.nanargmax(fr[ix])]
                pk.append(pos[p])
                lo, hi = edges_at(fr, p, 0.2)
                w20.append((hi - lo) * 0.2)
                s = spk[(spk >= a) & (spk <= b)]
                w595.append(np.ptp(np.percentile(s, [5, 95])) if s.size else np.nan)
            pk = np.array(pk)
            pgap = np.diff(pk)
            gfound_e = [bool(np.any(np.abs(gaps - x) < 1e-3)) for x in egap]
            gfound_p = [bool(np.any(np.abs(gaps - x) < 1e-3)) for x in pgap]
            # gap as a count of bins strictly between the two fields
            bgap = []
            for k in range(len(ed) - 1):
                nb = np.sum((pos > ed[k, 1]) & (pos < ed[k + 1, 0]))
                bgap.append(nb * 0.2)
            gfound_b = [bool(np.any(np.abs(gaps - x) < 1e-3)) for x in bgap]
            print(f"cell {ic} dir {d}: n={len(w)} widths {np.round(w, 3).tolist()}")
            print(f"    width in size list: {sum(found)}/{len(found)}; "
                  f"20%-of-peak width from map {np.round(w20, 3).tolist()}")
            print(f"    5-95% of spikes inside the edges {np.round(w595, 3).tolist()}")
            print(f"    edge gaps {np.round(egap, 3).tolist()} in gap list {sum(gfound_e)}/{len(egap)}")
            print(f"    peak gaps {np.round(pgap, 3).tolist()} in gap list {sum(gfound_p)}/{len(pgap)}")
            print(f"    bin gaps  {np.round(bgap, 3).tolist()} in gap list {sum(gfound_b)}/{len(bgap)}")
            print(f"    valid map from {pos[~np.isnan(fr)].min():.1f} to "
                  f"{pos[~np.isnan(fr)].max():.1f} m; peak FR {np.nanmax(fr):.2f}; "
                  f"share of valid bins with FR>0.5: {np.nanmean(fr[~np.isnan(fr)] > 0.5):.3f}, "
                  f"FR>0: {np.nanmean(fr[~np.isnan(fr)] > 0):.3f}")


def runs(mask):
    """Lengths of the runs of True in a 1D boolean array."""
    d = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return np.flatnonzero(d == -1) - np.flatnonzero(d == 1)


def more():
    """3. order of the gap list, ends of the track, the size rule on isolated
    fields, in-field peak rates, and Mainali's field rule on the example maps."""
    data_dir = sys.argv[1]
    f2, f3, f4 = load(data_dir)
    size = f2["panel_H"][0, 0]["fields_size"].ravel()
    cov_m = f2["panel_D"][0, 0]["coverage_in_meters"].ravel()
    cov_p = f2["panel_D"][0, 0]["coverage_in_prc"].ravel()
    gaps = f3["panel_C"][0, 0]["gaps_between_fields"].ravel()
    nf4 = f4["panel_B"][0, 0]["number_of_fields_per_direction"][0, 0].ravel().astype(int)
    print("== 3. more ==")
    r = cov_m / cov_p
    print("coverage_m / coverage_share: min", r.min(), "max", r.max())
    starts = np.concatenate([[0], np.cumsum(nf4)[:-1]])
    gstarts = np.concatenate([[0], np.cumsum(nf4 - 1)[:-1]])
    span = np.array([gaps[a:a + n - 1].sum() for a, n in zip(gstarts, nf4)])
    print("gap list split by (n-1) in the Fig. 4 order: largest first-to-last "
          f"peak distance {span.max():.1f} m, 99th pct {np.quantile(span, 0.99):.1f}")
    nf2 = f2["panel_G"][0, 0]["number_of_fields_per_direction"].ravel().astype(int)
    g2 = np.concatenate([[0], np.cumsum(nf2 - 1)[:-1]])
    span2 = np.array([gaps[a:a + n - 1].sum() for a, n in zip(g2, nf2)])
    print("gap list split by (n-1) in the Fig. 2G order: largest first-to-last "
          f"peak distance {span2.max():.1f} m, 99th pct {np.quantile(span2, 0.99):.1f}")
    cells = f2["panel_A"][0, 0]["cells"].ravel()
    all_pk, all_pkfr, lo_valid, hi_valid = [], [], [], []
    m_w, m_g, m_share, e_w = [], [], [], []
    iso = []
    for ic, c in enumerate(cells):
        for d in range(2):
            m = c["maps"].ravel()[d]
            pos, fr = m["position"].ravel(), m["FR"].ravel()
            ok = ~np.isnan(fr)
            lo_valid.append(pos[ok].min()); hi_valid.append(pos[ok].max())
            # Mainali's rule on this map: rectify at 0.5 Hz, runs of non-zero rate
            v = np.maximum(fr[ok] - 0.5, 0) != 0
            m_w.append(runs(v) * 0.2); m_g.append(runs(~v) * 0.2); m_share.append(v.mean())
            ed = c["fields_edges"].ravel()[d]
            if ed.size == 0:
                continue
            ed = np.atleast_2d(ed)
            e_w.append(ed[:, 1] - ed[:, 0])
            spk = c["rasters"].ravel()[d]["position"].ravel()
            w = ed[:, 1] - ed[:, 0]
            # locate this cell-direction in the pooled lists
            hit = [k for k, (a, n) in enumerate(zip(starts, nf4))
                   if n == len(w) and np.allclose(size[a:a + n], w, atol=1e-3)]
            pk = []
            for a, b in ed:
                ix = np.flatnonzero((pos >= a) & (pos <= b))
                p = ix[np.nanargmax(fr[ix])]
                pk.append(pos[p]); all_pkfr.append(fr[p])
                if len(ed) == 1 or True:
                    lo, hi = edges_at(fr, p, 0.2)
                    a20, b20 = (lo + 0.5) * 0.2, (hi + 0.5) * 0.2
                    s = spk[(spk >= a20) & (spk <= b20)]
                    if s.size:
                        q = np.percentile(s, [5, 95])
                        iso.append((ic, d, a, b, q[0], q[1], a20, b20))
            pk = np.array(pk)
            all_pk.extend(pk.tolist())
            msg = "not found"
            if hit:
                k = hit[0]
                g = gaps[gstarts[k]:gstarts[k] + nf4[k] - 1]
                msg = (f"index {k} in the Fig. 4 order; gap block equals the peak "
                       f"distances: {bool(len(g) == len(pk) - 1 and np.allclose(g, np.diff(pk), atol=1e-6))}")
            print(f"cell {ic} dir {d}: {msg}; first peak {pk.min():.1f} last {pk.max():.1f}")
    all_pk = np.array(all_pk); all_pkfr = np.array(all_pkfr)
    print("valid map starts", np.round(np.unique(lo_valid), 1).tolist(),
          "ends", np.round(np.unique(hi_valid), 1).tolist(),
          "median length", float(np.median(np.array(hi_valid) - np.array(lo_valid)) + 0.2))
    print(f"example fields: {all_pk.size}; peak positions from {all_pk.min():.1f} to "
          f"{all_pk.max():.1f} m; peaks outside [10, 187.5]: "
          f"{int(np.sum((all_pk < 10) | (all_pk > 187.5)))}")
    print("in-field peak rate (Hz) of example fields: min %.2f, quantiles 10/25/50/75/90 %s, mean %.2f"
          % (all_pkfr.min(), np.round(np.quantile(all_pkfr, [.1, .25, .5, .75, .9]), 2).tolist(),
             all_pkfr.mean()))
    iso = np.array(iso)
    da, db = iso[:, 4] - iso[:, 2], iso[:, 5] - iso[:, 3]
    exact = (np.abs(da) < 0.02) & (np.abs(db) < 0.02)
    print(f"size rule: published edges equal the 5th and 95th percentile of the spikes "
          f"inside the 20%-of-peak edges (no neighbour clipping here) for "
          f"{int(exact.sum())}/{len(iso)} example fields; median |diff| "
          f"{np.median(np.abs(np.concatenate([da, db]))):.4f} m")
    mw, mg, ew = np.concatenate(m_w), np.concatenate(m_g), np.concatenate(e_w)
    print(f"Mainali's rule on the {len(m_w)} example maps (rectify at 0.5 Hz, runs of "
          f"non-zero rate): {mw.size} runs, mean {mw.mean():.2f} m, median "
          f"{np.median(mw):.2f} m; zero runs mean {mg.mean():.2f} m; non-zero share "
          f"{np.mean(m_share):.3f} (per map {np.round(m_share, 2).tolist()})")
    print(f"Eliav's published fields on the same maps: {ew.size} fields, mean "
          f"{ew.mean():.2f} m, median {np.median(ew):.2f} m, sum/track share "
          f"{ew.sum() / (len(m_w) * 185.8):.3f}")


if __name__ == "__main__":
    main()
    more()
