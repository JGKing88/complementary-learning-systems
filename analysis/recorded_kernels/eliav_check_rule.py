"""Test the reimplemented field rule of ``eliav_fit_predict.py`` on real maps.

Usage: python -I eliav_check_rule.py DATA_DIR [OUT.json]

The nine example cells of Fig. 2A (Fig_2.mat, Zenodo record 4646727) come with
a rate map and the published field edges for each direction. The script runs
``stage_a`` and ``stage_b`` on those maps with a 1 Hz minimum peak and compares
the fields it finds with the published ones. A published field also passed
tests the rule here does not have (10 spikes, stability over flights, a local
shuffle), so the rule should find every published field plus some extra ones.
The size here comes from the mass of the smoothed map, the published size from
spike positions.
"""
import json
import os
import sys

import numpy as np
from scipy.io import loadmat

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eliav_fit_predict as efp  # noqa: E402


def main():
    data_dir = sys.argv[1]
    f2 = loadmat(os.path.join(data_dir, "Fig_2.mat"))["fig_data"][0, 0]
    cells = f2["panel_A"][0, 0]["cells"].ravel()
    n_pub = n_found = n_cand = 0
    ratio, extra_peak, pub_peak, missed = [], [], [], []
    for ic, c in enumerate(cells):
        for d in range(2):
            m = c["maps"].ravel()[d]
            pos, fr = m["position"].ravel(), m["FR"].ravel()
            ok = np.flatnonzero(~np.isnan(fr))
            lo, hi = ok[0], ok[-1] + 1
            f = fr[lo:hi][None, :].astype(np.float64)
            x0 = pos[lo] - efp.BIN / 2
            A = efp.stage_a(f)
            F = efp.stage_b(A, f, f, 1.0)
            cand_pos = F["pos"] + x0
            ed = c["fields_edges"].ravel()[d]
            ed = np.atleast_2d(ed) if ed.size else np.zeros((0, 2))
            used = np.zeros(cand_pos.size, bool)
            for a, b in ed:
                n_pub += 1
                inside = np.flatnonzero((cand_pos >= a) & (cand_pos <= b) & ~used)
                if inside.size == 0:
                    missed.append((ic, d, round(float(a), 2), round(float(b), 2)))
                    continue
                j = inside[np.argmax(F["height"][inside])]
                used[j] = True
                n_found += 1
                ratio.append(F["size"][j] / (b - a))
                pub_peak.append(F["height"][j])
            n_cand += cand_pos.size
            extra_peak.extend(F["height"][~used].tolist())
    ratio, extra_peak, pub_peak = map(np.array, (ratio, extra_peak, pub_peak))
    out = dict(
        published_fields=n_pub, published_fields_found=n_found, candidates=n_cand,
        extra_candidates=int(extra_peak.size), missed=missed,
        size_ratio_rule_over_published=dict(
            median=float(np.median(ratio)), q10=float(np.quantile(ratio, .1)),
            q90=float(np.quantile(ratio, .9)), mean=float(ratio.mean()),
            share_within_20pct=float((np.abs(ratio - 1) < 0.2).mean())),
        peak_hz_of_published=np.quantile(pub_peak, [.1, .5, .9]).round(2).tolist(),
        peak_hz_of_extra=(np.quantile(extra_peak, [.1, .5, .9]).round(2).tolist()
                          if extra_peak.size else []),
        extra_share_of_candidates=float(extra_peak.size / max(n_cand, 1)),
    )
    print(json.dumps(out, indent=1))
    if len(sys.argv) > 2:
        with open(sys.argv[2], "w") as fh:
            json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
