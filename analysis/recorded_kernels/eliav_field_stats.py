"""Field statistics of bat CA1 cells in the 200 m tunnel (Eliav et al. 2021).

Usage: python -I eliav_field_stats.py DATA_DIR OUT.json --emb-dir DIR

DATA_DIR holds Fig_2.mat and Fig_3.mat from Zenodo record 4646727. The files
give, for the 331 significant cell-directions, the number of fields, the track
length covered and every field size and gap. Cells without a field are not in
the files, so the active share here is among place cells only.
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy.io import loadmat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir")
    ap.add_argument("out")
    ap.add_argument("--emb-dir", required=True)
    args = ap.parse_args()
    sys.path.insert(0, args.emb_dir)
    import emb

    f2 = loadmat(os.path.join(args.data_dir, "Fig_2.mat"))["fig_data"][0, 0]
    f3 = loadmat(os.path.join(args.data_dir, "Fig_3.mat"))["fig_data"][0, 0]
    n_fields = f2["panel_G"][0, 0]["number_of_fields_per_direction"].ravel().astype(float)
    size = f2["panel_H"][0, 0]["fields_size"].ravel()
    cover_m = f2["panel_D"][0, 0]["coverage_in_meters"].ravel()
    cover_pc = f2["panel_D"][0, 0]["coverage_in_prc"].ravel()
    gaps = f3["panel_C"][0, 0]["gaps_between_fields"].ravel()

    # The file stores the share as a fraction of the 177.5 m analysed.
    if cover_pc.max() > 1.0:
        cover_pc = cover_pc / 100.0
    track = float(np.median(cover_m / cover_pc))
    out = dict(n_cell_directions=int(len(n_fields)), n_fields=int(len(size)),
               track_length_from_coverage_m=track,
               mean_field_size_m=float(size.mean()),
               median_field_size_m=float(np.median(size)),
               field_size_quantiles_m=np.quantile(size, [0.05, 0.25, 0.75, 0.95]).tolist(),
               fields_per_cell_direction=float(n_fields.mean()),
               mean_coverage_share=float(cover_pc.mean()),
               mean_gap_m=float(gaps.mean()), median_gap_m=float(np.median(gaps)))
    for name, share in (("from_coverage", out["mean_coverage_share"]),
                        ("from_size_times_density",
                         size.mean() * n_fields.mean() / track)):
        theta = float(emb.QINV(share))
        r = float(size.mean() / emb.field_length_1d(theta))
        tm = emb.ThresholdMap(theta)
        out[name] = dict(active_share=float(share), theta=theta, r_m=r,
                         model_w_over_r=tm.w_over_r(),
                         model_w_m=tm.w_over_r() * r)
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
