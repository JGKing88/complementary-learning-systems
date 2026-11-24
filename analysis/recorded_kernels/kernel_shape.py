"""Compare the measured similarity curve with the thresholded-Gaussian kernel.

Usage: python -I kernel_shape.py RESULTS_DIR --emb-dir DIR [MAPS]

For each session the measured curve (each cell z-scored, between halves) is
divided by its zero-distance value and read at multiples of its own half-height
distance w. The model curve is kappa_theta(exp(-d^2 / 2 r^2)) with theta from
the fields (20% of peak, 4 cm bins, 8 cm smoothing) and r chosen so the model
has the same w. Writes RESULTS_DIR/kernel_shape_<MAPS>.csv.
"""
import csv
import glob
import json
import os
import sys

import numpy as np


def main():
    out_dir = sys.argv[1]
    emb_dir = sys.argv[sys.argv.index("--emb-dir") + 1]
    rest = [a for a in sys.argv[2:] if a not in ("--emb-dir", emb_dir)]
    maps = rest[0] if rest else "bin4_sigma8"
    sys.path.insert(0, emb_dir)
    import emb

    mult = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0]
    rows = []
    for path in sorted(glob.glob(os.path.join(out_dir, "tanni_*.json"))):
        res = json.load(open(path))
        theta = res["configs"]["bin4_sigma8"]["fields"]["peak20"]["all_cells"]["theta"]
        blk = res["configs"][maps]["similarity"]["zcell"]
        d = np.array(blk["curve"]["distance_cm"])
        c = np.array(blk["curve"]["similarity"]) / blk["zero_distance_value"]
        w = blk["w_cm"]
        tm = emb.ThresholdMap(theta)
        r = w / tm.w_over_r()
        row = dict(session=res["label"], maps=maps, theta=theta, w_cm=w,
                   r_matched_cm=r)
        for m in mult:
            row[f"data_{m}w"] = float(np.interp(m * w, d, c))
            row[f"model_{m}w"] = float(tm.pearson(np.exp(-(m * w) ** 2 / (2 * r * r))))
            row[f"gauss_{m}w"] = float(0.5 ** (m * m))
        rows.append(row)
        print(res["label"], maps, f"theta {theta:.2f} w {w:.1f}")
        print("   d/w   ", " ".join(f"{m:6.1f}" for m in mult))
        print("   data  ", " ".join(f"{row[f'data_{m}w']:6.2f}" for m in mult))
        print("   model ", " ".join(f"{row[f'model_{m}w']:6.2f}" for m in mult))
        print("   gauss ", " ".join(f"{row[f'gauss_{m}w']:6.2f}" for m in mult))
    with open(os.path.join(out_dir, f"kernel_shape_{maps}.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


if __name__ == "__main__":
    main()
