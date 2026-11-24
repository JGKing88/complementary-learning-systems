"""Print and save the one-row-per-session table for a chosen map setting.

Usage: python -I main_table.py RESULTS_DIR [MAPS] [FIELD_RULE]

MAPS defaults to bin4_sigma8 and FIELD_RULE to peak20. Lengths are in cm.
Writes RESULTS_DIR/main_table_<MAPS>_<FIELD_RULE>.csv.
"""
import csv
import glob
import json
import os
import sys


def main():
    out_dir = sys.argv[1]
    maps = sys.argv[2] if len(sys.argv) > 2 else "bin4_sigma8"
    rule = sys.argv[3] if len(sys.argv) > 3 else "peak20"
    rows = []
    for path in sorted(glob.glob(os.path.join(out_dir, "tanni_*.json"))):
        res = json.load(open(path))
        cfg = res["configs"][maps]
        extent = res["E_cm"]
        row = dict(session=res["label"], E=extent,
                   n_cells=res["units"]["n_putative_pyramidal"])
        fmaps = maps if "fields" in cfg else "bin4_sigma8"
        fs = res["configs"][fmaps]["fields"][rule]["all_cells"]
        row.update(field_maps=fmaps, cells_with_field=fs["cells_with_field"],
                   field_diameter=fs["field_diameter_cm"],
                   median_field_diameter=2 * (fs["median_field_area_cm2"] / 3.14159265) ** 0.5,
                   fields_per_cell=fs["fields_per_cell"],
                   active_share=fs["active_share"], theta=fs["theta"],
                   r=fs["r_cm"], model_w=fs["model_w_cm"])
        z, p = cfg["similarity"]["zcell"], cfg["similarity"]["pearson"]
        row.update(c0_z=z["zero_distance_value"], w_z=z["w_cm"],
                   zero_crossing_z=z["zero_crossing_cm"], cutoff_z=z["cutoff_cm"],
                   c0_pearson=p["zero_distance_value"], floor_pearson=p["floor"],
                   w_pearson=p["w_cm"], w_pearson_above_floor=p["w_above_floor_cm"])
        for kind, blk in (("z", z), ("p", p)):
            for by, pred in zip(blk["by_cell_count"], fs["model_radius"]):
                n = by["n_cells"]
                tag = f"{kind}_n{n}"
                row[f"A_{tag}"] = by["A"]
                row[f"A_over_c0_{tag}"] = by["A"] / by["c0"]
                row[f"A_check_over_c0_{tag}"] = by["A_check"] / by["c0"]
                row[f"A_signal_over_c0_{tag}"] = by["A_signal"] / by["c0"]
                row[f"R_{tag}"] = by["R"]
                row[f"R_signal_{tag}"] = by["R_signal"]
                row[f"R_check_{tag}"] = by["R_check"]
                row[f"sd_root_n_{tag}"] = by["sd_times_root_n"]
                if kind == "z":
                    row[f"model_A_n{n}"] = pred.get("A")
                    row[f"model_R_n{n}"] = pred.get("R_cm")
        full = z["by_cell_count"][-1]
        row.update(w_over_r=z["w_cm"] / fs["r_cm"], w_over_E=z["w_cm"] / extent,
                   R_over_r=full["R"] / fs["r_cm"],
                   R_signal_over_r=full["R_signal"] / fs["r_cm"],
                   R_over_w=full["R"] / z["w_cm"],
                   R_signal_over_w=full["R_signal"] / z["w_cm"],
                   R_over_E=full["R"] / extent,
                   R_signal_over_E=full["R_signal"] / extent,
                   field_over_2w=fs["field_diameter_cm"] / (2 * z["w_cm"]))
        rows.append(row)
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(os.path.join(out_dir, f"main_table_{maps}_{rule}.csv"), "w",
              newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=keys)
        wr.writeheader()
        wr.writerows(rows)
    for r in rows:
        print(r["session"])
        for k, v in r.items():
            if k == "session":
                continue
            print(f"   {k} = {v:.3g}" if isinstance(v, float) else f"   {k} = {v}")


if __name__ == "__main__":
    main()
