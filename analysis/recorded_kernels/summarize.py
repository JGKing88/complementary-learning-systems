"""Collect the per-session JSON files of `analyze_arena.py` into two tables.

Usage: python -I summarize.py RESULTS_DIR

Writes RESULTS_DIR/summary_similarity.csv (one row per session, map setting,
similarity and cell count) and RESULTS_DIR/summary_fields.csv (one row per
session, map setting, field rule and cell set), and prints the main rows.
"""
import csv
import glob
import json
import os
import sys

SIM_KEYS = ("c0", "w", "A", "A_check", "A_signal", "R", "R_check", "R_signal",
            "u", "far_mean", "far_total_sd", "far_signal_sd", "sd_times_root_n")
FIELD_KEYS = ("n_cells", "n_fields", "cells_with_field", "mean_field_area_cm2",
              "median_field_area_cm2", "field_diameter_cm",
              "mean_of_field_diameters_cm", "fields_per_cell",
              "fields_per_m2_per_cell", "active_share", "theta", "r_cm",
              "model_w_over_r", "model_w_cm")


def main():
    out_dir = sys.argv[1]
    sims, fields = [], []
    for path in sorted(glob.glob(os.path.join(out_dir, "tanni_*.json"))):
        res = json.load(open(path))
        extent = res["E_cm"]
        for cfg_name, cfg in res["configs"].items():
            for mode, blk in cfg.get("fields", {}).items():
                for pop, fs in blk.items():
                    row = dict(session=res["label"], maps=cfg_name, rule=mode,
                               cells=pop)
                    row.update({k: fs.get(k, "") for k in FIELD_KEYS})
                    for q in fs.get("model_radius", []):
                        row[f"model_A_n{q['n_cells']}"] = q.get("A", "")
                        row[f"model_R_cm_n{q['n_cells']}"] = q.get("R_cm", "")
                    fields.append(row)
            for kind, blk in cfg["similarity"].items():
                for by in blk["by_cell_count"]:
                    row = dict(session=res["label"], maps=cfg_name, similarity=kind,
                               E_cm=extent, n_cells=by["n_cells"],
                               n_draws=by["n_draws"],
                               floor=blk["floor"],
                               w_above_floor_cm=blk["w_above_floor_cm"],
                               zero_crossing_cm=blk["zero_crossing_cm"],
                               far_cutoff_cm=blk["cutoff_cm"],
                               n_far_places=by["n_far_places"])
                    for k in SIM_KEYS:
                        row[k] = by[k]
                        row[k + "_sd"] = by[k + "_sd"]
                    row["w_over_E"] = by["w"] / extent
                    row["R_over_E"] = by["R"] / extent
                    row["R_signal_over_E"] = by["R_signal"] / extent
                    row["R_over_w"] = by["R"] / by["w"]
                    row["R_signal_over_w"] = by["R_signal"] / by["w"]
                    sims.append(row)
    for name, rows in (("summary_similarity.csv", sims),
                       ("summary_fields.csv", fields)):
        keys = []
        for r in rows:
            keys += [k for k in r if k not in keys]
        with open(os.path.join(out_dir, name), "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=keys)
            wr.writeheader()
            wr.writerows(rows)

    def fmt(v, nd=0):
        return "" if v == "" else f"{v:.{nd}f}"

    print("FIELDS (all putative pyramidal cells)")
    print("session maps rule | cells fields diam_cm median_area fields/cell "
          "share theta r_cm model_w_cm")
    for r in fields:
        if r["cells"] != "all_cells":
            continue
        print(r["session"], r["maps"], r["rule"], "|", r["n_cells"], r["n_fields"],
              fmt(r["field_diameter_cm"]), fmt(r["median_field_area_cm2"]),
              fmt(r["fields_per_cell"], 2), fmt(r["active_share"], 3),
              fmt(r["theta"], 2), fmt(r["r_cm"], 1), fmt(r["model_w_cm"], 1))
    print("SIMILARITY")
    print("session maps kind N | c0 floor w w_floor zero cutoff | A A_check "
          "A_signal | R R_check R_signal | sd*sqrtN")
    for r in sims:
        print(r["session"], r["maps"], r["similarity"], r["n_cells"], "|",
              fmt(r["c0"], 2), fmt(r["floor"], 2), fmt(r["w"]),
              fmt(r["w_above_floor_cm"]), fmt(r["zero_crossing_cm"]),
              fmt(r["far_cutoff_cm"]), "|", fmt(r["A"], 2), fmt(r["A_check"], 2),
              fmt(r["A_signal"], 2), "|", fmt(r["R"]), fmt(r["R_check"]),
              fmt(r["R_signal"]), "|", fmt(r["sd_times_root_n"], 2))


if __name__ == "__main__":
    main()
