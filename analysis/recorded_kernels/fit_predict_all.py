"""Run `fit_predict.py` for the four rats, one after the other.

Usage:
    python -I fit_predict_all.py STAGE EXTRACTED_DIR RESULTS_DIR --emb-dir DIR
        [--only LABEL]

EXTRACTED_DIR holds the npz files of `extract_tanni.py`, RESULTS_DIR the JSON
files of `analyze_arena.py`. Output goes to RESULTS_DIR/fit_predict/parts.
Each stage takes three to five minutes on two threads. Stages:

    primary         4 cm bins, 8 cm smoothing, expected counts, with the
                    independent-cell populations
    robust          4 cm bins, 4 cm smoothing, expected counts
    poisson         as primary, Poisson counts
    poisson_robust  as robust, Poisson counts
    gains           as primary at the primary fit's (r, theta), no new fit, each
                    model cell with the mean rate of one recorded cell

Then run `fit_predict_report.py RESULTS_DIR/fit_predict`.
"""
import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SESSIONS = {"tanni_R2470_D": "R2470_D_2018-08-10_18-11-37.npz",
            "tanni_R2478_D": "R2478_D_2019-01-26_15-59-17.npz",
            "tanni_R2481_D": "R2481_D_2019-04-29_17-10-25.npz",
            "tanni_R2482_D": "R2482_D_2019-04-21_19-26-24.npz"}
STAGES = {"primary": ["--maps", "4:8"],
          "robust": ["--maps", "4:4", "--no-indep", "--pops", "20"],
          "poisson": ["--maps", "4:8", "--noise", "poisson", "--no-indep"],
          "poisson_robust": ["--maps", "4:4", "--noise", "poisson", "--no-indep"],
          "gains": ["--maps", "4:8", "--gain", "percell", "--no-indep",
                    "--pops", "20", "--tag", "_at_primary_fit"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=sorted(STAGES))
    ap.add_argument("extracted_dir")
    ap.add_argument("results_dir")
    ap.add_argument("--emb-dir", required=True)
    ap.add_argument("--only", default=None, help="run this one label")
    args = ap.parse_args()
    out_dir = os.path.join(args.results_dir, "fit_predict")
    for label, name in SESSIONS.items():
        if args.only and label != args.only:
            continue
        cmd = [sys.executable, "-I", os.path.join(HERE, "fit_predict.py"),
               os.path.join(args.extracted_dir, name), out_dir,
               "--label", label, "--emb-dir", args.emb_dir,
               "--earlier", os.path.join(args.results_dir, f"{label}.json")]
        cmd += STAGES[args.stage]
        if args.stage == "gains":
            with open(os.path.join(out_dir, "parts",
                                   f"{label}_bin4_sigma8_none_common.json")) as fh:
                fit = json.load(fh)["fit"]
            cmd += ["--fixed", f"{fit['r_m']},{fit['theta']}"]
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
