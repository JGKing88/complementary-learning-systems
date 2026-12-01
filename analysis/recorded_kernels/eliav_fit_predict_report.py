"""Print the main numbers of eliav_fit_predict.json as plain tables.

Usage: python -I eliav_fit_predict_report.py RESULTS_DIR/eliav_fit_predict.json
"""
import json
import sys

KEYS = ["mean_size", "mean_gap", "mean_count", "mean_cover", "median_size", "q10_size",
        "q90_size", "share_size_below_2m", "share_size_above_15m", "log_size_sd",
        "log_size_skew", "log_size_excess_kurtosis", "median_gap", "q10_gap", "q90_gap",
        "cv_gap", "ks_gap_vs_exponential", "mean_gap_if_peaks_uniform_given_counts",
        "mean_gap_over_uniform", "median_count", "var_count", "fano_count", "share_count_1",
        "share_count_ge10", "max_count", "median_cover", "sd_cover", "q10_cover", "q90_cover",
        "max_cover", "icc_log_size", "sd_log_size_within_cell", "sd_log_size_between_cells",
        "median_max_min_ratio", "share_max_min_ratio_above_5",
        "spearman_count_vs_mean_log_size"]


def f(x):
    return "   n/a  " if x is None else f"{x:8.3f}"


def main():
    res = json.load(open(sys.argv[1]))
    print("meta:", {k: v for k, v in res["meta"].items() if k != "note"})
    print("data icc shuffle:", res["data"]["icc_shuffle"])
    print("analytic inversion:", json.dumps(res["analytic_inversion"], indent=1))
    print("mainali:", json.dumps(res["mainali"], indent=1))
    for defn, by_target in res["definitions"].items():
        print(f"\n######## rule: {defn}")
        print("mainali parameters under this rule:",
              json.dumps(by_target["mainali_parameters_under_this_rule"]))
        for tname, D in by_target.items():
            if tname == "mainali_parameters_under_this_rule":
                continue
            fit = D["fit"]
            print(f"\n=== {defn} / {tname}: r = {fit['r_m']:.4f} m, theta = {fit['theta']:.4f}, "
                  f"converged {fit['converged']}, fit-sample means {fit['means_on_fit_sample']}, "
                  f"min peak (sd units) {D['independent']['min_peak_sd_units']:.4f}")
            print("    analytic at fit:", fit["analytic_at_fit"])
            print(f"{'statistic':42s}{'data':>8s}{'shared':>9s}{'sd':>8s}{'z data':>8s}"
                  f"{'indep':>9s}{'sd':>8s}{'z data':>8s}{'z s-i':>8s}{'sd s/i':>8s}")
            for k in KEYS:
                r = D["data_vs_model"][k]
                g = D["shared_vs_independent"][k]
                print(f"{k:42s}{f(r['data'])} {f(r['shared'])}{f(r['shared_sd'])}"
                      f"{f(r['shared_z_of_data'])} {f(r['independent'])}{f(r['independent_sd'])}"
                      f"{f(r['independent_z_of_data'])}{f(g['z_difference'])}"
                      f"{f(g['sd_ratio_shared_over_independent'])}")
            for gen in ("shared", "independent"):
                print(f"  {gen} pooled:", {k: (round(v, 4) if isinstance(v, float) else v)
                                           for k, v in D[gen]["pooled"].items()})
                for name, ks in D[gen]["ks"].items():
                    print(f"    KS {name}: data vs model {ks['ks_data_vs_model']:.4f} "
                          f"(p {ks['p_value']:.2g}); a model population vs model: mean "
                          f"{ks['ks_model_population_vs_model_mean']:.4f}, 97.5% "
                          f"{ks['ks_model_population_vs_model_q975']:.4f}, max "
                          f"{ks['ks_model_population_vs_model_max']:.4f}")
            print("  KS shared vs independent, pooled:",
                  {k: round(v, 4) for k, v in D["shared_vs_independent"].items()
                   if k.startswith("ks_pooled")})


if __name__ == "__main__":
    main()
