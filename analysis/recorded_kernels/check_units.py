"""Tabulate trough-to-peak time against mean rate for the clusters of a session.

Usage: python -I check_units.py EXTRACT.npz
"""
import sys

import numpy as np


def trough_to_peak_ms(wave, rate_hz=30000.0):
    ch = int(np.argmax(wave.max(1) - wave.min(1)))
    w = wave[ch]
    fine = np.interp(np.arange(0, len(w) - 1 + 1e-9, 0.1), np.arange(len(w)), w)
    i0 = int(np.argmin(fine))
    if i0 >= len(fine) - 2:
        return 0.0, ch
    i1 = i0 + int(np.argmax(fine[i0:]))
    return (i1 - i0) * 0.1 / rate_hz * 1e3, ch


def main():
    z = np.load(sys.argv[1])
    dur = z["pos"][-1, 0] - z["pos"][0, 0]
    keep = z["unit_cluster"] != 1
    rate = z["unit_n"][keep] / dur
    waves = z["unit_wave"][keep]
    ttp = np.array([trough_to_peak_ms(w)[0] for w in waves])
    ch = np.array([trough_to_peak_ms(w)[1] for w in waves])
    trough_at = np.array([int(np.argmin(w[c])) for w, c in zip(waves, ch)])
    peak_first = np.array([abs(w[c].max()) > abs(w[c].min()) for w, c in zip(waves, ch)])
    print("clusters", keep.sum(), "duration s", round(float(dur)))
    edges = [0, 0.2, 0.3, 0.4, 0.45, 0.5, 0.6, 0.8, 1.4]
    for lo, hi in zip(edges[:-1], edges[1:]):
        sel = (ttp >= lo) & (ttp < hi)
        print(f"trough-to-peak {lo:.2f}-{hi:.2f} ms: {sel.sum():3d} clusters, "
              f"rate <=4 Hz {int((sel & (rate <= 4)).sum()):3d}, "
              f"median rate {np.median(rate[sel]) if sel.any() else float('nan'):.2f}")
    print("trough sample index counts", np.bincount(trough_at, minlength=40).tolist())
    print("positive deflection larger than negative:", int(peak_first.sum()))
    narrow_slow = np.flatnonzero((ttp < 0.45) & (rate <= 4))[:6]
    gain = float(z["wave_gain_uV"])
    for i in narrow_slow:
        print(round(float(rate[i]), 2), round(float(ttp[i]), 2),
              np.round(waves[i][ch[i]] * gain).astype(int).tolist())


if __name__ == "__main__":
    main()
