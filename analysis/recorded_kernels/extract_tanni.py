"""Reduce one Tanni, de Cothi and Barry (2022) NWB recording to a small npz.

Usage (needs h5py, so use an environment that has it):
    python -I extract_tanni.py IN.nwb OUT.npz

The npz holds, for every cluster of the `manual_1` clustering on every tetrode,
the spike times and the mean waveform on the four channels, and the processed
position samples. Spike waveforms and the downsampled voltage are left behind.
"""
import sys

import h5py
import numpy as np


def main():
    src, dst = sys.argv[1:3]
    out = {}
    with h5py.File(src, "r") as fh:
        rec = fh["acquisition/timeseries/recording1"]
        settings = fh["general/data_collection/Settings"]
        out["experiment_id"] = np.bytes_(settings["General/experiment_id"][()])
        out["animal"] = np.bytes_(settings["General/animal"][()])
        out["arena_size"] = settings["General/arena_size"][()]
        out["bad_chan"] = np.bytes_(settings["General/badChan"][()])
        out["pos"] = rec["tracking/ProcessedPos"][()]
        # Columns are time, X1, Y1, X2, Y2 (cm), then luminance in older files.
        tet, clu, times, wave_mean, wave_n = [], [], [], [], []
        gain = None
        for name in sorted(rec["spikes"].keys(), key=lambda s: int(s[9:])):
            grp = rec["spikes"][name]
            if "clustering" not in grp or "manual_1" not in grp["clustering"]:
                print(f"{name}: no manual_1 clustering, skipped")
                continue
            keep = grp["idx_keep"][()]
            ts = grp["timestamps"][()][keep]
            ids = grp["clustering/manual_1"][()]
            if len(ids) != len(ts):
                print(f"{name}: {len(ids)} ids for {len(ts)} kept spikes, skipped")
                continue
            if gain is None:
                gain = float(grp["data"].attrs.get("conversion", np.nan))
            waves = grp["data"]
            kept_rows = np.flatnonzero(keep)
            sums = {}
            step = 20000
            for a in range(0, len(kept_rows), step):
                rows = kept_rows[a:a + step]
                block = waves[rows[0]:rows[-1] + 1][rows - rows[0]].astype(np.float64)
                block_ids = ids[a:a + step]
                for c in np.unique(block_ids):
                    s = block[block_ids == c].sum(0)
                    sums[c] = sums.get(c, 0) + s
            for c in np.unique(ids):
                sel = ids == c
                tet.append(int(name[9:]))
                clu.append(int(c))
                times.append(ts[sel])
                wave_n.append(int(sel.sum()))
                wave_mean.append(sums[c] / sel.sum())
        out["unit_tetrode"] = np.array(tet)
        out["unit_cluster"] = np.array(clu)
        out["unit_n"] = np.array(wave_n)
        out["unit_wave"] = np.array(wave_mean, dtype=np.float32)
        out["wave_gain_uV"] = np.float64(gain)
        out["spike_times"] = np.concatenate(times) if times else np.zeros(0)
        out["spike_unit"] = np.concatenate(
            [np.full(len(t), i, dtype=np.int32) for i, t in enumerate(times)])
    np.savez_compressed(dst, **out)
    print(f"{dst}: {len(tet)} clusters, {len(out['spike_times'])} spikes, "
          f"{len(out['pos'])} position samples, arena {out['arena_size']}, "
          f"{out['experiment_id']}")


if __name__ == "__main__":
    main()
