"""Print what one DANDI 001695 session holds: areas, cell types, position extent.

Usage (needs h5py): python -I inspect_dandi_001695.py FILE.nwb
"""
import collections
import sys

import h5py
import numpy as np


def main():
    with h5py.File(sys.argv[1], "r") as fh:
        print("description:", fh["session_description"][()])
        units = fh["units"]
        print("unit columns:", list(units.keys()))
        area = [a.decode() for a in units["cell_area"][()]]
        kind = [a.decode() for a in units["cell_type"][()]]
        print(collections.Counter(zip(area, kind)))
        pos = fh["processing/behavior/AnimalPosition/Position"]
        xy, t = pos["data"][()], pos["timestamps"][()]
        print("position frame:", pos["reference_frame"][()],
              "conversion", pos["data"].attrs["conversion"])
        print("time", t[0], t[-1], "step", np.median(np.diff(t)),
              "gaps over 1 s", int((np.diff(t) > 1).sum()))
        print("nan share", np.isnan(xy).mean(0), "min", np.nanmin(xy, 0),
              "max", np.nanmax(xy, 0))
        ok = np.isfinite(xy).all(1)
        hist, xe, ye = np.histogram2d(xy[ok, 0], xy[ok, 1], bins=[30, 30])
        for row in hist:
            print("".join("#" if v > 5 else "." for v in row))
        print("x edges", xe[[0, -1]], "y edges", ye[[0, -1]])
        st = units["spike_times"][()]
        print("spike times", st.min(), st.max())
        states = [x.decode() for x in fh["intervals/SleepStates/state"][()]]
        print(collections.Counter(states))
        speed = fh["processing/behavior/Speed/data"][()]
        print("speed quantiles", np.nanquantile(speed, [0.25, 0.5, 0.75, 0.95]))


if __name__ == "__main__":
    main()
