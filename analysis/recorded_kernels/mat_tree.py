"""Print the tree of a MATLAB v5 .mat file: field names, shapes and dtypes.

Usage: python -I mat_tree.py FILE.mat [MAX_DEPTH] [MAX_ELEMENTS]

Struct arrays print their first MAX_ELEMENTS elements (default 2). Numeric
leaves print shape, dtype, the min and max, and the first few values.
"""
import sys

import numpy as np
from scipy.io import loadmat


def show(x, name, depth, max_depth, max_el):
    pad = "  " * depth
    if isinstance(x, np.ndarray) and x.dtype.names:
        print(f"{pad}{name}: struct {x.shape} fields={list(x.dtype.names)}")
        if depth >= max_depth:
            return
        flat = x.ravel()
        for i in range(min(len(flat), max_el)):
            for f in x.dtype.names:
                show(flat[i][f], f"[{i}].{f}", depth + 1, max_depth, max_el)
    elif isinstance(x, np.ndarray) and x.dtype == object:
        print(f"{pad}{name}: cell {x.shape}")
        if depth >= max_depth:
            return
        flat = x.ravel()
        for i in range(min(len(flat), max_el)):
            show(flat[i], f"{{{i}}}", depth + 1, max_depth, max_el)
    elif isinstance(x, np.ndarray):
        if x.dtype.kind in "US":
            print(f"{pad}{name}: str {x.shape} {str(x.ravel()[:3])[:120]}")
        elif x.size:
            v = x.ravel()
            fin = v[np.isfinite(v)] if v.dtype.kind == "f" else v
            lo, hi = (fin.min(), fin.max()) if fin.size else (np.nan, np.nan)
            print(f"{pad}{name}: {x.shape} {x.dtype} min={lo:.4g} max={hi:.4g} "
                  f"nan={int(v.size - fin.size)} head={np.round(v[:6].astype(float), 3).tolist()}")
        else:
            print(f"{pad}{name}: empty {x.shape} {x.dtype}")
    else:
        print(f"{pad}{name}: {type(x).__name__} {str(x)[:100]}")


def main():
    path = sys.argv[1]
    max_depth = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    max_el = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    m = loadmat(path)
    for k, v in m.items():
        if k.startswith("__"):
            continue
        show(v, k, 0, max_depth, max_el)


if __name__ == "__main__":
    main()
