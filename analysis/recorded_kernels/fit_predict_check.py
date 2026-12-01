"""Checks of the model code that `fit_predict.py` relies on.

Usage: python -I fit_predict_check.py --emb-dir DIR

1. An input built on the arena window by `Model.inputs_shared` equals the
   same unit cut from `emb.unit_map` on the whole torus.
2. `Model.inputs_independent` equals the direct sum over waves.
3. On the whole torus the input has unit variance, the active share is
   `emb.Q(theta)`, and the field density and mean field area follow
   `emb.field_density` and `emb.field_area`.
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fit_predict as fp  # noqa: E402

import numpy as np  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb-dir", required=True)
    args = ap.parse_args()
    sys.path.insert(0, args.emb_dir)
    import emb

    nx, ny, n_cells, r_cells, seed = 88, 63, 3, 10.0, 11
    fake = dict(nx=nx, ny=ny, full=np.ones((n_cells, nx * ny)),
                valid=np.ones(nx * ny, dtype=bool), n_cells=n_cells)
    model = fp.Model(emb, fake, "none", "common")

    u = model.inputs_shared(r_cells, n_cells, seed).reshape(n_cells, nx, ny)
    n = emb.draw_frequencies(fp.M_WAVES, r_cells, seed)
    q = np.random.default_rng([seed, 1]).standard_normal((n_cells, 2 * fp.M_WAVES))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    whole = emb.unit_map(n, q[0])
    print("1. window against emb.unit_map, largest difference:",
          float(np.abs(whole[:nx, :ny] - u[0]).max()))
    print("   torus variance", round(float(whole.var()), 4),
          "mean", round(float(whole.mean()), 4))
    for theta in (0.7, 1.0, 1.3):
        mask = whole > theta
        areas = emb.label_torus(mask)
        dens = len(areas) / (emb.L ** 2 / r_cells ** 2)
        print(f"3. theta {theta}: active share {mask.mean():.4f} "
              f"(Q {emb.Q(theta):.4f}); fields per r^2 {dens:.4f} "
              f"(formula {emb.field_density(theta):.4f}); mean area over r^2 "
              f"{areas.mean() / r_cells ** 2:.3f} "
              f"(formula {emb.field_area(theta):.3f})")
    del whole

    ui = model.inputs_independent(r_cells, 2, seed).reshape(2, nx, ny)
    rng = np.random.default_rng([seed, 2])
    n0 = emb.draw_frequencies(fp.M_WAVES, r_cells, int(rng.integers(2 ** 31)))
    q0 = rng.standard_normal(2 * fp.M_WAVES)
    q0 /= np.linalg.norm(q0)
    direct = np.sqrt(2.0 * fp.M_WAVES) * (emb.ideal_code(n0, model.X) @ q0)
    print("2. independent cell against the direct sum, largest difference:",
          float(np.abs(direct.reshape(nx, ny) - ui[0]).max()))


if __name__ == "__main__":
    main()
