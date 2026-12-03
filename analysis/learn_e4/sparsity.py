"""Sparsity of learned codes against E4.

    python -m analysis.learn_e4.sparsity [LABEL=CKPT ...] [--json OUT]

Rates are each unit-norm code with its floor removed (``z - min(z)``, per code). For E4 that is
the rectified drive ``(u - theta)_+`` up to the code's norm; for the centred rank outputs it is
the rank profile above its floor; att0.5's tanh code has no floor, so its rates are the positive
part and its on-units are active (the "rectify" convention of analysis.coding_comparison).
Otherwise a unit is active where its rate is above 1e-6 of the code's largest rate.

Population (per code, over units): active share, mean and spread over codes, and Treves-Rolls
sparseness ``mean(r)^2 / mean(r^2)`` (``analysis.coding_comparison.measures.sparsity``).
Lifetime (per unit, over random scaffold positions): active share, its spread over units, dead
units (active at under 1% of positions), saturated units (over 50%), and Treves-Rolls.
Arenas (20 x 20 cells, the agent's size): units active anywhere in the arena, fields per active
unit (4-connected active regions) and field area in cells. Overlap: active units shared by two
random positions 200+ cells apart (chance is k^2 / N) and by positions 792 cells apart, the
largest one-module alias.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch
from scipy import ndimage

from analysis.coding_comparison.measures import sparsity as treves_rolls
from analysis.hopfield_probe.half_width import encode
from hopfield_nav.encoder_io import load_encoder

L = 1716
POOL = "/orcd/pool/003/jackking/cls_runs"
DEFAULT = {
    "E4": f"{POOL}/encoders/ideal_threshold/E4_r7.5_t0.64_n1024/encoder_final.pt",
    "claim r4.5 s43": f"{POOL}/sweeps/w73b_e4_radius/000_e4form_r4.5_seed=43/encoder_final.pt",
    "claim r4.5 s44": f"{POOL}/sweeps/w73b_e4_radius/001_e4form_r4.5_seed=44/encoder_final.pt",
    "distilled E4 47%": f"{POOL}/sweeps/learn_e4_distill/spc2048_f10_mixsmall_seed=43/encoder_final.pt",
    "att0.5": f"{POOL}/sweeps/w52_attract_fwhm/001_att0.5_seed=43/encoder_final.pt",
}


def rates_of(z: np.ndarray, signed: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Rates and active mask. A signed (tanh) code has no floor: its on-units are active."""
    if signed:
        r = np.maximum(z, 0)
        return r, z > 0
    r = z - z.min(axis=1, keepdims=True)
    active = r > 1e-6 * r.max(axis=1, keepdims=True)
    return r, active


def measure(path: str, n_pos=20000, n_arenas=50, side=20, n_far=20000, seed=0) -> dict:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    fwhm = float((ck.get("train_config") or {}).get("fwhm_ratio", 0.25))
    enc, cfg, _ = load_encoder(path, "cpu")
    enc.eval()
    lam = list(cfg.lambdas)
    signed = cfg.output_nonlinearity == "tanh"
    rng = np.random.default_rng(seed)

    xs, ys = rng.integers(0, L, n_pos), rng.integers(0, L, n_pos)
    r, act = rates_of(encode(enc, lam, xs, ys, fwhm), signed)
    n_units = r.shape[1]
    pop_share = act.mean(1)
    pop_tr = treves_rolls(r)                       # rows are codes: each code across units
    life_share = act.mean(0)
    life_tr = treves_rolls(r.T)

    in_arena, fields, areas = [], [], []
    g = np.arange(side)
    for _ in range(n_arenas):
        x0, y0 = rng.integers(0, L), rng.integers(0, L)
        gx, gy = np.meshgrid((x0 + g) % L, (y0 + g) % L, indexing="ij")
        _, a = rates_of(encode(enc, lam, gx.ravel(), gy.ravel(), fwhm), signed)
        a = a.T.reshape(n_units, side, side)
        on = np.flatnonzero(a.any(axis=(1, 2)))
        in_arena.append(len(on))
        for u in on:
            lab, n = ndimage.label(a[u])
            fields.append(n)
            areas.extend(np.bincount(lab.ravel())[1:].tolist())

    xa, ya = rng.integers(0, L, n_far), rng.integers(0, L, n_far)
    xb, yb = rng.integers(0, L, n_far), rng.integers(0, L, n_far)
    ddx = np.minimum(np.abs(xa - xb), L - np.abs(xa - xb))
    ddy = np.minimum(np.abs(ya - yb), L - np.abs(ya - yb))
    far = np.hypot(ddx, ddy) >= 200
    _, aa = rates_of(encode(enc, lam, xa[far], ya[far], fwhm), signed)
    _, ab = rates_of(encode(enc, lam, xb[far], yb[far], fwhm), signed)
    _, a792 = rates_of(encode(enc, lam, (xa[far] + 792) % L, ya[far], fwhm), signed)
    k = act.sum(1).mean()

    fields = np.array(fields)
    return {
        "ckpt": path, "fwhm": fwhm, "units": int(n_units),
        "pop_share_mean": float(pop_share.mean()), "pop_share_sd": float(pop_share.std()),
        "pop_share_p5_p95": [float(np.percentile(pop_share, 5)), float(np.percentile(pop_share, 95))],
        "pop_treves_rolls_median": float(np.nanmedian(pop_tr)),
        "life_share_mean": float(life_share.mean()), "life_share_sd": float(life_share.std()),
        "life_share_p5_p95": [float(np.percentile(life_share, 5)), float(np.percentile(life_share, 95))],
        "life_share_min_max": [float(life_share.min()), float(life_share.max())],
        "dead_units": int((life_share < 0.01).sum()), "saturated_units": int((life_share > 0.5).sum()),
        "life_treves_rolls_median": float(np.nanmedian(life_tr)),
        "arena_units_active_mean": float(np.mean(in_arena)),
        "arena_fields_per_unit_mean": float(fields.mean()),
        "arena_one_field_share": float((fields == 1).mean()),
        "arena_field_area_median": float(np.median(areas)),
        "arena_field_area_mean": float(np.mean(areas)),
        "active_per_code_mean": float(k),
        "overlap_far_mean": float((aa & ab).sum(1).mean()), "overlap_chance": float(k * k / n_units),
        "overlap_792_mean": float((aa & a792).sum(1).mean()),
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("encoders", nargs="*", help="LABEL=CKPT; default E4, claim r4.5, distilled E4, att0.5")
    p.add_argument("--json", default=None)
    a = p.parse_args()
    encs = dict(e.split("=", 1) for e in a.encoders) if a.encoders else DEFAULT
    out = {}
    print("| Code | Active per code (mean, sd) | Pop. TR | Unit active share (mean, p5-p95, min-max) "
          "| Dead / saturated units | Lifetime TR | Units active in a 20x20 arena | Fields per active "
          "unit (one-field share) | Field area, median / mean | Shared active units: far / chance / 792 shift |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for label, path in encs.items():
        m = measure(path)
        out[label] = m
        print(f"| {label} | {m['pop_share_mean']:.3f}, {m['pop_share_sd']:.3f} | "
              f"{m['pop_treves_rolls_median']:.3f} | {m['life_share_mean']:.3f}, "
              f"{m['life_share_p5_p95'][0]:.3f}-{m['life_share_p5_p95'][1]:.3f}, "
              f"{m['life_share_min_max'][0]:.3f}-{m['life_share_min_max'][1]:.3f} | "
              f"{m['dead_units']} / {m['saturated_units']} | {m['life_treves_rolls_median']:.3f} | "
              f"{m['arena_units_active_mean']:.0f} of {m['units']} | "
              f"{m['arena_fields_per_unit_mean']:.2f} ({m['arena_one_field_share']:.2f}) | "
              f"{m['arena_field_area_median']:.0f} / {m['arena_field_area_mean']:.1f} | "
              f"{m['overlap_far_mean']:.1f} / {m['overlap_chance']:.1f} / {m['overlap_792_mean']:.1f} |",
              flush=True)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
