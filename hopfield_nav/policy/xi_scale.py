"""xi at unit variance per element (B13, paper memory wave 1).

The plan (section 1, "The encoded state") feeds xi, the scaffold encoder's
pattern at the agent's cell, to the alternatives "scaled to unit variance per
element". E4's code has unit norm over 1,024 units, so each element is about
1/32 in size; unscaled, xi would enter the trunk some 30 times weaker than the
view's +-1 rays.

The scale is a fixed property of the encoder and the training region, not of
the data an update happens to see:

- computed once, at the start of a fresh run, from the scaffold's codes at
  every cell of the training region (``--place_region``, which must be a
  ``rect:`` region), so the held-out half used for tests never enters;
- per element: ``scale_i = 1 / std_i``, the standard deviation over those
  cells, so each element has variance 1 there;
- scaling only, no centring. E4 removes the mean rate inside the encoder, so
  each element's mean over positions is already near 0, and leaving the mean
  alone keeps the code a fixed linear map of the encoder's output;
- an element whose std is below ``STD_FLOOR`` times the median std is scaled
  as if its std were that floor, so a unit that is nearly silent in the
  training region cannot blow up where it is active outside it;
- held in the agent's ``encoded_state_scale`` buffer, so every checkpoint and
  resume point carries it, a fork or continuation restores it, and no batch
  statistic is ever used.

The in-weights agents (B9) reuse this through the same flag.
"""
from __future__ import annotations

import numpy as np
import torch

# Floor on an element's std, as a fraction of the median element's std.
STD_FLOOR = 0.01


def region_box(place_region: str, npos: int) -> tuple[int, int, int, int]:
    """(x0, x1, y0, y1) of the training region on the scaffold, clipped.

    Only a ``rect:`` region is accepted. ``anywhere`` covers the whole
    scaffold, held-out half included, and a scale computed over it would
    carry statistics of cells the test sets use (B13 review, N2).
    """
    from ..world.domains import Rect, parse_place
    dom = parse_place(place_region)
    if not isinstance(dom, Rect):
        raise ValueError(
            f"the xi scale comes from the training region only, and place "
            f"region {place_region!r} is not a rect:X0,Y0,W,H region")
    x0, y0 = max(0, dom.x0), max(0, dom.y0)
    x1, y1 = min(npos, dom.x0 + dom.w), min(npos, dom.y0 + dom.h)
    if x1 <= x0 or y1 <= y0:
        raise ValueError(f"place region {place_region!r} has no cell on a "
                         f"{npos} x {npos} scaffold")
    return x0, x1, y0, y1


def element_stats(encoded_phi: np.ndarray, box, chunk_rows: int = 32) -> dict:
    """Mean and std of each element of xi over the cells in ``box``.

    ``encoded_phi`` is the scaffold's (Npos, Npos, D) code table. Summed in
    float64 a few rows at a time, because the training half at Npos 1716 is
    1.5M cells x 1024 elements (6 GB) and float32 sums over that many terms
    lose the variance of a code whose elements are ~0.03.
    """
    x0, x1, y0, y1 = box
    d = encoded_phi.shape[-1]
    s1 = np.zeros(d, dtype=np.float64)
    s2 = np.zeros(d, dtype=np.float64)
    n = 0
    for r in range(x0, x1, chunk_rows):
        block = np.asarray(encoded_phi[r:min(r + chunk_rows, x1), y0:y1],
                           dtype=np.float64).reshape(-1, d)
        s1 += block.sum(0)
        s2 += (block * block).sum(0)
        n += block.shape[0]
    mean = s1 / n
    var = np.maximum(s2 / n - mean * mean, 0.0)
    return {"mean": mean, "std": np.sqrt(var), "n_cells": n}


def unit_var_scale(encoded_phi: np.ndarray, place_region: str) -> tuple[torch.Tensor, dict]:
    """The per-element scale and a summary of how it was computed."""
    npos = encoded_phi.shape[0]
    box = region_box(place_region, npos)
    st = element_stats(encoded_phi, box)
    std = st["std"]
    floor = STD_FLOOR * float(np.median(std))
    if floor <= 0:
        raise ValueError("xi has zero median std over the training region; "
                         "there is nothing to scale to unit variance")
    scale = 1.0 / np.maximum(std, floor)
    info = {"box": box, "n_cells": st["n_cells"], "dim": int(std.size),
            "std_min": float(std.min()), "std_median": float(np.median(std)),
            "std_max": float(std.max()),
            "mean_abs_max": float(np.abs(st["mean"]).max()),
            "n_floored": int((std < floor).sum()),
            "scale_min": float(scale.min()), "scale_max": float(scale.max())}
    return torch.as_tensor(scale, dtype=torch.float32), info


def describe(info: dict) -> str:
    x0, x1, y0, y1 = info["box"]
    return (f"xi unit-variance scale over cells x {x0}:{x1}, y {y0}:{y1} "
            f"({info['n_cells']} cells, {info['dim']} elements): std "
            f"{info['std_min']:.4g} / {info['std_median']:.4g} / "
            f"{info['std_max']:.4g} (min / median / max), largest |mean| "
            f"{info['mean_abs_max']:.3g}, {info['n_floored']} element(s) at the "
            f"floor, scale {info['scale_min']:.4g} to {info['scale_max']:.4g}")


__all__ = ["STD_FLOOR", "describe", "element_stats", "region_box",
           "unit_var_scale"]
