"""The grid code at unit variance per element (B23, paper memory wave 2).

The grid arm of the paper's part 1 (plan section 2.1, "scaffold only") feeds
the grid code at the agent's cell in place of xi: the smoothed grid code that
the scaffold encoder reads, ``memory_backend.grid_code_for(cfg)``, which is
``smooth_gbook(gen_gbook_2d(lambdas, Ng, Npos), lambdas, fwhm_ratio)`` at the
cell's scaffold position (``memory/grid_code.py``; ``VectorHash.
precompute_encoded_phi`` hands the encoder exactly those rows, as float32).
At lambdas 11, 12 and 13 it is 434 numbers, and each module's block is a
wrapped Gaussian bump of peak 1 on that module's own torus.

The arm scales it to unit variance per element as the xi arms scale xi, by
the same function: ``xi_scale.unit_var_scale`` over the cells of the training
region (``--place_region``, a ``rect:`` region), per element ``1 / std``, the
same floor at ``STD_FLOOR`` times the median std, and no centring. Unlike xi
the grid code has a positive mean (about 0.07 per element before the scale,
about 0.4 after), which the scale keeps, as it keeps xi's.

``unit_var_scale`` reads the code through ``GridCodeField``, a view with the
``(Npos, Npos, Ng)`` shape of ``encoded_Phi`` that computes the rows it is
asked for, so the 5 GB smoothed book is never built.
"""
from __future__ import annotations

import numpy as np
import torch

from . import xi_scale


class GridCodeField:
    """The smoothed grid code as an ``(Npos, Npos, Ng)`` array view.

    ``field[x0:x1, y0:y1]`` is ``code.at`` over that block of scaffold cells,
    float32, which is what ``xi_scale.element_stats`` reads. Only slices with
    step 1 are taken, as ``element_stats`` asks for.
    """

    def __init__(self, code) -> None:
        self.code = code
        self.shape = (int(code.Npos), int(code.Npos), int(code.Ng))

    def __getitem__(self, key) -> np.ndarray:
        if not (isinstance(key, tuple) and len(key) == 2
                and all(isinstance(k, slice) for k in key)):
            raise TypeError("GridCodeField takes [x0:x1, y0:y1]")
        xs = range(*key[0].indices(self.shape[0]))
        ys = range(*key[1].indices(self.shape[1]))
        if xs.step != 1 or ys.step != 1:
            raise TypeError("GridCodeField takes slices with step 1")
        gx, gy = np.meshgrid(np.arange(xs.start, xs.stop), np.arange(ys.start, ys.stop),
                             indexing="ij")
        return self.code.at(gx, gy)


def unit_var_scale(cfg) -> tuple[torch.Tensor, dict]:
    """The grid code's per-element scale over ``cfg.place_region`` and its
    summary, from the run's scaffold (lambdas, Npos, fwhm_ratio)."""
    from ..memory import backend as memory_backend

    code = memory_backend.grid_code_for(cfg)
    scale, info = xi_scale.unit_var_scale(GridCodeField(code), cfg.place_region)
    info = dict(info, lambdas=list(code.lambdas), fwhm_ratio=float(code.fwhm_ratio),
                Npos=int(code.Npos))
    return scale, info


def describe(info: dict) -> str:
    return "grid code" + xi_scale.describe(info)[len("xi"):]


__all__ = ["GridCodeField", "describe", "unit_var_scale"]
