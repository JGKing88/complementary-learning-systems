"""Export the ten place-code populations for the tuning-map viewer.

    python -m analysis.tuning_viewer.export [--out DIR]

The viewer (``viewer.html``) computes every map in the browser, for any arena
size at any scaffold location, from what this script writes to ``DIR``
(default ``viewer_data/`` beside this module, which git ignores):

``manifest.json``
    every population's parameters, the reference arena, the trained
    encoder's training patches, and the result of each check below.
``<pop>_*.b64.txt``
    arrays as base64 of their little-endian bytes (artifacts serve no raw
    binary type): the folded MLP weights (float32), the hippocampal ``Wpg``
    (float64), and one reference arena per population (float32,
    ``(S*S, n_units)``, cell ``n = row*S + col`` at scaffold
    ``((x0+col) % Npos, (y0+row) % Npos)``), computed by the repo's own code.

The populations, and how the page computes one unit at one cell:

grid
    ``hopfield_probe.encode.grid_codes``: module ``l``, phase ``(i, j)``,
    ``exp(-((wrap(i - x mod l))^2 + (wrap(j - y mod l))^2) / 2 sigma^2)``.
ideal
    ``IdealEncoder`` (``ideal:r=16,n_freq=512,seed=0``): units ``0..511`` are
    ``cos``, ``512..1023`` ``sin`` of ``2 pi ((n . p) mod Npos) / Npos``,
    times ``amp``.
ideal_rot
    the ideal code remixed by one fixed orthogonal matrix
    ``Q = H D3 H D2 H D1 / 1024^1.5`` (``H`` the Sylvester Walsh-Hadamard
    matrix, ``D_t`` diagonal random signs, stored in the manifest). Unit ``u``
    is ``(Q z_ideal)_u``. Because ``Q`` is orthogonal, the similarity between
    any two places equals the ideal's; only the single-unit maps differ. The
    page applies ``Q`` with a fast Walsh-Hadamard transform.
ideal_place
    the ideal code remixed so every unit is a place cell
    (``docs/place_fields_rotation.tex``, commit f928d29): row ``u`` of ``Z``
    is the ideal code at a centre ``c_u`` (32 x 32 lattice, jittered by up to
    a quarter of the spacing), and ``Q = G^{-1/2} Z`` with ``G = Z Z^T``
    (Loewdin). This draw repeats frequencies, so ``G`` is singular and
    ``G^{-1/2}`` is taken on its range; ``Q^T Q`` is then the projector onto
    the code's span, which still keeps every similarity. The page reads ``Q``
    (float32) and computes ``Q z(cell)``.
ideal_sparse, ideal_sparse20
    the probe's sparse non-negative code: the ideal code drawn at r = 23.2,
    remixed by the same ``Q``, ``relu(Q z - t)`` with ``t`` set for 10% of
    units active, scaled to unit length at each cell. The 20% code is the
    same with ``t`` for 20% and r = 18.8, which matches its similarity
    peak's half-width to the ideal's.
trained, trained_relu, untrained
    the MLP with its first layer folded into per-module tables (see
    ``export_bench``). The untrained encoder is the cosyne figure's control:
    ``create_encoder(cfg)`` after ``torch.manual_seed(0)``, same gain.
    ``trained_relu`` is the trained encoder's config with ``relu(v)`` in
    place of ``tanh(gain v)`` and a floor of 128 effective active units per
    code (``w65_relu_density``, k128, seed 43); the manifest's ``output``
    names each MLP's output activation.
hippocampus
    the Vector-HaSH place layer ``relu(Wpg g - thresh)`` on the one-hot grid
    code, with the headline controller's settings (Np 400, thresh 2.0,
    c 0.5). That controller ran with ``static_vectorhash=True`` and never
    built this layer, so ``Wpg`` is a fresh draw: ``build_scaffold``'s recipe
    after ``np.random.seed(0)``, the cosyne evaluation's seed.
hippocampus_smooth
    the same layer and ``Wpg`` fed the smoothed grid code (the encoder's
    input) instead of the one-hot code. Smoothing acts on each module's phase
    alone, so ``Wpg g_smooth = W_s g_onehot`` with ``W_s = Wpg B`` (``B`` the
    block-diagonal smoothing matrix), and the page reuses the one-hot code
    path with ``W_s``. Its threshold makes the same fraction of (cell,
    position) pairs active over the whole scaffold as the one-hot layer.
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import subprocess
from pathlib import Path

import numpy as np
import torch

from analysis.hopfield_probe.encode import encode_positions, grid_codes
from analysis.hopfield_probe.harness import load_probe_encoder
from analysis.tuning_viewer.export_bench import arena_xy, erf_poly, folded_forward
from encoder_training.models import create_encoder
from gridcode.assoc import nonlin

HERE = Path(__file__).resolve().parent
RUNS = Path("/orcd/pool/003/jackking/cls_runs")
ENCODER = str(RUNS / "sweeps/w52_attract_fwhm/001_att0.5_seed=43/encoder_final.pt")
# The same config with a relu output, gain 1 and a floor of 128 effective active units per code
# (branch worktree-relu-output-encoder, wave w65_relu_density, commit aa43f22). Same seed, so the
# same training patches; main() checks that.
ENCODER_RELU = str(RUNS / "sweeps/w65_relu_density/004_relu_k128_seed=43/encoder_final.pt")
# Trained sparse non-negative encoder (branch worktree-relu-sparse-encoder, wave w72): w52 att0.5's
# loss and data, 2048 outputs, relu_rank_homeo output with 20% of units active.
SPARSE_ENCODER = str(RUNS / "sweeps/w72_rank_homeo_2048/002_att0.5_rank_homeo2048_20_seed=43/encoder_final.pt")
IDEAL = "ideal:r=16,n_freq=512,seed=0,gain=100"
HPC = {"Np": 400, "thresh": 2.0, "c": 0.5, "seed": 0}
ROT = {"seed": 0, "rounds": 3}
# Slow-wave cutoffs for the ideal populations: waves with |n| < cutoff rejected and replaced from
# the same Gaussian (hopfield_probe ideal_encoder nmin=..., branch worktree-agent-a792a678d5a963123).
BAND_CUTOFFS = [0, 5, 10, 17, 25, 34, 50]
# Sparse non-negative code, the probe's ideal:r=23.2,...,relu_mix=1,active=0.1 (branch
# worktree-agent-a792a678d5a963123): relu(Q z - t) / |.| with Q the rotation above.
SPARSE = {"r": 23.2, "active": 0.1}
# The same code with 20% of units active. Not a probe run: r = 18.8 matches its similarity peak's
# half-width to the ideal's (19.1 cells each by kernel_half_width; r = 18.7 gives 19.0, 18.9 gives 19.3).
SPARSE20 = {"r": 18.8, "active": 0.2}
# Place-field rotation of the ideal code (docs/place_fields_rotation.tex, commit f928d29): 2M centres on a
# jittered square lattice, jitter up to this fraction of the spacing.
PLACE = {"seed": 0, "jitter": 0.25}
# Reference arena: crosses both scaffold edges, so the check covers the
# page's modular indexing as well as its arithmetic.
REF = {"x0": 1708, "y0": 1710, "S": 16}
N_CHECK = 4096


def write_b64(path: Path, arr: np.ndarray, dtype: str) -> None:
    raw = np.ascontiguousarray(arr, dtype=dtype).tobytes()
    path.write_text(base64.b64encode(raw).decode("ascii"))


def git_sha() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=HERE,
                              capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


# ---------------------------------------------------------------- MLP
def fold_mlp(encoder, lambdas, fwhm):
    """First layer folded into per-module tables; later layers as [in][out]."""
    linears = [m for m in encoder.net if isinstance(m, torch.nn.Linear)]
    acts = [m for m in encoder.net if isinstance(m, torch.nn.GELU)]
    if len(acts) != len(linears) - 1 or any(a.approximate != "none" for a in acts):
        raise ValueError("expected exact GELU between every pair of Linear layers")
    if encoder.output_nonlinearity not in ("tanh", "relu", "relu_rank_homeo"):
        raise ValueError(f"expected a tanh, relu or relu_rank_homeo output, got {encoder.output_nonlinearity}")
    Wb = [(m.weight.detach().double().numpy(), m.bias.detach().double().numpy())
          for m in linears]
    W1, b1 = Wb[0]
    parts, row_offsets, col = [], [], 0
    for l in lambdas:
        px, py = np.meshgrid(np.arange(l), np.arange(l), indexing="ij")
        block = grid_codes(lambdas, px.ravel(), py.ravel(), fwhm).astype(np.float64)
        row_offsets.append(sum(p.shape[0] for p in parts))
        parts.append(block[:, col:col + l * l] @ W1[:, col:col + l * l].T)
        col += l * l
    T = np.concatenate(parts, axis=0)
    layers = [(W.T.copy(), b) for W, b in Wb[1:]]
    return T, b1, layers, row_offsets


def export_mlp(name, encoder, gain, lambdas, fwhm, npos, out: Path, label, description):
    T, b1, layers, row_offsets = fold_mlp(encoder, lambdas, fwhm)
    act = encoder.output_nonlinearity
    rng = np.random.default_rng(0)
    xs, ys = rng.integers(0, npos, N_CHECK), rng.integers(0, npos, N_CHECK)
    truth = encode_positions(encoder, lambdas, fwhm, xs, ys).astype(np.float64)
    got = folded_forward(xs, ys, (T, b1), layers, lambdas, row_offsets, float(gain), erf_poly, act)
    diff = float(np.abs(got - truth).max())
    if diff > 1e-4:
        raise RuntimeError(f"{name}: folded forward differs from the encoder by {diff:.2e}")

    arrays = [("T", T), ("b1", b1)]
    for i, (W, b) in enumerate(layers, start=2):
        arrays += [(f"W{i}", W), (f"b{i}", b)]
    meta, offset, flat = [], 0, []
    for an, a in arrays:
        meta.append({"name": an, "shape": list(a.shape), "offset": offset})
        offset += a.size
        flat.append(np.asarray(a, dtype=np.float64).ravel())
    write_b64(out / f"{name}_weights.b64.txt", np.concatenate(flat), "<f4")
    return {
        "kind": "mlp", "label": label, "description": description,
        "n_units": int(layers[-1][0].shape[1]), "signed": act != "relu", "output": act,
        "gain": float(gain), "hidden": int(T.shape[1]), "row_offsets": row_offsets,
        "weights_file": f"{name}_weights.b64.txt", "arrays": meta,
        "fold_check_max_abs_diff": diff,
    }


# ---------------------------------------------------------------- slow-wave cutoffs
def sparse_folded_forward(xs, ys, T, b1, layers, lambdas, row_offsets, bias, profile, erf):
    """The page's computation for relu_rank_homeo, in float64: the folded layers with a linear
    output u, then per input standardise u over units, subtract the per-unit homeostatic offsets,
    and give the unit of rank k the k-th profile value."""
    h = b1[None, :].copy()
    for l, off in zip(lambdas, row_offsets):
        h = h + T[off + (xs % l) * l + (ys % l)]
    gelu = lambda v: 0.5 * v * (1.0 + erf(v / math.sqrt(2.0)))
    h = gelu(h)
    for W, b in layers[:-1]:
        h = gelu(h @ W + b)
    W, b = layers[-1]
    u = h @ W + b
    u = (u - u.mean(1, keepdims=True)) / np.maximum(u.std(1, keepdims=True), 1e-6) - bias
    order = np.argsort(-u, axis=1, kind="stable")
    z = np.zeros_like(u)
    np.put_along_axis(z, order, np.broadcast_to(profile, u.shape).copy(), axis=1)
    return z


def export_sparse_mlp(name, encoder, lambdas, fwhm, npos, out: Path, label, description):
    """export_mlp for a relu_rank_homeo encoder: the same packed weights, plus the homeostatic
    offsets and the rank profile, a check of the page's computation against the encoder, and the
    global inhibition constant the probe's memory subtracts (mean output over 65,536 cells)."""
    T, b1, layers, row_offsets = fold_mlp(encoder, lambdas, fwhm)
    bias = encoder.homeo_bias.detach().double().numpy()
    profile = encoder.rank_profile.detach().double().numpy()
    rng = np.random.default_rng(0)
    xs, ys = rng.integers(0, npos, N_CHECK), rng.integers(0, npos, N_CHECK)
    truth = encode_positions(encoder, lambdas, fwhm, xs, ys).astype(np.float64)
    got = sparse_folded_forward(xs, ys, T, b1, layers, lambdas, row_offsets, bias, profile, erf_poly)
    diff = np.abs(got - truth)
    g = np.random.default_rng(12345)
    cx, cy = g.integers(0, npos, 65536), g.integers(0, npos, 65536)
    inhib = float(encode_positions(encoder, lambdas, fwhm, cx, cy).mean())
    arrays = [("T", T), ("b1", b1)]
    for i, (W, b) in enumerate(layers, start=2):
        arrays += [(f"W{i}", W), (f"b{i}", b)]
    meta, offset, flat = [], 0, []
    for an, a in arrays:
        meta.append({"name": an, "shape": list(a.shape), "offset": offset})
        offset += a.size
        flat.append(np.asarray(a, dtype=np.float64).ravel())
    write_b64(out / f"{name}_weights.b64.txt", np.concatenate(flat), "<f4")
    return {
        "kind": "mlp_sparse", "label": label, "description": description,
        "n_units": int(layers[-1][0].shape[1]), "signed": False,
        "gain": 1.0, "hidden": int(T.shape[1]), "row_offsets": row_offsets,
        "weights_file": f"{name}_weights.b64.txt", "arrays": meta,
        "sparse_active": float(encoder.sparse_active),
        "homeo_bias": bias.astype(np.float32).tolist(), "profile": profile.astype(np.float32).tolist(),
        "inhibition_constant": inhib,
        "fold_check_max_abs_diff": float(diff.max()),
        "fold_check_values_off": int((diff > 1e-4).sum()),
    }


def draw_frequencies_nmin(r: float, n_freq: int, seed: int, npos: int, nmin: float) -> np.ndarray:
    """``ideal_encoder.draw_frequencies(..., nmin)`` on the probe branch, line for line.

    ``nmin = 0`` is ``IdealEncoder``'s draw; ``main`` asserts that, and the probe-branch
    function itself was checked equal for every cutoff when this was written.
    """
    sigma = npos / (2.0 * math.pi * float(r))
    rng = np.random.RandomState(int(seed))
    half = npos // 2
    kept, total = [], 0
    while total < int(n_freq):
        n = np.rint(rng.normal(0.0, sigma, size=(int(n_freq), 2))).astype(np.int64)
        n = np.mod(n + half - 1, npos) - (half - 1)
        if nmin > 0:
            n = n[np.hypot(n[:, 0], n[:, 1]) >= nmin]
        kept.append(n)
        total += len(n)
    return np.concatenate(kept)[:int(n_freq)]


# ---------------------------------------------------------------- rotated ideal
def hadamard_rotation(signs: np.ndarray) -> np.ndarray:
    """``Q = H D_k ... H D_1 / D^(k/2)``, ``H`` Sylvester (natural order), ``D_t = diag(signs[t])``.

    This is the matrix the page's in-place fast Walsh-Hadamard transform applies.
    """
    D = signs.shape[1]
    H = np.array([[1.0]])
    while H.shape[0] < D:
        H = np.block([[H, H], [H, -H]])
    Q = np.eye(D)
    for s in signs:
        Q = H @ (s[:, None] * Q)
    return Q / D ** (len(signs) / 2)


# ---------------------------------------------------------------- hippocampus
def draw_wpg(Np: int, Ng: int, c: float, seed: int) -> np.ndarray:
    """``VectorHash.build_scaffold``'s Wpg draw, after ``np.random.seed(seed)``."""
    np.random.seed(seed)
    W = np.random.randn(Np, Ng)
    prune = int((1 - c) * Np * Ng)
    mask = np.ones((Np, Ng))
    mask[np.random.randint(0, Np, prune), np.random.randint(0, Ng, prune)] = 0
    return mask * W


def hpc_rates(Wpg, lambdas, thresh, xs, ys) -> np.ndarray:
    """Place-layer activity at scaffold cells: ``nonlin(Wpg g, thresh)``, g one-hot."""
    g = grid_codes(lambdas, xs, ys, 0.0).astype(np.float64)        # one-hot
    return nonlin(g @ Wpg.T, thresh=thresh)


def check_hpc_recipe() -> dict:
    """Recipe against ``VectorHash.build_scaffold`` on a small scaffold, exactly."""
    from hopfield_nav.config import VectorHashConfig
    from hopfield_nav.world.scaffold import VectorHash

    lam, Np, thresh, c, seed = [3, 4, 5], 50, 2.0, 0.5, 0
    cfg = VectorHashConfig(lambdas=lam, Np=Np, thresh=thresh, c=c, static_vectorhash=False)
    vh = VectorHash(cfg)
    np.random.seed(seed)
    vh.build_scaffold()
    W = draw_wpg(Np, vh.Ng, c, seed)
    gx, gy = np.meshgrid(np.arange(vh.Npos), np.arange(vh.Npos), indexing="ij")
    rates = hpc_rates(W, lam, thresh, gx.ravel(), gy.ravel())       # (Npos^2, Np)
    pbook = vh.pbook.reshape(Np, -1).T
    return {"lambdas": lam, "Np": Np, "Npos": vh.Npos,
            "wpg_max_abs_diff": float(np.abs(W - vh.Wpg).max()),
            "pbook_max_abs_diff": float(np.abs(rates - pbook).max())}


def ideal_code(freqs: np.ndarray, amp: float, npos: int, xs, ys) -> np.ndarray:
    """``(N, 2M)`` ideal code ``amp * (cos, sin)(2 pi ((n . p) mod Npos) / Npos)``, the page's arithmetic."""
    p = np.stack([np.asarray(xs), np.asarray(ys)], 1).astype(np.int64)
    th = np.mod(p @ freqs.T.astype(np.int64), npos) * (2 * np.pi / npos)
    return np.concatenate([np.cos(th), np.sin(th)], 1) * amp


def sparse_code(freqs, amp, npos, Q, thresh, xs, ys) -> np.ndarray:
    """``relu(Q z - thresh) / |.|``, the probe's ``relu_mix=1,active=f`` code."""
    y = np.maximum(ideal_code(freqs, amp, npos, xs, ys) @ Q.T - thresh, 0)
    return y / np.linalg.norm(y, axis=1, keepdims=True)


def kernel_half_width(code, npos: int, n: int = 1500, dmax: int = 40, seed: int = 7) -> float:
    """Where the mean similarity ``code(p) . code(p + d e_axis)`` first falls to 0.5, both axes averaged.

    The probe's half-width uses the exact kernel along one axis and gives 19.4 for the ideal at
    r = 16, where this sample gives 19.1, so compare values from this function with each other.
    """
    p = np.random.default_rng(seed).integers(0, npos, (n, 2))
    y0 = code(p[:, 0], p[:, 1])
    C = np.zeros(dmax + 1)
    for d in range(dmax + 1):
        C[d] = 0.5 * ((y0 * code((p[:, 0] + d) % npos, p[:, 1])).sum(1).mean()
                      + (y0 * code(p[:, 0], (p[:, 1] + d) % npos)).sum(1).mean())
    i = int(np.argmax(C < 0.5))
    if i == 0:
        raise ValueError(f"similarity stays above 0.5 out to {dmax} cells")
    return float(i - 1 + (C[i - 1] - 0.5) / (C[i - 1] - C[i]))


def place_rotation(freqs: np.ndarray, amp: float, npos: int, seed: int, jitter: float):
    """docs/place_fields_rotation.tex: ``Q = G^{-1/2} Z``, rows of ``Z`` the code at 2M centres.

    Unit ``u = row * g + col`` is centred near ``(col, row) * Npos / g``, ``g = sqrt(2M)``, so
    unit order runs along x, then y. ``G^{-1/2}`` is taken on the range of ``G``.
    """
    D = 2 * len(freqs)
    g = math.isqrt(D)
    if g * g != D:
        raise ValueError(f"place rotation needs a square number of units, got {D}")
    sp = npos / g
    base = np.array([(col * sp, row * sp) for row in range(g) for col in range(g)])
    rng = np.random.default_rng(seed)
    cs = np.rint(base + rng.uniform(-jitter * sp, jitter * sp, base.shape)).astype(np.int64) % npos
    Z = ideal_code(freqs, amp, npos, cs[:, 0], cs[:, 1])
    ev, V = np.linalg.eigh(Z @ Z.T)
    keep = ev > ev.max() * 1e-10
    Q = (V[:, keep] / np.sqrt(ev[keep])) @ V[:, keep].T @ Z
    return Q, Z, cs, ev, keep, sp


def smoothed_wpg(Wpg: np.ndarray, lambdas, fwhm: float) -> np.ndarray:
    """``W_s`` with ``Wpg @ grid_codes(.., fwhm) == W_s @ grid_codes(.., 0)`` at every position.

    Module ``m``'s block of the smoothed code depends only on that module's
    phase, so it is ``B_m e_phase`` with ``B_m[r, c]`` the block's unit ``r``
    at phase ``c``. Positions ``(i, j)`` with ``i, j < l`` sit at phase
    ``(i, j)`` of module ``l``, which reads ``B_m`` off ``grid_codes``.
    """
    Ws, off = np.array(Wpg, dtype=np.float64), 0
    for l in lambdas:
        i, j = np.meshgrid(np.arange(l), np.arange(l), indexing="ij")
        B = grid_codes(lambdas, i.ravel(), j.ravel(), fwhm).astype(np.float64)[:, off:off + l * l].T
        Ws[:, off:off + l * l] = Wpg[:, off:off + l * l] @ B
        off += l * l
    return Ws


def _phase_sums(W: np.ndarray, lambdas) -> list[tuple[np.ndarray, np.ndarray]]:
    """Per cell: sorted sums over every phase of all modules but the last, and the last module's weights."""
    offs = np.cumsum([0] + [l * l for l in lambdas])
    out = []
    for row in W:
        rest = np.zeros(1)
        for m in range(len(lambdas) - 1):
            rest = (rest[:, None] + row[offs[m]:offs[m + 1]][None, :]).ravel()
        out.append((np.sort(rest), row[offs[-2]:offs[-1]]))
    return out


def active_fraction(W: np.ndarray, lambdas, thresh: float, sums=None) -> float:
    """Fraction of (cell, position) pairs with ``W g_onehot > thresh`` over the whole scaffold, exactly.

    The periods are pairwise coprime and ``Npos`` is their product, so along
    each axis every combination of module phases occurs exactly once (Chinese
    remainder theorem). A cell's input over the scaffold is therefore its
    weight sum over every combination of one phase per module.
    """
    sums = sums if sums is not None else _phase_sums(W, lambdas)
    above = sum(int((a.size - np.searchsorted(a, thresh - b, side="right")).sum()) for a, b in sums)
    return above / (len(sums) * sums[0][0].size * sums[0][1].size)


def matched_thresh(W: np.ndarray, lambdas, target: float) -> float:
    """The threshold at which ``active_fraction`` is ``target``, by bisection."""
    sums = _phase_sums(W, lambdas)
    lo, hi = 0.0, float(max(a[-1] + b.max() for a, b in sums))
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if active_fraction(W, lambdas, mid, sums) > target else (lo, mid)
    return 0.5 * (lo + hi)


# ---------------------------------------------------------------- training patches
def encoder_patches(path: str, lambdas, fwhm) -> list[dict]:
    """The trained encoder's training patches, in the viewer's (x, y).

    ``encoder_training`` names a patch ``(y0, x0)`` but passes ``y0`` as the
    first argument of ``grid_code_batch`` (``data.py``), which indexes the
    codebook's first spatial axis: the axis ``grid_codes`` and this viewer
    call x. So viewer ``x0 = y0s[i]`` and ``y0 = x0s[i]``. The assert pins
    that the two code functions agree on which argument is which.
    """
    from encoder_training.eval_unique_radius import grid_code_batch

    a, b = np.array([3]), np.array([7])
    if not np.allclose(grid_code_batch(lambdas, a, b, fwhm), grid_codes(lambdas, a, b, fwhm)):
        raise RuntimeError("grid_code_batch and grid_codes disagree on axis order")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    ys, xs, sizes = ck["y0s"], ck["x0s"], ck["sizes"]
    return [{"group": "Trained encoder's training patches", "label": f"Patch {i + 1}",
             "x0": int(ys[i]), "y0": int(xs[i]), "S": int(sizes[i])}
            for i in range(len(sizes))]


# ---------------------------------------------------------------- main
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--out", type=Path, default=HERE / "viewer_data")
    args = p.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)

    trained, cfg, gain, fwhm, header = load_probe_encoder(ENCODER)
    trained.eval()
    lambdas = [int(l) for l in cfg.lambdas]
    npos = int(np.prod(lambdas))
    ng = sum(l * l for l in lambdas)
    xs_r, ys_r = arena_xy(REF["x0"], REF["y0"], REF["S"], npos)
    pops, refs = {}, {}

    # grid
    pops["grid"] = {
        "kind": "grid", "label": "Grid code",
        "description": f"Smoothed grid code, modules of period {', '.join(map(str, lambdas))} "
                       f"cells, bump FWHM {fwhm:g} of the period. One unit per module phase.",
        "n_units": ng, "signed": False,
    }
    refs["grid"] = grid_codes(lambdas, xs_r, ys_r, fwhm)

    # ideal
    ideal, _, igain, ifwhm, iheader = load_probe_encoder(IDEAL)
    freqs = ideal.freqs.cpu().numpy().astype(int)
    amp = ideal.amp.cpu().numpy()
    if not np.allclose(amp, amp[0]):
        raise ValueError("viewer assumes equal ideal-encoder weights")
    pops["ideal"] = {
        "kind": "ideal", "label": "Ideal encoder",
        "description": f"Closed-form code whose similarity is a Gaussian of width r = "
                       f"{ideal.r:g} cells: {len(freqs)} plane waves, each as a cos unit "
                       f"and a sin unit.",
        "n_units": 2 * len(freqs), "signed": True, "spec": IDEAL,
        "freqs": freqs.tolist(), "amp": float(amp[0]), "r": float(ideal.r),
    }
    refs["ideal"] = encode_positions(ideal, lambdas, ifwhm, xs_r, ys_r)
    bands = {str(c): draw_frequencies_nmin(ideal.r, len(freqs), ideal.seed, npos, c).tolist()
             for c in BAND_CUTOFFS}
    if bands["0"] != freqs.tolist():
        raise RuntimeError("cutoff 0 draw differs from the ideal encoder's frequencies")
    pops["ideal"]["bands"] = {"cutoffs": BAND_CUTOFFS, "freqs": bands}
    cf = ideal.closed_form(xs_r, ys_r)
    pops["ideal"]["closed_form_max_abs_diff"] = float(np.abs(cf - refs["ideal"]).max())

    # ideal, rotated
    D = 2 * len(freqs)
    signs = np.random.default_rng(ROT["seed"]).choice([-1, 1], size=(ROT["rounds"], D))
    Q = hadamard_rotation(signs)
    refs["ideal_rot"] = (refs["ideal"].astype(np.float64) @ Q.T).astype(np.float32)
    zi, zr = refs["ideal"].astype(np.float64), refs["ideal_rot"].astype(np.float64)
    pops["ideal_rot"] = {
        "kind": "ideal_rot", "label": "Ideal, rotated",
        "description": f"The ideal encoder's {D} units remixed by one fixed random rotation "
                       f"({ROT['rounds']} rounds of random signs and a Walsh-Hadamard transform). "
                       f"The rotation is orthogonal, so the similarity between any two places is "
                       f"exactly the ideal's. Only the single-unit maps differ.",
        "n_units": D, "signed": True, "seed": ROT["seed"], "rounds": ROT["rounds"],
        "signs": signs.astype(int).tolist(),
        "orthogonality_max_abs_diff": float(np.abs(Q @ Q.T - np.eye(D)).max()),
        "kernel_max_abs_diff": float(np.abs(zr @ zr.T - zi @ zi.T).max()),
    }

    # ideal, place-field rotation
    Qp, Zp, cs, ev, keep, sp = place_rotation(freqs, float(amp[0]), npos, PLACE["seed"], PLACE["jitter"])
    Qp32 = Qp.astype(np.float32)
    write_b64(out / "ideal_place_q.b64.txt", Qp32, "<f4")
    # float64 code here: the encoder's float32 rounding leaves its span, which Q^T Q then projects out
    zc = ideal_code(freqs, float(amp[0]), npos, xs_r, ys_r)
    if np.abs(zc - refs["ideal"]).max() > 1e-6:
        raise RuntimeError("ideal_code disagrees with the ideal encoder")
    zp = zc @ Qp.T
    refs["ideal_place"] = zp.astype(np.float32)
    rng = np.random.default_rng(1)
    zrand = ideal_code(freqs, float(amp[0]), npos, rng.integers(0, npos, 512), rng.integers(0, npos, 512))
    yrand = zrand @ Qp.T
    peaks = np.einsum("uk,uk->u", Qp, Zp)                       # unit u at its own centre
    # Half-maximum area within 3r of the centre, as an sd, for 32 units (as in place_fields_rotation.py).
    rr = int(3 * ideal.r)
    d = np.arange(-rr, rr + 1)
    wx, wy = np.meshgrid(d, d, indexing="ij")
    inner = wx ** 2 + wy ** 2 <= (3 * ideal.r) ** 2
    sds = []
    for u in rng.choice(D, 32, replace=False):
        y = ideal_code(freqs, float(amp[0]), npos, (cs[u, 0] + wx[inner]) % npos,
                       (cs[u, 1] + wy[inner]) % npos) @ Qp[u]
        sds.append(math.sqrt((y > peaks[u] / 2).sum() / (2 * math.pi * math.log(2))))
    pct = lambda a: [float(v) for v in np.percentile(a, [5, 50, 95])]
    rank = int(keep.sum())
    pops["ideal_place"] = {
        "kind": "ideal_place", "label": "Ideal, place-field rotation",
        "description": f"The ideal code remixed so that every unit is a place cell, as derived in "
                       f"docs/place_fields_rotation.tex (commit f928d29). Row u of the matrix is the ideal "
                       f"code at a centre c_u. The {D} centres sit on a {math.isqrt(D)} x {math.isqrt(D)} "
                       f"lattice {sp:.1f} cells apart, each moved by up to {PLACE['jitter']:g} of the "
                       f"spacing, and the rows are orthogonalised by Loewdin's symmetric map "
                       f"Q = G^-1/2 Z. Each unit has one field at its centre, peak {np.median(peaks):.2f} "
                       f"and standard deviation about {np.median(sds):.1f} cells (r = {ideal.r:g}), plus a "
                       f"weak ripple over the whole scaffold. This frequency draw repeats some frequencies, "
                       f"so the code spans {rank} of {D} dimensions and G^-1/2 is taken on that span. Every "
                       f"similarity between places still equals the ideal's. A 100 x 100 arena holds on "
                       f"average {D * (100 / npos) ** 2:.1f} of the {D} field centres. Every other unit "
                       f"shows only its ripple there, which looks like Ideal, rotated, so the page lists "
                       f"units by field centre in the arena.",
        "n_units": D, "signed": True, "seed": PLACE["seed"], "jitter": PLACE["jitter"],
        "spacing": sp, "centres": cs.tolist(), "q_file": "ideal_place_q.b64.txt",
        "rank": rank, "gram_eig_min_kept": float(ev[keep].min()),
        "gram_eig_max_dropped": float(ev[~keep].max()) if rank < D else 0.0,
        "peak_at_centre_pct_5_50_95": pct(peaks), "half_max_sd_pct_5_50_95_of_32": pct(sds),
        "kernel_max_abs_diff": float(np.abs(zp @ zp.T - zc @ zc.T).max()),
        "kernel_random_positions_max_abs_diff": float(np.abs(yrand @ yrand.T - zrand @ zrand.T).max()),
        "float32_max_abs_diff": float(np.abs(zc @ Qp32.T.astype(np.float64) - zp).max()),
    }
    for k in ("kernel_max_abs_diff", "kernel_random_positions_max_abs_diff"):
        if pops["ideal_place"][k] > 1e-9:
            raise RuntimeError(f"place-field rotation changes the ideal's similarity: {k} {pops['ideal_place'][k]}")

    # ideal, sparse ReLU: a draw at r, the same rotation, threshold for a fraction active, unit length
    from statistics import NormalDist
    a0 = float(amp[0])
    hw_ideal = kernel_half_width(lambda x, y: ideal_code(freqs, a0, npos, x, y), npos)
    pops["ideal"]["half_width_sampled"] = hw_ideal
    sparse_text = {
        "ideal_sparse": "The probe's sparse non-negative code (spec ideal:r=23.2,relu_mix=1,active=0.1). "
                        "The ideal code drawn at r = 23.2, remixed by the same rotation as Ideal, rotated, "
                        "thresholded so about 10% of units fire at each place, then scaled to unit length at "
                        "each place. r = 23.2 makes its similarity peak as wide as the ideal's (half-width "
                        "19.4 cells). In the navigation probe it matches the ideal except direction (4.7 "
                        "against 1 degree) and needs no inhibition.",
        "ideal_sparse20": "The same construction as Sparse ReLU (10%) with 20% of units active (spec "
                          "ideal:r=18.8,relu_mix=1,active=0.2). The ideal code drawn at r = 18.8, remixed by "
                          "the same rotation as Ideal, rotated, thresholded so about 20% of units fire at each "
                          "place, then scaled to unit length at each place. r = 18.8 makes its similarity peak "
                          "as wide as the ideal's (half-width {hw:.1f} cells against {hwi:.1f}, both measured "
                          "the same way). It has not been run through the navigation probe.",
    }
    for key, spec_p, label in [("ideal_sparse", SPARSE, "Sparse ReLU (10%)"),
                               ("ideal_sparse20", SPARSE20, "Sparse ReLU (20%)")]:
        sfreqs = draw_frequencies_nmin(spec_p["r"], len(freqs), ideal.seed, npos, 0).astype(np.int64)
        thresh = NormalDist().inv_cdf(1 - spec_p["active"]) / math.sqrt(D)
        refs[key] = sparse_code(sfreqs, a0, npos, Q, thresh, xs_r, ys_r).astype(np.float32)
        hw = kernel_half_width(lambda x, y: sparse_code(sfreqs, a0, npos, Q, thresh, x, y), npos)
        pre = ideal_code(sfreqs, a0, npos, xs_r, ys_r) @ Q.T
        pops[key] = {
            "kind": "ideal_sparse", "label": label,
            "description": sparse_text[key].format(hw=hw, hwi=hw_ideal),
            "n_units": D, "signed": False, "r": spec_p["r"], "active": spec_p["active"],
            "thresh": thresh, "amp": a0, "freqs": sfreqs.tolist(),
            "spec": f"ideal:r={spec_p['r']:g},n_freq=512,seed=0,gain=100,relu_mix=1,active={spec_p['active']:g}",
            "active_fraction_ref_arena": float((pre > thresh).mean()),
            "half_width_sampled": hw,
        }

    # trained, untrained
    pops["trained"] = export_mlp(
        "trained", trained, gain, lambdas, fwhm, npos, out, "Trained encoder",
        "Embedding net from the cosyne figures (att0.5, seed 43): 434 inputs, four "
        "256-unit GELU layers, 1024 outputs, tanh(100 z), unit norm.")
    pops["trained"]["encoder"] = ENCODER
    refs["trained"] = encode_positions(trained, lambdas, fwhm, xs_r, ys_r)

    relu_enc, rcfg, rgain, rfwhm, _ = load_probe_encoder(ENCODER_RELU)
    relu_enc.eval()
    if rcfg.output_nonlinearity != "relu" or list(rcfg.lambdas) != lambdas or rfwhm != fwhm:
        raise RuntimeError(f"{ENCODER_RELU}: expected a relu encoder on the same grid code")
    pops["trained_relu"] = export_mlp(
        "trained_relu", relu_enc, rgain, lambdas, fwhm, npos, out, "Trained encoder, ReLU k128",
        "The trained encoder's config (att0.5, seed 43, same training patches) with relu(z) in "
        "place of tanh(100 z), gain 1, and a loss floor of 128 effective active units per code "
        "(w65_relu_density, k128). Non-negative, unit norm. Hopfield probe continuous reach "
        "0.935 against the tanh encoder's 0.982 (K=5, three scaffold draws).")
    pops["trained_relu"]["encoder"] = ENCODER_RELU
    refs["trained_relu"] = encode_positions(relu_enc, lambdas, fwhm, xs_r, ys_r)
    pops["trained_relu"]["mean_active_fraction"] = float(
        (refs["trained_relu"] > 0).mean())

    torch.manual_seed(0)
    untrained = create_encoder(cfg, "cpu").eval()
    pops["untrained"] = export_mlp(
        "untrained", untrained, float(untrained.gain), lambdas, fwhm, npos, out,
        "Untrained encoder",
        "Same architecture and gain as the trained encoder, with its random initial "
        "weights (torch seed 0), the control in the cosyne encoder figure.")
    refs["untrained"] = encode_positions(untrained, lambdas, fwhm, xs_r, ys_r)

    # trained, sparse non-negative (w72)
    sparse_enc, _scfg, _sgain, sfwhm, _sheader = load_probe_encoder(SPARSE_ENCODER)
    sparse_enc.eval()
    pops["trained_sparse"] = export_sparse_mlp(
        "trained_sparse", sparse_enc, lambdas, sfwhm, npos, out, "Trained, ReLU 20%",
        "Encoder trained with att0.5's loss and data (w52, attract 0.5, within-environment pairs) but "
        "a sparse non-negative output and 2048 units (wave w72, seed 43): at each place the 2048 "
        "values are standardised, each unit's homeostatic offset is subtracted, and the top 20% by "
        "rank take a fixed graded profile, so 410 units fire. The offsets were set during training "
        "so each unit fires at about 20% of places. In the navigation probe the memory subtracts "
        "one inhibition constant from every unit (global inhibition); the maps show the "
        "encoder's activity before that.")
    pops["trained_sparse"]["encoder"] = SPARSE_ENCODER
    refs["trained_sparse"] = encode_positions(sparse_enc, lambdas, sfwhm, xs_r, ys_r)

    # hippocampus
    hpc_check = check_hpc_recipe()
    if hpc_check["wpg_max_abs_diff"] != 0 or hpc_check["pbook_max_abs_diff"] > 1e-12:
        raise RuntimeError(f"hippocampus recipe disagrees with build_scaffold: {hpc_check}")
    Wpg = draw_wpg(HPC["Np"], ng, HPC["c"], HPC["seed"])
    write_b64(out / "hippocampus_wpg.b64.txt", Wpg, "<f8")
    pops["hippocampus"] = {
        "kind": "hpc", "label": "Hippocampus",
        "description": f"Vector-HaSH place layer with the headline controller's settings "
                       f"({HPC['Np']} cells, threshold {HPC['thresh']:g}, c {HPC['c']:g}) on "
                       f"the one-hot grid code. A seed-{HPC['seed']} draw: the cosyne "
                       f"controller ran without this layer.",
        "n_units": HPC["Np"], "signed": False, "thresh": HPC["thresh"],
        "c": HPC["c"], "seed": HPC["seed"], "wpg_file": "hippocampus_wpg.b64.txt",
        "recipe_check": hpc_check,
        "zeroed_fraction": float((Wpg == 0).mean()),
    }
    refs["hippocampus"] = hpc_rates(Wpg, lambdas, HPC["thresh"], xs_r, ys_r)

    # hippocampus on the smoothed grid code, at the threshold that keeps the one-hot layer's sparsity
    assert npos == math.prod(lambdas) and all(
        math.gcd(a, b) == 1 for k, a in enumerate(lambdas) for b in lambdas[k + 1:]), lambdas
    Ws = smoothed_wpg(Wpg, lambdas, fwhm)
    f_onehot = active_fraction(Wpg, lambdas, HPC["thresh"])
    ts = round(matched_thresh(Ws, lambdas, f_onehot), 2)
    f_smooth = active_fraction(Ws, lambdas, ts)
    f_same = active_fraction(Ws, lambdas, HPC["thresh"])
    write_b64(out / "hippocampus_smooth_wpg.b64.txt", Ws, "<f8")
    g_s = grid_codes(lambdas, xs_r, ys_r, fwhm).astype(np.float64)
    refs["hippocampus_smooth"] = nonlin(g_s @ Wpg.T, thresh=ts)          # direct, not through Ws
    pops["hippocampus"]["active_fraction"] = f_onehot
    pops["hippocampus_smooth"] = {
        "kind": "hpc", "label": "Hippocampus, smoothed input",
        "description": f"The same place layer and weights as Hippocampus, fed the smoothed grid "
                       f"code (bump FWHM {fwhm:g} of the period, the encoder's input) instead of "
                       f"the one-hot code. Threshold {ts:g} keeps the one-hot layer's sparsity "
                       f"({f_smooth:.1%} of cell-position pairs active over the scaffold). At the "
                       f"one-hot layer's threshold {HPC['thresh']:g}, {f_same:.1%} would be active.",
        "n_units": HPC["Np"], "signed": False, "thresh": ts, "fwhm_ratio": float(fwhm),
        "c": HPC["c"], "seed": HPC["seed"], "wpg_file": "hippocampus_smooth_wpg.b64.txt",
        "active_fraction": f_smooth, "active_fraction_onehot": f_onehot,
        "active_fraction_at_onehot_thresh": f_same,
        "fold_max_abs_diff": float(np.abs(hpc_rates(Ws, lambdas, ts, xs_r, ys_r)
                                          - refs["hippocampus_smooth"]).max()),
    }
    if pops["hippocampus_smooth"]["fold_max_abs_diff"] > 1e-9:
        raise RuntimeError(f"smoothed Wpg disagrees with the direct projection: {pops['hippocampus_smooth']}")

    for name, ref in refs.items():
        fname = f"{name}_ref.b64.txt"
        write_b64(out / fname, ref, "<f4")
        pops[name]["ref_file"] = fname
        assert ref.shape == (REF["S"] ** 2, pops[name]["n_units"]), (name, ref.shape)

    arenas = encoder_patches(ENCODER, lambdas, fwhm)
    if encoder_patches(ENCODER_RELU, lambdas, fwhm) != arenas:
        raise RuntimeError("the two trained encoders' training patches differ; the page "
                           "draws one set for both")
    manifest = {
        "git_sha": git_sha(), "lambdas": lambdas, "npos": npos, "fwhm_ratio": float(fwhm),
        "ref_arena": REF, "populations": pops, "arenas": arenas,
        "encoder_header": header,
    }
    with open(out / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=1, default=str)
    total = sum(f.stat().st_size for f in out.iterdir())
    for name, pop in pops.items():
        checks = {k: v for k, v in pop.items() if "diff" in k or k == "recipe_check"}
        print(f"  {name:12s} {pop['n_units']:5d} units  {checks}")
    cover = sum(a["S"] ** 2 for a in arenas) / npos ** 2
    print(f"  {len(arenas)} encoder training patches ({cover:.1%} of the scaffold); "
          f"wrote {out} ({total / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
