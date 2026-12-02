"""Lifetimes, scoring and result files of the capacity test (B19).

**A lifetime** (``draw_lifetime``, ``eval_lifetime``). N arenas from one arena
set, in a random order. Each arena gets one ``analysis.idea4.motion.search``
(a correlated wander from a random cell, then an approach to the goal), and
the memory stores at the search's first arrival within the goal radius, by
Agent-HaSH's rule (``keys.write_cell``, ``keys.store_value``). After the last
write, ``READS_PER_ARENA`` reads in every arena, at cells drawn uniformly from
the cells outside the goal radius (``testsets.legal_start_cells``, where
episodes start) and headings uniform in [-pi, pi). Every read sees the memory
after all N writes; a Hebbian read does not change ``W`` and the run checks its
fingerprint before and after.

**Pairing.** A lifetime's draws (arena order, searches, read cells and
headings) depend on (stream, family, N, lifetime index) and the arena set's
goals, not on the key. All three keys read the same cells. In the crowd
family the draws do not depend on the spacing either, and a crowd set's walls
and goals are the same at every spacing, so the spacings differ only in where
the arenas sit on the scaffold.

**Arena sets.** Lifetime i reads protocol seed ``i mod 8``'s set: the T0 test
set (30 arenas, N up to 30), the lattice set (119 arenas, N up to 100) or the
crowd set at each spacing (exactly N arenas). The test and lattice families
take a random N of the set; the crowd family takes all N.

**Scores**, per key and recall step (one and two steps for xi, one for view,
view_mask and grid; ``memory.py``; so keys compare fairly only at q1): the angle between q and the true direction to the goal,
the fraction of reads within 45 degrees (chance 0.25), the median angle error,
both by distance from the goal and the 45-degree fraction by write position
(oldest first), and the size of q and of the read ``||W k||``. A read whose key
overlaps no stored key (``W k = 0``, possible for view keys) has no direction:
it counts as a miss at 180 degrees, and each step's ``nonempty`` block scores
the reads that are not empty alone. Standard errors: over lifetimes, and over
the 8 protocol seeds' arena sets (the mean of each set's lifetimes, so arenas
shared between lifetimes are not counted as independent). The median's are
bootstrap standard errors over lifetimes and over sets. Lifetimes start at 64
and double until both standard errors of every 45-degree fraction are below
0.02, up to 512.

**View keys once per lifetime.** A view key depends on the arena's walls,
panorama, cell and heading, not on where the arena sits, so a crowd lifetime
ray-casts its views once and every spacing reuses them (``eval_lifetime``'s
``canvases``; the reuse is refused unless the arenas' walls and goals match).

**Parity gate.** ``run_curve`` writes nothing unless ``parity.json`` passes
``check_parity`` for the running commit and device: every exact difference of
``HebbianKV(auto=True)`` against ``Hopfield`` (W, the state and q after each
step, the read's norm) finite and exactly 0, the hetero path within its stated
tolerance (``memory.parity_hetero``), and the encoder on the grid key within
``GRID_KEY_TOL`` of ``encoded_Phi``. ``run_all`` runs ``run_parity`` first.
Every result file holds a copy of the parity record it was gated on.

**Files**: ``paths.capacity_dir()/s<stream>/<key>_<source>_N<N>.json``,
``source`` one of ``testset``, ``lattice``, ``crowd_s<spacing>``, written
atomically, and ``parity.json`` (``memory.parity`` on real writes and reads).
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass

import numpy as np
import torch

from analysis.idea4 import motion
from hopfield_nav.world import domains as dom

from .. import testsets
from ..stream import git_sha
from . import arenas as A
from .keys import KEYS, VIEW_KEYS, KeyMaker, store_value, view_key, write_cell
from .memory import (HebbianKV, fingerprint, kv_read, new_xi_memory, parity,
                     q_steps, xi_read)

FORMAT_VERSION = 1
FAMILIES = ("testset", "lattice", "crowd")
N_VALUES = (1, 2, 3, 5, 10, 20, 30, 50, 75, 100)
TESTSET_N = 30
READS_PER_ARENA = 32
LIFETIMES = 64
MAX_LIFETIMES = 512
SE_TARGET = 0.02
N_PROTOCOL = len(A.PROTOCOL_SEEDS)
DIST_EDGES = (1.0, 2.0, 4.0, 8.0, 14.0, 28.0)      # bins (lo, hi]
NEAR_GOAL = 2.0
CHANCE45 = 0.25
EMPTY_ERR = 180.0
HIST_BINS = 3600                                   # 0.05 degree bins for the median
BOOTSTRAP = 200
LIFETIME_TAG = "pm.capacity.lifetime.v1"
SEARCH = {"wander_min": 5, "wander_max": 60, "noise": 0.3, "max_steps": 60}
PARITY_FILE = "parity.json"
# The encoder applied to a batch of read cells against encoded_Phi, which
# precompute_encoded_phi built in its own batches: float32 GPU matmuls of other
# shapes may sum in another order. The real scaffold gave 0 on an A100 (job
# 31391896); the bound is for other GPUs.
GRID_KEY_TOL = 1e-5


class ParityError(RuntimeError):
    """No result is written: the parity record is missing, stale or failing."""


# ---------------------------------------------------------------------------
# Context: the run's config, encoder and scaffold
# ---------------------------------------------------------------------------

@dataclass
class Context:
    field: object
    cfg: object
    keys: KeyMaker
    device: torch.device
    info: dict          # run.json, encoder and git provenance


FIELD_KEYS = ("encoder_checkpoint", "encoder_gain", "fwhm_ratio")


def run_config(stream: int):
    """``(cfg, info)`` from the stream's source run, checked against the
    stream's sidecar (the run.json sha256 it recorded at export)."""
    from pathlib import Path

    from hopfield_nav.evaluation.checkpoint_io import cfg_from_checkpoint

    rec = testsets.stream_record(stream)
    run_dir = Path(rec.meta["source_run_dir"])
    sha = A.sha256_file(run_dir / "run.json")
    if rec.meta.get("run_json_sha256") not in (None, sha):
        raise RuntimeError(f"{run_dir}/run.json changed since stream {stream} "
                           "was exported")
    with open(run_dir / "run.json") as f:
        run = json.load(f)
    cfg = cfg_from_checkpoint(run["config"])
    if cfg.hopfield.beta is None:
        raise RuntimeError("run.json records no hopfield beta")
    import run_manifest

    enc_path = cfg.encoder_checkpoint
    enc_sha = A.sha256_file(enc_path)
    # run.json's encoder sha256 is run_manifest.file_digest: the first megabyte.
    enc_digest = run_manifest.file_digest(enc_path)
    want = (run.get("encoder") or {}).get("sha256")
    if want and want != enc_digest:
        raise RuntimeError(f"{enc_path}'s first megabyte hashes to "
                           f"{enc_digest[:12]}, run.json recorded {want[:12]}")
    info = {"source_run_dir": str(run_dir), "run_json_sha256": sha,
            "source_git": run.get("git"),
            "encoder": {"path": enc_path, "sha256": enc_sha,
                        "sha256_first_mb": enc_digest,
                        "sha256_first_mb_in_run_json": want},
            "git_sha": git_sha()}
    return cfg, info


def field_signature(cfg) -> dict:
    return {"encoder_checkpoint": cfg.encoder_checkpoint,
            "encoder_gain": cfg.encoder_gain, "fwhm_ratio": cfg.fwhm_ratio,
            "lambdas": list(cfg.vectorhash.lambdas), "Npos": cfg.vectorhash.Npos,
            "static_vectorhash": cfg.vectorhash.static_vectorhash}


def memory_signature(cfg) -> dict:
    import dataclasses
    return {"hopfield": dataclasses.asdict(cfg.hopfield),
            "env": dataclasses.asdict(cfg.env),
            "input_hopfield_multistep": list(cfg.agent.input_hopfield_multistep or []),
            "input_hopfield_raw": cfg.agent.input_hopfield_raw,
            "hopfield_mode": cfg.agent.hopfield_mode,
            "movement_mode": cfg.agent.movement_mode}


def build_context(streams, device: str = "cuda", log=print) -> dict:
    """One scaffold for every stream given, built as ``train_navigate`` builds
    it (``load_encoder`` with the run's gain, then ``build_field``). Refuses
    streams whose runs differ in anything the field or the memory reads."""
    from hopfield_nav.encoder_io import load_encoder
    from hopfield_nav.training.world_setup import build_field

    dev = torch.device(device if (device != "cuda" or torch.cuda.is_available())
                       else "cpu")
    cfgs = {s: run_config(s) for s in streams}
    first = cfgs[streams[0]][0]
    for s, (cfg, _) in cfgs.items():
        if field_signature(cfg) != field_signature(first) or \
                memory_signature(cfg) != memory_signature(first):
            raise RuntimeError(f"stream {s}'s run differs from stream "
                               f"{streams[0]}'s in its field or memory settings; "
                               "run them separately")
    cfg = first
    cfg.device = str(dev)
    t0 = time.time()
    encoder, _, gain = load_encoder(cfg.encoder_checkpoint, str(dev), cfg.encoder_gain)
    if float(gain) != float(cfg.encoder_gain):
        raise RuntimeError(f"encoder gain {gain} != run's {cfg.encoder_gain}")
    field = build_field(cfg, encoder)
    del field.gbook          # 10 GB of float64 nothing here reads
    log(f"scaffold built in {time.time() - t0:.0f} s: encoded_Phi "
        f"{field.encoded_Phi.shape}")
    out = {}
    for s, (c, info) in cfgs.items():
        c.device = str(dev)
        info = dict(info, field_build_seconds=round(time.time() - t0, 1))
        out[s] = Context(field, c, KeyMaker(field, c), dev, info)
    return out


# ---------------------------------------------------------------------------
# Arena sets
# ---------------------------------------------------------------------------

def arena_set(stream: int, family: str, protocol_seed: int, n: int | None = None,
              spacing: int | None = None):
    """``(arenas, name, sha256, spacing)`` of one protocol seed's set. A test
    set's spacing is None: its arenas are at least 80 apart, at random."""
    if family == "testset":
        name = testsets.file_name("test", protocol_seed)
        return (testsets.load(stream, protocol_seed, "test"), name,
                testsets.set_sha256(stream, protocol_seed, "test"), None)
    if family == "lattice":
        name = A.lattice_name(protocol_seed)
    elif family == "crowd":
        name = A.crowd_name(n, spacing, protocol_seed)
    else:
        raise ValueError(f"unknown family {family!r}")
    arenas, sha, rec = A.load_set(stream, name)
    return arenas, name, sha, int(rec["spacing"])


def source_name(family: str, spacing: int | None) -> str:
    return f"crowd_s{int(spacing)}" if family == "crowd" else family


def result_path(stream: int, key: str, family: str, N: int,
                spacing: int | None = None):
    return A.stream_dir(stream) / f"{key}_{source_name(family, spacing)}_N{int(N)}.json"


# ---------------------------------------------------------------------------
# One lifetime
# ---------------------------------------------------------------------------

@dataclass
class Draw:
    """One lifetime's draws, independent of key, placement and spacing."""

    index: int
    protocol_seed: int
    order: np.ndarray          # (N,) indices into the set, oldest write first
    arrival: np.ndarray        # (N, 2) first-arrival cells
    arrival_psi: np.ndarray    # (N,) heading at the arrival
    first_step: np.ndarray     # (N,) the arrival's step in the search
    cells: np.ndarray          # (N, R, 2) read cells, arena coordinates
    psi: np.ndarray            # (N, R) read headings


def draw_lifetime(stream: int, family: str, N: int, index: int, goals,
                  size: int, radius: float, reads: int = READS_PER_ARENA) -> Draw:
    """The draws of lifetime ``index``: arena order from the set (whose goals
    are ``goals``), one search per arena, and the read cells and headings."""
    rng = np.random.RandomState(dom.stable_hash(LIFETIME_TAG, stream, family, N, index))
    n_set = len(goals)
    if family == "crowd":
        if n_set != N:
            raise ValueError(f"a crowd lifetime reads all {n_set} arenas, not {N}")
        order = rng.permutation(N)
    else:
        if N > n_set:
            raise ValueError(f"the set holds {n_set} arenas, asked for {N}")
        order = rng.permutation(n_set)[:N]
    arrival = np.zeros((N, 2), dtype=np.int64)
    arrival_psi = np.zeros(N)
    first = np.zeros(N, dtype=np.int64)
    cells = np.zeros((N, reads, 2), dtype=np.int64)
    psi = np.zeros((N, reads))
    for t, j in enumerate(order):
        goal = tuple(int(v) for v in goals[int(j)])
        gen = torch.Generator().manual_seed(
            dom.stable_hash(LIFETIME_TAG, stream, family, N, index, "search", t))
        path, heads, f = motion.search(torch.tensor([goal]), size, gen,
                                       radius=radius, **SEARCH)
        f = int(f[0])
        if f >= len(path):
            raise RuntimeError(f"lifetime {index} arena {t}: the search never "
                               f"arrived within {radius} of {goal}")
        a = path[f, 0].numpy()
        if float(np.hypot(*(a - np.array(goal)))) > radius:
            raise RuntimeError(f"lifetime {index} arena {t}: arrival {a} is not "
                               f"within {radius} of {goal}")
        arrival[t], arrival_psi[t], first[t] = a, float(heads[f, 0]), f
        legal = np.array(testsets.legal_start_cells(size, goal, radius))
        cells[t] = legal[rng.randint(len(legal), size=reads)]
        psi[t] = rng.uniform(-math.pi, math.pi, size=reads)
    return Draw(index, index % N_PROTOCOL, order, arrival, arrival_psi, first,
                cells, psi)


def angle_error(q: np.ndarray, true: np.ndarray, empty=None) -> np.ndarray:
    """Degrees between q and the true direction, (..., 2) -> (...)."""
    qn = np.linalg.norm(q, axis=-1)
    tn = np.linalg.norm(true, axis=-1)
    cos = (q * true).sum(-1) / np.maximum(qn * tn, 1e-30)
    err = np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))
    if empty is not None:
        err = np.where(empty, EMPTY_ERR, err)
    return err


def store_values(ctx: Context, arenas, draw: Draw) -> list:
    """The pattern each arena's store writes (``keys.store_value``)."""
    allow = bool(ctx.cfg.env.allow_offcell_store)
    return [store_value(ctx.field, draw.arrival[t], a.goal, a.offset, allow)
            for t, a in enumerate(arenas)]


def write_keys(ctx: Context, key: str, arenas, draw: Draw) -> np.ndarray:
    """(N, key_dim) keys of the N stores: read at ``write_cell`` with the
    heading the search arrived with."""
    allow = bool(ctx.cfg.env.allow_offcell_store)
    return np.concatenate([
        ctx.keys.key(key, a, [write_cell(draw.arrival[t], a.goal, allow)],
                     [draw.arrival_psi[t]]) for t, a in enumerate(arenas)])


def write_memory(ctx: Context, key: str, arenas, draw: Draw, values=None,
                 keys_w=None):
    """A fresh memory holding the lifetime's N stores, oldest first.

    xi: Agent-HaSH's ``Hopfield``, ``input_memory(value)``. view, view_mask and
    grid: ``HebbianKV.write(value, key)`` with the key from ``write_keys``
    (or ``keys_w``, the same keys computed by the caller).
    """
    cfg, km = ctx.cfg, ctx.keys
    values = store_values(ctx, arenas, draw) if values is None else values
    D = int(ctx.field.encoded_Phi.shape[-1])
    if key == "xi":
        mem = new_xi_memory(cfg, D, ctx.device)
        for v in values:
            mem.input_memory(torch.from_numpy(v).float())
        return mem
    keys_w = write_keys(ctx, key, arenas, draw) if keys_w is None else keys_w
    mem = HebbianKV(D, km.key_dim(key), beta=cfg.hopfield.beta,
                    alpha=cfg.hopfield.alpha, device=ctx.device)
    for t in range(len(arenas)):
        mem.write(torch.from_numpy(values[t]),
                  torch.from_numpy(np.ascontiguousarray(keys_w[t])))
    return mem


def _view_canvases(ctx: Context, arenas, draw: Draw, canvases: dict) -> dict:
    """The lifetime's whole canvases (write and read), ray-cast once and kept
    in ``canvases`` for every placement of the same arenas."""
    allow = bool(ctx.cfg.env.allow_offcell_store)
    sig = (draw.index, tuple(a.wall_seed for a in arenas),
           tuple(tuple(a.goal) for a in arenas),
           tuple((a.size, a.wall_resolution, a.distal_amp) for a in arenas))
    if canvases.get("sig") not in (None, sig):
        raise RuntimeError("view canvases reused across different arenas")
    if "read" not in canvases:
        km = ctx.keys
        canvases["write"] = np.concatenate([
            km.canvas(a, [write_cell(draw.arrival[t], a.goal, allow)],
                      [draw.arrival_psi[t]]) for t, a in enumerate(arenas)])
        canvases["read"] = np.concatenate([km.canvas(a, draw.cells[t], draw.psi[t])
                                           for t, a in enumerate(arenas)])
        canvases["sig"] = sig
    return canvases


def eval_lifetime(ctx: Context, arenas, draw: Draw, keys=KEYS,
                  canvases: dict | None = None) -> dict:
    """Write the lifetime's N arenas (``arenas`` in write order), read them all.

    ``canvases``: a dict the caller keeps across placements of the same arenas
    (the crowd's spacings), so view keys are ray-cast once per lifetime.
    Returns ``{key: {"err": {step: (N, R)}, "q_norm": {step: (N, R)},
    "read_norm": (N, R), "empty": (N, R)}}`` and ``"dist"`` (N, R).
    """
    field, cfg, km = ctx.field, ctx.cfg, ctx.keys
    N, R = draw.cells.shape[:2]
    goals = np.array([a.goal for a in arenas], dtype=np.int64)
    offs = np.array([a.offset for a in arenas], dtype=np.int64)
    true = (goals[:, None, :] - draw.cells).astype(np.float64)
    pos = (draw.cells + offs[:, None, :]).reshape(-1, 2)       # scaffold cells
    emb = np.concatenate([km.xi(a, draw.cells[t]) for t, a in enumerate(arenas)])
    values = store_values(ctx, arenas, draw)
    out = {"dist": np.linalg.norm(true, axis=-1)}
    if any(k in VIEW_KEYS for k in keys):
        canvases = _view_canvases(ctx, arenas, draw,
                                  {} if canvases is None else canvases)
    for key in keys:
        if key in VIEW_KEYS:
            kw = view_key(key, canvases["write"])
            kr = view_key(key, canvases["read"])
        elif key != "xi":
            kw = write_keys(ctx, key, arenas, draw)
            kr = np.concatenate([km.key(key, a, draw.cells[t], draw.psi[t])
                                 for t, a in enumerate(arenas)])
        mem = write_memory(ctx, key, arenas, draw, values,
                           None if key == "xi" else kw)
        fp = fingerprint(mem.W)
        if key == "xi":
            res = xi_read(field, cfg, mem, emb, pos, (0, 0), ctx.device)
            empty = np.zeros(len(pos), dtype=bool)
        else:
            res = kv_read(field, cfg, mem, emb, kr, pos, (0, 0))
            empty = res["empty"]
        if fingerprint(mem.W) != fp:
            raise RuntimeError(f"reading changed the {key} memory")
        rec = {"err": {}, "q_norm": {},
               "read_norm": res["read_norm"].reshape(N, R),
               "empty": empty.reshape(N, R)}
        for s, q in res["q"].items():
            q = q.reshape(N, R, 2)
            rec["err"][s] = angle_error(q, true, rec["empty"])
            rec["q_norm"][s] = np.linalg.norm(q, axis=-1)
        out[key] = rec
    return out


# ---------------------------------------------------------------------------
# Scores
# ---------------------------------------------------------------------------

def _hist(err: np.ndarray) -> np.ndarray:
    idx = np.minimum((np.asarray(err) / 180.0 * HIST_BINS).astype(np.int64),
                     HIST_BINS - 1)
    return np.bincount(idx.ravel(), minlength=HIST_BINS)


def _hist_median(h: np.ndarray) -> float:
    c = np.cumsum(h)
    k = int(np.searchsorted(c, c[-1] / 2.0))
    return (k + 0.5) * 180.0 / HIST_BINS


def _bootstrap_median_se(hists: np.ndarray, groups: np.ndarray, seed: int) -> float:
    """SE of the pooled median, resampling the rows of ``hists`` grouped by
    ``groups`` (each group drawn whole)."""
    labels = np.unique(groups)
    gh = np.stack([hists[groups == g].sum(0) for g in labels])
    rng = np.random.RandomState(seed)
    meds = [_hist_median(gh[rng.randint(len(labels), size=len(labels))].sum(0))
            for _ in range(BOOTSTRAP)]
    return float(np.std(meds, ddof=1))


def _mean_se(x: np.ndarray, groups: np.ndarray) -> dict:
    x = np.asarray(x, dtype=np.float64)
    cl = np.array([x[groups == g].mean() for g in np.unique(groups)])
    return {"mean": float(x.mean()),
            "se_lifetime": float(x.std(ddof=1) / math.sqrt(len(x))) if len(x) > 1 else None,
            "se_cluster": float(cl.std(ddof=1) / math.sqrt(len(cl))) if len(cl) > 1 else None,
            "lifetime_sd": float(x.std(ddof=1)) if len(x) > 1 else None}


def _nonempty(errs: list, empties: list, groups: np.ndarray) -> dict:
    """The 45-degree fraction and median over the reads that are not empty.
    The lifetime mean and its SEs use the lifetimes with a non-empty read."""
    keep = [~np.asarray(m, dtype=bool) for m in empties]
    n = int(sum(k.sum() for k in keep))
    total = int(sum(k.size for k in keep))
    out = {"n_reads": n, "frac_of_reads": n / total if total else None,
           "frac45": None, "frac45_pooled": None, "median_err_deg": None,
           "n_lifetimes": int(sum(bool(k.any()) for k in keep))}
    if n == 0:
        return out
    pooled = np.concatenate([e[k] for e, k in zip(errs, keep)])
    rows = [i for i, k in enumerate(keep) if k.any()]
    frac = np.array([(errs[i][keep[i]] < 45.0).mean() for i in rows])
    out["frac45"] = _mean_se(frac, np.asarray(groups)[rows])
    out["frac45_pooled"] = float((pooled < 45.0).mean())
    out["median_err_deg"] = float(np.median(pooled))
    return out


def score_step(errs: list, dists: list, qn: list, groups: np.ndarray,
               seed: int, empties: list | None = None) -> dict:
    """Scores of one key and recall step over lifetimes (lists of (N, R)).
    ``empties`` marks the empty reads, which count as misses at 180 degrees
    in every score but ``nonempty``."""
    frac = np.array([(e < 45.0).mean() for e in errs])
    meanerr = np.array([e.mean() for e in errs])
    hists = np.stack([_hist(e) for e in errs])
    all_e = np.concatenate([e.ravel() for e in errs])
    all_d = np.concatenate([d.ravel() for d in dists])
    all_q = np.concatenate([q.ravel() for q in qn])
    by_pos = np.stack([(e < 45.0).mean(1) for e in errs])         # (L, N)
    bins = []
    for lo, hi in zip(DIST_EDGES[:-1], DIST_EDGES[1:]):
        m = (all_d > lo) & (all_d <= hi)
        bins.append({"lo": lo, "hi": hi, "n_reads": int(m.sum()),
                     "frac45": float((all_e[m] < 45).mean()) if m.any() else None,
                     "median_err_deg": float(np.median(all_e[m])) if m.any() else None})
    near = all_d <= NEAR_GOAL
    return {
        "frac45": _mean_se(frac, groups),
        "median_err_deg": {
            "value": float(np.median(all_e)),
            "se_bootstrap_lifetime": _bootstrap_median_se(
                hists, np.arange(len(errs)), seed),
            "se_bootstrap_cluster": _bootstrap_median_se(hists, groups, seed + 1)},
        "mean_err_deg": _mean_se(meanerr, groups),
        "frac45_by_position": by_pos.mean(0).round(4).tolist(),
        "by_distance": bins,
        "near_goal": {"max_dist": NEAR_GOAL, "n_reads": int(near.sum()),
                      "frac45": float((all_e[near] < 45).mean()) if near.any() else None,
                      "median_err_deg": float(np.median(all_e[near])) if near.any() else None},
        "q_norm": {"median": float(np.median(all_q)), "mean": float(all_q.mean())},
        "lifetime_frac45": frac.round(5).tolist(),
        "nonempty": _nonempty(errs, empties if empties is not None
                              else [np.zeros(e.shape, dtype=bool) for e in errs],
                              groups),
    }


def score_key(results: list, key: str, steps, seed: int) -> dict:
    groups = np.array([r["protocol_seed"] for r in results])
    dists = [r["out"]["dist"] for r in results]
    out = {}
    for s in steps:
        if s not in results[0]["out"][key]["err"]:
            out[f"q{s}"] = None
            continue
        out[f"q{s}"] = score_step([r["out"][key]["err"][s] for r in results], dists,
                                  [r["out"][key]["q_norm"][s] for r in results],
                                  groups, seed + 10 * s,
                                  [r["out"][key]["empty"] for r in results])
    rn = np.concatenate([r["out"][key]["read_norm"].ravel() for r in results])
    em = np.concatenate([r["out"][key]["empty"].ravel() for r in results])
    out["read_norm"] = {"median": float(np.median(rn)), "mean": float(rn.mean())}
    out["empty_frac"] = float(em.mean())
    return out


def worst_se(scores: dict) -> float:
    """The largest standard error of any 45-degree fraction in ``scores``."""
    se = []
    for v in scores.values():
        if isinstance(v, dict) and isinstance(v.get("frac45"), dict) \
                and "se_lifetime" in v["frac45"]:
            se += [v["frac45"]["se_lifetime"] or 0.0, v["frac45"]["se_cluster"] or 0.0]
    return max(se) if se else float("inf")


# ---------------------------------------------------------------------------
# Curves
# ---------------------------------------------------------------------------

def key_definition(key: str) -> str:
    return {
        "xi": "VectorHash.get_encoded_state(cell, offset): encoded_Phi, the run's "
              "encoder on the smoothed grid code; autoassociative store and cue",
        "view": "GridEnv.obs_at(cell, psi) on the arena's env with the run's env "
                "config, placed on memory.plastic.canvas by absolute direction; "
                "the 180 canvas values (unseen slots 0), mask half left out",
        "view_mask": "plan section 3.4's view key: GridEnv.obs_at(cell, psi) on "
                     "memory.plastic.canvas, values and mask (360 numbers), as "
                     "analysis/idea4/gpu_views.GpuPool.canvas builds it",
        "grid": "memory.grid_code.SmoothedGridCode(lambdas, fwhm_ratio, Npos).at: "
                "the smoothed grid code the encoder reads",
    }[key]


def memory_settings(ctx: Context, key: str) -> dict:
    cfg = ctx.cfg
    common = {"beta": cfg.hopfield.beta, "alpha": cfg.hopfield.alpha,
              "scale": 1.0 / ctx.field.encoded_Phi.shape[-1],
              "storage_rule": cfg.hopfield.storage_rule,
              "allow_offcell_store": bool(cfg.env.allow_offcell_store),
              "goal_radius": float(cfg.env.goal_radius),
              "write_normalizes": True}
    if key == "xi":
        return dict(common, cls="hopfield.Hopfield", zero_diag=True,
                    readout="signal.hopfield_signal_at, signal.multistep_q",
                    q_steps=q_steps(cfg), hopfield_steps=cfg.hopfield.steps,
                    multistep=list(cfg.agent.input_hopfield_multistep or []))
    return dict(common, cls="analysis.paper_memory.capacity.memory.HebbianKV",
                auto=False, key_normalized=True, zero_diag=False,
                key_dim=ctx.keys.key_dim(key),
                readout="HebbianKV.step, signal.project_to_signal", q_steps=[1])


def run_curve(ctx: Context, stream: int, family: str, N: int,
              spacings=(None,), keys=KEYS, lifetimes: int = LIFETIMES,
              max_lifetimes: int = MAX_LIFETIMES, se_target: float = SE_TARGET,
              reads: int = READS_PER_ARENA, log=print, parity_rec=None) -> list:
    """Every (key, spacing) file of one (family, N). Returns the paths.

    Refuses (``ParityError``) unless the parity record passes ``check_parity``:
    ``parity_rec`` if given, else ``parity.json``.
    """
    parity_rec = (require_parity(ctx, stream) if parity_rec is None
                  else check_parity(parity_rec, ctx))
    if lifetimes % N_PROTOCOL or max_lifetimes % N_PROTOCOL:
        raise ValueError(f"lifetime counts must be multiples of {N_PROTOCOL}")
    cfg = ctx.cfg
    size, radius = int(cfg.env.size), float(cfg.env.goal_radius)
    sets = {}
    for p in A.PROTOCOL_SEEDS:
        for s in spacings:
            sets[(p, s)] = arena_set(stream, family, p, N, s)
        goals = [tuple(a.goal) for a in sets[(p, spacings[0])][0]]
        walls = [a.wall_seed for a in sets[(p, spacings[0])][0]]
        for s in spacings[1:]:
            if [tuple(a.goal) for a in sets[(p, s)][0]] != goals or \
                    [a.wall_seed for a in sets[(p, s)][0]] != walls:
                raise RuntimeError(f"crowd sets of p{p} differ across spacings in "
                                   "walls or goals")
    steps = q_steps(cfg)
    results = {s: [] for s in spacings}
    t0 = time.time()
    L = lifetimes
    while True:
        for i in range(len(results[spacings[0]]), L):
            p = i % N_PROTOCOL
            base = sets[(p, spacings[0])][0]
            draw = draw_lifetime(stream, family, N, i, [a.goal for a in base],
                                 size, radius, reads)
            canvases = {}                    # view keys: once per lifetime
            for s in spacings:
                arenas = [sets[(p, s)][0][int(j)] for j in draw.order]
                out = eval_lifetime(ctx, arenas, draw, keys, canvases)
                results[s].append({"index": i, "protocol_seed": p, "out": out})
        scored = {s: {k: score_key(results[s], k, steps,
                                   dom.stable_hash(stream, family, N, s, k) % 2**31)
                      for k in keys} for s in spacings}
        worst = max(worst_se(sc) for d in scored.values() for sc in d.values())
        if worst < se_target or L >= max_lifetimes:
            break
        L = min(2 * L, max_lifetimes)
        log(f"  {family} N={N}: worst SE {worst:.4f} >= {se_target}; "
            f"lifetimes -> {L}")
    seconds = time.time() - t0
    written = []
    for s in spacings:
        for k in keys:
            rec = {
                "format_version": FORMAT_VERSION,
                "kind": "pm.capacity.result",
                "stream": int(stream), "key": k, "family": family,
                "source": source_name(family, s), "N": int(N),
                "spacing": sets[(0, s)][3],
                "n_lifetimes": len(results[s]),
                "n_protocol_seeds": N_PROTOCOL,
                "reads_per_arena": int(reads),
                "n_reads": int(len(results[s]) * N * reads),
                "se_target": se_target, "worst_se": worst_se(scored[s][k]),
                "se_target_met": bool(worst_se(scored[s][k]) < se_target),
                "chance_frac45": CHANCE45,
                "config": {
                    "lifetime_seed_rule": f"stable_hash('{LIFETIME_TAG}', stream, "
                                          "family, N, lifetime[, 'search', t])",
                    "lifetime_protocol_seed": "lifetime index mod 8",
                    "arena_choice": ("all N arenas in a random order" if family == "crowd"
                                     else "a random N of the set, in a random order"),
                    "search": dict(SEARCH, fn="analysis.idea4.motion.search",
                                   radius=radius),
                    "reads": "uniform over testsets.legal_start_cells (outside "
                             "the goal radius), heading uniform in [-pi, pi)",
                    "empty_read": f"no direction: a miss at {EMPTY_ERR} degrees",
                    "lifetimes_start": lifetimes, "lifetimes_max": max_lifetimes,
                    "dist_edges": list(DIST_EDGES), "bootstrap": BOOTSTRAP,
                },
                "key_definition": key_definition(k),
                "memory": memory_settings(ctx, k),
                "run": {kk: ctx.info[kk] for kk in
                        ("source_run_dir", "run_json_sha256", "source_git")},
                "encoder": ctx.info["encoder"],
                "git_sha": ctx.info["git_sha"],
                "arena_sets": {sets[(p, s)][1]: sets[(p, s)][2]
                               for p in A.PROTOCOL_SEEDS},
                "scores": scored[s][k],
                "parity": parity_rec,
                "lifetimes": {"protocol_seed": [r["protocol_seed"] for r in results[s]]},
                "seconds_all_spacings_and_keys": round(seconds, 1),
                "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            }
            path = result_path(stream, k, family, N, s)
            A.write_atomic(path, A.dumps(rec))
            written.append(path)
            sc = scored[s][k]
            msg = " ".join(f"q{st} frac45 {sc[f'q{st}']['frac45']['mean']:.3f} "
                           f"med {sc[f'q{st}']['median_err_deg']['value']:.1f}"
                           for st in steps if sc.get(f"q{st}"))
            if sc["empty_frac"] > 0:
                ne = sc["q1"]["nonempty"]
                msg += (f" | empty {sc['empty_frac']:.3f}, non-empty frac45 "
                        f"{ne['frac45_pooled'] if ne['n_reads'] else float('nan'):.3f}")
            log(f"  s{stream} {k:4s} {source_name(family, s):10s} N={N:3d} "
                f"L={len(results[s])}: {msg}  -> {path.name}")
    log(f"  {family} N={N}: {seconds:.0f} s")
    return written


def run_parity(ctx: Context, stream: int, log=print, encoder=None) -> dict:
    """``memory.parity`` on test set p0's 30 goals, written in a random order by
    searches, and 32 reads per arena; writes ``parity.json``. Also checks that
    the grid key is the code the encoder reads: the encoder on
    ``SmoothedGridCode.at`` against ``encoded_Phi`` at the same cells.
    ``encoder`` defaults to the run's (``load_encoder`` with its gain)."""
    cfg = ctx.cfg
    if encoder is None:
        from hopfield_nav.encoder_io import load_encoder
        encoder = load_encoder(cfg.encoder_checkpoint, str(ctx.device),
                               cfg.encoder_gain)[0]
    arenas, name, sha, _ = arena_set(stream, "testset", 0)
    draw = draw_lifetime(stream, "testset", TESTSET_N, 0, [a.goal for a in arenas],
                         int(cfg.env.size), float(cfg.env.goal_radius))
    ar = [arenas[int(j)] for j in draw.order]
    pats = np.stack(store_values(ctx, ar, draw))
    offs = np.array([a.offset for a in ar])
    pos = (draw.cells + offs[:, None, :]).reshape(-1, 2)
    emb = np.concatenate([ctx.keys.xi(a, draw.cells[t]) for t, a in enumerate(ar)])
    rep = parity(ctx.field, cfg, pats, emb, pos, (0, 0), ctx.device)
    g = ctx.keys.grid_code.at(pos[:, 0], pos[:, 1])
    with torch.no_grad():
        xi_from_grid = encoder(torch.from_numpy(g).to(ctx.device)).cpu().numpy()
    rep["grid_key_encoder_vs_encoded_Phi_max_abs_diff"] = float(
        np.abs(xi_from_grid - emb).max())
    rep.update({"stream": int(stream), "arena_set": {name: sha},
                "git_sha": ctx.info["git_sha"], "device": str(ctx.device),
                "device_name": device_name(ctx.device),
                "grid_key_tol": GRID_KEY_TOL,
                "created": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
    rep["failures"] = parity_failures(rep)
    A.write_atomic(A.stream_dir(stream) / PARITY_FILE, A.dumps(rep))
    h = rep["hetero_xi"]
    log(f"  s{stream} parity: HebbianKV(auto) vs Hopfield {rep['exact']}; hetero "
        f"q1 max abs diff {h['q1_max_abs_diff']:.3g} (allclose {h['allclose']}); "
        f"encoder(grid key) vs encoded_Phi "
        f"{rep['grid_key_encoder_vs_encoded_Phi_max_abs_diff']:.3g}; failures "
        f"{rep['failures'] or 'none'}")
    return rep


def device_name(device) -> str:
    dev = torch.device(device)
    if dev.type == "cuda":
        return torch.cuda.get_device_name(dev)
    return dev.type


def _exact_zero(v) -> bool:
    return isinstance(v, (int, float)) and math.isfinite(v) and v == 0.0


def parity_failures(rep: dict) -> list[str]:
    """Every way a parity record fails. Exact entries must be finite and 0
    (``max()`` over floats would let a NaN after the first through, so each is
    tested), the hetero path within its tolerance, the grid key within
    ``GRID_KEY_TOL``."""
    bad = []
    exact = rep.get("exact") or {}
    need = {"W", "read_norm"} | {f"{p}_{s}" for p in ("state", "q")
                                 for s in rep.get("steps") or []}
    if not rep.get("steps") or not need <= set(exact):
        bad.append(f"exact entries missing: {sorted(need - set(exact))}")
    for name, v in sorted(exact.items()):
        if not _exact_zero(v):
            bad.append(f"HebbianKV(auto) vs Hopfield {name}: {v}")
    h = rep.get("hetero_xi") or {}
    if h.get("allclose") is not True or not all(
            isinstance(h.get(f), (int, float)) and math.isfinite(h[f])
            for f in ("q1_max_abs_diff", "W_max_abs_diff", "read_norm_max_abs_diff")):
        bad.append(f"hetero path not within rtol {h.get('rtol')} atol "
                   f"{h.get('atol')}: q1 max abs diff {h.get('q1_max_abs_diff')}")
    g = rep.get("grid_key_encoder_vs_encoded_Phi_max_abs_diff")
    if not (isinstance(g, (int, float)) and math.isfinite(g) and g <= GRID_KEY_TOL):
        bad.append(f"encoder(grid key) vs encoded_Phi {g} > {GRID_KEY_TOL}")
    return bad


def check_parity(rep: dict, ctx: Context) -> dict:
    """``rep`` if it passes for the running commit and device, else
    ``ParityError``."""
    sha = ctx.info.get("git_sha")
    if not sha:
        raise ParityError("the running code has no git sha; parity cannot be "
                          "tied to it")
    if rep.get("git_sha") != sha:
        raise ParityError(f"parity was checked at {rep.get('git_sha')}, the code "
                          f"is {sha}")
    if (rep.get("device"), rep.get("device_name")) != (str(ctx.device),
                                                       device_name(ctx.device)):
        raise ParityError(f"parity was checked on {rep.get('device')} "
                          f"({rep.get('device_name')}), this run is on "
                          f"{ctx.device} ({device_name(ctx.device)})")
    bad = parity_failures(rep)
    if bad:
        raise ParityError("parity fails:\n    " + "\n    ".join(bad))
    return rep


def require_parity(ctx: Context, stream: int) -> dict:
    """``parity.json`` of ``stream``, checked by ``check_parity``."""
    path = A.stream_dir(stream) / PARITY_FILE
    if not path.exists():
        raise ParityError(f"no {path}; run run_parity first")
    with open(path) as f:
        return check_parity(json.load(f), ctx)


def run_all(ctx: Context, stream: int, families=FAMILIES, keys=KEYS, n_values=None,
            lifetimes=LIFETIMES, max_lifetimes=MAX_LIFETIMES, se_target=SE_TARGET,
            reads=READS_PER_ARENA, log=print, encoder=None) -> list:
    """``run_parity``, then every curve, each gated on the parity record
    (``ParityError`` before any result is written if it fails)."""
    run_parity(ctx, stream, log=log, encoder=encoder)
    parity_rec = require_parity(ctx, stream)
    written = []
    for family in families:
        if family == "crowd":
            ns = [n for n in A.CROWD_N if n_values is None or n in n_values]
            spacings = A.CROWD_SPACINGS
        else:
            cap = TESTSET_N if family == "testset" else min(
                len(arena_set(stream, "lattice", p)[0]) for p in A.PROTOCOL_SEEDS)
            ns = [n for n in (n_values or N_VALUES) if n <= cap]
            spacings = (None,)
        for N in ns:
            written += run_curve(ctx, stream, family, N, spacings, keys, lifetimes,
                                 max_lifetimes, se_target, reads, log,
                                 parity_rec=parity_rec)
    return written


def table(stream: int, log=print) -> None:
    """Print every result file of ``stream`` as one line each."""
    rows = []
    for p in sorted(A.stream_dir(stream).glob("*_N*.json")):
        with open(p) as f:
            r = json.load(f)
        rows.append(r)
    order = {k: i for i, k in enumerate(KEYS)}
    rows.sort(key=lambda r: (r["family"], r.get("spacing") or 0, r["N"],
                             order.get(r["key"], 9)))
    log("Keys compare fairly only at q1: view, view_mask and grid have no "
        "two-step readout. +- is the larger of the lifetime and set SEs; "
        "'non-empty' scores q1 over reads with W k != 0.")
    log(f"{'source':11s} {'N':>4s} {'key':9s} {'L':>4s} {'SE<.02':>6s}  "
        f"{'frac45 q1':>18s} {'median q1':>12s}  {'frac45 q2':>18s} "
        f"{'median q2':>12s}  {'empty':>6s} {'non-empty f45':>13s}  file")
    for r in rows:
        sc = r["scores"]

        def cell(s):
            if not sc.get(s):
                return f"{'-':>18s} {'-':>12s}"
            f = sc[s]["frac45"]
            m = sc[s]["median_err_deg"]
            se = max(f["se_lifetime"] or 0, f["se_cluster"] or 0)
            sem = max(m["se_bootstrap_lifetime"], m["se_bootstrap_cluster"])
            return f"{f['mean']:8.3f} +- {se:.3f}  {m['value']:6.1f} +- {sem:4.1f}"
        ne = sc["q1"].get("nonempty") or {}
        nef = ne.get("frac45_pooled")
        log(f"{r['source']:11s} {r['N']:4d} {r['key']:9s} {r['n_lifetimes']:4d} "
            f"{'yes' if r['se_target_met'] else 'no':>6s}  {cell('q1')}  {cell('q2')}  "
            f"{sc.get('empty_frac', 0.0):6.3f} "
            f"{('%.3f' % nef) if nef is not None else '-':>13s}  "
            f"{r['key']}_{r['source']}_N{r['N']}.json")


__all__ = ["Context", "Draw", "FAMILIES", "N_VALUES", "ParityError", "angle_error",
           "arena_set", "build_context", "check_parity", "draw_lifetime",
           "eval_lifetime", "parity_failures", "require_parity", "result_path",
           "run_all", "run_curve", "run_parity", "score_key", "store_values",
           "table", "write_keys", "write_memory"]
