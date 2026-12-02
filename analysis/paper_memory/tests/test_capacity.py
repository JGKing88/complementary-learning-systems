"""The Hebbian capacity test (B19, runbook §4.5).

Fast tests run on a small run built the way training builds one (as in
``test_testsets.py``): a 221-cell torus, arenas of 6 cells at spacing 6,
training in the middle half, so the held-out half wraps around the scaffold's
flat edge. A fake scaffold with a smooth random ``encoded_Phi`` stands in for
the 12 GB one. The slow CPU test reads stream 42's real geometry; the slow GPU
tests build the real scaffold.
"""
from __future__ import annotations

import dataclasses
import json
import math
import os
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch

from analysis.paper_memory import paths
from analysis.paper_memory import stream as pm_stream
from analysis.paper_memory import testsets as ts
from analysis.paper_memory.capacity import arenas as A
from analysis.paper_memory.capacity import keys as K
from analysis.paper_memory.capacity import memory as M
from analysis.paper_memory.capacity import run as R
from hopfield import Hopfield
from hopfield_nav.world import domains as dom
from hopfield_nav.world.generate import toroidal_gap
from hopfield_nav.world.spec import WorldSpec

SEED = 11
B2_STREAMS = Path("/orcd/pool/003/jackking/cls_runs/smoke/pm_build/B2/streams")


# ---------------------------------------------------------------------------
# A small run, its stream and its test sets
# ---------------------------------------------------------------------------

def _cfg():
    from hopfield_nav.config import TrainConfig
    cfg = TrainConfig()
    cfg.seed = SEED
    cfg.env_generator = True
    cfg.place_region = "rect:55,0,110,221"
    cfg.wall_seeds = "0,400"
    cfg.place_margin = 6
    cfg.goal_val_frac = 0.2
    cfg.refresh_place = cfg.refresh_wall = cfg.refresh_goal = 1
    cfg.envs_per_world = 4
    cfg.num_worlds = 1
    cfg.num_val_envs = 2
    cfg.env.size = 6
    cfg.env.observation_size = 12
    cfg.env.wall_resolution = 2
    cfg.env.distal_amp = 1.0
    cfg.vectorhash.lambdas = [13, 17]
    cfg.vectorhash.static_vectorhash = True
    cfg.n_updates = 6
    return cfg


def _argv(cfg):
    argv = ["train_navigate.py"]
    for field, flag in pm_stream.GENERATOR_FLAGS.items():
        v = pm_stream._get(cfg, field)
        if isinstance(v, bool):
            argv.append(flag)
        elif isinstance(v, list):
            argv += [flag, *map(str, v)]
        else:
            argv += [flag, str(v)]
    return argv


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    from hopfield_nav.training.refresh import Cadence, Refresher
    from hopfield_nav.training.world_setup import setup_worlds_declared
    from hopfield_nav.world.scaffold import VectorHash

    cfg = _cfg()
    base = tmp_path_factory.mktemp("b19run")
    worlds, _, split = setup_worlds_declared(cfg, VectorHash(cfg.vectorhash))
    r = Refresher(Cadence.from_config(cfg), split, worlds, cfg.env,
                  cfg.agent.movement_mode, cfg.seed)
    for u in range(1, cfg.n_updates + 1):
        r.maybe_refresh(u)
    split.diagnostics = {"refresh": r.report()}
    run_dir = base / f"fake_s{SEED}"
    run_dir.mkdir()
    spec = WorldSpec(scaffold={"Npos": 221, "lambdas": [13, 17]},
                     generator="declared", split=split)
    (run_dir / "world.json").write_text(json.dumps(spec.to_json(), sort_keys=True))
    (run_dir / "run.json").write_text(json.dumps(
        {"config": dataclasses.asdict(cfg), "argv": _argv(cfg)}))
    streams = base / "streams"
    pm_stream.export(SEED, streams, run_dir=run_dir, n_updates=cfg.n_updates)
    return {"cfg": cfg, "run_dir": run_dir, "streams": streams}


@pytest.fixture
def store(run, pm_root):
    shutil.copytree(run["streams"], paths.streams_dir())
    return run


def _training_cells(geo):
    r = geo.region
    xs = {x % geo.period for x in range(r.x0, r.x0 + r.w)}
    ys = {y % geo.period for y in range(r.y0, r.y0 + r.h)}
    return xs, ys


def _check_held_out(arenas, geo, spacing):
    """Every arena in the held-out half, clear of training, ``spacing`` apart,
    checked with the generator's own predicates one pair at a time."""
    out = geo.region.complement(geo.margin)
    txs, tys = _training_cells(geo)
    for a in arenas:
        assert out.contains(a.offset, a.size, geo.Npos)
        assert all(toroidal_gap(a.offset, a.size, o, s, geo.period) >= geo.margin
                   for o, s in geo.used_boxes)
        # no cell of the arena lies in the training rectangle
        cx = {(a.offset[0] + i) % geo.period for i in range(a.size)}
        cy = {(a.offset[1] + j) % geo.period for j in range(a.size)}
        assert not (cx & txs and cy & tys)
        assert A.region_gaps([a.offset], a.size, geo.region, geo.period)[0] >= geo.margin
    for i, a in enumerate(arenas):
        for b in arenas[:i]:
            assert toroidal_gap(a.offset, a.size, b.offset, b.size, geo.period) >= spacing
    assert len({a.wall_seed for a in arenas}) == len(arenas)
    assert not {a.wall_seed for a in arenas} & geo.used_walls
    assert all(a.goal in geo.reserved_goals and a.goal not in geo.used_goals
               for a in arenas)


# ---------------------------------------------------------------------------
# Lattice packing
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("period,size,spacing", [(1716, 20, 80), (221, 6, 6),
                                                 (100, 20, 0), (97, 6, 3)])
def test_axis_slots_keep_every_gap_including_the_wrap(period, size, spacing):
    s = A.axis_slots(period, size, spacing)
    gaps = np.diff(s) - size
    assert (gaps == spacing).all()
    assert period - s[-1] + s[0] - size >= spacing            # the wrap
    assert period - (s[-1] + size + spacing) + s[0] - size < spacing   # one more breaks it


def test_max_lattice_holds_the_most_legal_slots():
    rng = np.random.RandomState(0)
    P, size, spacing = 40, 3, 2
    legal = rng.random_sample((P, P)) < 0.4
    pitch, (sx, sy), slots = A.max_lattice(legal, size, spacing, np.random.RandomState(1))
    base = A.axis_slots(P, size, spacing)

    def count(a, b):
        return sum(legal[(a + x) % P, (b + y) % P] for x in base for y in base)
    assert len(slots) == count(sx, sy) == max(count(a, b) for a in range(P)
                                              for b in range(P))
    assert all(legal[x, y] for x, y, _, _ in slots)
    g = A.pairwise_gaps([s[:2] for s in slots], size, P)
    assert g.min() >= spacing


def test_lattice_lies_in_the_held_out_half_at_the_spacing(store):
    geo = A.geometry(SEED)
    for p in range(3):
        arenas, meta = A.draw_lattice(geo, p)
        assert len(arenas) == meta["legal_slots"] >= 10
        _check_held_out(arenas, geo, geo.margin)
        assert A.problems(arenas, geo, geo.margin) == []
        # the held-out half wraps round the flat edge here, and the lattice
        # uses both pieces
        xs = {a.offset[0] for a in arenas}
        assert min(xs) < geo.region.x0 and max(xs) > geo.region.x0 + geo.region.w


def test_crowd_blocks_sit_at_their_spacing_with_fixed_walls_and_goals(store):
    geo = A.geometry(SEED)
    n = 8
    sets = {s: A.draw_crowd(geo, 0, n, s)[0] for s in (6, 3, 1, 0)}
    for s, arenas in sets.items():
        _check_held_out(arenas, geo, s)
        g = A.pairwise_gaps([a.offset for a in arenas], geo.size, geo.period)
        assert g.min() == s                                   # neighbours at exactly s
        assert [a.wall_seed for a in arenas] == [a.wall_seed for a in sets[6]]
        assert [a.goal for a in arenas] == [a.goal for a in sets[6]]
    assert len({tuple(a.offset for a in v) for v in sets.values()}) == len(sets)


def test_minting_is_deterministic_and_never_changes_a_set(store):
    geo = A.geometry(SEED)
    r1 = A.mint_lattice(SEED, 0, geo)
    r2 = A.mint_lattice(SEED, 0, geo)
    assert r1["status"] == "written" and r2["status"] == "unchanged"
    assert r1["sha256"] == r2["sha256"] == A.sha256_list(SEED)["lattice_p0.json"]
    c1 = A.mint_crowd(SEED, 1, 8, 3, geo)
    assert A.mint_crowd(SEED, 1, 8, 3, geo)["sha256"] == c1["sha256"]
    other = A.draw_lattice(geo, 1)[0]
    assert [a.wall_seed for a in other] != [d["wall_seed"] for d in r1["record"]["arenas"]]
    assert A.set_seed(A.LATTICE_TAG, 42, 0) == 3702058473        # pinned rule
    # a changed file is refused on load and on re-mint
    path = A.arenas_dir(SEED) / "lattice_p0.json"
    path.write_text(path.read_text().replace('"n": ', '"n":  '))
    with pytest.raises(A.ArenaSetError):
        A.load_set(SEED, "lattice_p0.json")
    with pytest.raises(A.ArenaSetError):
        A.mint_lattice(SEED, 0, geo)


@pytest.mark.slow
def test_real_stream_42_lattice_holds_119_arenas_80_apart():
    """CPU only: the real run's geometry, from B2's stream and the run's
    world.json on the pool."""
    if not (B2_STREAMS / "stream_42.jsonl.gz").exists():
        pytest.skip("B2's stream 42 is not on this machine")
    paths.streams_dir().mkdir(parents=True)
    for suffix in (".jsonl.gz", ".meta.json"):
        shutil.copy(B2_STREAMS / f"stream_42{suffix}", paths.streams_dir())
    geo = A.geometry(42)
    assert (geo.margin, geo.size, geo.period) == (80, 20, 1716)
    arenas, meta = A.draw_lattice(geo, 0)
    assert len(arenas) == 119 and meta["pitch"] == 100
    assert A.problems(arenas, geo, 80) == []
    offs = np.array([a.offset for a in arenas])
    assert offs[:, 0].min() >= 858 + 80 and offs[:, 0].max() + 20 <= 1716 - 80
    assert A.pairwise_gaps(offs, 20, 1716).min() == 80
    rec = ts.stream_record(42)
    m = ts.measure(arenas, rec)
    assert m["min_place_gap_vs_train"] >= 80 and m["min_place_gap_vs_region"] >= 80
    assert m["n_wall_seeds_shared"] == 0 and m["n_goals_not_reserved"] == 0
    for s in (40, 0):
        block = A.draw_crowd(geo, 0, 30, s)[0]
        assert A.problems(block, geo, s) == []
        assert A.pairwise_gaps([a.offset for a in block], 20, 1716).min() == s


# ---------------------------------------------------------------------------
# A fake scaffold, the store rule and the memory
# ---------------------------------------------------------------------------

def _fake_field(cfg, D=24, seed=0):
    """A VectorHash whose encoded_Phi is a smooth random unit code."""
    from hopfield_nav.world.scaffold import VectorHash
    f = VectorHash(cfg.vectorhash)
    rng = np.random.RandomState(seed)
    P = f.Npos
    w = rng.normal(0, 2 * math.pi / 12.0, size=(D, 2))
    b = rng.uniform(0, 2 * math.pi, size=D)
    xy = np.stack(np.meshgrid(np.arange(P), np.arange(P), indexing="ij"), -1)
    phi = np.cos(xy @ w.T + b).astype(np.float32)
    f.encoded_Phi = phi / np.linalg.norm(phi, axis=-1, keepdims=True)
    return f


def _ctx(cfg, field):
    cfg = dataclasses.replace(cfg)
    cfg.hopfield = dataclasses.replace(cfg.hopfield, beta=100.0, alpha=0.95)
    cfg.agent = dataclasses.replace(cfg.agent, input_hopfield_multistep=[2],
                                    hopfield_mode="continuous",
                                    movement_mode="continuous")
    cfg.env = dataclasses.replace(cfg.env, goal_radius=1.0, allow_offcell_store=False,
                                  movement_mode="continuous")
    info = {"source_run_dir": "fake", "run_json_sha256": "0" * 64,
            "source_git": None, "git_sha": "test",
            "encoder": {"path": "fake", "sha256": "0" * 64}}
    return R.Context(field, cfg, K.KeyMaker(field, cfg), torch.device("cpu"), info)


def test_write_cell_follows_allow_offcell_store():
    goal = (4, 4)
    assert K.write_cell((4, 4), goal, False) == (4, 4)          # on the goal cell
    assert K.write_cell((4, 5), goal, False) == (4, 4)          # neighbour: the goal
    assert K.write_cell((4, 5), goal, True) == (4, 5)


def test_store_value_is_agenthashs_store_pattern():
    cfg = _cfg()
    field = _fake_field(cfg)
    off, goal = (100, 30), (2, 3)
    want_goal = field.encoded_Phi[102, 33]
    assert np.array_equal(K.store_value(field, (2, 3), goal, off, False), want_goal)
    assert np.array_equal(K.store_value(field, (3, 3), goal, off, False), want_goal)
    assert np.array_equal(K.store_value(field, (3, 3), goal, off, True),
                          field.encoded_Phi[103, 33])


@pytest.mark.parametrize("arrival", [(2, 3), (1, 3)])            # on-cell, off-cell
def test_every_key_writes_the_goal_cell_at_an_off_cell_arrival(arrival):
    cfg = _cfg()
    field = _fake_field(cfg)
    ctx = _ctx(cfg, field)
    from hopfield_nav.world.arena_stream import ArenaSpec
    spec = ArenaSpec(17, 6, (120, 40), (2, 3), 2, 1.0)
    psi = 0.7
    draw = R.Draw(0, 0, np.array([0]), np.array([arrival]), np.array([psi]),
                  np.array([5]), np.zeros((1, 1, 2), dtype=np.int64), np.zeros((1, 1)))
    xi_goal = field.encoded_Phi[122, 43]
    hop = R.write_memory(ctx, "xi", [spec], draw)
    ref = Hopfield(xi_goal.size, beta=100.0)
    ref.input_memory(torch.from_numpy(xi_goal))
    assert torch.equal(hop.W, ref.W)
    v = torch.nn.functional.normalize(torch.from_numpy(xi_goal), dim=0)
    for key in ("view", "grid"):
        mem = R.write_memory(ctx, key, [spec], draw)
        k = torch.from_numpy(ctx.keys.key(key, spec, [(2, 3)], [psi])[0])
        k = torch.nn.functional.normalize(k, dim=0)
        # addmm's alpha = 1/D rounds differently from dividing by D
        assert torch.allclose(mem.W, torch.outer(v, k) / xi_goal.size,
                              rtol=1e-6, atol=1e-9)
        wrong = R.write_memory(ctx, key, [spec], dataclasses.replace(
            draw, arrival_psi=np.array([psi + 1.0])))
        assert key == "grid" or not torch.allclose(wrong.W, mem.W)
    # the view key is the agent's view from the goal cell at the arrival heading
    env = ctx.keys.env(spec)
    view = K.view_canvas(env.obs_at((2, 3), psi)[None], np.array([psi]))[0]
    assert np.array_equal(ctx.keys.key("view", spec, [(2, 3)], [psi])[0], view)


def test_hebbian_kv_with_xi_keys_is_agenthashs_memory():
    cfg = _cfg()
    field = _fake_field(cfg, D=32)
    ctx = _ctx(cfg, field)
    rng = np.random.RandomState(3)
    goals = rng.randint(0, 200, size=(7, 2))
    pats = field.encoded_Phi[goals[:, 0], goals[:, 1]]
    pos = rng.randint(1, 200, size=(50, 2))
    emb = field.encoded_Phi[pos[:, 0], pos[:, 1]]
    rep = M.parity(field, ctx.cfg, pats, emb, pos, (0, 0), torch.device("cpu"))
    assert rep["steps"] == [1, 2]
    assert rep["max_abs_diff"] == 0.0, rep


def test_hetero_memory_has_one_recall_step_and_empty_reads():
    mem = M.HebbianKV(4, 3, beta=100.0, alpha=0.95)
    mem.write(torch.tensor([1.0, 0, 0, 0]), torch.tensor([1.0, 0, 0]))
    with pytest.raises(ValueError):
        mem.recall(torch.zeros(1, 4), torch.zeros(1, 3), steps=2)
    H = mem.read(torch.tensor([[0.0, 2.0, 0.0], [3.0, 0.0, 0.0]]))
    assert float(H[0].norm()) == 0.0                         # no overlap: empty
    assert torch.allclose(H[1], torch.tensor([0.25, 0, 0, 0]))


def test_angle_error_and_empty_reads():
    q = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [1.0, 1.0]])
    true = np.array([[2.0, 0.0], [1.0, 0.0], [1.0, 0.0], [1.0, 0.0]])
    err = R.angle_error(q, true, np.array([False, False, False, True]))
    assert np.allclose(err, [0.0, 90.0, 180.0, R.EMPTY_ERR])


# ---------------------------------------------------------------------------
# Lifetimes and result files
# ---------------------------------------------------------------------------

def test_lifetime_draws_are_deterministic_and_keyed():
    goals = [(1, 1), (4, 2), (3, 5), (0, 4)]
    a = R.draw_lifetime(42, "testset", 3, 5, goals, 6, 1.0, reads=8)
    b = R.draw_lifetime(42, "testset", 3, 5, goals, 6, 1.0, reads=8)
    for f in ("order", "arrival", "arrival_psi", "first_step", "cells", "psi"):
        assert np.array_equal(getattr(a, f), getattr(b, f))
    c = R.draw_lifetime(42, "testset", 3, 6, goals, 6, 1.0, reads=8)
    assert not np.array_equal(a.cells, c.cells)
    assert a.protocol_seed == 5 and c.protocol_seed == 6
    for t, j in enumerate(a.order):                       # arrivals within the radius
        assert np.hypot(*(a.arrival[t] - np.array(goals[j]))) <= 1.0
        g = goals[j]
        assert all(np.hypot(*(c_ - np.array(g))) > 1.0 for c_ in a.cells[t])


def test_write_atomic_leaves_the_old_file_on_failure(tmp_path, monkeypatch):
    d = tmp_path / "out"
    p = d / "r.json"
    A.write_atomic(p, b'{"a": 1}\n')
    assert json.loads(p.read_text()) == {"a": 1}

    def boom(fd):
        raise OSError("disk full")
    monkeypatch.setattr(os, "fsync", boom)
    with pytest.raises(OSError):
        A.write_atomic(p, b'{"a": 2}\n')
    assert json.loads(p.read_text()) == {"a": 1}
    assert [x.name for x in d.iterdir()] == ["r.json"]


def test_run_curve_writes_one_file_per_key(store, monkeypatch):
    for p in ts.TEST_SEEDS:
        ts.mint(SEED, p, 30, "test")
    cfg = store["cfg"]
    ctx = _ctx(cfg, _fake_field(cfg))
    written = R.run_curve(ctx, SEED, "testset", 2, lifetimes=8, max_lifetimes=8,
                          reads=4, log=lambda m: None)
    assert sorted(p.name for p in written) == sorted(
        f"{k}_testset_N2.json" for k in K.KEYS)
    for p in written:
        assert p.parent == paths.capacity_dir() / f"s{SEED}"
        r = json.loads(p.read_text())
        assert r["n_lifetimes"] == 8 and r["n_reads"] == 8 * 2 * 4
        assert r["git_sha"] == "test"
        assert set(r["arena_sets"].values()) == {ts.set_sha256(SEED, q) for q in
                                                 ts.TEST_SEEDS}
        sc = r["scores"]
        assert sc["q1"]["frac45"]["se_cluster"] is not None
        assert (sc["q2"] is not None) == (r["key"] == "xi")
        assert len(sc["q1"]["frac45_by_position"]) == 2
    # every file is complete JSON and no temporary file is left behind
    assert not list((paths.capacity_dir() / f"s{SEED}").glob(".*tmp"))


def test_run_all_writes_lattice_and_crowd_files(store, monkeypatch):
    """The lattice and crowd families end to end on the small run: one file per
    (key, N) for the lattice and per (key, spacing) for the crowd."""
    monkeypatch.setattr(A, "CROWD_N", (4,))
    monkeypatch.setattr(A, "CROWD_SPACINGS", (6, 0))
    A.mint_all(SEED, crowd_n=(4,), spacings=(6, 0), log=lambda m: None)
    cfg = store["cfg"]
    ctx = _ctx(cfg, _fake_field(cfg))
    written = R.run_all(ctx, SEED, families=("lattice", "crowd"), n_values=[2, 4],
                        lifetimes=8, max_lifetimes=8, reads=2, log=lambda m: None)
    want = {f"{k}_lattice_N{n}.json" for k in K.KEYS for n in (2, 4)}
    want |= {f"{k}_crowd_s{s}_N4.json" for k in K.KEYS for s in (6, 0)}
    assert {p.name for p in written} == want
    for p in written:
        r = json.loads(p.read_text())
        assert len(r["arena_sets"]) == len(A.PROTOCOL_SEEDS)
        if r["family"] == "crowd":
            assert r["spacing"] == int(r["source"].split("_s")[1])
            assert len(r["scores"]["q1"]["frac45_by_position"]) == 4
        else:
            assert r["spacing"] == A.geometry(SEED).margin
    lines = []
    R.table(SEED, log=lines.append)
    assert len(lines) == 1 + len(want)


def test_run_parity_writes_parity_json(store):
    """``run_parity`` end to end on the small run. The fake field's code is not
    an encoder of the grid code, so only the plumbing of that check is tested
    here; the GPU test checks its value on the real scaffold."""
    for p in ts.TEST_SEEDS:
        ts.mint(SEED, p, 30, "test")
    cfg = store["cfg"]
    field = _fake_field(cfg)
    ctx = _ctx(cfg, field)
    D = field.encoded_Phi.shape[-1]
    rep = R.run_parity(ctx, SEED, log=lambda m: None,
                       encoder=lambda g: torch.zeros(len(g), D))
    assert rep["max_abs_diff"] == 0.0
    assert rep["n_patterns"] == R.TESTSET_N
    assert rep["n_reads"] == R.TESTSET_N * R.READS_PER_ARENA
    assert rep["grid_key_encoder_vs_encoded_Phi_max_abs_diff"] > 0
    on_disk = json.loads((paths.capacity_dir() / f"s{SEED}" / "parity.json").read_text())
    assert on_disk["arena_set"] == {ts.file_name("test", 0): ts.set_sha256(SEED, 0)}


# ---------------------------------------------------------------------------
# GPU: the real scaffold
# ---------------------------------------------------------------------------

def _real_store():
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU and the 12 GB scaffold")
    if not (B2_STREAMS / "stream_42.jsonl.gz").exists():
        pytest.skip("B2's stream 42 is not on this machine")
    paths.streams_dir().mkdir(parents=True)
    for suffix in (".jsonl.gz", ".meta.json"):
        shutil.copy(B2_STREAMS / f"stream_42{suffix}", paths.streams_dir())
    for p in ts.TEST_SEEDS:
        ts.mint(42, p, 30, "test")
    return R.build_context([42], "cuda", log=lambda m: None)[42]


@pytest.mark.slow
def test_gpu_parity_and_one_goal_reads():
    """On the real scaffold: HebbianKV(auto) equals Hopfield exactly; one
    stored goal (xi keys) gives a near-zero angle error near the goal; the grid
    key is the code the encoder reads."""
    ctx = _real_store()
    rep = R.run_parity(ctx, 42, log=print)
    assert rep["max_abs_diff"] == 0.0, rep
    assert rep["grid_key_encoder_vs_encoded_Phi_max_abs_diff"] < 1e-5
    R.run_curve(ctx, 42, "testset", 1, keys=("xi",), lifetimes=64,
                max_lifetimes=64, log=print)
    r = json.loads(R.result_path(42, "xi", "testset", 1).read_text())
    near = r["scores"]["q1"]["near_goal"]
    print("N=1 xi q1 near goal (d <= 2):", near)
    assert near["median_err_deg"] < 5.0
