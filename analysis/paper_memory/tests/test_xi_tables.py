"""Per-arena xi tables (B18, runbook §3.5).

The fast tests run on the CPU with a tiny synthetic field: a ``VectorHash`` on
lambdas (3, 4, 5), whose ``encoded_Phi`` is set by hand, so the env's own
lookup (``get_encoded_state``) and snapping (``ContinuousVecEnv``) are the real
code. Sets are written straight into the temporary store in ``testsets``'s
format. The collector test runs the real ``RolloutCollector`` on that field,
the same harness the slow parity test runs on the real scaffold.

The slow test needs a GPU and a store holding streams, minted sets and tables
built by ``pm xi build``; it reads that store's path from ``PM_XI_PARITY_ROOT``.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest

from analysis.paper_memory import cli
from analysis.paper_memory import testsets as ts
from analysis.paper_memory import xi_tables as xt
from hopfield_nav.world.arena_stream import ArenaSpec

LAMBDAS = [3, 4, 5]
NPOS = 60
DIM = 6
SIZE = 5
STREAM = 42


# ---------------------------------------------------------------------------
# A synthetic field, synthetic sets, and the source a table records
# ---------------------------------------------------------------------------

def _field(seed: int = 0):
    from hopfield_nav.config import VectorHashConfig
    from hopfield_nav.world.scaffold import VectorHash

    vh = VectorHash(VectorHashConfig(lambdas=list(LAMBDAS), static_vectorhash=True))
    rng = np.random.default_rng(seed)
    phi = rng.standard_normal((NPOS, NPOS, DIM))
    vh.encoded_Phi = (phi / np.linalg.norm(phi, axis=-1, keepdims=True)
                      ).astype(np.float32)
    return vh


def _arenas(n: int, seed: int = 0) -> list[ArenaSpec]:
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        off = (int(rng.integers(0, NPOS - SIZE + 1)), int(rng.integers(0, NPOS - SIZE + 1)))
        goal = (int(rng.integers(0, SIZE)), int(rng.integers(0, SIZE)))
        out.append(ArenaSpec(1000 + 7 * i + seed, SIZE, off, goal, 1, 1.0))
    # One arena on the scaffold's far corner, where get_encoded_state's clip
    # would act if a cell ever left the scaffold.
    out[-1] = ArenaSpec(out[-1].wall_seed, SIZE, (NPOS - SIZE, NPOS - SIZE),
                        out[-1].goal, 1, 1.0)
    return out


def _write_set(stream: int, kind: str, p: int, arenas) -> str:
    """A set file and its sha256.json entry, as ``testsets.mint`` writes them."""
    record = {"format_version": ts.FORMAT_VERSION, "kind": kind,
              "stream": int(stream), "protocol_seed": int(p), "n": len(arenas),
              "arenas": [a.to_json() for a in arenas]}
    data = ts._dumps(record)
    path = ts.testset_path(stream, p, kind)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    shas = ts.sha256_list(stream)
    shas[path.name] = hashlib.sha256(data).hexdigest()
    (path.parent / ts.SHA_FILE).write_bytes(ts._dumps(shas))
    return shas[path.name]


def _source(encoder_sha: str = "synthetic") -> dict:
    return {
        "encoder": {"path": xt.ENCODER_PATH, "sha256": encoder_sha,
                    "gain": xt.ENCODER_GAIN, "encoder_type": "synthetic",
                    "out_dim": DIM},
        "scaffold": {"lambdas": list(LAMBDAS), "Npos": NPOS, "fwhm_ratio": 0.25,
                     "static_vectorhash": True, "alias_mod": 0,
                     "encoder_checkpoint": xt.ENCODER_PATH,
                     "encoder_gain": xt.ENCODER_GAIN},
        "vectorhash": {"lambdas": list(LAMBDAS)},
        "config_source": {"run_json": "synthetic", "run_json_sha256": "0", "seed": 42},
        "device": {"device": "cpu"},
    }


@pytest.fixture
def sets():
    """Test set p0 (30 arenas) and tuning set p9001 (10) of stream 42."""
    test = _arenas(ts.KIND_N["test"], seed=0)
    tune = _arenas(ts.KIND_N["tune"], seed=1)
    _write_set(STREAM, "test", 0, test)
    _write_set(STREAM, "tune", 9001, tune)
    return {"test": test, "tune": tune}


def _base_env(size: int = SIZE, goal=(2, 2)):
    from hopfield_nav.config import EnvConfig
    from hopfield_nav.world.env import make_env

    cfg = EnvConfig(size=size, observation_size=12, wall_resolution=1,
                    movement_mode="continuous", continuous_normalize=False,
                    max_action_norm=1.0, min_action_norm=0.5, goal_radius=1.0)
    env = make_env(cfg, "continuous", seed=3)
    env.set_goal(goal)
    return env


def _env_cells(pos, size: int = SIZE) -> np.ndarray:
    """The cells ``ContinuousVecEnv`` snaps ``pos`` to, by its own code."""
    from hopfield_nav.world.vec_env import ContinuousVecEnv

    pos = np.asarray(pos, dtype=np.float64).reshape(-1, 2)
    vec = ContinuousVecEnv(_base_env(size), batch_size=len(pos))
    vec._pos_f[:] = pos
    vec._update_snapped()
    return vec.positions()


# ---------------------------------------------------------------------------
# The lookup rule
# ---------------------------------------------------------------------------

def _table(seed: int = 0) -> np.ndarray:
    return _field(seed).encoded_Phi[10:10 + SIZE, 20:20 + SIZE]


def test_cell_centres():
    table = _table()
    for x in range(SIZE):
        for y in range(SIZE):
            assert np.array_equal(xt.xi_at(table, (x, y)), table[x, y])
            assert np.array_equal(xt.xi_at(table, np.array([float(x), float(y)])),
                                  table[x, y])
    cells = np.array([(x, y) for x in range(SIZE) for y in range(SIZE)])
    out = xt.xi_at(table, cells)
    assert out.shape == (SIZE * SIZE, DIM) and out.dtype == np.float32
    assert np.array_equal(out, table[cells[:, 0], cells[:, 1]])
    assert xt.xi_at(table, (1, 2)).shape == (DIM,)
    assert xt.xi_at(table, [(1, 2)]).shape == (1, DIM)


def test_cell_edges_round_half_to_even():
    """At a half-integer the env's np.round goes to the even cell."""
    table = _table()
    want = {0.5: 0, 1.5: 2, 2.5: 2, 3.5: 4}
    for v, cell in want.items():
        assert np.array_equal(xt.xi_at(table, (v, 1.0)), table[cell, 1]), v
        assert np.array_equal(xt.xi_at(table, (1.0, v)), table[1, cell]), v
    eps = 1e-9
    assert np.array_equal(xt.xi_at(table, (0.5 - eps, 0)), table[0, 0])
    assert np.array_equal(xt.xi_at(table, (0.5 + eps, 0)), table[1, 0])
    assert np.array_equal(xt.xi_at(table, (2.5 + eps, 0)), table[3, 0])
    edges = np.array([[v, w] for v in want for w in want])
    assert np.array_equal(xt.snap(edges, SIZE), _env_cells(edges))


def test_arena_border():
    table = _table()
    s1 = SIZE - 1
    assert np.array_equal(xt.xi_at(table, (0.0, 0.0)), table[0, 0])
    assert np.array_equal(xt.xi_at(table, (s1, s1)), table[s1, s1])
    assert np.array_equal(xt.xi_at(table, (float(s1), 0.2)), table[s1, 0])
    assert np.array_equal(xt.xi_at(table, (s1 - 0.4, s1 - 0.6)), table[s1, s1 - 1])
    border = np.array([[0.0, 0.0], [s1, s1], [0.0, s1], [s1 - 0.5, 0.49], [s1, 0.51]])
    assert np.array_equal(xt.snap(border, SIZE), _env_cells(border))
    # The env clips every position to [0, size - 1]; anything else is a
    # caller's mistake (scaffold coordinates, say) and raises.
    for bad in [(-1e-9, 0.0), (0.0, s1 + 1e-9), (float("nan"), 1.0),
                (10.0 + s1, 3.0), (-1, 0), (SIZE, 0)]:
        with pytest.raises(ValueError):
            xt.xi_at(table, bad)
    with pytest.raises(ValueError):
        xt.xi_at(table, np.zeros((3, 3)))


def test_fractional_positions_match_the_env():
    """Random continuous positions, compared with the env's snap and the
    field's get_encoded_state at those cells."""
    field = _field()
    rng = np.random.default_rng(5)
    for spec in _arenas(6, seed=2):
        table = xt.arena_table(field, spec)
        pos = rng.uniform(0.0, SIZE - 1, size=(4000, 2))
        pos[:200] = np.round(pos[:200] * 2) / 2          # exact half-integers
        cells = _env_cells(pos)
        assert np.array_equal(xt.snap(pos, SIZE), cells)
        env_xi = field.get_encoded_state(cells, spec.offset)
        got = xt.xi_at(table, pos)
        assert got.dtype == env_xi.dtype == np.float32
        assert np.array_equal(got.view(np.uint32), env_xi.view(np.uint32))


def test_arena_table_is_the_env_lookup_at_every_cell():
    field = _field()
    for spec in _arenas(5, seed=3):
        t = xt.arena_table(field, spec)
        ox, oy = spec.offset
        assert t.shape == (SIZE, SIZE, DIM)
        assert np.array_equal(t, field.encoded_Phi[ox:ox + SIZE, oy:oy + SIZE])


# ---------------------------------------------------------------------------
# Build, load, atomic write
# ---------------------------------------------------------------------------

def test_round_trip(sets):
    field, src = _field(), _source()
    res = xt.build(STREAM, "test", 0, field=field, source=src)
    path = xt.table_path(STREAM, "test", 0)
    assert res["path"] == path and path.name == "test_p0_n30.npz"
    t = xt.load(STREAM, "test", 0)
    assert len(t) == 30 and t.xi.shape == (30, SIZE, SIZE, DIM)
    assert t.xi.dtype == np.float32
    for j, spec in enumerate(sets["test"]):
        ox, oy = spec.offset
        assert np.array_equal(t[j], field.encoded_Phi[ox:ox + SIZE, oy:oy + SIZE])
        assert t.arenas[j] == spec
    m = t.meta
    assert m["testset_sha256"] == ts.set_sha256(STREAM, 0, "test")
    assert m["format_version"] == xt.FORMAT_VERSION
    assert m["encoder"] == src["encoder"] and m["scaffold"] == src["scaffold"]
    assert m["build"]["git"] and m["lookup_rule"] == xt.LOOKUP_RULE
    assert "xi_scale.py" in m["unit_variance"]
    first = xt.load(STREAM, "test", 0, n=10)
    assert len(first) == 10 and np.array_equal(first.xi, t.xi[:10])
    assert np.array_equal(t.at(3, (1.5, 2.2)), t.xi[3, 2, 2])
    xt.build(STREAM, "tune", 9001, field=field, source=src)
    assert xt.table_path(STREAM, "tune", 9001).name == "tune_p9001_n10.npz"
    assert len(xt.load(STREAM, "tune", 9001)) == 10
    with pytest.raises(ValueError):
        xt.build(STREAM, "test", 0, 10, field=field, source=src)


def test_load_refuses_a_changed_set(sets):
    xt.build(STREAM, "test", 0, field=_field(), source=_source())
    # The set minted again with other arenas: sha256.json moves with it.
    other = list(sets["test"])
    other[4] = ArenaSpec(99999, SIZE, (1, 1), (0, 0), 1, 1.0)
    new_sha = _write_set(STREAM, "test", 0, other)
    with pytest.raises(xt.XiTableError, match="sha256"):
        xt.load(STREAM, "test", 0)
    rows = dict((n, ok) for n, ok, _ in xt.check(STREAM, _source()))
    assert rows["test_p0_n30.npz"] is False
    # The set file edited behind sha256.json's back is refused too.
    _write_set(STREAM, "test", 0, sets["test"])
    xt.load(STREAM, "test", 0)
    path = ts.testset_path(STREAM, 0, "test")
    path.write_bytes(path.read_bytes().replace(b'"wall_seed": 1000', b'"wall_seed": 1001'))
    with pytest.raises(xt.XiTableError, match="cannot be read"):
        xt.load(STREAM, "test", 0)
    assert new_sha != ts.set_sha256(STREAM, 0, "test")


def test_load_refuses_a_missing_table(sets):
    with pytest.raises(xt.XiTableError, match="no xi table"):
        xt.load(STREAM, "test", 0)


def test_load_refuses_another_encoder(sets, monkeypatch):
    xt.build(STREAM, "test", 0, field=_field(), source=_source())
    monkeypatch.setattr(xt, "ENCODER_PATH", "/elsewhere/encoder_final.pt")
    with pytest.raises(xt.XiTableError, match="encoder"):
        xt.load(STREAM, "test", 0)


def test_atomic_write(sets, monkeypatch):
    path = xt.table_path(STREAM, "test", 0)

    def boom(f, **arrays):
        f.write(b"half a file")
        raise OSError("disk full")

    # A first write that fails leaves nothing behind.
    with monkeypatch.context() as m:
        m.setattr(np, "savez", boom)
        with pytest.raises(OSError):
            xt.build(STREAM, "test", 0, field=_field(), source=_source())
    assert not path.exists()
    assert not list(path.parent.glob(".*tmp"))
    # A rewrite that fails leaves the old file whole.
    xt.build(STREAM, "test", 0, field=_field(), source=_source())
    before = path.read_bytes()
    with monkeypatch.context() as m:
        m.setattr(np, "savez", boom)
        with pytest.raises(OSError):
            xt.build(STREAM, "test", 0, field=_field(seed=1), source=_source())
    assert path.read_bytes() == before
    assert not list(path.parent.glob(".*tmp"))
    assert np.array_equal(xt.load(STREAM, "test", 0)[0],
                          xt.arena_table(_field(), sets["test"][0]))


def test_source_settings_reads_the_run(tmp_path, monkeypatch):
    """The run records run_manifest.file_digest (the first megabyte's sha256);
    the source check compares that, and the table records both digests."""
    import dataclasses

    import run_manifest
    from hopfield_nav.config import TrainConfig

    enc = tmp_path / "encoder_final.pt"
    enc.write_bytes(bytes(range(256)) * 6000)            # 1.5 MB
    cfg = TrainConfig()
    cfg.encoder_checkpoint, cfg.encoder_gain = str(enc), xt.ENCODER_GAIN
    cfg.vectorhash.lambdas = [11, 12, 13]
    cfg.vectorhash.static_vectorhash = True
    run = {"config": dataclasses.asdict(cfg),
           "encoder": {"path": str(enc), "sha256": run_manifest.file_digest(enc),
                       "encoder_type": "ideal_threshold", "out_dim": 1024}}
    rj = tmp_path / "run.json"
    rj.write_text(json.dumps(run))
    monkeypatch.setattr(xt, "ENCODER_PATH", str(enc))
    monkeypatch.setattr(xt, "config_run_json", lambda seed=42: rj)
    src = xt.source_settings()
    whole = hashlib.sha256(enc.read_bytes()).hexdigest()
    assert src["encoder"]["sha256"] == whole
    assert src["encoder"]["first_mb_sha256"] == run["encoder"]["sha256"] != whole
    assert src["scaffold"]["Npos"] == 11 * 12 * 13
    assert src["scaffold"]["fwhm_ratio"] == cfg.fwhm_ratio
    # The encoder file changed since the run: refused.
    enc.write_bytes(b"x" + enc.read_bytes()[1:])
    with pytest.raises(xt.XiTableError, match="first megabyte"):
        xt.source_settings()
    # Another encoder, gain or aliasing than the contract's: refused.
    for field, value in (("encoder_gain", 5.0), ("encoder_checkpoint", "/other.pt")):
        run2 = json.loads(json.dumps(run))
        run2["config"][field] = value
        rj.write_text(json.dumps(run2))
        with pytest.raises(xt.XiTableError):
            xt.source_settings()


def test_check(sets):
    src = _source()
    xt.build(STREAM, "test", 0, field=_field(), source=src)
    rows = xt.check(STREAM, src)
    bad = [r for r in rows if not r[1]]
    assert [r[0] for r in bad] == ["tune_p9001_n10.npz"]      # not built yet
    xt.build(STREAM, "tune", 9001, field=_field(), source=src)
    assert all(ok for _, ok, _ in xt.check(STREAM, src))
    # A different encoder file, or other scaffold settings, fail every table.
    rows = xt.check(STREAM, _source(encoder_sha="changed"))
    assert not any(ok for n, ok, _ in rows if n.endswith(".npz"))
    moved = _source()
    moved["scaffold"] = dict(moved["scaffold"], fwhm_ratio=0.5)
    assert not any(ok for n, ok, _ in xt.check(STREAM, moved) if n.endswith(".npz"))


def test_cli(sets, monkeypatch, capsys):
    calls = []

    def fake_field(device="cuda"):
        calls.append(device)
        return _field(), _source()

    monkeypatch.setattr(xt, "source_settings", lambda *a, **k: _source())
    monkeypatch.setattr(xt, "load_field", fake_field)
    monkeypatch.setattr(xt, "check_stream_run", lambda stream, source: {})
    assert cli.main(["xi", "build", "--stream", str(STREAM), "--protocol-seeds",
                     "0", "--device", "cpu"]) == 0
    assert calls == ["cpu"] and xt.table_path(STREAM, "test", 0).exists()
    assert cli.main(["xi", "build", "--stream", str(STREAM), "--protocol-seeds",
                     "0"]) == 0
    assert calls == ["cpu"]                    # up to date: no field built
    assert "unchanged" in capsys.readouterr().out
    # --all asks for every test and tuning set; p1 to p7 are not minted.
    with pytest.raises(ts.TestsetError):
        cli.main(["xi", "build", "--stream", str(STREAM), "--all"])
    assert cli.main(["xi", "check", "--stream", str(STREAM)]) == 1
    assert cli.main(["xi", "build", "--stream", str(STREAM), "--kind", "tune",
                     "--protocol-seeds", "9001"]) == 0
    assert cli.main(["xi", "check", "--stream", str(STREAM)]) == 0
    out = capsys.readouterr().out
    assert "PASS  test_p0_n30.npz" in out and "0 failed" in out


# ---------------------------------------------------------------------------
# The policy's encoded_state input, through the real collector
# ---------------------------------------------------------------------------

def collector_parity(field, cfg, arenas, tables, n_rollouts: int, seed: int = 0):
    """Random continuous rollouts with the real collector in each arena.

    ``arenas`` are ``ArenaSpec``s and ``tables`` their ``(size, size, D)``
    tables. The env is built from ``stream.to_env_spec(spec)`` as a protocol
    worker builds it, and the collector runs at epsilon 1, so every move is a
    uniform random direction. Every call to ``build_policy_input`` (each step,
    and the bootstrap input after the last) is recorded with the env's float64
    positions at that moment; the ``encoded_state`` slice of the assembled
    input is compared with ``xi_at`` on those positions.

    Returns ``{"positions", "max_abs_diff", "bit_mismatches", "per_arena"}``.
    """
    import torch
    from hopfield import Hopfield
    from hopfield_nav.policy import channels
    from hopfield_nav.policy.action_head import action_bounds_from
    from hopfield_nav.policy.agent import compute_input_dim
    from hopfield_nav.policy.memory_agent import build_agent
    from hopfield_nav.rollout import collector as col
    from hopfield_nav.world.generate import build_envs
    from hopfield_nav.world.vec_env import ContinuousVecEnv
    from analysis.paper_memory.stream import to_env_spec

    device = torch.device(cfg.device)
    embed_dim = int(field.encoded_Phi.shape[-1])
    specs = channels.channel_specs(cfg.agent, embed_dim, cfg.env.observation_size)
    a = 0
    for s in specs:
        if s.name == "encoded_state":
            break
        a += s.width
    else:
        raise AssertionError("the config has no encoded_state channel")
    b = a + embed_dim
    torch.manual_seed(seed)
    np.random.seed(seed)
    agent = build_agent(cfg, compute_input_dim(cfg.agent, embed_dim,
                                               cfg.env.observation_size),
                        action_bounds=action_bounds_from(cfg.env),
                        specs=specs).to(device)
    collector = col.RolloutCollector(field, cfg, embed_dim, device)
    vecs, seen = [], []
    real_build = channels.build_policy_input

    class Recording(ContinuousVecEnv):
        def __init__(self, *args, **kw):
            super().__init__(*args, **kw)
            vecs.append(self)

    def recording_build(specs_, values, **kw):
        out = real_build(specs_, values, **kw)
        seen.append((vecs[-1]._pos_f.copy(), vecs[-1].positions(),
                     out[:, a:b].detach().cpu().numpy()))
        return out

    out = {"positions": 0, "max_abs_diff": 0.0, "bit_mismatches": 0,
           "cell_mismatches": 0, "per_arena": []}
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(col, "ContinuousVecEnv", Recording)
        mp.setattr(channels, "build_policy_input", recording_build)
        for spec, table in zip(arenas, tables):
            env = build_envs([to_env_spec(spec)], spec.env_config(cfg.env),
                             cfg.agent.movement_mode)[0]
            seen.clear()
            for _ in range(n_rollouts):
                hop = Hopfield(embed_dim, beta=cfg.hopfield.beta or 1.0,
                               storage_rule=cfg.hopfield.storage_rule,
                               device=str(device))
                collector.collect_rollout(env, agent, hop, allow_store=False,
                                          env_offset=tuple(spec.offset),
                                          epsilon_now=1.0)
            pos = np.concatenate([p for p, _, _ in seen])
            cells = np.concatenate([c for _, c, _ in seen])
            fed = np.concatenate([x for _, _, x in seen])
            want = xt.xi_at(table, pos)
            diff = float(np.abs(fed.astype(np.float64) - want).max())
            bits = int((fed.view(np.uint32) != want.view(np.uint32)).sum())
            frac = float((np.abs(pos - np.round(pos)) > 1e-6).any(1).mean())
            row = {"offset": list(spec.offset), "positions": int(len(pos)),
                   "max_abs_diff": diff, "bit_mismatches": bits,
                   "cells_visited": int(len({tuple(c) for c in cells})),
                   "fractional_share": frac}
            out["per_arena"].append(row)
            out["positions"] += row["positions"]
            out["max_abs_diff"] = max(out["max_abs_diff"], diff)
            out["bit_mismatches"] += bits
            out["cell_mismatches"] += int((xt.snap(pos, spec.size) != cells).any(1).sum())
    return out


def _small_cfg():
    from hopfield_nav.config import TrainConfig

    cfg = TrainConfig()
    cfg.device = "cpu"
    cfg.batch_envs, cfg.steps_per_rollout = 4, 40
    cfg.env = dataclass_replace(cfg.env, size=SIZE, observation_size=12,
                                wall_resolution=1, movement_mode="continuous",
                                continuous_normalize=False, max_action_norm=1.0,
                                min_action_norm=0.5, goal_radius=1.0,
                                distal_amp=1.0)
    cfg.agent.movement_mode = cfg.agent.hopfield_mode = "continuous"
    cfg.agent.hidden_size = 16
    cfg.agent.input_encoded_state = True
    cfg.agent.input_sensory = True
    cfg.agent.input_prev_action = cfg.agent.input_prev_reward = True
    cfg.hopfield.beta = 10.0
    cfg.vectorhash.lambdas = list(LAMBDAS)
    cfg.vectorhash.static_vectorhash = True
    return cfg


def dataclass_replace(obj, **kw):
    import dataclasses
    return dataclasses.replace(obj, **kw)


def test_collector_feeds_the_tables_xi(sets):
    """The harness of the slow test, on the synthetic field: the policy's
    encoded_state input at every step equals xi_at on the env's position."""
    field = _field()
    xt.build(STREAM, "test", 0, field=field, source=_source())
    t = xt.load(STREAM, "test", 0, n=4)
    res = collector_parity(field, _small_cfg(), t.arenas, list(t.xi), n_rollouts=2)
    assert res["positions"] == 4 * 2 * 4 * (40 + 1)
    assert res["max_abs_diff"] == 0.0 and res["bit_mismatches"] == 0
    assert res["cell_mismatches"] == 0
    assert all(r["fractional_share"] > 0.5 for r in res["per_arena"])


# ---------------------------------------------------------------------------
# Slow: the real scaffold, on a GPU
# ---------------------------------------------------------------------------

PARITY_STREAMS = (42, 43)
PARITY_SEEDS = (0, 1)
PARITY_ARENAS = 4          # per set: 2 streams x 2 protocol seeds x 4 = 16 arenas
PARITY_ROLLOUTS = 3        # 8 envs x 100 steps (+1 bootstrap) x 3 = 2,424 per arena


@pytest.mark.slow
@pytest.mark.reads_real_store("PM_XI_PARITY_ROOT")
def test_parity_with_the_real_scaffold(monkeypatch):
    """The acceptance parity test (B18).

    Builds the real field as train_navigate does for seed 42's config, loads
    the tables ``pm xi build`` wrote, and checks, with max abs difference
    exactly 0:
    1. every table against the fresh field's get_encoded_state at every cell of
       every arena of every set of both streams;
    2. the policy's encoded_state input from the real collector, in 16 test
       arenas (two streams, protocol seeds 0 and 1, the first 4 arenas of
       each), over random continuous rollouts of 2,424 positions per arena;
    3. a sweep of half-integer and border positions through the env's own
       snapping, in the same arenas.
    Writes the counts to ``PM_XI_PARITY_REPORT`` when set, a path outside the
    real roots (conftest refuses one there, before the GPU work). Run it on the GPU
    model the tables were built on (each table records it): the field's last
    float32 bit depends on the model, and on an H100 check 1 found 28 elements
    of A100-built tables off by at most 9.3e-10 (job 31391589).

    It reads that store, and the scaffold's source run and encoder under the
    real runs root, in place: conftest's ``reads_real_store`` opt-out allows
    the reads and fails the test at any write there. A copy into tmp_path
    would have to hold every minted set's tables, the scaffold's source run
    and the encoder checkpoint its config names by a path outside the store.
    """
    import torch
    from hopfield_nav.world.generate import build_envs
    from hopfield_nav.world.vec_env import ContinuousVecEnv
    from analysis.paper_memory.stream import to_env_spec

    root = os.environ.get("PM_XI_PARITY_ROOT")
    if not root or not torch.cuda.is_available():
        pytest.skip("needs a GPU and PM_XI_PARITY_ROOT (a store with streams, "
                    "minted sets and xi tables)")
    out = os.environ.get("PM_XI_PARITY_REPORT")
    if out:
        # Emptied now, so conftest refuses a report under the real roots
        # before the GPU work, and a failed run leaves no stale report.
        Path(out).write_text("")
    monkeypatch.setenv("PM_ROOT", root)
    field, source = xt.load_field("cuda")
    _, cfg, _ = xt._read_run(Path(source["config_source"]["run_json"]))
    cfg.device = "cuda"
    cfg.agent.input_encoded_state = True          # the xi arm's channel
    report = {"device": source["device"], "tables": {}, "field_vs_tables": {}}

    # 1. Every table against the fresh field.
    n_cells = n_bits = 0
    worst = 0.0
    for stream in PARITY_STREAMS:
        for kind, p in xt._minted(stream):
            t = xt.load(stream, kind, p)
            report["tables"][f"s{stream}/{xt.file_name(kind, p)}"] = (
                t.meta["build"].get("gpu"), t.meta["build"].get("host"))
            for spec, table in zip(t.arenas, t.xi):
                fresh = xt.arena_table(field, spec)
                worst = max(worst, float(np.abs(fresh.astype(np.float64) - table).max()))
                n_bits += int((fresh.view(np.uint32) != table.view(np.uint32)).sum())
                n_cells += spec.size * spec.size
    report["field_vs_tables"] = {"cells": n_cells, "max_abs_diff": worst,
                                 "bit_mismatches": n_bits}

    # 2. The collector, in 16 test arenas.
    arenas, tables = [], []
    for stream in PARITY_STREAMS:
        for p in PARITY_SEEDS:
            t = xt.load(stream, "test", p, n=PARITY_ARENAS)
            arenas += list(t.arenas)
            tables += list(t.xi)
    roll = collector_parity(field, cfg, arenas, tables, PARITY_ROLLOUTS, seed=0)
    report["collector"] = roll

    # 3. Half-integer and border positions through the env's snapping.
    grid = np.arange(0.0, arenas[0].size - 0.5, 0.5)
    pos = np.array([(x, y) for x in grid for y in grid] +
                   [(v, w) for v in (0.0, 0.49, 0.51, arenas[0].size - 1.5,
                                     arenas[0].size - 1.0)
                    for w in grid], dtype=np.float64)
    sweep = {"positions": 0, "max_abs_diff": 0.0, "bit_mismatches": 0}
    for spec, table in zip(arenas, tables):
        env = build_envs([to_env_spec(spec)], spec.env_config(cfg.env),
                         cfg.agent.movement_mode)[0]
        vec = ContinuousVecEnv(env, batch_size=len(pos))
        vec.set_positions(pos)
        fed = field.get_encoded_state(vec.positions(), tuple(spec.offset))
        want = xt.xi_at(table, pos)
        sweep["positions"] += len(pos)
        sweep["max_abs_diff"] = max(sweep["max_abs_diff"],
                                    float(np.abs(fed.astype(np.float64) - want).max()))
        sweep["bit_mismatches"] += int((fed.view(np.uint32) != want.view(np.uint32)).sum())
    report["sweep"] = sweep

    print(json.dumps(report, indent=1, sort_keys=True))
    if out:
        Path(out).write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    assert len(arenas) >= 6 and all(r["positions"] >= 2000 for r in roll["per_arena"])
    assert roll["max_abs_diff"] == 0.0 and roll["bit_mismatches"] == 0
    assert roll["cell_mismatches"] == 0
    assert sweep["max_abs_diff"] == 0.0 and sweep["bit_mismatches"] == 0
    assert worst == 0.0 and n_bits == 0
