"""The arena stream: file format, reader, export, and the --arena_stream refresher.

Fast tests run on CPU with no scaffold: the generator reads only ``Npos`` and
``lambdas``, so an unbuilt ``VectorHash`` stands in for it. The two slow tests
read the real runs on the pool and run train_navigate end to end on a tiny
encoder.
"""
from __future__ import annotations

import dataclasses
import gzip
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from analysis.paper_memory import stream as pm_stream
from analysis.paper_memory.stream import Stream, StreamMismatch, export
from hopfield_nav.world.arena_stream import (ArenaSpec, ArenaStream,
                                             content_digest, line_of, meta_path,
                                             read_hash_log, spec_content_digest,
                                             specs_hash, world_arenas,
                                             world_envs, write_stream)

REPO_ROOT = Path(__file__).resolve().parents[3]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _synthetic_lines(n_updates=1000, n_arenas=20):
    """Distinct arenas on every line, so a wrong line is always visible."""
    lines = []
    for u in range(n_updates):
        lines.append([ArenaSpec(wall_seed=u * n_arenas + i, size=20,
                                offset=(i * 100, u % 1700), goal=(i % 20, u % 20),
                                wall_resolution=4, distal_amp=1.0)
                      for i in range(n_arenas)])
    return lines


@pytest.fixture
def synthetic_stream(tmp_path):
    path = tmp_path / "stream_5.jsonl.gz"
    lines = _synthetic_lines()
    write_stream(path, lines, {"seed": 5})
    return path, lines


def _tiny_cfg(seed=7, n_updates=6):
    from hopfield_nav.config import TrainConfig
    cfg = TrainConfig()
    cfg.seed = seed
    cfg.env_generator = True
    cfg.place_region = "anywhere"
    cfg.wall_seeds = "0,10000000"
    cfg.place_margin = 12
    cfg.goal_val_frac = 0.2
    cfg.refresh_place = cfg.refresh_wall = cfg.refresh_goal = 1
    cfg.envs_per_world = 4
    cfg.num_worlds = 1
    cfg.num_val_envs = 2
    cfg.env.size = 8
    cfg.env.observation_size = 12
    cfg.env.wall_resolution = 2
    cfg.env.distal_amp = 1.0
    cfg.vectorhash.lambdas = [11, 12]
    cfg.vectorhash.static_vectorhash = True
    cfg.n_updates = n_updates
    return cfg


def _built_run(cfg):
    """The split and worlds a training run starts from, without the scaffold."""
    from hopfield_nav.training.world_setup import setup_worlds_declared
    from hopfield_nav.world.scaffold import VectorHash

    worlds, _, split = setup_worlds_declared(cfg, VectorHash(cfg.vectorhash))
    return split, worlds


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


def _fake_run_dir(tmp_path, cfg, ticks=None):
    """A run directory as train_navigate leaves it: run.json and world.json.

    The run is driven the way training drives it, with built worlds, and the
    arenas actually built at each update are returned as the truth the export
    has to match. ``ticks`` below ``cfg.n_updates`` leaves the world.json of a
    run still training.
    """
    from hopfield_nav.training.refresh import Cadence, Refresher
    from hopfield_nav.world.spec import WorldSpec

    split, worlds = _built_run(cfg)
    r = Refresher(Cadence.from_config(cfg), split, worlds, cfg.env,
                  cfg.agent.movement_mode, cfg.seed)
    truth = []
    for u in range(1, (ticks or cfg.n_updates) + 1):
        r.maybe_refresh(u)
        truth.append(world_arenas(worlds))
    split.diagnostics = {"refresh": r.report()}
    run_dir = tmp_path / f"fake_s{cfg.seed}"
    run_dir.mkdir()
    spec = WorldSpec(scaffold={"Npos": 132, "lambdas": [11, 12]},
                     generator="declared", split=split)
    (run_dir / "world.json").write_text(json.dumps(spec.to_json(), sort_keys=True))
    (run_dir / "run.json").write_text(json.dumps(
        {"config": dataclasses.asdict(cfg), "argv": _argv(cfg)}))
    return run_dir, truth


# ---------------------------------------------------------------------------
# The reader
# ---------------------------------------------------------------------------

def test_cycling_reads_line_mod_n(synthetic_stream):
    path, lines = synthetic_stream
    s = Stream.load(5, path)
    assert len(s) == 1000
    assert s.line(1) == 1 and s.line(1000) == 1000
    assert s.line(1001) == 1 and s.line(2000) == 1000 and s.line(2001) == 1
    assert list(s.update(1001)) == lines[0]
    assert list(s.update(2000)) == lines[999]
    assert s.update_hash(1001) == s.update_hash(1)
    assert s.update_hash(2000) == s.update_hash(1000)
    with pytest.raises(ValueError):
        s.update(0)
    assert line_of(1500, 1000) == 500


def test_lifetimes_are_disjoint_and_in_file_order(synthetic_stream):
    path, lines = synthetic_stream
    s = Stream.load(5, path)
    for u in (1, 17, 1000, 1017):
        first, second = s.lifetimes(u)
        assert list(first) == lines[(u - 1) % 1000][:10]
        assert list(second) == lines[(u - 1) % 1000][10:]
        assert list(first) + list(second) == list(s.update(u))
        assert not {a.wall_seed for a in first} & {a.wall_seed for a in second}
    with pytest.raises(ValueError):
        s.lifetimes(1, n=7)


def test_update_hash_is_stable_across_a_reload(synthetic_stream):
    path, lines = synthetic_stream
    a, b = Stream.load(5, path), Stream.load(5, path)
    for u in (1, 2, 500, 1000):
        assert a.update_hash(u) == b.update_hash(u) == specs_hash(lines[u - 1])
    # The hash is over canonical JSON, so it is the hash the file records too.
    with gzip.open(path, "rt") as f:
        row = json.loads(next(iter(f)))
    assert row["hash"] == a.update_hash(1)
    # A second write of the same lines gives the same bytes.
    other = path.parent / "again" / path.name
    write_stream(other, lines, {"seed": 5})
    assert other.read_bytes() == path.read_bytes()


def test_used_collects_every_value(synthetic_stream):
    path, lines = synthetic_stream
    s = Stream.load(5, path)
    assert s.used("wall") == {a.wall_seed for ln in lines for a in ln}
    assert s.used("place") == {(a.offset, a.size) for ln in lines for a in ln}
    assert s.used("goal") == {a.goal for ln in lines for a in ln}
    assert s.used("size") == {20}
    with pytest.raises(ValueError):
        s.used("panorama")


def test_a_tampered_line_is_refused(tmp_path, synthetic_stream):
    path, _ = synthetic_stream
    rows = [json.loads(t) for t in gzip.open(path, "rt")]
    rows[3]["arenas"][0]["goal"] = [0, 0]
    bad = tmp_path / "stream_6.jsonl.gz"
    with gzip.open(bad, "wt") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    with pytest.raises(ValueError, match="line 4"):
        ArenaStream.read(bad)


def test_load_refuses_another_seeds_file(synthetic_stream):
    path, _ = synthetic_stream
    with pytest.raises(ValueError, match="seed 5"):
        Stream.load(6, path)


def test_env_config_refuses_another_wall_code_or_panorama():
    from hopfield_nav.config import EnvConfig
    a = ArenaSpec(3, 20, (0, 0), (1, 2), wall_resolution=4, distal_amp=1.0)
    cfg = a.env_config(EnvConfig(size=8, wall_resolution=4, distal_amp=1.0))
    assert cfg.size == 20
    with pytest.raises(ValueError, match="distal_amp"):
        a.env_config(EnvConfig(wall_resolution=4, distal_amp=0.0))


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------

def test_export_load_compare_round_trip(tmp_path):
    cfg = _tiny_cfg()
    run_dir, truth = _fake_run_dir(tmp_path, cfg)
    out = tmp_path / "streams"
    meta = export(cfg.seed, out, run_dir=run_dir, n_updates=cfg.n_updates)
    s = Stream.load(cfg.seed, pm_stream.stream_path(cfg.seed, out))
    assert len(s) == cfg.n_updates == meta["n_updates"]
    for u in range(1, cfg.n_updates + 1):
        # The draw-only replay equals the arenas a run with built worlds trains on.
        assert list(s.update(u)) == truth[u - 1]
        assert s.update_hash(u) == specs_hash(truth[u - 1])
    assert meta["world_check"]["final"] and meta["world_check"]["used_equal"]
    assert meta["seed"] == s.seed == cfg.seed
    world = json.loads((run_dir / "world.json").read_text())
    # The initial draw is in world.json's union but on no line of the stream.
    initial = {a["wall_seed"] for a in meta["initial_arenas"]}
    assert initial <= set(world["split"]["used"]["wall"])
    assert not initial & s.used("wall")
    assert s.used("wall") | initial == set(world["split"]["used"]["wall"])
    assert s.used("goal") <= {tuple(c) for c in world["split"]["goal_cells_train"]}


def test_export_refuses_a_world_it_does_not_reproduce(tmp_path):
    cfg = _tiny_cfg()
    run_dir, _ = _fake_run_dir(tmp_path, cfg)
    world = json.loads((run_dir / "world.json").read_text())
    g = world["split"]["train"][2]["goal"]
    world["split"]["train"][2]["goal"] = [g[0], (g[1] + 1) % cfg.env.size]
    (run_dir / "world.json").write_text(json.dumps(world))
    out = tmp_path / "streams"
    with pytest.raises(StreamMismatch, match="arena 2 goal"):
        export(cfg.seed, out, run_dir=run_dir, n_updates=cfg.n_updates)
    assert not out.exists() or not any(out.iterdir())


def test_export_refuses_argv_that_disagrees_with_config(tmp_path):
    cfg = _tiny_cfg()
    run_dir, _ = _fake_run_dir(tmp_path, cfg)
    run = json.loads((run_dir / "run.json").read_text())
    i = run["argv"].index("--place_margin")
    run["argv"][i + 1] = "13"
    (run_dir / "run.json").write_text(json.dumps(run))
    with pytest.raises(StreamMismatch, match="--place_margin"):
        export(cfg.seed, tmp_path / "streams", run_dir=run_dir,
               n_updates=cfg.n_updates)


def test_pm_stream_export_cli(tmp_path, capsys):
    from analysis.paper_memory import cli
    cfg = _tiny_cfg(n_updates=3)
    run_dir, _ = _fake_run_dir(tmp_path, cfg)
    out = tmp_path / "streams"
    rc = cli.main(["stream", "export", "--seed", str(cfg.seed), "--out", str(out),
                   "--run-dir", str(run_dir)])
    assert rc == 0
    assert "line 3 equals the run's final train arenas" in capsys.readouterr().out
    assert (out / f"stream_{cfg.seed}.jsonl.gz").exists()
    assert Path(meta_path(out / f"stream_{cfg.seed}.jsonl.gz")).exists()
    assert cli.main(["stream", "show", "--seed", str(cfg.seed), "--update", "4",
                     "--path", str(out / f"stream_{cfg.seed}.jsonl.gz")]) == 0
    assert "update 4 -> line 1" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# The --arena_stream refresher
# ---------------------------------------------------------------------------

def _stream_for(cfg, tmp_path, n_updates=None):
    initial, lines, _ = pm_stream.replay(cfg, n_updates or cfg.n_updates)
    path = tmp_path / f"stream_{cfg.seed}.jsonl.gz"
    write_stream(path, lines, {"seed": cfg.seed})
    return ArenaStream.read(path), lines


def test_stream_refresher_builds_the_drawn_arenas_and_records_them(tmp_path):
    from hopfield_nav.training.refresh import Cadence, Refresher, StreamRefresher
    cfg = _tiny_cfg()
    stream, lines = _stream_for(cfg, tmp_path)

    split_a, worlds_a = _built_run(cfg)
    drawn = Refresher(Cadence.from_config(cfg), split_a, worlds_a, cfg.env,
                      cfg.agent.movement_mode, cfg.seed)
    split_b, worlds_b = _built_run(cfg)
    log = tmp_path / "arena_hashes.jsonl"
    fed = StreamRefresher(stream, split_b, worlds_b, cfg.env,
                          cfg.agent.movement_mode, cfg.seed, hash_log=str(log))
    for u in range(1, cfg.n_updates + 1):
        assert drawn.maybe_refresh(u) == fed.maybe_refresh(u)
        assert world_arenas(worlds_a) == world_arenas(worlds_b) == lines[u - 1]
        # Same envs down to the wall code and panorama, not just the seeds.
        for ea, eb in zip(worlds_a[0].envs, worlds_b[0].envs):
            assert np.array_equal(ea._wall_code, eb._wall_code)
            assert np.array_equal(ea._panorama, eb._panorama)
    # Recording is the invariant make_val_set depends on.
    assert split_a.used == split_b.used
    assert drawn.counts == fed.counts
    rows = [json.loads(t) for t in log.read_text().splitlines()]
    assert [r["update"] for r in rows] == list(range(1, cfg.n_updates + 1))
    assert [r["hash"] for r in rows] == [stream.update_hash(u)
                                         for u in range(1, cfg.n_updates + 1)]
    assert [r["content"] for r in rows] == [stream.content_digest(u)
                                            for u in range(1, cfg.n_updates + 1)]
    assert rows[-1]["content"] == content_digest(world_envs(worlds_a)[0])

    # Past the last line it cycles, and the union does not grow.
    used_before = {t: set(v) for t, v in split_b.used.items()}
    fed.maybe_refresh(cfg.n_updates + 1)
    fed.maybe_refresh(cfg.n_updates + 2)
    assert world_arenas(worlds_b) == lines[1]
    assert split_b.used == used_before
    rows = [json.loads(t) for t in log.read_text().splitlines()]
    assert [r["line"] for r in rows[-2:]] == [1, 2]


def test_stream_refresher_raises_when_the_built_arenas_differ(tmp_path):
    from hopfield_nav.training.refresh import StreamRefresher
    cfg = _tiny_cfg()
    stream, _ = _stream_for(cfg, tmp_path)
    split, worlds = _built_run(cfg)
    fed = StreamRefresher(stream, split, worlds, cfg.env,
                          cfg.agent.movement_mode, cfg.seed)
    fed.maybe_refresh(1)
    env = worlds[0].envs[0]
    gx, gy = env.goal_location
    env.set_goal(((gx + 1) % env.size, gy))
    with pytest.raises(RuntimeError, match="not training on the stream"):
        fed.check_built(1)


def test_content_digest_catches_other_walls_or_panorama_from_the_same_seeds(tmp_path):
    """The spec hash cannot see a loader that builds the wrong arrays; this can."""
    from hopfield_nav.training.refresh import StreamRefresher
    cfg = _tiny_cfg()
    stream, lines = _stream_for(cfg, tmp_path)
    split, worlds = _built_run(cfg)
    fed = StreamRefresher(stream, split, worlds, cfg.env,
                          cfg.agent.movement_mode, cfg.seed)
    fed.maybe_refresh(1)
    envs, offsets = world_envs(worlds)
    # What GridEnv built is what the stream recorded from the generator's
    # own functions.
    assert content_digest(envs) == spec_content_digest(lines[0]) == stream.content_digest(1)
    entry = stream.check_built(1, envs, offsets)
    assert entry["hash"] == stream.update_hash(1)

    env = envs[3]
    env._wall_code[1, 2] *= -1
    assert specs_hash(world_arenas(worlds)) == stream.update_hash(1)
    with pytest.raises(RuntimeError, match="same seeds"):
        fed.check_built(1)
    env._wall_code[1, 2] *= -1
    env._panorama = -env._panorama
    with pytest.raises(RuntimeError, match="same seeds"):
        stream.check_built(1, envs, offsets)
    env._panorama = -env._panorama
    stream.check_built(1, envs, offsets)


def test_content_digest_is_recorded_and_checked_on_read(tmp_path):
    cfg = _tiny_cfg()
    stream, lines = _stream_for(cfg, tmp_path)
    rows = [json.loads(t) for t in gzip.open(stream.path, "rt")]
    assert all(r["content"] == spec_content_digest(lines[r["update"] - 1])
               for r in rows)
    # A version 1 file has no content field; the digest comes from the specs.
    v1 = tmp_path / "v1" / f"stream_{cfg.seed}.jsonl.gz"
    v1.parent.mkdir()
    with gzip.open(v1, "wt") as f:
        f.writelines(json.dumps({k: v for k, v in r.items() if k != "content"}) + "\n"
                     for r in rows)
    old = ArenaStream.read(v1)
    assert [old.content_digest(u) for u in (1, 2)] == [stream.content_digest(u)
                                                        for u in (1, 2)]
    # A wrong recorded digest is caught by verify_content.
    rows[1]["content"] = "0" * 64
    bad = tmp_path / "bad" / f"stream_{cfg.seed}.jsonl.gz"
    bad.parent.mkdir()
    with gzip.open(bad, "wt") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    assert ArenaStream.read(bad).content_digest(2) == "0" * 64
    with pytest.raises(ValueError, match="line 2's content digest"):
        ArenaStream.read(bad, verify_content=True)


def test_hash_log_is_emptied_on_a_fresh_start_and_kept_on_a_resume(tmp_path):
    from hopfield_nav.training.refresh import StreamRefresher
    cfg = _tiny_cfg()
    stream, _ = _stream_for(cfg, tmp_path)
    log = tmp_path / "run" / "arena_hashes.jsonl"
    log.parent.mkdir()
    log.write_text(json.dumps({"update": 1, "line": 1, "hash": "dead"}) + "\n")

    split, worlds = _built_run(cfg)
    fresh = StreamRefresher(stream, split, worlds, cfg.env,
                            cfg.agent.movement_mode, cfg.seed)
    fresh.open_hash_log(str(log), fresh=True)
    assert log.read_text() == ""
    for u in (1, 2, 3):
        fresh.maybe_refresh(u)

    # A continuation from u2: fast-forwards, keeps the file, re-logs u3 on.
    split, worlds = _built_run(cfg)
    resumed = StreamRefresher(stream, split, worlds, cfg.env,
                              cfg.agent.movement_mode, cfg.seed)
    resumed.fast_forward(2)
    resumed.open_hash_log(str(log), fresh=False)
    for u in (3, 4):
        resumed.maybe_refresh(u)
    rows = [json.loads(t) for t in log.read_text().splitlines()]
    assert [r["update"] for r in rows] == [1, 2, 3, 3, 4]
    last = read_hash_log(log)
    assert list(last) == [1, 2, 3, 4]
    assert all(last[u]["hash"] == stream.update_hash(u)
               and last[u]["content"] == stream.content_digest(u) for u in last)
    rows[3]["hash"] = "later"
    log.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert read_hash_log(log)[3]["hash"] == "later"


def test_a_partly_checked_stream_stays_out_of_the_store(tmp_path, pm_root):
    from analysis.paper_memory import paths
    cfg = _tiny_cfg()
    run_dir, _ = _fake_run_dir(tmp_path, cfg, ticks=4)
    # Into the store: refused, nothing written.
    with pytest.raises(pm_stream.NotFinal, match="update 4 of 6"):
        export(cfg.seed, None, run_dir=run_dir)
    assert not paths.streams_dir().exists() or not any(paths.streams_dir().iterdir())
    # Into scratch: written, and loading it warns.
    scratch = tmp_path / "scratch"
    meta = export(cfg.seed, scratch, run_dir=run_dir)
    assert meta["world_check"]["final"] is False
    assert meta["world_check"]["ticks"] == 4
    with pytest.warns(UserWarning, match="only to update 4"):
        Stream.load(cfg.seed, pm_stream.stream_path(cfg.seed, scratch))
    # Copied into the store by hand: refused on load.
    paths.streams_dir().mkdir(parents=True)
    for name in (f"stream_{cfg.seed}.jsonl.gz", f"stream_{cfg.seed}.meta.json"):
        (paths.streams_dir() / name).write_bytes((scratch / name).read_bytes())
    with pytest.raises(pm_stream.NotFinal, match="not final"):
        Stream.load(cfg.seed)


def test_a_final_stream_installs_and_loads_from_the_store(tmp_path, pm_root):
    cfg = _tiny_cfg()
    run_dir, truth = _fake_run_dir(tmp_path, cfg)
    meta = export(cfg.seed, None, run_dir=run_dir)
    assert meta["world_check"]["final"]
    s = Stream.load(cfg.seed)
    assert pm_stream.in_store(s.path)
    assert list(s.update(cfg.n_updates)) == truth[-1]


def test_stream_fast_forward_matches_tick_by_tick(tmp_path):
    from hopfield_nav.training.refresh import StreamRefresher
    cfg = _tiny_cfg()
    stream, lines = _stream_for(cfg, tmp_path)
    split_a, worlds_a = _built_run(cfg)
    a = StreamRefresher(stream, split_a, worlds_a, cfg.env,
                        cfg.agent.movement_mode, cfg.seed)
    for u in range(1, 5):
        a.maybe_refresh(u)
    split_b, worlds_b = _built_run(cfg)
    b = StreamRefresher(stream, split_b, worlds_b, cfg.env,
                        cfg.agent.movement_mode, cfg.seed)
    b.fast_forward(4)
    assert world_arenas(worlds_a) == world_arenas(worlds_b) == lines[3]
    assert split_a.used == split_b.used and a.counts == b.counts


def test_a_stream_that_breaks_the_split_fails_the_preflight(tmp_path):
    from hopfield_nav.training.refresh import preflight
    cfg = _tiny_cfg()
    _, lines = _stream_for(cfg, tmp_path)
    split, _ = _built_run(cfg)
    held_out = sorted(split.goal_cells_val)[0]
    lines[1][0] = dataclasses.replace(lines[1][0], goal=held_out)
    path = tmp_path / "bad" / f"stream_{cfg.seed}.jsonl.gz"
    write_stream(path, lines, {"seed": cfg.seed})
    rep = preflight(split, None, cfg.n_updates, cfg.env, cfg.agent.movement_mode,
                    cfg.seed, n_val_envs=2, stream=ArenaStream.read(path))
    assert rep["refresh_dies_at_update"] == 2
    assert "not a train goal cell" in rep["refresh_dies_of"]


def test_stream_from_config_checks_flags_and_seed(tmp_path):
    from hopfield_nav.training.refresh import stream_from_config
    cfg = _tiny_cfg()
    stream, _ = _stream_for(cfg, tmp_path)
    cfg.arena_stream = stream.path
    assert stream_from_config(cfg).seed == cfg.seed

    other = dataclasses.replace(cfg, seed=cfg.seed + 1)
    with pytest.raises(ValueError, match="stream of seed"):
        stream_from_config(other)
    with pytest.raises(ValueError, match="--refresh_"):
        stream_from_config(dataclasses.replace(cfg, refresh_place=10))
    with pytest.raises(ValueError, match="--env_generator"):
        stream_from_config(dataclasses.replace(cfg, env_generator=False))
    assert stream_from_config(dataclasses.replace(cfg, arena_stream=None)) is None


# ---------------------------------------------------------------------------
# Slow: the real runs, and train_navigate end to end
# ---------------------------------------------------------------------------

@pytest.mark.slow
@pytest.mark.parametrize("seed", [42, 43])
def test_export_reproduces_agenthash_world_json(tmp_path, seed):
    """Acceptance (a): line 1000 equals the run's world.json, and so does the
    used union over the initial draw and all 1000 lines."""
    run_dir = pm_stream.source_run_dir(seed)
    if not (run_dir / "world.json").exists():
        pytest.skip(f"{run_dir} is not on this machine")
    meta = export(seed, tmp_path, run_dir=run_dir)
    s = Stream.load(seed, pm_stream.stream_path(seed, tmp_path))
    world = json.loads((run_dir / "world.json").read_text())
    assert meta["world_check"]["final"]
    assert [a.to_env_spec().to_json() for a in s.update(1000)] == world["split"]["train"]


def _run(args, env, timeout=900):
    proc = subprocess.run([sys.executable, *args], cwd=REPO_ROOT, env=env,
                          capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        pytest.fail(f"{' '.join(args)} exited {proc.returncode}\n"
                    f"{proc.stdout[-3000:]}\n{proc.stderr[-3000:]}")
    return proc


@pytest.mark.slow
def test_arena_stream_trains_identically_end_to_end(tmp_path):
    """The flag's contract on a tiny run, through the CLI.

    The same command with and without --arena_stream (the stream exported from
    the run without it) gives the same arena hash at every update and
    bit-identical weights. A longer run on the 3-line stream cycles back to
    line 1 and leaves the used union unchanged.
    """
    import torch

    env = dict(os.environ, CLS_RUNS=str(tmp_path), WANDB_MODE="disabled",
               PYTHONPATH=str(REPO_ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    enc = tmp_path / "enc.pt"
    _run(["-m", "encoder_training.save_untrained_encoder", "--encoder-type", "mlp",
          "--out-dim", "8", "--hidden-dim", "32", "--num-hidden-layers", "2",
          "--gain", "5.0", "--lambdas", "3", "4", "--seed", "0", "--out", str(enc)], env)
    common = ["--encoder_checkpoint", str(enc), "--Np", "40",
              "--observation_size", "16", "--batch_envs", "2",
              "--steps_per_rollout", "8", "--eval_every", "100", "--ckpt_every", "1",
              "--n_val_trials", "1", "--val_distractors", "0", "--device", "cpu",
              "--static-vectorhash", "--regime_assignment", "shuffle",
              "--seed", "0", "--env_generator", "--place_region", "anywhere",
              "--wall_seeds", "0,10000000", "--place_margin", "1",
              "--goal_val_frac", "0.2", "--refresh_place", "1", "--refresh_wall", "1",
              "--refresh_goal", "1", "--envs_per_world", "2", "--num_worlds", "1",
              "--num_val_envs", "1", "--size", "3", "--wall_resolution", "1",
              "--distal_amp", "1.0", "--lambdas", "3", "4"]
    hook = str(REPO_ROOT / "scripts" / "arena_hash_hook.py")

    def train(name, *extra, schedule="interleave:3"):
        save = tmp_path / name
        _run([hook, str(tmp_path / f"{name}.hooks.jsonl"), "--schedule", schedule,
              *common, *extra, "--save_dir", str(save)], env)
        return save

    a = train("drawn")
    export(0, tmp_path / "streams", run_dir=a, n_updates=3)
    path = pm_stream.stream_path(0, tmp_path / "streams")
    b = train("streamed", "--arena_stream", str(path))
    c = train("cycled", "--arena_stream", str(path), schedule="interleave:5")

    s = Stream.load(0, path)
    rows = {n: [json.loads(t) for t in (tmp_path / f"{n}.hooks.jsonl").read_text().splitlines()]
            for n in ("drawn", "streamed", "cycled")}
    hooks = {n: [r["hash"] for r in v] for n, v in rows.items()}
    contents = {n: [r["content"] for r in v] for n, v in rows.items()}
    logged = [json.loads(t) for t in (b / "arena_hashes.jsonl").read_text().splitlines()]
    want = [s.update_hash(u) for u in (1, 2, 3)]
    want_content = [s.content_digest(u) for u in (1, 2, 3)]
    assert hooks["drawn"] == hooks["streamed"] == [r["hash"] for r in logged] == want
    # The wall codes and panoramas the run without the flag built are the ones
    # the stream recorded at export.
    assert (contents["drawn"] == contents["streamed"]
            == [r["content"] for r in logged] == want_content)
    for name in ["navigate_u1.pt", "navigate_u2.pt", "navigate_u3.pt", "navigate_final.pt"]:
        sa = torch.load(a / name, map_location="cpu", weights_only=False)["agent_state_dict"]
        sb = torch.load(b / name, map_location="cpu", weights_only=False)["agent_state_dict"]
        assert sa.keys() == sb.keys()
        assert all(torch.equal(sa[k], sb[k]) for k in sa), name

    cyc = [json.loads(t) for t in (c / "arena_hashes.jsonl").read_text().splitlines()]
    assert [r["line"] for r in cyc] == [1, 2, 3, 1, 2]
    assert [r["hash"] for r in cyc] == want + want[:2] == hooks["cycled"]
    assert [r["content"] for r in cyc] == want_content + want_content[:2]
    wa = json.loads((a / "world.json").read_text())["split"]
    wc = json.loads((c / "world.json").read_text())["split"]
    assert wa["used"] == wc["used"] and wa["base_val"] == wc["base_val"]

    # Stopped after update 2 and continued: the hash log keeps the first
    # segment's entries, and the continuation trains on line 3 as the
    # uninterrupted run did.
    from hopfield_nav.training.resume import RESUME_FILE
    d = train("resumed", "--arena_stream", str(path), schedule="interleave:2")
    _run([hook, str(tmp_path / "resumed.hooks.jsonl"),
          "--continue_from", str(d / RESUME_FILE), "--schedule", "interleave:3"], env)
    sb = torch.load(b / "navigate_u3.pt", map_location="cpu", weights_only=False)["agent_state_dict"]
    sd = torch.load(d / "navigate_u3.pt", map_location="cpu", weights_only=False)["agent_state_dict"]
    assert all(torch.equal(sb[k], sd[k]) for k in sb)
    last = read_hash_log(d / "arena_hashes.jsonl")
    assert list(last) == [1, 2, 3]
    assert [last[u]["hash"] for u in last] == want
    assert [last[u]["content"] for u in last] == want_content
