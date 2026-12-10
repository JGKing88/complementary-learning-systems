"""Test sets, tuning sets and start cells (B3, runbook §3.2).

The fast tests build a small run the way training does (``setup_worlds_declared``
and the refresher, with no scaffold), export its stream with B2's ``export``,
and mint from it. Its geometry is the real run's in miniature: a 221-cell torus,
arenas of 6 cells at spacing 6, training in the middle half, and a narrow wall
seed range so that collisions a check must catch actually happen. The slow
test reads the real seed-42 run on the pool.
"""
from __future__ import annotations

import dataclasses
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from analysis.paper_memory import paths
from analysis.paper_memory import stream as pm_stream
from analysis.paper_memory import testsets as ts
from hopfield_nav.world.arena_stream import ArenaSpec
from hopfield_nav.world.generate import make_val_set, parse_levels
from hopfield_nav.world.spec import WorldSpec

SEED = 7


# ---------------------------------------------------------------------------
# A small run and its stream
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
    """A finished run directory and its exported stream, built once."""
    from hopfield_nav.training.refresh import Cadence, Refresher
    from hopfield_nav.training.world_setup import setup_worlds_declared
    from hopfield_nav.world.scaffold import VectorHash

    cfg = _cfg()
    base = tmp_path_factory.mktemp("b3run")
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
    """The stream copied into this test's temporary store."""
    shutil.copytree(run["streams"], paths.streams_dir())
    return run


def _mint_all():
    for p in ts.TEST_SEEDS:
        ts.mint(SEED, p, 30, "test")
    for p in ts.TUNE_SEEDS:
        ts.mint(SEED, p, 10, "tune")


def _world_split(run):
    return WorldSpec.read(run["run_dir"] / "world.json").split


def _rewrite_world(run_dir, edit):
    """Edit world.json's split and rewrite it with a matching spec hash."""
    path = run_dir / "world.json"
    spec = WorldSpec.read(path)
    edit(spec.split)
    path.write_text(json.dumps(spec.to_json(), sort_keys=True))


# ---------------------------------------------------------------------------
# Minting and the acceptance checks
# ---------------------------------------------------------------------------

def test_minted_sets_pass_every_check(store):
    _mint_all()
    rows = ts.verify(SEED)
    failed = [r for r in rows if not r[1]]
    assert not failed, failed
    names = {r[0] for r in rows}
    for f in ("test_p0_n30.json", "tune_p9002_n10.json"):
        for check in ("training half", "walls new", "goals reserved", "spacing",
                      "remint", "start cells legal"):
            assert f"{f}: {check}" in names
    shas = ts.sha256_list(SEED)
    assert len(shas) == 10
    d = paths.testsets_dir(SEED)
    for name, sha in shas.items():
        assert ts._sha256_file(d / name) == sha
    prov = json.loads((d / ts.PROVENANCE_FILE).read_text())
    assert set(prov) == set(shas)


def test_sets_are_make_val_set_on_the_runs_world_json(store):
    """The code's own split machinery, as eval_all --split ... --val_seed v
    with v = val_seed(stream, kind, p), with the run's validation walls also
    excluded."""
    _mint_all()
    split = _world_split(store)
    rec = ts.stream_record(SEED)
    stricter = dataclasses.replace(split, used={
        **split.used, "wall": set(split.used["wall"]) | set(rec.base_val_walls)})
    levels = parse_levels(ts.SPLIT)
    for p in ts.TEST_SEEDS:
        v = ts.val_seed(SEED, "test", p)
        assert ts.read(SEED, p)["val_seed"] == v
        got = ts.load(SEED, p)
        want = make_val_set(stricter, 30, levels, v)
        assert [(a.wall_seed, a.size, a.offset, a.goal) for a in got] == \
            [(s.wall_seed, s.size, s.offset, s.goal) for s in want]
        assert all((a.wall_resolution, a.distal_amp) == (2, 1.0) for a in got)
        # Against eval_all's plain draw only the walls can move, and only from
        # the first draw that hit a validation arena's wall.
        plain = make_val_set(split, 30, levels, v)
        assert [a.offset for a in got] == [s.offset for s in plain]
        assert [a.goal for a in got] == [s.goal for s in plain]
        diff = [i for i, (a, s) in enumerate(zip(got, plain))
                if a.wall_seed != s.wall_seed]
        if diff:
            assert plain[diff[0]].wall_seed in rec.base_val_walls
        # A 10-arena run's first 10 are what a 10-arena draw gives.
        ten = make_val_set(stricter, 10, levels, v)
        assert [(a.wall_seed, a.offset, a.goal) for a in ts.load(SEED, p, n=10)] \
            == [(s.wall_seed, s.offset, s.goal) for s in ten]


def test_extra_wall_exclusions_move_only_walls(store):
    """The validation-arena and test-set exclusions take the excluded seeds
    out of the wall draw and leave places and goals alone."""
    split = _world_split(store)
    rec = ts.stream_record(SEED)
    v = ts.val_seed(SEED, "test", 0)
    plain = ts._draw(split, rec, v, 30)
    banned = {plain[0].wall_seed, plain[11].wall_seed, plain[29].wall_seed}
    forced = ts._draw(split, rec, v, 30, banned)
    assert not banned & {a.wall_seed for a in forced}
    assert [a.offset for a in forced] == [a.offset for a in plain]
    assert [a.goal for a in forced] == [a.goal for a in plain]
    # Excluding seeds the plain draw never produced changes nothing.
    unused = sorted(set(range(400)) - rec.walls - {a.wall_seed for a in plain})
    assert ts._draw(split, rec, v, 30, unused[:20]) == plain


def test_val_seed_rule_is_pinned_and_keyed_on_stream_and_kind():
    import hashlib
    key = "pm.testset.val_seed.v1|42|test|0".encode()
    assert ts.val_seed(42, "test", 0) == int.from_bytes(
        hashlib.blake2b(key, digest_size=4).digest(), "big") == 3361596856
    assert ts.val_seed(43, "test", 0) == 3728065023
    assert ts.val_seed(42, "tune", 9001) == 2682224782
    seeds = {ts.val_seed(s, "test", p) for s in (42, 43, 44) for p in range(8)}
    seeds |= {ts.val_seed(s, "tune", p) for s in (42, 43, 44) for p in (9001, 9002)}
    assert len(seeds) == 30 and all(0 <= x < 2 ** 32 for x in seeds)
    with pytest.raises(ValueError, match="tune set"):
        ts.val_seed(42, "test", 9001)


def test_tuning_walls_avoid_every_test_set(store):
    _mint_all()
    test_walls = {a.wall_seed for p in ts.TEST_SEEDS for a in ts.load(SEED, p)}
    rec = ts.stream_record(SEED)
    split = _world_split(store)
    plain_hits = 0
    for p in ts.TUNE_SEEDS:
        tune = ts.load(SEED, p, kind="tune")
        assert len(tune) == 10
        walls = {a.wall_seed for a in tune}
        assert not walls & test_walls and not walls & rec.walls
        # Without the exclusion the narrow seed range makes collisions likely,
        # so the check above has power.
        plain = make_val_set(split, 10, parse_levels(ts.SPLIT),
                             ts.val_seed(SEED, "tune", p))
        plain_hits += len({s.wall_seed for s in plain} & test_walls)
        # The place and goal draws are the same as without the exclusion.
        assert [a.offset for a in tune] == [s.offset for s in plain]
        assert [a.goal for a in tune] == [s.goal for s in plain]
    assert plain_hits > 0
    rec_json = ts.read(SEED, 9001, "tune")
    assert set(rec_json["excluded_walls"]["test_sets"]) == {
        ts.file_name("test", p) for p in ts.TEST_SEEDS}


def test_tuning_waits_for_every_test_set(store):
    for p in range(7):
        ts.mint(SEED, p, 30, "test")
    with pytest.raises(ts.TestsetError, match="p7"):
        ts.mint(SEED, 9001, 10, "tune")


def test_initial_draw_walls_are_excluded(store):
    """Stream.used covers the lines only; the record adds the initial draw."""
    from analysis.paper_memory.stream import Stream
    rec = ts.stream_record(SEED)
    initial = {d["wall_seed"] for d in rec.meta["initial_arenas"]}
    assert initial and not initial & Stream.load(SEED).used("wall")
    assert initial <= rec.walls
    assert rec.walls == set(_world_split(store).used["wall"])


def test_checks_catch_each_violation(store):
    ts.mint(SEED, 0, 30, "test")
    rec = ts.stream_record(SEED)
    good = ts.read(SEED, 0)
    assert not any(ts._problems(good, rec).values())

    def flagged(edit, test_walls=None):
        r = json.loads(json.dumps(good))
        edit(r["arenas"])
        return {c for c, msgs in ts._problems(r, rec, test_walls).items() if msgs}

    stream_box = rec.boxes[0][0]
    line_wall = sorted(rec.walls - {d["wall_seed"]
                                    for d in rec.meta["initial_arenas"]})[0]
    initial_wall = rec.meta["initial_arenas"][0]["wall_seed"]
    used_goal = sorted(rec.goals)[0]
    region = rec.region                     # Rect(55, 0, 110, 221)

    def put(i, key, value):
        return lambda arenas: arenas[i].__setitem__(key, value)

    # Inside the training half, and next to an arena of the stream.
    assert "half" in flagged(put(0, "offset", [region.x0 + 10, 5]))
    assert "half" in flagged(put(0, "offset", [stream_box[0], stream_box[1]]))
    # Clear of the rectangle on the flat map but not across the torus seam:
    # with training at x 0 to 110, an arena at x 215 ends at 221, which is x 0.
    seam = dataclasses.replace(
        rec, region=type(region)(0, 0, 110, 221),
        meta={**rec.meta, "generator": {**rec.meta["generator"],
                                        "place_region": "rect:0,0,110,221"}})
    r = json.loads(json.dumps(good))
    r["arenas"][0]["offset"] = [215, 5]
    r["geometry"]["place_region"] = "rect:0,0,110,221"
    assert any("seam" in m for m in ts._problems(r, seam)["half"])
    # A wall seed from the stream's lines, from its initial draw, from the
    # run's validation arenas, and a repeat within the set.
    assert "walls" in flagged(put(1, "wall_seed", line_wall))
    assert "walls" in flagged(put(1, "wall_seed", initial_wall))
    assert "walls" in flagged(put(1, "wall_seed", min(rec.base_val_walls)))
    assert "walls" in flagged(put(1, "wall_seed", good["arenas"][2]["wall_seed"]))
    # A tuning set's wall seed in a test set.
    assert "walls" in flagged(lambda a: None,
                              test_walls={good["arenas"][3]["wall_seed"]})
    # A goal off the reserved cells.
    assert "goals" in flagged(put(2, "goal", list(used_goal)))
    # Two arenas closer than the margin.
    o = good["arenas"][4]["offset"]
    assert "spacing" in flagged(put(5, "offset", [o[0], (o[1] + 7) % 221]))
    assert "format" in flagged(put(6, "wall_resolution", 4))


def test_mint_is_idempotent_and_never_changes_a_set(store):
    first = ts.mint(SEED, 2, 30, "test")
    assert first["status"] == "written"
    again = ts.mint(SEED, 2, 30, "test")
    assert again["status"] == "unchanged" and again["sha256"] == first["sha256"]
    path = ts.testset_path(SEED, 2)
    path.write_text(path.read_text().replace('"goal"', '"goal" ', 1))
    with pytest.raises(ts.TestsetError, match="different contents"):
        ts.mint(SEED, 2, 30, "test")


def test_a_stream_in_another_file_format_keeps_the_sets(store):
    """Sets record the stream's arenas, not its bytes: a stream written again
    with an extra field on every line (as B2's format version 2 adds) leaves
    every set file and hash as it was."""
    import gzip
    first = ts.mint(SEED, 4, 30, "test")
    path = pm_stream.stream_path(SEED)
    old_sha = ts._sha256_file(path)
    rows = [json.loads(t) for t in gzip.open(path, "rt")]
    with gzip.open(path, "wt") as f:
        f.writelines(json.dumps(dict(r, content="x" * 64)) + "\n" for r in rows)
    meta_file = Path(str(path).replace(".jsonl.gz", ".meta.json"))
    meta = json.loads(meta_file.read_text())
    meta["file_sha256"] = ts._sha256_file(path)
    meta_file.write_text(json.dumps(meta))
    assert ts.stream_record(SEED).file_sha256 != old_sha
    again = ts.mint(SEED, 4, 30, "test")
    assert again["status"] == "unchanged" and again["sha256"] == first["sha256"]
    rows = dict((n, ok) for n, ok, _ in ts.verify(SEED))
    assert rows["stream_unchanged"] and rows["test_p4_n30.json: remint"]


def test_load_refuses_a_changed_or_unlisted_file(store):
    ts.mint(SEED, 1, 30, "test")
    path = ts.testset_path(SEED, 1)
    rec = json.loads(path.read_text())
    assert len(ts.load(SEED, 1)) == 30
    rec["arenas"][0]["goal"] = [0, 0]
    path.write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    with pytest.raises(ts.TestsetError, match="changed after it was minted"):
        ts.load(SEED, 1)
    rows = dict((n, ok) for n, ok, _ in ts.verify(SEED, remint=False))
    assert rows["sha256"] is False
    shas = ts.sha256_list(SEED)
    del shas[path.name]
    (path.parent / ts.SHA_FILE).write_text(json.dumps(shas))
    with pytest.raises(ts.TestsetError, match="not in"):
        ts.load(SEED, 1)


def test_mint_waits_for_the_run_to_finish(store):
    def rewind(split):
        split.diagnostics["refresh"]["ticks"] = 3
    _rewrite_world(store["run_dir"], rewind)
    try:
        with pytest.raises(ts.TestsetError, match="still training"):
            ts.mint(SEED, 0, 30, "test")
        assert not ts.testset_path(SEED, 0).exists()
    finally:
        _rewrite_world(store["run_dir"],
                       lambda s: s.diagnostics["refresh"].update(ticks=6))


def test_mint_refuses_a_world_that_differs_from_the_stream(store):
    dropped = {}

    def drop_a_wall(split):
        dropped["w"] = min(split.used["wall"])
        split.used["wall"].discard(dropped["w"])
    _rewrite_world(store["run_dir"], drop_a_wall)
    try:
        with pytest.raises(ts.TestsetError, match="used wall seeds"):
            ts.mint(SEED, 0, 30, "test")
    finally:
        _rewrite_world(store["run_dir"],
                       lambda s: s.used["wall"].add(dropped["w"]))


def test_kind_n_and_seed_rules(store):
    with pytest.raises(ValueError, match="30 arenas"):
        ts.mint(SEED, 0, 10, "test")
    with pytest.raises(ValueError, match="tune set"):
        ts.mint(SEED, 9001, 30, "test")
    with pytest.raises(ValueError, match="test set"):
        ts.mint(SEED, 3, 10, "tune")
    assert ts.file_name("test", 4) == "test_p4_n30.json"
    assert ts.file_name("tune", 9002) == "tune_p9002_n10.json"
    assert ts.file_name("test_same", 4) == "test_same_p4_n30.json"
    with pytest.raises(ValueError, match="tune set"):
        ts.file_name("test_same", 9001)
    assert ts.parse_seeds("0-7") == list(range(8))
    assert ts.parse_seeds("9001,9002") == [9001, 9002]
    assert ts.testset_path(SEED, 4) == paths.testsets_dir(SEED) / "test_p4_n30.json"


# The sha256 of every set this file's run mints, as the code before B24 minted
# them (snapshot pm-build-B24-base-892933a, job 32466795). B24 added
# trained-region sets and make_val_set(space_same=); the test and tuning sets
# must keep their bytes.
PRE_B24_SHAS = {
    "test_p0_n30.json": "bb922206c699392f6f104858b9cb29d5ab6dfffd12b56f078491a2e2b28e63cf",
    "test_p1_n30.json": "127d302b331ff893f47d37695216ace422ab413ae719e2888ac90e717c02b0e6",
    "test_p2_n30.json": "68372fe5e4efb5caa7b4f6f33d3a13d0e5ed907d2ad3ecf3014f9138ba944332",
    "test_p3_n30.json": "043b06a3c6861037fa21a080dc1b6eed24314ca3349db6bdb90b59d8e3ecdbee",
    "test_p4_n30.json": "01efa8ec3bb2c349d9398d12309db46f040ff09c3f30405ca18523b53c901dbb",
    "test_p5_n30.json": "1bdd263ee63e8eba31e91f2a710619a70d5f7ece463f7ab42911847104441a3e",
    "test_p6_n30.json": "0555efb9dac9a73a457625a97bcb537bbf45e38ff919e5139f80eda772e36b9a",
    "test_p7_n30.json": "8d95b9ecca1e17b55766facca387a0dfc2156b0b3199f20355923a1048595d11",
    "tune_p9001_n10.json": "d8f2f5ac53bb8b174685a7123e2e1a41086c8ca639997c271d3e8118d9d19121",
    "tune_p9002_n10.json": "62035a587f5ac3b4c6ff43f3380601b0e4be01146d83e860160c9e2dd486346e",
}


def test_sets_mint_the_bytes_they_minted_before_b24(store):
    _mint_all()
    assert ts.sha256_list(SEED) == PRE_B24_SHAS


def test_pm_testset_cli(store, capsys):
    from analysis.paper_memory import cli
    assert cli.main(["testset", "mint", "--stream", str(SEED),
                     "--protocol-seeds", "0-7", "--n", "30"]) == 0
    assert cli.main(["testset", "mint", "--stream", str(SEED), "--tuning"]) == 0
    out = capsys.readouterr().out
    assert out.count("written") == 10
    assert cli.main(["testset", "verify", "--stream", str(SEED)]) == 0
    out = capsys.readouterr().out
    assert "FAIL" not in out and "0 failed" in out
    assert cli.main(["testset", "show", "--stream", str(SEED),
                     "--protocol-seed", "9001", "--tuning", "--n", "2"]) == 0
    assert "tune set" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# Start cells
# ---------------------------------------------------------------------------

def _spec(goal, size=20):
    return ArenaSpec(123, size, (1000, 40), goal, 4, 1.0)


def test_start_cell_is_pinned():
    """The definition is frozen: changing any of these values moves every start
    of every protocol run, so a change here needs a new tag and a new contract."""
    import hashlib
    key = "pm.start_cell.v2\x1f42\x1f0\x1fstore\x1f1\x1f0\x1f0".encode()
    want = int.from_bytes(hashlib.blake2b(key, digest_size=16).digest(), "big")
    assert ts.start_draw(42, 0, "store", 1, 0, 0) == want == \
        204513739338793231275263713351100481611
    assert ts.GOAL_RADIUS == 1.0
    spec = _spec((5, 5))
    cells = ts.legal_start_cells(20, (5, 5))
    assert len(cells) == 395
    assert cells[:3] == ((0, 0), (0, 1), (0, 2))
    assert [ts.start_cell(42, 0, ph, 1, 0, 0, where=spec) for ph in ts.PHASES] \
        == [(12, 1), (11, 5), (12, 0)]
    assert ts.start_cell(43, 7, "blockend", 100, 29, 19, where=spec) == (11, 14)


def test_starts_clear_the_goal_radius():
    """Radius 1 leaves out the goal and its 4 neighbours, radius 0.5 only the
    goal (the old rule); the rule is the env's own at-goal test."""
    from hopfield_nav.world.env import _at_goal_l2
    near = {(5, 5), (4, 5), (6, 5), (5, 4), (5, 6)}
    r1 = set(ts.legal_start_cells(20, (5, 5), 1.0))
    assert len(r1) == 395 and not r1 & near
    assert {(4, 4), (6, 6), (4, 6), (6, 4)} <= r1          # diagonals are 1.41 away
    assert set(ts.legal_start_cells(20, (5, 5), 0.5)) == \
        {(x, y) for x in range(20) for y in range(20)} - {(5, 5)}
    corner = set(ts.legal_start_cells(20, (0, 0), 1.0))
    assert len(corner) == 397 and not corner & {(0, 0), (1, 0), (0, 1)}
    assert len(ts.legal_start_cells(20, (5, 5), 1.5)) == 391
    for r in (0.5, 1.0, 1.5, 2.0):
        for g in ((0, 0), (19, 7), (9, 10)):
            legal = set(ts.legal_start_cells(20, g, r))
            for x in range(20):
                for y in range(20):
                    assert ((x, y) in legal) == (not _at_goal_l2((x, y), g, r))
    with pytest.raises(ValueError, match="covers every cell"):
        ts.legal_start_cells(3, (1, 1), 5.0)


def test_start_cell_is_deterministic_and_stateless():
    spec = _spec((3, 17))
    keys = [(42, p, ph, u, j, e) for p in (0, 5) for ph in ts.PHASES
            for u in (1, 99) for j in (0, 29) for e in (0, 19)]
    first = [ts.start_cell(*k, where=spec) for k in keys]
    # Interleaving other calls changes nothing: there is no generator state.
    for k in reversed(keys):
        ts.start_cell(*k, where=_spec((0, 0)))
    assert [ts.start_cell(*k, where=spec) for k in keys] == first
    # numpy integers are the same key as Python ints.
    assert ts.start_cell(np.int64(42), np.int32(0), "store", np.int64(1), 0, 0,
                         where=spec) == ts.start_cell(42, 0, "store", 1, 0, 0,
                                                      where=spec)


def test_start_cell_changes_when_any_key_changes():
    spec = _spec((10, 10))
    rng = np.random.RandomState(0)
    bases = [(int(rng.randint(40, 50)), int(rng.randint(0, 8)),
              ts.PHASES[rng.randint(3)], int(rng.randint(1, 3000)),
              int(rng.randint(0, 30)), int(rng.randint(0, 20)))
             for _ in range(300)]
    for pos in range(6):
        same_cell = 0
        for b in bases:
            k = list(b)
            if pos == 2:
                k[2] = ts.PHASES[(ts.PHASES.index(b[2]) + 1) % 3]
            else:
                k[pos] = b[pos] + 1
            assert ts.start_draw(*k) != ts.start_draw(*b)
            same_cell += ts.start_cell(*k, where=spec) == ts.start_cell(*b, where=spec)
        # Independent draws over 395 cells agree 1 time in 395.
        assert same_cell <= 6, (pos, same_cell)


@pytest.mark.parametrize("goal,n_legal", [((0, 0), 397), ((19, 7), 396),
                                          ((9, 10), 395)])
def test_start_cell_is_legal_and_uniform(goal, n_legal):
    """Every start clears the goal radius, and the starts are uniform over the
    cells that do (chi-square over 60,000 draws)."""
    from scipy.stats import chisquare
    spec = _spec(goal)
    legal = ts.legal_start_cells(20, goal)
    assert len(legal) == n_legal
    index = {c: i for i, c in enumerate(legal)}
    counts = np.zeros(len(legal), dtype=np.int64)
    for u in range(1, 201):
        for j in range(30):
            for e in range(10):
                c = ts.start_cell(43, 2, "blockend", u, j, e, where=spec)
                assert (c[0] - goal[0]) ** 2 + (c[1] - goal[1]) ** 2 > 1.0
                counts[index[c]] += 1
    assert counts.sum() == 60_000 and counts.min() > 0
    assert chisquare(counts).pvalue > 1e-3


def test_start_cell_reads_the_arena_from_its_set(store):
    from hopfield_nav.world.env import at_goal, make_env
    ts.mint(SEED, 0, 30, "test")
    arenas = ts.load(SEED, 0)
    cfg = store["cfg"]
    env_cfg = dataclasses.replace(cfg.env, goal_radius=1.0)
    for j in (0, 13, 29):
        a = arenas[j]
        env = make_env(a.env_config(env_cfg), cfg.agent.movement_mode, a.wall_seed)
        env.set_goal(a.goal)
        for e in range(5):
            via_file = ts.start_cell(SEED, 0, "update_eval", 7, j, e)
            assert via_file == ts.start_cell(SEED, 0, "update_eval", 7, j, e, where=a)
            assert via_file == ts.start_cell(SEED, 0, "update_eval", 7, j, e,
                                             where=env)
            assert 0 <= min(via_file) <= max(via_file) < a.size
            # Placed there, the env is not at its goal: no step-0 success.
            env.set_position(via_file)
            assert not at_goal(env)
    # The radius comes from the env when there is one.
    a = arenas[0]
    env.goal_radius = 0.5
    env.set_goal(a.goal)
    assert ts.start_cell(SEED, 0, "store", 3, 0, 1, where=env) == \
        ts.start_cell(SEED, 0, "store", 3, 0, 1, where=a, goal_radius=0.5)
    with pytest.raises(ValueError, match="contradicts"):
        ts.start_cell(SEED, 0, "store", 3, 0, 1, where=env, goal_radius=1.0)
    with pytest.raises(ValueError, match="past the 30"):
        ts.start_cell(SEED, 0, "update_eval", 7, 30, 0)


def test_start_cell_refuses_bad_keys():
    spec = _spec((1, 1))
    with pytest.raises(ValueError, match="phase"):
        ts.start_cell(42, 0, "train", 1, 0, 0, where=spec)
    with pytest.raises(TypeError):
        ts.start_cell(42, 0, "store", 1.0, 0, 0, where=spec)
    with pytest.raises(TypeError):
        ts.start_cell(42, 0, "store", 1, True, 0, where=spec)
    with pytest.raises(ValueError, match=">= 0"):
        ts.start_cell(42, 0, "store", 1, 0, -1, where=spec)
    with pytest.raises(TypeError):
        ts.start_cell(42, 0, "store", 1, 0, 0, where=(20, (1, 1)))


# ---------------------------------------------------------------------------
# Slow: the real seed-42 run on the pool
# ---------------------------------------------------------------------------

B2_STREAMS = Path("/orcd/pool/003/jackking/cls_runs/smoke/pm_build/B2/streams")


@pytest.mark.slow
def test_real_stream_42_set_is_eval_alls_set():
    """The minted set equals eval_all's ``eval_specs`` on the run's world.json
    at the set's derived val seed."""
    from hopfield_nav.evaluation.checkpoint_io import eval_specs
    src = B2_STREAMS / "stream_42.jsonl.gz"
    if not src.exists():
        pytest.skip(f"{src} is not on this machine")
    paths.streams_dir().mkdir(parents=True)
    for suffix in (".jsonl.gz", ".meta.json"):
        shutil.copy(B2_STREAMS / f"stream_42{suffix}", paths.streams_dir())
    res = ts.mint(42, 5, 30, "test")
    rep = res["record"]["report"]
    assert rep["min_place_gap_vs_region"] >= 80
    assert rep["min_place_gap_within_set"] >= 80
    assert rep["n_wall_seeds_shared"] == rep["n_goals_not_reserved"] == 0
    rec = ts.stream_record(42)
    world = WorldSpec.read(Path(rec.meta["source_run_dir"]) / "world.json")
    want = eval_specs(world, parse_levels(ts.SPLIT), n_envs=30,
                      seed=ts.val_seed(42, "test", 5))
    assert [(a.wall_seed, a.offset, a.goal) for a in ts.load(42, 5)] == \
        [(s.wall_seed, s.offset, s.goal) for s in want]
