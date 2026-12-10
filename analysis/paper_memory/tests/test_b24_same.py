"""Trained-region test sets (B24, plan §5 S5).

The sets are minted from a small run built as test_testsets builds its run
(``_cfg``), with 40 updates instead of 6, so that its lines hold enough
placements for 30 arenas 6 cells apart, and a wall range of 2000 seeds, so
that the stream, 8 test sets and 2 tuning sets fit in it. The registry, run
id, driver and loader tests use stream 42's hand-written sets, as the other
paper tests do.
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import os
import shutil
import stat

import pytest

from analysis.paper_memory import contract, launcher, paths, results, score, store
from analysis.paper_memory import protocol as P
from analysis.paper_memory import stream as pm_stream
from analysis.paper_memory import testsets as ts
from analysis.paper_memory import xi_tables
from analysis.paper_memory.tests import test_testsets as T3
from analysis.paper_memory.tests.fake_agenthash import (fake_model, fake_specs,
                                                        finished_agenthash_run)
from analysis.paper_memory.tests.fixtures_b4b5 import (  # noqa: F401 (fixture)
    mint_fake_testset, parent_checkpoint, parent_config, pretraining, protocol_config,
    registered_testset, repo_contract, write_sha_list)
from hopfield_nav.world.arena_stream import ArenaSpec
from hopfield_nav.world.generate import make_val_set, parse_levels, toroidal_gap
from hopfield_nav.world.spec import WorldSpec

SEED = T3.SEED
S42 = "T1-agenthash-noxi-s42"
PAPER = f"{S42}@final--10x10--p0"
SAME = f"{PAPER}--same"
CLEAN = {"sha": "0123456789abcdef", "snapshot": "/snapshots/x", "dirty": False}


@pytest.fixture(autouse=True)
def _writable_store(pm_root):
    yield
    for dirpath, _dirs, _files in os.walk(pm_root):
        os.chmod(dirpath, os.stat(dirpath).st_mode | stat.S_IWUSR)


# ---------------------------------------------------------------------------
# A small run with enough placements, and its stream
# ---------------------------------------------------------------------------

def _cfg():
    cfg = T3._cfg()
    cfg.n_updates = 40
    cfg.wall_seeds = "0,2000"
    return cfg


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    from hopfield_nav.training.refresh import Cadence, Refresher
    from hopfield_nav.training.world_setup import setup_worlds_declared
    from hopfield_nav.world.scaffold import VectorHash

    cfg = _cfg()
    base = tmp_path_factory.mktemp("b24run")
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
        {"config": dataclasses.asdict(cfg), "argv": T3._argv(cfg)}))
    streams = base / "streams"
    pm_stream.export(SEED, streams, run_dir=run_dir, n_updates=cfg.n_updates)
    return {"cfg": cfg, "run_dir": run_dir, "streams": streams}


@pytest.fixture
def sets(run, pm_root):
    """The stream in this test's store, with its test and tuning sets."""
    shutil.copytree(run["streams"], paths.streams_dir())
    T3._mint_all()
    return run


def _mint_same():
    return [ts.mint(SEED, p, 30, "test_same") for p in ts.TEST_SEEDS]


# ---------------------------------------------------------------------------
# Minting, spacing, region and pairing
# ---------------------------------------------------------------------------

def test_trained_region_sets_pass_every_check_and_leave_the_others_alone(sets):
    before = ts.sha256_list(SEED)
    files = {n: (paths.testsets_dir(SEED) / n).read_bytes() for n in before}
    assert all(r["status"] == "written" for r in _mint_same())
    shas = ts.sha256_list(SEED)
    assert {k: v for k, v in shas.items() if not k.startswith("test_same_")} == before
    assert {n: (paths.testsets_dir(SEED) / n).read_bytes() for n in before} == files
    assert sorted(k for k in shas if k.startswith("test_same_")) == [
        f"test_same_p{p}_n30.json" for p in ts.TEST_SEEDS]
    rows = ts.verify(SEED)
    assert not [r for r in rows if not r[1]], [r for r in rows if not r[1]]
    names = {r[0] for r in rows}
    assert "complete (trained-region)" in names
    for check in ("training region", "walls new", "goals reserved", "spacing", "paired",
                  "remint", "start cells legal"):
        assert f"test_same_p3_n30.json: {check}" in names
    # The held-out sets' rows are as before.
    for check in ("training half", "walls new", "goals reserved", "spacing", "remint"):
        assert f"test_p3_n30.json: {check}" in names
    assert ts.mint(SEED, 3, 30, "test_same")["status"] == "unchanged"
    prov = json.loads((paths.testsets_dir(SEED) / ts.PROVENANCE_FILE).read_text())
    assert prov["test_same_p3_n30.json"]["val_seed_rule"] == ts.SAME_VAL_SEED_RULE


def test_trained_region_arenas_sit_apart_at_trained_placements(sets):
    _mint_same()
    rec = ts.stream_record(SEED)
    lines = set(rec.line_boxes)
    initial_only = set(rec.boxes) - lines
    assert len(rec.line_boxes) > 100            # the lines hold enough placements
    for p in ts.TEST_SEEDS:
        arenas = ts.load(SEED, p, "test_same")
        assert len(arenas) == 30
        for a in arenas:
            assert rec.region.contains(a.offset, a.size, rec.period)
            assert (a.offset, a.size) in lines
            assert (a.offset, a.size) not in initial_only
            assert (a.wall_seed, a.offset, a.size, a.goal) not in rec.arena_keys
            assert a.wall_seed not in rec.walls and a.goal not in rec.goals
            assert a.goal in rec.reserved_goals
        gaps = [toroidal_gap(a.offset, a.size, b.offset, b.size, rec.period)
                for i, a in enumerate(arenas) for b in arenas[i + 1:]]
        assert min(gaps) >= rec.margin == 6
        r = ts.read(SEED, p, "test_same")["report"]
        assert (r["n_outside_region"], r["n_at_line_placements"],
                r["n_at_initial_only_placements"], r["n_exact_stream_arenas"],
                r["n_wall_seeds_shared"], r["n_goal_cells_shared"],
                r["n_goals_not_reserved"]) == (0, 30, 0, 0, 0, 0, 0)
        assert r["min_place_gap_within_set"] == min(gaps)
        assert r["min_line_uses"] >= 1 and r["min_frac_cells_trained"] == 1.0
        assert r["min_wall_hamming_vs_train"] > 0
        assert len(r["per_arena"]) == 30
        assert all(c["line_arenas_overlapping"] >= c["line_uses"] for c in r["per_arena"])


def test_walls_goals_and_start_cells_are_the_held_out_sets(sets):
    _mint_same()
    shas = ts.sha256_list(SEED)
    for p in ts.TEST_SEEDS:
        same, held = ts.load(SEED, p, "test_same"), ts.load(SEED, p, "test")
        key = lambda a: (a.wall_seed, a.goal, a.size, a.wall_resolution,  # noqa: E731
                         a.distal_amp)
        assert [key(a) for a in same] == [key(a) for a in held]
        assert all(a.offset != b.offset for a, b in zip(same, held))
        r = ts.read(SEED, p, "test_same")
        assert r["paired_with"] == {"file": f"test_p{p}_n30.json",
                                    "sha256": shas[f"test_p{p}_n30.json"]}
        assert r["val_seed"] == ts.val_seed(SEED, "test", p) == ts.read(SEED, p)["val_seed"]
        for phase in ts.PHASES:
            for j in (0, 17, 29):
                assert ts.start_cell(SEED, p, phase, 3, j, 1, where=same[j]) == \
                    ts.start_cell(SEED, p, phase, 3, j, 1, where=held[j])


def test_a_trained_region_set_is_make_val_set_with_space_same(sets):
    """make_val_set(place=same, space_same=True) on the run's world.json with
    the used placements cut to the lines' and the validation walls excluded."""
    _mint_same()
    split = T3._world_split(sets)
    rec = ts.stream_record(SEED)
    used = {**split.used, "place": set(rec.line_boxes),
            "wall": set(split.used["wall"]) | set(rec.base_val_walls)}
    narrowed = dataclasses.replace(split, used=used)
    for p in ts.TEST_SEEDS:
        want = make_val_set(narrowed, 30, parse_levels(ts.SAME_SPLIT),
                            ts.val_seed(SEED, "test", p), space_same=True)
        assert [(a.wall_seed, a.size, a.offset, a.goal) for a in ts.load(SEED, p, "test_same")] \
            == [(s.wall_seed, s.size, s.offset, s.goal) for s in want]


def test_a_trained_region_set_needs_its_held_out_set_and_test_seeds(run, pm_root):
    shutil.copytree(run["streams"], paths.streams_dir())
    with pytest.raises(ts.TestsetError, match="test_p0_n30.json, which is not minted"):
        ts.mint(SEED, 0, 30, "test_same")
    with pytest.raises(ValueError, match="30 arenas"):
        ts.mint(SEED, 0, 10, "test_same")
    with pytest.raises(ValueError, match="tune set"):
        ts.mint(SEED, 9001, 30, "test_same")


def test_the_checks_catch_each_trained_region_violation(sets):
    ts.mint(SEED, 0, 30, "test_same")
    rec = ts.stream_record(SEED)
    good = ts.read(SEED, 0, "test_same")
    held = ts.read(SEED, 0, "test")
    sha = ts.sha256_list(SEED)["test_p0_n30.json"]
    assert not any(ts._same_problems(good, rec, held, sha).values())

    def flagged(edit, paired=held, tune_walls=frozenset()):
        r = json.loads(json.dumps(good))
        edit(r)
        return {c for c, m in ts._same_problems(r, rec, paired, sha, tune_walls).items() if m}

    def put(i, key, value):
        return lambda r: r["arenas"][i].__setitem__(key, value)

    line = next(iter(rec.line_place_counts))[0]
    line_arena = next(k for k in rec.arena_keys if k[1] == line)
    unused_wall = min(set(range(2000)) - rec.walls - rec.base_val_walls
                      - {a["wall_seed"] for a in good["arenas"]})
    # Outside the training region, and inside it but at no trained placement.
    assert "region" in flagged(put(0, "offset", [rec.region.x0 - 20, 5]))
    lines = set(rec.line_boxes)
    free = next((x, y) for x in range(rec.region.x0, rec.region.x0 + rec.region.w - 6)
                for y in range(215) if ((x, y), 6) not in lines)
    assert "region" in flagged(put(0, "offset", list(free)))
    initial_only = sorted(set(rec.boxes) - set(rec.line_boxes))
    if initial_only:
        assert "region" in flagged(put(0, "offset", list(initial_only[0][0])))

    # An arena equal to a stream arena.
    def copy_arena(r):
        r["arenas"][1].update(wall_seed=line_arena[0], offset=list(line_arena[1]),
                              goal=list(line_arena[3]))
    assert {"region", "walls", "goals", "paired"} <= flagged(copy_arena)
    # Walls: in the stream, a validation arena's, a tuning set's, repeated.
    assert "walls" in flagged(put(2, "wall_seed", sorted(rec.walls)[0]))
    assert "walls" in flagged(put(2, "wall_seed", min(rec.base_val_walls)))
    assert "walls" in flagged(lambda r: None,
                              tune_walls=frozenset({good["arenas"][3]["wall_seed"]}))
    assert "walls" in flagged(put(2, "wall_seed", good["arenas"][4]["wall_seed"]))
    # A goal the stream used.
    assert "goals" in flagged(put(5, "goal", list(sorted(rec.goals)[0])))
    # Two arenas on one placement.
    assert "spacing" in flagged(put(7, "offset", good["arenas"][6]["offset"]))
    # A fresh wall is new but not the paired set's; so is a missing pair.
    assert flagged(put(8, "wall_seed", unused_wall)) == {"paired"}
    assert flagged(lambda r: None, paired=None) == {"paired"}
    assert flagged(lambda r: r["paired_with"].__setitem__("sha256", "0" * 64)) == {"paired"}
    assert "format" in flagged(put(9, "wall_resolution", 4))
    assert "format" in flagged(lambda r: r.__setitem__("split", ts.SPLIT))


def test_a_tuning_set_minted_after_a_trained_region_set_stays_clear_of_it(run, pm_root):
    shutil.copytree(run["streams"], paths.streams_dir())
    for p in ts.TEST_SEEDS:
        ts.mint(SEED, p, 30, "test")
    _mint_same()
    for p in ts.TUNE_SEEDS:
        ts.mint(SEED, p, 10, "tune")
    same_walls = {a.wall_seed for p in ts.TEST_SEEDS for a in ts.load(SEED, p, "test_same")}
    tune_walls = {a.wall_seed for p in ts.TUNE_SEEDS for a in ts.load(SEED, p, "tune")}
    assert not same_walls & tune_walls
    assert not [r for r in ts.verify(SEED, remint=False) if not r[1]]


def test_pm_testset_cli_mints_and_shows_trained_region_sets(sets, capsys):
    from analysis.paper_memory import cli
    assert cli.main(["testset", "mint", "--stream", str(SEED), "--same"]) == 0
    out = capsys.readouterr().out
    assert out.count("written") == 8 and "test_same_p7_n30.json" in out
    assert "30/30 in the training region" in out
    assert cli.main(["testset", "show", "--stream", str(SEED), "--protocol-seed", "2",
                     "--same", "--n", "2"]) == 0
    assert "test_same set" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="two kinds"):
        cli.main(["testset", "mint", "--stream", str(SEED), "--same", "--tuning"])


# ---------------------------------------------------------------------------
# Names: set files, xi tables, the registry
# ---------------------------------------------------------------------------

def test_set_file_names_parse_to_their_kind():
    assert ts.parse_file_name("test_same_p3_n30.json") == ("test_same", 3, 30)
    assert ts.parse_file_name("test_p3_n30.json") == ("test", 3, 30)
    assert ts.parse_file_name("tune_p9001_n10.json") == ("tune", 9001, 10)
    for bad in ("test_same_p3.json", "same_p3_n30.json", "test_same_p3_n30.npz"):
        with pytest.raises(ValueError, match="not a test_p"):
            ts.parse_file_name(bad)
    assert ts.val_seed(42, "test_same", 3) == ts.val_seed(42, "test", 3)
    assert ts.paired_kind("test_same") == "test" and ts.paired_kind("tune") == "tune"
    assert ts.KIND_N["test_same"] == 30


def test_xi_tables_name_and_list_trained_region_sets():
    assert xi_tables.file_name("test_same", 3) == "test_same_p3_n30.npz"
    assert "test_same" in xi_tables.KINDS
    paths.testsets_dir(42).mkdir(parents=True)
    listed = {"test_p0_n30.json": "a" * 64, "test_same_p0_n30.json": "b" * 64,
              "tune_p9001_n10.json": "c" * 64}
    write_sha_list(42, listed)
    assert xi_tables._minted(42) == [("test", 0), ("test_same", 0), ("tune", 9001)]
    # A listed name that is no set's is reported, never skipped (round 2).
    write_sha_list(42, {"provenance.json": "d" * 64})
    with pytest.raises(xi_tables.XiTableError, match="lists 'provenance.json'"):
        xi_tables._minted(42)
    unparsed = []
    assert xi_tables._minted(42, unparsed) == [("test", 0), ("test_same", 0), ("tune", 9001)]
    assert unparsed == ["provenance.json"]
    rows = {name: (ok, detail) for name, ok, detail in
            xi_tables.check(42, source={"encoder": {}})}
    assert rows["set names"][0] is False and "provenance.json" in rows["set names"][1]
    args = argparse.Namespace(all=False, kind="test_same", protocol_seeds=None)
    assert xi_tables._targets(args) == [("test_same", p) for p in ts.TEST_SEEDS]
    args = argparse.Namespace(all=True, kind=None, protocol_seeds=None)
    assert {k for k, _ in xi_tables._targets(args)} == {"test", "tune"}


def _pair_specs(n: int = 10):
    """A fake held-out set and its trained-region twin: the same walls and
    goals, every arena one cell over."""
    held = fake_specs(n)
    same = [ArenaSpec(s.wall_seed, s.size, (s.offset[0] + 1, s.offset[1]), s.goal,
                      s.wall_resolution, s.distal_amp) for s in held]
    return {"test": held, "test_same": same}


def _register_pair(n: int = 10):
    """Stream 42's p0 held-out set and its trained-region set (``_pair_specs``).
    Returns their sha256s."""
    shas = {}
    contract.install()
    for kind, specs in _pair_specs(n).items():
        body = json.dumps({"stream": 42, "kind": kind, "protocol_seed": 0, "n": n,
                           "arenas": [s.to_json() for s in specs]})
        shas[kind] = contract.file_sha256(mint_fake_testset(42, kind, 0, 30, body=body))
    contract.register_testsets(42)
    return shas


@pytest.mark.usefixtures("repo_contract")
def test_the_registry_takes_trained_region_sets_under_v1():
    shas = _register_pair()
    assert contract.registry_problems() == []
    e = contract.testset_entry(shas["test_same"])
    assert (e["kind"], e["protocol_seed"], e["n"], e["file"]) == (
        "test_same", 0, 30, "test_same_p0_n30.json")
    assert contract.testset_entry(shas["test"])["kind"] == "test"
    td = contract.load()["test_data"]
    bad = {"stream": 42, "kind": "test_same", "protocol_seed": 9001, "n": 10,
           "file": "test_same_p9001_n10.json", "sha256": "0" * 64}
    problems = " ".join(contract._entry_problems(bad, td))
    assert "test protocol seed 9001" in problems and "a test set has n 30" in problems
    # contract_v1.json is unchanged: the new kind is code that reads v1's values.
    assert contract.file_sha256(contract.CONTRACT_PATH) == contract.CONTRACT_V1_SHA256
    assert contract.TUNE_SEED_MIN == td["tune_protocol_seed_min"] == ts.TUNE_SEED_MIN
    assert set(contract.FINAL_SET_KINDS) == {"test", "test_same"}
    assert set(contract.SET_KINDS) == set(ts.KIND_N)


# ---------------------------------------------------------------------------
# Run ids
# ---------------------------------------------------------------------------

def test_run_ids_name_the_trained_region_set_and_never_collide():
    rid = store.parse_run_id("T1-agenthash-noxi-s42@final--30x200--p3--same")
    assert (rid.testset, rid.grid, rid.protocol_seed, rid.n_arenas, rid.schedule) == (
        "same", None, 3, 30, 200)
    assert rid.training_id == S42 and rid.kind == "protocol"
    assert store.set_kind_of(rid) == "test_same"
    held = store.parse_run_id("T1-agenthash-noxi-s42@final--30x200--p3")
    assert held.testset is None and store.set_kind_of(held) == "test"
    assert store.set_kind_of(store.parse_run_id(
        "T2-iw-ewc-pre-noxi-s42@final--10x200--p9001--g07")) == "tune"
    k = store.parse_run_id("T4-ictx-gru512-xi-s42@16M--10xk10pass--p3--same")
    assert (k.schedule, k.testset) == ("k10pass", "same")
    sm = store.parse_run_id("smoke--T1-agenthash-noxi-s42@final--3x2--p0--same")
    assert (sm.kind, sm.testset) == ("smoke", "same")
    assert store.protocol_id(S42, "final", 30, 200, 3, testset="same") == \
        "T1-agenthash-noxi-s42@final--30x200--p3--same"
    with pytest.raises(store.StoreError, match="not both"):
        store.protocol_id(S42, "final", 10, 200, 9001, grid="07", testset="same")
    for bad in ("--p3--same--g07", "--p3--g07--same", "--p3--sam", "--p3--same2",
                "--p3--Same", "--p3--same--same"):
        with pytest.raises(store.StoreError):
            store.parse_run_id(f"{S42}@final--30x200{bad}")
    with pytest.raises(store.StoreError):
        store.set_kind_of(store.parse_run_id(S42))
    ids = {}
    for n in (10, 30):
        for sch in (10, 200, "k10pass"):
            for p in ts.TEST_SEEDS:
                for testset in (None, "same"):
                    i = store.protocol_id(S42, "final", n, sch, p, testset=testset)
                    assert i not in ids
                    ids[i] = (n, sch, p, testset)
                    r = store.parse_run_id(i)
                    assert (r.n_arenas, r.schedule, r.protocol_seed, r.testset) == ids[i]
    assert len(ids) == 2 * 3 * 8 * 2


def test_every_set_suffix_names_a_region_other_than_held_out(monkeypatch):
    """region_of reads the id's set suffix, so a suffix added to
    contract.RUN_ID_SET_SUFFIXES never lands in the held-out table (round 2)."""
    assert results.region_of(PAPER) == "held_out"
    assert results.region_of(SAME) == "trained"
    assert results.region_of("not a run id") == "held_out"
    assert set(results.REGIONS) == {"held_out", "trained", "both"}
    real = store.parse_run_id
    monkeypatch.setattr(store, "parse_run_id",
                        lambda i: dataclasses.replace(real(PAPER), testset="near"))
    assert results.region_of(PAPER) == "near"


def test_the_fig3_regression_takes_no_set_suffix():
    """The Fig 3 regression runs Fig 3's arenas, so a regression id ending
    --same is refused before anything resolves (round 2)."""
    rid = "regression--T1-agenthash-noxi-s42@final--5x200--p1--same"
    assert store.parse_run_id(rid).testset == "same"
    with pytest.raises(P.ProtocolError, match="takes no --same"):
        P.plan_fields(rid, stream=42, protocol_seed=1, n_arenas=5, episodes=200,
                      driver_args=["--regression", "fig3"])


def _iw_protocol_run(run_id: str, kind: str) -> dict:
    """Plan a paper iw protocol run on stream 42's registered set of ``kind``
    (fixtures_b4b5.contract_protocol_run, with the set's kind given)."""
    rid = store.parse_run_id(run_id)
    sha = registered_testset(stream=42, kind=kind, seed=rid.protocol_seed)
    ckpt = parent_checkpoint(run_id)
    cfg = protocol_config("iw", parent_config(run_id), sha, n_arenas=rid.n_arenas,
                          schedule=rid.schedule, final=True, stream=42,
                          pretraining=pretraining(run_id))
    return store.plan_run(run_id, "protocol", {
        "config": cfg, "testset_hash": sha, "final": True, "method": "ewc",
        "contract_kind": "iw-protocol", "parent_checkpoint": ckpt})


@pytest.mark.usefixtures("repo_contract")
def test_the_store_ties_the_set_suffix_to_the_set_kind():
    m = _iw_protocol_run("T2-iw-ewc-pre-noxi-s42@final--10x10--p0--same", "test_same")
    assert m["final"] is True and m["status"] == "planned"
    with pytest.raises(store.StoreError, match="only an id ending --same"):
        _iw_protocol_run("T2-iw-ewc-pre-noxi-s42@final--10x10--p1", "test_same")
    with pytest.raises(store.StoreError, match="it ends --same"):
        _iw_protocol_run("T2-iw-ewc-pre-noxi-s42@final--10x10--p2--same", "test")
    # A held-out id on a held-out set is as before.
    assert _iw_protocol_run("T2-iw-ewc-pre-noxi-s42@final--10x10--p3", "test")["final"]


# ---------------------------------------------------------------------------
# The launcher
# ---------------------------------------------------------------------------

def _tranche(**over):
    run = {"pretraining": f"{S42}@final", "schedules": [200], "n_arenas": 30,
           "protocol_seeds": [0, 1], "testset": "same", **over}
    return {"tranche": "s5-same", "profile": "worker", "runs": [run]}


def test_a_tranche_runs_an_entry_on_the_trained_region_sets():
    specs = launcher.expand(_tranche())
    assert [s.run_id for s in specs] == [f"{S42}@final--30x200--p0--same",
                                         f"{S42}@final--30x200--p1--same"]
    assert [s.protocol_seed for s in specs] == [0, 1]
    args = specs[0].protocol_args()
    assert args[args.index("--run-id") + 1] == specs[0].run_id
    held = launcher.expand(_tranche(testset=None))
    assert [s.run_id for s in held] == [f"{S42}@final--30x200--p0",
                                        f"{S42}@final--30x200--p1"]
    with pytest.raises(launcher.LaunchError, match="not one of"):
        launcher.expand(_tranche(testset="trained"))
    with pytest.raises(launcher.LaunchError, match="grid_points"):
        launcher.expand(_tranche(grid_points={"07": []}, protocol_seeds=[9001]))
    with pytest.raises(launcher.LaunchError, match="name tuning sets"):
        launcher.expand(_tranche(protocol_seeds=[0, 9001]))


# ---------------------------------------------------------------------------
# The drivers and the loader, end to end (CPU)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def model():
    return fake_model()


def test_check_set_kind_holds_a_config_to_its_id():
    held = {"testset_file": "/x/test_p0_n30.json", "protocol_seed": 0,
            "arenas": {"kind": "test"}}
    same = {**held, "testset_file": "/x/test_same_p0_n30.json",
            "arenas": {"kind": "test_same"}}
    P.check_set_kind(PAPER, held)
    P.check_set_kind(SAME, same)
    with pytest.raises(P.ProtocolError, match="reads a test_same set.*test set"):
        P.check_set_kind(SAME, held)
    with pytest.raises(P.ProtocolError, match="reads a test set.*test_same set"):
        P.check_set_kind(PAPER, same)
    by_hand = {"testset_file": "/x/test_p0_n30.json", "protocol_seed": 0}
    assert P.config_set_kind(by_hand) == "test"
    with pytest.raises(P.ProtocolError):
        P.check_set_kind(SAME, by_hand)
    P.check_set_kind("regression--T1-agenthash-noxi-s42@final--5x200--p0",
                     {"testset_file": None, "protocol_seed": 0})


def _stand_in(model, final, src):
    m = copy.copy(model)
    m.checkpoint = final
    m.raw_config = json.loads((src / "run.json").read_text())["config"]
    m.checkpoint_sha256 = store.file_sha256(final)
    return m


@pytest.mark.usefixtures("repo_contract")
def test_an_agenthash_run_reads_the_trained_region_set_end_to_end(tmp_path, model,
                                                                  monkeypatch):
    """The launcher's plan_fields, plan_run, agenthash_run, validate, score and
    the loader, for a held-out run and its trained-region twin."""
    contract.install()
    src = finished_agenthash_run(tmp_path / "agent_ckpts")
    store.register_finished_training(src)
    shas = _register_pair()
    final = str(src / "navigate_final.pt")
    args = dict(pretraining=f"{S42}@final", checkpoint=final, stream=42, protocol_seed=0,
                n_arenas=10, episodes=10)
    fields = P.plan_fields(SAME, **args)
    cfg = fields["config"]
    assert cfg["arenas"] == {"source": "testset", "kind": "test_same",
                             "file": "test_same_p0_n30.json", "first_n": 10}
    assert cfg["testset_file"] == str(ts.testset_path(42, 0, "test_same"))
    assert cfg["testset_hash"] == shas["test_same"] and cfg["final"] is True
    # Each id's config only: the store refuses a swap either way.
    with pytest.raises(store.StoreError, match="it ends --same"):
        store.plan_run(SAME, "protocol", P.plan_fields(PAPER, **args))
    with pytest.raises(store.StoreError, match="only an id ending --same"):
        store.plan_run(PAPER, "protocol", fields)
    monkeypatch.setattr(P, "_git_code", lambda: dict(CLEAN))
    for rid in (PAPER, SAME):
        planned = store.plan_run(rid, "protocol", P.plan_fields(rid, **args))
        m = P.agenthash_run(rid, model=_stand_in(model, final, src), **args)
        assert m["status"] == "complete" and m["config_hash"] == planned["config_hash"]
        score.score(rid)
        v = store.validate(rid)
        assert v.valid, v.problems
    assert store.read_manifest(SAME)["testset_hash"] == shas["test_same"]
    assert store.read_manifest(PAPER)["testset_hash"] == shas["test"]
    store.write_index()
    assert results.table(model="agenthash")["run_id"].unique().tolist() == [PAPER]
    assert results.table(model="agenthash", region="trained")["run_id"].unique().tolist() \
        == [SAME]
    both = results.table(model="agenthash", region="both")
    assert set(both["run_id"]) == {PAPER, SAME}
    assert {results.region_of(r) for r in both["run_id"]} == {"held_out", "trained"}
    with pytest.raises(ValueError, match="region is one of"):
        results.table(model="agenthash", region="same")


@pytest.mark.usefixtures("repo_contract")
def test_an_iw_run_reads_the_trained_region_set_end_to_end(monkeypatch):
    from analysis.paper_memory import inweights_adapter as IW
    from analysis.paper_memory.tests.test_b11_inweights_adapter import small_model

    rid = "T2-iw-ewc-pre-noxi-s42@final--10x10--p0--same"
    shas = _register_pair()
    ckpt = parent_checkpoint(rid)
    args = dict(pretraining=pretraining(rid), checkpoint=ckpt, stream=42,
                protocol_seed=0, n_arenas=10, episodes=10,
                driver_args=["--grid-config", "C_ewc_lam100", "--device", "cpu"])
    fields = IW.plan_fields(rid, **args)
    assert fields["config"]["arenas"]["kind"] == "test_same"
    assert fields["config"]["testset_hash"] == shas["test_same"]
    planned = store.plan_run(rid, "protocol", fields)
    monkeypatch.setattr(P, "_git_code", lambda: dict(CLEAN))
    m = IW.iw_run(rid, model=small_model(raw_config=parent_config(rid), checkpoint=ckpt),
                  **args)
    assert m["status"] == "complete" and m["config_hash"] == planned["config_hash"]
    v = store.validate(rid)
    assert v.valid, v.problems


@pytest.mark.usefixtures("repo_contract")
def test_an_ictx_run_reads_the_trained_region_set_end_to_end(monkeypatch):
    """The in-context counterpart (round 2): the plan names the trained-region
    set, and the run loads that set's arenas, which check_arenas holds to the
    plan (the held-out set's arenas sit one cell over)."""
    from analysis.paper_memory import incontext_adapter as IC
    from analysis.paper_memory.tests.test_b14_incontext import stub_xi
    from analysis.paper_memory.tests.test_b14_store import TRAINING, _parent
    from analysis.paper_memory.tests.test_b14_store import _stand_in as ictx_stand_in

    rid = f"{TRAINING}@final--10x10--p0--same"
    shas = _register_pair()
    ckpt = _parent()
    args = dict(stream=42, protocol_seed=0, n_arenas=10, episodes=10,
                driver_args=["--device", "cpu"])
    fields = IC.plan_fields(rid, **args)
    assert fields["config"]["arenas"]["kind"] == "test_same"
    assert fields["config"]["testset_hash"] == shas["test_same"]
    planned = store.plan_run(rid, "protocol", fields)
    monkeypatch.setattr(P, "_git_code", lambda: dict(CLEAN))
    m = IC.ictx_run(rid, model=ictx_stand_in(TRAINING, ckpt),
                    xi=stub_xi(_pair_specs()["test_same"]), **args)
    assert m["status"] == "complete" and m["config_hash"] == planned["config_hash"]
    assert store.read_manifest(rid)["testset_hash"] == shas["test_same"]
    v = store.validate(rid)
    assert v.valid, v.problems
