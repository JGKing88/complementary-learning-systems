"""B22: Figure 6 and the part 1 supplement tables, on a synthetic store.

Each test builds a store under its temporary PM_ROOT: fake manifests (the
fields `pm index` reads), blockend.npz written through ``store.write_record``
(the schema check), summary.json from ``pm score``'s scorer and the index
from ``pm index`` itself, so the figure reads the store the way it reads the
real one.

A run's block-end matrix a[k][j] comes from two numbers, ``diag`` and
``off``, and varies with both k and j (``realized``): the diagonal drops by
0.05 on odd arenas and on arenas 10 to 19, and each later entry moves with
the arena (j mod 3) and the lag (k - j mod 2). So a readout that takes the wrong arenas or blocks
(P over all blocks, a curve that drops an arena) gives a different number.
20 episodes per entry, so every entry is a multiple of 0.05. Expected values
are computed here from ``realized``, independently of the code under test.
"""
from __future__ import annotations

import json
import math
import re

import numpy as np
import pandas as pd
import pytest

from analysis.paper_memory import cli, contract, paths, results, score, store
from analysis.paper_memory.fig6 import data, registry, render, tables
from analysis.paper_memory.tests.fixtures_b4b5 import repo_contract  # noqa: F401 (fixture)

pytestmark = pytest.mark.usefixtures("repo_contract")

E = 20
AH_STEPS = 16_384_000            # not the plan's 16M, so steps come from the index
FAIL_PATH, PASS_PATH, MISS_PATH = 4.0, 2.5, 50.0      # optimal length is 2.0
SKEW_PATH = 40.0     # one success per passing run: its mean ratio > 1.5, its median 1.25

# training id -> (env_steps, lifetime-gate arenas in its log, oldest first)
TRAININGS = {
    "T1-agenthash-noxi-s42": (AH_STEPS, None), "T1-agenthash-noxi-s43": (AH_STEPS, None),
    "T1-agenthash-noxi-s44": (AH_STEPS, None),
    "T2-iw-pre-noxi-s42": (160_001_000, None), "T2-iw-pre-xi-s42": (160_002_000, None),
    "T3-meta-pre-noxi-s42": (160_003_000, None),
    "T4-ictx-gru512-noxi-s42": (160_000_500, (2, 3)),
    "T4-ictx-gru512-noxi-s43": (160_000_500, (2, 4)),
    "T4-ictx-gru512-xi-s42": (160_000_700, (2,)),
    "T4-ictx-gru512-xi-aided-s42": (160_000_900, (3, 4)),
    "T4-ictx-gru512-xi-aided-s43": (160_000_900, (4,)),
}

# Agent-HaSH's protocol seeds per training seed are unequal on purpose: the
# mean of seed means differs from the pooled mean.
AH_OFF = {42: (0.9, 0.95), 43: (0.85,), 44: (0.6, 0.65, 0.7)}
ER100_OFF = (0.40, 0.45, 0.45, 0.50)
ER200_OFF = (0.55, 0.60)
ICTX16M_STEPS = 16_040_000


def _spec(diag, off, path=FAIL_PATH, cfg=None, steps=None):
    return {"diag": diag, "off": off, "path": path, "cfg": cfg, "steps": steps}


def _design() -> dict[str, dict]:
    """Run id -> spec."""
    d = {}
    for s, offs in AH_OFF.items():
        for p, off in enumerate(offs):
            d[f"T1-agenthash-noxi-s{s}@final--30x100--p{p}"] = _spec(1.0, off)
    d["T1-agenthash-noxi-s42@final--10x10--p0"] = _spec(1.0, 0.9)
    d["T1-agenthash-noxi-s42@final--10x50--p0"] = _spec(1.0, 0.9)
    d["T1-agenthash-noxi-s42@u500--10x50--p0"] = _spec(0.2, 0.2)       # not final: not in C
    for s in (42, 43):
        d[f"T1-agenthash-noxi-s{s}@u50--10x100--p0"] = _spec(0.5, 0.5)
        d[f"T1-agenthash-noxi-s{s}@u1000--10x100--p0"] = _spec(1.0, 1.0)
    for p, off in enumerate(ER100_OFF):
        d[f"T2-iw-er-pre-noxi-s42@final--10x100--p{p}"] = _spec(0.8, off)
    for p, off in enumerate(ER200_OFF):
        d[f"T2-iw-er-pre-noxi-s42@final--10x200--p{p}"] = _spec(
            0.85, off, cfg="G_er_other" if p == 1 else None)              # cell disagrees
    for p in (0, 1):
        d[f"T2-iw-er-pre-noxi-s42@final--30x100--p{p}"] = _spec(0.75, 0.3 + 0.05 * p)
    d["T2-iw-er-pre-noxi-s42@16M--10x100--p0"] = _spec(0.6, 0.2)
    d["T2-iw-er-pre-noxi-s42@final--10x10--p0"] = _spec(0.7, 0.2)
    d["T2-iw-er-pre-noxi-s42@final--10x50--p0"] = _spec(0.75, 0.25)
    for sch in (100, 200):
        d[f"T2-iw-er-pre-xi-s42@final--10x{sch}--p0"] = _spec(1.0, 1.0)
        d[f"T2-iw-xdg-pre-noxi-s42@final--10x{sch}--p0"] = _spec(1.0, 0.95)
        d[f"T2-iw-ppo-naive-pre-noxi-s42@final--10x{sch}--p0"] = _spec(1.0, 1.0)
    d["T2-iw-naive-pre-noxi-s42@final--10x100--p0"] = _spec(0.5, 0.3)
    d["T2-iw-naive-pre-noxi-s42@final--10x200--p0"] = _spec(0.5, 0.4)
    d["T2-iw-naive-pre-noxi-s42@16M--10x100--p0"] = _spec(0.2, 0.1)    # not final: not in B
    d["T2-iw-clear-pre-noxi-s42@final--10x100--p0"] = _spec(1.0, 0.9)  # no 200: ineligible
    d["T2-iw-er-ahc-noxi-s42@final--10x100--p0"] = _spec(1.0, 0.65)
    d["T3-meta-naive-pre-noxi-s42@final--10x100--p0"] = _spec(0.6, 0.3)  # 100 only
    # The in-context main arm fails the one-goal check (path ratio 2.0); s43
    # has two protocol seeds at 30x100, s42 one.
    d["T4-ictx-gru512-noxi-s42@final--30x100--p0"] = _spec(0.9, 0.1)
    d["T4-ictx-gru512-noxi-s43@final--30x100--p0"] = _spec(0.9, 0.2)
    d["T4-ictx-gru512-noxi-s43@final--30x100--p1"] = _spec(0.85, 0.15)
    d["T4-ictx-gru512-noxi-s42@final--30xk10pass--p0"] = _spec(0.95, 0.5)
    d["T4-ictx-gru512-noxi-s43@final--30xk10pass--p0"] = _spec(0.95, 0.6)
    d["T4-ictx-gru512-noxi-s42@16M--10x100--p0"] = _spec(0.7, 0.1, steps=ICTX16M_STEPS)
    d["T4-ictx-gru512-noxi-s42@160M--10x100--p0"] = _spec(0.7, 0.15, steps=160_000_400)
    d["T4-ictx-gru512-xi-s42@final--30x100--p0"] = _spec(0.9, 0.3)    # s43 missing
    # The aided arm passes at the boundary: success at N = 1 is exactly 0.9,
    # path ratio 1.25 on the successful episodes (the others walk 50).
    d["T4-ictx-gru512-xi-aided-s42@final--10x100--p0"] = _spec(0.95, 0.5, PASS_PATH)
    d["T4-ictx-gru512-xi-aided-s42@final--30x100--p0"] = _spec(0.9, 0.5, PASS_PATH)
    d["T4-ictx-gru512-xi-aided-s43@final--30x100--p0"] = _spec(0.9, 0.55, PASS_PATH)
    d["T4-ictx-gru512-xi-aided-s42@final--30xk10pass--p0"] = _spec(0.9, 0.4, PASS_PATH)
    d["T9-mystery-noxi-s42@final--10x100--p0"] = _spec(1.0, 1.0)      # not in the registry
    return d


NONFINAL = {"T4-ictx-gru512-pilot-xi-s42@final--10x100--p9001": _spec(0.9, 0.4),
            "T2-iw-er-pre-noxi-s42@final--10x100--p9001--g05": _spec(1.0, 1.0)}
DESIGN = _design()


# ---------------------------------------------------------------------------
# The matrices, and expected values computed from them
# ---------------------------------------------------------------------------

def realized(K: int, diag: float, off: float) -> np.ndarray:
    a = np.full((K, K), np.nan)
    for k in range(K):
        for j in range(k + 1):
            v = (diag - 0.05 * (j % 2) - 0.05 * (10 <= j < 20) if j == k
                 else off + 0.05 * ((j % 3) - 1) - 0.05 * ((k - j) % 2))
            a[k, j] = round(min(max(v, 0.0), 1.0) * E) / E
    return a


def R_spec(rid: str, diag: float, off: float) -> np.ndarray:
    return realized(store.parse_run_id(rid).n_arenas, diag, off)


def R(rid: str) -> np.ndarray:
    sp = {**DESIGN, **NONFINAL}[rid]
    return realized(store.parse_run_id(rid).n_arenas, sp["diag"], sp["off"])


def P_at(a, N):
    return float(np.mean([a[j, j] for j in range(N)]))


def ACC_at(a, N):
    return float(np.mean(a[N - 1, :N]))


def svn(a):
    return np.array([ACC_at(a, N) for N in range(1, len(a) + 1)])


def fixed_curve(a):
    return np.array([np.mean([a[j + d, j] for j in range(10)]) for d in range(21)])


def all_curve(a, K=None):
    K = len(a) if K is None else K
    return np.array([np.mean([a[j + d, j] for j in range(K - d)]) for d in range(K)])


def over_seeds(by_seed: dict):
    """Mean and s.e. over training seeds, each the mean of its runs."""
    units = np.array([np.mean(v, axis=0) for _, v in sorted(by_seed.items())])
    se = units.std(axis=0, ddof=1) / math.sqrt(len(units)) if len(units) > 1 else np.nan
    return units.mean(axis=0), se


def by_seed(rids, fn) -> dict:
    out = {}
    for r in rids:
        out.setdefault(store.parse_run_id(r).seed, []).append(fn(R(r)))
    return out


def ids(prefix: str) -> list[str]:
    return sorted(r for r in DESIGN if r.startswith(prefix))


# ---------------------------------------------------------------------------
# The synthetic store
# ---------------------------------------------------------------------------

def _blockend(a: np.ndarray, path: float) -> dict[str, np.ndarray]:
    K = a.shape[0]
    rec = store.empty_record(store.BLOCKEND, K, E)
    for k in range(K):
        for j in range(k + 1):
            r = np.zeros(E, dtype=bool)
            r[:int(round(a[k, j] * E))] = True
            rec["reached"][k, j] = r
            rec["steps"][k, j] = np.where(r, 10, 100)
            rec["optimal_len"][k, j] = 2.0
            rec["path_len"][k, j] = np.where(r, path, MISS_PATH)
            if path == PASS_PATH and r[0]:
                rec["path_len"][k, j, 0] = SKEW_PATH       # one long success
            rec["start_cell"][k, j] = [[1, 2]] * E
    rec["arena_ids"][:] = np.arange(K) + 100
    return rec


def _manifest(rid: str, kind: str, **over) -> dict:
    r = store.parse_run_id(rid)
    m = {"schema": store.SCHEMA, "run_id": rid, "kind": kind, "status": "running",
         "reason": None, "thread": r.thread, "model": store.model_family(r.model),
         "method": None, "arm": r.arm, "seed": r.seed, "stream": r.seed,
         "protocol_seed": r.protocol_seed, "schedule": r.schedule, "n_arenas": r.n_arenas,
         "checkpoint": r.checkpoint, "training_id": r.training_id, "grid": r.grid,
         "final": None, "config": {}, "validation": None, "history": [],
         "created": store.now_iso()}
    m.update(over)
    return m


def fake_protocol(rid: str, spec: dict, final: bool = True, complete: bool = True) -> None:
    """A protocol run; with ``complete`` False it stops at the running
    manifest, and ``finish_protocol`` completes it later."""
    r = store.parse_run_id(rid)
    entry = registry.classify(r.training_id)
    method = entry.method if entry is not None else None
    cfg = {"blockend_episodes": E}
    if entry is not None and entry.family == "iw":
        cid = spec.get("cfg") or f"G_{method}"
        cfg.update(grid_point=7, learner="cloning", learner_config={
            "grid": {"config_id": cid, "name": "inweights_methods_grid_v2",
                     "version": 2, "sha256": "ab" * 32},
            "config": {"id": cid, "lr": 1.25e-4, "given_arena_id": False}})
    d = paths.run_dir(rid)
    d.mkdir(parents=True)
    m = _manifest(rid, "protocol", method=method, final=final, config=cfg)
    store.atomic_write_json(d / store.MANIFEST, m)
    if spec.get("steps") is not None:
        store.atomic_write_json(d / "adapter.json", {"record": {"checkpoint_meta": {
            "cum_env_steps": spec["steps"], "step_target": None}}})
    if complete:
        finish_protocol(rid, spec)


def finish_protocol(rid: str, spec: dict) -> None:
    r = store.parse_run_id(rid)
    d = paths.run_dir(rid)
    m = json.loads((d / store.MANIFEST).read_text())
    store.write_record(rid, store.BLOCKEND, _blockend(
        realized(r.n_arenas, spec["diag"], spec["off"]), spec["path"]))
    m.update(status="complete", validation={"verdict": "valid", "time": store.now_iso()})
    store.atomic_write_json(d / store.MANIFEST, m)
    score.score(rid)


def fake_training(tid: str, env_steps: int, gate=None) -> None:
    d = paths.run_dir(tid)
    d.mkdir(parents=True)
    cfg = {"lifetime_gate": 0.9 if gate else None}
    m = _manifest(tid, "training", status="complete", env_steps=env_steps, final=False,
                  config=cfg, validation={"verdict": "valid", "time": store.now_iso()})
    store.atomic_write_json(d / store.MANIFEST, m)
    if gate:
        lines = [f"  u{100 * (i + 1)} lifetime gate: arenas={n} | n={n} window=200/200 rows "
                 f"known_reached=0.3 (moves at 0.9)" for i, n in enumerate(gate)]
        (d / "log").write_text("pm link 1\n" + "\n".join(lines) + "\nsaved\n")


def build_store() -> dict:
    contract.install()
    for tid, (steps, gate) in TRAININGS.items():
        fake_training(tid, steps, gate)
    for rid, spec in DESIGN.items():
        fake_protocol(rid, spec)
    for rid, spec in NONFINAL.items():
        fake_protocol(rid, spec, final=False)
    assert cli.main(["index"]) == 0
    return DESIGN


@pytest.fixture
def view():
    build_store()
    return data.View()


def _row(df, **eq):
    sel = np.ones(len(df), dtype=bool)
    for k, v in eq.items():
        sel &= (df[k] == v).to_numpy()
    out = df[sel]
    assert len(out) == 1, (eq, len(out))
    return out.iloc[0]


# ---------------------------------------------------------------------------
# The registry
# ---------------------------------------------------------------------------

def test_registry_reads_every_run_id_family():
    c = registry.classify
    assert c("T1-agenthash-noxi-s44@final--30x100--p7").key == "agenthash:noxi"
    e = c("T2-iw-ppo-naive-pre-xi-s42@final--10x200--p3")
    assert (e.family, e.variant, e.pretraining, e.arm, e.marker, e.fill) == (
        "iw", "ppo-naive", "pre", "xi", "^", "none")
    assert e.color == registry.METHOD_COLORS["naive"]
    assert c("T2-iw-er-ahc-noxi-s42").pretraining == "ahc"
    assert c("T2-iw-xdgsi-pre-noxi-s42").given_arena_id
    assert c("T4-ictx-gru512-xi-s43").variant == "main"
    aided = c("T4-ictx-gru512-xi-aided-s42")
    assert aided.variant == "aided" and aided.label == "in-context, given storage supervision"
    assert c("T4-ictx-gru512-ppo-noxi-s42").variant == "ppo"
    assert c("T4-ictx-gru512-ppo-c03-xi-s44").variant == "ppo-tune"
    assert c("T4-ictx-gru2048-pilot-xi-s42").variant == "pilot"
    assert c("T4-ictx-gru512r2-noxi-s42").key == c("T4-ictx-gru512-noxi-s42").key
    assert c("T4-ictx-gru512-dpre-xi-aided-s42") is None
    assert c("T3-meta-naive-pre-noxi-s43@final--30x100--p2").key == "meta:naive:pre:noxi"
    assert c("T3-meta-pre-noxi-s42") is None          # the meta-training itself
    assert c("T2-iw-pre-noxi-s42") is None            # the pretraining itself
    assert c("T1-agenthash-noxi-s42").color == registry.INK
    assert registry.Entry("ictx", "main", "grid", width=512).linestyle == \
        registry.ARM_STYLE["grid"]["linestyle"]


def test_label_modes_come_from_one_mapping(monkeypatch):
    """The current runs have no label token: labels from the first episode,
    keys unchanged. A token added to LABEL_MODES (B25's, once fixed) makes
    its runs their own entries."""
    c = registry.classify
    er = c("T2-iw-er-pre-noxi-s42@final--10x100--p0")
    assert er.key == "iw:er:pre:noxi" and er.labels == registry.FIRST_EPISODE
    assert er.label == "ER, view only, labels from the first episode"
    assert c("T2-iw-ppo-naive-pre-noxi-s42").label == "PPO naive, view only"
    # Before its token is registered, an after-find id reads as an unknown
    # method with no label mode (drawn in panel B as "er-af"), not as ER.
    unknown = c("T2-iw-er-af-pre-noxi-s42")
    assert (unknown.variant, unknown.cloning, unknown.labels_text) == ("er-af", False, "")
    monkeypatch.setitem(registry.LABEL_MODES, "af", registry.AFTER_FIND)
    af = c("T2-iw-er-af-pre-noxi-s42@final--10x100--p0")
    assert (af.variant, af.pretraining, af.labels) == ("er", "pre", registry.AFTER_FIND)
    assert af.key == "iw:er:pre:after_find:noxi"
    assert af.label == "ER, view only, labels after its own first find"
    assert c("T2-iw-er-pre-af-noxi-s42").key == af.key      # any position after "iw-"
    assert c("T3-meta-naive-af-pre-noxi-s42").labels == registry.AFTER_FIND
    assert c("T2-iw-er-pre-noxi-s42").key == "iw:er:pre:noxi"


def test_after_find_runs_draw_beside_the_current_ones(monkeypatch):
    monkeypatch.setitem(registry.LABEL_MODES, "af", registry.AFTER_FIND)
    build_store()
    for S in (100, 200):
        fake_protocol(f"T2-iw-er-af-pre-noxi-s42@final--10x{S}--p0", _spec(0.9, 0.7))
    assert cli.main(["index"]) == 0
    v = data.View()
    b = data.panel_b(v, 100, "er", None, 512)
    af = _row(b.rows, key="iw:er:pre:after_find:noxi")
    a = R_spec("T2-iw-er-af-pre-noxi-s42@final--10x100--p0", 0.9, 0.7)
    assert af["ACC"] == pytest.approx(ACC_at(a, 10), abs=1e-12) and not af["best_iw"]
    assert _row(b.rows, key="iw:er:pre:noxi")["best_iw"]
    gone = {m["model"] for m in b.missing if m["detail"] == data.AFTER_FIND_MISSING}
    assert "ER, view only, labels after its own first find" not in gone
    assert "ER, with xi, labels after its own first find" in gone
    assert data.best_iw(v).computed == "er"             # the rules read the current runs
    assert data.labels_caption(v).startswith("Panel B draws both")


def test_two_trainings_for_one_model_and_seed_are_refused():
    """gru512r2 maps to gru512's entry; both for s42 would be pooled."""
    build_store()
    fake_training("T4-ictx-gru512r2-noxi-s42", 160_000_500)
    fake_protocol("T4-ictx-gru512r2-noxi-s42@final--30x100--p1", _spec(0.9, 0.1))
    assert cli.main(["index"]) == 0
    with pytest.raises(ValueError, match="several trainings map to one model"):
        data.View()


# ---------------------------------------------------------------------------
# Aggregation, forgetting, the rules
# ---------------------------------------------------------------------------

def test_aggregation_is_over_training_seeds_each_the_mean_of_its_protocol_seeds(view):
    """Agent-HaSH's ACC at 10 arenas from its 30-arena runs: per seed the
    mean of its protocol seeds (2, 1 and 3 of them), then mean and s.e. over
    the 3 seeds, which differs from the mean over all 6 runs."""
    c = data.panel_c(view, "er", None, 512)
    row = _row(c.rows, key="agenthash:noxi", episodes_per_arena=100)
    rids = [r for r in DESIGN if r.startswith("T1-") and "@final--30x100" in r]
    mean, se = over_seeds(by_seed(rids, lambda a: ACC_at(a, 10)))
    pooled = np.mean([ACC_at(R(r), 10) for r in rids])
    assert abs(mean - pooled) > 1e-3                       # the design separates them
    assert row["ACC"] == pytest.approx(mean, abs=1e-12)
    assert row["ACC_se"] == pytest.approx(se, abs=1e-12)
    assert (row["n"], row["n_unit"], row["n_runs"]) == (3, "training seeds", 6)
    assert row["source"] == "first 10 blocks of 30x100@final"


def test_in_weights_error_bars_run_over_protocol_seeds(view):
    b = data.panel_b(view, 200, "er", None, 512)
    row = _row(b.rows, key="iw:er:pre:noxi")              # ER has no 30x200: its 10x200
    vals = [ACC_at(R(r), 10) for r in ids("T2-iw-er-pre-noxi-s42@final--10x200")]
    assert row["ACC"] == pytest.approx(np.mean(vals), abs=1e-12)
    assert row["ACC_se"] == pytest.approx(np.std(vals, ddof=1) / math.sqrt(2), abs=1e-12)
    assert row["n_unit"] == "protocol seeds" and row["source"] == "10x200@final"


def test_one_training_seed_has_no_standard_error(view):
    b = data.panel_b(view, 100, "er", None, 512)
    row = _row(b.rows, key="ictx:main:gru512:xi")
    assert row["n"] == 1 and math.isnan(row["ACC_se"])


def test_p_and_acc_at_ten_read_the_first_ten_blocks_and_forgetting_is_p_minus_acc(view):
    b = data.panel_b(view, 100, "er", None, 512)
    np.testing.assert_allclose(b.rows["forgetting"], b.rows["P"] - b.rows["ACC"],
                               atol=1e-12)
    for rid in ("T2-iw-er-pre-noxi-s42@final--30x100--p0",
                "T1-agenthash-noxi-s44@final--30x100--p2"):
        s, a = view.summary(rid), R(rid)
        got = data.at_n(s, 10)
        assert got["P"] == pytest.approx(P_at(a, 10), abs=1e-12)
        assert got["ACC"] == pytest.approx(ACC_at(a, 10), abs=1e-12)
        assert P_at(a, 10) != pytest.approx(P_at(a, 30), abs=1e-6)   # the design separates
        assert got["forgetting"] == pytest.approx(P_at(a, 10) - ACC_at(a, 10), abs=1e-12)
        full = data.at_n(s, 30)
        assert full["P"] == pytest.approx(P_at(a, 30), abs=1e-12)
        assert full["forgetting"] == pytest.approx(s["forgetting"], abs=1e-12)


def test_best_in_weights_rule(view):
    choice = data.best_iw(view)
    assert choice.value == choice.computed == "er" and not choice.overridden
    d = choice.details
    er = np.mean([np.mean([ACC_at(R(r), 10) for r in ids(f"T2-iw-er-pre-noxi-s42@final--10x{S}")])
                  for S in (100, 200)])
    assert d["er"]["score"] == pytest.approx(er, abs=1e-12)
    assert d["naive"]["score"] == pytest.approx(np.mean(
        [ACC_at(R(f"T2-iw-naive-pre-noxi-s42@final--10x{S}--p0"), 10) for S in (100, 200)]),
        abs=1e-12)
    assert d["xdg"]["score"] > er and d["xdg"]["eligible"].startswith("no: given")
    assert d["clear"]["eligible"] == "no: a schedule has no runs"
    assert "ppo-naive" not in d                        # PPO is not behaviour cloning
    over = data.best_iw(view, "naive")
    assert (over.value, over.computed, over.overridden) == ("naive", "er", True)
    with pytest.raises(ValueError):
        data.best_iw(view, "nonsense")


def test_best_rule_ties_go_to_the_alphabetically_first_method():
    build_store()
    for rid in ids("T2-iw-er-pre-noxi-s42@final--10x"):
        if "--10x100" in rid or "--10x200" in rid:
            fake_protocol(rid.replace("-er-", "-derpp-"), DESIGN[rid])
    assert cli.main(["index"]) == 0
    c = data.best_iw(data.View())
    assert c.details["derpp"]["score"] == c.details["er"]["score"]
    assert c.computed == "derpp"


def test_default_schedule_rule(view):
    c = data.default_schedule(view, "er")
    P = {S: np.mean([P_at(R(r), 10) for r in ids(f"T2-iw-er-pre-noxi-s42@final--10x{S}")])
         for S in (100, 200)}
    assert c.details == {"P_100": pytest.approx(P[100], abs=1e-12),
                         "P_200": pytest.approx(P[200], abs=1e-12)}
    assert c.value == c.computed == (100 if P[100] >= 0.9 * P[200] else 200)
    assert data.default_schedule(view, "er", 200).value == 200


class _StubView:
    """Just what default_schedule reads, with exact binary P values."""

    def __init__(self, p100, p200):
        self.P = {"100": p100, "200": p200}

    def cell(self, key, checkpoint, n, schedule, frame=None):
        if n != data.TRAIN_N:
            return pd.DataFrame(columns=["run_id", "seed"])
        return pd.DataFrame({"run_id": [f"r{schedule}a", f"r{schedule}b"], "seed": [42, 42]})

    def summary(self, rid):
        return {"P": self.P[rid[1:-1]]}


def test_default_schedule_is_100_at_exactly_nine_tenths():
    assert 0.9 * 0.625 == 0.5625                       # exact in binary
    assert data.default_schedule(_StubView(0.5625, 0.625), "er").computed == 100
    assert data.default_schedule(_StubView(0.5624, 0.625), "er").computed == 200


def test_b_and_c_take_the_final_checkpoint_and_the_30_arena_runs_first_blocks(view):
    """ER has 10x100 and 30x100 runs at final: B and C read the 30-arena
    runs' first 10 blocks. naive's 16M run and Agent-HaSH's u500 run share a
    cell with final runs and stay out."""
    b = data.panel_b(view, 100, "er", None, 512)
    er = _row(b.rows, key="iw:er:pre:noxi")
    long = ids("T2-iw-er-pre-noxi-s42@final--30x100")
    assert er["source"] == "first 10 blocks of 30x100@final"
    assert er["P"] == pytest.approx(np.mean([P_at(R(r), 10) for r in long]), abs=1e-12)
    assert er["ACC"] == pytest.approx(np.mean([ACC_at(R(r), 10) for r in long]), abs=1e-12)
    nv = _row(b.rows, key="iw:naive:pre:noxi")
    a = R("T2-iw-naive-pre-noxi-s42@final--10x100--p0")
    assert (nv["P"], nv["ACC"], nv["n_runs"]) == (pytest.approx(P_at(a, 10)),
                                                  pytest.approx(ACC_at(a, 10)), 1)
    c = data.panel_c(view, "er", None, 512)
    ah50 = _row(c.rows, key="agenthash:noxi", episodes_per_arena=50)
    assert ah50["ACC"] == pytest.approx(ACC_at(R("T1-agenthash-noxi-s42@final--10x50--p0"), 10))
    assert ah50["n_runs"] == 1
    er100 = _row(c.rows, key="iw:er:pre:noxi", episodes_per_arena=100)
    assert er100["ACC"] == pytest.approx(er["ACC"], abs=1e-12)
    er10 = _row(c.rows, key="iw:er:pre:noxi", episodes_per_arena=10)
    assert er10["source"] == "10x10@final"


def test_panel_d_is_success_vs_n_with_a_training_n_tick_per_model(view):
    d = data.panel_d(view, 100, "er", None, 512)
    ah = d.rows[d.rows["key"] == "agenthash:noxi"].sort_values("N")
    assert ah["N"].tolist() == list(range(1, 31))
    rids = [r for r in DESIGN if r.startswith("T1-") and "@final--30x100" in r]
    mean, _ = over_seeds(by_seed(rids, svn))
    np.testing.assert_allclose(ah["success"], mean, atol=1e-12)
    t = d.extra["training_n"]
    assert t["agenthash:noxi"]["N"] == 10
    noxi = t["ictx:main:gru512:noxi"]
    assert noxi["N"] == 3 and {v["reached"] for v in noxi["per_training"].values()} == {3, 4}
    assert t["ictx:main:gru512:xi"]["N"] == 2
    assert "iw:er:pre:noxi" not in t and "iw:er:pre:noxi" in set(d.rows["key"])
    da = data.panel_d(view, 100, "er", None, 512, ictx="aided")
    assert da.extra["training_n"]["ictx:aided:gru512:xi-aided"]["N"] == 4


def test_panel_e_averages_the_same_first_ten_arenas_at_every_lag(view):
    e = data.panel_e(view, 100, "er", None, 512)
    er = e.rows[e.rows["key"] == "iw:er:pre:noxi"].sort_values("since")
    long = ids("T2-iw-er-pre-noxi-s42@final--30x100")
    assert er["since"].tolist() == list(range(21))
    np.testing.assert_allclose(er["success"], np.mean([fixed_curve(R(r)) for r in long], 0),
                               atol=1e-12)
    assert set(er["arenas_behind"]) == {10}
    ins = e.extra["inset"]
    noxi = ins[ins["key"] == "ictx:main:gru512:noxi"].set_index("test")["ACC"]
    m30 = [r for r in DESIGN if r.startswith("T4-ictx-gru512-noxi-")]
    long_stays = [r for r in m30 if "@final--30x100" in r]
    k10 = [r for r in m30 if "30xk10pass" in r]
    assert noxi["long stays, N = 10"] == pytest.approx(
        over_seeds(by_seed(long_stays, lambda a: ACC_at(a, 10)))[0], abs=1e-12)
    assert noxi["more arenas, N = 30"] == pytest.approx(
        over_seeds(by_seed(k10, lambda a: ACC_at(a, 30)))[0], abs=1e-12)
    assert noxi["training-like, N = 10"] == pytest.approx(
        over_seeds(by_seed(k10, lambda a: ACC_at(a, 10)))[0], abs=1e-12)
    # The supplement's version: every arena with d later blocks.
    ea = data.panel_e_all(view, 100, "er", None, 512)
    er = ea.rows[ea.rows["key"] == "iw:er:pre:noxi"].sort_values("since")
    np.testing.assert_allclose(er["success"], np.mean([all_curve(R(r)) for r in long], 0),
                               atol=1e-12)
    assert er["arenas_behind"].tolist() == [30 - d for d in range(30)]


def test_panel_f(view):
    f = data.panel_f(view, 100, "er", None, 512)
    ah = f.rows[f.rows["key"] == "agenthash:noxi"]
    # u50 at its training's steps per update; u1000 is the final checkpoint
    # again, so final (from C's runs) is drawn and u1000 is listed.
    assert ah["checkpoint"].tolist() == ["u50", "final"]
    assert ah["env_steps"].tolist() == [50 * AH_STEPS / 1000, AH_STEPS]
    c = data.panel_c(view, "er", None, 512)
    assert ah["ACC"].iloc[-1] == pytest.approx(
        _row(c.rows, key="agenthash:noxi", episodes_per_arena=100)["ACC"], abs=1e-12)
    same = {(s["key"], s["checkpoint"]) for s in f.extra["same_point"]}
    assert ("agenthash:noxi", "u1000") in same
    assert ("ictx:main:gru512:noxi", "160M") in same
    er = f.rows[f.rows["key"] == "iw:er:pre:noxi"]
    assert er["checkpoint"].tolist() == ["16M", "final"]
    assert er["env_steps"].tolist() == [16_000_000, 160_001_000]   # the parent's steps
    assert er["ACC"].iloc[-1] == pytest.approx(
        _row(c.rows, key="iw:er:pre:noxi", episodes_per_arena=100)["ACC"], abs=1e-12)
    assert er["source"].iloc[-1] == "first 10 blocks of 30x100@final"
    ic = _row(f.rows, key="ictx:main:gru512:noxi", checkpoint="16M")
    assert (ic["env_steps"], ic["steps_from"]) == (ICTX16M_STEPS, "recorded")
    assert f.extra["agenthash_steps"] == AH_STEPS and f.extra["cap_steps"] == 10 * AH_STEPS
    gone = {m["what"]: m["detail"] for m in f.missing if m["model"] == "Agent-HaSH"}
    assert gone["10x100@u250"].startswith("no complete")
    assert gone["10x100@u50"].startswith("incomplete") and "44" in gone["10x100@u50"]


def test_missing_models_and_seeds_are_listed(view):
    b = data.panel_b(view, 100, "er", "naive", 512)
    miss = {(m["model"], m["detail"].split(":")[0]) for m in b.missing}
    assert ("in-context, PPO, view only", data.NO_RUNS) in miss
    assert ("SI, view only, labels from the first episode", data.NO_RUNS) in miss
    after = {m["model"] for m in b.missing if m["detail"] == data.AFTER_FIND_MISSING}
    assert len(after) == 2 * len(registry.CLONING_METHODS)
    assert "ER, view only, labels after its own first find" in after
    assert ("in-context, with xi", "incomplete") in miss
    assert ("meta-learned (plain steps), with xi", data.NO_RUNS) in miss
    drawn = set(b.rows["key"])
    assert "iw:er:ahc:noxi" not in drawn               # the second pretraining: S5 only
    assert {"ictx:aided:gru512:xi-aided", "meta:naive:pre:noxi"} <= drawn
    assert view.unclassified == ["T9-mystery-noxi-s42"]
    gaps = [m for m in b.missing if m["model"] == "Agent-HaSH"]
    assert any("s43 lacks protocol seeds [1, 2, 3, 4, 5, 6, 7]" in m["detail"] for m in gaps)


def test_meta_with_one_schedule_is_drawn_and_its_choice_is_decided(view):
    c = data.meta_method(view, "er")
    assert c.computed == "naive" and c.status.startswith("decided 12-10")
    assert "favours the meta-learned agent" in c.caption
    assert c.details["naive"]["schedules_missing"] == [200]
    assert c.details["basis"].startswith("partial")
    with pytest.raises(ValueError):
        data.meta_method(view, "er", "nonsense")
    pc = data.panel_c(view, "er", "naive", 512)
    meta = pc.rows[pc.rows["key"] == "meta:naive:pre:noxi"]
    assert meta["episodes_per_arena"].tolist() == [100]
    gone = {m["what"] for m in pc.missing if m["model"] == "meta-learned (plain steps), view only"}
    assert {"10 arenas at 200 per arena (10x200@final)",
            "10 arenas at 10 per arena (10x10@final)"} <= gone


def test_tuning_and_pilot_runs_stay_out_of_the_figure(view):
    assert "T2-iw-er-pre-noxi-s42@final--10x100--p9001--g05" not in set(view.runs["run_id"])
    assert view.pilots["run_id"].tolist() == [
        "T4-ictx-gru512-pilot-xi-s42@final--10x100--p9001"]


def test_one_goal_check_puts_the_aided_arm_in_the_main_panels(view):
    c = data.ictx_arm(view, 512)
    ch = c.details["checks"]
    noxi = ch["main, noxi"]
    rids = [r for r in DESIGN if r.startswith("T4-ictx-gru512-noxi-") and "@final--30x" in r]
    assert noxi["success_n1"] == pytest.approx(
        over_seeds(by_seed(rids, lambda a: a[0, 0]))[0], abs=1e-12)
    assert noxi["path_ratio"] == pytest.approx(FAIL_PATH / 2.0) and noxi["pass"] is False
    aided = ch["aided, xi-aided"]
    assert aided["success_n1"] == 0.9 and aided["pass"] is True
    assert aided["path_ratio"] == pytest.approx(PASS_PATH / 2.0, abs=1e-12)  # the median
    n_hit = round(0.9 * E)                       # 18 successes at the first arena
    mean = ((n_hit - 1) * PASS_PATH + SKEW_PATH) / n_hit / 2.0
    assert aided["path_ratio_mean"] == pytest.approx(mean, abs=1e-12) and mean > 1.5
    assert aided["source"].startswith("final 30-arena runs")
    assert (c.value, c.computed, c.overridden) == ("aided", "aided", False)
    assert data.ictx_arm(view, 512, "main").value == "main"
    with pytest.raises(ValueError):
        data.ictx_arm(view, 512, "both")
    main = data.main_entries(view, "er", None, 512, ictx="aided")
    assert [e.key for e in main if e.family == "ictx"] == ["ictx:aided:gru512:xi-aided"]
    b = data.panel_b(view, 100, "er", None, 512, ictx="aided")
    assert not any(k.startswith("ictx:main") for k in b.rows["key"])
    e = data.panel_e(view, 100, "er", None, 512, ictx="aided")
    assert set(e.extra["inset"]["key"]) == {"ictx:aided:gru512:xi-aided"}


def test_fading_against_overwriting_one_curve_per_schedule(view):
    p = data.panel_fading(view, "er", None, 512)
    er = p.rows[p.rows["key"] == "iw:er:pre:noxi"]
    assert sorted(set(er["schedule"])) == [10, 50, 100, 200]
    for S, rids in ((10, ["T2-iw-er-pre-noxi-s42@final--10x10--p0"]),
                    (100, ids("T2-iw-er-pre-noxi-s42@final--30x100")),
                    (200, ids("T2-iw-er-pre-noxi-s42@final--10x200"))):
        got = er[er["schedule"] == S].sort_values("since")
        want = np.mean([all_curve(R(r)[:10, :10]) for r in rids], axis=0)
        np.testing.assert_allclose(got["success"], want, atol=1e-12)
        assert got["arenas_behind"].tolist() == list(range(10, 0, -1))
    gone = {(m["model"], m["what"]) for m in p.missing}
    assert ("in-context, view only", "schedules 10, 50, 100, 200") not in gone
    assert ("Agent-HaSH", "schedules 200") in gone


def test_second_pretraining_row(view):
    df, rids, miss = tables.s5_ahc(view, "er")
    ahc = _row(df, key="iw:er:ahc:noxi")
    pre = _row(df, key="iw:er:pre:noxi")
    a = R("T2-iw-er-ahc-noxi-s42@final--10x100--p0")
    assert (ahc["P"], ahc["ACC"]) == (pytest.approx(P_at(a, 10)), pytest.approx(ACC_at(a, 10)))
    assert pre["ACC"] == pytest.approx(np.mean(
        [ACC_at(R(r), 10) for r in ids("T2-iw-er-pre-noxi-s42@final--10x100")]), abs=1e-12)
    assert ("ER (from Agent-HaSH), with xi, labels from the first episode", "every cell") in {
        (m["model"], m["what"]) for m in miss}


# ---------------------------------------------------------------------------
# The render: sidecars, missing list, tables, fonts
# ---------------------------------------------------------------------------

@pytest.fixture
def rendered(tmp_path):
    build_store()
    out = tmp_path / "figs"
    summary = render.render(out)
    return out, summary


def test_sidecars_hold_the_index_hash_run_ids_and_choices(rendered):
    out, summary = rendered
    sha = results.index_sha256()
    assert summary["index_sha256"] == sha and summary["scratch_view"] is None
    for stem in ("fig6", "fig6_B", "fig6_F", "S4_ictx", "S5_matrices", "S5_selection",
                 "S5_fading", "S4_one_goal", "S5_second_pretraining"):
        side = json.loads((out / f"{stem}.json").read_text())
        assert side["index_sha256"] == sha, stem
        assert side["choices"]["best_iw"]["value"] == "er"
        assert side["choices"]["meta_method"]["status"].startswith("decided 12-10")
        assert any("favours the meta-learned agent" in c for c in side["captions"])
        assert any("given storage supervision" in c for c in side["captions"])
        assert any("labels from the first episode" in c for c in side["captions"])
        og = side["choices"]["ictx_arm"]
        assert og["value"] == "aided" and og["details"]["checks"]["main, noxi"]["pass"] is False
        assert side["run_ids"] == sorted(side["run_ids"])
    b = json.loads((out / "fig6_B.json").read_text())
    assert "T2-iw-er-pre-noxi-s42@final--30x100--p0" in b["run_ids"]
    assert "T2-iw-er-pre-noxi-s42@final--10x100--p0" not in b["run_ids"]
    assert not any(r.startswith("T4-ictx-gru512-noxi") for r in b["run_ids"])
    assert "T9-mystery-noxi-s42" in b["unclassified_trainings"]


def test_missing_list_is_printed_and_written(rendered, capsys):
    out, summary = rendered
    render.print_summary(summary)
    text = capsys.readouterr().out
    assert "missing (" in text and "in-context, PPO, view only" in text
    assert "decided 12-10" in text and "one-goal check, main, noxi" in text
    assert "caption: The meta-learned agent" in text
    assert "favours the meta-learned agent" in (out / "captions.md").read_text()
    panels = {m["panel"] for m in summary["missing"]}
    assert {"S5 trained region", "S4 probe", "S5 fading"} <= panels
    rj = json.loads((out / "render.json").read_text())
    assert rj["missing"] == summary["missing"]


def test_csvs_and_tables(rendered):
    out, _ = rendered
    for stem in ("fig6_B", "fig6_C", "fig6_D", "fig6_E", "fig6_E_inset", "fig6_F",
                 "figS_E_all_s100", "S5_fading", "S4_one_goal", "S5_second_pretraining"):
        assert len(pd.read_csv(out / f"{stem}.csv")), stem
    s4 = pd.read_csv(out / "S4_ictx.csv")
    assert set(s4["key"]) == {"ictx:main:gru512:noxi", "ictx:main:gru512:xi",
                              "ictx:aided:gru512:xi-aided"}
    k10 = s4[(s4["key"] == "ictx:main:gru512:noxi") & (s4["schedule"].astype(str) == "k10pass")]
    k10_ids = [r for r in DESIGN if r.startswith("T4-ictx-gru512-noxi-") and "k10pass" in r]
    assert k10["ACC10"].item() == pytest.approx(
        over_seeds(by_seed(k10_ids, lambda a: ACC_at(a, 10)))[0], abs=1e-12)
    assert pd.read_csv(out / "S4_ictx_pilot.csv")["n_runs"].tolist() == [1]
    mats = pd.read_csv(out / "S5_matrices.csv")
    er = mats[(mats["key"] == "iw:er:pre:noxi") & (mats["n_arenas"] == 10)
              & (mats["schedule"].astype(str) == "100")]
    assert len(er) == 55
    want = np.mean([R(r) for r in ids("T2-iw-er-pre-noxi-s42@final--10x100")], axis=0)
    last = er[er["after_block"] == 10].sort_values("arena")["success"].to_numpy()
    np.testing.assert_allclose(last, want[9, :10], atol=1e-12)
    assert "iw:er:ahc:noxi" in set(mats["key"])
    sel = pd.read_csv(out / "S5_selection.csv")
    one = dict(key="iw:er:pre:noxi", checkpoint="final", n_arenas=10)
    row = sel[(sel["schedule"].astype(str) == "100")
              & np.all([sel[k] == v for k, v in one.items()], axis=0)]
    assert row["config_id"].item() == "G_er" and bool(row["agree"].item())
    row = sel[(sel["schedule"].astype(str) == "200")
              & np.all([sel[k] == v for k, v in one.items()], axis=0)]
    assert row["config_id"].item() == "G_er; G_er_other" and not bool(row["agree"].item())
    assert "| after block |" in (out / "S5_matrices.md").read_text()
    og = pd.read_csv(out / "S4_one_goal.csv").set_index("arm")
    assert not bool(og.loc["main, noxi", "pass"]) and bool(og.loc["aided, xi-aided", "pass"])


def test_figures_use_core_fonts_only(rendered):
    out, _ = rendered
    pdfs = sorted(out.glob("*.pdf"))
    assert {p.name for p in pdfs} >= {"fig6.pdf", "fig6_B.pdf", "fig6_F.pdf", "S5_fading.pdf"}
    for p in pdfs:
        raw = p.read_bytes()
        assert b"/FontFile" not in raw, p.name          # nothing embedded
        assert b"/TrueType" not in raw and b"/Type0" not in raw and b"/Type3" not in raw
        fonts = set(re.findall(rb"/BaseFont\s*/([A-Za-z0-9+\-]+)", raw))
        assert fonts and fonts <= {b"Helvetica", b"Helvetica-Bold", b"Symbol"}, (p.name, fonts)
        assert (out / p.with_suffix(".png").name).exists()


def test_a_render_never_replaces_an_earlier_one(rendered):
    out, _ = rendered
    with pytest.raises(FileExistsError):
        render.render(out)


def test_render_main_arm_on_request(tmp_path):
    build_store()
    s = render.render(tmp_path / "m", ictx_arm="main", supplement=False)
    assert s["choices"]["ictx_arm"]["value"] == "main"
    assert s["choices"]["ictx_arm"]["overridden"] is True
    c = pd.read_csv(tmp_path / "m" / "fig6_C.csv")
    assert "ictx:main:gru512:noxi" in set(c["key"])
    assert "ictx:aided:gru512:xi-aided" not in set(c["key"])


# ---------------------------------------------------------------------------
# A stale index
# ---------------------------------------------------------------------------

def test_a_stale_index_stops_the_render_or_falls_back_to_a_scratch_index(tmp_path, capsys):
    # The loader's check covers runs the index lists: one indexed while
    # running and complete since makes the index stale (as in the real
    # store on 12-09, where 8 T4 PPO tuning trainings finished after it).
    rid = "T2-iw-si-pre-noxi-s42@final--10x100--p0"
    contract.install()
    fake_protocol(rid, _spec(0.5, 0.5), complete=False)
    build_store()
    real_index = store.index_path()
    before = real_index.read_bytes()
    finish_protocol(rid, _spec(0.5, 0.5))              # after the index
    store_root = paths.root()
    with pytest.raises(results.StaleIndex):
        data.View()
    assert render.main(["--out", str(tmp_path / "a"), "--no-supplement"]) == render.STALE_EXIT
    assert not (tmp_path / "a").exists()               # a stale exit leaves no directory
    s = render.render(tmp_path / "b", stale_fallback=tmp_path / "scratch", supplement=False)
    assert real_index.read_bytes() == before          # the store's index is untouched
    sv = s["scratch_view"]
    assert sv["real_root"] == str(store_root)
    assert sv["real_index_sha256"] != s["index_sha256"]
    assert rid in sv["why"]
    side = json.loads((tmp_path / "b" / "fig6_B.json").read_text())
    assert side["scratch_view"]["dir"].startswith(str(tmp_path / "scratch"))
    assert rid in side["run_ids"]
