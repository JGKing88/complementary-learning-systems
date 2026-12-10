"""B22: Figure 6 and the part 1 supplement tables, on a synthetic store.

Each test builds a store under its temporary PM_ROOT: fake manifests (the
fields `pm index` reads), blockend.npz written through ``store.write_record``
(the schema check), summary.json from ``pm score``'s scorer and the index
from ``pm index`` itself, so the figure reads the store the way it reads the
real one. A run's block-end matrix is set by two numbers: success ``diag``
on each arena at the end of its own block and ``off`` on every earlier
arena afterwards (20 episodes per entry, so both are multiples of 0.05).
"""
from __future__ import annotations

import json
import math
import re

import numpy as np
import pytest

from analysis.paper_memory import cli, contract, paths, results, score, store
from analysis.paper_memory.fig6 import data, registry, render
from analysis.paper_memory.tests.fixtures_b4b5 import repo_contract  # noqa: F401 (fixture)

pytestmark = pytest.mark.usefixtures("repo_contract")

E = 20

TRAININGS = {
    "T1-agenthash-noxi-s42": 16_000_000, "T1-agenthash-noxi-s43": 16_000_000,
    "T1-agenthash-noxi-s44": 16_000_000, "T2-iw-pre-noxi-s42": 160_001_000,
    "T2-iw-pre-xi-s42": 160_002_000, "T4-ictx-gru512-noxi-s42": 160_000_500,
    "T4-ictx-gru512-noxi-s43": 160_000_500, "T4-ictx-gru512-xi-s42": 160_000_700,
}

AH_OFF = {42: (0.9, 0.95), 43: (0.85, 0.9), 44: (1.0, 0.95)}
ER100_OFF = (0.40, 0.45, 0.45, 0.50)
ER200_OFF = (0.55, 0.60)


def _design() -> dict[str, tuple[float, float]]:
    """Run id -> (diag, off)."""
    d = {}
    for s, offs in AH_OFF.items():
        for p, off in enumerate(offs):
            d[f"T1-agenthash-noxi-s{s}@final--30x100--p{p}"] = (1.0, off)
    d["T1-agenthash-noxi-s42@final--10x10--p0"] = (1.0, 0.9)
    d["T1-agenthash-noxi-s42@final--10x50--p0"] = (1.0, 0.9)
    for s in (42, 43):
        d[f"T1-agenthash-noxi-s{s}@u50--10x100--p0"] = (0.5, 0.5)
        d[f"T1-agenthash-noxi-s{s}@u1000--10x100--p0"] = (1.0, 1.0)
    for p, off in enumerate(ER100_OFF):
        d[f"T2-iw-er-pre-noxi-s42@final--10x100--p{p}"] = (0.8, off)
    for p, off in enumerate(ER200_OFF):
        d[f"T2-iw-er-pre-noxi-s42@final--10x200--p{p}"] = (0.85, off)
    for p in (0, 1):
        d[f"T2-iw-er-pre-noxi-s42@final--30x100--p{p}"] = (0.8, 0.3)
    d["T2-iw-er-pre-noxi-s42@16M--10x100--p0"] = (0.6, 0.2)
    for sch in (100, 200):
        d[f"T2-iw-er-pre-xi-s42@final--10x{sch}--p0"] = (1.0, 1.0)
        d[f"T2-iw-xdg-pre-noxi-s42@final--10x{sch}--p0"] = (1.0, 0.95)
        d[f"T2-iw-ppo-naive-pre-noxi-s42@final--10x{sch}--p0"] = (1.0, 1.0)
    d["T2-iw-naive-pre-noxi-s42@final--10x100--p0"] = (0.5, 0.3)
    d["T2-iw-naive-pre-noxi-s42@final--10x200--p0"] = (0.5, 0.4)
    d["T2-iw-clear-pre-noxi-s42@final--10x100--p0"] = (1.0, 0.9)    # no 200: ineligible
    d["T2-iw-er-ahc-noxi-s42@final--10x100--p0"] = (1.0, 1.0)
    d["T4-ictx-gru512-noxi-s42@final--30x100--p0"] = (0.9, 0.1)
    d["T4-ictx-gru512-noxi-s43@final--30x100--p0"] = (0.9, 0.2)
    d["T4-ictx-gru512-noxi-s42@final--30xk10pass--p0"] = (0.95, 0.5)
    d["T4-ictx-gru512-noxi-s43@final--30xk10pass--p0"] = (0.95, 0.6)
    d["T4-ictx-gru512-noxi-s42@16M--10x100--p0"] = (0.7, 0.1)
    d["T4-ictx-gru512-xi-s42@final--30x100--p0"] = (0.9, 0.3)        # s43 missing
    d["T4-ictx-gru512-xi-aided-s42@final--10x100--p0"] = (0.9, 0.5)
    d["T9-mystery-noxi-s42@final--10x100--p0"] = (1.0, 1.0)          # not in the registry
    return d


NONFINAL = {"T4-ictx-gru512-pilot-xi-s42@final--10x100--p9001": (0.9, 0.4),
            "T2-iw-er-pre-noxi-s42@final--10x100--p9001--g05": (1.0, 1.0)}


def _matrix(K: int, diag: float, off: float) -> np.ndarray:
    a = np.full((K, K), np.nan)
    for k in range(K):
        for j in range(k + 1):
            a[k, j] = diag if j == k else off
    return a


def _blockend(a: np.ndarray) -> dict[str, np.ndarray]:
    K = a.shape[0]
    rec = store.empty_record(store.BLOCKEND, K, E)
    for k in range(K):
        for j in range(k + 1):
            r = np.zeros(E, dtype=bool)
            r[:int(round(a[k, j] * E))] = True
            rec["reached"][k, j] = r
            rec["steps"][k, j] = np.where(r, 10, 100)
            rec["optimal_len"][k, j] = 2.0
            rec["path_len"][k, j] = 4.0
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


def fake_protocol(rid: str, diag: float, off: float, final: bool = True,
                  complete: bool = True) -> None:
    """A protocol run; with ``complete`` False it stops at the running
    manifest, and ``finish_protocol`` completes it later."""
    r = store.parse_run_id(rid)
    entry = registry.classify(r.training_id)
    method = entry.method if entry is not None else None
    cfg = {"blockend_episodes": E}
    if entry is not None and entry.family == "iw":
        cfg.update(grid_point=7, learner="cloning", learner_config={
            "grid": {"config_id": f"G_{method}", "name": "inweights_methods_grid_v2",
                     "version": 2, "sha256": "ab" * 32},
            "config": {"id": f"G_{method}", "lr": 1.25e-4, "given_arena_id": False}})
    d = paths.run_dir(rid)
    d.mkdir(parents=True)
    m = _manifest(rid, "protocol", method=method, final=final, config=cfg)
    store.atomic_write_json(d / store.MANIFEST, m)
    if complete:
        finish_protocol(rid, diag, off)


def finish_protocol(rid: str, diag: float, off: float) -> None:
    r = store.parse_run_id(rid)
    d = paths.run_dir(rid)
    m = json.loads((d / store.MANIFEST).read_text())
    store.write_record(rid, store.BLOCKEND, _blockend(_matrix(r.n_arenas, diag, off)))
    m.update(status="complete", validation={"verdict": "valid", "time": store.now_iso()})
    store.atomic_write_json(d / store.MANIFEST, m)
    score.score(rid)


def fake_training(tid: str, env_steps: int) -> None:
    d = paths.run_dir(tid)
    d.mkdir(parents=True)
    m = _manifest(tid, "training", status="complete", env_steps=env_steps, final=False,
                  validation={"verdict": "valid", "time": store.now_iso()})
    store.atomic_write_json(d / store.MANIFEST, m)


def build_store(capsys=None) -> dict:
    contract.install()
    for tid, steps in TRAININGS.items():
        fake_training(tid, steps)
    design = _design()
    for rid, (diag, off) in design.items():
        fake_protocol(rid, diag, off)
    for rid, (diag, off) in NONFINAL.items():
        fake_protocol(rid, diag, off, final=False)
    assert cli.main(["index"]) == 0
    return design


def acc(K: int, N: int, diag: float, off: float) -> float:
    return ((N - 1) * off + diag) / N


@pytest.fixture
def view():
    build_store()
    return data.View()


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
    assert c("T4-ictx-gru512-xi-aided-s42").variant == "aided"
    assert c("T4-ictx-gru512-ppo-noxi-s42").variant == "ppo"
    assert c("T4-ictx-gru512-ppo-c03-xi-s44").variant == "ppo-tune"
    assert c("T4-ictx-gru2048-pilot-xi-s42").variant == "pilot"
    assert c("T4-ictx-gru512-dpre-xi-aided-s42") is None
    assert c("T3-meta-naive-pre-noxi-s43@final--30x100--p2").key == "meta:naive:pre:noxi"
    assert c("T3-meta-pre-noxi-s42") is None          # the meta-training itself
    assert c("T2-iw-pre-noxi-s42") is None            # the pretraining itself
    assert c("T1-agenthash-noxi-s42").color == registry.INK
    assert registry.Entry("ictx", "main", "grid", width=512).linestyle == \
        registry.ARM_STYLE["grid"]["linestyle"]


# ---------------------------------------------------------------------------
# Aggregation, forgetting, the rules
# ---------------------------------------------------------------------------

def test_aggregation_is_over_training_seeds_each_the_mean_of_its_protocol_seeds(view):
    """Agent-HaSH's ACC at 10 arenas from its 30-arena runs: per seed the
    mean of its protocol seeds, then mean and s.e. over the 3 seeds."""
    c = data.panel_c(view, "er", None, 512)
    row = c.rows[(c.rows["key"] == "agenthash:noxi") & (c.rows["episodes_per_arena"] == 100)]
    per_seed = [np.mean([acc(30, 10, 1.0, o) for o in offs]) for offs in AH_OFF.values()]
    assert row["ACC"].item() == pytest.approx(np.mean(per_seed), abs=1e-12)
    assert row["ACC_se"].item() == pytest.approx(np.std(per_seed, ddof=1) / math.sqrt(3),
                                                 abs=1e-12)
    assert (row["n"].item(), row["n_unit"].item(), row["n_runs"].item()) == (
        3, "training seeds", 6)
    assert row["source"].item() == "first 10 blocks of 30x100@final"


def test_in_weights_error_bars_run_over_protocol_seeds(view):
    b = data.panel_b(view, 200, "er", None, 512)
    row = b.rows[b.rows["key"] == "iw:er:pre:noxi"]       # ER has no 30x200: its 10x200
    vals = [acc(10, 10, 0.85, o) for o in ER200_OFF]
    assert row["ACC"].item() == pytest.approx(np.mean(vals), abs=1e-12)
    assert row["ACC_se"].item() == pytest.approx(np.std(vals, ddof=1) / math.sqrt(2),
                                                 abs=1e-12)
    assert row["n_unit"].item() == "protocol seeds"


def test_one_training_seed_has_no_standard_error(view):
    b = data.panel_b(view, 100, "er", None, 512)
    row = b.rows[b.rows["key"] == "ictx:main:gru512:xi"]
    assert row["n"].item() == 1 and math.isnan(row["ACC_se"].item())


def test_forgetting_is_p_minus_acc(view):
    b = data.panel_b(view, 100, "er", None, 512)
    assert len(b.rows) >= 8
    np.testing.assert_allclose(b.rows["forgetting"], b.rows["P"] - b.rows["ACC"],
                               atol=1e-12)
    for rid in ("T2-iw-er-pre-noxi-s42@final--10x100--p0",
                "T1-agenthash-noxi-s43@final--30x100--p1"):
        s = view.summary(rid)
        got = data.at_n(s, 10)
        assert got["forgetting"] == pytest.approx(got["P"] - got["ACC"], abs=1e-12)
        full = data.at_n(s, len(s["a"]))
        assert full["forgetting"] == pytest.approx(s["forgetting"], abs=1e-12)
    ah = b.rows[b.rows["key"] == "agenthash:noxi"]
    assert ah["P"].item() == pytest.approx(1.0)
    assert ah["forgetting"].item() == pytest.approx(1.0 - ah["ACC"].item(), abs=1e-12)


def test_best_in_weights_rule(view):
    choice = data.best_iw(view)
    assert choice.value == choice.computed == "er" and not choice.overridden
    d = choice.details
    er = np.mean([np.mean([acc(10, 10, 0.8, o) for o in ER100_OFF]),
                  np.mean([acc(10, 10, 0.85, o) for o in ER200_OFF])])
    assert d["er"]["score"] == pytest.approx(er, abs=1e-12)
    assert d["naive"]["score"] == pytest.approx(
        np.mean([acc(10, 10, 0.5, 0.3), acc(10, 10, 0.5, 0.4)]), abs=1e-12)
    assert d["xdg"]["score"] > er and d["xdg"]["eligible"].startswith("no: given")
    assert d["clear"]["eligible"] == "no: a schedule has no runs"
    assert "ppo-naive" not in d                        # PPO is not behaviour cloning
    over = data.best_iw(view, "naive")
    assert (over.value, over.computed, over.overridden) == ("naive", "er", True)
    with pytest.raises(ValueError):
        data.best_iw(view, "nonsense")


def test_default_schedule_rule(view):
    c = data.default_schedule(view, "er")
    assert c.value == c.computed == 100          # 0.8 >= 0.9 x 0.85
    assert c.details == {"P_100": pytest.approx(0.8), "P_200": pytest.approx(0.85)}
    assert data.default_schedule(view, "er", 200).value == 200


def test_panels_d_e_f_and_the_inset(view):
    d = data.panel_d(view, 100, "er", None, 512)
    ah = d.rows[d.rows["key"] == "agenthash:noxi"].sort_values("N")
    assert ah["N"].tolist() == list(range(1, 31))
    per_seed = [np.mean([acc(30, 30, 1.0, o) for o in offs]) for offs in AH_OFF.values()]
    assert ah["success"].iloc[-1] == pytest.approx(np.mean(per_seed), abs=1e-12)
    e = data.panel_e(view, 100, "er", None, 512)
    er = e.rows[e.rows["key"] == "iw:er:pre:noxi"].sort_values("since")
    assert er["success"].iloc[0] == pytest.approx(0.8) and \
        er["success"].iloc[1:].to_numpy() == pytest.approx(0.3)
    ins = e.extra["inset"]
    noxi = ins[ins["key"] == "ictx:main:gru512:noxi"].set_index("test")["ACC"]
    assert noxi["long stays, N = 10"] == pytest.approx(
        np.mean([acc(30, 10, 0.9, 0.1), acc(30, 10, 0.9, 0.2)]))
    assert noxi["more arenas, N = 30"] == pytest.approx(
        np.mean([acc(30, 30, 0.95, 0.5), acc(30, 30, 0.95, 0.6)]))
    assert noxi["training-like, N = 10"] == pytest.approx(
        np.mean([acc(30, 10, 0.95, 0.5), acc(30, 10, 0.95, 0.6)]))
    f = data.panel_f(view, 100, "er", None, 512)
    ah = f.rows[f.rows["key"] == "agenthash:noxi"]
    assert ah["env_steps"].tolist() == [800_000, 16_000_000]
    er = f.rows[f.rows["key"] == "iw:er:pre:noxi"]
    assert er["checkpoint"].tolist() == ["16M", "final"]
    assert er["env_steps"].tolist() == [16_000_000, 160_001_000]
    assert f.extra["agenthash_steps"] == 16_000_000 and f.extra["cap_steps"] == 160_000_000
    # u250 has no runs; u50 has seeds 42 and 43 only, so it is drawn and
    # listed as incomplete.
    gone = {m["what"]: m["detail"] for m in f.missing if m["model"] == "Agent-HaSH"}
    assert gone["10x100@u250"].startswith("no complete")
    assert gone["10x100@u50"].startswith("incomplete") and "44" in gone["10x100@u50"]


def test_missing_models_and_seeds_are_listed(view):
    b = data.panel_b(view, 100, "er", None, 512)
    miss = {(m["model"], m["detail"].split(":")[0]) for m in b.missing}
    assert ("meta-learned in-weights agent", "no complete test-set runs (T3)") in miss
    assert ("in-context, PPO, view only", "no complete, validated, scored test-set runs") in miss
    assert ("SI, view only", "no complete, validated, scored test-set runs") in miss
    assert ("in-context, with xi", "incomplete") in miss
    drawn = set(b.rows["key"])
    assert "iw:er:ahc:noxi" not in drawn               # the second pretraining: S5 only
    assert "ictx:aided:gru512:xi-aided" in drawn
    assert view.unclassified == ["T9-mystery-noxi-s42"]


def test_tuning_and_pilot_runs_stay_out_of_the_figure(view):
    assert "T2-iw-er-pre-noxi-s42@final--10x100--p9001--g05" not in set(view.runs["run_id"])
    assert view.pilots["run_id"].tolist() == [
        "T4-ictx-gru512-pilot-xi-s42@final--10x100--p9001"]


# ---------------------------------------------------------------------------
# The render: sidecars, missing list, tables, fonts
# ---------------------------------------------------------------------------

@pytest.fixture
def rendered(tmp_path):
    build_store()
    out = tmp_path / "figs"
    summary = render.render(out)
    return out, summary


def test_sidecars_hold_the_index_hash_and_run_ids(rendered):
    out, summary = rendered
    sha = results.index_sha256()
    assert summary["index_sha256"] == sha
    side = json.loads((out / "fig6_B.json").read_text())
    assert side["index_sha256"] == sha
    assert side["index_path"] == str(store.index_path())
    v = data.View()
    want = data.panel_b(v, 100, "er", None, 512).run_ids
    assert side["run_ids"] == want and side["n_runs"] == len(want)
    assert "T1-agenthash-noxi-s44@final--30x100--p1" in side["run_ids"]
    assert side["choices"]["best_iw"]["value"] == "er"
    assert side["choices"]["default_schedule"]["value"] == 100
    for name in side["files"]:
        assert (out / name).exists(), name
    whole = json.loads((out / "fig6.json").read_text())
    assert whole["index_sha256"] == sha
    assert set(want) <= set(whole["run_ids"])
    for stem in ("fig6_C", "fig6_D", "fig6_E", "fig6_F", "figS_s200", "figS_B30_s100",
                 "S4_ictx", "S4_ictx_pilot", "S5_matrices", "S5_selection"):
        s = json.loads((out / f"{stem}.json").read_text())
        assert s["index_sha256"] == sha and s["run_ids"], stem


def test_missing_list_is_printed_and_written(rendered, capsys):
    out, summary = rendered
    render.print_summary(summary)
    text = capsys.readouterr().out
    assert "meta-learned in-weights agent" in text
    assert "[B] in-context, PPO, view only" in text
    models = {m["model"] for m in summary["missing"]}
    assert {"meta-learned in-weights agent", "in-context, PPO, with xi"} <= models
    side = json.loads((out / "fig6_B.json").read_text())
    assert any(m["model"] == "in-context, PPO, view only" for m in side["missing"])


def test_csvs_and_tables(rendered):
    import pandas as pd

    out, _ = rendered
    for stem in ("fig6_B", "fig6_C", "fig6_D", "fig6_E", "fig6_E_inset", "fig6_F"):
        assert len(pd.read_csv(out / f"{stem}.csv")), stem
    s4 = pd.read_csv(out / "S4_ictx.csv")
    assert set(s4["key"]) == {"ictx:main:gru512:noxi", "ictx:main:gru512:xi",
                              "ictx:aided:gru512:xi-aided"}
    k10 = s4[(s4["key"] == "ictx:main:gru512:noxi") & (s4["schedule"].astype(str) == "k10pass")]
    assert k10["ACC10"].item() == pytest.approx(
        np.mean([acc(30, 10, 0.95, 0.5), acc(30, 10, 0.95, 0.6)]))
    assert pd.read_csv(out / "S4_ictx_pilot.csv")["n_runs"].tolist() == [1]
    mats = pd.read_csv(out / "S5_matrices.csv")
    er = mats[(mats["key"] == "iw:er:pre:noxi") & (mats["n_arenas"] == 10)
              & (mats["schedule"].astype(str) == "100")]
    assert len(er) == 55
    last = er[er["after_block"] == 10].sort_values("arena")["success"].to_numpy()
    assert last[:9] == pytest.approx(np.mean(ER100_OFF)) and last[9] == pytest.approx(0.8)
    assert "iw:er:ahc:noxi" in set(mats["key"])
    sel = pd.read_csv(out / "S5_selection.csv")
    row = sel[(sel["key"] == "iw:er:pre:noxi") & (sel["schedule"].astype(str) == "100")
              & (sel["checkpoint"] == "final") & (sel["n_arenas"] == 10)]
    assert row["config_id"].item() == "G_er" and bool(row["agree"].item())
    assert "| after block |" in (out / "S5_matrices.md").read_text()


def test_figures_use_core_fonts_only(rendered):
    out, _ = rendered
    pdfs = sorted(out.glob("*.pdf"))
    assert {p.name for p in pdfs} >= {"fig6.pdf", "fig6_B.pdf", "fig6_F.pdf"}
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


# ---------------------------------------------------------------------------
# A stale index
# ---------------------------------------------------------------------------

def test_a_stale_index_stops_the_render_or_falls_back_to_a_scratch_index(tmp_path, capsys):
    # The loader's check covers runs the index lists: one indexed while
    # running and complete since makes the index stale (as in the real
    # store on 12-09, where 8 T4 PPO tuning trainings finished after it).
    rid = "T2-iw-si-pre-noxi-s42@final--10x100--p0"
    contract.install()
    fake_protocol(rid, 0.5, 0.5, complete=False)
    build_store()
    real_index = store.index_path()
    before = real_index.read_bytes()
    finish_protocol(rid, 0.5, 0.5)                      # after the index
    store_root = paths.root()
    with pytest.raises(results.StaleIndex):
        data.View()
    assert render.main(["--out", str(tmp_path / "a"), "--no-supplement"]) == render.STALE_EXIT
    s = render.render(tmp_path / "b", stale_fallback=tmp_path / "scratch", supplement=False)
    assert real_index.read_bytes() == before          # the store's index is untouched
    sv = s["scratch_view"]
    assert sv["real_root"] == str(store_root)
    assert sv["real_index_sha256"] != s["index_sha256"]
    assert rid in sv["why"]
    side = json.loads((tmp_path / "b" / "fig6_B.json").read_text())
    assert side["scratch_view"]["dir"].startswith(str(tmp_path / "scratch"))
    assert rid in side["run_ids"]
