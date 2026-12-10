"""Figure 6's numbers: read through the loader, aggregated as plan §2.6 says.

Everything comes from ``results.table()`` (complete, validated, scored
test-set protocol runs; StaleIndex if the index has fallen behind the
store), ``results.runs(kind="training")`` for each training's environment
steps, and ``results.summary`` for the scorer's block-end success matrix
``a[k][j]`` (``score.py``). Nothing here rescores a record: per-arena success
is the scorer's ``a``, and success at 10 arenas from a 30-arena run is read
off the same matrix (P10 is the mean of ``a[j][j]`` over the first 10
arenas, ACC10 the mean of ``a[9][j]``, which is the summary's
``success_vs_n`` at N = 10).

Aggregation (plan §2.6). Each point is a mean with ±1 standard error. For
Agent-HaSH, the in-context agent and the meta-learned agent the error runs
over training seeds, each seed the mean of its protocol seeds; for the
in-weights agents, whose 8 protocol seeds are test-time runs from one
pretraining, it runs over those 8. One unit gives no standard error (NaN,
drawn without a bar). Every point records n and its unit.

Partial data is the normal case. A panel draws what exists, and every
model, cell or seed it expected and did not find goes in its ``missing``
list, which the CLI prints and writes to the sidecar.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import pandas as pd

from .. import results, store
from .registry import (CLONING_METHODS, ERROR_OVER_PROTOCOL_SEEDS, EXPECTED_SEEDS,
                       GIVEN_ARENA_ID, IW_METHODS, Entry, classify)

TRAIN_N = 10            # the shared training N; panels B, C and F score at 10 arenas
LONG_N = 30             # the long runs of panels D and E
SCHEDULES = (10, 50, 100, 200)
RULE_SCHEDULES = (100, 200)
DEFAULT_SCHEDULE_FRACTION = 0.9
FINAL = "final"
K10PASS = "k10pass"
# Agent-HaSH's run: 1,000 updates, about 16M environment steps (plan §1).
# Its checkpoints are labelled by update (u50 ... u1000), so a label's steps
# are the update times the training's steps per update.
AGENTHASH_UPDATES = 1000
AGENTHASH_STEPS_PLAN = 16_000_000
CAP_FACTOR = 10
# The checkpoints panel F expects per family (plan §2.7: the shared targets;
# Agent-HaSH's nearest checkpoints up to 16M, runbook tranche T1).
EXPECTED_CURVE = {
    "agenthash": ("u50", "u75", "u125", "u250", "u500", "u1000"),
    "ictx": ("1M", "2M", "4M", "8M", "16M", "32M", "64M", "128M", "160M"),
    "iw": ("1M", "4M", "16M", "64M", FINAL),
    "meta": ("1M", "4M", "16M", "64M", FINAL),
}
SAME_STEPS_TOLERANCE = 0.01     # a final within 1% of a step target is the same point


# ---------------------------------------------------------------------------
# Reading the store
# ---------------------------------------------------------------------------

class View:
    """The test-set protocol runs, each tagged with its registry entry, the
    trainings' environment steps and a cache of summaries. One ``View`` is
    one read of the index: its hash goes in every sidecar."""

    def __init__(self, pilots: bool = True):
        self.index_path = str(store.index_path())
        t = results.table()
        self.index_sha256 = t.attrs.get("index_sha256") or results.index_sha256()
        cols = list(results.ID_COLUMNS)
        runs = t.drop_duplicates("run_id")[cols].reset_index(drop=True)
        self.runs, self.unclassified = _tag(runs)
        trainings = results.runs(kind="training")
        self.trainings = trainings.set_index("run_id")
        self.pilots = pd.DataFrame(columns=self.runs.columns)
        if pilots:
            p = results.table(model="ictx", tuning=True)
            p = p.drop_duplicates("run_id")[cols].reset_index(drop=True)
            p, _ = _tag(p)
            self.pilots = p[(p["variant"] == "pilot")].reset_index(drop=True)
        self._summary: dict[str, dict] = {}

    def summary(self, run_id: str) -> dict:
        """The run's summary. ``results.table()`` checked every run it
        returned against the store (complete, validated, not superseded) when
        this View was built, as ``table`` itself then reads summaries, so the
        read here skips a second supersession check."""
        if run_id not in self._summary:
            self._summary[run_id] = results.summary(run_id, include_superseded=True)
        return self._summary[run_id]

    def entries(self) -> list[Entry]:
        return list(dict.fromkeys(self.runs["entry"]))

    def cell(self, key: str, checkpoint: str | None, n: int | None,
             schedule: int | str | None, frame: pd.DataFrame | None = None) -> pd.DataFrame:
        """The runs of entry ``key`` at one cell; None matches anything."""
        df = self.runs if frame is None else frame
        sel = df["key"] == key
        if checkpoint is not None:
            sel &= df["checkpoint"] == checkpoint
        if n is not None:
            sel &= df["n_arenas"] == n
        if schedule is not None:
            sel &= df["schedule"] == str(schedule)
        return df[sel.fillna(False).astype(bool)].sort_values(
            ["seed", "protocol_seed", "run_id"]).reset_index(drop=True)

    def training_steps(self, training_id: str) -> int | None:
        if training_id not in self.trainings.index:
            return None
        v = self.trainings.loc[training_id, "env_steps"]
        return None if pd.isna(v) else int(v)


def _tag(runs: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Add each run's registry entry; return the rows the registry knows and
    the training ids it does not."""
    entries = [classify(t) for t in runs["training_id"]]
    keep = np.array([e is not None for e in entries], dtype=bool)
    unknown = sorted({t for t, e in zip(runs["training_id"], entries) if e is None})
    out = runs.loc[keep].copy()
    es = [e for e in entries if e is not None]
    out["entry"] = es
    out["key"] = [e.key for e in es]
    out["family"] = [e.family for e in es]
    out["variant"] = [e.variant for e in es]
    out["pretraining"] = [e.pretraining for e in es]
    out["width"] = pd.array([e.width for e in es], dtype="Int64")
    return out.reset_index(drop=True), unknown


# ---------------------------------------------------------------------------
# Per-run readouts and aggregation
# ---------------------------------------------------------------------------

def at_n(s: dict, N: int) -> dict[str, float]:
    """P, ACC, forgetting and SPL at N arenas from a run's block-end matrix:
    the first N blocks, as if the run had ended at N. Equal to the summary's
    own scalars when N is the run's arena count."""
    a, spl = s["a"], s["spl_by_block"]
    K = len(a)
    if not 1 <= N <= K:
        raise ValueError(f"{s.get('run_id')}: N = {N} outside 1..{K}")
    P = float(np.mean([a[j][j] for j in range(N)]))
    ACC = float(np.mean([a[N - 1][j] for j in range(N)]))
    out = {"P": P, "ACC": ACC, "forgetting": P - ACC,
           "spl_own": float(np.mean([spl[j][j] for j in range(N)])),
           "spl_final": float(np.mean([spl[N - 1][j] for j in range(N)]))}
    if N == K:
        for k in ("P", "ACC", "spl_own", "spl_final"):
            if not math.isclose(out[k], s[k], rel_tol=0, abs_tol=1e-9):
                raise ValueError(f"{s.get('run_id')}: {k} from a is {out[k]}, the "
                                 f"summary says {s[k]}")
    return out


def forgetting_curve(s: dict) -> np.ndarray:
    """Success on an arena against arenas learned since: entry d is the mean
    of a[j + d][j] over every arena j that has d later blocks."""
    a = s["a"]
    K = len(a)
    return np.array([np.mean([a[j + d][j] for j in range(K - d)]) for d in range(K)])


@dataclass
class Agg:
    mean: np.ndarray | float
    se: np.ndarray | float
    n: int
    unit: str
    n_runs: int
    seeds: list[int]


def aggregate(values: np.ndarray, seeds, family: str) -> Agg:
    """Mean and ±1 standard error of per-run ``values`` (shape [runs] or
    [runs, positions]) as plan §2.6 says: over protocol seeds for the
    in-weights agents, else over training seeds, each the mean of its
    protocol seeds."""
    values = np.asarray(values, dtype=float)
    seeds = np.asarray(seeds)
    if family in ERROR_OVER_PROTOCOL_SEEDS:
        units, unit = values, "protocol seeds"
    else:
        units = np.stack([values[seeds == s].mean(axis=0) for s in sorted(set(seeds))])
        unit = "training seeds"
    n = units.shape[0]
    mean = units.mean(axis=0)
    se = units.std(axis=0, ddof=1) / math.sqrt(n) if n > 1 else np.full_like(mean, np.nan)
    return Agg(mean, se, n, unit, int(values.shape[0]), sorted({int(s) for s in seeds}))


def seed_gaps(df: pd.DataFrame, family: str) -> str | None:
    """How a cell's runs fall short of the family's training and protocol
    seeds (registry.EXPECTED_SEEDS), or None."""
    want_train, want_proto = EXPECTED_SEEDS[family]
    have = {int(s): {int(p) for p in g["protocol_seed"]} for s, g in df.groupby("seed")}
    parts = []
    lost = [s for s in want_train if s not in have]
    if lost:
        parts.append(f"training seeds {lost} have no runs")
    for s in sorted(have):
        gone = [p for p in want_proto if p not in have[s]]
        if gone:
            parts.append(f"s{s} lacks protocol seeds {gone}")
    return "; ".join(parts) or None


@dataclass
class Missing:
    """What a panel expected and did not find."""
    items: list[dict] = field(default_factory=list)

    def add(self, panel: str, model: str, what: str, detail: str) -> None:
        self.items.append({"panel": panel, "model": model, "what": what, "detail": detail})


def measure(view: View, entry: Entry, checkpoint: str | None, n: int | None,
            schedule, fn: Callable[[dict], Any], panel: str, missing: Missing,
            what: str | None = None, frame: pd.DataFrame | None = None
            ) -> tuple[Agg, list[str]] | None:
    """Aggregate ``fn`` of each run's summary over one cell's runs, or None
    (logged in ``missing``) when the cell has none."""
    what = what or f"{n}x{schedule}@{checkpoint}"
    df = view.cell(entry.key, checkpoint, n, schedule, frame)
    if df.empty:
        missing.add(panel, entry.label, what, "no complete, validated, scored test-set runs")
        return None
    gap = seed_gaps(df, entry.family)
    if gap:
        missing.add(panel, entry.label, what, f"incomplete: {gap}")
    vals = np.array([fn(view.summary(r)) for r in df["run_id"]])
    seeds = df["seed"].astype("int64").to_numpy()
    return aggregate(vals, seeds, entry.family), list(df["run_id"])


def ten_arena_cell(view: View, entry: Entry, schedule, checkpoint: str = FINAL
                   ) -> tuple[int, str]:
    """Where an entry's 10-arena number at ``schedule`` comes from (plan §4:
    for the models in panels D and E, the first 10 blocks of their 30-arena
    runs): the 30-arena runs when it has any, else its 10-arena runs."""
    if not view.cell(entry.key, checkpoint, LONG_N, schedule).empty:
        return LONG_N, f"first {TRAIN_N} blocks of {LONG_N}x{schedule}@{checkpoint}"
    return TRAIN_N, f"{TRAIN_N}x{schedule}@{checkpoint}"


# ---------------------------------------------------------------------------
# Choices fixed by rule (plan §1, §2.6), each with an override
# ---------------------------------------------------------------------------

@dataclass
class Choice:
    name: str
    value: Any
    computed: Any
    rule: str
    overridden: bool
    details: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {"value": self.value, "computed": self.computed, "rule": self.rule,
                "overridden": self.overridden, "details": self.details}


def _mean_acc(view: View, key: str, n: int, schedule, family: str, at: int | None = None
              ) -> tuple[float, int] | None:
    df = view.cell(key, FINAL, n, schedule)
    if df.empty:
        return None
    if at is None:
        vals = [view.summary(r)["ACC"] for r in df["run_id"]]
    else:
        vals = [at_n(view.summary(r), at)["ACC"] for r in df["run_id"]]
    agg = aggregate(np.array(vals), df["seed"].astype("int64").to_numpy(), family)
    return float(agg.mean), agg.n_runs


def best_iw(view: View, override: str | None = None) -> Choice:
    """Plan §1: among the behaviour-cloning methods with native pretraining
    and no xi, the best final success at 10 arenas averaged over the 100- and
    200-episode schedules (each method at its selected configuration, which
    its test-set runs use). Methods given the arena's identity (XdG, XdG +
    SI, multi-head; runbook §0.4, Jack 12-08) and PPO are not eligible; a
    method missing either schedule is left out and listed."""
    rule = ("best mean over the 100- and 200-episode schedules of final success at "
            "10 arenas (10-arena runs at final), behaviour-cloning methods, native "
            "pretraining, no xi; XdG, XdG + SI and multi-head excluded")
    details, scores = {}, {}
    for method in CLONING_METHODS:
        key = Entry("iw", method, "noxi", "pre").key
        got = {S: _mean_acc(view, key, TRAIN_N, S, "iw") for S in RULE_SCHEDULES}
        d = {f"acc_{S}": (None if got[S] is None else got[S][0]) for S in RULE_SCHEDULES}
        d.update({f"runs_{S}": (0 if got[S] is None else got[S][1]) for S in RULE_SCHEDULES})
        complete = all(got[S] is not None for S in RULE_SCHEDULES)
        d["score"] = (float(np.mean([got[S][0] for S in RULE_SCHEDULES])) if complete
                      else None)
        if method in GIVEN_ARENA_ID:
            d["eligible"] = "no: given the arena's identity"
        elif not complete:
            d["eligible"] = "no: a schedule has no runs"
        else:
            d["eligible"] = "yes"
            scores[method] = d["score"]
        details[method] = d
    computed = max(sorted(scores), key=lambda m: scores[m]) if scores else None
    if override is not None and override not in IW_METHODS:
        raise ValueError(f"--best-iw {override!r} is not an in-weights method {IW_METHODS}")
    value = override if override is not None else computed
    return Choice("best_iw", value, computed, rule, override is not None, details)


def default_schedule(view: View, best: str | None, override: int | None = None) -> Choice:
    """Plan §2.6: 100 if the best in-weights agent's plasticity at 100 is at
    least 0.9 times its plasticity at 200, otherwise 200."""
    rule = (f"100 if the best in-weights agent's P at 100 >= {DEFAULT_SCHEDULE_FRACTION} x "
            "its P at 200 (10-arena runs at final), else 200")
    details, computed = {}, None
    if best is not None:
        key = Entry("iw", best, "noxi", "pre").key
        P = {}
        for S in RULE_SCHEDULES:
            df = view.cell(key, FINAL, TRAIN_N, S)
            if not df.empty:
                agg = aggregate(np.array([view.summary(r)["P"] for r in df["run_id"]]),
                                df["seed"].astype("int64").to_numpy(), "iw")
                P[S] = float(agg.mean)
        details = {f"P_{S}": P.get(S) for S in RULE_SCHEDULES}
        if len(P) == 2:
            computed = 100 if P[100] >= DEFAULT_SCHEDULE_FRACTION * P[200] else 200
    if override is not None and override not in RULE_SCHEDULES:
        raise ValueError(f"--schedule must be one of {RULE_SCHEDULES}")
    value = override if override is not None else (computed if computed is not None else 100)
    if override is None and computed is None:
        details["fallback"] = "the rule could not be computed; 100 used"
    return Choice("default_schedule", value, computed, rule, override is not None, details)


def meta_method(view: View, best: str | None, override: str | None = None) -> Choice:
    """Which test of the meta-learned agent the main panels carry. Plan §2.5
    tests it with plain steps (naive) and with the best in-weights method;
    neither is named for the main text, so this takes the one with the
    better final success at 10 arenas averaged over 100 and 200 per arena,
    without xi (plan §1's measure for the best in-weights agent), from the
    first 10 blocks of its 30-arena runs, else its 10-arena runs."""
    rule = ("of the meta-learned agent's tests (plain steps, the best in-weights "
            "method), the better mean over 100 and 200 per arena of final success at "
            "10 arenas, no xi")
    candidates = ["naive"] + ([best] if best and best != "naive" else [])
    details, scores = {}, {}
    for m in candidates:
        e = Entry("meta", m, "noxi", "pre")
        got = {}
        for S in RULE_SCHEDULES:
            n, _src = ten_arena_cell(view, e, S)
            got[S] = _mean_acc(view, e.key, n, S, "meta", at=TRAIN_N)
        details[m] = {f"acc_{S}": (None if got[S] is None else got[S][0])
                      for S in RULE_SCHEDULES}
        if all(got[S] is not None for S in RULE_SCHEDULES):
            scores[m] = float(np.mean([got[S][0] for S in RULE_SCHEDULES]))
            details[m]["score"] = scores[m]
    computed = max(sorted(scores), key=lambda m: scores[m]) if scores else None
    value = override if override is not None else computed
    return Choice("meta_method", value, computed, rule, override is not None, details)


def ictx_width(view: View, override: int | None = None) -> Choice:
    """The in-context agent's width in the main panels: the pilot's choice
    (plan §2.5). The store does not record the choice, so this takes the one
    width the main arm's test-set runs use, and needs the override when
    there are several."""
    rule = "the one GRU width among the in-context main arm's test-set runs"
    widths = sorted({int(w) for w, v in zip(view.runs["width"], view.runs["variant"])
                     if v == "main" and not pd.isna(w)})
    computed = widths[0] if len(widths) == 1 else None
    if override is None and len(widths) > 1:
        raise ValueError(f"the in-context main arm has runs at widths {widths}; pass "
                         "--ictx-width")
    value = override if override is not None else computed
    return Choice("ictx_width", value, computed, rule, override is not None,
                  {"widths_present": widths})


# ---------------------------------------------------------------------------
# Panels
# ---------------------------------------------------------------------------

@dataclass
class Panel:
    name: str
    rows: pd.DataFrame
    run_ids: list[str]
    missing: list[dict]
    extra: dict = field(default_factory=dict)


def _style(e: Entry) -> dict:
    return {"key": e.key, "label": e.label, "model": e.model_label, "family": e.family,
            "variant": e.variant,
            "pretraining": e.pretraining, "arm": e.arm, "color": e.color,
            "marker": e.marker, "fill": e.fill, "linestyle": str(e.linestyle)}


def _present(view: View, pred) -> list[Entry]:
    return [e for e in view.entries() if pred(e)]


def panel_b_entries(view: View, best: str | None, width: int | None) -> list[Entry]:
    """Every model panel B shows, expected or present: each in-weights method
    with native pretraining (cloning and PPO), the meta-learned agent's
    tests, the in-context agent's main, aided and PPO arms, Agent-HaSH."""
    want = [Entry("iw", m, a, "pre") for m in IW_METHODS for a in ("noxi", "xi")]
    want += [Entry("meta", m, a, "pre")
             for m in dict.fromkeys(["naive"] + ([best] if best else []))
             for a in ("noxi", "xi")]
    if width is not None:
        want += [Entry("ictx", "main", a, width=width) for a in ("noxi", "xi")]
        want += [Entry("ictx", "aided", "xi-aided", width=width)]
        want += [Entry("ictx", "ppo", a, width=width) for a in ("noxi", "xi")]
    want += [Entry("agenthash", "", "noxi")]
    extra = _present(view, lambda e: (
        (e.family == "iw" and e.pretraining == "pre") or e.family == "meta"
        or (e.family == "ictx" and e.variant in ("main", "aided", "ppo")
            and e.width == width)))
    return list(dict.fromkeys(want + extra))


def main_entries(view: View, best: str | None, meta: str | None,
                 width: int | None) -> list[Entry]:
    """The models of panels C to F: the best in-weights agent, the
    meta-learned agent and the in-context agent, without and with xi (and
    the grid-code arm once it exists), and Agent-HaSH."""
    out = []
    for fam, variant, pt, w in (("iw", best, "pre", None), ("meta", meta, "pre", None),
                                ("ictx", "main", "", width)):
        if variant is None or (fam == "ictx" and w is None):
            continue
        arms = ["noxi", "xi"] + (["grid"] if any(
            e.family == fam and e.variant == variant and e.arm == "grid"
            for e in view.entries()) else [])
        out += [Entry(fam, variant, a, pt, w) for a in arms]
    out.append(Entry("agenthash", "", "noxi"))
    return out


def _main_missing(best: str | None, meta: str | None, width: int | None,
                  panel: str, missing: Missing) -> None:
    if best is None:
        missing.add(panel, "best in-weights agent", "rule", "no eligible method has runs "
                    "at both 10x100 and 10x200")
    if meta is None:
        missing.add(panel, "meta-learned in-weights agent", "every cell",
                    "no complete test-set runs (T3)")
    if width is None:
        missing.add(panel, "in-context agent", "every cell", "no main-arm test-set runs")


def panel_b(view: View, schedule, best: str | None, meta: str | None, width: int | None,
            n: int = TRAIN_N) -> Panel:
    """P against ACC at ``n`` arenas (10, or 30 for the supplement's
    version), one point per model and arm."""
    name = "B" if n == TRAIN_N else f"B{n}"
    missing, rows, used = Missing(), [], []
    # At 30 arenas only the models of panels D and E have runs (plan §2.6).
    entries = (panel_b_entries(view, best, width) if n == TRAIN_N
               else main_entries(view, best, meta, width))
    if meta is None:
        missing.add(name, "meta-learned in-weights agent", "every cell",
                    "no complete test-set runs (T3)")
    for e in entries:
        if e.family == "meta" and meta is None:
            continue
        if n == TRAIN_N:
            cell_n, src = ten_arena_cell(view, e, schedule)
        else:
            cell_n, src = n, f"{n}x{schedule}@{FINAL}"
        got = measure(view, e, FINAL, cell_n, schedule,
                      lambda s: [at_n(s, n)[k] for k in ("P", "ACC", "forgetting")],
                      name, missing, what=f"{n} arenas at {schedule} per arena ({src})")
        if got is None:
            continue
        agg, rids = got
        used += rids
        rows.append({**_style(e), "source": src, "schedule": schedule, "n_arenas": n,
                     "P": agg.mean[0], "P_se": agg.se[0], "ACC": agg.mean[1],
                     "ACC_se": agg.se[1], "forgetting": agg.mean[2],
                     "forgetting_se": agg.se[2], "n": agg.n, "n_unit": agg.unit,
                     "n_runs": agg.n_runs,
                     "best_iw": e.family == "iw" and e.variant == best and e.pretraining == "pre",
                     "given_arena_id": e.given_arena_id})
    return Panel(name, pd.DataFrame(rows), sorted(set(used)), missing.items)


def panel_c(view: View, best, meta, width) -> Panel:
    """Final success at 10 arenas against episodes per arena."""
    missing, rows, used = Missing(), [], []
    _main_missing(best, meta, width, "C", missing)
    for e in main_entries(view, best, meta, width):
        for S in SCHEDULES:
            if S in RULE_SCHEDULES:
                n, src = ten_arena_cell(view, e, S)
            else:
                n, src = TRAIN_N, f"{TRAIN_N}x{S}@{FINAL}"
            got = measure(view, e, FINAL, n, S, lambda s: at_n(s, TRAIN_N)["ACC"], "C",
                          missing, what=f"10 arenas at {S} per arena ({src})")
            if got is None:
                continue
            agg, rids = got
            used += rids
            rows.append({**_style(e), "episodes_per_arena": S, "source": src,
                         "ACC": float(agg.mean), "ACC_se": float(agg.se), "n": agg.n,
                         "n_unit": agg.unit, "n_runs": agg.n_runs})
    return Panel("C", pd.DataFrame(rows), sorted(set(used)), missing.items)


def _curve_panel(view, name, schedule, best, meta, width, fn, xname) -> Panel:
    missing, rows, used = Missing(), [], []
    _main_missing(best, meta, width, name, missing)
    for e in main_entries(view, best, meta, width):
        got = measure(view, e, FINAL, LONG_N, schedule, fn, name, missing)
        if got is None:
            continue
        agg, rids = got
        used += rids
        for i, (m, s) in enumerate(zip(agg.mean, agg.se)):
            rows.append({**_style(e), xname: i + (1 if xname == "N" else 0),
                         "schedule": schedule, "success": float(m), "success_se": float(s),
                         "n": agg.n, "n_unit": agg.unit, "n_runs": agg.n_runs})
    return Panel(name, pd.DataFrame(rows), sorted(set(used)), missing.items)


def panel_d(view: View, schedule, best, meta, width) -> Panel:
    """Success against N, 1 to 30, from the 30-arena runs' success_vs_n."""
    return _curve_panel(view, "D", schedule, best, meta, width,
                        lambda s: s["success_vs_n"], "N")


def panel_e(view: View, schedule, best, meta, width) -> Panel:
    """The forgetting curve from the 30-arena runs, and in the inset the
    in-context agent's two one-variable tests (plan §2.6): long stays at its
    training N (the first 10 blocks of its 30-arena runs at ``schedule``)
    and more arenas at training-like stays (its training structure run out
    to 30 arenas, 30xk10pass). The same k10pass runs at N = 10, the training
    condition, are the reference both are read against."""
    p = _curve_panel(view, "E", schedule, best, meta, width, forgetting_curve, "since")
    missing, rows, used = Missing(p.missing), [], list(p.run_ids)
    if width is None:
        missing.add("E inset", "in-context agent", "every cell", "no main-arm runs")
    for e in main_entries(view, best, meta, width):
        if e.family != "ictx":
            continue
        tests = (
            ("long stays, N = 10", LONG_N, schedule, lambda s: at_n(s, TRAIN_N)["ACC"],
             f"first {TRAIN_N} blocks of {LONG_N}x{schedule}@{FINAL}"),
            ("more arenas, N = 30", LONG_N, K10PASS, lambda s: s["ACC"],
             f"{LONG_N}x{K10PASS}@{FINAL}, all {LONG_N} blocks"),
            ("training-like, N = 10", LONG_N, K10PASS, lambda s: at_n(s, TRAIN_N)["ACC"],
             f"first {TRAIN_N} blocks of {LONG_N}x{K10PASS}@{FINAL}"),
        )
        for test, n, S, fn, src in tests:
            got = measure(view, e, FINAL, n, S, fn, "E inset", missing,
                          what=f"{test} ({src})")
            if got is None:
                continue
            agg, rids = got
            used += rids
            rows.append({**_style(e), "test": test, "source": src,
                         "reference": test.startswith("training-like"),
                         "ACC": float(agg.mean), "ACC_se": float(agg.se), "n": agg.n,
                         "n_unit": agg.unit, "n_runs": agg.n_runs})
    p.missing = missing.items
    p.run_ids = sorted(set(used))
    p.extra["inset"] = pd.DataFrame(rows)
    return p


_MILLIONS = re.compile(r"^([0-9]+)M$")
_UPDATE = re.compile(r"^u([0-9]+)$")


def parent_training(e: Entry, training_id: str) -> str:
    """The training a protocol run's checkpoint belongs to. An in-weights or
    meta-learned test names its method before the parent's name (runbook
    §6): ``T2-iw-er-pre-noxi-s42`` tests ``T2-iw-pre-noxi-s42``'s
    checkpoints. Other ids name their training directly."""
    if e.family not in ("iw", "meta"):
        return training_id
    r = store.parse_run_id(training_id)
    return store.training_id(r.thread, f"{e.family}-{e.pretraining}", r.arm, r.seed)


def checkpoint_steps(view: View, e: Entry, training_id: str, label: str) -> int | None:
    """Environment steps at a checkpoint label: ``16M`` is 16,000,000 (the
    shared step targets); ``u250`` is update 250 of Agent-HaSH's 1,000, at
    its training's steps per update; ``final`` is the parent training's
    recorded environment steps."""
    m = _MILLIONS.match(label)
    if m:
        return int(m.group(1)) * 1_000_000
    total = view.training_steps(parent_training(e, training_id))
    m = _UPDATE.match(label)
    if m:
        if e.family != "agenthash" or total is None:
            return None
        return int(round(int(m.group(1)) * total / AGENTHASH_UPDATES))
    if label == FINAL:
        return total
    return None


def agenthash_budget(view: View) -> tuple[int, str]:
    """Agent-HaSH's training steps from its trainings in the index, else the
    plan's 16M."""
    tids = [t for t in view.trainings.index if classify(t) is not None
            and classify(t).family == "agenthash"]
    steps = [view.training_steps(t) for t in tids]
    steps = [s for s in steps if s]
    if steps:
        return int(np.median(steps)), f"median env_steps of {sorted(tids)} in the index"
    return AGENTHASH_STEPS_PLAN, "the plan's 16M (no Agent-HaSH training in the index)"


def panel_f(view: View, schedule, best, meta, width) -> Panel:
    """Final success at 10 arenas, default schedule, against training
    environment steps, one point per checkpoint."""
    missing, rows, used = Missing(), [], []
    _main_missing(best, meta, width, "F", missing)
    for e in main_entries(view, best, meta, width):
        df = view.cell(e.key, None, TRAIN_N, schedule)
        labels = sorted(set(df["checkpoint"]), key=str)
        for want in EXPECTED_CURVE[e.family]:
            if want not in labels:
                missing.add("F", e.label, f"{TRAIN_N}x{schedule}@{want}",
                            "no complete, validated, scored test-set runs")
        points = []
        for label in labels:
            sub = df[df["checkpoint"] == label]
            steps = [checkpoint_steps(view, e, t, label) for t in sorted(set(sub["training_id"]))]
            if any(s is None for s in steps):
                missing.add("F", e.label, f"{TRAIN_N}x{schedule}@{label}",
                            "environment steps unknown for this checkpoint label")
                continue
            got = measure(view, e, label, TRAIN_N, schedule, lambda s: s["ACC"], "F",
                          Missing())   # gaps logged below, once per point
            agg, rids = got
            gap = seed_gaps(sub, e.family)
            if gap:
                missing.add("F", e.label, f"{TRAIN_N}x{schedule}@{label}", f"incomplete: {gap}")
            points.append((float(np.mean(steps)), label, agg, rids))
        # A final at a step target's steps is the same checkpoint twice.
        targets = [p[0] for p in points if p[1] != FINAL]
        for steps, label, agg, rids in points:
            if label == FINAL and any(abs(steps - t) <= SAME_STEPS_TOLERANCE * t
                                      for t in targets):
                continue
            used += rids
            rows.append({**_style(e), "checkpoint": label, "env_steps": steps,
                         "schedule": schedule, "ACC": float(agg.mean),
                         "ACC_se": float(agg.se), "n": agg.n, "n_unit": agg.unit,
                         "n_runs": agg.n_runs})
    rows_df = pd.DataFrame(rows)
    if len(rows_df):
        rows_df = rows_df.sort_values(["key", "env_steps"]).reset_index(drop=True)
    budget, how = agenthash_budget(view)
    return Panel("F", rows_df, sorted(set(used)), missing.items,
                 {"agenthash_steps": budget, "agenthash_steps_source": how,
                  "cap_steps": CAP_FACTOR * budget})
