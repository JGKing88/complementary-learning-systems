"""Figure 6's numbers: read through the loader, aggregated as plan §2.6 says.

Everything comes from ``results.table()`` (complete, validated, scored
test-set protocol runs; StaleIndex if the index has fallen behind the
store), ``results.runs(kind="training")`` for each training's environment
steps, ``results.summary`` for the scorer's block-end success matrix
``a[k][j]`` (``score.py``) and ``results.blockend`` for the one-goal check's
path lengths. Nothing here rescores a record: per-arena success is the
scorer's ``a``, and success at 10 arenas from a 30-arena run is read off the
same matrix (P10 is the mean of ``a[j][j]`` over the first 10 arenas, ACC10
the mean of ``a[9][j]``, which is the summary's ``success_vs_n`` at N = 10).
Two records outside the loader are read as they are: a training's ``log``
(its last lifetime-gate line, the N its curriculum reached) and a protocol
run's ``adapter.json`` (the checkpoint's recorded environment steps).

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

import json
import math
import re
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np
import pandas as pd

from .. import results, store
from .registry import (AFTER_FIND, CLONING_METHODS, ERROR_OVER_PROTOCOL_SEEDS, EXPECTED_SEEDS,
                       FIRST_EPISODE,
                       GIVEN_ARENA_ID, IW_METHODS, Entry, classify, one_training_each)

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
# Agent-HaSH trains with up to 10 goals per environment (plan §1), with no
# curriculum gate: its training N is the shared 10.
AGENTHASH_TRAIN_N = 10
CAP_FACTOR = 10
# The checkpoints panel F expects per family (plan §2.7: the shared targets;
# Agent-HaSH's nearest checkpoints up to 16M, runbook tranche T1).
EXPECTED_CURVE = {
    "agenthash": ("u50", "u75", "u125", "u250", "u500", "u1000"),
    "ictx": ("1M", "2M", "4M", "8M", "16M", "32M", "64M", "128M", "160M"),
    "iw": ("1M", "4M", "16M", "64M", FINAL),
    "meta": ("1M", "4M", "16M", "64M", FINAL),
}
SAME_STEPS_TOLERANCE = 0.01     # a step target within 1% of final is the final checkpoint
# Panel E's main curve: the same first 10 arenas at every lag, 0 to 20 arenas
# learned since, so each point averages the same arenas (coordinator 12-09).
FIXED_ARENAS = 10
FIXED_LAGS = 20
# Plan §2.5's one-goal pass check, pre-registered.
ONE_GOAL_SUCCESS = 0.9
ONE_GOAL_PATH_RATIO = 1.5
ICTX_ARMS = ("auto", "main", "aided")
META_DECIDED = ("decided 12-10 (runbook §0.4): the main panels carry the test this "
                "rule picks")
META_CAPTION = ("The meta-learned agent in panels C to F is its better test on the test "
                "sets (plain steps or the best in-weights method), a choice that favours "
                "the meta-learned agent (decided 12-10).")
AFTER_FIND_MISSING = ("no runs yet: B25 reruns panel B's cloning sets with oracle labels "
                      "only after the agent's own first find (runbook §0.4 decision 3, 12-10)")

_GATE = re.compile(r"lifetime gate: arenas=([0-9]+)")


class IndexChanged(RuntimeError):
    """The index was rewritten while a View read it."""


# ---------------------------------------------------------------------------
# Reading the store
# ---------------------------------------------------------------------------

class View:
    """The test-set protocol runs, each tagged with its registry entry, the
    trainings' environment steps and caches of summaries and blockends. One
    ``View`` is one version of the index: its hash, the same before and after
    the loader's three reads (test sets, trainings, the pilot's tuning sets),
    goes in every sidecar; a rewrite in between raises ``IndexChanged``."""

    def __init__(self, pilots: bool = True):
        self.index_path = str(store.index_path())
        before = results.index_sha256()
        t = results.table()
        trainings = results.runs(kind="training")
        p = results.table(model="ictx", tuning=True) if pilots else None
        after = results.index_sha256()
        if after != before or t.attrs.get("index_sha256", before) != before:
            raise IndexChanged(f"{self.index_path} changed while it was read "
                               f"({before[:12]} to {after[:12]})")
        self.index_sha256 = before
        cols = list(results.ID_COLUMNS)
        runs = t.drop_duplicates("run_id")[cols].reset_index(drop=True)
        self.runs, self.unclassified = _tag(runs)
        one_training_each(zip(self.runs["training_id"], self.runs["key"], self.runs["seed"]))
        self.trainings = trainings.set_index("run_id")
        self.pilots = pd.DataFrame(columns=self.runs.columns)
        if p is not None:
            p = p.drop_duplicates("run_id")[cols].reset_index(drop=True)
            p, _ = _tag(p)
            self.pilots = p[(p["variant"] == "pilot")].reset_index(drop=True)
        self._summary: dict[str, dict] = {}
        self._blockend: dict[str, dict] = {}
        self._steps: dict[str, int | None] = {}

    def summary(self, run_id: str) -> dict:
        """The run's summary. ``results.table()`` checked every run it
        returned against the store (complete, validated, not superseded) when
        this View was built, so the read here skips a second check."""
        if run_id not in self._summary:
            self._summary[run_id] = results.summary(run_id, include_superseded=True)
        return self._summary[run_id]

    def blockend(self, run_id: str) -> dict:
        if run_id not in self._blockend:
            self._blockend[run_id] = results.blockend(run_id, include_superseded=True)
        return self._blockend[run_id]

    def recorded_steps(self, run_id: str) -> int | None:
        """The environment steps of the checkpoint a protocol run loaded, as
        its adapter recorded them (``adapter.json``,
        ``record.checkpoint_meta.cum_env_steps``), or None if it did not."""
        if run_id not in self._steps:
            v = None
            f = store.run_path(run_id) / "adapter.json"
            try:
                meta = (json.loads(f.read_text()).get("record") or {}).get(
                    "checkpoint_meta") or {}
                v = meta.get("cum_env_steps")
                v = int(v) if v is not None else None
            except (OSError, ValueError, AttributeError, TypeError):
                v = None
            self._steps[run_id] = v
        return self._steps[run_id]

    def entries(self) -> list[Entry]:
        return list(dict.fromkeys(self.runs["entry"]))

    def has(self, pred) -> bool:
        return any(pred(e) for e in self.entries())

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


def forgetting_curve(s: dict, K: int | None = None) -> np.ndarray:
    """Success on an arena against arenas learned since, over every arena
    that has that many later blocks: entry d is the mean of a[j + d][j] over
    j = 0 .. K - 1 - d (the supplement's version; K - d arenas behind entry
    d). ``K`` limits the matrix to its first K blocks."""
    a = s["a"]
    K = len(a) if K is None else K
    return np.array([np.mean([a[j + d][j] for j in range(K - d)]) for d in range(K)])


def forgetting_curve_fixed(s: dict) -> np.ndarray:
    """Panel E's curve: entry d is the mean of a[j + d][j] over the same
    first 10 arenas (j = 0 .. 9) at every d = 0 .. 20, so a change along the
    curve is not a change in which arenas are averaged."""
    a = s["a"]
    if len(a) < FIXED_ARENAS + FIXED_LAGS:
        raise ValueError(f"{s.get('run_id')}: {len(a)} blocks, the fixed curve needs "
                         f"{FIXED_ARENAS + FIXED_LAGS}")
    return np.array([np.mean([a[j + d][j] for j in range(FIXED_ARENAS)])
                     for d in range(FIXED_LAGS + 1)])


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


NO_RUNS = "no complete, validated, scored test-set runs"


def measure(view: View, entry: Entry, checkpoint: str | None, n: int | None,
            schedule, fn: Callable[[dict], Any], panel: str, missing: Missing,
            what: str | None = None, frame: pd.DataFrame | None = None
            ) -> tuple[Agg, list[str]] | None:
    """Aggregate ``fn`` of each run's summary over one cell's runs, or None
    (logged in ``missing``) when the cell has none."""
    what = what or f"{n}x{schedule}@{checkpoint}"
    df = view.cell(entry.key, checkpoint, n, schedule, frame)
    if df.empty:
        missing.add(panel, entry.label, what, NO_RUNS)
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
# Choices fixed by rule (plan §1, §2.5, §2.6), each with an override
# ---------------------------------------------------------------------------

@dataclass
class Choice:
    name: str
    value: Any
    computed: Any
    rule: str
    overridden: bool
    details: dict = field(default_factory=dict)
    status: str = "settled"
    caption: str = ""       # a line for the figure's caption notes, if the choice needs one

    def as_dict(self) -> dict:
        return {"value": self.value, "computed": self.computed, "rule": self.rule,
                "overridden": self.overridden, "status": self.status,
                "caption": self.caption, "details": self.details}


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
    method missing either schedule is left out and listed. Ties go to the
    method first in alphabetical order."""
    rule = ("best mean over the 100- and 200-episode schedules of final success at "
            "10 arenas (10-arena runs at final), behaviour-cloning methods, native "
            "pretraining, no xi; XdG, XdG + SI and multi-head excluded; ties "
            "alphabetical")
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
    neither is named for the main text. The user decided on 12-10 to keep
    this rule (``status``), which favours the meta-learned agent (the
    caption says so): the test with the better final success
    at 10 arenas averaged over 100 and 200 per arena, without xi (plan §1's
    measure for the best in-weights agent), from the first 10 blocks of its
    30-arena runs, else its 10-arena runs. With runs at only some of those
    schedules the mean runs over the schedules present (listed); with none at
    100 or 200, plain steps if it has runs, else the other test."""
    rule = ("of the meta-learned agent's tests (plain steps, the best in-weights "
            "method), the better mean over 100 and 200 per arena of final success at "
            "10 arenas, no xi; over the schedules present if one is missing")
    if override is not None and override not in CLONING_METHODS:
        raise ValueError(f"--meta-method {override!r} is not a behaviour-cloning method "
                         f"{CLONING_METHODS}")
    candidates = list(dict.fromkeys(["naive"] + ([best] if best else [])))
    present = [m for m in candidates
               if view.has(lambda e, m=m: e.family == "meta" and e.variant == m)]
    details, full, part = {}, {}, {}
    for m in candidates:
        e = Entry("meta", m, "noxi", "pre")
        got = {}
        for S in RULE_SCHEDULES:
            n, _src = ten_arena_cell(view, e, S)
            got[S] = _mean_acc(view, e.key, n, S, "meta", at=TRAIN_N)
        have = [S for S in RULE_SCHEDULES if got[S] is not None]
        d = {f"acc_{S}": (None if got[S] is None else got[S][0]) for S in RULE_SCHEDULES}
        d["schedules_missing"] = [S for S in RULE_SCHEDULES if got[S] is None]
        if have:
            d["score"] = float(np.mean([got[S][0] for S in have]))
            (full if len(have) == len(RULE_SCHEDULES) else part)[m] = d["score"]
        details[m] = d
    if full:
        computed, basis = max(sorted(full), key=lambda m: full[m]), "both schedules"
    elif part:
        computed = max(sorted(part), key=lambda m: part[m])
        basis = "partial: only the schedules present, listed per test"
    elif present:
        computed, basis = present[0], "no runs at 100 or 200 per arena: the first test with runs"
    else:
        computed, basis = None, "no meta-learned test-set runs"
    details["basis"] = basis
    value = override if override is not None else computed
    return Choice("meta_method", value, computed, rule, override is not None, details,
                  status=META_DECIDED, caption=META_CAPTION)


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


def one_goal(view: View, e: Entry) -> dict:
    """Plan §2.5's one-goal pass check for one in-context arm, from its
    final 30-arena runs (all schedules), else its final 10-arena runs:
    success at N = 1 (``success_vs_n[0]``, success on the first arena at the
    end of its own block) and the path ratio (path length over optimal
    length, blockend's ``path_len`` / ``optimal_len``) of the successful
    episodes there: each run's median ratio, aggregated as plan §2.6 says.
    The median, as the runbook's Agent-HaSH rows report it: the ratios are
    skewed by a few long successes, and Agent-HaSH's mean ratio here is
    above 1.5 while its median is near 1.4. Each run's mean ratio is kept as
    ``path_ratio_mean``. It passes with success >= 0.9 and median ratio <
    1.5."""
    df = view.runs[(view.runs["key"] == e.key) & (view.runs["checkpoint"] == FINAL)]
    out = {"key": e.key, "label": e.label, "runs": 0, "source": None,
           "success_n1": None, "success_n1_se": None, "path_ratio": None,
           "path_ratio_se": None, "path_ratio_mean": None, "path_ratio_mean_se": None,
           "path_ratio_median_pooled": None,
           "runs_with_success": 0, "pass": None, "per_schedule": {}, "run_ids": []}
    use = df[df["n_arenas"] == LONG_N]
    src = f"final {LONG_N}-arena runs, every schedule"
    if use.empty:
        use = df[df["n_arenas"] == TRAIN_N]
        src = f"final {TRAIN_N}-arena runs, every schedule"
    if use.empty:
        out["why"] = "no final 30- or 10-arena runs"
        return out
    use = use.sort_values(["seed", "protocol_seed", "run_id"])
    succ, ratio, ratio_mean, ratio_seeds, pooled = [], [], [], [], []
    for rid, seed in zip(use["run_id"], use["seed"].astype("int64")):
        succ.append(float(view.summary(rid)["success_vs_n"][0]))
        b = view.blockend(rid)
        hit = np.asarray(b["reached"][0, 0], dtype=bool)
        r = (np.asarray(b["path_len"][0, 0], dtype=float)[hit]
             / np.asarray(b["optimal_len"][0, 0], dtype=float)[hit])
        pooled += list(r)
        if len(r):
            ratio.append(float(np.median(r)))
            ratio_mean.append(float(np.mean(r)))
            ratio_seeds.append(int(seed))
    seeds = use["seed"].astype("int64").to_numpy()
    s = aggregate(np.array(succ), seeds, e.family)
    out.update(runs=len(use), source=src, success_n1=float(s.mean),
               success_n1_se=float(s.se), runs_with_success=len(ratio),
               run_ids=list(use["run_id"]))
    if ratio:
        r = aggregate(np.array(ratio), np.array(ratio_seeds), e.family)
        rm = aggregate(np.array(ratio_mean), np.array(ratio_seeds), e.family)
        out.update(path_ratio=float(r.mean), path_ratio_se=float(r.se),
                   path_ratio_mean=float(rm.mean), path_ratio_mean_se=float(rm.se),
                   path_ratio_median_pooled=float(np.median(pooled)))
    out["pass"] = bool(out["success_n1"] >= ONE_GOAL_SUCCESS and out["path_ratio"] is not None
                       and out["path_ratio"] < ONE_GOAL_PATH_RATIO)
    for sched, g in use.groupby("schedule"):
        i = [list(use["run_id"]).index(x) for x in g["run_id"]]
        a = aggregate(np.array(succ)[i], seeds[i], e.family)
        out["per_schedule"][str(sched)] = {"success_n1": float(a.mean), "runs": len(i)}
    return out


def ictx_arm(view: View, width: int | None, override: str | None = None) -> Choice:
    """Which in-context arm the main panels carry (plan §2.5's pre-registered
    rule): the main arm if every input arm of it passes the one-goal check,
    else the aided arm, labelled "given storage supervision"; the main arm
    then appears in S4 only. ``override``: auto (the rule), main or aided."""
    if override is not None and override not in ICTX_ARMS:
        raise ValueError(f"--ictx-arm must be one of {ICTX_ARMS}")
    rule = (f"main if each of its input arms passes the one-goal check (success at N = 1 "
            f">= {ONE_GOAL_SUCCESS} and median path ratio of successful episodes < "
            f"{ONE_GOAL_PATH_RATIO}, plan §2.5), else aided")
    checks = {}
    if width is not None:
        for arm in ("noxi", "xi"):
            checks[f"main, {arm}"] = one_goal(view, Entry("ictx", "main", arm, width=width))
        for arm in ("xi-aided", "grid-aided"):
            e = Entry("ictx", "aided", arm, width=width)
            if arm == "xi-aided" or view.has(lambda x, k=e.key: x.key == k):
                checks[f"aided, {arm}"] = one_goal(view, e)
    main = [c for k, c in checks.items() if k.startswith("main") and c["runs"]]
    aided = any(c["runs"] for k, c in checks.items() if k.startswith("aided"))
    main_pass = bool(main) and all(c["pass"] for c in main)
    if main_pass:
        computed, why = "main", "the main arm passes"
    elif aided:
        computed = "aided"
        why = ("the main arm fails the check" if main
               else "the main arm has no final runs to check")
    else:
        computed = "main"
        why = "the main arm fails or has no runs, and the aided arm has no final runs"
    value = computed if override in (None, "auto") else override
    if value == "aided":
        caption = ("The in-context agent in panels B to F is its aided arm, given storage "
                   f"supervision: {why} (plan §2.5, S4).")
    else:
        caption = (f"The in-context agent in panels B to F is its main arm: {why} "
                   "(plan §2.5, S4).")
    return Choice("ictx_arm", value, computed, rule, override not in (None, "auto"),
                  {"main_passes": main_pass, "why": why, "checks": checks},
                  caption=caption)


def labels_caption(view: View) -> str:
    """The caption line on the in-weights agents' oracle-label mode
    (runbook §0.4 decision 3, 12-10)."""
    after = view.has(lambda e: e.labels == AFTER_FIND)
    if not after:
        return ("The in-weights cloning agents got oracle labels from the first episode; "
                "the after-find reruns (runbook §0.4 decision 3, 12-10) have no runs yet "
                "and are listed as missing.")
    return ("Panel B draws both oracle-label modes (from the first episode, and after the "
            "agent's own first find); the rules and panels C to F read the first-episode "
            "runs.")


# ---------------------------------------------------------------------------
# Training N (panel D's ticks)
# ---------------------------------------------------------------------------

def curriculum_reached(training_id: str) -> tuple[int | None, str]:
    """The arena count a training's curriculum gate stood at when it ended:
    the last ``lifetime gate: arenas=N`` line of the training's ``log`` (the
    final link's log). A training whose config has no lifetime gate trained
    at the shared N. Returns (N or None, where it was read)."""
    log = store.run_path(training_id) / "log"
    last = None
    if log.exists():
        with open(log, errors="replace") as f:
            for line in f:
                m = _GATE.search(line)
                if m:
                    last = int(m.group(1))
    if last is not None:
        return last, f"last 'lifetime gate: arenas=' line of {log.resolve()}"
    try:
        cfg = results.manifest(training_id, include_superseded=True).get("config") or {}
    except (store.StoreError, OSError, ValueError):
        return None, f"no lifetime-gate line in {log} and no readable manifest"
    if "lifetime_gate" in cfg and not cfg.get("lifetime_gate"):
        return TRAIN_N, "its config has no lifetime gate: the shared training N"
    return None, f"no 'lifetime gate: arenas=' line in {log}"


def training_n(view: View, e: Entry) -> dict | None:
    """The N a model trained at, for panel D's tick: the shared 10, or the N
    its curriculum reached if lower (plan §4), the lowest over its training
    seeds. None for the in-weights agents, which have no training N."""
    if e.family == "iw":
        return None
    if e.family == "agenthash":
        return {"N": AGENTHASH_TRAIN_N, "per_training": {},
                "source": "Agent-HaSH trains with up to 10 goals, no curriculum gate (plan §1)"}
    tids = sorted({parent_training(e, t)
                   for t in view.runs.loc[view.runs["key"] == e.key, "training_id"]})
    per = {t: curriculum_reached(t) for t in tids}
    known = [n for n, _ in per.values() if n is not None]
    return {"N": min([TRAIN_N] + known) if known else None,
            "per_training": {t: {"reached": n, "source": src} for t, (n, src) in per.items()},
            "source": ("the shared N of 10, or the lowest N its trainings' curricula "
                       "reached" if known else "unknown: no training records it")}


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
            "variant": e.variant, "labels": e.labels_text,
            "pretraining": e.pretraining, "arm": e.arm, "color": e.color,
            "marker": e.marker, "fill": e.fill, "linestyle": str(e.linestyle)}


def _present(view: View, pred) -> list[Entry]:
    return [e for e in view.entries() if pred(e)]


def _has_meta(view: View) -> bool:
    return view.has(lambda e: e.family == "meta")


def panel_b_entries(view: View, best: str | None, width: int | None,
                    ictx: str = "main") -> list[Entry]:
    """Every model panel B shows, expected or present: each in-weights method
    with native pretraining (cloning and PPO), the meta-learned agent's
    tests (once it has runs), the in-context agent's aided and PPO arms and,
    unless the aided arm has taken its place (``ictx``), its main arm, and
    Agent-HaSH."""
    want = [Entry("iw", m, a, "pre") for m in IW_METHODS for a in ("noxi", "xi")]
    want += [Entry("iw", m, a, "pre", labels=AFTER_FIND)
             for m in CLONING_METHODS for a in ("noxi", "xi")]
    if _has_meta(view):
        want += [Entry("meta", m, a, "pre")
                 for m in dict.fromkeys(["naive"] + ([best] if best else []))
                 for a in ("noxi", "xi")]
    variants = ("aided", "ppo") + (("main",) if ictx == "main" else ())
    if width is not None:
        if ictx == "main":
            want += [Entry("ictx", "main", a, width=width) for a in ("noxi", "xi")]
        want += [Entry("ictx", "aided", "xi-aided", width=width)]
        want += [Entry("ictx", "ppo", a, width=width) for a in ("noxi", "xi")]
    want += [Entry("agenthash", "", "noxi")]
    extra = _present(view, lambda e: (
        (e.family == "iw" and e.pretraining == "pre") or e.family == "meta"
        or (e.family == "ictx" and e.variant in variants and e.width == width)))
    return list(dict.fromkeys(want + extra))


def main_entries(view: View, best: str | None, meta: str | None,
                 width: int | None, ictx: str = "main") -> list[Entry]:
    """The models of panels C to F: the best in-weights agent, the
    meta-learned agent and the in-context agent (the aided arm in its place
    if ``ictx`` is aided), without and with xi (and the grid-code arm once it
    exists), and Agent-HaSH."""
    out = []
    for fam, variant in (("iw", best), ("meta", meta)):
        if variant is None:
            continue
        arms = ["noxi", "xi"] + (["grid"] if view.has(
            lambda e: e.family == fam and e.variant == variant and e.arm == "grid") else [])
        out += [Entry(fam, variant, a, "pre") for a in arms]
    if width is not None:
        if ictx == "aided":
            arms = ["xi-aided"] + (["grid-aided"] if view.has(
                lambda e: e.family == "ictx" and e.arm == "grid-aided") else [])
            out += [Entry("ictx", "aided", a, width=width) for a in arms]
        else:
            arms = ["noxi", "xi"] + (["grid"] if view.has(
                lambda e: e.family == "ictx" and e.variant == "main" and e.arm == "grid")
                else [])
            out += [Entry("ictx", "main", a, width=width) for a in arms]
    out.append(Entry("agenthash", "", "noxi"))
    return out


def _main_missing(best: str | None, meta: str | None, width: int | None,
                  panel: str, missing: Missing) -> None:
    if best is None:
        missing.add(panel, "best in-weights agent", "rule", "no eligible method has runs "
                    "at both 10x100 and 10x200")
    if meta is None:
        missing.add(panel, "meta-learned in-weights agent", "every cell",
                    "no test-set runs (T3)")
    if width is None:
        missing.add(panel, "in-context agent", "every cell", "no main-arm test-set runs")


def panel_b(view: View, schedule, best: str | None, meta: str | None, width: int | None,
            n: int = TRAIN_N, ictx: str = "main") -> Panel:
    """P against ACC at ``n`` arenas (10, or 30 for the supplement's
    version), one point per model and arm, at the final checkpoint."""
    name = "B" if n == TRAIN_N else f"B{n}"
    missing, rows, used = Missing(), [], []
    # At 30 arenas only the models of panels D and E have runs (plan §2.6).
    entries = (panel_b_entries(view, best, width, ictx) if n == TRAIN_N
               else main_entries(view, best, meta, width, ictx))
    if not _has_meta(view):
        missing.add(name, "meta-learned in-weights agent", "every cell",
                    "no test-set runs (T3)")
    for e in entries:
        if n == TRAIN_N:
            cell_n, src = ten_arena_cell(view, e, schedule)
        else:
            cell_n, src = n, f"{n}x{schedule}@{FINAL}"
        if e.labels == AFTER_FIND and not view.has(lambda x, k=e.key: x.key == k):
            missing.add(name, e.label, f"{n} arenas at {schedule} per arena", AFTER_FIND_MISSING)
            continue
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
                     "best_iw": (e.family == "iw" and e.variant == best and e.pretraining == "pre"
                                 and e.labels == FIRST_EPISODE),
                     "given_arena_id": e.given_arena_id})
    return Panel(name, pd.DataFrame(rows), sorted(set(used)), missing.items)


def panel_c(view: View, best, meta, width, ictx: str = "main") -> Panel:
    """Final success at 10 arenas against episodes per arena."""
    missing, rows, used = Missing(), [], []
    _main_missing(best, meta, width, "C", missing)
    for e in main_entries(view, best, meta, width, ictx):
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


def _curve_panel(view, name, schedule, best, meta, width, fn, xname, ictx,
                 behind: Callable[[int, int], int] | None = None) -> Panel:
    """One curve per main model from its final 30-arena runs. ``behind(K,
    position)``, if given, is the number of arenas behind each point."""
    missing, rows, used = Missing(), [], []
    _main_missing(best, meta, width, name, missing)
    for e in main_entries(view, best, meta, width, ictx):
        got = measure(view, e, FINAL, LONG_N, schedule, fn, name, missing)
        if got is None:
            continue
        agg, rids = got
        used += rids
        for i, (m, s) in enumerate(zip(agg.mean, agg.se)):
            row = {**_style(e), xname: i + (1 if xname == "N" else 0),
                   "schedule": schedule, "success": float(m), "success_se": float(s),
                   "n": agg.n, "n_unit": agg.unit, "n_runs": agg.n_runs}
            if behind is not None:
                row["arenas_behind"] = behind(LONG_N, i)
            rows.append(row)
    return Panel(name, pd.DataFrame(rows), sorted(set(used)), missing.items)


def panel_d(view: View, schedule, best, meta, width, ictx: str = "main") -> Panel:
    """Success against N, 1 to 30, from the 30-arena runs' success_vs_n,
    with each model's training N (``extra["training_n"]``): a tick on its
    own line, none for the in-weights agents."""
    p = _curve_panel(view, "D", schedule, best, meta, width,
                     lambda s: s["success_vs_n"], "N", ictx)
    missing = Missing(p.missing)
    ticks = {}
    drawn = set(p.rows["key"]) if len(p.rows) else set()
    for e in main_entries(view, best, meta, width, ictx):
        if e.key not in drawn:
            continue
        t = training_n(view, e)
        if t is None:
            continue
        ticks[e.key] = t
        if t["N"] is None:
            missing.add("D", e.label, "training N tick", t["source"])
    p.missing = missing.items
    p.extra["training_n"] = ticks
    return p


def panel_e(view: View, schedule, best, meta, width, ictx: str = "main") -> Panel:
    """The forgetting curve over the same first 10 arenas at 0 to 20 arenas
    learned since (``forgetting_curve_fixed``), from the 30-arena runs, and
    in the inset the in-context agent's two one-variable tests (plan §2.6):
    long stays at its training N (the first 10 blocks of its 30-arena runs
    at ``schedule``) and more arenas at training-like stays (its training
    structure run out to 30 arenas, 30xk10pass). The same k10pass runs at
    N = 10, the training condition, are the reference both are read
    against."""
    p = _curve_panel(view, "E", schedule, best, meta, width, forgetting_curve_fixed,
                     "since", ictx, behind=lambda K, d: FIXED_ARENAS)
    missing, rows, used = Missing(p.missing), [], list(p.run_ids)
    if width is None:
        missing.add("E inset", "in-context agent", "every cell", "no main-arm runs")
    for e in main_entries(view, best, meta, width, ictx):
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
    p.extra["max_since"] = FIXED_LAGS
    p.extra["arenas"] = f"the first {FIXED_ARENAS} arenas at every point"
    return p


def panel_e_all(view: View, schedule, best, meta, width, ictx: str = "main") -> Panel:
    """The supplement's forgetting curve: every arena that has d later
    blocks at each d (``forgetting_curve``), so the arenas behind a point
    (``arenas_behind``, 30 - d) shrink and change along the curve."""
    p = _curve_panel(view, "E_all", schedule, best, meta, width, forgetting_curve,
                     "since", ictx, behind=lambda K, d: K - d)
    p.extra["max_since"] = LONG_N - 1
    p.extra["arenas"] = "every arena with d later blocks: 30 - d arenas at d"
    return p


def _first_blocks(s: dict, K: int = TRAIN_N) -> dict:
    return {"a": [row[:K] for row in s["a"][:K]], "run_id": s.get("run_id")}


def panel_fading(view: View, best, meta, width, ictx: str = "main") -> Panel:
    """S5's fading against overwriting (plan §5): success on an arena
    against arenas learned since, one curve per schedule (10, 50, 100, 200),
    within 10 arenas (the 10- and 50-episode runs go to 10 arenas): the
    10-arena runs, or at 100 and 200 the first 10 blocks of the 30-arena runs
    where those exist (panels B and C's source). Every model and arm with
    runs; the main models are listed as missing where a schedule has none."""
    missing, rows, used = Missing(), [], []
    main = main_entries(view, best, meta, width, ictx)
    entries = list(dict.fromkeys(main + [
        e for e in view.entries()
        if (e.family == "iw" and e.pretraining == "pre") or e.family == "meta"
        or (e.family == "ictx" and e.variant in ("main", "aided", "ppo")
            and e.width == width)]))
    for e in entries:
        absent = []
        for S in SCHEDULES:
            if S in RULE_SCHEDULES:
                n, src = ten_arena_cell(view, e, S)
            else:
                n, src = TRAIN_N, f"{TRAIN_N}x{S}@{FINAL}"
            got = measure(view, e, FINAL, n, S,
                          lambda s: forgetting_curve(_first_blocks(s)), "S5 fading",
                          Missing())
            if got is None:
                absent.append(S)
                continue
            agg, rids = got
            used += rids
            gap = seed_gaps(view.cell(e.key, FINAL, n, S), e.family)
            for d, (m, se) in enumerate(zip(agg.mean, agg.se)):
                rows.append({**_style(e), "schedule": S, "since": d, "source": src,
                             "arenas_behind": TRAIN_N - d, "success": float(m),
                             "success_se": float(se), "n": agg.n, "n_unit": agg.unit,
                             "n_runs": agg.n_runs, "gaps": gap or "",
                             "main_model": e in main})
        if absent and (e in main or len(absent) < len(SCHEDULES)):
            missing.add("S5 fading", e.label, "schedules "
                        + ", ".join(map(str, absent)), NO_RUNS)
    return Panel("S5_fading", pd.DataFrame(rows), sorted(set(used)), missing.items,
                 {"main_keys": [e.key for e in main]})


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


def point_steps(view: View, e: Entry, df: pd.DataFrame, label: str
                ) -> tuple[float | None, str]:
    """A checkpoint's environment steps for a cell's runs: per training, the
    steps its runs' adapters recorded for the checkpoint they loaded (the
    median, should they differ), else ``checkpoint_steps`` from the label;
    the mean over trainings. Returns (steps or None, how)."""
    per, how = [], set()
    for tid, g in df.groupby("training_id"):
        rec = [x for x in (view.recorded_steps(r) for r in g["run_id"]) if x is not None]
        if rec:
            per.append(float(np.median(rec)))
            how.add("recorded")
            continue
        s = checkpoint_steps(view, e, tid, label)
        if s is None:
            return None, "unknown"
        per.append(float(s))
        how.add("label")
    if not per:
        return None, "unknown"
    return float(np.mean(per)), "+".join(sorted(how))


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


def panel_f(view: View, schedule, best, meta, width, ictx: str = "main") -> Panel:
    """Final success at 10 arenas, default schedule, against training
    environment steps, one point per checkpoint. Step-target checkpoints
    come from the 10-arena runs; the final checkpoint from the same runs as
    panels B and C (``ten_arena_cell``). A step target within 1% of final's
    steps is the final checkpoint again (Agent-HaSH's u1000, the 160M
    target): final is drawn and the step target is listed in
    ``extra["same_point"]``."""
    missing, rows, used, same = Missing(), [], [], []
    _main_missing(best, meta, width, "F", missing)
    for e in main_entries(view, best, meta, width, ictx):
        df = view.cell(e.key, None, TRAIN_N, schedule)
        targets = sorted(set(df["checkpoint"]) - {FINAL}, key=str)
        points = []
        for label in targets:
            sub = df[df["checkpoint"] == label]
            steps, how = point_steps(view, e, sub, label)
            if steps is None:
                missing.add("F", e.label, f"{TRAIN_N}x{schedule}@{label}",
                            "environment steps unknown for this checkpoint label")
                continue
            agg, rids = measure(view, e, label, TRAIN_N, schedule, lambda s: s["ACC"], "F",
                                Missing())   # gaps logged below, once per point
            gap = seed_gaps(sub, e.family)
            if gap:
                missing.add("F", e.label, f"{TRAIN_N}x{schedule}@{label}", f"incomplete: {gap}")
            points.append({"label": label, "steps": steps, "how": how, "agg": agg,
                           "rids": rids, "source": f"{TRAIN_N}x{schedule}@{label}"})
        n, src = ten_arena_cell(view, e, schedule)
        fdf = view.cell(e.key, FINAL, n, schedule)
        final = None
        if fdf.empty:
            missing.add("F", e.label, f"final ({src})", NO_RUNS)
        else:
            steps, how = point_steps(view, e, fdf, FINAL)
            if steps is None:
                missing.add("F", e.label, f"final ({src})",
                            "environment steps unknown for the final checkpoint")
            else:
                agg, rids = measure(view, e, FINAL, n, schedule,
                                    lambda s: at_n(s, TRAIN_N)["ACC"], "F", Missing())
                gap = seed_gaps(fdf, e.family)
                if gap:
                    missing.add("F", e.label, f"final ({src})", f"incomplete: {gap}")
                final = {"label": FINAL, "steps": steps, "how": how, "agg": agg,
                         "rids": rids, "source": src}
                points.append(final)
        for want in EXPECTED_CURVE[e.family]:
            if want not in targets and not (want == FINAL and final is not None):
                missing.add("F", e.label, f"{TRAIN_N}x{schedule}@{want}", NO_RUNS)
        for p in points:
            if (final is not None and p is not final
                    and abs(p["steps"] - final["steps"]) <= SAME_STEPS_TOLERANCE * final["steps"]):
                same.append({"key": e.key, "label": e.label, "checkpoint": p["label"],
                             "env_steps": p["steps"], "ACC": float(p["agg"].mean),
                             "n_runs": p["agg"].n_runs, "drawn_instead": FINAL,
                             "final_env_steps": final["steps"], "source": p["source"]})
                continue
            used += p["rids"]
            rows.append({**_style(e), "checkpoint": p["label"], "env_steps": p["steps"],
                         "steps_from": p["how"], "source": p["source"],
                         "schedule": schedule, "ACC": float(p["agg"].mean),
                         "ACC_se": float(p["agg"].se), "n": p["agg"].n,
                         "n_unit": p["agg"].unit, "n_runs": p["agg"].n_runs})
    rows_df = pd.DataFrame(rows)
    if len(rows_df):
        rows_df = rows_df.sort_values(["key", "env_steps"]).reset_index(drop=True)
    budget, how = agenthash_budget(view)
    return Panel("F", rows_df, sorted(set(used)), missing.items,
                 {"agenthash_steps": budget, "agenthash_steps_source": how,
                  "cap_steps": CAP_FACTOR * budget, "same_point": same})
