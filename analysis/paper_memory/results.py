"""The loader: the one way figures read the results store (runbook §6).

    from analysis.paper_memory import results
    results.runs(model="iw", arm="xi", status="complete")
    results.table(model="ictx", schedule=100, n=30)

``runs`` reads ``index/runs.csv`` (rebuild it with ``pm index``); ``blockend``,
``per_update`` and ``summary`` read one run; ``table`` gives tidy rows of the
scores of every complete, validated, scored protocol run that matches. A
figure's sidecar records ``index_sha256()`` and the run ids it used.

Smoke and regression runs are never paper results: ``runs`` and ``table``
drop them unless called with ``nonpaper=True`` (and the index holds them only
if ``pm index --nonpaper`` wrote it). With ``nonpaper=True`` they come back
whatever their final flag and grid point: ``table``'s test-set-only filter is
for paper runs, and B6 plans the Fig 3 regression as a regression run.

A superseded run (its parent retired the checkpoint it read; the index's
``superseded`` column holds why) is never counted: ``runs`` drops it unless
called with ``include_superseded=True``, ``blockend``, ``per_update`` and
``summary`` refuse it (store.Superseded) unless called so, and ``table``
always leaves it out.

The index can fall behind the store. ``runs`` reads the manifest of each
row that matches its filters and checks the ``superseded`` column against
the parent's manifest now (``store.superseded_reason``). For a row the
index says is complete it also checks the status, the validation verdict
and whether the run has a summary, so neither ``runs`` nor ``table``
returns a run that is no longer complete. Either raises StaleIndex, naming
`pm index` and every run that differs, before it loads anything, so a
figure fails at its first call and never silently loses or gains a run.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np

from . import store

INT_COLUMNS = store.INDEX_INT_COLUMNS
BOOL_COLUMNS = store.INDEX_BOOL_COLUMNS
SCALARS = ("P", "ACC", "forgetting", "spl_own", "spl_final")
VECTORS = ("success_by_arrival", "success_vs_n")
ID_COLUMNS = ("run_id", "thread", "model", "method", "arm", "seed", "stream",
              "protocol_seed", "schedule", "n_arenas", "checkpoint", "training_id",
              "grid", "final")


def index_sha256() -> str:
    return hashlib.sha256(store.index_path().read_bytes()).hexdigest()


class StaleIndex(store.StoreError):
    """The index says something the store no longer does (a run superseded
    since it was written or no longer superseded, a run it says is complete
    whose status, validation verdict or summary has changed since, or a
    column it lacks); rebuild it with `pm index`."""


def _stale(problems: list[str]) -> StaleIndex:
    return StaleIndex(f"the index differs from the store for {len(problems)} run(s); "
                      "rebuild it with `pm index`: " + "; ".join(problems))


VERDICT_OF_VALID = {True: "valid", False: "invalid"}


def _complete_problem(rid: str, m: dict, valid, has_summary) -> str | None:
    """How a run the index says is complete differs from its manifest ``m``
    now, else None. ``valid`` and ``has_summary`` are the index's columns.
    The status and the verdict come from ``m``; the summary costs one stat."""
    import pandas as pd

    if m.get("status") != "complete":
        return f"{rid}: the index counts it complete, and it is {m.get('status')} now"
    was = None if pd.isna(valid) else VERDICT_OF_VALID[bool(valid)]
    verdict = (m.get("validation") or {}).get("verdict")
    if verdict != was:
        return (f"{rid}: the index says its validation verdict is {was}, and it is "
                f"{verdict} now")
    had = False if pd.isna(has_summary) else bool(has_summary)
    has = (store.run_path(rid) / store.SUMMARY).exists()
    if had != has:
        return (f"{rid}: the index says it has {'a' if had else 'no'} {store.SUMMARY}, "
                f"and it has {'one' if has else 'none'} now")
    return None


def _check_superseded(df) -> dict[str, dict]:
    """Read the manifest of each row of ``df`` (but rows the index wrote as
    unreadable) and compare its ``superseded`` column with the store now.
    For a row the index says is complete, also compare its status, its
    validation verdict (``valid``) and ``has_summary`` (``_complete_problem``;
    no second read of the manifest, and one stat for the summary). Other
    statuses are not checked again. Returns the manifests by run id;
    StaleIndex naming every row that differs or whose manifest cannot be
    read now."""
    import pandas as pd

    parents: dict = {}
    manifests, problems = {}, []
    for rid, was, status, valid, has_summary in zip(
            df["run_id"], df["superseded"], df["status"], df["valid"],
            df["has_summary"]):
        if status == "unreadable":
            continue
        try:
            m = store.read_manifest(rid)
        except (store.StoreError, OSError, ValueError) as exc:
            problems.append(f"{rid}: its manifest cannot be read now ({exc})")
            continue
        manifests[rid] = m
        why = store.superseded_reason(m, parents)
        was = None if pd.isna(was) else was
        if why is not None and was is None:
            problems.append(f"{rid}: {why}, after the index was written")
        elif why is None and was is not None:
            problems.append(f"{rid}: the index says it is superseded ({was}), and it is "
                            f"no longer (it is {m.get('status')} now)")
        elif status == "complete":
            problem = _complete_problem(rid, m, valid, has_summary)
            if problem is not None:
                problems.append(problem)
    if problems:
        raise _stale(problems)
    return manifests


def runs(nonpaper: bool = False, include_superseded: bool = False, **filters):
    """The index as a DataFrame, filtered by column: a value, or a list of values.

    ``runs(model="iw", arm=["noxi", "xi"], valid=True)``. Integer columns
    are nullable integers, flags nullable booleans, the rest strings (the
    schedule too, since it may be "k10pass"). Smoke and regression runs are
    dropped unless ``nonpaper``; with it they are kept whatever their final
    flag, like every other run (``runs`` filters only on what it is given).
    Superseded runs are dropped unless ``include_superseded``. Each row that
    matches the filters is checked against the store first
    (``_check_superseded``): StaleIndex if the index missed a supersession,
    marks a run that is no longer superseded, or says a run is complete
    whose status, validation verdict or summary has changed since.

    That check reads the manifest of every row that matches the filters
    (and, for a protocol run, its parent's, once per parent). The
    coordinator measured 4.6 ms per manifest on the pool (round 13), so an
    unfiltered ``runs()`` over 3,000 runs takes about 14 s: filter on what
    you need.
    """
    return _runs(nonpaper, include_superseded, filters)[0]


def _runs(nonpaper: bool, include_superseded: bool, filters: dict, keep=None):
    """``runs`` and the manifests it read, by run id. ``keep``, if given,
    takes the filtered index and returns the rows to keep, before any
    manifest is read (``table``'s test-set filter)."""
    import pandas as pd

    path = store.index_path()
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist; run `pm index`")
    dtypes = {c: "string" for c in store.INDEX_COLUMNS}
    dtypes.update({c: "Int64" for c in INT_COLUMNS})
    dtypes.update({c: "boolean" for c in BOOL_COLUMNS})
    df = pd.read_csv(path, dtype=dtypes, keep_default_na=True)
    missing = [c for c in store.INDEX_COLUMNS if c not in df.columns]
    if missing:
        raise StaleIndex(f"{path} lacks the columns {missing} (an older store wrote "
                         "it); rebuild it with `pm index`")
    if not nonpaper:
        df = df[~df["kind"].isin(store.NONPAPER_KINDS).fillna(False).astype(bool)]
    unknown = set(filters) - set(df.columns)
    if unknown:
        raise KeyError(f"no index columns {sorted(unknown)}")
    for col, want in filters.items():
        values = want if isinstance(want, (list, tuple, set)) else [want]
        if col in INT_COLUMNS:
            values = [int(v) for v in values]
        elif col in BOOL_COLUMNS:
            values = [bool(v) for v in values]
        else:
            values = [str(v) for v in values]
        df = df[df[col].isin(values).fillna(False).astype(bool)]
    if keep is not None:
        df = keep(df)
    manifests = _check_superseded(df)
    if not include_superseded:
        df = df[df["superseded"].isna()]
    df.attrs["index_sha256"] = index_sha256()
    return df.reset_index(drop=True), manifests


def _not_superseded(run_id: str, include_superseded: bool) -> None:
    if include_superseded:
        return
    why = store.superseded_reason(store.read_manifest(run_id))
    if why is not None:
        raise store.Superseded(f"{run_id} is superseded ({why}); its results are not "
                               "counted (include_superseded=True reads them all the same)")


def blockend(run_id: str, include_superseded: bool = False) -> dict[str, np.ndarray]:
    """One run's blockend.npz; store.Superseded for a superseded run unless
    ``include_superseded``. So are ``per_update`` and ``summary``."""
    _not_superseded(run_id, include_superseded)
    return store.load_record(run_id, store.BLOCKEND)


def per_update(run_id: str, include_superseded: bool = False) -> dict[str, np.ndarray]:
    _not_superseded(run_id, include_superseded)
    return store.load_record(run_id, store.PER_UPDATE)


def summary(run_id: str, include_superseded: bool = False) -> dict:
    _not_superseded(run_id, include_superseded)
    return json.loads((store.run_path(run_id) / store.SUMMARY).read_text())


def _test_set_rows(df):
    """``table``'s test-set filter: a paper run is kept only if it is final
    with no grid point; a smoke or regression run whatever its flags."""
    nonpaper_run = df["kind"].isin(store.NONPAPER_KINDS).fillna(False).astype(bool)
    test_set = df["final"].fillna(False).astype(bool) & df["grid"].isna()
    return df[nonpaper_run | test_set]


# The columns table() selects on itself; a caller's filter on one would
# override the selection (round 14 item 8), so table() refuses it.
TABLE_SELECTS = ("kind", "status", "valid", "has_summary")


def table(model=None, arm=None, schedule=None, n=None, nonpaper: bool = False,
          tuning: bool = False, **filters):
    """Tidy rows for a figure: one row per run, metric and position.

    Only complete, validated, not superseded protocol runs with a summary
    (StaleIndex, before anything is loaded, if a run the index counts is
    superseded since, or is no longer complete, validated valid or with a
    summary; rebuild it with `pm index`), and only test-set runs (final
    True, no grid point): a
    tuning run is in the table only with
    ``tuning=True``, which drops that filter. With ``nonpaper``, complete,
    validated, scored smoke and regression runs of that shape too, whatever
    their final flag and grid point (B6 plans the Fig 3 regression as a
    regression run); the test-set filter is for paper runs only. Scalars
    (P, ACC, forgetting, spl_own, spl_final) have position NA;
    ``success_by_arrival`` has position j = 1..K (arrival order) and
    ``success_vs_n`` position N = 1..K. ``n`` is the arena count. Other
    keyword filters go to ``runs``, but not one on the columns table()
    selects on itself (TABLE_SELECTS: kind, status, valid, has_summary),
    which would override that selection: ValueError.

    Model naming. ``model`` is the model family: the first token of the run
    id's model part (``store.model_family``), one of the contract's models
    ``agenthash``, ``iw``, ``meta`` and ``ictx``. ``store.plan_run`` writes it
    into the manifest from the run id, and ``pm index`` copies it into the
    index. The rest of the model part (``ewc-pre`` in
    ``T2-iw-ewc-pre-noxi-s42``, ``gru2048`` in ``T4-ictx-gru2048-xi-s42``) is
    not a column: it stays in ``run_id`` and ``training_id``. ``method`` is the continual-learning
    method the launcher passed to ``plan_run`` (None where it gave none).
    So ``table(model="iw")`` has every iw run, and a figure that splits iw by
    method filters on ``method``.
    """
    import pandas as pd

    if not tuning and {"final", "grid"} & set(filters):
        raise ValueError("table() reads only test-set runs (final True, no grid "
                         "point); pass tuning=True to filter on final or grid")
    fixed = sorted(set(TABLE_SELECTS) & set(filters))
    if fixed:
        raise ValueError(f"table() takes no filter on {fixed}: it selects complete, "
                         "validated valid protocol runs with a summary itself (and smoke "
                         "and regression runs with nonpaper=True); runs() filters on "
                         "those columns")
    kinds = ["protocol", *store.NONPAPER_KINDS] if nonpaper else "protocol"
    sel = {"kind": kinds, "status": "complete", "valid": True,
           "has_summary": True, **filters}
    for col, v in (("model", model), ("arm", arm), ("schedule", schedule),
                   ("n_arenas", n)):
        if v is not None:
            sel[col] = v
    # The test-set filter goes before _runs reads any manifest, so
    # table(model="iw") does not read the iw tuning runs it would drop.
    idx = _runs(nonpaper, False, sel, keep=None if tuning else _test_set_rows)[0]
    index_sha = idx.attrs.get("index_sha256")
    # _runs has checked that each run is still complete, validated valid and
    # with a summary (every row it returns is complete in the index).
    rows = []
    for rec in idx.to_dict("records"):
        try:
            s = summary(rec["run_id"], include_superseded=True)  # checked above
        except FileNotFoundError as exc:                         # moved since the check
            raise _stale([f"{rec['run_id']}: {exc}"]) from None
        ident = {c: rec.get(c) for c in ID_COLUMNS}
        for metric in SCALARS:
            rows.append({**ident, "metric": metric, "position": pd.NA, "value": s[metric]})
        for metric in VECTORS:
            for i, v in enumerate(s[metric]):
                rows.append({**ident, "metric": metric, "position": i + 1, "value": v})
    out = pd.DataFrame(rows, columns=[*ID_COLUMNS, "metric", "position", "value"])
    out["position"] = out["position"].astype("Int64")
    out.attrs["index_sha256"] = index_sha
    return out
