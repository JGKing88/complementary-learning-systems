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
always leaves it out. Since a
complete run can become superseded after the index was written, ``table``
checks each run it returns against its parent's manifest and raises
StaleIndex when the index missed one.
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
    since it was written, or a column it lacks); rebuild it with `pm index`."""


def runs(nonpaper: bool = False, include_superseded: bool = False, **filters):
    """The index as a DataFrame, filtered by column: a value, or a list of values.

    ``runs(model="iw", arm=["noxi", "xi"], valid=True)``. Integer columns
    are nullable integers, flags nullable booleans, the rest strings (the
    schedule too, since it may be "k10pass"). Smoke and regression runs are
    dropped unless ``nonpaper``; with it they are kept whatever their final
    flag, like every other run (``runs`` filters only on what it is given).
    Superseded runs are dropped unless ``include_superseded``.
    """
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
    if not include_superseded:
        df = df[df["superseded"].isna()]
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
    df.attrs["index_sha256"] = index_sha256()
    return df.reset_index(drop=True)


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


def table(model=None, arm=None, schedule=None, n=None, nonpaper: bool = False,
          tuning: bool = False, **filters):
    """Tidy rows for a figure: one row per run, metric and position.

    Only complete, validated, not superseded protocol runs with a summary
    (StaleIndex if a run the index counts is superseded since; rebuild it
    with `pm index`), and only test-set runs (final True, no grid point): a
    tuning run is in the table only with
    ``tuning=True``, which drops that filter. With ``nonpaper``, complete,
    validated, scored smoke and regression runs of that shape too, whatever
    their final flag and grid point (B6 plans the Fig 3 regression as a
    regression run); the test-set filter is for paper runs only. Scalars
    (P, ACC, forgetting, spl_own, spl_final) have position NA;
    ``success_by_arrival`` has position j = 1..K (arrival order) and
    ``success_vs_n`` position N = 1..K. ``n`` is the arena count. Other
    keyword filters go to ``runs``.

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
    kinds = ["protocol", *store.NONPAPER_KINDS] if nonpaper else "protocol"
    sel = {"kind": kinds, "status": "complete", "valid": True,
           "has_summary": True, **filters}
    for col, v in (("model", model), ("arm", arm), ("schedule", schedule),
                   ("n_arenas", n)):
        if v is not None:
            sel[col] = v
    idx = runs(nonpaper=nonpaper, **sel)
    index_sha = idx.attrs.get("index_sha256")
    if not tuning:
        nonpaper_run = idx["kind"].isin(store.NONPAPER_KINDS).fillna(False).astype(bool)
        test_set = (idx["final"].fillna(False).astype(bool)
                    & idx["grid"].isna())
        idx = idx[nonpaper_run | test_set].reset_index(drop=True)
    parents: dict = {}
    late = [f"{rid}: {why}" for rid in idx["run_id"]
            if (why := store.superseded_reason(store.read_manifest(rid), parents))]
    if late:
        raise StaleIndex(f"{len(late)} run(s) the index counts were superseded after it "
                         "was written; rebuild it with `pm index`: " + "; ".join(late))
    rows = []
    for rec in idx.to_dict("records"):
        s = summary(rec["run_id"], include_superseded=True)      # checked above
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
