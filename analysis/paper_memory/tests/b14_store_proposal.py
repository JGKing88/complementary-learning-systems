"""The store change the k10pass schedule needs (B14), for B4/B5 to apply.

A k10pass run (``protocol.run_k10pass``) writes per_update.npz with one row
per trial and every eval entry at its fill value, since the schedule has no
per-update evaluation (contract evaluation.k10pass). ``store.record_problems``
refuses that record today: it reads every eval entry of an arrived arena as a
result, so steps of -1 and NaN lengths fail its range checks. ``CHANGES`` is
the exact edit to store.py, as (old, new) text replacements: ``record_dims``
gives a k10pass run its trial count, its block sizes (``trials_per_new_arena
+ k`` in block k) and ``per_update_eval`` False, and ``record_problems``
then checks the block sizes and requires every eval entry at its fill value.
Nothing else changes for numbered schedules.

``install(monkeypatch)`` applies CHANGES to the source of the store module the
tests import and puts the two changed functions in its place, so the tests
run the change exactly as written here. When B4/B5 have applied it, this
module and the tests' xfail on the real store go (until then ``install``
is a no-op on a store that holds the change, and the xfail lapses).
"""
from __future__ import annotations

from pathlib import Path

from analysis.paper_memory import store

CHANGES: list[tuple[str, str]] = [
    ("""                    schedule: int | None = None) -> list[str]:
    \"\"\"Everything wrong with a record against its schema; [] if nothing.

    Checks names, dtypes and shapes, then that entries before an arena's
    arrival hold the fill value, that arrived entries are in range (steps
    within the cap, lengths finite and non-negative, cells non-negative), and
    for per_update that blocks run 0..K-1 in order, ``schedule`` updates each.
    \"\"\"""",
     """                    schedule: int | None = None, per_update_eval: bool = True,
                    block_sizes: list[int] | None = None) -> list[str]:
    \"\"\"Everything wrong with a record against its schema; [] if nothing.

    Checks names, dtypes and shapes, then that entries before an arena's
    arrival hold the fill value, that arrived entries are in range (steps
    within the cap, lengths finite and non-negative, cells non-negative), and
    for per_update that blocks run 0..K-1 in order, ``schedule`` updates each
    or ``block_sizes[k]`` in block k. A schedule with no per-update
    evaluation (``per_update_eval`` False: k10pass, one row per trial) holds
    every eval entry at its fill value.
    \"\"\""""),
    ("""            problems.append(f"{name}: every block must hold {schedule} updates")
        arrived = np.arange(K)[None, :] <= block[:, None]           # [t, j]
""",
     """            problems.append(f"{name}: every block must hold {schedule} updates")
        if block_sizes is not None and not np.array_equal(
                np.bincount(block, minlength=K), np.asarray(block_sizes)):
            problems.append(f"{name}: blocks must hold {list(block_sizes)} updates")
        arrived = np.arange(K)[None, :] <= block[:, None]           # [t, j]
        if not per_update_eval:
            arrived = np.zeros_like(arrived)                        # no eval entry arrives
"""),
    ("""    \"\"\"K, E, T, caps and schedule for a protocol run, from its manifest.\"\"\"
    ev = contract.load()["evaluation"]["protocol"]
    cfg = m.get("config") or {}
    sch = m.get("schedule")
    K = m.get("n_arenas")
    return {"K": K,
            "E": cfg.get("blockend_episodes", ev["blockend_episodes"]),
            "T": K * sch if isinstance(sch, int) and K else None,
            "store_cap": cfg.get("store_cap", ev["store_cap"]),
            "eval_cap": cfg.get("eval_cap", ev["eval_cap"]),
            "schedule": sch if isinstance(sch, int) else None}""",
     """    \"\"\"K, E, T, caps and schedule for a protocol run, from its manifest.

    The k10pass schedule (B14, ``protocol.run_k10pass``) has one per_update
    row per trial, ``trials_per_new_arena + k`` in block k, and no
    per-update evaluation.\"\"\"
    ev = contract.load()["evaluation"]["protocol"]
    cfg = m.get("config") or {}
    sch = m.get("schedule")
    K = m.get("n_arenas")
    n_new = cfg.get("trials_per_new_arena")
    sizes = ([int(n_new) + k for k in range(K)]
             if sch == "k10pass" and isinstance(n_new, int) and isinstance(K, int) else None)
    return {"K": K,
            "E": cfg.get("blockend_episodes", ev["blockend_episodes"]),
            "T": (K * sch if isinstance(sch, int) and K else
                  sum(sizes) if sizes is not None else None),
            "store_cap": cfg.get("store_cap", ev["store_cap"]),
            "eval_cap": cfg.get("eval_cap", ev["eval_cap"]),
            "schedule": sch if isinstance(sch, int) else None,
            "per_update_eval": sch != "k10pass",
            "block_sizes": sizes}"""),
]


def applied() -> bool:
    """Whether store.py already holds the change."""
    src = Path(store.__file__).read_text()
    return all(new in src for _, new in CHANGES)


def proposed_source() -> str:
    src = Path(store.__file__).read_text()
    for old, new in CHANGES:
        if src.count(old) != 1:
            raise AssertionError(f"store.py no longer holds the text this change edits:\n{old}")
        src = src.replace(old, new)
    return src


def install(monkeypatch) -> None:
    """Replace store.record_problems and store.record_dims with their
    versions under CHANGES (compiled from store.py's own source with the
    change applied, in the store module's namespace). A no-op once store.py
    holds the change, so the tests keep passing after B4/B5 apply it."""
    if applied():
        return
    ns = dict(vars(store))
    exec(compile(proposed_source(), store.__file__ + " (B14 proposal)", "exec"), ns)
    for name in ("record_problems", "record_dims"):
        monkeypatch.setattr(store, name, ns[name])
