"""The one scorer: summary.json from a protocol run's blockend.npz (runbook §6).

    scripts/pm score <run_id> | --all

Only this module writes summary.json. From ``reached[k, j, e]`` (block k,
arena j in arrival order with j <= k, block-end episode e):

    a[k, j]              mean over e of reached[k, j, e]
    P                    mean over j of a[j, j]          plasticity
    ACC                  mean over j of a[K-1, j]        final success
    forgetting           P - ACC
    s[k, j]              mean over e of reached * optimal_len / max(path_len, optimal_len)
    spl_by_block         s[k, j] for j <= k, None above the diagonal
    spl_own              mean over j of s[j, j]          pairs with P
    spl_final            mean over j of s[K-1, j]        pairs with ACC
    success_by_arrival   a[K-1, j] for each j
    success_vs_n         for N = k + 1, mean over j <= k of a[k, j]

An episode that reached the goal with optimal and path length both 0 (a start
inside the goal radius) counts 1 in SPL.

Every protocol-shaped run is scored, smoke and regression runs too: the
regression test compares scores. A superseded run (its parent retired the
checkpoint it read, ``store.superseded``) is not: ``score`` refuses it and
``--all`` lists it as left out.
"""
from __future__ import annotations

import sys
from typing import Any

import numpy as np

from . import store

SCORER_VERSION = 2          # 2: spl_final, spl_own and spl_by_block replace one SPL


def _lower(x: np.ndarray) -> list[list[float | None]]:
    K = x.shape[0]
    return [[float(x[k, j]) if j <= k else None for j in range(K)] for k in range(K)]


def scores(reached: np.ndarray, path_len: np.ndarray, optimal_len: np.ndarray) -> dict:
    """The summary's numbers from block-end arrays of shape [K, K, E].

    ValueError, naming the field and the first entry, if a length of an
    arrived arena (j <= k) is NaN or infinite.
    """
    reached = np.asarray(reached, dtype=bool)
    K = reached.shape[0]
    arrived = np.arange(K)[None, :] <= np.arange(K)[:, None]           # [k, j]
    for name, x in (("path_len", path_len), ("optimal_len", optimal_len)):
        bad = ~np.isfinite(np.asarray(x, dtype=np.float64)) & arrived[:, :, None]
        if bad.any():
            k, j, e = (int(i) for i in np.argwhere(bad)[0])
            raise ValueError(f"{name}[{k}, {j}, {e}] is {np.asarray(x)[k, j, e]}, and "
                             f"{int(bad.sum())} entries of {name} in all are not "
                             "finite; the scorer needs finite lengths")
    a = np.full((K, K), np.nan)
    a[arrived] = reached.mean(axis=-1, dtype=np.float64)[arrived]
    P = float(np.mean(np.diag(a)))
    ACC = float(np.mean(a[K - 1]))
    # Entries above the diagonal are fill values; mask them before dividing.
    m = np.broadcast_to(arrived[:, :, None], reached.shape)
    path = np.where(m, np.asarray(path_len, dtype=np.float64), 0.0)
    opt = np.where(m, np.asarray(optimal_len, dtype=np.float64), 0.0)
    denom = np.maximum(path, opt)
    ratio = np.ones_like(opt)
    np.divide(opt, denom, out=ratio, where=denom > 0)
    s = np.full((K, K), np.nan)
    s[arrived] = np.where(reached, ratio, 0.0).mean(axis=-1)[arrived]
    return {
        "n_arenas": int(K),
        "episodes": int(reached.shape[-1]),
        "P": P,
        "ACC": ACC,
        "forgetting": P - ACC,
        "spl_own": float(np.mean(np.diag(s))),
        "spl_final": float(np.mean(s[K - 1])),
        "success_by_arrival": [float(x) for x in a[K - 1]],
        "success_vs_n": [float(np.mean(a[k, :k + 1])) for k in range(K)],
        "a": _lower(a),
        "spl_by_block": _lower(s),
    }


def summarise(run_dir) -> dict:
    """The summary.json content for a run, without writing it."""
    rec = store.load_record(run_dir, store.BLOCKEND)
    out = scores(rec["reached"], rec["path_len"], rec["optimal_len"])
    m = store.read_manifest(run_dir)
    out.update({"run_id": m["run_id"], "scorer_version": SCORER_VERSION,
                "blockend_sha256": store.file_sha256(store.run_path(run_dir) / store.BLOCKEND)})
    return out


# A superseded run is not scored (``store.superseded``).
Superseded = store.Superseded


def score(run_id: str) -> dict:
    """Score a complete protocol-shaped run and write its summary.json; return
    it. A superseded run is refused (Superseded)."""
    d = store.run_path(run_id)
    m = store.read_manifest(d)
    if store.shape_of(m) != "protocol":
        raise store.StoreError(f"{m['run_id']} is a {store.shape_of(m)} run; only "
                               "protocol runs are scored")
    if m["status"] != "complete":
        raise store.StoreError(f"{m['run_id']} is {m['status']}; only complete runs are scored")
    sup = store.superseded(m)
    if sup is not None:
        raise Superseded(f"{m['run_id']} is superseded ({sup['reason']}); its results are "
                         "not counted, so it is not scored. Plan it again on the new "
                         f"attempt: `pm plan --rerun {m['run_id']} --reason TEXT`")
    problems = store.record_problems(store.BLOCKEND, store.load_record(d, store.BLOCKEND),
                                     **dict(store.record_dims(m), T=None))
    if problems:
        raise store.StoreError(f"{m['run_id']}: blockend.npz breaks its schema:\n  "
                               + "\n  ".join(problems))
    out = summarise(d)
    out["scored"] = store.now_iso()
    store.write_into_run(d, store.SUMMARY, lambda p: store.atomic_write_json(p, out))
    return out


def summary_problems(run_dir) -> list[str]:
    """How summary.json disagrees with a fresh score of blockend.npz; [] if not."""
    import json

    d = store.run_path(run_dir)
    have = json.loads((d / store.SUMMARY).read_text())
    want = summarise(d)
    problems = []
    for k, v in want.items():
        if not _equal(have.get(k), v):
            problems.append(f"{store.SUMMARY}: {k} is {have.get(k)!r}, a fresh score gives {v!r}")
    return problems


def _equal(x: Any, y: Any) -> bool:
    if isinstance(x, list) and isinstance(y, list):
        return len(x) == len(y) and all(_equal(a, b) for a, b in zip(x, y))
    if isinstance(x, float) and isinstance(y, float) and np.isnan(x) and np.isnan(y):
        return True
    return x == y


def _cmd_score(args) -> int:
    if args.all == bool(args.run_id):
        print("pm score: give a run id or --all", file=sys.stderr)
        return 2
    if args.all:
        todo = []
        for d in store.all_runs():
            try:
                m = store.read_manifest(d)
                shape = store.shape_of(m)
            except (store.StoreError, ValueError, KeyError):
                continue            # pm validate reports an unreadable manifest
            if shape == "protocol" and m.get("status") == "complete":
                todo.append(d.name)
    else:
        todo = [args.run_id]
    bad = left_out = 0
    for rid in todo:
        try:
            s = score(rid)
        except Superseded as exc:
            if not args.all:
                bad += 1
                print(f"FAILED   {rid}: {exc}", file=sys.stderr)
            else:
                left_out += 1
                print(f"left out {rid}: {exc}")
            continue
        except store.StoreError as exc:
            bad += 1
            print(f"FAILED   {rid}: {exc}", file=sys.stderr)
            continue
        print(f"scored   {rid}  P={s['P']:.3f} ACC={s['ACC']:.3f} "
              f"forgetting={s['forgetting']:.3f} spl_own={s['spl_own']:.3f} "
              f"spl_final={s['spl_final']:.3f}")
    print(f"{len(todo) - bad - left_out} scored, {bad} failed"
          + (f", {left_out} superseded and left out" if left_out else ""))
    return 1 if bad else 0


def register(subparsers) -> None:
    p = subparsers.add_parser("score", help="write summary.json from blockend.npz "
                              "(the one scorer)")
    p.add_argument("run_id", nargs="?")
    p.add_argument("--all", action="store_true")
    p.set_defaults(func=_cmd_score)
