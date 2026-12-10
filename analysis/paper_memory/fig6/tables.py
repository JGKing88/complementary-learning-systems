"""Part 1's supplement tables (plan §5, S4 and S5), as CSV and markdown.

- S4: the in-context agent's arms (main without and with xi, aided, and PPO
  once its finals exist) at every cell and checkpoint the store holds, and
  the width pilot on its tuning sets (marked as such: the pilot chose the
  width on tuning sets, never on test sets).
- S5 matrices: the per-arena success matrix a[k][j] (success on arena j,
  in arrival order, after block k) of every model and arm at its final
  checkpoint, aggregated as the figure's points are (plan §2.6).
- S5 selection: each in-weights and meta-learned method's configuration,
  read from its runs' manifests, where the selection is recorded.
- S5 second pretraining: the best in-weights method started from
  Agent-HaSH's controller (``ahc``) beside the same method from its native
  pretraining, at the cells the ``ahc`` runs hold.
- S4 one-goal check: plan §2.5's check for each in-context arm, as the
  ``ictx_arm`` choice computed it.

The matrices are the scorer's ``a`` from each run's summary.json (pm score
computes it from blockend.npz), so no record is rescored here.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from .. import results
from .data import (FINAL, NO_RUNS, TRAIN_N, Choice, Missing, View, aggregate, at_n,
                   point_steps, seed_gaps)
from .registry import Entry

SCALARS = ("P", "ACC", "forgetting", "spl_own", "spl_final")
ICTX_VARIANTS = ("main", "aided", "ppo")


def _fmt(v) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return ""
    if isinstance(v, (float, np.floating)):
        return f"{v:.3f}"
    return str(v)


def md_table(df: pd.DataFrame) -> str:
    """A GitHub markdown table of ``df`` (no tabulate dependency)."""
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |",
             "|" + "|".join("---" for _ in cols) + "|"]
    for rec in df.itertuples(index=False):
        lines.append("| " + " | ".join(_fmt(v) for v in rec) + " |")
    return "\n".join(lines)


def write(df: pd.DataFrame, out: Path, stem: str, title: str, notes: list[str]) -> list[Path]:
    """``stem``.csv and ``stem``.md in ``out``; the markdown leads with the
    title and notes."""
    csv = out / f"{stem}.csv"
    md = out / f"{stem}.md"
    df.to_csv(csv, index=False)
    body = [f"# {title}", ""] + [f"- {n}" for n in notes] + ["", md_table(df), ""]
    md.write_text("\n".join(body))
    return [csv, md]


def _cells(df: pd.DataFrame) -> list[tuple[str, int, str]]:
    keys = df[["checkpoint", "n_arenas", "schedule"]].drop_duplicates()
    return [(c, int(n), str(s)) for c, n, s in keys.itertuples(index=False)]


def _cell_rows(view: View, e: Entry, frame: pd.DataFrame, panel: str,
               missing: Missing) -> tuple[list[dict], list[str]]:
    rows, used = [], []
    sub = frame[frame["key"] == e.key]
    for ck, n, sched in _cells(sub):
        df = view.cell(e.key, ck, n, sched, frame)
        seeds = df["seed"].astype("int64").to_numpy()
        steps, how = point_steps(view, e, df, ck)
        rec = {"model": e.label, "key": e.key, "checkpoint": ck, "env_steps": steps,
               "steps_from": how, "n_arenas": n, "schedule": sched}
        sums = [view.summary(r) for r in df["run_id"]]
        unit = aggregate(np.zeros(len(sums)), seeds, e.family)
        for k in SCALARS:
            agg = aggregate(np.array([s[k] for s in sums]), seeds, e.family)
            rec[k], rec[f"{k}_se"] = float(agg.mean), float(agg.se)
        if n > TRAIN_N:
            for k in ("P", "ACC", "forgetting"):
                agg = aggregate(np.array([at_n(s, TRAIN_N)[k] for s in sums]), seeds,
                                e.family)
                rec[f"{k}10"], rec[f"{k}10_se"] = float(agg.mean), float(agg.se)
        rec.update({"n": unit.n, "n_unit": unit.unit, "n_runs": unit.n_runs,
                    "training_seeds": " ".join(map(str, unit.seeds))})
        gap = seed_gaps(df, e.family)
        rec["gaps"] = gap or ""
        if gap:
            missing.add(panel, e.label, f"{n}x{sched}@{ck}", f"incomplete: {gap}")
        rows.append(rec)
        used += list(df["run_id"])
    return rows, used


def _order(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    df = df.copy()
    df["_steps"] = df["env_steps"].fillna(float("inf"))
    df["_sched"] = pd.to_numeric(df["schedule"], errors="coerce").fillna(1e9)
    return df.sort_values(["key", "n_arenas", "_sched", "_steps"]).drop(
        columns=["_steps", "_sched"]).reset_index(drop=True)


def s4(view: View) -> tuple[pd.DataFrame, pd.DataFrame, list[str], list[str], list[dict]]:
    """The in-context agent's arms at every cell (test sets), and the pilot
    (tuning sets), at every width present. Returns both tables, the run ids
    of each and the missing list."""
    missing, rows, used = Missing(), [], []
    present = {e.variant for e in view.entries() if e.family == "ictx"}
    for v in ICTX_VARIANTS:
        if v not in present:
            missing.add("S4", f"in-context agent, {v} arm", "every cell",
                        "no complete test-set runs")
    for e in view.entries():
        if e.family == "ictx" and e.variant in ICTX_VARIANTS:
            r, u = _cell_rows(view, e, view.runs, "S4", missing)
            rows += r
            used += u
    pilot_rows, pilot_used = [], []
    for e in dict.fromkeys(view.pilots["entry"]) if len(view.pilots) else []:
        r, u = _cell_rows(view, e, view.pilots, "S4 pilot", Missing())
        pilot_rows += r
        pilot_used += u
    return (_order(pd.DataFrame(rows)), _order(pd.DataFrame(pilot_rows)),
            sorted(set(used)), sorted(set(pilot_used)), missing.items)


def _lower(a: list[list]) -> np.ndarray:
    K = len(a)
    m = np.full((K, K), np.nan)
    for k in range(K):
        for j in range(k + 1):
            m[k, j] = a[k][j]
    return m


def s5_matrices(view: View) -> tuple[pd.DataFrame, str, list[str]]:
    """Every entry's mean a[k][j] at its final checkpoint, per cell: a long
    table (one row per k, j) and the matrices as markdown."""
    rows, md, used = [], [], []
    for e in sorted(view.entries(), key=lambda e: e.key):
        if e.variant in ("pilot", "ppo-tune"):
            continue
        sub = view.runs[(view.runs["key"] == e.key) & (view.runs["checkpoint"] == "final")]
        for ck, n, sched in sorted(_cells(sub), key=lambda c: (c[1], str(c[2]))):
            df = view.cell(e.key, ck, n, sched)
            mats = np.stack([_lower(view.summary(r)["a"]) for r in df["run_id"]])
            with np.errstate(invalid="ignore"):
                agg = aggregate(mats, df["seed"].astype("int64").to_numpy(), e.family)
            used += list(df["run_id"])
            K = mats.shape[1]
            for k in range(K):
                for j in range(k + 1):
                    rows.append({"model": e.label, "key": e.key, "checkpoint": ck,
                                 "n_arenas": n, "schedule": sched, "after_block": k + 1,
                                 "arena": j + 1, "success": float(agg.mean[k, j]),
                                 "success_se": float(agg.se[k, j]), "n": agg.n,
                                 "n_unit": agg.unit, "n_runs": agg.n_runs})
            md.append(f"## {e.label}: {n}x{sched}@{ck} (n = {agg.n} {agg.unit}, "
                      f"{agg.n_runs} runs)\n")
            mat = pd.DataFrame(agg.mean, columns=[f"a{j + 1}" for j in range(K)])
            mat.insert(0, "after block", [str(k + 1) for k in range(K)])
            md.append(md_table(mat) + "\n")
    return pd.DataFrame(rows), "\n".join(md), sorted(set(used))


def _learner(m: dict) -> dict:
    cfg = m.get("config") or {}
    lc = cfg.get("learner_config") or {}
    grid = lc.get("grid") or {}
    inner = lc.get("config") or {}
    ppo = lc.get("ppo") or {}
    return {"learner": cfg.get("learner") or lc.get("learner"),
            "config_id": grid.get("config_id") or inner.get("id"),
            "grid_point": cfg.get("grid_point", lc.get("grid_point")),
            "grid": (f"{grid.get('name')} v{grid.get('version')}" if grid else None),
            "grid_sha256": grid.get("sha256"),
            "lr": inner.get("lr", ppo.get("lr")),
            "given_arena_id": inner.get("given_arena_id")}


def _ckpt_rank(label: str) -> tuple[int, float]:
    """Checkpoint labels in training order: ``1M`` < ``64M`` < ``final``."""
    if label.endswith("M") and label[:-1].isdigit():
        return (0, float(label[:-1]))
    if label.startswith("u") and label[1:].isdigit():
        return (0, float(label[1:]))
    return (1, 0.0)


def _sched_rank(schedule) -> tuple[int, float, str]:
    """Numeric schedules first, in order, then named ones (``k10pass``)."""
    text = str(schedule)
    return (0, float(text), "") if text.isdigit() else (1, 0.0, text)


def s5_selection(view: View) -> tuple[pd.DataFrame, list[str]]:
    """Each in-weights and meta-learned method's configuration at each
    cell, from its test-set runs' manifests. ``agree`` is False when the
    runs of one cell do not all use one configuration."""
    rows, used = [], []
    for e in sorted(view.entries(), key=lambda e: e.key):
        if e.family not in ("iw", "meta"):
            continue
        sub = view.runs[view.runs["key"] == e.key]
        for ck, n, sched in sorted(_cells(sub), key=lambda c: (
                _ckpt_rank(c[0]), c[1], _sched_rank(c[2]))):
            df = view.cell(e.key, ck, n, sched)
            got = [_learner(results.manifest(r, include_superseded=True))
                   for r in df["run_id"]]
            used += list(df["run_id"])
            rec = {"model": e.label, "key": e.key, "checkpoint": ck, "n_arenas": n,
                   "schedule": sched, "n_runs": len(got)}
            agree = True
            for k in ("learner", "config_id", "grid_point", "grid", "grid_sha256", "lr",
                      "given_arena_id"):
                vals = list(dict.fromkeys(str(g[k]) for g in got))
                agree &= len(vals) == 1
                rec[k] = "; ".join(vals)
            rec["agree"] = agree
            rows.append(rec)
    return pd.DataFrame(rows), sorted(set(used))


def s5_ahc(view: View, best: str | None) -> tuple[pd.DataFrame, list[str], list[dict]]:
    """Plan §5, S5: the best in-weights method started from Agent-HaSH's
    controller (``ahc``) and the same method from its native pretraining
    (``pre``), at every final cell the ``ahc`` runs hold, each from its own
    runs at that cell (10-arena runs, not the 30-arena runs' first blocks, so
    the two compare like with like)."""
    missing, rows, used = Missing(), [], []
    if best is None:
        missing.add("S5 ahc", "best in-weights agent", "every cell", "no best method")
        return pd.DataFrame(rows), used, missing.items
    for arm in ("noxi", "xi"):
        ahc = Entry("iw", best, arm, "ahc")
        pre = Entry("iw", best, arm, "pre")
        cells = sorted({(int(n), str(sc)) for n, sc in view.runs.loc[
            (view.runs["key"] == ahc.key) & (view.runs["checkpoint"] == FINAL),
            ["n_arenas", "schedule"]].itertuples(index=False)},
            key=lambda c: (c[0], _sched_rank(c[1])))
        if not cells:
            missing.add("S5 ahc", ahc.label, "every cell", NO_RUNS)
        for n, sched in cells:
            for e in (ahc, pre):
                df = view.cell(e.key, FINAL, n, sched)
                if df.empty:
                    missing.add("S5 ahc", e.label, f"{n}x{sched}@{FINAL}", NO_RUNS)
                    continue
                sums = [view.summary(r) for r in df["run_id"]]
                seeds = df["seed"].astype("int64").to_numpy()
                rec = {"model": e.label, "key": e.key, "pretraining": e.pretraining,
                       "arm": arm, "checkpoint": FINAL, "n_arenas": n, "schedule": sched}
                for k in ("P", "ACC", "forgetting"):
                    agg = aggregate(np.array([at_n(s, TRAIN_N)[k] for s in sums]), seeds,
                                    e.family)
                    rec[k], rec[f"{k}_se"] = float(agg.mean), float(agg.se)
                rec.update({"n": agg.n, "n_unit": agg.unit, "n_runs": agg.n_runs,
                            "gaps": seed_gaps(df, e.family) or ""})
                rows.append(rec)
                used += list(df["run_id"])
    return pd.DataFrame(rows), sorted(set(used)), missing.items


def one_goal_table(choice: Choice) -> tuple[pd.DataFrame, list[str]]:
    """The one-goal check per in-context arm, from the ``ictx_arm`` choice."""
    rows, used = [], []
    for name, c in (choice.details.get("checks") or {}).items():
        rows.append({"arm": name, "model": c["label"], "key": c["key"], "runs": c["runs"],
                     "source": c["source"], "success_n1": c["success_n1"],
                     "success_n1_se": c["success_n1_se"], "path_ratio": c["path_ratio"],
                     "path_ratio_se": c["path_ratio_se"],
                     "path_ratio_mean": c["path_ratio_mean"],
                     "path_ratio_mean_se": c["path_ratio_mean_se"],
                     "path_ratio_median_pooled": c["path_ratio_median_pooled"],
                     "runs_with_success": c["runs_with_success"], "pass": c["pass"],
                     "per_schedule": "; ".join(
                         f"{k}: {v['success_n1']:.3f} ({v['runs']} runs)"
                         for k, v in sorted(c["per_schedule"].items()))})
        used += c.get("run_ids") or []
    return pd.DataFrame(rows), sorted(set(used))
