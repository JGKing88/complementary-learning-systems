"""Render Figure 6 and part 1's supplement tables from the results store.

    python -m analysis.paper_memory.fig6 [--out DIR] [--best-iw METHOD]
        [--schedule 100|200] [--meta-method METHOD] [--ictx-width W]
        [--stale-fallback DIR] [--no-supplement]

The output directory defaults to ``paths.figures_dir()/fig6_<UTC time>``
(``cls_paths`` owns the figures root, runbook §6) and must be new or empty,
so a render never replaces an earlier one. It holds, for the default
schedule, each panel's PDF, PNG preview and CSV of the plotted numbers, the
assembled figure, and with the supplement the same panels on the other
schedule, panel B at 30 arenas and the S4 and S5 tables. Every figure and
table has a JSON sidecar with the index's sha256, the run ids it used, the
choices made by rule (and any override) and its ``missing`` list.

A stale index (``results.StaleIndex``) stops the render, since the store is
never indexed from here. With ``--stale-fallback DIR`` the render instead
builds a scratch view in a new directory under DIR: links to every entry of
the store's root except ``index/``, and a fresh index written there by the
store's own ``write_index``, which only reads the store. The sidecars record
the scratch view, the real index's sha256 and why it was stale.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from .. import paths, results, store
from . import data, plot, tables

STALE_EXIT = 3
VIEW_ATTEMPTS = 3


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def code_identity() -> dict:
    """The code this render runs: a snapshot's GIT_COMMIT, else git."""
    root = Path(__file__).resolve().parents[3]
    f = root / "GIT_COMMIT"
    if f.exists():
        return {**json.loads(f.read_text()), "snapshot": str(root)}
    try:
        run = lambda *a: subprocess.run(["git", *a], cwd=root, capture_output=True,  # noqa: E731
                                        text=True, timeout=20).stdout.strip()
        return {"sha": run("rev-parse", "HEAD") or None,
                "branch": run("rev-parse", "--abbrev-ref", "HEAD") or None,
                "dirty": bool(run("status", "--porcelain", "--untracked-files=no")),
                "snapshot": None}
    except (OSError, subprocess.SubprocessError):
        return {"sha": None, "snapshot": None}


def default_out() -> Path:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return paths.figures_dir() / f"fig6_{stamp}"


def _prepare_out(out: Path) -> Path:
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} exists and is not empty; give a new --out (a render "
                              "never replaces an earlier one)")
    out.mkdir(parents=True, exist_ok=True)
    return out


def scratch_view(base: Path, reason: str) -> dict:
    """Point PM_ROOT at a scratch view of the store with a fresh index (the
    module docstring). Returns what the sidecars record."""
    real = paths.root()
    real_index = store.index_path()
    real_sha = results.index_sha256() if real_index.exists() else None
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    root = Path(base) / f"view_{stamp}" / "paper_memory"
    if root.exists():
        raise FileExistsError(f"{root} exists")
    root.mkdir(parents=True)
    for child in sorted(real.iterdir()):
        if child.name != real_index.parent.name:
            (root / child.name).symlink_to(child)
    os.environ["PM_ROOT"] = str(root)
    index = store.write_index()
    return {"dir": str(root), "real_root": str(real), "real_index_path": str(real_index),
            "real_index_sha256": real_sha, "index_path": str(index),
            "why": reason[:4000], "built": _now()}


def load_view(stale_fallback: Path | None) -> tuple[data.View, dict | None]:
    try:
        return data.View(), None
    except results.StaleIndex as exc:
        if stale_fallback is None:
            raise
        reason = str(exc)
    for attempt in range(VIEW_ATTEMPTS):
        scratch = scratch_view(stale_fallback, reason)
        try:
            return data.View(), scratch
        except results.StaleIndex as exc:           # the store moved while indexing
            reason = f"attempt {attempt + 1}: {exc}"
            os.environ["PM_ROOT"] = scratch["real_root"]
    raise results.StaleIndex(f"the store kept changing while a scratch index was built "
                             f"({VIEW_ATTEMPTS} attempts): {reason}")


class Render:
    def __init__(self, out: Path, view: data.View, scratch: dict | None, choices: dict):
        self.out, self.view, self.scratch, self.choices = out, view, scratch, choices
        self.code = code_identity()
        self.all_missing: list[dict] = []
        self.all_runs: set[str] = set()
        self.files: list[str] = []

    def sidecar(self, stem: str, run_ids, missing: list[dict], files: list[Path],
                extra: dict | None = None) -> Path:
        side = self.out / f"{stem}.json"
        names = [Path(f).name for f in files]
        body = {"figure": stem, "created": _now(),
                "index_sha256": self.view.index_sha256, "index_path": self.view.index_path,
                "store_root": str(paths.root()), "scratch_view": self.scratch,
                "code": self.code,
                "choices": {k: c.as_dict() for k, c in self.choices.items()},
                "files": names, "n_runs": len(set(run_ids)),
                "run_ids": sorted(set(run_ids)), "missing": missing,
                "unclassified_trainings": self.view.unclassified, **(extra or {})}
        side.write_text(json.dumps(body, indent=1, default=str) + "\n")
        self.all_missing += missing
        self.all_runs |= set(run_ids)
        self.files += names + [side.name]
        return side

    def panel(self, p: data.Panel, stem: str, legend_rows: pd.DataFrame | None) -> None:
        files = []
        csv = self.out / f"{stem}.csv"
        p.rows.to_csv(csv, index=False)
        files.append(csv)
        if "inset" in p.extra:
            ins = self.out / f"{stem}_inset.csv"
            p.extra["inset"].to_csv(ins, index=False)
            files.append(ins)
        files += plot.panel_figure(p, self.out / stem, legend_rows)
        extra = {k: v for k, v in p.extra.items() if not isinstance(v, pd.DataFrame)}
        self.sidecar(stem, p.run_ids, p.missing, files, {"panel": p.name, **extra})

    def figure_set(self, schedule, prefix: str, title: str) -> dict[str, data.Panel]:
        v, c = self.view, self.choices
        best, meta, width = c["best_iw"].value, c["meta_method"].value, c["ictx_width"].value
        panels = {"B": data.panel_b(v, schedule, best, meta, width),
                  "C": data.panel_c(v, best, meta, width),
                  "D": data.panel_d(v, schedule, best, meta, width),
                  "E": data.panel_e(v, schedule, best, meta, width),
                  "F": data.panel_f(v, schedule, best, meta, width)}
        legend_rows = pd.concat([panels[k].rows for k in "CDEF" if not panels[k].rows.empty]
                                or [pd.DataFrame()])
        for k, p in panels.items():
            self.panel(p, f"{prefix}_{k}", legend_rows if len(legend_rows) else None)
        files = plot.assembled_figure(panels, self.out / prefix, title)
        rids = sorted({r for p in panels.values() for r in p.run_ids})
        missing = [m for p in panels.values() for m in p.missing]
        self.sidecar(prefix, rids, missing, files, {"schedule": schedule,
                                                    "panels": sorted(panels)})
        return panels

    def table(self, df, stem: str, title: str, notes: list[str], run_ids, missing) -> None:
        files = tables.write(df, self.out, stem, title, notes)
        self.sidecar(stem, run_ids, missing, files)


def choose(view: data.View, best_iw=None, schedule=None, meta=None, width=None) -> dict:
    b = data.best_iw(view, best_iw)
    return {"best_iw": b,
            "default_schedule": data.default_schedule(view, b.value, schedule),
            "meta_method": data.meta_method(view, b.value, meta),
            "ictx_width": data.ictx_width(view, width)}


def render(out: Path | None = None, best_iw: str | None = None, schedule: int | None = None,
           meta: str | None = None, width: int | None = None,
           stale_fallback: Path | None = None, supplement: bool = True) -> dict:
    """Render everything into ``out``; return the run's summary (also
    written as ``render.json``)."""
    out = _prepare_out(out or default_out())
    view, scratch = load_view(stale_fallback)
    choices = choose(view, best_iw, schedule, meta, width)
    r = Render(out, view, scratch, choices)
    S = choices["default_schedule"].value
    other = 200 if S == 100 else 100
    r.figure_set(S, "fig6", "")
    if supplement:
        r.figure_set(other, f"figS_s{other}", f"Figure 6 on the other schedule, {other} per arena")
        b30 = data.panel_b(view, S, choices["best_iw"].value, choices["meta_method"].value,
                           choices["ictx_width"].value, n=data.LONG_N)
        r.panel(b30, f"figS_B30_s{S}", None)
        df4, df4p, rid4, rid4p, miss4 = tables.s4(view)
        r.table(df4, "S4_ictx", "S4: the in-context agent's arms on the test sets",
                ["one row per arm and cell (checkpoint, arenas, schedule); means with "
                 "standard errors over training seeds, each the mean of its protocol seeds",
                 "P10, ACC10 and forgetting10: the first 10 blocks of a 30-arena run",
                 "env_steps: the checkpoint's training environment steps"],
                rid4, miss4)
        r.table(df4p, "S4_ictx_pilot", "S4: the width pilot, on its tuning sets",
                ["tuning sets (protocol seeds 9001 and up), not test sets: the pilot chose "
                 "the width there", "one training seed, so n counts training seeds = 1 and "
                 "the standard error is empty"], rid4p, [])
        mats, mats_md, rid5 = tables.s5_matrices(view)
        mats.to_csv(out / "S5_matrices.csv", index=False)
        (out / "S5_matrices.md").write_text(
            "# S5: per-arena success matrices a[k][j] at the final checkpoint\n\n"
            "Success on arena j (arrival order, columns) after block k (rows), the "
            "scorer's a from summary.json, aggregated as the figure's points (plan "
            "§2.6).\n\n" + mats_md)
        r.sidecar("S5_matrices", rid5, [], [out / "S5_matrices.csv", out / "S5_matrices.md"])
        sel, rid6 = tables.s5_selection(view)
        r.table(sel, "S5_selection",
                "S5: each in-weights method's configuration, from its runs' manifests",
                ["config_id and grid_point: the configuration the test-set runs used, "
                 "selected on the tuning sets by the suite's rule (runbook §4.2)",
                 "agree: every run of the cell used the same values"], rid6, [])
    summary = {"out": str(out), "created": _now(), "index_sha256": view.index_sha256,
               "index_path": view.index_path, "scratch_view": scratch, "code": r.code,
               "choices": {k: c.as_dict() for k, c in choices.items()},
               "n_runs": len(r.all_runs), "missing": _dedupe(r.all_missing),
               "unclassified_trainings": view.unclassified, "files": sorted(set(r.files))}
    (out / "render.json").write_text(json.dumps(summary, indent=1, default=str) + "\n")
    return summary


def _dedupe(items: list[dict]) -> list[dict]:
    seen, out = set(), []
    for m in items:
        k = tuple(sorted(m.items()))
        if k not in seen:
            seen.add(k)
            out.append(m)
    return out


def print_summary(s: dict) -> None:
    print(f"wrote {s['out']} ({len(s['files'])} files, {s['n_runs']} runs, index "
          f"{s['index_sha256'][:12]})")
    if s["scratch_view"]:
        print(f"  scratch view: {s['scratch_view']['dir']} (the real index was stale)")
    for k, c in s["choices"].items():
        how = "override" if c["overridden"] else "rule"
        print(f"  {k}: {c['value']} ({how}; the rule gives {c['computed']})")
    print(f"  missing ({len(s['missing'])}):")
    for m in s["missing"]:
        print(f"    [{m['panel']}] {m['model']}: {m['what']}: {m['detail']}")
    if s["unclassified_trainings"]:
        print(f"  trainings the registry does not draw: {s['unclassified_trainings']}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m analysis.paper_memory.fig6",
                                 description="Render Figure 6 and the S4 and S5 tables")
    ap.add_argument("--out", type=Path, default=None,
                    help="a new or empty directory (default: figures_dir()/fig6_<time>)")
    ap.add_argument("--best-iw", default=None,
                    help="override the best in-weights agent (an in-weights method token)")
    ap.add_argument("--schedule", type=int, default=None, choices=data.RULE_SCHEDULES,
                    help="override the default schedule")
    ap.add_argument("--meta-method", default=None,
                    help="override the meta-learned agent's test in the main panels")
    ap.add_argument("--ictx-width", type=int, default=None,
                    help="the in-context agent's GRU width, if its runs hold several")
    ap.add_argument("--stale-fallback", type=Path, default=None,
                    help="on a stale index, build a scratch view with a fresh index here")
    ap.add_argument("--no-supplement", action="store_true")
    a = ap.parse_args(argv)
    try:
        s = render(a.out, a.best_iw, a.schedule, a.meta_method, a.ictx_width,
                   a.stale_fallback, not a.no_supplement)
    except results.StaleIndex as exc:
        print(f"fig6: the index is stale; nothing rendered (pass --stale-fallback DIR "
              f"to render against a scratch index): {exc}", file=sys.stderr)
        return STALE_EXIT
    print_summary(s)
    return 0
