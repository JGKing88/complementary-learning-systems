"""The in-context agent's PPO tuning grid (B16; runbook 4.4 runs step 4, 7.4).

``grids/ictx_ppo_grid_v1.json`` is the grid, committed before any PPO run of
the in-context agent exists. It varies five of runbook 7.4's PPO knobs one at
a time around Agent-HaSH's values, three levels each with the center in the
middle, holds the rest at Agent-HaSH's values (each with its reason), and
carries ``base_args``: the PPO arm's whole ``train_navigate`` command, the
same for the tuning runs and the final runs, with placeholders for the size,
seed, stream, encoder and save directory.

This module loads the grid, checks that its ``configs`` are exactly the
one-at-a-time expansion of its ``axes`` (so the file cannot drift from what
its axes say), and turns a configuration into a ``train_navigate`` argument
list. ``extension`` gives the one extra configuration the edge rule adds.

Each arm (noxi, xi) runs the grid on its own. ``runs`` names every tuning or
final training of the arms with its contract kind and arguments, so a
launcher or a test can check each one against the kind (``check_run``).
``tuning_plan`` applies the selection rule, the edge rule and stage 2 to one
arm's scores: it says which configurations are still to run and, once none
are, the arm's selection.

    python -m analysis.paper_memory.ppo_grid                    # the grid as a table
    python -m analysis.paper_memory.ppo_grid --args c00 --hidden 512 --arm xi \\
        --seed 42 --save_dir /path/to/run                       # one tuning run's arguments
    python -m analysis.paper_memory.ppo_grid --runs tuning --hidden 512   # every tuning run
    python -m analysis.paper_memory.ppo_grid --runs final --hidden 512 \\
        --select noxi=c00 --select xi=c03                       # the final runs
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shlex
from pathlib import Path

GRIDS = Path(__file__).resolve().parent / "grids"
GRID_PATH = GRIDS / "ictx_ppo_grid_v1.json"
#: Sizes the contract allows the in-context agent (networks.gru3).
HIDDEN_SIZES = (512, 2048)


class GridError(ValueError):
    """A grid file whose parts disagree, or a request it cannot answer."""


def sha256(path: Path | str = GRID_PATH) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ofat(axes: list[dict]) -> list[dict]:
    """The center, then each axis's other levels in order, one at a time."""
    center = {a["knob"]: a["center"] for a in axes}
    out = [{"id": "c00", "axis": None, "values": dict(center)}]
    for a in axes:
        for v in a["levels"]:
            if v == a["center"]:
                continue
            vals = dict(center)
            vals[a["knob"]] = v
            out.append({"id": f"c{len(out):02d}", "axis": a["knob"], "values": vals})
    return out


def load(path: Path | str = GRID_PATH) -> dict:
    """The grid, after checking that its parts agree.

    Each axis has three levels in increasing order with the center in the
    middle; the file's center is the axes' centers; ``configs`` is
    ``ofat(axes)``; no axis knob is also held; every axis flag and held flag
    is absent from ``base_args``, so a configuration sets each knob once.
    """
    grid = json.loads(Path(path).read_text())
    axes = grid["axes"]
    problems = []
    for a in axes:
        lv = a["levels"]
        if len(lv) != 3 or sorted(lv) != lv or lv[1] != a["center"]:
            problems.append(f"axis {a['knob']}: levels {lv} are not three increasing "
                            f"values with the center {a['center']} in the middle")
        ext = a.get("extend", {})
        if ext.get("low") is not None and not ext["low"] < lv[0]:
            problems.append(f"axis {a['knob']}: low extension {ext['low']} is not below {lv[0]}")
        if ext.get("high") is not None and not ext["high"] > lv[-1]:
            problems.append(f"axis {a['knob']}: high extension {ext['high']} is not above {lv[-1]}")
        for side in ("low", "high"):
            if ext.get(side) is None and not a.get("extend_note"):
                problems.append(f"axis {a['knob']}: no {side} extension and no extend_note")
    center = {a["knob"]: a["center"] for a in axes}
    if grid["center"] != center:
        problems.append(f"center {grid['center']} is not the axes' centers {center}")
    if grid["configs"] != ofat(axes):
        problems.append("configs are not the one-at-a-time expansion of axes")
    knobs = {a["knob"] for a in axes}
    if knobs & set(grid["held"]):
        problems.append(f"knobs both varied and held: {sorted(knobs & set(grid['held']))}")
    flags = [a["flag"] for a in axes] + [h["flag"] for h in grid["held"].values()
                                         if h["flag"] is not None]
    base = grid["base_args"]
    for f in flags:
        n = base.count(f)
        held = any(h["flag"] == f for h in grid["held"].values())
        if held and n != 1:
            problems.append(f"held flag {f} appears {n} times in base_args, not once")
        if not held and n:
            problems.append(f"axis flag {f} is also in base_args")
    for name, h in grid["held"].items():
        if h["flag"] is not None and base.count(h["flag"]) == 1:
            got = base[base.index(h["flag"]) + 1]
            if float(got) != float(h["value"]):
                problems.append(f"held {name}: base_args has {h['flag']} {got}, "
                                f"the grid says {h['value']}")
    if not grid["arms"] or set(grid["arms"]) - set(grid["arm_args"]):
        problems.append(f"arms {grid['arms']} are not among arm_args {sorted(grid['arm_args'])}")
    ids = {c["id"] for c in grid["configs"]}
    s2 = grid["stage_2"]["id"]
    if s2 in ids or s2 in {f"{i}x" for i in ids}:
        problems.append(f"stage 2's id {s2} is also a configuration's or an extension's")
    if problems:
        raise GridError(f"{path}: " + "; ".join(problems))
    return grid


def configs(grid: dict | None = None) -> list[dict]:
    return list((grid or load())["configs"])


def config(grid: dict, config_id: str | dict) -> dict:
    """A configuration of the grid by id; a configuration dict (an extension,
    stage 2's) is returned as it is."""
    if isinstance(config_id, dict):
        return config_id
    for c in grid["configs"]:
        if c["id"] == config_id:
            return c
    raise GridError(f"no configuration {config_id!r}; the grid has "
                    f"{[c['id'] for c in grid['configs']]}")


def _fmt(v) -> str:
    """A value as train_navigate's argparse reads it back exactly."""
    if isinstance(v, bool):
        raise GridError(f"no boolean knob in this grid ({v!r})")
    return repr(v) if isinstance(v, float) else str(v)


def knob_args(grid: dict, values: dict) -> list[str]:
    """The axes' flags for ``values``, in the axes' order."""
    out = []
    for a in grid["axes"]:
        out += [a["flag"], _fmt(values[a["knob"]])]
    return out


def stream_for(grid: dict, seed: int) -> Path:
    """The store's stream file for ``seed`` (the contract's arena source)."""
    from . import paths
    return paths.root() / grid["stream_file"].format(seed=seed)


def train_args(grid: dict, config_id: str | dict, *, hidden: int, arm: str, seed: int,
               save_dir: str, tuning: bool = True, stream: str | None = None,
               encoder: str | None = None) -> list[str]:
    """``train_navigate``'s arguments (after ``-m hopfield_nav.train_navigate``)
    for one configuration: base_args with the placeholders filled, the arm's
    input flags, the configuration's knobs and, for a tuning run, the budget.

    ``stream`` defaults to the store's stream file for ``seed``. A final run
    is ``tuning=False`` with the selected configuration. ``config_id`` is an
    id of the grid's configurations or a configuration dict (an extension,
    stage 2's).
    """
    if hidden not in HIDDEN_SIZES:
        raise GridError(f"hidden {hidden} is not one of the contract's {HIDDEN_SIZES}")
    if arm not in grid["arm_args"]:
        raise GridError(f"arm {arm!r} is not one of {sorted(grid['arm_args'])}")
    fill = {"{hidden}": str(hidden), "{seed}": str(seed), "{save_dir}": str(save_dir),
            "{stream}": str(stream if stream is not None else stream_for(grid, seed)),
            "{encoder}": str(encoder if encoder is not None else grid["encoder"])}
    unknown = {a for a in grid["base_args"] if a.startswith("{") and a not in fill}
    if unknown:
        raise GridError(f"base_args has placeholders this module does not fill: {unknown}")
    args = [fill.get(a, a) for a in grid["base_args"]]
    args += list(grid["arm_args"][arm])
    args += knob_args(grid, config(grid, config_id)["values"])
    if tuning:
        args += list(grid["budget"]["flag"])
    return args


def extension(grid: dict, config_id: str) -> dict | None:
    """The edge rule's extra configuration when ``config_id`` is selected, or
    None: for the center, and for an edge with no extension (its axis's
    ``extend_note`` says why)."""
    c = config(grid, config_id)
    if c["axis"] is None:
        return None
    a = next(a for a in grid["axes"] if a["knob"] == c["axis"])
    v = c["values"][a["knob"]]
    side = "low" if v == a["levels"][0] else "high" if v == a["levels"][-1] else None
    if side is None:
        raise GridError(f"{config_id}'s value {v} is not at an edge of axis {a['knob']}")
    ext = a["extend"].get(side)
    if ext is None:
        return None
    vals = dict(grid["center"])
    vals[a["knob"]] = ext
    return {"id": f"{config_id}x", "axis": a["knob"], "values": vals, "extends": config_id,
            "side": side}


def describe(grid: dict, config_id: str | dict, path: Path | str = GRID_PATH) -> dict:
    """What a run records about where its configuration came from."""
    c = config(grid, config_id)
    return {"name": grid["name"], "version": grid["version"], "sha256": sha256(path),
            "config": c["id"], "values": c["values"]}


# ---------------------------------------------------------------------------
# Run ids, kinds and arguments
# ---------------------------------------------------------------------------

def model_part(grid: dict, hidden: int, config_id: str | None = None) -> str:
    """The run id's model part: a tuning run's names its configuration, a
    final run's does not."""
    r = grid["runs"]
    if config_id is None:
        return r["final_model"].format(hidden=hidden)
    return r["tuning_model"].format(hidden=hidden, config=config_id)


def run_id(grid: dict, *, hidden: int, arm: str, seed: int,
           config_id: str | None = None) -> str:
    """A training's run id (``store.training_id``); ``config_id`` None names
    a final run."""
    from . import store
    return store.training_id(grid["runs"]["thread"], model_part(grid, hidden, config_id),
                             arm, seed)


def runs(grid: dict, *, hidden: int, stage: str = "tuning", configs=None,
         selected: dict | None = None, arms=None, stream: str | None = None,
         encoder: str | None = None) -> list[dict]:
    """Every training of one stage, one dict per run: ``run_id``, ``kind``
    (the contract kind the run is planned under), ``arm``, ``seed``,
    ``config`` (its id), ``values``, ``save_dir`` and ``argv``,
    ``train_navigate``'s arguments after ``-m hopfield_nav.train_navigate``.

    ``stage="tuning"``: for each arm, the configurations ``configs`` (ids or
    dicts; default the grid's eleven) at each training seed, with the
    budget. ``stage="final"``: for each arm, ``selected[arm]`` (an id or a
    dict, as ``tuning_plan`` returns it) at each final seed, to the cap.
    Each run saves to ``<run directory>/ckpts`` and passes ``--pm_run_dir
    <run directory>`` (``paths.run_dir``, under PM_ROOT when set).
    """
    from . import paths
    arms = list(grid["arms"] if arms is None else arms)
    if stage == "tuning":
        todo = [(arm, config(grid, c), seed) for arm in arms
                for c in (grid["configs"] if configs is None else configs)
                for seed in grid["training_seeds"]]
    elif stage == "final":
        if selected is None or set(arms) - set(selected):
            raise GridError(f"final runs need a selected configuration for every arm "
                            f"{arms}, got {selected}")
        todo = [(arm, config(grid, selected[arm]), seed) for arm in arms
                for seed in grid["runs"]["final_seeds"]]
    else:
        raise GridError(f"stage is 'tuning' or 'final', not {stage!r}")
    out = []
    for arm, c, seed in todo:
        rid = run_id(grid, hidden=hidden, arm=arm, seed=seed,
                     config_id=c["id"] if stage == "tuning" else None)
        rdir = paths.run_dir(rid)
        save = rdir / grid["runs"]["save_dir"]
        argv = train_args(grid, c, hidden=hidden, arm=arm, seed=seed, save_dir=str(save),
                          tuning=stage == "tuning", stream=stream, encoder=encoder)
        out.append({"run_id": rid, "kind": grid["contract_kind"], "arm": arm, "seed": seed,
                    "config": c["id"], "values": dict(c["values"]), "save_dir": str(save),
                    "argv": argv + ["--pm_run_dir", str(rdir)]})
    return out


def tuning_protocol_ids(grid: dict, training: str) -> list[str]:
    """The four tuning protocol runs of a tuning training: its budget's
    checkpoint on the tuning sets' schedules and protocol seeds."""
    from . import store
    ts = grid["tuning_sets"]
    return [store.protocol_id(training, grid["runs"]["tuning_checkpoint"], ts["n_arenas"],
                              sch, ps)
            for sch in ts["schedules"] for ps in ts["protocol_seeds"]]


def check_run(run: dict) -> str:
    """The run's config, as its first link would build it, checked against
    its contract kind (``contract.check``); returns the contract's sha256 or
    raises ContractError."""
    from dataclasses import asdict
    from hopfield_nav import train_navigate as tn
    from . import contract, store
    cfg = asdict(tn.build_run(run["argv"])[0])
    model = store.model_family(store.parse_run_id(run["run_id"]).model)
    return contract.check(run["kind"], run["arm"], cfg, model)


# ---------------------------------------------------------------------------
# Selection, the edge rule and stage 2
# ---------------------------------------------------------------------------

def pin_score(records: list[dict], window: float = 0.1) -> float:
    """The mean ``pin_step_frac`` over the last ``window`` of a run's updates
    (at least one), from ``lifetime_ppo.read``: the selection rule's third
    criterion."""
    recs = sorted(records, key=lambda r: r["update"])
    if not recs:
        raise GridError("no lifetime_ppo records to take a pin score from")
    tail = recs[-max(1, math.ceil(window * len(recs))):]
    return sum(float(r["pin_step_frac"]) for r in tail) / len(tail)


# Comparisons "within the margin" allow this much float error, so a score
# exactly the margin below the best is tied with it.
_EPS = 1e-9


def select(grid: dict, scores: dict, ids=None) -> str:
    """The selection rule over ``ids`` (default every scored id).

    ``scores[id]`` holds ``acc`` (ACC at 10 arenas), ``p`` (P) and ``pin``
    (``pin_score``), each averaged as the grid's selection says. The ids
    within the margin of the best ACC tie; among them those within the
    margin of the best P; among them the lowest pin; then the center if it
    is left; then the lowest id as a string.
    """
    ids = sorted(scores if ids is None else ids)
    if not ids:
        raise GridError("nothing to select from")
    for i in ids:
        if i not in scores:
            raise GridError(f"configuration {i} has no score")
        for k in ("acc", "p", "pin"):
            v = scores[i].get(k)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                raise GridError(f"configuration {i}: {k} = {v!r} is not a finite number")
    m = float(grid["selection"]["margin"])
    tied = list(ids)
    for k in ("acc", "p"):
        best = max(scores[i][k] for i in tied)
        tied = [i for i in tied if scores[i][k] >= best - m - _EPS]
    low = min(scores[i]["pin"] for i in tied)
    tied = [i for i in tied if scores[i]["pin"] == low]
    center = grid["configs"][0]["id"]
    return center if center in tied else min(tied)


def axis_winners(grid: dict, scores: dict, known: dict) -> dict:
    """Each axis's winner: the selection rule over the center and the axis's
    configurations among ``known`` (id -> configuration, the extension
    included) that have scores. Returns knob -> winning configuration id."""
    center = grid["configs"][0]["id"]
    out = {}
    for a in grid["axes"]:
        ids = [center] + [i for i, c in known.items()
                          if c.get("axis") == a["knob"] and i in scores]
        out[a["knob"]] = select(grid, scores, ids)
    return out


def combined(grid: dict, scores: dict, known: dict) -> dict | None:
    """Stage 2's configuration: each axis's winning value. None when its
    values are those of a configuration in ``known`` (it has already run)."""
    win = axis_winners(grid, scores, known)
    vals = {k: known[i]["values"][k] for k, i in win.items()}
    if any(c["values"] == vals for c in known.values()):
        return None
    return {"id": grid["stage_2"]["id"], "axis": None, "values": vals, "stage": 2,
            "winners": win}


def tuning_plan(grid: dict, scores: dict) -> dict:
    """Where one arm's tuning stands, from the scores of what it has run.

    Returns ``run``, the configurations still to train and score (the
    grid's eleven, then the edge rule's extension, then stage 2's), and,
    once ``run`` is empty, ``selected``: the arm's final configuration (a
    dict). Also ``stage_1`` (the one-axis selection after the edge rule),
    ``extension`` and ``combined`` (dicts or None) and ``known`` (every
    configuration the plan has called for, by id). Scores of ids the plan
    has not called for are ignored. Scores are keyed by id: the extension
    and stage 2's configuration are fixed by scores that exist before they
    run, so within one arm each id names one configuration, and the run's
    own arguments record its values.
    """
    stage1 = list(grid["configs"])
    known = {c["id"]: c for c in stage1}
    out = {"run": [], "selected": None, "stage_1": None, "extension": None,
           "combined": None, "known": known}
    missing = [c for c in stage1 if c["id"] not in scores]
    if missing:
        out["run"] = missing
        return out
    ext = extension(grid, select(grid, scores, list(known)))
    if ext is not None:
        known[ext["id"]] = ext
        out["extension"] = ext
        if ext["id"] not in scores:
            out["run"] = [ext]
            return out
    s1 = select(grid, scores, list(known))
    out["stage_1"] = known[s1]
    cmb = combined(grid, scores, known)
    if cmb is None:
        out["selected"] = known[s1]
        return out
    known[cmb["id"]] = cmb
    out["combined"] = cmb
    if cmb["id"] not in scores:
        out["run"] = [cmb]
        return out
    out["selected"] = known[select(grid, scores, [s1, cmb["id"]])]
    return out


def _main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--grid", default=str(GRID_PATH))
    ap.add_argument("--args", metavar="CONFIG", default=None,
                    help="print this configuration's train_navigate arguments")
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--arm", default="xi")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--save_dir", default="SAVE_DIR")
    ap.add_argument("--final", action="store_true", help="no tuning budget")
    ap.add_argument("--runs", choices=["tuning", "final"], default=None,
                    help="print every run of the stage: id, kind and command")
    ap.add_argument("--select", action="append", default=[], metavar="ARM=CONFIG",
                    help="with --runs final: the arm's selected configuration")
    a = ap.parse_args(argv)
    grid = load(a.grid)
    if a.runs:
        sel = dict(x.split("=", 1) for x in a.select) if a.select else None
        for r in runs(grid, hidden=a.hidden, stage=a.runs, selected=sel):
            print(f"{r['run_id']}  {r['kind']}  "
                  + shlex.join(["python", "-m", "hopfield_nav.train_navigate", *r["argv"]]))
        return 0
    if a.args:
        print(shlex.join(["python", "-m", "hopfield_nav.train_navigate",
                          *train_args(grid, a.args, hidden=a.hidden, arm=a.arm,
                                      seed=a.seed, save_dir=a.save_dir,
                                      tuning=not a.final)]))
        return 0
    knobs = [x["knob"] for x in grid["axes"]]
    print(f"{grid['name']} v{grid['version']} sha256 {sha256(a.grid)[:12]}  "
          f"{len(grid['configs'])} configurations, budget {grid['budget']['env_steps']} "
          f"each, arms {grid['arms']}, training seeds {grid['training_seeds']}")
    print("id   axis            " + " ".join(f"{k:>15}" for k in knobs))
    for c in grid["configs"]:
        print(f"{c['id']:<4} {str(c['axis'] or '-'):<15} "
              + " ".join(f"{c['values'][k]:>15g}" for k in knobs))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
