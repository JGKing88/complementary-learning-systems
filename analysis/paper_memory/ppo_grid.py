"""The in-context agent's PPO tuning grid (B16; runbook 4.4 runs step 4, 7.4).

``grids/ictx_ppo_grid_v1.json`` is the grid, committed before any tuning run
of the in-context agent's PPO arm exists. It varies five of runbook 7.4's PPO
knobs one at a time around a center, three levels each with the center in
the middle, holds the rest at Agent-HaSH's values (each with its reason), and
carries ``base_args``: the PPO arm's whole ``train_navigate`` command, the
same for the tuning runs and the final runs, with placeholders for the size,
seed, stream, encoder and save directory.

The lr axis is set per arm by the lr probe (the grid's ``lr_probe``): the
file holds placeholders (``{lr_center}`` and so on) for its levels, and
``resolve`` fills them from the probe's center (``probe_center``, which
reads the probe runs' records; ``probe_runs`` gives those runs, whose
records go to the grid's probe directory under the store root). When no
candidate passes, or only the smallest does, there is no center: the probe
goes to a person. The other four axes are numbers in the file.

This module loads the grid, checks that its ``configs`` are exactly the
one-at-a-time expansion of its ``axes`` (so the file cannot drift from what
its axes say), and turns a configuration into a ``train_navigate`` argument
list. ``extension`` gives the extra configuration the edge rule adds on an
axis.

Each arm (noxi, xi) runs the grid on its own. ``runs`` names every tuning or
final training of the arms with its contract kind (``ictx-ppo-tune`` for a
tuning run, ``ictx-ppo-train`` for a final run) and arguments, so a launcher
or a test can check each one against its kind (``check_run``).
``store_scores`` reads an arm's scores from the store's tuning protocol runs
(ACC, P and the mean of success_vs_n over N = 1 to 10) and its tuning
trainings' records (pin_step_frac), and ``tuning_plan`` applies the
selection rule, the edge rule and stage 2 to them: it says which
configurations are still to run and, once none are, the arm's selection.

    python -m analysis.paper_memory.ppo_grid                    # the grid as a table
    python -m analysis.paper_memory.ppo_grid --probe --hidden 512   # the lr probe's runs
    python -m analysis.paper_memory.ppo_grid --probe_center --hidden 512   # each arm's center
    python -m analysis.paper_memory.ppo_grid --args c00 --lr_center 1e-5 --hidden 512 \\
        --arm xi --seed 44 --save_dir /path/to/run              # one tuning run's arguments
    python -m analysis.paper_memory.ppo_grid --runs tuning --hidden 512 \\
        --lr_center noxi=1e-5 --lr_center xi=3e-6               # every tuning run
    python -m analysis.paper_memory.ppo_grid --runs final --hidden 512 \\
        --lr_center 1e-5 --select noxi=c00 --select xi=c03      # the final runs
    python -m analysis.paper_memory.ppo_grid --plan --hidden 512 --arm xi \\
        --lr_center 1e-5                                        # one arm's plan, from the store
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import re
import shlex
from pathlib import Path

GRIDS = Path(__file__).resolve().parent / "grids"
GRID_PATH = GRIDS / "ictx_ppo_grid_v1.json"
#: Sizes the contract allows the in-context agent (networks.gru3).
HIDDEN_SIZES = (512, 2048)
#: The stages a run belongs to; the grid's contract_kind names one kind each.
STAGES = ("tuning", "final")
#: The selection rule's order of criteria (the grid's selection.order).
ORDER = ("acc", "p", "svn", "pin", "center", "id")
#: What a score holds besides its configuration's values.
SCORE_KEYS = ("acc", "p", "svn", "pin")
#: The criteria that tie within the selection's margin; pin compares exactly.
MARGIN_KEYS = ("acc", "p", "svn")
#: A probe update whose replay check moved a log-probability more than this
#: is refused: its PPO did not start from the policy that collected the data.
PROBE_DLOGP_MAX = 1e-3
#: The lr axis's placeholders, filled by ``resolve`` from the probe's center.
LR_PLACEHOLDERS = {"levels": ["{lr_low}", "{lr_center}", "{lr_high}"],
                   "center": "{lr_center}",
                   "extend": {"low": "{lr_ext_low}", "high": "{lr_ext_high}"}}
_PLACEHOLDER = re.compile(r"^\{[a-z_]+\}$")


class GridError(ValueError):
    """A grid file whose parts disagree, or a request it cannot answer."""


def sha256(path: Path | str = GRID_PATH) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _is_placeholder(v) -> bool:
    return isinstance(v, str) and bool(_PLACEHOLDER.match(v))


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


# ---------------------------------------------------------------------------
# The half-decade ladder the lr axis lives on
# ---------------------------------------------------------------------------

def ladder_index(x: float) -> int:
    """``x``'s step on the ladder 1 and 3 times the powers of ten: 1e-5 is
    -10, 3e-5 is -9, 1e-4 is -8. Raises GridError off the ladder."""
    x = float(x)
    if not (math.isfinite(x) and x > 0):
        raise GridError(f"{x!r} is not on the 1-3-10 ladder")
    e = math.floor(math.log10(x) + 1e-9)
    m = x / 10.0 ** e
    for k, mant in ((0, 1.0), (1, 3.0)):
        if abs(m - mant) < 1e-6:
            return 2 * e + k
    raise GridError(f"{x!r} is not on the 1-3-10 ladder")


def ladder_value(i: int) -> float:
    """The ladder's value at step ``i`` (``ladder_index``'s inverse)."""
    return float(f"{1 if i % 2 == 0 else 3}e{i // 2}")


def ladder_levels(center: float) -> dict[str, float]:
    """The lr axis's values for a probe center: its ladder neighbours as the
    low and high levels and one more step out as each side's extension."""
    i = ladder_index(center)
    return {"lr_ext_low": ladder_value(i - 2), "lr_low": ladder_value(i - 1),
            "lr_center": ladder_value(i), "lr_high": ladder_value(i + 1),
            "lr_ext_high": ladder_value(i + 2)}


# ---------------------------------------------------------------------------
# Loading and checking
# ---------------------------------------------------------------------------

def _axis_problems(a: dict) -> list[str]:
    if a.get("set_by") is not None:
        if a.get("set_by") != "lr_probe" or a["knob"] != "lr":
            return [f"axis {a['knob']}: only the lr axis is set by the lr probe"]
        got = {"levels": a["levels"], "center": a["center"], "extend": a.get("extend")}
        if got != LR_PLACEHOLDERS:
            return [f"axis lr: placeholders {got} are not {LR_PLACEHOLDERS}"]
        return []
    out = []
    lv = a["levels"]
    if any(_is_placeholder(v) for v in lv + [a["center"]]):
        return [f"axis {a['knob']}: a placeholder on an axis no probe sets"]
    if len(lv) != 3 or sorted(lv) != lv or lv[1] != a["center"]:
        out.append(f"axis {a['knob']}: levels {lv} are not three increasing "
                   f"values with the center {a['center']} in the middle")
    ext = a.get("extend", {})
    if ext.get("low") is not None and not ext["low"] < lv[0]:
        out.append(f"axis {a['knob']}: low extension {ext['low']} is not below {lv[0]}")
    if ext.get("high") is not None and not ext["high"] > lv[-1]:
        out.append(f"axis {a['knob']}: high extension {ext['high']} is not above {lv[-1]}")
    for side in ("low", "high"):
        if ext.get(side) is None and not a.get("extend_note"):
            out.append(f"axis {a['knob']}: no {side} extension and no extend_note")
    return out


def _problems(grid: dict) -> list[str]:
    """Everything ``load`` checks, on a grid as read or resolved."""
    axes = grid["axes"]
    problems = []
    for a in axes:
        problems += _axis_problems(a)
        if not a.get("config"):
            problems.append(f"axis {a['knob']}: no config key to read its value back")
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
    ck = grid.get("contract_kind")
    if not isinstance(ck, dict) or set(ck) != set(STAGES):
        problems.append(f"contract_kind {ck!r} does not name one kind per stage {STAGES}")
    if tuple(grid["selection"].get("order", ())) != ORDER:
        problems.append(f"selection order {grid['selection'].get('order')} is not "
                        f"this module's {list(ORDER)}")
    seeds = set(grid["training_seeds"])
    if seeds & set(grid["runs"]["final_seeds"]):
        problems.append(f"training seeds {sorted(seeds)} overlap the final seeds "
                        f"{grid['runs']['final_seeds']}")
    if grid["tuning_sets"]["stream"] not in seeds:
        problems.append(f"the tuning sets' stream {grid['tuning_sets']['stream']} is not a "
                        f"training seed's {sorted(seeds)}")
    probe = grid.get("lr_probe", {})
    cands = probe.get("candidates", [])
    try:
        steps = [ladder_index(c) for c in cands]
    except GridError as e:
        problems.append(f"lr_probe: {e}")
    else:
        if not steps or steps != sorted(set(steps)):
            problems.append(f"lr_probe candidates {cands} are not increasing ladder values")
    if not (isinstance(probe.get("updates"), int) and probe["updates"] >= 1):
        problems.append(f"lr_probe updates {probe.get('updates')!r} is not a positive count")
    if not str(probe.get("schedule", "")).startswith(f"lifetime:{probe.get('updates')},"):
        problems.append(f"lr_probe schedule {probe.get('schedule')!r} is not a lifetime "
                        f"stage of {probe.get('updates')} updates")
    judged = probe.get("judged_updates")
    if (not isinstance(judged, list) or not judged or judged != sorted(set(judged))
            or not all(isinstance(u, int) and 1 <= u <= probe.get("updates", 0)
                       for u in judged)):
        problems.append(f"lr_probe judged_updates {judged!r} are not increasing updates "
                        f"of the {probe.get('updates')}")
    if not probe.get("dir"):
        problems.append("lr_probe has no dir for its records")
    return problems


def load(path: Path | str = GRID_PATH) -> dict:
    """The grid as the file holds it, after checking that its parts agree.

    Each numeric axis has three levels in increasing order with the center
    in the middle; the lr axis holds the probe's placeholders; the file's
    center is the axes' centers; ``configs`` is ``ofat(axes)``; no axis knob
    is also held; every axis flag and held flag is absent from
    ``base_args``, so a configuration sets each knob once; contract_kind
    names a kind per stage; the training seeds are not final seeds. The
    grid must also resolve at every probe candidate (``resolve``).

    A grid as read cannot give a run's arguments: ``resolve`` it with the
    arm's lr center first.
    """
    grid = json.loads(Path(path).read_text())
    problems = _problems(grid)
    if not problems and has_placeholders(grid):
        for c in grid["lr_probe"]["candidates"]:
            try:
                resolve(grid, c)
            except GridError as e:
                problems.append(f"at lr center {c}: {e}")
    if problems:
        raise GridError(f"{path}: " + "; ".join(problems))
    return grid


def has_placeholders(grid: dict) -> bool:
    """True for a grid as read, before ``resolve``."""
    return any(_is_placeholder(v) for c in grid["configs"] for v in c["values"].values())


def _fill(v, fill: dict):
    if not _is_placeholder(v):
        return v
    key = v[1:-1]
    if key not in fill:
        raise GridError(f"no value for the placeholder {v}")
    return fill[key]


def resolve(grid: dict, lr_center: float) -> dict:
    """The grid with the lr axis set from ``lr_center``, the lr probe's
    center for one arm (a probe candidate): its levels and extensions are
    ``ladder_levels(lr_center)``. ``resolved`` records what was filled. A
    grid already resolved at the same center is returned as it is."""
    lr_center = float(lr_center)
    if not has_placeholders(grid):
        done = grid.get("resolved", {}).get("lr_center")
        if done is not None and float(done) == lr_center:
            return grid
        raise GridError(f"the grid is already resolved at lr center {done}, not {lr_center}")
    if lr_center not in [float(c) for c in grid["lr_probe"]["candidates"]]:
        raise GridError(f"lr center {lr_center} is not one of the lr probe's candidates "
                        f"{grid['lr_probe']['candidates']}")
    fill = ladder_levels(lr_center)
    out = copy.deepcopy(grid)
    for a in out["axes"]:
        a["levels"] = [_fill(v, fill) for v in a["levels"]]
        a["center"] = _fill(a["center"], fill)
        a["extend"] = {k: _fill(v, fill) for k, v in a.get("extend", {}).items()}
        a.pop("set_by", None)
    out["center"] = {k: _fill(v, fill) for k, v in out["center"].items()}
    for c in out["configs"]:
        c["values"] = {k: _fill(v, fill) for k, v in c["values"].items()}
    out["resolved"] = {"lr_center": lr_center, **fill}
    problems = _problems(out)
    if problems:
        raise GridError("; ".join(problems))
    return out


def _require_resolved(grid: dict, what: str) -> None:
    if has_placeholders(grid):
        raise GridError(f"{what} needs the arm's lr center: resolve the grid with "
                        "ppo_grid.resolve(grid, lr_center), the lr probe's center "
                        "(ppo_grid.probe_center)")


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
    if _is_placeholder(v):
        raise GridError(f"{v} is a placeholder: resolve the grid with the lr probe's "
                        "center first (ppo_grid.resolve)")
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
    stage 2's). An id needs a resolved grid (``resolve``).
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


def extension(grid: dict, config_id: str | dict) -> dict | None:
    """The edge rule's extra configuration on the axis of ``config_id``, at
    the edge it sits on, or None: for the center, and for an edge with no
    extension (its axis's ``extend_note`` says why). Needs a resolved grid."""
    _require_resolved(grid, "extension")
    c = config(grid, config_id)
    if c["axis"] is None:
        return None
    a = next(a for a in grid["axes"] if a["knob"] == c["axis"])
    v = c["values"][a["knob"]]
    side = "low" if v == a["levels"][0] else "high" if v == a["levels"][-1] else None
    if side is None:
        raise GridError(f"{c['id']}'s value {v} is not at an edge of axis {a['knob']}")
    ext = a["extend"].get(side)
    if ext is None:
        return None
    vals = dict(grid["center"])
    vals[a["knob"]] = ext
    return {"id": f"{c['id']}x", "axis": a["knob"], "values": vals, "extends": c["id"],
            "side": side}


def describe(grid: dict, config_id: str | dict, path: Path | str = GRID_PATH) -> dict:
    """What a run records about where its configuration came from."""
    c = config(grid, config_id)
    return {"name": grid["name"], "version": grid["version"], "sha256": sha256(path),
            "config": c["id"], "values": c["values"],
            "lr_center": grid.get("resolved", {}).get("lr_center")}


# ---------------------------------------------------------------------------
# The lr probe
# ---------------------------------------------------------------------------

def _set_flag(argv: list[str], flag: str, value: str) -> list[str]:
    if argv.count(flag) != 1:
        raise GridError(f"{flag} appears {argv.count(flag)} times in the arguments, not once")
    out = list(argv)
    out[out.index(flag) + 1] = value
    return out


def probe_dir(grid: dict) -> Path:
    """Where the lr probe's runs write their records: the grid's
    ``lr_probe.dir`` under the store root (PM_ROOT when set)."""
    from . import paths
    return paths.root() / grid["lr_probe"]["dir"]


def probe_runs(grid: dict, *, hidden: int, arm: str, save_root: str | Path | None = None,
               stream: str | None = None, encoder: str | None = None) -> list[dict]:
    """The lr probe's runs for one arm at width ``hidden``: one per
    candidate, each a fresh run at the tuning seed and its stream with every
    other knob at its center, cut to the probe's schedule (its updates).
    Pre-registered measurements, not store runs: no ``--pm_run_dir`` and no
    budget, and no rule reads their end-of-run eval. Each is a dict with
    ``lr``, ``arm``, ``hidden``, ``seed``, ``save_dir`` (under ``save_root``,
    default ``probe_dir``) and ``argv``."""
    p = grid["lr_probe"]
    root = Path(save_root) if save_root is not None else probe_dir(grid)
    seed = int(grid["training_seeds"][0])
    center = config(grid, "c00")["values"]
    out = []
    for lr in p["candidates"]:
        vals = dict(center, lr=float(lr))
        save = root / f"gru{hidden}_{arm}_lr{float(lr):g}"
        argv = train_args(grid, {"id": f"probe-lr{float(lr):g}", "axis": "lr", "values": vals},
                          hidden=hidden, arm=arm, seed=seed, save_dir=str(save),
                          tuning=False, stream=stream, encoder=encoder)
        out.append({"lr": float(lr), "arm": arm, "hidden": hidden, "seed": seed,
                    "save_dir": str(save), "argv": _set_flag(argv, "--schedule", p["schedule"])})
    return out


def steps_per_epoch(rows: float, n_minibatches: int) -> int:
    """The gradient steps one full epoch of ``ppo_update`` takes over a pool
    of ``rows`` rows in ``n_minibatches`` minibatches (its own split)."""
    N = int(rows)
    n_mb = max(1, min(int(n_minibatches), N))
    return len(range(0, N, max(1, N // n_mb)))


def _probe_record_problems(lr: float, r: dict) -> list[str]:
    out = []
    for k in ("grad_steps", "pool_rows", "lr", "nonfinite_steps", "replay_dlogp_max"):
        if k not in r:
            out.append(f"no {k} in the record")
    if out:
        return out
    if not math.isclose(float(r["lr"]), lr, rel_tol=1e-9):
        out.append(f"it ran at lr {r['lr']!r}, not its candidate {lr!r}")
    if float(r["nonfinite_steps"]) > 0:
        out.append(f"{r['nonfinite_steps']:g} nonfinite steps (a skipped minibatch still "
                   "counts in grad_steps)")
    d = float(r["replay_dlogp_max"])
    if not (math.isfinite(d) and d <= PROBE_DLOGP_MAX):
        out.append(f"replay_dlogp_max {d:g} is above {PROBE_DLOGP_MAX:g}")
    return out


def probe_center(grid: dict, records_by_lr: dict) -> dict:
    """Each candidate's verdict and the arm's lr center, from the probe
    runs' ``lifetime_ppo.jsonl`` records (``records_by_lr``: candidate ->
    list of records, ``lifetime_ppo.read``).

    A candidate passes if, in each of the probe's ``judged_updates`` (2 to
    4: update 1 is Adam's first step, a transient), the KL stop did not fire
    before one full epoch completed: ``grad_steps`` is at least
    ``steps_per_epoch(pool_rows, n_minibatches)`` at the center's minibatch
    count. The center is the largest passing candidate. When none passes,
    or only the smallest does, ``center`` is None and ``needs_person`` True:
    a fail at the smallest candidate means the KL check is measuring
    something other than learning. Raises GridError on a missing update or a
    record that cannot be judged: a lr other than its candidate's, a
    nonfinite step, or a replay check above ``PROBE_DLOGP_MAX``.

    Returns ``center``, ``needs_person``, ``levels`` (``ladder_levels``, or
    None), ``reason`` and ``table``, one entry per candidate.
    """
    p = grid["lr_probe"]
    n_mb = int(config(grid, "c00")["values"]["n_minibatches"])
    by_lr = {float(k): v for k, v in records_by_lr.items()}
    judged = list(p["judged_updates"])
    table, bad = [], []
    for lr in (float(c) for c in p["candidates"]):
        if lr not in by_lr:
            raise GridError(f"no probe records for lr {lr:g}")
        by_update = {int(r["update"]): r for r in by_lr[lr]}
        missing = [u for u in range(1, p["updates"] + 1) if u not in by_update]
        if missing:
            raise GridError(f"lr {lr:g}: updates {missing} are not recorded; the probe "
                            f"runs {p['updates']}")
        ups = []
        for u in range(1, p["updates"] + 1):
            r = by_update[u]
            bad += [f"lr {lr:g} update {u}: {x}" for x in _probe_record_problems(lr, r)]
            if "grad_steps" not in r or "pool_rows" not in r:
                continue
            need = steps_per_epoch(r["pool_rows"], n_mb)
            ups.append({"update": u, "judged": u in judged,
                        "grad_steps": int(r["grad_steps"]), "steps_per_epoch": need,
                        "epochs_run": r.get("epochs_run"), "approx_kl": r.get("approx_kl"),
                        "pool_rows": int(r["pool_rows"]),
                        "full_epoch": int(r["grad_steps"]) >= need})
        table.append({"lr": lr, "updates": ups,
                      "passed": all(x["full_epoch"] for x in ups if x["judged"])})
    if bad:
        raise GridError("probe records that cannot be judged: " + "; ".join(bad))
    passing = [t["lr"] for t in table if t["passed"]]
    smallest = min(t["lr"] for t in table)
    if not passing or max(passing) == smallest:
        reason = ("no candidate passed" if not passing else
                  f"only the smallest candidate, {smallest:g}, passed")
        return {"center": None, "needs_person": True, "levels": None, "table": table,
                "reason": (f"{reason}: the probe goes to a person (a fail at {smallest:g} "
                           "means the KL check is measuring something other than learning)")}
    center = max(passing)
    return {"center": center, "needs_person": False, "levels": ladder_levels(center),
            "table": table, "reason": f"the largest passing candidate is {center:g}"}


def probe_records(grid: dict, *, hidden: int, arm: str,
                  save_root: str | Path | None = None) -> dict:
    """The probe runs' records by candidate, read from their save dirs."""
    from hopfield_nav.training import lifetime_ppo
    out = {}
    for r in probe_runs(grid, hidden=hidden, arm=arm, save_root=save_root, stream="-",
                        encoder="-"):
        path = Path(r["save_dir"]) / lifetime_ppo.RECORD_NAME
        if not path.exists():
            raise GridError(f"no probe records at {path}")
        out[r["lr"]] = lifetime_ppo.read(str(path))
    return out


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


def _arm_grid(grid: dict, arm: str, lr_center) -> dict:
    """The grid resolved at ``arm``'s lr center: ``lr_center`` is None (the
    grid is already resolved), one center for every arm, or arm -> center."""
    if lr_center is None:
        _require_resolved(grid, "runs")
        return grid
    if isinstance(lr_center, dict):
        if arm not in lr_center:
            raise GridError(f"no lr center for arm {arm}; got {lr_center}")
        lr_center = lr_center[arm]
    return resolve(grid, lr_center)


def runs(grid: dict, *, hidden: int, stage: str = "tuning", lr_center=None, configs=None,
         selected: dict | None = None, arms=None, stream: str | None = None,
         encoder: str | None = None) -> list[dict]:
    """Every training of one stage, one dict per run: ``run_id``, ``kind``
    (the contract kind the run is planned under: the grid's
    ``contract_kind[stage]``), ``arm``, ``seed``, ``config`` (its id),
    ``values``, ``lr_center``, ``save_dir`` and ``argv``,
    ``train_navigate``'s arguments after ``-m hopfield_nav.train_navigate``.

    ``lr_center`` is each arm's lr probe center: one value for every arm or
    a dict by arm (None if ``grid`` is already resolved). ``stage="tuning"``:
    for each arm, the configurations ``configs`` (ids, or dicts as
    ``tuning_plan`` returns them; default the grid's eleven) at each
    training seed, with the budget. ``stage="final"``: for each arm,
    ``selected[arm]`` (an id or a dict) at each final seed, to the cap. Each
    run saves to ``<run directory>/ckpts`` and passes ``--pm_run_dir <run
    directory>`` (``paths.run_dir``, under PM_ROOT when set).
    """
    from . import paths
    if stage not in STAGES:
        raise GridError(f"stage is 'tuning' or 'final', not {stage!r}")
    arms = list(grid["arms"] if arms is None else arms)
    if stage == "final" and (selected is None or set(arms) - set(selected)):
        raise GridError(f"final runs need a selected configuration for every arm "
                        f"{arms}, got {selected}")
    kind = grid["contract_kind"][stage]
    out = []
    for arm in arms:
        g = _arm_grid(grid, arm, lr_center)
        if stage == "tuning":
            todo = [(config(g, c), seed)
                    for c in (g["configs"] if configs is None else configs)
                    for seed in g["training_seeds"]]
        else:
            todo = [(config(g, selected[arm]), seed) for seed in g["runs"]["final_seeds"]]
        for c, seed in todo:
            rid = run_id(g, hidden=hidden, arm=arm, seed=seed,
                         config_id=c["id"] if stage == "tuning" else None)
            rdir = paths.run_dir(rid)
            save = rdir / g["runs"]["save_dir"]
            argv = train_args(g, c, hidden=hidden, arm=arm, seed=seed, save_dir=str(save),
                              tuning=stage == "tuning", stream=stream, encoder=encoder)
            out.append({"run_id": rid, "kind": kind, "arm": arm, "seed": seed,
                        "config": c["id"], "values": dict(c["values"]),
                        "lr_center": g["resolved"]["lr_center"], "save_dir": str(save),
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
# Scores
# ---------------------------------------------------------------------------

def _tail(records: list[dict], window: float) -> list[dict]:
    recs = sorted(records, key=lambda r: r["update"])
    if not recs:
        raise GridError("no lifetime_ppo records to take a score from")
    return recs[-max(1, math.ceil(round(window * len(recs), 9))):]


def pin_score(records: list[dict], window: float = 0.1) -> float:
    """The mean ``pin_step_frac`` over the last ``window`` of a run's updates
    (at least one), from ``lifetime_ppo.read``."""
    tail = _tail(records, window)
    return sum(float(r["pin_step_frac"]) for r in tail) / len(tail)


def training_scores(grid: dict, records: list[dict]) -> dict[str, float]:
    """A run's training-time score, ``pin``, over the window the grid's
    selection names."""
    return {"pin": pin_score(records, grid["selection"]["pin_window"])}


def budget_record_problems(grid: dict, records: list[dict]) -> list[str]:
    """How a tuning training's records fail to be one whole run to its
    budget: updates contiguous from 1, the last at or past the budget's env
    steps, the one before it under. [] if they are."""
    from hopfield_nav.training import step_targets as step_targets_io
    budget = step_targets_io.parse_target(grid["budget"]["env_steps"])
    ups = [int(r["update"]) for r in records]
    if not ups:
        return ["no records"]
    out = []
    if ups != list(range(1, len(ups) + 1)):
        out.append(f"updates {ups[:3]}...{ups[-3:]} do not run contiguously from 1")
    last = int(records[-1]["cum_env_steps"])
    if last < budget:
        out.append(f"the last update reaches {last} env steps, under the budget {budget}")
    if len(records) > 1 and int(records[-2]["cum_env_steps"]) >= budget:
        out.append(f"the update before the last already reached {records[-2]['cum_env_steps']} "
                   f"env steps, the budget {budget}")
    return out


def _not_tuning(grid: dict, row: dict, training: str) -> list[str]:
    """Why a protocol run's index row is not one of ``training``'s tuning
    protocol runs on a tuning set, or []."""
    import pandas as pd
    from . import testsets

    def na(v):
        return v is None or v is pd.NA or (isinstance(v, float) and math.isnan(v))
    ts = grid["tuning_sets"]
    out = []
    if not na(row.get("final")) and bool(row["final"]):
        out.append("final is True (a test-set run)")
    if not na(row.get("grid")):
        out.append(f"grid point {row['grid']}")
    if na(row.get("protocol_seed")) or testsets.kind_of(int(row["protocol_seed"])) != "tune":
        out.append(f"protocol seed {row.get('protocol_seed')} is not a tuning set's")
    elif int(row["protocol_seed"]) not in ts["protocol_seeds"]:
        out.append(f"protocol seed {row['protocol_seed']} is not one of {ts['protocol_seeds']}")
    if na(row.get("stream")) or int(row["stream"]) != int(ts["stream"]):
        out.append(f"stream {row.get('stream')}, not {ts['stream']}")
    if na(row.get("n_arenas")) or int(row["n_arenas"]) != int(ts["n_arenas"]):
        out.append(f"{row.get('n_arenas')} arenas, not {ts['n_arenas']}")
    if row.get("training_id") != training:
        out.append(f"training {row.get('training_id')}, not {training}")
    if row.get("checkpoint") != grid["runs"]["tuning_checkpoint"]:
        out.append(f"checkpoint {row.get('checkpoint')}, not {grid['runs']['tuning_checkpoint']}")
    return out


def candidate_ids(grid: dict) -> list[str]:
    """Every id an arm's tuning can train: the eleven, each edge's extension
    and stage 2's."""
    ids = [c["id"] for c in grid["configs"]]
    return ids + [f"{c['id']}x" for c in grid["configs"] if c["axis"]] + [grid["stage_2"]["id"]]


def store_scores(grid: dict, *, hidden: int, arm: str, ids=None) -> dict:
    """One arm's scores from the results store, by configuration id, in the
    form ``tuning_plan`` reads.

    For each id (default ``candidate_ids``) whose tuning training has all
    four tuning protocol runs complete in the store (``results.table`` with
    ``tuning=True`` over ``tuning_protocol_ids``): ``acc`` and ``p``, ACC
    and P averaged over the four; ``svn``, each run's success_vs_n averaged
    over N = 1 to the arena count (the area under the curve), averaged over
    the four; ``pin`` (``training_scores``) from the training's
    ``lifetime_ppo.jsonl`` in its save_dir; and ``values``, the axes' values
    read from the training's planned config (each axis's ``config`` key), so
    ``tuning_plan`` can refuse a score that belongs to other values. Ids
    with fewer than four complete protocol runs are left out.

    Raises GridError if any row the store returns is not a tuning protocol
    run on the grid's tuning sets; if a protocol run has other than one ACC
    and one P row, or success_vs_n at other than positions 1 to the arena
    count; if a NaN would enter a mean; if the training's manifest is not
    under the tuning kind (``contract_kind["tuning"]``); or if its records
    are not one whole run to the budget (``budget_record_problems``).
    """
    from hopfield_nav.training import lifetime_ppo
    from . import results, store
    seed = int(grid["training_seeds"][0])
    want = {}
    for cid in (candidate_ids(grid) if ids is None else ids):
        tid = run_id(grid, hidden=hidden, arm=arm, seed=seed, config_id=cid)
        want[cid] = (tid, tuning_protocol_ids(grid, tid))
    pids = [p for _, ps in want.values() for p in ps]
    df = results.table(tuning=True, run_id=pids)
    df = df[df["metric"].isin(["ACC", "P", "success_vs_n"])]
    training_of = {p: tid for tid, ps in want.values() for p in ps}
    bad = []
    for row in df.drop_duplicates("run_id").to_dict("records"):
        why = _not_tuning(grid, row, training_of.get(row["run_id"], "?"))
        if why:
            bad.append(f"{row['run_id']}: " + ", ".join(why))
    if bad:
        raise GridError("not tuning protocol runs on the tuning sets: " + "; ".join(bad))
    n = int(grid["tuning_sets"]["n_arenas"])
    kind = grid["contract_kind"]["tuning"]
    out = {}
    for cid, (tid, ps) in want.items():
        rows = df[df["run_id"].isin(ps)]
        if set(rows["run_id"]) != set(ps):
            continue
        per_run = {}
        for pid in ps:
            r = rows[rows["run_id"] == pid]
            got = {m: r[r["metric"] == m]["value"].astype(float) for m in ("ACC", "P")}
            if len(got["ACC"]) != 1 or len(got["P"]) != 1:
                raise GridError(f"{pid}: {len(got['ACC'])} ACC and {len(got['P'])} P rows, "
                                "not one each")
            svn = r[r["metric"] == "success_vs_n"]
            pos = sorted(int(x) for x in svn["position"].dropna())
            if len(pos) != len(svn) or pos != list(range(1, n + 1)):
                raise GridError(f"{pid}: success_vs_n at positions "
                                f"{pos + ['NA'] * (len(svn) - len(pos))}, not 1 to {n}")
            per_run[pid] = {"acc": float(got["ACC"].iloc[0]), "p": float(got["P"].iloc[0]),
                            "svn": float(svn["value"].astype(float).mean(skipna=False))}
        mean = {}
        for k in ("acc", "p", "svn"):
            vals = [per_run[pid][k] for pid in ps]
            if not all(math.isfinite(v) for v in vals):
                raise GridError(f"{tid}: {k} is not finite in every tuning protocol run: "
                                f"{vals}")
            mean[k] = sum(vals) / len(vals)
        m = store.read_manifest(tid)
        got_kind = (m.get("contract") or {}).get("kind")
        if got_kind != kind:
            raise GridError(f"{tid}: planned under contract kind {got_kind!r}, not {kind!r}")
        cfg = store._flatten(m.get("config"))
        missing = [a["config"] for a in grid["axes"] if a["config"] not in cfg]
        if missing or not cfg.get("save_dir"):
            raise GridError(f"{tid}: the planned config lacks {missing or ['save_dir']}")
        path = Path(cfg["save_dir"]) / lifetime_ppo.RECORD_NAME
        if not path.exists():
            raise GridError(f"{tid}: no training records at {path}")
        recs = lifetime_ppo.read(str(path))
        problems = budget_record_problems(grid, recs)
        if problems:
            raise GridError(f"{tid}: {path}: " + "; ".join(problems))
        out[cid] = {**mean, **training_scores(grid, recs),
                    "values": {a["knob"]: cfg[a["config"]] for a in grid["axes"]},
                    "training": tid, "protocol_runs": sorted(ps)}
    return out


# ---------------------------------------------------------------------------
# Selection, the edge rule and stage 2
# ---------------------------------------------------------------------------

# Comparisons "within the margin" allow this much float error, so a score
# exactly the margin below the best is tied with it.
_EPS = 1e-9


def select(grid: dict, scores: dict, ids=None) -> str:
    """The selection rule over ``ids`` (default every scored id).

    ``scores[id]`` holds ``acc`` (ACC at 10 arenas), ``p`` (P), ``svn``
    (the mean of success_vs_n over N = 1 to 10) and ``pin``
    (``training_scores``), each averaged as the grid's selection says. The
    ids within the margin of the best ACC tie; among them those within the
    margin of the best P; among them those within the margin of the best
    svn; among them the lowest pin, compared exactly; then the center if it
    is left; then the lowest id as a string.
    """
    ids = sorted(scores if ids is None else ids)
    if not ids:
        raise GridError("nothing to select from")
    for i in ids:
        if i not in scores:
            raise GridError(f"configuration {i} has no score")
        for k in SCORE_KEYS:
            v = scores[i].get(k)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                raise GridError(f"configuration {i}: {k} = {v!r} is not a finite number")
    m = float(grid["selection"]["margin"])
    tied = list(ids)
    for k in MARGIN_KEYS:
        best = max(scores[i][k] for i in tied)
        tied = [i for i in tied if scores[i][k] >= best - m - _EPS]
    low = min(scores[i]["pin"] for i in tied)
    tied = [i for i in tied if scores[i]["pin"] == low]
    center = grid["configs"][0]["id"]
    return center if center in tied else min(tied)


def _same_values(a: dict, b: dict) -> bool:
    if set(a) != set(b):
        return False
    for k in a:
        x, y = a[k], b[k]
        if isinstance(x, bool) or isinstance(y, bool) or _is_placeholder(x) or _is_placeholder(y):
            if x != y:
                return False
        elif float(x) != float(y):
            return False
    return True


def _check_values(scores: dict, known: dict) -> None:
    """Every score of a configuration the plan names carries that
    configuration's values."""
    for i, c in known.items():
        if i not in scores:
            continue
        got = scores[i].get("values")
        if not isinstance(got, dict):
            raise GridError(f"configuration {i}: the score carries no values")
        if not _same_values(got, c["values"]):
            raise GridError(f"configuration {i}: the score is for values {got}, but the "
                            f"plan's {i} is {c['values']}")


def axis_winners(grid: dict, scores: dict, known: dict) -> dict:
    """Each axis's winner: the selection rule over the center and the axis's
    configurations among ``known`` (id -> configuration, its extension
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
    if any(_same_values(c["values"], vals) for c in known.values()):
        return None
    return {"id": grid["stage_2"]["id"], "axis": None, "values": vals, "stage": 2,
            "winners": win}


def tuning_plan(grid: dict, scores: dict) -> dict:
    """Where one arm's tuning stands, from the scores of what it has run.

    ``grid`` is resolved at the arm's lr center; ``scores`` maps an id to
    its score (``store_scores``), with its configuration's values. Returns
    ``run``, the configurations still to train and score (the grid's
    eleven, then each extension the edge rule adds, one at a time, then
    stage 2's), and, once ``run`` is empty, ``selected``: the arm's final
    configuration (a dict). Also ``stage_1`` (the one-axis selection after
    the last extension), ``extensions`` (in the order the rule added them),
    ``at_unextended_edge`` (True when ``stage_1`` sits at an edge that has
    an extension the rule never ran, because it had already extended the
    axis at its other edge), ``combined`` (a dict or None) and ``known`` (every
    configuration the plan has called for, by id).

    The edge rule, per axis: after each selection, if the selected
    configuration sits at an edge of an axis not yet extended and that
    edge has an extension, the extension runs and selection is redone over
    everything run so far. A selection at the center, at an edge with no
    extension, or on an axis already extended (its extension included) ends
    the rule, so each axis is extended at most once.

    Scores of ids the plan has not called for are ignored. A score whose
    values are not those of the configuration the plan names under its id
    is refused (GridError): stage 2's values follow from earlier scores, so
    a cmb score left from before an earlier score changed would otherwise
    be read as the new cmb's.
    """
    _require_resolved(grid, "tuning_plan")
    stage1 = list(grid["configs"])
    known = {c["id"]: c for c in stage1}
    out = {"run": [], "selected": None, "stage_1": None, "extensions": [],
           "at_unextended_edge": False, "combined": None, "known": known}
    missing = [c for c in stage1 if c["id"] not in scores]
    if missing:
        out["run"] = missing
        return out
    extended = set()
    while True:
        _check_values(scores, known)
        s1 = select(grid, scores, list(known))
        c = known[s1]
        if c["axis"] is None or c["axis"] in extended:
            break
        ext = extension(grid, c)
        if ext is None:
            break
        extended.add(c["axis"])
        known[ext["id"]] = ext
        out["extensions"].append(ext)
        if ext["id"] not in scores:
            out["run"] = [ext]
            return out
    out["stage_1"] = known[s1]
    # An edge whose axis the rule extended from its other edge: this edge
    # has an extension that never ran.
    edge_ext = (extension(grid, c) if c["axis"] in extended and not c.get("extends")
                else None)
    out["at_unextended_edge"] = edge_ext is not None and edge_ext["id"] not in known
    cmb = combined(grid, scores, known)
    if cmb is None:
        out["selected"] = known[s1]
        return out
    known[cmb["id"]] = cmb
    out["combined"] = cmb
    if cmb["id"] not in scores:
        out["run"] = [cmb]
        return out
    _check_values(scores, known)
    out["selected"] = known[select(grid, scores, [s1, cmb["id"]])]
    return out


def _lr_centers(values: list[str]):
    """``--lr_center`` values: one number for every arm, or ARM=NUMBER each."""
    if not values:
        return None
    if len(values) == 1 and "=" not in values[0]:
        return float(values[0])
    out = {}
    for v in values:
        if "=" not in v:
            raise GridError(f"--lr_center {v}: give one number, or ARM=NUMBER for each arm")
        arm, x = v.split("=", 1)
        out[arm] = float(x)
    return out


def _main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--grid", default=str(GRID_PATH))
    ap.add_argument("--args", metavar="CONFIG", default=None,
                    help="print this configuration's train_navigate arguments")
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--arm", default=None, help="one arm (default: each arm where it applies)")
    ap.add_argument("--seed", type=int, default=None, help="default: the tuning seed")
    ap.add_argument("--save_dir", default="SAVE_DIR")
    ap.add_argument("--final", action="store_true", help="no tuning budget")
    ap.add_argument("--lr_center", action="append", default=[], metavar="[ARM=]LR",
                    help="the lr probe's center, for every arm or per arm")
    ap.add_argument("--runs", choices=list(STAGES), default=None,
                    help="print every run of the stage: id, kind and command")
    ap.add_argument("--select", action="append", default=[], metavar="ARM=CONFIG",
                    help="with --runs final: the arm's selected configuration")
    ap.add_argument("--probe", action="store_true",
                    help="print the lr probe's runs (measurements, not store runs)")
    ap.add_argument("--probe_center", action="store_true",
                    help="read the lr probe's records and print each arm's verdicts, "
                         "center and levels; exits 1 when an arm's probe goes to a person")
    ap.add_argument("--save_root", default=None,
                    help="the lr probe's directory (default: the grid's, under the store)")
    ap.add_argument("--plan", action="store_true",
                    help="one arm's tuning plan and selection from the store's scores "
                         "(needs --arm and --lr_center)")
    a = ap.parse_args(argv)
    grid = load(a.grid)
    arms = [a.arm] if a.arm else list(grid["arms"])
    if a.probe:
        for arm in arms:
            for r in probe_runs(grid, hidden=a.hidden, arm=arm, save_root=a.save_root):
                print(f"{arm} lr={r['lr']:g}  "
                      + shlex.join(["python", "-m", "hopfield_nav.train_navigate", *r["argv"]]))
        return 0
    if a.probe_center:
        code = 0
        for arm in arms:
            res = probe_center(grid, probe_records(grid, hidden=a.hidden, arm=arm,
                                                   save_root=a.save_root))
            for t in res["table"]:
                steps = ", ".join(f"u{u['update']}{'' if u['judged'] else '*'} "
                                  f"{u['grad_steps']}/{u['steps_per_epoch']}"
                                  for u in t["updates"])
                print(f"{arm} lr={t['lr']:g} {'pass' if t['passed'] else 'fail'} ({steps})")
            if res["needs_person"]:
                print(f"{arm} NO CENTER: {res['reason']}")
                code = 1
            else:
                print(f"{arm} center {res['center']:g}  levels "
                      + json.dumps({k: float(f"{v:g}") for k, v in res["levels"].items()}))
        print("(* update 1, not judged: Adam's first step is a transient)")
        return code
    centers = _lr_centers(a.lr_center)
    if a.plan:
        if a.arm is None or centers is None:
            raise GridError("--plan needs --arm and --lr_center")
        g = _arm_grid(grid, a.arm, centers)
        scores = store_scores(grid, hidden=a.hidden, arm=a.arm)
        plan = tuning_plan(g, scores)
        for cid, sc in sorted(scores.items()):
            print(f"{cid:<5} acc={sc['acc']:.4f} p={sc['p']:.4f} svn={sc['svn']:.4f} "
                  f"pin={sc['pin']:.4f}")
        print("extensions: " + (" ".join(e["id"] for e in plan["extensions"]) or "none"))
        if plan["stage_1"] is not None:
            print(f"one-axis selection: {plan['stage_1']['id']}"
                  + ("  (at_unextended_edge: its axis was extended on the other side)"
                     if plan["at_unextended_edge"] else ""))
        if plan["combined"] is not None:
            print(f"stage 2: cmb {json.dumps(plan['combined']['values'])}")
        if plan["run"]:
            print("to run: " + " ".join(c["id"] for c in plan["run"]))
        else:
            print(f"selected: {plan['selected']['id']} {json.dumps(plan['selected']['values'])}")
        return 0
    if a.runs:
        sel = dict(x.split("=", 1) for x in a.select) if a.select else None
        for r in runs(grid, hidden=a.hidden, stage=a.runs, lr_center=centers, selected=sel,
                      arms=arms):
            print(f"{r['run_id']}  {r['kind']}  "
                  + shlex.join(["python", "-m", "hopfield_nav.train_navigate", *r["argv"]]))
        return 0
    if a.args:
        arm = a.arm or "xi"
        g = _arm_grid(grid, arm, centers)
        seed = a.seed if a.seed is not None else grid["training_seeds"][0]
        print(shlex.join(["python", "-m", "hopfield_nav.train_navigate",
                          *train_args(g, a.args, hidden=a.hidden, arm=arm, seed=seed,
                                      save_dir=a.save_dir, tuning=not a.final)]))
        return 0
    knobs = [x["knob"] for x in grid["axes"]]
    print(f"{grid['name']} v{grid['version']} sha256 {sha256(a.grid)[:12]}  "
          f"{len(grid['configs'])} configurations, budget {grid['budget']['env_steps']} "
          f"each, arms {grid['arms']}, training seeds {grid['training_seeds']}, "
          f"lr probe candidates {grid['lr_probe']['candidates']}")
    print("id   axis            " + " ".join(f"{k:>15}" for k in knobs))
    for c in grid["configs"]:
        print(f"{c['id']:<4} {str(c['axis'] or '-'):<15} "
              + " ".join(f"{c['values'][k]:>15}" if isinstance(c["values"][k], str)
                         else f"{c['values'][k]:>15g}" for k in knobs))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
