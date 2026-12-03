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

    python -m analysis.paper_memory.ppo_grid                    # the grid as a table
    python -m analysis.paper_memory.ppo_grid --args c00 --hidden 512 --arm xi \\
        --seed 42 --save_dir /path/to/run                       # one tuning run's arguments
"""
from __future__ import annotations

import argparse
import hashlib
import json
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
    if problems:
        raise GridError(f"{path}: " + "; ".join(problems))
    return grid


def configs(grid: dict | None = None) -> list[dict]:
    return list((grid or load())["configs"])


def config(grid: dict, config_id: str) -> dict:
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


def train_args(grid: dict, config_id: str, *, hidden: int, arm: str, seed: int,
               save_dir: str, tuning: bool = True, stream: str | None = None,
               encoder: str | None = None) -> list[str]:
    """``train_navigate``'s arguments (after ``-m hopfield_nav.train_navigate``)
    for one configuration: base_args with the placeholders filled, the arm's
    input flags, the configuration's knobs and, for a tuning run, the budget.

    ``stream`` defaults to the store's stream file for ``seed``. A final run
    is ``tuning=False`` with the selected configuration.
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


def describe(grid: dict, config_id: str, path: Path | str = GRID_PATH) -> dict:
    """What a run records about where its configuration came from."""
    return {"name": grid["name"], "version": grid["version"], "sha256": sha256(path),
            "config": config_id, "values": config(grid, config_id)["values"]}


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
    a = ap.parse_args(argv)
    grid = load(a.grid)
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
