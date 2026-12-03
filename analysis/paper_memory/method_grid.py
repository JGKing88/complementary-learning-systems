"""The in-weights agents' tuning grid for the continual-learning methods (B10).

Runbook 4.2, step 2 of "Runs, in order": every method's old grid, the 58
configurations of `analysis/continual/run_wave_prev.sh` lines 101-185, run on
the in-weights agent at 10 arenas, 100 and 200 episodes per arena, without
and with xi, 2 tuning seeds, on the tuning sets. Runbook 7.4 asks for the grid
to be committed before any tuning result exists, which is what
`grids/inweights_methods_grid_v1.json` is: the old configurations verbatim
(tag and arguments as the script launched them), what each means on the new
agent, which knobs carry over, which have no meaning and what replaces them,
and the configurations not ported.

Nothing here adds a configuration. The file's `configs` are checked against
the script itself by `expand_old_grid`, which runs the script's lines with a
stub `launch` and one seed, so the JSON cannot drift from what the old suite
ran.

    python -m analysis.paper_memory.method_grid          # print the grid
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
GRID_PATH = Path(__file__).resolve().parent / "grids" / "inweights_methods_grid_v1.json"
OLD_SCRIPT = "analysis/continual/run_wave_prev.sh"
OLD_LINES = (101, 185)

#: The old script's family letters, by what they tune.
FAMILIES = {
    "A": "naive SGD: lr, optimizer reset, epochs",
    "R": "naive SGD at the shared base settings (the matched reference)",
    "B": "experience replay",
    "C": "online EWC",
    "F": "synaptic intelligence",
    "D": "CLEAR",
    "E": "DER++",
    "G": "LwF",
    "M": "multi-head",
    "N": "XdG",
    "N2": "XdG + SI",
    "J": "hypernetwork",
}

# The shell around lines 101-185 that the expansion needs: one seed, the
# script's BASE array, and a `launch` that prints instead of starting a job.
_PRELUDE = r'''
SEEDS=1
CKPT=CKPT
BASE=(--load_checkpoint "$CKPT" --lr 1e-3 --epochs 1 --n_minibatches 1 --batch_envs 1)
launch () { local tag="$1"; shift; printf '%s' "$tag"; printf '\t%s' "$@"; printf '\n'; }
'''


def old_lines(repo: Path = REPO) -> str:
    lines = (repo / OLD_SCRIPT).read_text().splitlines(keepends=True)
    a, b = OLD_LINES
    return "".join(lines[a - 1:b])


def old_lines_sha256(repo: Path = REPO) -> str:
    return hashlib.sha256(old_lines(repo).encode()).hexdigest()


def expand_old_grid(repo: Path = REPO) -> list[dict]:
    """Every configuration lines 101-185 launch, at one seed, in order:
    `{"old_tag": tag without its _s1, "old_args": [args without --seed]}`."""
    out = subprocess.run(["bash", "-c", _PRELUDE + old_lines(repo)],
                         capture_output=True, text=True, check=True).stdout
    rows = []
    for line in out.splitlines():
        tag, *args = line.split("\t")
        if not tag.endswith("_s1"):
            raise ValueError(f"unexpected tag {tag!r}")
        i = args.index("--seed")
        if args[i + 1] != "1":
            raise ValueError(f"{tag}: seed {args[i + 1]!r}")
        del args[i:i + 2]
        rows.append({"old_tag": tag[:-3], "old_args": args})
    return rows


def family_of(tag: str) -> str:
    head = tag.split("_", 1)[0]
    if head not in FAMILIES:
        raise ValueError(f"unknown family in {tag!r}")
    return head


def semantics(old_args: list[str]) -> dict:
    """What one old configuration asks for, read off its arguments: the
    method and its arguments, the policy (arch and XdG gating), and the
    optimizer knobs. Every flag the script used is accounted for; an unknown
    one raises."""
    out = {"method": "none", "method_args": {}, "arch": "rnn",
           "xdg_gating": None, "hnet_base": None, "lr": None, "epochs": None,
           "n_minibatches": None, "batch_envs": None,
           "reset_optimizer_each_block": False}
    a = list(old_args)
    i = 0
    while i < len(a):
        flag = a[i]
        if flag == "--reset_optimizer_each_block":
            out["reset_optimizer_each_block"] = True
            i += 1
            continue
        val = a[i + 1]
        if flag == "--load_checkpoint":
            pass
        elif flag == "--lr":
            out["lr"] = float(val)
        elif flag == "--epochs":
            out["epochs"] = int(val)
        elif flag == "--n_minibatches":
            out["n_minibatches"] = int(val)
        elif flag == "--batch_envs":
            out["batch_envs"] = int(val)
        elif flag == "--method":
            out["method"] = val
        elif flag == "--method_args":
            out["method_args"] = dict(kv.split("=", 1) for kv in val.split(","))
        elif flag == "--arch":
            out["arch"] = val
        elif flag == "--xdg_gating":
            out["xdg_gating"] = float(val)
        elif flag == "--hnet_base":
            out["hnet_base"] = val
        else:
            raise ValueError(f"unknown flag {flag!r} in {old_args}")
        i += 2
    return out


def load(path: Path = GRID_PATH) -> dict:
    return json.loads(Path(path).read_text())


def configs(grid: dict | None = None, *, ported_only: bool = True,
            dedupe: bool = False) -> list[dict]:
    """The grid's configurations. `ported_only` drops the ones with no
    in-weights method (the hypernetwork). `dedupe` drops a configuration
    that is identical to an earlier one (`duplicate_of`)."""
    grid = grid or load()
    out = []
    for c in grid["configs"]:
        if ported_only and not c["ported"]:
            continue
        if dedupe and c.get("duplicate_of"):
            continue
        out.append(c)
    return out


def method_kwargs(config: dict) -> dict:
    """The arguments `build_method` takes for this configuration, as raw
    strings (it coerces them to each argument's type)."""
    return dict(config["method_args"])


def runner_for(config: dict, agent, *, seed: int, n_tasks: int):
    """`(policy, CloneRunner)` for one configuration on a loaded in-weights
    agent: the method built with the run's seed, the policy wrapped for
    multi-head or XdG (with `n_tasks` arenas), and the optimizer knobs."""
    from hopfield_nav.continual.base import build_method
    from hopfield_nav.policy.isolate import isolate_nav
    from hopfield_nav.training.clone_methods import CloneRunner
    if not config["ported"]:
        raise ValueError(f"{config['id']} is not ported: {config.get('why')}")
    policy = isolate_nav(agent, config["arch"], n_tasks,
                         gating=config["xdg_gating"] or 0.8, seed=seed)
    method = build_method(config["method"], seed=seed, **method_kwargs(config))
    runner = CloneRunner(policy, method, lr=config["lr"], epochs=config["epochs"],
                         n_minibatches=config["n_minibatches"],
                         max_grad_norm=load()["fixed"]["max_grad_norm"],
                         reset_optimizer_each_block=config["reset_optimizer_each_block"])
    return policy, runner


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--all", action="store_true",
                   help="include configurations not ported")
    a = p.parse_args(argv)
    grid = load()
    for c in configs(grid, ported_only=not a.all):
        extra = ""
        if c.get("duplicate_of"):
            extra = f"  (= {c['duplicate_of']})"
        if not c["ported"]:
            extra = f"  NOT PORTED: {c['why']}"
        args = ",".join(f"{k}={v}" for k, v in c["method_args"].items())
        print(f"{c['id']:<34} {c['arch']:<9} {c['method']:<10} "
              f"lr={c['lr']:g} ep={c['epochs']} rst={int(c['reset_optimizer_each_block'])}"
              f" {('g=' + str(c['xdg_gating'])) if c['xdg_gating'] else ''} {args}{extra}")
    n = grid["counts"]
    print(f"{n['old']} old configurations, {n['ported']} ported, "
          f"{n['ported_distinct']} distinct", file=sys.stderr)
    return 0


__all__ = ["FAMILIES", "GRID_PATH", "configs", "expand_old_grid", "family_of",
           "load", "method_kwargs", "old_lines_sha256", "runner_for", "semantics"]

if __name__ == "__main__":
    raise SystemExit(main())
