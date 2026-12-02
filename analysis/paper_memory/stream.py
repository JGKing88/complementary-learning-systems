"""Agent-HaSH's arena stream, exported once and read by every model (B2).

Runbook §3.1. Every model in the comparison trains on the arenas Agent-HaSH's
run ``navigate_embw_E4a95m2p_gseh`` trained on, update by update. The run did
not save them (``world.json`` keeps only the last update's 20), so ``export``
replays the run's refresher from its seed and generator flags:

1. ``setup_worlds_declared``, the function the run called, draws the initial
   train arenas and the validation set with ``generate_split``.
2. ``Refresher.maybe_refresh(u)`` runs for u = 1..1000 in draw-only mode
   (``worlds=None``), the mode the run's own preflight uses. Each trait's
   values come from ``trait_rng(seed, trait, u)`` and the accumulated
   ``split.used``, and nothing training does enters.

Neither step needs the scaffold. The draws read only ``Npos`` and ``lambdas``,
the cosine diagnostic is skipped when ``encoded_Phi`` is unset, and
``fit_env_assoc`` returns before touching the scaffold under
``--static-vectorhash``, so an unbuilt ``VectorHash(cfg.vectorhash)`` stands in
for it. The replay takes about 15 seconds on 2 CPUs.

Which arenas update u used. The training loop calls ``maybe_refresh(u)`` at the
top of update u, before its rollouts, and ``Cadence.due`` fires on
``u % n == 0``. The run refreshes place, wall and goal with ``n = 1``, so
update 1 already trains on tick 1's draw: the initial draw is recorded in
``split.used`` but no update trains on it. Line u of the file is
``split.train`` after tick u. The initial draw goes into the sidecar as
``initial_arenas``.

The exploit or explore regime of each arena is not in the stream. The run
assigns it with ``np.random.permutation`` on the global numpy generator
(``train_navigate.py``, ``--regime_assignment shuffle``), which the policy's
own sampling also advances, so it cannot be replayed without training. Only
Agent-HaSH's training used regimes.

``export`` refuses to write a stream unless the replay reproduces the run's
``world.json``: its train arenas against the replay's line at the same tick,
and its validation arenas, goal cell partition and whole ``used`` union
against the replay's.

    scripts/pm stream export --seed 42 --out /path/to/scratch
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import warnings
from pathlib import Path

from cls_paths import checkpoints_dir
from hopfield_nav.evaluation.checkpoint_io import cfg_from_checkpoint
from hopfield_nav.training.refresh import Cadence, Refresher
from hopfield_nav.training.world_setup import setup_worlds_declared
from hopfield_nav.world.arena_stream import (ArenaSpec, ArenaStream,
                                             content_digest, line_of,
                                             read_hash_log, spec_content_digest,
                                             specs_hash, write_stream)
from hopfield_nav.world.generate import build_envs
from hopfield_nav.world.scaffold import VectorHash

from . import paths

SOURCE_RUN = "navigate_embw_E4a95m2p_gseh"
N_UPDATES = 1000
LIFETIME_ARENAS = 10

# The config fields the replay reads, and the flag that sets each in the run's
# argv. `export` checks the two records agree before trusting either.
GENERATOR_FLAGS = {
    "seed": "--seed", "env_generator": "--env_generator",
    "place_region": "--place_region", "wall_seeds": "--wall_seeds",
    "place_margin": "--place_margin", "goal_val_frac": "--goal_val_frac",
    "refresh_place": "--refresh_place", "refresh_wall": "--refresh_wall",
    "refresh_goal": "--refresh_goal", "envs_per_world": "--envs_per_world",
    "num_worlds": "--num_worlds", "num_val_envs": "--num_val_envs",
    "env.size": "--size", "env.wall_resolution": "--wall_resolution",
    "env.distal_amp": "--distal_amp", "vectorhash.lambdas": "--lambdas",
}

REGIME_NOTE = (
    "not in the stream: train_navigate assigns exploit/explore per update with "
    "np.random.permutation on the global numpy generator (--regime_assignment "
    "shuffle), which training also advances, so only Agent-HaSH's own "
    "training used regimes")


class StreamMismatch(RuntimeError):
    """The replay does not reproduce the run's world.json."""


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------

def stream_path(seed: int, out_dir=None) -> Path:
    return Path(out_dir or paths.streams_dir()) / f"stream_{int(seed)}.jsonl.gz"


class NotFinal(ValueError):
    """A stream checked against a run that had not finished, in the store."""


def in_store(path) -> bool:
    """Whether ``path`` is a file in the store's ``streams/`` directory."""
    return Path(path).resolve().parent == paths.streams_dir().resolve()


def check_final(meta: dict, path) -> None:
    """Refuse a stream in the store unless its world.json check was final.

    ``world_check.final`` is False when the source run was still training at
    export, so only a prefix of the stream was compared with its world.json.
    Such a file may sit in scratch, with a warning, but never in the store.
    """
    check = meta.get("world_check") or {}
    final = check.get("final")
    if in_store(path) and final is not True:
        raise NotFinal(
            f"{path}: its world.json check is not final (checked to update "
            f"{check.get('ticks')}), so it cannot be in the store. Re-export "
            "it once the source run has finished.")
    if final is False:
        warnings.warn(f"{path} was checked against its source run's world.json "
                      f"only to update {check.get('ticks')}; the run had not "
                      "finished", stacklevel=3)


class Stream(ArenaStream):
    """A stream file (``hopfield_nav/world/arena_stream.py``), found by seed.

    ``update(u)`` (1-indexed; update u > n reads line ((u - 1) mod n) + 1),
    ``lifetimes(u)``, ``update_hash(u)``, ``content_digest(u)``,
    ``check_built(u, envs, offsets)`` and ``used(trait)`` come from
    ``ArenaStream``.
    """

    @classmethod
    def load(cls, seed: int, path=None) -> "Stream":
        """The stream of ``seed`` from the store, or from ``path``.

        Refuses a store file whose world.json check was not final
        (``check_final``).
        """
        s = cls.read(path or stream_path(seed))
        if s.seed is not None and s.seed != int(seed):
            raise ValueError(f"{s.path} holds the stream of seed {s.seed}, "
                             f"not {seed}")
        check_final(s.meta, s.path)
        return s


def to_env_spec(spec: ArenaSpec):
    """The generator's ``EnvSpec`` (wall seed, size, offset, goal).

    Building an env from it needs an ``EnvConfig`` with the spec's wall
    resolution and panorama amplitude; ``spec.env_config(env_cfg)`` checks that
    and sets the size.
    """
    return spec.to_env_spec()


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------

def source_run_dir(seed: int) -> Path:
    return checkpoints_dir() / f"{SOURCE_RUN}_s{int(seed)}"


def _get(cfg, dotted: str):
    obj = cfg
    for part in dotted.split("."):
        obj = getattr(obj, part)
    return obj


def _argv_values(argv: list[str], flag: str):
    """The tokens after ``flag`` up to the next flag, or None if absent."""
    if flag not in argv:
        return None
    # The last occurrence, because that is the one argparse keeps.
    i = len(argv) - argv[::-1].index(flag)
    vals = []
    while i < len(argv) and not argv[i].startswith("--"):
        vals.append(argv[i])
        i += 1
    return vals


def check_argv(run: dict, cfg) -> list[str]:
    """Every generator field on which the run's argv and config disagree.

    Every flag must be in the argv. A missing one would have taken the
    parser's default, which this module cannot read (it may not import the
    training CLI), so the two records could not be checked against each other.
    """
    argv = list(run.get("argv") or [])
    bad = []
    for field, flag in GENERATOR_FLAGS.items():
        want = _get(cfg, field)
        vals = _argv_values(argv, flag)
        if vals is None:
            bad.append(f"{flag} is not in the argv (config has {want!r})")
            continue
        if isinstance(want, bool):
            ok = want is True and vals == []
        elif isinstance(want, list):
            ok = [type(w)(v) for w, v in zip(want, vals)] == want and len(vals) == len(want)
        else:
            ok = len(vals) == 1 and type(want)(vals[0]) == want
        if not ok:
            bad.append(f"{flag}: argv {vals}, config {want!r}")
    return bad


def replay(cfg, n_updates: int = N_UPDATES):
    """Replay the run's draws without training.

    Returns ``(initial, lines, split)``: the initial draw's specs, one list of
    ``ArenaSpec`` per update (``split.train`` after ``maybe_refresh(u)``), and
    the split as it stands after the last update.
    """
    cadence = Cadence.from_config(cfg)
    if not cadence:
        raise ValueError("the run has no refresh cadence, so every update "
                         "trains on the initial draw; there is no stream")
    if not cfg.vectorhash.static_vectorhash:
        raise ValueError("the replay builds no scaffold, which only a "
                         "--static-vectorhash run can do without")
    field = VectorHash(cfg.vectorhash)          # no scaffold; see module docstring
    _, _, split = setup_worlds_declared(cfg, field)
    initial = [ArenaSpec.from_env_spec(s, cfg.env) for s in split.train]
    runner = Refresher(cadence, split, None, cfg.env, cfg.agent.movement_mode,
                       int(cfg.seed))
    lines = []
    for u in range(1, int(n_updates) + 1):
        runner.maybe_refresh(u)
        lines.append([ArenaSpec.from_env_spec(s, cfg.env) for s in split.train])
    return initial, lines, split


def _used_json(used: dict) -> dict:
    return {
        "place": sorted([int(o[0]), int(o[1]), int(s)] for o, s in used["place"]),
        "wall": sorted(int(s) for s in used["wall"]),
        "goal": sorted([int(c[0]), int(c[1])] for c in used["goal"]),
        "size": sorted(int(s) for s in used["size"]),
    }


def check_world(world: dict, cfg, initial, lines) -> dict:
    """Compare the replay with a run's ``world.json``, field by field.

    ``world.json`` is rewritten at every checkpoint, so for a run still
    training it holds tick k < 1000. The check then compares line k, and the
    used union over the initial draw and lines 1..k.
    """
    from hopfield_nav.world.spec import GeneratedSplit

    w = world["split"]
    ticks = int(w["diagnostics"]["refresh"]["ticks"])
    if not 1 <= ticks <= len(lines):
        raise StreamMismatch(f"world.json records {ticks} refresh ticks, the "
                             f"replay has {len(lines)}")
    diffs = []
    rec = w["train"]
    mine = lines[ticks - 1]
    if len(rec) != len(mine):
        diffs.append(f"world.json has {len(rec)} train arenas, line {ticks} "
                     f"has {len(mine)}")
    for i, (r, a) in enumerate(zip(rec, mine)):
        aj = a.to_json()
        for k in ("wall_seed", "size", "offset", "goal"):
            if r[k] != aj[k]:
                diffs.append(f"arena {i} {k}: world.json {r[k]}, replay {aj[k]}")
    # The two fields world.json does not record per arena come from the run's
    # env config, the one place the run kept them.
    for k in ("wall_resolution", "distal_amp"):
        bad = {getattr(a, k) for a in mine} - {getattr(cfg.env, k)}
        if bad:
            diffs.append(f"{k}: replay {sorted(bad)}, run config {getattr(cfg.env, k)}")

    split = GeneratedSplit.from_json(w)
    used = {t: set() for t in ("place", "wall", "goal", "size")}
    for arenas in [initial] + list(lines[:ticks]):
        for a in arenas:
            used["place"].add((a.offset, a.size))
            used["wall"].add(a.wall_seed)
            used["goal"].add(a.goal)
            used["size"].add(a.size)
    mine_used, rec_used = _used_json(used), _used_json(split.used)
    for t in mine_used:
        if mine_used[t] != rec_used[t]:
            only_r = len(set(map(json.dumps, rec_used[t])) - set(map(json.dumps, mine_used[t])))
            only_m = len(set(map(json.dumps, mine_used[t])) - set(map(json.dumps, rec_used[t])))
            diffs.append(f"used[{t}]: {only_r} values only in world.json, "
                         f"{only_m} only in the replay")
    if diffs:
        raise StreamMismatch(
            f"the replay does not reproduce world.json at tick {ticks}:\n    "
            + "\n    ".join(diffs[:40]))
    return {"ticks": ticks, "final": ticks == len(lines),
            "line_compared": ticks, "train_equal": True, "used_equal": True,
            "n_used": {t: len(v) for t, v in mine_used.items()},
            "world_spec_hash": world.get("spec_hash")}


def _git_sha() -> str | None:
    root = Path(__file__).resolve().parents[2]
    try:
        return subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"],
                              capture_output=True, text=True, check=True,
                              timeout=10).stdout.strip()
    except Exception:
        # A code snapshot (scripts/snapshot_code.sh) has no .git; it records
        # its commit as JSON in GIT_COMMIT instead.
        marker = root / "GIT_COMMIT"
        if not marker.exists():
            return None
        return json.loads(marker.read_text()).get("sha")


def _sha256(path) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def export(seed: int, out_dir=None, *, run_dir=None,
           n_updates: int | None = None) -> dict:
    """Replay seed ``seed``'s run, check it against ``world.json``, write it.

    Writes ``stream_<seed>.jsonl.gz`` and ``stream_<seed>.meta.json`` into
    ``out_dir`` (default ``paths.streams_dir()``) and returns the meta. One
    line per update of the run (1,000 for Agent-HaSH's); ``n_updates``, if
    given, must equal the run's length. Writes nothing if the run's argv and
    config disagree or the replay does not reproduce ``world.json``
    (``StreamMismatch``).
    """
    seed = int(seed)
    run_dir = Path(run_dir or source_run_dir(seed))
    with open(run_dir / "run.json") as f:
        run = json.load(f)
    cfg = cfg_from_checkpoint(run["config"])
    if int(cfg.seed) != seed:
        raise ValueError(f"{run_dir} is seed {cfg.seed}, not {seed}")
    bad = check_argv(run, cfg)
    if bad:
        raise StreamMismatch(f"{run_dir}/run.json: argv and config disagree:\n"
                             "    " + "\n    ".join(bad))
    if n_updates is None:
        n_updates = int(cfg.n_updates)
    if int(cfg.n_updates or 0) != n_updates:
        raise ValueError(f"the run is {cfg.n_updates} updates, the export "
                         f"asks for {n_updates}")

    initial, lines, split = replay(cfg, n_updates)
    with open(run_dir / "world.json") as f:
        world = json.load(f)
    world_check = check_world(world, cfg, initial, lines)

    meta = {
        "seed": seed,
        "source_run": run_dir.name,
        "source_run_dir": str(run_dir),
        "run_json_sha256": _sha256(run_dir / "run.json"),
        "source_git": run.get("git"),
        "exporter_git": _git_sha(),
        "generator": {field: _get(cfg, field) for field in GENERATOR_FLAGS},
        "world_check": world_check,
        "arenas_per_update": len(lines[0]),
        "lifetime_arenas": LIFETIME_ARENAS,
        "cycling": "update u > n_updates reads line ((u - 1) mod n_updates) + 1",
        "initial_arenas": [a.to_json() for a in initial],
        "initial_note": ("generate_split's draw: recorded in world.json's used "
                         "union, trained on by no update (refresh fires on "
                         "update 1)"),
        "base_val": [s.to_json() for s in split.base_val],
        "goal_cells_val": sorted([int(c[0]), int(c[1])]
                                 for c in split.goal_cells_val),
        "regime": REGIME_NOTE,
    }
    path = stream_path(seed, out_dir)
    if in_store(path) and not world_check["final"]:
        raise NotFinal(
            f"seed {seed}'s run is at update {world_check['ticks']} of "
            f"{n_updates}, so its stream is checked only that far and cannot "
            "go into the store. Export it to scratch with --out, or wait for "
            "the run to finish.")
    # The content digests come from wall_code_for and panorama_for. Build the
    # first and last update's envs as training does and compare, so the file
    # records what GridEnv actually builds.
    for u in (1, n_updates):
        envs = build_envs([a.to_env_spec() for a in lines[u - 1]], cfg.env,
                          cfg.agent.movement_mode)
        if content_digest(envs) != spec_content_digest(lines[u - 1]):
            raise RuntimeError(f"update {u}: GridEnv builds other walls or "
                               "panoramas than wall_code_for and panorama_for")
    meta = write_stream(path, lines, meta)
    # Read back through the loader every model uses, so a file that does not
    # round-trip is caught here rather than in a training job.
    back = ArenaStream.read(path, verify_content=True)
    if len(back) != len(lines) or any(
            back.update_hash(u) != specs_hash(lines[u - 1])
            for u in range(1, len(lines) + 1)):
        raise RuntimeError(f"{path} does not read back as written")
    return meta


# ---------------------------------------------------------------------------
# CLI: pm stream ...
# ---------------------------------------------------------------------------

def _cmd_export(args) -> int:
    meta = export(args.seed, args.out, run_dir=args.run_dir)
    wc = meta["world_check"]
    path = stream_path(args.seed, args.out)
    print(f"wrote {path} ({meta['n_updates']} updates x "
          f"{meta['arenas_per_update']} arenas, sha256 {meta['file_sha256'][:12]})")
    print(f"world.json check: line {wc['line_compared']} equals the run's "
          f"{'final' if wc['final'] else 'current (run not finished)'} train "
          f"arenas, used union equal {wc['n_used']}")
    return 0


def _cmd_show(args) -> int:
    s = Stream.load(args.seed, args.path)
    u = args.update
    print(f"update {u} -> line {line_of(u, len(s))}, hash {s.update_hash(u)}, "
          f"content {s.content_digest(u)}")
    for i, a in enumerate(s.update(u)):
        print(f"  {i:2d} {json.dumps(a.to_json(), sort_keys=True)}")
    return 0


def register(subparsers) -> None:
    p = subparsers.add_parser("stream", help="Agent-HaSH's arena stream (B2)")
    sub = p.add_subparsers(dest="stream_cmd", metavar="<cmd>", required=True)
    e = sub.add_parser("export", help="replay a seed's arenas and write its stream")
    e.add_argument("--seed", type=int, required=True)
    e.add_argument("--out", default=None,
                   help="output directory (default: the store's streams/)")
    e.add_argument("--run-dir", default=None,
                   help=f"the run to replay (default: {SOURCE_RUN}_s<seed> "
                        "under the checkpoints directory)")
    e.set_defaults(func=_cmd_export)
    s = sub.add_parser("show", help="print one update's arenas")
    s.add_argument("--seed", type=int, required=True)
    s.add_argument("--update", type=int, required=True)
    s.add_argument("--path", default=None, help="a stream file (default: the store's)")
    s.set_defaults(func=_cmd_show)


__all__ = ["ArenaSpec", "N_UPDATES", "NotFinal", "SOURCE_RUN", "Stream",
           "StreamMismatch", "check_final", "content_digest", "export",
           "in_store", "read_hash_log", "register", "replay", "stream_path",
           "to_env_spec"]
