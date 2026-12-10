"""Test sets, tuning sets and start cells (B3).

Runbook §3.2 and D9; plan §1 ("Test sets per stream", "Every test is on fully
new environments") and §2.6.

**Sets.** ``mint(stream, protocol_seed, n, kind)`` writes one file of arenas per
stream and protocol seed. Every arena is new in all three ways the plan asks
for: its footprint lies in the half of the scaffold the run never trained in,
its wall seed is one the stream never used, and its goal is one of the stream's
reserved goal cells. The arenas come from the code's own split machinery,
``make_val_set(split, n, place=ood,wall=held_out,goal=held_out, seed=v)``, on
the split the run recorded in its ``world.json``: the call ``eval_all --split
place=ood,wall=held_out,goal=held_out --val_seed v`` makes. Before drawing,
``run_split`` checks that split against the stream, field by field, so a set is
new with respect to exactly the arenas in the stream file. The wall draw also
excludes the run's validation arenas' seeds, which ``make_val_set`` leaves in
(the run evaluated on those walls while training). On the real streams that
changed no draw: ``verify`` reports each set equal to ``eval_all``'s.

The val seed ``v`` is ``val_seed(stream, kind, protocol_seed)``: the 4-byte
blake2b digest (``digest_size=4``), read big-endian, of
``"pm.testset.val_seed.v1|<stream>|<kind>|<protocol seed>"``
(``VAL_SEED_RULE``, recorded in every set file). With the bare protocol seed, two
streams' sets at the same protocol seed drew the same wall seeds in the same
order, because the wall generator is keyed on the val seed alone; keyed on the
stream as well, the sets of different streams are independent.

- Test sets: protocol seeds 0 to 7, 30 arenas each. A 10-arena run uses the
  first 10, which are also what a 10-arena draw at the same val seed gives.
- Tuning sets (D9): protocol seeds 9001 and 9002, 10 arenas each. The draw
  excludes the wall seeds of every test set of the stream as well as the
  stream's, so no tuning arena shares a wall with a test arena. Places and goals
  may coincide with test arenas: the held-out half and the 80 reserved cells
  are all there is.

- Trained-region test sets (B24, plan §5 S5): ``test_same_p{p}_n30.json``
  for protocol seeds 0 to 7. Each arena sits at a placement the stream's
  lines trained on, every pair at least the margin apart
  (``make_val_set(..., space_same=True)``), with the wall and goal of arena
  ``j`` of ``test_p{p}_n30.json``. A held-out run and a trained-region run of
  the same protocol seed therefore differ only in where on the scaffold each
  arena sits. A protocol run reads one only under a run id ending ``--same``.

Arenas are ``ArenaSpec`` records, the stream's own format, so every model builds
them the same way (``spec.env_config(env_cfg)``, then ``build_envs``).

**Files.** ``paths.testsets_dir(stream)`` holds ``test_p{p}_n30.json``,
``tune_p{p}_n10.json`` and ``sha256.json`` ({file name: sha256}). A set file
holds only what defines the set, with no time or commit, so minting it again
gives the same bytes. ``provenance.json`` records who minted each file, from
which commit and when. ``mint`` never changes a file that exists: it leaves an
identical one alone and refuses a different one. ``load`` refuses a file whose
hash differs from ``sha256.json``.

**Start cells.** ``start_cell(stream, protocol_seed, phase, update, arena,
episode)`` hashes its key with blake2b and takes the hash modulo the number of
legal cells, so it has no state, gives the same cell on every machine, and costs
one hash per episode. ``legal_start_cells(size, goal, goal_radius)`` holds the
rule: every cell whose centre lies outside the goal radius of the goal's centre,
by the env's own at-goal predicate (``env.at_goal_l2``, inclusive). At radius 1
that excludes the goal and its 4 neighbours; at radius 0.5 only the goal, the
rule of the old protocol (``evaluation.metrics.random_start``). A start inside
the radius would succeed at step 0, test nothing, and give SPL an optimal path
of length 0. The arena has no wall cells, because its walls are segments on the
boundary (``GridEnv``). The radius comes from a built env, or else from the
``goal_radius`` argument, or else ``GOAL_RADIUS``, the contract's 1.0 for
wave 1.

    scripts/pm testset mint --stream 42 --protocol-seeds 0-7 --n 30
    scripts/pm testset mint --stream 42 --tuning
    scripts/pm testset mint --stream 42 --same      # after the test sets
    scripts/pm testset verify --stream 42
    scripts/pm testset show --stream 42 --protocol-seed 3
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import operator
import os
import re
import sys
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

from hopfield_nav.world import domains as dom
from hopfield_nav.world.arena_stream import ArenaSpec
from hopfield_nav.world.env import at_goal_l2
from hopfield_nav.world.generate import (live_wall_bits, make_val_set,
                                         parse_levels, wall_code_for)
from hopfield_nav.world.spec import WorldSpec

from . import paths

FORMAT_VERSION = 1
SPLIT = "place=ood,wall=held_out,goal=held_out"
# Trained-region test sets (B24, plan §5 S5): training's own placements,
# spaced at the margin, with the walls and goals of the held-out test set of
# the same protocol seed (SAME_KIND).
SAME_KIND = "test_same"
SAME_SPLIT = "place=same,wall=held_out,goal=held_out"
KIND_N = {"test": 30, "tune": 10, SAME_KIND: 30}
TEST_SEEDS = tuple(range(8))
TUNE_SEEDS = (9001, 9002)
TUNE_SEED_MIN = 9001          # D9: tuning protocol seeds are 9001 and up
SHA_FILE = "sha256.json"
PROVENANCE_FILE = "provenance.json"
PHASES = ("store", "update_eval", "blockend")
# v2: starts exclude the goal radius (orchestrator, 2026-12-02); v1 excluded
# only the goal cell and was never used by a protocol run.
START_CELL_TAG = "pm.start_cell.v2"
GOAL_RADIUS = 1.0             # the contract's goal radius for wave 1 (runbook §3.4)
VAL_SEED_TAG = "pm.testset.val_seed.v1"
VAL_SEED_RULE = ("int.from_bytes(hashlib.blake2b(key, digest_size=4).digest(), "
                 "'big') with key the UTF-8 string 'pm.testset.val_seed.v1|"
                 "<stream>|<kind>|<protocol_seed>', kind 'test' or 'tune', "
                 "integers in decimal")
SAME_VAL_SEED_RULE = (VAL_SEED_RULE + "; a test_same set draws at its paired test "
                      "set's val seed, kind 'test'")
SAME_PLACE_RULE = ("make_val_set(split, n, place=same,wall=held_out,goal=held_out, "
                   "seed, space_same=True) on the run's split with its used "
                   "placements cut to those of the stream's lines (the initial "
                   "draw, never trained on, left out): training's placements in "
                   "an order drawn by the place generator, each taken if it is at "
                   "least the margin from every one taken before it")


class TestsetError(RuntimeError):
    """A set cannot be minted or read as asked."""


# ---------------------------------------------------------------------------
# Names and paths
# ---------------------------------------------------------------------------

def kind_of(protocol_seed: int) -> str:
    """The kind of set a protocol seed names: tuning from 9001 up, else test."""
    return "tune" if int(protocol_seed) >= TUNE_SEED_MIN else "test"


def paired_kind(kind: str) -> str:
    """The kind whose protocol seeds and val seed a set kind shares: a
    trained-region set (``test_same``) shares its test set's, every other kind
    its own."""
    return "test" if kind == SAME_KIND else kind


def _check_kind(kind: str, protocol_seed: int) -> None:
    if kind not in KIND_N:
        raise ValueError(f"kind is one of {sorted(KIND_N)}, got {kind!r}")
    if kind_of(protocol_seed) != paired_kind(kind):
        raise ValueError(
            f"protocol seed {protocol_seed} names a {kind_of(protocol_seed)} set, "
            f"not a {kind} set: tuning seeds are {TUNE_SEED_MIN} and up (D9), "
            "test seeds (held-out and trained-region) are below it")
    if int(protocol_seed) < 0:
        raise ValueError(f"protocol seeds are >= 0, got {protocol_seed}")


def val_seed(stream: int, kind: str, protocol_seed: int) -> int:
    """The ``make_val_set`` seed of one set (``VAL_SEED_RULE``).

    Keyed on the stream and the kind as well as the protocol seed, so the sets
    of two streams, or a test and a tuning set, never share a wall draw. A
    trained-region set (``test_same``) draws at its paired test set's seed
    (``SAME_VAL_SEED_RULE``), so its walls and goals are that set's, arena by
    arena, and only the placements differ.
    """
    _check_kind(kind, protocol_seed)
    key = "|".join([VAL_SEED_TAG, str(int(stream)), paired_kind(kind),
                    str(int(protocol_seed))])
    return int.from_bytes(hashlib.blake2b(key.encode("utf-8"),
                                          digest_size=4).digest(), "big")


def file_name(kind: str, protocol_seed: int) -> str:
    _check_kind(kind, protocol_seed)
    return f"{kind}_p{int(protocol_seed)}_n{KIND_N[kind]}.json"


# test_same first, so "test" does not match the start of "test_same".
_FILE_RE = re.compile(r"^(?P<kind>test_same|test|tune)_p(?P<seed>\d+)_n(?P<n>\d+)\.json$")


def parse_file_name(name: str) -> tuple[str, int, int]:
    """(kind, protocol seed, n) of a set file name; ValueError for any other
    name. ``test_same_p3_n30.json`` is a trained-region set, not a test set."""
    m = _FILE_RE.match(str(name))
    if m is None:
        raise ValueError(f"{name!r} is not a test_p<p>_n<n>.json, "
                         "test_same_p<p>_n<n>.json or tune_p<p>_n<n>.json name")
    return m["kind"], int(m["seed"]), int(m["n"])


def testset_path(stream: int, protocol_seed: int, kind: str = "test") -> Path:
    return paths.testsets_dir(int(stream)) / file_name(kind, protocol_seed)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path) -> str:
    with open(path, "rb") as f:
        return _sha256_bytes(f.read())


def _dumps(record: dict) -> bytes:
    return (json.dumps(record, indent=1, sort_keys=True) + "\n").encode("utf-8")


def _write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


def _read_json(path: Path, default):
    if not path.exists():
        return default
    with open(path) as f:
        return json.load(f)


def sha256_list(stream: int) -> dict:
    """{file name: sha256} for every minted set of ``stream``."""
    return dict(_read_json(paths.testsets_dir(int(stream)) / SHA_FILE, {}))


def set_sha256(stream: int, protocol_seed: int, kind: str = "test") -> str:
    """The recorded sha256 of one set, for a protocol run's manifest."""
    name = file_name(kind, protocol_seed)
    shas = sha256_list(stream)
    if name not in shas:
        raise TestsetError(f"{name} of stream {stream} is not in {SHA_FILE}")
    return shas[name]


# ---------------------------------------------------------------------------
# The stream's record of what training used
# ---------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class StreamRecord:
    """What a set must be new against, read from the stream file and sidecar.

    ``walls``, ``boxes`` and ``goals`` are the union over the stream's lines and
    the initial draw (``meta["initial_arenas"]``), which ``world.json``'s used
    union also holds; ``Stream.used`` covers the lines only.
    """

    seed: int
    path: str
    file_sha256: str
    arenas_digest: str           # see stream_arenas_digest
    n_updates: int
    meta: dict
    walls: frozenset
    boxes: tuple                 # sorted ((x, y), size)
    goals: frozenset
    base_val_walls: frozenset
    reserved_goals: frozenset    # meta["goal_cells_val"]
    size: int
    wall_resolution: int
    distal_amp: float
    region: dom.PlaceDomain
    margin: int
    period: int
    # The stream's lines only (the arenas training ran on), for the
    # trained-region sets: ((x, y), size, number of lines' arenas there),
    # sorted, and every arena of the lines and the initial draw as
    # (wall seed, (x, y), size, goal).
    line_place_counts: tuple = ()
    arena_keys: frozenset = frozenset()

    @property
    def line_boxes(self) -> tuple:
        """Sorted (offset, size) of every placement the stream's lines use."""
        return tuple((o, s) for o, s, _ in self.line_place_counts)


def stream_arenas_digest(s, initial) -> str:
    """sha256 of every update's ``specs_hash`` and the initial draw's.

    A set file records this rather than the stream file's sha256, so a stream
    written again in another file format with the same arenas leaves every set
    file, and its hash, unchanged.
    """
    from hopfield_nav.world.arena_stream import specs_hash

    blob = json.dumps({"updates": [s.update_hash(u) for u in range(1, len(s) + 1)],
                       "initial": specs_hash(initial)}, sort_keys=True)
    return _sha256_bytes(blob.encode("utf-8"))


def stream_record(stream: int) -> StreamRecord:
    """The stream of ``stream`` from the store, read once per file hash."""
    from .stream import stream_path

    path = stream_path(stream)
    if not path.exists():
        raise TestsetError(f"no stream file {path}; export it first "
                           "(pm stream export)")
    sha = _sha256_file(path)
    return _stream_record_cached(int(stream), str(path), sha)


@lru_cache(maxsize=8)
def _stream_record_cached(seed: int, path: str, sha: str) -> StreamRecord:
    from .stream import Stream

    s = Stream.load(seed, path)
    meta = s.meta
    if meta.get("file_sha256") not in (None, sha):
        raise TestsetError(f"{path} hashes to {sha[:12]}, its sidecar records "
                           f"{meta['file_sha256'][:12]}")
    for key in ("initial_arenas", "goal_cells_val", "base_val", "generator"):
        if key not in meta:
            raise TestsetError(f"{path}'s sidecar has no {key!r}; re-export it")
    initial = [ArenaSpec.from_json(d) for d in meta["initial_arenas"]]
    walls = set(s.used("wall")) | {a.wall_seed for a in initial}
    boxes = set(s.used("place")) | {(a.offset, a.size) for a in initial}
    goals = set(s.used("goal")) | {a.goal for a in initial}
    lines = [a for u in range(1, len(s) + 1) for a in s.update(u)]
    every = lines + initial
    counts: dict = {}
    for a in lines:
        box = ((int(a.offset[0]), int(a.offset[1])), int(a.size))
        counts[box] = counts.get(box, 0) + 1
    sizes = {a.size for a in every}
    res = {a.wall_resolution for a in every}
    amp = {a.distal_amp for a in every}
    if len(sizes) != 1 or len(res) != 1 or len(amp) != 1:
        raise TestsetError(f"{path} mixes arena sizes {sorted(sizes)}, wall "
                           f"resolutions {sorted(res)} or panoramas {sorted(amp)}")
    gen = meta["generator"]
    lambdas = [int(v) for v in gen["vectorhash.lambdas"]]
    rec = StreamRecord(
        seed=seed, path=path, file_sha256=sha,
        arenas_digest=stream_arenas_digest(s, initial), n_updates=len(s),
        meta=meta,
        walls=frozenset(walls), boxes=tuple(sorted(boxes)),
        goals=frozenset(goals),
        base_val_walls=frozenset(int(d["wall_seed"]) for d in meta["base_val"]),
        reserved_goals=frozenset((int(c[0]), int(c[1]))
                                 for c in meta["goal_cells_val"]),
        size=sizes.pop(), wall_resolution=res.pop(), distal_amp=amp.pop(),
        region=dom.parse_place(gen["place_region"]),
        margin=int(gen["place_margin"]), period=int(np.prod(lambdas)),
        line_place_counts=tuple(sorted((o, sz, c) for (o, sz), c in counts.items())),
        arena_keys=frozenset((int(a.wall_seed), (int(a.offset[0]), int(a.offset[1])),
                              int(a.size), (int(a.goal[0]), int(a.goal[1])))
                             for a in every))
    if (rec.size != int(gen["env.size"])
            or rec.wall_resolution != int(gen["env.wall_resolution"])
            or rec.distal_amp != float(gen["env.distal_amp"])):
        raise TestsetError(f"{path}'s arenas disagree with its sidecar's "
                           "generator flags (size, wall resolution, panorama)")
    return rec


def _source_run_dir(rec: StreamRecord) -> Path:
    d = rec.meta.get("source_run_dir")
    if not d:
        raise TestsetError(f"{rec.path}'s sidecar names no source_run_dir")
    return Path(d)


def run_split(stream: int, world_json=None):
    """The run's split from its ``world.json``, checked against the stream.

    Returns ``(split, world_info)``. Raises ``TestsetError`` unless the file
    records the run's last refresh tick and its used union, reserved goal cells,
    validation arenas and domains equal what the stream and its sidecar say. A
    run still training fails the tick check, so its sets wait for it to finish.
    """
    rec = stream_record(stream)
    path = Path(world_json) if world_json else _source_run_dir(rec) / "world.json"
    if not path.exists():
        raise TestsetError(f"no world.json at {path}")
    raw = _read_json(path, None)
    ws = WorldSpec.from_json(raw)          # checks the file's own hash
    split = ws.split
    diffs = []
    ticks = (split.diagnostics.get("refresh") or {}).get("ticks")
    if ticks != rec.n_updates:
        diffs.append(f"world.json records {ticks} refresh ticks, the stream has "
                     f"{rec.n_updates} lines (is the run still training?)")
    used = split.used
    if set(used.get("wall", ())) != rec.walls:
        diffs.append("used wall seeds differ from the stream's lines plus its "
                     "initial draw")
    if set(used.get("place", ())) != set(rec.boxes):
        diffs.append("used placements differ from the stream's")
    if set(used.get("goal", ())) != rec.goals:
        diffs.append("used goal cells differ from the stream's")
    if set(split.goal_cells_val) != rec.reserved_goals:
        diffs.append("reserved goal cells differ from the sidecar's goal_cells_val")
    base_val = [s.to_json() for s in split.base_val]
    if base_val != [dict(d) for d in rec.meta["base_val"]]:
        diffs.append("validation arenas differ from the sidecar's base_val")
    gen = rec.meta["generator"]
    d = split.domains
    if d.place != rec.region:
        diffs.append(f"place domain {d.place!r}, sidecar {gen['place_region']!r}")
    if d.wall != dom.parse_seed_range(gen["wall_seeds"]):
        diffs.append(f"wall domain {d.wall!r}, sidecar {gen['wall_seeds']!r}")
    if tuple(d.size.values) != (rec.size,):
        diffs.append(f"size domain {d.size!r}, stream size {rec.size}")
    if split.margin != rec.margin:
        diffs.append(f"margin {split.margin}, sidecar {rec.margin}")
    if split.period != rec.period or split.Npos != rec.period:
        diffs.append(f"period {split.period} and Npos {split.Npos}; the "
                     f"lambdas give {rec.period}, and the toroidal gaps assume "
                     "Npos equals the period")
    if diffs:
        raise TestsetError(f"{path} does not match stream {stream}:\n    "
                           + "\n    ".join(diffs))
    info = {"world_json": str(path), "world_spec_hash": raw.get("spec_hash"),
            "world_ticks": int(ticks), "Npos": int(split.Npos)}
    return split, info


def _run_env_config(rec: StreamRecord):
    """The run's env config, for which wall bits a view can see."""
    from hopfield_nav.evaluation.checkpoint_io import cfg_from_checkpoint

    path = _source_run_dir(rec) / "run.json"
    want = rec.meta.get("run_json_sha256")
    if want and _sha256_file(path) != want:
        raise TestsetError(f"{path} changed since the stream was exported")
    run = _read_json(path, None)
    return cfg_from_checkpoint(run["config"]).env


# ---------------------------------------------------------------------------
# Geometry and separation measures
# ---------------------------------------------------------------------------

def _axis_sep(a, size_a, b, size_b, period):
    """``generate.axis_separation``, vectorised over numpy arrays."""
    delta = np.mod(b - a, period)
    return np.minimum(delta - size_a, period - delta - size_b)


def _gaps_to_boxes(offsets, size: int, boxes, period: int) -> np.ndarray:
    """(k, m) toroidal edge-to-edge gaps, ``generate.toroidal_gap`` per pair."""
    a = np.asarray(offsets, dtype=np.int64).reshape(-1, 2)
    b = np.asarray([o for o, _ in boxes], dtype=np.int64).reshape(-1, 2)
    bs = np.asarray([s for _, s in boxes], dtype=np.int64)
    gx = _axis_sep(a[:, None, 0], size, b[None, :, 0], bs[None, :], period)
    gy = _axis_sep(a[:, None, 1], size, b[None, :, 1], bs[None, :], period)
    return np.maximum(gx, gy)


def _gap_to_region(offset, size: int, region, period: int) -> int:
    """Toroidal gap from a footprint to the training rectangle."""
    if not isinstance(region, dom.Rect):
        raise TestsetError(f"the training region {region!r} is not a Rect, so "
                           "the run has no held-out half")
    gx = _axis_sep(offset[0], size, region.x0, region.w, period)
    gy = _axis_sep(offset[1], size, region.y0, region.h, period)
    return int(max(gx, gy))


@lru_cache(maxsize=4)
def _wall_codes(walls: frozenset, size: int, res: int):
    order = sorted(walls)
    return order, np.stack([wall_code_for(s, size, res) for s in order]
                           ).reshape(len(order), -1).astype(np.int8)


def _min_wall_hamming(rec: StreamRecord, seeds, env_cfg) -> tuple[int, int]:
    """(min Hamming distance to any stream wall over live bits, live bits)."""
    live = np.array(live_wall_bits(rec.size, int(env_cfg.observation_size),
                                   bool(env_cfg.egocentric_heading),
                                   rec.wall_resolution), dtype=bool).reshape(-1)
    _, codes = _wall_codes(rec.walls, rec.size, rec.wall_resolution)
    codes = codes[:, live]
    best = None
    for s in seeds:
        c = wall_code_for(int(s), rec.size, rec.wall_resolution).reshape(-1)[live]
        h = int((codes != c.astype(np.int8)[None, :]).sum(1).min())
        best = h if best is None else min(best, h)
    return int(best), int(live.sum())


def measure(arenas, rec: StreamRecord, env_cfg=None) -> dict:
    """The separation a set achieved, measured against the stream."""
    offs = [a.offset for a in arenas]
    size = rec.size
    vs_train = _gaps_to_boxes(offs, size, rec.boxes, rec.period).min(1)
    within = _gaps_to_boxes(offs, size, [(o, size) for o in offs], rec.period)
    np.fill_diagonal(within, np.iinfo(np.int64).max)
    out = {
        "n_envs": len(arenas),
        "margin": rec.margin,
        "min_place_gap_vs_train": int(vs_train.min()),
        "min_place_gap_vs_region": int(min(
            _gap_to_region(o, size, rec.region, rec.period) for o in offs)),
        "min_place_gap_within_set": (int(within.min()) if len(offs) > 1
                                     else None),
        "n_wall_seeds_shared": len({a.wall_seed for a in arenas} & rec.walls),
        "n_goal_cells_shared": len({a.goal for a in arenas} & rec.goals),
        "n_goals_not_reserved": sum(a.goal not in rec.reserved_goals
                                    for a in arenas),
    }
    if env_cfg is not None:
        h, live = _min_wall_hamming(rec, [a.wall_seed for a in arenas], env_cfg)
        out["min_wall_hamming_vs_train"] = h
        out["live_wall_bits"] = live
    return out


# ---------------------------------------------------------------------------
# Minting
# ---------------------------------------------------------------------------

def _test_set_walls(stream: int) -> dict:
    """{file name: (sha256, wall seeds)} for every test set of the stream."""
    out = {}
    for p in TEST_SEEDS:
        if not testset_path(stream, p, "test").exists():
            raise TestsetError(
                f"tuning sets exclude the walls of every test set, and test set "
                f"p{p} of stream {stream} is not minted; mint protocol seeds "
                f"{TEST_SEEDS[0]}-{TEST_SEEDS[-1]} first")
    for path in sorted(paths.testsets_dir(stream).glob("test_p*_n*.json")):
        rec = _read_checked(stream, path)
        out[path.name] = (_sha256_file(path),
                          sorted(int(a["wall_seed"]) for a in rec["arenas"]))
    return out


def _extra_walls(rec: StreamRecord, test_walls=()) -> list[int]:
    """Wall seeds a draw excludes beyond the run's used union.

    The run's validation arenas' seeds, because the run evaluated on those
    walls during training and ``make_val_set`` does not exclude them, and for a
    tuning set the seeds of every test set (D9). With the real runs' range of
    10M seeds neither has ever changed a draw: each test set equals the plain
    ``make_val_set`` draw, which ``verify`` reports.
    """
    return sorted(set(rec.base_val_walls) | {int(s) for s in test_walls})


def _draw(split, rec: StreamRecord, seed: int, n: int,
          extra_walls=()) -> list[ArenaSpec]:
    """``make_val_set`` at val seed ``seed`` on the run's split, with
    ``extra_walls`` also excluded.

    The wall draw rejects a seed that is excluded and draws again, so extra
    exclusions move a draw only where it would have hit one of them. The place
    and goal draws use their own generators and do not change at all.
    """
    if extra_walls:
        used = dict(split.used)
        used["wall"] = set(used["wall"]) | set(int(s) for s in extra_walls)
        split = dataclasses.replace(split, used=used)
    specs = make_val_set(split, int(n), parse_levels(SPLIT), int(seed))
    return [ArenaSpec(int(s.wall_seed), int(s.size),
                      (int(s.offset[0]), int(s.offset[1])),
                      (int(s.goal[0]), int(s.goal[1])),
                      rec.wall_resolution, rec.distal_amp) for s in specs]


def _record(stream, protocol_seed, kind, arenas, rec, info, excluded, report):
    return {
        "format_version": FORMAT_VERSION,
        "kind": kind,
        "stream": int(stream),
        "protocol_seed": int(protocol_seed),
        "n": len(arenas),
        "split": SPLIT,
        "val_seed": val_seed(stream, kind, protocol_seed),
        "val_seed_rule": VAL_SEED_RULE,
        "arenas": [a.to_json() for a in arenas],
        "excluded_walls": {
            "base_val": sorted(rec.base_val_walls),
            "test_sets": (None if excluded is None else
                          {name: sha for name, (sha, _) in excluded.items()}),
        },
        "source": {
            "stream_file": os.path.basename(rec.path),
            "stream_arenas_digest": rec.arenas_digest,
            "source_run": rec.meta.get("source_run"),
            "world_spec_hash": info["world_spec_hash"],
            "world_ticks": info["world_ticks"],
        },
        "geometry": {
            "place_region": rec.meta["generator"]["place_region"],
            "margin": rec.margin, "period": rec.period, "Npos": info["Npos"],
        },
        "report": report,
    }


CATEGORIES = ("half", "walls", "goals", "spacing", "format")


def _problems(record: dict, rec: StreamRecord, test_walls=None,
              m: dict | None = None) -> dict:
    """Every acceptance property a set fails, as {category: [messages]}.

    Categories: ``half`` (the training half and the stream's arenas),
    ``walls``, ``goals``, ``spacing`` (within the set) and ``format``.
    """
    arenas = [ArenaSpec.from_json(d) for d in record["arenas"]]
    bad = {c: [] for c in CATEGORIES}
    outside = rec.region.complement(rec.margin)
    for i, a in enumerate(arenas):
        if (a.size, a.wall_resolution, a.distal_amp) != (
                rec.size, rec.wall_resolution, rec.distal_amp):
            bad["format"].append(f"arena {i}: size, wall resolution or "
                                 "panorama differs from the stream's")
        if not outside.contains(a.offset, a.size, rec.period):
            bad["half"].append(f"arena {i} at {a.offset} is not {rec.margin} "
                               "cells clear of the training half")
        g = _gap_to_region(a.offset, a.size, rec.region, rec.period)
        if g < rec.margin:
            bad["half"].append(f"arena {i} at {a.offset} is {g} cells from the "
                               "training half across the torus seam, below "
                               f"{rec.margin}")
        if a.wall_seed in rec.walls:
            bad["walls"].append(f"arena {i}: wall seed {a.wall_seed} is in the "
                                "stream")
        if a.wall_seed in rec.base_val_walls:
            bad["walls"].append(f"arena {i}: wall seed {a.wall_seed} is one of "
                                "the run's validation arenas'")
        if test_walls and a.wall_seed in test_walls:
            bad["walls"].append(f"arena {i}: tuning wall seed {a.wall_seed} is "
                                "in a test set")
        if a.goal not in rec.reserved_goals:
            bad["goals"].append(f"arena {i}: goal {a.goal} is not a reserved "
                                "cell")
        if a.goal in rec.goals:
            bad["goals"].append(f"arena {i}: goal {a.goal} is a cell the stream "
                                "used")
    if len({a.wall_seed for a in arenas}) != len(arenas):
        bad["walls"].append("wall seeds repeat within the set")
    m = m or measure(arenas, rec)
    if m["min_place_gap_vs_train"] < rec.margin:
        bad["half"].append(f"an arena is {m['min_place_gap_vs_train']} cells "
                           f"from an arena of the stream, below {rec.margin}")
    if m["min_place_gap_within_set"] is not None and \
            m["min_place_gap_within_set"] < rec.margin:
        bad["spacing"].append(f"two arenas are {m['min_place_gap_within_set']} "
                              f"cells apart, below {rec.margin}")
    if m.get("min_wall_hamming_vs_train") == 0:
        bad["walls"].append("a wall code equals a stream wall code bit for bit")
    geo = record.get("geometry", {})
    if (geo.get("margin"), geo.get("period"), geo.get("place_region")) != (
            rec.margin, rec.period, rec.meta["generator"]["place_region"]):
        bad["format"].append(f"geometry {geo} differs from the stream's")
    return bad


def mint(stream: int, protocol_seed: int, n: int, kind: str, *,
         world_json=None) -> dict:
    """Mint one set and write it, its hash and its provenance.

    Returns ``{"path", "sha256", "status", "record"}`` where status is
    ``written`` or ``unchanged``. Raises ``TestsetError`` if the run's split
    does not match the stream, if the drawn set fails any acceptance property,
    or if a different set already exists under the name.
    """
    stream, protocol_seed = int(stream), int(protocol_seed)
    _check_kind(kind, protocol_seed)
    if int(n) != KIND_N[kind]:
        raise ValueError(f"{kind} sets have {KIND_N[kind]} arenas (runbook "
                         f"§3.2), got n={n}; a {min(KIND_N.values())}-arena run "
                         "reads the first arenas of its set")
    if kind == SAME_KIND:
        return _mint_same(stream, protocol_seed, n, world_json=world_json)
    rec = stream_record(stream)
    split, info = run_split(stream, world_json)
    excluded = _test_set_walls(stream) if kind == "tune" else None
    test_walls = {s for _, ws in (excluded or {}).values() for s in ws}
    seed = val_seed(stream, kind, protocol_seed)
    arenas = _draw(split, rec, seed, n, _extra_walls(rec, test_walls))

    env_cfg = _run_env_config(rec)
    report = measure(arenas, rec, env_cfg)
    report["n_excluded_test_walls"] = len(test_walls) if kind == "tune" else None
    record = _record(stream, protocol_seed, kind, arenas, rec, info, excluded,
                     report)
    problems = _problems(record, rec, test_walls, report)
    bad = [b for c in CATEGORIES for b in problems[c]]
    if kind == "test":
        # A tuning set minted earlier must stay disjoint from this one.
        for path in sorted(paths.testsets_dir(stream).glob("tune_p*_n*.json")):
            tw = {int(a["wall_seed"]) for a in _read_checked(stream, path)["arenas"]}
            clash = tw & {a.wall_seed for a in arenas}
            if clash:
                bad.append(f"wall seeds {sorted(clash)} are in {path.name}")
    if kind == "tune":
        # Trained-region sets carry their test sets' walls, so the exclusion
        # above covers them; checked, not assumed.
        for path in sorted(paths.testsets_dir(stream).glob(f"{SAME_KIND}_p*_n*.json")):
            sw = {int(a["wall_seed"]) for a in _read_checked(stream, path)["arenas"]}
            clash = sw & {a.wall_seed for a in arenas}
            if clash:
                bad.append(f"wall seeds {sorted(clash)} are in {path.name}")
    if bad:
        raise TestsetError(f"stream {stream} {kind} p{protocol_seed}: the draw "
                           "fails acceptance:\n    " + "\n    ".join(bad))
    return _write_set(stream, protocol_seed, kind, record, rec, info, seed,
                      VAL_SEED_RULE)


def _write_set(stream: int, protocol_seed: int, kind: str, record: dict,
               rec: StreamRecord, info: dict, seed: int, rule: str) -> dict:
    """Write a checked set's file, its hash and its provenance, as ``mint``
    describes; a different file under the name is refused."""
    path = testset_path(stream, protocol_seed, kind)
    data = _dumps(record)
    sha = _sha256_bytes(data)
    status = "written"
    if path.exists():
        if path.read_bytes() != data:
            raise TestsetError(
                f"{path} exists with different contents (sha256 "
                f"{_sha256_file(path)[:12]}, new draw {sha[:12]}). Minted sets "
                "are never changed (runbook §7.3); find out why the draw moved")
        status = "unchanged"
    else:
        _write_atomic(path, data)
    shas = sha256_list(stream)
    if shas.get(path.name) not in (None, sha):
        raise TestsetError(f"{SHA_FILE} records {shas[path.name][:12]} for "
                           f"{path.name}, which hashes to {sha[:12]}")
    if shas.get(path.name) != sha:
        shas[path.name] = sha
        _write_atomic(path.parent / SHA_FILE, _dumps(shas))
    if status == "written":
        from .stream import git_sha
        prov = _read_json(path.parent / PROVENANCE_FILE, {})
        prov[path.name] = {
            "sha256": sha, "git": git_sha(),
            "minted_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "world_json": info["world_json"], "stream_file": rec.path,
            "val_seed": seed, "val_seed_rule": rule,
            "argv": sys.argv,
        }
        _write_atomic(path.parent / PROVENANCE_FILE, _dumps(prov))
    return {"path": path, "sha256": sha, "status": status, "record": record}


# ---------------------------------------------------------------------------
# Trained-region test sets (B24, plan §5 S5)
# ---------------------------------------------------------------------------
#
# ``mint(stream, p, 30, "test_same")`` writes ``test_same_p{p}_n30.json``:
# 30 arenas at placements the stream's lines trained on, every pair at least
# the margin (80 cells on the real runs) apart, as in the held-out sets. The
# walls and goals are those of the held-out set ``test_p{p}_n30.json``, arena
# by arena: the draw runs at that set's val seed with the same wall
# exclusions, and ``make_val_set`` draws walls, places and goals from separate
# generators, so only the place draw changes. Start cells and action noise
# are keyed on (stream, protocol seed, arena index, ...), so they match too.
# A model that reads no scaffold position sees the same episodes on both
# sets; the comparison isolates what the placement does.
#
# Acceptance (``_same_problems``): every footprint inside the training region
# at one of the stream's lines' placements; every pair at least the margin
# apart; walls new to the stream, its validation arenas and the tuning sets;
# goals reserved cells the stream never used; no arena equal to a stream
# arena; walls and goals equal the paired set's. ``measure_same`` reports how
# familiar each placement is (``report`` in the file).

SAME_CATEGORIES = ("region", "walls", "goals", "spacing", "paired", "format")
_COVERAGE: dict = {}


def _draw_same(split, rec: StreamRecord, seed: int, n: int,
               extra_walls=()) -> list[ArenaSpec]:
    """``make_val_set`` at ``SAME_SPLIT`` with ``space_same`` on the run's
    split, its used placements cut to the stream's lines' (the initial draw,
    which no update trained on, left out) and ``extra_walls`` excluded as in
    ``_draw``. The wall and goal draws equal ``_draw``'s at the same seed and
    exclusions."""
    used = dict(split.used)
    used["place"] = set(rec.line_boxes)
    used["wall"] = set(used["wall"]) | {int(s) for s in extra_walls}
    split = dataclasses.replace(split, used=used)
    specs = make_val_set(split, int(n), parse_levels(SAME_SPLIT), int(seed),
                         space_same=True)
    return [ArenaSpec(int(s.wall_seed), int(s.size),
                      (int(s.offset[0]), int(s.offset[1])),
                      (int(s.goal[0]), int(s.goal[1])),
                      rec.wall_resolution, rec.distal_amp) for s in specs]


def _line_coverage(rec: StreamRecord) -> np.ndarray:
    """(period, period) count of the stream's lines' arenas covering each
    scaffold cell, once per stream file."""
    key = (rec.path, rec.file_sha256)
    if key not in _COVERAGE:
        cov = np.zeros((rec.period, rec.period), dtype=np.int32)
        for (x, y), size, c in rec.line_place_counts:
            xs = np.arange(x, x + size) % rec.period
            ys = np.arange(y, y + size) % rec.period
            cov[np.ix_(xs, ys)] += int(c)
        _COVERAGE.clear()
        _COVERAGE[key] = cov
    return _COVERAGE[key]


def measure_same(arenas, rec: StreamRecord, env_cfg=None) -> dict:
    """How a trained-region set sits against the stream: where it is, how
    familiar each placement is, and how new its walls and goals are.

    Per arena: ``line_uses``, the number of the lines' arenas at exactly its
    placement; ``line_arenas_overlapping``, the number of the lines' arenas
    whose footprint shares a cell with it (its own placement's included);
    ``frac_cells_trained``, the fraction of its cells some line's arena
    covered; ``mean_line_arenas_per_cell``, how many of the lines' arenas
    covered each of its cells, on average.
    """
    offs = [a.offset for a in arenas]
    size = rec.size
    counts = {(o, s): c for o, s, c in rec.line_place_counts}
    line_boxes = list(rec.line_boxes)
    weights = np.array([c for _, _, c in rec.line_place_counts], dtype=np.int64)
    over = _gaps_to_boxes(offs, size, line_boxes, rec.period) < 0
    cov = _line_coverage(rec)
    within = _gaps_to_boxes(offs, size, [(o, size) for o in offs], rec.period)
    np.fill_diagonal(within, np.iinfo(np.int64).max)
    per = []
    for i, a in enumerate(arenas):
        xs = np.arange(a.offset[0], a.offset[0] + a.size) % rec.period
        ys = np.arange(a.offset[1], a.offset[1] + a.size) % rec.period
        cells = cov[np.ix_(xs, ys)]
        per.append({
            "line_uses": int(counts.get((a.offset, a.size), 0)),
            "line_arenas_overlapping": int(weights[over[i]].sum()),
            "frac_cells_trained": round(float((cells > 0).mean()), 6),
            "mean_line_arenas_per_cell": round(float(cells.mean()), 6),
        })
    initial_only = set(rec.boxes) - set(line_boxes)
    out = {
        "n_envs": len(arenas),
        "margin": rec.margin,
        "n_outside_region": sum(not rec.region.contains(a.offset, a.size, rec.period)
                                for a in arenas),
        "n_at_line_placements": sum(c["line_uses"] > 0 for c in per),
        "n_at_initial_only_placements": sum((a.offset, a.size) in initial_only
                                            for a in arenas),
        "n_line_placements": len(line_boxes),
        "n_initial_only_placements": len(initial_only),
        "min_place_gap_within_set": (int(within.min()) if len(offs) > 1 else None),
        "min_line_uses": min(c["line_uses"] for c in per),
        "max_line_uses": max(c["line_uses"] for c in per),
        "min_line_arenas_overlapping": min(c["line_arenas_overlapping"] for c in per),
        "min_frac_cells_trained": min(c["frac_cells_trained"] for c in per),
        "n_exact_stream_arenas": sum(
            (a.wall_seed, a.offset, a.size, a.goal) in rec.arena_keys for a in arenas),
        "n_wall_seeds_shared": len({a.wall_seed for a in arenas} & rec.walls),
        "n_goal_cells_shared": len({a.goal for a in arenas} & rec.goals),
        "n_goals_not_reserved": sum(a.goal not in rec.reserved_goals
                                    for a in arenas),
        "per_arena": per,
    }
    if env_cfg is not None:
        h, live = _min_wall_hamming(rec, [a.wall_seed for a in arenas], env_cfg)
        out["min_wall_hamming_vs_train"] = h
        out["live_wall_bits"] = live
    return out


def _tune_set_walls(stream: int) -> set:
    """Every wall seed of the stream's minted tuning sets."""
    return {int(a["wall_seed"])
            for path in sorted(paths.testsets_dir(stream).glob("tune_p*_n*.json"))
            for a in _read_checked(stream, path)["arenas"]}


def _record_same(stream, protocol_seed, arenas, rec, info, paired_sha, report):
    return {
        "format_version": FORMAT_VERSION,
        "kind": SAME_KIND,
        "stream": int(stream),
        "protocol_seed": int(protocol_seed),
        "n": len(arenas),
        "split": SAME_SPLIT,
        "place_rule": SAME_PLACE_RULE,
        "val_seed": val_seed(stream, SAME_KIND, protocol_seed),
        "val_seed_rule": SAME_VAL_SEED_RULE,
        "paired_with": {"file": file_name("test", protocol_seed),
                        "sha256": paired_sha},
        "arenas": [a.to_json() for a in arenas],
        "excluded_walls": {"base_val": sorted(rec.base_val_walls), "test_sets": None},
        "source": {
            "stream_file": os.path.basename(rec.path),
            "stream_arenas_digest": rec.arenas_digest,
            "source_run": rec.meta.get("source_run"),
            "world_spec_hash": info["world_spec_hash"],
            "world_ticks": info["world_ticks"],
        },
        "geometry": {
            "place_region": rec.meta["generator"]["place_region"],
            "margin": rec.margin, "period": rec.period, "Npos": info["Npos"],
        },
        "report": report,
    }


def _same_problems(record: dict, rec: StreamRecord, paired: dict | None,
                   paired_sha: str | None, tune_walls=frozenset(),
                   m: dict | None = None) -> dict:
    """Every acceptance property a trained-region set fails, as
    {category: [messages]} over ``SAME_CATEGORIES``. ``paired`` is the
    held-out set's record and ``paired_sha`` its listed sha256 (None: not
    minted)."""
    arenas = [ArenaSpec.from_json(d) for d in record["arenas"]]
    bad = {c: [] for c in SAME_CATEGORIES}
    lines = set(rec.line_boxes)
    for i, a in enumerate(arenas):
        if (a.size, a.wall_resolution, a.distal_amp) != (
                rec.size, rec.wall_resolution, rec.distal_amp):
            bad["format"].append(f"arena {i}: size, wall resolution or "
                                 "panorama differs from the stream's")
        if not rec.region.contains(a.offset, a.size, rec.period):
            bad["region"].append(f"arena {i} at {a.offset} is not inside the "
                                 f"training region {rec.region!r}")
        if (a.offset, a.size) not in lines:
            bad["region"].append(f"arena {i} at {a.offset} is not a placement the "
                                 "stream's lines trained on")
        if (a.wall_seed, a.offset, a.size, a.goal) in rec.arena_keys:
            bad["region"].append(f"arena {i} equals an arena of the stream")
        if a.wall_seed in rec.walls:
            bad["walls"].append(f"arena {i}: wall seed {a.wall_seed} is in the stream")
        if a.wall_seed in rec.base_val_walls:
            bad["walls"].append(f"arena {i}: wall seed {a.wall_seed} is one of "
                                "the run's validation arenas'")
        if a.wall_seed in tune_walls:
            bad["walls"].append(f"arena {i}: wall seed {a.wall_seed} is in a "
                                "tuning set")
        if a.goal not in rec.reserved_goals:
            bad["goals"].append(f"arena {i}: goal {a.goal} is not a reserved cell")
        if a.goal in rec.goals:
            bad["goals"].append(f"arena {i}: goal {a.goal} is a cell the stream used")
    if len({a.wall_seed for a in arenas}) != len(arenas):
        bad["walls"].append("wall seeds repeat within the set")
    m = m or measure_same(arenas, rec)
    if m["min_place_gap_within_set"] is not None and \
            m["min_place_gap_within_set"] < rec.margin:
        bad["spacing"].append(f"two arenas are {m['min_place_gap_within_set']} "
                              f"cells apart, below {rec.margin}")
    if m.get("min_wall_hamming_vs_train") == 0:
        bad["walls"].append("a wall code equals a stream wall code bit for bit")
    want = {"file": file_name("test", record["protocol_seed"]), "sha256": paired_sha}
    if paired is None:
        bad["paired"].append(f"the paired held-out set {want['file']} is not minted")
    else:
        if record.get("paired_with") != want:
            bad["paired"].append(f"paired_with {record.get('paired_with')} is not "
                                 f"{want}")
        theirs = [ArenaSpec.from_json(d) for d in paired["arenas"]]
        if len(theirs) != len(arenas):
            bad["paired"].append(f"{len(arenas)} arenas, the paired set has "
                                 f"{len(theirs)}")
        for i, (a, b) in enumerate(zip(arenas, theirs)):
            if (a.wall_seed, a.goal, a.size, a.wall_resolution, a.distal_amp) != (
                    b.wall_seed, b.goal, b.size, b.wall_resolution, b.distal_amp):
                bad["paired"].append(f"arena {i}: wall seed or goal differs from "
                                     f"the paired set's ({a.wall_seed}, {a.goal} "
                                     f"against {b.wall_seed}, {b.goal})")
    geo = record.get("geometry", {})
    if (geo.get("margin"), geo.get("period"), geo.get("place_region")) != (
            rec.margin, rec.period, rec.meta["generator"]["place_region"]):
        bad["format"].append(f"geometry {geo} differs from the stream's")
    if (record.get("split"), record.get("place_rule")) != (SAME_SPLIT, SAME_PLACE_RULE):
        bad["format"].append("split or place rule differs from this code's")
    return bad


def _mint_same(stream: int, protocol_seed: int, n: int, *, world_json=None) -> dict:
    """``mint`` for a trained-region set: needs the paired held-out set."""
    rec = stream_record(stream)
    split, info = run_split(stream, world_json)
    paired_name = file_name("test", protocol_seed)
    if not testset_path(stream, protocol_seed, "test").exists():
        raise TestsetError(f"the trained-region set of stream {stream} p{protocol_seed} "
                           f"takes the walls and goals of {paired_name}, which is not "
                           "minted; mint the test sets first")
    paired = read(stream, protocol_seed, "test")
    paired_sha = sha256_list(stream)[paired_name]
    seed = val_seed(stream, SAME_KIND, protocol_seed)
    arenas = _draw_same(split, rec, seed, n, _extra_walls(rec))
    report = measure_same(arenas, rec, _run_env_config(rec))
    record = _record_same(stream, protocol_seed, arenas, rec, info, paired_sha, report)
    problems = _same_problems(record, rec, paired, paired_sha,
                              _tune_set_walls(stream), report)
    bad = [b for c in SAME_CATEGORIES for b in problems[c]]
    if bad:
        raise TestsetError(f"stream {stream} {SAME_KIND} p{protocol_seed}: the draw "
                           "fails acceptance:\n    " + "\n    ".join(bad))
    return _write_set(stream, protocol_seed, SAME_KIND, record, rec, info, seed,
                      SAME_VAL_SEED_RULE)


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def _read_checked(stream: int, path: Path) -> dict:
    """A set file, refused unless its sha256 is the one ``sha256.json`` holds."""
    if not path.exists():
        raise TestsetError(f"no set file {path}")
    shas = sha256_list(stream)
    want = shas.get(path.name)
    if want is None:
        raise TestsetError(f"{path.name} is not in {path.parent / SHA_FILE}")
    data = path.read_bytes()
    got = _sha256_bytes(data)
    if got != want:
        raise TestsetError(f"{path} hashes to {got[:12]}, {SHA_FILE} records "
                           f"{want[:12]}: the file changed after it was minted")
    return json.loads(data)


def read(stream: int, protocol_seed: int, kind: str = "test") -> dict:
    """The whole hash-checked record of one set."""
    path = testset_path(stream, protocol_seed, kind)
    record = _read_checked(int(stream), path)
    if (record.get("kind"), record.get("stream"), record.get("protocol_seed")) != (
            kind, int(stream), int(protocol_seed)) or \
            record.get("n") != len(record.get("arenas", ())):
        raise TestsetError(f"{path}'s header does not match its name")
    return record


def load(stream: int, protocol_seed: int, kind: str = "test",
         n: int | None = None) -> list[ArenaSpec]:
    """The set's arenas in file order; ``n`` takes the first ``n``."""
    arenas = [ArenaSpec.from_json(d) for d in read(stream, protocol_seed, kind)["arenas"]]
    if n is None:
        return arenas
    if not 1 <= int(n) <= len(arenas):
        raise ValueError(f"the set holds {len(arenas)} arenas, asked for {n}")
    return arenas[:int(n)]


@lru_cache(maxsize=64)
def _cached_arenas(path: str, stamp: str, stream: int, protocol_seed: int,
                   kind: str) -> tuple:
    """A set's arenas, read once per state of its ``sha256.json`` (``stamp``)."""
    return tuple(load(stream, protocol_seed, kind))


# ---------------------------------------------------------------------------
# Start cells
# ---------------------------------------------------------------------------

@lru_cache(maxsize=4096)
def legal_start_cells(size: int, goal: tuple[int, int],
                      goal_radius: float = GOAL_RADIUS) -> tuple:
    """Every cell an episode may start in, in a fixed order.

    Every cell of the ``size`` x ``size`` arena whose centre is not within
    ``goal_radius`` of the goal's centre, by the env's own at-goal predicate
    (``at_goal_l2``: squared distance <= radius squared). At radius 1 that
    leaves out the goal and its 4 neighbours, at radius 0.5 only the goal (the
    old protocol's ``random_start``). A start the predicate accepts would end
    the episode at step 0. Ordered by x, then y. The order is part of
    ``start_cell``'s definition: changing it moves every start.
    """
    size = int(size)
    goal = (int(goal[0]), int(goal[1]))
    goal_radius = float(goal_radius)
    if not (0 <= goal[0] < size and 0 <= goal[1] < size):
        raise ValueError(f"goal {goal} is outside a {size}x{size} arena")
    if not goal_radius >= 0:
        raise ValueError(f"goal radius must be >= 0, got {goal_radius}")
    cells = tuple((x, y) for x in range(size) for y in range(size)
                  if not at_goal_l2((x, y), goal, goal_radius))
    if not cells:
        raise ValueError(f"goal radius {goal_radius} covers every cell of a "
                         f"{size}x{size} arena")
    return cells


def _goal_radius(where, goal_radius) -> float:
    """The radius a start must clear: the env's, else the argument, else the
    contract's ``GOAL_RADIUS``. An argument that contradicts the env raises."""
    env_r = getattr(where, "goal_radius", None)
    if env_r is not None and goal_radius is not None and \
            float(env_r) != float(goal_radius):
        raise ValueError(f"goal_radius {goal_radius} contradicts the env's "
                         f"{env_r}")
    if env_r is not None:
        return float(env_r)
    return float(GOAL_RADIUS if goal_radius is None else goal_radius)


def _key_int(name: str, v) -> int:
    if isinstance(v, (bool, np.bool_)):
        raise TypeError(f"{name} must be an integer, got {v!r}")
    try:
        i = operator.index(v)
    except TypeError:
        raise TypeError(f"{name} must be an integer, got {v!r}") from None
    if i < 0:
        raise ValueError(f"{name} must be >= 0, got {i}")
    return i


def start_draw(stream, protocol_seed, phase, update, arena, episode) -> int:
    """The 128-bit counter-based draw behind ``start_cell``."""
    if phase not in PHASES:
        raise ValueError(f"phase is one of {PHASES}, got {phase!r}")
    parts = [START_CELL_TAG, _key_int("stream", stream),
             _key_int("protocol_seed", protocol_seed), phase,
             _key_int("update", update), _key_int("arena", arena),
             _key_int("episode", episode)]
    payload = "\x1f".join(str(p) for p in parts).encode("utf-8")
    return int.from_bytes(hashlib.blake2b(payload, digest_size=16).digest(), "big")


def _size_goal(where) -> tuple[int, tuple[int, int]]:
    if hasattr(where, "goal_location"):          # a built GridEnv
        g = where.goal_location
    elif hasattr(where, "goal"):                 # ArenaSpec or EnvSpec
        g = where.goal
    else:
        raise TypeError(f"start_cell needs an ArenaSpec, EnvSpec or env, got "
                        f"{type(where).__name__}")
    return int(where.size), (int(g[0]), int(g[1]))


def start_cell(stream: int, protocol_seed: int, phase: str, update: int,
               arena: int, episode: int, where=None,
               goal_radius: float | None = None) -> tuple[int, int]:
    """The cell episode ``episode`` starts in, the same for every model.

    The key: ``stream`` and ``protocol_seed`` name the set; ``phase`` is
    ``store`` (the store-allowed episode), ``update_eval`` (the per-update
    evaluation) or ``blockend`` (the block-end evaluation); ``update`` is the
    protocol's update counter (B6 fixes its value for block-end episodes);
    ``arena`` is the arena's index in its set file; ``episode`` counts episodes
    within one (phase, update, arena), from 0. All are integers >= 0. Changing
    any of them gives an independent draw.

    ``where`` is the arena's ``ArenaSpec``, ``EnvSpec`` or built env, which
    gives its size and goal. Without it the arena is read from the set file
    (once; later calls hit a cache). The goal radius is a built env's
    ``goal_radius``, else ``goal_radius``, else ``GOAL_RADIUS`` (1.0, the
    contract's). The cell is uniform over ``legal_start_cells(size, goal,
    radius)``: a 128-bit blake2b hash of the key, modulo the number of legal
    cells (the bias is below 1e-35).
    """
    if where is None:
        kind = kind_of(protocol_seed)
        path = testset_path(stream, protocol_seed, kind)
        try:
            st = os.stat(path.parent / SHA_FILE)
            stamp = f"{st.st_mtime_ns}:{st.st_size}"
        except FileNotFoundError:
            stamp = ""
        arenas = _cached_arenas(str(path), stamp, int(stream),
                                int(protocol_seed), kind)
        a = _key_int("arena", arena)
        if a >= len(arenas):
            raise ValueError(f"arena {a} is past the {len(arenas)} of "
                             f"{path.name}")
        where = arenas[a]
    size, goal = _size_goal(where)
    cells = legal_start_cells(size, goal, _goal_radius(where, goal_radius))
    return cells[start_draw(stream, protocol_seed, phase, update, arena,
                            episode) % len(cells)]


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------

def verify(stream: int, *, remint: bool = True,
           start_draws: int = 400) -> list[tuple[str, bool, str]]:
    """Every acceptance check of runbook §3.2 on the minted sets of ``stream``.

    Returns ``(check, passed, detail)`` rows. ``remint`` draws every set again
    from the run's ``world.json`` and compares it with the file, which shows the
    file is what ``make_val_set`` gives; it needs the run to have finished.
    """
    stream = int(stream)
    rows: list[tuple[str, bool, str]] = []

    def add(name, ok, detail):
        rows.append((name, bool(ok), detail))

    d = paths.testsets_dir(stream)
    shas = sha256_list(stream)
    files = sorted(p.name for p in d.glob("*_p*_n*.json")) if d.exists() else []
    want = ([file_name("test", p) for p in TEST_SEEDS]
            + [file_name("tune", p) for p in TUNE_SEEDS])
    missing = [f for f in want if f not in files]
    add("complete", not missing,
        f"{len(files)} set files; missing {missing}" if missing
        else f"test p{TEST_SEEDS[0]}-p{TEST_SEEDS[-1]} n30 and tune "
             f"p{TUNE_SEEDS[0]}-p{TUNE_SEEDS[-1]} n10 present")
    unparsed = []
    for f in files:
        try:
            parse_file_name(f)
        except ValueError:
            unparsed.append(f)
    if unparsed:
        add("names", False, f"files that are no set's name: {unparsed}")
        files = [f for f in files if f not in unparsed]
    same_files = [f for f in files if parse_file_name(f)[0] == SAME_KIND]
    if same_files:
        want_same = [file_name(SAME_KIND, p) for p in TEST_SEEDS]
        missing = [f for f in want_same if f not in same_files]
        add("complete (trained-region)", not missing,
            f"missing {missing}" if missing else
            f"test_same p{TEST_SEEDS[0]}-p{TEST_SEEDS[-1]} n30 present")
    unlisted = [f for f in files if f not in shas]
    orphans = [f for f in shas if f not in files]
    wrong = [f for f in files if f in shas and _sha256_file(d / f) != shas[f]]
    add("sha256", not (unlisted or orphans or wrong),
        f"{len(files)} files in {SHA_FILE}; unlisted {unlisted}, listed but "
        f"absent {orphans}, hash differs {wrong}")
    if not files or unlisted or wrong:
        return rows

    rec = stream_record(stream)
    records = {}
    for f in files:
        kind, p, _ = parse_file_name(f)
        records[f] = read(stream, p, kind)
    test_walls = {int(a["wall_seed"]) for f, r in records.items()
                  if r["kind"] == "test" for a in r["arenas"]}

    env_cfg = None
    try:
        env_cfg = _run_env_config(rec)
    except Exception as exc:                       # reported, not hidden
        add("run_json", False, f"cannot read the run's env config: {exc}")

    stale = [f for f, r in records.items()
             if r["source"]["stream_arenas_digest"] != rec.arenas_digest]
    add("stream_unchanged", not stale,
        f"stream arenas digest {rec.arenas_digest[:12]}; sets minted from a "
        f"stream with other arenas: {stale}")

    split = info = None
    if remint:
        try:
            split, info = run_split(stream)
        except TestsetError as exc:
            add("remint", False, str(exc))

    test_files = {g for g, x in records.items() if x["kind"] == "test"}
    tune_walls = {int(a["wall_seed"]) for f, r in records.items()
                  if r["kind"] == "tune" for a in r["arenas"]}
    for f, r in records.items():
        if r["kind"] == SAME_KIND:
            rows += _verify_same(stream, f, r, rec, records, shas, tune_walls,
                                 env_cfg, split, start_draws)
            continue
        arenas = [ArenaSpec.from_json(x) for x in r["arenas"]]
        m = measure(arenas, rec, env_cfg)
        tune = r["kind"] == "tune"
        bad = _problems(r, rec, test_walls if tune else None, m)
        excl = r["excluded_walls"]["test_sets"] or {}
        if sorted(r["excluded_walls"]["base_val"]) != sorted(rec.base_val_walls):
            bad["walls"].append("excluded other validation-arena walls than "
                                "the run's")
        if tune:
            for name, sha in excl.items():
                if shas.get(name) != sha:
                    bad["walls"].append(f"excluded the walls of {name} at sha256 "
                                        f"{sha[:12]}, which is now "
                                        f"{str(shas.get(name))[:12]}")
            if set(excl) != test_files:
                bad["walls"].append("excluded the walls of other test sets than "
                                    f"the stream has now: {sorted(excl)}")

        def detail(text, cat, bad=bad):
            return text + "".join(f"; {b}" for b in bad[cat][:5])

        add(f"{f}: training half", not bad["half"], detail(
            f"min gap to the training half {m['min_place_gap_vs_region']}, to "
            f"any stream arena {m['min_place_gap_vs_train']} (margin "
            f"{rec.margin})", "half"))
        add(f"{f}: walls new", not bad["walls"], detail(
            f"{m['n_wall_seeds_shared']} of {len(arenas)} wall seeds in the "
            f"stream ({len(rec.walls)} seeds, initial draw included)"
            + (f", min Hamming to a stream wall {m['min_wall_hamming_vs_train']}"
               f"/{m['live_wall_bits']} bits" if env_cfg is not None else "")
            + (f", {len({a.wall_seed for a in arenas} & test_walls)} in test "
               "sets" if tune else ""), "walls"))
        add(f"{f}: goals reserved", not bad["goals"], detail(
            f"{m['n_goals_not_reserved']} of {len(arenas)} goals outside the "
            f"{len(rec.reserved_goals)} reserved cells, "
            f"{m['n_goal_cells_shared']} on cells the stream used", "goals"))
        add(f"{f}: spacing", not bad["spacing"], detail(
            f"min gap within the set {m['min_place_gap_within_set']} (margin "
            f"{rec.margin})", "spacing"))
        want_seed = val_seed(stream, r["kind"], r["protocol_seed"])
        if (r.get("val_seed"), r.get("val_seed_rule")) != (want_seed,
                                                           VAL_SEED_RULE):
            bad["format"].append(f"val seed {r.get('val_seed')} is not "
                                 f"val_seed(...) = {want_seed} under the "
                                 "current rule")
        if bad["format"]:
            add(f"{f}: format", False, "; ".join(bad["format"]))
        if split is not None:
            tw = {int(a["wall_seed"]) for name in excl
                  for a in records.get(name, {}).get("arenas", [])}
            again = _draw(split, rec, want_seed, r["n"], _extra_walls(rec, tw))
            same = [a.to_json() for a in again] == r["arenas"]
            plain = _draw(split, rec, want_seed, r["n"])
            n_plain = sum(a.to_json() != b for a, b in zip(plain, r["arenas"]))
            add(f"{f}: remint", same,
                ("make_val_set on the run's world.json gives the same arenas"
                 if same else "make_val_set now gives different arenas")
                + ("; equal to eval_all's set (--split "
                   f"{SPLIT} --val_seed {want_seed})" if not n_plain
                   else f"; {n_plain} arenas differ from eval_all's set, by "
                        "the extra wall exclusions"))
        # Checked against the radius directly, not through legal_start_cells.
        bad_starts = n_draws = 0
        r2 = GOAL_RADIUS * GOAL_RADIUS
        for j, a in enumerate(arenas):
            for k in range(start_draws // len(arenas) + 1):
                x, y = start_cell(stream, r["protocol_seed"], PHASES[k % 3], k,
                                  j, k, where=a)
                n_draws += 1
                if not (0 <= x < a.size and 0 <= y < a.size) or \
                        (x - a.goal[0]) ** 2 + (y - a.goal[1]) ** 2 <= r2:
                    bad_starts += 1
        add(f"{f}: start cells legal", bad_starts == 0,
            f"{bad_starts} of {n_draws} start cells outside the arena or within "
            f"the goal radius {GOAL_RADIUS}")
    return rows


def _illegal_starts(stream, protocol_seed, arenas, start_draws) -> tuple[int, int]:
    """(start cells outside the arena or within the goal radius, draws),
    checked against the radius directly, not through legal_start_cells."""
    bad_starts = n_draws = 0
    r2 = GOAL_RADIUS * GOAL_RADIUS
    for j, a in enumerate(arenas):
        for k in range(start_draws // len(arenas) + 1):
            x, y = start_cell(stream, protocol_seed, PHASES[k % 3], k, j, k, where=a)
            n_draws += 1
            if not (0 <= x < a.size and 0 <= y < a.size) or \
                    (x - a.goal[0]) ** 2 + (y - a.goal[1]) ** 2 <= r2:
                bad_starts += 1
    return bad_starts, n_draws


def _verify_same(stream, f, r, rec, records, shas, tune_walls, env_cfg, split,
                 start_draws) -> list[tuple[str, bool, str]]:
    """``verify``'s rows for one trained-region set."""
    rows = []
    arenas = [ArenaSpec.from_json(x) for x in r["arenas"]]
    p = int(r["protocol_seed"])
    paired_name = file_name("test", p)
    paired = records.get(paired_name)
    m = measure_same(arenas, rec, env_cfg)
    bad = _same_problems(r, rec, paired, shas.get(paired_name) if paired else None,
                         tune_walls, m)
    if sorted(r["excluded_walls"]["base_val"]) != sorted(rec.base_val_walls):
        bad["walls"].append("excluded other validation-arena walls than the run's")
    want_seed = val_seed(stream, SAME_KIND, p)
    if (r.get("val_seed"), r.get("val_seed_rule")) != (want_seed, SAME_VAL_SEED_RULE):
        bad["format"].append(f"val seed {r.get('val_seed')} is not the paired test "
                             f"set's {want_seed} under the current rule")

    def add(name, text, cat):
        rows.append((f"{f}: {name}", not bad[cat],
                     text + "".join(f"; {b}" for b in bad[cat][:5])))

    add("training region",
        f"{m['n_outside_region']} of {len(arenas)} outside the training region, "
        f"{m['n_at_line_placements']} at placements the lines trained on "
        f"(each used by {m['min_line_uses']}-{m['max_line_uses']} lines' arenas), "
        f"{m['n_exact_stream_arenas']} equal to a stream arena, min fraction of "
        f"cells trained {m['min_frac_cells_trained']}", "region")
    add("walls new",
        f"{m['n_wall_seeds_shared']} of {len(arenas)} wall seeds in the stream"
        + (f", min Hamming to a stream wall {m['min_wall_hamming_vs_train']}"
           f"/{m['live_wall_bits']} bits" if env_cfg is not None else "")
        + f", {len({a.wall_seed for a in arenas} & tune_walls)} in tuning sets",
        "walls")
    add("goals reserved",
        f"{m['n_goals_not_reserved']} of {len(arenas)} goals outside the "
        f"{len(rec.reserved_goals)} reserved cells, {m['n_goal_cells_shared']} on "
        "cells the stream used", "goals")
    add("spacing", f"min gap within the set {m['min_place_gap_within_set']} "
        f"(margin {rec.margin})", "spacing")
    add("paired", f"walls and goals equal {paired_name}'s, arena by arena",
        "paired")
    if bad["format"]:
        rows.append((f"{f}: format", False, "; ".join(bad["format"])))
    if split is not None:
        again = _draw_same(split, rec, want_seed, r["n"], _extra_walls(rec))
        same = [a.to_json() for a in again] == r["arenas"]
        rows.append((f"{f}: remint", same,
                     "make_val_set(space_same=True) on the run's world.json gives the "
                     "same arenas" if same else "make_val_set now gives different arenas"))
    bad_starts, n_draws = _illegal_starts(stream, p, arenas, start_draws)
    rows.append((f"{f}: start cells legal", bad_starts == 0,
                 f"{bad_starts} of {n_draws} start cells outside the arena or within "
                 f"the goal radius {GOAL_RADIUS}"))
    return rows


# ---------------------------------------------------------------------------
# CLI: pm testset ...
# ---------------------------------------------------------------------------

def parse_seeds(text: str) -> list[int]:
    """``0-7``, ``9001,9002`` or a mix of both."""
    out: list[int] = []
    for part in str(text).split(","):
        part = part.strip()
        if not part:
            continue
        lo, sep, hi = part.partition("-")
        if sep:
            out.extend(range(int(lo), int(hi) + 1))
        else:
            out.append(int(part))
    if not out:
        raise ValueError(f"no protocol seeds in {text!r}")
    return out


def _cmd_mint(args) -> int:
    if args.tuning and args.same:
        raise SystemExit("--tuning and --same name two kinds of set; give one")
    kind = "tune" if args.tuning else (SAME_KIND if args.same else "test")
    seeds = (parse_seeds(args.protocol_seeds) if args.protocol_seeds
             else list(TUNE_SEEDS if args.tuning else TEST_SEEDS))
    n = args.n if args.n is not None else KIND_N[kind]
    for p in seeds:
        res = mint(args.stream, p, n, kind, world_json=args.world_json)
        r = res["record"]["report"]
        if kind == SAME_KIND:
            print(f"{res['status']:9s} {res['path']}  sha256 {res['sha256'][:12]}  "
                  f"{r['n_envs'] - r['n_outside_region']}/{r['n_envs']} in the "
                  f"training region at lines' placements ({r['n_at_line_placements']}), "
                  f"within set >= {r['min_place_gap_within_set']}, cells trained >= "
                  f"{r['min_frac_cells_trained']}, exact stream arenas "
                  f"{r['n_exact_stream_arenas']}, wall Hamming >= "
                  f"{r['min_wall_hamming_vs_train']}/{r['live_wall_bits']}")
            continue
        print(f"{res['status']:9s} {res['path']}  sha256 {res['sha256'][:12]}  "
              f"gap to training half >= {r['min_place_gap_vs_region']}, to stream "
              f"arenas >= {r['min_place_gap_vs_train']}, within set >= "
              f"{r['min_place_gap_within_set']}, wall Hamming >= "
              f"{r['min_wall_hamming_vs_train']}/{r['live_wall_bits']}")
    return 0


def _cmd_verify(args) -> int:
    rows = verify(args.stream, remint=not args.no_remint)
    for name, ok, detail in rows:
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")
    n_bad = sum(not ok for _, ok, _ in rows)
    print(f"stream {args.stream}: {len(rows) - n_bad} passed, {n_bad} failed")
    return 1 if n_bad else 0


def _cmd_show(args) -> int:
    kind = ("tune" if args.tuning else
            SAME_KIND if args.same else kind_of(args.protocol_seed))
    r = read(args.stream, args.protocol_seed, kind)
    name = file_name(kind, args.protocol_seed)
    print(f"{testset_path(args.stream, args.protocol_seed, kind)}  sha256 "
          f"{sha256_list(args.stream)[name]}")
    print(f"{r['kind']} set, stream {r['stream']}, protocol seed "
          f"{r['protocol_seed']}, {r['n']} arenas, split {r['split']}, val seed "
          f"{r['val_seed']}")
    print(f"report: {json.dumps(r['report'], sort_keys=True)}")
    n = args.n or r["n"]
    for j, a in enumerate(r["arenas"][:n]):
        print(f"  {j:2d} {json.dumps(a, sort_keys=True)}")
    return 0


def register(subparsers) -> None:
    p = subparsers.add_parser("testset", help="test sets, tuning sets and start "
                                              "cells (B3)")
    sub = p.add_subparsers(dest="testset_cmd", metavar="<cmd>", required=True)
    m = sub.add_parser("mint", help="mint a stream's test or tuning sets")
    m.add_argument("--stream", type=int, required=True)
    m.add_argument("--protocol-seeds", default=None,
                   help=f"e.g. 0-7 or 9001,9002 (default {TEST_SEEDS[0]}-"
                        f"{TEST_SEEDS[-1]}, or {TUNE_SEEDS} with --tuning)")
    m.add_argument("--n", type=int, default=None,
                   help="arenas per set (30 for test sets, 10 for tuning sets)")
    m.add_argument("--tuning", action="store_true",
                   help="mint tuning sets (D9) instead of test sets")
    m.add_argument("--same", action="store_true",
                   help="mint trained-region test sets (test_same, plan §5 S5), "
                        "paired with the test sets of the same protocol seeds")
    m.add_argument("--world-json", default=None,
                   help="the run's world.json (default: the stream sidecar's "
                        "source_run_dir)")
    m.set_defaults(func=_cmd_mint)
    v = sub.add_parser("verify", help="check a stream's sets against §3.2")
    v.add_argument("--stream", type=int, required=True)
    v.add_argument("--no-remint", action="store_true",
                   help="skip drawing each set again from world.json")
    v.set_defaults(func=_cmd_verify)
    s = sub.add_parser("show", help="print one set")
    s.add_argument("--stream", type=int, required=True)
    s.add_argument("--protocol-seed", type=int, required=True)
    s.add_argument("--tuning", action="store_true")
    s.add_argument("--same", action="store_true", help="the trained-region set")
    s.add_argument("--n", type=int, default=None, help="print the first n arenas")
    s.set_defaults(func=_cmd_show)


__all__ = ["FORMAT_VERSION", "GOAL_RADIUS", "KIND_N", "PHASES", "SAME_KIND",
           "SAME_SPLIT", "SPLIT", "TEST_SEEDS", "VAL_SEED_RULE",
           "TUNE_SEEDS", "TestsetError", "file_name", "kind_of",
           "legal_start_cells", "load", "measure", "measure_same", "mint",
           "paired_kind", "parse_file_name", "read", "register",
           "run_split", "set_sha256", "sha256_list", "start_cell", "start_draw",
           "stream_arenas_digest", "stream_record", "testset_path", "val_seed",
           "verify"]
