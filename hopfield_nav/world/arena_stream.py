"""A recorded arena stream: the train arenas of every update, one line each.

The paper's memory section trains every model on Agent-HaSH's exact arenas
(``docs/PAPER_MEMORY_SECTION_PLAN.md`` §1, "The same arenas for every model").
``analysis/paper_memory/stream.py`` writes the file by replaying the run's
refresher; this module holds the format, the reader and the hash, and sits in
``world`` so that the refresher (``training/refresh.py``) can read a stream
without importing ``analysis``.

The file is gzip-compressed JSON lines. Line ``u`` (counted from 1) holds the
arenas update ``u`` trains on, in the order the run's worlds hold them::

    {"update": u, "hash": "<sha256>", "arenas": [<ArenaSpec.to_json()>, ...]}

A sidecar ``<name>.meta.json`` beside it records the stream's seed and where
the stream came from. A run longer than the file cycles: update ``u`` reads
line ``((u - 1) mod n) + 1``, so update ``n + 1`` reads line 1 again.
"""
from __future__ import annotations

import dataclasses
import gzip
import hashlib
import json
import os
from dataclasses import dataclass

from .spec import EnvSpec

STREAM_SUFFIX = ".jsonl.gz"
META_SUFFIX = ".meta.json"
FORMAT_VERSION = 1

TRAITS = ("place", "wall", "goal", "size")


@dataclass(frozen=True)
class ArenaSpec:
    """One arena, with everything that decides its walls, panorama and goal.

    ``wall_seed``, ``size`` and ``wall_resolution`` fix the wall code
    (``GridEnv`` draws it first from ``RandomState(wall_seed)``).
    ``wall_seed`` and ``distal_amp`` fix the panorama (``env.panorama_for``).
    ``offset`` is the arena's top-left cell on the scaffold, and ``goal`` is the
    goal cell in arena coordinates.
    """

    wall_seed: int
    size: int
    offset: tuple[int, int]
    goal: tuple[int, int]
    wall_resolution: int
    distal_amp: float

    def to_json(self) -> dict:
        return {"wall_seed": int(self.wall_seed), "size": int(self.size),
                "offset": [int(self.offset[0]), int(self.offset[1])],
                "goal": [int(self.goal[0]), int(self.goal[1])],
                "wall_resolution": int(self.wall_resolution),
                "distal_amp": float(self.distal_amp)}

    @staticmethod
    def from_json(d: dict) -> "ArenaSpec":
        return ArenaSpec(int(d["wall_seed"]), int(d["size"]),
                         (int(d["offset"][0]), int(d["offset"][1])),
                         (int(d["goal"][0]), int(d["goal"][1])),
                         int(d["wall_resolution"]), float(d["distal_amp"]))

    @staticmethod
    def from_env_spec(spec: EnvSpec, env_cfg) -> "ArenaSpec":
        """The generator's spec plus the two env settings that shape the arena."""
        return ArenaSpec(int(spec.wall_seed), int(spec.size),
                         (int(spec.offset[0]), int(spec.offset[1])),
                         (int(spec.goal[0]), int(spec.goal[1])),
                         int(env_cfg.wall_resolution), float(env_cfg.distal_amp))

    @staticmethod
    def from_env(env, offset) -> "ArenaSpec":
        """Read a built env back as a spec: what the run actually trains on."""
        return ArenaSpec(int(env.seed), int(env.size),
                         (int(offset[0]), int(offset[1])),
                         (int(env.goal_location[0]), int(env.goal_location[1])),
                         int(env.wall_resolution), float(env.distal_amp))

    def to_env_spec(self) -> EnvSpec:
        return EnvSpec(int(self.wall_seed), int(self.size),
                       (int(self.offset[0]), int(self.offset[1])),
                       (int(self.goal[0]), int(self.goal[1])))

    def env_config(self, env_cfg):
        """``env_cfg`` with this arena's size, wall resolution and panorama.

        Raises if ``env_cfg`` sets the wall resolution or panorama amplitude to
        something else, because building from it would give different walls or
        a different panorama while the spec claims these ones.
        """
        bad = [f"{k}: spec {want}, config {getattr(env_cfg, k)}"
               for k, want in (("wall_resolution", self.wall_resolution),
                               ("distal_amp", self.distal_amp))
               if getattr(env_cfg, k) != want]
        if bad:
            raise ValueError("the env config does not build this arena: "
                             + "; ".join(bad))
        return dataclasses.replace(env_cfg, size=int(self.size))


def specs_hash(arenas) -> str:
    """sha256 of the arenas as canonical JSON, in the order given."""
    blob = json.dumps([a.to_json() for a in arenas], sort_keys=True,
                      separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def world_arenas(worlds) -> list[ArenaSpec]:
    """Every train env of ``worlds``, read back as specs, in run order."""
    return [ArenaSpec.from_env(env, off)
            for w in worlds for env, off in zip(w.envs, w.offsets)]


def meta_path(path) -> str:
    p = str(path)
    if not p.endswith(STREAM_SUFFIX):
        raise ValueError(f"a stream file ends in {STREAM_SUFFIX}, got {p}")
    return p[:-len(STREAM_SUFFIX)] + META_SUFFIX


def line_of(u: int, n_lines: int) -> int:
    """The line update ``u`` reads (1-indexed, cycling past the last line)."""
    u = int(u)
    if u < 1:
        raise ValueError(f"updates count from 1, got {u}")
    return (u - 1) % int(n_lines) + 1


def write_stream(path, lines, meta: dict) -> dict:
    """Write ``lines`` (one list of ArenaSpec per update) and the sidecar.

    Both files are written to a temporary name and renamed, so a reader never
    sees half a stream. Returns the meta as written, with the stream file's
    own sha256 and line count added.
    """
    path = str(path)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    # mtime=0 keeps the gzip header free of the write time, so the same stream
    # always gives the same bytes and the same file hash.
    with open(tmp, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb",
                                               mtime=0) as gz:
        for u, arenas in enumerate(lines, start=1):
            row = {"update": u, "hash": specs_hash(arenas),
                   "arenas": [a.to_json() for a in arenas]}
            gz.write((json.dumps(row, sort_keys=True) + "\n").encode("utf-8"))
    with open(tmp, "rb") as f:
        file_sha = hashlib.sha256(f.read()).hexdigest()
    meta = dict(meta, format_version=FORMAT_VERSION, n_updates=len(lines),
                file=os.path.basename(path), file_sha256=file_sha)
    mtmp = meta_path(path) + ".tmp"
    with open(mtmp, "w") as f:
        json.dump(meta, f, indent=2, sort_keys=True)
    os.replace(tmp, path)
    os.replace(mtmp, meta_path(path))
    return meta


class ArenaStream:
    """A stream file, read whole and checked line by line on load."""

    def __init__(self, lines, meta: dict | None = None, path: str | None = None):
        self._lines = [tuple(a) for a in lines]
        if not self._lines:
            raise ValueError("an arena stream needs at least one update")
        self._hashes = [specs_hash(a) for a in self._lines]
        self.meta = dict(meta or {})
        self.path = path

    @classmethod
    def read(cls, path) -> "ArenaStream":
        """Load a stream and its sidecar, refusing any line that fails its hash."""
        path = str(path)
        lines = []
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for i, text in enumerate(f, start=1):
                row = json.loads(text)
                if int(row["update"]) != i:
                    raise ValueError(f"{path}: line {i} says update "
                                     f"{row['update']}; lines must run 1, 2, ...")
                arenas = tuple(ArenaSpec.from_json(d) for d in row["arenas"])
                if specs_hash(arenas) != row["hash"]:
                    raise ValueError(f"{path}: line {i}'s arenas do not match "
                                     "the hash recorded beside them")
                lines.append(arenas)
        meta = {}
        if os.path.exists(meta_path(path)):
            with open(meta_path(path)) as f:
                meta = json.load(f)
            if meta.get("n_updates") not in (None, len(lines)):
                raise ValueError(f"{path}: the sidecar says {meta['n_updates']} "
                                 f"updates, the file holds {len(lines)}")
        return cls(lines, meta=meta, path=path)

    def __len__(self) -> int:
        return len(self._lines)

    @property
    def seed(self) -> int | None:
        s = self.meta.get("seed")
        return None if s is None else int(s)

    def line(self, u: int) -> int:
        return line_of(u, len(self._lines))

    def update(self, u: int) -> tuple[ArenaSpec, ...]:
        """Update ``u``'s arenas, in file order."""
        return self._lines[self.line(u) - 1]

    def update_hash(self, u: int) -> str:
        return self._hashes[self.line(u) - 1]

    def lifetimes(self, u: int, n: int = 10) -> tuple[tuple[ArenaSpec, ...], ...]:
        """Update ``u``'s arenas cut into consecutive lifetimes of ``n``.

        With 20 arenas and ``n = 10`` that is arenas 0 to 9 and 10 to 19. No
        arena is in two lifetimes and the file order is kept.
        """
        arenas = self.update(u)
        if n < 1 or len(arenas) % n:
            raise ValueError(f"{len(arenas)} arenas do not cut into lifetimes "
                             f"of {n}")
        return tuple(arenas[i:i + n] for i in range(0, len(arenas), n))

    def used(self, trait: str) -> set:
        """Every value the stream's lines use for one trait.

        ``place`` gives ``(offset, size)`` boxes, the form ``GeneratedSplit.used``
        keeps; ``wall`` gives seeds, ``goal`` arena-local cells and ``size``
        sizes. Cycling repeats lines, so these sets are the same for any run
        length.
        """
        get = {"place": lambda a: (a.offset, a.size),
               "wall": lambda a: a.wall_seed,
               "goal": lambda a: a.goal,
               "size": lambda a: a.size}
        if trait not in get:
            raise ValueError(f"unknown trait {trait!r}, expected one of {TRAITS}")
        return {get[trait](a) for arenas in self._lines for a in arenas}


__all__ = ["ArenaSpec", "ArenaStream", "META_SUFFIX", "STREAM_SUFFIX",
           "line_of", "meta_path", "specs_hash", "world_arenas", "write_stream"]
