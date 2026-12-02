"""Arena sets for the capacity test beyond the 30-arena test sets (B19).

The test sets (``testsets.py``) hold 30 arenas each, drawn by
``make_val_set``'s random greedy packing, which fills the held-out half after
67 to 76 arenas at the 80-cell spacing (``smoke/pm_build/B3/capacity.txt``).
A curve to N = 100 needs arenas of its own. This module draws two kinds, with
the test sets' wall and goal rules and nothing else changed.

**Lattice sets** (``lattice_p<p>.json``). Every slot of a square lattice of
pitch ``size + spacing`` (spacing = the run's margin, 80) that lies in the
held-out half: 119 arenas on the real runs (7 columns by 17 rows). The lattice
is laid on the torus with every gap, the wrap included, at least the spacing
(``axis_slots``), and shifted to hold as many legal slots as any shift can
(``max_lattice``); among the shifts that tie, the place generator picks one. A
slot is legal when ``legal_offsets_mask`` says so: inside the held-out half
(``OutsideRect.contains``), at least the margin from the training rectangle
across the torus seam, and at least the margin from every arena the stream
used. The slots are shuffled, and lifetimes draw N of them.

**Crowd sets** (``crowd_v2_n<N>_s<spacing>_p<p>.json``). N arenas packed as
a compact block at a spacing below 80: the max-count lattice of pitch
``size + spacing``, then the N legal slots nearest a random legal slot by
toroidal distance in cells between offsets (``block_order``; ties broken at
random). Every arena then has neighbours exactly ``spacing`` cells away, so
crowding grows as the spacing falls while N, the memory's load, stays fixed.
Distance in cells, not in lattice index, matters where an axis is a full
torus (stream 42's y axis): the lattice's last slot and its first are then
neighbours across a wrap gap that index distance puts at the far end, which
cut v1's blocks (``crowd_n...``, ranked by index distance) into half-discs or
strips near the cut. v1 files are no longer read. The walls and goals of a crowd set depend on
(stream, protocol seed, N) only, so the sets of one protocol seed differ across
spacings in their placement alone.

**Walls and goals** follow ``make_val_set``'s held-out rules as the test sets
apply them: wall seeds from the run's wall domain, excluding every seed the
stream used (its lines and initial draw) and the run's validation arenas'
seeds; goals from the stream's reserved goal cells (``goal_cells_val``), with
replacement only when N exceeds the 80 reserved cells.

**Seeds.** ``set_seed(tag, *parts)``: the 4-byte blake2b digest, read
big-endian, of ``"<tag>|<part>|..."`` (``SEED_RULE``), the rule
``testsets.val_seed`` uses. Each trait then draws from
``domains.trait_rng(seed, trait, 0, role="val")`` as ``make_val_set`` does.
Lattice sets use ``set_seed(LATTICE_TAG, stream, p)`` for every trait. Crowd
sets use ``set_seed(CROWD_TAG, stream, p, N)`` for walls and goals and
``set_seed(CROWD_TAG, stream, p, N, spacing)`` for placement.

**Files.** ``paths.capacity_dir()/s<stream>/arenas/`` holds the set files and
``sha256.json``. A set file holds only what defines the set, so minting again
gives the same bytes; ``mint_*`` leaves an identical file alone and refuses a
different one, and ``load_set`` refuses a file whose hash differs from
``sha256.json``.
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np

from hopfield_nav.world import domains as dom
from hopfield_nav.world.arena_stream import ArenaSpec
from hopfield_nav.world.generate import legal_mask

from .. import paths, testsets

FORMAT_VERSION = 1
LATTICE_TAG = "pm.capacity.lattice.v1"
CROWD_TAG = "pm.capacity.crowd.v1"           # the seeds; placement is CROWD_RULE
CROWD_RULE = ("v2: the n legal slots of the max-count lattice nearest a random "
              "legal slot by toroidal Euclidean distance in cells between "
              "offsets, ties broken at random")
SEED_RULE = ("int.from_bytes(hashlib.blake2b(key, digest_size=4).digest(), 'big') "
             "with key the UTF-8 string '<tag>|<part>|...', integers in decimal; "
             "lattice: tag pm.capacity.lattice.v1, parts (stream, protocol seed) "
             "for every trait; crowd: tag pm.capacity.crowd.v1, parts (stream, "
             "protocol seed, N) for walls and goals and (stream, protocol seed, "
             "N, spacing) for placement; each trait draws from "
             "domains.trait_rng(seed, trait, 0, role='val')")
PROTOCOL_SEEDS = tuple(range(8))
CROWD_N = (30, 100)
CROWD_SPACINGS = (80, 40, 20, 10, 5, 2, 0)
SHA_FILE = "sha256.json"


class ArenaSetError(RuntimeError):
    """A set cannot be drawn, written or read as asked."""


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------

def dumps(record: dict) -> bytes:
    return (json.dumps(record, indent=1, sort_keys=True) + "\n").encode("utf-8")


def write_atomic(path: Path, data: bytes) -> None:
    """Write ``data`` to a temporary file beside ``path``, then rename it.

    A reader sees either the old file or the whole new one, never a part; a
    failure before the rename leaves the old file as it was and removes the
    temporary file.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with open(tmp, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path) -> str:
    with open(path, "rb") as f:
        return sha256_bytes(f.read())


def stream_dir(stream: int) -> Path:
    return paths.capacity_dir() / f"s{int(stream)}"


def arenas_dir(stream: int) -> Path:
    return stream_dir(stream) / "arenas"


def lattice_name(protocol_seed: int) -> str:
    return f"lattice_p{int(protocol_seed)}.json"


def crowd_name(n: int, spacing: int, protocol_seed: int) -> str:
    return f"crowd_v2_n{int(n)}_s{int(spacing)}_p{int(protocol_seed)}.json"


def sha256_list(stream: int) -> dict:
    p = arenas_dir(stream) / SHA_FILE
    if not p.exists():
        return {}
    with open(p) as f:
        return dict(json.load(f))


def set_seed(tag: str, *parts) -> int:
    """The 4-byte blake2b seed of ``"<tag>|<part>|..."`` (``SEED_RULE``)."""
    key = "|".join([tag] + [str(int(p)) for p in parts])
    return int.from_bytes(hashlib.blake2b(key.encode("utf-8"),
                                          digest_size=4).digest(), "big")


# ---------------------------------------------------------------------------
# Geometry of the held-out half
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Geometry:
    """What a set must respect, read from the stream and the run's split."""

    stream: int
    size: int
    period: int
    Npos: int
    margin: int
    region: dom.Rect                 # the training rectangle
    used_boxes: tuple                # every (offset, size) the stream placed
    used_walls: frozenset            # stream walls, initial draw, validation arenas
    used_goals: frozenset            # goal cells the stream used
    reserved_goals: tuple            # sorted goal_cells_val inside the arena
    wall_domain: dom.SeedRange
    wall_resolution: int
    distal_amp: float
    source: dict                     # stream file, digest, world.json record

    @cached_property
    def legal(self) -> np.ndarray:
        """``legal_offsets_mask(self)``, computed once (read-only)."""
        out = legal_offsets_mask(self)
        out.setflags(write=False)
        return out


def geometry(stream: int) -> Geometry:
    """The geometry of ``stream``'s held-out half, from the store's stream file
    and the run's ``world.json`` (checked against it by ``testsets.run_split``)."""
    rec = testsets.stream_record(stream)
    split, info = testsets.run_split(stream)
    if not isinstance(rec.region, dom.Rect):
        raise ArenaSetError(f"stream {stream}'s training region {rec.region!r} "
                            "is not a Rect, so it has no held-out half")
    if split.period != split.Npos:
        raise ArenaSetError("the lattice assumes a torus: period must equal Npos")
    reserved = tuple(sorted((int(c[0]), int(c[1])) for c in split.goal_cells_val
                            if c[0] < rec.size and c[1] < rec.size))
    return Geometry(
        stream=int(stream), size=rec.size, period=int(split.period),
        Npos=int(split.Npos), margin=int(split.margin), region=rec.region,
        used_boxes=tuple((tuple(map(int, o)), int(s)) for o, s in split.used_boxes()),
        used_walls=frozenset(rec.walls) | frozenset(rec.base_val_walls),
        used_goals=frozenset(rec.goals), reserved_goals=reserved,
        wall_domain=split.domains.wall, wall_resolution=rec.wall_resolution,
        distal_amp=rec.distal_amp,
        source={"stream_file": os.path.basename(rec.path),
                "stream_arenas_digest": rec.arenas_digest,
                "source_run": rec.meta.get("source_run"),
                "world_spec_hash": info["world_spec_hash"],
                "world_ticks": info["world_ticks"],
                "place_region": rec.meta["generator"]["place_region"]})


def axis_sep(a, size_a, b, size_b, period):
    """``generate.axis_separation``, vectorised over numpy arrays."""
    delta = np.mod(np.asarray(b) - np.asarray(a), period)
    return np.minimum(delta - size_a, period - delta - size_b)


def pairwise_gaps(offsets, size: int, period: int) -> np.ndarray:
    """(n, n) toroidal edge-to-edge gaps (``generate.toroidal_gap``), with the
    diagonal set to the largest int64."""
    o = np.asarray(offsets, dtype=np.int64).reshape(-1, 2)
    gx = axis_sep(o[:, None, 0], size, o[None, :, 0], size, period)
    gy = axis_sep(o[:, None, 1], size, o[None, :, 1], size, period)
    g = np.maximum(gx, gy)
    np.fill_diagonal(g, np.iinfo(np.int64).max)
    return g


def region_gaps(offsets, size: int, region: dom.Rect, period: int) -> np.ndarray:
    """Toroidal gap from each footprint to the training rectangle."""
    o = np.asarray(offsets, dtype=np.int64).reshape(-1, 2)
    gx = axis_sep(o[:, 0], size, region.x0, region.w, period)
    gy = axis_sep(o[:, 1], size, region.y0, region.h, period)
    return np.maximum(gx, gy)


def legal_offsets_mask(geo: Geometry) -> np.ndarray:
    """(period, period) bool: offsets an arena of this set may take.

    The conjunction of the three tests a test-set arena passes: inside the
    held-out half by ``OutsideRect.contains`` (flat bounds and flat clearance),
    at least the margin from the training rectangle across the torus seam, and
    at least the margin from every box the stream placed (``legal_mask``).
    """
    P, s, m, r = geo.period, geo.size, geo.margin, geo.region
    v = np.arange(P)
    inb = v <= geo.Npos - s
    sep_x = np.maximum(r.x0 - (v + s), v - (r.x0 + r.w))
    sep_y = np.maximum(r.y0 - (v + s), v - (r.y0 + r.h))
    contains = (inb[:, None] & inb[None, :]) & (np.maximum.outer(sep_x, sep_y) >= m)
    gx = axis_sep(v, s, r.x0, r.w, P)
    gy = axis_sep(v, s, r.y0, r.h, P)
    clear_region = np.maximum.outer(gx, gy) >= m
    clear_boxes = legal_mask(list(geo.used_boxes), size=s, Npos=geo.Npos,
                             period=P, margin=m)
    return contains & clear_region & clear_boxes


def axis_slots(period: int, size: int, spacing: int) -> np.ndarray:
    """Slot coordinates 0, p, 2p, ... (p = size + spacing) on a circle of
    ``period``, as many as fit with every gap, the wrap included, at least
    ``spacing``: the wrap gap is ``period - (k - 1) p - size``."""
    pitch = size + spacing
    if pitch <= 0 or period < size + spacing:
        raise ArenaSetError(f"no slot fits: period {period}, size {size}, "
                            f"spacing {spacing}")
    k = (period - size - spacing) // pitch + 1
    return np.arange(k, dtype=np.int64) * pitch


def max_lattice(legal: np.ndarray, size: int, spacing: int, rng):
    """The lattice of pitch ``size + spacing`` whose shift holds the most legal
    slots, the shift drawn by ``rng`` among those that tie.

    Returns ``(pitch, shift, slots)`` where ``slots`` is a list of
    ``(x, y, i, j)``: the offset and its lattice indices, in index order.
    ``count[sx, sy]``, the number of legal slots at shift (sx, sy), is a sum of
    rolled copies of ``legal``, two passes of k rolls each.
    """
    P = legal.shape[0]
    base = axis_slots(P, size, spacing)
    L = legal.astype(np.int32)
    S = np.zeros_like(L)
    for b in base:
        S += np.roll(L, -int(b), axis=0)          # S[sx, y] = sum_i L[sx + b_i, y]
    C = np.zeros_like(L)
    for b in base:
        C += np.roll(S, -int(b), axis=1)          # C[sx, sy] = sum_j S[sx, sy + b_j]
    best = int(C.max())
    if best == 0:
        raise ArenaSetError(f"no lattice slot of pitch {size + spacing} is legal")
    ties = np.argwhere(C == best)
    sx, sy = (int(v) for v in ties[int(rng.randint(len(ties)))])
    slots = []
    for i, bx in enumerate(base):
        for j, by in enumerate(base):
            x, y = (sx + int(bx)) % P, (sy + int(by)) % P
            if legal[x, y]:
                slots.append((x, y, i, j))
    assert len(slots) == best
    return size + spacing, (sx, sy), slots


def draw_walls(geo: Geometry, seed: int, n: int) -> list[int]:
    """``make_val_set``'s held-out wall draw, excluding ``geo.used_walls``."""
    rng = dom.trait_rng(seed, "wall", 0, role="val")
    return [int(s) for s in geo.wall_domain.sample(rng, n, exclude=geo.used_walls)]


def draw_goals(geo: Geometry, seed: int, n: int) -> list[tuple[int, int]]:
    """``make_val_set``'s held-out goal draw from the reserved cells."""
    rng = dom.trait_rng(seed, "goal", 0, role="val")
    pool = list(geo.reserved_goals)
    if not pool:
        raise ArenaSetError("the stream reserves no goal cell")
    idx = rng.choice(len(pool), n, replace=n > len(pool))
    return [pool[int(i)] for i in idx]


def _specs(geo: Geometry, offsets, walls, goals) -> list[ArenaSpec]:
    return [ArenaSpec(int(w), geo.size, (int(o[0]), int(o[1])),
                      (int(g[0]), int(g[1])), geo.wall_resolution, geo.distal_amp)
            for o, w, g in zip(offsets, walls, goals)]


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------

def problems(arenas: list[ArenaSpec], geo: Geometry, spacing: int,
             legal: np.ndarray | None = None) -> list[str]:
    """Every rule a set breaks: the held-out half, the spacing within the set,
    walls and goals. Empty when the set is good."""
    legal = geo.legal if legal is None else legal
    bad = []
    offs = [a.offset for a in arenas]
    for i, a in enumerate(arenas):
        if (a.size, a.wall_resolution, a.distal_amp) != (
                geo.size, geo.wall_resolution, geo.distal_amp):
            bad.append(f"arena {i}: size, wall resolution or panorama differs "
                       "from the stream's")
        if not legal[a.offset[0] % geo.period, a.offset[1] % geo.period]:
            bad.append(f"arena {i} at {a.offset} is not a legal held-out offset")
        if a.wall_seed in geo.used_walls:
            bad.append(f"arena {i}: wall seed {a.wall_seed} was used by the "
                       "stream or its validation arenas")
        if a.goal not in geo.reserved_goals:
            bad.append(f"arena {i}: goal {a.goal} is not a reserved cell")
        if a.goal in geo.used_goals:
            bad.append(f"arena {i}: goal {a.goal} is a cell the stream used")
    rg = region_gaps(offs, geo.size, geo.region, geo.period)
    if rg.min() < geo.margin:
        bad.append(f"an arena is {int(rg.min())} cells from the training "
                   f"rectangle, below {geo.margin}")
    if len(offs) > 1:
        g = pairwise_gaps(offs, geo.size, geo.period)
        if g.min() < spacing:
            bad.append(f"two arenas are {int(g.min())} cells apart, below "
                       f"{spacing}")
    if len({a.wall_seed for a in arenas}) != len(arenas):
        bad.append("wall seeds repeat within the set")
    return bad


def report(arenas: list[ArenaSpec], geo: Geometry) -> dict:
    offs = [a.offset for a in arenas]
    rec = testsets.stream_record(geo.stream)
    m = testsets.measure(arenas, rec)
    g = pairwise_gaps(offs, geo.size, geo.period) if len(offs) > 1 else None
    m["min_place_gap_within_set"] = int(g.min()) if g is not None else None
    m["median_nearest_neighbour_gap"] = (float(np.median(g.min(1)))
                                         if g is not None else None)
    m["n_goals_repeated"] = len(arenas) - len({a.goal for a in arenas})
    return m


# ---------------------------------------------------------------------------
# Drawing and minting
# ---------------------------------------------------------------------------

def draw_lattice(geo: Geometry, protocol_seed: int, spacing: int | None = None):
    """Every legal slot of the max-count lattice, shuffled, with walls and
    goals. Returns ``(arenas, meta)``."""
    spacing = geo.margin if spacing is None else int(spacing)
    seed = set_seed(LATTICE_TAG, geo.stream, protocol_seed)
    rng = dom.trait_rng(seed, "place", 0, role="val")
    pitch, shift, slots = max_lattice(geo.legal, geo.size, spacing, rng)
    order = rng.permutation(len(slots))
    offsets = [slots[int(k)][:2] for k in order]
    n = len(offsets)
    arenas = _specs(geo, offsets, draw_walls(geo, seed, n), draw_goals(geo, seed, n))
    meta = {"seed": seed, "pitch": pitch, "shift": list(shift),
            "slots_per_axis": len(axis_slots(geo.period, geo.size, spacing)),
            "legal_slots": len(slots)}
    return arenas, meta


def draw_crowd(geo: Geometry, protocol_seed: int, n: int, spacing: int):
    """A compact block of ``n`` arenas at ``spacing``. Returns ``(arenas, meta)``."""
    seed_traits = set_seed(CROWD_TAG, geo.stream, protocol_seed, n)
    seed_place = set_seed(CROWD_TAG, geo.stream, protocol_seed, n, spacing)
    rng = dom.trait_rng(seed_place, "place", 0, role="val")
    pitch, shift, slots = max_lattice(geo.legal, geo.size, int(spacing), rng)
    if len(slots) < n:
        raise ArenaSetError(f"the lattice of pitch {pitch} holds {len(slots)} "
                            f"legal slots, fewer than {n}")
    xy = np.array([s[:2] for s in slots], dtype=np.int64)
    c = int(rng.randint(len(slots)))
    order, d2 = block_order(xy, c, geo.period, rng)
    order = order[:n]                                  # nearest first
    offsets = [slots[int(k)][:2] for k in order]
    arenas = _specs(geo, offsets, draw_walls(geo, seed_traits, n),
                    draw_goals(geo, seed_traits, n))
    meta = {"seed_traits": seed_traits, "seed_place": seed_place,
            "rule": CROWD_RULE, "pitch": pitch, "shift": list(shift),
            "legal_slots": len(slots), "center_offset": [int(v) for v in xy[c]],
            "center_index": [int(v) for v in slots[c][2:]],
            "max_radius_cells": float(np.sqrt(d2[order].max()))}
    return arenas, meta


def block_order(xy: np.ndarray, center: int, period: int, rng):
    """Slots ``xy`` (n, 2) ordered by toroidal Euclidean distance in cells
    from slot ``center``, ties broken by ``rng``. Returns ``(order, d2)``."""
    xy = np.asarray(xy, dtype=np.int64)
    d = np.mod(xy - xy[center], period)
    d = np.minimum(d, period - d)
    d2 = (d.astype(np.float64) ** 2).sum(1)
    tie = rng.random_sample(len(xy))
    return np.lexsort((tie, d2)), d2


def _record(geo: Geometry, kind: str, protocol_seed: int, spacing: int,
            arenas, meta, n_block=None) -> dict:
    return {
        "format_version": FORMAT_VERSION,
        "kind": kind,
        "stream": geo.stream,
        "protocol_seed": int(protocol_seed),
        "spacing": int(spacing),
        "n": len(arenas),
        "block_n": n_block,
        "seed_rule": SEED_RULE,
        "lattice": meta,
        "arenas": [a.to_json() for a in arenas],
        "source": dict(geo.source),
        "geometry": {"place_region": geo.source["place_region"],
                     "margin": geo.margin, "period": geo.period,
                     "Npos": geo.Npos, "size": geo.size},
        "report": report(arenas, geo),
    }


def _write_set(stream: int, name: str, record: dict) -> dict:
    path = arenas_dir(stream) / name
    data = dumps(record)
    sha = sha256_bytes(data)
    status = "written"
    if path.exists():
        if path.read_bytes() != data:
            raise ArenaSetError(f"{path} exists with different contents (sha256 "
                                f"{sha256_file(path)[:12]}, new draw {sha[:12]}); "
                                "a minted set is never changed")
        status = "unchanged"
    else:
        write_atomic(path, data)
    shas = sha256_list(stream)
    if shas.get(name) not in (None, sha):
        raise ArenaSetError(f"{SHA_FILE} records {shas[name][:12]} for {name}, "
                            f"which hashes to {sha[:12]}")
    if shas.get(name) != sha:
        shas[name] = sha
        write_atomic(arenas_dir(stream) / SHA_FILE, dumps(shas))
    return {"path": path, "sha256": sha, "status": status, "record": record}


def mint_lattice(stream: int, protocol_seed: int, geo: Geometry | None = None) -> dict:
    geo = geo or geometry(stream)
    arenas, meta = draw_lattice(geo, protocol_seed)
    bad = problems(arenas, geo, geo.margin)
    if bad:
        raise ArenaSetError(f"stream {stream} lattice p{protocol_seed} fails:\n    "
                            + "\n    ".join(bad))
    rec = _record(geo, "lattice", protocol_seed, geo.margin, arenas, meta)
    return _write_set(stream, lattice_name(protocol_seed), rec)


def mint_crowd(stream: int, protocol_seed: int, n: int, spacing: int,
               geo: Geometry | None = None) -> dict:
    geo = geo or geometry(stream)
    arenas, meta = draw_crowd(geo, protocol_seed, n, spacing)
    bad = problems(arenas, geo, spacing)
    if bad:
        raise ArenaSetError(f"stream {stream} crowd n{n} s{spacing} "
                            f"p{protocol_seed} fails:\n    " + "\n    ".join(bad))
    rec = _record(geo, "crowd", protocol_seed, spacing, arenas, meta, n_block=n)
    return _write_set(stream, crowd_name(n, spacing, protocol_seed), rec)


def mint_all(stream: int, protocol_seeds=PROTOCOL_SEEDS, crowd_n=CROWD_N,
             spacings=CROWD_SPACINGS, log=print) -> list[dict]:
    geo = geometry(stream)
    out = []
    for p in protocol_seeds:
        out.append(mint_lattice(stream, p, geo))
        for n in crowd_n:
            for s in spacings:
                out.append(mint_crowd(stream, p, n, s, geo))
    for r in out:
        rep = r["record"]["report"]
        log(f"{r['status']:9s} {r['path'].name:28s} sha256 {r['sha256'][:12]}  "
            f"n {r['record']['n']:3d}  gap within >= "
            f"{rep['min_place_gap_within_set']}, to training half >= "
            f"{rep['min_place_gap_vs_region']}, to stream arenas >= "
            f"{rep['min_place_gap_vs_train']}")
    return out


def load_set(stream: int, name: str) -> tuple[list[ArenaSpec], str, dict]:
    """A minted set's arenas, its sha256 and its record, refused unless the
    file's hash is the one ``sha256.json`` holds."""
    path = arenas_dir(stream) / name
    if not path.exists():
        raise ArenaSetError(f"no set file {path}; mint it first "
                            "(python -m analysis.paper_memory.capacity arenas)")
    want = sha256_list(stream).get(name)
    data = path.read_bytes()
    got = sha256_bytes(data)
    if want is None or got != want:
        raise ArenaSetError(f"{path} hashes to {got[:12]}, {SHA_FILE} records "
                            f"{(want or 'nothing')[:12]}")
    rec = json.loads(data)
    return [ArenaSpec.from_json(d) for d in rec["arenas"]], got, rec


__all__ = ["ArenaSetError", "CROWD_N", "CROWD_SPACINGS", "Geometry",
           "PROTOCOL_SEEDS", "SEED_RULE", "arenas_dir", "axis_slots",
           "crowd_name", "draw_crowd", "draw_goals", "draw_lattice",
           "draw_walls", "geometry", "lattice_name", "legal_offsets_mask",
           "load_set", "max_lattice", "mint_all", "mint_crowd", "mint_lattice",
           "pairwise_gaps", "problems", "region_gaps", "set_seed",
           "sha256_file", "stream_dir", "write_atomic"]
