"""Per-arena grid-code tables for the test and tuning sets (B23).

The grid arm of the in-weights, meta-learned and in-context agents (plan
section 2.1, "scaffold only"; section 6, wave 2 priority 1) feeds the grid
code at the agent's cell in place of xi. In training, ``train_navigate``'s
collector reads it from ``memory_backend.grid_code_for(cfg)``, the class
``hopfield_nav.memory.grid_code.SmoothedGridCode``. This module writes, once
per test or tuning set, the code at every cell of every arena, in B18's
scheme (``xi_tables``), so a protocol worker reads the same numbers the
collector fed in training from a file, as the xi arms do.

**The vector.** The smoothed grid code that the scaffold encoder reads, at
the cell's scaffold position ``(gx, gy) = clip(cell + offset, 0, Npos - 1)``:

    smooth_gbook(gen_gbook_2d(lambdas, Ng, Npos), lambdas, fwhm_ratio)[:, gx, gy]

as float32, on Agent-HaSH's scaffold (seed 42's ``run.json``: lambdas 11, 12
and 13, Npos 1716 = prod(lambdas), fwhm_ratio 0.25), so ``Ng = 121 + 144 +
169 = 434``. ``VectorHash.precompute_encoded_phi`` builds that book and hands
the encoder its rows (``flat = sgb.reshape(Ng, Npos * Npos).T.astype(
float32)``), so this is exactly the encoder's input at the cell.
Module ``m`` (period ``l``) fills elements ``offset_m`` to ``offset_m + l^2``
with a wrapped Gaussian bump on the ``l x l`` torus, element ``i * l + j``
being ``exp(-(d(i, gx mod l)^2 + d(j, gy mod l)^2) / (2 sigma^2))``, with
``d`` the wrapped distance and ``sigma = l fwhm_ratio / (2 sqrt(2 ln 2))``:
peak 1 at the phase, no normalisation. ``SmoothedGridCode`` builds each
module's ``(l, l, l^2)`` table from that module's own smoothed book and
equals the full book bit for bit (``hopfield_nav/tests/test_grid_memory.py``;
B23's test checks it against ``precompute_encoded_phi``'s own rows at the
full 1716 x 1716 scaffold).

**What a table holds.** ``grid[j, x, y, :]`` is arena ``j``'s grid code at its
local cell ``(x, y)``, float32, exactly what the policy's ``grid_code``
channel receives at that cell. ``build`` makes it with the collector's own
lookup, ``grid_code_for(cfg).at_local(cells, offset)``, with ``cfg`` read
from seed 42's ``run.json``. No GPU and no scaffold are involved: the code is
a function of the cell's phases, computed in numpy on the CPU, so a table is
bit-exact on every machine.

**The lookup rule** is xi's (``xi_tables.snap``): the env's float64 position
clipped to ``[0, size - 1]`` and rounded half to even, ``alias_mod`` 0.
``grid_at`` is ``xi_tables.xi_at``.

**No unit-variance scale.** The tables hold the raw code. The grid arm scales
it to unit variance per element inside the model, by xi's rule
(``hopfield_nav/policy/grid_scale.py``; ``NavAgent.forward`` multiplies the
``grid_code`` slice by the ``grid_code_scale`` buffer every checkpoint
carries).

**Files.** ``paths.grid_tables_dir()/s<stream>/test_p<p>_n30.npz`` and
``tune_p<p>_n10.npz``. Each holds ``grid`` (n, size, size, Ng) and ``meta``,
a JSON string: the set's sha256 and arenas, the scaffold settings that
determine the code and where they were read, the lookup rule, the code's git
sha and the build's host. 0.69 MB per arena at size 20.

    scripts/pm grid build --stream 42 --all
    scripts/pm grid check --stream 42
"""
from __future__ import annotations

import dataclasses
import json
import socket
import sys
import time
from pathlib import Path

import numpy as np

from hopfield_nav.world.arena_stream import ArenaSpec

from . import paths
from . import testsets
from . import xi_tables

FORMAT_VERSION = 1
CONFIG_SEED = xi_tables.CONFIG_SEED
KINDS = xi_tables.KINDS
#: The scaffold Agent-HaSH ran on, which the contract's grid arm pins.
SCAFFOLD = {"lambdas": [11, 12, 13], "Npos": 1716, "fwhm_ratio": 0.25, "alias_mod": 0}
CODE_CLASS = "hopfield_nav.memory.grid_code.SmoothedGridCode"
LOOKUP_RULE = (
    "cell = np.clip(np.round(pos).astype(np.int32), 0, size - 1) on the env's "
    "float64 position (ContinuousVecEnv.positions; np.round is half to even), "
    "then grid[cell] = SmoothedGridCode.at(clip(cell + offset, 0, Npos - 1)) "
    "(memory_backend.grid_code_for(cfg).at_local, the collector's grid_code "
    "channel, alias_mod 0), float32")
VECTOR = ("smooth_gbook(gen_gbook_2d(lambdas, Ng, Npos), lambdas, fwhm_ratio)"
          "[:, gx, gy] as float32: the rows VectorHash.precompute_encoded_phi hands "
          "the encoder")
UNIT_VAR_NOTE = (
    "not applied: the model scales the grid code to unit variance per element "
    "itself (hopfield_nav/policy/grid_scale.py, xi's rule; NavAgent.forward "
    "multiplies the grid_code slice by the grid_code_scale buffer)")
#: Scaffold settings that determine the code, compared between a table, the
#: config source, the stream's own run and a checkpoint's config.
SCAFFOLD_KEYS = ("lambdas", "Npos", "fwhm_ratio", "alias_mod")


class GridTableError(RuntimeError):
    """A table cannot be built or read as asked."""


def file_name(kind: str, protocol_seed: int) -> str:
    return xi_tables.file_name(kind, protocol_seed)


def table_path(stream: int, kind: str, protocol_seed: int) -> Path:
    return paths.grid_tables_dir() / f"s{int(stream)}" / file_name(kind, protocol_seed)


def grid_at(table, pos) -> np.ndarray:
    """The env's grid code at ``pos``; ``xi_tables.xi_at``'s rule."""
    return xi_tables.xi_at(table, pos)


@dataclasses.dataclass(frozen=True)
class GridTables:
    """The tables of one set: ``grid`` (n, size, size, Ng), its arenas, its
    meta. The interface of ``xi_tables.XiTables``."""

    grid: np.ndarray
    arenas: tuple
    meta: dict

    def __len__(self) -> int:
        return int(self.grid.shape[0])

    def __getitem__(self, j: int) -> np.ndarray:
        return self.grid[j]

    def at(self, j: int, pos) -> np.ndarray:
        return grid_at(self.grid[j], pos)


# ---------------------------------------------------------------------------
# The config source and the code
# ---------------------------------------------------------------------------

def scaffold_of(cfg) -> dict:
    """The settings of ``cfg`` that determine its grid code and lookup."""
    lambdas = [int(v) for v in cfg.vectorhash.lambdas]
    npos = cfg.vectorhash.Npos
    return {"lambdas": lambdas,
            "Npos": int(npos) if npos is not None else int(np.prod(lambdas)),
            "fwhm_ratio": float(cfg.fwhm_ratio),
            "alias_mod": int(getattr(cfg.hopfield, "alias_mod", 0) or 0)}


def _canon(v) -> str:
    return json.dumps(v, sort_keys=True)


def check_grid_scaffold(cfg, tables) -> None:
    """The tables were built from the scaffold the checkpoint's config names
    (every ``SCAFFOLD_KEYS`` key, as sorted JSON), or ``protocol.
    ProtocolError`` naming every difference. Both drivers that read the grid
    code call it before they plan anything."""
    from .protocol import ProtocolError

    want = scaffold_of(cfg)
    have = (getattr(tables, "meta", None) or {}).get("scaffold")
    if not isinstance(have, dict):
        raise ProtocolError("the grid tables record no scaffold settings "
                            "(meta['scaffold']), so nothing shows they fit the checkpoint")
    diff = {k: (have.get(k), want[k]) for k in SCAFFOLD_KEYS
            if _canon(have.get(k)) != _canon(want[k])}
    if diff:
        raise ProtocolError("the grid tables were built from other scaffold settings "
                            f"than the checkpoint's config names, as (tables, "
                            f"checkpoint): {diff}")


def source_settings(seed: int = CONFIG_SEED) -> dict:
    """What a table records about its source: seed ``seed``'s ``run.json``,
    checked against ``SCAFFOLD`` (the contract's grid arm)."""
    path = xi_tables.config_run_json(seed)
    _, cfg, run_sha = xi_tables._read_run(path)
    sc = scaffold_of(cfg)
    if _canon(sc) != _canon(SCAFFOLD):
        raise GridTableError(f"{path}'s scaffold {sc} is not the grid arm's {SCAFFOLD}")
    return {"scaffold": sc,
            "vectorhash": dataclasses.asdict(cfg.vectorhash),
            "config_source": {"run_json": str(path), "run_json_sha256": run_sha,
                              "seed": int(seed)}}


def check_stream_run(stream: int, source: dict) -> dict:
    """Refuse a stream whose own source run used other scaffold settings."""
    from .stream import Stream
    s = Stream.load(int(stream))
    run_dir = s.meta.get("source_run_dir")
    if not run_dir:
        raise GridTableError(f"stream {stream}'s sidecar names no source_run_dir")
    path = Path(run_dir) / "run.json"
    _, cfg, sha = xi_tables._read_run(path)
    want = s.meta.get("run_json_sha256")
    if want and sha != want:
        raise GridTableError(f"{path} changed since stream {stream} was exported")
    theirs = scaffold_of(cfg)
    diff = {k: (theirs[k], source["scaffold"][k]) for k in SCAFFOLD_KEYS
            if _canon(theirs[k]) != _canon(source["scaffold"][k])}
    if diff:
        raise GridTableError(f"stream {stream}'s run ({path}) used other scaffold "
                             f"settings than the config source: {diff}")
    return {"run_json": str(path), "run_json_sha256": sha}


def code_for(scaffold: dict):
    """The collector's code object for these settings (``grid_code_for``)."""
    from types import SimpleNamespace

    from hopfield_nav.memory import backend as memory_backend
    cfg = SimpleNamespace(vectorhash=SimpleNamespace(lambdas=list(scaffold["lambdas"]),
                                                     Npos=int(scaffold["Npos"])),
                          fwhm_ratio=float(scaffold["fwhm_ratio"]))
    return memory_backend.grid_code_for(cfg)


def _build_info() -> dict:
    return {"device": "cpu", "numpy": np.__version__, "host": socket.gethostname()}


# ---------------------------------------------------------------------------
# Building
# ---------------------------------------------------------------------------

def arena_table(code, spec: ArenaSpec) -> np.ndarray:
    """One arena's ``(size, size, Ng)`` float32 table, from the collector's
    lookup (``at_local`` on the cells and the arena's offset)."""
    size = int(spec.size)
    gx, gy = np.meshgrid(np.arange(size), np.arange(size), indexing="ij")
    cells = np.stack([gx.ravel(), gy.ravel()], axis=1).astype(np.int32)
    g = code.at_local(cells, (int(spec.offset[0]), int(spec.offset[1])))
    if g.dtype != np.float32:
        raise GridTableError(f"the code is {g.dtype}, the channel reads float32")
    return np.ascontiguousarray(g.reshape(size, size, -1))


def _meta(stream, kind, protocol_seed, record, set_sha, grid, source, code) -> dict:
    return {
        "format_version": FORMAT_VERSION,
        "stream": int(stream), "kind": kind, "protocol_seed": int(protocol_seed),
        "n": int(record["n"]),
        "testset_file": testsets.file_name(kind, protocol_seed),
        "testset_sha256": set_sha,
        "arenas": record["arenas"],
        "shape": [int(v) for v in grid.shape], "dtype": str(grid.dtype),
        "layout": "grid[j, x, y, :] is arena j's grid code at its local cell (x, y)",
        "vector": VECTOR,
        "lookup_rule": LOOKUP_RULE,
        "unit_variance": UNIT_VAR_NOTE,
        "code": {"class": CODE_CLASS, "lambdas": list(code.lambdas),
                 "Npos": int(code.Npos), "fwhm_ratio": float(code.fwhm_ratio),
                 "Ng": int(code.Ng)},
        "scaffold": source["scaffold"],
        "vectorhash": source.get("vectorhash"),
        "config_source": source["config_source"],
        "stream_run": source.get("stream_run"),
        "build": dict(_build_info(), git=xi_tables._git_sha(),
                      built_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                      argv=list(sys.argv)),
    }


def build(stream: int, kind: str, protocol_seed: int, n: int | None = None, *,
          source: dict | None = None) -> dict:
    """Write the tables of one set and return ``{"path", "meta", "seconds"}``.
    ``source`` defaults to ``source_settings()`` plus the stream's check."""
    stream, protocol_seed = int(stream), int(protocol_seed)
    if kind not in KINDS:
        raise ValueError(f"kind is one of {KINDS}, got {kind!r}")
    n = xi_tables._set_n(kind, n)
    if source is None:
        source = source_settings()
        source["stream_run"] = check_stream_run(stream, source)
    t0 = time.time()
    record = testsets.read(stream, protocol_seed, kind)    # refuses a changed file
    set_sha = testsets.set_sha256(stream, protocol_seed, kind)
    if record["n"] != n:
        raise GridTableError(f"{testsets.file_name(kind, protocol_seed)} holds "
                             f"{record['n']} arenas, a {kind} set has {n}")
    arenas = [ArenaSpec.from_json(d) for d in record["arenas"]]
    sizes = {a.size for a in arenas}
    if len(sizes) != 1:
        raise GridTableError(f"the set mixes arena sizes {sorted(sizes)}")
    code = code_for(source["scaffold"])
    grid = np.stack([arena_table(code, a) for a in arenas])
    meta = _meta(stream, kind, protocol_seed, record, set_sha, grid, source, code)
    path = table_path(stream, kind, protocol_seed)
    xi_tables.write_atomic(path, {"grid": grid}, meta)
    back = load(stream, kind, protocol_seed)
    if not np.array_equal(back.grid, grid) or back.grid.dtype != grid.dtype:
        raise GridTableError(f"{path} does not read back as written")
    return {"path": path, "meta": meta, "seconds": time.time() - t0}


# ---------------------------------------------------------------------------
# Loading and checking
# ---------------------------------------------------------------------------

def _read_npz(path: Path) -> tuple[dict, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        if "meta" not in z.files or "grid" not in z.files:
            raise GridTableError(f"{path} holds {z.files}, not grid and meta")
        meta = json.loads(z["meta"].item())
        grid = z["grid"]
    return meta, grid


def load(stream: int, kind: str, protocol_seed: int,
         n: int | None = None) -> GridTables:
    """The tables of one set; ``n`` takes the first ``n`` arenas. Raises
    ``GridTableError`` if the table is missing, if its set changed since it
    was built or since it was minted, or if it was built for another scaffold
    than the grid arm's or in another format."""
    stream, protocol_seed = int(stream), int(protocol_seed)
    path = table_path(stream, kind, protocol_seed)
    if not path.exists():
        raise GridTableError(f"no grid table {path}; build it with pm grid build "
                             f"--stream {stream} --kind {kind}")
    meta, grid = _read_npz(path)
    if meta.get("format_version") != FORMAT_VERSION:
        raise GridTableError(f"{path} is format {meta.get('format_version')}, this "
                             f"code reads {FORMAT_VERSION}")
    if (meta.get("stream"), meta.get("kind"), meta.get("protocol_seed")) != (
            stream, kind, protocol_seed):
        raise GridTableError(f"{path}'s header does not match its name")
    try:
        record = testsets.read(stream, protocol_seed, kind)
        set_sha = testsets.set_sha256(stream, protocol_seed, kind)
    except testsets.TestsetError as exc:
        raise GridTableError(f"{path}: its set cannot be read: {exc}") from exc
    if meta.get("testset_sha256") != set_sha:
        raise GridTableError(
            f"{path} was built for {meta.get('testset_file')} at sha256 "
            f"{str(meta.get('testset_sha256'))[:12]}, and the set is now "
            f"{set_sha[:12]}; rebuild the table")
    if meta.get("arenas") != record["arenas"]:
        raise GridTableError(f"{path}'s arenas differ from its set's")
    if _canon(meta.get("scaffold")) != _canon(SCAFFOLD):
        raise GridTableError(f"{path} was built on scaffold {meta.get('scaffold')}, "
                             f"not the grid arm's {SCAFFOLD}")
    size = record["arenas"][0]["size"]
    ng = sum(int(l) ** 2 for l in SCAFFOLD["lambdas"])
    if grid.dtype != np.float32 or list(grid.shape) != [record["n"], size, size, ng] \
            or list(grid.shape) != meta.get("shape"):
        raise GridTableError(f"{path} holds grid {grid.dtype} {grid.shape}, the set "
                             f"needs ({record['n']}, {size}, {size}, {ng}) float32")
    arenas = tuple(ArenaSpec.from_json(d) for d in record["arenas"])
    if n is not None:
        if not 1 <= int(n) <= len(arenas):
            raise ValueError(f"the set holds {len(arenas)} arenas, asked for {n}")
        grid, arenas = grid[:int(n)], arenas[:int(n)]
    return GridTables(grid=grid, arenas=arenas, meta=meta)


def stale_reasons(meta: dict, stream: int, kind: str, protocol_seed: int,
                  source: dict) -> list[str]:
    out = []
    if meta.get("format_version") != FORMAT_VERSION:
        out.append(f"format {meta.get('format_version')}, current {FORMAT_VERSION}")
    try:
        sha = testsets.set_sha256(stream, protocol_seed, kind)
    except testsets.TestsetError as exc:
        out.append(str(exc))
    else:
        if meta.get("testset_sha256") != sha:
            out.append(f"set sha256 {str(meta.get('testset_sha256'))[:12]}, now {sha[:12]}")
    sc = meta.get("scaffold") or {}
    for k in SCAFFOLD_KEYS:
        if _canon(sc.get(k)) != _canon(source["scaffold"][k]):
            out.append(f"scaffold {k} {sc.get(k)!r}, source {source['scaffold'][k]!r}")
    return out


def check(stream: int, source: dict | None = None) -> list[tuple[str, bool, str]]:
    """Reload every table of ``stream`` and check it: ``(check, ok, detail)``
    rows. Every minted set has a table ``load`` accepts, built for the current
    set and scaffold, and equal bit for bit to the code computed again here
    from the collector's lookup."""
    stream = int(stream)
    rows = []
    source = source or source_settings()
    sets = xi_tables._minted(stream)
    rows.append(("sets", bool(sets), f"{len(sets)} minted sets in "
                                     f"{paths.testsets_dir(stream)}"))
    d = paths.grid_tables_dir() / f"s{stream}"
    names = {file_name(k, p) for k, p in sets}
    orphans = sorted(p.name for p in d.glob("*.npz") if p.name not in names) \
        if d.exists() else []
    rows.append(("no orphans", not orphans, f"tables without a minted set: {orphans}"))
    code = code_for(source["scaffold"])
    for kind, p in sets:
        name = file_name(kind, p)
        try:
            t = load(stream, kind, p)
        except GridTableError as exc:
            rows.append((name, False, str(exc)))
            continue
        bad = stale_reasons(t.meta, stream, kind, p, source)
        again = np.stack([arena_table(code, a) for a in t.arenas])
        if again.tobytes() != t.grid.tobytes():
            bad.append(f"{int((again != t.grid).sum())} elements differ from the code "
                       "computed again")
        if not (t.meta.get("build") or {}).get("git"):
            bad.append("no git sha recorded")
        mb = table_path(stream, kind, p).stat().st_size / 1e6
        rows.append((name, not bad, "; ".join(bad) if bad else
                     f"{t.grid.shape} float32, {mb:.1f} MB, set sha256 "
                     f"{t.meta['testset_sha256'][:12]}, equal to the code computed "
                     f"again, git {str(t.meta['build']['git'])[:7]}"))
    return rows


# ---------------------------------------------------------------------------
# CLI: pm grid ...
# ---------------------------------------------------------------------------

def _cmd_build(args) -> int:
    stream = int(args.stream)
    targets = xi_tables._targets(args)
    source = source_settings()
    source["stream_run"] = check_stream_run(stream, source)
    t0 = time.time()
    n_built, total_mb = 0, 0.0
    for kind, p in targets:
        testsets.read(stream, p, kind)          # the set must exist and be intact
        path = table_path(stream, kind, p)
        if path.exists() and not args.force:
            meta, _ = _read_npz(path)
            why = stale_reasons(meta, stream, kind, p, source)
            if not why:
                print(f"unchanged {path}")
                continue
            raise SystemExit(f"{path} exists and is stale ({'; '.join(why)}); pass "
                             "--force to rebuild it")
        res = build(stream, kind, p, source=source)
        mb = res["path"].stat().st_size / 1e6
        total_mb += mb
        n_built += 1
        print(f"wrote     {res['path']}  {tuple(res['meta']['shape'])}  {mb:.1f} MB  "
              f"{res['seconds']:.1f} s", flush=True)
    print(f"stream {stream}: {n_built} tables, {total_mb:.1f} MB, "
          f"{time.time() - t0:.0f} s")
    return 0


def _cmd_check(args) -> int:
    rows = check(args.stream)
    for name, ok, detail in rows:
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")
    n_bad = sum(not ok for _, ok, _ in rows)
    print(f"stream {args.stream}: {len(rows) - n_bad} passed, {n_bad} failed")
    return 1 if n_bad else 0


def register(subparsers) -> None:
    p = subparsers.add_parser("grid", help="per-arena grid-code tables for the test and "
                                           "tuning sets (B23)")
    sub = p.add_subparsers(dest="grid_cmd", metavar="<cmd>", required=True)
    b = sub.add_parser("build", help="build a stream's tables (CPU, seconds, no scaffold)")
    b.add_argument("--stream", type=int, required=True)
    b.add_argument("--kind", choices=KINDS, default=None, help="test or tune (default test)")
    b.add_argument("--protocol-seeds", default=None,
                   help="e.g. 0-7 (default: every seed of the kind)")
    b.add_argument("--all", action="store_true",
                   help="every test and tuning set of the stream")
    b.add_argument("--force", action="store_true",
                   help="rebuild tables that exist, even when up to date")
    b.set_defaults(func=_cmd_build)
    c = sub.add_parser("check", help="reload every table and check it against the "
                                     "current sets and the code")
    c.add_argument("--stream", type=int, required=True)
    c.set_defaults(func=_cmd_check)


__all__ = ["CODE_CLASS", "FORMAT_VERSION", "GridTableError", "GridTables", "LOOKUP_RULE",
           "SCAFFOLD", "VECTOR", "arena_table", "build", "check", "check_grid_scaffold",
           "check_stream_run", "code_for", "file_name", "grid_at", "load", "register",
           "scaffold_of", "source_settings", "stale_reasons", "table_path"]
