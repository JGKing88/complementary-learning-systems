"""Per-arena xi tables for the test and tuning sets (B18).

Runbook §3.5 (B18) and §6 (``xi_tables/``). The xi arms of the in-weights,
meta-learned and in-context agents take xi, the scaffold encoder's pattern at
the agent's cell, as an input. In training, ``train_navigate`` reads it from
the full scaffold field (``VectorHash.encoded_Phi``, 1716 x 1716 x 1024 float32,
12 GB). A protocol worker only ever stands in the arenas of one test or tuning
set, so this module writes, once per set, xi at every cell of every arena, and
the worker reads those files instead of building the scaffold.

**What a table holds.** ``xi[j, x, y, :]`` is arena ``j``'s xi at its local cell
``(x, y)``, for ``0 <= x, y < size``, float32: exactly what the policy's
``encoded_state`` channel receives at that cell. ``build`` makes it with the
env's own lookup, ``VectorHash.get_encoded_state(cells, offset)``, on the field
``train_navigate`` builds (``world_setup.build_field``: ``build_scaffold`` then
``precompute_encoded_phi(encoder, fwhm_ratio, device=cfg.device)``), with the
encoder loaded by ``encoder_io.load_encoder`` as ``train_navigate`` loads it.

**The lookup rule** (``xi_at``), read from the code that feeds the channel:

1. ``ContinuousVecEnv.step_batch`` clips the agent's float64 position to
   ``[0, size - 1]`` on each axis, so a position never leaves the arena.
2. ``ContinuousVecEnv.positions()`` snaps it to a cell with
   ``np.clip(np.round(pos).astype(np.int32), 0, size - 1)``. ``np.round``
   rounds half to even: 0.5 goes to cell 0, 1.5 and 2.5 to cell 2, 3.5 to
   cell 4. ``ContinuousGridEnv.current_location`` (``evaluation.metrics``'s
   single-env path) gives the same cell.
3. The collector (``rollout/collector.py``) and the batched evaluators
   (``evaluation/batched.py``) pass that cell through
   ``visited.alias_positions(cell, cfg.hopfield.alias_mod)``, the identity at
   ``alias_mod = 0``, and then ``VectorHash.get_encoded_state(cell, offset)``,
   which reads ``encoded_Phi[clip(x + ox, 0, Npos - 1), clip(y + oy, 0,
   Npos - 1)]``. The generator never places an arena past the scaffold's edge
   (``PlaceDomain.bounds`` caps offsets at ``Npos - size``), so that clip never
   acts on an arena's cells, and the channel reads nothing outside them.
4. ``torch.from_numpy(...).float()``: float32 to float32.

The tables assume ``alias_mod = 0``, the setting of Agent-HaSH's run and the
only one a xi arm may use (aliasing would change what xi is); ``build`` refuses
a config with any other value. ``xi_at`` raises for a position outside
``[0, size - 1]``, which the env cannot produce, so a caller that passes
scaffold coordinates by mistake fails instead of reading an edge cell.

**No unit-variance scale.** The tables hold xi as the channel receives it.
The xi arms scale it to unit variance per element inside the model: B13's
``hopfield_nav/policy/xi_scale.py`` computes the scale (branch
``pm-B13-lifetimes``), and ``NavAgent.forward`` multiplies the
``encoded_state`` slice of its input by the agent's ``encoded_state_scale``
buffer, which every checkpoint carries. A worker hands the model the table's
xi in the ``encoded_state`` slot, exactly as the collector does.

**Files.** ``paths.xi_tables_dir()/s<stream>/test_p<p>_n30.npz`` and
``tune_p<p>_n10.npz``, the set file's name with ``.npz``. Each holds ``xi``
(n, size, size, D) and ``meta``, a JSON string: the set's sha256 from
``testsets.sha256.json`` and its arenas, the encoder's path, file sha256 and
gain, the scaffold settings that determine ``encoded_Phi``, where those
settings were read (seed 42's ``run.json``), the lookup rule, the code's git
sha and the build's device. Files are written under a temporary name and
renamed. ``load`` refuses a table whose recorded set sha256 differs from the
set's current one, and a missing table.

**Which settings.** The contract pins one encoder for every xi arm
(``ENCODER_PATH`` at gain ``ENCODER_GAIN``, Agent-HaSH's). The scaffold
settings come from seed 42's ``run.json`` (``CONFIG_SEED``), the run the
contract's xi was defined on, not from CLI defaults; ``build`` also checks
that the stream's own source run used the same scaffold settings.

The field is built on the GPU, as ``train_navigate`` builds it, and the build
records the GPU model. The encoder computes in float64 (``ideal_threshold``),
and the last float32 bit depends on the GPU model: a field built on an A100
reproduces A100-built tables bit for bit, while one built on an H100 differed
from them in 28 of 213M elements, by at most 9.3e-10 (build job 31391583,
parity jobs 31391583 and 31391589). Agent-HaSH trained on an A100 (node3807),
so the tables are built there.

    scripts/pm xi build --stream 42 --all
    scripts/pm xi build --stream 42 --kind tune
    scripts/pm xi build --stream 42 --kind test_same   # trained-region sets (B24)
    scripts/pm xi check --stream 42

``--all`` builds the test and tuning sets; the trained-region sets
(``test_same``) are built by kind. ``check`` covers every minted set,
trained-region ones included.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import socket
import sys
import time
from pathlib import Path

import numpy as np

from hopfield_nav.world.arena_stream import ArenaSpec

from . import paths
from . import testsets

FORMAT_VERSION = 1
ENCODER_PATH = ("/orcd/pool/003/jackking/cls_runs/encoders/ideal_threshold/"
                "E4_r7.5_t0.64_n1024/encoder_final.pt")
ENCODER_GAIN = 100.0
CONFIG_SEED = 42
KINDS = ("test", "tune", "test_same")    # test_same: trained-region sets (B24)
LOOKUP_RULE = (
    "cell = np.clip(np.round(pos).astype(np.int32), 0, size - 1) on the env's "
    "float64 position (ContinuousVecEnv.positions; np.round is half to even), "
    "then xi[cell] = encoded_Phi[clip(cell + offset, 0, Npos - 1)] "
    "(VectorHash.get_encoded_state, alias_mod 0), float32")
UNIT_VAR_NOTE = (
    "not applied: the model scales xi to unit variance per element itself "
    "(hopfield_nav/policy/xi_scale.py, B13; NavAgent.forward multiplies the "
    "encoded_state slice by the encoded_state_scale buffer)")
# Scaffold settings that determine encoded_Phi, compared between a table, the
# config source and the stream's own run.
SCAFFOLD_KEYS = ("lambdas", "Npos", "fwhm_ratio", "static_vectorhash",
                 "alias_mod", "encoder_checkpoint", "encoder_gain")


class XiTableError(RuntimeError):
    """A table cannot be built or read as asked."""


# ---------------------------------------------------------------------------
# Names and small helpers
# ---------------------------------------------------------------------------

def file_name(kind: str, protocol_seed: int) -> str:
    """The set file's name with ``.npz``: ``test_p3_n30.npz``."""
    name = testsets.file_name(kind, protocol_seed)
    return name[:-len(".json")] + ".npz"


def table_path(stream: int, kind: str, protocol_seed: int) -> Path:
    return paths.xi_tables_dir() / f"s{int(stream)}" / file_name(kind, protocol_seed)


def _sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _set_n(kind: str, n: int | None) -> int:
    want = testsets.KIND_N[kind]
    if n is not None and int(n) != want:
        raise ValueError(f"a {kind} set has {want} arenas, got n={n}; a table "
                         "holds the whole set, and load(n=...) takes the first n")
    return want


def write_atomic(path: Path, arrays: dict, meta: dict) -> None:
    """Write ``arrays`` and ``meta`` (as JSON) to ``path`` as an npz.

    The file is written under a temporary name in the same directory, synced,
    and renamed over ``path``, so a reader sees the old file or the new one,
    never part of one. A failed write leaves no temporary file behind.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with open(tmp, "wb") as f:
            np.savez(f, meta=np.array(json.dumps(meta, sort_keys=True)), **arrays)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _read_npz(path: Path) -> tuple[dict, np.ndarray]:
    with np.load(path, allow_pickle=False) as z:
        if "meta" not in z.files or "xi" not in z.files:
            raise XiTableError(f"{path} holds {z.files}, not xi and meta")
        meta = json.loads(z["meta"].item())
        xi = z["xi"]
    return meta, xi


# ---------------------------------------------------------------------------
# The lookup
# ---------------------------------------------------------------------------

def snap(pos, size: int) -> np.ndarray:
    """The env's cell for each position, ``(B, 2)`` int32.

    ``pos`` is ``(2,)`` or ``(B, 2)``, integer or float, in local arena
    coordinates. The rule is ``ContinuousVecEnv._update_snapped``'s, applied to
    the position as float64. Raises for a non-finite position or one outside
    ``[0, size - 1]``, which the env never produces.
    """
    p = np.asarray(pos, dtype=np.float64)
    if p.ndim not in (1, 2) or p.shape[-1] != 2:
        raise ValueError(f"positions are (2,) or (B, 2), got shape {p.shape}")
    p = p.reshape(-1, 2)
    if not np.isfinite(p).all():
        raise ValueError("a position is not finite")
    lo, hi = 0.0, float(size - 1)
    bad = (p < lo) | (p > hi)
    if bad.any():
        i = int(np.argwhere(bad.any(1))[0, 0])
        raise ValueError(f"position {p[i].tolist()} is outside the arena's "
                         f"[0, {size - 1}] range, which the env clips every "
                         "position to; pass local arena coordinates")
    return np.clip(np.round(p).astype(np.int32), 0, int(size) - 1)


def xi_at(table, pos) -> np.ndarray:
    """The env's xi at ``pos``: ``(D,)`` for one position, ``(B, D)`` for many.

    ``table`` is one arena's ``(size, size, D)`` table (``XiTables[j]``).
    ``pos`` is an integer cell or a continuous position, ``(2,)`` or ``(B, 2)``,
    in the arena's local coordinates. Pass the env's float64 position: a
    position rounded to float32 first can land on another cell at a cell edge.
    """
    table = np.asarray(table)
    if table.ndim != 3 or table.shape[0] != table.shape[1]:
        raise ValueError(f"a table is (size, size, D), got shape {table.shape}")
    single = np.ndim(pos) == 1
    cells = snap(pos, table.shape[0])
    out = table[cells[:, 0], cells[:, 1]]
    return out[0] if single else out


@dataclasses.dataclass(frozen=True)
class XiTables:
    """The tables of one set: ``xi`` (n, size, size, D), its arenas, its meta."""

    xi: np.ndarray
    arenas: tuple
    meta: dict

    def __len__(self) -> int:
        return int(self.xi.shape[0])

    def __getitem__(self, j: int) -> np.ndarray:
        """Arena ``j``'s ``(size, size, D)`` table."""
        return self.xi[j]

    def at(self, j: int, pos) -> np.ndarray:
        """``xi_at(self[j], pos)``."""
        return xi_at(self.xi[j], pos)


# ---------------------------------------------------------------------------
# The config source and the field
# ---------------------------------------------------------------------------

def config_run_json(seed: int = CONFIG_SEED) -> Path:
    from .stream import source_run_dir
    return source_run_dir(seed) / "run.json"


def _scaffold_of(cfg) -> dict:
    """The settings of ``cfg`` that determine ``encoded_Phi`` and the lookup."""
    lambdas = [int(v) for v in cfg.vectorhash.lambdas]
    npos = cfg.vectorhash.Npos
    return {
        "lambdas": lambdas,
        "Npos": int(npos) if npos is not None else int(np.prod(lambdas)),
        "fwhm_ratio": float(cfg.fwhm_ratio),
        "static_vectorhash": bool(cfg.vectorhash.static_vectorhash),
        "alias_mod": int(getattr(cfg.hopfield, "alias_mod", 0) or 0),
        "encoder_checkpoint": str(cfg.encoder_checkpoint),
        "encoder_gain": float(cfg.encoder_gain),
    }


def check_xi_scaffold(cfg, tables) -> None:
    """The xi tables were built from the scaffold the checkpoint's config
    names: ``_scaffold_of(cfg)`` equals the tables' ``meta["scaffold"]`` on
    every ``SCAFFOLD_KEYS`` key, compared as sorted JSON so that True and 1
    differ. Tables that record no scaffold are refused too. Raises
    ``protocol.ProtocolError`` naming every difference, so a protocol or
    probe driver refuses the run before it plans anything. Both drivers that
    read ξ call it (B14's ``ictx_run`` and ``ictx_probe.probe_run``, B11's
    ``iw_run``), from here so that neither adapter imports the other."""
    from .protocol import ProtocolError

    want = _scaffold_of(cfg)
    have = (getattr(tables, "meta", None) or {}).get("scaffold")
    if not isinstance(have, dict):
        raise ProtocolError("the xi tables record no scaffold settings (meta['scaffold']), "
                            "so nothing shows they fit the checkpoint")

    def canon(v):
        return json.dumps(v, sort_keys=True)
    diff = {k: (have.get(k), want[k]) for k in SCAFFOLD_KEYS
            if canon(have.get(k)) != canon(want[k])}
    if diff:
        raise ProtocolError("the xi tables were built from other scaffold settings than "
                            "the checkpoint's config names, as (tables, checkpoint): "
                            f"{diff}")


def _read_run(run_json: Path):
    from hopfield_nav.evaluation.checkpoint_io import cfg_from_checkpoint
    if not run_json.exists():
        raise XiTableError(f"no run.json at {run_json}")
    raw = run_json.read_bytes()
    run = json.loads(raw)
    return run, cfg_from_checkpoint(run["config"]), hashlib.sha256(raw).hexdigest()


def source_settings(seed: int = CONFIG_SEED) -> dict:
    """What a table records about its source, read without the scaffold.

    Reads seed ``seed``'s ``run.json`` and checks it against the contract's
    pins: the encoder is ``ENCODER_PATH`` at gain ``ENCODER_GAIN``, it is the
    file the run used, and ``alias_mod`` is 0.

    The run's ``encoder.sha256`` is ``run_manifest.file_digest``, the sha256 of
    the file's first megabyte, so the check compares that digest. The table
    records it as ``first_mb_sha256`` and the whole file's sha256 as
    ``sha256``.
    """
    import run_manifest

    path = config_run_json(seed)
    run, cfg, run_sha = _read_run(path)
    sc = _scaffold_of(cfg)
    bad = []
    if sc["encoder_checkpoint"] != ENCODER_PATH:
        bad.append(f"encoder {sc['encoder_checkpoint']}, contract {ENCODER_PATH}")
    if sc["encoder_gain"] != ENCODER_GAIN:
        bad.append(f"encoder gain {sc['encoder_gain']}, contract {ENCODER_GAIN}")
    if sc["alias_mod"] != 0:
        bad.append(f"alias_mod {sc['alias_mod']}; the tables assume 0")
    enc = dict(run.get("encoder") or {})
    first_mb = run_manifest.file_digest(ENCODER_PATH)
    if first_mb is None:
        bad.append(f"{ENCODER_PATH} cannot be read")
    elif enc.get("sha256") != first_mb:
        bad.append(f"{ENCODER_PATH}'s first megabyte hashes to {first_mb[:12]}, "
                   f"the run recorded {str(enc.get('sha256'))[:12]} "
                   "(run_manifest.file_digest)")
    if bad:
        raise XiTableError(f"{path} does not match the contract's xi:\n    "
                           + "\n    ".join(bad))
    return {
        "encoder": {"path": ENCODER_PATH, "sha256": _sha256_file(ENCODER_PATH),
                    "first_mb_sha256": first_mb, "gain": ENCODER_GAIN,
                    "encoder_type": enc.get("encoder_type"),
                    "out_dim": enc.get("out_dim")},
        "scaffold": sc,
        "vectorhash": dataclasses.asdict(cfg.vectorhash),
        "config_source": {"run_json": str(path), "run_json_sha256": run_sha,
                          "seed": int(seed)},
    }


def check_stream_run(stream: int, source: dict) -> dict:
    """Refuse a stream whose own source run used other scaffold settings."""
    from .stream import Stream
    s = Stream.load(int(stream))
    run_dir = s.meta.get("source_run_dir")
    if not run_dir:
        raise XiTableError(f"stream {stream}'s sidecar names no source_run_dir")
    path = Path(run_dir) / "run.json"
    _, cfg, sha = _read_run(path)
    want = s.meta.get("run_json_sha256")
    if want and sha != want:
        raise XiTableError(f"{path} changed since stream {stream} was exported")
    theirs = _scaffold_of(cfg)
    diff = {k: (theirs[k], source["scaffold"][k]) for k in SCAFFOLD_KEYS
            if theirs[k] != source["scaffold"][k]}
    if diff:
        raise XiTableError(f"stream {stream}'s run ({path}) used other scaffold "
                           f"settings than the config source: {diff}")
    return {"run_json": str(path), "run_json_sha256": sha}


def load_field(device: str = "cuda", seed: int = CONFIG_SEED):
    """Build the scaffold field as ``train_navigate`` does for seed ``seed``.

    Returns ``(field, source)``. ``source`` is ``source_settings(seed)`` plus
    the build's device. The raw grid book is dropped after the encoding, since
    neither the lookup nor the Gram-Schmidt basis reads it under
    ``static_vectorhash``.
    """
    import torch
    from hopfield_nav.encoder_io import load_encoder, validate_config
    from hopfield_nav.training.world_setup import build_field

    source = source_settings(seed)
    if str(device).startswith("cuda") and not torch.cuda.is_available():
        raise XiTableError("the field is built on the GPU, as train_navigate "
                           "builds it, and this machine has none; run the build "
                           "in a GPU job (or pass --device cpu for a test)")
    _, cfg, _ = _read_run(Path(source["config_source"]["run_json"]))
    cfg.device = str(device)
    # train_navigate seeds both generators before it loads the encoder; the
    # static scaffold draws nothing, but the order is kept.
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    encoder, enc_cfg, gain = load_encoder(cfg.encoder_checkpoint, str(device),
                                          cfg.encoder_gain)
    validate_config(enc_cfg, cfg.vectorhash.lambdas, gain, cfg.fwhm_ratio)
    if float(gain) != ENCODER_GAIN:
        raise XiTableError(f"load_encoder resolved gain {gain}, the contract "
                           f"pins {ENCODER_GAIN}")
    field = build_field(cfg, encoder)
    if hasattr(field, "gbook"):
        del field.gbook
    if field.encoded_Phi.shape[:2] != (source["scaffold"]["Npos"],) * 2:
        raise XiTableError(f"encoded_Phi is {field.encoded_Phi.shape}, the "
                           f"settings give Npos {source['scaffold']['Npos']}")
    source = dict(source)
    source["encoder"] = dict(source["encoder"], out_dim=int(enc_cfg.out_dim),
                             encoder_type=str(enc_cfg.encoder_type))
    source["device"] = _device_info(device)
    return field, source


def _device_info(device) -> dict:
    import torch
    info = {"device": str(device), "torch": torch.__version__,
            "cuda": torch.version.cuda, "host": socket.gethostname()}
    if str(device).startswith("cuda") and torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(torch.device(device))
    return info


# ---------------------------------------------------------------------------
# Building
# ---------------------------------------------------------------------------

def arena_table(field, spec: ArenaSpec) -> np.ndarray:
    """One arena's ``(size, size, D)`` float32 table, from the env's lookup."""
    size = int(spec.size)
    gx, gy = np.meshgrid(np.arange(size), np.arange(size), indexing="ij")
    cells = np.stack([gx.ravel(), gy.ravel()], axis=1).astype(np.int32)
    xi = field.get_encoded_state(cells, (int(spec.offset[0]), int(spec.offset[1])))
    if xi.dtype != np.float32:
        # The channel converts with torch's .float(); numpy's cast rounds the
        # same way (to nearest, ties to even).
        xi = xi.astype(np.float32)
    return np.ascontiguousarray(xi.reshape(size, size, -1))


def _meta(stream, kind, protocol_seed, record, set_sha, xi, source) -> dict:
    return {
        "format_version": FORMAT_VERSION,
        "stream": int(stream), "kind": kind, "protocol_seed": int(protocol_seed),
        "n": int(record["n"]),
        "testset_file": testsets.file_name(kind, protocol_seed),
        "testset_sha256": set_sha,
        "arenas": record["arenas"],
        "shape": [int(v) for v in xi.shape], "dtype": str(xi.dtype),
        "layout": "xi[j, x, y, :] is arena j's xi at its local cell (x, y)",
        "lookup_rule": LOOKUP_RULE,
        "unit_variance": UNIT_VAR_NOTE,
        "encoder": source["encoder"],
        "scaffold": source["scaffold"],
        "vectorhash": source.get("vectorhash"),
        "config_source": source["config_source"],
        "stream_run": source.get("stream_run"),
        "build": dict(source.get("device") or {}, git=_git_sha(),
                      built_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                      argv=list(sys.argv)),
    }


def _git_sha():
    from .stream import git_sha
    return git_sha()


def build(stream: int, kind: str, protocol_seed: int, n: int | None = None, *,
          field=None, source: dict | None = None, device: str = "cuda") -> dict:
    """Write the tables of one set and return ``{"path", "meta", "seconds"}``.

    ``n`` is the set's size (30 for a test set, 10 for a tuning set); the
    table always holds the whole set. Without ``field``, the scaffold is built
    here (``load_field``), which takes minutes and 12 GB: to build several
    sets, call ``load_field`` once and pass ``field`` and ``source``.
    """
    stream, protocol_seed = int(stream), int(protocol_seed)
    if kind not in KINDS:
        raise ValueError(f"kind is one of {KINDS}, got {kind!r}")
    n = _set_n(kind, n)
    if field is None:
        if source is not None:
            raise ValueError("pass source only together with field")
        field, source = load_field(device)
        source["stream_run"] = check_stream_run(stream, source)
    elif source is None:
        raise ValueError("a field passed in needs its source settings")
    t0 = time.time()
    record = testsets.read(stream, protocol_seed, kind)    # refuses a changed file
    set_sha = testsets.set_sha256(stream, protocol_seed, kind)
    if record["n"] != n:
        raise XiTableError(f"{testsets.file_name(kind, protocol_seed)} holds "
                           f"{record['n']} arenas, a {kind} set has {n}")
    arenas = [ArenaSpec.from_json(d) for d in record["arenas"]]
    sizes = {a.size for a in arenas}
    if len(sizes) != 1:
        raise XiTableError(f"the set mixes arena sizes {sorted(sizes)}")
    xi = np.stack([arena_table(field, a) for a in arenas])
    meta = _meta(stream, kind, protocol_seed, record, set_sha, xi, source)
    path = table_path(stream, kind, protocol_seed)
    write_atomic(path, {"xi": xi}, meta)
    # Read back through the loader every worker uses.
    back = load(stream, kind, protocol_seed)
    if not np.array_equal(back.xi, xi) or back.xi.dtype != xi.dtype:
        raise XiTableError(f"{path} does not read back as written")
    return {"path": path, "meta": meta, "seconds": time.time() - t0}


# ---------------------------------------------------------------------------
# Loading and checking
# ---------------------------------------------------------------------------

def load(stream: int, kind: str, protocol_seed: int,
         n: int | None = None) -> XiTables:
    """The tables of one set; ``n`` takes the first ``n`` arenas.

    Raises ``XiTableError`` if the table is missing, if the set file changed
    since it was minted (``testsets.read``), if the set's sha256 in
    ``sha256.json`` differs from the one the table recorded, if its arenas
    differ from the set's, or if it was built for another encoder or format.
    """
    stream, protocol_seed = int(stream), int(protocol_seed)
    path = table_path(stream, kind, protocol_seed)
    if not path.exists():
        raise XiTableError(f"no xi table {path}; build it with pm xi build "
                           f"--stream {stream} --kind {kind}")
    meta, xi = _read_npz(path)
    if meta.get("format_version") != FORMAT_VERSION:
        raise XiTableError(f"{path} is format {meta.get('format_version')}, "
                           f"this code reads {FORMAT_VERSION}")
    if (meta.get("stream"), meta.get("kind"), meta.get("protocol_seed")) != (
            stream, kind, protocol_seed):
        raise XiTableError(f"{path}'s header does not match its name")
    try:
        record = testsets.read(stream, protocol_seed, kind)
        set_sha = testsets.set_sha256(stream, protocol_seed, kind)
    except testsets.TestsetError as exc:
        raise XiTableError(f"{path}: its set cannot be read: {exc}") from exc
    if meta.get("testset_sha256") != set_sha:
        raise XiTableError(
            f"{path} was built for {meta.get('testset_file')} at sha256 "
            f"{str(meta.get('testset_sha256'))[:12]}, and the set is now "
            f"{set_sha[:12]}; rebuild the table")
    if meta.get("arenas") != record["arenas"]:
        raise XiTableError(f"{path}'s arenas differ from its set's")
    enc = meta.get("encoder") or {}
    if (enc.get("path"), enc.get("gain")) != (ENCODER_PATH, ENCODER_GAIN):
        raise XiTableError(f"{path} was built with encoder {enc.get('path')} "
                           f"at gain {enc.get('gain')}, not the contract's "
                           f"{ENCODER_PATH} at {ENCODER_GAIN}")
    size = record["arenas"][0]["size"]
    if xi.dtype != np.float32 or list(xi.shape[:3]) != [record["n"], size, size] \
            or list(xi.shape) != meta.get("shape"):
        raise XiTableError(f"{path} holds xi {xi.dtype} {xi.shape}, the set "
                           f"needs ({record['n']}, {size}, {size}, D) float32")
    arenas = tuple(ArenaSpec.from_json(d) for d in record["arenas"])
    if n is not None:
        if not 1 <= int(n) <= len(arenas):
            raise ValueError(f"the set holds {len(arenas)} arenas, asked for {n}")
        xi, arenas = xi[:int(n)], arenas[:int(n)]
    return XiTables(xi=xi, arenas=arenas, meta=meta)


def stale_reasons(meta: dict, stream: int, kind: str, protocol_seed: int,
                  source: dict) -> list[str]:
    """Why a table's record no longer matches its set and source, if it does not."""
    out = []
    if meta.get("format_version") != FORMAT_VERSION:
        out.append(f"format {meta.get('format_version')}, current {FORMAT_VERSION}")
    try:
        sha = testsets.set_sha256(stream, protocol_seed, kind)
    except testsets.TestsetError as exc:
        out.append(str(exc))
    else:
        if meta.get("testset_sha256") != sha:
            out.append(f"set sha256 {str(meta.get('testset_sha256'))[:12]}, now "
                       f"{sha[:12]}")
    enc, want = meta.get("encoder") or {}, source["encoder"]
    for k in ("path", "sha256", "gain"):
        if enc.get(k) != want.get(k):
            out.append(f"encoder {k} {enc.get(k)!r}, source {want.get(k)!r}")
    sc = meta.get("scaffold") or {}
    for k in SCAFFOLD_KEYS:
        if sc.get(k) != source["scaffold"][k]:
            out.append(f"scaffold {k} {sc.get(k)!r}, source "
                       f"{source['scaffold'][k]!r}")
    return out


def _minted(stream: int, unparsed: list | None = None) -> list[tuple[str, int]]:
    """(kind, protocol seed) of every set ``sha256.json`` lists, in order.

    A listed name that is no set's name (``testsets.parse_file_name``) is
    appended to ``unparsed`` when given, and otherwise raises XiTableError,
    so it is never skipped unseen."""
    out = []
    for name in sorted(testsets.sha256_list(stream)):
        try:
            kind, p, _ = testsets.parse_file_name(name)
        except ValueError:
            if unparsed is None:
                raise XiTableError(f"stream {stream}'s {testsets.SHA_FILE} lists {name!r}, "
                                   "which is no set's name") from None
            unparsed.append(name)
            continue
        if kind in KINDS:
            out.append((kind, p))
    return out


def check(stream: int, source: dict | None = None) -> list[tuple[str, bool, str]]:
    """Reload every table of ``stream`` and check it; ``(check, ok, detail)`` rows.

    Every minted set must have a table that ``load`` accepts, built for the
    current encoder file and scaffold settings, of the right shape, finite,
    and of unit norm (E4's output is normalized). ``source`` defaults to
    ``source_settings()``, which reads seed 42's ``run.json`` and hashes the
    encoder file, but builds no scaffold.
    """
    stream = int(stream)
    rows = []
    source = source or source_settings()
    unparsed: list = []
    sets = _minted(stream, unparsed)
    rows.append(("sets", bool(sets),
                 f"{len(sets)} minted sets in {paths.testsets_dir(stream)}"))
    if unparsed:
        rows.append(("set names", False, f"{testsets.SHA_FILE} lists names that are no "
                                         f"set's: {unparsed}"))
    d = paths.xi_tables_dir() / f"s{stream}"
    names = {file_name(k, p) for k, p in sets}
    orphans = sorted(p.name for p in d.glob("*.npz") if p.name not in names) \
        if d.exists() else []
    rows.append(("no orphans", not orphans,
                 f"tables without a minted set: {orphans}"))
    for kind, p in sets:
        name = file_name(kind, p)
        try:
            t = load(stream, kind, p)
        except XiTableError as exc:
            rows.append((name, False, str(exc)))
            continue
        bad = stale_reasons(t.meta, stream, kind, p, source)
        dim = source["encoder"].get("out_dim")
        if dim is not None and t.xi.shape[-1] != int(dim):
            bad.append(f"D = {t.xi.shape[-1]}, the encoder's out_dim is {dim}")
        if not np.isfinite(t.xi).all():
            bad.append("non-finite values")
        norm = np.linalg.norm(t.xi.astype(np.float64), axis=-1)
        dev = float(np.abs(norm - 1.0).max())
        if dev > 1e-4:
            bad.append(f"max | |xi| - 1 | = {dev:.3g}")
        if not (t.meta.get("build") or {}).get("git"):
            bad.append("no git sha recorded")
        mb = table_path(stream, kind, p).stat().st_size / 1e6
        rows.append((name, not bad,
                     "; ".join(bad) if bad else
                     f"{t.xi.shape} float32, {mb:.1f} MB, set sha256 "
                     f"{t.meta['testset_sha256'][:12]}, encoder sha256 "
                     f"{t.meta['encoder']['sha256'][:12]}, max | |xi| - 1 | "
                     f"{dev:.2g}, git {str(t.meta['build']['git'])[:7]}, built "
                     f"on {t.meta['build'].get('gpu') or t.meta['build'].get('device')}"))
    return rows


# ---------------------------------------------------------------------------
# CLI: pm xi ...
# ---------------------------------------------------------------------------

def _targets(args) -> list[tuple[str, int]]:
    if args.all:
        if args.kind or args.protocol_seeds:
            raise SystemExit("--all builds every set; drop --kind and "
                             "--protocol-seeds")
        return ([("test", p) for p in testsets.TEST_SEEDS]
                + [("tune", p) for p in testsets.TUNE_SEEDS])
    kind = args.kind or "test"
    seeds = (testsets.parse_seeds(args.protocol_seeds) if args.protocol_seeds
             else list(testsets.TEST_SEEDS if testsets.paired_kind(kind) == "test"
                       else testsets.TUNE_SEEDS))
    return [(kind, p) for p in seeds]


def _cmd_build(args) -> int:
    stream = int(args.stream)
    targets = _targets(args)
    source = source_settings()
    todo = []
    for kind, p in targets:
        testsets.read(stream, p, kind)          # the set must exist and be intact
        path = table_path(stream, kind, p)
        if path.exists() and not args.force:
            meta, _ = _read_npz(path)
            why = stale_reasons(meta, stream, kind, p, source)
            if not why:
                print(f"unchanged {path}")
                continue
            raise SystemExit(f"{path} exists and is stale ({'; '.join(why)}); "
                             "pass --force to rebuild it")
        todo.append((kind, p))
    if not todo:
        return 0
    t0 = time.time()
    field, source = load_field(args.device)
    source["stream_run"] = check_stream_run(stream, source)
    t_field = time.time() - t0
    print(f"field built in {t_field:.0f} s on {source['device'].get('gpu') or args.device}: "
          f"encoded_Phi {field.encoded_Phi.shape} {field.encoded_Phi.dtype}",
          flush=True)
    total_mb = 0.0
    for kind, p in todo:
        res = build(stream, kind, p, field=field, source=source)
        mb = res["path"].stat().st_size / 1e6
        total_mb += mb
        print(f"wrote     {res['path']}  {tuple(res['meta']['shape'])}  "
              f"{mb:.1f} MB  {res['seconds']:.1f} s", flush=True)
    print(f"stream {stream}: {len(todo)} tables, {total_mb:.1f} MB, "
          f"{time.time() - t0:.0f} s including the field "
          f"({t_field:.0f} s)")
    return 0


def _cmd_check(args) -> int:
    rows = check(args.stream)
    for name, ok, detail in rows:
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")
    n_bad = sum(not ok for _, ok, _ in rows)
    print(f"stream {args.stream}: {len(rows) - n_bad} passed, {n_bad} failed")
    return 1 if n_bad else 0


def register(subparsers) -> None:
    p = subparsers.add_parser("xi", help="per-arena xi tables for the test and "
                                         "tuning sets (B18)")
    sub = p.add_subparsers(dest="xi_cmd", metavar="<cmd>", required=True)
    b = sub.add_parser("build", help="build a stream's tables (needs a GPU and "
                                     "the 12 GB scaffold)")
    b.add_argument("--stream", type=int, required=True)
    b.add_argument("--kind", choices=KINDS, default=None,
                   help="test, tune or test_same (default test)")
    b.add_argument("--protocol-seeds", default=None,
                   help="e.g. 0-7 (default: every seed of the kind)")
    b.add_argument("--all", action="store_true",
                   help="every test and tuning set of the stream")
    b.add_argument("--device", default="cuda")
    b.add_argument("--force", action="store_true",
                   help="rebuild tables that exist, even when up to date")
    b.set_defaults(func=_cmd_build)
    c = sub.add_parser("check", help="reload every table and check it against "
                                     "the current sets")
    c.add_argument("--stream", type=int, required=True)
    c.set_defaults(func=_cmd_check)


__all__ = ["CONFIG_SEED", "ENCODER_GAIN", "ENCODER_PATH", "FORMAT_VERSION",
           "LOOKUP_RULE", "XiTableError", "XiTables", "arena_table", "build",
           "check", "check_stream_run", "file_name", "load", "load_field",
           "register", "snap", "source_settings", "stale_reasons", "table_path",
           "write_atomic", "xi_at"]
