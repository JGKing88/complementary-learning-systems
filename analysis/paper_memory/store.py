"""The results store: run ids, manifests, records, heartbeats, the validator
and the index (runbook §6 and §9).

    scripts/pm validate <run_id> | --all
    scripts/pm index [--nonpaper]           # rebuild index/runs.csv from the manifests
    scripts/pm register-finished <dir> ...  # Agent-HaSH's finished trainings, as T1 trainings

One directory per run, ``runs/<run_id>/``, holding ``manifest.json`` and, by
kind, ``heartbeat.json``, ``ckpts/``, ``blockend.npz``, ``per_update.npz``,
``summary.json`` (only ``pm score`` writes it) and a ``log`` symlink.

Run ids are deterministic, so the same run cannot go out twice under two names:

    training   {thread}-{model}-{arm}-s{seed}                   T4-ictx-gru2048-xi-s42
    protocol   {training id}@{ckpt}--{n}x{schedule}--p{seed}    T2-iw-ewc-pre-noxi-s42@final--10x200--p3
               ... optionally --g{grid point}, for tuning runs  T2-iw-ewc-pre-noxi-s42@final--10x200--p9001--g07
    probe      {training id}@{ckpt}--probe-{name}
    smoke      smoke--{any id above}                            smoke--T2-iw-noxi-s42@final--2x10--p9001
    regression regression--{any id above}                       regression--T1-agenthash-noxi-s42@final--5x200--p0

A protocol run's training part names the training it reads, or, when the
store has no training under it, ends in that training's name: the iw test
``T2-iw-ewc-pre-noxi-s42`` (method ewc) reads the native pretraining
``T2-iw-pre-noxi-s42``, ``T2-iw-ewc-ahc-noxi-s42`` the controller
transplanted from Agent-HaSH's, ``T2-iw-ahc-noxi-s42``. The config names the
parent in ``pretraining`` as the tranche file does (``T2-iw-pre-noxi-s42@final``;
``_parent_problems``). ``register_finished_training`` registers Agent-HaSH's
trainings, which ran before the store, as complete store trainings.

The model part may hold hyphens (``iw-ewc``, ``ictx-gru2048``) but no token of
an arm name; the arm is ``noxi``, ``xi``, ``xi-aided`` or ``grid-aided``; the
schedule is store-allowed episodes per arena or a named schedule (``k10pass``).

A manifest's ``model`` is the model family, the first token of the model part
(``model_family``). A paper run's model is one of the contract's (agenthash,
iw, meta, ictx). Every paper protocol run, and every paper training of iw,
meta or ictx, names a contract kind whose model is the run id's and passes its
check, or it is not planned and does not validate. A paper run's config must
also say what its id says (seed, stream, protocol seed, arena count,
schedule, final, grid point, arena stream file, parent checkpoint:
``_id_problems``), at plan_run, at validate and at the training hook's start.

Smoke runs and the Fig 3 regression are not contract runs and not paper
results. Their kinds keep them out of ``pm index`` and the loader unless asked
for (``pm index --nonpaper``, ``results.runs(nonpaper=True)``). The id after
the prefix gives the run's shape (training, protocol or probe), which decides
its records, as it does for a paper run.

A manifest's status moves planned -> running -> complete, failed or killed.
Failed and killed take a reason. A failed or killed run may be planned or run
again (a rerun after an infrastructure failure reuses its id and config);
a complete run never changes, and its directory is made read-only. Every
file is written under a temporary name and renamed.
"""
from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import json
import math
import os
import re
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from hopfield_nav.training import step_targets

from . import contract, paths

SCHEMA = 1
PAPER_KINDS = ("training", "protocol", "probe")
NONPAPER_KINDS = ("smoke", "regression")
KINDS = PAPER_KINDS + NONPAPER_KINDS
STATUSES = ("planned", "running", "complete", "failed", "killed")
ARMS = contract.ARMS
HEARTBEAT_EVERY_S = 120.0

MANIFEST = "manifest.json"
HEARTBEAT = "heartbeat.json"
BLOCKEND = "blockend.npz"
PER_UPDATE = "per_update.npz"
SUMMARY = "summary.json"

# Which status may follow which. "running" may follow itself: each segment of
# a chained training starts again from "running", since a link that ends at
# its time limit leaves the status where it was.
TRANSITIONS: dict[str, frozenset[str]] = {
    "planned": frozenset({"running", "failed", "killed"}),
    "running": frozenset({"running", "complete", "failed", "killed"}),
    "failed": frozenset({"planned", "running"}),
    "killed": frozenset({"planned", "running"}),
    "complete": frozenset(),
}

# What plan_run accepts in `fields`, beside the run id and kind.
PLAN_FIELDS = frozenset({
    "thread", "model", "arm", "method", "seed", "stream", "protocol_seed",
    "schedule", "n_arenas", "checkpoint", "training_id", "grid", "probe",
    "config", "code", "parent_checkpoint", "testset_hash", "final",
    "contract_kind", "note",
})


class StoreError(Exception):
    """A run id, manifest, record or status change the store refuses."""


class RunBusy(StoreError):
    """TrainingHook.start refused because another Slurm job may still be
    training the run. The run belongs to that job: whoever catches this must
    leave the manifest alone (train_navigate's main does not fail the run)."""


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ---------------------------------------------------------------------------
# Run ids
# ---------------------------------------------------------------------------

_TOKEN = r"[a-z0-9]+"
_MODEL = rf"{_TOKEN}(?:-{_TOKEN})*"
_INT = r"(?:0|[1-9][0-9]*)"
# Longest first, so "xi-aided" is not read as "xi". A model token may not be
# any token of an arm name, which keeps every id to one reading.
_ARM = "|".join(re.escape(a) for a in sorted(ARMS, key=len, reverse=True))
ARM_TOKENS = frozenset(t for a in ARMS for t in a.split("-"))
_TRAINING = rf"(?P<thread>T{_INT})-(?P<model>{_MODEL})-(?P<arm>{_ARM})-s(?P<seed>{_INT})"
_AT = r"@(?P<ckpt>[A-Za-z0-9]+)"
TRAINING_RE = re.compile(rf"^{_TRAINING}$")
PROTOCOL_RE = re.compile(
    rf"^{_TRAINING}{_AT}--(?P<n>[1-9][0-9]*)x(?P<schedule>[1-9][0-9]*|[a-z][a-z0-9]*)"
    rf"--p(?P<pseed>{_INT})(?:--g(?P<grid>{_TOKEN}))?$")
PROBE_RE = re.compile(rf"^{_TRAINING}{_AT}--probe-(?P<probe>{_MODEL})$")


@dataclass(frozen=True)
class RunId:
    run_id: str
    kind: str
    shape: str          # training, protocol or probe: what the run produces
    thread: str
    model: str
    arm: str
    seed: int
    training_id: str
    checkpoint: str | None = None
    n_arenas: int | None = None
    schedule: int | str | None = None
    protocol_seed: int | None = None
    grid: str | None = None
    probe: str | None = None


def parse_run_id(run_id: str) -> RunId:
    """Split a run id into its parts; StoreError if it fits no grammar."""
    kind, inner = None, run_id
    for k in NONPAPER_KINDS:
        if run_id.startswith(f"{k}--"):
            kind, inner = k, run_id[len(k) + 2:]
    for shape, rx in (("training", TRAINING_RE), ("protocol", PROTOCOL_RE),
                      ("probe", PROBE_RE)):
        m = rx.match(inner)
        if m is None:
            continue
        g = m.groupdict()
        bad = [t for t in g["model"].split("-") if t in ARM_TOKENS]
        if bad:
            raise StoreError(f"run id {run_id!r}: the model part {g['model']!r} holds "
                             f"{bad}, a token of an arm name, which makes the id "
                             "ambiguous to read")
        training = f"{g['thread']}-{g['model']}-{g['arm']}-s{g['seed']}"
        sch = g.get("schedule")
        return RunId(
            run_id=run_id, kind=kind or shape, shape=shape, thread=g["thread"],
            model=g["model"],
            arm=g["arm"], seed=int(g["seed"]), training_id=training,
            checkpoint=g.get("ckpt"),
            n_arenas=int(g["n"]) if g.get("n") else None,
            schedule=(int(sch) if sch and sch.isdigit() else sch),
            protocol_seed=int(g["pseed"]) if g.get("pseed") else None,
            grid=g.get("grid"), probe=g.get("probe"))
    raise StoreError(
        f"run id {run_id!r} fits none of: {{thread}}-{{model}}-{{arm}}-s{{seed}}; "
        "{training id}@{ckpt}--{n}x{schedule}--p{seed}[--g{grid}]; "
        "{training id}@{ckpt}--probe-{name}; any of them after smoke-- or "
        "regression--")


def validate_run_id(run_id: str, kind: str | None = None) -> RunId:
    rid = parse_run_id(run_id)
    if kind is not None and rid.kind != kind:
        raise StoreError(f"run id {run_id!r} is a {rid.kind} id, not a {kind} id")
    return rid


def shape_of(m: Mapping) -> str:
    """A manifest's shape (training, protocol or probe), from its run id."""
    return parse_run_id(m["run_id"]).shape


def training_id(thread: str, model: str, arm: str, seed: int) -> str:
    return validate_run_id(f"{thread}-{model}-{arm}-s{seed}", "training").run_id


def protocol_id(training: str, ckpt: str, n_arenas: int, schedule: int | str,
                protocol_seed: int, grid: str | None = None) -> str:
    rid = f"{training}@{ckpt}--{n_arenas}x{schedule}--p{protocol_seed}"
    return validate_run_id(rid + (f"--g{grid}" if grid else ""), "protocol").run_id


# ---------------------------------------------------------------------------
# Hashing and atomic writes
# ---------------------------------------------------------------------------

def canonical_json(obj: Any) -> str:
    """JSON with sorted keys and no spaces: the form every hash is taken of."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        obj = dataclasses.asdict(obj)
    return json.dumps(obj, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, allow_nan=False)


def config_hash(config: Any) -> str:
    return hashlib.sha256(canonical_json(config).encode()).hexdigest()


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic(path: Path, write) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            write(f)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, 0o664)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp)
        raise


def atomic_write_bytes(path: Path, data: bytes) -> None:
    _atomic(path, lambda f: f.write(data))


def atomic_write_json(path: Path, obj: Any) -> None:
    text = json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n"
    atomic_write_bytes(path, text.encode())


def atomic_write_npz(path: Path, arrays: Mapping[str, np.ndarray]) -> None:
    _atomic(path, lambda f: np.savez_compressed(f, **arrays))


# ---------------------------------------------------------------------------
# Run directories and read-only
# ---------------------------------------------------------------------------

def run_path(run: str | os.PathLike) -> Path:
    """A run's directory, from its id or from the directory itself."""
    s = os.fspath(run)
    return Path(s) if os.sep in s else paths.run_dir(s)


_WRITE = stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH


def make_readonly(run_dir: Path) -> None:
    """Remove every write bit under ``run_dir``, the directory itself last.
    Symlinks (the ``log``) are left alone."""
    for dirpath, _dirs, files in os.walk(run_dir, topdown=False):
        for name in files:
            p = os.path.join(dirpath, name)
            if not os.path.islink(p):
                os.chmod(p, os.stat(p).st_mode & ~_WRITE)
        os.chmod(dirpath, os.stat(dirpath).st_mode & ~_WRITE)


def writable_paths(run_dir: Path) -> list[str]:
    """Files and directories under ``run_dir`` that still carry a write bit."""
    out = []
    for dirpath, _dirs, files in os.walk(run_dir):
        if os.stat(dirpath).st_mode & _WRITE:
            out.append(dirpath)
        for name in files:
            p = os.path.join(dirpath, name)
            if not os.path.islink(p) and os.stat(p).st_mode & _WRITE:
                out.append(p)
    return out


def write_into_run(run: str | os.PathLike, name: str, write) -> Path:
    """Write ``name`` into a run directory, read-only or not.

    For the store's two sanctioned writers into a complete run: the validator's
    verdict in the manifest and ``pm score``'s summary.json. The directory gets
    its owner's write bit for the rename and loses it again after.
    """
    d = run_path(run)
    mode = os.stat(d).st_mode
    locked = not (mode & stat.S_IWUSR)
    if locked:
        os.chmod(d, mode | stat.S_IWUSR)
    try:
        write(d / name)
        if locked:
            os.chmod(d / name, os.stat(d / name).st_mode & ~_WRITE)
    finally:
        if locked:
            os.chmod(d, mode)
    return d / name


def link_log(run: str | os.PathLike, log_path: str | os.PathLike) -> Path:
    """Point the run's ``log`` symlink at a Slurm log (atomically)."""
    d = run_path(run)
    tmp = d / f".log.{os.getpid()}.tmp"
    with contextlib.suppress(FileNotFoundError):
        os.unlink(tmp)
    os.symlink(os.fspath(log_path), tmp)
    os.replace(tmp, d / "log")
    return d / "log"


# ---------------------------------------------------------------------------
# Manifests
# ---------------------------------------------------------------------------

def manifest_path(run: str | os.PathLike) -> Path:
    return run_path(run) / MANIFEST


def read_manifest(run: str | os.PathLike) -> dict:
    p = manifest_path(run)
    if not p.exists():
        raise StoreError(f"{p} does not exist (plan the run first: store.plan_run)")
    return json.loads(p.read_text())


def _check_fields_agree(rid: RunId, fields: Mapping) -> list[str]:
    problems = []
    parsed = {"thread": rid.thread, "arm": rid.arm, "seed": rid.seed,
              "training_id": rid.training_id, "checkpoint": rid.checkpoint,
              "n_arenas": rid.n_arenas, "schedule": rid.schedule,
              "protocol_seed": rid.protocol_seed, "grid": rid.grid,
              "probe": rid.probe}
    for k, v in parsed.items():
        if k in fields and fields[k] is not None and fields[k] != v:
            problems.append(f"{k} = {fields[k]!r}, but the run id says {v!r}")
    model = fields.get("model")
    if model is not None and model != model_family(rid.model):
        problems.append(f"model = {model!r}, but the run id's model part is "
                        f"{rid.model!r}, whose model is {model_family(rid.model)!r}")
    return problems


def model_family(model_part: str) -> str:
    """The model a run id names: the first token of its model part
    (``iw-ewc`` -> ``iw``, ``ictx-gru2048`` -> ``ictx``). The manifest's and
    the index's ``model`` is this; the rest of the model part stays in the
    run id."""
    return model_part.split("-", 1)[0]


def _paper_problems(rid: RunId, contract_kind: str | None) -> list[str]:
    """What a paper run (training, protocol or probe) must have: a model the
    contract knows and, for every protocol run and every training of a model
    the contract has training kinds for (iw, meta, ictx), a contract kind.
    Agent-HaSH's trainings (seed 42 ran before the contract) and probes are
    not checked against one. Smoke and regression runs are not paper runs."""
    if rid.kind in NONPAPER_KINDS:
        return []
    c = contract.load()
    fam = model_family(rid.model)
    if fam not in c["models"]:
        return [f"{rid.run_id}: a paper run's model is one of {sorted(c['models'])}, "
                f"not {fam!r}; anything else runs under a smoke-- id"]
    trained = {k["model"] for k in c["kinds"].values() if k["stage"] == "train"}
    if contract_kind is None and (rid.shape == "protocol" or
                                  (rid.shape == "training" and fam in trained)):
        return [f"{rid.run_id}: a paper {rid.shape} run of {fam} needs a contract "
                "kind, and so a contract check; without one it never validates"]
    return []


def _int_is(v: Any, want: int) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and v == want


def _same_path(a: Any, b: Any) -> bool:
    return (isinstance(a, (str, os.PathLike)) and str(a).strip() != ""
            and Path(a).resolve() == Path(b).resolve())


# Threads whose trainings also keep checkpoints by update, navigate_u<N>.pt:
# Agent-HaSH's (T1), whose curve runbook §4.1 scores from u50 to u1000.
UPDATE_LABEL_THREADS = frozenset({"T1"})
_UPDATE_LABEL = re.compile(r"u([1-9][0-9]*)")


def checkpoint_file(label: str | None, thread: str | None = None) -> str | None:
    """The file a training writes for a run id's checkpoint label:
    ``navigate_final.pt`` for ``@final``; B13's ``navigate_s<label>.pt`` for
    a step target written as B13 labels it (``@16M``); for a T1 training
    (UPDATE_LABEL_THREADS) also ``navigate_u<N>.pt`` for ``@u<N>``. None for
    any other label."""
    if label == "final":
        return "navigate_final.pt"
    if thread in UPDATE_LABEL_THREADS and isinstance(label, str):
        m = _UPDATE_LABEL.fullmatch(label)
        if m:
            return f"navigate_u{m.group(1)}.pt"
    try:
        n = step_targets.parse_target(label)
    except (TypeError, ValueError, OverflowError):
        return None
    return step_targets.filename(n) if step_targets.label(n) == label else None


def _training_dirs(training: str) -> list[Path]:
    """Where a store training's checkpoints may be: its run directory, and
    the save_dir its planned config names and its first link recorded."""
    d = paths.run_dir(training)
    out = [d]
    try:
        m = read_manifest(d)
    except (OSError, ValueError, StoreError):
        return out
    cfg = m.get("config")
    for v in ((cfg.get("save_dir") if isinstance(cfg, Mapping) else None),
              (m.get("derived") or {}).get("save_dir")):
        if isinstance(v, str) and v.strip():
            out.append(Path(v))
    return out


def _name_after_family(model_part: str) -> list[str]:
    """A model part's tokens after the family: ``iw-pre`` -> ["pre"]."""
    return model_part.split("-")[1:]


def _ends_in(rid: RunId, name: list[str]) -> bool:
    """Whether the id's model part ends in ``name`` after at least one token
    of its own (the method): ``iw-ewc-pre`` ends in ["pre"]."""
    mine = _name_after_family(rid.model)
    return bool(name) and len(mine) > len(name) and mine[-len(name):] == name


def _same_lineage(rid: RunId, t: RunId) -> bool:
    return (t.thread == rid.thread and model_family(t.model) == model_family(rid.model)
            and t.arm == rid.arm and t.seed == rid.seed)


PRETRAINING_KEY = "pretraining"


def _named_parent_problems(rid: RunId, named: Any) -> list[str]:
    """What the training a protocol run names in its config's ``pretraining``
    must be (``_parent_problems``); ``named`` is its training id."""
    try:
        par = parse_run_id(named)
    except StoreError as exc:
        return [f"{PRETRAINING_KEY}: {exc}"]
    if par.kind != "training":
        return [f"{PRETRAINING_KEY} {named} is a {par.kind} id, not a paper training's"]
    if not (paths.run_dir(named) / MANIFEST).exists():
        return [f"{PRETRAINING_KEY} {named} is not in the store"]
    out = [f"{PRETRAINING_KEY} {named} has {what} {a!r}, but the run id says {b!r}"
           for what, a, b in (("thread", par.thread, rid.thread),
                              ("model", model_family(par.model), model_family(rid.model)),
                              ("arm", par.arm, rid.arm), ("seed", par.seed, rid.seed))
           if a != b]
    if out:
        return out
    name = _name_after_family(par.model)
    fam = model_family(rid.model)
    if not name:
        return [f"{PRETRAINING_KEY} {named}'s model part {par.model!r} has no name "
                f"after {fam!r}, so no run id can say that it reads this training"]
    if not _ends_in(rid, name):
        return [f"the run id's model part {rid.model!r} must end in "
                f"-{'-'.join(name)}, the name of {named}, after the method (for "
                f"example {fam}-ewc-{'-'.join(name)}), so tests from two trainings "
                "never share an id"]
    also = []
    for d in all_runs():
        try:
            t = parse_run_id(d.name)
        except StoreError:
            continue
        if (d.name != named and t.kind == "training" and _same_lineage(rid, t)
                and _ends_in(rid, _name_after_family(t.model))
                and (d / MANIFEST).exists()):
            also.append(d.name)
    if also:
        out.append(f"the run id's model part {rid.model!r} also ends in the name of "
                   f"{', '.join(also)}, so it does not say which training it reads")
    return out


def _parent_problems(rid: RunId, cfg: Mapping, ckpt: Any) -> list[str]:
    """A paper protocol run reads one checkpoint of one store training, its
    parent. The config names it in ``pretraining``, as the tranche file does
    (runbook §11): ``{training id}@{label}``, the label being the run id's.

    When the store has a training under the id's training part, that
    training is the parent, and ``pretraining`` may be left out. Otherwise
    ``pretraining`` is required: an iw test reads the native pretraining
    (``T2-iw-pre-noxi-s42``) or the controller transplanted from Agent-HaSH's
    (``T2-iw-ahc-noxi-s42``), and the store does not guess which, even when
    only one exists. A named parent is a paper training in the store with the
    id's thread, model, arm and seed, and the id's model part ends, after its
    method, in the parent's name (the parent's model part after the family):
    ``T2-iw-ewc-pre-noxi-s42@final`` reads ``T2-iw-pre-noxi-s42@final``, and
    ``T2-iw-ewc-ahc-noxi-s42@final`` reads ``T2-iw-ahc-noxi-s42@final``. No
    other store training of that thread, model, arm and seed may fit the same
    ending, so tests from two parents never share an id.

    ``parent_checkpoint`` is an absolute path to the file of the id's label
    (``checkpoint_file``), directly in the parent's run directory or save_dir
    (``_training_dirs``).
    """
    out = []
    want = checkpoint_file(rid.checkpoint, rid.thread)
    if want is None:
        out.append(f"checkpoint label @{rid.checkpoint} is neither final nor a step "
                   "target as B13 labels it (16M, 500K)"
                   + (", nor u<N>" if rid.thread in UPDATE_LABEL_THREADS else ""))
    named = cfg.get(PRETRAINING_KEY)
    own = (paths.run_dir(rid.training_id) / MANIFEST).exists()
    parent = None
    if named is None and own:
        parent = rid.training_id
    elif not (isinstance(named, str) and named.count("@") == 1):
        if named is None:
            why = (f"the store has no training {rid.training_id}, so the config names "
                   "the training the run reads, as {training id}@{label}; the store "
                   "does not guess it")
        else:
            why = "it is {training id}@{label}"
        out.append(f"config {PRETRAINING_KEY} {named!r}: {why}")
    else:
        tid, label = named.split("@")
        if label != rid.checkpoint:
            out.append(f"config {PRETRAINING_KEY} {named} reads @{label}, but the run "
                       f"id reads @{rid.checkpoint}")
        if own and tid != rid.training_id:
            out.append(f"config {PRETRAINING_KEY} {named}, but the store has the run "
                       f"id's own training {rid.training_id}, which is the parent")
        elif own:
            parent = tid
        else:
            problems = _named_parent_problems(rid, tid)
            out += problems
            parent = None if problems else tid
    if not (isinstance(ckpt, (str, os.PathLike)) and str(ckpt).strip()):
        return out + [f"parent_checkpoint {ckpt!r}: a paper protocol run names the "
                      "checkpoint it reads"]
    p = Path(ckpt)
    if not p.is_absolute():
        return out + [f"parent_checkpoint {p} is not an absolute path"]
    if want is not None and p.name != want:
        out.append(f"parent_checkpoint {p} is not {want}, the file of the run id's "
                   f"@{rid.checkpoint}")
    if parent is not None and not any(_same_path(p.parent, d)
                                      for d in _training_dirs(parent)):
        out.append(f"parent_checkpoint {p} is not in the run directory or save_dir "
                   f"of the parent training {parent}")
    return out


def _testset_problems(m: Mapping, cfg: Mapping) -> tuple[list[str], dict | None]:
    """The manifest's testset_hash is the config's and is in the registry;
    returns the problems and the registry entry."""
    out = []
    sha = cfg.get("testset_hash")
    if m.get("testset_hash") != sha:
        out.append(f"manifest testset_hash {m.get('testset_hash')!r} is not the config's "
                   f"{sha!r}")
    entry = contract.testset_entry(sha) if isinstance(sha, str) else None
    if entry is None:
        out.append(f"testset_hash {sha!r} is not in the registry")
    return out, entry


def _nonpaper_testset_problems(rid: RunId, ckind: str | None, m: Mapping) -> list[str]:
    """A smoke or regression protocol run that names a contract kind reads a
    registered set, and its manifest names the set its config reads."""
    if rid.kind not in NONPAPER_KINDS or rid.shape != "protocol" or ckind is None:
        return []
    cfg = m.get("config")
    if not isinstance(cfg, Mapping):
        return [f"{rid.run_id}: the config is not a mapping"]
    return _testset_problems(m, cfg)[0]


def _save_dir_problems(rid: RunId, config: Any) -> list[str]:
    """A training the store manages names its save_dir. Without one,
    train_navigate makes a new timestamped directory at every fresh start, so a
    rerun could not resume, and the hook's record of the first link's save_dir
    would refuse it. Smoke and regression trainings whose config has no
    save_dir field (not a TrainConfig) are not checked."""
    if rid.shape != "training" or not isinstance(config, Mapping):
        return []
    if rid.kind in NONPAPER_KINDS and "save_dir" not in config:
        return []
    sd = config.get("save_dir")
    if isinstance(sd, str) and sd.strip() and os.path.isabs(sd):
        return []
    return [f"{rid.run_id}: a store training's config names its save_dir as an "
            f"absolute path, not {sd!r}"]


def _id_problems(rid: RunId, m: Mapping) -> list[str]:
    """Where a paper run's config, manifest or test set says something other
    than its run id (one experiment must not run under two ids).

    ``m`` holds ``config`` and the manifest's ``stream``, ``final``,
    ``testset_hash`` and ``parent_checkpoint``. A training's config seed is
    the id's seed, and its arena_stream, when set, is the store's stream file
    for that seed (``contract.stream_path``; a contract kind requires one, and
    Agent-HaSH's own trainings ran on the refresher the stream replays). A
    protocol run's config stream, the stream of the test set it reads and its
    model's training seed are the id's seed; the set's protocol seed is the
    id's; its arena count and schedule are the id's; the manifest's final,
    the config's final and "the set is a test set" agree; an id with a grid
    point (--g) reads a tuning set with final False; and it reads the file of
    its id's checkpoint label in its parent training, which its id or its
    config's ``pretraining`` names (``_parent_problems``). Smoke, regression
    and probe runs are not checked.
    """
    if rid.kind in NONPAPER_KINDS or rid.shape == "probe":
        return []
    cfg = m.get("config")
    cfg = dataclasses.asdict(cfg) if dataclasses.is_dataclass(cfg) else cfg
    if not isinstance(cfg, Mapping):
        return [f"{rid.run_id}: the config is not a mapping"]
    out = []
    if not _int_is(m.get("stream"), rid.seed):
        out.append(f"manifest stream {m.get('stream')!r}, but the run id's seed is {rid.seed}")
    if rid.shape == "training":
        if not _int_is(cfg.get("seed"), rid.seed):
            out.append(f"config seed {cfg.get('seed', 'missing')!r}, but the run id's "
                       f"seed is {rid.seed}")
        stream = cfg.get("arena_stream")
        if stream is not None and not _same_path(stream, contract.stream_path(rid.seed)):
            out.append(f"config arena_stream {stream!r} is not the store's stream file "
                       f"for seed {rid.seed}, {contract.stream_path(rid.seed)}")
        return out
    if not _int_is(cfg.get("stream"), rid.seed):
        out.append(f"config stream {cfg.get('stream', 'missing')!r}, but the run id's "
                   f"seed is {rid.seed}")
    tc = cfg.get("train_config")
    tc = dataclasses.asdict(tc) if dataclasses.is_dataclass(tc) else tc
    tseed = tc.get("seed", "missing") if isinstance(tc, Mapping) else "missing"
    if not _int_is(tseed, rid.seed):
        out.append(f"train_config seed {tseed!r}, but the run id's seed is {rid.seed}")
    if not _int_is(cfg.get("n_arenas"), rid.n_arenas):
        out.append(f"config n_arenas {cfg.get('n_arenas', 'missing')!r}, but the run id "
                   f"says {rid.n_arenas}")
    sch = cfg.get("schedule", "missing")
    if not (sch == rid.schedule and type(sch) is type(rid.schedule)):
        out.append(f"config schedule {sch!r}, but the run id says {rid.schedule!r}")
    final = cfg.get("final", "missing")
    if not (isinstance(final, bool) and final == bool(m.get("final"))):
        out.append(f"config final {final!r}, but the manifest's final is {m.get('final')!r}")
    out += _parent_problems(rid, cfg, m.get("parent_checkpoint"))
    problems, entry = _testset_problems(m, cfg)
    out += problems
    if entry is None:
        return out
    if not _int_is(entry.get("stream"), rid.seed):
        out.append(f"the test set {entry['file']} is stream {entry.get('stream')}'s, but "
                   f"the run id's seed is {rid.seed}")
    if not _int_is(entry.get("protocol_seed"), rid.protocol_seed):
        out.append(f"the test set {entry['file']} has protocol seed "
                   f"{entry.get('protocol_seed')}, but the run id says p{rid.protocol_seed}")
    is_test = entry.get("kind") == "test"
    if is_test != bool(m.get("final")):
        out.append(f"the set {entry['file']} is a {entry.get('kind')} set, but the "
                   f"manifest's final is {m.get('final')!r}")
    if rid.grid is not None and (is_test or m.get("final") or final is not False):
        out.append(f"a tuning-grid id (--g{rid.grid}) reads a tuning set with final "
                   f"False, not {entry['file']} with final {m.get('final')!r}")
    return out


def plan_run(run_id: str, kind: str, fields: Mapping) -> dict:
    """Write the planned manifest of ``run_id`` and return it.

    ``fields`` holds the manifest's identity (see PLAN_FIELDS); ``config`` is
    required. Parts the run id already says (thread, arm, seed and, for
    protocol runs, checkpoint, arena count, schedule, protocol seed) are filled
    from it, and must agree with it where given; ``model`` is the run id's
    model family (``model_family``). With ``contract_kind`` the config must
    pass ``contract.check``, and the kind's model must be the run id's: a
    TrainConfig mapping for a training, the protocol config for a protocol
    run. A paper run's model must be one the contract knows, and every paper
    protocol run and every paper training of iw, meta or ictx must name a
    contract kind (``_paper_problems``). The config must say what the id says
    (``_id_problems``; a paper protocol run's ``parent_checkpoint`` included),
    a training's config names its save_dir (``_save_dir_problems``), and a
    smoke or regression protocol run with a contract kind names its config's
    registered test set.

    Refuses an id that exists as complete, or exists with a different config
    hash. Planning a planned run again is a no-op; planning a failed or killed
    run again (a rerun after an infrastructure failure) sets it back to
    planned and logs that in its history; a running run is refused.
    """
    if kind not in KINDS:
        raise StoreError(f"kind {kind!r} is not one of {KINDS}")
    rid = validate_run_id(run_id, kind)
    fields = dict(fields)
    unknown = set(fields) - PLAN_FIELDS
    if unknown:
        raise StoreError(f"plan_run: unknown fields {sorted(unknown)}")
    if "config" not in fields:
        raise StoreError("plan_run: fields must include the run's config")
    problems = _check_fields_agree(rid, fields)
    if problems:
        raise StoreError(f"plan_run {run_id}: " + "; ".join(problems))
    config = fields["config"]
    if dataclasses.is_dataclass(config) and not isinstance(config, type):
        config = dataclasses.asdict(config)
    chash = config_hash(config)
    ckind = fields.get("contract_kind")
    problems = _paper_problems(rid, ckind)
    if problems:
        raise StoreError("; ".join(problems))
    if ckind is not None:
        stage = contract.load()["kinds"].get(ckind, {}).get("stage")
        want = {"training": "train", "protocol": "protocol"}.get(rid.shape)
        if stage != want:
            raise StoreError(f"contract kind {ckind!r} is not a {rid.shape} kind")
        contract.check(ckind, rid.arm, config, run_model=model_family(rid.model))
    planned = {"config": config, "stream": fields.get("stream", rid.seed),
               "final": bool(fields.get("final", False)),
               "testset_hash": fields.get("testset_hash"),
               "parent_checkpoint": fields.get("parent_checkpoint")}
    problems = (_save_dir_problems(rid, config) + _id_problems(rid, planned)
                + _nonpaper_testset_problems(rid, ckind, planned))
    if problems:
        raise StoreError(f"plan_run {run_id}: " + "; ".join(problems))

    d = paths.run_dir(run_id)
    if (d / MANIFEST).exists():
        old = read_manifest(run_id)
        if old["status"] == "complete":
            raise StoreError(f"{run_id} exists as complete; a complete run is never redone")
        if old["config_hash"] != chash:
            raise StoreError(f"{run_id} exists with config hash {old['config_hash']}, "
                             f"not {chash}; a different config needs a different id")
        new_sha = (fields.get("code") or {}).get("sha")
        old_sha = (old.get("code") or {}).get("sha")
        if new_sha and old_sha and new_sha != old_sha:
            raise StoreError(f"{run_id} ran code {old_sha}; a rerun reuses its code, "
                             f"not {new_sha}")
        if old["status"] == "planned":
            return old
        if old["status"] == "running":
            raise StoreError(f"{run_id} is running; mark it failed or killed first")
        return set_status(run_id, "planned",
                          reason=f"planned again after {old['status']}: {old.get('reason')}")

    m = {
        "schema": SCHEMA,
        "run_id": run_id,
        "kind": kind,
        "thread": rid.thread,
        "model": model_family(rid.model),
        "arm": rid.arm,
        "method": fields.get("method"),
        "seed": rid.seed,
        "stream": int(fields.get("stream", rid.seed)),
        "training_id": rid.training_id,
        "checkpoint": rid.checkpoint,
        "n_arenas": rid.n_arenas,
        "schedule": rid.schedule,
        "protocol_seed": rid.protocol_seed,
        "grid": rid.grid,
        "probe": rid.probe,
        "config": config,
        "config_hash": chash,
        "contract": {"version": contract.VERSION, "sha256": contract.sha256(),
                     "kind": ckind},
        "code": dict(fields.get("code") or {"sha": None, "snapshot": None}),
        "parent_checkpoint": fields.get("parent_checkpoint"),
        "testset_hash": fields.get("testset_hash"),
        "final": bool(fields.get("final", False)),
        "note": fields.get("note"),
        "slurm_jobs": [],
        "host": None,
        "gpu": None,
        "created": now_iso(),
        "started": None,
        "ended": None,
        "env_steps": None,
        "status": "planned",
        "reason": None,
        "history": [{"status": "planned", "time": now_iso(), "reason": None,
                     "job": None, "env_steps": None}],
        "validation": None,
        "derived": None,
        "registered": None,
    }
    d.mkdir(parents=True, exist_ok=True)
    atomic_write_json(d / MANIFEST, m)
    return m


def set_status(run: str | os.PathLike, status: str, reason: str | None = None,
               env_steps: int | None = None, job: str | None = None,
               host: str | None = None, gpu: str | None = None) -> dict:
    """Move a run to ``status`` and return the new manifest.

    Refuses a move TRANSITIONS does not allow, and failed or killed without a
    reason. Running records the Slurm job (one per segment), host and GPU and
    the first start; complete, failed and killed record the end. Complete
    makes the directory read-only.
    """
    if status not in STATUSES:
        raise StoreError(f"status {status!r} is not one of {STATUSES}")
    d = run_path(run)
    m = read_manifest(d)
    old = m["status"]
    if status not in TRANSITIONS[old]:
        raise StoreError(f"{m['run_id']}: {old} -> {status} is not allowed"
                         + ("; a complete run never changes" if old == "complete" else ""))
    if status in ("failed", "killed") and not reason:
        raise StoreError(f"{m['run_id']}: {status} needs a reason")
    t = now_iso()
    if status == "running":
        m["started"] = m["started"] or t
        m["ended"] = None
        if job and job not in m["slurm_jobs"]:
            m["slurm_jobs"].append(str(job))
        m["host"] = host or m["host"]
        m["gpu"] = gpu or m["gpu"]
    elif status in ("complete", "failed", "killed"):
        m["ended"] = t
    if env_steps is not None:
        m["env_steps"] = int(env_steps)
    m["status"], m["reason"] = status, reason
    m["history"].append({"status": status, "time": t, "reason": reason,
                         "job": str(job) if job else None,
                         "env_steps": None if env_steps is None else int(env_steps)})
    atomic_write_json(d / MANIFEST, m)
    if status == "complete":
        make_readonly(d)
    return m


# ---------------------------------------------------------------------------
# Trainings that finished before the store: Agent-HaSH's
# ---------------------------------------------------------------------------

RUN_JSON = "run.json"
REGISTERED_THREAD, REGISTERED_MODEL, REGISTERED_ARM = "T1", "agenthash", "noxi"


def _registered_steps(src: Path, run_json: Mapping) -> tuple[int, str]:
    """The environment steps of a finished run: ``cum_env_steps`` in the
    checkpoint of its last update that run.json lists."""
    import torch

    cks = [c for c in run_json.get("checkpoints") or []
           if isinstance(c, Mapping) and isinstance(c.get("update"), int)]
    if not cks:
        raise StoreError(f"{src / RUN_JSON} lists no checkpoint with an update, so the "
                         "run's environment steps are unknown")
    last = max(cks, key=lambda c: c["update"])
    ck = torch.load(src / last["file"], map_location="cpu", weights_only=False)
    steps = ck.get("cum_env_steps")
    if not isinstance(steps, int) or isinstance(steps, bool) or steps <= 0:
        raise StoreError(f"{src / last['file']} has cum_env_steps {steps!r}")
    return steps, last["file"]


def register_finished_training(source_dir: str | os.PathLike) -> dict:
    """Register Agent-HaSH's training in ``source_dir``, which finished before
    the store existed, as the complete store training
    ``T1-agenthash-noxi-s<seed>``; return its manifest.

    Reads ``source_dir/run.json`` and writes nothing inside ``source_dir``.
    The manifest's config is run.json's config, its save_dir is
    ``source_dir`` (the config's save_dir must be that directory), its code
    sha is run.json's git sha (a dirty tree is refused), its started, ended,
    host and Slurm job come from run.json, and its environment steps from the
    checkpoint of the last update run.json lists. ``registered`` says it was
    registered after the fact: the source, run.json's sha256, the final
    checkpoint's sha256, the file the steps came from, and the time. The
    history goes planned, then complete with that reason; nothing ran under
    the store. The config passes the contract's Agent-HaSH groups.

    Refuses a relative path, a run.json whose status is not done or that has
    no finished time, a missing navigate_final.pt or git sha, and a config
    the store or the contract refuses. Registering the same source again is a
    no-op; any other run under the id is refused.
    """
    src = Path(source_dir)
    if not src.is_absolute():
        raise StoreError(f"register: {src} is not an absolute path")
    rj_path = src / RUN_JSON
    if not rj_path.is_file():
        raise StoreError(f"register: {rj_path} does not exist")
    rj = json.loads(rj_path.read_text())
    rj_sha = file_sha256(rj_path)
    problems = []
    if rj.get("status") != "done" or not rj.get("finished"):
        problems.append(f"run.json has status {rj.get('status')!r} and finished "
                        f"{rj.get('finished')!r}; only a finished run (done) is registered")
    final = src / "navigate_final.pt"
    if not final.is_file():
        problems.append(f"{final} does not exist")
    vcs = rj.get("git") or {}
    sha = vcs.get("sha")
    if not (isinstance(sha, str) and sha.strip()):
        problems.append(f"run.json has no git sha ({vcs!r})")
    if vcs.get("dirty") is not False:
        problems.append(f"run.json's git dirty is {vcs.get('dirty')!r}, so the sha "
                        "does not say which code ran")
    cfg = rj.get("config")
    if not isinstance(cfg, Mapping):
        raise StoreError(f"register {src}: " + "; ".join(problems + ["run.json has no config"]))
    if not _same_path(cfg.get("save_dir"), src):
        problems.append(f"the config's save_dir {cfg.get('save_dir')!r} is not {src}")
    seed = cfg.get("seed")
    if not (isinstance(seed, int) and not isinstance(seed, bool) and seed >= 0):
        problems.append(f"the config's seed {seed!r} is not a seed")
    if problems:
        raise StoreError(f"register {src}: " + "; ".join(problems))
    run_id = training_id(REGISTERED_THREAD, REGISTERED_MODEL, REGISTERED_ARM, seed)
    d = paths.run_dir(run_id)
    if (d / MANIFEST).exists():
        old = read_manifest(run_id)
        reg = old.get("registered") or {}
        if (old["status"] == "complete" and _same_path(reg.get("source"), src)
                and reg.get("run_json_sha256") == rj_sha):
            return old
        raise StoreError(f"register {src}: the store already has {run_id} "
                         f"({old['status']}), not registered from this run.json")
    mm = contract.model_mismatches(REGISTERED_MODEL, REGISTERED_ARM, cfg)
    if mm:
        raise StoreError(f"register {src}: the config is not the contract's "
                         f"Agent-HaSH: " + "; ".join(str(x) for x in mm))
    # Everything that reads a file comes before the plan, so a refusal leaves
    # no planned manifest behind.
    steps, steps_from = _registered_steps(src, rj)
    final_sha = file_sha256(final)
    plan_run(run_id, "training", {
        "config": dict(cfg),
        "code": {"sha": sha, "snapshot": None, "branch": vcs.get("branch"),
                 "dirty": False},
        "note": f"registered after the fact from {rj_path}"})
    m = read_manifest(run_id)
    t = now_iso()
    reason = f"registered after the fact from {rj_path}; it finished before the store"
    job = rj.get("slurm_job_id")
    m.update(
        status="complete", reason=reason, started=rj.get("created"),
        ended=rj["finished"], host=rj.get("host"), env_steps=steps,
        slurm_jobs=[str(job)] if job else [],
        registered={"after_the_fact": True, "source": str(src),
                    "run_json": str(rj_path), "run_json_sha256": rj_sha,
                    "final_checkpoint_sha256": final_sha,
                    "env_steps_from": steps_from, "time": t})
    m["history"].append({"status": "complete", "time": t, "reason": reason,
                         "job": str(job) if job else None, "env_steps": steps})
    atomic_write_json(d / MANIFEST, m)
    make_readonly(d)
    return m


# ---------------------------------------------------------------------------
# Heartbeats
# ---------------------------------------------------------------------------

class _GPU:
    """GPU memory and utilisation, when torch is already loaded and has a GPU.

    Memory comes from torch. Utilisation comes from torch (which needs pynvml,
    not installed in the cls env), else from nvidia-smi, else is None; a
    failed nvidia-smi is not retried.
    """

    def __init__(self):
        self._smi = True

    @staticmethod
    def _torch():
        torch = sys.modules.get("torch")
        if torch is None or not torch.cuda.is_available():
            return None
        return torch

    def name(self) -> str | None:
        torch = self._torch()
        return None if torch is None else torch.cuda.get_device_name()

    def stats(self) -> dict:
        torch = self._torch()
        if torch is None:
            return {}
        gb = 2.0 ** 30
        return {"gpu_mem_gb": round(torch.cuda.memory_allocated() / gb, 3),
                "gpu_mem_max_gb": round(torch.cuda.max_memory_allocated() / gb, 3),
                "gpu_mem_reserved_gb": round(torch.cuda.memory_reserved() / gb, 3),
                "gpu_util": self._util(torch)}

    def _util(self, torch) -> float | None:
        try:
            return float(torch.cuda.utilization())
        except (ImportError, RuntimeError, AttributeError, ValueError):
            pass
        if not self._smi:
            return None
        try:
            dev = torch.cuda.current_device()
            uuid = getattr(torch.cuda.get_device_properties(dev), "uuid", None)
            ident = f"GPU-{uuid}" if uuid is not None else str(dev)
            r = subprocess.run(
                ["nvidia-smi", "--query-gpu=utilization.gpu",
                 "--format=csv,noheader,nounits", "-i", ident],
                capture_output=True, text=True, timeout=5, check=True)
            return float(r.stdout.strip().splitlines()[0])
        except (OSError, subprocess.SubprocessError, ValueError, IndexError):
            self._smi = False
            return None


def this_writer() -> dict:
    """This process as a run's writer: its Slurm job (None outside Slurm),
    host and pid."""
    return {"job": os.environ.get("SLURM_JOB_ID") or None,
            "host": socket.gethostname(), "pid": os.getpid()}


class Heartbeat:
    """Writes ``heartbeat.json`` in a run directory, at most every ``every_s``.

    ``beat`` is cheap to call every update: it remembers the latest numbers
    and writes only when ``every_s`` has passed since the last write (or with
    ``force``). The first beat always writes. Steps per second are measured
    between writes.

    ``start_thread`` adds a daemon thread that writes the latest numbers
    whenever ``every_s`` passes without a write, so a run whose updates take
    longer than that (an in-context lifetime can take many minutes) still
    writes one at least every ``every_s``. Steps per second then reads 0 over
    a window in which no update ended. ``stop_thread`` ends it. A lock keeps
    the thread's writes and the update loop's from interleaving.

    A write that fails with OSError (a full or unmounted disk) is printed to
    stderr and retried ``every_s`` later; it stops neither the thread nor the
    training.
    """

    def __init__(self, run_dir: str | os.PathLike, every_s: float = HEARTBEAT_EVERY_S,
                 clock=time.time, writer: Mapping | None = None):
        self.path = Path(run_dir) / HEARTBEAT
        self.every_s = float(every_s)
        self._clock = clock
        # Who writes: the Slurm job, host and pid, fixed when the heartbeat is
        # made. ``on_write`` is called after every write that landed.
        self.writer = dict(writer) if writer is not None else this_writer()
        self.on_write = None
        self._last_t: float | None = None
        # (time, env steps) the next rate is measured from: the last write
        # that had a step count, or the first beat that did.
        self._ref: tuple[float, int] | None = None
        self._gpu = _GPU()
        self.latest: dict[str, Any] = {}
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def beat(self, *, update: int | None = None, episode: int | None = None,
             env_steps: int | None = None, force: bool = False, **extra) -> bool:
        with self._lock:
            for k, v in (("update", update), ("episode", episode),
                         ("env_steps", env_steps)):
                if v is not None:
                    self.latest[k] = int(v)
            self.latest.update(extra)
            t = self._clock()
            steps = self.latest.get("env_steps")
            if steps is not None and self._ref is None:
                self._ref = (t, steps)
            if not force and self._last_t is not None and t - self._last_t < self.every_s:
                return False
            sps = None
            if steps is not None and self._ref is not None and t > self._ref[0]:
                sps = round((steps - self._ref[1]) / (t - self._ref[0]), 3)
            rec = {"time": datetime.fromtimestamp(t, timezone.utc).isoformat(
                       timespec="seconds"),
                   "unix": t, "every_s": self.every_s, "host": self.writer["host"],
                   "pid": self.writer["pid"], "job": self.writer["job"], "state": None,
                   "update": None, "episode": None, "env_steps": None,
                   **self.latest, "steps_per_s": sps, **self._gpu.stats()}
            self._last_t = t
            try:
                atomic_write_json(self.path, rec)
            except OSError as exc:
                print(f"pm heartbeat: could not write {self.path}: {exc!r}; "
                      f"next try in {self.every_s:g} s", file=sys.stderr, flush=True)
                return False
            if steps is not None:
                self._ref = (t, steps)
            if self.on_write is not None:
                self.on_write(rec)
            return True

    def _due_in(self) -> float:
        with self._lock:
            if self._last_t is None:
                return 0.0
            return max(0.0, self._last_t + self.every_s - self._clock())

    def _run(self) -> None:
        while not self._stop.wait(self._due_in()):
            self.beat()

    def start_thread(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True,
                                        name=f"pm-heartbeat {self.path.parent.name}")
        self._thread.start()

    def stop_thread(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
            self._thread = None


# Config fields a resumed link may differ in from the planned config without
# being a different run (TrainingHook.start). SEGMENT_FIELDS describe one
# Slurm link, not the run. DERIVED_FIELDS are filled at startup (from the
# encoder, or for save_dir from the run's name), after the hook's start: the
# first link starts with the planned values, and every later link resumes from
# a checkpoint holding the filled ones. ``TrainingHook.record_derived`` writes
# the filled values into the manifest (``derived``) at the first link, and a
# later link's value must be the planned one or the recorded one.
SEGMENT_FIELDS = frozenset({"device", "resume_every", "exit_before_slurm_end_min"})
DERIVED_FIELDS = ("encoder_gain", "hopfield.beta", "agent.encoded_state_dim", "save_dir")
# Who may still be writing to a run (TrainingHook): the writer of a heartbeat
# in state running, or of a start claim. Slurm decides whenever squeue
# answers. Only when it cannot (no job id, or squeue failed twice) does the
# record's age decide: a writer is taken as gone once its record is older than
# STALE_HEARTBEATS of its own interval (its every_s). A hung job that squeue
# still lists is the watchdog's to kill (runbook §9), not the store's to hand
# over.
STALE_HEARTBEATS = 3
# The squeue states (%T) in which a job's process may still exist and so may
# still write to the run. Every other state Slurm lists is an ended job's:
# squeue keeps listing an ended job (COMPLETED, CANCELLED, TIMEOUT, FAILED,
# NODE_FAIL, ...) for MinJobAge (120 s on this cluster) after it ends.
SLURM_LIVE_STATES = frozenset({
    "PENDING", "RUNNING", "COMPLETING", "CONFIGURING", "SUSPENDED",
    "REQUEUED", "REQUEUE_FED", "REQUEUE_HOLD", "RESIZING", "SIGNALING", "STOPPED"})
SQUEUE_RETRY_S = 5.0
# The start claim: created with O_EXCL when a job checks that nobody else is
# training the run, and removed once its first running heartbeat is written.
CLAIM = "start.claim"


def _flatten(obj: Any, prefix: str = "") -> dict[str, Any]:
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        obj = dataclasses.asdict(obj)
    if not isinstance(obj, Mapping):
        return {prefix: obj}
    out: dict[str, Any] = {}
    for k, v in obj.items():
        key = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, Mapping):
            out.update(_flatten(v, key))
        else:
            out[key] = v
    return out


def config_changes(planned: Any, actual: Any, derived: Mapping | None = None) -> list[str]:
    """The dotted keys where ``actual`` is not ``planned``, leaving out
    SEGMENT_FIELDS, and a DERIVED_FIELDS key whose value is the one
    ``derived`` (the manifest's record from the first link) holds; [] if the
    two are the same run's config."""
    a, b = _flatten(planned), _flatten(actual)
    out = []
    for k in sorted(set(a) | set(b)):
        if k in SEGMENT_FIELDS:
            continue
        if (k in DERIVED_FIELDS and derived is not None and k in b and k in derived
                and canonical_json(b[k]) == canonical_json(derived[k])):
            continue
        if k not in a or k not in b:
            out.append(f"{k} ({'absent' if k not in a else repr(a[k])} -> "
                       f"{'absent' if k not in b else repr(b[k])})")
        elif canonical_json(a[k]) != canonical_json(b[k]):
            out.append(f"{k} ({a[k]!r} -> {b[k]!r})")
    return out


def _squeue_states(job: str) -> list[str] | None:
    """The states squeue lists for ``job`` itself ([] once Slurm has
    forgotten it), or None if squeue failed or timed out. ``squeue -j`` with
    an array's base id lists every task of the array, so only the line whose
    own job id (%A) is ``job`` counts."""
    try:
        r = subprocess.run(["squeue", "-h", "-j", str(job), "-o", "%A %T"],
                           capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    if r.returncode != 0:
        return [] if "Invalid job id" in r.stderr else None
    out = []
    for line in r.stdout.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0] == str(job):
            out.append(parts[1])
    return out


def _slurm_job_alive(job: str | None) -> bool | None:
    """Whether ``job``'s process may still exist: True if squeue lists it in
    one of SLURM_LIVE_STATES, False if it lists it in an ended state or not at
    all, None if there is no job id or squeue failed twice."""
    if not job:
        return None
    for attempt in range(2):
        if attempt:
            time.sleep(SQUEUE_RETRY_S)
        states = _squeue_states(job)
        if states is not None:
            return any(s.upper() in SLURM_LIVE_STATES for s in states)
    return None


def _same_writer(rec: Mapping, me: Mapping) -> bool:
    """Whether a heartbeat's or claim's writer is ``me``: the same Slurm job
    when both have one, the same host and pid when neither has."""
    job = rec.get("job")
    if job or me.get("job"):
        return bool(job) and bool(me.get("job")) and str(job) == str(me["job"])
    return rec.get("host") == me.get("host") and rec.get("pid") == me.get("pid")


def _record_key(rec: Mapping) -> tuple:
    """What tells one heartbeat or claim from another: its writer and time."""
    return (rec.get("job"), rec.get("host"), rec.get("pid"), rec.get("unix"))


def _describe(rec: Mapping) -> str:
    return (f"Slurm job {rec.get('job')}" if rec.get("job") else
            f"a process outside Slurm (host {rec.get('host')}, pid {rec.get('pid')})")


def writer_may_be_live(rec: Mapping, now: float | None = None) -> tuple[bool, str]:
    """(whether the writer of ``rec`` may still be running, why). ``rec`` is a
    heartbeat or a claim: job, host, pid, unix and every_s. Slurm decides when
    squeue answers; otherwise the record's age against STALE_HEARTBEATS of its
    own interval. Raises on a malformed record; callers count that as live."""
    now = time.time() if now is None else now
    job = rec.get("job")
    if job:
        alive = _slurm_job_alive(str(job))
        if alive is True:
            return True, f"squeue lists Slurm job {job} in a live state"
        if alive is False:
            return False, f"Slurm job {job} has ended"
        unknown = f"squeue could not say whether Slurm job {job} is alive (asked twice)"
    else:
        unknown = f"{_describe(rec)} cannot be asked about"
    every = float(rec.get("every_s") or HEARTBEAT_EVERY_S)
    age = now - float(rec["unix"])
    if not (math.isfinite(every) and every > 0 and math.isfinite(age)):
        raise ValueError(f"every_s {rec.get('every_s')!r} or unix {rec.get('unix')!r} "
                         "is not a usable time")
    if age > STALE_HEARTBEATS * every:
        return False, (f"{unknown}, and its record is {age / 60:.1f} min old, over "
                       f"{STALE_HEARTBEATS} of its {every:g} s intervals")
    return True, (f"{unknown}, and its record is {age / 60:.1f} min old, under "
                  f"{STALE_HEARTBEATS} of its {every:g} s intervals")


class TrainingHook:
    """What ``train_navigate --pm_run_dir DIR`` does with the store (B5).

    Only one process trains a run at a time. ``claim`` creates the run's
    start claim (CLAIM, with O_EXCL) and checks the heartbeat; it raises
    RunBusy, and changes nothing, while another process may still be training
    the run: the writer of another claim or of a heartbeat in state running
    may be live (``writer_may_be_live``: squeue decides whenever it answers),
    or the check itself failed. A claim whose writer has ended is taken over.
    train_navigate claims before anything else can fail (its config check
    included). ``start`` claims if that was not done, checks the contract
    when the manifest names a contract kind (and that the kind's model is the
    run id's), checks the config against the run id (``_id_problems``),
    refuses a config that differs from the planned one (``config_changes``: a
    resumed link must be the same run), checks the heartbeat again, moves the
    run to running and starts the heartbeat thread. The claim goes once the
    first running heartbeat is written. ``record_derived`` records the
    startup fills at the first link and compares later links with them.
    ``beat`` is called every update; the thread writes a heartbeat at least
    every two minutes whatever the update length.

    A run ends one of three ways. ``finish`` (the trainer's TRAINING_DONE
    path) marks it complete, which makes it read-only. ``fail`` marks it
    failed or killed with a reason; a hook that never started leaves the
    manifest alone while another process may be live. ``link_done`` (a
    chained link that ended before its Slurm time limit, B13's LINK_DONE)
    leaves the status running and the directory writable, and writes a
    heartbeat whose state is ``link_done``, so the next link's ``start``
    picks the run up. The trainer calls ``mark_link_exit`` on B13's
    link-return path first, and only then does a return or a SystemExit(0)
    end a link (train_navigate's main). The heartbeat's ``state`` is running,
    link_done, complete, failed or killed.

    One hook per run directory per process, so the update loop and the start
    and end of a run share the latest numbers. The hook's writer (Slurm job,
    host, pid) is fixed when it is made.
    """

    _by_dir: dict[str, "TrainingHook"] = {}

    @classmethod
    def for_dir(cls, run_dir: str | os.PathLike) -> "TrainingHook":
        key = str(Path(run_dir).resolve())
        if key not in cls._by_dir:
            cls._by_dir[key] = cls(run_dir)
        return cls._by_dir[key]

    def __init__(self, run_dir: str | os.PathLike, every_s: float = HEARTBEAT_EVERY_S):
        self.run_dir = Path(run_dir)
        self.me = this_writer()
        self.heartbeat = Heartbeat(self.run_dir, every_s, writer=self.me)
        self.heartbeat.on_write = self._after_write
        self.update: int | None = None
        self.env_steps: int | None = None
        self.started = False
        self.ended = False
        self.link_exit = False
        self._claim: str | None = None          # the token of the claim this hook holds
        # The running heartbeat this hook judged to be an ended writer's, so
        # that ``fail`` before the start does not count it as live.
        self._ended_writer: tuple | None = None

    @property
    def open(self) -> bool:
        """Started in this process and not yet finished, failed or link_done."""
        return self.started and not self.ended

    @property
    def claim_path(self) -> Path:
        return self.run_dir / CLAIM

    # -- who else may be training the run ---------------------------------

    def _busy(self) -> str | None:
        """Why another process may still be training the run, from its
        heartbeat, or None. Any error in the check counts as busy."""
        p = self.heartbeat.path
        try:
            if not p.exists():
                return None
            hb = json.loads(p.read_text())
            # The heartbeat this hook already judged an ended writer's is not
            # asked about again: an ended job never comes back, and a stale
            # record only gets older.
            if (hb.get("state") != "running" or _same_writer(hb, self.me)
                    or _record_key(hb) == self._ended_writer):
                return None
            live, why = writer_may_be_live(hb)
        except Exception as exc:                         # noqa: BLE001 (any error is busy)
            return (f"could not tell from heartbeat {p} whether another process is "
                    f"still training the run ({exc!r})")
        if not live:
            print(f"pm: heartbeat {p} says running, but {why}; taking the run over",
                  file=sys.stderr, flush=True)
            self._ended_writer = _record_key(hb)
            return None
        return (f"heartbeat {p} says running, written by {_describe(hb)}, and {why}; "
                "another process may still be training this run. Start it again "
                "once that writer has ended")

    def _read_claim(self, path: Path) -> dict:
        """A claim's record; an unreadable one (a writer that died between the
        create and the write) is a writer outside Slurm, dated by the file."""
        try:
            rec = json.loads(path.read_text())
            if isinstance(rec, dict) and "unix" in rec:
                return rec
        except ValueError:
            pass
        return {"job": None, "host": None, "pid": None, "token": None,
                "unix": path.stat().st_mtime, "every_s": HEARTBEAT_EVERY_S}

    def _write_claim(self) -> bool:
        """Create the claim with O_EXCL; False if one exists."""
        token = f"{socket.gethostname()}-{os.getpid()}-{time.time_ns()}"
        try:
            fd = os.open(self.claim_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            return False
        self._claim = token
        with os.fdopen(fd, "w") as f:
            json.dump({**self.me, "unix": time.time(), "every_s": HEARTBEAT_EVERY_S,
                       "token": token}, f)
        return True

    def _take_over(self, seen: Mapping) -> None:
        """Remove a claim whose writer has ended. It is renamed aside first;
        if the renamed file is not the one judged (another process replaced
        it meanwhile), it goes back and the start is refused."""
        aside = self.claim_path.with_name(f"{CLAIM}.ended.{time.time_ns()}")
        try:
            os.rename(self.claim_path, aside)
        except FileNotFoundError:
            return
        got = self._read_claim(aside)
        if (got.get("token"), got.get("unix")) != (seen.get("token"), seen.get("unix")):
            with contextlib.suppress(FileExistsError):
                os.link(aside, self.claim_path)
            os.unlink(aside)
            raise RunBusy(f"{self.run_dir.name}: another process took the start claim "
                          f"{self.claim_path} while this one was taking an ended one over")
        os.unlink(aside)

    def claim(self) -> None:
        """Take the run's start claim and check its heartbeat; RunBusy, with
        nothing changed, if another process may still be training the run.
        StoreError for a run that is not planned or is complete."""
        if self._claim is not None:
            return
        name = self.run_dir.name
        if read_manifest(self.run_dir)["status"] == "complete":
            raise StoreError(f"{name} is complete; a complete run never changes")
        for _ in range(3):
            try:
                if self._write_claim():
                    break
                rec = self._read_claim(self.claim_path)
                live, why = ((False, "it is this process's own")
                             if _same_writer(rec, self.me) else writer_may_be_live(rec))
            except FileNotFoundError:
                continue                                 # the holder just let go
            except RunBusy:
                raise
            except Exception as exc:                     # noqa: BLE001 (any error is busy)
                raise RunBusy(f"{name}: could not tell whether the start claim "
                              f"{self.claim_path} is held ({exc!r})") from exc
            if live:
                raise RunBusy(f"{name}: {_describe(rec)} holds the start claim "
                              f"{self.claim_path}, and {why}")
            print(f"pm: start claim {self.claim_path}: {why}; taking it over",
                  file=sys.stderr, flush=True)
            self._take_over(rec)
        else:
            raise RunBusy(f"{name}: could not take the start claim {self.claim_path}")
        try:
            busy = self._busy()
        except BaseException:
            self._release_claim()
            raise
        if busy:
            self._release_claim()
            raise RunBusy(f"{name}: {busy}")

    def _release_claim(self) -> None:
        if self._claim is None:
            return
        token, self._claim = self._claim, None
        try:
            if json.loads(self.claim_path.read_text()).get("token") == token:
                self.claim_path.unlink()
        except (OSError, ValueError):
            pass

    def _after_write(self, rec: Mapping) -> None:
        if self._claim is not None and self.started and rec.get("state") == "running":
            self._release_claim()

    def _other_may_be_live(self) -> str | None:
        """For ``fail`` on a hook that never started: why another process may
        be live, without asking Slurm (an interrupt may be why we are here)."""
        try:
            if self.claim_path.exists():
                rec = self._read_claim(self.claim_path)
                if rec.get("token") != self._claim:
                    return f"{_describe(rec)} holds the start claim {self.claim_path}"
            p = self.heartbeat.path
            if p.exists():
                hb = json.loads(p.read_text())
                if (hb.get("state") == "running" and not _same_writer(hb, self.me)
                        and _record_key(hb) != self._ended_writer):
                    return f"heartbeat {p} says running, written by {_describe(hb)}"
        except Exception as exc:                         # noqa: BLE001 (any error is live)
            return f"the run's claim or heartbeat could not be read ({exc!r})"
        return None

    # -- the run's life ---------------------------------------------------

    def start(self, config: Any) -> None:
        m = read_manifest(self.run_dir)
        self.claim()
        try:
            rid = parse_run_id(m["run_id"])
            ckind = (m.get("contract") or {}).get("kind")
            if ckind is not None:
                contract.check(ckind, m["arm"], config, run_model=model_family(rid.model))
            problems = _id_problems(rid, {**m, "config": config})
            if problems:
                raise StoreError(f"{m['run_id']}: " + "; ".join(problems))
            if config_hash(config) != m["config_hash"]:
                changed = config_changes(m["config"], config, m.get("derived"))
                if changed:
                    raise StoreError(
                        f"{m['run_id']}: the run's config differs from the planned one "
                        f"(config hash {m['config_hash'][:12]}) in {changed}; a "
                        "resumed link must be the same run, and a different config "
                        "needs a different id")
            gpu = self.heartbeat._gpu.name()
            busy = self._busy()
            if busy:
                raise RunBusy(f"{m['run_id']}: {busy}")
            set_status(self.run_dir, "running", job=self.me["job"],
                       host=self.me["host"], gpu=gpu)
        except BaseException:
            self._release_claim()
            raise
        self.started, self.ended, self.link_exit = True, False, False
        self.heartbeat.beat(force=True, state="running")
        self.heartbeat.start_thread()

    def mark_link_exit(self) -> None:
        """The trainer is on B13's link-return path: the link ends early and the
        run goes on in the next link (``link_done``)."""
        self.link_exit = True

    def record_derived(self, config: Any) -> None:
        """At the first link, write the startup fills (DERIVED_FIELDS) into
        the manifest; at a later link, refuse fills that differ from them."""
        flat = _flatten(config)
        values = {k: flat.get(k) for k in DERIVED_FIELDS}
        m = read_manifest(self.run_dir)
        old = m.get("derived")
        if old is None:
            m["derived"] = values
            atomic_write_json(manifest_path(self.run_dir), m)
            return
        changed = [f"{k} ({old.get(k)!r} -> {values[k]!r})" for k in DERIVED_FIELDS
                   if canonical_json(old.get(k)) != canonical_json(values[k])]
        if changed:
            raise StoreError(f"{m['run_id']}: the startup fills differ from the ones "
                             f"the first link recorded: {changed}")

    def beat(self, update: int, env_steps: int) -> None:
        self.update, self.env_steps = int(update), int(env_steps)
        self.heartbeat.beat(update=update, env_steps=env_steps)

    def _end(self, state: str) -> None:
        self.ended = True
        self.heartbeat.stop_thread()
        self.heartbeat.beat(force=True, state=state)
        self._release_claim()

    def finish(self) -> None:
        self._end("complete")
        set_status(self.run_dir, "complete", env_steps=self.env_steps)

    def link_done(self) -> None:
        """A chained link ended early; the run goes on in the next link."""
        self._end("link_done")

    def fail(self, reason: str, status: str = "failed") -> None:
        """Record a failure, unless there is no manifest to record it in, the
        run already ended, or this hook never started the run and another
        process may be live (its claim or its running heartbeat): then the
        run is that process's. The caller re-raises the original error."""
        self.heartbeat.stop_thread()
        try:
            if not manifest_path(self.run_dir).exists():
                return
            if read_manifest(self.run_dir)["status"] not in ("planned", "running"):
                return
            if not self.started:
                other = self._other_may_be_live()
                if other:
                    print(f"pm: not marking the run {status}, since {other}: {reason}",
                          file=sys.stderr, flush=True)
                    return
            if self.started and not self.ended:
                self._end(status)
            self.ended = True
            set_status(self.run_dir, status, reason=reason[:2000],
                       env_steps=self.env_steps)
        finally:
            self._release_claim()


# ---------------------------------------------------------------------------
# Record schemas: blockend.npz and per_update.npz
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Field:
    """One array of a record. ``dims`` are symbols: K arenas (arrival order),
    E block-end episodes, T updates, 2 a cell's (x, y). ``fill`` is the value
    an entry holds before its arena has arrived (block-end: arena j > block
    k; per-update: arena j > the update's block); None for arrays with no
    such entries."""
    name: str
    dtype: str
    dims: tuple[str, ...]
    fill: Any = None


NAN = float("nan")

BLOCKEND_FIELDS: tuple[Field, ...] = (
    Field("reached", "bool", ("K", "K", "E"), False),
    Field("steps", "int32", ("K", "K", "E"), -1),
    Field("path_len", "float32", ("K", "K", "E"), NAN),
    Field("optimal_len", "float32", ("K", "K", "E"), NAN),
    Field("start_cell", "int32", ("K", "K", "E", "2"), -1),
    Field("arena_ids", "int32", ("K",)),
)

PER_UPDATE_FIELDS: tuple[Field, ...] = (
    Field("block", "int32", ("T",)),
    Field("store_reached", "bool", ("T",)),
    Field("store_steps", "int32", ("T",)),
    Field("store_stored", "bool", ("T",)),
    Field("store_start_cell", "int32", ("T", "2")),
    Field("eval_reached", "bool", ("T", "K"), False),
    Field("eval_steps", "int32", ("T", "K"), -1),
    Field("eval_path_len", "float32", ("T", "K"), NAN),
    Field("eval_optimal_len", "float32", ("T", "K"), NAN),
    Field("eval_start_cell", "int32", ("T", "K", "2"), -1),
)

RECORDS: dict[str, tuple[Field, ...]] = {BLOCKEND: BLOCKEND_FIELDS,
                                         PER_UPDATE: PER_UPDATE_FIELDS}


def empty_record(name: str, K: int, E: int | None = None, T: int | None = None
                 ) -> dict[str, np.ndarray]:
    """Arrays of the right dtypes and shapes, every entry at its fill value
    (or 0), for a writer to fill in."""
    dims = {"K": K, "E": E, "T": T, "2": 2}
    out = {}
    for f in RECORDS[name]:
        shape = tuple(dims[d] for d in f.dims)
        out[f.name] = np.full(shape, 0 if f.fill is None else f.fill, dtype=f.dtype)
    return out


def _is_fill(a: np.ndarray, fill: Any) -> np.ndarray:
    if isinstance(fill, float) and math.isnan(fill):
        return np.isnan(a)
    return a == fill


def record_problems(name: str, arrays: Mapping[str, np.ndarray], *, K: int,
                    E: int | None = None, T: int | None = None,
                    store_cap: int | None = None, eval_cap: int | None = None,
                    schedule: int | None = None) -> list[str]:
    """Everything wrong with a record against its schema; [] if nothing.

    Checks names, dtypes and shapes, then that entries before an arena's
    arrival hold the fill value, that arrived entries are in range (steps
    within the cap, lengths finite and non-negative, cells non-negative), and
    for per_update that blocks run 0..K-1 in order, ``schedule`` updates each.
    """
    fields = RECORDS[name]
    problems = []
    want = {f.name for f in fields}
    got = set(arrays)
    if want - got:
        problems.append(f"{name}: missing arrays {sorted(want - got)}")
    if got - want:
        problems.append(f"{name}: unexpected arrays {sorted(got - want)}")
    dims = {"K": K, "E": E, "T": T, "2": 2}
    for f in fields:
        if f.name not in arrays:
            continue
        a = np.asarray(arrays[f.name])
        if a.dtype != np.dtype(f.dtype):
            problems.append(f"{name}: {f.name} has dtype {a.dtype}, schema says {f.dtype}")
        if a.ndim != len(f.dims):
            problems.append(f"{name}: {f.name} has {a.ndim} dims, schema says {f.dims}")
            continue
        for ax, (d, n) in enumerate(zip(f.dims, a.shape)):
            if dims[d] is None:
                dims[d] = n
            elif dims[d] != n:
                problems.append(f"{name}: {f.name} axis {ax} ({d}) is {n}, expected {dims[d]}")
    if problems:
        return problems
    K = dims["K"]
    if name == BLOCKEND:
        kk = np.arange(K)
        arrived = kk[None, :] <= kk[:, None]                        # [k, j]: j <= k
        cap = eval_cap
        ids = arrays["arena_ids"]
        if len(set(ids.tolist())) != K or (ids < 0).any():
            problems.append(f"{name}: arena_ids must be K distinct non-negative ids")
    else:
        block = arrays["block"]
        if (block < 0).any() or (block >= K).any() or (np.diff(block) < 0).any():
            problems.append(f"{name}: block must run from 0 to K-1 in order")
            return problems
        if not np.array_equal(np.unique(block), np.arange(K)):
            problems.append(f"{name}: every block 0..K-1 must appear")
        if schedule is not None and not (np.bincount(block, minlength=K) == schedule).all():
            problems.append(f"{name}: every block must hold {schedule} updates")
        arrived = np.arange(K)[None, :] <= block[:, None]           # [t, j]
        cap = eval_cap
        s = arrays["store_steps"]
        if (s < 0).any() or (store_cap is not None and (s > store_cap).any()):
            problems.append(f"{name}: store_steps outside [0, {store_cap}]")
        if (arrays["store_start_cell"] < 0).any():
            problems.append(f"{name}: store_start_cell has negative cells")
    for f in fields:
        a = np.asarray(arrays[f.name])
        if f.fill is None:
            continue
        mask = arrived.reshape(arrived.shape + (1,) * (a.ndim - 2))
        mask = np.broadcast_to(mask, a.shape)
        if not _is_fill(a[~mask], f.fill).all():
            problems.append(f"{name}: {f.name} must hold {f.fill!r} before an arena arrives")
        v = a[mask]
        if f.name.endswith("steps") and ((v < 0).any() or (cap is not None and (v > cap).any())):
            problems.append(f"{name}: {f.name} outside [0, {cap}] for arrived arenas")
        if f.name.endswith("len") and (~np.isfinite(v) | (v < 0)).any():
            problems.append(f"{name}: {f.name} must be finite and >= 0 for arrived arenas")
        if f.name.endswith("start_cell") and (v < 0).any():
            problems.append(f"{name}: {f.name} has negative cells for arrived arenas")
    return problems


def record_dims(m: Mapping) -> dict:
    """K, E, T, caps and schedule for a protocol run, from its manifest."""
    ev = contract.load()["evaluation"]["protocol"]
    cfg = m.get("config") or {}
    sch = m.get("schedule")
    K = m.get("n_arenas")
    return {"K": K,
            "E": cfg.get("blockend_episodes", ev["blockend_episodes"]),
            "T": K * sch if isinstance(sch, int) and K else None,
            "store_cap": cfg.get("store_cap", ev["store_cap"]),
            "eval_cap": cfg.get("eval_cap", ev["eval_cap"]),
            "schedule": sch if isinstance(sch, int) else None}


def write_record(run: str | os.PathLike, name: str, arrays: Mapping[str, np.ndarray]) -> Path:
    """Check a record against its schema and the run's manifest, then write it.
    Refuses a run that is not a protocol run or is already complete."""
    if name not in RECORDS:
        raise StoreError(f"{name} is not a record ({sorted(RECORDS)})")
    m = read_manifest(run)
    if shape_of(m) != "protocol":
        raise StoreError(f"{m['run_id']} is a {shape_of(m)} run; records are for "
                         "protocol runs")
    if m["status"] == "complete":
        raise StoreError(f"{m['run_id']} is complete; its records never change")
    dims = record_dims(m)
    if name == BLOCKEND:
        dims["T"] = None
    problems = record_problems(name, arrays, **dims)
    if problems:
        raise StoreError(f"{m['run_id']}: {name} refused:\n  " + "\n  ".join(problems))
    path = run_path(run) / name
    atomic_write_npz(path, {k: np.asarray(v) for k, v in arrays.items()})
    return path


def load_record(run: str | os.PathLike, name: str) -> dict[str, np.ndarray]:
    with np.load(run_path(run) / name, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


# ---------------------------------------------------------------------------
# The validator
# ---------------------------------------------------------------------------

REQUIRED_KEYS = ("schema", "run_id", "kind", "thread", "model", "arm", "method",
                 "seed", "stream", "training_id", "checkpoint", "n_arenas",
                 "schedule", "protocol_seed", "config", "config_hash", "contract",
                 "code", "parent_checkpoint", "testset_hash", "final", "slurm_jobs",
                 "host", "gpu", "started", "ended", "env_steps", "status", "reason",
                 "history", "validation")


@dataclass
class Verdict:
    run_id: str
    valid: bool
    problems: list[str]

    def __str__(self) -> str:
        if self.valid:
            return f"valid    {self.run_id}"
        return f"INVALID  {self.run_id}\n" + "\n".join(f"    - {p}" for p in self.problems)


def _manifest_problems(d: Path, m: Mapping) -> list[str]:
    problems = [f"manifest lacks {k}" for k in REQUIRED_KEYS if k not in m]
    if problems:
        return problems
    if m["schema"] != SCHEMA:
        problems.append(f"schema {m['schema']}, store is at {SCHEMA}")
    if m["run_id"] != d.name:
        problems.append(f"run_id {m['run_id']!r} is not the directory's name {d.name!r}")
    if m["kind"] not in KINDS:
        problems.append(f"kind {m['kind']!r} is not one of {KINDS}")
        return problems
    try:
        rid = validate_run_id(m["run_id"], m["kind"])
    except StoreError as exc:
        return problems + [str(exc)]
    problems += _check_fields_agree(rid, m)
    if m["status"] not in STATUSES:
        problems.append(f"status {m['status']!r} is not one of {STATUSES}")
    if m["status"] in ("failed", "killed") and not m["reason"]:
        problems.append(f"status {m['status']} without a reason")
    if not m["history"] or m["history"][-1]["status"] != m["status"]:
        problems.append("history does not end at the current status")
    if config_hash(m["config"]) != m["config_hash"]:
        problems.append(f"config hashes to {config_hash(m['config'])}, manifest says "
                        f"{m['config_hash']}")
    c = m["contract"] or {}
    try:
        sha = contract.sha256()
    except contract.ContractError as exc:
        return problems + [str(exc)]
    if c.get("sha256") != sha:
        problems.append(f"planned under contract {c.get('sha256')}, the frozen one is {sha}")
    if not contract.installed_path().exists():
        problems.append(f"the store has no contract ({contract.installed_path()})")
    problems += _paper_problems(rid, c.get("kind"))
    if c.get("kind") is not None:
        try:
            contract.check(c["kind"], m["arm"], m["config"],
                           run_model=model_family(rid.model))
        except contract.ContractError as exc:
            problems += exc.problems
    problems += _id_problems(rid, m)
    problems += _nonpaper_testset_problems(rid, c.get("kind"), m)
    return problems


def validate(run: str | os.PathLike, write: bool = True) -> Verdict:
    """Check a run against its manifest, the contract and the record schemas.

    With ``write``, a run that has ended (complete, failed, killed) gets the
    verdict in its manifest; a planned or running run is checked but not
    written to, since its trainer or driver may be writing the manifest.
    """
    d = run_path(run)
    try:
        m = read_manifest(d)
    except (StoreError, json.JSONDecodeError) as exc:
        return Verdict(d.name, False, [f"manifest unreadable: {exc}"])
    problems = _manifest_problems(d, m)
    if problems and any(p.startswith("manifest lacks") for p in problems):
        return Verdict(d.name, False, problems)
    try:
        shape = shape_of(m)
    except StoreError:
        shape = None                    # _manifest_problems has named the bad id
    complete = m["status"] == "complete"
    if complete:
        if not m["ended"]:
            problems.append("complete without an end time")
        if shape == "training" and m["env_steps"] is None:
            problems.append("complete training without environment steps")
        w = writable_paths(d)
        if w:
            problems.append(f"complete but writable: {w[:3]}{' ...' if len(w) > 3 else ''}")
    if shape == "protocol" and complete:
        dims = record_dims(m)
        for name in (BLOCKEND, PER_UPDATE):
            p = d / name
            if not p.exists():
                problems.append(f"complete protocol run without {name}")
                continue
            kw = dict(dims, T=None) if name == BLOCKEND else dims
            problems += record_problems(name, load_record(d, name), **kw)
        s = d / SUMMARY
        if s.exists() and (d / BLOCKEND).exists():
            from . import score as score_mod
            problems += score_mod.summary_problems(d)
    elif (d / SUMMARY).exists():
        problems.append(f"{SUMMARY} exists but the run is {m['status']}, not complete")
    verdict = Verdict(m["run_id"], not problems, problems)
    if write and m["status"] in ("complete", "failed", "killed"):
        m["validation"] = {"verdict": "valid" if verdict.valid else "invalid",
                           "time": now_iso(), "problems": problems,
                           "contract_sha256": contract.CONTRACT_V1_SHA256}
        write_into_run(d, MANIFEST, lambda p: atomic_write_json(p, m))
    return verdict


def all_runs() -> list[Path]:
    d = paths.runs_dir()
    return sorted(p for p in d.iterdir() if p.is_dir()) if d.exists() else []


# ---------------------------------------------------------------------------
# The index
# ---------------------------------------------------------------------------

INDEX_COLUMNS = (
    "run_id", "kind", "status", "reason", "valid", "thread", "model", "method",
    "arm", "seed", "stream", "protocol_seed", "schedule", "n_arenas", "checkpoint",
    "training_id", "grid", "probe", "final", "contract_kind", "contract_sha256",
    "config_hash", "code_sha", "snapshot", "testset_hash", "parent_checkpoint",
    "env_steps", "created", "started", "ended", "slurm_jobs", "host", "gpu",
    "validated", "has_summary",
)
INDEX_INT_COLUMNS = ("seed", "stream", "protocol_seed", "n_arenas", "env_steps")
INDEX_BOOL_COLUMNS = ("valid", "final", "has_summary")


def index_path() -> Path:
    return paths.index_dir() / "runs.csv"


def _kind_from_name(name: str) -> str | None:
    """smoke or regression from a run directory's name, else None."""
    for k in NONPAPER_KINDS:
        if name.startswith(f"{k}--"):
            return k
    return None


def _index_row(d: Path) -> dict:
    try:
        m = read_manifest(d)
    except (StoreError, json.JSONDecodeError) as exc:
        return {"run_id": d.name, "kind": _kind_from_name(d.name),
                "status": "unreadable", "reason": str(exc), "valid": False}
    v = m.get("validation") or {}
    code = m.get("code") or {}
    c = m.get("contract") or {}
    row = {k: m.get(k) for k in INDEX_COLUMNS if k in m}
    row.update({
        "valid": {"valid": True, "invalid": False}.get(v.get("verdict")),
        "validated": v.get("time"),
        "contract_kind": c.get("kind"),
        "contract_sha256": c.get("sha256"),
        "code_sha": code.get("sha"),
        "snapshot": code.get("snapshot"),
        "slurm_jobs": " ".join(m.get("slurm_jobs") or []),
        # Text, since it may be a name ("k10pass"); never 200.0.
        "schedule": None if m.get("schedule") is None else str(m["schedule"]),
        "has_summary": (d / SUMMARY).exists(),
    })
    return row


def build_index(nonpaper: bool = False):
    """The index as a DataFrame, one row per run directory.

    Failed, killed and unreadable runs stay in. Smoke and regression runs are
    left out unless ``nonpaper``, so a table of paper results never counts them.
    """
    import pandas as pd

    rows = [_index_row(d) for d in all_runs()]
    if not nonpaper:
        rows = [r for r in rows if r.get("kind") not in NONPAPER_KINDS]
    df = pd.DataFrame(rows, columns=list(INDEX_COLUMNS))
    # Nullable integers, so a column with gaps is not written as 42.0.
    for c in INDEX_INT_COLUMNS:
        df[c] = df[c].astype("Int64")
    return df


def write_index(nonpaper: bool = False, df=None) -> Path:
    if df is None:
        df = build_index(nonpaper)
    path = index_path()
    _atomic(path, lambda f: f.write(df.to_csv(index=False).encode()))
    return path


# ---------------------------------------------------------------------------
# pm validate, pm index
# ---------------------------------------------------------------------------

def _cmd_validate(args) -> int:
    if args.all == bool(args.run_id):
        print("pm validate: give a run id or --all", file=sys.stderr)
        return 2
    runs = all_runs() if args.all else [run_path(args.run_id)]
    bad = 0
    for d in runs:
        v = validate(d, write=not args.no_write)
        bad += not v.valid
        print(v)
    print(f"{len(runs) - bad} valid, {bad} invalid")
    return 1 if bad else 0


def _cmd_register_finished(args) -> int:
    for src in args.source_dir:
        m = register_finished_training(src)
        print(f"{m['run_id']}: complete, registered from {m['registered']['source']}")
    return 0


def _cmd_index(args) -> int:
    df = build_index(nonpaper=args.nonpaper)
    path = write_index(df=df)
    counts = df.groupby(["status", "valid"], dropna=False).size()
    left_out = "" if args.nonpaper else " (smoke and regression runs left out)"
    print(f"wrote {path}: {len(df)} runs{left_out}")
    for (status, valid), n in counts.items():
        print(f"  {status:<10} valid={valid}  {n}")
    return 0


def register(subparsers) -> None:
    v = subparsers.add_parser("validate", help="check runs against their manifests, "
                              "the contract and the record schemas")
    v.add_argument("run_id", nargs="?")
    v.add_argument("--all", action="store_true")
    v.add_argument("--no-write", action="store_true",
                   help="report only; do not record the verdict in the manifest")
    v.set_defaults(func=_cmd_validate)
    i = subparsers.add_parser("index", help="rebuild index/runs.csv from the manifests")
    i.add_argument("--nonpaper", action="store_true",
                   help="also index smoke and regression runs (left out by default)")
    i.set_defaults(func=_cmd_index)
    r = subparsers.add_parser(
        "register-finished", help="register Agent-HaSH's finished trainings "
        "(agent_ckpts run directories) as complete store trainings T1-agenthash-noxi-s<seed>")
    r.add_argument("source_dir", nargs="+", help="absolute path of a run directory "
                   "holding run.json and navigate_final.pt")
    r.set_defaults(func=_cmd_register_finished)
