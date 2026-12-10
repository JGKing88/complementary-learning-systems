"""The results store: run ids, manifests, records, heartbeats, the validator
and the index (runbook §6 and §9).

    scripts/pm validate <run_id> | --all
    scripts/pm index [--nonpaper]           # rebuild index/runs.csv from the manifests
    scripts/pm register-finished <dir> ...  # Agent-HaSH's finished trainings, as T1 trainings
    scripts/pm resume <run_id> --reason TEXT  # a failed or killed training may continue

One directory per run, ``runs/<run_id>/``, holding ``manifest.json`` and, by
kind, ``heartbeat.json``, ``ckpts/``, ``blockend.npz``, ``per_update.npz``,
``summary.json`` (only ``pm score`` writes it) and a ``log`` symlink.

Run ids are deterministic, so the same run cannot go out twice under two names:

    training   {thread}-{model}-{arm}-s{seed}                   T4-ictx-gru2048-xi-s42
    protocol   {training id}@{ckpt}--{n}x{schedule}--p{seed}    T2-iw-ewc-pre-noxi-s42@final--10x200--p3
               ... optionally --g{grid point}, for tuning runs  T2-iw-ewc-pre-noxi-s42@final--10x200--p9001--g07
               ... or --same, on a trained-region set          T1-agenthash-noxi-s42@final--30x200--p3--same
    probe      {training id}@{ckpt}--probe-{name}
    smoke      smoke--{any id above}                            smoke--T2-iw-noxi-s42@final--2x10--p9001
    regression regression--{any id above}                       regression--T1-agenthash-noxi-s42@final--5x200--p0

A protocol run's training part names the training it reads, or, when the
store has no training under it, ends in that training's name: the iw test
``T2-iw-ewc-pre-noxi-s42`` (method ewc) reads the native pretraining
``T2-iw-pre-noxi-s42``, ``T2-iw-ewc-ahc-noxi-s42`` the controller
transplanted from Agent-HaSH's, ``T2-iw-ahc-noxi-s42``. The naming rule:
every training that parents method tests has a name after its family
(``pre``, ``ahc``, a meta-training's own name: ``T3-meta-pre-noxi-s42``),
and no name may end another in the same thread, arm and seed. When two
store trainings' names both end a test's id, plan_run refuses it rather than
pick one. The config names the parent in ``pretraining`` as the tranche file
does (``T2-iw-pre-noxi-s42@final``); plan_run records the parent in the
manifest (``parent``), and the validator reads the recorded one
(``_parent_problems``). The model under test is the parent's (train_kind,
train_config), and the checkpoint file's sha256 is recorded when the run
starts. ``register_finished_training`` registers Agent-HaSH's trainings,
which ran before the store, as complete store trainings.

The model part may hold hyphens (``iw-ewc``, ``ictx-gru2048``) but no token of
an arm name; the arm is ``noxi``, ``xi``, ``xi-aided``, ``grid-aided`` or
``grid`` (B23); the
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
Failed and killed take a reason. A failed or killed run may be planned again
(a rerun after an infrastructure failure reuses its id, config and code;
``plan_run(..., reason=...)`` requires the caller's reason and logs it), or,
for a training, continued from its resume point
(``TrainingHook.start(..., resume_from=...)``) once someone decided so
(``pm resume RUN --reason TEXT``, ``mark_resume``). A run is resubmitted
after it stopped at most RESUBMIT_LIMIT times (runbook §9), and a protocol
run's moves from killed have a cap of their own, KILL_LIMIT (``_cap``). A training
link that dies without LINK_DONE leaves the run running, and the next link
takes it over (``TrainingHook``). A complete run never changes, and its
directory is made read-only, with one exception: a superseded protocol run.
Every file is written under a temporary name and renamed.

Retired checkpoints and superseded runs. A training whose next start trains
again over an update a recorded checkpoint was written at (a fresh start, a
start from update 0, a resume from a point before the file) retires the
checkpoint: the record moves to ``retired_checkpoints`` and the file is
renamed aside, never deleted (``_set_aside_retired``), so the new attempt
never overwrites a file a protocol run read. A fresh start also renames
aside the checkpoint files the store never recorded
(``_set_aside_unrecorded``). A protocol run that read a
retired file is superseded (``superseded``): the index marks it with the
reason, the loader and the scorer leave it out, a running one ends failed at
its move to complete, and any of them may be planned again on the new
attempt with a reason, its old results renamed into ``superseded.<UTC
time>/`` in its run directory. A retirement a person asks for (a fresh plan,
or a re-plan with no resume point) that would supersede runs needs
``supersede_dependents``; one at a training's start (a resume before the
file, a start from update 0) supersedes them and logs it.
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
# its time limit leaves the status where it was. failed or killed -> running
# also needs the run's resume point and a resume mark (``mark_resume``, `pm
# resume`), which set_status checks itself.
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


class ResumeRequired(RunBusy):
    """TrainingHook.start refused a fresh start of a run that already ran and
    has a resume point: a requeue that reran a first link's command line
    would start from update 0 in the same save_dir. The run is left as it is
    (a RunBusy, so train_navigate's main does not fail it); continue it from
    the resume point (``--continue_from``)."""


class FreshStartRequired(RunBusy):
    """A move to running from a resume point of a training that was set aside
    for a fresh start (``set_aside_resume``) and has not started since: a
    fresh plan is final. Nothing changed (a RunBusy, so train_navigate's main
    does not fail the run); start it without --continue_from, after `pm plan
    --rerun RUN --fresh --reason TEXT` finishes a set-aside that stopped part
    way (the message says so)."""


class RetiredFileBusy(RunBusy):
    """A training's move to running could not rename a retired checkpoint
    aside (``_set_aside_retired``), or at a fresh start a checkpoint file it
    never recorded (``_set_aside_unrecorded``), so it did not start: the new
    attempt would overwrite the file. The store logs the refusal
    in a history entry at the current status (``retired_rename_refused``)
    and changes nothing else; as a RunBusy, train_navigate's main does not
    fail the run, and the next link tries again with no counted failure.
    After RETIRED_RENAME_REFUSALS such refusals in a row, the next one is
    RetiredRenameFailed, which fails the run."""


class RetiredRenameFailed(StoreError):
    """A training's start could not rename a retired checkpoint, or a
    checkpoint file it never recorded, aside after RETIRED_RENAME_REFUSALS
    starts in a row were refused for the same reason (RetiredFileBusy). Nothing changed; it
    is not a RunBusy, so train_navigate's main fails the run, and the end's
    cause is ``retired_rename`` (``end_cause_of``)."""


class DependentsExist(StoreError):
    """A retirement a person asked for (a fresh plan, or a re-plan with no
    resume point) would supersede runs that read the files, and
    ``supersede_dependents`` was not given. ``readers`` lists them
    (``readers_of``: run_id, status, name, and ``via`` for a run that read a
    fork's checkpoint); nothing changed."""

    def __init__(self, message: str, readers: list[dict]):
        super().__init__(message)
        self.readers = readers


class Superseded(StoreError):
    """The run read a checkpoint its parent has since retired
    (``superseded``): the scorer and the loader do not read its results."""


class ParentChanged(StoreError):
    """A protocol run's move to running found its parent file written again
    (round 14 item 10, ``_record_parent_sha``): the file's sha256 is not the
    one its parent training recorded for it, or not the one it had when the
    run first started, or the parent recorded the file again since then.
    set_status raises it before anything changes, and B6's driver ends the
    run failed with cause ``parent_changed`` (``end_cause_of``), as it ends
    one whose file was written again after the model's load
    (protocol.ParentChanged): one cause for one race, with one rerun rule
    (`pm plan --rerun`, which checks the file against the parent's record
    again). A file the parent records no sha256 for, a missing file and a
    superseded parent stay plain StoreErrors (cause ``refused``), so a run
    waiting for its parent's record stays planned."""


class ParentRetired(StoreError):
    """A run that read a parent's checkpoint (a protocol run, or a training
    that forked one) cannot go on: at its move to complete, its parent no
    longer records the checkpoint the run read (retired, or written again,
    during the run) or is itself superseded, and set_status ended the run
    failed instead, with the reason; or, at a fork's next link
    (TrainingHook.start), the fork is superseded, and the hook ended it
    failed."""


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
# A protocol id's last token names the set kind when it is not the protocol
# seed's own (contract.RUN_ID_SET_SUFFIXES): ``--same`` reads the trained-region
# set of that seed (B24). A grid point and a set suffix never go together: a
# tuning-grid id reads a tuning set.
_SET_SUFFIX = "|".join(re.escape(k) for k in sorted(contract.RUN_ID_SET_SUFFIXES))
TRAINING_RE = re.compile(rf"^{_TRAINING}$")
PROTOCOL_RE = re.compile(
    rf"^{_TRAINING}{_AT}--(?P<n>[1-9][0-9]*)x(?P<schedule>[1-9][0-9]*|[a-z][a-z0-9]*)"
    rf"--p(?P<pseed>{_INT})(?:--g(?P<grid>{_TOKEN})|--(?P<testset>{_SET_SUFFIX}))?$")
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
    testset: str | None = None      # a set suffix (``same``), else None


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
            grid=g.get("grid"), probe=g.get("probe"), testset=g.get("testset"))
    raise StoreError(
        f"run id {run_id!r} fits none of: {{thread}}-{{model}}-{{arm}}-s{{seed}}; "
        "{training id}@{ckpt}--{n}x{schedule}--p{seed}[--g{grid} or --same]; "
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
                protocol_seed: int, grid: str | None = None,
                testset: str | None = None) -> str:
    """A protocol run's id. ``testset`` is a set suffix
    (contract.RUN_ID_SET_SUFFIXES: ``same``, the trained-region set), which a
    grid point never comes with."""
    if grid and testset:
        raise StoreError(f"a protocol id takes a grid point (--g{grid}) or a set suffix "
                         f"(--{testset}), not both: a tuning-grid run reads a tuning set")
    rid = f"{training}@{ckpt}--{n_arenas}x{schedule}--p{protocol_seed}"
    rid += f"--g{grid}" if grid else (f"--{testset}" if testset else "")
    return validate_run_id(rid, "protocol").run_id


def set_kind_of(rid: RunId) -> str:
    """The kind of set a protocol run id reads: the kind its set suffix names
    (``--same``: ``test_same``), else the protocol seed's own (tuning from
    9001 up, else test)."""
    if rid.shape != "protocol":
        raise StoreError(f"{rid.run_id} is a {rid.shape} id, not a protocol run's")
    if rid.testset is not None:
        return contract.RUN_ID_SET_SUFFIXES[rid.testset]
    return "tune" if rid.protocol_seed >= contract.TUNE_SEED_MIN else "test"


# ---------------------------------------------------------------------------
# Hashing and atomic writes
# ---------------------------------------------------------------------------

def canonical_json(obj: Any) -> str:
    """JSON with sorted keys and no spaces: the form every hash is taken of."""
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        obj = dataclasses.asdict(obj)
    return json.dumps(obj, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, allow_nan=False)


# Config fields a trainer gained after runs were planned, each with the
# default an older config means by leaving it out (round 18 item 9): a
# dotted key, as ``flatten`` writes it, to a value that is not a mapping.
# ``config_hash`` drops a registered key whose value is its default, and
# ``config_changes`` reads an absent registered key as its default, so a
# config built by newer code (the field at its default) is the run an older
# manifest (the field absent) planned. A registered key with any other
# value hashes and compares as before. Values match by canonical JSON, so
# the type must match too: 0 is not a registered False, nor 1.0 a 1.
#
# Register a field here in the commit that adds it to TrainConfig, by its
# TrainConfig name. A registered value never changes, even if TrainConfig's
# default changes later: it is what an absent key meant when the runs
# planned before the registration were planned, and a new value would
# re-read every one of their manifests without a word, and fail the
# manifests planned since, which hold the old value. Keep the registered
# value; never edit it, and never remove a key. test_store.py pins every
# registered value in an append-only literal (REGISTERED_ADDED_FIELDS) and
# checks each key against TrainConfig (round 19 S2).
#
# A new nested block can be registered by its leaves: a block that the drop
# leaves empty goes too, so a block whose every field is registered and at
# its default reads as absent (round 19 nit 5). A block that was empty to
# begin with stays.
#
# The rule applies to every config ``config_hash`` and ``config_changes``
# see, protocol and probe configs included: the launcher hashes protocol
# configs through ``config_hash`` with no run kind, so the rule cannot be
# scoped to trainings here. A protocol or probe config's top-level keys
# include some TrainConfig names (``schedule``, say), so test_store.py
# refuses to register a key whose first part is a protocol or probe config's
# top-level key (round 19 nit 6).
ADDED_CONFIG_FIELDS: dict[str, Any] = {
    # B23: AgentConfig.grid_code_unit_var (hopfield_nav/config.py), the grid
    # arm's unit-variance scale; False is off. Listed first, out of date
    # order, so it merges beside the entries other branches append below.
    "agent.grid_code_unit_var": False,
    # B17: the meta-training's two TrainConfig fields (hopfield_nav/config.py).
    "meta_inner_config": "",
    "meta_per_weight_lr": False,
    # B11: PPOConfig.adv_center (hopfield_nav/config.py), the std-only
    # advantage switch; True is the old normalisation.
    "ppo.adv_center": True,
    # B17 round 5: the meta-training's penalty on recurrent weight growth
    # (hopfield_nav/config.py); 0.0 is off.
    "meta_whh_end_coef": 0.0,
    "meta_whh_start_coef": 0.0,
    "meta_whh_sigma_max": 0.0,
    # B17 round 6: the inner loop's labels (hopfield_nav/config.py); "oracle"
    # is every new-arena trial's, as before.
    "meta_label_mode": "oracle",
}


def _added_default(key: str) -> Any:
    """The registered default of ``key`` (ADDED_CONFIG_FIELDS); StoreError
    for a mapping, which ``flatten`` would split into other keys."""
    d = ADDED_CONFIG_FIELDS[key]
    if isinstance(d, Mapping):
        raise StoreError(f"ADDED_CONFIG_FIELDS[{key!r}] is a mapping; register its leaves")
    return d


def _without_added_defaults(config: Any) -> Any:
    """``config`` without the registered added fields (ADDED_CONFIG_FIELDS)
    that hold their default, and without a nested block that the drop left
    empty; the object itself when none is registered or it is not a
    mapping. Nested mappings on a dropped key's path are copied, so
    ``config`` is never changed."""
    if not ADDED_CONFIG_FIELDS:
        return config
    obj = dataclasses.asdict(config) if (dataclasses.is_dataclass(config)
                                         and not isinstance(config, type)) else config
    if not isinstance(obj, Mapping):
        return config
    out = dict(obj)
    for key in ADDED_CONFIG_FIELDS:
        default = _added_default(key)
        *path, leaf = key.split(".")
        nodes = [out]                    # the mappings from the top to the leaf's
        for part in path:
            if not isinstance(nodes[-1].get(part), Mapping):
                break
            nodes[-1][part] = dict(nodes[-1][part])
            nodes.append(nodes[-1][part])
        else:
            node = nodes[-1]
            if leaf in node and canonical_json(node[leaf]) == canonical_json(default):
                del node[leaf]
                # Round 19 nit 5: walk back up, dropping each block left empty.
                for parent, part in zip(reversed(nodes[:-1]), reversed(path)):
                    if parent[part]:
                        break
                    del parent[part]
    return out


def config_hash(config: Any) -> str:
    """The sha256 of ``config``'s canonical JSON, without the added fields
    that hold their registered default (ADDED_CONFIG_FIELDS)."""
    return hashlib.sha256(
        canonical_json(_without_added_defaults(config)).encode()).hexdigest()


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


def writable_warning(run_dir: Path) -> str | None:
    """A warning for a complete run whose directory or files still carry a
    write bit (``writable_paths``), or None. Round 16 item 6: a warning, not
    a refusal, in the validator's report and in `pm index`. A mode is not
    content: the validator's other checks compare what the files hold. On
    12-04 a test teardown left six complete run directories of the real
    store user-writable (their files stayed read-only); restoring them
    waits for a person, and nothing here changes a mode."""
    w = writable_paths(Path(run_dir))
    if not w:
        return None
    return (f"complete but writable ({len(w)} path(s) with a write bit: "
            f"{w[:3]}{' ...' if len(w) > 3 else ''}); a complete run is read-only, so "
            "a person restores the modes (store.make_readonly)")


def write_into_run(run: str | os.PathLike, name: str, write) -> Path:
    """Write ``name`` into a run directory, read-only or not.

    For the store's sanctioned writers into a complete run: the validator's
    verdict in the manifest, ``pm score``'s summary.json, the trainer's last
    heartbeat (state complete, ``TrainingHook.finish``) and a contract
    re-stamp (``reinstall_contract``). The directory gets its owner's write
    bit for the rename and loses it again after.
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


# Round 13 item 13: a paper training's model part says which of two kinds a
# person could mix up it trains under, and the store refuses the other
# (``_kind_id_problems``):
#   ictx-ppo-tune         ictx-gru{H}-ppo-{config}, config c00 to c10, an
#                         axis's extension c<NN>x, or cmb (B16's tuning ids,
#                         T4-ictx-gru512-ppo-c03-xi-s44)
#   ictx-ppo-train        ictx-gru{H}-ppo (B16's final ids,
#                         T4-ictx-gru512-ppo-xi-s42)
#   every other kind      no ppo token after the family
#   ictx-decode-pretrain  ends in -dpre (``_decode_parent_problems``), and no
#                         other kind's model part does (the aided fork's has no
#                         -dpre: T4-ictx-gru512-xi-aided-s43)
#   iw-transplant         ends in -ahc, and no other kind's does (the native
#                         pretraining is iw-pre)
# {H} is the GRU width, with a new lineage's suffix r<N> allowed (gru512r2).
GRU_TOKEN = r"gru[0-9]+(?:r[0-9]+)?"
PPO_TUNING_CONFIG = r"c(?:0[0-9]|10)x?|cmb"
KIND_MODEL_PARTS = {
    "ictx-ppo-tune": (rf"ictx-{GRU_TOKEN}-ppo-(?:{PPO_TUNING_CONFIG})",
                      "a tuning id's: ictx-gru{H}-ppo-{config}, the config c00 to c10, "
                      "c<NN>x or cmb"),
    "ictx-ppo-train": (rf"ictx-{GRU_TOKEN}-ppo", "a final id's: ictx-gru{H}-ppo"),
}
# The kind each of these last tokens names; only that kind's model part ends
# in it. LAST_TOKEN_REQUIRED: the kinds whose model part must end in theirs.
LAST_TOKEN_KINDS = {"dpre": "ictx-decode-pretrain", "ahc": "iw-transplant"}
LAST_TOKEN_REQUIRED = {"iw-transplant": "ahc"}


def _kind_id_problems(rid: RunId, contract_kind: str | None) -> list[str]:
    """How a paper training's id names another kind than ``contract_kind``:
    its model part (KIND_MODEL_PARTS, LAST_TOKEN_KINDS), or its seed, which
    is one of the kind's ``seeds`` when the contract names them
    (``contract.seeds_of``: ictx-ppo-tune at the tuning seed only,
    ictx-ppo-train at the final seeds); [] for any other run."""
    if rid.shape != "training" or contract_kind is None:
        return []
    seeds = contract.seeds_of(contract_kind)
    out = [] if seeds is None or rid.seed in seeds else [
        f"{rid.run_id}: an {contract_kind} training trains at seed(s) {seeds} only (the "
        f"contract's seeds for the kind), not the run id's seed {rid.seed}"]
    return out + _kind_model_problems(rid, contract_kind)


def _kind_model_problems(rid: RunId, contract_kind: str) -> list[str]:
    """``_kind_id_problems``'s model part check."""
    tokens = rid.model.split("-")[1:]
    if contract_kind in KIND_MODEL_PARTS:
        pat, what = KIND_MODEL_PARTS[contract_kind]
        if re.fullmatch(pat, rid.model):
            return []
        other = next((k for k, (q, _) in KIND_MODEL_PARTS.items()
                      if k != contract_kind and re.fullmatch(q, rid.model)), None)
        return [f"{rid.run_id}: an {contract_kind} training's model part is {what}, not "
                f"{rid.model!r}" + (f" (that is an {other} id)" if other else "")]
    if "ppo" in tokens:
        return [f"{rid.run_id}: a ppo token in the model part names a PPO kind "
                f"({', '.join(KIND_MODEL_PARTS)}), not {contract_kind}"]
    last = tokens[-1] if tokens else None
    named = LAST_TOKEN_KINDS.get(last)
    if named is not None and named != contract_kind:
        return [f"{rid.run_id}: a model part ending in -{last} names an {named} training, "
                f"and this one trains under {contract_kind}"]
    want = LAST_TOKEN_REQUIRED.get(contract_kind)
    if want is not None and last != want:
        return [f"{rid.run_id}: an {contract_kind} training's model part ends in -{want}, "
                f"not {rid.model!r}"]
    return []


def _paper_problems(rid: RunId, contract_kind: str | None) -> list[str]:
    """What a paper run (training, protocol or probe) must have: a model the
    contract knows and, for every protocol run and every training of a model
    the contract has training kinds for (iw, meta, ictx), a contract kind.
    Agent-HaSH's trainings (seed 42 ran before the contract) and probes are
    not checked against one. Smoke and regression runs are not paper runs.
    A paper training's model part must not name another kind than its own
    (``_kind_id_problems``)."""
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
    return _kind_id_problems(rid, contract_kind)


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


def checkpoint_label(name: str, thread: str | None = None) -> str | None:
    """The run-id label whose ``checkpoint_file`` is file ``name``, or None:
    ``final`` for navigate_final.pt, ``16M`` for navigate_s16M.pt, and for a
    T1 training ``u50`` for navigate_u50.pt."""
    if not (name.startswith("navigate_") and name.endswith(".pt")):
        return None
    label = name[len("navigate_"):-len(".pt")]
    label = label[1:] if label.startswith("s") else label
    return label if checkpoint_file(label, thread) == name else None


def _save_dirs(m: Mapping, config: Any = None) -> list[Path]:
    """The save_dirs a training's manifest names: its planned config's, the
    one its first link recorded (``derived``) and, if given, ``config``'s."""
    out: list[Path] = []
    for v in (_flatten(m.get("config")).get("save_dir"),
              (m.get("derived") or {}).get("save_dir"),
              _flatten(config).get("save_dir") if config is not None else None):
        if isinstance(v, str) and v.strip() and Path(v) not in out:
            out.append(Path(v))
    return out


def _training_dirs_of(d: Path, m: Mapping) -> list[Path]:
    """Where the training in run directory ``d``, with manifest ``m``, keeps
    its checkpoints: ``d`` and its save_dirs (``_save_dirs``)."""
    return [Path(d), *_save_dirs(m)]


def _training_dirs(training: str) -> list[Path]:
    """Where a store training's checkpoints may be: its run directory, and
    the save_dir its planned config names and its first link recorded."""
    d = paths.run_dir(training)
    try:
        m = read_manifest(d)
    except (OSError, ValueError, StoreError):
        return [d]
    return _training_dirs_of(d, m)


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


def _lineage_problems(rid: RunId, named: Any) -> list[str]:
    """What a named parent training must be, from the ids and the store alone:
    a paper training in the store with the id's thread, model, arm and seed,
    with a name after the family that the id's model part ends in, after its
    method. Checked at plan time and again by the validator."""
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
                f"after {fam!r}, so no run id can say that it reads this training; a "
                "training that parents method tests is named after its family "
                f"({fam}-pre, {fam}-ahc)"]
    if not _ends_in(rid, name):
        return [f"the run id's model part {rid.model!r} must end in "
                f"-{'-'.join(name)}, the name of {named}, after the method (for "
                f"example {fam}-ewc-{'-'.join(name)}), so tests from two trainings "
                "never share an id"]
    return []


def _ambiguity_problems(rid: RunId, named: str) -> list[str]:
    """At plan time: no other store training of the lineage has a name the
    id's model part also ends in (iw-pre and iw-x-pre both end iw-ewc-x-pre),
    since the id would not say which it reads. Refused loudly; name trainings
    so that no name ends another."""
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
        return [f"the run id's model part {rid.model!r} also ends in the name of "
                f"{', '.join(also)}, so it does not say which training it reads"]
    return []


def _resolve_parent(rid: RunId, cfg: Mapping) -> tuple[str | None, list[str]]:
    """At plan time: the store training a paper protocol run reads, and the
    problems with how its config names it (``_parent_problems``)."""
    out = []
    named = cfg.get(PRETRAINING_KEY)
    own = (paths.run_dir(rid.training_id) / MANIFEST).exists()
    if named is None and own:
        return rid.training_id, []
    if not (isinstance(named, str) and named.count("@") == 1):
        if named is None:
            why = (f"the store has no training {rid.training_id}, so the config names "
                   "the training the run reads, as {training id}@{label}; the store "
                   "does not guess it")
        else:
            why = "it is {training id}@{label}"
        return None, [f"config {PRETRAINING_KEY} {named!r}: {why}"]
    tid, label = named.split("@")
    if label != rid.checkpoint:
        out.append(f"config {PRETRAINING_KEY} {named} reads @{label}, but the run "
                   f"id reads @{rid.checkpoint}")
    if own:
        if tid != rid.training_id:
            return None, out + [f"config {PRETRAINING_KEY} {named}, but the store has "
                                f"the run id's own training {rid.training_id}, which "
                                "is the parent"]
        return tid, out
    problems = _lineage_problems(rid, tid) or _ambiguity_problems(rid, tid)
    return (None if problems else tid), out + problems


def _recorded_parent_problems(rid: RunId, cfg: Mapping, parent: str) -> list[str]:
    """At validate: the parent plan_run recorded is the one the config names
    (or the id's own training, when the config names none), and still meets
    ``_lineage_problems``. A training planned later that fits the id's name
    does not change a planned run's parent."""
    named = cfg.get(PRETRAINING_KEY)
    if named is None:
        if parent == rid.training_id:
            return []
        return [f"config {PRETRAINING_KEY} is missing, but the run was planned to read "
                f"{parent}"]
    if named != f"{parent}@{rid.checkpoint}":
        return [f"config {PRETRAINING_KEY} {named!r}, but the run was planned to read "
                f"{parent}@{rid.checkpoint}"]
    return [] if parent == rid.training_id else _lineage_problems(rid, parent)


def _parent_model_problems(cfg: Mapping, pm: Mapping) -> list[str]:
    """The model under test is the parent's: the protocol config's train_kind
    is the parent's contract kind, and its train_config is the parent's
    config, up to segment fields and the startup fills its first link
    recorded (``config_changes``, the rule a resumed link meets)."""
    out = []
    pkind = (pm.get("contract") or {}).get("kind")
    tk = cfg.get("train_kind")
    if tk != pkind:
        out.append(f"config train_kind {tk!r}, but the parent training {pm['run_id']} "
                   f"ran under contract kind {pkind!r}")
    tc = cfg.get("train_config")
    tc = dataclasses.asdict(tc) if dataclasses.is_dataclass(tc) else tc
    if not isinstance(tc, Mapping):
        return out + [f"config train_config is not the parent training "
                      f"{pm['run_id']}'s config"]
    changed = config_changes(pm.get("config"), tc, pm.get("derived"))
    if changed:
        out.append(f"config train_config differs from the parent training "
                   f"{pm['run_id']}'s config in {changed[:6]}"
                   + (f" and {len(changed) - 6} more" if len(changed) > 6 else ""))
    return out


STOPPED = ("failed", "killed")
# Runbook §9: a failed or killed run is resubmitted at most twice (planned
# again, or continued after pm resume); a code error is reported, not
# resubmitted, which the caller decides from the cause (``end_cause``).
# Round 13 item 2: a protocol run killed by a signal (preemption, a worker's
# time limit, a cancel) has a cap of its own, KILL_LIMIT, which only guards
# against a crash loop: preemption on ou_bcs_low is routine, and runbook §8.2
# sends a preempted run back to the queue. A protocol run's moves from failed
# count toward RESUBMIT_LIMIT and its moves from killed toward KILL_LIMIT; a
# training's moves from either count toward RESUBMIT_LIMIT together. Neither
# cap counts a superseded re-plan, nor a move out of an end whose cause is in
# UNCOUNTED_CAUSES: parent_changed (round 14 item 11, Jack's decision: the
# parent wrote its file again, which is no failure of the run) and stopped
# (round 15 item 1: a person's stop and resume are two decisions by a person,
# and the caps exist to stop automatic loops) (``_resubmissions``).
RESUBMIT_LIMIT = 2
KILL_LIMIT = 6

# Round 13 item 1: why a run ended failed or killed, recorded in the
# manifest's ``end_cause`` and the history entry's ``cause`` at every such
# move (set_status's ``cause``), and read with ``end_cause``.
#   signal          a signal ended it: SIGTERM or SIGINT that the run caught
#                   (preemption, a Slurm time limit, scancel, a worker's
#                   stop), or a SIGKILL that the process which saw it (a
#                   worker, the watchdog) records. Usually status killed.
#   raised          the run's own code raised an error (a code error), or
#                   the trainer stopped before its finish without one.
#   refused         a check refused the run after it was planned: a store or
#                   contract check, a preflight's SystemExit with its
#                   message, an error whose class declares end_cause =
#                   "refused" (lifetime_ppo.GPUMemoryError), or a
#                   protocol run's move to running refused START_REFUSALS
#                   times in a row and once more (refuse_start).
#   parent_retired  its parent retired the checkpoint it read, or is itself
#                   superseded (ParentRetired).
#   parent_changed  its parent file was written again before the protocol
#                   run's move to running (the store's check, ParentChanged:
#                   the file differs from its parent's record or from the
#                   file the run first started on) or between the model's
#                   load and that move (B6's driver, protocol.ParentChanged):
#                   a parent-side race, as parent_retired is (round 14 item
#                   10: one cause at both moments). Planning the run again
#                   counts toward no cap (round 14 item 11).
#   retired_rename  a training's start could not rename a retired file, or
#                   a file it never recorded, aside RETIRED_RENAME_REFUSALS
#                   times in a row (RetiredRenameFailed).
#   lost            its process ended without recording an end, and another
#                   process records it with no signal to name (a driver that
#                   exited without an end, a node lost, a stale heartbeat).
#   stopped         a person stopped the run with pm stop (B7 round 16,
#                   launcher.person_stop); nothing reruns or resumes it
#                   without a person. Usually status killed, as signal is
#                   (round 15 item 1). Planning it again or resuming it
#                   counts toward no cap.
END_CAUSES = ("signal", "raised", "refused", "parent_retired", "parent_changed",
              "retired_rename", "lost", "stopped")
# The end causes a move out of which counts toward neither cap: the run
# planned again (or a training resumed) after one is marked in its history
# entry with the cause's name, which _resubmissions skips.
UNCOUNTED_CAUSES = ("parent_changed", "stopped")


def end_cause(m: Mapping | str | os.PathLike) -> str | None:
    """Why run ``m`` (a manifest, a run id or a run directory) ended: one of
    END_CAUSES while it is failed or killed, else None. A manifest written
    before round 13 has no ``end_cause`` and reads as None."""
    if not isinstance(m, Mapping):
        m = read_manifest(run_path(m))
    if m.get("status") not in STOPPED:
        return None
    cause = m.get("end_cause")
    return cause if cause in END_CAUSES else None


def end_cause_of(exc: BaseException | None, status: str = "failed") -> str:
    """The END_CAUSES entry for an end that ``exc`` caused (None: no error,
    so ``signal`` for killed and ``raised`` for failed). KeyboardInterrupt
    is ``signal``; ParentRetired ``parent_retired``; ParentChanged
    ``parent_changed``; RetiredRenameFailed
    ``retired_rename``; any other StoreError, a ContractError, and a
    SystemExit with a nonzero code or a message (a preflight's refusal)
    ``refused``; SystemExit 0 or None before the run finished, and any
    other error, ``raised``. An error whose class declares its cause, a
    class attribute ``end_cause`` naming one of END_CAUSES, gets that cause
    (round 14 item 13: B16's lifetime_ppo.GPUMemoryError, a preflight
    refusal raised before the store claim, declares ``refused``; the store
    imports nothing of hopfield_nav for it). A caller with errors of its
    own (the protocol driver's ProtocolError) maps those first."""
    if exc is None:
        return "signal" if status == "killed" else "raised"
    if isinstance(exc, KeyboardInterrupt):
        return "signal"
    declared = getattr(type(exc), "end_cause", None)
    if isinstance(declared, str) and declared in END_CAUSES:
        return declared
    if isinstance(exc, ParentRetired):
        return "parent_retired"
    if isinstance(exc, ParentChanged):
        return "parent_changed"
    if isinstance(exc, RetiredRenameFailed):
        return "retired_rename"
    if isinstance(exc, (StoreError, contract.ContractError)):
        return "refused"
    if isinstance(exc, SystemExit):
        return "raised" if exc.code in (0, None) else "refused"
    return "raised"


def _cause_problem(rid: str, status: str, cause: Any) -> str | None:
    if status in STOPPED and cause not in END_CAUSES:
        return (f"{rid}: {status} needs a cause, one of {list(END_CAUSES)} "
                f"(store.END_CAUSES), not {cause!r}")
    if status not in STOPPED and cause is not None:
        return f"{rid}: a cause ({cause!r}) goes with failed or killed, not {status}"
    return None


def _cap(m: Mapping) -> tuple[str, int, tuple[str, ...]]:
    """The cap a resubmission of stopped run ``m`` counts toward: its name,
    its limit and the statuses whose moves count. A protocol run killed by
    a signal: KILL_LIMIT, its moves from killed. A failed protocol run:
    RESUBMIT_LIMIT, its moves from failed. Any other run (a training, a
    probe): RESUBMIT_LIMIT, its moves from failed and killed together.
    Superseded re-plans, and re-plans or resumes after an end whose cause
    is in UNCOUNTED_CAUSES (parent_changed, stopped), count toward neither
    (``_resubmissions``), and the latter are not checked against a cap at
    all (``_uncounted_end``)."""
    if shape_of(m) == "protocol":
        if m.get("status") == "killed":
            return "KILL_LIMIT", KILL_LIMIT, ("killed",)
        return "RESUBMIT_LIMIT", RESUBMIT_LIMIT, ("failed",)
    return "RESUBMIT_LIMIT", RESUBMIT_LIMIT, STOPPED


def _resubmissions(m: Mapping, froms: tuple[str, ...] = STOPPED) -> list[Mapping]:
    """The history entries that resubmitted the run after it stopped: a move
    from one of ``froms`` (failed or killed) to planned (planned again) or to
    running (continued after pm resume). A superseded run planned again (its
    entry has ``superseded``) is not one: its parent retired the file it
    read, which is no failure of the run. Nor is a move out of an end whose
    cause is in UNCOUNTED_CAUSES: a re-plan after a parent_changed end
    (round 14 item 11), or a re-plan or resume after a person's stop (round
    15 item 1). Its entry carries the cause's name (``parent_changed``,
    ``stopped``), so a note entry between the end and the move changes
    nothing."""
    h = m.get("history") or []
    return [b for a, b in zip(h, h[1:])
            if a.get("status") in froms and b.get("status") in ("planned", "running")
            and not b.get("superseded") and not any(b.get(c) for c in UNCOUNTED_CAUSES)]


# Why a move out of each uncounted end is no resubmission (the history
# entry's note and the --beyond-limit refusal).
_UNCOUNTED_WHY = {
    "parent_changed": "its parent file was written again",
    "stopped": "a person stopped it with pm stop",
}


def _uncounted_note(cause: str) -> str:
    rnd = {"parent_changed": "round 14 item 11", "stopped": "round 15 item 1"}[cause]
    return (f"it ended because {_UNCOUNTED_WHY[cause]} (cause {cause}); not a resubmission "
            f"({rnd}), so it counts toward no cap")


# Round 16 item 1 (the round 15 review's S4): a backstop on parent_changed
# re-plans, which count toward neither cap. One rewrite of a parent's file
# ends a protocol run parent_changed once, and the re-plan takes the sha256
# the parent records now (``_refresh_config_sha``, round 15), so the next
# start reads the new file. Two more cover a parent that writes the file
# again while the run waits (a continuation that dies between its write and
# its record, then the one after it). A fourth parent_changed end in a row
# means something loops, and each lap loads the model again (minutes for
# Agent-HaSH's scaffold): the store then plans the run again only on a
# person's `--beyond-limit`, logged.
PARENT_CHANGED_LIMIT = 3


def parent_changed_streak(m: Mapping) -> int:
    """How many of run ``m``'s ends in a row, counting back from its last,
    have cause parent_changed: back to an end with any other cause (an end
    from before round 13, which has none, included), a superseded re-plan
    (a new attempt of the parent), or a person's re-plan beyond
    PARENT_CHANGED_LIMIT, whichever comes first. Note entries
    (NOTE_ENTRIES) are passed over. A person's stop is an end with another
    cause (``stopped``), so it ends the count as well: three parent_changed
    ends, a stop, then one more parent_changed end give 1. That is
    intended (round 17 N2): the stop and the re-plan or resume after it are
    a person's logged actions, as a --beyond-limit re-plan is."""
    n = 0
    for e in reversed(m.get("history") or []):
        if any(e.get(k) for k in NOTE_ENTRIES):
            continue
        over = e.get("beyond_limit")
        if e.get("superseded") or (isinstance(over, Mapping)
                                   and over.get("cap") == "PARENT_CHANGED_LIMIT"):
            break
        if e.get("status") in STOPPED:
            if e.get("cause") != "parent_changed":
                break
            n += 1
    return n


def _parent_changed_cap_note(m: Mapping, n: int) -> str:
    rid = m["run_id"]
    return (f"this is its parent_changed end number {n} in a row (cause parent_changed: "
            f"{_UNCOUNTED_WHY['parent_changed']}), and the store plans a run again "
            f"automatically after at most {PARENT_CHANGED_LIMIT} such ends in a row "
            "(PARENT_CHANGED_LIMIT), so something may loop: a person who has read the "
            f"history decides, logged (`pm plan --rerun {rid} --reason TEXT "
            "--beyond-limit`, store.plan_run(..., beyond_limit=True))")


def _uncounted_end(m: Mapping, beyond_limit: bool) -> str | None:
    """The cause, when moving stopped run ``m`` out of its end (planned
    again, or a training resumed) answers an end in UNCOUNTED_CAUSES: a
    parent_changed end (round 14 item 11, Jack's decision: its parent wrote
    the file again, which is no failure of the run) or a person's stop
    (round 15 item 1). Such a move counts toward neither cap (its entry is
    marked with the cause's name). A person's stop is checked against no
    cap, and ``beyond_limit`` is refused for it. A parent_changed end is
    checked against its own backstop (round 16 item 1): past
    PARENT_CHANGED_LIMIT such ends in a row (``parent_changed_streak``) the
    move needs ``beyond_limit`` (StoreError without it, naming the cause and
    the limit), and below it ``beyond_limit`` is refused. None for any other
    end."""
    cause = end_cause(m)
    if cause not in UNCOUNTED_CAUSES:
        return None
    if cause == "parent_changed":
        n = parent_changed_streak(m)
        if n > PARENT_CHANGED_LIMIT:
            if not beyond_limit:
                raise StoreError(f"{m['run_id']} is not planned again: "
                                 + _parent_changed_cap_note(m, n))
            return cause
        if beyond_limit:
            raise StoreError(f"{m['run_id']} ended with cause parent_changed "
                             f"({_UNCOUNTED_WHY[cause]}), its end number {n} in a row, "
                             f"within PARENT_CHANGED_LIMIT ({PARENT_CHANGED_LIMIT}); "
                             "running it again counts toward no cap, so --beyond-limit "
                             "does not apply")
        return cause
    if beyond_limit:
        raise StoreError(f"{m['run_id']} ended with cause {cause} ({_UNCOUNTED_WHY[cause]}); "
                         "running it again counts toward no cap, so --beyond-limit does not "
                         "apply")
    return cause


def _parent_changed_override(m: Mapping, cause: str | None,
                             beyond_limit: bool) -> dict | None:
    """The override record of a person's re-plan past PARENT_CHANGED_LIMIT
    (``_uncounted_end`` let it through with ``beyond_limit``), else None."""
    if cause != "parent_changed" or not beyond_limit:
        return None
    return {"by": _who(), "job": os.environ.get("SLURM_JOB_ID") or None,
            "ends": parent_changed_streak(m), "limit": PARENT_CHANGED_LIMIT,
            "cap": "PARENT_CHANGED_LIMIT"}


def _resubmit_problem(m: Mapping) -> str | None:
    """Why the stopped run ``m`` may not be resubmitted again without a
    human's override (``beyond_limit``), or None."""
    name, limit, froms = _cap(m)
    done = _resubmissions(m, froms)
    if len(done) < limit:
        return None
    seen = "; ".join(f"{e.get('time')}: {str(e.get('reason'))[:200]}" for e in done)
    rid = m["run_id"]
    after = ("after it was killed" if froms == ("killed",) else
             "after it failed" if froms == ("failed",) else "after it stopped")
    resume = ("" if shape_of(m) != "training" else
              f" or `pm resume {rid} --reason TEXT --beyond-limit` "
              "(store.mark_resume(..., beyond_limit=True))")
    return (f"{rid} was resubmitted {len(done)} times {after} ({seen}); {name} allows "
            f"at most {limit}, so this {m.get('status')} is reported, not resubmitted "
            "(superseded re-plans, and moves out of a parent_changed or stopped end, "
            "are not counted). A "
            "person who has read the report may go beyond the limit, logged: `pm plan "
            f"--rerun {rid} --reason TEXT --beyond-limit` (store.plan_run(..., "
            f"beyond_limit=True)){resume}; the watchdog never does")


def _override(m: Mapping, beyond_limit: bool) -> dict | None:
    """Check a resubmission of stopped run ``m`` against its cap (``_cap``:
    KILL_LIMIT for a killed protocol run, RESUBMIT_LIMIT otherwise). Returns
    the override record to log when a person goes beyond it, None when the
    limit is not reached; StoreError when it is reached without
    ``beyond_limit``, or ``beyond_limit`` is given below it."""
    name, limit, froms = _cap(m)
    busy = _resubmit_problem(m)
    if busy and not beyond_limit:
        raise StoreError(busy)
    if beyond_limit and not busy:
        raise StoreError(f"{m['run_id']} was resubmitted {len(_resubmissions(m, froms))} "
                         f"times, under its {name} of {limit}; --beyond-limit is only for "
                         "a run at the limit")
    if not busy:
        return None
    return {"by": _who(), "job": os.environ.get("SLURM_JOB_ID") or None,
            "resubmission": len(_resubmissions(m, froms)) + 1, "limit": limit,
            "cap": name}


def _who() -> str:
    import getpass
    return f"{getpass.getuser()}@{socket.gethostname()}"


def _dirty_problem(rid: RunId, code: Mapping | None) -> str | None:
    """A paper run's code is a clean tree: a recorded sha whose ``dirty`` is
    not False does not say which code ran. Smoke and regression runs may run
    a dirty tree."""
    code = code or {}
    if rid.kind in NONPAPER_KINDS or not code.get("sha") or code.get("dirty") is False:
        return None
    return (f"{rid.run_id} is a paper run, so its code must be a clean tree (dirty "
            f"False), not dirty {code.get('dirty')!r}: the sha {code.get('sha')} of a "
            "dirty or unknown tree does not say which code ran; launch from a snapshot "
            "(scripts/snapshot_code.sh)")


def _parent_problems(rid: RunId, cfg: Mapping, m: Mapping, planning: bool = False,
                     resolved: dict | None = None) -> list[str]:
    """A paper protocol run reads one checkpoint of one store training, its
    parent. The config names it in ``pretraining``, as the tranche file does
    (runbook §11): ``{training id}@{label}``, the label being the run id's.

    At plan time (``_resolve_parent``): when the store has a training under
    the id's training part, that training is the parent, and ``pretraining``
    may be left out. Otherwise ``pretraining`` is required: an iw test reads
    the native pretraining (``T2-iw-pre-noxi-s42``) or the controller
    transplanted from Agent-HaSH's (``T2-iw-ahc-noxi-s42``), and the store
    does not guess which, even when only one exists. A named parent meets
    ``_lineage_problems`` (``T2-iw-ewc-pre-noxi-s42@final`` reads
    ``T2-iw-pre-noxi-s42@final``, ``T2-iw-ewc-ahc-noxi-s42@final`` reads
    ``T2-iw-ahc-noxi-s42@final``) and ``_ambiguity_problems``. plan_run
    records the parent (``resolved``; the manifest's ``parent``), and the
    validator reads the recorded one (``_recorded_parent_problems``).

    Always: ``parent_checkpoint`` is an absolute path to the file of the id's
    label (``checkpoint_file``), directly in the parent's run directory or
    save_dir (``_training_dirs``); the config's train_kind and train_config
    are the parent's (``_parent_model_problems``); and the parent is not
    failed or killed. At plan time the file exists, and ``@final`` reads a
    complete parent (a step-target or u<N> checkpoint may be read while its
    training still runs). A new protocol manifest does not plan on a planned
    parent, whose next start may write the file again; planning an existing
    one again does (B6's driver plans a queued run again before it starts
    it), and its move to running checks the file against the parent's record
    then (``_record_parent_sha``). ``parent_checkpoint`` is judged by the file it
    resolves to (symlinks followed): its name, its directory and its sha256.
    That file is the one the parent recorded (``recorded_checkpoint``: a
    registered training's checkpoint_sha256, a store training's
    ``record_checkpoint``), with the sha256 recorded; a file the parent never
    recorded is not read, whatever the parent's status. The move to running
    records the file's sha256 (``set_status``); the validator checks the file
    still has it and that it is the parent's recorded one. A superseded run
    (``superseded``: its parent retired the file it read) is checked against
    the retired file instead, which must still have the sha256 where it was
    renamed aside. A protocol run does not plan on a superseded training (a
    fork whose parent retired the file it forked), and one that read it is
    superseded too, checked against the training's file where it still is.
    """
    out = []
    want = checkpoint_file(rid.checkpoint, rid.thread)
    if want is None:
        out.append(f"checkpoint label @{rid.checkpoint} is neither final nor a step "
                   "target as B13 labels it (16M, 500K)"
                   + (", nor u<N>" if rid.thread in UPDATE_LABEL_THREADS else ""))
    recorded = m.get("parent")
    # plan_run on an existing manifest passes its recorded parent.
    new = planning and not isinstance(recorded, str)
    if isinstance(recorded, str):
        # The validator, and plan_run on an existing manifest (planned again):
        # the recorded parent, never a fresh resolution.
        parent = recorded
        problems = _recorded_parent_problems(rid, cfg, parent)
        out += problems
        if problems:
            parent = None
    elif planning:
        parent, problems = _resolve_parent(rid, cfg)
        out += problems
    else:
        return out + ["the manifest records no parent training (plan_run records it)"]
    if resolved is not None:
        resolved["parent"] = parent
    ckpt = m.get("parent_checkpoint")
    if not (isinstance(ckpt, (str, os.PathLike)) and str(ckpt).strip()):
        return out + [f"parent_checkpoint {ckpt!r}: a paper protocol run names the "
                      "checkpoint it reads"]
    p = Path(ckpt)
    if not p.is_absolute():
        return out + [f"parent_checkpoint {p} is not an absolute path"]
    # The real file, symlinks resolved: its own name and directory.
    real = Path(os.path.realpath(p))
    if want is not None and (p.name != want or real.name != want):
        out.append(f"parent_checkpoint {p}"
                   + (f" (the file {real})" if real != p else "")
                   + f" is not {want}, the file of the run id's @{rid.checkpoint}")
    if parent is None:
        return out
    if not any(_same_path(real.parent, d) for d in _training_dirs(parent)):
        out.append(f"parent_checkpoint {p}"
                   + (f" (the file {real})" if real != p else "")
                   + f" is not in the run directory or save_dir of the parent "
                   f"training {parent}")
    try:
        pm = read_manifest(parent)
    except (StoreError, OSError, ValueError) as exc:
        return out + [f"the parent training {parent}'s manifest cannot be read ({exc})"]
    out += _parent_model_problems(cfg, pm)
    status = pm.get("status")
    if status in STOPPED:
        out.append(f"the parent training {parent} is {status} "
                   f"({str(pm.get('reason'))[:200]}); its checkpoints are not tested")
    if planning:
        if rid.checkpoint == "final" and status != "complete":
            out.append(f"@final reads a complete training, and {parent} is {status}")
        elif status == "planned" and new:
            # Its next start, from update 0 or from a resume point before the
            # file, may write the file again: plan once it runs again. A run
            # planned before (queued, and planned again by B6's driver before
            # it starts) is checked at its move to running instead.
            out.append(f"the parent training {parent} is planned; a protocol run plans on "
                       "a checkpoint of a running or complete training, since a planned "
                       "one's next start may write the file again")
        if not p.is_file():
            note = (_retired_note(pm, real.name)
                    if recorded_checkpoint(pm, real.name) is None else "")
            return out + ([f"the parent training {parent} recorded no sha256 for "
                           f"{real.name}{note}"] if note else []) + [
                f"parent_checkpoint {p} does not exist"]
    if planning:
        psup = superseded(pm)
        if psup is not None:
            out.append(f"the parent training {parent} is superseded ({psup['reason']}); "
                       "its checkpoints are not tested")
    sup = None if planning else superseded(m, pm)
    if sup is not None:
        return out + _kept_file_problems(sup, parent)
    got = contract._cached_sha256(str(real))
    # The training's side: the sha256 it recorded when it wrote the file (a
    # registered training's, at registration).
    rec = recorded_checkpoint(pm, real.name)
    if rec is None:
        out.append(f"the parent training {parent} recorded no sha256 for {real.name}"
                   f"{_retired_note(pm, real.name)}; a checkpoint is read once its "
                   "training recorded it (TrainingHook.record_checkpoint, or "
                   "registration)")
    else:
        if not _same_path(rec[0], real):
            out.append(f"parent_checkpoint {p} is not the file {parent} recorded, {rec[0]}")
        if got is not None and got != rec[1]:
            out.append(f"parent_checkpoint {p} has sha256 {got}, not {rec[1]}, which its "
                       f"training {parent} recorded")
    if planning:
        return out
    sha = m.get("parent_checkpoint_sha256")
    if sha is None:
        if m.get("status") in ("running", "complete"):
            out.append("the manifest records no parent_checkpoint_sha256, which the "
                       "move to running records")
        return out
    if got != sha:
        out.append(f"parent_checkpoint {p} "
                   + ("no longer exists" if got is None else
                      f"has sha256 {got}, not {sha}, which it had when the run started"))
    if rec is not None and sha != rec[1]:
        out.append(f"parent_checkpoint_sha256 {sha} is not {rec[1]}, the sha256 the "
                   f"parent training {parent} recorded for {real.name}")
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


def _kept_file_problems(sup: Mapping, parent: str) -> list[str]:
    """A superseded run (``superseded``) is checked against the file it read
    as it is kept now, whatever its parent records: the retired file renamed
    aside, or, for a run whose parent is itself superseded (``via``), the
    parent's file where it still is. It must still have the sha256 the run
    read."""
    where = sup["retired_path"]
    if where is None:
        return [f"the file it read, {sup['name']} (sha256 {sup['sha256']}), was not "
                f"kept when {parent} retired it: {sup['retired_path_note']}"]
    kept = contract._cached_sha256(str(where))
    if kept == sup["sha256"]:
        return []
    return [f"the {'file' if sup.get('via') else 'retired file'} it read, {where}, "
            + ("no longer exists" if kept is None else
               f"has sha256 {kept}, not {sup['sha256']}")]


def _id_problems(rid: RunId, m: Mapping, planning: bool = False,
                 resolved: dict | None = None, decode_parent: bool = True) -> list[str]:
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
    the config's final and "the set is a test set" agree (a trained-region
    set is a test set); an id with a grid point (--g) reads a tuning set with
    final False; an id ending --same reads a trained-region set (test_same)
    and no other id does (``set_kind_of``); and it reads the file of
    its id's checkpoint label in its parent training, which its id or its
    config's ``pretraining`` names (``_parent_problems``; ``planning`` at
    plan_run, which receives the parent in ``resolved``); an in-weights id's
    method and grid point are the run's (``_iw_method_problems``). A training that
    forks a pretraining meets ``_decode_parent_problems`` too, unless
    ``decode_parent`` is False (the validator runs it among the contract's
    checks, ``_contract_problems``). Smoke, regression and probe runs are
    not checked.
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
        return out + (_decode_parent_problems(rid, cfg, m, planning) if decode_parent
                      else [])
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
    out += _parent_problems(rid, cfg, m, planning=planning, resolved=resolved)
    out += _iw_method_problems(rid, cfg, m)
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
    # The id names the set's kind (B24): a set suffix (--same) reads the
    # kind it names, and an id without one never reads a trained-region set,
    # so held-out and trained-region runs never share an id.
    want_kind = set_kind_of(rid)
    if entry.get("kind") == "test_same" or rid.testset is not None:
        if entry.get("kind") != want_kind:
            out.append(f"the set {entry['file']} is a {entry.get('kind')} set, but the run "
                       f"id reads a {want_kind} set"
                       + (f" (it ends --{rid.testset})" if rid.testset else
                          " (only an id ending --same reads a trained-region set)"))
    is_test = entry.get("kind") in contract.FINAL_SET_KINDS
    if is_test != bool(m.get("final")):
        out.append(f"the set {entry['file']} is a {entry.get('kind')} set, but the "
                   f"manifest's final is {m.get('final')!r}")
    if rid.grid is not None and (is_test or m.get("final") or final is not False):
        out.append(f"a tuning-grid id (--g{rid.grid}) reads a tuning set with final "
                   f"False, not {entry['file']} with final {m.get('final')!r}")
    return out


#: The model family whose protocol ids name a method (B11's in-weights
#: adapter): ``iw-<method>-<parent name>``.
METHOD_FAMILY = "iw"


def _label_mode_problems(token: str, lc: Mapping) -> list[str]:
    """B25: a label-mode token at the end of a protocol id's method token
    (``er-af``, ``naive-sil``) is the config's ``learner_config.label_mode``;
    no such token, no ``label_mode`` (the oracle default)."""
    _, mode = contract.split_label_mode(token)
    have = lc.get("label_mode", "oracle")
    if have != mode:
        return [f"config learner_config.label_mode {have!r}, but the run id's method "
                f"{token!r} names label mode {mode!r}"]
    return []


def _iw_method_problems(rid: RunId, cfg: Mapping, m: Mapping) -> list[str]:
    """An in-weights protocol id names its method and, for a tuning id, its
    grid point; the run must record the same ones (round 15 item 6c). The
    method token is the id's model part between the family and the name of
    the parent training (``T2-iw-ppo-ewc-pre-noxi-s42@final`` reading
    ``T2-iw-pre-noxi-s42`` is ``ppo-ewc``). The manifest's ``method`` and
    the config's ``method`` (the adapter's ``config_keys``) are that token,
    and so is ``learner_config.method_token`` when the config holds one;
    the config's ``learner`` is ``ppo`` exactly when the token starts with
    ``ppo-``. A token that ends in a label-mode token (B25: ``er-af``,
    ``er-sil``; ``contract.LABEL_MODE_TOKENS``) records that mode as
    ``learner_config.label_mode``, and any other token records none (the
    oracle default). A tuning id's ``--gNN`` is the config's ``grid_point`` (and
    ``learner_config.grid_point``), the configuration's 0-based index in
    its grid file. A final id names its configuration by ``--grid-config``,
    so its grid point is not checked against the id. A parent the id does
    not end in, or no named parent, is ``_parent_problems``' to report.
    A meta-protocol id (B25) gets only the label-mode check: its method
    token's mode is the config's ``learner_config.label_mode``."""
    family = model_family(rid.model)
    if family not in (METHOD_FAMILY, "meta"):
        return []
    named = m.get("parent") if isinstance(m.get("parent"), str) else cfg.get(PRETRAINING_KEY)
    if not isinstance(named, str):
        return []
    try:
        name = _name_after_family(parse_run_id(named.split("@", 1)[0]).model)
    except StoreError:
        return []
    if not _ends_in(rid, name):
        return []
    token = "-".join(_name_after_family(rid.model)[:-len(name)])
    out = []
    lc = cfg.get("learner_config")
    lc = lc if isinstance(lc, Mapping) else {}
    if family != METHOD_FAMILY:
        return _label_mode_problems(token, lc)
    for what, v in (("the manifest's method", m.get("method", "missing")),
                    ("config method", cfg.get("method", "missing")),
                    *((("config learner_config.method_token", lc["method_token"]),)
                      if "method_token" in lc else ())):
        if v != token:
            out.append(f"{what} {v!r}, but the run id's method is {token!r}")
    learner = cfg.get("learner", "missing")
    if (learner == "ppo") != token.startswith("ppo-"):
        out.append(f"config learner {learner!r}, but the run id's method {token!r} is "
                   + ("a PPO learner's" if token.startswith("ppo-") else "a cloning method's"))
    out += _label_mode_problems(token, lc)
    if rid.grid is not None:
        # The adapter's grid points are two digits; any other token matches
        # no index.
        want = int(rid.grid) if rid.grid.isdigit() else None
        for what, v in (("config grid_point", cfg.get("grid_point", "missing")),
                        *((("config learner_config.grid_point", lc["grid_point"]),)
                          if "grid_point" in lc else ())):
            if want is None or not _int_is(v, want):
                out.append(f"{what} {v!r}, but the run id's grid point is --g{rid.grid}")
    return out


def decode_parent_id(rid: RunId, kind_spec: Mapping) -> str:
    """The pretraining a training of a kind with a ``pretraining`` entry
    forks: ``{thread}-{model}-{model_suffix}-{arm}-s{seed}``, the seed being
    the pretraining kind's (``T4-ictx-gru512-xi-aided-s43`` forks
    ``T4-ictx-gru512-dpre-xi-aided-s42``)."""
    pre = kind_spec["pretraining"]
    pspec = contract.load()["kinds"][pre["kind"]]
    return f"{rid.thread}-{rid.model}-{pre['model_suffix']}-{rid.arm}-s{pspec['seed']}"


def _fork_file(m: Mapping) -> tuple[str, str, Any] | None:
    """(parent training, file, sha256) that paper training ``m`` forks, as
    its config names them, or None: a training of a contract kind with a
    ``pretraining`` entry (the aided lifetimes) names the file in the
    entry's ``config_key`` and its sha256 in ``sha256_key``, and its parent
    is ``decode_parent_id``. That entry is how the store knows a training
    forks a store training's file; a kind that forks another needs one."""
    if m.get("kind") != "training":
        return None
    ckind = (m.get("contract") or {}).get("kind")
    spec = contract.load()["kinds"].get(ckind) if ckind else None
    if not spec or "pretraining" not in spec:
        return None
    pre = spec["pretraining"]
    cfg = m.get("config")
    cfg = dataclasses.asdict(cfg) if dataclasses.is_dataclass(cfg) else cfg
    path = cfg.get(pre["config_key"]) if isinstance(cfg, Mapping) else None
    if not (isinstance(path, str) and os.path.isabs(path)):
        return None
    return (decode_parent_id(parse_run_id(m["run_id"]), spec), path,
            cfg.get(pre["sha256_key"]))


def _decode_record_problems(m: Mapping, spec: Mapping) -> list[str]:
    """A decode pretraining's record (B15's decode_pretrain.json in its
    save_dir) shows the recipe the contract names: the values check() reads
    from the config and those it cannot (the gradient clip), and the view
    columns zeroed."""
    rec = spec.get("record")
    if not rec:
        return []
    found = [sd / rec["file"] for sd in _save_dirs(m) if (sd / rec["file"]).is_file()]
    if not found:
        return [f"{m['run_id']} has no {rec['file']} in its save_dir; the decode "
                "pretraining writes its record there"]
    try:
        got = json.loads(found[0].read_text())
    except (OSError, ValueError) as exc:
        return [f"{found[0]} cannot be read ({exc})"]
    out = [f"{found[0]}: {k} is {got.get(k)!r}, not {want!r}"
           for k, want in rec["values"].items() if not _same_value(want, got.get(k))]
    cols = got.get(rec["views_zeroed_key"])
    if not (isinstance(cols, list) and len(cols) == 2):
        out.append(f"{found[0]}: {rec['views_zeroed_key']} is {cols!r}; the view input "
                   "columns are zeroed when the pretraining ends")
    return out


def _same_value(want: Any, got: Any) -> bool:
    if isinstance(want, bool) or isinstance(got, bool):
        return want is got
    if isinstance(want, (int, float)) and isinstance(got, (int, float)):
        return float(want) == float(got)
    return want == got


def _decode_parent_problems(rid: RunId, cfg: Mapping, m: Mapping,
                            planning: bool = False) -> list[str]:
    """A paper training whose contract kind has a ``pretraining`` entry (the
    aided lifetimes) forks the complete store training ``decode_parent_id``,
    of the entry's kind and meeting its recipe record: its config's
    ``config_key`` is that training's recorded navigate_final.pt (symlinks
    resolved) and ``sha256_key`` the sha256 it recorded, which the file still
    has. The id's seed is one the pretraining serves. A pretraining's own
    model ends in the ``model_suffix`` the trainings it serves look for. A
    fork does not plan on a superseded parent. A superseded fork
    (``superseded``: its parent retired the file it read) is checked against
    the kept file instead, as a superseded protocol run is."""
    ckind = (m.get("contract") or {}).get("kind")
    kinds = contract.load()["kinds"]
    spec = kinds.get(ckind) if ckind else None
    if spec and "serves_seeds" in spec:
        sufs = sorted({k["pretraining"]["model_suffix"] for k in kinds.values()
                       if (k.get("pretraining") or {}).get("kind") == ckind})
        if sufs and not any(rid.model.endswith(f"-{x}") for x in sufs):
            return [f"a {ckind} training's model part ends in -{sufs[0]}, not "
                    f"{rid.model!r}: the trainings it serves find it by that name"]
        return []
    if not spec or "pretraining" not in spec:
        return []
    pre = spec["pretraining"]
    pspec = kinds[pre["kind"]]
    parent = decode_parent_id(rid, spec)
    out = []
    if rid.seed not in pspec["serves_seeds"]:
        out.append(f"the decode pretraining serves seeds {pspec['serves_seeds']}, not the "
                   f"run id's seed {rid.seed}")
    try:
        pm = read_manifest(parent)
    except (StoreError, OSError, ValueError):
        return out + [f"{ckind} forks the store training {parent}, which does not exist"]
    sup = None if planning else superseded(m, pm)
    if sup is not None:
        return out + _kept_file_problems(sup, parent)
    psup = superseded(pm)
    if planning and psup is not None:
        out.append(f"the decode pretraining {parent} is superseded ({psup['reason']}); a "
                   "fork does not plan on it")
    pkind = (pm.get("contract") or {}).get("kind")
    if pkind != pre["kind"]:
        out.append(f"{parent} ran under contract kind {pkind!r}, not {pre['kind']!r}")
    if pm.get("status") != "complete":
        out.append(f"the decode pretraining {parent} is {pm.get('status')}; a fork reads "
                   "a complete one")
    else:
        out += [f"the decode pretraining {parent}: {x}"
                for x in _decode_record_problems(pm, pspec)]
    rec = recorded_checkpoint(pm, pre["file"])
    if rec is None:
        return out + [f"the decode pretraining {parent} recorded no sha256 for "
                      f"{pre['file']}"]
    path, sha = cfg.get(pre["config_key"]), cfg.get(pre["sha256_key"])
    if not (isinstance(path, str) and _same_path(os.path.realpath(path), rec[0])):
        out.append(f"config {pre['config_key']} {path!r} is not {rec[0]}, the "
                   f"{pre['file']} that {parent} recorded")
    if sha != rec[1]:
        out.append(f"config {pre['sha256_key']} {sha!r} is not {rec[1]}, the sha256 "
                   f"{parent} recorded for {pre['file']}")
    got = contract._cached_sha256(str(rec[0]))
    if got != rec[1]:
        out.append(f"{rec[0]} " + ("no longer exists" if got is None else
                                   f"has sha256 {got}, not {rec[1]}, which {parent} "
                                   "recorded"))
    return out


def plan_run(run_id: str, kind: str, fields: Mapping, reason: str | None = None,
             fresh: bool = False, beyond_limit: bool = False,
             supersede_dependents: bool = False) -> dict:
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
    (``_id_problems``; a paper protocol run's parent and ``parent_checkpoint``
    included, and the manifest's ``parent`` records the parent training), a
    training's config names its save_dir (``_save_dir_problems``), and a
    smoke or regression protocol run with a contract kind names its config's
    registered test set.

    Refuses an id that exists as complete (unless superseded, below), or
    exists with a different config hash. Planning a planned run again is a
    no-op; planning a failed or killed run again (a rerun after an
    infrastructure failure, ``pm plan --rerun RUN --reason TEXT``) needs the
    caller's ``reason``, sets it back to planned and logs that in its
    history; a run already at its cap (``_cap``: KILL_LIMIT resubmissions
    after a protocol run was killed, else RESUBMIT_LIMIT) is refused
    (runbook §9) unless a person passes ``beyond_limit``
    (`--beyond-limit`, logged with who and when), and so is a running run.
    A run that ended with a cause in UNCOUNTED_CAUSES (parent_changed, round
    14 item 11; stopped, round 15 item 1) is planned again whatever its
    count, and ``beyond_limit`` is refused for it.
    ``beyond_limit`` and ``supersede_dependents`` on a run never planned are
    refused. Planned again, a training with no resume point retires its
    recorded checkpoints, and a protocol run forgets the sha256 its last
    attempt read (``set_status``). A paper run's ``code`` must be a clean
    tree (``dirty`` False). The code of a run planned before its snapshot
    existed goes in later through ``record_code``.

    A superseded protocol run (``superseded``: complete, failed or killed, it
    read a checkpoint its parent has since retired) is planned again on the
    parent's new attempt with a reason, complete or not: its files go into
    ``superseded.<UTC time>/`` in its run directory, logged, and the
    resubmission counts toward neither cap. The parent must
    record the file anew first, as for any plan.

    ``fresh`` (`pm plan --rerun RUN --fresh`), for a training planned again or
    still planned after a rerun, with a reason: its rerun starts from update
    0. Each save_dir's resume/ is renamed aside, never deleted
    (``set_aside_resume``), and the history records the rename and why, so a
    start without --continue_from is no longer ResumeRequired. It holds the
    run's start claim from the move to planned to the end of the set-aside
    (``_start_claim``), so a link that starts meanwhile is RunBusy.

    A fresh plan and a re-plan with no resume point retire every recorded
    checkpoint (renamed aside, ``_set_aside_retired``). When protocol runs
    read any of them (``readers_of``), plan_run lists them and refuses
    (DependentsExist) unless the person passes ``supersede_dependents``
    (`--supersede-dependents`), which supersedes them and is logged with who
    and when; nothing changes before that check. The flag is refused where
    nothing it would retire was read.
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
    if fresh:
        if rid.shape != "training":
            raise StoreError(f"{run_id}: fresh starts a training over from update 0; "
                             f"this is a {rid.shape} run")
        if not (paths.run_dir(run_id) / MANIFEST).exists():
            raise StoreError(f"{run_id}: fresh plans a run that ran again from update 0; "
                             "this run has never been planned")
        if not (isinstance(reason, str) and reason.strip()):
            raise StoreError(f"{run_id}: a fresh rerun needs a reason (runbook §7.3)")
    if not (paths.run_dir(run_id) / MANIFEST).exists():
        for flag, given in (("beyond_limit (--beyond-limit)", beyond_limit),
                            ("supersede_dependents (--supersede-dependents)",
                             supersede_dependents)):
            if given:
                raise StoreError(f"{run_id}: {flag} applies to a run planned again; this "
                                 "run has never been planned")
    problems = _check_fields_agree(rid, fields)
    dirty = _dirty_problem(rid, fields.get("code"))
    if dirty:
        problems.append(dirty)
    if problems:
        raise StoreError(f"plan_run {run_id}: " + "; ".join(problems))
    config = fields["config"]
    if dataclasses.is_dataclass(config) and not isinstance(config, type):
        config = dataclasses.asdict(config)
    chash = config_hash(config)
    if rid.shape == "training" and (paths.run_dir(run_id) / MANIFEST).exists():
        _refuse_superseded_training(read_manifest(run_id))
    if rid.shape == "protocol":
        # Before the contract's check, which would only say that the file
        # the superseded training forked is gone.
        _refuse_superseded_parent(rid)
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
               "parent_checkpoint": fields.get("parent_checkpoint"),
               "method": fields.get("method"), "contract": {"kind": ckind}}
    # Planned again (a rerun): the parent its manifest recorded, not a fresh
    # resolution, so a training planned since cannot make it ambiguous.
    d = paths.run_dir(run_id)
    if (d / MANIFEST).exists():
        planned["parent"] = read_manifest(run_id).get("parent")
    resolved = {"parent": None}
    problems = (_save_dir_problems(rid, config)
                + _id_problems(rid, planned, planning=True, resolved=resolved)
                + _nonpaper_testset_problems(rid, ckind, planned))
    if problems:
        raise StoreError(f"plan_run {run_id}: " + "; ".join(problems))

    if (d / MANIFEST).exists():
        old = read_manifest(run_id)
        sup = superseded(old) if old["status"] in ("complete", *STOPPED) else None
        if old["status"] == "complete" and sup is None:
            raise StoreError(f"{run_id} exists as complete; a complete run is never redone "
                             "(only a superseded one, whose parent retired the checkpoint "
                             "it read, is planned again)")
        if old["config_hash"] != chash:
            raise StoreError(f"{run_id} exists with config hash {old['config_hash']}, "
                             f"not {chash}; a different config needs a different id")
        new_sha = (fields.get("code") or {}).get("sha")
        old_sha = (old.get("code") or {}).get("sha")
        if new_sha and old_sha and new_sha != old_sha:
            raise StoreError(f"{run_id} ran code {old_sha}; a rerun reuses its code, "
                             f"not {new_sha}")
        if old["status"] == "planned":
            if beyond_limit:
                raise StoreError(f"{run_id} is planned; --beyond-limit resubmits a "
                                 "failed or killed run")
            if supersede_dependents and not fresh:
                raise StoreError(f"{run_id} is planned and this plan retires nothing; "
                                 "--supersede-dependents is for a fresh plan or a re-plan "
                                 "with no resume point")
            return (set_aside_resume(run_id, reason, supersede_dependents=supersede_dependents)
                    if fresh else old)
        if old["status"] == "running":
            raise StoreError(f"{run_id} is running; mark it failed or killed first")
        # A fork's parent (recorded at its move to running) follows from its
        # id and config, so only a protocol run's can differ.
        if rid.shape == "protocol" and old.get("parent") != resolved["parent"]:
            raise StoreError(f"{run_id} was planned to read {old.get('parent')}, not "
                             f"{resolved['parent']}")
        if not (isinstance(reason, str) and reason.strip()):
            if sup is not None:
                raise StoreError(
                    f"{run_id} is {old['status']} and superseded ({sup['reason']}); "
                    "planning it again on the new attempt is a decision with a reason: "
                    f"`pm plan --rerun {run_id} --reason TEXT` (store.plan_run(..., "
                    "reason=...))")
            raise StoreError(
                f"{run_id} is {old['status']} ({str(old.get('reason'))[:300]}); planning "
                f"it again is a decision with a reason: `pm plan --rerun {run_id} --reason "
                "TEXT` (store.plan_run(..., reason=...)). Runbook §9: a code error is "
                "reported, not resubmitted; an infrastructure failure is resubmitted at "
                f"most {RESUBMIT_LIMIT} times (RESUBMIT_LIMIT), and a protocol run killed by "
                f"a signal at most {KILL_LIMIT} times (KILL_LIMIT)")
        if sup is None and _uncounted_end(old, beyond_limit) is None:
            _override(old, beyond_limit)
        # Every recorded checkpoint retires on a fresh plan or a re-plan with
        # no resume point: refuse here, before anything changes, if protocol
        # runs read one and no person acknowledged it. The re-plan retires
        # when there is no resume point, the set-aside otherwise.
        at_replan = rid.shape == "training" and not _resume_points(old)
        if rid.shape == "training" and (fresh or at_replan):
            _supersede_check(old, sorted(old.get("checkpoints") or {}), supersede_dependents,
                             "a fresh plan" if fresh else
                             "planning it again with no resume point")
        elif supersede_dependents:
            raise StoreError(f"{run_id}: planning it again retires nothing (a training "
                             "with a resume point, or not a training); "
                             "--supersede-dependents is for a fresh plan or a re-plan with "
                             "no resume point")
        why = (f"planned again after {old['status']}"
               + (f" ({old.get('reason')})" if old["status"] in STOPPED else ""))
        if not fresh:
            return set_status(run_id, "planned", reason=f"{why}: {reason.strip()}",
                              beyond_limit=beyond_limit,
                              supersede_dependents=supersede_dependents and at_replan)
        # A fresh plan holds the start claim from the move to planned to the
        # end of the set-aside, so no link starts in between.
        with _start_claim(d, "a fresh rerun waits until no link is starting") as hook:
            set_status(run_id, "planned", reason=f"{why}: {reason.strip()}",
                       beyond_limit=beyond_limit,
                       supersede_dependents=supersede_dependents and at_replan)
            return _set_aside_resume(run_id, d, reason,
                                     supersede_dependents and not at_replan, hook)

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
        "parent": resolved["parent"],
        "parent_checkpoint": fields.get("parent_checkpoint"),
        "parent_checkpoint_sha256": None,
        "parent_checkpoint_record_time": None,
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
        "end_cause": None,
        "history": [{"status": "planned", "time": now_iso(), "reason": reason,
                     "job": None, "env_steps": None}],
        "validation": None,
        "derived": None,
        "registered": None,
        "checkpoints": {},
    }
    d.mkdir(parents=True, exist_ok=True)
    atomic_write_json(d / MANIFEST, m)
    return m


# Round 13 item 14 (runbook §0.4): a superseded fork is not planned again
# under its id (``_refuse_superseded_training``). A new lineage takes a new
# model token for both the pretraining and the trainings that fork it: the
# GRU token gets the suffix r<N>, the lineage's number counted from 2
# (``new_lineage_model``: ictx-gru512 -> ictx-gru512r2). So after
# T4-ictx-gru512-dpre-xi-aided-s42 retired the file its forks read, the new
# decode pretraining is T4-ictx-gru512r2-dpre-xi-aided-s42 and the lifetimes
# that fork it T4-ictx-gru512r2-xi-aided-s43 (``decode_parent_id`` finds the
# one from the other), and their protocol runs take the new training ids.
# The store accepts the token wherever it accepts gru{H} (GRU_TOKEN); the old
# lineage's runs stay in the store, superseded, and are never counted.
_LINEAGE_TOKEN = re.compile(r"(gru[0-9]+)(?:r([0-9]+))?")


def new_lineage_model(model: str) -> str:
    """The model part of the next lineage after ``model``'s: its GRU token
    gains r2, or its r<N> becomes r<N+1> (``ictx-gru512-dpre`` ->
    ``ictx-gru512r2-dpre``, ``ictx-gru512r2`` -> ``ictx-gru512r3``).
    StoreError for a model part with no GRU token."""
    tokens = model.split("-")
    for i, tok in enumerate(tokens):
        m = _LINEAGE_TOKEN.fullmatch(tok)
        if m:
            tokens[i] = f"{m.group(1)}r{int(m.group(2) or 1) + 1}"
            return "-".join(tokens)
    raise StoreError(f"model part {model!r} has no GRU token (gru{{H}}) to number a new "
                     "lineage by")


def _refuse_superseded_training(m: Mapping) -> None:
    """A superseded training (a fork whose parent retired the file it read,
    or whose parent is itself superseded) is not planned again under its id:
    its config names the file it forked by path and sha256, a different
    config needs a different id, and the same config names the file of the
    abandoned attempt. A new lineage takes new ids (``new_lineage_model``)."""
    sup = superseded(m)
    if sup is not None:
        raise StoreError(
            f"{m['run_id']} is superseded ({sup['reason']}); a training is not planned "
            "again under its id once its parent's file is retired, since its config names "
            "that file by path and sha256 and a different config needs a different id. "
            + _new_lineage_hint(m["run_id"]))


def _new_lineage_hint(run_id: str) -> str:
    """The new lineage's ids for training ``run_id`` and its pretraining, as
    a sentence for a refusal (``new_lineage_model``)."""
    rid = parse_run_id(run_id)
    try:
        model = new_lineage_model(rid.model)
    except StoreError:
        return ("A new lineage takes a new model token for both the pretraining and "
                "the trainings that fork it")
    return (f"A new lineage takes a new model token for both the pretraining and the "
            f"trainings that fork it, such as {training_id(rid.thread, model, rid.arm, rid.seed)}")


def _refuse_superseded_parent(rid: RunId) -> None:
    """A protocol run is not planned on a superseded training: the store
    training under its id's training part, or the parent its manifest
    records (planned again). ``_parent_problems`` checks a parent named
    otherwise."""
    tids = {rid.training_id}
    if (paths.run_dir(rid.run_id) / MANIFEST).exists():
        tids.add(read_manifest(rid.run_id).get("parent"))
    for tid in sorted(t for t in tids if isinstance(t, str)):
        if not (paths.run_dir(tid) / MANIFEST).exists():
            continue
        psup = superseded(read_manifest(tid))
        if psup is not None:
            raise StoreError(f"{rid.run_id}: the parent training {tid} is superseded "
                             f"({psup['reason']}); its checkpoints are not tested")


def _resume_points(m: Mapping, config: Any = None) -> list[str]:
    """The run's resume points that exist: RESUME_POINT under each of its
    save_dirs (``_save_dirs``)."""
    return sorted(str(Path(x, *RESUME_POINT)) for x in _save_dirs(m, config)
                  if Path(x, *RESUME_POINT).is_file())


def _ran(m: Mapping) -> bool:
    """Whether the run has been running before (a link of it started)."""
    return any(h.get("status") == "running" for h in m.get("history") or [])


def _set_aside_pending(m: Mapping) -> Mapping | None:
    """The last set-aside entry (a fresh plan, ``set_aside_resume``) when no
    start followed it, else None. A fresh plan is final: until a start
    follows it, the run starts from update 0, never from a resume point."""
    for e in reversed(m.get("history") or []):
        if e.get("status") == "running":
            return None
        if "set_aside" in e:
            return e
    return None


def _retire_checkpoints(m: dict, t: str, why: str, names: list[str] | None = None,
                        readers: list[dict] = (), ack: dict | None = None) -> list[str]:
    """Move recorded checkpoints ``names`` of a training (by default all) to
    ``retired_checkpoints``, each with its ``name``, the time ``retired``,
    ``why`` (its next start writes the file again, so no protocol run may
    plan on it), the runs that read it (``readers``, from ``readers_of``:
    protocol runs and forks, and with ``via`` the runs that read a fork's
    checkpoints), and ``readers_acknowledged`` when a person passed
    supersede_dependents; return their names. The caller writes the manifest
    and then renames the files aside (``_set_aside_retired``)."""
    cks = dict(m.get("checkpoints") or {})
    names = sorted(cks if names is None else [n for n in names if n in cks])
    if not names:
        return []
    m["retired_checkpoints"] = [
        *(m.get("retired_checkpoints") or []),
        *({"name": k, "retired": t, "why": why, **cks[k],
           "readers": [{"run_id": r["run_id"], "status": r["status"],
                        **({"via": r["via"]} if r.get("via") else {})}
                       for r in readers if r["name"] == k],
           **({"readers_acknowledged": ack} if ack else {})} for k in names)]
    m["checkpoints"] = {k: v for k, v in cks.items() if k not in names}
    return names


RETIRED_SUFFIX = ".retired."


def _set_aside_retired(d: Path, m: dict) -> list[dict]:
    """Rename aside each retired checkpoint of training ``m`` (run directory
    ``d``) not yet handled, to ``<path>.retired.<UTC time>`` beside it, so
    the new attempt never overwrites a file a protocol run read; return the
    renames made. Each entry records ``retired_path`` and the manifest is
    written after each, so a failure part way leaves every rename made
    logged and the rest pending for the next call (the training's next
    move to running makes it, and refuses to start if it cannot). A file
    that is gone, or no longer has the retired sha256 (written again before
    the store renamed retired files aside), or is the file the training
    records now, is not renamed: ``retired_path`` is None and
    ``retired_path_note`` says why."""
    pending = [e for e in m.get("retired_checkpoints") or [] if "retired_path" not in e]
    if not pending:
        return []
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    current = [e.get("path") for e in (m.get("checkpoints") or {}).values()]
    done = []
    for e in pending:
        src = e.get("path")
        got = contract._cached_sha256(str(src)) if src else None
        note = None
        if got is None:
            note = f"{src} did not exist when it was to be renamed aside"
        elif got != e.get("sha256"):
            note = (f"{src} had sha256 {got}, not the retired {e.get('sha256')}: it was "
                    "written again before it was renamed aside")
        elif any(_same_path(src, p) for p in current):
            note = (f"{src} is the file the training records now (written again with the "
                    "same sha256)")
        if note is not None:
            e["retired_path"], e["retired_path_note"] = None, note
        else:
            dst, n = Path(f"{src}{RETIRED_SUFFIX}{stamp}"), 1
            while dst.exists():
                dst, n = Path(f"{src}{RETIRED_SUFFIX}{stamp}.{n}"), n + 1
            os.rename(src, dst)
            e["retired_path"] = str(dst)
            done.append({"from": str(src), "to": str(dst)})
        atomic_write_json(Path(d) / MANIFEST, m)
    return done


def _set_aside_unrecorded(d: Path, m: dict) -> list[dict]:
    """Before a fresh start of training ``m`` (run directory ``d``), rename
    aside each checkpoint file the store does not record (``*.pt`` at the
    top of each save_dir, ``_save_dirs``, other than a file the training
    records now) to ``<path>.retired.<UTC time>`` beside it, as
    ``_set_aside_retired`` does for retired ones, so the new attempt never
    overwrites a file, recorded or not: an earlier attempt's step target
    written before its record, a periodic navigate_u<N>.pt, or a retired
    file written again before it was renamed. Nothing is deleted. Each
    rename goes in the manifest's ``unrecorded_set_aside`` (from, to, time),
    written after each, so a failure part way leaves every rename made
    logged; returns this call's renames."""
    current = [e.get("path") for e in (m.get("checkpoints") or {}).values()]
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    t = now_iso()
    done = []
    for sd in _save_dirs(m):
        if not sd.is_dir():
            continue
        for src in sorted(sd.glob("*.pt")):
            if not src.is_file() or any(_same_path(src, p) for p in current):
                continue
            dst, n = Path(f"{src}{RETIRED_SUFFIX}{stamp}"), 1
            while dst.exists():
                dst, n = Path(f"{src}{RETIRED_SUFFIX}{stamp}.{n}"), n + 1
            os.rename(src, dst)
            rec = {"from": str(src), "to": str(dst), "time": t}
            m.setdefault("unrecorded_set_aside", []).append(rec)
            done.append(rec)
            atomic_write_json(Path(d) / MANIFEST, m)
    return done


def _record_entry(pm: Mapping, name: str) -> dict | None:
    """Training ``pm``'s record of checkpoint ``name``: sha256, path and the
    ``time`` it recorded it (None for a registered training), or None."""
    reg = pm.get("registered")
    if reg:
        sha = (reg.get("checkpoint_sha256") or {}).get(name)
        return None if sha is None else {
            "sha256": sha, "path": str(Path(reg.get("source") or "") / name), "time": None}
    e = (pm.get("checkpoints") or {}).get(name)
    return dict(e) if isinstance(e, Mapping) else None


def _read_file(m: Mapping) -> tuple[str, str, str, str | None] | None:
    """(parent training, file name, sha256, the parent's record time) of the
    checkpoint run ``m`` read, or None: a protocol run's checkpoint, or the
    file a training forked (``_fork_file``), both recorded at the move to
    running (``_record_parent_sha``). None when it has not moved to running
    since it was last planned (no parent_checkpoint_sha256) or names no store
    parent. A protocol run planned again forgets its read; a fork keeps it,
    since its config names the file and its resume point descends from it."""
    sha = m.get("parent_checkpoint_sha256")
    parent, ckpt = m.get("parent"), m.get("parent_checkpoint")
    if not sha or not isinstance(parent, str) or not isinstance(ckpt, (str, os.PathLike)):
        return None
    return (parent, Path(os.path.realpath(ckpt)).name, sha,
            m.get("parent_checkpoint_record_time"))


def _reads(read: tuple, name: str, e: Mapping) -> bool:
    """Whether a run that read ``read`` (``_read_file``) read record ``e`` of
    checkpoint ``name``: the same sha256 and, when the run recorded it, the
    same record time (so a file written again with the same bytes is another
    attempt's file)."""
    return (read[1] == name and read[2] == e.get("sha256")
            and (read[3] is None or read[3] == e.get("time")))


def _cached_manifest(run_id: str, parents: dict | None) -> Mapping | None:
    """Run ``run_id``'s manifest, None if it cannot be read; ``parents``, if
    given, caches it by id (None for one that cannot be read)."""
    if parents is not None and run_id in parents:
        return parents[run_id]
    try:
        pm = read_manifest(run_id)
    except (StoreError, OSError, ValueError):
        pm = None
    if parents is not None:
        parents[run_id] = pm
    return pm


def superseded(m: Mapping, pm: Mapping | None = None,
               _seen: frozenset = frozenset(), parents: dict | None = None) -> dict | None:
    """Whether run ``m`` (a protocol run, or a training that forked a file)
    read a checkpoint its parent has since retired, or read a checkpoint of
    a parent that is itself superseded, at any depth (``pm``: the parent's
    manifest, read if not given). Returns training, name, sha256, retired,
    why, retired_path (where the file it read is kept now; None if it was
    not, with retired_path_note), reason, ``via`` (the superseded trainings
    between the run and the retirement, nearest first; [] when its own
    parent retired the file) and ``root`` (the retirement itself: training,
    name, sha256, path, retired_path), or None. A run whose own parent
    retired the file it read is kept at the renamed file; one superseded
    through its parent, at the parent's file where it still is. A run that
    recorded no record time (it started before the store kept one) is
    matched by sha256, and is not superseded while its parent records the
    same sha256 again. An unreadable parent gives None; the validator
    reports it. ``parents`` caches the manifests read on the way, at every
    depth, by id (``superseded_reason``'s cache)."""
    read = _read_file(m)
    if read is None:
        return None
    if pm is None:
        pm = _cached_manifest(read[0], parents)
        if pm is None:
            return None
    hits = [e for e in pm.get("retired_checkpoints") or [] if _reads(read, read[1], e)]
    rec = recorded_checkpoint(pm, read[1])
    again = read[3] is None and rec is not None and rec[1] == read[2]
    if hits and not again:
        e = hits[-1]
        kept = e["retired_path"] if "retired_path" in e else e.get("path")
        return {"training": read[0], "name": read[1], "sha256": read[2],
                "retired": e.get("retired"), "why": e.get("why"),
                "retired_path": kept, "retired_path_note": e.get("retired_path_note"),
                "via": [],
                "root": {"training": read[0], "name": read[1], "sha256": read[2],
                         "path": e.get("path"), "retired_path": kept},
                "reason": (f"its parent {read[0]} retired {read[1]} (sha256 {read[2]}), "
                           f"the file it read, at {e.get('retired')} ({e.get('why')})")}
    seen = _seen | {str(m.get("run_id"))}
    if pm.get("run_id") in seen:
        return None
    up = superseded(pm, None, seen, parents)
    if up is None:
        return None
    here = None if rec is None or rec[1] != read[2] else str(rec[0])
    return {"training": read[0], "name": read[1], "sha256": read[2],
            "retired": up["retired"], "why": up["why"],
            "retired_path": here,
            "retired_path_note": (None if here is not None else
                                  f"{read[0]} no longer records {read[1]} with sha256 "
                                  f"{read[2]}"),
            "via": [read[0], *up["via"]], "root": up["root"],
            "reason": f"its parent {read[0]} is superseded: {up['reason']}"}


def _fork_readers(runs: list[tuple[Mapping, tuple]], training: str, want: Mapping,
                  name: str | None, via: list[str], seen: set) -> list[dict]:
    """``readers_of``'s walk: the runs in ``runs`` (manifest, ``_read_file``)
    that read a checkpoint of ``training`` in ``want`` (name -> record), and,
    under each that is a training (a fork), the runs that read any of its
    recorded checkpoints, at any depth. ``name`` is the retired file the
    walk started from (None at the start), ``via`` the forks on the way."""
    out, forks = [], []
    for m, read in runs:
        rid = m.get("run_id")
        if (rid in seen or read[0] != training or read[1] not in want
                or not _reads(read, read[1], want[read[1]])):
            continue
        seen.add(rid)
        out.append({"run_id": rid, "status": m.get("status"), "name": name or read[1],
                    **({"via": list(via)} if via else {})})
        cks = m.get("checkpoints") or {}
        if m.get("kind") == "training" and cks:
            forks.append((rid, cks, name or read[1]))
    for rid, cks, root in forks:
        out += _fork_readers(runs, rid, cks, root, [*via, rid], seen)
    return out


def readers_of(training: str, names: list[str] | None = None, pm: Mapping | None = None,
               runs_dir: Path | None = None) -> list[dict]:
    """The runs that read a recorded checkpoint of ``training`` (``names``,
    by default every one): the protocol runs and the trainings that forked
    one (``_fork_file``), and, at any depth, the runs that read a recorded
    checkpoint of such a fork. Each is run_id, status, name (the file of
    ``training`` it descends from) and, for one that read a fork's
    checkpoint, ``via`` (the forks on the way, nearest to ``training``
    first). A run read a file when its parent_checkpoint_sha256 (and record
    time) is the record's (``_reads``); a planned run that never started
    has none. ``pm`` is the training's manifest (read if not given);
    ``runs_dir`` the store's runs directory (by default PM_ROOT's).
    Unreadable manifests are skipped (the validator reports them)."""
    if pm is None:
        pm = read_manifest(training)
    cks = pm.get("checkpoints") or {}
    want = {n: cks[n] for n in (cks if names is None else names) if n in cks}
    if not want:
        return []
    root = Path(runs_dir) if runs_dir is not None else paths.runs_dir()
    runs = []
    for d in sorted(p for p in root.iterdir() if p.is_dir()) if root.exists() else []:
        try:
            m = read_manifest(d)
        except (StoreError, OSError, ValueError):
            continue
        read = _read_file(m)
        if read is not None:
            runs.append((m, read))
    return _fork_readers(runs, training, want, None, [], {training})


def _reader_text(r: Mapping) -> str:
    return (f"{r['run_id']} ({r['status']}, read {r['name']}"
            + (f" through {' and '.join(r['via'])}" if r.get("via") else "") + ")")


def _supersede_check(m: Mapping, names: list[str], ack: bool, what: str,
                     runs_dir: Path | None = None) -> tuple[list[dict], dict | None]:
    """For a retirement a person asked for (``what``: a fresh plan, a re-plan
    with no resume point) of checkpoints ``names`` of training ``m``: the
    runs that read them (``readers_of``: protocol runs, forks, and the runs
    that read a fork's checkpoints) and the acknowledgment to log, which
    lists them all (``runs``). Raises DependentsExist, listing them, when
    some read them and ``ack`` is False, and StoreError when ``ack`` is
    given and none did."""
    rid = m["run_id"]
    readers = readers_of(rid, names, pm=m, runs_dir=runs_dir) if names else []
    if readers and not ack:
        listed = "; ".join(_reader_text(r) for r in readers)
        forks = any(r.get("via") for r in readers) or any(
            "@" not in r["run_id"] for r in readers)
        raise DependentsExist(
            f"{rid}: {what} retires its recorded checkpoints {sorted(names)}, and "
            f"{len(readers)} run(s) read them: {listed}. Retiring them supersedes "
            "those runs: the index marks them, the loader and the scorer leave their "
            "results out, a running one ends failed, the file each read is renamed aside "
            "and kept, and each protocol run may be planned again on the new attempt "
            "(`pm plan --rerun RUN --reason TEXT`)"
            + ("; a training that forked a retired file (or a superseded fork's file) "
               "ends failed at its next link or at its end, and is not planned again "
               "under its id" if forks else "")
            + ". To go ahead, pass --supersede-dependents "
            "(supersede_dependents=True); it is logged with who and when", readers)
    if ack and not readers:
        raise StoreError(
            f"{rid}: {what} retires "
            + (f"{sorted(names)}, which no run read" if names else
               "no recorded checkpoint")
            + "; --supersede-dependents is only for a retirement that supersedes "
            "runs")
    return readers, ({"by": _who(), "job": os.environ.get("SLURM_JOB_ID") or None,
                      "time": now_iso(),
                      "runs": [{k: r[k] for k in ("run_id", "status", "name", "via")
                                if k in r} for r in readers]} if ack else None)


def _superseded_note(readers: list[dict]) -> str:
    """The history's note of the runs a retirement supersedes. The list is
    as of the scan for readers (``readers_of``): a run that moved to running
    during the scan read the file too, and is superseded, unlisted."""
    return ("" if not readers else
            "; that supersedes the runs that read them (listed as of the scan for "
            "readers, so one that started during the scan is not listed): "
            f"{sorted({r['run_id'] + (' (through ' + ' and '.join(r['via']) + ')' if r.get('via') else '') for r in readers})}")


SUPERSEDED_DIR = "superseded"


def _set_results_aside(d: Path, m: dict, t: str, sup: Mapping) -> str | None:
    """Before superseded protocol run ``m`` (run directory ``d``, writable)
    is planned again: rename every file of ``d`` but the manifest, dot files
    and earlier set-asides into ``superseded.<UTC time>/``, never deleting
    one; return that directory, or None if there was nothing to move. A
    history entry at the current status, written first, records each move
    as it is made, so a failure part way leaves them logged. A subdirectory
    gets its owner write bit back just before its move (the rename rewrites
    its ".."). The directory is made read-only after."""
    names = sorted(p.name for p in d.iterdir()
                   if p.name != MANIFEST and not p.name.startswith(".")
                   and not p.name.startswith(f"{SUPERSEDED_DIR}."))
    if not names:
        return None
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    dst, n = d / f"{SUPERSEDED_DIR}.{stamp}", 1
    while dst.exists():
        dst, n = d / f"{SUPERSEDED_DIR}.{stamp}.{n}", n + 1
    aside = {"to": str(dst), "files": []}
    m["history"].append({"status": m["status"], "time": t,
                         "reason": f"its results set aside to plan it again: superseded: "
                                   f"{sup['reason']}",
                         "job": None, "env_steps": None, "results_set_aside": aside})
    atomic_write_json(d / MANIFEST, m)
    dst.mkdir()
    for name in names:
        src = d / name
        # Moving a directory rewrites its "..", which needs its write bit;
        # a complete run's directories have none (make_readonly).
        if src.is_dir() and not src.is_symlink():
            mode = os.stat(src).st_mode
            if not mode & stat.S_IWUSR:
                os.chmod(src, mode | stat.S_IWUSR)
        os.rename(src, dst / name)
        aside["files"].append(name)
        atomic_write_json(d / MANIFEST, m)
    make_readonly(dst)
    return str(dst)


# The waits, in seconds, before each new try of a failed read of a protocol
# run's parent manifest at its move to complete (``_parent_record_gone``).
PARENT_READ_RETRY_S = (0.5, 1.0, 2.0)


def _parent_record_gone(m: Mapping) -> str | None:
    """At the move to complete of a paper protocol run, or of a paper
    training that forked a file: how its parent's record of the checkpoint
    the run read has changed since the run started (retired, or written
    again), or that the parent is itself superseded (``superseded``), or
    None if neither. A failed read of the parent's manifest is tried again
    after each of PARENT_READ_RETRY_S (an NFS hiccup at the very end must
    not fail a finished run); StoreError if the last try fails too."""
    read = _read_file(m)
    if read is None or m.get("kind") not in ("protocol", "training"):
        return None
    for wait in (*PARENT_READ_RETRY_S, None):
        try:
            pm = read_manifest(read[0])
            break
        except (StoreError, OSError, ValueError) as exc:
            if wait is None:
                raise StoreError(
                    f"{m['run_id']}: its parent {read[0]}'s manifest cannot be read "
                    f"({exc}; tried {len(PARENT_READ_RETRY_S) + 1} times), so the move "
                    "to complete cannot check the checkpoint the run read") from None
            time.sleep(wait)
    e = _record_entry(pm, read[1])
    if e is not None and _reads(read, read[1], e):
        up = superseded(pm, None, frozenset({str(m.get("run_id"))}))
        return None if up is None else (
            f"the run read {read[1]} of its parent {read[0]}, which is superseded: "
            f"{up['reason']}")
    now = ("records no sha256 for it" if e is None else
           f"records sha256 {e.get('sha256')} for it, recorded at {e.get('time')}")
    return (f"the run read {read[1]} with sha256 {read[2]}"
            + (f" (recorded at {read[3]})" if read[3] else "")
            + f", and its parent {read[0]} {now}{_retired_note(pm, read[1])}")


def _clear_parent_sha(m: dict) -> tuple[str, str] | None:
    """A protocol run planned again forgets the sha256 (and record time) of
    the checkpoint its last attempt read, so its next start records the file
    its parent records then and a planned run never counts as a reader.
    Returns (the old sha256, a note), or None if it had none."""
    sha = m.get("parent_checkpoint_sha256")
    if sha is None or shape_of(m) != "protocol":
        return None
    m["parent_checkpoint_sha256"] = None
    m["parent_checkpoint_record_time"] = None
    ckpt, parent = m.get("parent_checkpoint"), m.get("parent")
    now = "its parent records then"
    if isinstance(parent, str) and isinstance(ckpt, (str, os.PathLike)):
        name = Path(os.path.realpath(ckpt)).name
        try:
            pm = read_manifest(parent)
        except (StoreError, OSError, ValueError):
            pm = None
        if pm is not None:
            rec = recorded_checkpoint(pm, name)
            if rec is None:
                return sha, (f"parent_checkpoint_sha256 {sha} cleared: the parent training "
                             f"{parent} records no sha256 for it{_retired_note(pm, name)}, "
                             "so the next start records the file it records then")
            if rec[1] != sha:
                return sha, (f"parent_checkpoint_sha256 {sha} cleared: the parent training "
                             f"{parent} records sha256 {rec[1]} for it now (written again), "
                             "so the next start records the file it records then")
            now = "its parent records then (the same sha256 now)"
    return sha, f"parent_checkpoint_sha256 {sha} cleared, so the next start records the file {now}"


def _refresh_config_sha(m: dict) -> tuple[str, str, str] | None:
    """A protocol run planned again is planned on the file its parent
    records now (round 15 item 6d). Its drivers write the parent's recorded
    sha256 into the config (``checkpoint_sha256``, B6's ``protocol_config``)
    and plan the run again with the config they build, so a config that
    still names the sha256 of an earlier attempt's file would be refused
    as a different config, or end the run with cause ``parent_changed``
    before it starts (``protocol.end_if_parent_changed_since_plan``), at
    every start: the launcher's re-plan and `pm plan --rerun` pass the
    manifest's own config. When the parent records another sha256 for the
    run's file, the config takes it, and the config hash follows. Returns
    (old sha256, new sha256, a note), or None: no change, a config without
    the key, no parent (the manifest's, or for a smoke run, which records
    none, the config's ``pretraining``) or no record of the file."""
    cfg = m.get("config")
    if shape_of(m) != "protocol" or not isinstance(cfg, dict):
        return None
    was = cfg.get("checkpoint_sha256")
    ckpt, parent = m.get("parent_checkpoint"), m.get("parent")
    named = cfg.get(PRETRAINING_KEY)
    if not isinstance(parent, str) and isinstance(named, str):
        parent = named.split("@", 1)[0]     # a smoke run records no parent
    if not (isinstance(was, str) and isinstance(parent, str)
            and isinstance(ckpt, (str, os.PathLike))):
        return None
    try:
        rec = recorded_checkpoint(read_manifest(parent), Path(os.path.realpath(ckpt)).name)
    except (StoreError, OSError, ValueError):
        return None
    if rec is None or not isinstance(rec[1], str) or rec[1] == was:
        return None
    cfg["checkpoint_sha256"] = rec[1]
    m["config_hash"] = config_hash(cfg)
    return was, rec[1], (f"config checkpoint_sha256 {was} -> {rec[1]}: its parent {parent} "
                         "records the file with that sha256 now, so the run is planned on "
                         "it")


def _retired_note(pm: Mapping, name: str) -> str:
    """When training ``pm`` retired its checkpoint ``name``, or ""."""
    hits = [e for e in pm.get("retired_checkpoints") or [] if e.get("name") == name]
    if not hits:
        return ""
    e = hits[-1]
    kept = (f", kept at {e['retired_path']}" if e.get("retired_path") else
            f", not kept ({e.get('retired_path_note')})" if "retired_path" in e else "")
    return (f"; it retired its {name} (sha256 {e.get('sha256')}) at {e.get('retired')} "
            f"({e.get('why')}){kept}")


def _read_claim_file(path: Path) -> dict:
    """A claim's record; an unreadable one (a writer that died between the
    create and the write) has no writer and is dated by the file.
    FileNotFoundError if there is none."""
    try:
        rec = json.loads(path.read_text())
        if isinstance(rec, dict) and "unix" in rec:
            return rec
    except ValueError:
        pass
    return {"job": None, "restart": None, "host": None, "pid": None, "token": None,
            "unix": path.stat().st_mtime, "every_s": HEARTBEAT_EVERY_S}


@contextlib.contextmanager
def _start_claim(d: Path, what: str, role: str = "plan"):
    """Hold run directory ``d``'s start claim for the block: the O_EXCL file
    a link's ``TrainingHook.claim`` takes, through that same method, so a
    link that starts meanwhile is RunBusy and leaves the manifest alone. A
    live writer's claim, or a running heartbeat of a writer that may be
    live, is RunBusy here too, with ``what`` said; a dead writer's claim is
    taken over. ``role`` (CLAIM_ROLES) says in the claim file what holds
    it: a fresh plan, or a contract re-stamp. Yields the hook (its
    ``_claim_why`` says whose claim it took over, if any) and releases the
    claim after."""
    hook = TrainingHook(d)
    hook.claim_role = role
    try:
        hook.claim()
    except RunBusy as exc:
        raise RunBusy(f"{exc}; {what}") from None
    try:
        yield hook
    finally:
        hook._release_claim()


def set_aside_resume(run_id: str, reason: str, supersede_dependents: bool = False) -> dict:
    """Set planned training ``run_id`` up to start over from update 0
    (``plan_run(..., fresh=True)``) and return the manifest.

    One history entry, written before anything moves, records ``reason`` and
    retires the recorded checkpoints (``retired_checkpoints``), so no
    protocol run plans on a file the fresh start writes again while it waits
    in the queue. When protocol runs read them (``readers_of``) it is refused
    (DependentsExist, listing them) unless ``supersede_dependents``, which
    supersedes them and is logged with who and when. Then each save_dir's
    resume/ is renamed to resume.set_aside.<UTC time> (never deleted), and
    the entry's ``set_aside`` gains each rename as it is made, so a failure
    part way leaves every rename made logged. Last, each retired file is
    renamed aside (``_set_aside_retired``).

    The whole set-aside holds the run's start claim (``_start_claim``), so a
    queued link that starts meanwhile is RunBusy and changes nothing. It is
    refused (RunBusy) while a live writer holds the claim; a dead writer's
    claim is taken over, and the entry's ``start_claim_taken_over`` says
    whose and what it was doing (the claim's ``role``: a link's start or a
    fresh plan). As a backstop, the manifest is read again after the scan
    for readers: if its status, history length or recorded checkpoints
    changed, or the claim is no longer this call's, it is RunBusy and
    nothing changed. Otherwise the set-aside writes from that read, so a
    write made meanwhile (a verdict) is kept, and it checks the claim once
    more just before its first write. Until a start follows, the run moves
    to running only from update 0 (``FreshStartRequired``).
    """
    if not (isinstance(reason, str) and reason.strip()):
        raise StoreError(f"{run_id}: setting the resume point aside needs a reason")
    d = paths.run_dir(run_id)
    _set_aside_status(run_id, read_manifest(d))
    with _start_claim(d, "the resume point is set aside only while no link is "
                         "starting") as hook:
        return _set_aside_resume(run_id, d, reason, supersede_dependents, hook)


def _set_aside_status(run_id: str, m: Mapping) -> None:
    if m["status"] != "planned" or shape_of(m) != "training":
        raise StoreError(f"{run_id} is a {m['status']} {shape_of(m)} run; only a "
                         "planned training's resume point is set aside")


def _set_aside_resume(run_id: str, d: Path, reason: str, supersede_dependents: bool,
                      hook: "TrainingHook") -> dict:
    """``set_aside_resume``'s work, while ``hook`` holds the start claim."""
    m = read_manifest(d)
    _set_aside_status(run_id, m)
    names = sorted(m.get("checkpoints") or {})
    readers, ack = _supersede_check(m, names, supersede_dependents, "a fresh plan",
                                    runs_dir=d.parent)
    # The scan reads every protocol manifest. A writer that moved the run
    # meanwhile without the claim owns it now: write nothing. Any other
    # write since (a verdict) is kept: the set-aside writes from this read.
    now = read_manifest(d)
    before_n, now_n = len(m.get("history") or []), len(now.get("history") or [])
    changes = ([f"its status went from {m['status']} to {now['status']}"]
               if now["status"] != m["status"] else [])
    if now_n != before_n:
        changes.append(f"its history went from {before_n} to {now_n} entries")
    if sorted(now.get("checkpoints") or {}) != names:
        changes.append(f"its recorded checkpoints went from {names} to "
                       f"{sorted(now.get('checkpoints') or {})}")
    if not hook._holds_claim():
        changes.append(f"the start claim {hook.claim_path} is no longer this process's")
    if changes:
        raise RunBusy(f"{run_id}: while the store looked for protocol runs that read its "
                      f"checkpoints, {'; '.join(changes)}. Nothing changed; plan it fresh "
                      "again once no link is starting")
    m = now
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    todo = [sd / RESUME_POINT[0] for sd in _save_dirs(m) if (sd / RESUME_POINT[0]).exists()]
    t = now_iso()
    retired = _retire_checkpoints(m, t, f"set aside for a fresh start: {reason.strip()}",
                                  names, readers, ack)
    note = ("set aside for a fresh start" if todo else
            "a fresh start: no resume point to set aside")
    if retired:
        note += f"; its recorded checkpoints {retired} are retired" + _superseded_note(readers)
    entry = {"status": m["status"], "time": t, "reason": f"{note}: {reason.strip()}",
             "job": None, "env_steps": None, "set_aside": [],
             "retired_checkpoints": retired}
    if ack:
        entry["supersede_dependents"] = ack
    if hook._claim_why:
        entry["start_claim_taken_over"] = hook._claim_why
    m["history"].append(entry)
    if not hook._holds_claim():
        raise RunBusy(f"{run_id}: the start claim {hook.claim_path} is no longer this "
                      "process's (taken over just before the set-aside's first write). "
                      "Nothing changed; plan it fresh again once no link is starting")
    atomic_write_json(d / MANIFEST, m)
    for src in todo:
        dst, n = src.parent / f"{RESUME_POINT[0]}.set_aside.{stamp}", 1
        while dst.exists():
            dst, n = src.parent / f"{RESUME_POINT[0]}.set_aside.{stamp}.{n}", n + 1
        os.rename(src, dst)
        entry["set_aside"].append({"from": str(src), "to": str(dst)})
        atomic_write_json(d / MANIFEST, m)
    _set_aside_retired(d, m)
    return m


def set_status(run: str | os.PathLike, status: str, reason: str | None = None,
               env_steps: int | None = None, job: str | None = None,
               host: str | None = None, gpu: str | None = None,
               resume_from: str | os.PathLike | None = None,
               resume_update: int | None = None, beyond_limit: bool = False,
               supersede_dependents: bool = False, cause: str | None = None,
               finish: Mapping | None = None, end_reason: str | None = None) -> dict:
    """Move a run to ``status`` and return the new manifest.

    Refuses a move TRANSITIONS does not allow, and failed or killed without a
    reason or without a ``cause`` from END_CAUSES (a cause with any other
    status too). The cause goes in the manifest's ``end_cause`` (None after
    any other move) and the history entry's ``cause``; ``end_cause`` reads
    it. failed or killed -> running is a decision someone made: it needs
    ``resume_from``, an existing resume point, and the run's resume mark
    answering its last failure (``mark_resume``); the mark is consumed and
    its author, time and reason go in the history entry. Every move to
    running with ``resume_from`` records "resumed from <path> at u<N>"
    (``resume_update``, the resume point's update) in its reason and the
    entry's ``resumed_from``; it is refused (FreshStartRequired) while a
    set-aside for a fresh start has no start after it. A training that ran
    before and moves to running without one starts from update 0: the reason
    says so, and its recorded checkpoints move to ``retired_checkpoints``,
    so no protocol run plans on a file the new attempt will write again. One
    that resumes at u<N> retires the recorded checkpoints written after
    update N, which the continuation writes again. Both supersede the
    protocol runs that read those files and log them. Before a training's
    move to running every retired file not yet renamed aside is
    (``_set_aside_retired``), and before a fresh start of a run that ran
    (no ``resume_from``) so is every checkpoint file in its save_dirs that
    the store never recorded (``_set_aside_unrecorded``, logged in
    ``unrecorded_set_aside`` and the entry); the move is refused if one cannot be
    (RetiredFileBusy, logged and counted, and a StoreError once
    RETIRED_RENAME_REFUSALS refusals came in a row: ``_retired_rename_refused``).

    failed or killed -> planned needs a reason and stays within its cap
    (``_cap``: KILL_LIMIT for a protocol run's moves from killed, else
    RESUBMIT_LIMIT) unless ``beyond_limit``; after an end whose cause is in
    UNCOUNTED_CAUSES (parent_changed, round 14 item 11; stopped, round 15
    item 1) it is checked against no cap, ``beyond_limit`` is refused, and
    the entry's key of that cause's name (the end it answers) keeps it out
    of both caps, as it does for a training's resume after a stop; a
    training planned again with no
    resume point retires its checkpoints then, not at its later start
    (DependentsExist when protocol runs read them, unless
    ``supersede_dependents``); a protocol run planned again forgets the
    sha256 its last attempt read, with a note. A superseded protocol run
    (``superseded``) may also move from complete to planned: its files go
    into ``superseded.<UTC time>/`` (``_set_results_aside``), its old verdict
    into the history entry, and the entry's ``superseded`` keeps the move out
    of both caps.

    Running records the Slurm job (one per segment), host and GPU and the
    first start, and for a protocol run that reads a checkpoint, the sha256
    of the real file (``parent_checkpoint_sha256``) and the time its parent
    recorded it; a later move to running refuses a file whose sha256 or
    record changed, and a paper protocol run whose file is missing or is not
    the file its parent training recorded, or whose training is superseded.
    A paper training that forks a file records it the same way
    (``_record_fork``). Complete, failed and killed record the end. Complete
    makes the directory read-only. The move to complete of a paper protocol
    run or fork re-checks its parent's record of the file it read: when it
    changed (retired during the run), or the parent is itself superseded,
    the run ends failed with the reason "parent checkpoint retired during
    the run" and the cause ``parent_retired``, and ParentRetired is raised.
    A superseded training is not planned again
    (``_refuse_superseded_training``).

    ``finish``, a person's finish request (``request_finish``), goes only
    with a training's move to complete (``TrainingHook.finish``): the
    manifest's ``finish`` and the entry's record who asked, when and why,
    and the environment steps and update at the end, and the reason says
    so (round 15 item 2). A training's start from update 0 out of planned
    (running with no ``resume_from``) removes a finish request left in its
    directory, which was about an earlier attempt; the entry's
    ``finish_request_cleared`` keeps it. A link that takes over a running
    training from update 0 keeps it (round 16 item 4).

    ``end_reason``, the trainer's reason for ending (train_navigate's
    TRAINING_DONE reason: ``last_step_target``, ``gate_held_<N>``,
    ``env_step_budget``, ``finish_requested``, ``schedule_end``), goes only
    with a training's move to complete, into the manifest's and the entry's
    ``end_reason`` (round 16 item 3). A manifest from before round 16 has
    none.
    """
    if status not in STATUSES:
        raise StoreError(f"status {status!r} is not one of {STATUSES}")
    d = run_path(run)
    m = read_manifest(d)
    rid, old = m["run_id"], m["status"]
    is_training = shape_of(m) == "training"
    replan = status == "planned" and old in (*STOPPED, "complete")
    sup = superseded(m) if replan else None
    if is_training and sup is not None:
        _refuse_superseded_training(m)
    if status not in TRANSITIONS[old] and not (old == "complete" and sup is not None):
        raise StoreError(f"{rid}: {old} -> {status} is not allowed"
                         + ("; a complete run never changes" if old == "complete" else "")
                         + (" (one whose parent retired the checkpoint it read is "
                            "planned again)" if replan else ""))
    if status in ("failed", "killed") and not reason:
        raise StoreError(f"{rid}: {status} needs a reason")
    if finish is not None and not (status == "complete" and is_training):
        raise StoreError(f"{rid}: a finish record goes only with a training's move to "
                         f"complete, not a {shape_of(m)}'s move to {status}")
    if end_reason is not None and not (status == "complete" and is_training):
        raise StoreError(f"{rid}: an end reason goes only with a training's move to "
                         f"complete, not a {shape_of(m)}'s move to {status}")
    bad_cause = _cause_problem(rid, status, cause)
    if bad_cause:
        raise StoreError(bad_cause)
    if replan and not (isinstance(reason, str) and reason.strip()):
        raise StoreError(f"{rid}: {old} -> planned needs the reason it runs "
                         f"again (`pm plan --rerun {rid} --reason TEXT`)")
    if beyond_limit and sup is not None:
        raise StoreError(f"{rid} is superseded ({sup['reason']}); planning it again is "
                         "not a resubmission after a failure, so --beyond-limit does not "
                         "apply")
    # A re-plan after an end whose cause is in UNCOUNTED_CAUSES (a
    # parent_changed end, a person's stop) is checked against no cap and
    # marked so no cap counts it (round 14 item 11, round 15 item 1); so is
    # a resume after one (its mark was not checked against a cap either).
    uncounted = (_uncounted_end(m, beyond_limit) if replan and old in STOPPED and sup is None
                 else end_cause(m) if status == "running" and old in STOPPED
                 and end_cause(m) in UNCOUNTED_CAUSES else None)
    answered = resume_mark_answers(m) if uncounted is not None else None
    override = (_override(m, beyond_limit)
                if replan and old in STOPPED and sup is None and uncounted is None
                else _parent_changed_override(m, uncounted, beyond_limit)
                if replan and old in STOPPED and sup is None else None)
    if beyond_limit and override is None and not (replan and old in STOPPED):
        raise StoreError(f"{rid}: beyond_limit applies to failed or killed -> planned")
    retire_at_plan = replan and is_training and not _resume_points(m)
    if supersede_dependents and not retire_at_plan:
        raise StoreError(f"{rid}: supersede_dependents applies to a training planned again "
                         "with no resume point (or a fresh plan, set_aside_resume)")
    readers, ack = (_supersede_check(m, sorted(m.get("checkpoints") or {}),
                                     supersede_dependents,
                                     "planning it again with no resume point",
                                     runs_dir=d.parent)
                    if retire_at_plan else ([], None))
    mark = None
    t = now_iso()
    where = None if resume_from is None else os.path.abspath(resume_from)
    at = "" if resume_update is None else f" at u{int(resume_update)}"
    why = None
    if status == "running" and where is not None:
        pending = _set_aside_pending(m)
        if pending is not None:
            raise FreshStartRequired(
                f"{rid} was set aside for a fresh start at {pending.get('time')} "
                f"({pending.get('reason')}), and no start has followed: a fresh plan is "
                f"final, so it starts from update 0, not from {where}; nothing changed. "
                "Start it without --continue_from; if a resume point is still in place "
                "(the set-aside stopped part way), finish the set-aside first with "
                f"`pm plan --rerun {rid} --fresh --reason TEXT` "
                "(store.plan_run(..., fresh=True))")
    if status == "running" and old in STOPPED:
        mark = _resume_mark_for(d, m, resume_from)
        why = (f"resumed from {where}{at} after it was {old} "
               f"({str(m.get('reason'))[:300]}); pm resume by {mark['by']} at "
               f"{mark['time']}: {mark['reason']}"
               + (f"; beyond the runbook §9 limit of {RESUBMIT_LIMIT} resubmissions"
                  if mark.get("beyond_limit") else "")
               + (f"; {_uncounted_note(uncounted)}" if uncounted is not None else ""))
    elif status == "running" and where is not None:
        why = f"resumed from {where}{at}"
    elif status == "running" and _ran(m) and is_training:
        why = "started again from update 0 without a resume point"
    unrecorded: list[dict] = []
    if status == "running" and is_training:
        # Retire what this start trains over again, then rename every
        # retired file aside, all before the move: a start that cannot set a
        # file aside does not run, so it never overwrites one a protocol run
        # read. A fresh start of a run that ran also renames aside the
        # checkpoint files the store never recorded (round 13 item 3).
        cks = m.get("checkpoints") or {}
        retire, retire_why = [], None
        if where is not None and resume_update is not None:
            retire = sorted(k for k, v in cks.items() if v.get("update") is not None
                            and int(v["update"]) > int(resume_update))
            retire_why = (f"the run resumed from {where} at u{int(resume_update)}, before "
                          "the update the file was written at, so the continuation writes "
                          "it again")
        elif where is None and _ran(m):
            retire = sorted(cks)
            retire_why = "started again from update 0 without a resume point"
        if retire:
            run_readers = readers_of(rid, retire, pm=m, runs_dir=d.parent)
            _retire_checkpoints(m, t, retire_why, retire, run_readers)
            atomic_write_json(d / MANIFEST, m)
            why += (f"; its recorded checkpoints {retire} are retired"
                    + (f", written after u{int(resume_update)}" if where is not None else "")
                    + _superseded_note(run_readers))
        try:
            _set_aside_retired(d, m)
            if where is None and _ran(m):
                unrecorded = _set_aside_unrecorded(d, m)
        except OSError as exc:
            _retired_rename_refused(d, m, exc, job)
        if unrecorded:
            why += (f"; checkpoint files it never recorded are renamed aside: "
                    f"{[Path(r['from']).name for r in unrecorded]}")
    # A start from update 0 out of planned is a new attempt: a finish request
    # left from an earlier one would end it after its first update (round 15
    # item 2). A request cannot be written while a run is planned, so every
    # request found then is from an earlier attempt. A link that takes over
    # a running training from update 0 (its last link died before a resume
    # point) is the same attempt, and its request stays (round 16 item 4).
    stale_finish = (_stale_finish_request(d)
                    if status == "running" and is_training and where is None
                    and old == "planned" else None)
    if stale_finish is not None:
        note = (f"its finish request (by {stale_finish.get('who')} at "
                f"{stale_finish.get('time')}) was about an earlier attempt and is removed")
        why = f"{why}; {note}" if why else note
    cleared = aside = refreshed = None
    if replan:
        notes = []
        if override is not None and override["cap"] == "PARENT_CHANGED_LIMIT":
            notes.append(f"beyond PARENT_CHANGED_LIMIT ({override['limit']} re-plans after "
                         f"parent_changed ends in a row; this follows end number "
                         f"{override['ends']}), by {override['by']}")
        elif override is not None:
            notes.append(f"beyond the limit of {override['limit']} resubmissions "
                         f"({override['cap']}; this is number {override['resubmission']}), "
                         f"by {override['by']}")
        if uncounted is not None:
            notes.append(_uncounted_note(uncounted))
        if sup is not None:
            mode = os.stat(d).st_mode
            if not mode & stat.S_IWUSR:
                os.chmod(d, mode | stat.S_IWUSR)
            aside = _set_results_aside(d, m, t, sup)
            notes.append(f"superseded: {sup['reason']}; not a resubmission (runbook §9)"
                         + (f"; its files are set aside in {aside}" if aside else ""))
        if retire_at_plan:
            retired = _retire_checkpoints(m, t, "planned again with no resume point, so "
                                          "it starts from update 0", None, readers, ack)
            if retired:
                notes.append(f"it has no resume point, so it starts from update 0 and its "
                             f"recorded checkpoints {retired} are retired"
                             + _superseded_note(readers))
        cleared = _clear_parent_sha(m)
        if cleared is not None:
            notes.append(cleared[1])
        refreshed = _refresh_config_sha(m)
        if refreshed is not None:
            notes.append(refreshed[2])
        why = "; ".join(notes) or None
    if why is not None:
        reason = f"{reason}; {why}" if reason else why
    if status == "running":
        _record_parent_sha(m)
        m["started"] = m["started"] or t
        m["ended"] = None
        if job and job not in m["slurm_jobs"]:
            m["slurm_jobs"].append(str(job))
        m["host"] = host or m["host"]
        m["gpu"] = gpu or m["gpu"]
    elif status == "complete":
        gone = _parent_record_gone(m)
        if gone is not None:
            why = f"parent checkpoint retired during the run: {gone}"
            set_status(d, "failed", reason=why, env_steps=env_steps, job=job,
                       cause="parent_retired")
            raise ParentRetired(f"{rid} did not end complete: {why}. It ended failed; plan "
                                f"it again on the new attempt (`pm plan --rerun {rid} "
                                "--reason TEXT`)")
        m["ended"] = t
    elif status in STOPPED:
        m["ended"] = t
    if env_steps is not None:
        m["env_steps"] = int(env_steps)
    fin = None if finish is None else _finish_record(finish, m.get("env_steps"), t)
    if fin is not None:
        note = (f"finished early on a person's request (pm finish by {fin['who']} at "
                f"{fin['time']}: {str(fin['reason'])[:300]}), at {fin['env_steps']} "
                f"environment steps")
        reason = f"{reason}; {note}" if reason else note
        m["finish"] = fin
    if status == "complete" and is_training:
        m["end_reason"] = None if end_reason is None else str(end_reason)
    # Round 16 item 1: the parent_changed end past the backstop says so.
    pc_ends = (parent_changed_streak({"history": [*m["history"],
                                                  {"status": status, "cause": cause}]})
               if status in STOPPED and cause == "parent_changed" else 0)
    if pc_ends > PARENT_CHANGED_LIMIT:
        note = _parent_changed_cap_note(m, pc_ends)
        reason = f"{reason}; {note}" if reason else note
    m["status"], m["reason"], m["end_cause"] = status, reason, cause
    entry = {"status": status, "time": t, "reason": reason,
             "job": str(job) if job else None,
             "env_steps": None if env_steps is None else int(env_steps)}
    if cause is not None:
        entry["cause"] = cause
    if pc_ends > PARENT_CHANGED_LIMIT:
        entry["parent_changed_limit"] = {"ends": pc_ends, "limit": PARENT_CHANGED_LIMIT}
    if fin is not None:
        entry["finish"] = fin
    if end_reason is not None:
        entry["end_reason"] = str(end_reason)
    if stale_finish is not None:
        entry["finish_request_cleared"] = stale_finish
    if status == "running" and where is not None:
        entry["resumed_from"] = {"path": where, "update": (
            None if resume_update is None else int(resume_update))}
    if unrecorded:
        entry["unrecorded_set_aside"] = unrecorded
    if override is not None:
        entry["beyond_limit"] = override
    if uncounted is not None:
        entry[uncounted] = {**answered, "reason": str(answered["reason"])[:300]}
    if sup is not None:
        entry["superseded"] = {k: sup[k] for k in ("training", "name", "sha256", "retired",
                                                   "why")}
        entry["by"] = _who()
        if aside is not None:
            entry["results_set_aside"] = aside
        if m.get("validation") is not None:
            entry["validation"] = m["validation"]
        m["validation"] = None
    if ack:
        entry["supersede_dependents"] = ack
    if cleared is not None:
        entry["parent_checkpoint_sha256_cleared"] = cleared[0]
    if refreshed is not None:
        entry["checkpoint_sha256_refreshed"] = {"from": refreshed[0], "to": refreshed[1]}
    if mark is not None:
        entry["resume"] = {"from": where, "by": mark["by"],
                           "job": mark.get("job"), "time": mark["time"],
                           "reason": mark["reason"]}
        if mark.get("beyond_limit"):
            entry["resume"]["beyond_limit"] = mark["beyond_limit"]
    m["history"].append(entry)
    atomic_write_json(d / MANIFEST, m)
    if mark is not None:
        with contextlib.suppress(FileNotFoundError):
            (d / RESUME_MARK).unlink()
    if stale_finish is not None:
        with contextlib.suppress(FileNotFoundError):
            (d / FINISH_REQUEST).unlink()
    if replan and is_training:
        _set_aside_retired(d, m)
    if status == "complete":
        make_readonly(d)
    return m


# ---------------------------------------------------------------------------
# Resuming a failed or killed run: an explicit, logged decision
# ---------------------------------------------------------------------------

RESUME_MARK = "resume.mark"


# A training's start that cannot rename a retired file aside is RetiredFileBusy
# this many times in a row; the next such start fails the run.
RETIRED_RENAME_REFUSALS = 3


def _retired_rename_refused(d: Path, m: dict, exc: OSError, job: str | None):
    """A training's move to running could not rename a retired file, or a
    checkpoint file it never recorded (``_set_aside_unrecorded``), aside
    (``exc``): log the refusal in a history entry at the current status,
    counted among the refusals in a row at the end of the history
    (``_streak``: a contract re-stamp between them does not end it), and raise
    RetiredFileBusy; once RETIRED_RENAME_REFUSALS came in a row, raise
    RetiredRenameFailed instead, writing nothing, so the trainer fails the
    run (cause ``retired_rename``)."""
    rid, status = m["run_id"], m["status"]
    n = _streak(m, "retired_rename_refused")
    pending = [e.get("name") for e in m.get("retired_checkpoints") or []
               if "retired_path" not in e]
    what = (f"the retired checkpoints {pending}" if pending else
            "a checkpoint file it never recorded")
    if n >= RETIRED_RENAME_REFUSALS:
        raise RetiredRenameFailed(
            f"{rid}: this start could not rename {what} aside "
            f"({exc}), after {n} starts in a row were refused for the same reason "
            f"(RETIRED_RENAME_REFUSALS = {RETIRED_RENAME_REFUSALS}); the run fails, since "
            "the new attempt must not overwrite an earlier attempt's file") from exc
    why = (f"a start was refused: it could not rename {what} "
           f"aside ({exc}); the run is left {status} for the next link to try again "
           f"(refusal {n + 1} of {RETIRED_RENAME_REFUSALS} in a row before a start fails "
           "the run)")
    m["history"].append({"status": status, "time": now_iso(), "reason": why,
                         "job": str(job) if job else None, "env_steps": None,
                         "retired_rename_refused": n + 1})
    atomic_write_json(d / MANIFEST, m)
    raise RetiredFileBusy(f"{rid}: {why}") from exc


# Round 13 item 8: a planned protocol run whose move to running a check
# refuses (a StoreError other than RunBusy from set_status, such as a parent
# file that is not the one its training recorded) stays planned for the next
# start to try again, and B6's driver logs each refusal (refuse_start). Once
# START_REFUSALS came in a row, the next one ends the run failed with cause
# "refused"; only a person plans it again (`pm plan --rerun`).
START_REFUSALS = 3


def _streak(m: Mapping, key: str) -> int:
    """How many history entries with ``key`` come in a row at the end of
    ``m``'s history, passing over the entries that record something without
    moving the run (NOTE_ENTRIES: a contract re-stamp between two refusals
    does not end their streak); 0 after any other entry."""
    n = 0
    for e in reversed(m.get("history") or []):
        if key in e:
            n += 1
        elif not any(k in e for k in NOTE_ENTRIES):
            break
    return n


def start_refusals(m: Mapping) -> int:
    """How many starts in a row the store refused at the end of ``m``'s
    history (entries with ``start_refused``, ``refuse_start``), passing
    over NOTE_ENTRIES (a contract re-stamp); 0 after any other entry."""
    return _streak(m, "start_refused")


def refuse_start(run: str | os.PathLike, reason: str, job: str | None = None) -> dict:
    """Log that planned protocol run ``run``'s move to running was refused
    (``reason``, the refusal's message) and return the manifest. The
    history gains an entry at planned with ``start_refused``, the count of
    refusals in a row (``start_refusals``), and the run is left planned. A
    refusal after START_REFUSALS in a row moves it to failed instead, with
    cause ``refused`` and the reason naming the count. StoreError for a run
    that is not a planned protocol run, or an empty reason."""
    if not (isinstance(reason, str) and reason.strip()):
        raise StoreError(f"{run}: a refused start needs the refusal's message")
    d = run_path(run)
    m = read_manifest(d)
    rid = m["run_id"]
    if m["status"] != "planned" or shape_of(m) != "protocol":
        raise StoreError(f"{rid} is a {m['status']} {shape_of(m)} run; only a planned "
                         "protocol run's refused start is logged")
    n = start_refusals(m)
    what = reason.strip()[:2000]
    if n >= START_REFUSALS:
        return set_status(d, "failed", job=job, cause="refused", reason=(
            f"its move to running was refused {n + 1} times in a row (START_REFUSALS = "
            f"{START_REFUSALS}); the run fails, and a person plans it again (`pm plan "
            f"--rerun {rid} --reason TEXT`). The last refusal: {what}"))
    m["history"].append({
        "status": "planned", "time": now_iso(), "job": str(job) if job else None,
        "env_steps": None, "start_refused": n + 1,
        "reason": (f"a start was refused: {what}; the run is left planned for the next "
                   f"start to try again (refusal {n + 1} of {START_REFUSALS} in a row "
                   "before a refusal fails the run)")})
    atomic_write_json(d / MANIFEST, m)
    return m


# History entries that record something at the run's current status
# without moving it: a refused start's rename (``retired_rename_refused``),
# a contract re-stamp (``contract_restamped``, ``reinstall_contract``), a
# signal end relabelled as a person's stop (``stop_relabeled``,
# ``relabel_stopped``, B7 round 17) and a finish request file a running
# training could not read (``finish_request_unreadable``,
# ``TrainingHook.finish_requested``, round 16 item 5). resume_mark_answers
# passes over them, and so do the refusal counts (``_streak``:
# start_refusals and the retired-rename count) and parent_changed_streak.
NOTE_ENTRIES = ("retired_rename_refused", "contract_restamped", "stop_relabeled",
                "finish_request_unreadable")


def resume_mark_answers(m: Mapping) -> dict:
    """The failure a resume mark for run ``m`` must answer (its ``answers``,
    ``mark_resume``): status, time and reason of the run's last history
    entry, not counting the entries that record something without moving
    the run (NOTE_ENTRIES: a refused start's rename, a contract re-stamp),
    which leave the failure the mark answered in place. The store compares
    a mark with this (set_status, the validator); a launcher deciding
    whether a mark answers the run's failure should too, not compare it
    with the last history entry."""
    last = next((e for e in reversed(m["history"])
                 if not any(k in e for k in NOTE_ENTRIES)),
                m["history"][-1])
    return {"status": last.get("status"), "time": last.get("time"),
            "reason": last.get("reason")}


def mark_resume(run: str | os.PathLike, reason: str, beyond_limit: bool = False) -> dict:
    """Decide that a failed or killed training may run again from its resume
    point (`pm resume RUN --reason TEXT`); return the mark.

    Writes a one-shot mark in the run directory naming who decided, when and
    why, and which failure it answers. The next start that continues the run
    from its resume point consumes it, and the history entry of that move to
    running records it (``set_status``). A failure after that needs a new
    mark. A code error is not resubmitted without one (runbook §9.3); the
    watchdog (B8) may write a mark for a cause it classifies as transient. A
    run left running by a dead link needs no mark. Refuses a run that is not
    failed or killed, a protocol run (planned again instead, `pm plan
    --rerun`), an empty reason, a second mark for the same failure, and a run
    already resubmitted RESUBMIT_LIMIT times after it stopped (runbook §9)
    unless a person passes ``beyond_limit`` (`--beyond-limit`): the mark then
    records who went beyond the limit, and so does the continuation's
    history entry. The watchdog never passes it. A run killed by a person's
    stop (cause ``stopped``, round 15 item 1) is resumed whatever its count,
    ``beyond_limit`` is refused for it, and the continuation's entry is
    marked ``stopped``, so the resume counts toward no cap.
    """
    if not (isinstance(reason, str) and reason.strip()):
        raise StoreError("pm resume needs a reason (runbook §7.3: reruns are logged)")
    d = run_path(run)
    m = read_manifest(d)
    if shape_of(m) != "training":
        raise StoreError(f"{m['run_id']} is a {shape_of(m)} run; a failed or killed "
                         "protocol run is planned again (pm plan --rerun)")
    if m["status"] not in STOPPED:
        raise StoreError(f"{m['run_id']} is {m['status']}; pm resume answers a failed "
                         "or killed run (a run a dead link left running needs none)")
    # A killed end whose cause is stopped (a person's pm stop, round 15 item
    # 1) is resumed whatever the count, and the resume counts toward no cap.
    override = None if _uncounted_end(m, beyond_limit) else _override(m, beyond_limit)
    failure = resume_mark_answers(m)
    old = _read_mark(d)
    if old is not None and old.get("answers") == failure:
        raise StoreError(f"{m['run_id']} already has a resume mark for this failure, by "
                         f"{old.get('by')} at {old.get('time')}: {old.get('reason')}")
    mark = {"run_id": m["run_id"], "reason": reason.strip(), "by": _who(),
            "job": os.environ.get("SLURM_JOB_ID") or None, "time": now_iso(),
            "answers": failure}
    if override is not None:
        mark["beyond_limit"] = override
    atomic_write_json(d / RESUME_MARK, mark)
    return mark


def _read_mark(d: Path) -> dict | None:
    try:
        rec = json.loads((d / RESUME_MARK).read_text())
    except FileNotFoundError:
        return None
    except ValueError as exc:
        raise StoreError(f"{d / RESUME_MARK} is not JSON ({exc})") from None
    return rec if isinstance(rec, dict) else None


def relabel_stopped(run: str | os.PathLike, reason: str, job: str | None = None) -> dict:
    """Relabel killed run ``run``'s end from cause ``signal`` to cause
    ``stopped``, because a person's stop sent that signal (`pm stop`,
    launcher.person_stop), and return the manifest (B7 round 17 item 10, the
    round 15 review's S1). A protocol driver catches the SIGTERM that a
    worker sends for a stop and records killed with cause ``signal`` before
    the worker reads why. That end would count toward KILL_LIMIT, and a
    stopped end counts toward no cap (UNCOUNTED_CAUSES). The manifest's
    ``end_cause`` becomes ``stopped`` and its ``reason`` becomes ``reason``.
    The history gains an entry at killed with ``stop_relabeled`` (one of
    NOTE_ENTRIES), which holds the cause and reason it replaced, so
    resume_mark_answers still answers the end itself. The caller decides
    that the stop sent the signal; the store checks only the end. A run
    already killed with cause stopped comes back unchanged. StoreError for
    an empty reason, a run that is not killed, and a killed run whose cause
    is not signal."""
    if not (isinstance(reason, str) and reason.strip()):
        raise StoreError(f"{run}: relabelling an end as a person's stop needs the stop's "
                         "reason")
    d = run_path(run)
    m = read_manifest(d)
    rid, cause = m["run_id"], end_cause(m)
    if m["status"] == "killed" and cause == "stopped":
        return m
    if m["status"] != "killed" or cause != "signal":
        raise StoreError(f"{rid} is {m['status']}" + (f" with cause {cause}" if cause else "")
                         + "; only a killed run whose cause is signal is relabelled as a "
                         "person's stop")
    old = m.get("reason")
    m["end_cause"], m["reason"] = "stopped", reason.strip()[:2000]
    m["history"].append({
        "status": "killed", "time": now_iso(), "job": str(job) if job else None,
        "env_steps": None, "cause": "stopped",
        "reason": (f"the signal that ended it came from a person's stop, so its cause is "
                   f"stopped, not signal: {reason.strip()[:2000]}"),
        "stop_relabeled": {"cause": cause, "reason": old}})
    atomic_write_json(d / MANIFEST, m)
    return m


# ---------------------------------------------------------------------------
# A person's finish: ending a training early on purpose (round 15 item 2)
# ---------------------------------------------------------------------------

# `pm stop` marks a training killed, and the store tests none of a killed
# training's checkpoints. Ending a training early on purpose (a main arm at
# flat, the pilot at 48 h of training, runbook §0.4 12-04) takes a finish
# instead: a person writes a finish request into the run directory
# (``request_finish``), the trainer reads it at each update boundary
# (``TrainingHook.finish_requested``) and ends there as --stop_at_gate_n ends
# (resume point, navigate_final.pt, complete), and ``TrainingHook.finish``
# records the finish in the manifest (``finish``) and in the history entry of
# the move to complete. The request stays in the run directory as the record
# the validator compares with (``_finish_problems``).
FINISH_REQUEST = "finish_request.json"
# The trainer's end reason when a finish request ended it (train_navigate's
# done_reason); only then does TrainingHook.finish record the finish.
FINISH_END_REASON = "finish_requested"
# What a finish record copies from the request; the validator compares them.
FINISH_FIELDS = ("who", "time", "reason")


def finish_refusal(contract_kind: str | None) -> str | None:
    """Why a training of contract kind ``contract_kind`` cannot end on a
    person's finish, or None if it can. The contract decides: a kind that
    trains nothing (iw-transplant) has nothing to finish; a kind with no
    step targets (``budget`` false: ictx-decode-pretrain) has its length
    pinned in its record; a kind whose config pins ``stop_at_env_steps``
    stops where the contract says (ictx-ppo-train: null, no early stop, to
    the cap; ictx-ppo-tune: exactly 16M). ictx-train, ictx-aided-train,
    iw-pretrain and meta-train pin no stop (the runbook's "until flat or
    160M"), and a run with no contract kind (smoke, regression) has no pin."""
    if contract_kind is None:
        return None
    spec = contract.load()["kinds"].get(contract_kind)
    if spec is None:
        return f"{contract_kind} is not a contract kind"
    if spec.get("stage") != "train":
        return f"{contract_kind} is not a training kind"
    if "learner" in spec and spec["learner"] is None:
        return (f"a {contract_kind} training trains nothing, so it has nothing to "
                "finish early")
    if spec.get("budget") is False or spec.get("env_steps") == 0:
        steps = ((spec.get("record") or {}).get("values") or {}).get("steps")
        return (f"a {contract_kind} training has no step targets, and the contract pins "
                "its length" + (f" ({steps} steps in its record)" if steps else ""))
    cfg = spec.get("config") or {}
    if "stop_at_env_steps" in cfg:
        stop = cfg["stop_at_env_steps"]
        return (f"the contract pins where a {contract_kind} training stops: "
                + ("no early stop, it trains to the cap (stop_at_env_steps null)"
                   if stop is None else
                   f"at exactly {stop} environment steps (stop_at_env_steps)"))
    return None


def _count(v) -> int | None:
    """A non-negative integer count, or None for anything else. A float
    with no fractional part (5000.0, as a JSON writer other than Python's
    may write 5000) reads as its int (round 18 N8); a bool is no count."""
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    return v if isinstance(v, int) and not isinstance(v, bool) and v >= 0 else None


# The heartbeat's counts (Heartbeat.beat, TrainingHook.start's carry).
HEARTBEAT_COUNTS = (("update", "env_steps"), ("attempt_update", "attempt_env_steps"))


def _read_heartbeat(d: Path, counts: bool = True) -> dict | None:
    """Run directory ``d``'s heartbeat record, or None when there is no
    heartbeat file. StoreError, saying why, when the file exists but cannot
    be read, is not UTF-8 JSON (round 19 S1: a UnicodeDecodeError too), is
    not a JSON object, or, with ``counts``, holds a count field
    (HEARTBEAT_COUNTS) that is set and is not a count. Without ``counts``
    such a field is left in the record (``heartbeat_reached`` reads it as no
    count)."""
    p = d / HEARTBEAT
    try:
        raw = p.read_bytes()
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise StoreError(f"{p} could not be read ({exc!r})") from None
    try:
        hb = json.loads(raw.decode("utf-8"))
    except ValueError as exc:
        raise StoreError(f"{p} is not JSON ({exc})") from None
    if not isinstance(hb, dict):
        raise StoreError(f"{p} is not a JSON object")
    if counts:
        for k in (k for pair in HEARTBEAT_COUNTS for k in pair):
            if hb.get(k) is not None and _count(hb[k]) is None:
                raise StoreError(f"{p} holds {k} {hb[k]!r}, which is not a count")
    return hb


def _reached_in(hb: Any) -> dict | None:
    """``heartbeat_reached`` of the heartbeat record ``hb``; None when it is
    not a dict or holds no count."""
    if not isinstance(hb, dict):
        return None
    pairs = [(_count(hb.get(u)), _count(hb.get(s))) for u, s in HEARTBEAT_COUNTS]
    pairs = [p for p in pairs if p[1] is not None]
    if not pairs:
        return None
    update, steps = max(pairs, key=lambda p: p[1])
    return {"update": update, "env_steps": steps, "time": hb.get("time"),
            "job": hb.get("job"), "state": hb.get("state")}


def heartbeat_reached(run: str | os.PathLike) -> dict | None:
    """The most a training's current attempt has reached, as its heartbeat
    says, or None when the heartbeat is missing, unreadable or holds no
    count: ``update`` and ``env_steps``, from the heartbeat's own counts or
    from the counts an earlier link of the attempt reached
    (``attempt_update``, ``attempt_env_steps``, which TrainingHook.start
    carries over), whichever has more environment steps; and the
    heartbeat's ``time``, ``job`` and ``state``. Round 17 S1: a finish
    request holds this count, and the run does not finish below it.
    request_finish reads the heartbeat itself and refuses when it exists
    but cannot be read (round 18). This reader stays lenient: a count field
    that is not a count reads as no count, so a good pair beside a bad
    field is still returned, as before round 18 (round 19 nit 2).

    How fresh: the hook writes the heartbeat at its start, at once on the
    first beat that carries a count (round 18), and then at most every
    ``every_s`` (HEARTBEAT_EVERY_S, 120 s), from the update loop or from its
    thread. So while the trainer lives, the heartbeat's own count is at most
    ``every_s`` behind the live one and never ahead of it. The carried
    count can be ahead of the current link's: a link that took over from
    update 0 trains back to it. After the trainer dies the file keeps its
    last count. The write is a rename, so the file is never half written.
    A start from update 0 out of planned writes a heartbeat with no count."""
    try:
        return _reached_in(_read_heartbeat(run_path(run), counts=False))
    except StoreError:
        return None


def finish_request(run: str | os.PathLike) -> dict | None:
    """The finish request in run ``run``'s directory (``request_finish``),
    or None. StoreError for a file that is not a request (it needs
    FINISH_FIELDS as text, and an ``env_steps_at_request`` that is a
    non-negative integer when it is set; a float with no fractional part
    reads as its int, round 18 N8); an OSError other than a missing file is
    the caller's."""
    p = run_path(run) / FINISH_REQUEST
    try:
        text = p.read_text()
    except FileNotFoundError:
        return None
    try:
        rec = json.loads(text)
    except ValueError as exc:
        raise StoreError(f"{p} is not JSON ({exc})") from None
    if not isinstance(rec, dict) or not all(
            isinstance(rec.get(k), str) and rec[k].strip() for k in FINISH_FIELDS):
        raise StoreError(f"{p} is not a finish request: it needs {list(FINISH_FIELDS)} "
                         "as text")
    steps = rec.get("env_steps_at_request")
    if steps is not None:
        if _count(steps) is None:
            raise StoreError(f"{p} is not a finish request: its env_steps_at_request "
                             f"{steps!r} is not a count of environment steps")
        rec["env_steps_at_request"] = _count(steps)
    return rec


def request_finish(run_id: str | os.PathLike, *, who: str, reason: str) -> dict:
    """A person decides that training ``run_id`` ends early, complete, with
    testable checkpoints (`pm finish RUN --reason TEXT`, B7 round 17); return
    the request. Writes FINISH_REQUEST into the run directory: who, why, when
    (UTC), the account and host that wrote it, the Slurm job if any, the
    run's status, and the most its current attempt has reached as its
    heartbeat says (``heartbeat_reached``): ``update_at_request`` and
    ``env_steps_at_request``, and ``heartbeat_at_request`` (the heartbeat's
    time, job and state). The counts are None when no heartbeat with a
    count has been written yet. The hook writes one at once on the first
    beat that carries a count (round 18), so None means the attempt is at
    update 0 and no progress can be lost, or the first counted write
    failed: a failed write counts as the write, the next try is
    ``every_s`` (120 s) later, and until then a request reads the start's
    record, which has no count, and the run ends at its next update
    boundary (round 19 nit 1). They are also None when the run has no
    heartbeat file at all (a hook whose every write failed).

    The trainer ends the run at the first update boundary where its
    environment steps reach ``env_steps_at_request`` (at once when it is
    None): it writes its resume point and navigate_final.pt and ends
    complete, as --stop_at_gate_n ends it (train_navigate). So the run never
    finishes below the progress the person saw (round 17 S1). A running
    training past the count ends at its next update boundary. On a training
    between links, or a failed or killed one that is resumed later
    (``mark_resume``), the request waits: the next link that continues the
    run ends it as soon as it is at the count, with no further update if its
    resume point is there already. A link that takes over a running
    training from update 0 (its last link died before a resume point) keeps
    the request (round 16 item 4) and trains back to the count before it
    ends the run. A start from update 0 out of planned (a fresh plan, or a
    re-plan with no resume point) is a new attempt: it removes the request,
    and its history entry keeps it (``finish_request_cleared``). A re-plan
    that keeps its resume point continues out of planned: the request stays
    and the continuation trains back to the count (round 18 N3). A request
    ends the run only if the trainer acts on it: a run that ends on its own
    first (its last step target, its budget, its gate, the end of its
    schedule, which train_navigate checks before the request) records no
    finish (round 16 item 3), and the validator warns that the request is
    left over.

    Refuses: a run that is not a training; an empty ``who`` or ``reason``; a
    planned training (nothing to finish) or a complete one; a training whose
    contract kind pins its stop (``finish_refusal``); a second request; and
    a run whose heartbeat file exists but cannot be read or holds no valid
    record (``_read_heartbeat``: an NFS error, say), which records nothing
    and asks to try again (round 18), since a request without the count
    could finish the run below the progress the person saw. Trainings on
    code before round 15 never read the request."""
    for name, text in (("who", who), ("reason", reason)):
        if not (isinstance(text, str) and text.strip()):
            raise StoreError(f"pm finish needs a {name} (runbook §7.3: decisions are "
                             "logged)")
    d = run_path(run_id)
    m = read_manifest(d)
    rid = m["run_id"]
    if shape_of(m) != "training":
        raise StoreError(f"{rid} is a {shape_of(m)} run; only a training ends on a "
                         "person's finish")
    if m["status"] not in ("running", *STOPPED):
        raise StoreError(f"{rid} is {m['status']}; a finish ends a training that has "
                         "started and not yet ended complete")
    why = finish_refusal((m.get("contract") or {}).get("kind"))
    if why is not None:
        raise StoreError(f"{rid} cannot be finished early: {why}. `pm stop` ends it "
                         "killed instead, and the store then tests none of its checkpoints")
    old = finish_request(d)
    if old is not None:
        raise StoreError(f"{rid} already has a finish request, by {old['who']} at "
                         f"{old['time']}: {old['reason']}")
    # Round 17 S1: the count comes from the heartbeat, not the manifest,
    # which holds the count at the run's last status move (None after a
    # start from update 0, and an earlier attempt's after a fresh start).
    # Round 18: a heartbeat file that cannot be read refuses the request.
    # Read as no count, it would let the run finish at once.
    try:
        hb = _reached_in(_read_heartbeat(d))
    except StoreError as exc:
        raise StoreError(f"{rid}: {exc}. A finish request holds the count the run has "
                         "reached, which the heartbeat says; nothing was recorded, try "
                         "again") from None
    rec = {"run_id": rid, "who": who.strip(), "reason": reason.strip()[:2000],
           "time": now_iso(), "written_by": _who(),
           "job": os.environ.get("SLURM_JOB_ID") or None,
           "status_at_request": m["status"],
           "update_at_request": None if hb is None else hb["update"],
           "env_steps_at_request": None if hb is None else hb["env_steps"],
           "heartbeat_at_request": None if hb is None else {
               k: hb[k] for k in ("time", "job", "state")}}
    atomic_write_json(d / FINISH_REQUEST, rec)
    return rec


def _finish_record(req: Mapping, env_steps: int | None, t: str) -> dict:
    """The finish record of a training that ended complete at time ``t``
    after request ``req``: the request's who, time and reason, its writer and
    job, the environment steps at the end and the update (``req``'s
    ``update``, which TrainingHook.finish adds), and the end time."""
    update = req.get("update")
    return {**{k: req.get(k) for k in FINISH_FIELDS},
            "written_by": req.get("written_by"), "job": req.get("job"),
            "env_steps": None if env_steps is None else int(env_steps),
            "update": None if update is None else int(update), "finished": t}


def _stale_finish_request(d: Path) -> dict | None:
    """At a training's start from update 0: the finish request in its
    directory, which was about an earlier attempt (set_status records it in
    the history entry and then removes the file), or None."""
    try:
        return finish_request(d)
    except StoreError:
        return {"unreadable": (d / FINISH_REQUEST).read_text(errors="replace")[:2000]}


def _finish_problems(d: Path, m: Mapping) -> list[str]:
    """A complete training that ended on a person's finish (``finish`` in
    its manifest): its kind allows one (``finish_refusal``), the request is
    in the run directory with the record's who, time and reason, and the
    record's environment steps are the run's."""
    fin = m.get("finish")
    if fin is None:
        return []
    try:
        shape = shape_of(m)
    except StoreError:
        shape = None
    if shape != "training":
        return [f"a finish record on a {shape} run; only a training ends on a person's "
                "finish"]
    out = []
    why = finish_refusal((m.get("contract") or {}).get("kind"))
    if why is not None:
        out.append(f"it ended on a person's finish, but {why}")
    try:
        req = finish_request(d)
    except StoreError as exc:
        out.append(str(exc))
    else:
        if req is None:
            out.append(f"it ended on a person's finish, but its directory has no "
                       f"{FINISH_REQUEST}")
        else:
            differ = [f"{k} ({fin.get(k)!r} in the record, {req.get(k)!r} in the request)"
                      for k in FINISH_FIELDS if fin.get(k) != req.get(k)]
            if differ:
                out.append(f"its finish record differs from {FINISH_REQUEST}: {differ}")
    if fin.get("env_steps") != m.get("env_steps"):
        out.append(f"its finish record says {fin.get('env_steps')} environment steps, the "
                   f"manifest {m.get('env_steps')}")
    return out


def _finish_warnings(d: Path, m: Mapping) -> list[str]:
    """A finish request in a complete training that ended without it: it
    ended on its own (or the request came after its last update). A finish
    record with fewer environment steps than its request's
    ``env_steps_at_request``: the run finished below the progress the
    person saw (round 17 S1)."""
    if m.get("status") != "complete":
        return []
    fin = m.get("finish")
    try:
        req = finish_request(d)
    except StoreError as exc:
        return [] if fin is not None else [str(exc)]       # a record: _finish_problems
    if req is None:
        return []
    if fin is None:
        return [f"{FINISH_REQUEST} by {req['who']} at {req['time']} is left over: the run "
                "ended complete without it"]
    want, got = req.get("env_steps_at_request"), _count(fin.get("env_steps"))
    if want is not None and got is not None and got < want:
        return [f"its finish record has {got} environment steps, fewer than the {want} its "
                f"run had reached when {req['who']} asked at {req['time']} "
                f"({FINISH_REQUEST}: env_steps_at_request): it finished below the progress "
                "the person saw"]
    return []


def _resume_mark_for(d: Path, m: Mapping, resume_from) -> dict:
    """The resume mark that lets failed or killed ``m`` run again from
    ``resume_from``; StoreError naming `pm resume` otherwise."""
    rid, status = m["run_id"], m["status"]
    where = None if resume_from is None else os.path.abspath(resume_from)
    if where is None or not os.path.isfile(where):
        raise StoreError(
            f"{rid} is {status} ({str(m.get('reason'))[:300]}); it runs again only "
            "as a continuation from its resume point (--continue_from), "
            + ("and none was given" if where is None else f"and {where} does not exist")
            + ", or after it is planned again (pm plan --rerun)")
    mark = _read_mark(d)
    cmd = f"pm resume {rid} --reason \"...\""
    if mark is None:
        raise StoreError(f"{rid} is {status} ({str(m.get('reason'))[:300]}); running it "
                         f"again is a decision: record it with `{cmd}` first")
    failure = resume_mark_answers(m)
    if mark.get("answers") != failure:
        raise StoreError(f"{rid}: its resume mark (by {mark.get('by')} at "
                         f"{mark.get('time')}) answers an earlier failure, not this one "
                         f"({status} at {failure['time']}); `{cmd}` again")
    return mark


def _record_parent_sha(m: dict) -> None:
    """At a protocol run's move to running: record the sha256 of its
    checkpoint (the real file, symlinks resolved), or check it against the
    one recorded at its first start. A paper protocol run's file must also
    be the one its parent training recorded, with the same sha256; the time
    the parent recorded it goes in ``parent_checkpoint_record_time``, so a
    file the parent retires and writes again with the same bytes is told
    apart (``superseded``). A paper protocol run does not start on a
    superseded training. A paper training that forks a file (``_fork_file``)
    records it the same way (``_record_fork``).

    A file written again (another sha256 than the parent's record or than
    at the run's first start, or recorded again since then) raises
    ParentChanged, cause ``parent_changed`` (round 14 item 10); every other
    refusal is a StoreError, cause ``refused``. A fork's refusals all stay
    StoreErrors."""
    if _fork_file(m) is not None:
        _record_fork(m)
        return
    ckpt = m.get("parent_checkpoint")
    if shape_of(m) != "protocol" or not isinstance(ckpt, (str, os.PathLike)):
        return
    real = os.path.realpath(ckpt) if os.path.isabs(ckpt) else None
    sha = contract._cached_sha256(real) if real else None
    old = m.get("parent_checkpoint_sha256")
    rerun = (f"; it was written again, so the run ends failed (cause parent_changed): "
             f"load the model again and rerun it (`pm plan --rerun {m['run_id']} "
             "--reason TEXT`)")
    if sha is None:
        if m.get("kind") == "protocol":
            note = ""
            if isinstance(m.get("parent"), str) and real:
                with contextlib.suppress(StoreError, OSError, ValueError):
                    note = _retired_note(read_manifest(m["parent"]), Path(real).name)
            raise StoreError(f"{m['run_id']}: parent_checkpoint {ckpt} does not exist"
                             + (f"; its training {m['parent']} says{note[1:]}"
                                if note else ""))
        return
    if old is not None and old != sha:
        raise ParentChanged(f"{m['run_id']}: parent_checkpoint {ckpt} has sha256 {sha}, "
                            f"not {old}, which it had when the run first started{rerun}")
    if m.get("kind") == "protocol" and isinstance(m.get("parent"), str):
        pm = read_manifest(m["parent"])
        name = Path(real).name
        e = _record_entry(pm, name)
        if e is None:
            raise StoreError(
                f"{m['run_id']}: parent_checkpoint {ckpt} has sha256 {sha}, but its "
                f"training {m['parent']} recorded no sha256 for it"
                + _retired_note(pm, name))
        if e["sha256"] != sha:
            raise ParentChanged(
                f"{m['run_id']}: parent_checkpoint {ckpt} has sha256 {sha}, but its "
                f"training {m['parent']} recorded {e['sha256']}{rerun}")
        was = m.get("parent_checkpoint_record_time")
        if old is not None and was is not None and e.get("time") != was:
            raise ParentChanged(
                f"{m['run_id']}: its training {m['parent']} recorded {name} again at "
                f"{e.get('time')}; the run first started on the one recorded at {was}"
                + _retired_note(pm, name) + rerun)
        up = superseded(pm)
        if up is not None:
            raise StoreError(f"{m['run_id']}: its training {m['parent']} is superseded "
                             f"({up['reason']}); a protocol run does not start on it")
        m["parent_checkpoint_record_time"] = e.get("time")
    m["parent_checkpoint_sha256"] = sha


def _record_fork(m: dict) -> None:
    """At a paper fork's move to running (``_record_parent_sha``): record the
    file it forked as a protocol run records the checkpoint it reads, in
    ``parent``, ``parent_checkpoint`` (the file, symlinks resolved),
    ``parent_checkpoint_sha256`` (the config's, the sha256 of the bytes the
    trainer loaded) and ``parent_checkpoint_record_time`` (when the parent
    recorded the file), so ``readers_of`` and ``superseded`` see the fork.
    The parent must record that file with that sha256 and not be
    superseded; a later link refuses a file the parent recorded again. The
    file's own sha256 is checked before, at TrainingHook.start
    (``_decode_parent_problems``)."""
    parent, path, sha = _fork_file(m)
    real = os.path.realpath(path)
    name = Path(real).name
    try:
        pm = read_manifest(parent)
    except (StoreError, OSError, ValueError) as exc:
        raise StoreError(f"{m['run_id']}: the training it forks, {parent}, cannot be read "
                         f"({exc})") from None
    e = _record_entry(pm, name)
    if e is None or e["sha256"] != sha or not _same_path(e.get("path") or "", real):
        raise StoreError(
            f"{m['run_id']}: it forks {real} with sha256 {sha}, but {parent} records "
            + ("no sha256 for it" + _retired_note(pm, name) if e is None else
               f"{e.get('path')} with sha256 {e['sha256']}"))
    old, was = m.get("parent_checkpoint_sha256"), m.get("parent_checkpoint_record_time")
    if old is not None and was is not None and e.get("time") != was:
        raise StoreError(
            f"{m['run_id']}: {parent} recorded {name} again at {e.get('time')}; the run "
            f"first started on the one recorded at {was}" + _retired_note(pm, name))
    up = superseded(pm)
    if up is not None:
        raise StoreError(f"{m['run_id']}: the training it forks, {parent}, is superseded "
                         f"({up['reason']}); a fork does not start on it")
    m["parent"], m["parent_checkpoint"] = parent, real
    m["parent_checkpoint_sha256"], m["parent_checkpoint_record_time"] = sha, e.get("time")


# ---------------------------------------------------------------------------
# A training's checkpoints, by sha256
# ---------------------------------------------------------------------------

def recorded_checkpoint(m: Mapping, name: str) -> tuple[Path, str] | None:
    """(path, sha256) that training ``m`` recorded for checkpoint file
    ``name``, or None: a registered training's ``registered``
    checkpoint_sha256, a store training's ``checkpoints``
    (``record_checkpoint``)."""
    reg = m.get("registered")
    if reg:
        sha = (reg.get("checkpoint_sha256") or {}).get(name)
        return None if sha is None else (Path(reg.get("source") or "") / name, sha)
    e = (m.get("checkpoints") or {}).get(name)
    return None if not isinstance(e, Mapping) else (Path(e.get("path") or ""), e.get("sha256"))


def record_checkpoint(run: str | os.PathLike, path: str | os.PathLike,
                      update: int | None = None) -> dict:
    """Record the sha256 of a checkpoint a running training just wrote, a
    file a run id can name (``checkpoint_file``: a step target, final, and
    for T1 u<N>), in its run directory or save_dir; return the entry.

    train_navigate calls it (``TrainingHook.record_checkpoint``) after each
    step-target file and navigate_final.pt, the warm-start-only one included.
    A protocol run reads a checkpoint only once its training recorded it, and
    its file must still have the recorded sha256. A file written again (a
    continuation that crossed the same step target) replaces the entry; the
    old one stays under ``previous``.
    """
    d = run_path(run)
    m = read_manifest(d)
    rid = parse_run_id(m["run_id"])
    if rid.shape != "training":
        raise StoreError(f"{m['run_id']} is not a training; only trainings record checkpoints")
    if m["status"] != "running":
        raise StoreError(f"{m['run_id']} is {m['status']}; a checkpoint is recorded by the "
                         "running training that wrote it")
    real = Path(os.path.realpath(path))
    if checkpoint_label(real.name, rid.thread) is None:
        raise StoreError(f"{m['run_id']}: {real.name} is not a checkpoint a run id can name")
    # The directory given and the manifest read, never a path rebuilt from
    # PM_ROOT: a PM_ROOT that differs from where the run directory is would
    # otherwise stop the training at its first step target.
    if not any(_same_path(real.parent, x) for x in _training_dirs_of(d, m)):
        raise StoreError(f"{m['run_id']}: {real} is not in its run directory or save_dir")
    sha = contract._cached_sha256(str(real))
    if sha is None:
        raise StoreError(f"{m['run_id']}: {real} does not exist")
    entry = {"sha256": sha, "path": str(real), "update": update, "time": now_iso()}
    cks = dict(m.get("checkpoints") or {})
    old = cks.get(real.name)
    if old is not None and old.get("sha256") != sha:
        entry["previous"] = [*old.get("previous", []), {k: v for k, v in old.items()
                                                         if k != "previous"}]
    cks[real.name] = entry
    m["checkpoints"] = cks
    atomic_write_json(d / MANIFEST, m)
    return entry


def _checkpoint_problems(m: Mapping) -> list[str]:
    """A store training's recorded checkpoints still have their sha256, and
    so does each retired file where it was renamed aside (never deleted)."""
    if m.get("registered"):
        return []
    out = []
    for name, e in sorted((m.get("checkpoints") or {}).items()):
        got = contract._cached_sha256(str(e.get("path")))
        if got != e.get("sha256"):
            out.append(f"recorded checkpoint {e.get('path')} "
                       + ("no longer exists" if got is None else
                          f"has sha256 {got}, not {e.get('sha256')}, recorded when it was "
                          "written"))
    for e in m.get("retired_checkpoints") or []:
        if not e.get("retired_path"):
            continue
        got = contract._cached_sha256(str(e["retired_path"]))
        if got != e.get("sha256"):
            out.append(f"retired checkpoint {e.get('name')}, renamed aside to "
                       f"{e['retired_path']}, "
                       + ("no longer exists" if got is None else
                          f"has sha256 {got}, not {e.get('sha256')}"))
    return out


def record_code(run_id: str, code: Mapping) -> dict:
    """Write the launch's code (``sha``, ``snapshot``, ``branch``, ``dirty``)
    into a run's manifest and return it.

    ``plan_run`` takes the code only when it first writes a manifest, and
    ``pm plan`` runs before the launch's snapshot exists, so the launcher
    records it here when it submits. The same sha again is a no-op. A
    different sha once one is recorded is refused (a rerun reuses its code),
    and so is a run that is running or complete. A paper run's code must be
    a clean tree (``dirty`` False); smoke and regression runs may record a
    dirty one, which the validator warns about.
    """
    sha = code.get("sha")
    if not (isinstance(sha, str) and sha.strip()):
        raise StoreError(f"{run_id}: record_code needs the code's sha, not {sha!r}")
    dirty = _dirty_problem(validate_run_id(run_id), code)
    if dirty:
        raise StoreError(dirty)
    m = read_manifest(run_id)
    old = (m.get("code") or {}).get("sha")
    if old == sha:
        return m
    if old:
        raise StoreError(f"{run_id} ran code {old}; a rerun reuses its code, not {sha}")
    if m["status"] not in ("planned", "failed", "killed"):
        raise StoreError(f"{run_id} is {m['status']}; its code is recorded before it runs")
    m["code"] = {"sha": sha, "snapshot": code.get("snapshot"), "branch": code.get("branch"),
                 "dirty": code.get("dirty")}
    atomic_write_json(run_path(run_id) / MANIFEST, m)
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


# run.json writes its times with datetime.now(), naive, in the cluster's zone.
RUN_JSON_ZONE = "America/New_York"


def _utc_from_run_json(t: Any, what: str) -> str | None:
    """A run.json time as UTC with its offset. A naive time is read in
    RUN_JSON_ZONE (at a fall-back hour, the first of the two)."""
    if t is None:
        return None
    from zoneinfo import ZoneInfo

    try:
        dt = datetime.fromisoformat(str(t))
    except ValueError as exc:
        raise StoreError(f"run.json's {what} {t!r} is not an ISO time ({exc})") from None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=ZoneInfo(RUN_JSON_ZONE))
    return dt.astimezone(timezone.utc).isoformat(timespec="seconds")


def nameable_checkpoints(src: Path, thread: str) -> list[str]:
    """The files in ``src`` that a run id of ``thread`` can name as its
    checkpoint (``checkpoint_file``): navigate_final.pt, step targets as B13
    labels them, and for T1 navigate_u<N>.pt."""
    out = []
    for f in sorted(src.glob("navigate_*.pt")):
        label = f.name[len("navigate_"):-len(".pt")]
        if label.startswith("s"):
            label = label[1:]
        if checkpoint_file(label, thread) == f.name and f.is_file():
            out.append(f.name)
    return out


def _segment_problems(rj: Mapping, sha: Any) -> list[str]:
    """A resumed run is one run in several segments (run_manifest.resume);
    each must have run the first segment's code from a clean tree."""
    segs = rj.get("segments") or []
    if not isinstance(segs, list):
        return [f"run.json's segments is not a list ({type(segs).__name__})"]
    out = []
    for i, seg in enumerate(segs, 1):
        g = (seg or {}).get("git") or {} if isinstance(seg, Mapping) else {}
        at = seg.get("resumed_at_update") if isinstance(seg, Mapping) else None
        if g.get("dirty") is not False:
            out.append(f"segment {i} (resumed at update {at}) has git dirty "
                       f"{g.get('dirty')!r}, so its sha does not say which code ran")
        if g.get("sha") != sha:
            out.append(f"segment {i} (resumed at update {at}) ran code {g.get('sha')!r}, "
                       f"not the run's {sha}; one store training runs one code")
    return out


def register_finished_training(source_dir: str | os.PathLike) -> dict:
    """Register Agent-HaSH's training in ``source_dir``, which finished before
    the store existed, as the complete store training
    ``T1-agenthash-noxi-s<seed>``; return its manifest.

    Reads ``source_dir/run.json`` and writes nothing inside ``source_dir``.
    The manifest's config is run.json's config, its save_dir is
    ``source_dir`` (the config's save_dir must be that directory), its code
    sha is run.json's git sha, its host comes from run.json, its Slurm jobs
    are the first segment's and every resumed segment's, its started and
    ended are run.json's created and finished read in RUN_JSON_ZONE and
    written in UTC, and its environment steps come from the checkpoint of the
    last update run.json lists. A resumed run (run.json ``segments``) is
    registered only if every segment ran the same sha from a clean tree; a
    dirty tree anywhere is refused. ``registered`` says it was registered
    after the fact: the source, run.json's sha256, the sha256 of every
    checkpoint a T1 run id can name (``nameable_checkpoints``: final, step
    targets, u<N>), each segment's job, update and start, the file the steps
    came from, and the time. The validator checks those files still have
    those hashes. The history goes planned, then complete with that reason;
    nothing ran under the store. The config passes the contract's
    Agent-HaSH groups.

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
    problems += _segment_problems(rj, sha)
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
    started = _utc_from_run_json(rj.get("created"), "created")
    ended = _utc_from_run_json(rj["finished"], "finished")
    segments = [{"resumed_at_update": seg.get("resumed_at_update"),
                 "started": _utc_from_run_json(seg.get("started"), "segment start"),
                 "job": None if seg.get("slurm_job_id") is None else str(seg["slurm_job_id"]),
                 "sha": (seg.get("git") or {}).get("sha")}
                for seg in rj.get("segments") or []]
    steps, steps_from = _registered_steps(src, rj)
    ckpt_sha = {name: file_sha256(src / name)
                for name in nameable_checkpoints(src, REGISTERED_THREAD)}
    plan_run(run_id, "training", {
        "config": dict(cfg),
        "code": {"sha": sha, "snapshot": None, "branch": vcs.get("branch"),
                 "dirty": False},
        "note": f"registered after the fact from {rj_path}"})
    m = read_manifest(run_id)
    t = now_iso()
    reason = f"registered after the fact from {rj_path}; it finished before the store"
    job = rj.get("slurm_job_id")
    jobs = []
    for j in [job] + [seg["job"] for seg in segments]:
        if j is not None and str(j) not in jobs:
            jobs.append(str(j))
    m.update(
        status="complete", reason=reason, started=started, ended=ended,
        host=rj.get("host"), env_steps=steps, slurm_jobs=jobs,
        registered={"after_the_fact": True, "source": str(src),
                    "run_json": str(rj_path), "run_json_sha256": rj_sha,
                    "checkpoint_sha256": ckpt_sha,
                    "segments": segments,
                    "times_read_in": RUN_JSON_ZONE,
                    "env_steps_from": steps_from, "time": t})
    m["history"].append({"status": "complete", "time": t, "reason": reason,
                         "job": str(job) if job else None, "env_steps": steps})
    atomic_write_json(d / MANIFEST, m)
    make_readonly(d)
    return m


def _registered_problems(m: Mapping) -> list[str]:
    """A registered training's checkpoints still have the hashes recorded
    when it was registered, and its final checkpoint is among them."""
    reg = m.get("registered")
    if not reg:
        return []
    shas = reg.get("checkpoint_sha256")
    if not isinstance(shas, Mapping) or "navigate_final.pt" not in shas:
        return ["registered, but its checkpoints' hashes (with navigate_final.pt) are "
                "not recorded"]
    out = []
    for name, want in sorted(shas.items()):
        f = Path(reg.get("source") or "") / name
        got = contract._cached_sha256(str(f))
        if got != want:
            out.append(f"registered checkpoint {f} "
                       + ("no longer exists" if got is None
                          else f"has sha256 {got}, not {want}, recorded at registration"))
    return out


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


# The public name of _GPU: the protocol driver (protocol.execute, B6) records
# the GPU through it. B4/B5 round 10 and later keep this alias.
GPU = _GPU


def this_writer() -> dict:
    """This process as a run's writer: its Slurm job (None outside Slurm), how
    many times Slurm has requeued that job (SLURM_RESTART_COUNT, 0 if never;
    None outside Slurm), host and pid."""
    job = os.environ.get("SLURM_JOB_ID") or None
    restart = None
    if job:
        try:
            restart = int(os.environ.get("SLURM_RESTART_COUNT") or 0)
        except ValueError:
            restart = None
    return {"job": job, "restart": restart, "host": socket.gethostname(),
            "pid": os.getpid()}


class Heartbeat:
    """Writes ``heartbeat.json`` in a run directory, at most every ``every_s``.

    ``beat`` is cheap to call every update: it remembers the latest numbers
    and writes only when ``every_s`` has passed since the last write (or with
    ``force``). The first beat always writes, and so does the first beat
    that brings a step count after a write without one (round 18: a start
    from update 0 writes no count, and a finish request made in the next
    ``every_s`` would read none). Steps per second are measured between
    writes.

    ``start_thread`` adds a daemon thread that writes the latest numbers
    whenever ``every_s`` passes without a write, so a run whose updates take
    longer than that (an in-context lifetime can take many minutes) still
    writes one at least every ``every_s``. Steps per second then reads 0 over
    a window in which no update ended. ``stop_thread`` ends it. A lock keeps
    the thread's writes and the update loop's from interleaving.

    A write that fails with OSError (a full or unmounted disk) is printed to
    stderr and retried ``every_s`` later; it stops neither the thread nor the
    training. A failed first counted write counts as the write too, so the
    record on disk holds no count until the retry (round 19 nit 1).

    ``forget_counts`` drops an earlier attempt's counts and the point the
    rate is measured from (TrainingHook.start).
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
        # Whether the last write (landed or not) had a step count.
        self._wrote_count = False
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
            first_count = steps is not None and not self._wrote_count
            if (not force and not first_count and self._last_t is not None
                    and t - self._last_t < self.every_s):
                return False
            sps = None
            if steps is not None and self._ref is not None and t > self._ref[0]:
                sps = round((steps - self._ref[1]) / (t - self._ref[0]), 3)
            rec = {"time": datetime.fromtimestamp(t, timezone.utc).isoformat(
                       timespec="seconds"),
                   "unix": t, "every_s": self.every_s, "host": self.writer["host"],
                   "pid": self.writer["pid"], "job": self.writer["job"],
                   "restart": self.writer.get("restart"), "state": None,
                   "update": None, "episode": None, "env_steps": None,
                   **self.latest, "steps_per_s": sps, **self._gpu.stats()}
            # A failed write is tried again ``every_s`` later, as any write.
            self._last_t, self._wrote_count = t, steps is not None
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

    # The counts one attempt writes; ``forget_counts`` drops them.
    COUNT_KEYS = ("update", "episode", "env_steps", "attempt_update", "attempt_env_steps")

    def forget_counts(self) -> None:
        """Drop the counts (COUNT_KEYS) and the rate's reference point, so the
        next write holds only what the caller gives it and the next rate is
        measured within it. Round 19 nit 3: a hook started again from update 0
        measured from the earlier attempt's count and wrote a rate of about
        -1.9M steps per second."""
        with self._lock:
            for k in self.COUNT_KEYS:
                self.latest.pop(k, None)
            self._ref = None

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
SEGMENT_FIELDS = frozenset({"device", "resume_every", "exit_before_slurm_end_min",
                            "decode_pretrain_resume_every"})
DERIVED_FIELDS = ("encoder_gain", "hopfield.beta", "agent.encoded_state_dim", "save_dir")
# Who may still be writing to a run (TrainingHook): the writer of a heartbeat
# in state running, or of a start claim (``writer_may_be_live``). For a writer
# in another Slurm job, Slurm decides whenever squeue answers. For another
# process of this process's own Slurm job: a requeue since (a higher
# SLURM_RESTART_COUNT) ended it; on this host, whether its pid still runs
# decides. For a writer outside Slurm on this host, its pid decides. Only
# when none of these can answer (squeue failed twice, another host) does the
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
# A claim whose writer has ended is removed only while holding TAKEOVER, a
# second O_EXCL file, so one process at a time takes a claim over
# (TrainingHook._take_over).
CLAIM = "start.claim"
TAKEOVER = "start.claim.takeover"
# A takeover takes milliseconds; a TAKEOVER older than this, by the file
# server's clock, is a dead holder's.
TAKEOVER_STALE_S = 600.0
# train_navigate's rolling resume point under a save_dir
# (hopfield_nav/training/resume.py: RESUME_SUBDIR / RESUME_NAME).
RESUME_POINT = ("resume", "latest.pt")


def _server_now(d: Path) -> float:
    """The file server's clock: the mtime it gives a file created in ``d``
    now. A file's age is judged against this, not the client's clock."""
    p = d / f".clock.{socket.gethostname()}.{os.getpid()}.{time.time_ns()}"
    fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    try:
        return os.fstat(fd).st_mtime
    finally:
        os.close(fd)
        with contextlib.suppress(FileNotFoundError):
            p.unlink()


def _file_token(p: Path) -> str | None:
    try:
        return p.read_text()
    except FileNotFoundError:
        return None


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


def flatten(obj: Any, prefix: str = "") -> dict[str, Any]:
    """A config (a dataclass or a mapping) as dotted keys, the form
    DERIVED_FIELDS names (``_flatten``; public for other modules, B14 round
    4)."""
    return _flatten(obj, prefix)


def config_changes(planned: Any, actual: Any, derived: Mapping | None = None) -> list[str]:
    """The dotted keys where ``actual`` is not ``planned``, leaving out
    SEGMENT_FIELDS, and a DERIVED_FIELDS key whose value is the one
    ``derived`` (the manifest's record from the first link) holds; [] if the
    two are the same run's config. A registered added field
    (ADDED_CONFIG_FIELDS) absent on one side reads as its default there, so
    an older config and a newer one that holds the default do not differ."""
    a, b = _flatten(planned), _flatten(actual)
    out = []
    for k in sorted(set(a) | set(b)):
        if k in SEGMENT_FIELDS:
            continue
        if (k in DERIVED_FIELDS and derived is not None and k in b and k in derived
                and canonical_json(b[k]) == canonical_json(derived[k])):
            continue
        if k in ADDED_CONFIG_FIELDS and (k not in a or k not in b):
            d = _added_default(k)
            if canonical_json(a.get(k, d)) == canonical_json(b.get(k, d)):
                continue
        if k not in a or k not in b:
            out.append(f"{k} ({'absent' if k not in a else repr(a[k])} -> "
                       f"{'absent' if k not in b else repr(b[k])})")
        elif canonical_json(a[k]) != canonical_json(b[k]):
            out.append(f"{k} ({a[k]!r} -> {b[k]!r})")
    return out


def slurm_run(cmd: list[str], input: str | None = None,
              timeout: float = 120) -> subprocess.CompletedProcess:
    """Every Slurm command the store runs (squeue, ``_squeue_states``) goes
    through here, so a test replaces this one function, as
    ``launcher.slurm_run`` is the launcher's (round 15 item 4). The store
    does not import the launcher, so the two are separate; the tests'
    conftest refuses both."""
    return subprocess.run(cmd, input=input, capture_output=True, text=True,
                          timeout=timeout)


def _squeue_states(job: str) -> list[str] | None:
    """The states squeue lists for ``job`` itself ([] once Slurm has
    forgotten it), or None if squeue failed or timed out. ``squeue -j`` with
    an array's base id lists every task of the array, so only the line whose
    own job id (%A) is ``job`` counts. squeue runs through ``slurm_run``."""
    try:
        r = slurm_run(["squeue", "-h", "-j", str(job), "-o", "%A %T"], timeout=30)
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
    """Whether a heartbeat's or claim's writer is ``me``, this process: the
    same Slurm job (or none for both), requeue count, host and pid. Two
    processes in one Slurm job are two writers."""
    return (str(rec.get("job") or "") == str(me.get("job") or "")
            and rec.get("restart") == me.get("restart")
            and rec.get("host") == me.get("host") and rec.get("pid") == me.get("pid"))


def _record_key(rec: Mapping) -> tuple:
    """What tells one heartbeat or claim from another: its writer and time."""
    return (rec.get("job"), rec.get("restart"), rec.get("host"), rec.get("pid"),
            rec.get("unix"), rec.get("token"))


def _describe(rec: Mapping) -> str:
    if rec.get("job"):
        return f"Slurm job {rec.get('job')} (host {rec.get('host')}, pid {rec.get('pid')})"
    return f"a process outside Slurm (host {rec.get('host')}, pid {rec.get('pid')})"


# What a start claim's holder was doing (the claim file's ``role``): a link
# starting a training (``TrainingHook.claim``), a fresh plan setting the
# resume point aside (``_start_claim``), or a contract re-stamp of a run
# that is not complete (``reinstall_contract``, round 14). A claim written
# before round 13 has no role.
CLAIM_ROLES = ("start", "plan", "restamp")


def _claim_taken_why(rec: Mapping, why: str) -> str:
    """The history's ``start_claim_taken_over`` text for the ended writer's
    claim ``rec``, by what it was doing."""
    role = rec.get("role")
    if role == "start":
        return (f"{_describe(rec)} held the start claim and stopped before its first "
                f"heartbeat ({why})")
    if role == "plan":
        return (f"{_describe(rec)} held the start claim for a fresh plan and ended "
                f"before it let the claim go ({why})")
    if role == "restamp":
        return (f"{_describe(rec)} held the start claim for a contract re-stamp and "
                f"ended before it let the claim go ({why})")
    return f"{_describe(rec)} held the start claim and ended without letting it go ({why})"


def _pid_alive(pid: Any) -> bool:
    """Whether a process with this pid exists on this host."""
    pid = int(pid)
    if pid <= 0:
        raise ValueError(f"pid {pid} is not a process")
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def writer_may_be_live(rec: Mapping, me: Mapping | None = None,
                       now: float | None = None) -> tuple[bool, str]:
    """(whether the writer of ``rec`` may still be running, why). ``rec`` is a
    heartbeat or a claim (job, restart, host, pid, unix, every_s); ``me`` is
    the asking process (``this_writer``). See STALE_HEARTBEATS for the rules.
    Raises on a malformed record; callers count that as live."""
    now = time.time() if now is None else now
    me = this_writer() if me is None else me
    job = rec.get("job")
    # The requeue-count and squeue rules trust Slurm to have ended the old
    # processes: a requeued job's earlier tasks, and a job squeue lists as
    # ended or no longer lists. A NODE_FAIL node that is cut off from Slurm
    # but still reaches the file system could keep writing; the store cannot
    # see that.
    if job and me.get("job") and str(job) == str(me["job"]):
        if rec.get("restart") != me.get("restart"):
            return False, (f"Slurm requeued job {job} since it wrote (restart "
                           f"{rec.get('restart')} -> {me.get('restart')}), which "
                           "ended its earlier processes")
        if rec.get("host") == me.get("host"):
            alive = _pid_alive(rec.get("pid"))
            return alive, (f"pid {rec.get('pid')} of this Slurm job {job} "
                           f"{'still runs' if alive else 'no longer runs'} on {me['host']}")
        unknown = f"another node of this Slurm job {job} ({rec.get('host')}) cannot be asked"
    elif job:
        alive = _slurm_job_alive(str(job))
        if alive is True:
            return True, f"squeue lists Slurm job {job} in a live state"
        if alive is False:
            return False, f"Slurm job {job} has ended"
        unknown = f"squeue could not say whether Slurm job {job} is alive (asked twice)"
    elif rec.get("host") is not None and rec.get("host") == me.get("host"):
        alive = _pid_alive(rec.get("pid"))
        return alive, (f"pid {rec.get('pid')} {'still runs' if alive else 'no longer runs'} "
                       f"on {me['host']}")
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


def _trains_nothing(contract_kind: str | None) -> bool:
    """Whether runs of this contract kind take no environment step, so 0 is
    their complete count: a kind with no learner (iw-transplant), or one whose
    entry says ``env_steps`` 0 (ictx-decode-pretrain, which trains on
    synthetic sequences)."""
    if contract_kind is None:
        return False
    spec = contract.load()["kinds"].get(contract_kind, {})
    return spec.get("stage") == "train" and (
        ("learner" in spec and spec["learner"] is None) or spec.get("env_steps") == 0)


def _env_steps_problems(m: Mapping) -> list[str]:
    """A complete training's environment steps: a count, 0 exactly when its
    contract kind trains nothing (``_trains_nothing``), more otherwise."""
    try:
        if shape_of(m) != "training":
            return []
    except StoreError:
        return []
    steps = m.get("env_steps")
    kind = (m.get("contract") or {}).get("kind")
    if steps is None:
        return ["complete training without environment steps"]
    if _trains_nothing(kind):
        return [] if steps == 0 else [
            f"a {kind} training takes no environment step, so its environment steps "
            f"are 0, not {steps}"]
    if steps <= 0:
        return [f"complete training with {steps} environment steps; only a kind that "
                "takes no environment step (iw-transplant, ictx-decode-pretrain) ends "
                "at 0"]
    return []


class TrainingHook:
    """What ``train_navigate --pm_run_dir DIR`` does with the store (B5).

    Only one process trains a run at a time. ``claim`` creates the run's
    start claim (CLAIM, with O_EXCL) and checks the heartbeat; it raises
    RunBusy, and changes nothing, while another process may still be training
    the run: the writer of another claim or of a heartbeat in state running
    may be live (``writer_may_be_live``), or the check itself failed. A claim
    whose writer has ended is taken over (``_take_over``). train_navigate
    claims before anything else can fail (its config check included).
    ``start`` claims if that was not done, checks the contract when the
    manifest names a contract kind (and that the kind's model is the run
    id's), checks the config against the run id (``_id_problems``), refuses a
    config that differs from the planned one (``config_changes``: a resumed
    link must be the same run), checks the heartbeat again, moves the run to
    running and starts the heartbeat thread. A continuation passes its resume
    point and that point's update and environment steps, which the first
    heartbeat carries. The claim goes once the first running heartbeat is
    written. ``record_derived`` records the startup fills at the first link
    and compares later links with them. ``beat`` is called every update; the
    thread writes a heartbeat at least every two minutes whatever the update
    length. ``record_checkpoint`` records the sha256 of each checkpoint file
    a run id can name as the trainer writes it (step targets, navigate_final.pt,
    a T1 training's navigate_u<N>.pt); a protocol run reads only a recorded
    file.

    A run ends one of three ways. ``finish`` (the trainer's TRAINING_DONE
    path) marks it complete, which makes it read-only; it refuses a training
    whose environment steps the validator would refuse (``_env_steps_problems``:
    0 only for a kind that trains nothing, which passes ``env_steps=0``).
    ``fail`` marks it failed or killed with a reason; a hook that never
    started leaves the manifest alone while another process may be live.
    ``link_done`` (a chained link that ended before its Slurm time limit,
    B13's LINK_DONE) leaves the status running and the directory writable,
    and writes a heartbeat whose state is ``link_done``, so the next link's
    ``start`` picks the run up. The trainer calls ``mark_link_exit`` on B13's
    link-return path first, and only then does a return or a SystemExit(0)
    end a link (train_navigate's main). The heartbeat's ``state`` is running,
    link_done, complete, failed or killed.

    A link that dies without LINK_DONE (SIGTERM, which train_navigate does
    not catch, SIGKILL, the OOM killer, a node failure) leaves the run
    running with a heartbeat in state running. The next start judges that
    writer ended (squeue, or a requeue of the same job), takes the run over,
    and records why in the history entry of its move to running; no one has
    to decide anything. That start must be a continuation once the run has a
    resume point: a fresh start (no ``resume_from``) of a run that already
    ran and has <save_dir>/resume/latest.pt is ResumeRequired, a RunBusy, and
    changes nothing (a Slurm requeue runs the same argv again). A failed or
    killed run (an exception, or SIGINT) goes back to running only on a
    continuation from its resume point (the file must exist, and its config
    passes the same checks) after someone decided so with `pm resume RUN
    --reason TEXT` (``mark_resume``; set_status enforces it); otherwise it is
    planned again first, a logged rerun (``plan_run(..., reason=...)``).

    One hook per run directory per process, so the update loop and the start
    and end of a run share the latest numbers. The hook's writer (Slurm job,
    requeue count, host, pid) is fixed when it is made.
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
        # The running heartbeat this hook judged to be an ended writer's, and
        # why: ``fail`` before the start does not count it as live, and the
        # start records the interruption.
        self._ended_writer: tuple | None = None
        self._ended_why: str | None = None
        # A start claim this hook took over from a writer that ended without
        # letting it go, and why.
        self._claim_why: str | None = None
        # What this hook's claim is for, written into the claim file
        # (CLAIM_ROLES): a link's start, or a fresh plan (``_start_claim``).
        self.claim_role = "start"
        # A person's finish request, once read (``finish_requested``), and
        # the sha256 of each unreadable request file already recorded.
        self._finish: dict | None = None
        self._unreadable_seen: set[str] = set()
        # Whether this hook said that a request waits for its count.
        self._finish_wait_said = False
        # The heartbeat record ``_busy`` last read (None when there was none).
        self._busy_heartbeat: Any = None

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
        heartbeat, or None. Any error in the check counts as busy. The
        heartbeat it read (None when there was none) stays in
        ``_busy_heartbeat``, for ``start``'s carry."""
        p = self.heartbeat.path
        self._busy_heartbeat = None
        try:
            if not p.exists():
                return None
            hb = self._busy_heartbeat = json.loads(p.read_text())
            # The heartbeat this hook already judged an ended writer's is not
            # asked about again: an ended job never comes back, and a stale
            # record only gets older.
            if (hb.get("state") != "running" or _same_writer(hb, self.me)
                    or _record_key(hb) == self._ended_writer):
                return None
            live, why = writer_may_be_live(hb, self.me)
        except Exception as exc:                         # noqa: BLE001 (any error is busy)
            return (f"could not tell from heartbeat {p} whether another process is "
                    f"still training the run ({exc!r})")
        if not live:
            print(f"pm: heartbeat {p} says running, but {why}; taking the run over",
                  file=sys.stderr, flush=True)
            self._ended_writer = _record_key(hb)
            upd = hb.get("update")
            self._ended_why = (f"{_describe(hb)} stopped without LINK_DONE"
                               + ("" if upd is None else f" after update {upd}")
                               + f" (its last heartbeat at {hb.get('time')}; {why})")
            return None
        return (f"heartbeat {p} says running, written by {_describe(hb)}, and {why}; "
                "another process may still be training this run. Start it again "
                "once that writer has ended")

    def _read_claim(self, path: Path) -> dict:
        """A claim's record (``_read_claim_file``)."""
        return _read_claim_file(path)

    def _write_claim(self) -> bool:
        """Create the claim with O_EXCL; False if one exists. A claim whose
        record could not be written is removed again."""
        token = f"{socket.gethostname()}-{os.getpid()}-{time.time_ns()}"
        try:
            fd = os.open(self.claim_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            return False
        try:
            with os.fdopen(fd, "w") as f:
                json.dump({**self.me, "unix": time.time(), "every_s": HEARTBEAT_EVERY_S,
                           "token": token, "role": self.claim_role}, f)
        except BaseException:
            with contextlib.suppress(OSError):
                self.claim_path.unlink()
            raise
        self._claim = token
        return True

    def _take_over(self, seen: Mapping) -> None:
        """Remove the claim ``seen``, judged an ended writer's, while holding
        TAKEOVER, so one process at a time removes a claim and only the claim
        it judged.

        TAKEOVER holds a unique token, and a holder removes it only while it
        still holds its own token. A TAKEOVER older than TAKEOVER_STALE_S by
        the file server's clock (``_server_now``) is a dead holder's: removed
        if it still holds the token judged stale, and the caller tries again.
        Under TAKEOVER the claim is re-read and compared, then renamed aside
        and compared again; if the renamed file is not the claim judged, it is
        put back with ``os.link`` (which never replaces a claim made since)
        and the takeover is RunBusy. Returns without removing anything if the
        claim is gone.
        """
        lock = self.run_dir / TAKEOVER
        token = f"{socket.gethostname()}-{os.getpid()}-{time.time_ns()}"
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            held = _file_token(lock)
            try:
                age = _server_now(self.run_dir) - lock.stat().st_mtime
            except FileNotFoundError:
                return                                   # its holder let go
            if age > TAKEOVER_STALE_S:
                if _file_token(lock) == held:
                    with contextlib.suppress(FileNotFoundError):
                        lock.unlink()
                return
            raise RunBusy(f"{self.run_dir.name}: another process is taking the start "
                          f"claim {self.claim_path} over") from None
        try:
            with os.fdopen(fd, "w") as f:
                f.write(token)
        except BaseException:
            # TAKEOVER is ours by O_EXCL; a lock without our token (ENOSPC,
            # EDQUOT) would block every takeover for TAKEOVER_STALE_S.
            with contextlib.suppress(OSError):
                lock.unlink()
            raise
        try:
            try:
                got = self._read_claim(self.claim_path)
            except FileNotFoundError:
                return
            if _record_key(got) != _record_key(seen):
                raise RunBusy(f"{self.run_dir.name}: the start claim {self.claim_path} "
                              "changed while this process judged it")
            aside = self.run_dir / f"{CLAIM}.taken.{token}"
            os.rename(self.claim_path, aside)
            keep = False
            try:
                try:
                    same = _record_key(self._read_claim(aside)) == _record_key(seen)
                except Exception:                        # noqa: BLE001 (unreadable: not ours)
                    same = False
                if not same:
                    try:
                        os.link(aside, self.claim_path)
                    except FileExistsError:
                        pass                             # a claim made since stands
                    except OSError as exc:
                        # The renamed file is a live writer's claim: never
                        # deleted when it could not be put back.
                        keep = True
                        raise RunBusy(f"{self.run_dir.name}: the start claim changed "
                                      f"while this process took it over, and putting "
                                      f"it back failed ({exc!r}); it is left at "
                                      f"{aside}") from exc
                    raise RunBusy(f"{self.run_dir.name}: the start claim "
                                  f"{self.claim_path} changed while this process took "
                                  "it over; put back")
            finally:
                if not keep:
                    with contextlib.suppress(FileNotFoundError):
                        aside.unlink()
        finally:
            if _file_token(lock) == token:
                with contextlib.suppress(FileNotFoundError):
                    lock.unlink()

    def claim(self) -> None:
        """Take the run's start claim and check its heartbeat; RunBusy, with
        nothing changed, if another process may still be training the run.
        StoreError for a run that has no manifest or is complete; the only
        status checked here is complete (``start`` checks the others)."""
        if self._claim is not None:
            return
        name = self.run_dir.name
        if read_manifest(self.run_dir)["status"] == "complete":
            raise StoreError(f"{name} is complete; a complete run never changes")
        for _ in range(4):
            try:
                if self._write_claim():
                    break
                rec = self._read_claim(self.claim_path)
                live, why = ((False, "it is this process's own")
                             if _same_writer(rec, self.me) else
                             writer_may_be_live(rec, self.me))
                if live:
                    raise RunBusy(f"{name}: {_describe(rec)} holds the start claim "
                                  f"{self.claim_path}, and {why}")
                print(f"pm: start claim {self.claim_path}: {why}; taking it over",
                      file=sys.stderr, flush=True)
                self._take_over(rec)
                if not _same_writer(rec, self.me):
                    self._claim_why = _claim_taken_why(rec, why)
            except FileNotFoundError:
                continue                                 # the holder just let go
            except RunBusy:
                raise
            except Exception as exc:                     # noqa: BLE001 (any error is busy)
                raise RunBusy(f"{name}: could not tell whether the start claim "
                              f"{self.claim_path} is held ({exc!r})") from exc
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

    def _holds_claim(self) -> bool:
        """The claim file is still this hook's (its token), read just before
        the move to running."""
        try:
            return (self._claim is not None and
                    json.loads(self.claim_path.read_text()).get("token") == self._claim)
        except (OSError, ValueError):
            return False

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
                if self._claim is None or rec.get("token") != self._claim:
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

    def _start_reason(self, m: Mapping, resume_from: str | None) -> str | None:
        """The takeover notes the move to running records: a claim or a
        running heartbeat of a writer that stopped. set_status adds where the
        start resumes, or that it starts from update 0. A failed or killed
        run needs its resume point and a resume mark (``_resume_mark_for``)."""
        where = None
        if resume_from is not None:
            where = os.path.abspath(resume_from)
            if not os.path.isfile(where):
                raise StoreError(f"{m['run_id']}: the resume point {where} does not exist")
        if m["status"] in STOPPED:
            _resume_mark_for(self.run_dir, m, where)
        notes = [n for n in (self._claim_why, self._ended_why) if n]
        return "; ".join(notes) if notes else None

    def start(self, config: Any, resume_from: str | os.PathLike | None = None,
              update: int | None = None, env_steps: int | None = None) -> None:
        """Move the run to running (see the class docstring). ``resume_from``
        is the resume point a continuation (``--continue_from``) loaded, and
        ``update`` and ``env_steps`` its counters: the first heartbeat carries
        them, and a link that runs no update still finishes with them.
        ResumeRequired, with nothing changed, for a fresh start (no
        ``resume_from``) of a run that already ran and has a resume point;
        FreshStartRequired (from set_status) for a continuation of a run set
        aside for a fresh start. set_status retires the recorded checkpoints
        written after ``update`` and renames them aside before the move.
        ParentRetired for a superseded fork (``superseded``: its parent
        retired the file it forked, or is itself superseded): a planned or
        running one ends failed with the reason "parent checkpoint retired
        ...", a stopped one is left as it is."""
        read_manifest(self.run_dir)
        self.claim()
        try:
            m = read_manifest(self.run_dir)
            rid = parse_run_id(m["run_id"])
            self._refuse_superseded(m)
            reason = self._start_reason(m, None if resume_from is None else str(resume_from))
            if resume_from is None and _ran(m):
                points = _resume_points(m, config)
                pending = _set_aside_pending(m) if points else None
                if pending is not None:
                    raise ResumeRequired(
                        f"{m['run_id']} was set aside for a fresh start at "
                        f"{pending.get('time')}, but the resume point {points[0]} is "
                        "still in place (the set-aside stopped part way). A fresh plan "
                        "is final, so it does not continue from it: finish the set-aside "
                        f"with `pm plan --rerun {m['run_id']} --fresh --reason TEXT` "
                        "(store.plan_run(..., fresh=True)); the run is left as it is")
                if points:
                    fresh = ("" if m["status"] != "planned" else
                             f", or start it over from update 0: `pm plan --rerun "
                             f"{m['run_id']} --fresh --reason TEXT` "
                             "(store.plan_run(..., fresh=True)) sets the resume "
                             "point aside and logs why")
                    raise ResumeRequired(
                        f"{m['run_id']} already ran and has the resume point "
                        f"{points[0]}; a fresh start would train from update 0 in "
                        "the same save_dir. Continue it (--continue_from "
                        f"{points[0]}){fresh}; the run is left as it is")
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
            seen = self._busy_heartbeat
            if not self._holds_claim():
                raise RunBusy(f"{m['run_id']}: this process's start claim "
                              f"{self.claim_path} is gone or another's; another "
                              "process took the run while this one started")
            set_status(self.run_dir, "running", reason=reason, job=self.me["job"],
                       host=self.me["host"], gpu=gpu, resume_from=resume_from,
                       resume_update=update)
        except BaseException:
            self._release_claim()
            raise
        self.started, self.ended, self.link_exit = True, False, False
        # Round 18 N2: this link's counts are its start's counters, or none
        # until its first beat. A hook object used for an earlier start (one
        # per run directory per process, ``for_dir``) drops that start's,
        # and reads the finish request again (set_status may have removed it).
        # Round 19 nit 3: its heartbeat measures the rate afresh too.
        self.heartbeat.forget_counts()
        self.update = self.env_steps = None
        self._finish, self._finish_wait_said = None, False
        if update is not None:
            self.update = self.heartbeat.latest["update"] = int(update)
        if env_steps is not None:
            self.env_steps = self.heartbeat.latest["env_steps"] = int(env_steps)
        # Round 17 S1: a start from running or stopped (a continuation, a
        # resume, a takeover from update 0) carries over the most the
        # attempt's earlier links reached, from the heartbeat this start
        # overwrites, so a finish request made while this link trains back
        # still holds that count (heartbeat_reached). A start out of planned
        # carries nothing: from update 0 it is a new attempt (set_status
        # removed any request), and a re-plan that kept its resume point
        # continues from its own counters and keeps the request (round 18
        # N3). Round 18: the carry comes from the heartbeat ``_busy`` read
        # for the claim check just before the move. A second read could
        # fail on its own and drop the carry; ``_busy`` counts a read error
        # as busy, so a start whose read fails is refused (RunBusy) before
        # the move and changes nothing.
        reached = _reached_in(seen) if m["status"] != "planned" else None
        if reached is not None:
            self.heartbeat.latest.update(attempt_update=reached["update"],
                                         attempt_env_steps=reached["env_steps"])
        self.heartbeat.beat(force=True, state="running")
        self.heartbeat.start_thread()

    def _refuse_superseded(self, m: Mapping) -> None:
        """A fork whose parent retired the file it forked (or that is
        superseded through its parent) does not start: its next link, or
        its first start after it was planned again, ends it failed. While
        another process may still be training it (``_busy``), this start is
        RunBusy and changes nothing; that process meets ParentRetired at its
        end, or its next link here."""
        sup = superseded(m)
        if sup is None:
            return
        busy = self._busy()
        if busy:
            raise RunBusy(f"{m['run_id']}: {busy}")
        when = "during the run" if m["status"] == "running" else "since the run last ran"
        why = f"parent checkpoint retired {when}: {sup['reason']}"
        ended = m["status"] in ("planned", "running")
        if ended:
            set_status(self.run_dir, "failed", reason=why, job=self.me["job"],
                       cause="parent_retired")
        raise ParentRetired(
            f"{m['run_id']} did not start: {why}. "
            + ("It ended failed. " if ended else f"It is left {m['status']}. ")
            + "Its results are superseded, and the runs that read its checkpoints with "
            "them; it is not planned again under its id. "
            + _new_lineage_hint(m["run_id"]))

    def record_checkpoint(self, path: str | os.PathLike, update: int | None = None,
                          if_named: bool = False) -> dict | None:
        """Record the sha256 of a checkpoint the trainer just wrote
        (``record_checkpoint``). ``if_named``: a file no run id of this
        training can name (a T2 training's periodic navigate_u<N>.pt) is
        skipped, and None returned."""
        if if_named:
            rid = parse_run_id(read_manifest(self.run_dir)["run_id"])
            if checkpoint_label(Path(os.path.realpath(path)).name, rid.thread) is None:
                return None
        return record_checkpoint(self.run_dir, path, update=update)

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

    def beat(self, update: int, env_steps: int, **extra) -> None:
        """The update loop's numbers. ``extra`` goes into the heartbeat as
        it is and stays there for later beats (Heartbeat.beat): train_navigate
        passes ``n_arenas`` on lifetime runs and ``decode_step`` in the decode
        pretraining, for the watchdog's no-progress rule (B8; round 15
        item 3)."""
        self.update, self.env_steps = int(update), int(env_steps)
        self.heartbeat.beat(update=update, env_steps=env_steps, **extra)

    def finish_requested(self) -> dict | None:
        """A person's finish request for this run (``request_finish``), or
        None. Cheap enough for every update boundary: one failed open until a
        request exists, then the record this hook read. An OSError other than
        a missing file (a network file system's hiccup) is printed and reads
        as no request; the next call tries again.

        A file that is not a request (not JSON, or without who, time and
        reason as text) never fails the training (round 16 item 5): it is
        printed, recorded once per content in the manifest's history (a note
        entry at the current status, ``finish_request_unreadable``, with the
        error and the file's first 500 characters), and reads as no request.
        The next call reads the file again, so a person can write a good
        request over it.

        A request acts only once this run's environment steps (the last
        ``beat``, or the counters ``start`` got) reach its
        ``env_steps_at_request``, the most the attempt had reached when the
        person asked (round 17 S1); until then this returns None, and says so
        once. A request with no count acts at once: no heartbeat with a count
        had been written when the person asked, so the attempt was at update
        0, or its first counted write had failed (``request_finish``)."""
        if self._finish is None:
            try:
                self._finish = finish_request(self.run_dir)
            except OSError as exc:
                print(f"pm: could not read {self.run_dir / FINISH_REQUEST} ({exc!r}); "
                      "trying again at the next update", file=sys.stderr, flush=True)
            except StoreError as exc:
                self._unreadable_request(exc)
        if self._finish is None:
            return None
        want = self._finish.get("env_steps_at_request")
        if want is None or (self.env_steps is not None and self.env_steps >= want):
            return self._finish
        if not self._finish_wait_said:
            self._finish_wait_said = True
            print(f"pm: a finish request (by {self._finish['who']} at "
                  f"{self._finish['time']}) waits until the run is back at {want} "
                  f"environment steps, where it was when the request was made; it is at "
                  f"{self.env_steps}", file=sys.stderr, flush=True)
        return None

    def _unreadable_request(self, exc: StoreError) -> None:
        """Print and record (once per content) a finish request file that is
        not a request; the training goes on."""
        p = self.run_dir / FINISH_REQUEST
        try:
            text = p.read_text(errors="replace")
        except OSError:
            text = ""
        key = hashlib.sha256(text.encode()).hexdigest()
        if key in self._unreadable_seen:
            return
        self._unreadable_seen.add(key)
        print(f"pm: {exc}; the training goes on as if no finish was requested, and reads "
              "the file again at the next update", file=sys.stderr, flush=True)
        try:
            m = read_manifest(self.run_dir)
            m["history"].append({
                "status": m["status"], "time": now_iso(),
                "job": self.me.get("job"), "env_steps": self.env_steps,
                "reason": (f"{FINISH_REQUEST} is not a finish request ({exc}); the "
                           "training goes on"),
                "finish_request_unreadable": {"error": str(exc)[:500], "sha256": key,
                                              "text": text[:500]}})
            atomic_write_json(self.run_dir / MANIFEST, m)
        except (StoreError, OSError, ValueError) as rec_exc:
            print(f"pm: could not record that in the manifest ({rec_exc!r})",
                  file=sys.stderr, flush=True)

    def _end(self, state: str) -> None:
        self.ended = True
        self.heartbeat.stop_thread()
        self.heartbeat.beat(force=True, state=state)
        self._release_claim()

    def finish(self, env_steps: int | None = None, end_reason: str | None = None) -> None:
        """Mark the run complete. ``env_steps`` is the run's count when no
        update reported one (``env_steps=0`` for a run that trains nothing,
        B12's --warm_start_only); StoreError, with nothing changed, for a
        count the validator would refuse, so the run fails (and can be run
        again) instead of ending complete and invalid. The heartbeat's state
        becomes complete only after the move to complete succeeded (written
        into the now read-only directory, ``write_into_run``); if the move
        raised and the store ended the run itself (ParentRetired: failed),
        the heartbeat says that status.

        ``end_reason`` is why the trainer ended (train_navigate's TRAINING_DONE
        reason), recorded in the manifest's ``end_reason``. A run that the
        finish request ended (``end_reason`` FINISH_END_REASON) records the
        finish: who, when and why, and the environment steps and update at
        the end, in the manifest's ``finish`` and the entry of the move to
        complete (round 15 item 2). A run that ended for any other reason
        records no finish, even with a request on file (round 16 item 3);
        the validator then warns that the request is left over."""
        if env_steps is not None:
            self.env_steps = int(env_steps)
            self.heartbeat.latest["env_steps"] = int(env_steps)
        m = read_manifest(self.run_dir)
        steps = self.env_steps if self.env_steps is not None else m.get("env_steps")
        problems = _env_steps_problems({**m, "env_steps": steps})
        if problems:
            raise StoreError(f"{m['run_id']} is not marked complete: " + "; ".join(problems))
        req = self.finish_requested() if end_reason == FINISH_END_REASON else None
        if end_reason == FINISH_END_REASON and req is None:
            # The trainer reads the request through this hook, which keeps
            # it once read and gives it only at its count, so this end
            # reason came without one: the run ends complete with end reason
            # finish_requested and no finish record, and the log says so.
            print(f"pm: {m['run_id']} ended on a finish request, but "
                  f"{self.run_dir / FINISH_REQUEST} holds no request now, or none at "
                  f"{self.env_steps} environment steps; it ends complete without a finish "
                  "record", file=sys.stderr, flush=True)
        # No thread beat may land while the move makes the directory
        # read-only; the heartbeat says complete only once the run is.
        self.heartbeat.stop_thread()
        self._release_claim()
        try:
            set_status(self.run_dir, "complete", env_steps=self.env_steps,
                       finish=None if req is None else {**req, "update": self.update},
                       end_reason=end_reason)
        except BaseException:
            # The store may have ended the run itself (ParentRetired moves a
            # fork to failed): the heartbeat says that end. A run left
            # running is the caller's to fail.
            with contextlib.suppress(Exception):
                now = read_manifest(self.run_dir)["status"]
                if now in STOPPED:
                    self._end(now)
            raise
        write_into_run(self.run_dir, HEARTBEAT, lambda p: self._end("complete"))

    def link_done(self) -> None:
        """A chained link ended early; the run goes on in the next link."""
        self._end("link_done")

    def fail(self, reason: str, status: str = "failed", cause: str | None = None) -> None:
        """Record a failure, unless there is no manifest to record it in, the
        run already ended, or this hook never started the run and another
        process may be live (its claim or its running heartbeat): then the
        run is that process's. The caller re-raises the original error.
        ``cause`` (END_CAUSES) defaults to the one the error being handled
        gives (``end_cause_of(sys.exc_info()[1], status)``), so the trainer's
        ``except`` block, which calls this with the error in hand, records
        it without naming it."""
        if cause is None:
            cause = end_cause_of(sys.exc_info()[1], status)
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
                       env_steps=self.env_steps, cause=cause)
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
    such entries. An ``optional`` array is in a record only when the run's
    config asks for it (``record_dims``' ``optional``), so every record
    written before it existed keeps its schema."""
    name: str
    dtype: str
    dims: tuple[str, ...]
    fill: Any = None
    optional: bool = False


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
    # B25: the labelled steps the learning update after store-allowed episode
    # t trained on from that episode (0 when it took no update). Only an
    # in-weights run whose learner_config records a label_mode (after_find,
    # self_imitation) writes it; under the default oracle rule every move is
    # labelled, so the count would be store_steps and the array is absent.
    Field("store_labelled", "int32", ("T",), optional=True),
)

RECORDS: dict[str, tuple[Field, ...]] = {BLOCKEND: BLOCKEND_FIELDS,
                                         PER_UPDATE: PER_UPDATE_FIELDS}


def _record_fields(name: str, optional=()) -> tuple[Field, ...]:
    """A record's fields: every required one, and the optional ones
    ``optional`` names (names of another record's fields are ignored, so one
    list serves both records)."""
    return tuple(f for f in RECORDS[name] if not f.optional or f.name in set(optional))


def empty_record(name: str, K: int, E: int | None = None, T: int | None = None,
                 optional=()) -> dict[str, np.ndarray]:
    """Arrays of the right dtypes and shapes, every entry at its fill value
    (or 0), for a writer to fill in. ``optional`` names the optional arrays
    to include (B25's store_labelled)."""
    dims = {"K": K, "E": E, "T": T, "2": 2}
    out = {}
    for f in _record_fields(name, optional):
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
                    schedule: int | None = None, per_update_eval: bool = True,
                    block_sizes: list[int] | None = None, optional=()) -> list[str]:
    """Everything wrong with a record against its schema; [] if nothing.

    Checks names, dtypes and shapes, then that entries before an arena's
    arrival hold the fill value, that arrived entries are in range (steps
    within the cap, lengths finite and non-negative, cells non-negative), and
    for per_update that blocks run 0..K-1 in order, ``schedule`` updates each
    or ``block_sizes[k]`` in block k. A schedule with no per-update
    evaluation (``per_update_eval`` False: k10pass, one row per trial) holds
    every eval entry at its fill value. ``optional`` names the optional
    arrays the record must hold (``record_dims`` reads them from the run's
    config); any other optional array is unexpected. store_labelled (B25)
    is 0 or store_steps: an episode keeps every move (each is taken from
    outside the goal radius, since the episode ends on arrival) or none,
    and store_stored is store_labelled > 0.
    """
    fields = _record_fields(name, optional)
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
        if block_sizes is not None and not np.array_equal(
                np.bincount(block, minlength=K), np.asarray(block_sizes)):
            problems.append(f"{name}: blocks must hold {list(block_sizes)} updates")
        arrived = np.arange(K)[None, :] <= block[:, None]           # [t, j]
        if not per_update_eval:
            arrived = np.zeros_like(arrived)                        # no eval entry arrives
        cap = eval_cap
        s = arrays["store_steps"]
        if (s < 0).any() or (store_cap is not None and (s > store_cap).any()):
            problems.append(f"{name}: store_steps outside [0, {store_cap}]")
        if (arrays["store_start_cell"] < 0).any():
            problems.append(f"{name}: store_start_cell has negative cells")
        if "store_labelled" in arrays:
            n = np.asarray(arrays["store_labelled"])
            if n.shape != s.shape or not ((n == 0) | (n == s)).all():
                problems.append(f"{name}: store_labelled must be 0 or store_steps")
            elif not np.array_equal(np.asarray(arrays["store_stored"]).astype(bool), n > 0):
                problems.append(f"{name}: store_stored must be store_labelled > 0")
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
    """K, E, T, caps and schedule for a protocol run, from its manifest.

    The k10pass schedule (B14, ``protocol.run_k10pass``) has one per_update
    row per trial, ``trials_per_new_arena + k`` in block k, and no
    per-update evaluation. ``optional`` names the optional arrays the run's
    records hold: per_update's store_labelled when the config's
    learner_config records a label_mode (B25)."""
    ev = contract.load()["evaluation"]["protocol"]
    cfg = m.get("config") or {}
    sch = m.get("schedule")
    K = m.get("n_arenas")
    n_new = cfg.get("trials_per_new_arena")
    sizes = ([int(n_new) + k for k in range(K)]
             if sch == "k10pass" and isinstance(n_new, int) and isinstance(K, int) else None)
    # B25: a run whose learner records a label mode (in-weights cloning,
    # after_find or self_imitation) writes per_update's store_labelled.
    lc = cfg.get("learner_config")
    labelled = isinstance(lc, Mapping) and "label_mode" in lc
    return {"K": K,
            "E": cfg.get("blockend_episodes", ev["blockend_episodes"]),
            "T": (K * sch if isinstance(sch, int) and K else
                  sum(sizes) if sizes is not None else None),
            "store_cap": cfg.get("store_cap", ev["store_cap"]),
            "eval_cap": cfg.get("eval_cap", ev["eval_cap"]),
            "schedule": sch if isinstance(sch, int) else None,
            "per_update_eval": sch != "k10pass",
            "block_sizes": sizes,
            "optional": ("store_labelled",) if labelled else ()}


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
    # Things worth a look that do not make the run invalid (a leftover
    # resume mark).
    warnings: list[str] = dataclasses.field(default_factory=list)

    def __str__(self) -> str:
        warn = "".join(f"\n    ~ {w}" for w in self.warnings)
        if self.valid:
            return f"valid    {self.run_id}{warn}"
        return (f"INVALID  {self.run_id}\n" + "\n".join(f"    - {p}" for p in self.problems)
                + warn)


def _kept_files(m: Mapping) -> dict[str, str]:
    """For the contract's check of a superseded run (``superseded``): the
    retired file at the root of its supersession, by the path its training
    recorded (symlinks resolved), mapped to where it is kept now, so a
    config that names the file (a fork's pretraining, or the train_config
    of a protocol run that read a fork) is checked against the kept file.
    {} for a run that is not superseded or whose file was not kept."""
    sup = superseded(m)
    root = None if sup is None else sup["root"]
    if not root or not root.get("path") or not root.get("retired_path"):
        return {}
    return {os.path.realpath(root["path"]): str(root["retired_path"])}


def _contract_problems(d: Path, m: Mapping, rid: RunId) -> list[str]:
    """The validator's checks that read the contract's values, for manifest
    ``m`` of run directory ``d`` (``rid`` its parsed id). One list:
    ``validate`` runs it on the manifest, and ``reinstall_contract`` on a
    copy carrying the tree's sha256 to decide a re-stamp
    (``contract_recheck``), so a check added here counts in both. A check
    that reads ``contract.load()`` belongs here.

    The run's model and kind against the contract's (``_paper_problems``);
    under its contract kind, the kind's model is the run id's and the config
    passes ``contract.mismatches`` (``contract.check`` without its
    comparison of the store's copy, which ``_manifest_problems`` makes); a
    training that forks a pretraining meets ``_decode_parent_problems``;
    and a complete run's environment steps (``_env_steps_problems``), a
    person's finish (``_finish_problems``: allowed for its kind, and the
    record matches the request and the run), a
    decode pretraining's record (``_decode_record_problems``: values the
    config does not hold, the gradient clip and the zeroed view columns),
    and a protocol run's records at the dimensions ``record_dims`` reads.
    """
    ckind = (m.get("contract") or {}).get("kind")
    out = _paper_problems(rid, ckind)
    if ckind is not None:
        try:
            kinds = contract.load()["kinds"]
            family = model_family(rid.model)
            if ckind in kinds and kinds[ckind]["model"] != family:
                out.append(f"kind {ckind} is a {kinds[ckind]['model']} kind, but the run "
                           f"id names model {family}")
            out += [str(x) for x in contract.mismatches(ckind, m["arm"], m["config"],
                                                        kept=_kept_files(m))]
        except contract.ContractError as exc:
            out += exc.problems
    cfg = m.get("config")
    cfg = dataclasses.asdict(cfg) if dataclasses.is_dataclass(cfg) else cfg
    if rid.kind not in NONPAPER_KINDS and rid.shape == "training" and isinstance(cfg, Mapping):
        out += _decode_parent_problems(rid, cfg, m)
    if m.get("status") != "complete":
        return out
    out += _env_steps_problems(m)
    out += _finish_problems(d, m)
    if rid.shape == "training" and ckind:
        out += _decode_record_problems(m, contract.load()["kinds"].get(ckind, {}))
    if rid.shape == "protocol":
        dims = record_dims(m)
        for name in (BLOCKEND, PER_UPDATE):
            if not (d / name).exists():
                out.append(f"complete protocol run without {name}")
                continue
            kw = dict(dims, T=None) if name == BLOCKEND else dims
            out += record_problems(name, load_record(d, name), **kw)
    return out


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
    if c.get("kind") is not None and contract.installed_path().exists():
        # contract.check's comparison of the store's copy with the frozen file.
        problems += contract._installed_problems()
    problems += _contract_problems(d, m, rid)
    problems += _id_problems(rid, m, decode_parent=False)
    problems += _nonpaper_testset_problems(rid, c.get("kind"), m)
    problems += _registered_problems(m)
    problems += _checkpoint_problems(m)
    dirty = _dirty_problem(rid, m.get("code"))
    if dirty:
        problems.append(dirty)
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
        # A complete run's environment steps, a decode pretraining's record
        # and a protocol run's records are checked in _contract_problems.
        if not m["ended"]:
            problems.append("complete without an end time")
    if shape == "protocol" and complete:
        s = d / SUMMARY
        if s.exists() and (d / BLOCKEND).exists():
            from . import score as score_mod
            problems += score_mod.summary_problems(d)
    elif (d / SUMMARY).exists():
        problems.append(f"{SUMMARY} exists but the run is {m['status']}, not complete")
    if shape == "probe" and complete and (m.get("config") or {}).get("pooled"):
        # Round 16 item 2 (B14 round 3's proposal): a pool whose parts
        # changed after it is stale. ictx_probe imports the store and torch
        # at module scope, so it is imported here, at call time, and only
        # for a complete pooled probe: no cycle at import, and no torch in a
        # process that validates anything else.
        from . import ictx_probe
        problems += ictx_probe.pool_problems(d, m)
    warnings = _mark_warnings(d, m) + _finish_warnings(d, m)
    if complete:
        writable = writable_warning(d)
        if writable:
            warnings.append(writable)
    sup = superseded(m) if shape in ("protocol", "training") else None
    if sup is not None and shape == "protocol":
        # Not a problem of the run: its results are left out, and it may be
        # planned again on the parent's new attempt.
        warnings.append(f"superseded: {sup['reason']}; the index, the loader and the "
                        "scorer leave it out, and it may be planned again (`pm plan "
                        f"--rerun {m['run_id']} --reason TEXT`)")
    elif sup is not None:
        warnings.append(f"superseded: {sup['reason']}; the index marks it and every run "
                        "that read its checkpoints is superseded too; it is not planned "
                        "again under its id")
    if (m.get("code") or {}).get("dirty") is True and shape is not None and \
            parse_run_id(m["run_id"]).kind in NONPAPER_KINDS:
        warnings.append(f"its recorded code {m['code'].get('sha')} is a dirty tree")
    verdict = Verdict(m["run_id"], not problems, problems, warnings)
    if write and m["status"] in ("complete", "failed", "killed"):
        # Hashing the checkpoints takes a while: a marked continuation may
        # have moved the run to running since, and writing the old manifest
        # back would undo that. Write only if it is unchanged.
        try:
            unchanged = read_manifest(d) == m
        except (StoreError, json.JSONDecodeError):
            unchanged = False
        if not unchanged:
            verdict.warnings.append("the manifest changed while it was validated; "
                                    "the verdict was not written")
            return verdict
        m["validation"] = {"verdict": "valid" if verdict.valid else "invalid",
                           "time": now_iso(), "problems": problems,
                           "warnings": verdict.warnings,
                           "contract_sha256": contract.CONTRACT_V1_SHA256}
        write_into_run(d, MANIFEST, lambda p: atomic_write_json(p, m))
    return verdict


def _mark_warnings(d: Path, m: Mapping) -> list[str]:
    """A resume mark that waits for nothing: the run is not failed or killed,
    or the mark answers an earlier failure."""
    try:
        mark = _read_mark(d)
    except StoreError as exc:
        return [str(exc)]
    if mark is None:
        return []
    who = f"{RESUME_MARK} by {mark.get('by')} at {mark.get('time')}"
    if m.get("status") not in STOPPED:
        return [f"{who} is left over: the run is {m.get('status')}"]
    if mark.get("answers") != resume_mark_answers(m):
        return [f"{who} answers an earlier failure, not the run's last"]
    return []


def all_runs() -> list[Path]:
    d = paths.runs_dir()
    return sorted(p for p in d.iterdir() if p.is_dir()) if d.exists() else []


# ---------------------------------------------------------------------------
# pm contract reinstall (round 13 item 15)
# ---------------------------------------------------------------------------

def config_check_of(m: Mapping) -> str | None:
    """What a re-stamp checks run ``m``'s config against: "kind" under its
    contract kind; "model" for a paper Agent-HaSH training with no kind
    (registered or not), the contract's groups for its model
    (``contract.model_mismatches``, as ``register_finished_training``
    checks a T1 training); None for any other run with no kind (a smoke or
    regression run, a probe), whose config the contract pins nothing of."""
    if (m.get("contract") or {}).get("kind") is not None:
        return "kind"
    try:
        rid = parse_run_id(m["run_id"])
    except StoreError:
        return None
    if (rid.kind not in NONPAPER_KINDS and rid.shape == "training"
            and model_family(rid.model) == REGISTERED_MODEL):
        return "model"
    return None


def contract_recheck(m: Mapping, d: str | os.PathLike | None = None) -> list[str]:
    """Every way run ``m`` (its directory ``d``, by default the store's for
    its id) breaks the tree's contract, [] if none: the validator's checks
    that read the contract (``_contract_problems``), run on a copy of the
    manifest that carries the tree's sha256, so the re-stamp is decided by
    what the validator will check after it, a check added there later
    included. Besides the config under the run's kind, that covers the
    values a config does not hold (a decode pretraining's record), a fork's
    pretraining and a complete run's records. For a paper Agent-HaSH
    training with no kind (``config_check_of`` "model"), the contract's
    groups for its model too. Another run with no kind has no config check
    (``config_check_of`` None), only the validator's other checks."""
    d = paths.run_dir(m["run_id"]) if d is None else Path(d)
    try:
        rid = validate_run_id(m["run_id"], m["kind"])
    except StoreError as exc:
        return [str(exc)]
    copy = json.loads(json.dumps(m))
    copy["contract"] = {**(m.get("contract") or {}), "sha256": contract.sha256()}
    try:
        out = _contract_problems(d, copy, rid)
        if config_check_of(m) == "model":
            out += [str(x) for x in contract.model_mismatches(
                model_family(rid.model), m["arm"], m["config"])]
    except contract.ContractError as exc:
        return list(exc.problems)
    return out


def _registry_difference(store_reg: Path, repo_reg: Path) -> str | None:
    """How the store's test-set registry differs from git's, or None."""
    a, b = contract.load_registry(store_reg), contract.load_registry(repo_reg)
    if contract._dump_registry(a) == contract._dump_registry(b):
        return None
    ka = {json.dumps(e, sort_keys=True) for e in a.get("entries", [])}
    kb = {json.dumps(e, sort_keys=True) for e in b.get("entries", [])}
    return (f"the store's test-set registry {store_reg} differs from git's {repo_reg}: "
            f"entries only in the store {sorted(ka - kb)}, only in git {sorted(kb - ka)}")


def _revalidate(run_ids: list[str]) -> list[dict]:
    """Validate each ended run of ``run_ids`` again and write its verdict
    (``validate(write=True)``), so the index and the loader count it under
    the contract now installed; one row per run: its id, the verdict, the
    problems and whether the verdict was written (not if the manifest
    changed meanwhile). A run that is not ended now is left out."""
    out = []
    for rid in dict.fromkeys(run_ids):
        try:
            if read_manifest(rid)["status"] not in ("complete", *STOPPED):
                continue
        except (StoreError, ValueError, OSError):
            continue
        v = validate(rid, write=True)
        out.append({"run_id": rid, "valid": v.valid, "problems": v.problems,
                    "written": not any("the verdict was not written" in w
                                       for w in v.warnings)})
    return out


def _queue_claims() -> list[str]:
    """The launcher's claimed queue files under the store, as paths below
    ``queue/claimed/`` (B7's layout: ``queue/claimed/<job>/<run_id>.json``,
    a worker's claim on a run it may start). A path check only: the store
    does not import the launcher."""
    base = paths.queue_dir() / "claimed"
    if not base.is_dir():
        return []
    return sorted(p.relative_to(base).as_posix() for p in base.glob("*/*.json"))


def _fresh_workers(now: float | None = None) -> list[dict]:
    """The launcher's workers under the store whose heartbeat is fresh (B7's
    layout: ``queue/workers/<job>/heartbeat.json``): younger than three of
    its intervals (``every_s``, 60 s when missing, as the launcher reads
    it) and not in state ``exited``, the last beat a worker writes as it
    ends. A worker beats every interval while it runs, claims or no claims,
    so a worker that has returned its claims but may claim again counts. An
    unreadable heartbeat counts as fresh while the file is younger than
    three of the store's default intervals (HEARTBEAT_EVERY_S). A path
    check only: the store does not import the launcher."""
    base = paths.queue_dir() / "workers"
    if not base.is_dir():
        return []
    now = time.time() if now is None else float(now)
    out = []
    for hb in sorted(base.glob(f"*/{HEARTBEAT}")):
        try:
            rec = json.loads(hb.read_text())
            every = float(rec.get("every_s") or 60.0)
            age = now - float(rec.get("unix") or 0.0)
            state = rec.get("state")
        except (OSError, ValueError, TypeError, AttributeError) as exc:
            try:
                age = now - hb.stat().st_mtime
            except OSError:
                continue
            if age < 3 * HEARTBEAT_EVERY_S:
                out.append({"job": hb.parent.name, "age_s": round(age), "state": None,
                            "why": f"unreadable heartbeat ({exc!r})"})
            continue
        if state != "exited" and age < 3 * every:
            out.append({"job": hb.parent.name, "age_s": round(age), "state": state})
    return out


def _retired_dir_of(sha: str | None) -> Path | None:
    """The newest ``contract/retired/<sha>_<UTC>/`` directory, or None."""
    base = paths.contract_dir() / "retired"
    if not sha or not base.is_dir():
        return None
    found = sorted(p for p in base.glob(f"{sha}_*") if p.is_dir())
    return found[-1] if found else None


def _retire_moves(pending: list[tuple[Path, str]]) -> list[tuple[str, str]]:
    """(source, destination) for each contract file to retire, given with
    the sha256 it belongs to: into ``contract/retired/<sha>_<UTC now>/``,
    or into the newest directory for that sha256 when it holds none of
    the files going there (an earlier apply that stopped between its two
    renames moved the contract and left the hash file)."""
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    dest: dict[str, Path] = {}
    for _, sha in pending:
        if sha in dest:
            continue
        names = [f.name for f, s in pending if s == sha]
        prev = _retired_dir_of(sha)
        dest[sha] = (prev if prev is not None and not any((prev / n).exists() for n in names)
                     else paths.contract_dir() / "retired" / f"{sha}_{stamp}")
    return [(str(f), str(dest[sha] / f.name)) for f, sha in pending]


def _restamp(d: Path, row: Mapping, before: Mapping, entry: Mapping,
             hook: "TrainingHook | None" = None) -> str | None:
    """Re-stamp run directory ``d`` (``reinstall_contract``'s ``row``,
    checked as manifest ``before``) under contract ``entry["new"]``; None
    when written, else why it was skipped. The manifest is read again and
    written from that read, so a write made since the check (a verdict) is
    kept; a run whose status, config or contract changed since is skipped,
    and so is one whose start claim ``hook`` (held for a run that is not
    complete) is no longer this call's."""
    try:
        now = read_manifest(d)
    except (StoreError, ValueError, OSError) as exc:
        return f"its manifest cannot be read now ({exc})"
    changed = [k for k in ("status", "config_hash", "contract")
               if now.get(k) != before.get(k)]
    if changed:
        return f"its {', '.join(changed)} changed since the check; run the reinstall again"
    if hook is not None and not hook._holds_claim():
        return (f"its start claim {hook.claim_path} is no longer this process's; run the "
                "reinstall again")
    new = entry["new"]
    now["contract"] = dict(now["contract"], sha256=new)
    # Where the contract it was planned under is kept: this pass's move, or
    # an earlier pass's when this one finishes a part-way apply.
    kept = _retired_dir_of(row["from"])
    stamp = {"from": row["from"], "to": new, "reason": entry["reason"], "by": entry["by"],
             "time": entry["time"], "retired_to": None if kept is None else str(kept),
             "config_check": row["check"]}
    if hook is not None and hook._claim_why:
        stamp["start_claim_taken_over"] = hook._claim_why
    if row["check"] == "kind":
        what = (f"it passes the validator's checks of contract {new}, its config under "
                f"its kind {row['kind']} among them")
    elif row["check"] == "model":
        what = (f"it passes the validator's checks of contract {new} and, with no "
                "contract kind, its config passes the contract's groups for its model "
                f"{now.get('model')}")
    else:
        what = ("unchecked: it names no contract kind, so the contract pins none of its "
                f"config's values and its config was not compared with contract {new}; "
                "only the validator's other checks of that contract ran, and they pass")
    now["history"].append({
        "status": now["status"], "time": entry["time"], "job": None, "env_steps": None,
        "reason": (f"contract reinstalled: {what}; re-stamped from {row['from']}: "
                   f"{entry['reason']}"),
        "contract_restamped": stamp})
    write_into_run(d, MANIFEST, lambda p: atomic_write_json(p, now))
    return None


def reinstall_contract(reason: str, apply: bool = False) -> dict:
    """Install the tree's contract in a store that holds another one, and
    re-stamp the runs it still covers (`pm contract reinstall --reason TEXT
    [--apply]`). Returns the report; with ``apply`` False (the default)
    nothing is written.

    a. The installed contract_v1.json and its hash file move into
       ``contract/retired/<old sha256>_<UTC>/`` (never deleted), and
       ``contract.install`` installs the tree's copy. A hash file that
       names another sha256 moves too, even with no contract beside it
       (an apply stopped between its two renames), into the directory its
       contract went to (``_retire_moves``), so install never overwrites
       it. The test-set registry
       is left alone; if the store's copy differs from git's it refuses
       (StoreError, naming the entries that differ) before anything moves.
    b. Every run whose manifest names another contract sha256 is checked
       with the validator's checks that read the contract, on a copy of its
       manifest carrying the tree's sha256 (``contract_recheck``): its
       config under its recorded kind, and what the config does not hold
       (a decode pretraining's record, a fork's pretraining, a complete
       run's records). A paper Agent-HaSH training with no kind,
       registered or not, is checked against its model's groups
       (``config_check_of`` "model"); any other run with no kind has no
       config check, and one that passes the rest is re-stamped all the
       same but reported apart (``unchecked``), its history entry saying
       its config was not compared. One that passes is re-stamped:
       ``manifest.contract.sha256`` becomes the new
       sha256, and a history entry at its current status names the old and
       new sha256, the reason, who and when (``contract_restamped``). A
       registered T1 training keeps ``registered`` and its file hashes. A
       read-only run directory gets its write bit for the write and loses
       it again (``write_into_run``), as the validator's write does. Each
       manifest is read again just before its write and written from that
       read, so a write made since (a verdict) is kept; a run whose status,
       config or contract changed since the check is skipped and reported
       (``_restamp``). A run that is not complete may start, so its
       re-stamp holds its start claim (``_start_claim``, role
       ``restamp``): a training's link that starts meanwhile is RunBusy,
       and a start that holds the claim first wins, its run skipped. A
       protocol driver's move to running takes no start claim, which is
       why --apply also waits for the launcher's workers (below).
       A run that fails is left as it is and listed as needing a rerun
       under the new contract (runbook §0.4, 12-02: a run made under the
       draft is rerun if a value it used changes).
    c. Every ended run it checked, re-stamped or listed for a rerun, is
       validated again and gets the verdict in its manifest
       (``_revalidate``), so a rerun no longer counts as valid; so does an
       ended run re-stamped by an earlier pass whose verdict names another
       contract. The report's ``validated`` lists each verdict.
    d. The index is rebuilt (with the smoke and regression runs if the old
       index held them), after the verdicts.

    Stop every worker first. Refused with ``apply`` (StoreError, nothing
    written) while any run is running, since its trainer or driver writes
    its manifest, and while the launcher's queue under the store holds a
    claimed run (``queue/claimed/<job>/<run_id>.json``, ``_queue_claims``;
    the report's ``queue_claimed``), since its worker may start it at any
    moment, and while any worker's heartbeat is fresh
    (``queue/workers/<job>/heartbeat.json``, ``_fresh_workers``; the
    report's ``workers_fresh``), since a running worker with no claim may
    claim one next. All three checks are snapshots; the start claim covers
    a training link that starts after them, but not a protocol driver that
    a worker starts, hence the rule to stop every worker first. Running it
    again after a part-way apply finishes the job: a contract already
    installed is not moved, runs already re-stamped are not touched (but
    validated if their verdict names the old contract), and each re-stamp's
    ``retired_to`` is where the contract it was planned under is kept now
    (``_retired_dir_of``), whichever pass moved it.
    An unreadable manifest is reported and left alone.
    """
    if not (isinstance(reason, str) and reason.strip()):
        raise StoreError("reinstalling the contract needs a reason")
    reason = reason.strip()
    new = contract.sha256()                     # the tree's file is the frozen one
    inst = contract.installed_path()
    hfile = inst.parent / contract.HASH_NAME
    diff = _registry_difference(contract.registry_path(), contract.repo_registry_path())
    if diff is not None and contract.registry_path().exists():
        raise StoreError(f"{diff}. reinstall leaves the registry alone, so it refuses; "
                         "reconcile the two copies first")
    old = file_sha256(inst) if inst.exists() else None
    held = hfile.read_text().split()[:1] if hfile.exists() else []
    hsha = held[0] if held and re.fullmatch(r"[0-9a-f]{64}", held[0]) else None
    pending: list[tuple[Path, str]] = []
    if old is not None and old != new:
        pending.append((inst, old))
    if hfile.exists() and hsha != new:
        # The installed copy's hash file, or one an apply left behind when it
        # stopped between its two renames: retired too, never overwritten.
        pending.append((hfile, hsha or old or "unknown"))
    moves = _retire_moves(pending)
    report = {"apply": bool(apply), "reason": reason, "installed_sha256": old,
              "hash_file_sha256": hsha, "new_sha256": new, "moves": moves,
              "install": old != new or hsha != new,
              "restamped": [], "unchecked": [], "reruns": [], "running": [],
              "skipped": [], "unreadable": [], "current": 0, "validated": [],
              "index": None}
    checked = {}
    stale_verdicts = []
    for d in all_runs():
        try:
            m = read_manifest(d)
        except (StoreError, ValueError, OSError) as exc:
            report["unreadable"].append({"run_id": d.name, "why": str(exc)})
            continue
        was = (m.get("contract") or {}).get("sha256")
        if was == new:
            report["current"] += 1
            # Re-stamped by an earlier pass that stopped before its verdicts.
            if (m["status"] in ("complete", *STOPPED) and
                    (m.get("validation") or {}).get("contract_sha256") not in (None, new)):
                stale_verdicts.append(m["run_id"])
            continue
        row = {"run_id": m["run_id"], "status": m["status"], "from": was,
               "kind": (m.get("contract") or {}).get("kind"), "check": config_check_of(m)}
        if m["status"] == "running":
            report["running"].append(row)
            continue
        problems = contract_recheck(m, d)
        if problems:
            report["reruns"].append({**row, "problems": problems})
        else:
            report["restamped" if row["check"] else "unchecked"].append(row)
            checked[m["run_id"]] = m
    report["queue_claimed"] = _queue_claims()
    report["workers_fresh"] = _fresh_workers()
    if not apply:
        return report
    if report["running"]:
        raise StoreError(f"{len(report['running'])} run(s) are running "
                         f"({[r['run_id'] for r in report['running']][:5]}); their "
                         "trainers write their manifests, so reinstall --apply waits until "
                         "none is. Nothing was written")
    if report["queue_claimed"]:
        raise StoreError(f"the launcher's queue holds {len(report['queue_claimed'])} claimed "
                         f"run(s) ({report['queue_claimed'][:5]}) under "
                         f"{paths.queue_dir() / 'claimed'}: a worker may start one at any "
                         "moment, so reinstall --apply waits until every worker has stopped "
                         "and returned its claims. Nothing was written")
    if report["workers_fresh"]:
        rows = [f"{w['job']} ({w['age_s']} s ago)" for w in report["workers_fresh"][:5]]
        raise StoreError(f"{len(report['workers_fresh'])} of the launcher's workers beat "
                         f"recently under {paths.queue_dir() / 'workers'} ({rows}): a "
                         "running worker may claim a run and start its protocol driver, "
                         "whose move to running takes no start claim, so reinstall --apply "
                         "waits until every worker has stopped (its last beat is 'exited', "
                         "or it is three intervals old). Nothing was written")
    for src, dst in moves:
        Path(dst).parent.mkdir(parents=True, exist_ok=True)
        os.rename(src, dst)
    contract.install()                  # writes only what is missing or not the tree's
    entry = {"time": now_iso(), "by": _who(), "new": new, "reason": reason}
    done: dict[str, list] = {"restamped": [], "unchecked": []}
    for row in [*report["restamped"], *report["unchecked"]]:
        d = paths.run_dir(row["run_id"])
        before = checked[row["run_id"]]
        try:
            if before["status"] == "complete":
                why = _restamp(d, row, before, entry)
            else:
                # A run that is not complete may start: hold its start claim,
                # so a link that starts meanwhile is RunBusy and the re-stamp
                # never writes back the planned manifest over its move.
                with _start_claim(d, "a contract re-stamp waits until no link is starting",
                                  role="restamp") as hook:
                    why = _restamp(d, row, before, entry, hook)
        except RunBusy as exc:
            why = (f"a start holds its start claim, so it is left as it is; run the "
                   f"reinstall again once no start is under way ({exc})")
        except StoreError as exc:
            why = f"its start claim could not be taken, so it is left as it is ({exc})"
        if why is None:
            done["restamped" if row["check"] else "unchecked"].append(row)
        else:
            report["skipped"].append({**row, "why": why})
    report.update(done)
    report["validated"] = _revalidate(
        [r["run_id"] for r in [*done["restamped"], *done["unchecked"], *report["reruns"]]]
        + stale_verdicts)
    nonpaper = False
    if index_path().exists():
        import csv
        with open(index_path(), newline="") as f:
            nonpaper = any(r.get("kind") in NONPAPER_KINDS for r in csv.DictReader(f))
    report["index"] = str(write_index(nonpaper=nonpaper))
    return report


# ---------------------------------------------------------------------------
# The index
# ---------------------------------------------------------------------------

INDEX_COLUMNS = (
    "run_id", "kind", "status", "reason", "valid", "superseded", "thread", "model", "method",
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


def superseded_reason(m: Mapping, parents: dict | None = None) -> str | None:
    """``superseded(m)``'s reason, or None; ``parents`` caches the manifests
    of the parents, and of their parents at any depth, by id (None for one
    that cannot be read), so each is read once however many runs share it."""
    if _read_file(m) is None:
        return None
    sup = superseded(m, None, parents={} if parents is None else parents)
    return None if sup is None else sup["reason"]


def _index_row(d: Path, parents: dict | None = None) -> dict:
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
        "superseded": superseded_reason(m, parents),
    })
    return row


def build_index(nonpaper: bool = False):
    """The index as a DataFrame, one row per run directory.

    Failed, killed and unreadable runs stay in. Smoke and regression runs are
    left out unless ``nonpaper``, so a table of paper results never counts them.
    ``superseded`` holds the reason a protocol run is superseded (its parent
    retired the checkpoint it read), else empty; the loader leaves those out.
    """
    import pandas as pd

    parents: dict = {}
    rows = [_index_row(d, parents) for d in all_runs()]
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


def _cmd_resume(args) -> int:
    mark = mark_resume(args.run_id, args.reason, beyond_limit=args.beyond_limit)
    print(f"{args.run_id}: resume mark by {mark['by']} at {mark['time']} for its "
          f"{mark['answers']['status']} ({mark['answers']['reason']}); the next "
          "continuation from its resume point consumes it")
    return 0


def _cmd_index(args) -> int:
    df = build_index(nonpaper=args.nonpaper)
    path = write_index(df=df)
    counts = df.groupby(["status", "valid"], dropna=False).size()
    left_out = "" if args.nonpaper else " (smoke and regression runs left out)"
    print(f"wrote {path}: {len(df)} runs{left_out}")
    for (status, valid), n in counts.items():
        print(f"  {status:<10} valid={valid}  {n}")
    sup = df[df["superseded"].notna()]
    if len(sup):
        print(f"  superseded (left out of the loader and the scorer): {len(sup)}")
        for rid, why in zip(sup["run_id"], sup["superseded"]):
            print(f"    {rid}: {why}")
    writable = writable_complete_runs(df["run_id"][df["status"] == "complete"])
    if writable:
        print(f"  WARNING: {len(writable)} complete run(s) are not read-only (the index "
              "and the loader still count them; a person restores the modes):")
        for rid, why in writable.items():
            print(f"    {rid}: {why}")
    return 0


def writable_complete_runs(run_ids) -> dict[str, str]:
    """Round 16 item 6: the complete runs among ``run_ids`` whose directory
    or files carry a write bit, each with its warning (``writable_warning``).
    `pm index` prints them; nothing refuses on them."""
    out = {}
    for rid in run_ids:
        d = paths.run_dir(str(rid))
        with contextlib.suppress(OSError):
            w = writable_warning(d)
            if w:
                out[str(rid)] = w
    return out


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
    m = subparsers.add_parser(
        "resume", help="decide that a failed or killed training may continue from its "
        "resume point; the next continuation consumes the mark and logs it")
    m.add_argument("run_id")
    m.add_argument("--reason", required=True, help="why it may run again; logged")
    m.add_argument("--beyond-limit", action="store_true",
                   help="resubmit a run already resubmitted the runbook §9 limit of "
                   f"{RESUBMIT_LIMIT} times after it stopped; a person's decision, "
                   "logged with who and when (the watchdog never passes it)")
    m.set_defaults(func=_cmd_resume)
