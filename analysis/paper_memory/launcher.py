"""The launcher: profiles, training chains, the run queue and packed workers
(B7; runbook §8.2, §8.3 and §9).

    scripts/pm plan <tranche.yaml>                      # planned manifests, queue entries
    scripts/pm plan <tranche.yaml> --rerun RUN_ID --reason TEXT
    scripts/pm launch <tranche> [--smoke] [--dry-run]   # submit trainings and workers
    scripts/pm worker --tranche T --profile P --batch B # inside a worker job
    scripts/pm worker --link RUN_ID --batch B           # inside a training link's job
    scripts/pm worker --return-dead                     # return dead workers' claims

A tranche (runbook §11) is a YAML file. ``profile`` is the default profile of
its runs; each run is a training (``training:``) or a set of protocol runs
(``pretraining:``)::

    tranche: T4-pilot
    profile: train-ictx
    runs:
      - training: T4-ictx-gru512-xi-s42       # the run id; smoke: true prefixes smoke--
        contract_kind: ictx-train
        args: [--encoder_checkpoint, ..., --hidden_size, "512", ...]
      - pretraining: T1-agenthash-noxi-s42@final
        profile: worker
        checkpoint_path: /orcd/.../navigate_final.pt   # default: the store's ckpts/navigate_<ckpt>.pt
        schedules: [100, 200]
        n_arenas: 30
        protocol_seeds: 0-7

A protocol entry may also give ``model`` and ``method`` (the run id's model
part is ``{model}-{method}``, as in ``T2-iw-ewc-noxi-s42@final--10x200--p3``),
``arm`` (it must be the pretraining's), ``driver`` and ``driver_args``, and
``grid_points`` (a mapping from a grid point's name to its extra driver
arguments, one tuning run per point, ids ending ``--g<name>``).

The store's queue (runbook §6) holds the launcher's records:

    queue/todo/<run_id>.json              one file per protocol or tuning run waiting
    queue/claimed/<job>/<run_id>.json     claimed by worker job <job> (an atomic rename)
    queue/done/<run_id>.json              finished: outcome complete, failed, refused or crashed
    queue/trainings/<run_id>.json         a training's trainer, flags and profile, from pm plan
    queue/tranches/<name>.yaml, .json     the tranche as planned and its run ids
    queue/batches/<batch>.json            one launch: code sha and snapshot, profiles, jobs
    queue/chains/<run_id>.jsonl           a training's links: submitted, started, ended
    queue/workers/<job>/                  a worker's heartbeat.json and worker.json

Every job is named ``pm-<run_id>`` (a training link) or
``pm-worker-<tranche>-<n>`` (a worker), so the watchdog sees only this work.
Its Slurm log is ``cls_paths.logs_dir()/pm_<job>.out``; a training's ``log``
symlink points at its current link's log, and a protocol run's at the log the
worker writes for it under ``pm_worker_<job>/``.

Training chains. ``pm launch`` submits link 1. A link's job runs ``pm worker
--link``, which picks the trainer's command from the run directory at the
link's start: ``--continue_from <run>/ckpts/resume/latest.pt`` when that file
exists, a fresh start when ``ckpts/`` holds no checkpoint, and a refusal
otherwise. When the trainer ends, ``classify_link_end`` reads its exit code,
its LINK_DONE or TRAINING_DONE line, the manifest and the heartbeat. Only a
link that printed LINK_DONE and left a resume file, a running manifest and a
link_done heartbeat submits the next link, so nothing is resubmitted after
TRAINING_DONE or a code error; anything else is left to the watchdog.

Workers. A worker claims a run of its tranche and profile by renaming its
queue file into ``queue/claimed/<job>/``; a rename succeeds for exactly one
worker. It runs up to K drivers at once as subprocesses, moves finished runs
to ``done/``, returns killed ones to ``todo/``, writes a heartbeat at least
every minute, and returns its claims and exits before its time limit. On
start it returns the claims of jobs Slurm no longer runs (preempted,
requeued, ended) and its own earlier claims (a requeued job keeps its id).

Maintenance. ``fit_window`` shortens or holds any job whose limit would cross
2026-12-15 00:00 to 21:00 (runbook §8.2); a held job carries ``--begin`` at
21:00, so the chains resume by themselves.
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import getpass
import importlib
import json
import math
import os
import re
import shlex
import signal
import socket
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import cls_paths

from . import paths, store

REPO_ROOT = Path(__file__).resolve().parents[2]


class LaunchError(Exception):
    """A tranche, plan or launch the launcher refuses."""


def _now() -> datetime:
    """Local wall time, naive, as Slurm reads --begin. Tests replace it."""
    return datetime.now()


# ---------------------------------------------------------------------------
# Profiles
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Profile:
    """How one run type is submitted. ``role`` is ``train`` (a chain of links)
    or ``worker`` (packed protocol and tuning runs)."""
    name: str
    role: str
    partitions: tuple[str, ...]
    time_min: int
    gres: str
    cpus: int
    source: str                                  # where the numbers came from
    smoke: bool = False
    requeue: bool = False
    # Partitions the watchdog adds after an hour pending (runbook §9); never
    # in the first submission.
    overflow: tuple[str, ...] = ()
    # Below this, a job that would cross the maintenance window is held until
    # it ends instead of shortened.
    min_time_min: int = 60
    # Trainings.
    mem_gb: int | None = None
    exit_min: tuple[float, ...] = ()             # per link; the last value repeats
    resume_every: int | None = None
    # Workers.
    k: int | None = None                         # runs at once per GPU (G2)
    mem_base_gb: int = 0
    mem_per_run_gb: int = 0
    claim_cutoff_min: float = 0.0                # no new claim with less time left
    exit_margin_min: float = 0.0                 # stop and return claims this early
    max_workers: int = 1

    def exit_min_for(self, link: int) -> float | None:
        if not self.exit_min:
            return None
        return self.exit_min[min(link, len(self.exit_min)) - 1]

    def mem_for(self, k: int | None = None) -> int:
        if self.role == "train":
            return int(self.mem_gb)
        k = self.k if k is None else k
        return int(self.mem_base_gb + self.mem_per_run_gb * int(k))


TRAIN_PARTITIONS = ("ou_bcs_normal", "pi_fiete")     # runbook §8.2: non-preemptible

PROFILES: dict[str, Profile] = {p.name: p for p in (
    Profile(
        name="train-ictx", role="train", partitions=TRAIN_PARTITIONS,
        time_min=330, gres="gpu:a100:1", cpus=4, mem_gb=48,
        exit_min=(15,), resume_every=2, min_time_min=60,
        source=(
            "time: 5.5 h links (runbook §8.2). gres: both widths need an 80 GB GPU, "
            "48.5 GB at width 512 and 66 GB at 2048 (runbook §0.2, B13), and every "
            "A100 in the 34 pm_build logs of 2026-12-02 is an 'NVIDIA A100 80GB "
            "PCIe' (no Slurm feature tells 40 GB from 80 GB). cpus: 1.1 to 1.8 CPUs "
            "busy on average, sacct TotalCPU/Elapsed of B13's jobs 31374327 "
            "(15:48/14:06) and 31383350 (38:24/20:56). mem: MaxRSS 27.4 GB (31374327, "
            "width 512, 10 arenas), 27.4 GB (31374328, width 2048), 27.8 GB "
            "(31383350); 48 GB is 1.7 times that. exit_min 15 and resume_every 2: "
            "B13's pilot command (smoke/pm_build/B13/pilot_cmd.sh); about 400 s per "
            "update at 10 arenas (runbook §0.2), so 15 min covers an update and the "
            "resume write, and a crash loses at most 2 updates")),
    Profile(
        name="train-iw", role="train", partitions=TRAIN_PARTITIONS,
        time_min=330, gres="gpu:1", cpus=4, mem_gb=48,
        exit_min=(15,), resume_every=25, min_time_min=60,
        source=(
            "the in-weights agent is Agent-HaSH's controller (runbook D2), so "
            "Agent-HaSH's measured training: 16.3 s per update on an A100, 10.6 to "
            "11.6 on an H100, 28 GB of RAM and one busy CPU (runbook §8.3). time: 5.5 "
            "h links (§8.2). mem 48 GB is 1.7 times 28 GB. resume_every 25: at 16.3 s "
            "per update a crash loses at most 6.8 min. G2 replaces these with the "
            "pretraining's own measurements")),
    Profile(
        name="worker", role="worker", partitions=("ou_bcs_low",),
        overflow=("mit_preemptable", "mit_normal_gpu"), requeue=True,
        time_min=240, gres="gpu:1", cpus=16, k=None,
        mem_base_gb=8, mem_per_run_gb=2, claim_cutoff_min=30, exit_margin_min=5,
        min_time_min=45, max_workers=64,
        source=(
            "partitions, requeue, time up to 4 h and 8 to 16 CPUs: runbook §8.2; "
            "max_workers 64: ou_bcs_low's cap of 64 GPUs (§8.1). k: set from gate G2 "
            "(pm launch refuses a worker profile without it, or takes --k). "
            "mem_per_run 2 GB: an Agent-HaSH protocol run at 10 x 200 peaked at 1.40 "
            "GB RSS, took 11:42 and 97% of one CPU, and used 0.6 GB of GPU (B6, job "
            "31384564: smoke/pm_build/B6/time_10x200.txt, contract_gpu_mem_31384564."
            "txt). claim_cutoff 30 min: 2.5 times that run's 11:42; G2 replaces it. "
            "exit_margin 5 min: SIGTERM, the drivers' killed records and the claim "
            "returns take seconds, and Slurm's KillWait is 30 s. min_time 45 min: "
            "the claim cutoff, the exit margin and 10 min of work")),
    Profile(
        name="smoke-train", role="train", partitions=TRAIN_PARTITIONS, smoke=True,
        time_min=15, gres="gpu:a100:1", cpus=4, mem_gb=48,
        exit_min=(13, 3), resume_every=1, min_time_min=10,
        source=(
            "time 15 min: a builder's smoke job (runbook §7.1). gres, cpus, mem: as "
            "train-ictx. exit_min (13, 3): link 1 ends after its first update "
            "(B13 job 31383350's L.log: 176 s from launch to the trainer's link-exit "
            "line, then 56.9 s for u1 at 2 arenas), and link 2 runs to the end of a "
            "short schedule")),
    Profile(
        name="smoke-worker", role="worker",
        partitions=("ou_bcs_low", "ou_bcs_normal", "pi_fiete"), smoke=True,
        requeue=True, time_min=15, gres="gpu:1", cpus=4, k=2,
        mem_base_gb=8, mem_per_run_gb=2, claim_cutoff_min=3, exit_margin_min=2,
        min_time_min=10, max_workers=1,
        source=(
            "time 15 min: a builder's smoke job (runbook §7.1); k 2 runs both smoke "
            "runs at once; memory as worker; the non-preemptible partitions are "
            "listed beside ou_bcs_low so a smoke starts in minutes")),
)}


# ---------------------------------------------------------------------------
# The queue's layout
# ---------------------------------------------------------------------------

def todo_dir() -> Path:
    return paths.queue_dir() / "todo"


def claimed_dir(job: str | None = None) -> Path:
    d = paths.queue_dir() / "claimed"
    return d if job is None else d / str(job)


def done_dir() -> Path:
    return paths.queue_dir() / "done"


def tranches_dir() -> Path:
    return paths.queue_dir() / "tranches"


def trainings_dir() -> Path:
    return paths.queue_dir() / "trainings"


def batches_dir() -> Path:
    return paths.queue_dir() / "batches"


def chains_dir() -> Path:
    return paths.queue_dir() / "chains"


def workers_dir() -> Path:
    return paths.queue_dir() / "workers"


def slurm_log(job: str) -> Path:
    """The Slurm log of a launcher job (``--output`` with %j filled in)."""
    return cls_paths.logs_dir() / f"pm_{job}.out"


def worker_log_dir(job: str) -> Path:
    return cls_paths.logs_dir() / f"pm_worker_{job}"


def _qfile(run_id: str) -> str:
    return f"{run_id}.json"


def _read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text())


def _write_json(path: Path, obj: Any) -> None:
    store.atomic_write_json(Path(path), obj)


def find_queue_file(run_id: str) -> Path | None:
    """Where a run's queue file is: todo, a worker's claim, or done."""
    name = _qfile(run_id)
    for p in (todo_dir() / name, done_dir() / name):
        if p.exists():
            return p
    base = claimed_dir()
    if base.exists():
        for d in sorted(base.iterdir()):
            if (d / name).exists():
                return d / name
    return None


# ---------------------------------------------------------------------------
# Tranches
# ---------------------------------------------------------------------------

TRANCHE_KEYS = frozenset({"tranche", "profile", "runs", "note"})
TRAINING_KEYS = frozenset({"training", "smoke", "entry", "contract_kind", "method",
                           "note", "profile", "args"})
PROTOCOL_KEYS = frozenset({"pretraining", "model", "method", "arm", "checkpoint_path",
                           "schedules", "n_arenas", "protocol_seeds", "grid_points",
                           "driver", "driver_args", "smoke", "profile", "note"})
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
_MODULE_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*$")

# The trainer every paper training runs; a smoke training may name another
# module that has the same ``build_run(argv)`` (the tests' fake trainer).
PAPER_ENTRIES = frozenset({"hopfield_nav.train_navigate"})
DEFAULT_ENTRY = "hopfield_nav.train_navigate"

# Trainer flags the launcher sets for every link, so a tranche may not.
LAUNCHER_FLAGS = frozenset({"--save_dir", "--pm_run_dir", "--continue_from", "--device",
                            "--exit_before_slurm_end_min", "--resume_every"})


@dataclass(frozen=True)
class Driver:
    """A protocol driver: the module workers run with ``python -m`` and whose
    ``plan_fields`` gives the manifest fields the driver itself will plan."""
    module: str
    models: tuple[str, ...] | None = None     # None: any model
    smoke_only: bool = False


DRIVERS: dict[str, Driver] = {
    # B6's driver (analysis/paper_memory/protocol.py on pm-B6-protocol).
    "agenthash": Driver("analysis.paper_memory.protocol", models=("agenthash",)),
    # A stand-in that writes valid records without a model, for smoke runs.
    "fake": Driver("analysis.paper_memory.tests.fake_driver", smoke_only=True),
}
DEFAULT_DRIVER = {"agenthash": "agenthash"}
PLAN_FUNCTION = "plan_fields"


@dataclass(frozen=True)
class RunSpec:
    """One run of a tranche, before or after it is planned."""
    run_id: str
    kind: str                 # the store's kind: training, protocol or smoke
    shape: str                # training or protocol
    tranche: str
    profile: str
    note: str | None = None
    method: str | None = None
    # Trainings.
    entry: str | None = None
    args: tuple[str, ...] = ()
    contract_kind: str | None = None
    # Protocol runs.
    driver: str | None = None
    module: str | None = None
    checkpoint: str | None = None
    stream: int | None = None
    protocol_seed: int | None = None
    n_arenas: int | None = None
    episodes: int | str | None = None
    driver_args: tuple[str, ...] = ()
    pretraining: str | None = None   # "<training id>@<label>", the checkpoint it reads

    @property
    def smoke(self) -> bool:
        return self.kind == "smoke"

    def training_record(self) -> dict:
        """What ``queue/trainings/<run_id>.json`` holds; a second plan must
        match it."""
        return {"run_id": self.run_id, "tranche": self.tranche, "profile": self.profile,
                "entry": self.entry, "args": list(self.args),
                "contract_kind": self.contract_kind, "method": self.method,
                "note": self.note}

    def protocol_args(self) -> list[str]:
        """The driver's command line (B6's interface), without ``--log``,
        which the worker adds."""
        return ["--run-id", self.run_id, "--checkpoint", str(self.checkpoint),
                "--pretraining", str(self.pretraining),
                "--stream", str(self.stream), "--protocol-seed", str(self.protocol_seed),
                "--n-arenas", str(self.n_arenas), "--episodes", str(self.episodes),
                *self.driver_args]


def parse_seeds(v: Any) -> list[int]:
    """Protocol seeds from an int, a list, or text such as ``0-7`` or ``0,3,5-7``."""
    items = v if isinstance(v, list) else [v]
    out: list[int] = []
    for it in items:
        if isinstance(it, bool):
            raise LaunchError(f"protocol seed {it!r} is not a number")
        if isinstance(it, int):
            out.append(it)
            continue
        for part in str(it).split(","):
            part = part.strip()
            m = re.fullmatch(r"(\d+)-(\d+)", part)
            if m:
                a, b = int(m.group(1)), int(m.group(2))
                if b < a:
                    raise LaunchError(f"protocol seed range {part!r} runs backwards")
                out.extend(range(a, b + 1))
            elif re.fullmatch(r"\d+", part):
                out.append(int(part))
            else:
                raise LaunchError(f"protocol seeds {v!r}: {part!r} is not a seed or a range")
    if len(set(out)) != len(out):
        raise LaunchError(f"protocol seeds {v!r} repeat a seed")
    return out


def _ints(v: Any, what: str) -> list:
    items = v if isinstance(v, list) else [v]
    for it in items:
        if isinstance(it, bool) or not (isinstance(it, int) or
                                        (isinstance(it, str) and re.fullmatch(r"[a-z][a-z0-9]*", it))):
            raise LaunchError(f"{what} {it!r} is neither a positive number nor a name")
        if isinstance(it, int) and it < 1:
            raise LaunchError(f"{what} {it!r} must be at least 1")
    return items


def _args(v: Any, what: str) -> tuple[str, ...]:
    if v is None:
        return ()
    if isinstance(v, str):
        return tuple(shlex.split(v))
    if isinstance(v, list) and all(isinstance(a, (str, int, float)) and not isinstance(a, bool)
                                   for a in v):
        return tuple(str(a) for a in v)
    raise LaunchError(f"{what} must be a list of strings or one string")


def _owned_flags(args: Sequence[str]) -> list[str]:
    return sorted({a.split("=", 1)[0] for a in args if a.split("=", 1)[0] in LAUNCHER_FLAGS})


def _unknown(entry: Mapping, allowed: frozenset, where: str) -> None:
    extra = sorted(set(entry) - allowed)
    if extra:
        raise LaunchError(f"{where}: unknown keys {extra} (allowed: {sorted(allowed)})")


def _expand_training(name: str, default_profile: str | None, r: Mapping,
                     where: str) -> RunSpec:
    _unknown(r, TRAINING_KEYS, where)
    smoke = bool(r.get("smoke", False))
    rid_in = str(r["training"])
    if rid_in.startswith("smoke--"):
        raise LaunchError(f"{where}: write the training id without smoke--; "
                          "smoke: true adds it")
    rid = f"smoke--{rid_in}" if smoke else rid_in
    parsed = store.parse_run_id(rid)
    if parsed.shape != "training":
        raise LaunchError(f"{where}: {rid_in!r} is a {parsed.shape} id, not a training id")
    entry = str(r.get("entry") or DEFAULT_ENTRY)
    if not _MODULE_RE.match(entry):
        raise LaunchError(f"{where}: entry {entry!r} is not a module name")
    if not smoke and entry not in PAPER_ENTRIES:
        raise LaunchError(f"{where}: a paper training runs {sorted(PAPER_ENTRIES)}, "
                          f"not {entry!r}")
    args = _args(r.get("args"), f"{where}: args")
    owned = _owned_flags(args)
    if owned:
        raise LaunchError(f"{where}: {owned} are the launcher's to set for every link")
    profile = r.get("profile") or default_profile
    if not profile:
        raise LaunchError(f"{where}: no profile (give one for the tranche or the run)")
    return RunSpec(run_id=rid, kind=parsed.kind, shape="training", tranche=name,
                   profile=str(profile), note=r.get("note"), method=r.get("method"),
                   entry=entry, args=args, contract_kind=r.get("contract_kind"))


def _expand_protocol(name: str, default_profile: str | None, r: Mapping,
                     where: str) -> list[RunSpec]:
    _unknown(r, PROTOCOL_KEYS, where)
    smoke = bool(r.get("smoke", False))
    pre = str(r["pretraining"])
    if "@" not in pre:
        raise LaunchError(f"{where}: pretraining {pre!r} needs @<checkpoint>, e.g. @final")
    tid, ckpt = pre.split("@", 1)
    t = store.parse_run_id(tid)
    if t.shape != "training" or t.kind != "training":
        raise LaunchError(f"{where}: pretraining {pre!r} must name a paper training id "
                          "and a checkpoint")
    if not re.fullmatch(r"[A-Za-z0-9]+", ckpt):
        raise LaunchError(f"{where}: checkpoint {ckpt!r} must be letters and digits")
    arm = r.get("arm", t.arm)
    if arm != t.arm:
        raise LaunchError(f"{where}: arm {arm!r} is not the pretraining's arm {t.arm!r}")
    fam = store.model_family(t.model)
    model = r.get("model")
    if model is not None and model != fam:
        raise LaunchError(f"{where}: model {model!r} is not the pretraining's model {fam!r}")
    method = r.get("method")
    if method is None:
        model_part = t.model
    else:
        # B5 rounds 5 and 6: the id's model part is the family, the method, then
        # the parent's name, so T2-iw-pre-noxi-s42 tested with ewc is
        # T2-iw-ewc-pre-noxi-s42@final, and tests of two parents never share an id.
        rest = t.model.split("-")[1:]
        if not re.fullmatch(r"[A-Za-z0-9]+", str(method)):
            raise LaunchError(f"{where}: method {method!r} must be letters and digits")
        if not rest:
            raise LaunchError(f"{where}: pretraining {tid}'s model part {t.model!r} has no "
                              "name after the family, so no run id can say that a "
                              f"{method} test reads it (B5 rounds 5 and 6)")
        model_part = "-".join([fam, str(method), *rest])
    driver = r.get("driver") or DEFAULT_DRIVER.get(store.model_family(model_part))
    if driver is None:
        raise LaunchError(f"{where}: no protocol driver for model "
                          f"{store.model_family(model_part)!r} yet; give driver:")
    if driver not in DRIVERS:
        raise LaunchError(f"{where}: unknown driver {driver!r} ({sorted(DRIVERS)})")
    drv = DRIVERS[driver]
    if drv.smoke_only and not smoke:
        raise LaunchError(f"{where}: driver {driver!r} is for smoke runs only")
    if drv.models is not None and store.model_family(model_part) not in drv.models:
        raise LaunchError(f"{where}: driver {driver!r} runs {list(drv.models)}, not "
                          f"{store.model_family(model_part)!r}")
    if r.get("checkpoint_path"):
        ckpt_path = str(r["checkpoint_path"])
        if not os.path.isabs(ckpt_path):
            raise LaunchError(f"{where}: checkpoint_path {ckpt_path!r} must be absolute "
                              "(B5 round 6)")
    else:
        fname = store.checkpoint_file(ckpt, t.thread)
        if fname is None:
            raise LaunchError(f"{where}: @{ckpt} is neither final nor a step target as B13 "
                              "labels it (16M, 500K), nor u<N> in thread T1; give "
                              "checkpoint_path")
        ckpt_path = str(_save_dir(tid) / fname)
    for key in ("schedules", "n_arenas", "protocol_seeds"):
        if key not in r:
            raise LaunchError(f"{where}: protocol runs need {key}")
    schedules = _ints(r["schedules"], "schedule")
    n_list = _ints(r["n_arenas"], "n_arenas")
    if any(not isinstance(n, int) for n in n_list):
        raise LaunchError(f"{where}: n_arenas must be numbers")
    seeds = parse_seeds(r["protocol_seeds"])
    base_args = _args(r.get("driver_args"), f"{where}: driver_args")
    grid = r.get("grid_points")
    if grid is None:
        points: list[tuple[str | None, tuple[str, ...]]] = [(None, ())]
    elif isinstance(grid, Mapping) and grid:
        points = [(str(g), _args(a, f"{where}: grid point {g}")) for g, a in grid.items()]
    else:
        raise LaunchError(f"{where}: grid_points must map grid point names to driver args")
    profile = r.get("profile") or default_profile
    if not profile:
        raise LaunchError(f"{where}: no profile (give one for the tranche or the run)")
    train_part = f"{t.thread}-{model_part}-{arm}-s{t.seed}"
    out = []
    for n in n_list:
        for sch in schedules:
            for p in seeds:
                for g, gargs in points:
                    rid = store.protocol_id(train_part, ckpt, n, sch, p, g)
                    if smoke:
                        rid = f"smoke--{rid}"
                    kind = store.parse_run_id(rid).kind
                    out.append(RunSpec(
                        run_id=rid, kind=kind, shape="protocol", tranche=name,
                        profile=str(profile), note=r.get("note"), method=method,
                        driver=driver, module=drv.module, checkpoint=ckpt_path,
                        stream=t.seed, protocol_seed=p, n_arenas=n, episodes=sch,
                        driver_args=base_args + gargs, pretraining=pre))
    return out


def _save_dir(training: str) -> Path:
    """Where a store training writes its checkpoints: the save_dir its planned
    config names, else ``<run>/ckpts`` (the launcher's own choice)."""
    try:
        sd = (store.read_manifest(training).get("config") or {}).get("save_dir")
    except (store.StoreError, OSError, ValueError):
        sd = None
    return Path(sd) if isinstance(sd, str) and sd.strip() else paths.run_dir(training) / "ckpts"


def load_tranche(path: str | os.PathLike) -> tuple[dict, str]:
    import yaml

    text = Path(path).read_text()
    t = yaml.safe_load(text)
    if not isinstance(t, dict):
        raise LaunchError(f"{path}: a tranche is a mapping with tranche, profile and runs")
    return t, text


def expand(t: Mapping) -> list[RunSpec]:
    """A tranche's runs, with their ids; LaunchError on anything malformed.
    Pure: nothing is read or written but the run ids' grammar."""
    _unknown(t, TRANCHE_KEYS, "tranche")
    name = t.get("tranche")
    if not isinstance(name, str) or not _NAME_RE.match(name):
        raise LaunchError(f"tranche name {name!r} must be letters, digits, '.', '_' or '-'")
    runs = t.get("runs")
    if not isinstance(runs, list) or not runs:
        raise LaunchError(f"tranche {name}: runs must be a non-empty list")
    specs: list[RunSpec] = []
    for i, r in enumerate(runs):
        where = f"tranche {name}, run {i}"
        if not isinstance(r, Mapping):
            raise LaunchError(f"{where}: each run is a mapping")
        try:
            if "training" in r and "pretraining" in r:
                raise LaunchError(f"{where}: a run is a training or protocol runs, not both")
            if "training" in r:
                specs.append(_expand_training(name, t.get("profile"), r, where))
            elif "pretraining" in r:
                specs.extend(_expand_protocol(name, t.get("profile"), r, where))
            else:
                raise LaunchError(f"{where}: give training: or pretraining:")
        except store.StoreError as exc:
            raise LaunchError(f"{where}: {exc}") from exc
    seen: set[str] = set()
    for s in specs:
        if s.run_id in seen:
            raise LaunchError(f"tranche {name}: run {s.run_id} appears twice")
        seen.add(s.run_id)
    wprof = sorted({s.profile for s in specs if s.shape == "protocol"})
    if len(wprof) > 1:
        raise LaunchError(f"tranche {name}: its protocol runs use profiles {wprof}; workers "
                          "are named per tranche (pm-worker-<tranche>-<n>), so a tranche "
                          "takes one worker profile")
    return specs


def check_profile(spec: RunSpec) -> Profile:
    """The run's profile, which must exist, suit its shape and match its
    smoke-ness (a smoke run never takes a paper profile, nor the reverse)."""
    prof = PROFILES.get(spec.profile)
    if prof is None:
        raise LaunchError(f"{spec.run_id}: unknown profile {spec.profile!r} "
                          f"({sorted(PROFILES)})")
    want = "train" if spec.shape == "training" else "worker"
    if prof.role != want:
        raise LaunchError(f"{spec.run_id}: profile {prof.name} is a {prof.role} profile; "
                          f"a {spec.shape} run needs a {want} profile")
    if prof.smoke != spec.smoke:
        raise LaunchError(f"{spec.run_id}: profile {prof.name} is "
                          f"{'' if prof.smoke else 'not '}a smoke profile, and the run "
                          f"is {'' if spec.smoke else 'not '}a smoke run")
    return prof


# ---------------------------------------------------------------------------
# Configs: the trainer's and the driver's
# ---------------------------------------------------------------------------

def _num(x: float) -> str:
    return str(int(x)) if float(x).is_integer() else repr(float(x))


def link_flags(profile: Profile, link: int) -> list[str]:
    """The flags a link of ``profile`` adds to the trainer's command. Both are
    store.SEGMENT_FIELDS: they may differ between links of one run."""
    out = []
    m = profile.exit_min_for(link)
    if m is not None:
        out += ["--exit_before_slurm_end_min", _num(m)]
    if profile.resume_every:
        out += ["--resume_every", str(profile.resume_every)]
    return out


def fresh_argv(spec: RunSpec, profile: Profile, link: int = 1) -> list[str]:
    """The trainer's flags for a fresh start: the tranche's flags, the run's
    save and store directories, and the link flags."""
    d = paths.run_dir(spec.run_id)
    return [*spec.args, "--save_dir", str(d / "ckpts"), "--pm_run_dir", str(d),
            "--device", "cuda", *link_flags(profile, link)]


def continue_argv(run_id: str, profile: Profile, link: int) -> list[str]:
    """The trainer's flags for a later link: everything else comes from the
    resume point (train_navigate's _CONTINUE_ALLOWED)."""
    return ["--continue_from", str(resume_path(run_id)), "--device", "cuda",
            *link_flags(profile, link)]


def resume_path(run_id: str) -> Path:
    return paths.run_dir(run_id) / "ckpts" / "resume" / "latest.pt"


def checkpoint_files(run_id: str) -> list[Path]:
    """Every checkpoint (``*.pt``) under the run's ``ckpts/``."""
    d = paths.run_dir(run_id) / "ckpts"
    return sorted(d.rglob("*.pt")) if d.exists() else []


_CONFIG_MARKER = "PM_CONFIG_JSON "
# train_navigate is a program (layer 7; test_layering rule 5 forbids importing
# it), so the launcher runs its build_run in a child process from the code the
# run will use and reads the config back as JSON. That is also the config the
# first link's TrainingHook compares with the planned one.
_CONFIG_SNIPPET = (
    "import dataclasses, importlib, json, sys\n"
    "cfg = importlib.import_module(sys.argv[1]).build_run(sys.argv[2:])[0]\n"
    "cfg = dataclasses.asdict(cfg) if dataclasses.is_dataclass(cfg) else cfg\n"
    f"print({_CONFIG_MARKER!r} + json.dumps(cfg, sort_keys=True, allow_nan=False))\n")


def build_training_config(entry: str, argv: Sequence[str],
                          code_dir: str | os.PathLike = REPO_ROOT) -> dict:
    """``asdict(entry.build_run(argv)[0])``, computed by ``code_dir``'s code
    in a child process. Slurm's variables are dropped, so the config does not
    depend on the job the planner runs in."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("SLURM_")}
    env["WANDB_MODE"] = "disabled"
    r = subprocess.run([sys.executable, "-c", _CONFIG_SNIPPET, entry, *argv],
                       cwd=str(code_dir), env=env, capture_output=True, text=True,
                       timeout=900)
    if r.returncode != 0:
        raise LaunchError(f"{entry}.build_run refused the command line (exit "
                          f"{r.returncode}):\n{(r.stderr or r.stdout)[-3000:]}")
    for line in r.stdout.splitlines():
        if line.startswith(_CONFIG_MARKER):
            return json.loads(line[len(_CONFIG_MARKER):])
    raise LaunchError(f"{entry}.build_run printed no config:\n{r.stdout[-2000:]}")


def protocol_fields(spec: RunSpec) -> dict:
    """The fields the driver's own ``plan_run`` will use, from its
    ``plan_fields``. A worker's driver plans the run again, and the store
    accepts that only when the config is identical, so the driver says what it
    will build."""
    try:
        mod = importlib.import_module(spec.module)
    except ImportError as exc:
        raise LaunchError(f"{spec.run_id}: cannot import the driver {spec.module}: {exc}")
    fn = getattr(mod, PLAN_FUNCTION, None)
    if fn is None:
        raise LaunchError(
            f"{spec.run_id}: the driver {spec.module} has no {PLAN_FUNCTION}(run_id, *, "
            "checkpoint, pretraining, stream, protocol_seed, n_arenas, episodes, "
            "driver_args). The "
            "launcher plans a protocol run's manifest before a worker runs it (runbook "
            "§8.3), and the driver's plan_run accepts it only with the same config, so "
            "the driver must build that config without the scaffold or a GPU")
    fields = dict(fn(spec.run_id, checkpoint=spec.checkpoint, pretraining=spec.pretraining,
                     stream=spec.stream, protocol_seed=spec.protocol_seed,
                     n_arenas=spec.n_arenas, episodes=spec.episodes,
                     driver_args=list(spec.driver_args)))
    bad = set(fields) - store.PLAN_FIELDS
    if bad or "config" not in fields:
        raise LaunchError(f"{spec.run_id}: {spec.module}.{PLAN_FUNCTION} returned "
                          f"unknown fields {sorted(bad)} or no config")
    return fields


def queue_record(spec: RunSpec, config_hash: str) -> dict:
    """A protocol run's queue file; ``_QUEUE_STABLE`` must match on a second plan."""
    return {"run_id": spec.run_id, "tranche": spec.tranche, "profile": spec.profile,
            "driver": spec.driver, "module": spec.module, "args": spec.protocol_args(),
            "config_hash": config_hash, "planned": store.now_iso(), "attempts": 0,
            "crashes": 0, "history": []}


_QUEUE_STABLE = ("run_id", "tranche", "profile", "driver", "module", "args", "config_hash")


def _queue_diff(old: Mapping, new: Mapping) -> list[str]:
    return [f"{k} ({old.get(k)!r} -> {new.get(k)!r})" for k in _QUEUE_STABLE
            if old.get(k) != new.get(k)]


# ---------------------------------------------------------------------------
# pm plan
# ---------------------------------------------------------------------------

@dataclass
class _Prepared:
    spec: RunSpec
    fields: dict
    manifest: dict | None          # the existing manifest, if any
    record: dict                   # the training spec or the queue file
    existing_record: Path | None


def _prepare(spec: RunSpec, code_dir) -> _Prepared:
    prof = check_profile(spec)
    m = store.read_manifest(spec.run_id) if store.manifest_path(spec.run_id).exists() else None
    if spec.shape == "training":
        cfg = build_training_config(spec.entry, fresh_argv(spec, prof), code_dir)
        fields = {"config": cfg, "contract_kind": spec.contract_kind,
                  "method": spec.method, "note": spec.note}
        rec = spec.training_record()
        p = trainings_dir() / _qfile(spec.run_id)
        if m is not None:
            changed = store.config_changes(m["config"], cfg, m.get("derived"))
            if changed:
                raise LaunchError(f"{spec.run_id}: planned with a different config; it "
                                  f"changed in {changed}. A different config needs a "
                                  "different run id")
            if (m.get("contract") or {}).get("kind") != spec.contract_kind:
                raise LaunchError(f"{spec.run_id}: planned under contract kind "
                                  f"{(m.get('contract') or {}).get('kind')!r}, not "
                                  f"{spec.contract_kind!r}")
        if p.exists():
            old = _read_json(p)
            diff = [f"{k} ({old.get(k)!r} -> {rec[k]!r})" for k in rec if old.get(k) != rec[k]]
            if diff:
                raise LaunchError(f"{spec.run_id}: planned differently in {p}: {diff}")
        return _Prepared(spec, fields, m, rec, p if p.exists() else None)
    if not Path(spec.checkpoint).exists():
        raise LaunchError(f"{spec.run_id}: checkpoint {spec.checkpoint} does not exist "
                          "(plan a protocol run once its checkpoint is written)")
    fields = protocol_fields(spec)
    chash = store.config_hash(fields["config"])
    if m is not None and m["config_hash"] != chash:
        raise LaunchError(f"{spec.run_id}: planned with config hash {m['config_hash'][:12]}, "
                          f"the driver now builds {chash[:12]}; a different config needs "
                          "a different run id")
    rec = queue_record(spec, chash)
    q = find_queue_file(spec.run_id)
    if q is not None:
        diff = _queue_diff(_read_json(q), rec)
        if diff:
            raise LaunchError(f"{spec.run_id}: queued differently in {q}: {diff}")
    return _Prepared(spec, fields, m, rec, q)


def plan(tranche_path: str | os.PathLike, *, code_dir: str | os.PathLike = REPO_ROOT,
         out: Callable[[str], None] = print) -> int:
    """``pm plan``: expand the tranche, check every run, then write what is
    missing. Nothing is written if any run is refused. Planning twice changes
    nothing; a planned run whose config or launch record changed is refused."""
    t, text = load_tranche(tranche_path)
    specs = expand(t)
    prepared, problems = [], []
    for spec in specs:
        try:
            prepared.append(_prepare(spec, code_dir))
        except (LaunchError, store.StoreError) as exc:
            problems.append(str(exc))
    if problems:
        out(f"pm plan {t['tranche']}: refused, nothing written")
        for p in problems:
            out(f"  - {p}")
        return 1
    counts = {"planned": 0, "unchanged": 0, "queued": 0}
    for p in prepared:
        s = p.spec
        if p.manifest is None:
            store.plan_run(s.run_id, s.kind, p.fields)
            counts["planned"] += 1
            out(f"planned    {s.run_id}")
        else:
            counts["unchanged"] += 1
            out(f"unchanged  {s.run_id} ({p.manifest['status']})")
        if s.shape == "training":
            if p.existing_record is None:
                _write_json(trainings_dir() / _qfile(s.run_id), p.record)
            continue
        if p.existing_record is not None:
            continue
        status = store.read_manifest(s.run_id)["status"]
        if status == "planned":
            _write_json(todo_dir() / _qfile(s.run_id), p.record)
            counts["queued"] += 1
            out(f"queued     {s.run_id}")
        else:
            out(f"not queued {s.run_id}: its manifest is {status} and it has no queue "
                "file; a rerun goes through pm plan --rerun")
    name = t["tranche"]
    tdir = tranches_dir()
    tdir.mkdir(parents=True, exist_ok=True)
    ypath = tdir / f"{name}.yaml"
    if not ypath.exists() or ypath.read_text() != text:
        store.atomic_write_bytes(ypath, text.encode())
    rec = {"tranche": name, "runs": [s.run_id for s in specs],
           "source": os.path.abspath(tranche_path)}
    jpath = tdir / f"{name}.json"
    if not jpath.exists() or _read_json(jpath) != rec:
        _write_json(jpath, rec)
    out(f"pm plan {name}: {len(specs)} runs; {counts['planned']} planned, "
        f"{counts['unchanged']} already planned, {counts['queued']} queued")
    return 0


def rerun(run_id: str, reason: str, *, out: Callable[[str], None] = print) -> dict:
    """Plan a failed or killed run again, after an infrastructure failure,
    with its own config and code (``store.plan_run`` logs the reason in its
    history). A protocol run's queue file goes back to ``todo/``."""
    if not reason or not reason.strip():
        raise LaunchError("a rerun needs a reason (runbook §7.3: reruns are logged)")
    m = store.read_manifest(run_id)
    if m["status"] not in ("failed", "killed"):
        raise LaunchError(f"{run_id} is {m['status']}; only a failed or killed run is "
                          "planned again")
    fields = {k: m.get(k) for k in ("method", "parent_checkpoint", "testset_hash",
                                    "final", "note", "code") if m.get(k) is not None}
    fields.update(config=m["config"], contract_kind=(m.get("contract") or {}).get("kind"),
                  stream=m["stream"])
    store.plan_run(run_id, m["kind"], fields)
    if store.shape_of(m) == "training":
        chain_event(run_id, "rerun", reason=reason, was=m["status"],
                    was_reason=m.get("reason"))
    else:
        q = find_queue_file(run_id)
        if q is None:
            raise LaunchError(f"{run_id} has no queue file to return")
        if q.parent == done_dir():
            rec = _read_json(q)
            rec["crashes"] = 0
            rec["history"].append({"event": "rerun", "time": store.now_iso(), "reason": reason})
            _write_json(q, rec)
            os.replace(q, todo_dir() / q.name)
    out(f"rerun      {run_id}: planned again ({reason})")
    return store.read_manifest(run_id)


# ---------------------------------------------------------------------------
# Slurm
# ---------------------------------------------------------------------------

# The squeue states of a job Slurm still has: the store's (B5 round 5), so a
# job the hook counts as alive the launcher does too. Any other state squeue
# prints (COMPLETED, CANCELLED, TIMEOUT, ...) is an end.
LIVE_STATES = store.SLURM_LIVE_STATES
# A job in one of these may still be running the runs it claimed; a pending
# or requeued job is not, so its claims (from an earlier start) go back.
HOLDING_STATES = LIVE_STATES - {"PENDING", "REQUEUED", "REQUEUE_FED", "REQUEUE_HOLD"}
_TRANSIENT = ("Socket timed out", "Unable to contact slurm controller",
              "Resource temporarily unavailable", "Transport endpoint",
              "slurm_persist_conn", "Zero Bytes were transmitted")


def slurm_run(cmd: list[str], input: str | None = None,
              timeout: float = 120) -> subprocess.CompletedProcess:
    """Every call to sbatch, squeue and scontrol goes through here, so tests
    replace this one function."""
    return subprocess.run(cmd, input=input, capture_output=True, text=True, timeout=timeout)


def sbatch(args: Sequence[str], script: str, *, tries: int = 5,
           sleep: Callable[[float], None] = time.sleep) -> str:
    """Submit ``script`` (on stdin) and return the job id. Retries only the
    controller's transient errors; any other refusal raises at once."""
    cls_paths.logs_dir(ensure=True)        # Slurm cannot start a job whose --output dir is missing
    last = ""
    for i in range(tries):
        try:
            r = slurm_run(["sbatch", "--parsable", *args], input=script)
        except subprocess.TimeoutExpired as exc:
            last = f"timed out: {exc}"
        else:
            if r.returncode == 0 and r.stdout.strip():
                return r.stdout.strip().split(";")[0].strip()
            last = (r.stderr or r.stdout).strip()
            if not any(t in last for t in _TRANSIENT):
                raise LaunchError(f"sbatch refused: {last}")
        sleep(min(60.0, 5.0 * 2 ** i))
    raise LaunchError(f"sbatch failed {tries} times: {last}")


def my_jobs() -> list[tuple[str, str, str]] | None:
    """(job id, name, state) of every job of this user that squeue lists;
    None if squeue cannot answer."""
    try:
        r = slurm_run(["squeue", "-h", "-u", getpass.getuser(), "-o", "%i|%j|%T"])
    except (OSError, subprocess.SubprocessError):
        return None
    if r.returncode != 0:
        return None
    out = []
    for line in r.stdout.splitlines():
        parts = line.strip().split("|")
        if len(parts) == 3:
            out.append((parts[0], parts[1], parts[2]))
    return out


def job_states(job_ids: Sequence[str]) -> dict[str, str] | None:
    """{job id: state} for the jobs squeue still lists; a job it does not
    list has ended. None if squeue cannot answer."""
    ids = [str(j) for j in job_ids if str(j)]
    if not ids:
        return {}
    try:
        r = slurm_run(["squeue", "-h", "-j", ",".join(ids), "-o", "%i|%T"])
    except (OSError, subprocess.SubprocessError):
        return None
    if r.returncode != 0:
        return {} if "Invalid job id" in (r.stderr or "") else None
    out = {}
    for line in r.stdout.splitlines():
        parts = line.strip().split("|")
        if len(parts) == 2:
            out[parts[0]] = parts[1]
    return out


def live_named(jobs: list[tuple[str, str, str]], name: str) -> list[str]:
    return [j for j, n, s in jobs if n == name and s in LIVE_STATES]


def job_end_time(job: str | None = None) -> float | None:
    """This job's end as a Unix time: squeue's EndTime (fresh, so a changed
    limit counts), else SLURM_JOB_END_TIME; None outside Slurm."""
    job = job or os.environ.get("SLURM_JOB_ID")
    if job:
        with contextlib.suppress(OSError, subprocess.SubprocessError, ValueError):
            r = slurm_run(["squeue", "-h", "-j", str(job), "-o", "%e"])
            txt = r.stdout.strip()
            if r.returncode == 0 and txt and txt[0].isdigit():
                return time.mktime(time.strptime(txt, "%Y-%m-%dT%H:%M:%S"))
    raw = os.environ.get("SLURM_JOB_END_TIME")
    with contextlib.suppress(TypeError, ValueError):
        t = float(raw)
        if math.isfinite(t) and t > 0:
            return t
    return None


# ---------------------------------------------------------------------------
# The maintenance window
# ---------------------------------------------------------------------------

MAINTENANCE = (datetime(2026, 12, 15, 0, 0), datetime(2026, 12, 15, 21, 0))
# A job seldom starts the moment it is submitted (ou_bcs_normal: median wait
# 3 min, 90% within 37 min, runbook §8.1). A job that would end within this
# slack of the window is shortened too, so a short wait does not push it into
# the window, where Slurm would hold it until 21:00.
START_SLACK = timedelta(minutes=15)


@dataclass(frozen=True)
class Fit:
    time_min: int
    begin: datetime | None
    action: str               # unchanged, shortened or held

    def describe(self) -> str:
        b = f", begin {self.begin:%Y-%m-%dT%H:%M}" if self.begin else ""
        return f"{self.action} ({self.time_min} min{b})"


def fit_window(time_min: int, min_time_min: int, now: datetime | None = None,
               begin: datetime | None = None,
               window: tuple[datetime, datetime] = MAINTENANCE) -> Fit:
    """Fit a job's limit around the maintenance window (runbook §8.2).

    A job that ends before the window (with START_SLACK for its wait) or
    starts after it is unchanged. One that would cross it is shortened to end
    at the window, if that leaves ``min_time_min``; otherwise it is held with
    ``--begin`` at the window's end, as is a job submitted during the window.
    """
    now = _now() if now is None else now
    w0, w1 = window
    start = begin if begin is not None and begin > now else now
    expected = start + (START_SLACK if start == now else timedelta(0))
    if expected >= w1 or expected + timedelta(minutes=time_min) <= w0:
        return Fit(time_min, begin, "unchanged")
    if expected >= w0:
        return Fit(time_min, w1, "held")
    avail = int((w0 - expected).total_seconds() // 60)
    if avail >= min_time_min:
        return Fit(avail, begin, "shortened")
    return Fit(time_min, w1, "held")


# ---------------------------------------------------------------------------
# sbatch calls and job scripts
# ---------------------------------------------------------------------------

def _hms(minutes: int) -> str:
    return f"{minutes // 60}:{minutes % 60:02d}:00"


def sbatch_args(profile: Profile, name: str, fit: Fit, k: int | None = None) -> list[str]:
    """The sbatch options of one job; the script comes on stdin."""
    args = [f"--job-name={name}", f"--partition={','.join(profile.partitions)}",
            f"--time={_hms(fit.time_min)}", f"--gres={profile.gres}",
            f"--cpus-per-task={profile.cpus}", f"--mem={profile.mem_for(k)}G",
            f"--output={cls_paths.logs_dir() / 'pm_%j.out'}", "--open-mode=append",
            "--requeue" if profile.requeue else "--no-requeue"]
    if fit.begin is not None:
        args.append(f"--begin={fit.begin:%Y-%m-%dT%H:%M:%S}")
    return args


def job_script(batch: Mapping, command: Sequence[str], what: str) -> str:
    """A job script: the cluster's environment lines from the build notes,
    the batch's store root, then ``command`` from the batch's snapshot."""
    env = ["WANDB_MODE=disabled", "PYTHONUNBUFFERED=1"]
    for k in ("PM_ROOT", "CLS_RUNS"):
        if batch.get("env", {}).get(k):
            env.append(f"{k}={shlex.quote(batch['env'][k])}")
    return "\n".join([
        "#!/bin/bash",
        f"# pm launcher: {what} (batch {batch['batch']}, code {batch['code']['sha']})",
        "module load miniforge/24.3.0-0",
        "module load cuda/13.0.1",
        "source activate cls",
        "export " + " ".join(env),
        f"cd {shlex.quote(batch['code']['snapshot'])}",
        "exec " + " ".join(shlex.quote(c) for c in command),
        ""])


def link_script(batch: Mapping, run_id: str) -> str:
    return job_script(batch, ["scripts/pm", "worker", "--link", run_id, "--batch",
                              batch["batch"]], f"training link of {run_id}")


def worker_script(batch: Mapping, tranche: str, profile: str) -> str:
    return job_script(batch, ["scripts/pm", "worker", "--tranche", tranche, "--profile",
                              profile, "--batch", batch["batch"]],
                      f"worker for {tranche} ({profile})")


def worker_name(tranche: str, n: int) -> str:
    return f"pm-worker-{tranche}-{n}"


def link_name(run_id: str) -> str:
    return f"pm-{run_id}"


# ---------------------------------------------------------------------------
# Code snapshots and batches
# ---------------------------------------------------------------------------

def tree_code(root: str | os.PathLike = REPO_ROOT) -> dict:
    """The commit a tree runs: GIT_COMMIT in a snapshot, else git."""
    root = Path(root)
    gc = root / "GIT_COMMIT"
    if gc.exists():
        d = json.loads(gc.read_text())
        return {"sha": d.get("sha"), "branch": d.get("branch"), "snapshot": str(root),
                "dirty": bool(d.get("dirty"))}
    try:
        sha = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"],
                             capture_output=True, text=True, check=True).stdout.strip()
        branch = subprocess.run(["git", "-C", str(root), "rev-parse", "--abbrev-ref", "HEAD"],
                                capture_output=True, text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"],
            capture_output=True, text=True, check=True).stdout.strip())
    except (OSError, subprocess.CalledProcessError):
        return {"sha": None, "branch": None, "snapshot": None, "dirty": None}
    return {"sha": sha, "branch": branch, "snapshot": None, "dirty": dirty}


def snapshot(tag: str, root: str | os.PathLike = REPO_ROOT) -> dict:
    """``scripts/snapshot_code.sh <tag>``: a frozen copy of HEAD that records
    its commit. The script refuses a dirty tree and an existing tag."""
    r = subprocess.run([str(Path(root) / "scripts" / "snapshot_code.sh"), tag],
                       cwd=str(root), capture_output=True, text=True, timeout=900)
    if r.returncode != 0:
        raise LaunchError(f"snapshot_code.sh {tag} refused: {(r.stderr or r.stdout).strip()}")
    dest = Path(r.stdout.split()[0])
    code = tree_code(dest)
    if not code["sha"]:
        raise LaunchError(f"snapshot {dest} records no commit")
    return code


def read_batch(batch_id: str) -> dict:
    p = batches_dir() / f"{batch_id}.json"
    if not p.exists():
        raise LaunchError(f"no batch record {p}")
    return _read_json(p)


def batch_profile(batch: Mapping, name: str) -> Profile:
    d = dict(batch["profiles"][name])
    for k in ("partitions", "overflow", "exit_min"):
        d[k] = tuple(d.get(k) or ())
    return Profile(**d)


def record_code(run_id: str, code: Mapping) -> dict:
    """Write the launch's code (sha, snapshot, branch) into a run's manifest.

    ``store.plan_run`` takes the code only when it first writes a manifest,
    and ``pm plan`` runs before the snapshot exists. Until the store has its
    own call for this, the launcher writes the field with the store's atomic
    writer. Refuses a different sha once one is recorded ("a rerun reuses its
    code", as plan_run says) and any run that is running or complete.
    """
    m = store.read_manifest(run_id)
    old = m.get("code") or {}
    if old.get("sha") == code["sha"]:
        return m
    if old.get("sha"):
        raise LaunchError(f"{run_id} ran code {old['sha']}; a rerun reuses its code, "
                          f"not {code['sha']}")
    if m["status"] not in ("planned", "failed", "killed"):
        raise LaunchError(f"{run_id} is {m['status']}; its code is not recorded now")
    m["code"] = {"sha": code["sha"], "snapshot": code.get("snapshot"),
                 "branch": code.get("branch")}
    _write_json(store.manifest_path(run_id), m)
    return m


# ---------------------------------------------------------------------------
# Chains: a training's links
# ---------------------------------------------------------------------------

def chain_path(run_id: str) -> Path:
    return chains_dir() / f"{run_id}.jsonl"


def chain_event(run_id: str, event: str, **kw) -> dict:
    """Append one event to the run's chain record. One link runs at a time,
    so one process writes the file at a time."""
    rec = {"time": store.now_iso(), "event": event, **kw}
    p = chain_path(run_id)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "a") as f:
        f.write(json.dumps(rec, sort_keys=True) + "\n")
        f.flush()
        os.fsync(f.fileno())
    return rec


def chain_events(run_id: str) -> list[dict]:
    p = chain_path(run_id)
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def links_run(run_id: str) -> int:
    """How many links started the trainer; the next link is this plus 1."""
    return sum(1 for e in chain_events(run_id) if e["event"] == "trainer_start")


def submit_link(run_id: str, batch: Mapping, link: int, *, reason: str,
                after: str | None = None, dry_run: bool = False,
                out: Callable[[str], None] = print) -> str | None:
    """Submit link ``link`` of a training under its batch's snapshot and
    profile, fitted around the maintenance window. ``after``: the job that
    submits it (the previous link), which it starts after (afterany)."""
    spec = read_training_spec(run_id)
    prof = batch_profile(batch, spec["profile"])
    fit = fit_window(prof.time_min, prof.min_time_min)
    args = sbatch_args(prof, link_name(run_id), fit)
    if after:
        args.append(f"--dependency=afterany:{after}")
    script = link_script(batch, run_id)
    if dry_run:
        out("sbatch " + " ".join(shlex.quote(a) for a in args) + "   # link "
            f"{link} of {run_id}; window: {fit.describe()}")
        out("  # job script:\n" + "\n".join("  # " + ln for ln in script.splitlines()))
        return None
    job = sbatch(args, script)
    chain_event(run_id, "submitted", job=job, link=link, batch=batch["batch"],
                reason=reason, time_min=fit.time_min, window=fit.action,
                begin=None if fit.begin is None else fit.begin.isoformat(), sbatch=args)
    out(f"submitted  {link_name(run_id)} job {job} (link {link}; {reason}; window "
        f"{fit.describe()})")
    return job


def read_training_spec(run_id: str) -> dict:
    p = trainings_dir() / _qfile(run_id)
    if not p.exists():
        raise LaunchError(f"{run_id}: no training record {p} (run pm plan first)")
    return _read_json(p)


def _heartbeat(run_id: str) -> dict:
    p = paths.run_dir(run_id) / store.HEARTBEAT
    with contextlib.suppress(OSError, ValueError):
        return _read_json(p)
    return {}


def classify_link_end(rc: int, saw_link_done: bool, saw_training_done: bool,
                      status: str, heartbeat_state: str | None,
                      resume_exists: bool) -> str:
    """What a link's end means for the chain.

    ``training_done``: the manifest is complete (the trainer's finish, then
    TRAINING_DONE). ``code_error``: the manifest is failed. ``killed``: the
    manifest is killed. ``link_done``: exit 0, a LINK_DONE line, a resume
    file, a running manifest and a link_done heartbeat; only this submits the
    next link. ``unclear``: anything else (a timeout, a signal, a refusal
    before the hook started); the watchdog reads those.
    """
    if status == "complete":
        return "training_done"
    if status == "failed":
        return "code_error"
    if status == "killed":
        return "killed"
    if (rc == 0 and saw_link_done and not saw_training_done and status == "running"
            and heartbeat_state == "link_done" and resume_exists):
        return "link_done"
    return "unclear"


def _run_trainer(cmd: list[str], cwd: Path) -> tuple[int, bool, bool]:
    """Run the trainer, copying its output to ours line by line and watching
    for LINK_DONE and TRAINING_DONE. SIGTERM is passed on to it."""
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    proc = subprocess.Popen(cmd, cwd=str(cwd), env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1)

    def forward(signum, frame):
        with contextlib.suppress(OSError):
            proc.send_signal(signum)

    old = signal.signal(signal.SIGTERM, forward)
    saw_link = saw_done = False
    try:
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            saw_link = saw_link or line.startswith("LINK_DONE")
            saw_done = saw_done or line.startswith("TRAINING_DONE")
        rc = proc.wait()
    finally:
        signal.signal(signal.SIGTERM, old)
    return rc, saw_link, saw_done


def run_link(run_id: str, batch_id: str, *, out: Callable[[str], None] = print) -> int:
    """``pm worker --link``: one link of a training, inside its Slurm job.

    Refuses to start a complete, failed or killed run, a run another live job
    holds, and a fresh start into a ``ckpts/`` that already has checkpoints.
    Continues from the resume file when it exists. At the end it classifies
    the link and, on LINK_DONE only, submits the next link.
    """
    batch = read_batch(batch_id)
    spec = read_training_spec(run_id)
    prof = batch_profile(batch, spec["profile"])
    job = os.environ.get("SLURM_JOB_ID") or f"local-{os.getpid()}"
    snap = batch["code"].get("snapshot")
    if snap and Path(snap).resolve() != REPO_ROOT:
        out(f"pm worker --link: this job runs {REPO_ROOT}, not the batch's snapshot {snap}")
        return 2
    link = links_run(run_id) + 1
    chain_event(run_id, "link_start", job=job, link=link, host=socket.gethostname(),
                batch=batch_id)
    m = store.read_manifest(run_id)
    if m["status"] == "complete":
        chain_event(run_id, "link_end", job=job, link=link, outcome="training_done",
                    rc=0, note="already complete; nothing run")
        out(f"{run_id} is complete (TRAINING_DONE); nothing to run")
        return 0
    if m["status"] in ("failed", "killed"):
        chain_event(run_id, "link_end", job=job, link=link, outcome="refused", rc=3,
                    note=f"the run is {m['status']}: {m.get('reason')}")
        out(f"{run_id} is {m['status']} ({m.get('reason')}); a rerun goes through "
            "pm plan --rerun")
        return 3
    jobs = my_jobs()
    # A job whose link has ended (its link_end is in the chain) holds nothing,
    # even while squeue still lists it: the previous link submits this one
    # and is still finishing (RUNNING or COMPLETING) when this one starts.
    ended = {str(e.get("job")) for e in chain_events(run_id) if e["event"] == "link_end"}
    others = [] if jobs is None else [j for j in live_named(jobs, link_name(run_id))
                                      if j != job and j not in ended]
    if others:
        chain_event(run_id, "link_end", job=job, link=link, outcome="refused", rc=3,
                    note=f"live jobs {others} hold this run")
        out(f"{run_id}: live jobs {others} hold this run; this link does not start")
        return 3
    d = paths.run_dir(run_id)
    with contextlib.suppress(OSError):
        store.link_log(d, slurm_log(job))
    if resume_path(run_id).exists():
        argv, mode = continue_argv(run_id, prof, link), "continue"
    else:
        ck = checkpoint_files(run_id)
        if ck:
            chain_event(run_id, "link_end", job=job, link=link, outcome="refused", rc=4,
                        note=f"fresh start refused: ckpts has {len(ck)} checkpoints and "
                             "no resume file")
            out(f"{run_id}: refusing a fresh start into {d / 'ckpts'}, which holds "
                f"{[str(p.relative_to(d)) for p in ck[:5]]} but no resume file")
            return 4
        argv, mode = fresh_argv(spec_from_record(spec), prof, link), "fresh"
    cmd = [sys.executable, "-m", spec["entry"], *argv]
    chain_event(run_id, "trainer_start", job=job, link=link, mode=mode, argv=cmd[1:])
    out(f"pm link {link} of {run_id} ({mode}): {' '.join(shlex.quote(c) for c in cmd[2:])}")
    rc, saw_link, saw_done = _run_trainer(cmd, REPO_ROOT)
    m = store.read_manifest(run_id)
    outcome = classify_link_end(rc, saw_link, saw_done, m["status"],
                                _heartbeat(run_id).get("state"), resume_path(run_id).exists())
    chain_event(run_id, "link_end", job=job, link=link, outcome=outcome, rc=rc,
                status=m["status"], link_done_line=saw_link, training_done_line=saw_done)
    out(f"pm link {link} of {run_id}: exit {rc}, {outcome}")
    if outcome == "link_done":
        submit_link(run_id, batch, link + 1, reason="LINK_DONE",
                    after=os.environ.get("SLURM_JOB_ID"), out=out)
    return rc


def spec_from_record(rec: Mapping) -> RunSpec:
    p = store.parse_run_id(rec["run_id"])
    return RunSpec(run_id=rec["run_id"], kind=p.kind, shape="training",
                   tranche=rec["tranche"], profile=rec["profile"], entry=rec["entry"],
                   args=tuple(rec["args"]), contract_kind=rec.get("contract_kind"),
                   method=rec.get("method"), note=rec.get("note"))


# ---------------------------------------------------------------------------
# pm launch
# ---------------------------------------------------------------------------

MAX_TRAININGS = 12            # runbook §8.2: trainings at once on the non-preemptible partitions


def _resolve_tranche(arg: str) -> Path:
    p = Path(arg)
    if p.exists():
        return p
    q = tranches_dir() / f"{arg}.yaml"
    if q.exists():
        return q
    raise LaunchError(f"no tranche file {arg} and no planned tranche {q}")


def _todo_runs(tranche: str, profile: str) -> list[str]:
    out = []
    d = todo_dir()
    if d.exists():
        for f in sorted(d.glob("*.json")):
            with contextlib.suppress(OSError, ValueError):
                rec = _read_json(f)
                if rec.get("tranche") == tranche and rec.get("profile") == profile:
                    out.append(rec["run_id"])
    return out


def _workers_launched(tranche: str) -> int:
    n = 0
    d = batches_dir()
    if d.exists():
        for f in d.glob("*.json"):
            with contextlib.suppress(OSError, ValueError):
                b = _read_json(f)
                if b.get("tranche") == tranche:
                    n += sum(1 for j in b.get("jobs", []) if j.get("kind") == "worker")
    return n


def _launch_training(s: RunSpec, batch: dict, jobs, resume: Sequence[str],
                     dry_run: bool, out: Callable[[str], None]):
    """Submit the next link of one training, or say why not. Returns the job
    id (None in a dry run), or False when nothing was submitted."""
    rid = s.run_id
    m = store.read_manifest(rid)
    if m["status"] == "complete":
        out(f"skip       {rid}: complete (TRAINING_DONE)")
        return False
    if m["status"] in ("failed", "killed"):
        out(f"skip       {rid}: {m['status']} ({str(m.get('reason'))[:200]}); never "
            "resubmitted after a code error; a rerun after an infrastructure failure "
            "goes through pm plan --rerun")
        return False
    live = live_named(jobs, link_name(rid))
    if live:
        out(f"skip       {rid}: live job {live}")
        return False
    code = batch["code"]
    has_resume = resume_path(rid).exists()
    if m["status"] == "running":
        hb = _heartbeat(rid).get("state")
        if not has_resume:
            raise LaunchError("running with no live job and no resume file")
        if hb != "link_done" and rid not in resume:
            raise LaunchError(f"its last link ended without LINK_DONE (heartbeat {hb}); the "
                              "watchdog resubmits infrastructure failures, or pass "
                              f"--resume {rid}")
        reason = "chain resumed" if hb == "link_done" else "operator resume (--resume)"
        ran = (m.get("code") or {}).get("sha")
        if ran and ran != code["sha"] and not dry_run:
            raise LaunchError(f"it ran code {ran}; this batch is {code['sha']}")
    else:
        if not has_resume and checkpoint_files(rid):
            raise LaunchError(f"planned, but {paths.run_dir(rid) / 'ckpts'} already holds "
                              "checkpoints and no resume file; a fresh start would "
                              "overwrite them")
        reason = "fresh start" if not has_resume else "rerun from the resume file"
        prof = batch_profile(batch, s.profile)
        if not has_resume:
            code_dir = REPO_ROOT if dry_run else Path(code["snapshot"])
            cfg = build_training_config(s.entry, fresh_argv(s, prof), code_dir)
            changed = store.config_changes(m["config"], cfg, m.get("derived"))
            if changed:
                raise LaunchError("the snapshot's trainer builds a config that differs from "
                                  f"the planned one in {changed}")
        if not dry_run:
            record_code(rid, code)
    link = links_run(rid) + 1
    if dry_run:
        prof = batch_profile(batch, s.profile)
        argv = continue_argv(rid, prof, link) if has_resume else fresh_argv(s, prof, link)
        out(f"# {rid}: link {link} would run python -m {s.entry} "
            + " ".join(shlex.quote(x) for x in argv))
    return submit_link(rid, batch, link, reason=reason, dry_run=dry_run, out=out)


def launch(tranche: str, *, smoke: bool = False, dry_run: bool = False,
           k: int | None = None, workers: int | None = None,
           resume: Sequence[str] = (), out: Callable[[str], None] = print) -> int:
    """``pm launch``: snapshot the code once, then submit the tranche's
    trainings (link 1, or the next link of a chain that broke between links)
    and enough workers for its queued protocol runs. Safe to run twice: runs
    with a live job, complete runs and failed runs are left alone."""
    path = _resolve_tranche(tranche)
    t, _text = load_tranche(path)
    specs = expand(t)
    name = t["tranche"]
    for s in specs:
        if s.smoke != smoke:
            raise LaunchError(f"{s.run_id} is {'' if s.smoke else 'not '}a smoke run; "
                              f"pm launch {'--smoke ' if smoke else ''}launches "
                              f"{'only smoke' if smoke else 'no smoke'} runs")
        check_profile(s)
        if not store.manifest_path(s.run_id).exists():
            raise LaunchError(f"{s.run_id} is not planned; run pm plan {path} first")
        if s.shape == "training":
            rec = read_training_spec(s.run_id)
            if rec != s.training_record():
                raise LaunchError(f"{s.run_id}: the tranche differs from its plan; run pm plan")
        elif find_queue_file(s.run_id) is None:
            raise LaunchError(f"{s.run_id} has no queue file; run pm plan {path}")
    unknown = set(resume) - {s.run_id for s in specs if s.shape == "training"}
    if unknown:
        raise LaunchError(f"--resume {sorted(unknown)}: not trainings of {name}")
    jobs = my_jobs()
    if jobs is None:
        raise LaunchError("squeue did not answer, so live jobs cannot be checked; "
                          "nothing submitted")

    code = tree_code(REPO_ROOT)
    if code.get("dirty"):
        if not dry_run:
            raise LaunchError(f"{REPO_ROOT} has uncommitted changes to tracked files; "
                              "commit first (the snapshot must match a commit)")
        out(f"note: {REPO_ROOT} is dirty; a real launch would refuse")
    stamp = _now().strftime("%Y%m%d-%H%M%S")
    batch_id = f"{name}-{stamp}"
    if dry_run:
        code = dict(code, snapshot=f"<snapshot pm-{name}-{(code['sha'] or 'nosha')[:7]}-{stamp}>")
    else:
        code = snapshot(f"pm-{name}-{(code['sha'] or 'nosha')[:7]}-{stamp}")
    used = {s.profile for s in specs}
    profiles = {}
    for pname in used:
        p = PROFILES[pname]
        if p.role == "worker":
            kk = k if k is not None else p.k
            if kk is None:
                raise LaunchError(f"profile {pname} has no K (runs at once per GPU), which "
                                  "gate G2 sets; give --k for a timing run")
            p = dataclasses.replace(p, k=int(kk))
        profiles[pname] = dataclasses.asdict(p)
    batch = {"batch": batch_id, "tranche": name, "created": store.now_iso(),
             "smoke": smoke, "tranche_file": str(path), "code": code,
             "env": {kk: os.environ[kk] for kk in ("PM_ROOT", "CLS_RUNS") if os.environ.get(kk)},
             "pm_root": str(paths.root()), "profiles": profiles, "jobs": []}
    bpath = batches_dir() / f"{batch_id}.json"
    if not dry_run:
        _write_json(bpath, batch)
    out(f"pm launch {name}: batch {batch_id}, code {code['sha']} at {code['snapshot']}")

    def add_job(rec: dict) -> None:
        batch["jobs"].append(rec)
        if not dry_run:
            _write_json(bpath, batch)

    n_live = sum(1 for j, n, st in jobs if st in LIVE_STATES and _is_training_job(n))
    for s in (s for s in specs if s.shape == "training"):
        if n_live >= MAX_TRAININGS and not live_named(jobs, link_name(s.run_id)):
            out(f"hold       {s.run_id}: {n_live} trainings are live, the most at once is "
                f"{MAX_TRAININGS} (runbook §8.2); launch again later")
            continue
        try:
            job = _launch_training(s, batch, jobs, resume, dry_run, out)
        except (LaunchError, store.StoreError) as exc:
            out(f"refuse     {s.run_id}: {exc}")
            continue
        if job is not False:
            add_job({"kind": "link", "job": job, "name": link_name(s.run_id),
                     "run_id": s.run_id, "link": links_run(s.run_id) + 1})
            n_live += 1

    groups = sorted({s.profile for s in specs if s.shape == "protocol"})
    if groups and not dry_run:
        return_dead_claims(f"launcher-{socket.gethostname()}-{os.getpid()}", out=out)
    n0 = _workers_launched(name)
    for pname in groups:
        prof = batch_profile(batch, pname)
        todo = _todo_runs(name, pname)
        other = [r for r in todo if (store.read_manifest(r).get("code") or {}).get("sha")
                 not in (None, batch["code"]["sha"])]
        if other:
            out(f"note: {len(other)} of these ran code other than {batch['code']['sha']} "
                f"before (for example {other[0]}); only a worker of that code runs them")
        live = [j for j, n, st in jobs if n.startswith(f"pm-worker-{name}-") and st in LIVE_STATES]
        want = math.ceil(len(todo) / prof.k) if todo else 0
        want = min(want, prof.max_workers, workers if workers is not None else want)
        need = max(0, want - len(live))
        out(f"workers    {name} ({pname}): {len(todo)} runs waiting, K={prof.k}, "
            f"{len(live)} live workers, submitting {need}")
        for _ in range(need):
            n0 += 1
            wname = worker_name(name, n0)
            fit = fit_window(prof.time_min, prof.min_time_min)
            args = sbatch_args(prof, wname, fit, prof.k)
            script = worker_script(batch, name, pname)
            if dry_run:
                out("sbatch " + " ".join(shlex.quote(a) for a in args)
                    + f"   # window: {fit.describe()}")
                out("  # job script:\n" + "\n".join("  # " + ln for ln in script.splitlines()))
                job = None
            else:
                job = sbatch(args, script)
                out(f"submitted  {wname} job {job} (window {fit.describe()})")
            add_job({"kind": "worker", "job": job, "name": wname, "profile": pname,
                     "k": prof.k, "time_min": fit.time_min, "window": fit.action})
    if dry_run:
        out("dry run: nothing submitted, no snapshot, no batch record")
    return 0


def _is_training_job(name: str) -> bool:
    with contextlib.suppress(store.StoreError):
        return store.parse_run_id(name[len("pm-"):]).shape == "training"
    return False


# ---------------------------------------------------------------------------
# The queue: claims
# ---------------------------------------------------------------------------

def claim_file(src: Path, dest: Path) -> bool:
    """Take ``src`` by renaming it to ``dest``. A rename succeeds for one
    process only. On NFS a retried rename can report ENOENT after it went
    through, so a missing source counts as a win when ``dest``, in the
    caller's own directory, exists."""
    try:
        os.rename(src, dest)
        return True
    except FileNotFoundError:
        return dest.exists()


def _set_killed(run_id: str, reason: str) -> bool:
    with contextlib.suppress(store.StoreError, OSError, ValueError):
        if store.read_manifest(run_id)["status"] == "running":
            store.set_status(run_id, "killed", reason=reason)
            return True
    return False


def return_claim(f: Path, why: str, me_dir: Path) -> bool:
    """Return one claimed run to ``todo/``. The file moves into ``me_dir``
    first, so only one process returns it; a run still marked running is
    marked killed (its worker died before its driver could)."""
    mine = f if f.parent == me_dir else me_dir / f.name
    if f.parent != me_dir:
        me_dir.mkdir(parents=True, exist_ok=True)
        if not claim_file(f, mine):
            return False
    rid = mine.name[:-len(".json")]
    _set_killed(rid, f"returned to the queue: {why}")
    with contextlib.suppress(OSError, ValueError):
        rec = _read_json(mine)
        rec.setdefault("history", []).append({"event": "returned", "time": store.now_iso(),
                                              "why": why})
        _write_json(mine, rec)
    dest = todo_dir() / mine.name
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        print(f"pm queue: {dest} exists while {mine} is claimed, so the queue holds {rid} "
              "twice; left in the claim for a person to sort out", file=sys.stderr)
        return False
    os.replace(mine, dest)
    return True


def return_dead_claims(me: str, *, out: Callable[[str], None] = print) -> list[str]:
    """Return to ``todo/`` the claims of jobs Slurm no longer runs (ended,
    preempted, pending after a requeue) and this job's own earlier claims (a
    requeued job keeps its id). If squeue cannot answer, other jobs' claims
    stay where they are."""
    base = claimed_dir()
    if not base.exists():
        return []
    me_dir = claimed_dir(me)
    jobs = sorted(d.name for d in base.iterdir() if d.is_dir())
    others = [j for j in jobs if j != me]
    states = job_states(others)
    if states is None:
        out("pm worker: squeue did not answer; other jobs' claims stay")
    returned = []
    for j in jobs:
        if j == me:
            why = f"job {j} started again (requeued)"
        else:
            if states is None:
                continue
            st = states.get(j)
            if st in HOLDING_STATES:
                continue
            why = f"worker job {j} is {st or 'gone from squeue'}"
        for f in sorted((base / j).glob("*.json")):
            if return_claim(f, why, me_dir):
                returned.append(f.name[:-len(".json")])
                out(f"returned   {f.name[:-5]} to todo ({why})")
        if j != me:
            with contextlib.suppress(OSError):
                (base / j).rmdir()
    return returned


# ---------------------------------------------------------------------------
# The worker
# ---------------------------------------------------------------------------

MAX_CRASHES = 2               # reruns after a driver dies by a signal (runbook §9: at most twice)


def classify_run_end(rc: int, status: str | None, *, stopping: bool,
                     crashes: int) -> tuple[str, str, str | None]:
    """(where the queue file goes, outcome, the status to mark) after a
    driver exits. ``status`` is the manifest's afterwards.

    complete: done. failed (the driver's code error): done, never rerun by a
    worker. killed (SIGTERM, the driver's own record): back to todo. Still
    running: the driver died without a record; by a signal it is marked
    killed and goes back to todo (a crash counts unless the worker was
    stopping, and after MAX_CRASHES it stays in done), otherwise it is marked
    failed. Planned or no manifest: the driver ended before it started the
    run; by a signal it goes back to todo the same way (nothing to mark),
    otherwise it refused: done, outcome refused.
    """
    by_signal = rc < 0 or rc in (128 + signal.SIGKILL, 128 + signal.SIGTERM)
    if status == "complete":
        return "done", "complete", None
    if status == "failed":
        return "done", "failed", None
    if status == "killed":
        return "todo", "killed", None
    mark = "killed" if status == "running" else None
    if by_signal:
        if stopping:
            return "todo", "killed", mark
        if crashes + 1 <= MAX_CRASHES:
            return "todo", "crashed", mark
        return "done", "crashed", mark
    if status == "running":
        return "done", "failed", "failed"
    return "done", "refused", None


@dataclass
class _Child:
    run_id: str
    proc: subprocess.Popen
    log: Any
    path: Path
    rec: dict
    started: float


class Worker:
    """The packed worker loop (``pm worker --tranche``); see the module
    docstring. ``end_time`` is the job's end as a Unix time."""

    def __init__(self, tranche: str, profile: str, *, job: str, k: int, end_time: float,
                 code: Mapping | None, claim_cutoff_s: float, exit_margin_s: float,
                 cpus: int | None = None, poll_s: float = 2.0, heartbeat_s: float = 60.0,
                 term_wait_s: float = 20.0, batch: str | None = None,
                 out: Callable[[str], None] = print):
        self.tranche, self.profile, self.job, self.k = tranche, profile, str(job), int(k)
        self.end_time, self.code, self.batch = float(end_time), code, batch
        self.claim_cutoff_s, self.exit_margin_s = float(claim_cutoff_s), float(exit_margin_s)
        self.threads = max(1, int(cpus or os.cpu_count() or 1) // self.k)
        self.poll_s, self.term_wait_s, self.out = poll_s, term_wait_s, out
        self.dir = claimed_dir(self.job)
        self.wdir = workers_dir() / self.job
        self.hb = store.Heartbeat(self.wdir, every_s=heartbeat_s)
        self.running: dict[str, _Child] = {}
        self.skip: set[str] = set()
        self.stop_reason: str | None = None
        self.records: list[dict] = []
        self.env_steps_done = 0
        self.started = store.now_iso()

    # -- signals and records ---------------------------------------------

    def _on_signal(self, signum, frame):
        self.stop_reason = self.stop_reason or f"signal {signum}"

    def _write_record(self, state: str) -> None:
        _write_json(self.wdir / "worker.json", {
            "job": self.job, "tranche": self.tranche, "profile": self.profile,
            "batch": self.batch, "k": self.k, "host": socket.gethostname(),
            "code": dict(self.code or {}), "started": self.started,
            "updated": store.now_iso(), "state": state, "stop_reason": self.stop_reason,
            "end_time": self.end_time, "running": sorted(self.running), "runs": self.records})

    def _beat(self, state: str, force: bool = False) -> None:
        steps = self.env_steps_done
        for rid in self.running:
            steps += int(_heartbeat(rid).get("env_steps") or 0)
        self.hb.beat(episode=len(self.records), env_steps=steps, force=force, state=state,
                     tranche=self.tranche, running=sorted(self.running),
                     done=len(self.records), claimed=len(list(self.dir.glob("*.json"))),
                     seconds_left=round(self.end_time - time.time()), **_gpu_stats())

    # -- claims -----------------------------------------------------------

    def _to(self, path: Path, rec: dict, where: str) -> None:
        _write_json(path, rec)
        dest = (done_dir() if where == "done" else todo_dir()) / path.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        os.replace(path, dest)

    def _claim_next(self) -> tuple[Path, dict] | None:
        d = todo_dir()
        if not d.exists():
            return None
        for f in sorted(d.glob("*.json")):
            rid = f.name[:-len(".json")]
            if rid in self.skip:
                continue
            try:
                rec = _read_json(f)
            except (OSError, ValueError):
                continue
            if rec.get("tranche") != self.tranche or rec.get("profile") != self.profile:
                continue
            mine = self.dir / f.name
            if not claim_file(f, mine):
                continue
            rec = _read_json(mine)
            if self._runnable(rid, mine, rec):
                rec["attempts"] = int(rec.get("attempts", 0)) + 1
                rec.setdefault("history", []).append(
                    {"event": "claimed", "time": store.now_iso(), "job": self.job})
                _write_json(mine, rec)
                return mine, rec
        return None

    def _runnable(self, rid: str, mine: Path, rec: dict) -> bool:
        """Check a claimed run before starting it; one that cannot run here
        goes to done (finished or failed) or back to todo (another code)."""
        try:
            m = store.read_manifest(rid)
        except (store.StoreError, ValueError) as exc:
            rec["outcome"] = "refused"
            rec.setdefault("history", []).append(
                {"event": "refused", "time": store.now_iso(), "why": str(exc)})
            self._to(mine, rec, "done")
            return False
        st = m["status"]
        if st in ("complete", "failed"):
            rec["outcome"] = st
            rec.setdefault("history", []).append(
                {"event": "skipped", "time": store.now_iso(), "why": f"manifest is {st}"})
            self._to(mine, rec, "done")
            return False
        if st == "running":
            hb = _heartbeat(rid)
            states = job_states([hb["job"]]) if hb.get("job") else {}
            if states is None or states.get(str(hb.get("job"))) in HOLDING_STATES:
                self.skip.add(rid)
                self._to(mine, rec, "todo")
                return False
            _set_killed(rid, f"found running in the queue; its job {hb.get('job')} is gone")
        sha = (m.get("code") or {}).get("sha")
        mine_sha = (self.code or {}).get("sha")
        if sha and mine_sha and sha != mine_sha:
            self.out(f"skip       {rid}: it ran code {sha}, this worker runs {mine_sha}")
            self.skip.add(rid)
            self._to(mine, rec, "todo")
            return False
        if mine_sha and not sha:
            record_code(rid, self.code)
        return True

    # -- children ---------------------------------------------------------

    def _start(self, mine: Path, rec: dict) -> None:
        rid = rec["run_id"]
        ldir = worker_log_dir(self.job)
        ldir.mkdir(parents=True, exist_ok=True)
        log = ldir / f"{rid}.log"
        with contextlib.suppress(OSError):
            store.link_log(paths.run_dir(rid), log)
        env = dict(os.environ, PYTHONUNBUFFERED="1", OMP_NUM_THREADS=str(self.threads),
                   MKL_NUM_THREADS=str(self.threads))
        cmd = [sys.executable, "-m", rec["module"], *rec["args"], "--log", str(log)]
        fh = open(log, "a")
        fh.write(f"# pm worker {self.job} on {socket.gethostname()} at {store.now_iso()}: "
                 f"{' '.join(shlex.quote(c) for c in cmd)}\n")
        fh.flush()
        proc = subprocess.Popen(cmd, cwd=str(REPO_ROOT), env=env, stdout=fh,
                                stderr=subprocess.STDOUT)
        self.running[rid] = _Child(rid, proc, fh, mine, rec, time.time())
        self.out(f"started    {rid} (pid {proc.pid}, log {log})")

    def _finish(self, c: _Child, rc: int) -> None:
        c.log.close()
        try:
            m = store.read_manifest(c.run_id)
            status = m["status"]
        except (store.StoreError, ValueError):
            m, status = None, None
        crashes = int(c.rec.get("crashes", 0))
        where, outcome, mark = classify_run_end(rc, status, stopping=self.stop_reason is not None,
                                                crashes=crashes)
        if mark == "killed":
            _set_killed(c.run_id, f"the driver died with exit {rc} (signal or kill) under "
                                  f"worker job {self.job}")
        elif mark == "failed":
            with contextlib.suppress(store.StoreError):
                store.set_status(c.run_id, "failed", reason=f"the driver exited {rc} without "
                                 f"recording an end; see {paths.run_dir(c.run_id) / 'log'}")
        if outcome == "crashed":
            # Another worker reruns it: a cgroup OOM kill or a bad GPU would
            # recur in this job.
            c.rec["crashes"] = crashes + 1
            self.skip.add(c.run_id)
        if m is not None and m.get("env_steps"):
            self.env_steps_done += int(m["env_steps"])
        c.rec["outcome"] = outcome
        c.rec.setdefault("history", []).append(
            {"event": "ended", "time": store.now_iso(), "job": self.job, "rc": rc,
             "outcome": outcome, "seconds": round(time.time() - c.started, 1),
             "log": str(worker_log_dir(self.job) / f"{c.run_id}.log")})
        self._to(c.path, c.rec, where)
        self.records.append({"run_id": c.run_id, "rc": rc, "outcome": outcome, "to": where,
                             "seconds": round(time.time() - c.started, 1)})
        del self.running[c.run_id]
        self.out(f"ended      {c.run_id}: exit {rc}, {outcome}, to {where}")
        self._write_record("running")

    def _reap(self) -> None:
        for c in list(self.running.values()):
            rc = c.proc.poll()
            if rc is not None:
                self._finish(c, rc)

    def _stop_children(self) -> None:
        for c in self.running.values():
            if c.proc.poll() is None:
                with contextlib.suppress(OSError):
                    c.proc.send_signal(signal.SIGTERM)
        deadline = time.time() + self.term_wait_s
        while self.running and time.time() < deadline:
            self._reap()
            time.sleep(0.2)
        for c in list(self.running.values()):
            with contextlib.suppress(OSError):
                c.proc.kill()
            self._finish(c, c.proc.wait())

    def _return_left(self) -> None:
        for f in sorted(self.dir.glob("*.json")) if self.dir.exists() else []:
            return_claim(f, f"worker job {self.job} stopped ({self.stop_reason or 'done'})",
                         self.dir)

    # -- the loop ---------------------------------------------------------

    def run(self) -> int:
        old = {s: signal.signal(s, self._on_signal) for s in (signal.SIGTERM, signal.SIGINT)}
        self.dir.mkdir(parents=True, exist_ok=True)
        self.wdir.mkdir(parents=True, exist_ok=True)
        self._write_record("starting")
        return_dead_claims(self.job, out=self.out)
        self._beat("running", force=True)
        self.hb.start_thread()
        why = "queue empty"
        try:
            next_end_check = time.time() + 600
            while True:
                self._reap()
                if time.time() >= next_end_check:
                    t = job_end_time(self.job if not self.job.startswith("local") else None)
                    if t:
                        self.end_time = t
                    next_end_check = time.time() + 600
                left = self.end_time - time.time()
                if self.stop_reason is None and left < self.exit_margin_s:
                    self.stop_reason = "time limit"
                if self.stop_reason:
                    why = self.stop_reason
                    self._stop_children()
                    break
                while len(self.running) < self.k and left >= self.claim_cutoff_s:
                    got = self._claim_next()
                    if got is None:
                        break
                    self._start(*got)
                if not self.running:
                    why = "queue empty" if left >= self.claim_cutoff_s else "too little time left"
                    break
                self._beat("running")
                time.sleep(self.poll_s)
        finally:
            self._return_left()
            self.hb.stop_thread()
            self._beat("exited", force=True)
            self._write_record(f"exited: {why}")
            with contextlib.suppress(OSError):
                self.dir.rmdir()
            for s, h in old.items():
                signal.signal(s, h)
        self.out(f"pm worker {self.job}: exiting ({why}); {len(self.records)} runs ended")
        return 143 if (self.stop_reason or "").startswith("signal") else 0


_smi_cache: dict[str, Any] = {"t": 0.0, "v": {}}


def _gpu_stats() -> dict:
    """GPU utilisation and memory from nvidia-smi, at most once a minute (the
    worker does not load torch)."""
    if time.time() - _smi_cache["t"] < 60:
        return _smi_cache["v"]
    v: dict[str, Any] = {}
    with contextlib.suppress(OSError, subprocess.SubprocessError, ValueError, IndexError):
        r = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
                            "--format=csv,noheader,nounits"], capture_output=True,
                           text=True, timeout=10)
        if r.returncode == 0:
            u, mem = r.stdout.strip().splitlines()[0].split(",")
            v = {"gpu_util": float(u), "gpu_mem_used_mib": float(mem)}
    _smi_cache.update(t=time.time(), v=v)
    return v


# ---------------------------------------------------------------------------
# pm plan, pm launch, pm worker
# ---------------------------------------------------------------------------

def _cmd_plan(args) -> int:
    try:
        if args.rerun:
            for rid in args.rerun:
                rerun(rid, args.reason or "")
            return 0
        return plan(args.tranche)
    except (LaunchError, store.StoreError) as exc:
        print(f"pm plan: {exc}", file=sys.stderr)
        return 1


def _cmd_launch(args) -> int:
    try:
        return launch(args.tranche, smoke=args.smoke, dry_run=args.dry_run, k=args.k,
                      workers=args.workers, resume=args.resume or ())
    except (LaunchError, store.StoreError) as exc:
        print(f"pm launch: {exc}", file=sys.stderr)
        return 1


def _cmd_worker(args) -> int:
    me = os.environ.get("SLURM_JOB_ID") or args.job_id or f"local-{socket.gethostname()}-{os.getpid()}"
    try:
        if args.return_dead:
            stage = f"returner-{socket.gethostname()}-{os.getpid()}"
            return_dead_claims(stage)
            with contextlib.suppress(OSError):
                claimed_dir(stage).rmdir()
            return 0
        if args.link:
            if not args.batch:
                raise LaunchError("--link needs --batch")
            return run_link(args.link, args.batch)
        if not (args.tranche and args.profile and args.batch):
            raise LaunchError("a worker needs --tranche, --profile and --batch")
        batch = read_batch(args.batch)
        prof = batch_profile(batch, args.profile)
        snap = batch["code"].get("snapshot")
        if snap and Path(snap).resolve() != REPO_ROOT:
            raise LaunchError(f"this worker runs {REPO_ROOT}, not the batch's snapshot {snap}")
        end = job_end_time() or (time.time() + 60 * prof.time_min)
        w = Worker(args.tranche, args.profile, job=me, k=args.k or prof.k, end_time=end,
                   code=batch["code"], claim_cutoff_s=60 * prof.claim_cutoff_min,
                   exit_margin_s=60 * prof.exit_margin_min,
                   cpus=int(os.environ.get("SLURM_CPUS_PER_TASK") or prof.cpus),
                   batch=args.batch)
        return w.run()
    except (LaunchError, store.StoreError) as exc:
        print(f"pm worker: {exc}", file=sys.stderr)
        return 1


def register(subparsers) -> None:
    p = subparsers.add_parser("plan", help="write a tranche's planned manifests and queue "
                              "entries (safe to run twice)")
    p.add_argument("tranche", nargs="?", help="the tranche's YAML file")
    p.add_argument("--rerun", action="append", metavar="RUN_ID",
                   help="plan a failed or killed run again after an infrastructure "
                        "failure (needs --reason)")
    p.add_argument("--reason", help="why the run is rerun; logged in its manifest")
    p.set_defaults(func=_cmd_plan)
    l = subparsers.add_parser("launch", help="submit a tranche's trainings and workers")
    l.add_argument("tranche", help="the tranche's YAML file or its planned name")
    l.add_argument("--smoke", action="store_true",
                   help="launch smoke runs (only smoke runs launch with it, none without)")
    l.add_argument("--dry-run", action="store_true",
                   help="print the sbatch calls; submit, snapshot and write nothing")
    l.add_argument("--k", type=int, help="runs at once per worker, for a timing run "
                   "before G2 sets the profile's K")
    l.add_argument("--workers", type=int, help="at most this many workers per profile")
    l.add_argument("--resume", action="append", metavar="RUN_ID",
                   help="resume a running training with no live job whose last link "
                        "did not end with LINK_DONE")
    l.set_defaults(func=_cmd_launch)
    w = subparsers.add_parser("worker", help="inside a job: the packed worker loop, or "
                              "one training link")
    w.add_argument("--tranche")
    w.add_argument("--profile")
    w.add_argument("--batch")
    w.add_argument("--k", type=int)
    w.add_argument("--link", metavar="RUN_ID", help="run one link of this training")
    w.add_argument("--return-dead", action="store_true",
                   help="return the claims of jobs Slurm no longer runs, then exit")
    w.add_argument("--job-id", help="the worker's id outside Slurm")
    w.set_defaults(func=_cmd_worker)
