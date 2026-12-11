"""The launcher: profiles, training chains, the run queue and packed workers
(B7; runbook §8.2, §8.3 and §9).

    scripts/pm plan <tranche.yaml>                      # planned manifests, queue entries
    scripts/pm plan --rerun RUN_ID [--fresh] [--beyond-limit] [--supersede-dependents] --reason TEXT
    scripts/pm launch <tranche> [--smoke] [--dry-run] [--resume RUN ...]
    scripts/pm stop RUN_ID --reason TEXT                # a person abandons a run
    scripts/pm finish RUN_ID --reason TEXT              # a person ends a training early, complete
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

A training entry may also give ``env``, variables set in its trainer's
environment for every link (only TRAINER_ENV's, such as
``PYTORCH_CUDA_ALLOC_CONF: expandable_segments:True`` at width 2048). The
committed tranches are in ``analysis/paper_memory/tranches/``.

A tranche may give ``hold: TEXT``, why it must not run yet. pm plan and pm
launch (``--dry-run`` and ``--resume`` included) refuse a tranche while its
file, or the committed tranche file of the same name, has a non-empty hold:
they print the text and the file and write nothing (no lock, plan, queue
file, store copy, snapshot or batch record). The committed file counts
because ``pm launch NAME`` reads the store's copy from pm plan, which a hold
added after planning does not reach. A held committed tranche also holds
every run id it lists, under any tranche name, so a copy of it renamed in
its ``tranche:`` line is refused too (B7 round 20). For that rule pm plan, pm
launch and pm plan --rerun refuse while any committed tranche file cannot be
read; pm finish warns and records its request. ``pm plan --rerun RUN``
refuses a held run (B7 round 19b), and pm finish names no pm launch while
the run is held. Nothing else reads a tranche's YAML: the watchdog, workers
and links work from the store's run records and batch records, so they go
on with runs launched before the hold.

A protocol entry may also give ``model`` and ``method`` (the run id's model
part is ``{model}-{method}``, as in ``T2-iw-ewc-noxi-s42@final--10x200--p3``),
``arm`` (it must be the pretraining's), ``driver`` and ``driver_args``, and
``grid_points`` (a mapping from a grid point's name to its extra driver
arguments, one tuning run per point, ids ending ``--g<name>``). ``testset:
same`` runs the entry on the trained-region test sets (B24, plan §5 S5):
every id ends ``--same``, the protocol seeds are test seeds, and it takes no
``grid_points``.

The store's queue (runbook §6) holds the launcher's records:

    queue/todo/<run_id>.json              one file per protocol or tuning run waiting
    queue/claimed/<job>/<run_id>.json     claimed by worker job <job> (an atomic rename)
    queue/done/<run_id>.json              finished: complete, failed, refused, crashed or timed_out
    queue/trainings/<run_id>.json         a training's trainer, flags and profile, from pm plan
    queue/tranches/<name>.yaml, .json     the tranche as planned and its run ids
    queue/batches/<batch>.json            one launch: code sha and snapshot, profiles, jobs
                                          (snapshot_reused: an earlier launch made it)
    queue/chains/<run_id>.jsonl           a training's links: submitted, started, ended
    queue/workers/<job>/                  a worker's heartbeat.json and worker.json
    queue/stops/<run_id>.json             a person's stop (pm stop); lifted ones in stops/lifted/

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
its LINK_DONE or TRAINING_DONE line, the manifest and the heartbeat. A link
that printed LINK_DONE and left a resume file, a running manifest and a
link_done heartbeat submits the next link. So does a link Slurm ended at its
time limit (StartTime + TimeLimit, which a scancel does not move) after its
resume point advanced, and a link whose start the store refused with
RetiredFileBusy (the store fails the run after RETIRED_RENAME_REFUSALS of
those in a row). Nothing is resubmitted after TRAINING_DONE, a code error or
a scancel; anything else is left to the watchdog or an operator. A failed or
killed training is continued (from its resume file)
only after someone decided so with ``pm resume RUN --reason TEXT``
(``store.mark_resume``); ``pm launch`` then submits its next link. A run that
a dead link left running is resumed by ``pm launch --resume RUN``. ``pm plan
--rerun RUN --fresh --reason TEXT`` (``store.plan_run(..., fresh=True)``)
plans a training again to start over from update 0: the store sets its
resume point aside and retires its recorded checkpoints (B4/B5 round 11
renames each to ``<file>.retired.<UTC time>``), and the next link starts
fresh, never with ``--continue_from`` (``store.FreshStartRequired``). The
same goes for a training planned again with no resume point, whose recorded
checkpoints the store retires then (``fresh_start``). When protocol runs
read a file such a plan retires, the store refuses (``DependentsExist``)
and the launcher lists them; ``--supersede-dependents`` is the person's
acknowledgment that they are superseded.

Superseded runs (B4/B5 round 11). A protocol run whose parent retired the
file it read (``store.superseded``) is left alone by the queue, in
``todo/`` or ``done/``, until a person plans it again on the new attempt
with ``pm plan --rerun RUN --reason TEXT`` (a complete one too; not counted
toward the resubmit limit), which returns its queue file to ``todo/``. The
automatic cases are the parent-side ends (``parent_end``, by the store's
end cause): a run whose parent retired its file while it ran
(``parent_retired``, ``store.ParentRetired``) or wrote it again after the
model's load (``parent_changed``, B6's ``ParentChanged``) ends failed,
which the worker treats as an infrastructure end. Its queue file goes back
to ``todo/``, it waits while the parent records no such file, and a worker
plans it again, with the reason, once the parent records the file. Any
queued protocol run
whose parent retired its file and has not written it again waits the same
way (``parent_wait``).

Workers. A worker claims a run of its tranche and profile by renaming its
queue file into ``queue/claimed/<job>/``; a rename succeeds for exactly one
worker. It runs up to K drivers at once as subprocesses, moves finished runs
to ``done/``, returns killed ones to ``todo/``, writes a heartbeat at least
every minute, and returns its claims and exits before its time limit. On
start it returns the claims of jobs Slurm no longer runs (preempted,
requeued, ended) and its own earlier claims (a requeued job keeps its id).
A run that ran code before runs only under that code, so ``pm launch``
submits one group of workers per code, each from the batch that recorded it,
after that code's driver has planned the group's runs again. A driver never
plans a killed run again (B6), so the worker that claims one plans it again
with its reason before starting the driver (an infrastructure stop, runbook
§9); the store refuses a third resubmission, and the run then goes to
``done/`` as refused, for the watchdog or an operator. Only a person goes
past that limit, logged: ``pm plan --rerun RUN --reason TEXT --beyond-limit``
(``store.plan_run(..., beyond_limit=True)``). No automatic path of the
launcher passes it.

A person's stop (B7 round 16). ``pm stop RUN --reason TEXT`` writes
``queue/stops/<run>.json`` first, then cancels a training's live links and
marks it killed with the stop's reason, or sends a protocol run's queue file
to ``done/`` (a worker running its driver stops it within its poll
interval). While the record exists nothing continues the run: links refuse
to start and never chain, ``submit_link`` refuses, pm launch skips it and
workers leave it in ``done/`` with outcome ``stopped``. ``pm launch TRANCHE
--resume RUN`` (or ``pm plan --rerun``) lifts it (``person_stop``,
``lift_stop``); a failed training, or one killed before the stop, then
still needs ``pm resume`` (B7 round 17). A stop abandons the run: a stopped
training is killed, and the store tests none of a killed training's
checkpoints until it is resumed. Every stop ends with cause ``stopped``,
which counts toward no cap: a driver that recorded the stop's SIGTERM as
``signal`` has that end relabelled (``end_stopped``,
``store.relabel_stopped``). A run that completes before the stop reaches it
reads complete, and its stop is lifted as moot (``moot_stop``). A link
SIGTERMed before its time limit with no record (a scancel without pm stop)
ends ``unclear`` with ``wait_for: person``, and a link cancelled (or whose
node failed) before it started is never resubmitted without ``--resume``
(``unstarted_link``, on ``last_link_unstarted``, the one rule for a chain's
last link that never started), except by the watchdog after its own cancel
of that link (``submit_link``'s ``own_cancel``, B7 round 18).

A person's finish (B7 round 17, on B4/B5 round 15's store). ``pm finish RUN
--reason TEXT`` ends a training early on purpose, complete, with its
resume point and navigate_final.pt, so its checkpoints are tested
(``finish_run``, ``store.request_finish``). The request holds the most the
run's current attempt had reached by its heartbeat
(``env_steps_at_request``), and the trainer ends the run at the first update
boundary at or past that count (B4/B5 round 17): a running trainer at its
next one, a link that resumes at its start if its resume point is there
already and otherwise after it trains back to the count. It is refused for
the contract kinds that pin their stop. It is refused for a run whose code
predates B4/B5 round 18's counted request (``FINISH_SINCE``); a plain
scancel of its live link is that run's way to end with testable step
targets. It is refused for a failed or killed run with no resume point,
which runs again only after `pm plan --rerun`, whose start out of planned
removes the request. It is refused for a run with a person's stop and no
resume point, which no link can act on (B7 round 19b). A running training
with no resume point keeps the request through a link that takes it over
from update 0, which trains back to the request's count before it ends the
run. A finish
is never a stop: no stop record, a ``finish_requested`` chain event, and the
last link's outcome ``training_done`` with the finish.

Maintenance. ``fit_window`` shortens or holds any job whose limit would cross
2026-12-15 00:00 to 21:00 (runbook §8.2); a held job carries ``--begin`` at
21:00, so the chains resume by themselves.
"""
from __future__ import annotations

import argparse
import contextlib
import dataclasses
import errno
import getpass
import hashlib
import json
import math
import os
import re
import secrets
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Mapping, Sequence

import cls_paths

from . import contract, paths, store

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
    # The longest update measured for this type of training, in minutes (gate
    # G2 fills it in from the pilots). Every exit_min must be at least
    # 2 x this + 5 (``exit_floor``): the link must finish the update it is in
    # and write its resume point before Slurm's limit.
    update_min: float | None = None
    # Workers.
    k: int | None = None                         # runs at once per GPU (G2)
    mem_base_gb: int = 0
    mem_per_run_gb: int = 0
    claim_cutoff_min: float = 0.0                # no new claim with less time left
    exit_margin_min: float = 0.0                 # stop and return claims this early
    max_workers: int = 1

    def exit_floor(self) -> float | None:
        """The least exit margin a training profile may have, in minutes:
        twice its longest measured update plus 5 (B7 round 12)."""
        return None if self.update_min is None else 2.0 * float(self.update_min) + 5.0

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
# Runbook §8.2's worker partitions with its overflow, in one list until the
# watchdog (B8) adds the overflow after an hour pending (coordinator, B7 round
# 12). Workers requeue on preemption.
WORKER_PARTITIONS = ("ou_bcs_low", "mit_preemptable", "mit_normal_gpu")
# Partition time limits (sinfo -o "%P %l", 2026-12-03) that are shorter than
# a profile could ask for; a profile's time_min must fit every partition it
# lists (``profile_problems``). ou_bcs_normal's 1 day (sinfo 2026-12-04) is
# over every profile's time_min; the watchdog's own job checks it (B8 round 4).
PARTITION_MAX_MIN = {"mit_normal_gpu": 360, "ou_bcs_normal": 1440}

PROFILES: dict[str, Profile] = {p.name: p for p in (
    Profile(
        name="train-ictx", role="train", partitions=TRAIN_PARTITIONS,
        time_min=330, gres="gpu:1", cpus=4, mem_gb=48,
        exit_min=(32,), resume_every=2, min_time_min=60, update_min=800 / 60,
        source=(
            "update_min 13.3 (800 s): the longest in-context update measured, B16 at "
            "width 2048 with the KL stop off (coordinator, B7 round 12; G2 replaces "
            "it), so exit_min 32 = 2 x 13.3 + 5 rounded up. "
            "time: 5.5 h links (runbook §8.2). gres gpu:1, not gpu:a100:1: the "
            "coordinator's decision of 2026-12-02 (B7 round 2); each link_start event "
            "in the chain log records the GPU model and host the link got. The widths "
            "use 48.5 GB of GPU memory at width 512 and 66 GB at 2048 (runbook §0.2, "
            "B13); sinfo on 2026-12-02 lists only a100 and h100 GPUs on ou_bcs_normal "
            "and pi_fiete. cpus: 1.1 to 1.8 CPUs "
            "busy on average, sacct TotalCPU/Elapsed of B13's jobs 31374327 "
            "(15:48/14:06) and 31383350 (38:24/20:56). mem: MaxRSS 27.4 GB (31374327, "
            "width 512, 10 arenas), 27.4 GB (31374328, width 2048), 27.8 GB "
            "(31383350); 48 GB is 1.7 times that. B13's pilot command "
            "(smoke/pm_build/B13/pilot_cmd.sh) set exit_min 15 for about 400 s per "
            "update at 10 arenas (runbook §0.2); B16's 800 s updates need the 32 above. "
            "resume_every 2: a crash loses at most 2 updates")),
    Profile(
        name="train-iw", role="train", partitions=TRAIN_PARTITIONS,
        time_min=330, gres="gpu:1", cpus=4, mem_gb=48,
        exit_min=(15,), resume_every=25, min_time_min=60, update_min=16.3 / 60,
        source=(
            "update_min 0.27 (16.3 s), so the exit floor is 5.5 min and exit_min 15 "
            "keeps B13's value. The in-weights agent is Agent-HaSH's controller (runbook D2), so "
            "Agent-HaSH's measured training: 16.3 s per update on an A100, 10.6 to "
            "11.6 on an H100, 28 GB of RAM and one busy CPU (runbook §8.3). time: 5.5 "
            "h links (§8.2). gres gpu:1: the coordinator's decision of 2026-12-02 "
            "(B7 round 2); link_start records the GPU model and host. mem 48 GB is 1.7 "
            "times 28 GB. resume_every 25: at 16.3 s per update a crash loses at most "
            "6.8 min. G2 replaces these with the pretraining's own measurements")),
    Profile(
        name="worker", role="worker", partitions=WORKER_PARTITIONS, requeue=True,
        time_min=240, gres="gpu:1", cpus=16, k=None,
        mem_base_gb=8, mem_per_run_gb=2, claim_cutoff_min=30, exit_margin_min=5,
        min_time_min=45, max_workers=64,
        source=(
            "partitions: ou_bcs_low with §8.2's overflow (mit_preemptable, "
            "mit_normal_gpu) in one list until B8's watchdog adds the overflow itself "
            "(coordinator, B7 round 12); 4 h fits mit_normal_gpu's 6 h limit. "
            "requeue, time up to 4 h and 8 to 16 CPUs: runbook §8.2; "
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
        time_min=15, gres="gpu:1", cpus=4, mem_gb=48,
        exit_min=(13, 7), resume_every=1, min_time_min=10, update_min=56.9 / 60,
        source=(
            "time 15 min: a builder's smoke job (runbook §7.1). gres, cpus, mem: as "
            "train-ictx. update_min 0.95: 56.9 s for u1 at 2 arenas (B13 job "
            "31383350's L.log, 176 s from launch to the trainer's link-exit line), so "
            "the exit floor is 6.9 min. exit_min (13, 7): link 1 ends after its first "
            "update, and link 2 runs to the end of a short schedule")),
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


def stops_dir() -> Path:
    return paths.queue_dir() / "stops"


def slurm_log(job: str) -> Path:
    """The Slurm log of a launcher job (``--output`` with %j filled in)."""
    return cls_paths.logs_dir() / f"pm_{job}.out"


def worker_log_dir(job: str) -> Path:
    return cls_paths.logs_dir() / f"pm_worker_{job}"


def _qfile(run_id: str) -> str:
    return f"{run_id}.json"


def _read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text())


def _place(src: Path, dest: Path) -> bool:
    """Move ``src``, a file under a name only this process uses, to ``dest``
    unless ``dest`` exists: a hard link, which fails on an existing name, then
    the unlink of ``src``. False (``src`` left as it is) when ``dest`` exists.
    On NFS a retried link can report EEXIST after it went through, so a
    ``dest`` that is the same file counts as placed."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dest)
    except FileExistsError:
        with contextlib.suppress(OSError):
            if os.path.samefile(src, dest):
                os.unlink(src)
                return True
        return False
    os.unlink(src)
    return True


def _create_exclusive(dest: Path, obj: Any) -> bool:
    """Write ``obj`` as JSON to ``dest`` only if no file has that name: a
    temporary file beside it (a name no glob of the queue matches), then
    ``_place``. False when ``dest`` exists; nothing is left behind."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.{socket.gethostname()}.{os.getpid()}.tmp")
    _write_json(tmp, obj)
    try:
        if _place(tmp, dest):
            return True
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(tmp)
    return False


def _write_json(path: Path, obj: Any) -> None:
    store.atomic_write_json(Path(path), obj)


def find_queue_file(run_id: str) -> Path | None:
    """Where a run's queue file is: todo, a worker's claim, or done; or under
    its private name (``<file>.moving``), which a file has while it moves: in
    todo/ or done/ while pm plan --rerun plans the run again, in a claim
    directory while a worker claims, rewrites or returns it. So pm plan never
    queues a run a second time while its file is between two names.

    One look goes todo/, done/, then the claim directories, so a file a
    worker moves from its claim directory to done/ or todo/ while the look
    passes can be missed; a miss is looked for again before it counts."""
    for _ in range(2):
        p = _look_for_queue_file(run_id)
        if p is not None:
            return p
    return None


def _look_for_queue_file(run_id: str) -> Path | None:
    name = _qfile(run_id)
    for p in (todo_dir() / name, done_dir() / name, todo_dir() / (name + MOVING),
              done_dir() / (name + MOVING)):
        if p.exists():
            return p
    base = claimed_dir()
    if base.exists():
        for d in sorted(base.iterdir()):
            for p in (d / name, d / (name + MOVING)):
                if p.exists():
                    return p
    return None


def _read_queue_file(run_id: str) -> tuple[Path | None, dict | None]:
    """``find_queue_file`` and the record in it. A file that moves between
    the two (a worker claimed or moved it on) is looked for again; LaunchError
    if it keeps moving."""
    for _ in range(5):
        q = find_queue_file(run_id)
        if q is None:
            return None, None
        try:
            return q, _read_json(q)
        except FileNotFoundError:
            continue
    raise LaunchError(f"{run_id}: its queue file kept moving while it was read (a worker "
                      "claiming and returning it?); nothing written, run this again")


# ---------------------------------------------------------------------------
# Tranches
# ---------------------------------------------------------------------------

TRANCHE_KEYS = frozenset({"tranche", "profile", "runs", "note", "hold"})
# The committed tranche files; a hold in one holds its tranche whichever copy
# pm plan or pm launch reads (``refuse_held``).
COMMITTED_TRANCHES = REPO_ROOT / "analysis" / "paper_memory" / "tranches"
TRAINING_KEYS = frozenset({"training", "smoke", "entry", "contract_kind", "method",
                           "note", "profile", "args", "env"})
# Variables a training's ``env`` may set in its trainer's environment, every
# link. Only ones that change how the trainer runs, not what it computes: the
# config the store checks does not record them (the training record and each
# trainer_start event do). PYTORCH_CUDA_ALLOC_CONF: B15's width-2048 aided
# lifetimes at accumulation 2 ran out of memory at u2 without
# expandable_segments:True (job 31502149: 35 GiB reserved but unallocated) and
# peaked at 69.9 GB with it (job 31522307), runbook §0.4 (12-03).
TRAINER_ENV = frozenset({"PYTORCH_CUDA_ALLOC_CONF"})
PROTOCOL_KEYS = frozenset({"pretraining", "model", "method", "arm", "checkpoint_path",
                           "schedules", "n_arenas", "protocol_seeds", "grid_points",
                           "driver", "driver_args", "smoke", "profile", "note",
                           "testset"})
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
    # B11's in-weights driver (analysis/paper_memory/inweights_adapter.py): the
    # same command line and plan_fields as B6's; the method token (a cloning
    # one, or ppo-naive / ppo-ewc) picks the grid that --gNN or --grid-config
    # indexes (B7 round 16).
    "iw": Driver("analysis.paper_memory.inweights_adapter", models=("iw",)),
    # B14's in-context driver (analysis/paper_memory/incontext_adapter.py): the
    # same command line and plan_fields; --episodes also takes k10pass.
    "ictx": Driver("analysis.paper_memory.incontext_adapter", models=("ictx",)),
    # B17's meta-learned agents (analysis/paper_memory/meta.py): B11's driver
    # on a meta-trained start, with the same command line and plan_fields.
    "meta": Driver("analysis.paper_memory.meta", models=("meta",)),
    # A stand-in that writes valid records without a model, for smoke runs.
    "fake": Driver("analysis.paper_memory.tests.fake_driver", smoke_only=True),
}
DEFAULT_DRIVER = {"agenthash": "agenthash", "iw": "iw", "ictx": "ictx", "meta": "meta"}
PLAN_FUNCTION = "plan_fields"
# A protocol run's method token: letters and digits, in parts joined by single
# hyphens, as B11's ppo-naive and ppo-ewc are.
METHOD_RE = r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*"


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
    env: tuple[tuple[str, str], ...] = ()     # the trainer's TRAINER_ENV, sorted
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

    def __post_init__(self):
        # The driver's command line carries both as given (protocol_args); a
        # None would reach it as the string "None", which B6's driver refuses
        # as malformed, so a protocol spec without them is refused here.
        if self.shape == "protocol":
            pre = self.pretraining
            if not (isinstance(pre, str) and re.fullmatch(r"[^@\s]+@[A-Za-z0-9]+", pre)):
                raise LaunchError(f"{self.run_id}: a protocol run needs pretraining "
                                  f"'<training id>@<label>', not {pre!r}")
            if not (isinstance(self.checkpoint, str) and os.path.isabs(self.checkpoint)):
                raise LaunchError(f"{self.run_id}: a protocol run needs the absolute path "
                                  f"of its checkpoint, not {self.checkpoint!r}")

    @property
    def smoke(self) -> bool:
        return self.kind == "smoke"

    def training_record(self) -> dict:
        """What ``queue/trainings/<run_id>.json`` holds; a second plan must
        match it. ``env`` only when the tranche sets one, so a record written
        before B7 round 15 still matches its tranche."""
        rec = {"run_id": self.run_id, "tranche": self.tranche, "profile": self.profile,
               "entry": self.entry, "args": list(self.args),
               "contract_kind": self.contract_kind, "method": self.method,
               "note": self.note}
        if self.env:
            rec["env"] = dict(self.env)
        return rec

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


def _trainer_env(v: Any, what: str) -> tuple[tuple[str, str], ...]:
    """A training's ``env``: TRAINER_ENV names mapped to one-line values."""
    if v is None:
        return ()
    if not isinstance(v, Mapping):
        raise LaunchError(f"{what} must map variable names to values")
    bad = sorted(str(k) for k in v if k not in TRAINER_ENV)
    if bad:
        raise LaunchError(f"{what}: {bad} are not variables a tranche sets for its trainer "
                          f"(only {sorted(TRAINER_ENV)}, which change how it runs and not "
                          "what it computes)")
    for k, x in v.items():
        if not isinstance(x, str) or not x.strip() or "\n" in x:
            raise LaunchError(f"{what}: {k} must be a one-line string, not {x!r}")
    return tuple(sorted((str(k), str(x)) for k, x in v.items()))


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
    env = _trainer_env(r.get("env"), f"{where}: env")
    profile = r.get("profile") or default_profile
    if not profile:
        raise LaunchError(f"{where}: no profile (give one for the tranche or the run)")
    return RunSpec(run_id=rid, kind=parsed.kind, shape="training", tranche=name,
                   profile=str(profile), note=r.get("note"), method=r.get("method"),
                   entry=entry, args=args, contract_kind=r.get("contract_kind"), env=env)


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
        # B11's PPO tokens hold a hyphen (ppo-naive, ppo-ewc; B7 round 16).
        if not re.fullmatch(METHOD_RE, str(method)):
            raise LaunchError(f"{where}: method {method!r} must be letters and digits, in "
                              "parts joined by single hyphens (ewc, ppo-naive)")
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
    testset = r.get("testset")
    if testset is not None:
        if testset not in contract.RUN_ID_SET_SUFFIXES:
            raise LaunchError(f"{where}: testset {testset!r} is not one of "
                              f"{sorted(contract.RUN_ID_SET_SUFFIXES)}")
        if grid is not None:
            raise LaunchError(f"{where}: testset {testset!r} and grid_points: a tuning-grid "
                              "run reads a tuning set, so it takes no other set")
        tuning = [p for p in seeds if p >= contract.TUNE_SEED_MIN]
        if tuning:
            raise LaunchError(f"{where}: testset {testset!r} has test sets only; protocol "
                              f"seeds {tuning} name tuning sets")
    profile = r.get("profile") or default_profile
    if not profile:
        raise LaunchError(f"{where}: no profile (give one for the tranche or the run)")
    train_part = f"{t.thread}-{model_part}-{arm}-s{t.seed}"
    out = []
    for n in n_list:
        for sch in schedules:
            for p in seeds:
                for g, gargs in points:
                    rid = store.protocol_id(train_part, ckpt, n, sch, p, g, testset)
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


class HoldUnknown(LaunchError):
    """A tranche file read for its hold cannot be read, or its hold is not
    text, so whether it holds a tranche or a run is unknown. ``why`` is the
    message without the caller's ending ("nothing written" for pm plan, pm
    plan --rerun and pm launch; pm finish says it records nothing, B7 round
    20 item 3)."""

    def __init__(self, why: str):
        super().__init__(f"{why}; nothing written")
        self.why = why


@dataclass(frozen=True)
class Hold:
    """A hold that stops a tranche or a run: the held tranche's name, the
    file whose ``hold`` it is, and the hold's text. ``run`` is set when the
    hold reaches a run through its id, which a held committed tranche lists
    under another tranche name (``held_runs``, B7 round 20 item 8)."""
    tranche: Any
    where: Path
    text: str
    run: str | None = None


def tranche_hold(t: Mapping, path: str | os.PathLike) -> str | None:
    """The tranche's ``hold`` folded to one line, or None when the key is
    missing, null or blank. Any other value is refused (LaunchError): a hold
    is text that says why the tranche must not run."""
    h = t.get("hold")
    if h is None:
        return None
    if not isinstance(h, str):
        raise HoldUnknown(f"{path}: hold must be text saying why the tranche must not run, "
                          f"not {h!r}")
    return " ".join(h.split()) or None


def _tranche_for_hold(p: Path, name: str, what: str) -> dict:
    """The tranche file ``p`` (``what``: "committed file", say) read for its
    hold; HoldUnknown when it cannot be read."""
    import yaml

    try:
        return load_tranche(p)[0]
    except (LaunchError, OSError, yaml.YAMLError) as exc:
        raise HoldUnknown(
            f"tranche {name}: its {what} {p} cannot be read ({' '.join(str(exc).split())}), "
            "so whether it holds the tranche is unknown") from None


def held_by(path: str | os.PathLike, t: Mapping) -> tuple[Path, str] | None:
    """The hold on tranche ``t``, read from ``path``: (the file, its hold's
    text) when that file or the committed file of the same tranche name
    (COMMITTED_TRANCHES/<name>.yaml) has a non-empty ``hold``, else None.
    HoldUnknown when a hold is not text or the committed file cannot be
    read."""
    files = [(Path(path), t)]
    name = t.get("tranche")
    if isinstance(name, str) and _NAME_RE.match(name):
        c = COMMITTED_TRANCHES / f"{name}.yaml"
        if c.exists() and c.resolve() != Path(path).resolve():
            files.append((c, _tranche_for_hold(c, name, "committed file")))
    for p, tt in files:
        text = tranche_hold(tt, p)
        if text is not None:
            return p, text
    return None


def held_runs(problems: list[tuple[Path, str]] | None = None) -> dict[str, Hold]:
    """Every run id a held committed tranche lists (COMMITTED_TRANCHES/*.yaml
    with a non-empty ``hold``): run id -> its Hold, with ``run`` set (B7
    round 20 item 8). A copy of a held tranche under another ``tranche:``
    name plans the same run ids, and the name rule (``held_by``) does not
    reach it. HoldUnknown when a committed file cannot be read, its hold is
    not text, or a held one's runs cannot be expanded: pm plan, pm launch
    and pm plan --rerun refuse then. With ``problems``, a list, such a file
    goes into it as (file, reason) and is passed over instead (pm finish,
    which records a request whatever the hold, the coordinator's round 20
    decision)."""
    out: dict[str, Hold] = {}
    if not COMMITTED_TRANCHES.is_dir():
        return out
    for p in sorted(COMMITTED_TRANCHES.glob("*.yaml")):
        try:
            t = _tranche_for_hold(p, p.stem, "committed file")
            text = tranche_hold(t, p)
            if text is None:
                continue
            try:
                specs = expand(t)
            except LaunchError as exc:
                raise HoldUnknown(
                    f"tranche {t.get('tranche')}: its committed file {p} is held, but its "
                    f"runs cannot be read ({' '.join(str(exc).split())}), so which runs it "
                    "holds is unknown") from None
        except HoldUnknown as exc:
            if problems is None:
                raise
            problems.append((p, exc.why))
            continue
        for s in specs:
            out.setdefault(s.run_id, Hold(t.get("tranche"), p, text, run=s.run_id))
    return out


# The end of every hold refusal (``_held_message``). Tests build the
# message they expect from it, so a change of wording is made here once
# (B7 round 20c).
HELD_TAIL = ("; nothing written (no plan, no queue file, no snapshot). pm plan, pm plan "
             "--rerun and pm launch refuse a tranche while its file or its committed file has "
             "a hold, and a run that a held committed tranche lists, under any tranche name")


def _held_message(name: Any, h: Hold, more: int = 0) -> str:
    """The refusal of tranche ``name`` (or of a run of it) under hold ``h``;
    ``more``: how many more of its runs a run-id hold covers."""
    if h.run is None:
        head = f'tranche {name} is held: {h.where} says "{h.text}"'
    else:
        runs = f"its run {h.run}" + (f" (and {more} more of its runs)" if more else "")
        head = (f"tranche {name} is held: {runs} is in tranche {h.tranche}, whose committed "
                f'file {h.where} says "{h.text}"')
    return head + HELD_TAIL


def refuse_held(path: str | os.PathLike, t: Mapping) -> None:
    """LaunchError when the tranche ``t``, read from ``path``, is held
    (``held_by``) or lists a run that a held committed tranche lists
    (``held_runs``). pm plan and pm launch call this before they take their
    lock, so a held tranche writes nothing. A tranche whose runs cannot be
    expanded is left to the caller's own expand, which refuses it."""
    name = t.get("tranche")
    h = held_by(path, t)
    if h is not None:
        raise LaunchError(_held_message(name, Hold(name, *h)))
    try:
        run_ids = [s.run_id for s in expand(t)]
    except LaunchError:
        return
    held = held_runs()
    hits = sorted(r for r in run_ids if r in held)
    if hits:
        raise LaunchError(_held_message(name, held[hits[0]], len(hits) - 1))


def run_hold(run_id: str, problems: list[tuple[Path, str]] | None = None
             ) -> Hold | None:
    """The hold on run ``run_id``: the hold on its tranche (``run_tranche``),
    read from the store's copy of the tranche (pm plan's
    queue/tranches/NAME.yaml) and the committed file of its name
    (``held_by``), or from the committed file alone when the store has no
    copy; else a held committed tranche that lists its id (``held_runs``,
    B7 round 20 item 8); None when nothing holds it. HoldUnknown as
    ``held_by``, and when the store's copy cannot be read. Any other
    committed file it cannot read raises HoldUnknown too, or with
    ``problems`` goes into that list (``held_runs``)."""
    name = run_tranche(run_id)
    if name is not None and _NAME_RE.match(name):
        for p, what in ((tranches_dir() / f"{name}.yaml", "planned copy"),
                        (COMMITTED_TRANCHES / f"{name}.yaml", "committed file")):
            if p.exists():
                h = held_by(p, _tranche_for_hold(p, name, what))
                if h is not None:
                    return Hold(name, *h)
                break
    return held_runs(problems).get(run_id)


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
    bad = profile_problems(prof)
    if bad:
        raise LaunchError(f"{spec.run_id}: profile {prof.name}: " + "; ".join(bad))
    return prof


def profile_problems(prof: Profile) -> list[str]:
    """What a profile breaks: a training's exit margins below its exit floor
    (2 x its longest measured update + 5 min) or no measured update, and a
    time limit longer than a listed partition allows."""
    out = []
    if prof.role == "train":
        floor = prof.exit_floor()
        if floor is None:
            out.append("no update_min (its longest measured update, which G2 fills in), "
                       "so its exit margin cannot be checked")
        else:
            low = [m for m in prof.exit_min if m < floor]
            if low or not prof.exit_min:
                out.append(f"exit_min {list(prof.exit_min)} is below {floor:.1f} min, "
                           f"2 x its longest update ({prof.update_min:.1f} min) + 5")
    for part in prof.partitions:
        cap = PARTITION_MAX_MIN.get(part)
        if cap is not None and prof.time_min > cap:
            out.append(f"time_min {prof.time_min} exceeds {part}'s limit of {cap} min")
    return out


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


SET_ASIDE_PREFIX = "resume.set_aside."   # store.set_aside_resume's renamed resume/
RETIRED_MARK = store.RETIRED_SUFFIX      # store: <file>.retired.<UTC time>[.<n>]


def checkpoint_files(run_id: str) -> list[Path]:
    """Every checkpoint (``*.pt``) under the run's ``ckpts/`` that a fresh
    start would train over: not a resume point the store set aside
    (``resume.set_aside.<time>/``) nor a file it retired and renamed aside,
    which the store keeps for good. The store's retired names end in the
    time (``<file>.retired.<UTC time>``, then ``.1``, ``.2`` if taken), so
    the ``*.pt`` glob never matches them; the RETIRED_MARK test only guards
    against a name that ends in ``.pt`` after it."""
    d = paths.run_dir(run_id) / "ckpts"
    if not d.exists():
        return []
    return sorted(f for f in d.rglob("*.pt")
                  if RETIRED_MARK not in f.name
                  and not any(part.startswith(SET_ASIDE_PREFIX)
                              for part in f.relative_to(d).parts[:-1]))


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


# The driver's plan_fields, run in a child process from the code a worker will
# run (the batch's snapshot), the way build_training_config builds a training's
# config: the plan must be the one the worker's driver makes, not whatever this
# process happens to import. One child per driver module plans all its runs.
_FIELDS_MARKER = "PM_PROTOCOL_FIELDS_JSON "
_FIELDS_SNIPPET = (
    "import importlib, json, sys\n"
    "req = json.load(sys.stdin)\n"
    "out = {'runs': {}}\n"
    "try:\n"
    "    mod = importlib.import_module(req['module'])\n"
    "except ImportError as exc:\n"
    "    out['import_error'] = f'{type(exc).__name__}: {exc}'\n"
    "    mod = None\n"
    "fn = getattr(mod, req['function'], None) if mod is not None else None\n"
    "out['missing'] = mod is not None and fn is None\n"
    "for r in (req['runs'] if fn is not None else []):\n"
    "    kw = dict(r)\n"
    "    rid = kw.pop('run_id')\n"
    "    try:\n"
    "        out['runs'][rid] = {'fields': dict(fn(rid, **kw))}\n"
    "    except Exception as exc:\n"
    "        out['runs'][rid] = {'error': f'{type(exc).__name__}: {exc}'}\n"
    f"print({_FIELDS_MARKER!r} + json.dumps(out, sort_keys=True, allow_nan=False))\n")


def build_protocol_fields(specs: Sequence[RunSpec], code_dir: str | os.PathLike = REPO_ROOT
                          ) -> dict[str, dict | LaunchError]:
    """{run id: the manifest fields the driver's own ``plan_run`` will use,
    from its ``plan_fields``, or the LaunchError that says why there are
    none}. A worker's driver plans the run again, and the store accepts that
    only with an identical config, so the driver says what it will build.
    ``code_dir``'s driver computes them in a child process (one per module),
    with Slurm's variables dropped."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("SLURM_")}
    env["WANDB_MODE"] = "disabled"
    by_module: dict[str, list[RunSpec]] = {}
    for s in specs:
        by_module.setdefault(s.module, []).append(s)
    out: dict[str, dict | LaunchError] = {}
    for module, ss in by_module.items():
        req = {"module": module, "function": PLAN_FUNCTION, "runs": [
            {"run_id": s.run_id, "checkpoint": s.checkpoint, "pretraining": s.pretraining,
             "stream": s.stream, "protocol_seed": s.protocol_seed, "n_arenas": s.n_arenas,
             "episodes": s.episodes, "driver_args": list(s.driver_args)} for s in ss]}
        res, err = None, None
        try:
            r = subprocess.run([sys.executable, "-c", _FIELDS_SNIPPET], input=json.dumps(req),
                               cwd=str(code_dir), env=env, capture_output=True, text=True,
                               timeout=900)
        except subprocess.TimeoutExpired:
            err = f"the driver {module} in {code_dir} took over 900 s to plan {len(ss)} runs"
        else:
            for line in r.stdout.splitlines():
                if line.startswith(_FIELDS_MARKER):
                    res = json.loads(line[len(_FIELDS_MARKER):])
            if r.returncode != 0 or res is None:
                err = (f"planning with the driver {module} in {code_dir} failed (exit "
                       f"{r.returncode}):\n{(r.stderr or r.stdout)[-3000:]}")
        if res is not None and err is None:
            if res.get("import_error"):
                err = f"cannot import the driver {module} from {code_dir}: {res['import_error']}"
            elif res.get("missing"):
                err = (f"the driver {module} has no {PLAN_FUNCTION}(run_id, *, checkpoint, "
                       "pretraining, stream, protocol_seed, n_arenas, episodes, "
                       "driver_args). The launcher plans a protocol run's manifest before a "
                       "worker runs it (runbook §8.3), and the driver's plan_run accepts it "
                       "only with the same config, so the driver must build that config "
                       "without the scaffold or a GPU")
        for s in ss:
            if err is not None:
                out[s.run_id] = LaunchError(f"{s.run_id}: {err}")
                continue
            got = res["runs"].get(s.run_id) or {}
            fields = got.get("fields")
            if "error" in got:
                out[s.run_id] = LaunchError(f"{s.run_id}: {module}.{PLAN_FUNCTION} raised "
                                            f"{got['error']}")
            elif not isinstance(fields, dict) or "config" not in fields or \
                    set(fields) - store.PLAN_FIELDS:
                bad = sorted(set(fields or {}) - store.PLAN_FIELDS)
                out[s.run_id] = LaunchError(f"{s.run_id}: {module}.{PLAN_FUNCTION} returned "
                                            f"unknown fields {bad} or no config")
            else:
                out[s.run_id] = fields
    return out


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


def decode_parent(spec: RunSpec) -> tuple[str, Path, str, Mapping] | None:
    """For a paper training whose contract kind forks a decode pretraining
    (a ``pretraining`` entry: the aided lifetimes, ``ictx-aided-train``), the
    pretraining's run id (``store.decode_parent_id``), the real path and
    sha256 of the file it recorded, and the entry; None for any other spec.

    Refuses until that training is complete with the file recorded: B15's
    fork writes the file's path and sha256 into the lifetimes' config when
    build_run loads it, so they are planned only after the pretraining
    completes (in a later tranche). Smoke runs are not held to it, as the
    store does not check them."""
    if spec.shape != "training" or not spec.contract_kind or \
            spec.kind in store.NONPAPER_KINDS:
        return None
    kspec = contract.load()["kinds"].get(spec.contract_kind) or {}
    pre = kspec.get("pretraining")
    if not pre:
        return None
    parent = store.decode_parent_id(store.parse_run_id(spec.run_id), kspec)
    try:
        pm = store.read_manifest(parent)
    except (store.StoreError, OSError, ValueError):
        pm = None
    if pm is None or pm.get("status") != "complete":
        raise LaunchError(
            f"{spec.run_id}: a {spec.contract_kind} training forks the decode pretraining "
            f"{parent}, which is {pm['status'] if pm else 'not in the store'}; its config "
            f"carries the sha256 of the {pre['file']} that {parent} records, so plan it in "
            f"a later tranche, once {parent} is complete")
    rec = store.recorded_checkpoint(pm, pre["file"])
    if rec is None:
        raise LaunchError(f"{spec.run_id}: the decode pretraining {parent} is complete but "
                          f"recorded no {pre['file']}")
    return parent, Path(os.path.realpath(rec[0])), rec[1], pre


def _decode_parent_config_problem(spec: RunSpec, cfg: Mapping, dp) -> str | None:
    """Whether the built config forks the file ``decode_parent`` found, by
    real path and sha256, as the store will require at plan_run (checked
    here so pm plan writes nothing when it would refuse)."""
    if dp is None:
        return None
    parent, path, sha, pre = dp
    got, got_sha = cfg.get(pre["config_key"]), cfg.get(pre["sha256_key"])
    if isinstance(got, str) and Path(os.path.realpath(got)) == path and got_sha == sha:
        return None
    return (f"{spec.run_id}: its config names {pre['config_key']} {got!r} with "
            f"{pre['sha256_key']} {got_sha!r}, not {path} with {sha}, the {pre['file']} "
            f"that {parent} recorded (fork it with --load_checkpoint {path})")


def _contract_problem(run_id: str, ckind: str | None, config: Mapping) -> str | None:
    """The contract check store.plan_run makes of a new run with a contract
    kind (the kind's stage, then ``contract.check``), made before pm plan
    writes anything: found only at plan_run, a refusal of a later run left
    the earlier ones planned, and a ContractError came out as a traceback
    (B7 round 15, gate G1)."""
    if ckind is None:
        return None
    rid = store.parse_run_id(run_id)
    stage = (contract.load()["kinds"].get(ckind) or {}).get("stage")
    want = {"training": "train", "protocol": "protocol"}.get(rid.shape)
    if stage != want:
        return f"{run_id}: contract kind {ckind!r} is not a {rid.shape} kind"
    try:
        contract.check(ckind, rid.arm, config, run_model=store.model_family(rid.model))
    except contract.ContractError as exc:
        return f"{run_id}: {exc}"
    return None


def _prepare(spec: RunSpec, code_dir, protocol_plans: Mapping) -> _Prepared:
    prof = check_profile(spec)
    m = store.read_manifest(spec.run_id) if store.manifest_path(spec.run_id).exists() else None
    if spec.shape == "training":
        dp = decode_parent(spec) if m is None else None
        cfg = build_training_config(spec.entry, fresh_argv(spec, prof), code_dir)
        bad = _decode_parent_config_problem(spec, cfg, dp) or (
            _contract_problem(spec.run_id, spec.contract_kind, cfg) if m is None else None)
        if bad:
            raise LaunchError(bad)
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
            # Both records' keys: a tranche that drops its env differs too.
            keys = [*rec, *(k for k in old if k not in rec)]
            diff = [f"{k} ({old.get(k)!r} -> {rec.get(k)!r})" for k in keys
                    if old.get(k) != rec.get(k)]
            if diff:
                raise LaunchError(f"{spec.run_id}: planned differently in {p}: {diff}")
        return _Prepared(spec, fields, m, rec, p if p.exists() else None)
    if not Path(spec.checkpoint).exists():
        raise LaunchError(f"{spec.run_id}: checkpoint {spec.checkpoint} does not exist "
                          "(plan a protocol run once its checkpoint is written)")
    fields = protocol_plans.get(spec.run_id)
    if isinstance(fields, LaunchError):
        raise fields
    if fields is None:
        raise LaunchError(f"{spec.run_id}: its driver planned nothing")
    chash = store.config_hash(fields["config"])
    if m is not None and m["config_hash"] != chash:
        raise LaunchError(f"{spec.run_id}: planned with config hash {m['config_hash'][:12]}, "
                          f"the driver now builds {chash[:12]}; a different config needs "
                          "a different run id")
    bad = (_contract_problem(spec.run_id, fields.get("contract_kind"), fields["config"])
           if m is None else None)
    if bad:
        raise LaunchError(bad)
    rec = queue_record(spec, chash)
    q, old = _read_queue_file(spec.run_id)
    if q is not None:
        diff = _queue_diff(old, rec)
        if diff:
            raise LaunchError(f"{spec.run_id}: queued differently in {q}: {diff}")
    return _Prepared(spec, fields, m, rec, q)


def plan(tranche_path: str | os.PathLike, *, code_dir: str | os.PathLike = REPO_ROOT,
         out: Callable[[str], None] = print) -> int:
    """``pm plan``: expand the tranche, check every run, then write what is
    missing. Nothing is written if any run is refused. Planning twice changes
    nothing; a planned run whose config or launch record changed is refused.

    One pm plan runs at a time (``queue/plan.lock``, held for the whole
    plan; LaunchError naming its holder otherwise). Two at once could both
    find no queue file for a run, and when a worker claimed the first one's
    file from todo/ before the second created its own, the queue held the
    run twice (B7 round 13). ``pm plan --rerun`` takes no lock: it holds the
    run's queue file under its private name instead (``rerun``).

    A held tranche (``refuse_held``) is refused before the lock, so nothing
    is written; the plan uses the text that check read."""
    t, text = load_tranche(tranche_path)
    refuse_held(tranche_path, t)
    lock_path = paths.queue_dir() / PLAN_LOCK
    lock = take_lock(lock_path, "pm plan")
    try:
        return _plan(tranche_path, t, text, code_dir=code_dir, out=out)
    finally:
        drop_lock(lock_path, lock)


def _plan(tranche_path: str | os.PathLike, t: dict, text: str, *,
          code_dir: str | os.PathLike, out: Callable[[str], None]) -> int:
    specs = expand(t)
    problems = []
    paper = sorted({s.kind for s in specs} - set(store.NONPAPER_KINDS))
    if paper:
        tree = tree_code(code_dir)
        if tree.get("dirty") or not tree.get("sha"):
            problems.append(
                f"{code_dir} " + ("has uncommitted changes to tracked files"
                                  if tree.get("dirty") else "is neither a git checkout nor a "
                                  "snapshot") + f"; {'/'.join(paper)} runs are planned only "
                "from committed code, since that code builds their configs")
    prepared = []
    if not problems:
        plans = build_protocol_fields([s for s in specs if s.shape == "protocol"
                                       and Path(s.checkpoint).exists()], code_dir)
        for spec in specs:
            try:
                prepared.append(_prepare(spec, code_dir, plans))
            except (LaunchError, store.StoreError, contract.ContractError) as exc:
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
            try:
                store.plan_run(s.run_id, s.kind, p.fields)
            except (store.StoreError, contract.ContractError, ValueError) as exc:
                # A check of plan_run's that _prepare does not make. The runs
                # above are planned already; say so rather than end in a
                # traceback.
                out(f"pm plan {t['tranche']}: refused {s.run_id} while writing, after "
                    f"{counts['planned']} runs were planned (listed above): {exc}")
                return 1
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
            q = p.existing_record
            stop = person_stop(s.run_id)
            if stop is not None and q.parent == done_dir():
                # A person stopped it (pm stop): pm launch --resume requeues it.
                out(f"left       {s.run_id}: {_stopped_note(s.run_id, stop)}")
            elif q.parent == done_dir() and not q.name.endswith(MOVING) and \
                    store.read_manifest(s.run_id)["status"] == "planned":
                # Planned and never run to an end (refused before it started,
                # e.g. while its parent could not be read): back to todo.
                try:
                    rec = _read_json(q)
                except FileNotFoundError:
                    rec = None
                if rec is not None:
                    rec.setdefault("history", []).append(
                        {"event": "requeued", "time": store.now_iso(),
                         "why": f"pm plan: planned, and its queue file was in done/ "
                                f"({rec.get('outcome')})"})
                    rec.pop("outcome", None)
                dest = todo_dir() / q.name
                if rec is not None and move_claim(q, rec, dest):
                    counts["queued"] += 1
                    out(f"requeued   {s.run_id}: planned, its queue file was in done/")
                elif dest.exists():
                    out(f"left       {s.run_id}: planned, and its queue file is in done/ "
                        f"({q}), but {dest} exists too, so requeuing it would queue the run "
                        "twice; both are left for a person to sort out")
                else:
                    out(f"left       {s.run_id}: its queue file {q} moved while pm plan "
                        "requeued it (a pm plan --rerun took it)")
            elif q.name.endswith(MOVING):
                out(f"left       {s.run_id}: its queue file is at {q}, its private name "
                    "while it moves (a worker or a pm plan --rerun moving it, or one that "
                    "stopped part way)")
            continue
        status = store.read_manifest(s.run_id)["status"]
        if status == "planned":
            dest = todo_dir() / _qfile(s.run_id)
            if _create_exclusive(dest, p.record):
                counts["queued"] += 1
                out(f"queued     {s.run_id}")
            else:
                # Another process created it after this plan found none (the
                # plan lock keeps out every pm plan that takes it).
                other = None
                with contextlib.suppress(OSError, ValueError):
                    other = _read_json(dest)
                diff = _queue_diff(other, p.record) if isinstance(other, dict) else None
                if diff:
                    out(f"left       {s.run_id}: another process queued it differently in "
                        f"{dest} while this pm plan ran: {diff}")
                else:
                    out(f"unchanged  {s.run_id}: another process queued it in {dest} while "
                        "this pm plan ran, with the same record")
        else:
            out(f"not queued {s.run_id}: its manifest is {status} and it has no queue "
                "file; a rerun goes through pm plan --rerun")
    name = t["tranche"]
    tdir = tranches_dir()
    tdir.mkdir(parents=True, exist_ok=True)
    ypath = tdir / f"{name}.yaml"
    if not ypath.exists() or ypath.read_text() != text:
        store.atomic_write_bytes(ypath, text.encode())
    # Path-independent: planning the same tranche from another copy of its
    # file changes nothing. "yaml" is the copy beside this record.
    rec = {"tranche": name, "runs": [s.run_id for s in specs], "yaml": ypath.name,
           "sha256": hashlib.sha256(text.encode()).hexdigest()}
    jpath = tdir / f"{name}.json"
    if not jpath.exists() or _read_json(jpath) != rec:
        _write_json(jpath, rec)
    out(f"pm plan {name}: {len(specs)} runs; {counts['planned']} planned, "
        f"{counts['unchanged']} already planned, {counts['queued']} queued")
    return 0


def replan_fields(m: Mapping) -> dict:
    """``store.plan_run``'s fields for planning a stopped run again from its
    manifest. No code: plan_run keeps the code the manifest recorded and
    would only compare a code given here with it, and a code recorded before
    B4/B5 round 9 has no ``dirty``, which plan_run refuses for a paper run."""
    fields = {k: m.get(k) for k in ("method", "parent_checkpoint", "testset_hash",
                                    "final", "note") if m.get(k) is not None}
    fields.update(config=m["config"], contract_kind=(m.get("contract") or {}).get("kind"),
                  stream=m["stream"])
    return fields


def _readers_lines(readers) -> str:
    return "\n".join(f"  - {r.get('run_id')} ({r.get('status')}, read {r.get('name')})"
                     for r in readers)


def rerun(run_id: str, reason: str, *, fresh: bool = False, beyond_limit: bool = False,
          supersede_dependents: bool = False, out: Callable[[str], None] = print) -> dict:
    """Plan a failed or killed run again, after an infrastructure failure,
    with its own config and code (``store.plan_run`` logs "planned again
    after <status> (<old reason>): <reason>" in its history; it refuses a
    run resubmitted RESUBMIT_LIMIT times already, runbook §9). A protocol
    run's queue file goes back to ``todo/``. A training planned again
    continues from its resume file when it has one (``run_link``); `pm
    resume` is the other way to continue a failed or killed training.

    ``fresh`` (`pm plan --rerun RUN --fresh`), for a training only: it starts
    over from update 0. ``store.plan_run(..., fresh=True)`` sets each
    save_dir's resume/ aside (renamed, never deleted) and logs why; a
    training already planned again is accepted too. Its next link starts
    fresh although ``ckpts/`` holds checkpoints (``fresh_start``).

    ``beyond_limit`` (`--beyond-limit`): a person's override past the
    runbook §9 limit of RESUBMIT_LIMIT resubmissions, which the store logs
    with who and when (B4/B5 round 10). Only `pm plan --rerun` passes it;
    the worker's own reruns of killed runs never do.

    A superseded protocol run (``store.superseded``: its parent retired the
    file it read) is planned again on the new attempt even when complete;
    the store sets its old files aside and does not count it toward the
    limit (B4/B5 round 11). A plan that retires checkpoints protocol runs
    read (a fresh plan, or a training planned again with no resume point)
    is refused with the list of those runs unless ``supersede_dependents``
    (`--supersede-dependents`), the person's acknowledgment.

    A run whose tranche is held (``run_hold``) is refused, with nothing
    changed, as pm plan and pm launch refuse the tranche (B7 round 19b)."""
    if not reason or not reason.strip():
        raise LaunchError("a rerun needs a reason (runbook §7.3: reruns are logged)")
    if not store.manifest_path(run_id).exists():
        raise LaunchError(f"{run_id} is not in the store; a rerun plans again a run that was "
                          "planned (pm plan its tranche to plan it)")
    m = store.read_manifest(run_id)
    # B7 round 19b item 4: a held tranche's run is not planned again, as pm
    # plan and pm launch refuse the tranche: a protocol run would go back to
    # todo/, where a worker launched before the hold claims it.
    h = run_hold(run_id)
    if h is not None:
        raise LaunchError(_held_message(run_tranche(run_id) or h.tranche, h))
    training = store.shape_of(m) == "training"
    if fresh and not training:
        raise LaunchError(f"{run_id} is a protocol run; --fresh starts a training over from "
                          "update 0, and a protocol run is planned again without it")
    sup = None if training else store.superseded(m)
    allowed = ("failed", "killed", "planned") if fresh else ("failed", "killed")
    if m["status"] not in allowed and not (sup is not None and m["status"] == "complete"):
        raise LaunchError(f"{run_id} is {m['status']}; only a failed or killed run is "
                          "planned again" + (", or a planned training started over"
                                             if fresh else "")
                          + ", or a superseded protocol run (its parent retired the file "
                            "it read)")
    q = None if training else find_queue_file(run_id)
    if not training and q is None:
        raise LaunchError(f"{run_id} has no queue file to return; nothing changed (pm plan "
                          "its tranche to queue it)")
    if q is not None and q.parent.parent == claimed_dir():
        raise LaunchError(f"{run_id}: worker job {q.parent.name} holds its queue file ({q}); "
                          "nothing changed. Rerun it once the worker has moved it on (`pm "
                          "worker --return-dead` returns a dead job's claims)")
    if q is not None and q.name.endswith(MOVING):
        raise LaunchError(f"{run_id}: its queue file is at {q}, the private name a pm plan "
                          "--rerun holds it under while it plans the run again: another one "
                          "runs now, or one stopped part way. Nothing changed. If no pm plan "
                          f"runs, rename it to {q.name[:-len(MOVING)]} and run this again")
    readers = (store.readers_of(run_id, pm=m) if training and supersede_dependents else [])
    held = None
    if q is not None:
        # Hold the queue file under its private name while the run is planned
        # again: no worker claims it and no pm plan queues the run meanwhile.
        # The rename succeeds for one process only.
        held = q.with_name(q.name + MOVING)
        try:
            os.rename(q, held)
        except FileNotFoundError:
            raise LaunchError(
                f"{run_id}: its queue file {q} moved while pm plan --rerun took it (a "
                "worker claimed it, or another pm plan moved it); nothing changed. "
                "Look where it is now and run this again if it still needs it") from None
    try:
        after = store.plan_run(run_id, m["kind"], replan_fields(m), reason=reason,
                               fresh=fresh, beyond_limit=beyond_limit,
                               supersede_dependents=supersede_dependents)
    except BaseException as exc:
        if held is not None and not _place(held, q):
            print(f"pm plan: {q} appeared while the rerun held the run's queue file; it is "
                  f"left at {held} for a person to sort out", file=sys.stderr, flush=True)
        if not isinstance(exc, store.DependentsExist):
            raise
        flags = " --fresh" if fresh else ""
        raise LaunchError(
            f"{run_id}: planning it again retires checkpoints that {len(exc.readers)} "
            f"protocol run(s) read:\n{_readers_lines(exc.readers)}\nRetiring them "
            "supersedes those runs: their results are left out, and each is planned again "
            "on the new attempt with `pm plan --rerun RUN --reason TEXT`. Nothing changed. "
            f"To go ahead: `pm plan --rerun {run_id}{flags} --supersede-dependents "
            "--reason TEXT`") from None
    # A person's rerun is their decision to go on (B7 round 16): its pm stop
    # is lifted once the store has planned it again, and before the queue
    # file is back in todo/, where a worker would send it to done/ as stopped.
    if lift_stop(run_id, f"pm plan --rerun: {reason.strip()}") is not None:
        out(f"lifted     {run_id}: its pm stop (pm plan --rerun)")
    if training:
        extra = {}
        if fresh:
            extra = {"fresh": True,
                     "set_aside": after["history"][-1].get("set_aside") or []}
        if beyond_limit:
            extra["beyond_limit"] = True
        if supersede_dependents:
            extra["superseded"] = [r["run_id"] for r in readers]
        chain_event(run_id, "rerun", reason=reason, was=m["status"],
                    was_reason=m.get("reason"), **extra)
    else:
        dest = todo_dir() / _qfile(run_id)
        try:
            rec = _read_json(held)
            rec["crashes"] = 0
            rec.setdefault("history", []).append(
                {"event": "rerun", "time": store.now_iso(), "reason": reason,
                 **({"beyond_limit": True} if beyond_limit else {}),
                 **({"superseded": sup["reason"]} if sup is not None else {})})
            rec.pop("outcome", None)
            _write_json(held, rec)
            placed = _place(held, dest)
        except FileNotFoundError:
            raise LaunchError(f"{run_id} is planned again, but its queue file {held} went "
                              "away while the rerun held it (no other process takes that "
                              f"name); it is now at {find_queue_file(run_id)}") from None
        if not placed:
            raise LaunchError(f"{run_id} is planned again, but {dest} appeared while the "
                              f"rerun held its queue file, so it is left at {held} for a "
                              "person to sort out (the queue must not hold the run twice)")
    past = ", beyond the resubmit limit" if beyond_limit else ""
    if sup is not None:
        past += f", on the new attempt of its parent (it was superseded: {sup['reason']})"
    if fresh:
        moved = after["history"][-1].get("set_aside") or []
        out(f"rerun      {run_id}: planned to start over from update 0{past} ({reason}); "
            + ("set aside " + ", ".join(f"{x['from']} -> {x['to']}" for x in moved)
               if moved else "no resume point to set aside"))
    else:
        out(f"rerun      {run_id}: planned again{past} ({reason})")
    if readers:
        out(f"superseded by this rerun ({len(readers)} protocol runs read its retired "
            f"checkpoints):\n{_readers_lines(readers)}")
    return store.read_manifest(run_id)


# ---------------------------------------------------------------------------
# pm plan --rerun RUN --recode: move a stranded training to this tree's code
# (B7 round 22)
# ---------------------------------------------------------------------------

# A run's code is recorded when its first link is submitted, and a chain
# finishes on the code it started with (_launch_training). A contract
# reinstall (store.reinstall_contract) re-stamps the runs, but the code they
# recorded still freezes the old contract (contract.py's CONTRACT_V1_SHA256),
# so pm.start's contract.check refuses every link that code would run: the
# run is stranded. A person's `pm plan --rerun RUN --recode` moves it to this
# tree's code, only when that old code can no longer start it and this tree
# plans it to the same config hash.
RECODE_STATUSES = ("planned", "failed", "killed")
CONTRACT_PY = "analysis/paper_memory/contract.py"
_FROZEN_RE = re.compile(r'^CONTRACT_V1_SHA256 = "([0-9a-f]{64})"\s*$', re.M)


def frozen_contract_of(code: Mapping, root: str | os.PathLike | None = None
                       ) -> tuple[str | None, str]:
    """The contract sha256 that code ``code`` freezes (its contract.py's
    CONTRACT_V1_SHA256) and where it was read: the snapshot the run
    recorded, else the snapshot of a batch record of that sha, each only if
    its GIT_COMMIT names that sha; else ``git show sha:<contract.py>`` in
    ``root`` (default REPO_ROOT, read at the call). (None, why) when none of
    them can be read."""
    sha = code.get("sha")
    if not sha:
        return None, "the run records no code"
    places = [code.get("snapshot")]
    d = batches_dir()
    if d.exists():
        for f in sorted(d.glob("*.json"), reverse=True):
            with contextlib.suppress(OSError, ValueError, KeyError, TypeError, AttributeError):
                b = _read_json(f)
                if b["code"].get("sha") == sha:
                    places.append(b["code"].get("snapshot"))
    tried = []
    for snap in dict.fromkeys(p for p in places if p):
        p = Path(snap)
        try:
            rec = json.loads((p / "GIT_COMMIT").read_text())
            if rec.get("sha") != sha:
                tried.append(f"{p} (its GIT_COMMIT names {rec.get('sha')})")
                continue
            m = _FROZEN_RE.search((p / CONTRACT_PY).read_text())
        except (OSError, ValueError, AttributeError) as exc:
            tried.append(f"{p} ({type(exc).__name__})")
            continue
        if m:
            return m.group(1), str(p / CONTRACT_PY)
        tried.append(f"{p / CONTRACT_PY} (no CONTRACT_V1_SHA256 line)")
    root = REPO_ROOT if root is None else root
    try:
        text = subprocess.run(["git", "-C", str(root), "show", f"{sha}:{CONTRACT_PY}"],
                              capture_output=True, text=True, check=True, timeout=60).stdout
    except (OSError, subprocess.SubprocessError):
        tried.append(f"git show {sha}:{CONTRACT_PY} in {root} (failed)")
    else:
        m = _FROZEN_RE.search(text)
        if m:
            return m.group(1), f"git show {sha}:{CONTRACT_PY}"
        tried.append(f"git show {sha}:{CONTRACT_PY} (no CONTRACT_V1_SHA256 line)")
    return None, "; ".join(tried) or "no snapshot or git copy of it"


def recode(run_id: str, reason: str, *, beyond_limit: bool = False,
           supersede_dependents: bool = False, out: Callable[[str], None] = print) -> dict:
    """``pm plan --rerun RUN --recode --reason TEXT``: move a stranded
    training to this tree's code (B7 round 22). Allowed for a planned,
    failed or killed training with no live link, whose recorded code
    freezes a contract other than the store's installed one (so that code
    can no longer start it), when this tree is clean, freezes the installed
    contract, the run is stamped with it, and this tree plans the run to the
    same config hash. Everything is checked before anything is written.

    A failed or killed run is first planned again (``rerun``, which lifts a
    pm stop and keeps the resume point). Then the manifest's code is cleared
    with a history entry at the run's status, ``code_moved``, naming both
    codes, both contracts, the config hash, the reason, who and when; and
    ``store.record_code`` writes this tree's sha (snapshot None: the next
    link's batch names its snapshot). pm launch from this commit then
    submits the next link from its own batch, which continues from the
    resume point when there is one."""
    if not reason or not reason.strip():
        raise LaunchError("--recode needs a reason (runbook §7.3: reruns are logged)")
    if not store.manifest_path(run_id).exists():
        raise LaunchError(f"{run_id} is not in the store")
    m = store.read_manifest(run_id)
    if store.shape_of(m) != "training":
        raise LaunchError(f"{run_id} is a protocol run; --recode moves a training only")
    if m["status"] not in RECODE_STATUSES:
        raise LaunchError(f"{run_id} is {m['status']}; --recode moves a planned, failed or "
                          "killed training only")
    h = run_hold(run_id)
    if h is not None:
        raise LaunchError(_held_message(run_tranche(run_id) or h.tranche, h))
    jobs = my_jobs()
    if jobs is None:
        raise LaunchError(f"{run_id}: squeue did not answer, so a live link cannot be ruled "
                          "out; nothing changed")
    live = live_named(jobs, link_name(run_id))
    if live:
        raise LaunchError(f"{run_id}: live job {', '.join(map(str, live))}; cancel it first "
                          "(pm stop), nothing changed")
    old = dict(m.get("code") or {})
    old_sha = old.get("sha")
    if not old_sha:
        raise LaunchError(f"{run_id} records no code yet; pm launch records this tree's code "
                          "when it submits")
    new = tree_code(REPO_ROOT)
    if not new.get("sha") or new.get("dirty") is not False:
        raise LaunchError(f"{REPO_ROOT} is not a clean tree at a known commit (sha "
                          f"{new.get('sha')}, dirty {new.get('dirty')}); commit first")
    if new["sha"] == old_sha:
        raise LaunchError(f"{run_id} already records this tree's code {old_sha}")
    inst_path = contract.installed_path()
    if not inst_path.exists():
        raise LaunchError(f"the store has no installed contract ({inst_path})")
    inst = contract.file_sha256(inst_path)
    if contract.CONTRACT_V1_SHA256 != inst:
        raise LaunchError(f"this tree freezes contract {contract.CONTRACT_V1_SHA256}, the "
                          f"store holds {inst}: this tree cannot start {run_id} either")
    stamped = (m.get("contract") or {}).get("sha256")
    if stamped != inst:
        raise LaunchError(f"{run_id} is stamped with contract {stamped}, the store holds "
                          f"{inst}; re-stamp it first (pm contract reinstall)")
    frozen, where = frozen_contract_of(old)
    if frozen is None:
        raise LaunchError(f"{run_id}: which contract its code {old_sha} freezes cannot be "
                          f"read ({where}), so whether that code can still start it is "
                          "unknown; nothing changed")
    if frozen == inst:
        raise LaunchError(f"{run_id}: its code {old_sha} freezes contract {inst}, the "
                          f"store's ({where}), so that code can still start it; a chain "
                          "finishes on the code it started with")
    spec = spec_from_record(read_training_spec(run_id))
    cfg = build_training_config(spec.entry, fresh_argv(spec, check_profile(spec)), REPO_ROOT)
    chash = store.config_hash(cfg)
    if chash != m["config_hash"]:
        changed = store.config_changes(m["config"], cfg, m.get("derived"))
        raise LaunchError(f"{run_id}: this tree plans it to config hash {chash}, not "
                          f"{m['config_hash']} (changed: {changed or 'none outside the hash'}"
                          "); a different config needs a different run id")
    if m["status"] in ("failed", "killed"):
        rerun(run_id, reason, beyond_limit=beyond_limit,
              supersede_dependents=supersede_dependents, out=out)
    m = store.read_manifest(run_id)
    if m["status"] != "planned" or (m.get("code") or {}).get("sha") != old_sha:
        raise LaunchError(f"{run_id} changed while it was moved (now {m['status']}, code "
                          f"{(m.get('code') or {}).get('sha')}); nothing recoded")
    t, who = store.now_iso(), store._who()
    to = {"sha": new["sha"], "snapshot": None, "branch": new.get("branch"), "dirty": False}
    m["code"] = {k: None for k in CODE_KEYS}
    m["history"].append({
        "status": m["status"], "time": t, "job": None, "env_steps": None,
        "reason": (f"code moved from {old_sha} to {new['sha']} by {who} (pm plan --rerun "
                   f"--recode): that code freezes contract {frozen}, the store holds {inst}, "
                   f"so it can no longer start the run; this tree freezes {inst} and plans "
                   f"it to the same config hash {chash}: {reason.strip()}"),
        "code_moved": {"from": old, "to": to, "by": who, "time": t, "reason": reason.strip(),
                       "old_contract": frozen, "old_contract_read_from": where,
                       "installed_contract": inst, "config_hash": chash}})
    store.write_into_run(run_id, store.MANIFEST, lambda p: store.atomic_write_json(p, m))
    try:
        store.record_code(run_id, to)
    except BaseException:
        m["code"] = old
        m["history"].pop()
        store.write_into_run(run_id, store.MANIFEST, lambda p: store.atomic_write_json(p, m))
        raise
    out(f"recoded    {run_id}: code {old_sha[:12]} -> {new['sha'][:12]} (its code froze "
        f"contract {frozen[:12]}, the store holds {inst[:12]}; config hash {chash[:12]} "
        f"unchanged); its next link: pm launch {spec.tranche} from commit {new['sha'][:12]}")
    return store.read_manifest(run_id)


def fresh_start(m: Mapping) -> dict | None:
    """Whether the store has set planned training ``m`` up to start over from
    update 0, so a link may start fresh into a ``ckpts/`` that holds files
    and no resume file: a set-aside since its last start (``pm plan --rerun
    --fresh``), or its recorded checkpoints all retired (a re-plan with no
    resume point retires them, B4/B5 round 10). Returns {kind, time,
    reason} saying which (kind ``set_aside`` or ``retired``), or None. The
    launcher defers to the store here; otherwise a fresh start into such a
    ``ckpts/`` is refused (a requeued link must never train over its own
    directory, runbook §8.3). Since B4/B5 round 11 the store renames retired
    files aside, so only files it never recorded can be left there. After a
    set-aside the link never continues (``store.FreshStartRequired``): a
    resume file still in place means the set-aside stopped part way
    (``unfinished_set_aside``)."""
    if m.get("status") != "planned" or store.shape_of(m) != "training":
        return None
    for e in reversed(m.get("history") or []):
        if e.get("status") == "running":
            break
        if "set_aside" in e:
            return {"kind": "set_aside", "time": e.get("time"), "reason": e.get("reason")}
    retired = m.get("retired_checkpoints") or []
    if retired and not m.get("checkpoints"):
        last = retired[-1]
        return {"kind": "retired", "time": last.get("retired"),
                "reason": f"its recorded checkpoints are retired ({last.get('why')})"}
    return None


def unfinished_set_aside(run_id: str, m: Mapping) -> str | None:
    """Why training ``run_id`` can start neither way, or None: a set-aside
    for a fresh start has no start after it, so the store refuses a
    continuation (FreshStartRequired), and its resume file is still in
    place, so the store refuses a fresh start too (ResumeRequired). Running
    the fresh plan again finishes the set-aside."""
    fr = fresh_start(m)
    if fr is None or fr["kind"] != "set_aside" or not resume_path(run_id).exists():
        return None
    return (f"it was set aside for a fresh start at {fr['time']} ({fr['reason']}), but its "
            f"resume file {resume_path(run_id)} is still in place (the set-aside stopped "
            "part way), so it neither continues nor starts fresh; finish the set-aside "
            f"with `pm plan --rerun {run_id} --fresh --reason TEXT`")


# A protocol run's parent training in these states cannot be read (B6's
# resolve_parent reads a running or complete training, @final a complete one).
PARENT_WAITS = ("planned", "failed", "killed")
RUN_STATES = ("planned", "running", "complete", "failed", "killed")


def parent_training(run_id: str, m: Mapping | None = None,
                    rec: Mapping | None = None) -> str | None:
    """The training protocol run ``run_id`` reads: its manifest's ``parent``
    (the store resolves it for a paper run), else the training its queue
    record's ``--pretraining`` names, else the run id's own training."""
    if m is not None and isinstance(m.get("parent"), str):
        return m["parent"]
    args = list((rec or {}).get("args") or [])
    if "--pretraining" in args[:-1]:
        return str(args[args.index("--pretraining") + 1]).split("@")[0]
    with contextlib.suppress(store.StoreError, ValueError):
        return store.parse_run_id(run_id).training_id
    return None


def _read_path(m: Mapping | None, rec: Mapping | None) -> Path | None:
    """The checkpoint a protocol run reads: its manifest's
    ``parent_checkpoint``, else its queue record's ``--checkpoint``, symlinks
    resolved as the store resolves them."""
    ck = (m or {}).get("parent_checkpoint")
    if not isinstance(ck, str) or not ck:
        args = [str(a) for a in (rec or {}).get("args") or []]
        ck = args[args.index("--checkpoint") + 1] if "--checkpoint" in args[:-1] else None
    return Path(os.path.realpath(ck)) if ck else None


def _read_name(m: Mapping | None, rec: Mapping | None) -> str | None:
    """The file name of the checkpoint a protocol run reads (``_read_path``)."""
    p = _read_path(m, rec)
    return p.name if p else None


# sha256 of the checkpoints parent_wait compares with their parent's record,
# keyed on (path, inode, size, mtime): a worker checks its queue every loop,
# and a checkpoint is hashed again only when it changes.
_SHA_CACHE: dict[tuple, str] = {}


def _file_sha(p: Path) -> str | None:
    """``p``'s sha256 (cached on its identity), or None if it is not a file."""
    try:
        st = p.stat()
        key = (str(p), st.st_ino, st.st_size, st.st_mtime_ns)
        if key not in _SHA_CACHE:
            _SHA_CACHE[key] = store.file_sha256(p)
        return _SHA_CACHE[key]
    except OSError:
        return None


def parent_wait(run_id: str, m: Mapping | None = None,
                rec: Mapping | None = None) -> str | None:
    """Why protocol run ``run_id`` cannot start yet because of its parent
    training, or None (``parent_wait_class``'s text)."""
    w = parent_wait_class(run_id, m, rec)
    return None if w is None else w[1]


def parent_wait_class(run_id: str, m: Mapping | None = None,
                      rec: Mapping | None = None) -> tuple[str, str] | None:
    """(class, why) when protocol run ``run_id`` cannot start yet because of
    its parent training, or None. A parent in the store that is planned,
    failed or killed (or running, for @final) cannot be read until it runs
    again or completes, and a parent that retired the file the run reads and
    has not recorded it again (B4/B5 round 11: plan_run and the move to
    running refuse the run) has to write it first. So does a running parent
    whose file now differs from the sha256 it recorded: a continuation
    writing a step-target file in place records it only after the write
    (store ``record_checkpoint``), and in that window plan_run refuses the
    run and its start ends failed with cause parent_changed (B7 round 15).
    If the parent's job is gone (``_writer_alive``), it wrote the file and
    died before recording it: the run still waits, and the reason says so,
    since only the parent's continuation records the file (B7 round 16).
    A parent a person stopped (``person_stop``) is named as such, since
    nothing continues it but a person, and the reason gives the command
    with its tranche (``resume_cmd``, B7 round 17 items 1 and 5). Such a run
    waits in ``todo/``: it is not started, not moved to ``done/`` and not
    counted for workers. A parent the store does not have is the driver's
    to judge, and a stopped or complete parent whose file differs from its
    record is a person's. The class (WAIT_CLASSES) groups pm launch's wait
    lines."""
    tid = parent_training(run_id, m, rec)
    if not tid:
        return None
    try:
        pm = store.read_manifest(tid)
        st = pm["status"]
    except (store.StoreError, OSError, ValueError, KeyError):
        return None
    label = None
    with contextlib.suppress(store.StoreError, ValueError):
        label = store.parse_run_id(run_id).checkpoint
    pstop = person_stop(tid)
    stopped = ("" if pstop is None else
               f": {stop_reason(pstop)}. Nothing continues the parent but a person "
               f"({resume_cmd(tid)})")
    if st in PARENT_WAITS:
        return ("parent_stopped" if pstop else "parent_status",
                f"its parent training {tid} is {st}{stopped}")
    if label == "final" and st != "complete":
        return ("parent_stopped" if pstop else "parent_final",
                f"it reads @final and its parent training {tid} is {st}{stopped}")
    path = _read_path(m, rec)
    name = path.name if path else None
    rec_ck = store.recorded_checkpoint(pm, name) if name else None
    if name and rec_ck is None:
        gone = [e for e in pm.get("retired_checkpoints") or [] if e.get("name") == name]
        if gone:
            return ("parent_stopped" if pstop else "parent_retired",
                    f"its parent training {tid} retired {name} at {gone[-1].get('retired')} "
                    f"({str(gone[-1].get('why'))[:200]}) and has not recorded it again"
                    f"{stopped}")
    if rec_ck is not None and st == "running":
        sha = _file_sha(path)
        if sha is not None and sha != rec_ck[1]:
            differs = (f"{name} has sha256 {sha[:12]}, not the {str(rec_ck[1])[:12]} it "
                       "recorded")
            alive, who = _writer_alive(_heartbeat(tid))
            if alive:
                return ("parent_stopped" if pstop else "parent_writing",
                        f"its parent training {tid} is running and {differs}: it is "
                        f"writing the file again and records it after the write{stopped}")
            # B7 round 16 (round 15 review): the parent's link died between
            # the write and the record. The run still waits: the store
            # refuses it on that file (plan_run, and the start ends failed
            # with cause parent_changed), and the parent's continuation
            # writes and records the file again, after which it starts by
            # itself. Only a person or the watchdog continues the parent; a
            # person alone once a person stopped it.
            then = (f"{stopped}, which writes and records the file again" if pstop else
                    f". It waits for the parent's continuation ({resume_cmd(tid)}, or the "
                    "watchdog's resubmit), which writes and records the file again")
            return ("parent_dead",
                    f"its parent training {tid} is running in the store, but {who}, and "
                    f"{differs}: it wrote the file without recording it{then}")
    return None


def _writer_alive(hb: Mapping) -> tuple[bool, str]:
    """(whether the process a run's heartbeat names may still be writing it,
    what the answer rests on). A Slurm job id: the job's squeue state, as
    ``Worker._runnable`` reads it (``holding``: a job squeue cannot report
    on counts as alive). No job (a run outside Slurm): a heartbeat younger
    than three of its intervals."""
    if not hb:
        return False, "it has no heartbeat"
    job = str(hb.get("job") or "")
    if is_job_id(job):
        state = job_states([job]).get(job)
        if holding(state):
            return True, f"its job {job} is {state}"
        return False, f"its job {job} is gone"
    with contextlib.suppress(TypeError, ValueError):
        every = float(hb.get("every_s") or 60.0)
        age = time.time() - float(hb.get("unix") or 0.0)
        if age < 3 * every:
            return True, f"its heartbeat names no job and is {age:.0f} s old"
        return False, (f"its heartbeat names no job and is {age:.0f} s old (over three of its "
                       f"{every:.0f} s intervals)")
    return False, "its heartbeat names no job and has no time"


# The end causes (store.END_CAUSES) of a parent-side race: the parent retired
# the file the run read (ParentRetired), or wrote it again after the run
# loaded it (protocol.ParentChanged). Neither is the run's own failure.
PARENT_CAUSES = ("parent_retired", "parent_changed")


def parent_end(m: Mapping | None) -> str | None:
    """The cause (``store.end_cause``), when protocol run ``m`` ended failed
    because of its parent: it retired the file the run read
    (``parent_retired``) or wrote it again after the load
    (``parent_changed``). Both are infrastructure ends, which a worker plans
    again once the parent records the file again, not code errors. None
    otherwise, a manifest from before store round 13 included."""
    if m is None or m.get("status") != "failed":
        return None
    cause = store.end_cause(m)
    return cause if cause in PARENT_CAUSES else None


def queue_hold(run_id: str, m: Mapping | None = None) -> str | None:
    """Why the queue leaves a run alone (in ``todo/``, never started or moved
    by a worker), or None: a manifest status the launcher does not know, or
    a superseded run (``store.superseded``: its parent retired the file it
    read) that has a result or failed for its own reasons: a complete run, or
    a failed one that is not a ``parent_end``. Only a person plans
    those again (`pm plan --rerun RUN --reason TEXT`). A superseded run with
    no result, killed or ended by its parent (``parent_end``), goes on by itself: it waits
    while its parent records no such file (``parent_wait``), then a worker
    plans it again (the acknowledgment was given at the retirement,
    ``--supersede-dependents``; coordinator, B7 round 12)."""
    if m is None:
        return None
    if m.get("status") not in RUN_STATES:
        return f"its manifest is {m.get('status')!r}, which the launcher leaves alone"
    if store.shape_of(m) != "protocol" or parent_end(m):
        return None
    if m.get("status") not in ("complete", "failed"):
        return None
    sup = store.superseded(m)
    if sup is not None:
        return (f"it is superseded ({sup['reason'][:300]}); `pm plan --rerun {run_id} "
                "--reason TEXT` plans it again on the new attempt")
    return None


def _fresh_route(run_id: str) -> str:
    return (f"`pm plan --rerun {run_id} --fresh --reason TEXT` starts it over from update "
            "0 (the store sets the resume point aside and retires the old checkpoints)")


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
# job_states' answer for a job squeue could not report on: treated as holding.
UNKNOWN_STATE = "UNKNOWN"
_JOB_ID_RE = re.compile(r"^\d+$")


def is_job_id(name: str) -> bool:
    """A Slurm job id (digits). Claim directories may also carry staging or
    local names, which are never sent to squeue."""
    return bool(_JOB_ID_RE.match(str(name)))


def slurm_run(cmd: list[str], input: str | None = None,
              timeout: float = 120) -> subprocess.CompletedProcess:
    """Every call to sbatch, squeue and scontrol goes through here, so tests
    replace this one function."""
    return subprocess.run(cmd, input=input, capture_output=True, text=True, timeout=timeout)


def _live_ids_named(name: str | None) -> set[str] | None:
    jobs = my_jobs()
    if jobs is None or name is None:
        return None
    return set(live_named(jobs, name))


# The jobs sbatch returned during the running pm launch (None outside one),
# which its quota error names (B7 round 21).
_SUBMITTED: list[str] | None = None


def _submitted(job: str) -> str:
    if _SUBMITTED is not None:
        _SUBMITTED.append(job)
    return job


def sbatch(args: Sequence[str], script: str, *, tries: int = 5,
           sleep: Callable[[float], None] = time.sleep) -> str:
    """Submit ``script`` (on stdin) and return the job id. Retries only the
    controller's transient errors and client timeouts; any other refusal
    raises at once. Slurm may have taken a job although the client saw an
    error, so before each retry squeue is asked for a new live job of the
    same name; if there is one, that is the job (the lowest id, if more)."""
    cls_paths.logs_dir(ensure=True)        # Slurm cannot start a job whose --output dir is missing
    name = next((a.split("=", 1)[1] for a in args if a.startswith("--job-name=")), None)
    before = _live_ids_named(name)
    last = ""
    for i in range(tries):
        try:
            r = slurm_run(["sbatch", "--parsable", *args], input=script)
        except subprocess.TimeoutExpired as exc:
            last = f"timed out: {exc}"
        else:
            if r.returncode == 0 and r.stdout.strip():
                return _submitted(r.stdout.strip().split(";")[0].strip())
            last = (r.stderr or r.stdout).strip()
            if not any(t in last for t in _TRANSIENT):
                raise LaunchError(f"sbatch refused: {last}")
        sleep(min(60.0, 5.0 * 2 ** i))
        now = _live_ids_named(name)
        if before is not None and now is not None and now - before:
            job = min(now - before, key=int)
            print(f"pm sbatch: the submission of {name} reported '{last}', but squeue "
                  f"lists a new job {job} of that name; taking it, not submitting again",
                  file=sys.stderr, flush=True)
            return _submitted(job)
        if before is None:
            print(f"pm sbatch: squeue did not answer before {name} was submitted, so a job "
                  "Slurm took despite the error cannot be told apart; retrying (a duplicate "
                  "link stops at run_link's tie-break)", file=sys.stderr, flush=True)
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


def _squeue_ids(ids: Sequence[str]) -> subprocess.CompletedProcess | None:
    try:
        return slurm_run(["squeue", "-h", "-j", ",".join(ids), "-o", "%i|%T"])
    except (OSError, subprocess.SubprocessError):
        return None


def job_states(job_ids: Sequence[str]) -> dict[str, str]:
    """{job id: state} for the numeric job ids given: squeue's state, or
    UNKNOWN_STATE when squeue could not report on that job (which callers
    treat as holding). A job missing from the answer has ended.

    Real squeue (Slurm 26.05) exits 1 for one unknown numeric id ("Invalid
    job id specified"), exits 0 with no line for several unknown ids, and
    exits 1 printing nothing for a list with any non-numeric id. So only
    numeric ids are sent, and an error from a query of several ids is never
    read as "all ended": each id is asked again on its own."""
    ids = [str(j) for j in job_ids if is_job_id(str(j))]
    if not ids:
        return {}
    r = _squeue_ids(ids)
    if r is not None and r.returncode == 0:
        out = {}
        for line in r.stdout.splitlines():
            parts = line.strip().split("|")
            if len(parts) == 2 and parts[0] in ids:
                out[parts[0]] = parts[1]
        return out
    if len(ids) == 1:
        gone = r is not None and "Invalid job id specified" in (r.stderr or "")
        return {} if gone else {ids[0]: UNKNOWN_STATE}
    out = {}
    for j in ids:
        out.update(job_states([j]))
    return out


def holding(state: str | None) -> bool:
    """Whether a job in ``state`` may still be running what it claimed."""
    return state in HOLDING_STATES or state == UNKNOWN_STATE


def live_named(jobs: list[tuple[str, str, str]], name: str) -> list[str]:
    return [j for j, n, s in jobs if n == name and s in LIVE_STATES]


def limit_seconds(txt: str) -> float | None:
    """squeue's time limit (``%l``: ``M:SS``, ``H:MM:SS`` or ``D-HH:MM:SS``)
    in seconds; None for UNLIMITED, NOT_SET or anything else."""
    txt = txt.strip()
    days = 0
    if "-" in txt:
        d, txt = txt.split("-", 1)
        if not d.isdigit():
            return None
        days = int(d)
    parts = txt.split(":")
    if not 2 <= len(parts) <= 3 or not all(p.isdigit() for p in parts):
        return None
    s = 0
    for p in parts:
        s = s * 60 + int(p)
    return float(days * 86400 + s)


def job_end_time(job: str | None = None, timeout: float = 120) -> float | None:
    """When Slurm's time limit ends this job, as a Unix time: its StartTime
    plus its TimeLimit as squeue gives them now (``%S|%l``), else
    SLURM_JOB_END_TIME; None outside Slurm. ``timeout``: squeue's, in
    seconds (SIGTERM_SQUEUE_TIMEOUT_S after a SIGTERM).

    Not squeue's EndTime (``%e``): a plain scancel sets EndTime to the cancel
    time before its SIGTERM arrives (Jack's job 29764863_0: 5 h limit,
    started 06:33:15, cancelled, End 06:34:19), so a cancelled link would
    look like one at its limit. A scancel changes neither StartTime nor
    TimeLimit; ``scontrol update TimeLimit`` changes the limit, so a limit
    shortened during a link still counts (B7 round 13)."""
    job = job or os.environ.get("SLURM_JOB_ID")
    if job:
        with contextlib.suppress(OSError, subprocess.SubprocessError, ValueError):
            r = slurm_run(["squeue", "-h", "-j", str(job), "-o", "%S|%l"], timeout=timeout)
            start, _, limit = r.stdout.strip().partition("|")
            secs = limit_seconds(limit)
            if r.returncode == 0 and start[:1].isdigit() and secs is not None:
                return time.mktime(time.strptime(start, "%Y-%m-%dT%H:%M:%S")) + secs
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
# slack of the window is shortened too, so a wait up to the 90th percentile
# (and 8 min beyond) does not push it into the window, where Slurm would hold
# it until 21:00.
START_SLACK = timedelta(minutes=45)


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
    ``--begin`` at the window's end, as is a job submitted during the window
    (its last START_SLACK included).
    """
    now = _now() if now is None else now
    w0, w1 = window
    start = begin if begin is not None and begin > now else now
    if w0 <= start < w1:
        return Fit(time_min, w1, "held")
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


# Where scripts/snapshot_code.sh puts a snapshot unless CLS_CODE_ROOT names
# another directory (the script's ``dest`` line; a test checks that the two
# agree).
SNAPSHOT_ROOT = cls_paths.DEFAULT_RUNS_ROOT / "code"

# The pool export that holds the store and the snapshots, and its per-user
# file quota: on 2026-12-10 every new file was refused (EDQUOT, errno 122)
# from 08:14 to 14:28 UTC with `df -i` showing 1,100,091 files used. NFS does
# not report the quota itself, so it is a constant, checked against the
# export's used count (``files_used``). pm launch warns when fewer than
# QUOTA_WARN_FREE files are left under it (B7 round 21).
QUOTA_EXPORT = cls_paths.DEFAULT_RUNS_ROOT.parent
QUOTA_FILES = 1_100_000
QUOTA_WARN_FREE = 50_000
QUOTA_TEXT = "Disk quota exceeded"            # strerror(EDQUOT), as mkdir and tar print it


def code_root() -> Path:
    """The directory snapshot_code.sh writes snapshots into, as it reads it."""
    return Path(os.environ.get("CLS_CODE_ROOT") or SNAPSHOT_ROOT)


def _on_export(p: str | os.PathLike) -> bool:
    p = Path(os.path.abspath(p))
    return p == QUOTA_EXPORT or QUOTA_EXPORT in p.parents


def _quota_line(what: str, where: Any, done: str) -> str:
    """One line for a write the file system refused with EDQUOT."""
    pool = (f" On the pool ({QUOTA_EXPORT}) the limit is about {QUOTA_FILES:,} files "
            f"(QUOTA_FILES); `df -i {QUOTA_EXPORT}` shows the count in use."
            if _on_export(str(where)) else "")
    return (f"{what}: disk quota exceeded (EDQUOT, errno 122) writing {where}; the store is "
            f"{paths.root()}.{pool} {done} Free files, then run pm launch again")


def quota_error(exc: BaseException, what: str,
                submitted: Sequence[str] = ()) -> LaunchError | None:
    """The one-line LaunchError for an OSError with errno EDQUOT (B7 round
    21), naming the file it could not write, the quota, the store, and the
    jobs ``submitted`` before it; None for any other exception."""
    if not isinstance(exc, OSError) or exc.errno != errno.EDQUOT:
        return None
    ids = [str(j) for j in submitted]
    if not ids:
        done = "Nothing was submitted."
    else:
        done = (f"Submitted before it: job{'s' if len(ids) > 1 else ''} {', '.join(ids)}; "
                "its batch record and chain may not list "
                f"{'them' if len(ids) > 1 else 'it'} (squeue --me shows them).")
    return LaunchError(_quota_line(what, exc.filename or "a file", done))


def files_used(path: str | os.PathLike) -> int | None:
    """Files in use on the file system that holds ``path``: `df -i`'s used
    count (statvfs f_files - f_ffree), or None when it reports none."""
    try:
        st = os.statvfs(path)
    except OSError:
        return None
    return st.f_files - st.f_ffree if st.f_files else None


def quota_warning() -> str | None:
    """The warning pm launch prints when the store or the code root is on
    QUOTA_EXPORT and fewer than QUOTA_WARN_FREE files are left under
    QUOTA_FILES; else None (B7 round 21)."""
    if not (_on_export(paths.root()) or _on_export(code_root())):
        return None
    used = files_used(QUOTA_EXPORT)
    if used is None or QUOTA_FILES - used >= QUOTA_WARN_FREE:
        return None
    return (f"warning: {QUOTA_EXPORT} holds {used:,} files, {max(QUOTA_FILES - used, 0):,} "
            f"short of the pool's per-user quota of about {QUOTA_FILES:,} (QUOTA_FILES; this "
            f"warning starts at {QUOTA_WARN_FREE:,} left, QUOTA_WARN_FREE). At the quota every "
            "new file is refused: a new snapshot (about 1,200 files), the batch record, and "
            "every run's writes")


# A snapshot pm launch made (``_launch``): pm-<tranche>-<sha7>-<stamp>.
LAUNCH_SNAPSHOT_RE = re.compile(r"^pm-.+-([0-9a-f]{7})-(\d{8}-\d{6})$")


def _git_blob_id(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def _bytecode_of(rel: PurePosixPath, have: Any) -> bool:
    """Whether ``rel`` is a bytecode cache Python writes beside a module it
    imports, ``<dir>/__pycache__/<module>.cpython-<tag>.pyc``, of a
    ``<dir>/<module>.py`` in ``have`` (the commit's paths)."""
    parts = rel.name.split(".")
    if rel.parent.name != "__pycache__" or rel.suffix != ".pyc" or len(parts) < 3 or \
            not parts[1].startswith("cpython-"):
        return False
    return (rel.parent.parent / f"{parts[0]}.py").as_posix() in have


def snapshot_problem(dest: Path, sha: str, root: str | os.PathLike = REPO_ROOT) -> str | None:
    """Why ``dest`` cannot serve as the snapshot of commit ``sha``, or None
    when it can (B7 round 21). It can when its GIT_COMMIT records ``sha``
    with dirty false and its files are exactly ``git archive sha``'s: every
    path of the commit is there with the commit's content (its git blob id),
    its executable bit and, for a symlink, its target; and nothing else is,
    file or directory, but GIT_COMMIT and the bytecode caches Python writes
    beside a module it imports (``__pycache__/<module>.cpython-*.pyc`` of a
    ``<module>.py`` in the commit), which every snapshot a job has run from
    holds. Reads every file once (about 1,200 files, 40 MB)."""
    try:
        rec = json.loads((dest / "GIT_COMMIT").read_text())
    except (OSError, ValueError) as exc:
        return f"its GIT_COMMIT cannot be read ({type(exc).__name__}), so it may be part-made"
    if not isinstance(rec, dict) or rec.get("sha") != sha or rec.get("dirty") is not False:
        return f"its GIT_COMMIT records {rec!r}, not {sha} with dirty false"
    try:
        listing = subprocess.run(["git", "-C", str(root), "ls-tree", "-r", "-z", "--full-tree",
                                  sha], capture_output=True, check=True, timeout=120).stdout
    except (OSError, subprocess.SubprocessError) as exc:
        return f"git cannot list commit {sha} in {root} ({type(exc).__name__})"
    want: dict[str, tuple[str, str]] = {}
    for item in listing.split(b"\0"):
        if item:
            meta, rel = item.split(b"\t", 1)
            mode, kind, blob = meta.decode().split()
            if kind != "blob":
                return f"the commit holds a {kind} at {os.fsdecode(rel)}, which git archive skips"
            want[os.fsdecode(rel)] = (mode, blob)
    want_dirs = {"."} | {q.as_posix() for r in want for q in PurePosixPath(r).parents}
    seen = set()
    for dirpath, dirs, files in os.walk(dest):
        d = Path(dirpath)
        for x in dirs:
            rel = (d / x).relative_to(dest)
            if not (d / x).is_symlink() and rel.as_posix() not in want_dirs and not (
                    x == "__pycache__" and rel.parent.as_posix() in want_dirs):
                return f"it holds the directory {rel.as_posix()}, which the commit does not"
        for name in files + [x for x in dirs if (d / x).is_symlink()]:
            p = d / name
            rel = p.relative_to(dest).as_posix()
            if rel == "GIT_COMMIT":
                continue
            if rel not in want:
                if not p.is_symlink() and _bytecode_of(PurePosixPath(rel), want):
                    continue
                return f"it holds {rel}, which the commit does not"
            seen.add(rel)
            mode, blob = want[rel]
            if mode == "120000":
                if not p.is_symlink() or _git_blob_id(os.fsencode(os.readlink(p))) != blob:
                    return f"{rel} is not the commit's symlink"
            elif p.is_symlink() or not p.is_file():
                return f"{rel} is not a plain file"
            elif _git_blob_id(p.read_bytes()) != blob:
                return f"{rel} differs from the commit"
            elif bool(p.stat().st_mode & 0o100) != (mode == "100755"):
                return f"{rel}'s executable bit differs from the commit"
    missing = sorted(set(want) - seen)
    if missing:
        return (f"it lacks {missing[0]}"
                + (f" and {len(missing) - 1} more of the commit's files" if len(missing) > 1
                   else ""))
    return None


def reusable_snapshot(sha: str, root: str | os.PathLike = REPO_ROOT
                      ) -> tuple[Path | None, list[str]]:
    """The newest snapshot pm launch made of commit ``sha`` that can serve
    again (B7 round 21): in ``code_root()``, named as ``_launch`` names one
    (LAUNCH_SNAPSHOT_RE, with ``sha``'s first 7 digits), a directory of its
    own there (not a symlink, so not one moved away and linked back), and
    passing ``snapshot_problem``. Returns it, or None, with why each newer
    one was passed over."""
    croot = code_root()
    try:
        names = os.listdir(croot)
    except OSError:
        return None, []
    found = sorted(((m.group(2), n) for n in names
                    if (m := LAUNCH_SNAPSHOT_RE.match(n)) and m.group(1) == sha[:7]),
                   reverse=True)
    passed: list[str] = []
    for _stamp, n in found:
        p = croot / n
        why = ("it is a symlink" if p.is_symlink() else None if p.is_dir()
               else "it is not a directory")
        why = why or snapshot_problem(p, sha, root)
        if why is None:
            return p, passed
        passed.append(f"{n}: {why}")
    return None, passed


def snapshot(tag: str, root: str | os.PathLike = REPO_ROOT) -> dict:
    """``scripts/snapshot_code.sh <tag>``: a frozen copy of HEAD that records
    its commit. The script refuses a dirty tree and an existing tag. When it
    fails after it made the directory (the copy stops part-way, as at the
    pool's file quota), no batch names that part-made copy, and it is
    removed, so it holds no files; a quota failure is one line (B7 round
    21)."""
    dest = code_root() / tag
    existed = dest.exists() or dest.is_symlink()
    r = subprocess.run([str(Path(root) / "scripts" / "snapshot_code.sh"), tag],
                       cwd=str(root), capture_output=True, text=True, timeout=900)
    if r.returncode != 0:
        err = (r.stderr or r.stdout).strip()
        removed = ""
        if not existed and dest.is_dir() and not dest.is_symlink():
            shutil.rmtree(dest, ignore_errors=True)
            removed = (f"; its part-made copy {dest} was removed" if not dest.exists()
                       else f"; its part-made copy {dest} could not all be removed")
        if QUOTA_TEXT in err:
            raise LaunchError(_quota_line(f"snapshot_code.sh {tag}", dest,
                                          f"Nothing was submitted{removed}."))
        raise LaunchError(f"snapshot_code.sh {tag} refused: {err}{removed}")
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


CODE_KEYS = ("sha", "snapshot", "branch", "dirty")   # what store.record_code writes


def unrecord_code(run_id: str, code: Mapping, previous: Mapping | None) -> None:
    """Undo ``store.record_code`` when the driver it was recorded for never
    started (its Popen failed), so the run is not pinned to code it never
    ran: the manifest's code goes back to ``previous`` (plan_run's empty
    code), written with the four keys record_code writes (CODE_KEYS). The
    store has no call for this (B4/B5 rounds 8 and 9), so the launcher writes
    the field with the store's atomic writer. Only a run still planned,
    failed or killed, with that sha, is changed."""
    m = store.read_manifest(run_id)
    if (m.get("code") or {}).get("sha") == code.get("sha") and \
            m["status"] in ("planned", "failed", "killed"):
        m["code"] = {k: (previous or {}).get(k) for k in CODE_KEYS}
        _write_json(store.manifest_path(run_id), m)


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
    with open(p, "ab") as f:
        # A torn last line (a node died mid-append) must not swallow this one.
        if f.tell() > 0:
            with open(p, "rb") as r:
                r.seek(-1, os.SEEK_END)
                if r.read(1) != b"\n":
                    f.write(b"\n")
        f.write((json.dumps(rec, sort_keys=True) + "\n").encode())
        f.flush()
        os.fsync(f.fileno())
    return rec


def chain_events(run_id: str) -> list[dict]:
    """The run's chain record. A torn line (a node crash mid-append, or two
    nodes appending over NFS) is skipped and reported on stderr; it never
    stops a chain or pm launch."""
    p = chain_path(run_id)
    if not p.exists():
        return []
    out = []
    for n, line in enumerate(p.read_bytes().decode("utf-8", "replace").splitlines(), 1):
        if not line.strip():
            continue
        try:
            e = json.loads(line)
        except ValueError:
            e = None
        if not isinstance(e, dict) or "event" not in e:
            print(f"pm chain: skipping torn line {n} of {p}: {line[:120]!r}",
                  file=sys.stderr, flush=True)
            continue
        out.append(e)
    return out


def links_run(run_id: str) -> int:
    """How many links started the trainer, less those the store refused to
    start (RunBusy, outcome ``busy``); the next link is this plus 1."""
    ev = chain_events(run_id)
    return (sum(1 for e in ev if e["event"] == "trainer_start")
            - sum(1 for e in ev if e["event"] == "link_end" and e.get("outcome") == "busy"))


def retired_refusal(run_id: str, n_history: int) -> int | None:
    """The refusal number (1 to RETIRED_RENAME_REFUSALS) of a RetiredFileBusy
    the store logged after the first ``n_history`` history entries (a
    ``retired_rename_refused`` entry), or None: that RunBusy was another
    one. The trainer prints the same line for every RunBusy, so the store's
    entry tells them apart."""
    with contextlib.suppress(store.StoreError, OSError, ValueError):
        for e in reversed(store.read_manifest(run_id)["history"][n_history:]):
            if e.get("retired_rename_refused"):
                return int(e["retired_rename_refused"])
    return None


# sacct states of a link job that ended before its link started (no
# link_start in the chain after its submit): a person's scancel of a pending
# link, or a node that failed or did not boot. Each goes to a person, never
# to an automatic resubmit (B7 round 17 item 11; B8's delta review).
UNSTARTED_ENDS = {
    "CANCELLED": "a scancel before it started, which reads as a person's decision",
    "NODE_FAIL": "its node failed before the link started, which a person looks at",
    "BOOT_FAIL": "its node did not boot, which a person looks at",
}


def sacct_state(job: str) -> str | None:
    """The job's state as sacct reports it (its first word: "CANCELLED by
    123" reads CANCELLED), or None when sacct cannot say."""
    try:
        r = slurm_run(["sacct", "-j", str(job), "-X", "-n", "-P", "-o", "State"])
    except (OSError, subprocess.SubprocessError):
        return None
    if r.returncode != 0:
        return None
    for line in (r.stdout or "").splitlines():
        if line.strip():
            return line.split()[0].strip()
    return None


LINK_STARTED = ("link_start", "trainer_start", "link_end")


def last_link_unstarted(run_id: str) -> str | None:
    """The job of the chain's last ``submitted`` event when no event of that
    job in LINK_STARTED (``link_start``, ``trainer_start``, ``link_end``)
    comes after it, whatever else does (a ``finish_requested``, a
    ``scancel``, a ``stopped``); None when that link started or the chain
    has no submit. A ``trainer_start`` counts on its own, so a link whose
    ``link_start`` line was torn (a node died mid-append; ``chain_events``
    skips the line) still reads as started (B7 round 19 item 8). It calls no
    Slurm command: whether the job is still pending or ended is sacct's
    answer (``unstarted_link``). This is the one rule for "the chain's last
    link never started": the launcher's ``unstarted_link`` and the watchdog
    both use it (B7 round 18 S2; B8 round 6)."""
    ev = chain_events(run_id)
    sub = next((i for i in range(len(ev) - 1, -1, -1) if ev[i]["event"] == "submitted"), None)
    if sub is None or not ev[sub].get("job"):
        return None
    job = str(ev[sub]["job"])
    if any(e["event"] in LINK_STARTED and str(e.get("job")) == job for e in ev[sub + 1:]):
        return None
    return job


def last_submitted_job(run_id: str) -> str | None:
    """The job of the chain's last ``submitted`` event, or None."""
    for e in reversed(chain_events(run_id)):
        if e["event"] == "submitted":
            return str(e["job"]) if e.get("job") else None
    return None


def unstarted_link(run_id: str) -> tuple[str, str] | None:
    """(job, sacct state) when the chain's last link never started
    (``last_link_unstarted``) and sacct says it ended as one of
    UNSTARTED_ENDS. None otherwise: it started, there is no submit, or sacct
    says anything else (still pending, say) or cannot answer."""
    job = last_link_unstarted(run_id)
    if job is None:
        return None
    state = sacct_state(job)
    return (job, state) if state in UNSTARTED_ENDS else None


def submit_link(run_id: str, batch: Mapping, link: int, *, reason: str,
                after: str | None = None, dry_run: bool = False,
                out: Callable[[str], None] = print, resume: bool = False,
                own_cancel: str | None = None) -> str | None:
    """Submit link ``link`` of a training under its batch's snapshot and
    profile, fitted around the maintenance window. ``after``: the job that
    submits it (the previous link), which it starts after (afterany).
    Refuses a run a person stopped (``person_stop``), whoever submits it: a
    link's chain, pm launch, or the watchdog's resubmit. Refuses too, unless
    ``resume`` (a person's ``pm launch --resume``), a chain whose last
    submitted link ended before it started (``unstarted_link``: cancelled,
    or a node that failed or did not boot), so the watchdog cannot retry it
    forever (B7 round 17 item 11). A link's own successor (``after``) is not
    checked: its link started. ``own_cancel``: a job the caller cancelled
    itself (the watchdog's scancel of a link that hung before its
    link_start). When the unstarted link is exactly that job, the link is
    submitted, and its ``submitted`` event records ``own_cancel`` with
    sacct's state; any other unstarted job still refuses (B7 round 18 S1).
    When the refusal did not need it (sacct failed or timed out, so
    ``unstarted_link`` says nothing), the event still records it, with state
    None, so a reader can tell the submit followed the caller's own cancel
    (B7 round 19 item 1), but only when it is the chain's last submitted
    link; another job goes in ``own_cancel_ignored``, with that last link,
    and never in ``own_cancel`` (B7 round 20 item 6)."""
    stop = None if dry_run else person_stop(run_id)
    if stop is not None:
        raise LaunchError(f"{run_id}: {_stopped_note(run_id, stop)}")
    gone = None if (after or resume) else unstarted_link(run_id)
    passed = None
    if gone is not None and own_cancel is not None and gone[0] == str(own_cancel):
        gone, passed = None, gone
    last = None if own_cancel is None or passed else last_submitted_job(run_id)
    if gone is not None:
        raise LaunchError(
            f"{run_id}: its last link, job {gone[0]}, ended {gone[1]} before it started (no "
            f"link_start in its chain): {UNSTARTED_ENDS[gone[1]]}. Nothing is submitted: "
            f"{resume_cmd(run_id)} continues the chain, `pm stop {run_id} --reason TEXT` "
            "records the stop")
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
    # B7 round 19 item 1: the event names the caller's own cancel whenever
    # one is passed. State None: the unstarted-link check (B7 round 17 item
    # 11, ``unstarted_link`` above) did not need it (sacct failed or timed
    # out, the link started, or --resume or a chain submits).
    # Round 20 item 6: a job that is not the chain's last link is no cancel
    # of this chain's link to resubmit (the round 19 review saw own_cancel
    # 5001 recorded with last link 5002).
    own = ignored = None
    if passed:
        own = {"job": passed[0], "state": passed[1]}
    elif own_cancel is not None and last == str(own_cancel):
        own = {"job": str(own_cancel), "state": None}
    elif own_cancel is not None:
        ignored = {"job": str(own_cancel), "last_link": last}
    chain_event(run_id, "submitted", job=job, link=link, batch=batch["batch"],
                reason=reason, time_min=fit.time_min, window=fit.action,
                begin=None if fit.begin is None else fit.begin.isoformat(), sbatch=args,
                **({"own_cancel": own} if own else {}),
                **({"own_cancel_ignored": ignored} if ignored else {}))
    out(f"submitted  {link_name(run_id)} job {job} (link {link}; {reason}; window "
        f"{fit.describe()})")
    return job


def resume_mark(run_id: str, m: Mapping | None = None) -> dict | None:
    """The `pm resume` mark (``store.mark_resume``) that answers a failed or
    killed training's last failure, or None. The launcher never continues a
    failed or killed training without one; the trainer's TrainingHook.start
    checks the mark again and consumes it. Read here only to decide whether
    to submit or start a link: a mark for an earlier failure answers nothing.
    Which failure a mark answers is the store's judgement
    (``store.resume_mark_answers``), not the last history entry: the note
    entries (``store.NOTE_ENTRIES``: a start refused with RetiredFileBusy, a
    contract re-stamp) leave the failure the mark answers in place."""
    m = store.read_manifest(run_id) if m is None else m
    if m["status"] not in ("failed", "killed"):
        return None
    try:
        mark = _read_json(paths.run_dir(run_id) / store.RESUME_MARK)
    except (OSError, ValueError):
        return None
    answers = store.resume_mark_answers(m)
    return mark if isinstance(mark, dict) and mark.get("answers") == answers else None


def _not_resumed(run_id: str, m: Mapping) -> str:
    return (f"the run is {m['status']} ({str(m.get('reason'))[:200]}); the launcher never "
            "continues a failed or killed training by itself: `pm resume "
            f"{run_id} --reason TEXT` records that decision (the watchdog writes it for a "
            "cause it classifies as transient), or pm plan --rerun plans it again")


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
    before the hook started); the watchdog reads those. ``run_link`` turns
    an unclear end into ``time_limit`` (which also submits the next link)
    when Slurm ended the link at its time limit after the resume point
    advanced, and records ``busy`` when the store refused the start. A busy
    end submits the next link only when the refusal was RetiredFileBusy.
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


@dataclass
class _TrainerEnd:
    rc: int
    link_done: bool
    training_done: bool
    busy: bool                 # the store refused the start (RunBusy)
    sigterm: bool              # this link got SIGTERM (Slurm's time limit, scancel)


# The line train_navigate (and the fake trainer) print when the store refuses
# their start with RunBusy; the manifest is left as it is.
BUSY_LINE = "pm: not starting, and the run's manifest is left as it is"
BUSY = "busy"
# A SIGTERM this close to the end of the job's time limit (``job_end_time``)
# is Slurm's time limit; a scancel's SIGTERM comes before it. Slurm ends a job
# at or after its limit, never before: B7's smokes saw its SIGTERM 1 s (job
# 31549430) and 16 s (job 31555738) after StartTime + TimeLimit. 30 s covers
# clock skew and %S's 1 s steps (coordinator, B7 round 14).
TIME_LIMIT_SLACK_S = 30.0
# squeue's timeout when a link reads its job's time limit after a SIGTERM:
# Slurm sends SIGKILL KillWait (30 s here) after the SIGTERM, and the link
# must still write its end and submit the next link (B7 round 15).
SIGTERM_SQUEUE_TIMEOUT_S = 10.0


def _run_trainer(cmd: list[str], cwd: Path,
                 trainer_env: Mapping[str, str] | None = None) -> _TrainerEnd:
    """Run the trainer, copying its output to ours line by line and watching
    for LINK_DONE, TRAINING_DONE and the store's RunBusy refusal. SIGTERM is
    passed on to it, and noted. ``trainer_env``: the training's ``env``,
    which alone sets the TRAINER_ENV names: a value inherited from the shell
    that submitted the job is dropped first (B7 round 16)."""
    env = _without_trainer_env(dict(os.environ, PYTHONUNBUFFERED="1"))
    env.update(trainer_env or {})
    proc = subprocess.Popen(cmd, cwd=str(cwd), env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, errors="replace", bufsize=1)
    term = []

    def forward(signum, frame):
        term.append(time.time())
        with contextlib.suppress(OSError):
            proc.send_signal(signum)

    old = signal.signal(signal.SIGTERM, forward)
    saw_link = saw_done = busy = False
    try:
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            saw_link = saw_link or line.startswith("LINK_DONE")
            saw_done = saw_done or line.startswith("TRAINING_DONE")
            busy = busy or line.startswith(BUSY_LINE)
        rc = proc.wait()
    finally:
        signal.signal(signal.SIGTERM, old)
    return _TrainerEnd(rc, saw_link, saw_done, busy, bool(term))


def _without_trainer_env(env: dict[str, str]) -> dict[str, str]:
    """``env`` without the TRAINER_ENV names. sbatch exports the submitting
    shell's environment to the job, so a value set there would otherwise
    reach a run whose record sets none (B7 round 16)."""
    for k in TRAINER_ENV:
        env.pop(k, None)
    return env


def _env_words(env: Mapping[str, str]) -> str:
    """``NAME=value `` for each variable, as a shell line would set them."""
    return "".join(f"{k}={shlex.quote(v)} " for k, v in sorted(env.items()))


def resume_identity(run_id: str) -> dict | None:
    """The resume file as it stands (inode, size, mtime in ns), or None if
    there is none. The trainer replaces it atomically (a new file renamed
    over the old), so a changed identity means the resume point advanced. Its
    update is not read: that needs torch.load of the whole checkpoint."""
    with contextlib.suppress(OSError):
        st = resume_path(run_id).stat()
        return {"ino": st.st_ino, "size": st.st_size, "mtime_ns": st.st_mtime_ns}
    return None


def _describe_resume(ident: Mapping | None) -> str:
    if not ident:
        return "no resume file"
    t = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(ident["mtime_ns"] / 1e9))
    return f"a resume file written at {t}"


def run_link(run_id: str, batch_id: str, *, out: Callable[[str], None] = print) -> int:
    """``pm worker --link``: one link of a training, inside its Slurm job.

    Refuses to start a complete run, a failed or killed run without a `pm
    resume` mark that answers its last failure (``resume_mark``) and a resume
    file, a run another live job holds, and a fresh start into a ``ckpts/``
    that already has checkpoints. Whether the trainer continues is decided
    here, at the link's start, from the files: ``--continue_from`` whenever
    the resume file exists. So every start of a link job, a Slurm requeue of
    the same batch script included, continues a run that has one, and the
    store's ResumeRequired (a fresh start of a run that already ran and has
    a resume point) is never met. At the end it classifies the link and
    submits the next link after LINK_DONE, after Slurm's time limit once the
    resume point advanced, and after a start the store refused with
    RetiredFileBusy; never after anything else.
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
                gpu=_gpu_name(), batch=batch_id, code=batch["code"].get("sha"))
    m = store.read_manifest(run_id)
    if m["status"] == "complete":
        # A stop recorded after the run's last update is moot (round 17 item 7).
        moot_stop(run_id, f"it was complete when link {link} (job {job}) started")
        chain_event(run_id, "link_end", job=job, link=link, outcome="training_done",
                    rc=0, note="already complete; nothing run")
        out(f"{run_id} is complete (TRAINING_DONE); nothing to run")
        return 0
    stop = person_stop(run_id)
    if stop is not None:
        # A person stopped it (pm stop) after this link was submitted.
        note = _stopped_note(run_id, stop)
        chain_event(run_id, "link_end", job=job, link=link, outcome=STOPPED, rc=3, note=note)
        out(f"{run_id}: {note}; this link does not start")
        return 3
    mark = None
    if m["status"] in ("failed", "killed"):
        mark = resume_mark(run_id, m)
        why = (_not_resumed(run_id, m) if mark is None else None if resume_path(run_id).exists()
               else f"the run is {m['status']} and has a resume mark, but no resume file "
                    f"{resume_path(run_id)}; {_fresh_route(run_id)}")
        if why:
            chain_event(run_id, "link_end", job=job, link=link, outcome="refused", rc=3,
                        note=why)
            out(f"{run_id}: {why}")
            return 3
    half = unfinished_set_aside(run_id, m)
    if half:
        chain_event(run_id, "link_end", job=job, link=link, outcome="refused", rc=4,
                    note=half)
        out(f"{run_id}: {half}")
        return 4
    ran = (m.get("code") or {}).get("sha")
    if ran and ran != batch["code"].get("sha"):
        chain_event(run_id, "link_end", job=job, link=link, outcome="refused", rc=5,
                    note=f"the run ran code {ran}; this link's batch is "
                         f"{batch['code'].get('sha')}")
        out(f"{run_id} ran code {ran}; this link's batch {batch_id} is "
            f"{batch['code'].get('sha')}, so it does not start")
        return 5
    holders = link_holders(run_id, job, my_jobs())
    if holders:
        chain_event(run_id, "link_end", job=job, link=link, outcome="refused", rc=3,
                    note=f"live jobs {holders} hold this run")
        out(f"{run_id}: live jobs {holders} hold this run; this link does not start")
        return 3
    if not ran:
        try:
            store.record_code(run_id, batch["code"])
        except store.StoreError as exc:
            chain_event(run_id, "link_end", job=job, link=link, outcome="refused", rc=5,
                        note=str(exc))
            out(f"{run_id}: {exc}")
            return 5
    d = paths.run_dir(run_id)
    old_log = None
    with contextlib.suppress(OSError):
        old_log = os.readlink(d / "log")
    with contextlib.suppress(OSError):
        store.link_log(d, slurm_log(job))
    extra = {} if mark is None else {"resume_mark": {k: mark.get(k) for k in
                                                     ("by", "time", "reason")}}
    end = job_end_time()
    extra["job_end"] = end
    extra["resume_at_start"] = resume_identity(run_id)
    if resume_path(run_id).exists():
        argv, mode = continue_argv(run_id, prof, link), "continue"
    else:
        ck = checkpoint_files(run_id)
        fr = fresh_start(m)
        if ck and fr is None:
            chain_event(run_id, "link_end", job=job, link=link, outcome="refused", rc=4,
                        note=f"fresh start refused: ckpts has {len(ck)} checkpoints and "
                             f"no resume file; {_fresh_route(run_id)}")
            out(f"{run_id}: refusing a fresh start into {d / 'ckpts'}, which holds "
                f"{[str(p.relative_to(d)) for p in ck[:5]]} but no resume file; "
                f"{_fresh_route(run_id)}")
            return 4
        if fr is not None:
            extra["fresh_start"] = fr
        argv, mode = fresh_argv(spec_from_record(spec), prof, link), "fresh"
    cmd = [sys.executable, "-m", spec["entry"], *argv]
    trainer_env = dict(spec.get("env") or {})
    if trainer_env:
        extra["env"] = trainer_env
    chain_event(run_id, "trainer_start", job=job, link=link, mode=mode, argv=cmd[1:],
                **extra)
    out(f"pm link {link} of {run_id} ({mode}): {_env_words(trainer_env)}"
        f"{' '.join(shlex.quote(c) for c in cmd[2:])}")
    n_history = len(store.read_manifest(run_id)["history"])
    t = _run_trainer(cmd, REPO_ROOT, trainer_env)
    rc, saw_link, saw_done = t.rc, t.link_done, t.training_done
    if t.busy:
        # The store refused the start (RunBusy). This link ran nothing: its
        # log link goes back, and links_run does not count its trainer_start.
        with contextlib.suppress(OSError):
            if old_log is not None:
                store.link_log(d, old_log)
            else:
                (d / "log").unlink()
        refusal = retired_refusal(run_id, n_history)
        if refusal is None:
            # Another job may hold the run: a person or the watchdog decides.
            chain_event(run_id, "link_end", job=job, link=link, outcome=BUSY, rc=rc,
                        note="the store refused the start (RunBusy); nothing ran")
            out(f"pm link {link} of {run_id}: the store refused the start (RunBusy); "
                "nothing ran, and the log link is back")
            return rc
        # RetiredFileBusy: the start could not rename a retired checkpoint
        # aside. The next link tries again; the store fails the run at the
        # start after RETIRED_RENAME_REFUSALS refusals in a row, which ends
        # the chain as a code error.
        note = (f"the store refused the start (RetiredFileBusy, refusal {refusal} of "
                f"{store.RETIRED_RENAME_REFUSALS} in a row before a start fails the run): it "
                "could not rename a retired checkpoint aside; nothing ran, and the next "
                "link tries again")
        chain_event(run_id, "link_end", job=job, link=link, outcome=BUSY, rc=rc,
                    retired_rename_refused=refusal, note=note)
        out(f"pm link {link} of {run_id}: {note}")
        # Always the next link: the store logs refusals 1 to
        # RETIRED_RENAME_REFUSALS only, and the start after them fails the run
        # (RetiredRenameFailed) with no entry, which ends the chain there.
        submit_link(run_id, batch, link,
                    reason=f"a retired checkpoint could not be renamed aside (refusal "
                           f"{refusal} of {store.RETIRED_RENAME_REFUSALS})",
                    after=os.environ.get("SLURM_JOB_ID"), out=out)
        return rc
    m = store.read_manifest(run_id)
    outcome = classify_link_end(rc, saw_link, saw_done, m["status"],
                                _heartbeat(run_id).get("state"), resume_path(run_id).exists())
    note = None
    if outcome == "unclear" and m["status"] == "running" and t.sigterm:
        # Where the job's time limit ends now (StartTime + TimeLimit: a
        # limit changed since the link started counts, a scancel does not
        # move it); the one read at the start if squeue cannot say, within
        # SIGTERM_SQUEUE_TIMEOUT_S, well inside Slurm's KillWait.
        end = job_end_time(timeout=SIGTERM_SQUEUE_TIMEOUT_S) or end
    if outcome == "unclear" and m["status"] == "running" and t.sigterm \
            and end is not None and time.time() >= end - TIME_LIMIT_SLACK_S:
        now_id = resume_identity(run_id)
        if now_id is not None and now_id != extra["resume_at_start"]:
            outcome = "time_limit"
            note = ("Slurm ended the link at its time limit, after the resume point "
                    f"advanced ({_describe_resume(extra['resume_at_start'])} at the link's "
                    f"start, {_describe_resume(now_id)} now); the chain goes on, and this "
                    "is not a failure")
        else:
            note = ("Slurm ended the link at its time limit and the resume point did not "
                    "advance during the link; a person or the watchdog decides")
    wait = {}
    stop = person_stop(run_id)
    fin = m.get("finish") if m["status"] == "complete" else None
    if stop is not None and outcome == "training_done":
        # The run completed before the stop reached it: it reads complete,
        # and the stop is moot (B7 round 17 item 7).
        moot_stop(run_id, f"link {link} (job {job}) ended it complete")
        note = f"completed although a person stopped it ({stop_reason(stop)}); the stop is moot"
    elif stop is not None:
        # pm stop cancelled this link (or was recorded while it ran): a
        # person's decision, which never chains (B7 round 16). The run ends
        # killed with the stop's reason if the trainer left it running, and
        # a signal end the trainer recorded for the stop's SIGTERM reads
        # stopped (B7 round 17 item 10).
        outcome, note = STOPPED, _stopped_note(run_id, stop)
        err = end_stopped(run_id, stop, sent=t.sigterm, job=job)
        if err:
            note += f"; {err}"
        m = store.read_manifest(run_id)
    elif outcome == "unclear" and m["status"] == "running" and t.sigterm and note is None:
        # A SIGTERM before the job's time limit with no pm stop record: a
        # person's scancel (the training partitions do not preempt), or a
        # node's stop. Nothing chains; it waits for a person (B7 round 16).
        wait = {"wait_for": "person"}
        note = ("the link got SIGTERM before its time limit and no pm stop was recorded "
                f"(a scancel without pm stop); it waits for a person: {resume_cmd(run_id)} "
                f"continues it, `pm stop {run_id} --reason TEXT` records the stop")
    if fin is not None:
        # A person's finish (pm finish), never a stop: outcome training_done
        # with the finish (B7 round 17 item 9).
        fnote = (f"ended on a person's finish (pm finish, {fin.get('who')} at "
                 f"{fin.get('time')}): {fin.get('reason')}")
        note = fnote if note is None else f"{fnote}; {note}"
    chain_event(run_id, "link_end", job=job, link=link, outcome=outcome, rc=rc,
                status=m["status"], link_done_line=saw_link, training_done_line=saw_done,
                **({"sigterm": True, "job_end": end} if t.sigterm else {}),
                **({"finish": {k: fin.get(k) for k in ("who", "time", "reason")}}
                   if fin is not None else {}),
                **({"note": note} if note else {}), **wait)
    out(f"pm link {link} of {run_id}: exit {rc}, {outcome}" + (f" ({note})" if note else ""))
    if outcome in ("link_done", "time_limit"):
        submit_link(run_id, batch, link + 1,
                    reason="LINK_DONE" if outcome == "link_done" else
                    "time limit, the resume point advanced",
                    after=os.environ.get("SLURM_JOB_ID"), out=out)
    return rc


def link_holders(run_id: str, job: str, jobs) -> list[str]:
    """The other live jobs of this training that may hold it, so this link
    must not start. A job whose link has ended (its link_end is in the chain)
    holds nothing, even while squeue still lists it: the previous link
    submits this one and is still finishing when this one starts. Of two
    links that have not started the trainer (a retried sbatch Slurm took
    twice), the lower job id proceeds; a job that started the trainer and
    has not ended holds the run whatever its id."""
    if jobs is None:
        return []
    events = chain_events(run_id)
    ended = {str(e.get("job")) for e in events if e["event"] == "link_end"}
    training = {str(e.get("job")) for e in events if e["event"] == "trainer_start"} - ended
    out = []
    for j in live_named(jobs, link_name(run_id)):
        if j == job or j in ended:
            continue
        if j in training or not (is_job_id(j) and is_job_id(job)) or int(j) < int(job):
            out.append(j)
    return out


def _gpu_name() -> str | None:
    """The GPU model this job got (nvidia-smi's first line), for the chain."""
    with contextlib.suppress(OSError, subprocess.SubprocessError, IndexError):
        r = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=30)
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout.strip().splitlines()[0].strip()
    return None


def spec_from_record(rec: Mapping) -> RunSpec:
    p = store.parse_run_id(rec["run_id"])
    return RunSpec(run_id=rec["run_id"], kind=p.kind, shape="training",
                   tranche=rec["tranche"], profile=rec["profile"], entry=rec["entry"],
                   args=tuple(rec["args"]), contract_kind=rec.get("contract_kind"),
                   method=rec.get("method"), note=rec.get("note"),
                   env=tuple(sorted((rec.get("env") or {}).items())))


# ---------------------------------------------------------------------------
# pm stop: a person's decision to stop a run (B7 round 16)
# ---------------------------------------------------------------------------

# The chain's link_end outcome and the queue file's outcome of a run a person
# stopped with pm stop.
STOPPED = "stopped"
# Seconds pm stop waits for the links it cancelled to leave squeue before it
# marks the run killed itself (Slurm's KillWait is 30 s here).
STOP_WAIT_S = 90.0


def stop_path(run_id: str) -> Path:
    return stops_dir() / _qfile(run_id)


def person_stop(run_id: str) -> dict | None:
    """The record of a person's decision to stop run ``run_id`` (``pm stop``),
    or None. While it exists nothing the launcher does continues the run: a
    link refuses to start and does not chain at its end, submit_link
    refuses, pm launch skips it unless ``--resume`` names it, and a worker
    stops its driver and sends the queue file to done/. The watchdog reads it
    as a decision, never as a failure to resubmit."""
    with contextlib.suppress(OSError, ValueError):
        rec = _read_json(stop_path(run_id))
        if isinstance(rec, dict):
            return rec
    return None


def stop_reason(stop: Mapping) -> str:
    """The reason a stopped run's end records."""
    return (f"stopped by a person (pm stop, {stop.get('by')} at {stop.get('time')}): "
            f"{stop.get('reason')}")


def stop_cause() -> str:
    """The end cause a stop records: ``stopped`` once the store has it
    (requested of B4/B5, B7 round 16), else ``signal``, the cause of a
    scancel's end. The stop record says it was a person's decision either
    way."""
    return STOPPED if STOPPED in store.END_CAUSES else "signal"


def run_tranche(run_id: str) -> str | None:
    """The tranche run ``run_id`` belongs to: its training record's, else
    its queue file's; None when neither can be read."""
    with contextlib.suppress(LaunchError, OSError, ValueError, KeyError, TypeError):
        return str(read_training_spec(run_id)["tranche"])
    f = find_queue_file(run_id)
    if f is not None:
        with contextlib.suppress(OSError, ValueError, KeyError, TypeError):
            return str(_read_json(f)["tranche"])
    return None


def resume_cmd(run_id: str) -> str:
    """The command a person runs to continue run ``run_id``: `pm launch
    TRANCHE --resume RUN`, with the run's tranche (``run_tranche``), or the
    word TRANCHE when no record names it (B7 round 17 item 5: pm launch
    takes the tranche first)."""
    return f"`pm launch {run_tranche(run_id) or 'TRANCHE'} --resume {run_id}`"


def _stopped_note(run_id: str, stop: Mapping) -> str:
    return f"{stop_reason(stop)}; {resume_cmd(run_id)} lifts the stop"


def lift_stop(run_id: str, why: str, *, moot: bool = False) -> dict | None:
    """Lift a person's stop: the record moves to ``stops/lifted/`` with who
    lifted it, when and why, and the chain of a training notes it. ``moot``:
    the run completed anyway, so the stop no longer applies (``moot_stop``);
    the lifted record and the chain event say so. Returns the record, or
    None if there was none or another reader lifted it first. The record
    moves by one rename, so of two readers that both read it (a worker and
    pm launch meeting the same moot stop), one moves it and the other finds
    it already gone and writes nothing (B7 round 18 N5).

    The rename lifts the stop; who lifted it, when and why are written into
    the moved file after it. If that write fails, the stop stays lifted, the
    chain of a training still gets its ``stop_lifted`` event (B8's watchdog
    reads the chain, not the file), with ``metadata_missing`` naming the
    error, the returned record carries the same key, and stderr says the
    file lacks them (B7 round 19 item 2). An OSError before the rename
    leaves the stop in place; one from the chain append after it propagates
    (``moot_stop`` says the stop is lifted).

    The moved file's name is unique (``lifted_name``), so two lifts of one
    run keep both records (B7 round 20 item 4). Whether a FileNotFoundError
    from the rename means another reader lifted the stop first is read from
    the files afterwards: on the store's NFS a retried rename can report it
    after the first attempt went through, and then the moved file is at our
    own name, so the lift goes on (B7 round 20 item 7)."""
    stop = person_stop(run_id)
    if stop is None:
        return None
    lifted = dict(stop, lifted={"by": store._who(), "time": store.now_iso(), "why": why,
                                **({"moot": True} if moot else {})})
    src, dest = stop_path(run_id), stops_dir() / "lifted" / lifted_name(run_id)
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.rename(src, dest)
    except FileNotFoundError:
        if not dest.exists():
            if src.exists():
                raise                                        # the move did not happen
            return None                                      # already lifted
    missing = None
    try:
        _write_json(dest, lifted)
    except OSError as exc:
        missing = f"{type(exc).__name__}: {exc}"
        lifted["lifted"]["metadata_missing"] = missing
        print(f"pm: lifted the pm stop of {run_id} (moved to {dest}), but could not write "
              f"who lifted it, when and why into that file ({missing}); "
              + ("the chain's stop_lifted event records them" if stop.get("shape") ==
                 "training" else "nothing else records them"), file=sys.stderr, flush=True)
    if stop.get("shape") == "training":
        chain_event(run_id, "stop_lifted", by=lifted["lifted"]["by"], why=why,
                    stopped_by=stop.get("by"), stopped_at=stop.get("time"),
                    **({"moot": True} if moot else {}),
                    **({"metadata_missing": missing} if missing else {}))
    return lifted


def lifted_name(run_id: str) -> str:
    """A lifted stop's file name in ``stops/lifted/``: the run id, the local
    time to the microsecond and 16 random hex digits, so no two lifts share
    it, whoever lifts and however close together (B7 round 20 item 4;
    before, the name had one-second resolution and a second lift within
    that second replaced the first record)."""
    return f"{run_id}.{_now().strftime('%Y%m%d-%H%M%S-%f')}.{secrets.token_hex(8)}.json"


def moot_stop(run_id: str, how: str) -> dict | None:
    """Run ``run_id`` completed although a person stopped it: its last update
    or its driver finished before the stop reached it. The run reads
    complete, and its stop record is lifted as moot (B7 round 17 item 7), so
    no reader (pm launch, the watchdog) finds a stop on a complete run.
    Returns the lifted record, or None: there was none, another reader
    lifted it first (``lift_stop``; nothing printed), or it could not be
    moved (printed on stderr: a worker or link goes on, and the next reader
    of the complete run tries again). A lift whose metadata write failed
    returns the record with ``metadata_missing`` (``lift_stop`` prints it).
    An OSError after the move (the chain append) is printed as a lift that
    the chain does not record, never as "could not lift" (B7 round 19 item
    2)."""
    try:
        return lift_stop(run_id, f"the run completed anyway ({how}), so the stop is moot",
                         moot=True)
    except OSError as exc:
        err = f"{type(exc).__name__}: {exc}"
        if stop_path(run_id).exists():
            print(f"pm queue: could not lift the moot stop of complete run {run_id}: {err}",
                  file=sys.stderr, flush=True)
        else:
            print(f"pm queue: lifted the moot stop of complete run {run_id}, but its chain "
                  f"has no stop_lifted event ({err})", file=sys.stderr, flush=True)
        return None


def _after(t: Any, since: Any) -> bool:
    """Whether ISO time ``t`` is at or after ``since`` (False when either
    cannot be read or compared)."""
    try:
        return datetime.fromisoformat(str(t)) >= datetime.fromisoformat(str(since))
    except (TypeError, ValueError):
        return False


def stop_ended(m: Mapping, stop: Mapping, sent: bool = False) -> bool:
    """Whether a person's stop ``stop`` ended run ``m``: killed with cause
    stopped, or killed with cause signal where the stop sent that signal
    (``sent``: the caller sent it for the stop) or the end was recorded at
    or after the stop. An end from before the stop is not the stop's."""
    if m.get("status") != "killed":
        return False
    cause = store.end_cause(m)
    if cause == STOPPED:
        return True
    return cause == "signal" and (
        sent or _after(store.resume_mark_answers(m).get("time"), stop.get("time")))


def end_stopped(run_id: str, stop: Mapping, *, sent: bool = False,
                job: str | None = None) -> str | None:
    """Record that a person's stop ended run ``run_id``. A run still running
    moves to killed with the stop's reason and cause stopped
    (``set_stopped``). A run killed with cause signal is relabelled stopped
    (``store.relabel_stopped``, B7 round 17 item 10) when the stop sent that
    signal (``stop_ended``): its driver or trainer caught the SIGTERM and
    recorded it first, and as signal the end would count toward KILL_LIMIT.
    Anything else stays as it is: an end from before the stop is not the
    stop's. Returns None, or the store's refusal, which is also printed on
    stderr (as set_stopped does)."""
    err = set_stopped(run_id, "killed", stop_reason(stop), stop_cause())
    if err:
        return err
    try:
        m = store.read_manifest(run_id)
        if not (stop_ended(m, stop, sent) and store.end_cause(m) == "signal"):
            return None
        store.relabel_stopped(run_id, stop_reason(stop), job=job)
        return None
    except (store.StoreError, OSError, ValueError) as exc:
        msg = (f"could not record {run_id}'s signal end as its pm stop (cause stopped): "
               f"{type(exc).__name__}: {exc}")
        print(f"pm queue: {msg}", file=sys.stderr, flush=True)
        return msg


# The first commits whose code reads a person's stop record (B7 round 16:
# a link refuses to start or chain, submit_link refuses) and acts on a
# person's finish request at its count from a link's first update (B4/B5
# round 18, 0aaa439, on worktree-pm-wave1; its branch commit was f962c9a).
# A run's links run the code it first ran (``run_link`` refuses another), so
# the run's recorded commit says what its live and later links read
# (``code_has``). pm finish refuses older code (B7 round 19b item 5), and
# says which of the two older behaviours the run's code has:
# - FINISH_COUNT_SINCE (B4/B5 round 17 S1, 7b351b2): TrainingHook acts on a
#   request only at its count, but an attempt's first link writes no count
#   to its heartbeat for up to 120 s (a takeover or a resume carries the
#   attempt's earlier count), so a request made then holds none, and if
#   that link ends before it reads the request, the next link ends the run
#   below the first link's progress;
# - FINISH_READ_SINCE (B4/B5 round 15 item 2, b024b0b): code from it reads
#   a request and acts at once, whatever its count: a link that resumes
#   below the count ends the run at its resume point with no update, and a
#   takeover from update 0 ends it after its first update, both below it
#   (the round 17 review's probe; train_navigate.py:698 at b024b0b).
STOP_SINCE = "3c5645134a4a6687eee2c6319e110a5237125dd6"
FINISH_SINCE = "0aaa4397b8f598ca53b2d5195b484d96e7da9bb0"
FINISH_COUNT_SINCE = "7b351b2fba353bda3fe7763cb1a25f3cf14adcf9"
FINISH_READ_SINCE = "b024b0b2e2b75d6c8f1a484db8997b20837558fa"
# A store refusal that already says it recorded nothing (B4/B5 round 18:
# "nothing was recorded, try again"); pm finish adds "; nothing recorded"
# to any other (B7 round 19 item 10, round 19b S1).
NOTHING_RECORDED = re.compile(r"\bnothing (was )?recorded\b", re.IGNORECASE)
# The trainers that read a finish request; any other entry trains on.
FINISH_ENTRIES = frozenset({"hopfield_nav.train_navigate"})


def git_checkout(repo: str | os.PathLike | None = None) -> bool:
    """Whether ``repo`` (default REPO_ROOT, read at the call) is a git
    checkout: the main checkout or a worktree, whose ``.git`` is a directory
    or a file. A code snapshot (``scripts/snapshot_code.sh``, a git archive)
    has none: GIT_COMMIT names its commit, but the history ``code_has``
    reads is not there."""
    return (Path(REPO_ROOT if repo is None else repo) / ".git").exists()


def code_has(sha: str | None, since: str,
             repo: str | os.PathLike | None = None) -> tuple[bool | None, str]:
    """(whether code ``sha`` contains commit ``since``, what the answer rests
    on), from ``git merge-base --is-ancestor since sha`` in ``repo`` (default
    REPO_ROOT, read at the call). True: ``since`` is ``sha`` or one of its
    ancestors. False: it is not. None: git cannot tell (no commit recorded,
    ``repo`` is no git checkout (``git_checkout``: a code snapshot, say), a
    commit the repository does not have, git missing or failing). Only pm
    stop and pm finish, a person's commands, call it; no link, worker or
    watchdog path does (B7 round 18)."""
    repo = REPO_ROOT if repo is None else repo
    if not sha:
        return None, "no code commit is recorded for it"
    if not git_checkout(repo):
        return None, (f"{repo} is no git checkout (no .git: a code snapshot, say), so git "
                      f"cannot compare {str(sha)[:12]} with {since[:12]}")
    try:
        r = subprocess.run(["git", "-C", str(repo), "merge-base", "--is-ancestor", since,
                            str(sha)], capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError) as exc:
        return None, (f"git could not compare {str(sha)[:12]} with {since[:12]} "
                      f"({type(exc).__name__}: {exc})")
    if r.returncode == 0:
        return True, f"its code {str(sha)[:12]} contains {since[:12]}"
    if r.returncode == 1:
        return False, f"its code {str(sha)[:12]} is from before {since[:12]}"
    return None, (f"git could not compare {str(sha)[:12]} with {since[:12]} "
                  f"({(r.stderr or r.stdout).strip()[:200]})")


def stop_run(run_id: str, reason: str, *, out: Callable[[str], None] = print,
             wait_s: float = STOP_WAIT_S, poll_s: float = 2.0) -> int:
    """``pm stop RUN --reason TEXT``: record a person's decision to stop a
    run, then stop what runs it. A stop abandons the run: a stopped training
    is killed, and the store tests none of a killed training's checkpoints
    (protocol runs wait for the parent) until it is resumed. Ending a
    training on purpose with testable checkpoints is ``pm finish``
    (``finish_run``), never a stop (B7 round 17 item 1).

    The record (``queue/stops/<run>.json``: who, when, why, the status at
    the stop) is written first, so nothing continues the run from then on
    (``person_stop``). A training: its live link jobs are cancelled
    (scancel); once they have left squeue (up to ``wait_s``) squeue is read
    again, and a link of the run that was not there before (one a link on
    code before round 16 chained, ``STOP_SINCE``) is cancelled too, until
    none appears; then a run still running is marked killed with the stop's
    reason (``end_stopped``); a link that ends first marks it the same way
    (``run_link``). A planned training stays planned and a failed or killed
    one keeps its end. A protocol run: a queue file in todo/ goes to done/
    with outcome stopped, and a worker running its driver sends it SIGTERM
    within its poll interval and ends it the same way; no job is cancelled,
    as a worker runs other runs too. ``pm launch TRANCHE --resume RUN``
    lifts the stop. A second pm stop of a stopped run keeps the first
    record and cancels any live link again."""
    if not (isinstance(reason, str) and reason.strip()):
        raise LaunchError("pm stop needs --reason (runbook §7.3: a stop is logged)")
    try:
        m = store.read_manifest(run_id)
    except (store.StoreError, OSError, ValueError) as exc:
        raise LaunchError(f"{run_id}: no manifest to stop ({exc})") from None
    shape = store.shape_of(m)
    if m["status"] == "complete":
        raise LaunchError(f"{run_id} is complete; there is nothing to stop")
    stop = person_stop(run_id)
    if stop is None:
        stop = {"run_id": run_id, "shape": shape, "reason": reason.strip(),
                "by": store._who(), "time": store.now_iso(), "status_at_stop": m["status"]}
        stops_dir().mkdir(parents=True, exist_ok=True)
        _write_json(stop_path(run_id), stop)
        if shape == "training":
            chain_event(run_id, STOPPED, by=stop["by"], reason=stop["reason"],
                        status=m["status"])
        out(f"stopped    {run_id}: recorded ({stop_path(run_id)})")
    else:
        out(f"stopped    {run_id}: already ({stop_reason(stop)}); the first record stays")
    if shape == "training":
        out(f"note       {run_id}: a stop abandons the training: it ends killed, and the "
            "store tests none of a killed training's checkpoints until it is resumed "
            f"({resume_cmd(run_id)}). To end it on purpose with testable checkpoints, "
            f"lift the stop and use `pm finish {run_id} --reason TEXT`")
        return _stop_training(run_id, m, stop, wait_s=wait_s, poll_s=poll_s, out=out)
    return _stop_protocol(run_id, stop, out=out)


def _stop_training(run_id: str, m: Mapping, stop: Mapping, *, wait_s: float,
                   poll_s: float, out: Callable[[str], None]) -> int:
    has, how = code_has((m.get("code") or {}).get("sha"), STOP_SINCE)
    if not has:
        out(f"note       {run_id}: "
            + ("" if has is None else "its code predates B7 round 16: ")
            + f"{how}, so its links may not read the stop record: one that ends with "
            "LINK_DONE submits the next link anyway. pm stop cancels each link of the run "
            f"it finds until none appears; check `squeue -n {link_name(run_id)}` once more "
            "later")
    seen: list[str] = []
    failed: list[str] = []
    deadline = time.time() + wait_s
    while True:
        jobs = my_jobs()
        if jobs is None:
            out(f"pm stop: squeue did not answer, so "
                + (f"no link of {run_id} was cancelled" if not seen else
                   f"a link of {run_id} submitted after the cancels of {seen} cannot be "
                   "ruled out, and the run is not marked killed")
                + "; the stop is recorded and nothing continues the run, but run pm stop "
                "again to cancel a live link")
            return 1
        new = [j for j in live_named(jobs, link_name(run_id)) if j not in seen]
        if not new:
            break
        if seen:
            # B7 round 17 item 2: a link that chained before it could read
            # the stop (code before round 16, or a submit racing the record).
            out(f"pm stop: link jobs {new} of {run_id} appeared after the cancels of "
                f"{seen}; cancelling them too")
        for j in new:
            try:
                r = slurm_run(["scancel", j])
                ok, msg = r.returncode == 0, (r.stderr or r.stdout).strip()
            except (OSError, subprocess.SubprocessError) as exc:
                ok, msg = False, f"{type(exc).__name__}: {exc}"
            chain_event(run_id, "scancel", job=j, by=stop.get("by"), ok=ok,
                        **({} if ok else {"error": msg[:300]}))
            out(f"scancel    {link_name(run_id)} job {j}" + ("" if ok else f": failed ({msg})"))
            seen.append(j)
            if not ok:
                failed.append(j)
        left = list(new)
        while left and time.time() < deadline:
            states = job_states(left)
            left = [j for j in left
                    if states.get(j) in LIVE_STATES or states.get(j) == UNKNOWN_STATE]
            if left:
                time.sleep(poll_s)
        if left:
            out(f"pm stop: jobs {left} are still in squeue after {wait_s:.0f} s; the link "
                f"marks {run_id} killed when it ends, or run pm stop again")
            return 1
    err = end_stopped(run_id, stop)
    if err:
        out(f"pm stop: {err}; the stop is recorded, and nothing continues the run")
        return 1
    st = store.read_manifest(run_id)["status"]
    out(f"stopped    {run_id}: {st}; no live link" + (f" (scancel failed for {failed})"
                                                        if failed else ""))
    return 1 if failed else 0


def _stop_protocol(run_id: str, stop: Mapping, *, out: Callable[[str], None]) -> int:
    f = find_queue_file(run_id)
    if f is None:
        out(f"stopped    {run_id}: it has no queue file; no worker will run it")
        return _stop_dead_attempt(run_id, stop, out)
    if f.parent == todo_dir():
        me = claimed_dir(f"pm-stop-{socket.gethostname()}-{os.getpid()}")
        me.mkdir(parents=True, exist_ok=True)
        mine = me / f.name
        try:
            if claim_file(f, mine):
                rec = _read_json(mine)
                rec["outcome"] = STOPPED
                rec.setdefault("history", []).append(
                    {"event": STOPPED, "time": store.now_iso(), "by": stop.get("by"),
                     "why": stop_reason(stop)})
                if move_claim(mine, rec, done_dir() / f.name):
                    out(f"stopped    {run_id}: its queue file is in done/ (outcome stopped)")
                    return _stop_dead_attempt(run_id, stop, out)
        finally:
            with contextlib.suppress(OSError):
                me.rmdir()
        f = find_queue_file(run_id)
    where = "nowhere" if f is None else f.parent.name
    if f is not None and f.parent.parent == claimed_dir():
        out(f"stopped    {run_id}: worker {where} holds it; it stops the driver within its "
            "poll interval and sends the queue file to done/")
        return 0
    out(f"stopped    {run_id}: its queue file is in {where}/; no worker starts it")
    return _stop_dead_attempt(run_id, stop, out)


def _stop_dead_attempt(run_id: str, stop: Mapping, out: Callable[[str], None]) -> int:
    """A protocol run that no worker holds but the store has running (its
    worker or a hand run died: ``_heartbeat_job_alive``) ends killed with the
    stop's reason, as a worker that meets the stop records it. A run a live
    job holds is left alone and the call returns 1: run pm stop again once
    the job is gone."""
    try:
        st = store.read_manifest(run_id)["status"]
    except (store.StoreError, OSError, ValueError, KeyError):
        return 0
    if st != "running":
        return 0
    alive, job = _heartbeat_job_alive(run_id)
    if alive:
        out(f"pm stop: {run_id} is running under job {job}, outside the queue; it is not "
            "marked killed while that job lives (run pm stop again once it is gone)")
        return 1
    err = set_stopped(run_id, "killed", stop_reason(stop), stop_cause())
    if err:
        out(f"pm stop: {err}; the stop is recorded, and no worker starts the run")
        return 1
    out(f"stopped    {run_id}: killed (its job {job or '?'} is gone)")
    return 0


# ---------------------------------------------------------------------------
# pm finish: a person's decision to end a training early, complete (B7 round
# 17 item 9, on B4/B5 round 15's store.request_finish)
# ---------------------------------------------------------------------------

def trainer_job(m: Mapping) -> str | None:
    """The job that started training ``m``'s current trainer: the job its
    last move to running names (TrainingHook.start records the link's
    SLURM_JOB_ID), while the run is running. None when it is not running or
    the move names no job. The store's note entries (``store.NOTE_ENTRIES``,
    a contract re-stamp say) are no move. A link's ``trainer_start`` chain
    event comes before its trainer's start, so it is not the answer here."""
    if m.get("status") != "running":
        return None
    for h in reversed(m.get("history") or []):
        if h.get("status") == "running" and not any(k in h for k in store.NOTE_ENTRIES):
            return str(h["job"]) if h.get("job") else None
    return None


def _link_jobs(jobs: Sequence[str]) -> str:
    """"link job 7", or "link jobs 7 and 8" when there are more (B7 round 19
    item 3: pm finish names every link it finds, a duplicate too)."""
    jobs = [str(j) for j in jobs]
    if len(jobs) == 1:
        return f"link job {jobs[0]}"
    return "link jobs " + ", ".join(jobs[:-1]) + f" and {jobs[-1]}"


def _finish_next(want: int | None, has_resume: bool) -> str:
    """What the next link of a training with a finish request does, from the
    request's count ``want`` (``env_steps_at_request``, None when the
    heartbeat held none) and whether the run has a resume point (B7 round 19
    item 6, on B4/B5 round 17). A link that resumes checks the request at its
    start, so it ends the run at once if its resume point is at the count;
    otherwise it trains back to the count, up to one resume cadence, since
    the heartbeat's count is never ahead of the live one, which is less than
    one resume cadence past the last resume point. A link that takes a
    running training over from update 0 keeps the request and trains back
    all the way; with no count it ends the run after its first update."""
    end = "complete, with its resume point and navigate_final.pt"
    if has_resume and want is None:
        return f"ends it at once, {end}, with no further update"
    if has_resume:
        return (f"ends it, {end}, at the first update boundary at or past {want} "
                "environment steps: at once, with no further update, if its resume point "
                "is there already, and otherwise once it has trained back to that count "
                "from its resume point (up to one resume cadence)")
    if want is None:
        return f"takes it over from update 0 and ends it after its first update, {end}"
    return (f"takes it over from update 0 and trains back to {want} environment steps "
            f"before it ends it, {end}")


def finish_run(run_id: str, reason: str, *, out: Callable[[str], None] = print) -> int:
    """``pm finish RUN --reason TEXT``: a person decides that training
    ``run_id`` ends early, complete, with testable checkpoints
    (``store.request_finish``; runbook §0.4 12-04). The request holds the
    most the run's current attempt had reached by its heartbeat
    (``env_steps_at_request``, None while the heartbeat holds no count), and
    the trainer ends the run at the first update boundary at or past that
    count, with its resume point and navigate_final.pt, as --stop_at_gate_n
    ends it (B4/B5 round 17). A running trainer ends it at its next update
    boundary, once it is back at the count if it took the run over below
    it; a link that resumes the run ends it at its start if its resume point
    is at the count, and otherwise after it trains back, up to one resume
    cadence; a link that takes a running training over from update 0 trains
    back all the way (``_finish_next``). A finish is never a stop: nothing
    goes to ``queue/stops/``, the chain records ``finish_requested`` with
    the request's count, the link that ends the run records outcome
    ``training_done`` with the finish (``run_link``), and pm launch names it
    as a finish.

    Refused, with nothing recorded: a run that is not a training; a training
    that is planned or complete; a training whose contract kind pins its
    stop (``store.finish_refusal``: ictx-ppo-train, ictx-ppo-tune,
    ictx-decode-pretrain, iw-transplant); a trainer that never reads a
    request (FINISH_ENTRIES); a run whose code does not contain
    FINISH_SINCE, or whose code git cannot place (``code_has``): code from
    before FINISH_READ_SINCE never reads a request, round 15 and 16 code
    reads it but not its count, round 17 code (FINISH_COUNT_SINCE) writes
    no count for up to 120 s after an attempt's first link starts, and the
    message names a plain scancel of its live link as the way to end it
    with its step targets testable, and asks for one more look at squeue;
    pm finish run from a code snapshot (no .git), which names a git
    checkout as the place to run it; a failed or killed training with no
    resume point, which runs again only after `pm plan --rerun`, as a new
    attempt whose start removes the request (B7 round 19); a training with
    a person's stop and no resume point (round 19b S2: the cancelled link
    ends it killed, and the stop's lift, pm launch --resume, refuses a
    running training with no resume file); a file of the run's own tranche
    (the store's planned copy or the committed file of its name) that
    cannot be read for its hold; and any refusal of the store (planned, complete, a
    second request, a heartbeat it cannot read), printed as one line.
    While the run is held (``run_hold``: its tranche, or a held committed
    tranche that lists its id), the lines name no pm launch, which the hold
    refuses: the request acts once the hold is lifted and the next link
    starts. Another committed tranche file that cannot be read for the
    run-id rule does not refuse: the request is recorded, and a warning on
    stderr names the file (the coordinator's round 20 decision). A running
    training with no resume point is accepted, with a live link or none:
    the link that takes it over from update 0 keeps the request (B4/B5
    round 16 item 4), and pm finish says which link that is."""
    if not (isinstance(reason, str) and reason.strip()):
        raise LaunchError("pm finish needs --reason (runbook §7.3: a decision is logged)")
    try:
        m = store.read_manifest(run_id)
    except (store.StoreError, OSError, ValueError) as exc:
        raise LaunchError(f"{run_id}: no manifest to finish ({exc})") from None
    shape = store.shape_of(m)
    if shape != "training":
        raise LaunchError(f"{run_id} is a {shape} run; pm finish ends a training early "
                          f"(`pm stop {run_id} --reason TEXT` abandons a protocol run)")
    if m["status"] not in ("running", "failed", "killed"):
        raise LaunchError(f"{run_id} is {m['status']}; a finish ends a training that has "
                          "started and not yet ended complete; nothing recorded")
    why = store.finish_refusal((m.get("contract") or {}).get("kind"))
    if why is not None:
        raise LaunchError(f"{run_id} cannot be finished early: {why}; nothing recorded")
    entry = read_training_spec(run_id).get("entry")
    if entry not in FINISH_ENTRIES:
        raise LaunchError(f"{run_id} runs {entry}, which never reads a finish request "
                          f"(only {sorted(FINISH_ENTRIES)} do); nothing recorded")
    sha = (m.get("code") or {}).get("sha")
    has, how = code_has(sha, FINISH_SINCE)
    name = link_name(run_id)
    if has is None and sha and not git_checkout():
        # B7 round 18 (B14 round 4's review): from a code snapshot no run's
        # code can be placed, so this refusal names where to run pm finish.
        raise LaunchError(
            f"{run_id}: pm finish must run from a git checkout of the repository "
            "(scripts/pm in the main checkout or a worktree), not from a code snapshot: "
            f"{REPO_ROOT} has no .git, so whether the run's code {str(sha)[:12]} reads a "
            "finish request cannot be told. Nothing recorded")
    if not has:
        if has is None:
            what = ("so whether its links read a finish request cannot be told, and one may "
                    "be ignored while the run trains on to its cap")
        elif code_has(sha, FINISH_COUNT_SINCE)[0]:
            # B7 round 19b item 5: round 17 code acts at the count, but an
            # attempt's first link writes no count for up to 120 s (a
            # takeover or a resume carries the attempt's earlier count).
            what = ("so its links act on a finish request at its count, but an attempt's "
                    "first link writes no count to its heartbeat for up to 120 s after it "
                    "starts, whatever updates it has made: a request made then holds no "
                    "count, and if that link ends before it reads the request, the next link "
                    "ends the run below the progress the first link had made, at once at its "
                    "resume point, or after its first update when it takes the run over from "
                    "update 0 (B4/B5 round 18 closed that window)")
        elif code_has(sha, FINISH_READ_SINCE)[0]:
            # B7 round 19 item 7, round 19b item 7, round 20 item 3: round 15
            # and 16 code acts on a request at once, whatever its count.
            what = ("so its links read a finish request but not its count: a link that "
                    "resumes from a point below the count ends the run there at once, with no "
                    "further update, and one that takes the run over from update 0 ends it "
                    "after its first update, both below the count the request records")
        else:
            what = ("so its links never read a finish request: one would be ignored and the "
                    "run would train on to its cap")
        raise LaunchError(
            f"{run_id}: {how}, {what}. Nothing recorded. To end it now, cancel its live link "
            f"with a plain scancel (`squeue -n {name}` finds the job): that leaves the run "
            "running at its resume point, so its recorded step targets stay testable "
            f"(runbook §0.4 12-04). Then check `squeue -n {name}` once more: a link that gets "
            f"the SIGTERM within {TIME_LIMIT_SLACK_S:.0f} s of its time limit, after its resume "
            "point advanced, reads it as its time limit and submits the next link, which needs "
            "a scancel too. `pm stop` would mark it killed instead, and the store tests none "
            "of a killed training's checkpoints")
    jobs = my_jobs()
    if jobs is None:
        raise LaunchError(f"squeue did not answer, so {run_id}'s live link cannot be "
                          "checked; nothing recorded, run pm finish again")
    live = {j: st for j, n, st in jobs if n == name and st in LIVE_STATES}
    running = sorted(j for j, st in live.items() if st in HOLDING_STATES)
    has_resume = resume_path(run_id).exists()
    if not has_resume and m["status"] in ("failed", "killed"):
        # B7 round 19 item 4 (B4/B5 round 16 review N1): only a start out of
        # planned removes a request, and a failed or killed training with no
        # resume point has no other way on (set_status needs the resume point
        # to move it back to running).
        raise LaunchError(
            f"{run_id} is {m['status']} and has no resume point ({resume_path(run_id)}): it "
            f"runs again only after `pm plan --rerun {run_id} --reason TEXT`, and that start "
            "from update 0 is a new attempt, which removes a finish request; nothing "
            "recorded. There is nothing to finish before its first resume point")
    stop = person_stop(run_id)
    if stop is not None and not has_resume:
        # B7 round 19b S2: pm stop's wait ran out or squeue failed, so the
        # run still reads running. Nothing can act on a request: the link
        # the stop cancelled ends the run killed with no resume point, and
        # pm launch --resume, the stop's lift, refuses a running training
        # with no resume file (``_resume_training``).
        raise LaunchError(
            f"{run_id} has a person's stop ({stop_reason(stop)}) and no resume point "
            f"({resume_path(run_id)}), so no link can act on a finish request: the link the "
            "stop cancelled ends the run killed, `pm launch --resume` refuses a running "
            "training with no resume file, and a killed training with no resume point runs "
            f"again only after `pm plan --rerun {run_id} --reason TEXT`, whose start from "
            "update 0 is a new attempt that removes the request; nothing recorded")
    # B7 round 20: the training's own tranche files must be readable (round
    # 19b); any other committed file pm finish cannot read for the run-id
    # rule goes into ``unchecked``, and the request is recorded with a
    # warning (the coordinator's decision 2).
    unchecked: list[tuple[Path, str]] = []
    try:
        hold = run_hold(run_id, unchecked)
    except HoldUnknown as exc:
        # B7 round 20 item 3: pm finish reads the hold only for its advice.
        raise LaunchError(
            f"{run_id}: {exc.why}. pm finish reads the tranche's files only for its advice "
            "on what happens next, and records no request until it can read them; nothing "
            "recorded") from None
    try:
        rec = store.request_finish(run_id, who=store._who(), reason=reason)
    except store.StoreError as exc:
        # B7 round 19 item 10: a refusal of the store (a second request, a
        # heartbeat it cannot read) is one line; it writes nothing. Round
        # 19b S1: B4/B5 round 18's refusal says "nothing was recorded"
        # already.
        msg = " ".join(str(exc).split())
        raise LaunchError(msg if NOTHING_RECORDED.search(msg)
                          else f"{msg}; nothing recorded") from None
    want = rec.get("env_steps_at_request")
    chain_event(run_id, "finish_requested", by=rec["who"], reason=rec["reason"],
                status=m["status"], env_steps_at_request=want,
                update_at_request=rec.get("update_at_request"))
    out(f"finish     {run_id}: request recorded by {rec['who']} at {rec['time']} "
        f"({paths.run_dir(run_id) / store.FINISH_REQUEST}; {how}); "
        + (f"the trainer ends the run at the first update boundary at or past {want} "
           "environment steps, the most this attempt had reached by its heartbeat"
           if want is not None else
           "the heartbeat holds no count, so the trainer ends the run at its next update "
           "boundary"))
    for p, why in unchecked:
        print(f"pm finish: warning: {run_id}: the hold check could not be completed for {p} "
              f"({why}); whether that file holds this run under another tranche name is "
              "unknown. The request is recorded anyway: a hold changes only what pm finish "
              "advises next", file=sys.stderr, flush=True)
    pending = sorted(set(live) - set(running))
    nxt = _finish_next(want, has_resume)
    started = trainer_job(m)
    tranche = run_tranche(run_id) or "TRANCHE"
    # B7 round 19b item 6: a hold refuses pm launch, --resume too, so a line
    # never names one as the next step while the run is held; it names it
    # after "once the hold is lifted" (said once, round 20 item 3).
    if hold is None:
        held = None
    elif hold.run is None:
        held = (f'its tranche {hold.tranche} is held ({hold.where} says "{hold.text}"), so pm '
                "launch submits nothing")
    else:
        held = (f"its run is in tranche {hold.tranche}, which is held ({hold.where} says "
                f'"{hold.text}"), so pm launch submits nothing')
    if stop is not None:
        when = (f"a person stopped it ({stop_reason(stop)}), so no link starts until "
                f"{resume_cmd(run_id)} lifts the stop; the next link then {nxt}"
                if held is None else
                f"a person stopped it ({stop_reason(stop)}), and {held}; once the hold is "
                f"lifted, {resume_cmd(run_id)} lifts the stop, and the next link {nxt}")
        if m["status"] == "failed" or (m["status"] == "killed" and not stop_ended(m, stop)):
            when += (f", after `pm resume {run_id} --reason TEXT` answers its "
                     f"{m['status']} end (runbook §9.3)")
    elif m["status"] in ("failed", "killed") and resume_mark(run_id, m) is None:
        if live or held is None:
            when = (f"it is {m['status']}: after `pm resume {run_id} --reason TEXT` (runbook "
                    "§9.3), its next link " + ("" if live else f"(`pm launch {tranche}`) ")
                    + nxt)
        else:
            when = (f"it is {m['status']}, and {held}; once the hold is lifted and `pm "
                    f"resume {run_id} --reason TEXT` (runbook §9.3) answers its end, `pm "
                    f"launch {tranche}` submits its next link, which {nxt}")
    elif running:
        verb = "is" if len(running) == 1 else "are"
        if started in running:
            ends = ("ends the run, complete, with its resume point and navigate_final.pt, "
                    + (f"at the first update boundary at or past {want} environment steps: "
                       "its next one, unless it started below that count, when it trains "
                       "back to it first" if want is not None else
                       "at its next update boundary"))
            when = (f"{_link_jobs(running)} {verb} running it, and its trainer, which started "
                    f"under job {started}, {ends}")
        else:
            when = (f"{_link_jobs(running)} {verb} running it, and its trainer has not "
                    f"started; when it does, it {nxt}")
    elif pending:
        one = len(pending) == 1
        when = (f"{_link_jobs(pending)} {'has' if one else 'have'} not started; when "
                f"{'it' if one else 'one'} does, it {nxt}")
    elif not has_resume:
        # Running, with no live link and no resume point: pm launch refuses
        # it (``_resume_training``), so only the watchdog's resubmit takes it
        # over from update 0.
        when = (f"no link is live, and it has no resume point, which pm launch needs to "
                "continue a running training: only the watchdog submits its next link, "
                f"after a node failure or its own cancel of a stalled link, and that link "
                f"{nxt}. Any other end waits for a person, and a new attempt (`pm plan "
                "--rerun`) removes the request at its start")
    elif (gone := unstarted_link(run_id)) is not None:
        # B7 round 18 N3: its last link was cancelled before it started (or
        # its node failed), so only --resume submits the next one.
        when = (f"no link is live: its last link, job {gone[0]}, ended {gone[1]} before it "
                + (f"started, so {resume_cmd(run_id)} submits its next link, which {nxt}"
                   if held is None else
                   f"started, and {held}; once the hold is lifted, {resume_cmd(run_id)} "
                   f"submits its next link, which {nxt}"))
    elif held is None:
        when = (f"no link is live: its next link {nxt}; `pm launch {tranche}` submits it "
                f"(with `--resume {run_id}` if its last link did not end with LINK_DONE)")
    else:
        when = (f"no link is live, and {held}; once the hold is lifted, `pm launch {tranche}` "
                f"submits its next link (with `--resume {run_id}` if its last link did not "
                f"end with LINK_DONE), which {nxt}")
    out(f"finish     {run_id}: {when}")
    return 0


# ---------------------------------------------------------------------------
# pm launch
# ---------------------------------------------------------------------------

MAX_TRAININGS = 12           # runbook §8.2: trainings at once on the non-preemptible partitions


def _resolve_tranche(arg: str) -> Path:
    p = Path(arg)
    if p.exists():
        return p
    q = tranches_dir() / f"{arg}.yaml"
    if q.exists():
        return q
    raise LaunchError(f"no tranche file {arg} and no planned tranche {q}")


def _queued_record(run_id: str) -> dict | None:
    with contextlib.suppress(OSError, ValueError):
        return _read_json(todo_dir() / _qfile(run_id))
    return None


def _cannot_start(run_id: str) -> str | None:
    """Why a queued run cannot start yet (``cannot_start_class``'s text)."""
    w = cannot_start_class(run_id)
    return None if w is None else w[1]


# pm launch's wait lines: one per class with its count and an example, in
# this order, so a wait that needs a person (a parent whose link died after
# writing its file, a stopped parent) never hides behind the others (B7
# round 17 item 4). The classes come from ``cannot_start_class``.
WAIT_CLASSES = {
    "parent_dead": "wait for a parent whose link died after writing their file",
    "parent_stopped": "wait for a parent a person stopped",
    "stopped": "are stopped by a person (pm stop)",
    "held": "are held",
    "parent_retired": "wait for a parent to record a retired file again",
    "parent_writing": "wait while a running parent writes their file again",
    "parent_final": "read @final of a parent that is not complete",
    "parent_status": "wait for a parent to run again or complete",
}


def cannot_start_class(run_id: str) -> tuple[str, str] | None:
    """(class, why) when a queued run cannot start yet: a person's stop
    (``person_stop``), a hold (``queue_hold``) or its parent
    (``parent_wait_class``); the class is one of WAIT_CLASSES."""
    stop = person_stop(run_id)
    if stop is not None:
        return "stopped", _stopped_note(run_id, stop)
    try:
        m = store.read_manifest(run_id)
    except (store.StoreError, OSError, ValueError):
        return None
    hold = queue_hold(run_id, m)
    if hold:
        return "held", hold
    return parent_wait_class(run_id, m, _queued_record(run_id))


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
        if not dry_run:
            moot_stop(rid, "it was complete at pm launch")
        fin = m.get("finish")
        out(f"skip       {rid}: complete " + (
            f"(ended on a person's finish, pm finish by {fin.get('who')} at "
            f"{fin.get('time')})" if fin else "(TRAINING_DONE)"))
        return False
    with contextlib.suppress(store.StoreError, OSError):
        req = store.finish_request(rid)
        if req is not None:
            out(f"note       {rid}: a person asked to finish it (pm finish, {req['who']} at "
                f"{req['time']}: {req['reason']}); its next link ends it complete, "
                + (f"at the first update boundary at or past {req['env_steps_at_request']} "
                   "environment steps" if req.get("env_steps_at_request") is not None else
                   "at its next update boundary"))
    stop = person_stop(rid)
    if stop is not None and rid not in resume:
        out(f"skip       {rid}: {_stopped_note(rid, stop)}")
        return False
    if stop is not None and live_named(jobs, link_name(rid)):
        # A link pm stop cancelled is still in squeue: nothing is marked or
        # lifted until it has gone.
        out(f"skip       {rid}: live job {live_named(jobs, link_name(rid))}; its pm stop "
            "stays until the cancelled link has left squeue")
        return False
    mark = None
    if m["status"] in ("failed", "killed"):
        mark = resume_mark(rid, m)
        if mark is None and stop is not None and not stop_ended(m, stop):
            # B7 round 17 item 6: the stop did not end this run (it failed,
            # or was killed before the stop), so lifting the stop answers
            # nothing; its end takes pm resume (runbook §9.3).
            then = (f"it is {m['status']} ({str(m.get('reason'))[:200]}), an end the stop "
                    f"did not cause, so it continues only after `pm resume {rid} --reason "
                    f"TEXT` answers that end (runbook §9.3), then `pm launch {s.tranche}`")
            if dry_run:
                out(f"# {rid}: --resume would lift its pm stop; {then}")
                return False
            lift_stop(rid, "pm launch --resume")
            out(f"lifted     {rid}: its pm stop ({stop_reason(stop)}); {then}")
            return False
        if mark is None and stop is not None:
            if dry_run:
                out(f"# {rid}: --resume would record its pm resume mark, lift its pm stop "
                    "and submit its next link")
                return False
            # --resume of a run a person's stop ended is that person's
            # decision to continue it, which the store records as its resume
            # mark. A signal end the stop sent reads stopped first.
            err = end_stopped(rid, stop)
            if err:
                raise LaunchError(err)
            mark = store.mark_resume(
                rid, f"pm launch --resume by {store._who()}: lifts the pm stop of "
                     f"{stop.get('time')} ({stop.get('reason')})")
        if mark is None:
            out(f"skip       {rid}: {_not_resumed(rid, m)}")
            return False
    live = live_named(jobs, link_name(rid))
    if live:
        out(f"skip       {rid}: live job {live}")
        return False
    ran = (m.get("code") or {}).get("sha")
    if ran and ran != batch["code"].get("sha") and not dry_run:
        # A chain finishes on the code it started with (coordinator, B7 round
        # 12): the next link runs from the snapshot of the newest batch of
        # that code still on disk (_code_batch). Only the snapshot: its link
        # settings come from the profile as checked now (B7 round 13,
        # old_code_batch).
        own = _code_batch(s.tranche, ran, s.profile)
        if own is None:
            gone = _code_batches(s.tranche, ran)
            raise LaunchError(
                f"it ran code {ran}, and no batch of {s.tranche} with that code and profile "
                f"{s.profile} has its snapshot on disk"
                + (f" (the newest, {gone[-1]['batch']}, had {gone[-1]['code'].get('snapshot')})"
                   if gone else " (no batch of this tranche records it)")
                + "; a chain finishes on the code it started with")
        cur_sha = str(batch["code"].get("sha"))[:12]
        batch = old_code_batch(own, batch, s.profile)
        out(f"code       {rid}: it ran code {ran[:12]}, so its next link runs from the "
            f"snapshot of batch {own['batch']} ({own['code'].get('snapshot')}), not this "
            f"batch's {cur_sha}, with the profile {s.profile} as it stands now (batch "
            f"{batch['batch']})")
    code = batch["code"]
    has_resume = resume_path(rid).exists()
    if mark is not None:
        if not has_resume:
            raise LaunchError(f"{m['status']} with a resume mark but no resume file "
                              f"{resume_path(rid)}; {_fresh_route(rid)}")
        reason = (f"pm resume after {m['status']}, by {mark.get('by')} at "
                  f"{mark.get('time')}: {mark.get('reason')}")
    elif m["status"] == "running":
        hb = _heartbeat(rid).get("state")
        if not has_resume:
            raise LaunchError("running with no live job and no resume file")
        # A link Slurm ended at its time limit after its resume point advanced
        # chains as a link exit does (run_link's time_limit), so a chain that
        # broke there (its next submit failed) is resumed too.
        last = [e for e in chain_events(rid) if e["event"] in ("trainer_start", "link_end")]
        timed = bool(last) and last[-1]["event"] == "link_end" and \
            last[-1].get("outcome") == "time_limit"
        if hb != "link_done" and not timed and rid not in resume:
            raise LaunchError(f"its last link ended without LINK_DONE (heartbeat {hb}); the "
                              "watchdog resubmits infrastructure failures, or pass "
                              f"--resume {rid}")
        reason = ("chain resumed" if hb == "link_done" else
                  "chain resumed after a time limit" if timed else "operator resume (--resume)")
    else:
        half = unfinished_set_aside(rid, m)
        if half:
            raise LaunchError(half)
        fr = fresh_start(m) if not has_resume else None
        if not has_resume and checkpoint_files(rid) and fr is None:
            raise LaunchError(f"planned, but {paths.run_dir(rid) / 'ckpts'} already holds "
                              "checkpoints and no resume file; a fresh start would "
                              f"overwrite them: {_fresh_route(rid)}")
        reason = ("rerun from the resume file" if has_resume else
                  f"fresh start the store set up ({fr['reason']})" if fr is not None
                  else "fresh start")
        prof = batch_profile(batch, s.profile)
        if not has_resume:
            code_dir = REPO_ROOT if dry_run else Path(code["snapshot"])
            cfg = build_training_config(s.entry, fresh_argv(s, prof), code_dir)
            changed = store.config_changes(m["config"], cfg, m.get("derived"))
            if changed:
                raise LaunchError("the snapshot's trainer builds a config that differs from "
                                  f"the planned one in {changed}")
    if ran and ran != code["sha"] and not dry_run:
        raise LaunchError(f"it ran code {ran}; this batch is {code['sha']}")
    link = links_run(rid) + 1
    if dry_run:
        prof = batch_profile(batch, s.profile)
        argv = continue_argv(rid, prof, link) if has_resume else fresh_argv(s, prof, link)
        out(f"# {rid}: link {link} would run {_env_words(dict(s.env))}python -m {s.entry} "
            + " ".join(shlex.quote(x) for x in argv))
    if stop is not None and not dry_run:
        lift_stop(rid, "pm launch --resume")
        reason = f"{reason}; pm launch --resume lifted the pm stop of {stop.get('time')}"
        out(f"lifted     {rid}: its pm stop ({stop_reason(stop)})")
    job = submit_link(rid, batch, link, reason=reason, dry_run=dry_run, out=out,
                      resume=rid in resume)
    if not dry_run:
        # Only now: a failed submit must not pin the run to code it never ran.
        # The link records the same sha itself if it starts first.
        try:
            store.record_code(rid, code)
        except store.StoreError as exc:
            out(f"note       {rid}: job {job} is submitted, but its code was not recorded "
                f"({exc}); the link records it or refuses to start")
    return job


def launch(tranche: str, *, smoke: bool = False, dry_run: bool = False,
           k: int | None = None, workers: int | None = None,
           resume: Sequence[str] = (), out: Callable[[str], None] = print) -> int:
    """``pm launch``: snapshot the code once, then submit the tranche's
    trainings (link 1, or the next link of a chain that broke between links,
    or of a failed or killed training that has a `pm resume` mark) and
    enough workers for its queued protocol runs. Safe to run twice: runs
    with a live job, complete runs, and failed or killed runs without a mark
    are left alone. One launch runs at a time (``queue/launch.lock``): two
    at once would count the same live jobs and submit twice the workers. A
    dry run takes no lock and writes nothing. A held tranche
    (``refuse_held``) is refused before the lock, dry run and ``resume``
    included, so nothing is written or submitted.

    B7 round 21: the snapshot is an earlier launch's of the same commit when
    one checks out (``reusable_snapshot``), so launching again at one commit
    adds no files. A write the file system refuses with EDQUOT (the lock,
    the batch record, any write after it) is one line naming the file, the
    quota, the store and the jobs submitted before it (``quota_error``). Near
    the pool's file quota (``quota_warning``) it warns on stderr first."""
    global _SUBMITTED
    path = _resolve_tranche(tranche)
    t, _text = load_tranche(path)
    refuse_held(path, t)
    warning = quota_warning()
    if warning is not None:
        print(f"pm launch: {warning}", file=sys.stderr, flush=True)
    if dry_run:
        return _launch(path, t, smoke=smoke, dry_run=dry_run, k=k, workers=workers,
                       resume=resume, out=out)
    lock_path = paths.queue_dir() / LAUNCH_LOCK
    try:
        lock = take_lock(lock_path, "pm launch")
    except OSError as exc:
        if (q := quota_error(exc, "the launch lock")) is None:
            raise
        raise q from None
    before, _SUBMITTED = _SUBMITTED, []
    try:
        return _launch(path, t, smoke=smoke, dry_run=dry_run, k=k, workers=workers,
                       resume=resume, out=out)
    except OSError as exc:
        # B7 round 21: a write at the file quota (the batch record, a chain
        # event, a queue file, the log directory) is one line, naming the
        # jobs sbatch took before it.
        if (q := quota_error(exc, str(t.get("tranche")), _SUBMITTED)) is None:
            raise
        raise q from None
    finally:
        _SUBMITTED = before
        drop_lock(lock_path, lock)


def _launch(path: Path, t: dict, *, smoke: bool, dry_run: bool, k: int | None,
            workers: int | None, resume: Sequence[str],
            out: Callable[[str], None]) -> int:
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
    stopped_protocol = {s.run_id for s in specs
                        if s.shape == "protocol" and person_stop(s.run_id) is not None}
    unknown = set(resume) - {s.run_id for s in specs if s.shape == "training"} \
        - stopped_protocol
    if unknown:
        raise LaunchError(f"--resume {sorted(unknown)}: not trainings of {name}, nor protocol "
                          "runs of it a person stopped")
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
    tag = f"pm-{name}-{(code['sha'] or 'nosha')[:7]}-{stamp}"
    # B7 round 21: a snapshot an earlier launch made of this commit serves
    # again once it checks out (``reusable_snapshot``), so a launch repeated
    # at one commit adds no files. Its mtime is set to now, the last launch
    # that named it; the stamp in its name is the first.
    reused, passed = reusable_snapshot(code["sha"]) if code.get("sha") else (None, [])
    for why in passed:
        out(f"note: not reusing snapshot {why}")
    if reused is not None:
        if not dry_run:
            try:
                os.utime(reused)
            except OSError as exc:
                out(f"note: the reused snapshot's mtime could not be set ({exc})")
        code = tree_code(reused)
    elif dry_run:
        code = dict(code, snapshot=f"<snapshot {tag}>")
    else:
        code = snapshot(tag)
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
             "pm_root": str(paths.root()), "profiles": profiles, "jobs": [],
             **({"snapshot_reused": True} if reused is not None else {})}
    bpath = batches_dir() / f"{batch_id}.json"

    def write_batch() -> None:
        try:
            _write_json(bpath, batch)
        except OSError as exc:
            if exc.errno == errno.EDQUOT:     # name the record, not its temporary file
                exc.filename = str(bpath)
            raise

    if not dry_run:
        write_batch()
    out(f"pm launch {name}: batch {batch_id}, code {code['sha']} at {code['snapshot']}"
        + (" (reused: an earlier launch made it of this commit)" if reused is not None
           else ""))

    def add_job(rec: dict) -> None:
        batch["jobs"].append(rec)
        if not dry_run:
            write_batch()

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

    for rid in sorted(set(resume) & stopped_protocol):
        if dry_run:
            out(f"# {rid}: --resume would lift its pm stop and requeue it")
            continue
        _resume_stopped_protocol(rid, out)
    groups = sorted({s.profile for s in specs if s.shape == "protocol"})
    if groups and not dry_run:
        return_dead_claims_staged("launcher", out=out)
    by_id = {s.run_id: s for s in specs if s.shape == "protocol"}
    n0 = _workers_launched(name)
    live = [j for j, n, st in jobs if worker_name_re(name).match(n) and st in LIVE_STATES]
    for pname in groups:
        n0 = _launch_workers(name, pname, batch, by_id, live, n0, workers=workers,
                             dry_run=dry_run, out=out, add_job=add_job)
    if dry_run:
        out("dry run: nothing submitted, no snapshot, no batch record")
    return 0


def _resume_stopped_protocol(run_id: str, out: Callable[[str], None]) -> None:
    """``pm launch --resume`` of a protocol run a person stopped: lift the
    stop, and move a queue file the stop sent to done/ (outcome stopped)
    back to todo/; a file in done/ with any other outcome (complete, failed,
    refused) stays, since the stop did not put it there. A killed run is
    then planned again by the worker that claims it, as any killed run is
    (``Worker._plan_again``), with a reason that names the stop."""
    stop = lift_stop(run_id, "pm launch --resume")
    out(f"lifted     {run_id}: its pm stop ({stop_reason(stop or {})})")
    q = find_queue_file(run_id)
    if q is None or q.parent != done_dir() or q.name.endswith(MOVING):
        return
    rec = _read_json(q)
    if rec.get("outcome") != STOPPED:
        out(f"left       {run_id}: its queue file stays in done/ (outcome "
            f"{rec.get('outcome')}): the stop did not end it")
        return
    rec.pop("outcome", None)
    rec.setdefault("history", []).append(
        {"event": "requeued", "time": store.now_iso(), "by": store._who(),
         "why": "pm launch --resume lifted its pm stop",
         "lifted_stop": {k: (stop or {}).get(k) for k in ("by", "time", "reason")}})
    if move_claim(q, rec, todo_dir() / q.name):
        out(f"requeued   {run_id}: its pm stop is lifted")


def _worker_jobs(tranche: str) -> dict[str, dict]:
    """{job id: {"sha", "code_batch"}} for every worker job the tranche's
    batch records list: the code each worker runs. A record from before B7
    round 2 has no "sha"; its batch's code is the worker's."""
    out: dict[str, dict] = {}
    d = batches_dir()
    if d.exists():
        for f in sorted(d.glob("*.json")):
            with contextlib.suppress(OSError, ValueError, KeyError, TypeError):
                b = _read_json(f)
                if b.get("tranche") != tranche:
                    continue
                for j in b.get("jobs", []):
                    if j.get("kind") == "worker" and j.get("job"):
                        out[str(j["job"])] = {"sha": j.get("sha") or b["code"].get("sha"),
                                              "code_batch": j.get("code_batch") or b["batch"]}
    return out


def _code_batches(tranche: str, sha: str) -> list[dict]:
    """Every batch of this tranche that ran code ``sha``, oldest first."""
    out = []
    d = batches_dir()
    if d.exists():
        for f in sorted(d.glob("*.json")):          # <tranche>-<YYYYmmdd-HHMMSS>: oldest first
            with contextlib.suppress(OSError, ValueError, KeyError, TypeError):
                b = _read_json(f)
                if b.get("tranche") == tranche and b["code"].get("sha") == sha:
                    out.append(b)
    return out


def _code_batch(tranche: str, sha: str, profile: str) -> dict | None:
    """The newest batch of this tranche that ran code ``sha``, records
    ``profile`` and whose snapshot is still on disk: a run that ran that code
    goes on under it. (A batch ``old_code_batch`` wrote records only the
    training profiles it was written for.)"""
    best = None
    for b in _code_batches(tranche, sha):
        snap = b["code"].get("snapshot")
        if snap and Path(snap).is_dir() and profile in (b.get("profiles") or {}):
            best = b
    return best


def old_code_batch(own: Mapping, current: Mapping, pname: str) -> dict:
    """A batch record for the next link of a training that ran older code:
    the code and snapshot of ``own`` (the newest batch of that code on disk),
    and training profile ``pname`` as ``current`` (this launch's batch, whose
    profiles pm launch checked) has it. Written as
    ``<current batch>-code-<sha[:12]>``, beside the batches it sorts between.

    The link's job runs the old snapshot's own launcher, which reads this
    record: sbatch's partition and time come from it, and so do the
    continuation flags (--exit_before_slurm_end_min, --resume_every), which
    every trainer version accepts. An old launcher builds its Profile from
    the record's fields, and one from before a field was added refuses a
    record that has it, so the profile keeps exactly the fields of ``own``'s
    record, each with today's value; a field today's Profile lacks keeps
    ``own``'s value. A pre-round-12 batch's train-ictx had exit_min 15,
    under the floor of 32 that check_profile sets now (B7 round 13)."""
    old = (own.get("profiles") or {}).get(pname)
    if old is None:
        raise LaunchError(f"batch {own['batch']} has no profile {pname}, so its snapshot "
                          "cannot run this training's next link")
    now = current["profiles"][pname]
    prof = {k: (now[k] if k in now else v) for k, v in old.items()}
    batch = {"batch": f"{current['batch']}-code-{str(own['code'].get('sha'))[:12]}",
             "tranche": current["tranche"], "created": store.now_iso(),
             "smoke": current.get("smoke"), "tranche_file": current.get("tranche_file"),
             "code": dict(own["code"]), "code_of": own["batch"],
             "env": dict(current.get("env") or {}), "pm_root": current.get("pm_root"),
             "profiles": {pname: prof}, "jobs": []}
    path = batches_dir() / f"{batch['batch']}.json"
    if path.exists():
        # Another training of this launch that ran the same code.
        prev = _read_json(path)
        if prev["code"] != batch["code"]:
            raise LaunchError(f"batch record {path} exists with code {prev['code']}, not "
                              f"{batch['code']}")
        prev["profiles"][pname] = prof
        batch = prev
    _write_json(path, batch)
    return batch


def recheck_protocol_configs(specs: Sequence[RunSpec], code_dir) -> list[str]:
    """The runs whose driver in ``code_dir`` would not plan the config they
    were planned with (a worker's driver would refuse them), and why."""
    if not specs:
        return []
    plans = build_protocol_fields(specs, code_dir)
    bad = []
    for s in specs:
        f = plans[s.run_id]
        if isinstance(f, LaunchError):
            bad.append(str(f))
            continue
        h, planned = store.config_hash(f["config"]), store.read_manifest(s.run_id)["config_hash"]
        if h != planned:
            bad.append(f"{s.run_id}: the driver in {code_dir} builds config hash {h[:12]}; "
                       f"the run was planned with {planned[:12]}")
    return bad


def _launch_workers(name: str, pname: str, batch: dict, by_id: Mapping[str, RunSpec],
                    live: Sequence[str], n0: int, *, workers: int | None, dry_run: bool,
                    out: Callable[[str], None], add_job: Callable[[dict], None]) -> int:
    """Submit workers for one worker profile's queued runs, one group per
    code: a run that ran code before (a returned or rerun run) is run only by
    a worker of that code, which is submitted from the batch that recorded
    it (its snapshot and profile). Before submitting, each group's driver
    plans its runs again from the group's code, and a group with a run whose
    config would differ gets no workers. Returns the last worker number."""
    cur = batch["code"]["sha"]
    prof = batch_profile(batch, pname)
    todo = _todo_runs(name, pname)
    by_sha: dict[str | None, list[str]] = {}
    for rid in todo:
        sha = (store.read_manifest(rid).get("code") or {}).get("sha") or cur
        by_sha.setdefault(sha, []).append(rid)
    info = _worker_jobs(name)
    unknown = [j for j in live if j not in info]
    if unknown:
        out(f"note: live workers {unknown} of {name} are in no batch record; counted as "
            f"workers of code {cur}")
    live_by_sha: dict[str | None, int] = {}
    for j in live:
        s = (info.get(j) or {}).get("sha") or cur
        live_by_sha[s] = live_by_sha.get(s, 0) + 1
    cap = prof.max_workers if workers is None else min(prof.max_workers, workers)
    total = len(live)
    for sha in [cur, *sorted((s for s in by_sha if s != cur), key=str)]:
        rids = by_sha.get(sha, [])
        b = batch if sha == cur else _code_batch(name, sha, pname)
        if b is None or pname not in b.get("profiles", {}):
            out(f"refuse     workers for {len(rids)} runs of {name} that ran code {sha} (for "
                f"example {rids[0]}): no batch of {name} with that code and profile {pname} "
                "has its snapshot on disk; they wait in todo")
            continue
        waits = [(r, w) for r in rids if (w := cannot_start_class(r))]
        if waits:
            # One line per class with its count and an example (round 17 item 4).
            for cls in [*WAIT_CLASSES, *sorted({w[0] for _r, w in waits} - set(WAIT_CLASSES))]:
                some = [(r, w[1]) for r, w in waits if w[0] == cls]
                if some:
                    out(f"wait       {len(some)} queued runs of {name} "
                        f"{WAIT_CLASSES.get(cls, 'cannot start yet')} "
                        f"({cls}; for example {some[0][0]}: {some[0][1]}); they stay in "
                        "todo, no workers for them")
            rids = [r for r in rids if r not in dict(waits)]
        stray = [r for r in rids if r not in by_id]
        if stray:
            out(f"note: {len(stray)} queued runs of {name} are not in its tranche file (for "
                f"example {stray[0]}); not counted (pm plan the tranche file that has them)")
            rids = [r for r in rids if r in by_id]
        bprof = batch_profile(b, pname)
        code_dir = REPO_ROOT if (dry_run and b is batch) else Path(b["code"]["snapshot"])
        bad = recheck_protocol_configs([by_id[r] for r in rids], code_dir)
        if bad:
            out(f"refuse     workers of code {sha} for {name}: {len(bad)} of its {len(rids)} "
                "queued runs would be planned differently by that code's driver")
            for line in bad[:5]:
                out(f"  - {line}")
            continue
        n_live = live_by_sha.get(sha, 0)
        want = math.ceil(len(rids) / bprof.k) if rids else 0
        need = max(0, min(want - n_live, cap - total))
        if rids or sha == cur:
            out(f"workers    {name} ({pname}, code {str(sha)[:12]}): {len(rids)} runs waiting, "
                f"K={bprof.k}, {n_live} live workers, submitting {need}")
        for _ in range(need):
            n0 += 1
            wname = worker_name(name, n0)
            fit = fit_window(bprof.time_min, bprof.min_time_min)
            args = sbatch_args(bprof, wname, fit, bprof.k)
            script = worker_script(b, name, pname)
            if dry_run:
                out("sbatch " + " ".join(shlex.quote(a) for a in args)
                    + f"   # window: {fit.describe()}")
                out("  # job script:\n" + "\n".join("  # " + ln for ln in script.splitlines()))
                job = None
            else:
                job = sbatch(args, script)
                out(f"submitted  {wname} job {job} (code {str(sha)[:12]}, batch {b['batch']}, "
                    f"window {fit.describe()})")
            add_job({"kind": "worker", "job": job, "name": wname, "profile": pname,
                     "k": bprof.k, "time_min": fit.time_min, "window": fit.action,
                     "sha": sha, "code_batch": b["batch"]})
            total += 1
    return n0


def _is_training_job(name: str) -> bool:
    if not name.startswith("pm-"):
        return False
    with contextlib.suppress(store.StoreError):
        return store.parse_run_id(name[len("pm-"):]).shape == "training"
    return False


def worker_name_re(tranche: str) -> re.Pattern:
    """Exactly this tranche's workers: tranche T2 does not own
    pm-worker-T2-panelB-first-3."""
    return re.compile(rf"^pm-worker-{re.escape(tranche)}-\d+$")


# ---------------------------------------------------------------------------
# The queue: claims
# ---------------------------------------------------------------------------

WORKER_LOCK = ".worker.lock"   # in claimed/<job>/: the one worker that owns it
LAUNCH_LOCK = "launch.lock"    # in queue/: the one pm launch running
PLAN_LOCK = "plan.lock"        # in queue/: the one pm plan (of a tranche) running


def _pid_alive(pid: Any) -> bool:
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except (PermissionError, OverflowError):
        return True
    except (TypeError, ValueError):
        return False
    return True


def _restart_count() -> str | None:
    """This Slurm job's start: SLURM_RESTART_COUNT, which Slurm sets only once
    the job has been requeued, so "0" for its first start; None outside
    Slurm."""
    if not os.environ.get("SLURM_JOB_ID"):
        return None
    return os.environ.get("SLURM_RESTART_COUNT") or "0"


def take_lock(path: Path, what: str, *, restart: str | None = None) -> dict:
    """Create the lock file ``path`` (``_create_exclusive``: host, pid, time,
    and for a worker the Slurm restart count) and return its record. A lock
    that exists is stale only when its process is gone on this host, or, with
    ``restart`` given, when it is an earlier start of the same Slurm job (a
    requeued job keeps its id and may land on another host); a stale lock is
    renamed aside and replaced. Otherwise LaunchError names its holder."""
    me = {"what": what, "host": socket.gethostname(), "pid": os.getpid(),
          "time": store.now_iso(), "restart": restart}
    for _ in range(5):
        if _create_exclusive(path, me):
            return me
        try:
            held = _read_json(path)
        except FileNotFoundError:
            continue
        except (OSError, ValueError) as exc:
            raise LaunchError(f"{what}: the lock {path} cannot be read ({exc}); remove it if "
                              "no such process runs") from None
        same_host = held.get("host") == me["host"]
        earlier = (restart is not None and held.get("restart") is not None
                   and str(held.get("restart")) != str(restart))
        if not ((same_host and not _pid_alive(held.get("pid"))) or earlier):
            raise LaunchError(f"{what}: {path} is held by pid {held.get('pid')} on "
                              f"{held.get('host')} since {held.get('time')}"
                              + (f" (restart {held.get('restart')})"
                                 if held.get("restart") is not None else "")
                              + "; remove the file if that process is gone")
        aside = path.with_name(f"{path.name}.stale.{me['host']}.{me['pid']}")
        try:
            os.rename(path, aside)
        except FileNotFoundError:
            continue
        try:
            moved = _read_json(aside)
        except (OSError, ValueError):
            moved = None
        if moved != held:
            # Another process replaced the stale lock first: put its lock back.
            if not _place(aside, path):
                with contextlib.suppress(OSError):
                    os.unlink(aside)
            continue
        with contextlib.suppress(OSError):
            os.unlink(aside)
    raise LaunchError(f"{what}: could not take the lock {path}")


def drop_lock(path: Path, rec: Mapping) -> None:
    """Remove the lock file ``path`` if it is still this process's."""
    with contextlib.suppress(OSError, ValueError):
        if _read_json(path) == dict(rec):
            path.unlink()


def claim_file(src: Path, dest: Path) -> bool:
    """Take ``src`` as ``dest`` (in the caller's own directory). ``src`` is
    renamed to ``dest``'s private name (``<dest>.moving``), which succeeds for
    one process only, and then placed at ``dest`` only if no file has that
    name (``_place``): a rename would replace one, and the queue would hold
    the run twice. Refused, the file goes back to ``src`` (or stays under the
    private name, with a message, if ``src`` was taken meanwhile). On NFS a
    retried rename can report ENOENT after it went through, so a missing
    source counts as a win when the private name exists."""
    private = dest.with_name(dest.name + MOVING)
    try:
        os.rename(src, private)
    except FileNotFoundError:
        if not private.exists():
            return False
    if _place(private, dest):
        return True
    back = _place(private, src)
    print(f"pm queue: {dest} exists already, so {src} was not claimed; "
          + ("it is back in place" if back else f"it is left at {private} for a person "
                                                "to sort out"),
          file=sys.stderr, flush=True)
    return False


# A queue file's outcome when a worker could not record the run's end in the
# store (``set_stopped``). The first refusal sends the file back to todo/ with
# the end it meant to record (PENDING_END in its "ended" history entry); the
# next worker records that end once the first worker's job is gone
# (END_RECORDED). A refusal there leaves the file in done/ for a person.
END_NOT_RECORDED = "end_not_recorded"
PENDING_END = "pending_end"
END_RECORDED = "end_recorded"
# The next worker's note that a pending end was for an earlier attempt than
# the store's last one, so it recorded the plain end instead (B7 round 16).
PENDING_DROPPED = "pending_end_dropped"


def _pending_end(rec: Mapping) -> dict | None:
    """The end a worker reaped a driver with and could not record (the
    PENDING_END of the queue file's last "ended" entry), or None: none, or
    the file was claimed again, the end recorded or dropped since."""
    for e in reversed(rec.get("history") or []):
        if e.get("event") in ("claimed", END_RECORDED, PENDING_DROPPED):
            return None
        if e.get("event") == "ended":
            p = e.get(PENDING_END)
            return dict(p) if isinstance(p, Mapping) else None
    return None


def _lifted_requeue(rec: Mapping) -> dict | None:
    """The queue file's "requeued" entry that ``pm launch --resume`` wrote
    when it lifted a person's stop (``lifted_stop``), if no end or plan came
    after it; None otherwise. ``Worker._plan_again`` names the stop in its
    reason from it (B7 round 17 item 8)."""
    for e in reversed(rec.get("history") or []):
        if e.get("event") == "requeued" and e.get("lifted_stop") is not None:
            return dict(e)
        if e.get("event") in ("ended", "planned_again", "rerun", "requeued", STOPPED):
            return None
    return None


def _last_running(m: Mapping) -> Mapping | None:
    """The manifest's last history entry that moved the run to running."""
    for e in reversed(m.get("history") or []):
        if e.get("status") == "running":
            return e
    return None


def _pending_attempt(m: Mapping, pending: Mapping) -> bool:
    """Whether the store's last attempt at the run (its last move to running)
    is the one ``pending`` is the end of. A pending end written since B7
    round 16 names that move (``attempt``: its time and job, as the worker
    read them when it reaped the driver); an older one is matched on the
    job alone. Without this a pending end landed on a later attempt that ran
    outside the queue: a person planned the run again and ran its driver by
    hand under another job (the round 15 review's probe). The heartbeat is
    no key: a driver run by hand, or in a test, may leave it without a job."""
    last = _last_running(m)
    if last is None:
        return False
    att = pending.get("attempt")
    if isinstance(att, Mapping):
        return last.get("time") == att.get("time") and last.get("job") == att.get("job")
    return last.get("job") is not None and str(last.get("job")) == str(pending.get("job"))


def _pending_in_store(m: Mapping, pending: Mapping) -> bool:
    """Whether the store already shows the end ``pending`` names: the worker's
    write went through although the store answered with an error (an NFS
    reply lost after the write). Its last entry that moves the run (note
    entries skipped) has the pending end's status, cause and reason, after
    the attempt the pending end is for."""
    moves = [e for e in m.get("history") or []
             if not any(k in e for k in store.NOTE_ENTRIES)]
    if not moves:
        return False
    last = moves[-1]
    return (last.get("status") == pending.get("status")
            and last.get("cause") == pending.get("cause")
            and last.get("reason") == pending.get("reason")
            and _pending_attempt(m, pending))


# How long set_stopped waits after its write before it reads the manifest
# again (B7 round 20 item 5): a hook's read-change-replace of the manifest
# takes milliseconds.
STOP_RECHECK_S = 0.2


def set_stopped(run_id: str, status: str, reason: str, cause: str, *,
                when: Sequence[str] = ("running",)) -> str | None:
    """Move run ``run_id`` to ``status`` (failed or killed) with ``cause``
    (store.END_CAUSES) if its manifest is in one of ``when``; nothing if it
    is not (its process recorded an end already). None when the end is
    recorded or there is nothing to record. A store that refuses the move,
    or a manifest that cannot be read, is never dropped: the message is
    printed on stderr and returned, and the caller keeps it with the run's
    queue file (B7 round 14; before, a refused move was silent and left the
    run running).

    The training's own manifest writes (its hook's set_status and
    record_checkpoint calls) can race this move by milliseconds: each reads
    the manifest, changes it and replaces it, so the later write drops the
    earlier one's change. So after its write this waits STOP_RECHECK_S,
    reads the manifest again and, if the move's history entry is gone while
    the run is still in one of ``when``, makes the move once more, saying so
    on stderr (B7 round 20 item 5, B4/B5 round 18's N3 interim; the lock
    that would close the race is the N3 design, not built). A run that left
    ``when`` meanwhile ended by its own process and is left alone."""
    try:
        if store.read_manifest(run_id)["status"] not in when:
            return None
        for attempt in (1, 2):
            entry = store.set_status(run_id, status, reason=reason, cause=cause)["history"][-1]
            time.sleep(STOP_RECHECK_S)
            m = store.read_manifest(run_id)
            kept = any(all(e.get(k) == entry.get(k) for k in ("status", "time", "reason"))
                       for e in m.get("history") or [])
            if kept or m["status"] not in when:
                return None
            if attempt == 1:
                print(f"pm queue: {run_id}'s move to {status} was lost to a concurrent write "
                      f"of its manifest (it reads {m['status']} again); making it once more",
                      file=sys.stderr, flush=True)
        msg = (f"could not mark {run_id} {status} (cause {cause}; {reason[:200]}): the move "
               "was lost to a concurrent write of its manifest twice")
        print(f"pm queue: {msg}", file=sys.stderr, flush=True)
        return msg
    except (store.StoreError, OSError, ValueError) as exc:
        msg = (f"could not mark {run_id} {status} (cause {cause}; {reason[:200]}): "
               f"{type(exc).__name__}: {exc}")
        print(f"pm queue: {msg}", file=sys.stderr, flush=True)
        return msg


MOVING = ".moving"            # a claim file's private name while its owner rewrites it
STAGING_STALE_S = 600.0       # a staging or local claim directory idle this long is dead


def _claim_files(d: Path) -> list[Path]:
    """The claim files in one claim directory, including any left under the
    private name by a process that died while moving it."""
    if not d.exists():
        return []
    return sorted([*d.glob("*.json"), *d.glob(f"*.json{MOVING}")])


def _claim_run_id(f: Path) -> str:
    name = f.name[:-len(MOVING)] if f.name.endswith(MOVING) else f.name
    return name[:-len(".json")]


def move_claim(path: Path, rec: Mapping, dest: Path) -> bool:
    """Write ``rec`` and move the claim file at ``path`` to ``dest`` (which
    may be ``path`` itself, to rewrite it in place), unless another process
    has taken the file. The file first moves to a private name in its own
    directory, which no other process looks for, so it is never recreated
    after another process moved it: returns False then. A ``dest`` that
    already exists (the queue would hold the run twice) is refused and the
    file stays where it was."""
    private = path if path.name.endswith(MOVING) else path.with_name(path.name + MOVING)
    if private != path:
        try:
            os.rename(path, private)
        except FileNotFoundError:
            print(f"pm queue: {path} was taken by another process; not rewritten",
                  file=sys.stderr, flush=True)
            return False
    if dest != path and dest.exists():
        if private != path:
            os.rename(private, path)
        print(f"pm queue: {dest} exists, so the queue would hold "
              f"{_claim_run_id(path)} twice; left at {path} for a person to sort out",
              file=sys.stderr, flush=True)
        return False
    _write_json(private, dict(rec))
    if dest == path:
        # In place: no other process uses this name in the owner's directory.
        os.replace(private, dest)
        return True
    if _place(private, dest):
        return True
    back = private != path and _place(private, path)
    print(f"pm queue: {dest} appeared while {_claim_run_id(path)} moved there, so the "
          "queue would hold it twice; "
          + (f"left at {path}" if back else f"left at {private}")
          + " for a person to sort out", file=sys.stderr, flush=True)
    return False


def return_claim(f: Path, why: str, me_dir: Path) -> bool:
    """Return one claimed run to ``todo/``. The file moves into ``me_dir``
    first, so only one process returns it; a run still marked running is
    marked killed with cause ``lost`` (its worker ended before its driver
    recorded an end, and no signal can be named). If the store refuses
    that, the message goes in the returned file's history; the next
    worker's ``_runnable`` tries again and leaves the run in done/ for a
    person if it is refused again."""
    rid = _claim_run_id(f)
    mine = f if f.parent == me_dir else me_dir / f"{rid}.json"
    if f.parent != me_dir:
        me_dir.mkdir(parents=True, exist_ok=True)
        if not claim_file(f, mine):
            return False
    err = set_stopped(rid, "killed", f"returned to the queue: {why}", "lost")
    try:
        rec = _read_json(mine)
    except (OSError, ValueError) as exc:
        print(f"pm queue: {mine} unreadable ({exc}); returned as it is", file=sys.stderr)
        rec = None
    if rec is None:
        return _place(mine, todo_dir() / f"{rid}.json")
    rec.setdefault("history", []).append({"event": "returned", "time": store.now_iso(),
                                          "why": why,
                                          **({END_NOT_RECORDED: err} if err else {})})
    return move_claim(mine, rec, todo_dir() / f"{rid}.json")


def _dir_idle_s(d: Path) -> float:
    """Seconds since anything in a claim directory last changed."""
    newest = 0.0
    with contextlib.suppress(OSError):
        newest = d.stat().st_mtime
        for f in d.iterdir():
            with contextlib.suppress(OSError):
                newest = max(newest, f.stat().st_mtime)
    return time.time() - newest


def _heartbeat_job_alive(run_id: str) -> tuple[bool, str]:
    """(whether the job a running run's heartbeat names may still hold it,
    that job): a Slurm job by its squeue state (``holding``), a staging or
    local claim directory by ``_named_dir_alive``, and no job as gone."""
    hb_job = str(_heartbeat(run_id).get("job") or "")
    alive = (holding(job_states([hb_job]).get(hb_job)) if is_job_id(hb_job)
             else _named_dir_alive(hb_job) if hb_job else False)
    return alive, hb_job


def _named_dir_alive(name: str) -> bool:
    """A claim directory with a staging or local name (never a Slurm job):
    alive while its worker's heartbeat is fresh (3 of its intervals) or
    while anything in it changed within STAGING_STALE_S."""
    hb = workers_dir() / name / store.HEARTBEAT
    with contextlib.suppress(OSError, ValueError, TypeError):
        h = _read_json(hb)
        every = float(h.get("every_s") or 60.0)
        if time.time() - float(h.get("unix") or 0.0) < 3 * every:
            return True
    return _dir_idle_s(claimed_dir(name)) < STAGING_STALE_S


def return_dead_claims(me: str, *, out: Callable[[str], None] = print) -> list[str]:
    """Return to ``todo/`` the claims of jobs Slurm no longer runs (ended,
    preempted, pending after a requeue) and this job's own earlier claims (a
    requeued job keeps its id). A job squeue cannot report on keeps its
    claims. A directory with a staging or local name is judged by its
    worker's heartbeat and its age (``_named_dir_alive``), never by squeue."""
    base = claimed_dir()
    if not base.exists():
        return []
    me_dir = claimed_dir(me)
    jobs = sorted(d.name for d in base.iterdir() if d.is_dir())
    others = [j for j in jobs if j != me]
    states = job_states([j for j in others if is_job_id(j)])
    unknown = sorted(j for j, st in states.items() if st == UNKNOWN_STATE)
    if unknown:
        out(f"pm worker: squeue could not report on jobs {unknown}; their claims stay")
    returned = []
    for j in jobs:
        if j == me:
            why = f"job {j} started again (requeued)"
        elif is_job_id(j):
            st = states.get(j)
            if holding(st):
                continue
            why = f"worker job {j} is {st or 'gone from squeue'}"
        else:
            if _named_dir_alive(j):
                continue
            why = f"claim directory {j} has been idle over {STAGING_STALE_S:.0f} s"
        for f in _claim_files(base / j):
            if return_claim(f, why, me_dir):
                returned.append(_claim_run_id(f))
                out(f"returned   {_claim_run_id(f)} to todo ({why})")
        if j != me:
            with contextlib.suppress(OSError):
                if not _claim_files(base / j):
                    (base / j / WORKER_LOCK).unlink()
            with contextlib.suppress(OSError):
                (base / j).rmdir()
    return returned


def return_dead_claims_staged(who: str, *, out: Callable[[str], None] = print) -> list[str]:
    """``return_dead_claims`` for a process that holds no claims of its own
    (pm launch, pm worker --return-dead): it stages returns in a private
    directory, which it removes afterwards."""
    stage = f"{who}-{socket.gethostname()}-{os.getpid()}"
    try:
        return return_dead_claims(stage, out=out)
    finally:
        d = claimed_dir(stage)
        if d.exists():
            left = _claim_files(d)
            if left:
                out(f"pm queue: {len(left)} claims stay in {d} (see the messages above)")
            else:
                d.rmdir()


# ---------------------------------------------------------------------------
# The worker
# ---------------------------------------------------------------------------

# Reruns after a driver dies by a signal with no stop (an OOM kill, a bad
# GPU), and stops at a worker's time limit (runbook §9: at most twice). The
# worker's own count, kept in the queue file. The store's KILL_LIMIT (6) caps
# every move of a protocol run from killed to planned, preemptions included,
# which the worker does not count (store round 13 item 2).
MAX_CRASHES = 2
TOO_LONG = "longer than a worker's time limit"


def classify_run_end(rc: int, status: str | None, *, stop: str | None,
                     crashes: int) -> tuple[str, str, str | None]:
    """(where the queue file goes, outcome, the status to mark) after a
    driver exits. ``status`` is the manifest's afterwards; ``stop`` is why the
    worker was stopping its drivers (None, "time limit", or a signal or error).

    complete: done. failed (the driver's code error, or marked TOO_LONG by
    the worker): done, never rerun by a worker; ``Worker._finish`` returns
    a ``parent_end`` (its parent retired or wrote again the file it read)
    to todo instead, and a run still planned whose start the store refused
    (``store.refuse_start``) too. Stopped at the worker's time
    limit: outcome timed_out, which counts with the crashes, back to todo
    until MAX_CRASHES and then done (the worker marked the run failed before
    stopping it, ``Worker._stop_children``). Stopped for a signal (Slurm
    preempting or ending the job) or an error: back to todo, not counted.
    Otherwise a driver that died by a signal crashed: back to todo (another
    worker reruns it) until MAX_CRASHES, then done. A manifest still running
    is marked killed after a signal and failed after any other exit. Planned
    or no manifest and no signal: the driver refused before starting; done.
    Killed with no signal and no stop: the driver refused a killed run (B6's
    driver never plans one again; the worker plans it again before starting
    the driver, so only a race gets here). It goes to done as refused, so it
    never cycles between todo and a driver that refuses it. A manifest still
    running while the worker was stopping its drivers (``stop`` set) is a stop
    whatever the exit code: a second SIGTERM (Slurm's own, then the worker's)
    can end a driver while it writes its killed record, so it exits 1 with the
    run still running. It is marked killed and goes back to todo, as a
    stopped run does (at the time limit, as timed_out). The same holds for a
    run still planned, or with no manifest the worker can read, while the
    worker was stopping: the stop ended its driver before it started the
    run, so it goes back to todo unmarked, not to done as refused (B7 round
    13).
    """
    by_signal = rc < 0 or rc in (128 + signal.SIGKILL, 128 + signal.SIGTERM)
    if status == "complete":
        return "done", "complete", None
    if status == "failed":
        return "done", "failed", None
    mark = "killed" if status == "running" else None
    if status == "killed" or by_signal or (stop and status in ("running", "planned", None)):
        if stop == "time limit":
            return ("todo" if crashes + 1 <= MAX_CRASHES else "done"), "timed_out", mark
        if stop:
            return "todo", "killed", mark
        if status == "killed" and not by_signal:
            return "done", "refused", None
        if status == "killed":
            return "todo", "killed", None
        return ("todo" if crashes + 1 <= MAX_CRASHES else "done"), "crashed", mark
    if status == "running":
        return "done", "failed", "failed"
    return "done", "refused", None


def _timed_out_end(e: Mapping) -> bool:
    """A queue file's "ended" entry for a stop at a worker's time limit:
    outcome timed_out, or end_not_recorded whose pending end was timed_out
    (``_finish`` writes the second when the store refused the stop's end)."""
    if e.get("event") != "ended":
        return False
    if e.get("outcome") == "timed_out":
        return True
    p = e.get(PENDING_END)
    return (e.get("outcome") == END_NOT_RECORDED and isinstance(p, Mapping)
            and p.get("outcome") == "timed_out")


@dataclass
class _Child:
    run_id: str
    proc: subprocess.Popen
    log: Any
    path: Path
    rec: dict
    started: float
    n_history: int = 0          # the manifest's history entries before the driver ran
    stop_sent: bool = False     # SIGTERM sent for a person's stop (pm stop)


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
                     done=len(self.records), claimed=len(_claim_files(self.dir)),
                     seconds_left=round(self.end_time - time.time()), **_gpu_stats())

    # -- claims -----------------------------------------------------------

    def _to(self, path: Path, rec: dict, where: str) -> bool:
        dest = (done_dir() if where == "done" else todo_dir()) / f"{_claim_run_id(path)}.json"
        return move_claim(path, rec, dest)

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
                if move_claim(mine, rec, mine):
                    return mine, rec
        return None

    def _runnable(self, rid: str, mine: Path, rec: dict) -> bool:
        """Check a claimed run before starting it; one that cannot run here
        goes to done (finished or failed) or back to todo (another code, or
        another job still holds it)."""
        try:
            m = store.read_manifest(rid)
        except (store.StoreError, ValueError) as exc:
            rec["outcome"] = "refused"
            rec.setdefault("history", []).append(
                {"event": "refused", "time": store.now_iso(), "why": str(exc)})
            self._to(mine, rec, "done")
            return False
        st = m["status"]
        stop = person_stop(rid)
        if stop is not None and st == "complete":
            # It completed before the stop reached it: complete, and the
            # stop is moot (B7 round 17 item 7).
            moot_stop(rid, f"it was complete when worker {self.job} claimed it")
            stop = None
        if stop is not None:
            # A person stopped it (pm stop): to done/, never started. A run
            # still running whose job is gone ends killed with the stop, and
            # a signal end recorded after the stop reads stopped (round 17).
            if st == "running":
                alive, _hb_job = _heartbeat_job_alive(rid)
                if alive:
                    self.skip.add(rid)
                    self._to(mine, rec, "todo")
                    return False
            err = (end_stopped(rid, stop, job=self.job)
                   if st in ("running", "killed") else None)
            rec["outcome"] = STOPPED
            rec.setdefault("history", []).append(
                {"event": STOPPED, "time": store.now_iso(), "job": self.job,
                 "why": stop_reason(stop), **({END_NOT_RECORDED: err} if err else {})})
            self.out(f"stopped    {rid}: {stop_reason(stop)}")
            self._to(mine, rec, "done")
            return False
        hold = queue_hold(rid, m)
        if hold:
            self.out(f"leave      {rid}: {hold}")
            self.skip.add(rid)
            self._to(mine, rec, "todo")
            return False
        if st == "complete" or (st == "failed" and not parent_end(m)):
            rec["outcome"] = st
            rec.setdefault("history", []).append(
                {"event": "skipped", "time": store.now_iso(), "why": f"manifest is {st}"})
            self._to(mine, rec, "done")
            return False
        if st == "running":
            alive, hb_job = _heartbeat_job_alive(rid)
            if alive:
                self.skip.add(rid)
                self._to(mine, rec, "todo")
                return False
            pending = _pending_end(rec)
            if pending is not None and not _pending_attempt(m, pending):
                # The store's last attempt is not the one the pending end is
                # for (planned again and run outside the queue): its end is
                # not this attempt's, so record the plain one (B7 round 16).
                last = _last_running(m) or {}
                dropped = (f"the pending end of worker {pending.get('job')} is for an "
                           f"earlier attempt: the store's last move to running "
                           f"({last.get('time')}) names job {last.get('job') or 'none'}")
                rec.setdefault("history", []).append(
                    {"event": PENDING_DROPPED, "time": store.now_iso(), "job": self.job,
                     "why": dropped, "pending": pending})
                self.out(f"note       {rid}: {dropped}; recording the plain end")
                pending = None
            if pending is not None:
                # A worker reaped the driver and could not record its end:
                # record that end, not a plain "found running".
                status, cause = pending["status"], pending["cause"]
                reason = (f"{pending['reason']} (recorded by pm worker {self.job}: worker "
                          f"{pending['job']} could not)")
            else:
                status, cause = "killed", "lost"
                reason = f"found running in the queue; its job {hb_job or '?'} is gone"
            err = set_stopped(rid, status, reason, cause)
            if err:
                # Still running as far as the store knows: a person decides.
                rec["outcome"] = END_NOT_RECORDED
                rec.setdefault("history", []).append(
                    {"event": END_NOT_RECORDED, "time": store.now_iso(), "job": self.job,
                     "why": err})
                self.out(f"refused    {rid}: {err}")
                self._to(mine, rec, "done")
                return False
            if pending is not None:
                rec.setdefault("history", []).append(
                    {"event": END_RECORDED, "time": store.now_iso(), "job": self.job,
                     "status": status, "cause": cause})
                if pending["to"] == "done":
                    # Where the queue file would have gone had the end been
                    # recorded then: a failed driver, or its last allowed crash.
                    rec["outcome"] = pending["outcome"]
                    self.out(f"recorded   {rid}: {status} ({cause}), {pending['outcome']}")
                    self._to(mine, rec, "done")
                    return False
                m = store.read_manifest(rid)
        elif st == "killed":
            pending = _pending_end(rec)
            if pending is not None and _pending_in_store(m, pending):
                # The refused write went through after all (the store shows
                # the pending end): the end is recorded, and the file goes
                # where it would have gone. A last allowed crash goes to done,
                # not back to a rerun (B7 round 16).
                rec.setdefault("history", []).append(
                    {"event": END_RECORDED, "time": store.now_iso(), "job": self.job,
                     "status": pending["status"], "cause": pending["cause"],
                     "found": f"in the store already: worker {pending.get('job')}'s write "
                              "went through although the store answered with an error"})
                if pending["to"] == "done":
                    rec["outcome"] = pending["outcome"]
                    self.out(f"recorded   {rid}: {pending['status']} ({pending['cause']}) "
                             f"was in the store already, {pending['outcome']}")
                    self._to(mine, rec, "done")
                    return False
        sha = (m.get("code") or {}).get("sha")
        mine_sha = (self.code or {}).get("sha")
        if sha and mine_sha and sha != mine_sha:
            self.out(f"skip       {rid}: it ran code {sha}, this worker runs {mine_sha}")
            self.skip.add(rid)
            self._to(mine, rec, "todo")
            return False
        wait = parent_wait(rid, m, rec)
        if wait:
            # Before planning a killed or parent_end run again: a wait
            # costs no resubmission.
            self.out(f"wait       {rid}: {wait}; it stays in todo")
            self.skip.add(rid)
            self._to(mine, rec, "todo")
            return False
        return self._plan_again(rid, mine, rec)

    def _plan_again(self, rid: str, mine: Path, rec: dict) -> bool:
        """Plan a killed run again before its driver starts: B6's driver never
        plans a stopped run again, and the store wants the reason. A killed
        run is an infrastructure stop (preemption, a time limit, a dead node
        or worker), which a worker reruns (runbook §8.3, §9). So is a run
        that ended failed because of its parent (``parent_end``: it retired
        or wrote again the file the run read); ``_runnable`` gets here only
        once the parent records the file. Any other failed run never reaches
        here. The store refuses a resubmission past its cap (KILL_LIMIT for
        a killed protocol run, RESUBMIT_LIMIT for a failed one; a superseded
        run is not counted): the run then goes to done as refused."""
        try:
            m = store.read_manifest(rid)
        except (store.StoreError, ValueError):
            return True
        lifted = _lifted_requeue(rec)
        lift = (f"{lifted.get('by')} lifted the stop at {lifted.get('time')} "
                f"({lifted.get('why')})" if lifted else None)
        cause = store.end_cause(m)
        if m["status"] == "killed" and cause == STOPPED:
            # B7 round 17 item 8: a person stopped it and a person lifted
            # the stop (pm launch --resume); not an infrastructure stop.
            reason = (f"pm worker {self.job} plans it again after a person's stop: it was "
                      f"killed by pm stop ({str(m.get('reason'))[:200]})"
                      + (f", and {lift}" if lift else ""))
        elif m["status"] == "killed" and lift:
            # B7 round 18 N1: killed before the stop (its cause is not
            # stopped but signal, say, which counts toward KILL_LIMIT), then
            # a person's stop and its lift. The stop did not kill it.
            reason = (f"pm worker {self.job} reruns it: it was killed "
                      f"({str(m.get('reason'))[:200]}, cause {cause}) before a person's "
                      "stop, an infrastructure stop that a worker reruns (runbook §8.3, §9); "
                      f"{lift}")
        elif m["status"] == "killed":
            reason = (f"pm worker {self.job} reruns it: it was killed "
                      f"({str(m.get('reason'))[:200]}), an infrastructure stop that a "
                      "worker reruns (runbook §8.3, §9)")
        elif parent_end(m):
            tid, name, again = parent_training(rid, m, rec), _read_name(m, rec), ""
            with contextlib.suppress(store.StoreError, OSError, ValueError, KeyError,
                                     TypeError):
                if name and store.recorded_checkpoint(store.read_manifest(tid), name):
                    again = f"; its parent {tid} records {name} again"
            reason = (f"pm worker {self.job} reruns it on its parent's file: it ended "
                      f"failed with cause {parent_end(m)} ({str(m.get('reason'))[:300]}), "
                      f"a parent-side end, not its own failure{again}")
        else:
            return True
        try:
            # Never beyond_limit: going past the limit is a person's decision.
            store.plan_run(rid, m["kind"], replan_fields(m), reason=reason)
        except (store.StoreError, ValueError) as exc:
            rec["outcome"] = "refused"
            rec.setdefault("history", []).append(
                {"event": "refused", "time": store.now_iso(), "job": self.job,
                 "why": str(exc)})
            self.out(f"refused    {rid}: {exc}")
            self._to(mine, rec, "done")
            return False
        rec.setdefault("history", []).append(
            {"event": "planned_again", "time": store.now_iso(), "job": self.job,
             "reason": reason})
        return True

    # -- children ---------------------------------------------------------

    def _start(self, mine: Path, rec: dict) -> None:
        rid = rec["run_id"]
        pinned = False
        before = store.read_manifest(rid)
        previous = before.get("code")
        if (self.code or {}).get("sha") and not (previous or {}).get("sha"):
            store.record_code(rid, self.code)
            pinned = True
        try:
            ldir = worker_log_dir(self.job)
            ldir.mkdir(parents=True, exist_ok=True)
            log = ldir / f"{rid}.log"
            with contextlib.suppress(OSError):
                store.link_log(paths.run_dir(rid), log)
            # A protocol run's queue record sets no TRAINER_ENV name, so none
            # comes from the submitting shell either (B7 round 16).
            env = _without_trainer_env(dict(
                os.environ, PYTHONUNBUFFERED="1", OMP_NUM_THREADS=str(self.threads),
                MKL_NUM_THREADS=str(self.threads)))
            cmd = [sys.executable, "-m", rec["module"], *rec["args"], "--log", str(log)]
            fh = open(log, "a")
            fh.write(f"# pm worker {self.job} on {socket.gethostname()} at "
                     f"{store.now_iso()}: {' '.join(shlex.quote(c) for c in cmd)}\n")
            fh.flush()
            proc = subprocess.Popen(cmd, cwd=str(REPO_ROOT), env=env, stdout=fh,
                                    stderr=subprocess.STDOUT)
        except BaseException:
            if pinned:
                unrecord_code(rid, self.code, previous)
            raise
        self.running[rid] = _Child(rid, proc, fh, mine, rec, time.time(),
                                   len(before.get("history") or []))
        self.out(f"started    {rid} (pid {proc.pid}, log {log})")

    def _finish(self, c: _Child, rc: int) -> None:
        c.log.close()
        try:
            m = store.read_manifest(c.run_id)
            status = m["status"]
        except (store.StoreError, ValueError):
            m, status = None, None
        crashes = int(c.rec.get("crashes", 0))
        where, outcome, mark = classify_run_end(rc, status, stop=self.stop_reason,
                                                crashes=crashes)
        extra = {}
        stop = person_stop(c.run_id)
        if stop is not None and status == "complete":
            # The driver completed before the stop reached it: the run reads
            # complete, and the stop is moot (B7 round 17 item 7).
            moot_stop(c.run_id, f"its driver completed under worker {self.job}")
            extra["stop_moot"] = stop_reason(stop)
            stop = None
        if stop is not None:
            # A person stopped it (pm stop; _signal_stopped sent the SIGTERM):
            # done/, no crash counted, and a run its driver left running ends
            # killed with the stop's reason (B7 round 16). A driver that
            # recorded the stop's SIGTERM as killed, cause signal, has that
            # end relabelled stopped, so it counts toward no cap (round 17
            # item 10).
            where, outcome = "done", STOPPED
            mark = "killed" if status == "running" else None
            extra["stopped"] = stop_reason(stop)
            if status == "killed":
                relabel = end_stopped(c.run_id, stop, sent=c.stop_sent, job=self.job)
                if relabel:
                    extra["stop_not_relabeled"] = relabel
        elif outcome == "failed" and parent_end(m):
            # Not a code error: its parent retired or wrote again the file it
            # read. It waits in todo until the parent records the file
            # (parent_wait), then a worker plans it again (_plan_again).
            where, outcome = "todo", parent_end(m)
            self.skip.add(c.run_id)
        elif outcome == "failed" and store.end_cause(m) == "refused":
            # A check refused the run (its start START_REFUSALS times and
            # once more, or later): only a person plans it again.
            outcome = "refused"
        refused_starts = [e for e in ((m or {}).get("history") or [])[c.n_history:]
                          if "start_refused" in e]
        if where == "done" and outcome == "refused" and status == "planned" and \
                refused_starts:
            # The driver's move to running was refused and logged
            # (store.refuse_start); the run stays planned for the next start
            # to try again, in another worker.
            where, outcome = "todo", "start_refused"
            extra["start_refused"] = refused_starts[-1]["start_refused"]
            self.skip.add(c.run_id)
        if where == "done" and outcome == "refused" and status != "failed":
            wait = parent_wait(c.run_id, m, c.rec)
            if wait:
                # The driver refused because the parent stopped or was planned
                # again after this worker checked it: the run waits in todo.
                # Not a run the store failed (cause refused): a person
                # plans that one again.
                where, outcome = "todo", "parent_waits"
                self.skip.add(c.run_id)
        err = end = None
        if mark == "killed" and stop is not None:
            end = ("killed", stop_cause(), stop_reason(stop))
        elif mark == "killed":
            end = ("killed", "signal", f"the driver died with exit {rc} (signal or kill) under "
                   f"worker job {self.job}")
        elif mark == "failed":
            end = ("failed", "lost", f"the driver exited {rc} without recording an end; see "
                   f"{paths.run_dir(c.run_id) / 'log'}")
        if end is not None:
            err = set_stopped(c.run_id, end[0], end[2], end[1])
        counted = outcome
        if err:
            # The store still has the run running (a transient NFS error, say).
            # Back to todo, as return_claim does, with the end this worker
            # meant to record and where the file would have gone; the next
            # worker that finds the run running with this job gone records
            # that end (_runnable, _pending_end), and a second refusal leaves
            # it in done/ for a person (B7 round 15).
            extra[END_NOT_RECORDED] = err
            # The attempt this end is for: the driver's move to running, as
            # the store has it, so the next worker records the end only on
            # that attempt (_pending_attempt).
            run = next((e for e in reversed(((m or {}).get("history") or [])[c.n_history:])
                        if e.get("status") == "running"), None)
            extra[PENDING_END] = {"status": end[0], "cause": end[1], "reason": end[2],
                                  "job": self.job, "to": where, "outcome": outcome,
                                  "attempt": None if run is None else
                                  {"time": run.get("time"), "job": run.get("job")}}
            where, outcome = "todo", END_NOT_RECORDED
            self.skip.add(c.run_id)
            self.out(f"refused    {c.run_id}: {err}")
        if counted in ("crashed", "timed_out"):
            c.rec["crashes"] = crashes + 1
        if counted == "crashed":
            # Another worker reruns it: a cgroup OOM kill or a bad GPU would
            # recur in this job.
            self.skip.add(c.run_id)
        if m is not None and m.get("env_steps"):
            self.env_steps_done += int(m["env_steps"])
        c.rec["outcome"] = outcome
        c.rec.setdefault("history", []).append(
            {"event": "ended", "time": store.now_iso(), "job": self.job, "rc": rc,
             "outcome": outcome, "seconds": round(time.time() - c.started, 1),
             "log": str(worker_log_dir(self.job) / f"{c.run_id}.log"), **extra})
        del self.running[c.run_id]
        self.records.append({"run_id": c.run_id, "rc": rc, "outcome": outcome, "to": where,
                             "seconds": round(time.time() - c.started, 1)})
        self._to(c.path, c.rec, where)
        self.out(f"ended      {c.run_id}: exit {rc}, {outcome}, to {where}")
        self._write_record("running")

    def _reap(self) -> None:
        for c in list(self.running.values()):
            rc = c.proc.poll()
            if rc is not None:
                self._finish(c, rc)

    def _signal_stopped(self) -> None:
        """SIGTERM, once, each driver whose run a person stopped (pm stop):
        the driver records its killed end as it does for any SIGTERM, and
        ``_finish`` sends the queue file to done/ (B7 round 16)."""
        for c in self.running.values():
            if c.stop_sent or person_stop(c.run_id) is None:
                continue
            c.stop_sent = True
            with contextlib.suppress(ProcessLookupError):
                c.proc.send_signal(signal.SIGTERM)
            self.out(f"stopping   {c.run_id}: a person stopped it (pm stop); SIGTERM sent")

    def _mark_too_long(self, c: _Child) -> None:
        """Before the time-limit stop that is a run's last allowed one, mark
        it failed: the store has no killed-to-failed step, and the driver's
        own SIGTERM record would be killed. The cause is ``refused``: a run
        that does not fit a worker's time limit is the worker's refusal, not
        a signal's end, so a watchdog resubmitting by cause leaves it alone
        (coordinator, B7 round 15; ``signal`` would have been the only
        failed run with that cause). A refused move is reported
        (``set_stopped``); the run then ends as the stop leaves it, and
        ``_finish`` sends it to done after its last allowed stop either way.
        The reason counts the time-limit stops alone (the queue file's
        timed_out ends, those whose end the store refused included,
        ``_timed_out_end``, and this one); ``crashes`` counts them with the
        crashes."""
        crashes = int(c.rec.get("crashes", 0))
        stops = 1 + sum(1 for e in c.rec.get("history") or [] if _timed_out_end(e))
        err = set_stopped(c.run_id, "failed",
                          f"{TOO_LONG}: its driver reached the time limit of a worker job "
                          f"{stops} times (the last {self.job}), and a run is rerun at most "
                          f"{MAX_CRASHES} times after time-limit stops and crashes together "
                          f"({crashes} before this stop)", "refused",
                          when=("planned", "running"))
        if err:
            self.out(f"note       {c.run_id}: {err}")

    def _stop_children(self) -> None:
        """Stop every driver: SIGTERM, up to term_wait_s for their own
        records, then SIGKILL. A driver whose end cannot be recorded (an
        error in _finish) keeps its claim file, which _return_left returns."""
        if self.stop_reason == "time limit":
            for c in self.running.values():
                if int(c.rec.get("crashes", 0)) + 1 > MAX_CRASHES:
                    self._mark_too_long(c)
        for c in self.running.values():
            if c.proc.poll() is None:
                with contextlib.suppress(ProcessLookupError):
                    c.proc.send_signal(signal.SIGTERM)
        deadline = time.time() + self.term_wait_s
        while time.time() < deadline and any(c.proc.poll() is None
                                             for c in self.running.values()):
            time.sleep(0.2)
        for c in list(self.running.values()):
            if c.proc.poll() is None:
                with contextlib.suppress(ProcessLookupError):
                    c.proc.kill()
            rc = c.proc.wait()
            try:
                self._finish(c, rc)
            except Exception as exc:          # noqa: BLE001 -- reported; the claim is returned
                print(f"pm worker {self.job}: recording the end of {c.run_id} failed: "
                      f"{type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
                self.running.pop(c.run_id, None)

    def _return_left(self) -> None:
        for f in _claim_files(self.dir):
            return_claim(f, f"worker job {self.job} stopped ({self.stop_reason or 'done'})",
                         self.dir)

    # -- the loop ---------------------------------------------------------

    def run(self) -> int:
        # One worker per claim directory: a second `pm worker` with the same
        # job id (inside one salloc, say) would return the first one's claims
        # and mark its live runs killed. It refuses before touching anything.
        self.dir.mkdir(parents=True, exist_ok=True)
        lock_path = self.dir / WORKER_LOCK
        lock = take_lock(lock_path, f"pm worker {self.job}", restart=_restart_count())
        try:
            return self._run()
        finally:
            drop_lock(lock_path, lock)
            with contextlib.suppress(OSError):
                self.dir.rmdir()

    def _run(self) -> int:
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
                self._signal_stopped()
                if time.time() >= next_end_check:
                    t = job_end_time(self.job if is_job_id(self.job) else None)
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
        except BaseException as exc:
            why = f"error: {type(exc).__name__}: {exc}"
            self.stop_reason = self.stop_reason or why
            raise
        finally:
            # Each step runs even if an earlier one fails (the NFS error that
            # ended the loop may recur); every failure is reported.
            for step in (self._stop_children, self._return_left, self.hb.stop_thread,
                         lambda: self._beat("exited", force=True),
                         lambda: self._write_record(f"exited: {why}")):
                try:
                    step()
                except Exception as exc:      # noqa: BLE001 -- reported, then the next step
                    print(f"pm worker {self.job}: while exiting: {type(exc).__name__}: "
                          f"{exc}", file=sys.stderr, flush=True)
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
        for flag, given in (("--fresh", args.fresh), ("--beyond-limit", args.beyond_limit),
                            ("--supersede-dependents", args.supersede_dependents),
                            ("--recode", args.recode)):
            if given and not args.rerun:
                raise LaunchError(f"{flag} goes with --rerun RUN_ID")
        if args.recode and args.fresh:
            raise LaunchError("--recode keeps the run's resume point, so it does not go with "
                              "--fresh")
        if args.recode:
            for rid in args.rerun:
                recode(rid, args.reason or "", beyond_limit=args.beyond_limit,
                       supersede_dependents=args.supersede_dependents)
            return 0
        if args.rerun:
            for rid in args.rerun:
                rerun(rid, args.reason or "", fresh=args.fresh,
                      beyond_limit=args.beyond_limit,
                      supersede_dependents=args.supersede_dependents)
            return 0
        if not args.tranche:
            raise LaunchError("pm plan needs a tranche's YAML file, or --rerun RUN_ID")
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


def _cmd_stop(args) -> int:
    try:
        return stop_run(args.run_id, args.reason or "")
    except (LaunchError, store.StoreError) as exc:
        print(f"pm stop: {exc}", file=sys.stderr)
        return 1


def _cmd_finish(args) -> int:
    try:
        return finish_run(args.run_id, args.reason or "")
    except (LaunchError, store.StoreError) as exc:
        print(f"pm finish: {exc}", file=sys.stderr)
        return 1


def _cmd_worker(args) -> int:
    me = os.environ.get("SLURM_JOB_ID") or args.job_id or f"local-{socket.gethostname()}-{os.getpid()}"
    try:
        if args.return_dead:
            return_dead_claims_staged("returner")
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
                        "failure, or a superseded protocol run on its parent's new "
                        "attempt (needs --reason)")
    p.add_argument("--reason", help="why the run is rerun; logged in its manifest")
    p.add_argument("--fresh", action="store_true",
                   help="with --rerun, for a training: start it over from update 0; the "
                        "store sets each save_dir's resume/ aside (renamed, never "
                        "deleted) and logs why, and retires its recorded checkpoints")
    p.add_argument("--beyond-limit", action="store_true",
                   help="with --rerun: plan again a run already resubmitted "
                        f"{store.RESUBMIT_LIMIT} times after it stopped (the runbook §9 "
                        "limit); a person's decision, logged with who and when (no "
                        "automatic path passes it)")
    p.add_argument("--supersede-dependents", action="store_true",
                   help="with --rerun, for a training: go ahead although protocol runs "
                        "read checkpoints this plan retires (a fresh plan, or a re-plan with "
                        "no resume point); those runs are superseded, and each is planned "
                        "again on the new attempt with pm plan --rerun. Logged with who and "
                        "when")
    p.add_argument("--recode", action="store_true",
                   help="with --rerun, for a planned, failed or killed training whose "
                        "recorded code freezes a contract other than the store's (after "
                        "pm contract reinstall, that code can no longer start it): move it "
                        "to this tree's code, when this tree plans it to the same config "
                        "hash. A failed or killed run is planned again first; the resume "
                        "point is kept. Logged with both shas, who and when (B7 round 22)")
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
                        "did not end with LINK_DONE, or a chain whose last link ended "
                        "before it started (cancelled, or its node failed), or lift a "
                        "person's pm stop of a training (recording its pm resume mark if "
                        "the stop killed it; a failed training still needs pm resume) or "
                        "of a protocol run (requeued)")
    l.set_defaults(func=_cmd_launch)
    s = subparsers.add_parser("stop", help="record a person's decision to abandon a run, "
                              "then cancel its live link (a training, which ends killed: "
                              "the store tests none of its checkpoints until it is "
                              "resumed) or have its worker stop its driver (a protocol "
                              "run); pm finish ends a training early with testable "
                              "checkpoints")
    s.add_argument("run_id")
    s.add_argument("--reason", required=True, help="why it is stopped; logged")
    s.set_defaults(func=_cmd_stop)
    f = subparsers.add_parser("finish", help="record a person's decision to end a training "
                              "early, complete (its resume point and navigate_final.pt), at "
                              "the first update boundary at or past the environment steps "
                              "its heartbeat showed; refused for the contract kinds that pin "
                              "their stop, for code before the counted request "
                              "(FINISH_SINCE), for a failed or killed training with no "
                              "resume point and for a training with a pm stop and no resume "
                              "point")
    f.add_argument("run_id")
    f.add_argument("--reason", required=True, help="why it ends now; logged")
    f.set_defaults(func=_cmd_finish)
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
