"""The watchdog (B8; runbook §9, §5.2, §5.3): stalls, waits, ends, records.

    scripts/pm watchdog [--once] [--dry-run]       # one pass, from a login node or a job
    scripts/pm watchdog --loop [--every 600]       # inside its own job, every 10 minutes
    scripts/pm watchdog --submit [--snapshot DIR]  # submit that job (1 CPU, 2 GB, 6 h)
        [--partition pi_fiete,ou_bcs_normal --time-min 360]   # the defaults
        [--widen-pi-evelina9]                      # off by default: Jack decides
    scancel --name=pm-watchdog -u $USER            # stop the job and its pending successor
    scripts/pm status                              # summary of status/status.json
    scripts/pm ledger                              # GPU-hours by thread against allocation
    scripts/pm_watchdog.py ...                     # the same as `scripts/pm watchdog ...`

Each pass reads squeue once and acts only on the launcher's own jobs in this
store (PM_ROOT). A job is the launcher's when its name is exactly one the
launcher gives and its job id is in this store's records:

- ``pm-<run_id>``, a training link: the run id parses as a training id, the
  run is in this store, and the run's chain log records a ``submitted``
  event with this job id;
- ``pm-worker-<tranche>-<n>``: a batch record of this store lists the job
  id as a worker with this name.

Every other job is left alone, whatever its name: Jack's ``pm-build-*`` and
``pm-smoke-*`` jobs, other sessions' jobs, a hand-submitted job with a
launcher name, another store's jobs and other users' jobs. ``status.json``
lists the ``pm-`` names it left alone, and why.

1. Pending jobs (``_pending``).
   - Pending over PENDING_WIDEN_S for Priority or Resources: the partitions
     of the job's profile ``overflow`` that it does not list yet are added
     (``scontrol update Partition``), and pi_evelina9 only with
     --widen-pi-evelina9. The launcher's lists are kept and only added to:
     workers already list ou_bcs_low, mit_preemptable and mit_normal_gpu.
   - A job whose time limit, started now (or at its begin time), would
     cross the maintenance window is shortened with the launcher's
     ``fit_window`` (``scontrol update TimeLimit``). The check uses the
     arithmetic, not the reason: ReqNodeNotAvail also comes from backfill
     holds, and a job held that way whose limit does not cross the window
     is left alone. One too short to shorten waits; Slurm starts it after
     the window.
   - QOS and association caps (QOSMaxGRESPerUser and the like) need nothing.
   - DependencyNeverSatisfied: cancelled and reported for a person.
   - The exclude list (below) is added to each pending job's ExcNodeList,
     and a node lifted from the list leaves the ExcNodeList of every pending
     job the watchdog put it in.
2. Running jobs (``stall_reason``). A job is stalled when
   - its heartbeat (a link's run heartbeat, a worker's job heartbeat,
     written by this job) is older than HEARTBEAT_STALE_S, or it has written
     none that long after it started;
   - a training's update and environment steps stay the same across
     heartbeats spanning more than ``progress_window_s`` (40 min for
     train-ictx, 20 min for train-iw; not the decode pretraining, which
     beats (0, 0) at every step);
   - a training's environment steps over the last RATE_WINDOW_S stay under
     RATE_FRACTION of its kind's rate (``status/rates.json`` from gate G2, by
     contract kind and arena count; no file or no rate, no rule);
   - a training's GPU utilisation stays under GPU_LOW_PCT across
     GPU_CANCEL_READINGS readings or more spanning GPU_CANCEL_S, with its
     update and steps the same across them. Under GPU_LOW_PCT for GPU_LOW_S
     shows in status.json and cancels nothing (healthy rollout-bound links
     read low). Workers have neither GPU rule (the protocol driver is
     CPU-bound, B6 measured 97% of one CPU and 0.6 GB of GPU).
   A stalled job is cancelled, except in a first pass; its end is then
   handled as any other (3). A node where heartbeat or progress stalls of
   NODE_STALLS different runs happened within a day goes on
   ``status/exclude_nodes.json`` for two days, and a person is told.
3. Ended jobs (``decide_link_end``, ``_worker_end``, ``_done_runs``). The
   launcher chains a training by itself: after LINK_DONE, after a Slurm
   time limit with an advanced resume point, and after a RetiredFileBusy
   refusal. The watchdog leaves those ends alone and acts only on what the
   launcher left: a link whose next submit failed, an ``unclear`` end it
   can classify, a dead link with no successor, and its own stall cancels.
   - Infrastructure (a node failure, an out-of-memory end of a run whose
     config ran before, a GPU or file system fault, its own stall cancel):
     resubmitted through the launcher (``launcher.submit_link`` from the
     link's own batch, after ``store.mark_resume`` for a failed or killed
     training; ``launcher.rerun`` for a protocol run), within the store's
     limits and at most WATCHDOG_RESUBMITS times in a row without the
     resume point advancing (the store does not count a dead link's
     takeover, so the watchdog's own count bounds it). After its own stall
     cancel of a link that hung before its link_start, it passes that job
     as ``own_cancel``, from its state file, so submit_link lets the
     unstarted end through (B7 round 18).
   - A code error is reported; a training whose trainer died before it
     could record its failure is marked failed (``launcher.set_stopped``,
     cause ``raised``).
   - End cause ``refused`` (a check, TOO_LONG, GPUMemoryError, start
     refusals), a cancel by a person, a time limit with no progress, a run
     at a store limit and anything unclear wait for a person. So do a link
     the launcher ended ``unclear`` with ``wait_for: person`` (a scancel
     without pm stop) unless the watchdog sent that scancel, and a chain
     whose last link never started (``launcher.last_link_unstarted``: no
     link_start, trainer_start or link_end of the last submitted job,
     whatever else follows its submit) unless the watchdog cancelled that
     link itself. A trainer_start alone counts as a start, so a link whose
     link_start line was torn is judged as a started link (B7 round 19).
   - A run a person stopped (``pm stop``: a record in queue/stops/, an end
     with outcome ``stopped``, or a killed run whose cause is ``stopped``,
     ``stop_end``) is a person's decision: it is logged and never
     resubmitted, rerun, widened or given a worker, whatever its end cause.
     A link submitted after the chain's last ``stopped`` or ``stop_lifted``
     event is a person's --resume and is judged as any other; a killed,
     stopped training whose chain has neither event goes to a person.
     A stop lifted as moot (the run completed anyway, B7 round 17) is no
     stop, and neither is a person's finish (``finish_requested``, then a
     link that ends ``training_done`` with the finish): a finished run is
     complete and needs nothing.
   - ``parent_retired`` and ``parent_changed`` are the launcher's to plan
     again once the parent records the file, and ``signal`` and ``lost`` on
     a protocol run the worker's, within KILL_LIMIT: left alone.
   - A worker's claims go back to the queue through
     ``launcher.return_dead_claims_staged``. A worker the watchdog
     cancelled, or one a node failure ended, is replaced by one worker of
     the same tranche and code when runs wait and none of its workers is
     live.
4. Records: ``status/status.json`` (written at every pass: every launcher
   job's state, age, heartbeat, throughput and GPU reading), ``status/
   events.log`` (one JSON line per action or report, with the job, the run,
   the reason and what was done) and ``status/ledger.csv`` (runbook §5.3:
   one row per finished job from sacct). ``status/watchdog_state.json``
   keeps what the watchdog needs between passes, with this store's root and
   the last pass's time. With no state file, one of another store, or one
   whose last pass is over STATE_STALE_S old, the pass is a first pass: it
   records the ends that came before it in the ledger, acts on none of
   them, cancels nothing, and reports each run it leaves running or planned
   with no live link. A first pass that cannot finish (sacct silent, the
   ended-jobs or done-runs step raising as a whole) takes no baseline, and
   the next pass is a first pass again. An error on one job is reported
   once and the pass goes on; the state is saved after every Slurm action.
5. The file system and the results copy (B8 round 7). Each pass reads the
   used file count of the store's file system (df -i's IUsed) into
   status.json and sends an ``alert`` (an event for a person, as ``person``
   is) once when its headroom under POOL_FILE_LIMIT, the pool's per-user
   file quota, falls below 50,000 and again below 10,000. A pass whose
   writes the file system refuses for room (EDQUOT, ENOSPC) alerts on
   stderr and in events.log, files that exist already, and the job's
   successor then logs on scratch or home, whichever takes a new file, so
   Slurm can open its log on a full pool. A successor that finds no room for its lock waits for room
   until its own successor is due, then hands on. B20's nightly results
   copy (``results_sync.latest_status()``, through the hook
   ``results_sync_status``) is an alert when it is not in order or its
   last push is over RESULTS_SYNC_MAX_AGE_S old.

The watchdog never changes a run's config, never passes ``beyond_limit``
and never resubmits past a store limit (RESUBMIT_LIMIT, KILL_LIMIT): the
store refuses, and the watchdog reports. ``--dry-run`` prints what it would
do and changes nothing: no Slurm action, no store change, no file written.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import errno
import getpass
import hashlib
import importlib
import json
import math
import os
import re
import signal
import socket
import sys
import tempfile
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from . import launcher, paths, store

# ---------------------------------------------------------------------------
# Rules (runbook §9)
# ---------------------------------------------------------------------------

EVERY_S = 600.0                    # one pass every 10 minutes
PENDING_WIDEN_S = 3600.0           # more partitions after 1 hour pending
WIDEN_REASONS = ("Priority", "Resources")
# Reasons that are a cap of the user's or the group's: nothing to do.
CAP_PREFIXES = ("QOS", "Assoc", "MaxGRES", "MaxCpu", "MaxJob")
DEPENDENCY_NEVER = "DependencyNeverSatisfied"
# Partitions a pending job may gain after PENDING_WIDEN_S: its profile's
# ``overflow`` (launcher.Profile), and HELD_OVERFLOW only with
# --widen-pi-evelina9 (WIDEN_HELD, off by default): whether wave 1 uses
# pi_evelina9 is Jack's decision (coordinator, B8 round 4). pi_evelina9: 8
# A100s of 80 GB, non-preemptible, 7 days, no cap but most of its CPUs taken
# (runbook §8.1). Not mit_normal_gpu for a training: its L40S GPUs have 48 GB,
# under the 48.5 to 66 GB the in-context trainings use (runbook §0.2). Not
# ou_bcs_normal or pi_fiete for a worker: they carry the trainings (§8.2). A
# worker profile already lists the preemptible partitions and mit_normal_gpu
# (launcher.WORKER_PARTITIONS).
HELD_OVERFLOW = ("pi_evelina9",)
WIDEN_HELD = False

DEFAULT_HEARTBEAT_STALE_S = 20 * 60.0
# A smoke test may shorten it (--heartbeat-stale-min); the watchdog's job and
# its successor carry the value.
HEARTBEAT_STALE_S = DEFAULT_HEARTBEAT_STALE_S
# The throughput rule: a training's environment steps over the last
# RATE_WINDOW_S under RATE_FRACTION of its kind's rate in status/rates.json
# (RATES_JSON, from gate G2), keyed by the manifest's contract kind and, when
# the heartbeat gives one, the arena count ("ictx-train@10"). No file, or no
# rate for the kind, means no rule. Workers have no throughput rule: a
# worker's heartbeat sums the steps of the runs it has open, so its rate
# depends on how many it runs.
RATE_WINDOW_S = 30 * 60.0
RATE_FRACTION = 0.5
# Runbook §9's GPU rule, narrowed by the coordinator (B8 round 4): GPU under
# GPU_LOW_PCT for GPU_LOW_S shows in status.json (``gpu_low``) and cancels
# nothing; it cancels a training only when the low run has GPU_CANCEL_READINGS
# readings or more spanning GPU_CANCEL_S and the update and the environment
# steps did not change across the run. Healthy rollout-bound links read low:
# the 512 pilot had 4 of 32 readings under 10% (median 12), the in-weights
# pretrainings medians of 17 and 18 (the B8 reviewer's samples, 12-04).
GPU_LOW_PCT = 10.0
GPU_LOW_S = 15 * 60.0
GPU_CANCEL_S = 30 * 60.0
GPU_CANCEL_READINGS = 4
GPU_RULE_ROLES = ("train",)
# The progress rule: a training whose update and environment steps stay the
# same across heartbeats spanning more than progress_window_s (the larger of
# PROGRESS_MIN_S and PROGRESS_UPDATES times its profile's update_min) is
# stalled. The heartbeat's daemon thread writes every 120 s whatever the
# trainer's main thread does, so a hung trainer shows a fresh heartbeat with
# frozen numbers. The decode pretraining beats (0, 0) at every step
# (train_navigate's decode pretraining loop), so the rule skips the kinds in
# PROGRESS_EXEMPT_KINDS and any heartbeat at update 0 with 0 steps: that link
# runs 2 to 3 h and its time limit bounds it.
PROGRESS_MIN_S = 20 * 60.0
PROGRESS_UPDATES = 3.0
PROGRESS_EXEMPT_KINDS = ("ictx-decode-pretrain",)
# A node goes on the exclude list when stalls of NODE_STALLS different runs
# happened on it within NODE_STALL_WINDOW_S, counting only the stalls that say
# the job stopped (NODE_STALL_KINDS: its heartbeat, its progress). The
# watchdog lifts its own entry EXCLUDE_EXPIRE_S after adding it, and takes the
# node back out of the ExcNodeList of every pending job it put it in.
NODE_STALLS = 2
NODE_STALL_KINDS = ("heartbeat", "progress")
NODE_STALL_WINDOW_S = 24 * 3600.0
EXCLUDE_EXPIRE_S = 48 * 3600.0
SAMPLES_KEEP_S = 3 * 3600.0
# A state file written for another store, or by a pass more than
# STATE_STALE_S ago, is not trusted: the pass takes a new baseline (a first
# pass) and reports the runs it leaves without a live link.
STATE_STALE_S = 2 * 3600.0
# A first pass that cannot finish (sacct did not answer, or the ended-jobs or
# done-runs step raised as a whole) saves no baseline, so the next pass is a
# first pass again. After this many in a row a person hears of it, once.
FIRST_UNFINISHED_REPORT = 3
# A resubmission whose submit_link keeps failing is reported to a person
# after this many passes or this long, once; the watchdog keeps trying.
SUBMIT_FAIL_PASSES = 3
SUBMIT_FAIL_S = 3600.0
# A lock held by no watchdog job, on another host, whose holder has written
# neither the lock nor status.json for this long, is stale (a killed --once
# or --loop run by hand inside a live interactive job).
LOCK_STALE_S = 30 * 60.0
# The state keys an untrusted state file of this store keeps, and the key an
# unfinished first pass leaves (with its count) instead of a baseline.
CARRIED = ("person", "node_stalls", "exc_applied")
UNFINISHED = "unfinished_first_passes"
# The store does not count a dead link's takeover (runbook §0.4, 12-03), so
# the watchdog counts its own resubmissions of a run since its resume point
# last advanced, and stops at the store's limit.
WATCHDOG_RESUBMITS = store.RESUBMIT_LIMIT
# How long a pass waits for a job it cancelled to leave squeue before it
# reads the job's end (Slurm's KillWait is 30 s).
SETTLE_S = 90.0
# An ended job with no accounting record this long after it left squeue is
# judged without one.
ACCT_WAIT_S = 1800.0
# How many of the latest person reports status.json repeats.
PERSON_KEEP = 50
# The prefix of every reason the watchdog gives a resubmission, so its own
# submissions can be told from the launcher's in a chain log.
REASON_PREFIX = "pm watchdog: "
# Slurm job states (sacct) of an infrastructure end.
NODE_STATES = ("NODE_FAIL", "BOOT_FAIL")

# Its own job (runbook §9, as the coordinator revised it in B8 round 4): 1 CPU
# and 2 GB on pi_fiete or ou_bcs_normal, a limit of 6 h at most so backfill
# can place it, fitted to end before the maintenance window, and a successor
# it submits itself SUCCESSOR_MARGIN_S before its limit (held to 21:00 when
# that falls in the window). pi_fiete has one node, which drained from
# 2026-12-03 15:59 (node3807, "Epilog error"). The successor keeps the
# partitions and the limit. A successor that starts while the job before it
# still holds the lock (COMPLETING) waits for it: LOCK_RETRY_S between tries,
# LOCK_WAIT_S in all.
WATCHDOG_NAME = "pm-watchdog"
WATCHDOG_PARTITION = "pi_fiete,ou_bcs_normal"
PARTITION_LIST = re.compile(r"^[A-Za-z0-9_]+(,[A-Za-z0-9_]+)*$")
WATCHDOG_CPUS = 1
WATCHDOG_MEM_GB = 2
WATCHDOG_TIME_MIN = 6 * 60
WATCHDOG_MIN_TIME_MIN = 60
SUCCESSOR_MARGIN_S = 20 * 60.0
LOCK_RETRY_S = 30.0
LOCK_WAIT_S = 30 * 60.0

# The pool's per-user file quota (B8 round 7). On 2026-12-10 the pool
# (/orcd/pool/003/jackking) reached it at 08:14 UTC (df -i: 1,100,091 files
# used); every write that needed a new file failed with EDQUOT until 14:28,
# and the watchdog's chain died: its passes could write neither the state nor
# status.json, and Slurm could not open its successor's log on the pool. Each
# pass reads the used file count of the store's file system (what df -i
# reads, ``pool_files_used``) and alerts once when the headroom under
# POOL_FILE_LIMIT falls below each of POOL_HEADROOM_ALERTS.
POOL_FILE_LIMIT = 1_100_000
POOL_HEADROOM_ALERTS = (50_000, 10_000)
# A write refused with one of these errnos found no room: EDQUOT (a quota,
# such as the pool's file limit) or ENOSPC (a full device). A pass that hits
# one alerts without a new file (``alert``), and the watchdog's successor then
# logs in the first of SCRATCH_LOGS and HOME_LOGS that takes a new file
# (``successor_log_dir``). Each file system has its own quota, and scratch's
# was full too on 2026-12-10 at 14:56 UTC.
NO_ROOM_ERRNOS = (errno.EDQUOT, errno.ENOSPC)
SCRATCH_LOGS = Path("/orcd/scratch/orcd/003/jackking/cls_runs/logs")
HOME_LOGS = Path.home() / "pm_watchdog_logs"
# B20's nightly copy of the store's small files (pm results-sync): a pass
# reports it when ``results_sync.latest_status()`` says it is not in order,
# or when its last push went through more than RESULTS_SYNC_MAX_AGE_S ago.
RESULTS_SYNC_MAX_AGE_S = 30 * 3600.0

# Runbook §10's allocations, GPU-hours by thread, and §5.3's stop share.
ALLOCATIONS = {"T0": 60, "T1": 100, "T2": 500, "T3": 550, "T4": 1400, "T5": 10}
ALLOCATION_STOP = 0.6

STATUS_JSON = "status.json"
EVENTS_LOG = "events.log"
LEDGER_CSV = "ledger.csv"
STATE_JSON = "watchdog_state.json"
EXCLUDE_JSON = "exclude_nodes.json"
RATES_JSON = "rates.json"
LOCK = "watchdog.lock"

LEDGER_COLUMNS = ("job", "start", "name", "kind", "run_or_tranche", "thread", "partition",
                  "node", "gpu_type", "gpus", "elapsed_s", "elapsed", "gpu_hours", "state",
                  "exit_code", "end")

LINK_RE = re.compile(r"^pm-(?P<rid>.+)$")
WORKER_RE = re.compile(r"^pm-worker-(?P<tranche>[A-Za-z0-9][A-Za-z0-9_.-]*)-(?P<n>\d+)$")

SQUEUE_FIELDS = ("JobID", "Name", "State", "UserName", "Partition", "NodeList",
                 "SubmitTime", "StartTime", "EligibleTime", "TimeLimit", "ExcNodes",
                 "RestartCnt", "Dependency", "Reason")
SACCT_FIELDS = ("JobID", "JobName", "State", "ExitCode", "ElapsedRaw", "Partition",
                "NodeList", "AllocTRES", "Start", "End", "User")


def status_path(name: str) -> Path:
    return paths.status_dir() / name


def store_root() -> str:
    """This store's root with symlinks resolved, as the state file records
    it (a state file of another store is not trusted)."""
    return os.path.realpath(paths.root())


# ---------------------------------------------------------------------------
# A full file system, and the nightly results copy (B8 round 7)
# ---------------------------------------------------------------------------

def no_room(exc: BaseException | None) -> OSError | None:
    """The OSError in ``exc``, or in the exceptions it was raised from
    (``__cause__``, ``__context__``), whose errno is one of NO_ROOM_ERRNOS;
    None when there is none."""
    seen: set[int] = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if isinstance(exc, OSError) and exc.errno in NO_ROOM_ERRNOS:
            return exc
        exc = exc.__cause__ or exc.__context__
    return None


def pool_files_used(path: str | os.PathLike) -> int | None:
    """How many files the file system holding ``path`` has in use, the
    IUsed of ``df -i`` (statvfs: its file count less its free files). None
    when statvfs fails or the file system reports no file count."""
    try:
        s = os.statvfs(path)
    except OSError:
        return None
    if s.f_files <= 0:
        return None
    return int(s.f_files - s.f_ffree)


def no_room_text(exc: OSError) -> str:
    """What a write refused for room hit, naming the quota and the count
    df -i reads now."""
    code = errno.errorcode.get(exc.errno, str(exc.errno))
    used = pool_files_used(store_root())
    count = "" if used is None else f"; df -i reads {used:,} files in use"
    what = ("the store's file system refused a new file or block under the user's quota "
            f"(the pool's per-user file limit, POOL_FILE_LIMIT, is {POOL_FILE_LIMIT:,} files"
            f"{count})" if exc.errno == errno.EDQUOT else
            f"the device holding the store is full{count}")
    return f"{code} ({exc.strerror}) writing {exc.filename}: {what}"


def append_existing(path: Path, line: str) -> bool:
    """Append ``line`` to ``path`` only when the file exists already (no
    O_CREAT), so the write needs no new file on a file system at its file
    quota. Whether the whole line was written."""
    try:
        fd = os.open(path, os.O_WRONLY | os.O_APPEND)
    except OSError:
        return False
    try:
        data = line.encode()
        while data:
            data = data[os.write(fd, data):]
        return True
    except OSError:
        return False
    finally:
        os.close(fd)


def alert(reason: str, action: str, *, job: str | None = None, dry_run: bool = False,
          **extra) -> dict:
    """An ``alert`` for a person, written where no new file is needed: one
    line on stderr (the job's log, which Slurm opened when the job started)
    and, unless ``dry_run``, one line in status/events.log when that file
    exists. For a pass or a job that cannot write a file on the store's file
    system. Returns the record; ``written`` says whether events.log took it."""
    rec = {"time": store.now_iso(), "event": "alert",
           "job": job or os.environ.get("SLURM_JOB_ID"), "run_id": None, "tranche": None,
           "reason": reason, "action": action, **extra}
    print(f"{'DRY RUN ' if dry_run else ''}pm watchdog ALERT: {reason}; {action}",
          file=sys.stderr, flush=True)
    written = not dry_run and append_existing(status_path(EVENTS_LOG),
                                              json.dumps(rec, sort_keys=False) + "\n")
    return dict(rec, written=written)


def results_sync_status() -> Any | None:
    """The hook to B20's nightly results copy: ``results_sync.latest_status()``
    (a SyncStatus), or None while this tree has no results_sync module. Any
    other import error is raised."""
    name = f"{__package__}.results_sync"
    try:
        mod = importlib.import_module(name)
    except ModuleNotFoundError as exc:
        if exc.name != name:
            raise
        return None
    return mod.latest_status()


def results_sync_problem(st: Any, now: float) -> tuple[str, str] | None:
    """(a key, the reason) when the results copy ``st`` (a SyncStatus) is
    not in order, else None. Not in order: ``st.ok`` is False (the latest
    sync failed, was refused or did not push, or no sync has written a
    record), or the last push went through more than
    RESULTS_SYNC_MAX_AGE_S before ``now``. The key names the latest record
    and, while the copy is that old or has never pushed, the UTC day, so
    a new failure is reported when it appears and an old copy once a day.
    Only SyncStatus's documented fields are read, and ``reason`` when
    B20 round 4's SyncStatus has it (its ``ok`` is False for an old copy,
    and its reason says so)."""
    if st is None:
        return None
    pushed = st.last_pushed
    age = None if pushed is None else now - pushed.timestamp()
    old = age is not None and age > RESULTS_SYNC_MAX_AGE_S
    if st.ok and not old:
        return None
    why = []
    reason = getattr(st, "reason", None)
    if not st.ok:
        why.append(reason or (
            "no sync has written a record" if st.record is None else
            f"the latest sync ({st.record}) ended {st.outcome}"
            + (f": {st.error}" if st.error else "")))
    if old and (st.ok or not reason):     # round 4's reason names an old push itself
        why.append(f"the last push went through at {pushed.isoformat()}, {age / 3600:.0f} h "
                   f"ago (RESULTS_SYNC_MAX_AGE_S is {RESULTS_SYNC_MAX_AGE_S / 3600:g} h)")
    day = datetime.fromtimestamp(now, timezone.utc).strftime("%Y-%m-%d") \
        if pushed is None or old else ""
    key = f"{Path(st.record).name if st.record else 'none'}|{st.outcome}|{day}"
    return key, "the nightly results copy is not in order: " + "; ".join(why)


# ---------------------------------------------------------------------------
# Slurm: every call goes through launcher.slurm_run, which tests replace
# ---------------------------------------------------------------------------

def _unix(txt: str | None) -> float | None:
    """A Slurm time (local, ``%Y-%m-%dT%H:%M:%S``) as a Unix time; None for
    N/A, Unknown, None and anything else."""
    with contextlib.suppress(TypeError, ValueError, OverflowError):
        return time.mktime(time.strptime(str(txt).strip(), "%Y-%m-%dT%H:%M:%S"))
    return None


@dataclass
class Job:
    """One line of squeue."""
    job: str
    name: str
    state: str
    user: str = ""
    partition: str = ""
    nodes: str = ""
    submit: float | None = None
    start: float | None = None
    eligible: float | None = None
    limit_s: float | None = None
    exc_nodes: str = ""
    restarts: int = 0
    dependency: str = ""
    reason: str = ""

    @property
    def live(self) -> bool:
        return self.state in store.SLURM_LIVE_STATES

    @property
    def partitions(self) -> list[str]:
        return [p for p in self.partition.split(",") if p]


def squeue_jobs(user: str | None = None) -> list[Job] | None:
    """Every job of ``user`` (default: this user) that squeue lists, or None
    when squeue cannot answer."""
    user = user or getpass.getuser()
    fmt = ",".join(f"{f}:0|" for f in SQUEUE_FIELDS[:-1]) + f",{SQUEUE_FIELDS[-1]}:0"
    try:
        r = launcher.slurm_run(["squeue", "-h", "-u", user, "-O", fmt])
    except (OSError, launcher.subprocess.SubprocessError):
        return None
    if r.returncode != 0:
        return None
    out = []
    for line in r.stdout.splitlines():
        parts = line.rstrip("\n").split("|", len(SQUEUE_FIELDS) - 1)
        if len(parts) != len(SQUEUE_FIELDS):
            continue
        d = dict(zip(SQUEUE_FIELDS, (p.strip() for p in parts)))
        try:
            restarts = int(d["RestartCnt"] or 0)
        except ValueError:
            restarts = 0
        out.append(Job(job=d["JobID"], name=d["Name"], state=d["State"],
                       user=d["UserName"], partition=d["Partition"], nodes=d["NodeList"],
                       submit=_unix(d["SubmitTime"]), start=_unix(d["StartTime"]),
                       eligible=_unix(d["EligibleTime"]),
                       limit_s=launcher.limit_seconds(d["TimeLimit"]),
                       exc_nodes=d["ExcNodes"] if d["ExcNodes"] != "(null)" else "",
                       restarts=restarts,
                       dependency=d["Dependency"] if d["Dependency"] != "(null)" else "",
                       reason=d["Reason"]))
    return out


def sacct_records(job_ids: Sequence[str]) -> dict[str, list[dict]] | None:
    """{job id: [one record per start of the job]} from sacct (allocations
    only, every start of a requeued job: ``-X -D``); None if sacct fails."""
    ids = [str(j) for j in job_ids if launcher.is_job_id(str(j))]
    out: dict[str, list[dict]] = {}
    for i in range(0, len(ids), 200):
        chunk = ids[i:i + 200]
        try:
            r = launcher.slurm_run(["sacct", "-X", "-D", "-P", "--noheader", "-j",
                                    ",".join(chunk), "-o", ",".join(SACCT_FIELDS)])
        except (OSError, launcher.subprocess.SubprocessError):
            return None
        if r.returncode != 0:
            return None
        for line in r.stdout.splitlines():
            parts = line.split("|")
            if len(parts) != len(SACCT_FIELDS):
                continue
            rec = dict(zip(SACCT_FIELDS, parts))
            if rec["JobID"] in chunk:
                out.setdefault(rec["JobID"], []).append(rec)
    return out


def acct_state(recs: Sequence[Mapping] | None) -> str | None:
    """The state of a job's last start (``CANCELLED by <uid>`` reads as
    CANCELLED), or None."""
    if not recs:
        return None
    return str(recs[-1].get("State") or "").split()[0] or None


def expand_hostlist(txt: str) -> list[str]:
    """Slurm's compressed node list (``node[3806,3809-3811],gpu7``) as names."""
    out: list[str] = []
    for item in re.findall(r"[^,\[]+(?:\[[^\]]*\])?[^,]*", txt or ""):
        m = re.fullmatch(r"(?P<pre>[^\[]*)\[(?P<rng>[^\]]*)\](?P<post>.*)", item)
        if not m:
            if item.strip():
                out.append(item.strip())
            continue
        for part in m.group("rng").split(","):
            a, _, b = part.partition("-")
            if b:
                width = len(a)
                out += [f"{m.group('pre')}{k:0{width}d}{m.group('post')}"
                        for k in range(int(a), int(b) + 1)]
            elif a:
                out.append(f"{m.group('pre')}{a}{m.group('post')}")
    return out


def _hms(minutes: int) -> str:
    return f"{int(minutes) // 60}:{int(minutes) % 60:02d}:00"


# ---------------------------------------------------------------------------
# This store's launcher records: which jobs the launcher created
# ---------------------------------------------------------------------------

@dataclass
class Book:
    """The launcher's records in this store, read once per pass."""
    links: dict[str, dict] = field(default_factory=dict)     # job -> run_id, batch
    workers: dict[str, dict] = field(default_factory=dict)   # job -> its batch entry
    batches: dict[str, dict] = field(default_factory=dict)
    chains: dict[str, list[dict]] = field(default_factory=dict)


def read_book() -> Book:
    book = Book()
    bdir = launcher.batches_dir()
    if bdir.exists():
        for f in sorted(bdir.glob("*.json")):
            with contextlib.suppress(OSError, ValueError):
                b = json.loads(f.read_text())
                if not isinstance(b, dict) or not b.get("batch"):
                    continue
                book.batches[b["batch"]] = b
                for j in b.get("jobs") or []:
                    if not j.get("job"):
                        continue
                    if j.get("kind") == "worker":
                        book.workers[str(j["job"])] = {
                            **j, "tranche": b.get("tranche"), "batch": b["batch"],
                            "code_batch": j.get("code_batch") or b["batch"],
                            "sha": j.get("sha") or (b.get("code") or {}).get("sha")}
                    elif j.get("kind") == "link" and j.get("run_id"):
                        book.links.setdefault(str(j["job"]), {"run_id": j["run_id"],
                                                              "batch": b["batch"]})
    cdir = launcher.chains_dir()
    if cdir.exists():
        for f in sorted(cdir.glob("*.jsonl")):
            rid = f.name[:-len(".jsonl")]
            ev = launcher.chain_events(rid)
            book.chains[rid] = ev
            for e in ev:
                if e.get("event") == "submitted" and e.get("job"):
                    book.links[str(e["job"])] = {"run_id": rid, "batch": e.get("batch")}
    return book


@dataclass
class Owned:
    """A launcher job of this store."""
    kind: str                       # link or worker
    run_id: str | None = None
    tranche: str | None = None
    entry: Mapping | None = None    # a worker's batch entry


def owner(job: Job, book: Book, me: str) -> tuple[Owned | None, str | None]:
    """(the launcher job ``job`` is, None) or (None, why it is not one). Only
    exact launcher names whose job id this store records count."""
    if job.user and job.user != me:
        return None, f"another user's job ({job.user})"
    w = WORKER_RE.match(job.name)
    if w:
        entry = book.workers.get(job.job)
        if entry is None or entry.get("name") != job.name:
            return None, "a worker name, but no batch record of this store lists this job"
        return Owned("worker", tranche=w.group("tranche"), entry=entry), None
    m = LINK_RE.match(job.name)
    if not m:
        return None, "not a launcher name"
    rid = m.group("rid")
    try:
        parsed = store.parse_run_id(rid)
    except store.StoreError:
        return None, "pm-, but not a run id the launcher names a link with"
    if parsed.shape != "training":
        return None, f"pm-<run id>, but {rid} is a {parsed.shape} id, not a training's"
    if not store.manifest_path(rid).exists():
        return None, f"{rid} is not in this store"
    rec = book.links.get(job.job)
    if rec is None or rec.get("run_id") != rid:
        return None, f"{rid}'s chain log does not record this job (not submitted by the launcher)"
    return Owned("link", run_id=rid), None


# ---------------------------------------------------------------------------
# Stalls
# ---------------------------------------------------------------------------

def own_heartbeat(hb: Mapping | None, job: Job) -> Mapping | None:
    """``hb`` if this start of ``job`` wrote it (its Slurm job and requeue
    count), else None."""
    if not hb or str(hb.get("job") or "") != job.job:
        return None
    try:
        restart = int(hb.get("restart") or 0)
    except (TypeError, ValueError):
        restart = 0
    return hb if restart == job.restarts else None


def sample_update(s: Sequence) -> Any:
    """A sample's update. A sample is [heartbeat time, environment steps, GPU
    utilisation, state, update]; one from before the update was kept has
    four fields and no update."""
    return s[4] if len(s) > 4 else None


def at_start(s: Sequence) -> bool:
    """Whether sample ``s`` shows no progress number yet: update 0 with 0
    steps (the decode pretraining beats (0, 0) at every step) or neither."""
    return sample_update(s) in (0, None) and s[1] in (0, None)


def observed_rate(samples: Sequence[Sequence], window_s: float = RATE_WINDOW_S
                  ) -> tuple[float, float] | None:
    """(environment steps per second, seconds) over the last ``window_s`` or
    more of ``samples`` (oldest first; see ``sample_update``), from the
    newest sample at least ``window_s`` before the last; None if the samples
    do not span ``window_s``."""
    pts = [s for s in samples if s[1] is not None]
    if len(pts) < 2:
        return None
    t1, n1 = pts[-1][0], pts[-1][1]
    older = [s for s in pts if t1 - s[0] >= window_s]
    if not older:
        return None
    t0, n0 = older[-1][0], older[-1][1]
    return (float(n1) - float(n0)) / (t1 - t0), t1 - t0


def unchanged_run(samples: Sequence[Sequence]) -> list:
    """The newest samples whose update and environment steps equal the
    newest sample's, oldest first."""
    if not samples:
        return []
    key = (sample_update(samples[-1]), samples[-1][1])
    out = []
    for s in reversed(samples):
        if (sample_update(s), s[1]) != key:
            break
        out.append(s)
    return out[::-1]


def gpu_low_run(samples: Sequence[Sequence]) -> list:
    """The newest samples whose GPU utilisation is under GPU_LOW_PCT, oldest
    first."""
    low = []
    for s in reversed(samples):
        if s[2] is None or s[2] >= GPU_LOW_PCT:
            break
        low.append(s)
    return low[::-1]


def gpu_low(samples: Sequence[Sequence]) -> dict | None:
    """Runbook §9's GPU reading for status.json: utilisation under
    GPU_LOW_PCT for GPU_LOW_S or more ({minutes, readings, unchanged}), or
    None. Cancels nothing by itself (``stall_reason`` decides)."""
    low = gpu_low_run([s for s in samples if s[3] == "running"])
    if len(low) < 2 or low[-1][0] - low[0][0] < GPU_LOW_S:
        return None
    return {"minutes": round((low[-1][0] - low[0][0]) / 60, 1), "readings": len(low),
            "progress_unchanged": len(unchanged_run(low)) == len(low)}


@dataclass
class Stall:
    """Why a running job is stalled: ``kind`` is heartbeat, progress,
    throughput or gpu; ``why`` the reason the events log gives."""
    kind: str
    why: str


def progress_window_s(prof: launcher.Profile | None) -> float:
    """How long a training's update and steps may stay the same: the larger
    of PROGRESS_MIN_S and PROGRESS_UPDATES times its profile's update_min
    (40 min for train-ictx, 20 min for train-iw)."""
    upd = getattr(prof, "update_min", None)
    return max(PROGRESS_MIN_S, PROGRESS_UPDATES * 60.0 * float(upd or 0.0))


def stall_reason(job: Job, hb: Mapping | None, samples: Sequence[Sequence], *, role: str,
                 rate: float | None, now: float, progress_s: float | None = None
                 ) -> Stall | None:
    """Why running launcher job ``job`` is stalled (runbook §9), or None.
    ``hb`` is the heartbeat it writes (a link's run heartbeat, a worker's
    job heartbeat), ``samples`` what the watchdog read of it in earlier
    passes, ``rate`` its kind's environment steps per second (None: no
    throughput rule) and ``progress_s`` how long its update and steps may
    stay the same (None: no progress rule, as for a worker or the decode
    pretraining)."""
    own = own_heartbeat(hb, job)
    if own is not None:
        age = now - float(own.get("unix") or 0.0)
        if age > HEARTBEAT_STALE_S:
            return Stall("heartbeat", (
                f"its heartbeat is {age / 60:.1f} min old (over {HEARTBEAT_STALE_S / 60:.0f} "
                f"min; state {own.get('state')}, update {own.get('update')})"))
    elif job.start is not None and now - job.start > HEARTBEAT_STALE_S:
        return Stall("heartbeat", (
            f"it has written no heartbeat of its own {(now - job.start) / 60:.1f} min after "
            f"it started (over {HEARTBEAT_STALE_S / 60:.0f} min)"))
    running = [s for s in samples if s[3] == "running"]
    if role == "train" and progress_s is not None:
        same = unchanged_run(running)
        if len(same) >= 2 and not at_start(same[-1]) and same[-1][0] - same[0][0] > progress_s:
            return Stall("progress", (
                f"its update ({sample_update(same[-1])}) and environment steps ({same[-1][1]}) "
                f"have not changed across {len(same)} heartbeats over "
                f"{(same[-1][0] - same[0][0]) / 60:.0f} min (over {progress_s / 60:.0f} min), "
                "while its heartbeat thread still writes"))
    if role == "train" and rate:
        got = observed_rate([s for s in running if not at_start(s)])
        if got is not None and got[0] < RATE_FRACTION * rate:
            return Stall("throughput", (
                f"its throughput over the last {got[1] / 60:.0f} min is {got[0]:.1f} steps/s, "
                f"under {RATE_FRACTION:g} of its kind's {rate:g}"))
    if role in GPU_RULE_ROLES:
        low = gpu_low_run(running)
        span = low[-1][0] - low[0][0] if low else 0.0
        if len(low) >= GPU_CANCEL_READINGS and span >= GPU_CANCEL_S and \
                len(unchanged_run(low)) == len(low):
            return Stall("gpu", (
                f"its GPU utilisation has stayed under {GPU_LOW_PCT:g}% for {span / 60:.0f} min "
                f"({len(low)} readings), and its update ({sample_update(low[-1])}) and "
                f"environment steps ({low[-1][1]}) did not change across them"))
    return None


# ---------------------------------------------------------------------------
# Ends: how a failure reads
# ---------------------------------------------------------------------------

OOM_RE = re.compile(r"CUDA out of memory|OutOfMemoryError|\bMemoryError\b|"
                    r"Cannot allocate memory|std::bad_alloc")
INFRA_RES = (
    (re.compile(r"uncorrectable ECC error|ECC error encountered", re.I), "a GPU ECC error"),
    (re.compile(r"no CUDA-capable device is detected|CUDA-capable device\(s\) is/are busy or "
                r"unavailable|cudaErrorDevicesUnavailable|Found no NVIDIA driver|CUDA driver "
                r"initialization failed|GPU is lost|Unable to determine the device handle",
                re.I), "the GPU or its driver"),
    (re.compile(r"Stale file handle|Input/output error|Transport endpoint is not connected"),
     "the file system"),
)
_TRACEBACK = "Traceback (most recent call last):"


def last_exception(text: str) -> str | None:
    """The final exception line of the last Python traceback in ``text``."""
    i = text.rfind(_TRACEBACK)
    if i < 0:
        return None
    last = None
    for line in text[i + len(_TRACEBACK):].splitlines():
        if line and not line[0].isspace() and re.match(r"^[A-Za-z_][\w.]*(:|$)", line):
            last = line.strip()
    return last


def classify_failure(text: str, *, ran_before: bool) -> tuple[str, str]:
    """("infra" or "code", why) for an error's text: an out-of-memory end of
    a config that ran before, or a GPU or file system fault, is
    infrastructure (runbook §9); anything else is a code error."""
    for rx, what in INFRA_RES:
        if rx.search(text):
            return "infra", f"{what} ({rx.search(text).group(0)})"
    if OOM_RE.search(text):
        if ran_before:
            return "infra", (f"out of memory ({OOM_RE.search(text).group(0)}) on a config "
                             "that ran before")
        return "code", (f"out of memory ({OOM_RE.search(text).group(0)}) on a config that "
                        "never ran before")
    first = (text.strip().splitlines() or ["no message"])[0]
    return "code", f"a code error ({first[:200]})"


def log_tail(path: Path, nbytes: int = 65536) -> str:
    with contextlib.suppress(OSError):
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - nbytes))
            return f.read().decode("utf-8", "replace")
    return ""


@dataclass
class Decision:
    """What an ended job needs: ``none`` (the launcher handled it or nothing
    is left to do), ``resubmit`` (a link of a running run), ``resume`` (a
    failed or killed training: store.mark_resume, then a link),
    ``mark_failed`` (a code error the trainer could not record), ``person``
    (a report; nothing is done), ``stopped`` (a person's pm stop; logged,
    nothing is done) or ``wait`` (decide in a later pass)."""
    action: str
    why: str


# What the watchdog does with a failed run, by its store.END_CAUSES value: (a
# failed training's link end, a failed protocol run in queue/done/).
# ``classify``: an infrastructure fault is resumed or rerun, a code error
# reported; ``person``: reported, nothing done; ``launcher``: the launcher
# plans it again once the parent records the file. A test checks that every
# cause is here. A killed training is resumed only after the watchdog's own
# stall cancel or a node failure (NODE_STATES), and reported otherwise. A
# person's stop wins over every cause: its record in queue/stops/, a link or
# queue outcome ``stopped``, or a killed run whose cause is ``stopped``
# (pm stop's end, or a signal end the launcher relabelled with
# store.relabel_stopped, B7 round 17), which is left alone, not reported.
CAUSE_ACTIONS = {
    "signal": ("classify", "person"),
    "raised": ("classify", "classify"),
    "refused": ("person", "person"),
    "parent_retired": ("person", "launcher"),
    "parent_changed": ("person", "launcher"),
    "retired_rename": ("person", "person"),
    "lost": ("classify", "person"),
    launcher.STOPPED: ("person", "person"),
}


def stopped(run_id: str | None) -> str | None:
    """Why a person stopped run ``run_id`` (``pm stop``'s record in
    queue/stops/, ``launcher.person_stop``), or None.

    A stop is a person's decision, never a failure to act on. Every path
    that acts on a run reads this first and leaves a stopped run alone: a
    running link's stall rules, a pending link's widening and shortening,
    decide_link_end (before any cause, so also the end after the watchdog's
    own stall cancel), resubmit_link under the launch lock, _done_run and
    rerun_protocol, and the runs that make a worker's replacement worth
    submitting. Dead claims of a stopped run still go back to todo/: the
    next worker that claims one sends it to done/ with outcome stopped (B7
    round 16), which is the launcher's own path. ``submit_link`` refuses a
    stopped run too; that is the backstop, not this check."""
    if not run_id:
        return None
    stop = launcher.person_stop(run_id)
    return None if stop is None else launcher.stop_reason(stop)


def stopped_list() -> list[dict]:
    """Every stop record in queue/stops/ (pm stop): run, shape, who, when
    and why, by run id."""
    d = launcher.stops_dir()
    out = []
    for f in sorted(d.glob("*.json")) if d.is_dir() else []:
        rec = launcher.person_stop(f.name[:-len(".json")])
        if rec is not None:
            out.append({k: rec.get(k) for k in ("run_id", "shape", "by", "time", "reason",
                                                 "status_at_stop")})
    return out


STOP_MARKS = (launcher.STOPPED, "stop_lifted")


def stop_end(m: Mapping, events: Sequence[Mapping], job: str) -> bool | None:
    """Whether killed training ``m`` ended on a person's stop and job ``job``
    is a link of the run from before that stop. The cause ``stopped`` is pm
    stop's end, or a signal end the launcher relabelled as the stop's
    (store.relabel_stopped, B7 round 17); the stop record may have been
    lifted since. pm stop writes a ``stopped`` chain event with a new record,
    and launcher.lift_stop a ``stop_lifted`` event, which pm launch --resume
    writes before its submit. A link whose ``submitted`` comes after the
    last of these (a person's --resume, which leaves the run killed until
    its trainer starts) is judged as any other. The chain's order decides,
    not the clocks: a stop and a submit can fall in the same second.

    None when the chain has neither event: both chain writes failed (an
    OSError after the record was written or moved, B8 round 6 review f3),
    so the chain cannot tell the stop's link from a resumed one, and a
    person decides."""
    if m.get("status") != "killed" or store.end_cause(m) != launcher.STOPPED:
        return False
    marks = [i for i, e in enumerate(events) if e.get("event") in STOP_MARKS]
    if not marks:
        return None
    subs = [i for i, e in enumerate(events)
            if e.get("event") == "submitted" and str(e.get("job")) == job]
    return not (subs and subs[-1] > marks[-1])


def never_started(rid: str, job: str) -> bool:
    """Whether ``job`` is the chain's last link and never started, by the
    launcher's one rule (``launcher.last_link_unstarted``, B7 round 18): the
    chain's last ``submitted`` is the job's, and no ``link_start``,
    ``trainer_start`` or ``link_end`` of it follows, whatever else does (a
    ``finish_requested``, a ``stop_lifted``, pm stop's ``scancel``). A
    ``trainer_start`` alone is a start (B7 round 19 item 8): a link whose
    link_start line was torn has started, and its end is judged as a
    started link's. pm launch and submit_link refuse a chain whose last
    link never started without --resume, as a person's case: a pending
    link cancelled by hand, or a node that failed before the link started.
    The rule calls no Slurm command."""
    return launcher.last_link_unstarted(rid) == job


def _successors(events: Sequence[Mapping], job: str) -> tuple[Mapping | None, list[Mapping]]:
    """(the ``link_end`` of ``job``, the ``submitted`` events after the last
    event of ``job``) in a chain log."""
    idx = [i for i, e in enumerate(events) if str(e.get("job")) == job]
    ends = [events[i] for i in idx if events[i].get("event") == "link_end"]
    # The submitted event of the job itself is not a successor.
    after_i = max((i for i in idx if events[i].get("event") != "submitted"), default=None)
    after = [] if after_i is None else [e for e in events[after_i + 1:]
                                        if e.get("event") == "submitted"]
    return (ends[-1] if ends else None), after


def decide_link_end(rid: str, job: str, *, state: str | None, cancelled: Mapping | None,
                    live_link: bool) -> Decision:
    """What the end of training ``rid``'s link job ``job`` needs, from its
    chain log, the run's manifest, Slurm's end state (sacct; None if not
    known) and the watchdog's own cancel record of the job. The launcher's
    own outcomes come first: LINK_DONE and a time limit after progress
    chain, and a RetiredFileBusy refusal submits the next link; the
    watchdog acts only where the launcher left the end for it."""
    m = store.read_manifest(rid)
    status = m["status"]
    events = launcher.chain_events(rid)
    end, after = _successors(events, job)
    outcome = None if end is None else end.get("outcome")
    if status == "complete":
        return Decision("none", "the training is complete")
    stop = stopped(rid)
    if stop:
        return Decision("stopped", f"a person stopped the run: {stop}")
    if outcome == launcher.STOPPED:
        return Decision("stopped", "the link ended stopped (a person's pm stop, lifted "
                                   f"since): {str(end.get('note'))[:300]}")
    by_stop = stop_end(m, events, job)
    if by_stop:
        return Decision("stopped", "the run ended killed with cause stopped (a person's pm "
                                   f"stop, lifted since): {str(m.get('reason'))[:300]}")
    if live_link:
        return Decision("none", "another link of the run is live")
    if by_stop is None:
        return Decision("person", f"the run ended killed with cause stopped (a person's pm "
                                  f"stop: {str(m.get('reason'))[:200]}), and its chain has "
                                  "neither pm stop's `stopped` event nor a `stop_lifted`, so "
                                  f"the watchdog cannot tell whether job {job} is the stop's "
                                  f"link or a resumed one (Slurm: {state}). "
                                  f"{launcher.resume_cmd(rid)} continues it")
    if cancelled is None and never_started(rid, job):
        return Decision("person", f"the chain's last link (job {job}) never started and no "
                                  f"link of the run is live (Slurm: {state}); a person "
                                  f"cancelled it or it died before its start. "
                                  f"{launcher.resume_cmd(rid)} continues it, `pm stop {rid} "
                                  "--reason TEXT` records a stop")
    if outcome in ("link_done", "time_limit"):
        if after:
            return Decision("none", f"the link ended {outcome} and chained itself (job "
                                    f"{after[-1].get('job')})")
        return Decision("resubmit", f"the link ended {outcome}, but its next link was "
                                    "never submitted (the launcher's submit failed)")
    if outcome == launcher.BUSY:
        if after:
            return Decision("none", "the store refused the start with RetiredFileBusy, and "
                                    f"the link submitted the next one (job {after[-1].get('job')})")
        if status in ("running", "planned"):
            return Decision("resubmit", "the store refused the link's start ("
                            + ("RetiredFileBusy, and the next submit failed"
                               if end.get("retired_rename_refused") is not None else
                               "RunBusy: another job held the run, and none does now") + ")")
    if outcome == "training_done":
        return Decision("none", "the trainer finished")
    if outcome == "refused":
        return Decision("person", f"the link refused to start: {str(end.get('note'))[:300]}")
    if outcome == "unclear" and end.get("wait_for") == "person" and cancelled is None:
        # A SIGTERM before the time limit with no pm stop record: a plain
        # scancel. The launcher leaves it for a person; so does the watchdog
        # unless it sent the scancel itself (a stall cancel, below).
        return Decision("person", "the link got SIGTERM before its time limit with no pm stop "
                                  f"recorded (a scancel without pm stop; Slurm: {state}). "
                                  f"{launcher.resume_cmd(rid)} continues it, `pm stop {rid} "
                                  "--reason TEXT` records the stop")
    cause = store.end_cause(m)
    if status == "failed":
        if CAUSE_ACTIONS.get(cause, ("classify",))[0] == "person":
            return Decision("person", f"the training failed with cause {cause}: "
                                      f"{str(m.get('reason'))[:300]}")
        text = str(m.get("reason") or "")
        kind, why = classify_failure(text, ran_before=launcher.resume_path(rid).exists())
        if kind == "infra":
            return Decision("resume", f"it failed on an infrastructure fault, {why}")
        return Decision("person", f"code error, reported: {why}")
    stall = cancelled is not None and cancelled.get("for") == "stall"
    if cancelled is not None and cancelled.get("for") == "dependency":
        return Decision("none", "the watchdog cancelled it because its dependency can never "
                                "be met, and reported it then")
    if status == "killed":
        if stall:
            return Decision("resume", f"the watchdog cancelled it: {cancelled.get('why')}")
        if state in NODE_STATES:
            return Decision("resume", f"Slurm ended it with {state}")
        return Decision("person", f"it was killed ({str(m.get('reason'))[:200]}), and "
                                  f"Slurm's end ({state}) names no infrastructure fault")
    # running (a link died without recording an end) or planned (it never
    # started the trainer): the launcher left the end for a person or the
    # watchdog.
    if stall:
        return Decision("resubmit", f"the watchdog cancelled it: {cancelled.get('why')}")
    if cancelled is not None:
        return Decision("person", f"the watchdog cancelled it: {cancelled.get('why')}")
    if state in NODE_STATES:
        return Decision("resubmit", f"Slurm ended it with {state}")
    if state == "OUT_OF_MEMORY":
        if launcher.resume_path(rid).exists():
            return Decision("resubmit", "out of memory (Slurm's OUT_OF_MEMORY) on a config "
                                        "that ran before")
        return Decision("person", "out of memory on a config that never ran before")
    if state == "CANCELLED":
        return Decision("person", "a person cancelled the link (outcome "
                                  f"{outcome or 'not recorded'}); it waits for them")
    if state == "TIMEOUT":
        if end is not None:
            return Decision("person", f"Slurm ended it at its time limit: "
                                      f"{str(end.get('note') or outcome)[:300]}")
        starts = [e for e in events if e.get("event") == "trainer_start"
                  and str(e.get("job")) == job]
        if starts and launcher.resume_identity(rid) not in (None,
                                                            starts[-1].get("resume_at_start")):
            return Decision("resubmit", "Slurm ended it at its time limit after the resume "
                                        "point advanced, and the link could not record its "
                                        "end (the launcher chains such a link)")
        return Decision("person", "Slurm ended it at its time limit and the resume point "
                                  "did not advance")
    if state is None:
        return Decision("person", f"no accounting record of the job; outcome "
                                  f"{outcome or 'not recorded'}")
    text = log_tail(launcher.slurm_log(job))
    exc = last_exception(text)
    if exc is None:
        return Decision("person", f"Slurm state {state}, outcome {outcome or 'not recorded'}, "
                                  "and its log shows no error")
    kind, why = classify_failure(exc, ran_before=launcher.resume_path(rid).exists())
    if kind == "infra":
        return Decision("resubmit", f"its log ends in an infrastructure fault, {why}")
    hb = _read_json(paths.run_dir(rid) / store.HEARTBEAT, None)
    if isinstance(hb, dict) and str(hb.get("job")) == job and \
            hb.get("state") in ("link_done", "complete"):
        # The trainer ended its link; the error is the link's own (the
        # launcher's code), not the run's.
        return Decision("person", f"the trainer ended its link ({hb.get('state')}), and the "
                                  f"link died after it with {exc[:300]}; nothing is marked")
    if not [e for e in events if e.get("event") == "trainer_start" and str(e.get("job")) == job]:
        # run_link died before it started the trainer: the error is the
        # launcher's (a queue file, a permission), not the training's.
        return Decision("person", f"the link died before it started the trainer (no "
                                  f"trainer_start for job {job}): {exc[:300]}; nothing is marked")
    return Decision("mark_failed", f"its trainer died before recording an end: {exc[:300]}")


def resubmits_without_progress(rid: str, events: Sequence[Mapping] | None = None) -> int:
    """How many links the watchdog submitted for ``rid`` since its resume
    point last advanced (a link_done, time_limit or training_done end, a
    trainer start from a different resume file than the one before, or a
    resume file that changed since the last trainer start)."""
    events = launcher.chain_events(rid) if events is None else events
    n, last, seen = 0, None, False
    for e in events:
        ev = e.get("event")
        if ev == "trainer_start":
            ident = e.get("resume_at_start")
            if seen and ident != last:
                n = 0
            last, seen = ident, True
        elif ev == "link_end" and e.get("outcome") in ("link_done", "time_limit",
                                                       "training_done"):
            n = 0
        elif ev == "submitted" and str(e.get("reason") or "").startswith(REASON_PREFIX):
            n += 1
    if seen and launcher.resume_identity(rid) != last:
        n = 0
    return n


# ---------------------------------------------------------------------------
# The watchdog
# ---------------------------------------------------------------------------

def _now_dt(t: float) -> datetime:
    return datetime.fromtimestamp(t)


def _read_json(path: Path, default: Any) -> Any:
    """The JSON in ``path``, or ``default`` when it is missing or unreadable
    (a torn state file makes the next pass a first pass, which acts on no
    end it did not see)."""
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return default


class Watchdog:
    """One store's watchdog. ``dry_run`` prints every action instead of
    taking it and writes nothing; ``clock`` and ``sleep`` are for tests."""

    def __init__(self, *, dry_run: bool = False, out: Callable[[str], None] = print,
                 clock: Callable[[], float] = time.time,
                 sleep: Callable[[float], None] = time.sleep, settle_s: float = SETTLE_S):
        self.dry_run, self.out, self.clock, self.sleep = dry_run, out, clock, sleep
        self.settle_s = settle_s
        self.me = getpass.getuser()
        self.root = store_root()
        loaded = _read_json(status_path(STATE_JSON), None)
        self.state, self.rebaseline = self._trusted_state(loaded, self.clock())
        self.first = self.rebaseline is not None
        # A state file left by an unfinished first pass is no baseline of its
        # own: the pass after it reports no new baseline.
        self.carried = bool(self.state.get(UNFINISHED))
        for k in ("samples", "cancelled", "handled", "gone_since", "done_seen", "noted",
                  "node_stalls", "ledgered", "exc_applied", "submit_fail"):
            self.state.setdefault(k, {})
        self.state.setdefault("started", store.now_iso())
        self.events: list[dict] = []
        self.needs_person: list[dict] = []
        self.ended_now: list[dict] = []
        self.errors: list[dict] = []
        self.acct_failed = False
        self.submitted_now: set[str] = set()
        self.jobs: list[Job] = []
        # Writes this pass the file system refused for room (``no_room``),
        # and the pool's file count (``_check_pool``).
        self.no_room: list[OSError] = []
        self.pool: dict = {}
        self.book = Book()
        self._exclude: dict | None = None
        self._kinds: dict[str, str | None] = {}

    def _trusted_state(self, loaded: Any, now: float) -> tuple[dict, str | None]:
        """(the state to start from, why this pass takes a new baseline or
        None). A missing or torn state file, one written for another store
        and one whose last pass is over STATE_STALE_S old are not trusted:
        the pass is a first pass. A stale state of this store keeps its
        person reports, node stalls and the exclude entries it put on
        pending jobs."""
        if not isinstance(loaded, dict):
            return {}, "no state file (or one that cannot be read)"
        if loaded.get("root") != self.root:
            return {}, (f"the state file was written for the store {loaded.get('root')!r}, "
                        f"not {self.root}")
        if loaded.get(UNFINISHED):
            # The pass before was a first pass that could not finish: no
            # baseline, but what it reported and how many such passes ran.
            kept = {k: loaded[k] for k in CARRIED + ("noted", UNFINISHED) if k in loaded}
            return kept, (f"the first pass before this one could not finish "
                          f"({loaded.get('unfinished_why')})")
        last = loaded.get("last_pass_unix")
        try:
            age = now - float(last)
        except (TypeError, ValueError):
            age = math.inf
        if not age <= STATE_STALE_S:
            kept = {k: loaded[k] for k in CARRIED if k in loaded}
            return kept, (f"its last pass was {age / 3600:.1f} h ago (over "
                          f"{STATE_STALE_S / 3600:g} h)" if math.isfinite(age) else
                          "the state file records no last pass")
        return loaded, None

    def save_state(self) -> None:
        """Write the state now, as after each Slurm action, so an error later
        in the pass does not lose what was done. Not in a dry run, and not in
        a first pass: a first pass that stops halfway stays a first pass."""
        if self.dry_run or self.first:
            return
        self.state["root"] = self.root
        store.atomic_write_json(status_path(STATE_JSON), self.state)

    def guarded(self, what: str, fn: Callable, *args, job: str | None = None,
                run_id: str | None = None, tranche: str | None = None) -> Any:
        """``fn(*args)``; an exception is reported for a person (once per
        error) and the pass goes on with the next job."""
        try:
            return fn(*args)
        except Exception as exc:          # noqa: BLE001 -- reported; the pass goes on
            room = no_room(exc)
            if room is not None:
                self.no_room.append(room)
            text = f"{type(exc).__name__}: {str(exc)[:500]}"
            self.errors.append({"what": what, "job": job, "run_id": run_id,
                                "tranche": tranche, "error": text})
            self.note_once(f"error:{what}:{job or run_id or tranche or '-'}:{text}"[:600],
                           "person", job=job, run_id=run_id, tranche=tranche,
                           reason=f"{what} raised {text}",
                           action="skipped this pass; the rest of the pass went on (reported "
                                  "once per error)")
            return None

    # -- records ----------------------------------------------------------

    def event(self, event: str, *, reason: str, action: str, job: str | None = None,
              run_id: str | None = None, tranche: str | None = None, **extra) -> None:
        """One line of status/events.log: what happened, to which job and
        run, why, and what was done. In a dry run, printed only."""
        rec = {"time": store.now_iso(), "event": event, "job": job, "run_id": run_id,
               "tranche": tranche, "reason": reason, "action": action, **extra}
        self.events.append(rec)
        what = " ".join(f"{k}={v}" for k, v in (("job", job), ("run", run_id),
                                                 ("tranche", tranche)) if v)
        self.out(f"{'DRY RUN ' if self.dry_run else ''}{event:<12} {what}: {action} ({reason})")
        if event in ("person", "alert"):
            self.needs_person.append(rec)
            self.state["person"] = (self.state.get("person") or [])[-(PERSON_KEEP - 1):] + [rec]
        if self.dry_run:
            return
        p = status_path(EVENTS_LOG)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "a") as f:
            f.write(json.dumps(rec, sort_keys=False) + "\n")
            f.flush()

    def note_once(self, key: str, event: str, **kw) -> None:
        """An event logged once per key (a pending job's wait, say), not at
        every pass."""
        if key in self.state["noted"]:
            return
        self.state["noted"][key] = store.now_iso()
        self.event(event, **kw)

    # -- Slurm actions ----------------------------------------------------

    def _slurm(self, cmd: list[str]) -> tuple[bool, str]:
        if self.dry_run:
            return True, "dry run"
        try:
            r = launcher.slurm_run(cmd)
        except (OSError, launcher.subprocess.SubprocessError) as exc:
            return False, f"{type(exc).__name__}: {exc}"
        return r.returncode == 0, (r.stderr or r.stdout).strip()

    def cancel(self, job: Job, owned: Owned, why: str, what: str) -> bool:
        # The record goes into the saved state before the scancel, so the end
        # reads as the watchdog's own cancel even if this pass dies after it.
        self.state["cancelled"][job.job] = {
            "time": store.now_iso(), "for": what, "why": why, "kind": owned.kind,
            "run_id": owned.run_id, "tranche": owned.tranche, "node": job.nodes}
        self.save_state()
        ok, msg = self._slurm(["scancel", job.job])
        self.event("cancel", job=job.job, run_id=owned.run_id, tranche=owned.tranche,
                   reason=why, action=f"scancel {job.job}" + ("" if ok else f" failed: {msg}"))
        if not ok:
            self.state["cancelled"].pop(job.job, None)
            self.save_state()
        return ok

    def update(self, job: Job, owned: Owned, setting: str, value: str, event: str,
               why: str) -> bool:
        ok, msg = self._slurm(["scontrol", "update", f"JobId={job.job}", f"{setting}={value}"])
        self.event(event, job=job.job, run_id=owned.run_id, tranche=owned.tranche, reason=why,
                   action=f"scontrol update {setting}={value}" + ("" if ok else
                                                                  f" failed: {msg}"))
        self.save_state()
        return ok

    # -- a pass -----------------------------------------------------------

    def cycle(self) -> dict:
        """One pass: pending jobs, running jobs, ended jobs, records.
        status.json is written whatever happens, an idle pass included."""
        now = self.clock()
        self.events, self.needs_person, self.ended_now, self.errors = [], [], [], []
        self._exclude, self._kinds, self.acct_failed = None, {}, False
        self.submitted_now: set[str] = set()
        self.no_room, self.pool = [], {}
        squeue_ok = complete = False
        try:
            # Before squeue: a pass squeue does not answer reads it too.
            self.guarded("pool files", self._check_pool)
            # The book first: a job it lists was submitted before squeue
            # answered, so one squeue does not list has left it, unless sacct
            # calls it live. A link the launcher submits after the book is
            # read is in squeue only: this pass leaves it alone as a pm- job
            # it did not create, and the next pass reads it in both.
            self.book = read_book()
            jobs = squeue_jobs(self.me)
            if jobs is None:
                self.event("note", reason="squeue did not answer",
                           action="nothing done this pass")
                return self.summary()
            squeue_ok = True
            self.jobs = jobs
            self._classify_jobs(jobs)
            self.rates = self._rates()
            if self.first:
                self._first_pass_notes()
            self.guarded("exclude list", self._expire_exclude, now)
            for j, o in self.ours:
                if j.state == "PENDING":
                    self.guarded("pending job", self._pending, j, o, now, job=j.job,
                                 run_id=o.run_id, tranche=o.tranche)
            cancelled = []
            for j, o in self.ours:
                if j.state == "RUNNING" and self.guarded("running job", self._running, j, o, now,
                                                         job=j.job, run_id=o.run_id,
                                                         tranche=o.tranche):
                    cancelled.append(j.job)
            if cancelled and not self.dry_run:
                self.guarded("settle", self._settle, cancelled)
            self.guarded("ended jobs", self._ended, now)
            self.guarded("done runs", self._done_runs)
            self.guarded("results sync", self._results_sync, now)
            complete = True
        finally:
            self.write_status(now, squeue_ok=squeue_ok, complete=complete)
        return self.summary()

    def _classify_jobs(self, jobs: Sequence[Job]) -> None:
        ours, not_ours = [], []
        for j in jobs:
            o, why = owner(j, self.book, self.me)
            if o is not None:
                ours.append((j, o))
            elif j.name.startswith("pm-"):
                not_ours.append({"job": j.job, "name": j.name, "state": j.state,
                                 "user": j.user, "why": why})
        self.ours, self.not_ours = ours, not_ours

    def _first_pass_notes(self) -> None:
        self.state["baseline"] = store.now_iso()
        self.state["baseline_why"] = self.rebaseline
        self.out(f"first pass ({self.rebaseline}): jobs and queue ends from before now go in "
                 "the ledger and the baseline, none of them is acted on, and no running job "
                 "is cancelled")
        if status_path(STATE_JSON).exists() and not self.carried:
            self.event("person", reason=f"a new baseline: {self.rebaseline}",
                       action="ends before now are not acted on; runs left with no live "
                              "link are reported one by one")

    def summary(self) -> dict:
        return {"events": list(self.events), "needs_person": list(self.needs_person)}

    def _settle(self, ids: Sequence[str]) -> None:
        """Wait up to settle_s for jobs this pass cancelled to leave squeue,
        so their ends are read in this pass."""
        deadline = time.time() + self.settle_s
        while True:
            states = launcher.job_states(list(ids))
            if not any(s in store.SLURM_LIVE_STATES or s == launcher.UNKNOWN_STATE
                       for s in states.values()):
                break
            if time.time() >= deadline:
                break
            self.sleep(2.0)
        jobs = squeue_jobs(self.me)
        if jobs is not None:
            self.jobs = jobs

    # -- 1. pending -------------------------------------------------------

    def _profile(self, owned: Owned) -> launcher.Profile | None:
        """The job's profile as its batch recorded it, else as the launcher
        has it now."""
        if owned.kind == "worker":
            name = (owned.entry or {}).get("profile")
            b = self.book.batches.get((owned.entry or {}).get("code_batch") or "") or \
                self.book.batches.get((owned.entry or {}).get("batch") or "")
        else:
            try:
                name = launcher.read_training_spec(owned.run_id)["profile"]
            except (launcher.LaunchError, OSError, ValueError, KeyError):
                return None
            b = None
            for e in reversed(self.book.chains.get(owned.run_id) or []):
                if e.get("batch") in self.book.batches:
                    b = self.book.batches[e["batch"]]
                    break
        if b is not None and name in (b.get("profiles") or {}):
            with contextlib.suppress(TypeError, KeyError, ValueError):
                return launcher.batch_profile(b, name)
        return launcher.PROFILES.get(name)

    def _pending(self, job: Job, owned: Owned, now: float) -> None:
        reason = job.reason or ""
        kw = {"job": job.job, "run_id": owned.run_id, "tranche": owned.tranche}
        stop = stopped(owned.run_id)
        if stop:
            self.note_once(f"stopped:{job.job}", "info", reason=f"a person stopped the run: "
                           f"{stop}", action="left pending as it is; pm stop cancels it", **kw)
            return
        if reason == DEPENDENCY_NEVER:
            why = f"its dependency ({job.dependency}) can never be met"
            self.cancel(job, owned, why, "dependency")
            self.event("person", reason=why, action="cancelled; a person decides what follows",
                       **kw)
            return
        prof = self._profile(owned)
        # The maintenance window: the arithmetic decides, not the reason.
        fit = self.maintenance_fit(job, prof, now)
        if fit is not None:
            if fit.action == "shortened":
                self.update(job, owned, "TimeLimit", str(fit.time_min), "shorten",
                            f"its limit of {int(job.limit_s // 60)} min would cross the "
                            f"maintenance window; {fit.time_min} min ends before it (reason "
                            f"{reason})")
            else:
                self.note_once(f"held:{job.job}", "wait", reason=(
                    "its limit would cross the maintenance window and less than its "
                    f"minimum ({prof.min_time_min if prof else '?'} min) fits before it"),
                    action="left pending; Slurm starts it after the window", **kw)
        if reason.startswith(CAP_PREFIXES):
            return
        since = job.eligible if job.eligible is not None and job.eligible <= now else job.submit
        if reason in WIDEN_REASONS and since is not None and now - since > PENDING_WIDEN_S:
            have = job.partitions
            extra = list((prof.overflow if prof else ())) + list(HELD_OVERFLOW if WIDEN_HELD
                                                                 else ())
            limit_min = (job.limit_s or 0) / 60
            add = []
            for p in extra:
                cap = launcher.PARTITION_MAX_MIN.get(p)
                if p not in have and p not in add and (cap is None or limit_min <= cap):
                    add.append(p)
            if add:
                self.update(job, owned, "Partition", ",".join(have + add), "partitions",
                            f"pending {(now - since) / 3600:.1f} h for {reason}; adds "
                            f"{','.join(add)}")
            else:
                self.note_once(f"widen:{job.job}", "wait", reason=(
                    f"pending {(now - since) / 3600:.1f} h for {reason}"),
                    action="every partition it may use is listed already", **kw)
        self._apply_exclude(job, owned)

    def maintenance_fit(self, job: Job, prof: launcher.Profile | None,
                        now: float) -> launcher.Fit | None:
        """The launcher's fit of pending ``job`` around the maintenance
        window when its limit, started now or at its begin time, would cross
        the window; None when it would not (a backfill hold whose limit ends
        before the window is left alone)."""
        if job.limit_s is None:
            return None
        w0, w1 = (time.mktime(t.timetuple()) for t in launcher.MAINTENANCE)
        start = job.eligible if job.eligible is not None and job.eligible > now else now
        if not (start < w1 and start + job.limit_s > w0):
            return None
        if w0 <= start:
            return None                    # starts in the window: Slurm holds it to its end
        begin = _now_dt(start) if start > now else None
        return launcher.fit_window(int(job.limit_s // 60),
                                   prof.min_time_min if prof else 60,
                                   now=_now_dt(now), begin=begin)

    # -- 2. running -------------------------------------------------------

    def _heartbeat(self, owned: Owned) -> dict | None:
        p = (paths.run_dir(owned.run_id) / store.HEARTBEAT if owned.kind == "link"
             else launcher.workers_dir() / str((owned.entry or {}).get("job")) / store.HEARTBEAT)
        with contextlib.suppress(OSError, ValueError):
            hb = json.loads(p.read_text())
            return hb if isinstance(hb, dict) else None
        return None

    def _sample(self, job: Job, hb: Mapping | None, now: float) -> list:
        """The job's samples ([heartbeat time, environment steps, GPU
        utilisation, state, update], oldest first) with this pass's
        heartbeat added when it is new."""
        samples = self.state["samples"].setdefault(job.job, [])
        own = own_heartbeat(hb, job)
        if own is not None and own.get("unix") is not None:
            row = [float(own["unix"]), own.get("env_steps"), own.get("gpu_util"),
                   own.get("state"), own.get("update")]
            if not samples or samples[-1][0] != row[0]:
                samples.append(row)
        samples[:] = [s for s in samples if now - s[0] <= SAMPLES_KEEP_S]
        return samples

    def contract_kind(self, rid: str | None) -> str | None:
        """The run's contract kind from its manifest (ictx-train,
        ictx-decode-pretrain, iw-pretrain, ...), read once per pass."""
        if not rid:
            return None
        if rid not in self._kinds:
            kind = None
            with contextlib.suppress(store.StoreError, OSError, ValueError, KeyError, TypeError):
                kind = (store.read_manifest(rid).get("contract") or {}).get("kind")
            self._kinds[rid] = kind
        return self._kinds[rid]

    def _rate(self, owned: Owned, hb: Mapping | None) -> tuple[str, float] | None:
        """(the key, the rate) status/rates.json gives this training: its
        contract kind at the heartbeat's arena count ("ictx-train@10") when
        the heartbeat gives one (``n_arenas``), else its contract kind; None
        for a worker, or with no file or no such key."""
        if owned.kind != "link" or not getattr(self, "rates", None):
            return None
        kind = self.contract_kind(owned.run_id)
        if not kind:
            return None
        n = (hb or {}).get("n_arenas")
        for key in ([f"{kind}@{n}"] if n is not None else []) + [kind]:
            if key in self.rates:
                return key, self.rates[key]
        return None

    def _running(self, job: Job, owned: Owned, now: float) -> bool:
        hb = self._heartbeat(owned)
        samples = self._sample(job, hb, now)
        stop = stopped(owned.run_id)
        if stop:
            # pm stop cancels the run's live links and says so when one is
            # still in squeue; a stopped run's link is not the watchdog's.
            self.note_once(f"stopped:{job.job}", "info", job=job.job, run_id=owned.run_id,
                           reason=f"a person stopped the run: {stop}",
                           action="its live link is left alone (pm stop cancels it)")
            return False
        role = "worker" if owned.kind == "worker" else "train"
        progress_s = None
        if role == "train" and self.contract_kind(owned.run_id) not in PROGRESS_EXEMPT_KINDS:
            progress_s = progress_window_s(self._profile(owned))
        rate = self._rate(owned, own_heartbeat(hb, job))
        stall = stall_reason(job, hb, samples, role=role, rate=rate[1] if rate else None,
                             now=now, progress_s=progress_s)
        if stall is None:
            return False
        kw = {"job": job.job, "run_id": owned.run_id, "tranche": owned.tranche}
        if self.first:
            # A first pass acts on nothing: its baseline would take this
            # cancel's end and leave the run with no link (B8 round 4).
            self.event("stall", reason=stall.why, action="not cancelled in a first pass; the "
                       "next pass decides", node=job.nodes, stall=stall.kind, **kw)
            return False
        self.event("stall", reason=stall.why, action="cancelling it; its end is handled as "
                   "any other", node=job.nodes, stall=stall.kind, **kw)
        ok = self.cancel(job, owned, stall.why, "stall")
        if ok and stall.kind in NODE_STALL_KINDS:
            self._count_node_stall(job, owned, stall, now)
        return ok

    def _count_node_stall(self, job: Job, owned: Owned, stall: Stall, now: float) -> None:
        """Count a stall on each of the job's nodes; a node with stalls of
        NODE_STALLS different runs within NODE_STALL_WINDOW_S goes on the
        exclude list for EXCLUDE_EXPIRE_S, and a person is told."""
        who = owned.run_id or f"worker job {job.job}"
        for node in expand_hostlist(job.nodes):
            stalls = [s for s in self.state["node_stalls"].get(node) or []
                      if isinstance(s, dict) and isinstance(s.get("unix"), (int, float))
                      and now - s["unix"] <= NODE_STALL_WINDOW_S]
            stalls.append({"job": job.job, "run": who, "kind": stall.kind, "unix": now,
                           "time": store.now_iso(), "why": stall.why})
            self.state["node_stalls"][node] = stalls
            runs = sorted({s.get("run") for s in stalls})
            excl = self.exclude_nodes()
            if len(runs) < NODE_STALLS or node in excl:
                continue
            until = now + EXCLUDE_EXPIRE_S
            excl[node] = {"added": store.now_iso(), "added_unix": now, "expires_unix": until,
                          "by": "pm watchdog", "stalls": stalls}
            self._write_exclude()
            self.event("exclude", job=job.job, run_id=owned.run_id, tranche=owned.tranche,
                       reason=f"stalls of {len(runs)} runs on {node} within "
                              f"{NODE_STALL_WINDOW_S / 3600:g} h: {', '.join(runs)}",
                       action=f"added {node} to {EXCLUDE_JSON} until "
                              f"{_now_dt(until):%Y-%m-%d %H:%M}; pending launcher jobs get it "
                              "in ExcNodeList")
            self.event("person", job=job.job, run_id=owned.run_id, tranche=owned.tranche,
                       reason=f"{node} is on the exclude list for "
                              f"{EXCLUDE_EXPIRE_S / 3600:g} h: stalls of {', '.join(runs)}",
                       action=f"removing its entry from {EXCLUDE_JSON} lifts it, from pending "
                              "jobs too")

    def exclude_nodes(self) -> dict:
        """The exclude list ({node: entry}), read once per pass."""
        if self._exclude is None:
            d = _read_json(status_path(EXCLUDE_JSON), {})
            nodes = d.get("nodes") if isinstance(d, dict) else None
            self._exclude = dict(nodes) if isinstance(nodes, dict) else {}
        return self._exclude

    def _write_exclude(self) -> None:
        if not self.dry_run:
            store.atomic_write_json(status_path(EXCLUDE_JSON), {"nodes": self.exclude_nodes()})

    def _expire_exclude(self, now: float) -> None:
        """Lift the watchdog's own entries EXCLUDE_EXPIRE_S after it added
        them; an entry a person wrote (no ``expires_unix``) stays."""
        excl = self.exclude_nodes()
        gone = [n for n, e in excl.items() if isinstance(e, dict)
                and isinstance(e.get("expires_unix"), (int, float)) and e["expires_unix"] <= now]
        if not gone:
            return
        for n in gone:
            excl.pop(n)
        self._write_exclude()
        self.event("exclude", reason=f"{EXCLUDE_EXPIRE_S / 3600:g} h since it added "
                   f"{', '.join(sorted(gone))}", action=f"lifted {', '.join(sorted(gone))} from "
                   f"{EXCLUDE_JSON}; pending jobs lose them in this pass")

    def _apply_exclude(self, job: Job, owned: Owned) -> None:
        """Make a pending job's ExcNodeList hold every listed node, and lose
        the nodes the watchdog put there that the list no longer holds."""
        want = set(self.exclude_nodes())
        mine = set(self.state["exc_applied"].get(job.job) or [])
        have = set(expand_hostlist(job.exc_nodes))
        lift = (mine - want) & have
        add = want - have
        if not lift and not add:
            return
        new = sorted((have - lift) | want)
        why = "; ".join(x for x in (
            f"nodes on the exclude list ({EXCLUDE_JSON}): {','.join(sorted(add))}" if add else "",
            f"nodes lifted from it: {','.join(sorted(lift))}" if lift else "") if x)
        if self.update(job, owned, "ExcNodeList", ",".join(new), "exclude", why) and \
                not self.dry_run:
            self.state["exc_applied"][job.job] = sorted((mine & want) | add)
            self.save_state()

    # -- 3. ended ---------------------------------------------------------

    def _recorded(self) -> dict[str, Owned]:
        out: dict[str, Owned] = {}
        for job, rec in self.book.links.items():
            if rec.get("run_id") and store.manifest_path(rec["run_id"]).exists():
                out[job] = Owned("link", run_id=rec["run_id"])
        for job, entry in self.book.workers.items():
            out[job] = Owned("worker", tranche=entry.get("tranche"), entry=entry)
        return out

    def _ended(self, now: float) -> None:
        """The launcher's jobs of this store that left squeue: a ledger row
        per start, then what each end needs. An end waits for its accounting
        record up to ACCT_WAIT_S (a job the watchdog cancelled does not);
        nothing is decided in a pass where sacct does not answer."""
        live = {j.job for j in self.jobs if j.live}
        live_names = {j.name for j in self.jobs if j.live}
        if not self.first:
            # First, so a dead worker's runs count as waiting when its
            # replacement is weighed below.
            self.guarded("dead claims", self._return_dead_claims, live)
        recorded = self._recorded()
        for job in [j for j in self.state["gone_since"] if j in live]:
            self.state["gone_since"].pop(job)
        gone = [job for job in recorded if job not in live]
        todo = [job for job in gone if job not in self.state["handled"]
                or job not in self.state["ledgered"]]
        acct = sacct_records(todo) if todo else {}
        if acct is None:
            # A first pass that cannot read sacct takes no baseline: the
            # ends it could not read would be acted on by the next pass.
            self.acct_failed = True
            self.event("note", reason="sacct did not answer",
                       action="ends and ledger rows wait for the next pass" + (
                           "; this first pass saves no baseline" if self.first else ""))
            todo, acct = [], {}
        rows = []
        baselined: dict[str, list[str]] = {}
        for job in sorted(todo, key=lambda j: int(j) if j.isdigit() else 0):
            o = recorded[job]
            recs = acct.get(job)
            st = acct_state(recs)
            since = self.state["gone_since"].setdefault(job, now)
            waited = now - float(since)
            if st in store.SLURM_LIVE_STATES:
                # Live by Slurm's accounting, though squeue did not list it
                # (it answered before the job was submitted, or lagged):
                # nothing ended. The next pass sees it in squeue. One that
                # sacct still calls live ACCT_WAIT_S later is a runaway
                # accounting record: reported once, its end never decided.
                if waited >= ACCT_WAIT_S:
                    self.note_once(f"acct-live:{job}", "person", job=job, run_id=o.run_id,
                                   tranche=o.tranche, reason=(
                                       f"sacct calls job {job} {st} {waited / 60:.0f} min after "
                                       "it left squeue (a runaway accounting record?)"),
                                   action="its end is not acted on while sacct calls it live; "
                                          f"a person checks it (sacct -j {job})")
                continue
            if job not in self.state["ledgered"]:
                if recs:
                    rows += self.ledger_rows(job, o, recs)
                    if all(_unix(r.get("End")) is not None for r in recs):
                        self.state["ledgered"][job] = store.now_iso()
                elif self.first or waited >= ACCT_WAIT_S:
                    self.state["ledgered"][job] = "no accounting record"
            if job in self.state["handled"]:
                if job in self.state["ledgered"]:
                    self.state["gone_since"].pop(job, None)
                continue
            if self.first:
                self.state["handled"][job] = "baseline"
                if o.kind == "link":
                    baselined.setdefault(o.run_id, []).append(job)
                continue
            if st is None and job not in self.state["cancelled"] and waited < ACCT_WAIT_S:
                continue
            done = self.guarded("ended job", self._end_one, job, o, st, live, live_names,
                                job=job, run_id=o.run_id, tranche=o.tranche)
            if done:
                self.state["handled"][job] = store.now_iso()
                self.state["samples"].pop(job, None)
                if job in self.state["ledgered"]:
                    self.state["gone_since"].pop(job, None)
                self.save_state()
        if rows:
            self.append_ledger(rows)
        for rid, jobs in baselined.items():
            self.guarded("baseline", self._report_orphan, rid, jobs, live_names, run_id=rid)

    def _end_one(self, job: str, o: Owned, st: str | None, live: set[str],
                 live_names: set[str]) -> bool:
        if o.kind == "link":
            return self._link_end(job, o, st, live_names)
        return self._worker_end(job, o, st, live)

    def _report_orphan(self, rid: str, jobs: Sequence[str], live_names: set[str]) -> None:
        """A first pass took the ends of ``jobs`` into its baseline: report the
        run when it is running or planned and no link of it is live, since
        no later pass will act on those ends."""
        status = store.read_manifest(rid)["status"]
        if status not in ("running", "planned") or launcher.link_name(rid) in live_names \
                or stopped(rid):
            return
        self.event("person", job=jobs[-1], run_id=rid, reason=(
            f"the first pass ({self.rebaseline}) took the end of job(s) {', '.join(jobs)} into "
            f"its baseline; the run is {status} and no link of it is live"),
            action="left for a person: the watchdog does not act on ends before its baseline")

    def _link_end(self, job: str, o: Owned, st: str | None, live_names: set[str]) -> bool:
        rid = o.run_id
        d = decide_link_end(rid, job, state=st, cancelled=self.state["cancelled"].get(job),
                            live_link=launcher.link_name(rid) in live_names)
        self.ended_now.append({"job": job, "run_id": rid, "state": st, "action": d.action,
                               "why": d.why})
        if d.action == "wait":
            return False
        if d.action == "none":
            self.out(f"ended        job={job} run={rid}: {st}; {d.why}")
            return True
        if d.action == "person":
            self.event("person", job=job, run_id=rid, reason=d.why,
                       action="left for a person; nothing resubmitted")
            return True
        if d.action == "stopped":
            self.event("info", job=job, run_id=rid, reason=d.why,
                       action="left alone: a person's decision; nothing resubmitted")
            return True
        if d.action == "mark_failed":
            return self._mark_failed(job, rid, d.why)
        return self.resubmit_link(job, rid, d.why, resume=d.action == "resume")

    def _mark_failed(self, job: str, rid: str, why: str) -> bool:
        if self.dry_run:
            self.event("code_error", job=job, run_id=rid, reason=why,
                       action="would mark the run failed (cause raised) and report it")
            return True
        err = launcher.set_stopped(rid, "failed", f"{REASON_PREFIX}{why}", "raised",
                                   when=("running", "planned"))
        self.event("code_error", job=job, run_id=rid, reason=why,
                   action=("marked the run failed (cause raised); reported" if err is None
                           else f"could not mark it failed: {err}"))
        self.event("person", job=job, run_id=rid, reason=why,
                   action="a code error is reported, not resubmitted")
        return True

    def _link_batch(self, rid: str, job: str) -> dict | None:
        """The batch the ended link ran (its link_start or submitted event),
        else the run's newest batch on record."""
        events = self.book.chains.get(rid) or launcher.chain_events(rid)
        mine = [e for e in events if str(e.get("job")) == job and e.get("batch")]
        rest = [e for e in events if e.get("batch")]
        for e in reversed(mine + rest):
            with contextlib.suppress(launcher.LaunchError, OSError, ValueError):
                return launcher.read_batch(e["batch"])
        return None

    def resubmit_link(self, job: str, rid: str, why: str, *, resume: bool) -> bool:
        """Submit the next link of ``rid`` from the batch its ended link ran
        (``launcher.submit_link``, as the link itself does at a time limit),
        after ``store.mark_resume`` for a failed or killed training, within
        the store's limit and WATCHDOG_RESUBMITS. Returns whether the end
        is handled (False: try again next pass)."""
        n = resubmits_without_progress(rid)
        if n >= WATCHDOG_RESUBMITS:
            self.event("person", job=job, run_id=rid, reason=(
                f"{why}; the watchdog resubmitted it {n} times since its resume point last "
                f"advanced (WATCHDOG_RESUBMITS = {WATCHDOG_RESUBMITS})"),
                action="left for a person; nothing resubmitted")
            return True
        batch = self._link_batch(rid, job)
        m = store.read_manifest(rid)
        problem = None
        if batch is None:
            problem = "no batch record of the run can be read"
        elif not Path(str(batch["code"].get("snapshot"))).is_dir():
            problem = f"its batch's snapshot {batch['code'].get('snapshot')} is gone"
        elif (m.get("code") or {}).get("sha") not in (None, batch["code"].get("sha")):
            problem = (f"the run ran code {m['code']['sha']}, and its batch is "
                       f"{batch['code'].get('sha')}")
        elif resume and not launcher.resume_path(rid).exists():
            # A running training without one starts fresh (run_link decides,
            # and refuses a fresh start into a ckpts/ that has checkpoints);
            # a failed or killed one continues only from its resume point.
            problem = f"it is {m['status']} and has no resume file ({launcher.resume_path(rid)})"
        if problem:
            self.event("person", job=job, run_id=rid, reason=f"{why}; {problem}",
                       action="left for a person; nothing resubmitted")
            return True
        # The watchdog's own stall cancel of this job, from its state file,
        # the one record of who cancelled it: sacct reads a person's scancel
        # the same way, and a submitted event's own_cancel only echoes what
        # an earlier submit was passed. submit_link lets that job's
        # unstarted end through.
        own = self.state["cancelled"].get(job) or {}
        own_cancel = job if own.get("for") == "stall" else None
        if self.dry_run:
            self.event("resubmit", job=job, run_id=rid, reason=why, action=(
                ("would record pm resume (store.mark_resume), then " if resume else "would ")
                + f"submit link {launcher.links_run(rid) + 1} from batch {batch['batch']}"))
            launcher.submit_link(rid, batch, launcher.links_run(rid) + 1,
                                 reason=REASON_PREFIX + why, dry_run=True, out=self.out,
                                 own_cancel=own_cancel)
            return True
        lock_path = paths.queue_dir() / launcher.LAUNCH_LOCK
        try:
            lock = launcher.take_lock(lock_path, "pm watchdog")
        except launcher.LaunchError as exc:
            self.out(f"deferred     run={rid}: {exc}; next pass")
            return False
        try:
            jobs = launcher.my_jobs()
            if jobs is None:
                self.out(f"deferred     run={rid}: squeue did not answer; next pass")
                return False
            live = launcher.live_named(jobs, launcher.link_name(rid))
            if live:
                self.out(f"ended        job={job} run={rid}: live link {live}; nothing to do")
                return True
            stop = stopped(rid)
            if stop:
                self.event("info", job=job, run_id=rid, reason=f"{why}; a person stopped the "
                           f"run: {stop}", action="nothing resubmitted")
                return True
            m = store.read_manifest(rid)
            if resume:
                if m["status"] not in store.STOPPED:
                    self.out(f"ended        job={job} run={rid}: now {m['status']}; nothing "
                             "to do")
                    return True
                if launcher.resume_mark(rid, m) is None:
                    try:
                        store.mark_resume(rid, REASON_PREFIX + why)
                    except store.StoreError as exc:
                        self.event("person", job=job, run_id=rid, reason=f"{why}; {exc}",
                                   action="the store refused pm resume; nothing resubmitted")
                        return True
            link = launcher.links_run(rid) + 1
            try:
                new = launcher.submit_link(rid, batch, link, reason=REASON_PREFIX + why,
                                           out=self.out, own_cancel=own_cancel)
            except (launcher.LaunchError, store.StoreError) as exc:
                self._submit_failed(job, rid, why, exc)
                return False
        finally:
            launcher.drop_lock(lock_path, lock)
        self.state["submit_fail"].pop(rid, None)
        self.event("resubmit", job=job, run_id=rid, reason=why,
                   action=(("recorded pm resume, then " if resume else "")
                           + f"submitted link {link} as job {new} from batch {batch['batch']}"),
                   new_job=new)
        self._exclude_new_link(new, rid)
        return True

    def _submit_failed(self, job: str, rid: str, why: str, exc: Exception) -> None:
        """A resubmission whose submit failed is tried again next pass; after
        SUBMIT_FAIL_PASSES passes or SUBMIT_FAIL_S a person hears of it, once."""
        now = self.clock()
        f = self.state["submit_fail"].setdefault(rid, {"first_unix": now, "n": 0})
        f["n"] = int(f.get("n", 0)) + 1
        first = float(f.get("first_unix", now))
        self.event("note", job=job, run_id=rid, reason=f"{why}; submit failed: {exc}",
                   action="next pass tries again")
        if f["n"] >= SUBMIT_FAIL_PASSES or now - first >= SUBMIT_FAIL_S:
            self.note_once(f"submit-fail:{rid}:{job}", "person", job=job, run_id=rid, reason=(
                f"{why}; the resubmission failed {f['n']} times over {(now - first) / 60:.0f} "
                f"min: {str(exc)[:500]}"), action="the watchdog keeps trying each pass; a "
                "person decides")
        self.save_state()

    def _exclude_new_link(self, new: str, rid: str) -> None:
        """submit_link takes no exclude list: give the new link's job the
        nodes on the list now, with scontrol, as a pending job gets them."""
        nodes = sorted(self.exclude_nodes())
        if not nodes or not launcher.is_job_id(str(new)):
            return
        j = Job(job=str(new), name=launcher.link_name(rid), state="PENDING")
        if self.update(j, Owned("link", run_id=rid), "ExcNodeList", ",".join(nodes), "exclude",
                       f"nodes on the exclude list ({EXCLUDE_JSON}): {','.join(nodes)}"):
            self.state["exc_applied"][str(new)] = nodes
            self.submitted_now.add(str(new))
            self.save_state()

    # -- workers ----------------------------------------------------------

    def _return_dead_claims(self, live: set[str]) -> None:
        base = launcher.claimed_dir()
        if not base.exists():
            return
        dead = [d.name for d in base.iterdir() if d.is_dir() and launcher.is_job_id(d.name)
                and d.name not in live and any(d.glob("*.json*"))]
        if not dead:
            return
        # A stopped run's claim goes back too: the worker that claims it next
        # sends it to done/ with outcome stopped (B7 round 16).
        held = sorted({f.name.split(".json")[0] for j in dead for f in (base / j).glob("*.json*")
                       if stopped(f.name.split(".json")[0])})
        note = (f"; stopped runs among them go to done/ when a worker claims them: {held}"
                if held else "")
        if self.dry_run:
            self.event("claims", reason=f"claim directories of jobs no longer live: {dead}",
                       action="would return them to the queue "
                              f"(launcher.return_dead_claims_staged){note}")
            return
        lines: list[str] = []
        returned = launcher.return_dead_claims_staged("watchdog", out=lines.append)
        for ln in lines:
            self.out(ln)
        if returned:
            self.event("claims", reason=f"claim directories of jobs no longer live: {dead}",
                       action=f"returned {len(returned)} runs to todo: {returned[:20]}{note}",
                       runs=returned)

    def _worker_end(self, job: str, o: Owned, st: str | None, live: set[str]) -> bool:
        entry = o.entry or {}
        cancelled = self.state["cancelled"].get(job)
        self.ended_now.append({"job": job, "tranche": o.tranche, "state": st})
        if st in (None, "COMPLETED") and cancelled is None:
            self.out(f"ended        job={job} tranche={o.tranche}: {st}")
            return True
        replace = (cancelled is not None and cancelled.get("for") == "stall") or \
            st in NODE_STATES
        if not replace:
            if st and st != "COMPLETED":
                self.event("info", job=job, tranche=o.tranche, reason=f"the worker ended {st}",
                           action="nothing: its runs return to the queue and workers rerun "
                                  "them within the store's caps")
            return True
        return self.replace_worker(job, o, entry,
                                   cancelled.get("why") if cancelled else f"Slurm ended it {st}")

    def replace_worker(self, job: str, o: Owned, entry: Mapping, why: str) -> bool:
        """Submit one worker in place of ``job``, from the batch whose code
        it ran, with the launcher's own sbatch call (fit_window, sbatch_args,
        worker_script) and record it in that batch, under the launch lock,
        when runs of its tranche and profile wait and none of its tranche's
        workers of that code is live. At most WATCHDOG_RESUBMITS in a row."""
        tranche, pname, sha = o.tranche, entry.get("profile"), entry.get("sha")
        depth, cur = 0, entry
        while cur and cur.get("replaces"):
            depth += 1
            cur = self.book.workers.get(str(cur["replaces"]))
        if depth >= WATCHDOG_RESUBMITS:
            self.event("person", job=job, tranche=tranche, reason=(
                f"{why}; it was already a replacement {depth} deep"),
                action="left for a person; no worker submitted")
            return True
        waiting = []
        tdir = launcher.todo_dir()
        if tdir.exists():
            for f in sorted(tdir.glob("*.json")):
                # A queue file that cannot be read, or has no run id, or whose
                # manifest cannot be read, counts as no waiting run.
                with contextlib.suppress(Exception):
                    rec = json.loads(f.read_text())
                    rid = rec.get("run_id")
                    # A stopped run waits for nothing (pm stop).
                    if rid and rec.get("tranche") == tranche and rec.get("profile") == pname \
                            and not stopped(rid):
                        msha = (store.read_manifest(rid).get("code") or {}).get("sha")
                        if msha in (None, sha):
                            waiting.append(rid)
        live_workers = [j for j, e in self.book.workers.items()
                        if j in {x.job for x in self.jobs if x.live}
                        and e.get("tranche") == tranche and e.get("sha") == sha]
        if not waiting or live_workers:
            self.event("info", job=job, tranche=tranche, reason=why, action=(
                "no replacement: " + (f"live workers {live_workers} of its code" if live_workers
                                      else "no runs of its tranche wait")))
            return True
        b = self.book.batches.get(entry.get("code_batch")) or \
            self.book.batches.get(entry.get("batch"))
        if b is None or not Path(str(b["code"].get("snapshot"))).is_dir() or \
                pname not in (b.get("profiles") or {}):
            self.event("person", job=job, tranche=tranche, reason=f"{why}; its batch or "
                       "snapshot is gone", action="left for a person; no worker submitted")
            return True
        prof = launcher.batch_profile(b, pname)
        n = sum(1 for bb in self.book.batches.values() if bb.get("tranche") == tranche
                for j in bb.get("jobs") or [] if j.get("kind") == "worker") + 1
        wname = launcher.worker_name(tranche, n)
        fit = launcher.fit_window(prof.time_min, prof.min_time_min, now=_now_dt(self.clock()))
        args = launcher.sbatch_args(prof, wname, fit, prof.k)
        if self.exclude_nodes():
            args.append(f"--exclude={','.join(sorted(self.exclude_nodes()))}")
        script = launcher.worker_script(b, tranche, pname)
        if self.dry_run:
            self.event("replace", job=job, tranche=tranche, reason=why,
                       action=f"would submit {wname} ({len(waiting)} runs wait): sbatch "
                              + " ".join(args))
            return True
        lock_path = paths.queue_dir() / launcher.LAUNCH_LOCK
        try:
            lock = launcher.take_lock(lock_path, "pm watchdog")
        except launcher.LaunchError as exc:
            self.out(f"deferred     tranche={tranche}: {exc}; next pass")
            return False
        try:
            new = launcher.sbatch(args, script)
            home = self.book.batches.get(entry.get("batch")) or b
            path = launcher.batches_dir() / f"{home['batch']}.json"
            rec = json.loads(path.read_text())
            rec.setdefault("jobs", []).append({
                "kind": "worker", "job": new, "name": wname, "profile": pname, "k": prof.k,
                "time_min": fit.time_min, "window": fit.action, "sha": sha,
                "code_batch": b["batch"], "replaces": job, "by": "pm watchdog"})
            store.atomic_write_json(path, rec)
        finally:
            launcher.drop_lock(lock_path, lock)
        if self.exclude_nodes():
            # Its --exclude came from the list: lifted from it like any other.
            self.state["exc_applied"][str(new)] = sorted(self.exclude_nodes())
            self.submitted_now.add(str(new))
        self.event("replace", job=job, tranche=tranche, reason=why,
                   action=f"submitted {wname} as job {new} ({len(waiting)} runs wait)",
                   new_job=new)
        self.save_state()
        return True

    # -- protocol runs that ended in done/ --------------------------------

    def _done_runs(self) -> None:
        """Read the protocol runs that reached ``queue/done/`` since the last
        pass: an infrastructure failure goes back through
        ``launcher.rerun`` (the store's limit applies); a code error, a
        refusal (TOO_LONG, a check, a store limit), a crash past the
        worker's count and an end two workers could not record are reported.
        A file sent back to todo/ with its PENDING_END after one refusal is
        the next worker's to record (B7 round 15), and the watchdog leaves it."""
        d = launcher.done_dir()
        if not d.exists():
            return
        for f in sorted(d.glob("*.json")):
            self.guarded("done run", self._done_file, f, run_id=f.name[:-len(".json")])

    def _done_file(self, f: Path) -> None:
        seen = self.state["done_seen"]
        name = f.name[:-len(".json")]
        try:
            raw = f.read_bytes()
        except OSError:
            return                        # moved or unreadable now: the next pass reads it
        try:
            rec = json.loads(raw)
        except ValueError:
            rec = None
        if not isinstance(rec, dict):
            # Seen first, by its bytes, so the error is raised (and reported)
            # once, not at every pass; a changed file is read again.
            key = f"no record:{hashlib.sha256(raw).hexdigest()[:16]}"
            if seen.get(name) == key:
                return
            seen[name] = key
            raise ValueError(f"{f} holds no queue record (it is not a JSON object)")
        rid = rec.get("run_id") or name
        key = f"{len(rec.get('history') or [])}:{rec.get('outcome')}"
        if seen.get(rid) == key:
            return
        seen[rid] = key
        if self.first:
            return
        self._done_run(rid, rec)
        self.save_state()

    def _done_run(self, rid: str, rec: Mapping) -> None:
        outcome = rec.get("outcome")
        kw = {"run_id": rid, "tranche": rec.get("tranche")}
        if outcome == "complete":
            return
        try:
            m = store.read_manifest(rid)
        except (store.StoreError, OSError, ValueError):
            m = None
        cause = store.end_cause(m) if m else None
        stop = stopped(rid)
        # A stop lifted since leaves the queue's outcome stopped, or the run
        # killed with cause stopped (pm stop's end, or the driver's signal end
        # relabelled with store.relabel_stopped, B7 round 17).
        killed_stopped = m is not None and m["status"] == "killed" and cause == launcher.STOPPED
        if stop or outcome == launcher.STOPPED or killed_stopped:
            self.event("info", reason=f"queue outcome {outcome}; a person stopped the run"
                       + (f": {stop}" if stop else " (pm stop, lifted since)"),
                       action="left alone: a person's decision", **kw)
            return
        why = str((m or {}).get("reason") or "")[:300]
        if outcome == launcher.END_NOT_RECORDED:
            # Since B7 round 15 the first refusal goes back to todo/ with the
            # end the worker meant to record (PENDING_END) and the next
            # worker records it; a file here was refused twice.
            hist = [e for e in rec.get("history") or [] if isinstance(e, dict)]
            last = hist[-1] if hist else {}
            err = (last.get("why") if last.get("event") == launcher.END_NOT_RECORDED
                   else None) or rec.get(launcher.END_NOT_RECORDED) or why
            meant = next((e[launcher.PENDING_END] for e in reversed(hist)
                          if e.get("event") == "ended"
                          and isinstance(e.get(launcher.PENDING_END), dict)), None)
            self.event("person", reason=f"the workers could not record the run's end: "
                       f"{str(err)[:300]}" + (
                           f"; the end to record: {meant.get('status')} (cause "
                           f"{meant.get('cause')}): {str(meant.get('reason'))[:300]}"
                           if meant else ""),
                       action="left for a person", **kw)
            return
        if outcome == "failed" and m is not None and m["status"] == "failed":
            act = CAUSE_ACTIONS.get(cause, (None, "person"))[1]
            if act == "launcher" or store.superseded(m) is not None:
                return
            if act == "classify":
                kind, what = classify_failure(str(m.get("reason") or ""),
                                              ran_before=self._sibling_ran(rec))
                if kind == "infra":
                    self.rerun_protocol(rid, f"it failed on an infrastructure fault, {what}",
                                        rec)
                    return
                self.event("person", reason=f"code error, reported: {what}",
                           action="left for a person; nothing resubmitted", **kw)
                return
            self.event("person", reason=f"failed with cause {cause}: {why}",
                       action="left for a person; nothing resubmitted", **kw)
            return
        last = (rec.get("history") or [{}])[-1]
        queue_why = str(last.get("why") or "")[:4000] if isinstance(last, dict) else ""
        self.event("person", reason=f"queue outcome {outcome}, manifest "
                   f"{(m or {}).get('status')} (cause {cause}): {why}"
                   + (f"; the queue's record: {queue_why}" if queue_why else ""),
                   action="left for a person; nothing resubmitted", **kw)

    def _sibling_ran(self, rec: Mapping) -> bool:
        """Whether a run of the same tranche, profile and config but another
        protocol seed completed (the config ran before)."""
        def shape(args):
            a = [str(x) for x in args or []]
            out = []
            skip = {"--run-id", "--protocol-seed", "--log"}
            i = 0
            while i < len(a):
                if a[i] in skip:
                    i += 2
                    continue
                out.append(a[i])
                i += 1
            return out
        want = shape(rec.get("args"))
        for f in launcher.done_dir().glob("*.json"):
            with contextlib.suppress(OSError, ValueError):
                o = json.loads(f.read_text())
                if o.get("run_id") != rec.get("run_id") and o.get("outcome") == "complete" \
                        and o.get("tranche") == rec.get("tranche") \
                        and o.get("profile") == rec.get("profile") \
                        and shape(o.get("args")) == want:
                    return True
        return False

    def rerun_protocol(self, rid: str, why: str, rec: Mapping) -> None:
        kw = {"run_id": rid, "tranche": rec.get("tranche")}
        stop = stopped(rid)
        if stop:
            self.event("info", reason=f"{why}; a person stopped the run: {stop}",
                       action="not planned again", **kw)
            return
        if self.dry_run:
            self.event("rerun", reason=why, action="would plan it again (launcher.rerun) "
                       "within the store's limit", **kw)
            return
        try:
            launcher.rerun(rid, REASON_PREFIX + why, out=self.out)
        except (launcher.LaunchError, store.StoreError) as exc:
            self.event("person", reason=f"{why}; {str(exc)[:4000]}",
                       action="the launcher or the store refused the rerun; left for a "
                              "person", **kw)
            return
        self.event("rerun", reason=why, action="planned again (launcher.rerun); back in todo",
                   **kw)

    # -- 4. records -------------------------------------------------------

    def _results_sync(self, now: float) -> None:
        """B20's nightly results copy, through the hook
        ``results_sync_status``: an ``alert`` once per key of
        ``results_sync_problem`` (a sync that failed or did not push, no
        record, a last push over RESULTS_SYNC_MAX_AGE_S old, then once a
        day). Nothing while the tree has no results_sync module."""
        found = results_sync_problem(results_sync_status(), now)
        if found is not None:
            self.note_once(f"results-sync:{found[0]}", "alert", reason=found[1],
                           action="nothing done; `scripts/pm results-sync --status` shows the "
                                  "records, and a person decides")

    def _check_pool(self) -> None:
        """The used file count of the store's file system against
        POOL_FILE_LIMIT, into status.json (``pool_files``). Headroom under
        each floor of POOL_HEADROOM_ALERTS is an ``alert``, once, naming the
        lowest floor crossed; a floor the headroom is back over alerts again
        the next time it is crossed."""
        used = pool_files_used(self.root)
        headroom = None if used is None else POOL_FILE_LIMIT - used
        self.pool = {"path": self.root, "used": used, "limit": POOL_FILE_LIMIT,
                     "headroom": headroom, "alerts_below": list(POOL_HEADROOM_ALERTS)}
        if headroom is None:
            return
        noted = self.state["noted"]
        under = [f for f in POOL_HEADROOM_ALERTS if headroom < f]
        for f in POOL_HEADROOM_ALERTS:
            if f not in under:
                noted.pop(f"pool-files:{f}", None)
        if not under:
            return
        floor = min(under)
        self.note_once(f"pool-files:{floor}", "alert", reason=(
            f"the store's file system ({self.root}) has {used:,} files in use (df -i), "
            f"{headroom:,} under the pool's per-user limit of {POOL_FILE_LIMIT:,} "
            f"(POOL_FILE_LIMIT): less than {floor:,} left"), action=(
            "nothing done; at the limit every new file on the pool fails with EDQUOT, the "
            "watchdog's state and status.json included. A person frees files there"))
        for f in under:
            noted.setdefault(f"pool-files:{f}", store.now_iso())

    def alert_no_room(self) -> dict:
        """The ``alert`` of a pass whose writes the file system refused for
        room (``no_room``), written without a new file (``alert``): stderr,
        and events.log when it exists. status.json and the state may be
        those of the last pass that could write them."""
        first = self.no_room[0]
        where = sorted({str(e.filename) for e in self.no_room if e.filename})
        return alert(f"a watchdog pass hit {no_room_text(first)}",
                     "this alert went to the job's log (stderr) and events.log only; a "
                     f"watchdog job that saw it gives its successor a log in {SCRATCH_LOGS} "
                     f"or {HOME_LOGS}, and a person frees files on the pool",
                     dry_run=self.dry_run, refused=where[:20])

    def _rates(self) -> dict[str, float]:
        """status/rates.json's rates by run kind ({"kinds": {"ictx-train@10":
        steps per second, ...}}), or {} with no file: no throughput rule."""
        d = _read_json(status_path(RATES_JSON), {})
        kinds = d.get("kinds") if isinstance(d, dict) else None
        out = {}
        for k, v in (kinds if isinstance(kinds, dict) else {}).items():
            v = v.get("steps_per_s") if isinstance(v, dict) else v
            with contextlib.suppress(TypeError, ValueError):
                if float(v) > 0 and math.isfinite(float(v)):
                    out[str(k)] = float(v)
        return out

    def _thread_of(self, o: Owned) -> str:
        def thread(rid: str) -> str | None:
            with contextlib.suppress(store.StoreError):
                p = store.parse_run_id(rid)
                return "T0" if p.kind in store.NONPAPER_KINDS else p.thread
            return None
        if o.kind == "link":
            return thread(o.run_id) or "?"
        t = _read_json(launcher.tranches_dir() / f"{o.tranche}.json", {})
        threads = sorted({x for x in (thread(r) for r in (t.get("runs") or [])) if x})
        return "+".join(threads) or "?"

    def ledger_rows(self, job: str, o: Owned, recs: Sequence[Mapping]) -> list[dict]:
        rows = []
        for r in recs:
            if _unix(r.get("End")) is None:
                continue
            tres = str(r.get("AllocTRES") or "")
            gtype = (re.search(r"gres/gpu:([A-Za-z0-9_]+)=", tres) or [None, ""])[1]
            gpus = int((re.search(r"gres/gpu=(\d+)", tres) or [None, 0])[1] or 0)
            try:
                secs = int(r.get("ElapsedRaw") or 0)
            except ValueError:
                secs = 0
            rows.append({
                "job": job, "start": r.get("Start"), "name": r.get("JobName"),
                "kind": o.kind, "run_or_tranche": o.run_id or o.tranche,
                "thread": self._thread_of(o), "partition": r.get("Partition"),
                "node": r.get("NodeList"), "gpu_type": gtype, "gpus": gpus,
                "elapsed_s": secs, "elapsed": f"{secs // 3600}:{secs % 3600 // 60:02d}:"
                                              f"{secs % 60:02d}",
                "gpu_hours": round(gpus * secs / 3600.0, 4),
                "state": str(r.get("State") or "").split()[0], "exit_code": r.get("ExitCode"),
                "end": r.get("End")})
        return rows

    def append_ledger(self, rows: list[dict]) -> None:
        """Append rows to status/ledger.csv that it does not hold yet (one
        per job start)."""
        p = status_path(LEDGER_CSV)
        have = set()
        if p.exists():
            with open(p, newline="") as f:
                have = {(r["job"], r["start"]) for r in csv.DictReader(f)}
        new = [r for r in rows if (r["job"], r["start"]) not in have]
        if not new:
            return
        if self.dry_run:
            self.out(f"DRY RUN ledger: would add {len(new)} rows to {p}")
            return
        p.parent.mkdir(parents=True, exist_ok=True)
        head = not p.exists()
        with open(p, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=LEDGER_COLUMNS)
            if head:
                w.writeheader()
            w.writerows(new)

    def _job_status(self, j: Job, o: Owned, now: float) -> dict:
        hb = self._heartbeat(o)
        own = own_heartbeat(hb, j)
        samples = self.state["samples"].get(j.job) or []
        got = None
        if samples:
            pts = [s for s in samples if s[1] is not None and s[3] == "running"
                   and not at_start(s)]
            if len(pts) >= 2:
                win = min(RATE_WINDOW_S, pts[-1][0] - pts[0][0])
                got = observed_rate(pts, win) if win > 0 else None
        rate = self._rate(o, own)
        return {
            "job": j.job, "name": j.name, "kind": o.kind, "run_id": o.run_id,
            "tranche": o.tranche, "state": j.state, "reason": j.reason,
            "partition": j.partition, "node": j.nodes,
            "age_s": None if j.submit is None else round(now - j.submit),
            "running_s": None if j.start is None or j.state != "RUNNING" else round(now - j.start),
            "time_limit_s": j.limit_s,
            "heartbeat": None if own is None else {
                "time": own.get("time"), "age_s": round(now - float(own.get("unix") or now)),
                "state": own.get("state"), "update": own.get("update"),
                "env_steps": own.get("env_steps"), "gpu_util": own.get("gpu_util")},
            "throughput": {"steps_per_s": None if got is None else round(got[0], 3),
                           "window_s": None if got is None else round(got[1]),
                           "rate_key": rate[0] if rate else None,
                           "kind_rate": rate[1] if rate else None},
            "gpu_low": gpu_low(samples) if o.kind == "link" else None,
            "cancelled": self.state["cancelled"].get(j.job)}

    def unfinished_first(self, complete: bool) -> str | None:
        """Why this first pass cannot take its baseline, or None: it stopped
        on an error, sacct did not answer, or the ended-jobs or done-runs step
        raised as a whole. An error on one job or one file does not stop it."""
        if not self.first:
            return None
        if not complete:
            return "the pass stopped on an error"
        if self.acct_failed:
            return "sacct did not answer"
        whole = sorted({e["what"] for e in self.errors} & {"ended jobs", "done runs"})
        if whole:
            return f"the {' and the '.join(whole)} step raised"
        return None

    def write_status(self, now: float, *, squeue_ok: bool, complete: bool = True) -> None:
        """status/status.json, at every pass (an idle one, and one squeue did
        not answer, included), then the state. The state is saved after a
        pass squeue answered. A first pass takes its baseline unless it could
        not finish (``unfinished_first``); then the next pass is a first pass
        again, and FIRST_UNFINISHED_REPORT such passes in a row are reported
        to a person once. An error on one job or one file does not keep a
        first pass from its baseline: it is reported once, and the file is
        marked seen."""
        unfinished = self.unfinished_first(complete) if squeue_ok else None
        if unfinished:
            n = int(self.state.get(UNFINISHED) or 0) + 1
            self.state[UNFINISHED] = n
            if n >= FIRST_UNFINISHED_REPORT:
                self.note_once("first-unfinished", "person", reason=(
                    f"{n} first passes in a row could not finish (now: {unfinished}), so no "
                    "baseline is taken"), action="the watchdog acts on nothing until a first "
                    "pass finishes; a person looks at the cause")
        ours = []
        for j, o in getattr(self, "ours", []):
            with contextlib.suppress(Exception):
                ours.append(self._job_status(j, o, now))
        doc = {
            "updated": store.now_iso(), "unix": now, "squeue_ok": squeue_ok,
            "pass_complete": complete,
            "watchdog": {"job": os.environ.get("SLURM_JOB_ID"), "host": socket.gethostname(),
                         "pid": os.getpid(), "dry_run": self.dry_run,
                         "started": self.state.get("started"),
                         "baseline": self.state.get("baseline"),
                         "baseline_why": self.state.get("baseline_why"),
                         "first_pass": self.first, "store": self.root,
                         "first_pass_unfinished": unfinished,
                         "widens_to": list(HELD_OVERFLOW if WIDEN_HELD else ())},
            "counts": {s: sum(1 for x in ours if x["state"] == s)
                       for s in sorted({x["state"] for x in ours})},
            "jobs": ours,
            "ended_this_pass": self.ended_now,
            "events_this_pass": self.events,
            "needs_person": self.needs_person,
            "errors_this_pass": self.errors,
            # The last PERSON_KEEP person reports, newest last, so a new
            # session sees what waits without reading the log.
            "recent_person_reports": self.state.get("person", []),
            # Runs a person stopped (pm stop, B7 round 16).
            "stopped": stopped_list(),
            "exclude_nodes": self.exclude_nodes(),
            # The store's file system against the pool's file limit (B8 round 7).
            "pool_files": self.pool,
            "rates": getattr(self, "rates", {}),
            "not_ours": getattr(self, "not_ours", []),
        }
        if self.dry_run:
            self.out(f"DRY RUN status: {len(ours)} launcher jobs, "
                     f"{len(doc['not_ours'])} pm- jobs left alone; nothing written")
            return
        status_path(STATUS_JSON).parent.mkdir(parents=True, exist_ok=True)
        store.atomic_write_json(status_path(STATUS_JSON), doc)
        if not squeue_ok:
            return                        # nothing was read; the next pass starts over
        if unfinished:
            # A baseline now would let the next pass act on ends this one
            # never read. The state file keeps only what this pass reported
            # (once per error) and the count, and the next pass is a first
            # pass again.
            carry = {k: self.state[k] for k in CARRIED + ("noted",) if k in self.state}
            carry.update({"root": self.root, UNFINISHED: self.state[UNFINISHED],
                          "unfinished_why": unfinished, "unfinished_last": store.now_iso()})
            store.atomic_write_json(status_path(STATE_JSON), carry)
            return
        live = {j.job for j in self.jobs if j.live} | self.submitted_now
        self.state["samples"] = {k: v for k, v in self.state["samples"].items() if k in live}
        self.state["exc_applied"] = {k: v for k, v in self.state["exc_applied"].items()
                                     if k in live}
        for k in (UNFINISHED, "unfinished_why", "unfinished_last"):
            self.state.pop(k, None)
        if complete:
            self.state["last_pass_unix"] = now
            self.state["last_pass"] = store.now_iso()
        self.first = False
        self.save_state()


# ---------------------------------------------------------------------------
# The loop, its lock and its own job
# ---------------------------------------------------------------------------

def _pid_alive(pid: Any) -> bool:
    """Whether process ``pid`` runs on this host (a process of another user
    counts as running)."""
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except (TypeError, ValueError, OverflowError):
        return False
    return True


def proc_start(pid: Any) -> str | None:
    """Which process ``pid`` is on this host: the boot's id and the
    process's start time in clock ticks since boot (field 22 of
    /proc/PID/stat), or None when /proc cannot say. A pid the kernel hands
    to a new process after the old one exited reads a different start."""
    try:
        with open(f"/proc/{int(pid)}/stat") as f:
            stat = f.read()
        with open("/proc/sys/kernel/random/boot_id") as f:
            boot = f.read().strip()
        # The command name (field 2) may hold spaces and parentheses; the
        # fields after its last ")" start at field 3.
        return f"{boot}:{stat[stat.rindex(')') + 2:].split()[19]}"
    except (OSError, ValueError, IndexError, TypeError, OverflowError):
        return None


def lock_stale(held: Mapping, host: str, now: float | None = None) -> bool:
    """Whether the lock ``held`` is stale. Its job's liveness is trusted
    only when the lock names the watchdog's own job (SLURM_JOB_NAME
    WATCHDOG_NAME): a --once or --loop run by hand inside an interactive
    job records that job, which lives on after the run is killed. Otherwise
    a holder on this host is judged by its pid: stale when no process has
    it, or when the process that has it started at another time than the
    lock records (``proc_start``: the pid went to a new process). One on
    another host is judged by the newest write of the lock or status.json
    (LOCK_STALE_S)."""
    job = str(held.get("job") or "")
    if launcher.is_job_id(job) and held.get("job_name") == WATCHDOG_NAME:
        alive = launcher.job_states([job]).get(job)
        return alive is None or (alive not in store.SLURM_LIVE_STATES
                                 and alive != launcher.UNKNOWN_STATE)
    if held.get("host") == host:
        if not _pid_alive(held.get("pid")):
            return True
        was, now_start = held.get("pid_start"), proc_start(held.get("pid"))
        return bool(was and now_start and was != now_start)
    now = time.time() if now is None else now
    newest = 0.0
    for name in (LOCK, STATUS_JSON):
        with contextlib.suppress(OSError):
            newest = max(newest, status_path(name).stat().st_mtime)
    return now - newest > LOCK_STALE_S


class LockNoRoom(launcher.LaunchError):
    """The lock could not be created: the file system had no room for a new
    file (``no_room``)."""


def take_watchdog_lock() -> dict:
    """status/watchdog.lock for this process, created with O_EXCL. A stale
    lock (``lock_stale``) is replaced; otherwise LaunchError names its
    holder. LockNoRoom when the file system refuses the new file for room
    (no lock file exists, so no watchdog holds it)."""
    p = status_path(LOCK)
    p.parent.mkdir(parents=True, exist_ok=True)
    me = {"job": os.environ.get("SLURM_JOB_ID"), "job_name": os.environ.get("SLURM_JOB_NAME"),
          "host": socket.gethostname(), "pid": os.getpid(), "pid_start": proc_start(os.getpid()),
          "time": store.now_iso()}
    for _ in range(3):
        try:
            fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            held = _read_json(p, None)
            if not isinstance(held, dict):
                raise launcher.LaunchError(f"{p} exists and cannot be read; remove it if no "
                                           "watchdog runs") from None
            job = str(held.get("job") or "")
            if not lock_stale(held, me["host"]):
                raise launcher.LaunchError(f"another watchdog holds {p} (job {job or '-'} "
                                           f"named {held.get('job_name') or '-'}, pid "
                                           f"{held.get('pid')} on {held.get('host')})")
            with contextlib.suppress(FileNotFoundError):
                p.unlink()
            continue
        except OSError as exc:
            if no_room(exc) is None:
                raise
            raise LockNoRoom(f"cannot create {p}: {no_room_text(exc)}") from exc
        with os.fdopen(fd, "w") as f:
            json.dump(me, f)
        return me
    raise launcher.LaunchError(f"could not take {p}")


def wait_for_watchdog_lock(out: Callable[[str], None] = print, *,
                           room_until: float | None = None) -> dict:
    """take_watchdog_lock, tried every LOCK_RETRY_S while another watchdog
    holds the lock, for up to LOCK_WAIT_S; then its LaunchError. A lock the
    file system has no room for (LockNoRoom) is an ``alert`` at the first
    try and is tried until ``room_until`` (a Unix time; None: not again),
    then raised: a full pool can last hours, and the job waits for room
    rather than end the chain."""
    deadline = time.time() + LOCK_WAIT_S
    alerted = False
    while True:
        try:
            return take_watchdog_lock()
        except LockNoRoom as exc:
            if not alerted:
                alert(f"the watchdog's job could not take its lock: {exc}",
                      "it runs no pass until the file system has room, trying every "
                      f"{LOCK_RETRY_S:g} s; a person frees files on the pool")
                alerted = True
            if room_until is None or time.time() + LOCK_RETRY_S > room_until:
                raise
            out(f"pm watchdog: {exc}; trying again in {LOCK_RETRY_S:g} s")
        except launcher.LaunchError as exc:
            if time.time() + LOCK_RETRY_S > deadline:
                raise
            out(f"pm watchdog: {exc}; trying again in {LOCK_RETRY_S:g} s")
        time.sleep(LOCK_RETRY_S)


def status_gave_up(rec: Mapping) -> None:
    """Put the report of a watchdog job that gave up waiting for the lock
    into status/status.json too: as ``lock_gave_up``, and at the end of
    ``needs_person`` and ``recent_person_reports``, which `pm status` prints.
    The rest of the file stays as the lock's holder last wrote it, its time
    included. A holder that is alive writes the file again at its next pass,
    and events.log keeps the report."""
    p = status_path(STATUS_JSON)
    doc = _read_json(p, {})
    doc = dict(doc) if isinstance(doc, dict) else {}
    doc["lock_gave_up"] = dict(rec)
    doc["needs_person"] = list(doc.get("needs_person") or []) + [dict(rec)]
    doc["recent_person_reports"] = (list(doc.get("recent_person_reports") or [])
                                    + [dict(rec)])[-PERSON_KEEP:]
    p.parent.mkdir(parents=True, exist_ok=True)
    store.atomic_write_json(p, doc)


def drop_watchdog_lock(me: Mapping) -> None:
    p = status_path(LOCK)
    with contextlib.suppress(OSError, ValueError):
        if json.loads(p.read_text()) == dict(me):
            p.unlink()


def watchdog_args(*, name: str, time_min: int = WATCHDOG_TIME_MIN,
                  now: float | None = None, after: str | None = None,
                  partition: str = WATCHDOG_PARTITION,
                  log_dir: Path | None = None) -> list[str]:
    """The sbatch options of the watchdog's job: WATCHDOG_PARTITION unless
    ``partition`` names others, 1 CPU, 2 GB, a limit fitted around the
    maintenance window with the launcher's fit_window (shortened to end
    before it, or held to its end), and its log in ``log_dir`` (the logs
    directory of CLS_RUNS by default). LaunchError for a partition list
    that is not one, or a limit over a listed partition's cap
    (launcher.PARTITION_MAX_MIN)."""
    if not PARTITION_LIST.match(partition or ""):
        raise launcher.LaunchError(f"--partition {partition!r} is not a comma-separated list of "
                                   "partition names")
    for part in partition.split(","):
        cap = launcher.PARTITION_MAX_MIN.get(part)
        if cap is not None and time_min > cap:
            raise launcher.LaunchError(f"--time-min {time_min} exceeds {part}'s limit of {cap} "
                                       "min; give a --time-min that every listed partition "
                                       "allows")
    fit = launcher.fit_window(time_min, WATCHDOG_MIN_TIME_MIN,
                              now=_now_dt(time.time() if now is None else now))
    args = [f"--job-name={name}", f"--partition={partition}",
            f"--time={_hms(fit.time_min)}", f"--cpus-per-task={WATCHDOG_CPUS}",
            f"--mem={WATCHDOG_MEM_GB}G",
            f"--output={Path(log_dir or launcher.cls_paths.logs_dir()) / 'pm_%j.out'}",
            "--open-mode=append",
            "--no-requeue"]
    if fit.begin is not None:
        args.append(f"--begin={fit.begin:%Y-%m-%dT%H:%M:%S}")
    if after:
        args.append(f"--dependency=afterany:{after}")
    return args


def submit_watchdog(*, code_dir: Path | None, name: str = WATCHDOG_NAME,
                    every_s: float = EVERY_S,
                    after: str | None = None, dry_run: bool = False,
                    time_min: int = WATCHDOG_TIME_MIN, max_cycles: int | None = None,
                    partition: str = WATCHDOG_PARTITION, log_dir: Path | None = None,
                    out: Callable[[str], None] = print) -> str | None:
    """Submit the watchdog's job from the snapshot ``code_dir`` (it must
    record its commit, GIT_COMMIT). Refuses while a live job has its name,
    unless that job is ``after`` (the one submitting its successor). A job
    given ``max_cycles`` stops after that many passes and submits no
    successor (a smoke test's). A ``partition`` or ``time_min`` other than
    the default goes on the job's command line, so its successor asks for
    the same, and so does --widen-pi-evelina9 (WIDEN_HELD). ``log_dir``, made
    if missing: where the job's log goes (``successor_log_dir``), for this
    job only. A dry run with no ``code_dir`` makes no snapshot: it prints
    the sbatch it would make from the snapshot a real submit would take."""
    if code_dir is None:
        if not dry_run:
            raise launcher.LaunchError("no code snapshot given; the watchdog runs only from one")
        out("would make a code snapshot (scripts/snapshot_code.sh) and submit from it")
        code = {"sha": "<the snapshot's commit>", "snapshot": "<the snapshot>"}
    else:
        code = launcher.tree_code(code_dir)
    if not code.get("snapshot") or not code.get("sha"):
        raise launcher.LaunchError(f"{code_dir} is not a code snapshot (scripts/snapshot_code.sh); "
                                   "the watchdog runs only from one")
    jobs = launcher.my_jobs()
    if jobs is None:
        raise launcher.LaunchError("squeue did not answer; nothing submitted")
    live = [j for j in launcher.live_named(jobs, name) if j != after]
    if live:
        raise launcher.LaunchError(f"a watchdog job {live} is live; nothing submitted")
    args = watchdog_args(name=name, time_min=time_min, after=after, partition=partition,
                         log_dir=log_dir)
    batch = {"batch": f"watchdog-{datetime.now():%Y%m%d-%H%M%S}", "code": code,
             "env": {k: os.environ[k] for k in ("PM_ROOT", "CLS_RUNS") if os.environ.get(k)}}
    command = ["scripts/pm", "watchdog", "--loop", "--every", f"{every_s:g}", "--job-name", name]
    if partition != WATCHDOG_PARTITION:
        command += ["--partition", partition]
    if time_min != WATCHDOG_TIME_MIN:
        command += ["--time-min", str(int(time_min))]
    if HEARTBEAT_STALE_S != DEFAULT_HEARTBEAT_STALE_S:
        command += ["--heartbeat-stale-min", f"{HEARTBEAT_STALE_S / 60:g}"]
    if WIDEN_HELD:
        command += ["--widen-pi-evelina9"]
    if max_cycles is not None:
        command += ["--max-cycles", str(int(max_cycles))]
    script = launcher.job_script(batch, command, f"watchdog {name}")
    if dry_run:
        out("sbatch " + " ".join(args))
        out("  # job script:\n" + "\n".join("  # " + ln for ln in script.splitlines()))
        return None
    if log_dir is not None:
        Path(log_dir).mkdir(parents=True, exist_ok=True)
    job = launcher.sbatch(args, script)
    log = next(a.split("=", 1)[1] for a in args if a.startswith("--output="))
    out(f"submitted  {name} job {job} from {code['snapshot']} ({code['sha'][:12]}), log "
        f"{log.replace('%j', str(job))}")
    return job


def has_room(d: Path) -> bool:
    """Whether a new file can be made in ``d`` now (``d`` made if missing):
    a probe file created with O_EXCL, then removed."""
    try:
        d.mkdir(parents=True, exist_ok=True)
        fd, probe = tempfile.mkstemp(prefix=".pm_watchdog_probe.", dir=d)
    except OSError:
        return False
    os.close(fd)
    with contextlib.suppress(OSError):
        os.unlink(probe)
    return True


def successor_log_dir(no_room_seen: bool, headroom: int | None) -> Path | None:
    """Where the watchdog's successor logs. None (the logs directory of
    CLS_RUNS) unless a pass of this job hit a write refused for room or the
    pool's last headroom reading is under the lowest floor of
    POOL_HEADROOM_ALERTS; then the first of SCRATCH_LOGS and HOME_LOGS that
    takes a new file now (``has_room``). When neither does, an ``alert``,
    and None. Slurm opens the log as the job starts, and a job whose log it
    cannot create FAILS at once (job 32512245 on 2026-12-10)."""
    low = headroom is not None and headroom < min(POOL_HEADROOM_ALERTS)
    if not (no_room_seen or low):
        return None
    for d in (SCRATCH_LOGS, HOME_LOGS):
        if has_room(d):
            return d
    alert(f"no file system has room for the watchdog successor's log: neither {SCRATCH_LOGS} "
          f"nor {HOME_LOGS} takes a new file", "the successor logs in CLS_RUNS's logs "
          "directory and FAILS at its start if the pool is still full; a person frees files "
          "and submits a watchdog (scripts/pm watchdog --submit)")
    return None


def run_pass(w: Watchdog) -> Watchdog:
    """One pass of ``w`` (``Watchdog.cycle``). Writes the file system
    refused for room (``no_room``), raised out of the pass or caught on one
    job, are an ``alert`` written with no new file
    (``Watchdog.alert_no_room``), and ``w.no_room`` lists them. Any other
    exception is raised, after that alert."""
    try:
        w.cycle()
    except Exception as exc:              # noqa: BLE001 -- only a refusal for room is kept
        room = no_room(exc)
        if room is None:
            raise
        w.no_room.append(room)
    finally:
        if w.no_room:
            with contextlib.suppress(Exception):
                w.alert_no_room()
    return w


def run_loop(*, every_s: float = EVERY_S, dry_run: bool = False, name: str = WATCHDOG_NAME,
             max_cycles: int | None = None, partition: str = WATCHDOG_PARTITION,
             time_min: int = WATCHDOG_TIME_MIN, out: Callable[[str], None] = print) -> int:
    """The watchdog's job: a pass every ``every_s``, and before the job's
    limit a successor that starts when this job ends (held to the end of
    the maintenance window when it falls in it), on ``partition`` with a
    limit of ``time_min``. A SIGTERM or SIGINT (a person's scancel) ends
    the loop with no successor, and so does ``max_cycles`` (a bounded run,
    such as a smoke test's job). Only a job named ``name`` chains a
    successor: a loop run by hand inside an interactive job (SLURM_JOB_ID
    set, its name "bash") ends with that job and submits none.

    The lock comes first, with no handler replaced yet. A lock another
    watchdog holds is tried again every LOCK_RETRY_S for up to LOCK_WAIT_S:
    a successor can start while the job before it is still COMPLETING.
    ``scancel --name=pm-watchdog -u $USER`` stops the chain: it cancels the
    running job and a successor pending on it.

    A full pool (B8 round 7) does not end the chain. A pass that hits a
    write refused for room alerts (``run_pass``), and the successor's log
    goes where ``successor_log_dir`` says: scratch or home after such a
    pass. A lock the pool has no room for is tried until SUCCESSOR_MARGIN_S
    before the job's limit; then the job submits its successor, logging on
    scratch or home, and exits with no pass. A successor that cannot be
    submitted is an ``alert``."""
    stop: list[int] = []

    def on_signal(signum, frame):
        stop.append(signum)

    end = launcher.job_end_time()
    chains = (max_cycles is None and not dry_run and bool(os.environ.get("SLURM_JOB_ID"))
              and os.environ.get("SLURM_JOB_NAME") == name)

    def successor(log_dir: Path | None) -> str | None:
        try:
            return submit_watchdog(code_dir=launcher.REPO_ROOT, name=name, every_s=every_s,
                                   after=os.environ["SLURM_JOB_ID"], partition=partition,
                                   time_min=time_min, log_dir=log_dir, out=out)
        except launcher.LaunchError as exc:
            out(f"pm watchdog: NO SUCCESSOR, a person must submit one "
                f"(scripts/pm watchdog --submit): {exc}")
            alert(f"the watchdog's job could not submit its successor: {exc}",
                  "the chain ends with this job; a person submits a watchdog "
                  "(scripts/pm watchdog --submit)")
            return None

    try:
        lock = None if dry_run else wait_for_watchdog_lock(
            out, room_until=None if end is None else end - SUCCESSOR_MARGIN_S)
    except LockNoRoom as exc:
        # No pass ran. The pool had no room for the lock file, so no watchdog
        # holds it: the chain goes on through a successor that tries again.
        log_dir = successor_log_dir(True, None) if chains else None
        job = successor(log_dir) if chains else None
        alert(f"the watchdog's job gave up on its lock: {exc}", "it exits with no pass; " + (
            f"its successor, job {job}, logs in {log_dir or launcher.cls_paths.logs_dir()} and "
            "tries again" if job else "a person submits a watchdog (scripts/pm watchdog "
            "--submit) once the pool has room"))
        raise
    except launcher.LaunchError as exc:
        # This job ends with no pass and no successor: the chain stops here.
        with contextlib.suppress(Exception):
            w = Watchdog(out=out)
            w.event("person", job=os.environ.get("SLURM_JOB_ID"), reason=(
                f"the watchdog's job gave up waiting {LOCK_WAIT_S / 60:.0f} min for the lock: "
                f"{exc}"), action="it exits with no successor; a person checks the lock's "
                "holder and submits a watchdog (scripts/pm watchdog --submit)")
            status_gave_up(w.events[-1])
        raise
    old = {s: signal.signal(s, on_signal) for s in (signal.SIGTERM, signal.SIGINT)}
    n = 0
    no_room_seen, headroom = False, None
    try:
        while not stop:
            t0 = time.time()
            w = None
            try:
                w = Watchdog(dry_run=dry_run, out=out)
                run_pass(w)
            except Exception as exc:          # noqa: BLE001 -- reported; the next pass runs
                out(f"pm watchdog: the pass failed: {type(exc).__name__}: {exc}")
            if w is not None:
                no_room_seen = no_room_seen or bool(w.no_room)
                if w.pool.get("headroom") is not None:
                    headroom = w.pool["headroom"]
            n += 1
            if max_cycles is not None and n >= max_cycles:
                break
            if end is not None and time.time() > end - SUCCESSOR_MARGIN_S:
                if chains:
                    successor(successor_log_dir(no_room_seen, headroom))
                break
            while not stop and time.time() < t0 + every_s:
                time.sleep(min(5.0, max(0.0, t0 + every_s - time.time())))
    finally:
        if lock is not None:
            drop_watchdog_lock(lock)
        for s, h in old.items():
            signal.signal(s, h)
    return 0


# ---------------------------------------------------------------------------
# pm status, pm ledger, pm watchdog
# ---------------------------------------------------------------------------

def read_ledger() -> list[dict]:
    p = status_path(LEDGER_CSV)
    if not p.exists():
        return []
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def ledger_summary(rows: Sequence[Mapping]) -> list[dict]:
    """GPU-hours by thread against runbook §10's allocations, with §5.3's
    stop share (a thread at 60% of its allocation stops until its gate)."""
    used: dict[str, float] = {}
    for r in rows:
        with contextlib.suppress(TypeError, ValueError):
            for t in str(r.get("thread") or "?").split("+"):
                share = float(r["gpu_hours"]) / max(1, len(str(r.get("thread")).split("+")))
                used[t] = used.get(t, 0.0) + share
    out = []
    for t in sorted(set(ALLOCATIONS) | set(used)):
        a = ALLOCATIONS.get(t)
        u = round(used.get(t, 0.0), 2)
        out.append({"thread": t, "gpu_hours": u, "allocation": a,
                    "share": None if not a else round(u / a, 3),
                    "at_stop_share": bool(a and u >= ALLOCATION_STOP * a)})
    return out


def alerts_after(time_iso: str) -> list[dict]:
    """The ``alert`` lines of status/events.log's last 64 KB written after
    ``time_iso`` (store.now_iso times compare as text): what passes that
    could not write status.json reported."""
    out = []
    for line in log_tail(status_path(EVENTS_LOG)).splitlines():
        with contextlib.suppress(ValueError):
            e = json.loads(line)
            if isinstance(e, dict) and e.get("event") == "alert" and \
                    str(e.get("time") or "") > time_iso:
                out.append(e)
    return out


def _cmd_status(args) -> int:
    p = status_path(STATUS_JSON)
    if not p.exists():
        print(f"pm status: no {p} (the watchdog has not run)", file=sys.stderr)
        return 1
    d = json.loads(p.read_text())
    age = time.time() - float(d.get("unix") or 0)
    print(f"status of {d.get('updated')} ({age / 60:.0f} min ago), watchdog job "
          f"{(d.get('watchdog') or {}).get('job')}; squeue answered: {d.get('squeue_ok')}")
    gave_up = d.get("lock_gave_up")
    if isinstance(gave_up, dict):
        print(f"WATCHDOG JOB {gave_up.get('job') or '-'} GAVE UP at {gave_up.get('time')}: "
              f"{str(gave_up.get('reason'))[:300]}; {gave_up.get('action')}")
    pool = d.get("pool_files") or {}
    if pool.get("used") is not None and pool.get("headroom") is not None:
        low = pool["headroom"] < max(POOL_HEADROOM_ALERTS)
        print(f"pool files: {pool['used']:,} in use, {pool['headroom']:,} under the limit of "
              f"{pool.get('limit', POOL_FILE_LIMIT):,}" + ("  LOW" if low else ""))
    late = alerts_after(str(d.get("updated") or ""))
    if late:
        print(f"ALERTS AFTER THIS STATUS ({len(late)}, from {status_path(EVENTS_LOG)}; a pass "
              "that cannot write status.json writes them there):")
        for e in late[-10:]:
            print(f"  {e.get('time')} {e.get('job') or '-'}: {str(e.get('reason'))[:300]}")
    print("jobs: " + (", ".join(f"{k} {v}" for k, v in (d.get("counts") or {}).items())
                      or "none"))
    for j in d.get("jobs") or []:
        hb = j.get("heartbeat") or {}
        tp = (j.get("throughput") or {}).get("steps_per_s")
        print(f"  {j['job']:>9} {j['name'][:48]:<48} {j['state']:<9} "
              f"{(j.get('reason') or '')[:24]:<24} hb {hb.get('age_s', '-')} s "
              f"u{hb.get('update', '-')} {'' if tp is None else f'{tp:g} steps/s'}")
    recent = d.get("recent_person_reports") or []
    if recent:
        print(f"left for a person (the last {min(10, len(recent))} of {len(recent)} reports; "
              f"all in {status_path(EVENTS_LOG)}):")
        for e in recent[-10:]:
            print(f"  {e.get('time')} {e.get('job') or '-'} "
                  f"{e.get('run_id') or e.get('tranche') or '-'}: {str(e.get('reason'))[:300]}")
    if d.get("exclude_nodes"):
        print("exclude list: " + ", ".join(sorted(d["exclude_nodes"])))
    return 0


def _cmd_ledger(args) -> int:
    rows = read_ledger()
    print(f"{status_path(LEDGER_CSV)}: {len(rows)} job starts")
    for s in ledger_summary(rows):
        a = "-" if s["allocation"] is None else f"{s['allocation']}"
        share = "" if s["share"] is None else f"{100 * s['share']:.1f}%"
        flag = "  AT 60%: stops until its gate passes (runbook §5.3)" if s["at_stop_share"] else ""
        print(f"  {s['thread']:<8} {s['gpu_hours']:>10.2f} GPU-h of {a:>5} {share}{flag}")
    return 0


def _exit_on_signal(signum, frame):
    raise SystemExit(128 + signum)


def run_once(*, dry_run: bool = False, out: Callable[[str], None] = print) -> int:
    """``pm watchdog --once``: one pass under the lock. A SIGTERM or SIGINT
    (a scancel of the job it runs in, a Ctrl-C) raises SystemExit, so the
    pass writes status.json and the lock is dropped on the way out."""
    old = {s: signal.signal(s, _exit_on_signal) for s in (signal.SIGTERM, signal.SIGINT)}
    try:
        lock = None if dry_run else take_watchdog_lock()
        try:
            run_pass(Watchdog(dry_run=dry_run, out=out))
        finally:
            if lock is not None:
                drop_watchdog_lock(lock)
    finally:
        for s, h in old.items():
            signal.signal(s, h)
    return 0


def _cmd_watchdog(args) -> int:
    global HEARTBEAT_STALE_S, WIDEN_HELD
    if args.heartbeat_stale_min is not None:
        HEARTBEAT_STALE_S = 60.0 * float(args.heartbeat_stale_min)
    WIDEN_HELD = bool(args.widen_pi_evelina9)
    try:
        if args.submit:
            code_dir = Path(args.snapshot) if args.snapshot else None
            if code_dir is None and not args.dry_run:
                code = launcher.snapshot(f"pm-watchdog-{datetime.now():%Y%m%d-%H%M%S}")
                code_dir = Path(code["snapshot"])
            submit_watchdog(code_dir=code_dir, name=args.job_name, every_s=args.every,
                            dry_run=args.dry_run, time_min=args.time_min,
                            max_cycles=args.max_cycles, partition=args.partition)
            return 0
        if args.loop:
            return run_loop(every_s=args.every, dry_run=args.dry_run, name=args.job_name,
                            max_cycles=args.max_cycles, partition=args.partition,
                            time_min=args.time_min)
        return run_once(dry_run=args.dry_run)
    except (launcher.LaunchError, store.StoreError) as exc:
        print(f"pm watchdog: {exc}", file=sys.stderr)
        return 1


def register(subparsers) -> None:
    s = subparsers.add_parser("status", help="summary of status/status.json (the watchdog's)")
    s.set_defaults(func=_cmd_status)
    g = subparsers.add_parser("ledger", help="GPU-hours by thread against allocation")
    g.set_defaults(func=_cmd_ledger)
    w = subparsers.add_parser("watchdog", help="stalls, waits and ends of the launcher's jobs "
                              "(runbook §9)")
    w.add_argument("--once", action="store_true", help="one pass (the default)")
    w.add_argument("--loop", action="store_true", help="a pass every --every seconds, inside "
                   "the watchdog's job")
    w.add_argument("--dry-run", action="store_true", help="print what it would do; change "
                   "nothing and write nothing")
    w.add_argument("--every", type=float, default=EVERY_S, help="seconds between passes")
    w.add_argument("--max-cycles", type=int, default=None, help="stop after this many passes")
    w.add_argument("--submit", action="store_true", help="submit the watchdog's job "
                   "(1 CPU, 2 GB, on --partition) from a code snapshot")
    w.add_argument("--snapshot", help="with --submit: an existing snapshot to run from")
    w.add_argument("--job-name", default=WATCHDOG_NAME, help="the watchdog job's name")
    w.add_argument("--time-min", type=int, default=WATCHDOG_TIME_MIN,
                   help="with --submit: the job's time limit in minutes (fitted around the "
                        "maintenance window); its successors ask for the same")
    w.add_argument("--partition", default=WATCHDOG_PARTITION,
                   help="with --submit: the job's partitions, comma-separated (default "
                        f"{WATCHDOG_PARTITION}), with a --time-min each allows; its successors "
                        "ask for the same")
    w.add_argument("--widen-pi-evelina9", action="store_true",
                   help="also add pi_evelina9 to a launcher job pending an hour (off by "
                        "default: Jack decides); the watchdog's successors keep it")
    w.add_argument("--heartbeat-stale-min", type=float, default=None,
                   help=f"minutes after which a heartbeat is stale (the runbook's rule: "
                        f"{DEFAULT_HEARTBEAT_STALE_S / 60:g}); only a smoke test shortens it")
    w.set_defaults(func=_cmd_watchdog)


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="pm_watchdog.py", description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd")
    register(sub)
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in ("status", "ledger", "watchdog"):
        argv = ["watchdog", *argv]
    args = p.parse_args(argv)
    rc = args.func(args)
    return 0 if rc is None else int(rc)
