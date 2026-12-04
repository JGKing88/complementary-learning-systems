"""The watchdog (B8; runbook §9, §5.2, §5.3): stalls, waits, ends, records.

    scripts/pm watchdog [--once] [--dry-run]       # one pass, from a login node or a job
    scripts/pm watchdog --loop [--every 600]       # inside its own job, every 10 minutes
    scripts/pm watchdog --submit [--snapshot DIR]  # submit that job (pi_fiete, 1 CPU, 2 GB)
        [--partition pi_fiete,ou_bcs_normal --time-min 1440]  # while pi_fiete drains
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
     of the job's profile ``overflow`` and of OVERFLOW (pi_evelina9 for
     both roles) that it does not list yet are added (``scontrol update
     Partition``). The launcher's lists are kept and only added to: workers
     already list ou_bcs_low, mit_preemptable and mit_normal_gpu.
   - A job whose time limit, started now (or at its begin time), would
     cross the maintenance window is shortened with the launcher's
     ``fit_window`` (``scontrol update TimeLimit``). The check uses the
     arithmetic, not the reason: ReqNodeNotAvail also comes from backfill
     holds, and a job held that way whose limit does not cross the window
     is left alone. One too short to shorten waits; Slurm starts it after
     the window.
   - QOS and association caps (QOSMaxGRESPerUser and the like) need nothing.
   - DependencyNeverSatisfied: cancelled and reported for a person.
   - The exclude list (below) is added to each pending job's ExcNodeList.
2. Running jobs (``stall_reason``). A job is stalled when its heartbeat (a
   link's run heartbeat, a worker's job heartbeat, written by this job) is
   older than HEARTBEAT_STALE_S, or it has written none that long after it
   started; when its environment steps over the last RATE_WINDOW_S stay
   under RATE_FRACTION of its type's rate (``status/rates.json``, from gate
   G2; no rate, no rule); or when its GPU utilisation stays under
   GPU_LOW_PCT for GPU_LOW_S (training links only: the protocol driver is
   CPU-bound, B6 measured 97% of one CPU and 0.6 GB of GPU). A stalled job
   is cancelled; its end is then handled as any other (3). A node where
   NODE_STALLS jobs stalled goes on ``status/exclude_nodes.json``.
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
     takeover, so the watchdog's own count bounds it).
   - A code error is reported; a training whose trainer died before it
     could record its failure is marked failed (``launcher.set_stopped``,
     cause ``raised``).
   - End cause ``refused`` (a check, TOO_LONG, GPUMemoryError, start
     refusals), a cancel by a person, a time limit with no progress, a run
     at a store limit and anything unclear wait for a person.
   - ``parent_retired`` and ``parent_changed`` are the launcher's to plan
     again once the parent records the file, and ``signal`` and ``lost`` on
     a protocol run the worker's, within KILL_LIMIT: left alone.
   - A worker's claims go back to the queue through
     ``launcher.return_dead_claims_staged``. A worker the watchdog
     cancelled, or one a node failure ended, is replaced by one worker of
     the same tranche and code when runs wait and none of its workers is
     live.
4. Records: ``status/status.json`` (every launcher job: state, age,
   heartbeat, throughput), ``status/events.log`` (one JSON line per action
   or report, with the job, the run, the reason and what was done) and
   ``status/ledger.csv`` (runbook §5.3: one row per finished job from
   sacct). ``status/watchdog_state.json`` keeps what the watchdog needs
   between passes; its first pass records the ends that came before it in
   the ledger and acts on none of them.

The watchdog never changes a run's config, never passes ``beyond_limit``
and never resubmits past a store limit (RESUBMIT_LIMIT, KILL_LIMIT): the
store refuses, and the watchdog reports. ``--dry-run`` prints what it would
do and changes nothing: no Slurm action, no store change, no file written.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import getpass
import json
import math
import os
import re
import signal
import socket
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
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
# Partitions a pending job may gain after PENDING_WIDEN_S, besides its
# profile's ``overflow`` (launcher.Profile). pi_evelina9: 8 A100s of 80 GB,
# non-preemptible, 7 days, no cap but most of its CPUs taken (runbook §8.1),
# so a job lands there only when room is free. Not mit_normal_gpu for a
# training: its L40S GPUs have 48 GB, under the 48.5 to 66 GB the in-context
# trainings use (runbook §0.2). Not ou_bcs_normal or pi_fiete for a worker:
# they carry the trainings (§8.2). A worker profile already lists the
# preemptible partitions and mit_normal_gpu (launcher.WORKER_PARTITIONS).
OVERFLOW = {"train": ("pi_evelina9",), "worker": ("pi_evelina9",)}

DEFAULT_HEARTBEAT_STALE_S = 20 * 60.0
# A smoke test may shorten it (--heartbeat-stale-min); the watchdog's job and
# its successor carry the value.
HEARTBEAT_STALE_S = DEFAULT_HEARTBEAT_STALE_S
RATE_WINDOW_S = 30 * 60.0
RATE_FRACTION = 0.5
GPU_LOW_PCT = 10.0
GPU_LOW_S = 15 * 60.0
GPU_RULE_ROLES = ("train",)
NODE_STALLS = 2
SAMPLES_KEEP_S = 3 * 3600.0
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

# Its own job (runbook §9): 1 CPU and 2 GB on pi_fiete, a limit that ends
# before the maintenance window, and a successor it submits itself before
# its limit (held to 21:00 when that falls in the window). pi_fiete has one
# node; while it drains (node3807, "Epilog error", from 2026-12-03 15:59)
# no watchdog job starts, so --partition adds others, with a --time-min
# that each of them allows. The successor keeps both.
WATCHDOG_NAME = "pm-watchdog"
WATCHDOG_PARTITION = "pi_fiete"
PARTITION_LIST = re.compile(r"^[A-Za-z0-9_]+(,[A-Za-z0-9_]+)*$")
WATCHDOG_CPUS = 1
WATCHDOG_MEM_GB = 2
WATCHDOG_TIME_MIN = 7 * 24 * 60    # pi_fiete's limit
WATCHDOG_MIN_TIME_MIN = 60
SUCCESSOR_MARGIN_S = 20 * 60.0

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


def observed_rate(samples: Sequence[Sequence], window_s: float = RATE_WINDOW_S
                  ) -> tuple[float, float] | None:
    """(environment steps per second, seconds) over the last ``window_s`` or
    more of ``samples`` ([heartbeat time, env steps, gpu util, state], oldest
    first), from the newest sample at least ``window_s`` before the last;
    None if the samples do not span ``window_s``."""
    pts = [s for s in samples if s[1] is not None]
    if len(pts) < 2:
        return None
    t1, n1 = pts[-1][0], pts[-1][1]
    older = [s for s in pts if t1 - s[0] >= window_s]
    if not older:
        return None
    t0, n0 = older[-1][0], older[-1][1]
    return (float(n1) - float(n0)) / (t1 - t0), t1 - t0


def stall_reason(job: Job, hb: Mapping | None, samples: Sequence[Sequence], *, role: str,
                 rate: float | None, now: float) -> str | None:
    """Why running launcher job ``job`` is stalled (runbook §9), or None.
    ``hb`` is the heartbeat it writes (a link's run heartbeat, a worker's
    job heartbeat), ``samples`` what the watchdog read of it in earlier
    passes, ``rate`` its type's environment steps per second (None: no
    throughput rule)."""
    own = own_heartbeat(hb, job)
    if own is not None:
        age = now - float(own.get("unix") or 0.0)
        if age > HEARTBEAT_STALE_S:
            return (f"its heartbeat is {age / 60:.1f} min old (over "
                    f"{HEARTBEAT_STALE_S / 60:.0f} min; state {own.get('state')}, update "
                    f"{own.get('update')})")
    elif job.start is not None and now - job.start > HEARTBEAT_STALE_S:
        return (f"it has written no heartbeat of its own {(now - job.start) / 60:.1f} min "
                f"after it started (over {HEARTBEAT_STALE_S / 60:.0f} min)")
    running = [s for s in samples if s[3] == "running"]
    if rate:
        got = observed_rate(running)
        if got is not None and got[0] < RATE_FRACTION * rate:
            return (f"its throughput over the last {got[1] / 60:.0f} min is {got[0]:.1f} "
                    f"steps/s, under {RATE_FRACTION:g} of its type's {rate:g}")
    if role in GPU_RULE_ROLES:
        low = []
        for s in reversed(running):
            if s[2] is None or s[2] >= GPU_LOW_PCT:
                break
            low.append(s)
        if len(low) >= 2 and low[0][0] - low[-1][0] >= GPU_LOW_S:
            return (f"its GPU utilisation has stayed under {GPU_LOW_PCT:g}% for "
                    f"{(low[0][0] - low[-1][0]) / 60:.0f} min ({len(low)} readings)")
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
    (a report; nothing is done) or ``wait`` (decide in a later pass)."""
    action: str
    why: str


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
    if live_link:
        return Decision("none", "another link of the run is live")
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
    cause = store.end_cause(m)
    if status == "failed":
        if cause in ("refused", "retired_rename", "parent_retired", "parent_changed"):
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
        sp = status_path(STATE_JSON)
        loaded = _read_json(sp, None)
        self.first = loaded is None
        self.state: dict = loaded if isinstance(loaded, dict) else {}
        for k in ("samples", "cancelled", "handled", "gone_since", "done_seen", "noted",
                  "node_stalls", "ledgered"):
            self.state.setdefault(k, {})
        self.state.setdefault("started", store.now_iso())
        self.events: list[dict] = []
        self.needs_person: list[dict] = []
        self.ended_now: list[dict] = []
        self.jobs: list[Job] = []
        self.book = Book()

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
        if event == "person":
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
        ok, msg = self._slurm(["scancel", job.job])
        self.event("cancel", job=job.job, run_id=owned.run_id, tranche=owned.tranche,
                   reason=why, action=f"scancel {job.job}" + ("" if ok else f" failed: {msg}"))
        if ok:
            self.state["cancelled"][job.job] = {
                "time": store.now_iso(), "for": what, "why": why, "kind": owned.kind,
                "run_id": owned.run_id, "tranche": owned.tranche, "node": job.nodes}
        return ok

    def update(self, job: Job, owned: Owned, setting: str, value: str, event: str,
               why: str) -> bool:
        ok, msg = self._slurm(["scontrol", "update", f"JobId={job.job}", f"{setting}={value}"])
        self.event(event, job=job.job, run_id=owned.run_id, tranche=owned.tranche, reason=why,
                   action=f"scontrol update {setting}={value}" + ("" if ok else
                                                                  f" failed: {msg}"))
        return ok

    # -- a pass -----------------------------------------------------------

    def cycle(self) -> dict:
        """One pass: pending jobs, running jobs, ended jobs, records."""
        now = self.clock()
        self.events, self.needs_person, self.ended_now = [], [], []
        jobs = squeue_jobs(self.me)
        if jobs is None:
            self.event("note", reason="squeue did not answer", action="nothing done this pass")
            self.write_status(now, squeue_ok=False)
            return self.summary()
        self.jobs = jobs
        self.book = read_book()
        ours, not_ours = [], []
        for j in jobs:
            o, why = owner(j, self.book, self.me)
            if o is not None:
                ours.append((j, o))
            elif j.name.startswith("pm-"):
                not_ours.append({"job": j.job, "name": j.name, "state": j.state,
                                 "user": j.user, "why": why})
        self.ours, self.not_ours = ours, not_ours
        self.rates = self._rates()
        if self.first:
            self.state["baseline"] = store.now_iso()
            self.out("first pass: jobs and queue ends from before now go in the ledger and "
                     "the baseline; none of them is acted on")
        for j, o in ours:
            if j.state == "PENDING":
                self._pending(j, o, now)
        cancelled = []
        for j, o in ours:
            if j.state == "RUNNING":
                if self._running(j, o, now):
                    cancelled.append(j.job)
        if cancelled and not self.dry_run:
            self._settle(cancelled)
        self._ended(now)
        self._done_runs()
        self.write_status(now, squeue_ok=True)
        self.first = False
        return self.summary()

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
        if reason == DEPENDENCY_NEVER:
            why = f"its dependency ({job.dependency}) can never be met"
            self.cancel(job, owned, why, "dependency")
            self.event("person", reason=why, action="cancelled; a person decides what follows",
                       **kw)
            return
        prof = self._profile(owned)
        role = "worker" if owned.kind == "worker" else "train"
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
            extra = list((prof.overflow if prof else ())) + list(OVERFLOW[role])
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
        samples = self.state["samples"].setdefault(job.job, [])
        own = own_heartbeat(hb, job)
        if own is not None and own.get("unix") is not None:
            row = [float(own["unix"]), own.get("env_steps"), own.get("gpu_util"),
                   own.get("state")]
            if not samples or samples[-1][0] != row[0]:
                samples.append(row)
        samples[:] = [s for s in samples if now - s[0] <= SAMPLES_KEEP_S]
        return samples

    def _rate(self, owned: Owned) -> float | None:
        prof = self._profile(owned)
        return self.rates.get(prof.name) if prof is not None else None

    def _running(self, job: Job, owned: Owned, now: float) -> bool:
        hb = self._heartbeat(owned)
        samples = self._sample(job, hb, now)
        role = "worker" if owned.kind == "worker" else "train"
        why = stall_reason(job, hb, samples, role=role, rate=self._rate(owned), now=now)
        if why is None:
            return False
        self.event("stall", job=job.job, run_id=owned.run_id, tranche=owned.tranche,
                   reason=why, action="cancelling it; its end is handled as any other",
                   node=job.nodes)
        ok = self.cancel(job, owned, why, "stall")
        if ok:
            self._count_node_stall(job, why)
        return ok

    def _count_node_stall(self, job: Job, why: str) -> None:
        for node in expand_hostlist(job.nodes):
            stalls = self.state["node_stalls"].setdefault(node, [])
            stalls.append({"job": job.job, "time": store.now_iso(), "why": why})
            excl = self.exclude_nodes()
            if len(stalls) >= NODE_STALLS and node not in excl:
                excl[node] = {"added": store.now_iso(), "stalls": list(stalls)}
                if not self.dry_run:
                    store.atomic_write_json(status_path(EXCLUDE_JSON), {"nodes": excl})
                self.event("exclude", job=job.job, reason=f"{len(stalls)} jobs stalled on "
                           f"{node}", action=f"added {node} to {EXCLUDE_JSON}; pending "
                           "launcher jobs get it in ExcNodeList")

    def exclude_nodes(self) -> dict:
        d = _read_json(status_path(EXCLUDE_JSON), {})
        nodes = d.get("nodes") if isinstance(d, dict) else None
        if not hasattr(self, "_exclude"):
            self._exclude = dict(nodes or {})
        return self._exclude

    def _apply_exclude(self, job: Job, owned: Owned) -> None:
        want = set(self.exclude_nodes())
        if not want:
            return
        have = set(expand_hostlist(job.exc_nodes))
        if want <= have:
            return
        self.update(job, owned, "ExcNodeList", ",".join(sorted(have | want)), "exclude",
                    f"nodes on the exclude list ({EXCLUDE_JSON}): {','.join(sorted(want - have))}")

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
            self._return_dead_claims(live)
        recorded = self._recorded()
        gone = [job for job in recorded if job not in live]
        todo = [job for job in gone if job not in self.state["handled"]
                or job not in self.state["ledgered"]]
        acct = sacct_records(todo) if todo else {}
        if acct is None:
            self.event("note", reason="sacct did not answer",
                       action="ends and ledger rows wait for the next pass")
            todo, acct = [], {}
        rows = []
        for job in sorted(todo, key=lambda j: int(j) if j.isdigit() else 0):
            o = recorded[job]
            recs = acct.get(job)
            since = self.state["gone_since"].setdefault(job, now)
            waited = now - float(since)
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
                continue
            st = acct_state(recs)
            if st is None and job not in self.state["cancelled"] and waited < ACCT_WAIT_S:
                continue
            if o.kind == "link":
                done = self._link_end(job, o, st, live_names)
            else:
                done = self._worker_end(job, o, st, live)
            if done:
                self.state["handled"][job] = store.now_iso()
                self.state["samples"].pop(job, None)
                if job in self.state["ledgered"]:
                    self.state["gone_since"].pop(job, None)
        if rows:
            self.append_ledger(rows)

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
        if self.dry_run:
            self.event("resubmit", job=job, run_id=rid, reason=why, action=(
                ("would record pm resume (store.mark_resume), then " if resume else "would ")
                + f"submit link {launcher.links_run(rid) + 1} from batch {batch['batch']}"))
            launcher.submit_link(rid, batch, launcher.links_run(rid) + 1,
                                 reason=REASON_PREFIX + why, dry_run=True, out=self.out)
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
                                           out=self.out)
            except (launcher.LaunchError, store.StoreError) as exc:
                self.event("note", job=job, run_id=rid, reason=f"{why}; submit failed: {exc}",
                           action="next pass tries again")
                return False
        finally:
            launcher.drop_lock(lock_path, lock)
        self.event("resubmit", job=job, run_id=rid, reason=why,
                   action=(("recorded pm resume, then " if resume else "")
                           + f"submitted link {link} as job {new} from batch {batch['batch']}"),
                   new_job=new)
        return True

    # -- workers ----------------------------------------------------------

    def _return_dead_claims(self, live: set[str]) -> None:
        base = launcher.claimed_dir()
        if not base.exists():
            return
        dead = [d.name for d in base.iterdir() if d.is_dir() and launcher.is_job_id(d.name)
                and d.name not in live and any(d.glob("*.json*"))]
        if not dead:
            return
        if self.dry_run:
            self.event("claims", reason=f"claim directories of jobs no longer live: {dead}",
                       action="would return them to the queue "
                              "(launcher.return_dead_claims_staged)")
            return
        lines: list[str] = []
        returned = launcher.return_dead_claims_staged("watchdog", out=lines.append)
        for ln in lines:
            self.out(ln)
        if returned:
            self.event("claims", reason=f"claim directories of jobs no longer live: {dead}",
                       action=f"returned {len(returned)} runs to todo: {returned[:20]}",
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
                with contextlib.suppress(OSError, ValueError):
                    rec = json.loads(f.read_text())
                    if rec.get("tranche") == tranche and rec.get("profile") == pname:
                        msha = (store.read_manifest(rec["run_id"]).get("code") or {}).get("sha")
                        if msha in (None, sha):
                            waiting.append(rec["run_id"])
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
        self.event("replace", job=job, tranche=tranche, reason=why,
                   action=f"submitted {wname} as job {new} ({len(waiting)} runs wait)",
                   new_job=new)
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
        seen = self.state["done_seen"]
        for f in sorted(d.glob("*.json")):
            try:
                rec = json.loads(f.read_text())
            except (OSError, ValueError):
                continue
            rid = rec.get("run_id") or f.name[:-len(".json")]
            key = f"{len(rec.get('history') or [])}:{rec.get('outcome')}"
            if seen.get(rid) == key:
                continue
            seen[rid] = key
            if self.first:
                continue
            self._done_run(rid, rec)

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
            if cause in launcher.PARENT_CAUSES or store.superseded(m) is not None:
                return
            if cause == "raised":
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

    def _rates(self) -> dict[str, float]:
        d = _read_json(status_path(RATES_JSON), {})
        prof = d.get("profiles", d) if isinstance(d, dict) else {}
        out = {}
        for k, v in (prof or {}).items():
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
            pts = [s for s in samples if s[1] is not None and s[3] == "running"]
            if len(pts) >= 2:
                win = min(RATE_WINDOW_S, pts[-1][0] - pts[0][0])
                got = observed_rate(pts, win) if win > 0 else None
        rate = self._rate(o)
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
                           "type_rate": rate},
            "cancelled": self.state["cancelled"].get(j.job)}

    def write_status(self, now: float, *, squeue_ok: bool) -> None:
        ours = [self._job_status(j, o, now) for j, o in getattr(self, "ours", [])]
        doc = {
            "updated": store.now_iso(), "unix": now, "squeue_ok": squeue_ok,
            "watchdog": {"job": os.environ.get("SLURM_JOB_ID"), "host": socket.gethostname(),
                         "pid": os.getpid(), "dry_run": self.dry_run,
                         "started": self.state.get("started"),
                         "baseline": self.state.get("baseline")},
            "counts": {s: sum(1 for x in ours if x["state"] == s)
                       for s in sorted({x["state"] for x in ours})},
            "jobs": ours,
            "ended_this_pass": self.ended_now,
            "events_this_pass": self.events,
            "needs_person": self.needs_person,
            # The last PERSON_KEEP person reports, newest last, so a new
            # session sees what waits without reading the log.
            "recent_person_reports": self.state.get("person", []),
            "exclude_nodes": self.exclude_nodes(),
            "rates": getattr(self, "rates", {}),
            "not_ours": getattr(self, "not_ours", []),
        }
        if self.dry_run:
            self.out(f"DRY RUN status: {len(ours)} launcher jobs, "
                     f"{len(doc['not_ours'])} pm- jobs left alone; nothing written")
            return
        status_path(STATUS_JSON).parent.mkdir(parents=True, exist_ok=True)
        store.atomic_write_json(status_path(STATUS_JSON), doc)
        if squeue_ok:
            # Not after a pass squeue did not answer: a first pass would
            # leave a state file with no baseline behind it.
            live = {j.job for j in self.jobs if j.live}
            self.state["samples"] = {k: v for k, v in self.state["samples"].items()
                                     if k in live}
            store.atomic_write_json(status_path(STATE_JSON), self.state)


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


def take_watchdog_lock() -> dict:
    """status/watchdog.lock for this process, created with O_EXCL. A lock
    whose Slurm job has ended, or whose process is gone on this host, is
    stale and replaced; otherwise LaunchError names its holder."""
    p = status_path(LOCK)
    p.parent.mkdir(parents=True, exist_ok=True)
    me = {"job": os.environ.get("SLURM_JOB_ID"), "host": socket.gethostname(),
          "pid": os.getpid(), "time": store.now_iso()}
    for _ in range(3):
        try:
            fd = os.open(p, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        except FileExistsError:
            held = _read_json(p, None)
            if not isinstance(held, dict):
                raise launcher.LaunchError(f"{p} exists and cannot be read; remove it if no "
                                           "watchdog runs") from None
            job = str(held.get("job") or "")
            if launcher.is_job_id(job):
                alive = launcher.job_states([job]).get(job)
                stale = alive is None or (alive not in store.SLURM_LIVE_STATES
                                          and alive != launcher.UNKNOWN_STATE)
            else:
                stale = held.get("host") == me["host"] and not _pid_alive(held.get("pid"))
            if not stale:
                raise launcher.LaunchError(f"another watchdog holds {p} (job {job or '-'}, pid "
                                           f"{held.get('pid')} on {held.get('host')})")
            with contextlib.suppress(FileNotFoundError):
                p.unlink()
            continue
        with os.fdopen(fd, "w") as f:
            json.dump(me, f)
        return me
    raise launcher.LaunchError(f"could not take {p}")


def drop_watchdog_lock(me: Mapping) -> None:
    p = status_path(LOCK)
    with contextlib.suppress(OSError, ValueError):
        if json.loads(p.read_text()) == dict(me):
            p.unlink()


def watchdog_args(*, name: str, time_min: int = WATCHDOG_TIME_MIN,
                  now: float | None = None, after: str | None = None,
                  partition: str = WATCHDOG_PARTITION) -> list[str]:
    """The sbatch options of the watchdog's job: pi_fiete unless
    ``partition`` names others, 1 CPU, 2 GB, a limit fitted around the
    maintenance window with the launcher's fit_window (shortened to end
    before it, or held to its end). LaunchError for a partition list that
    is not one, or a limit over a listed partition's cap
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
            f"--output={launcher.cls_paths.logs_dir() / 'pm_%j.out'}", "--open-mode=append",
            "--no-requeue"]
    if fit.begin is not None:
        args.append(f"--begin={fit.begin:%Y-%m-%dT%H:%M:%S}")
    if after:
        args.append(f"--dependency=afterany:{after}")
    return args


def submit_watchdog(*, code_dir: Path, name: str = WATCHDOG_NAME, every_s: float = EVERY_S,
                    after: str | None = None, dry_run: bool = False,
                    time_min: int = WATCHDOG_TIME_MIN, max_cycles: int | None = None,
                    partition: str = WATCHDOG_PARTITION,
                    out: Callable[[str], None] = print) -> str | None:
    """Submit the watchdog's job from the snapshot ``code_dir`` (it must
    record its commit, GIT_COMMIT). Refuses while a live job has its name,
    unless that job is ``after`` (the one submitting its successor). A job
    given ``max_cycles`` stops after that many passes and submits no
    successor (a smoke test's). A ``partition`` or ``time_min`` other than
    the default goes on the job's command line, so its successor asks for
    the same."""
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
    args = watchdog_args(name=name, time_min=time_min, after=after, partition=partition)
    batch = {"batch": f"watchdog-{datetime.now():%Y%m%d-%H%M%S}", "code": code,
             "env": {k: os.environ[k] for k in ("PM_ROOT", "CLS_RUNS") if os.environ.get(k)}}
    command = ["scripts/pm", "watchdog", "--loop", "--every", f"{every_s:g}", "--job-name", name]
    if partition != WATCHDOG_PARTITION:
        command += ["--partition", partition]
    if time_min != WATCHDOG_TIME_MIN:
        command += ["--time-min", str(int(time_min))]
    if HEARTBEAT_STALE_S != DEFAULT_HEARTBEAT_STALE_S:
        command += ["--heartbeat-stale-min", f"{HEARTBEAT_STALE_S / 60:g}"]
    if max_cycles is not None:
        command += ["--max-cycles", str(int(max_cycles))]
    script = launcher.job_script(batch, command, f"watchdog {name}")
    if dry_run:
        out("sbatch " + " ".join(args))
        out("  # job script:\n" + "\n".join("  # " + ln for ln in script.splitlines()))
        return None
    job = launcher.sbatch(args, script)
    out(f"submitted  {name} job {job} from {code['snapshot']} ({code['sha'][:12]})")
    return job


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
    set, its name "bash") ends with that job and submits none."""
    stop: list[int] = []

    def on_signal(signum, frame):
        stop.append(signum)

    # The lock first: a refused lock raises with no handler left replaced.
    lock = None if dry_run else take_watchdog_lock()
    old = {s: signal.signal(s, on_signal) for s in (signal.SIGTERM, signal.SIGINT)}
    end = launcher.job_end_time()
    n = 0
    try:
        while not stop:
            t0 = time.time()
            try:
                Watchdog(dry_run=dry_run, out=out).cycle()
            except Exception as exc:          # noqa: BLE001 -- reported; the next pass runs
                out(f"pm watchdog: the pass failed: {type(exc).__name__}: {exc}")
            n += 1
            if max_cycles is not None and n >= max_cycles:
                break
            if end is not None and time.time() > end - SUCCESSOR_MARGIN_S:
                if (max_cycles is None and not dry_run and os.environ.get("SLURM_JOB_ID")
                        and os.environ.get("SLURM_JOB_NAME") == name):
                    try:
                        submit_watchdog(code_dir=launcher.REPO_ROOT, name=name,
                                        every_s=every_s, after=os.environ["SLURM_JOB_ID"],
                                        partition=partition, time_min=time_min, out=out)
                    except launcher.LaunchError as exc:
                        out(f"pm watchdog: NO SUCCESSOR, a person must submit one "
                            f"(scripts/pm watchdog --submit): {exc}")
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


def _cmd_status(args) -> int:
    p = status_path(STATUS_JSON)
    if not p.exists():
        print(f"pm status: no {p} (the watchdog has not run)", file=sys.stderr)
        return 1
    d = json.loads(p.read_text())
    age = time.time() - float(d.get("unix") or 0)
    print(f"status of {d.get('updated')} ({age / 60:.0f} min ago), watchdog job "
          f"{(d.get('watchdog') or {}).get('job')}; squeue answered: {d.get('squeue_ok')}")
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


def _cmd_watchdog(args) -> int:
    global HEARTBEAT_STALE_S
    if args.heartbeat_stale_min is not None:
        HEARTBEAT_STALE_S = 60.0 * float(args.heartbeat_stale_min)
    try:
        if args.submit:
            code_dir = Path(args.snapshot) if args.snapshot else None
            if code_dir is None:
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
        lock = None if args.dry_run else take_watchdog_lock()
        try:
            Watchdog(dry_run=args.dry_run).cycle()
        finally:
            if lock is not None:
                drop_watchdog_lock(lock)
        return 0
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
                        f"{WATCHDOG_PARTITION}, one node; add others while it drains, with a "
                        "--time-min each allows); its successors ask for the same")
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
