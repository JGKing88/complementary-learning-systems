"""Chained Slurm links for long runs (B13, paper memory runbook section 8.2).

A long training runs as a chain of Slurm jobs ("links"), each resuming with
``--continue_from <run>/resume/latest.pt``. Three pieces live here:

- ``slurm_end_time``: when this job will be killed, from ``SLURM_JOB_END_TIME``
  or, if that is not set, from ``scontrol show job``'s ``EndTime``.
- ``due``: the cadence test for periodic checkpoints and resume writes, where
  0 means never.
- ``atomic_torch_save``: write to a temporary name in the same directory, then
  rename. ``os.replace`` is atomic within a directory on POSIX, so a kill
  during the write leaves either the old file or none, never a torn one.

The trainer checks the remaining time at the end of each update. Below the
margin it writes the resume file, prints ``LINK_DONE``, and exits 0 without
the final evaluation or ``navigate_final.pt``. A run that finishes its
schedule, its last step target or its curriculum prints ``TRAINING_DONE``
instead, so a launcher can tell a link's end from the run's end.
"""
from __future__ import annotations

import os
import re
import subprocess
import time
from typing import Mapping

import torch

LINK_DONE = "LINK_DONE"
TRAINING_DONE = "TRAINING_DONE"


def due(update: int, every: int | None) -> bool:
    """Whether a cadence of ``every`` updates fires at ``update``; 0 or None
    never fires."""
    return bool(every) and int(every) > 0 and int(update) % int(every) == 0


def parse_scontrol_end_time(text: str) -> float | None:
    """The ``EndTime=`` of ``scontrol show job`` output as a Unix time, read
    in the local time zone as scontrol prints it. None if absent or not a
    date (``Unknown``, ``None``)."""
    m = re.search(r"\bEndTime=(\S+)", text)
    if not m:
        return None
    try:
        return time.mktime(time.strptime(m.group(1), "%Y-%m-%dT%H:%M:%S"))
    except ValueError:
        return None


def slurm_end_time(env: Mapping[str, str] | None = None,
                   run=subprocess.run) -> tuple[float | None, str]:
    """(Unix end time of this Slurm job, where it came from), or (None, why
    not). ``SLURM_JOB_END_TIME`` wins; else ``scontrol show job
    $SLURM_JOB_ID``."""
    env = os.environ if env is None else env
    raw = env.get("SLURM_JOB_END_TIME")
    if raw:
        try:
            return float(raw), "SLURM_JOB_END_TIME"
        except ValueError:
            return None, f"SLURM_JOB_END_TIME={raw!r} is not a Unix time"
    job = env.get("SLURM_JOB_ID")
    if not job:
        return None, "not in a Slurm job (no SLURM_JOB_END_TIME or SLURM_JOB_ID)"
    try:
        out = run(["scontrol", "show", "job", str(job)], capture_output=True,
                  text=True, timeout=60)
    except (OSError, subprocess.SubprocessError) as exc:
        return None, f"scontrol show job {job} failed: {exc}"
    end = parse_scontrol_end_time(getattr(out, "stdout", "") or "")
    if end is None:
        return None, f"scontrol show job {job} gave no EndTime"
    return end, f"scontrol show job {job}"


def atomic_torch_save(obj, path: str) -> None:
    """``torch.save`` to ``path`` through a temporary name and a rename."""
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


__all__ = ["LINK_DONE", "TRAINING_DONE", "atomic_torch_save", "due",
           "parse_scontrol_end_time", "slurm_end_time"]
