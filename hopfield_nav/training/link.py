"""Chained Slurm links for long runs (B13, paper memory runbook section 8.2).

A long training runs as a chain of Slurm jobs ("links"), each resuming with
``--continue_from <save_dir>/resume/latest.pt``, the file
``training/resume.py`` writes. In the paper memory store ``--save_dir`` is
``<run>/ckpts``, so that is the runbook's ``<run>/ckpts/resume/latest.pt``.
Three pieces live here:

- ``link_end_time``: when this job will be killed, from ``SLURM_JOB_END_TIME``
  or, if that is unset or unusable, from ``scontrol show job``'s ``EndTime``.
  Only a finite time in the future counts. Inside a Slurm job with no such
  time it raises; outside Slurm it returns None and the link exit is off.
- ``due``: the cadence test for periodic checkpoints and resume writes, where
  0 means never.
- ``atomic_torch_save``: ``torch.save`` into a temporary directory beside the
  final file, under the final file's own name, then a rename. ``os.replace``
  is atomic within a file system, so a kill during the write leaves the old
  file or none, never a torn one. A failed write removes its temporary
  directory before the error propagates. ``torch.save`` names the zip's
  entries after the file's base name, so keeping that name gives the same
  bytes as a direct save to the final path.

The trainer checks the remaining time at the end of each update. Below the
margin it writes the resume file, prints ``LINK_DONE``, and exits 0 without
the final evaluation or ``navigate_final.pt``. A run that finishes its
schedule, its last step target or its curriculum prints ``TRAINING_DONE``
instead, so a launcher can tell a link's end from the run's end.
"""
from __future__ import annotations

import contextlib
import math
import os
import re
import subprocess
import time
from typing import Mapping

import torch

LINK_DONE = "LINK_DONE"
TRAINING_DONE = "TRAINING_DONE"


class LinkEndTimeError(RuntimeError):
    """``--exit_before_slurm_end_min`` inside a Slurm job whose end time
    cannot be read."""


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


def _usable(t: float | None, now: float) -> bool:
    return t is not None and math.isfinite(t) and t > now


def in_slurm(env: Mapping[str, str]) -> bool:
    return bool(env.get("SLURM_JOB_ID") or env.get("SLURM_JOB_END_TIME"))


def slurm_end_time(env: Mapping[str, str] | None = None, run=subprocess.run,
                   now: float | None = None) -> tuple[float | None, str]:
    """(Unix end time of this Slurm job, where it came from), or (None, why
    not). Only a finite time after ``now`` counts. ``SLURM_JOB_END_TIME``
    first, then ``scontrol show job $SLURM_JOB_ID``."""
    env = os.environ if env is None else env
    now = time.time() if now is None else float(now)
    why = []
    raw = env.get("SLURM_JOB_END_TIME")
    if raw:
        try:
            t = float(raw)
        except ValueError:
            t = None
        if _usable(t, now):
            return t, "SLURM_JOB_END_TIME"
        why.append(f"SLURM_JOB_END_TIME={raw!r} is not a finite time in the future")
    job = env.get("SLURM_JOB_ID")
    if job:
        try:
            out = run(["scontrol", "show", "job", str(job)], capture_output=True,
                      text=True, timeout=60)
            t = parse_scontrol_end_time(getattr(out, "stdout", "") or "")
        except (OSError, subprocess.SubprocessError) as exc:
            t = None
            why.append(f"scontrol show job {job} failed: {exc}")
        else:
            if _usable(t, now):
                return t, f"scontrol show job {job}"
            why.append(f"scontrol show job {job} gave no EndTime in the future")
    if not why:
        why.append("not in a Slurm job (no SLURM_JOB_END_TIME or SLURM_JOB_ID)")
    return None, "; ".join(why)


def link_end_time(env: Mapping[str, str] | None = None, run=subprocess.run,
                  now: float | None = None) -> tuple[float | None, str]:
    """``slurm_end_time``, but raising ``LinkEndTimeError`` inside a Slurm job
    that has no usable end time. Outside Slurm it returns (None, why)."""
    env = os.environ if env is None else env
    end, why = slurm_end_time(env, run, now)
    if end is None and in_slurm(env):
        raise LinkEndTimeError(
            "--exit_before_slurm_end_min is set inside a Slurm job, but no end "
            f"time in the future could be read: {why}")
    return end, why


def atomic_torch_save(obj, path: str) -> None:
    """``torch.save`` to ``path`` through a temporary directory and a rename,
    keeping ``path``'s base name so the zip's entry names are those of a
    direct save.

    If ``torch.save`` raises (disk full, quota, an object that does not
    pickle, an interrupt), the temporary file and directory are removed and
    the exception is raised again. A SIGKILL runs no cleanup; the directory it
    leaves is reused by the next save to ``path``.
    """
    folder, base = os.path.split(os.path.abspath(path))
    tmp_dir = os.path.join(folder, f".{base}.partial")
    os.makedirs(tmp_dir, exist_ok=True)
    tmp = os.path.join(tmp_dir, base)
    try:
        torch.save(obj, tmp)
    except BaseException:
        with contextlib.suppress(OSError):
            os.remove(tmp)
        with contextlib.suppress(OSError):
            os.rmdir(tmp_dir)
        raise
    os.replace(tmp, path)
    os.rmdir(tmp_dir)


__all__ = ["LINK_DONE", "LinkEndTimeError", "TRAINING_DONE", "atomic_torch_save",
           "due", "in_slurm", "link_end_time", "parse_scontrol_end_time",
           "slurm_end_time"]
