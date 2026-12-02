"""Checkpoints at environment-step targets (B13, paper memory wave 1).

Every alternative in the paper's memory section is checkpointed at the same
cumulative environment steps (1, 2, 4, 8, 16, 32, 64, 128 and 160M), so models
are compared at equal experience. ``train_navigate --ckpt_step_targets`` saves
``navigate_s<label>.pt`` the first time ``cum_env_steps`` reaches each target.
An update crosses more than one target when the targets lie closer together
than one update's steps. Each crossed target then gets its own file, and the
files hold the same weights.
"""
from __future__ import annotations

_SUFFIX = {"K": 10 ** 3, "M": 10 ** 6, "G": 10 ** 9}


def parse_target(text) -> int:
    """A step count from ``"16M"`` (16000000), ``"500K"``, ``"1.5M"`` or ``"2000"``."""
    if isinstance(text, int):
        n = text
    else:
        t = str(text).strip().upper()
        mult = _SUFFIX.get(t[-1:], 1)
        body = t[:-1] if t[-1:] in _SUFFIX else t
        try:
            n = round(float(body) * mult)
        except ValueError:
            raise ValueError(f"step target {text!r} is not a number with an "
                             f"optional K, M or G suffix") from None
    if n < 1:
        raise ValueError(f"step target {text!r} must be at least 1 step")
    return int(n)


def parse_targets(items) -> list[int]:
    """The step counts, sorted. Raises ValueError if two items name the same
    count, including under two spellings ("1M" and "1000K")."""
    out = [parse_target(x) for x in items]
    if len(set(out)) != len(out):
        raise ValueError(f"step targets {list(items)} name a count twice")
    return sorted(out)


def label(n: int) -> str:
    """The file label: '16M' for 16000000, '500K' for 500000, '1234' for 1234."""
    n = int(n)
    for suffix in ("G", "M", "K"):
        if n % _SUFFIX[suffix] == 0:
            return f"{n // _SUFFIX[suffix]}{suffix}"
    return str(n)


def filename(n: int) -> str:
    return f"navigate_s{label(n)}.pt"


def crossed(targets, before: int, after: int, saved=()) -> list[int]:
    """Targets reached by an update that took cum_env_steps from ``before`` to
    ``after``, minus those already ``saved``, in increasing order."""
    done = set(int(s) for s in saved)
    return [t for t in sorted(int(x) for x in targets)
            if before < t <= after and t not in done]


__all__ = ["crossed", "filename", "label", "parse_target", "parse_targets"]
