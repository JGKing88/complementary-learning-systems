"""The curriculum gate on arenas per lifetime (B13, paper memory wave 1).

The in-context agent trains on lifetimes of n arenas, starting at n = 2 and
growing to 10 (plan section 2.5). The gate moves n to n + 1 when revisit
success on found goals reaches a threshold (0.9) over the last W lifetimes
(200). Revisit success is ``lifetime.summarise``'s ``known_reached``: the
share of trials, in an arena whose goal the row had already reached, that
reach it again. The gate pools it over the window, so it is the same number
``summarise`` would give for those lifetimes together.

Three choices the plan leaves open, settled here:

- One lifetime is one block of arenas with all its rows: an update with two
  lifetimes of 8 rows adds 2 entries to the window, not 16.
- The window holds only lifetimes run at the current n. A move clears it, so
  each n gets at least W lifetimes and a move is never made on the previous
  n's success.
- A window with no known trials (no row ever found a goal) has no success to
  read, and the gate does not move on it.

The state is integers only (n, the per-lifetime counts, the record of moves),
so a resumed run restores it exactly and two runs can be compared with ``==``.
"""
from __future__ import annotations

from collections import deque

import numpy as np


class LifetimeGate:
    """n arenas per lifetime, moved by revisit success over a window."""

    def __init__(self, threshold: float, window: int, start: int):
        if not 0.0 <= float(threshold) <= 1.0:
            raise ValueError(f"lifetime gate threshold {threshold} is not in [0, 1]")
        if int(window) < 1:
            raise ValueError(f"lifetime gate window must be at least 1, got {window}")
        if int(start) < 1:
            raise ValueError(f"lifetime gate start must be at least 1, got {start}")
        self.threshold = float(threshold)
        self.window = int(window)
        self.n = int(start)
        # (known trials, known trials that reached the goal), one per lifetime.
        self._counts: deque[tuple[int, int]] = deque(maxlen=self.window)
        self.moves: list[dict] = []

    # ------------------------------------------------------------------
    def arenas(self, n_max: int) -> int:
        """Arenas per lifetime this update, capped by the stage's ``envs``."""
        return min(self.n, int(n_max))

    def rate(self) -> float:
        """Pooled revisit success over the window; NaN with no known trials."""
        known = sum(c[0] for c in self._counts)
        hit = sum(c[1] for c in self._counts)
        return hit / known if known else float("nan")

    def observe(self, outcomes: list[dict], *, n_max: int, update: int,
                cum_env_steps: int | None = None) -> bool:
        """Add one update's lifetimes (``lifetime.trial_outcomes`` dicts) and
        move n if the full window has reached the threshold. Returns whether
        n moved; a move takes effect from the next update.
        """
        for o in outcomes:
            known = np.asarray(o["known"], dtype=bool)
            reached = np.asarray(o["reached"], dtype=bool)
            self._counts.append((int(known.sum()), int((known & reached).sum())))
        r = self.rate()
        if (self.n < int(n_max) and len(self._counts) == self.window
                and r == r and r >= self.threshold):
            self.moves.append({"update": int(update), "from": self.n,
                               "to": self.n + 1, "rate": float(r),
                               "cum_env_steps": (None if cum_env_steps is None
                                                 else int(cum_env_steps))})
            self.n += 1
            self._counts.clear()
            return True
        return False

    # ------------------------------------------------------------------
    def describe(self) -> str:
        r = self.rate()
        return (f"n={self.n} window={len(self._counts)}/{self.window} "
                f"known_reached={'nan' if r != r else f'{r:.3f}'} "
                f"(moves at {self.threshold:g})")

    def state_dict(self) -> dict:
        return {"threshold": self.threshold, "window": self.window, "n": self.n,
                "counts": [list(c) for c in self._counts],
                "moves": [dict(m) for m in self.moves]}

    def load_state_dict(self, state: dict) -> None:
        if (float(state["threshold"]) != self.threshold
                or int(state["window"]) != self.window):
            raise ValueError(
                f"the saved lifetime gate moves at {state['threshold']} over "
                f"{state['window']} lifetimes; this run's moves at "
                f"{self.threshold} over {self.window}")
        self.n = int(state["n"])
        self._counts = deque((tuple(int(v) for v in c) for c in state["counts"]),
                             maxlen=self.window)
        self.moves = [dict(m) for m in state["moves"]]


__all__ = ["LifetimeGate"]
