"""The curriculum gate on arenas per lifetime (B13, paper memory wave 1).

The in-context agent trains on lifetimes of n arenas, starting at n = 2 and
growing to 10 (plan section 2.5). The gate moves n to n + 1 when revisit
success on found goals reaches a threshold (0.9) over the last W lifetimes
(200). Revisit success is ``lifetime.summarise``'s ``known_reached``: the
share of trials, in an arena whose goal the row had already reached, that
reach it again. The gate pools it over the window, so it is the same number
``summarise`` would give for those rows together.

Three choices the plan leaves open, settled here:

- The unit is the row. Each row of a lifetime block is its own rollout
  through the arenas, with its own state, starts and goal finds, so each row
  is one lifetime in the window: an update with two blocks of 8 rows adds 16
  entries, and a window of 200 fills in 12.5 updates. The plan's "200
  lifetimes" sets the sample size of the success estimate (coordinator's
  decision, 2026-12-02).
- The window holds only lifetimes run at the current n. A move clears it, so
  each n gets at least W lifetimes and a move is never made on the previous
  n's success.
- A window with no known trials (no row ever found a goal) has no success to
  read, and the gate does not move on it.

The gate moves on every known trial pooled. For reading only, it also splits
that success by the kind of trial (``lifetime.trial_kinds``): follow-up
trials, the 2nd to kth trials in the arena just found, and return trials,
the pass over earlier arenas. A follow-up trial asks the state to hold a goal
for one trial; a return trial asks it to hold an older goal across trials in
other arenas. The split is in the log line, in ``history`` (one record per
update) and in the saved state, and the move rule never reads it.

The state is plain Python numbers in lists and dicts: n, the per-lifetime
counts and the per-update records are integers, and each recorded move also
holds the float rate it moved at. A resumed run restores it exactly, and two
runs can be compared with ``==``.
"""
from __future__ import annotations

from collections import deque

import numpy as np

from ..rollout.lifetime import FOLLOW_UP, RETURN, trial_kinds

# One window entry per row: known trials and those that reached the goal,
# then the same two counts for follow-up trials and for return trials.
_FIELDS = ("known", "hit", "known_follow", "hit_follow", "known_return", "hit_return")


def _ratio(hit: int, known: int) -> float:
    return hit / known if known else float("nan")


def _fmt(x: float) -> str:
    return "nan" if x != x else f"{x:.3f}"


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
        # One tuple of _FIELDS per row (lifetime) at the current n.
        self._counts: deque[tuple[int, ...]] = deque(maxlen=self.window)
        self.moves: list[dict] = []
        # One record per observed update: the update, the gate's n before
        # this update's move test (the update ran min(n, the stage's envs)
        # arenas per lifetime), its rows, and the sums of _FIELDS over them.
        self.history: list[dict] = []

    # ------------------------------------------------------------------
    def arenas(self, n_max: int) -> int:
        """Arenas per lifetime this update, capped by the stage's ``envs``."""
        return min(self.n, int(n_max))

    def _sum(self, field: str) -> int:
        i = _FIELDS.index(field)
        return sum(c[i] for c in self._counts)

    def rate(self) -> float:
        """Pooled revisit success over the window; NaN with no known trials.
        This is what the gate moves on."""
        return _ratio(self._sum("hit"), self._sum("known"))

    def rate_follow(self) -> float:
        """Success on known follow-up trials over the window (reading only)."""
        return _ratio(self._sum("hit_follow"), self._sum("known_follow"))

    def rate_return(self) -> float:
        """Success on known return trials over the window (reading only)."""
        return _ratio(self._sum("hit_return"), self._sum("known_return"))

    @staticmethod
    def row_counts(outcome: dict) -> list[tuple[int, ...]]:
        """One ``_FIELDS`` tuple per row of a ``lifetime.trial_outcomes`` dict
        (arrays of shape (rows, trials), and the trial ``order``)."""
        known = np.atleast_2d(np.asarray(outcome["known"], dtype=bool))
        reached = np.atleast_2d(np.asarray(outcome["reached"], dtype=bool))
        kinds = trial_kinds(outcome["order"])
        follow, ret = kinds == FOLLOW_UP, kinds == RETURN
        out = []
        for k_row, r_row in zip(known, reached):
            kr = k_row & r_row
            out.append((int(k_row.sum()), int(kr.sum()),
                        int(k_row[follow].sum()), int(kr[follow].sum()),
                        int(k_row[ret].sum()), int(kr[ret].sum())))
        return out

    def observe(self, outcomes: list[dict], *, n_max: int, update: int,
                cum_env_steps: int | None = None) -> bool:
        """Add one update's lifetime blocks (``lifetime.trial_outcomes``
        dicts), one window entry per row, and move n if the full window has
        reached the threshold. Returns whether n moved; a move takes effect
        from the next update.
        """
        rows = [c for o in outcomes for c in self.row_counts(o)]
        self._counts.extend(rows)
        rec = {"update": int(update), "n": self.n, "rows": len(rows)}
        for i, f in enumerate(_FIELDS):
            rec[f] = int(sum(c[i] for c in rows))
        self.history.append(rec)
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

    def held(self, n_target: int) -> bool:
        """Whether the curriculum has reached ``n_target`` arenas and held it
        for one full window (``--stop_at_gate_n``). Past ``n_target`` counts
        too: a move out of it needed a full window at it."""
        return self.n > int(n_target) or (
            self.n == int(n_target) and len(self._counts) == self.window)

    # ------------------------------------------------------------------
    def describe(self) -> str:
        return (f"n={self.n} window={len(self._counts)}/{self.window} rows "
                f"known_reached={_fmt(self.rate())} "
                f"(follow-up {_fmt(self.rate_follow())}, "
                f"return {_fmt(self.rate_return())}) "
                f"(moves at {self.threshold:g})")

    def state_dict(self) -> dict:
        return {"threshold": self.threshold, "window": self.window, "n": self.n,
                "fields": list(_FIELDS),
                "counts": [list(c) for c in self._counts],
                "moves": [dict(m) for m in self.moves],
                "history": [dict(h) for h in self.history]}

    def load_state_dict(self, state: dict) -> None:
        if (float(state["threshold"]) != self.threshold
                or int(state["window"]) != self.window):
            raise ValueError(
                f"the saved lifetime gate moves at {state['threshold']} over "
                f"{state['window']} lifetimes; this run's moves at "
                f"{self.threshold} over {self.window}")
        if list(state.get("fields", ())) != list(_FIELDS):
            raise ValueError(
                "the saved lifetime gate predates the follow-up and return "
                f"split (its fields are {state.get('fields')}, this code's "
                f"{list(_FIELDS)})")
        self.n = int(state["n"])
        self._counts = deque((tuple(int(v) for v in c) for c in state["counts"]),
                             maxlen=self.window)
        self.moves = [dict(m) for m in state["moves"]]
        self.history = [dict(h) for h in state["history"]]


__all__ = ["LifetimeGate"]
