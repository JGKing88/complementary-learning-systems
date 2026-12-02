"""Run train_navigate and log the hash of the arenas each update trains on.

The acceptance check for ``--arena_stream`` (paper memory build B2, runbook
§3.1) compares a run with the flag to the same run without it, update by
update. Only a stream run writes ``arena_hashes.jsonl``, so this wraps the
trainer: after every refresh it reads the built envs back and appends their
spec hash (``ArenaSpec.from_env``) and the digest of their wall codes and
panoramas (``content_digest``) to OUT. It only reads; the run computes exactly
what it would without the wrapper.

    python scripts/arena_hash_hook.py OUT.jsonl <train_navigate args ...>
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hopfield_nav import train_navigate  # noqa: E402
from hopfield_nav.training import refresh  # noqa: E402
from hopfield_nav.world.arena_stream import (content_digest, specs_hash,  # noqa: E402
                                             world_arenas, world_envs)


def main() -> None:
    out, args = sys.argv[1], sys.argv[2:]
    original = refresh.Refresher.maybe_refresh

    # Patched on the base class, so a StreamRefresher's `super().maybe_refresh`
    # goes through it too. The preflight's draw-only refresher has no worlds and
    # is skipped.
    def logged(self, tick):
        traits = original(self, tick)
        if self.worlds is not None:
            envs, _ = world_envs(self.worlds)
            with open(out, "a") as f:
                f.write(json.dumps({"update": int(tick), "traits": list(traits),
                                    "hash": specs_hash(world_arenas(self.worlds)),
                                    "content": content_digest(envs)}) + "\n")
        return traits

    refresh.Refresher.maybe_refresh = logged
    sys.argv = ["train_navigate.py", *args]
    train_navigate.main()


if __name__ == "__main__":
    main()
