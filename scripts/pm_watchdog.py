#!/usr/bin/env python3
"""The paper memory watchdog (B8, runbook §9): ``scripts/pm watchdog`` by another name.

    python scripts/pm_watchdog.py [--dry-run]       # one pass
    python scripts/pm_watchdog.py --loop            # a pass every 10 minutes
    python scripts/pm_watchdog.py --submit          # the watchdog's own job
    python scripts/pm_watchdog.py status            # as scripts/pm status
    python scripts/pm_watchdog.py ledger            # as scripts/pm ledger

Everything is in analysis/paper_memory/watchdog.py.
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analysis.paper_memory.watchdog import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
