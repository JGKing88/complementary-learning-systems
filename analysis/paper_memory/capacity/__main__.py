"""``python -m analysis.paper_memory.capacity <cmd> ...`` (B19).

    arenas --stream 42 43     mint the lattice and crowd sets; no scaffold
    run --stream 42 43        build the scaffold, check parity, write every curve
    parity --stream 42        build the scaffold and check parity only
    table --stream 42         print the result files

``run`` writes no curve unless the parity record passes for the running
commit and device (``run.check_parity``; the gate is in ``run.run_curve``, so
it holds however the curves are run): ``HebbianKV`` with xi keys reproduces
Agent-HaSH's ``Hopfield`` exactly (every difference finite and 0), the hetero
path agrees within its stated tolerance, and the grid key is the code the
encoder reads.
"""
from __future__ import annotations

import argparse
import sys
import time

from . import arenas as A
from . import run as R
from .keys import KEYS


def _streams(args):
    return [int(s) for s in args.stream]


def cmd_arenas(args) -> int:
    for s in _streams(args):
        A.mint_all(s)
    return 0


def _context(args):
    return R.build_context(_streams(args), args.device, log=_log)


def _log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def cmd_parity(args) -> int:
    ctxs = _context(args)
    bad = 0
    for s, ctx in ctxs.items():
        rep = R.run_parity(ctx, s, log=_log)
        bad += bool(rep["failures"])
    return 1 if bad else 0


def cmd_run(args) -> int:
    ctxs = _context(args)
    for s, ctx in ctxs.items():
        t0 = time.time()
        try:
            R.run_all(ctx, s, families=args.families, keys=args.keys,
                      n_values=args.N, lifetimes=args.lifetimes,
                      max_lifetimes=args.max_lifetimes, se_target=args.se_target,
                      reads=args.reads, log=_log)
        except R.ParityError as e:
            _log(f"s{s}: no curve is written: {e}")
            return 1
        _log(f"s{s}: every curve in {time.time() - t0:.0f} s")
    return 0


def cmd_table(args) -> int:
    for s in _streams(args):
        print(f"stream {s}: {A.stream_dir(s)}")
        R.table(s)
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m analysis.paper_memory.capacity",
                                description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, fn, help_ in (("arenas", cmd_arenas, "mint the lattice and crowd sets"),
                            ("run", cmd_run, "parity check, then every curve"),
                            ("parity", cmd_parity, "the parity check alone"),
                            ("table", cmd_table, "print the result files")):
        q = sub.add_parser(name, help=help_)
        q.add_argument("--stream", nargs="+", required=True)
        q.set_defaults(func=fn)
        if name in ("run", "parity"):
            q.add_argument("--device", default="cuda")
        if name == "run":
            q.add_argument("--families", nargs="+", default=list(R.FAMILIES),
                           choices=list(R.FAMILIES))
            q.add_argument("--keys", nargs="+", default=list(KEYS), choices=list(KEYS))
            q.add_argument("--N", type=int, nargs="+", default=None,
                           help="only these N (default: every N that fits)")
            q.add_argument("--lifetimes", type=int, default=R.LIFETIMES)
            q.add_argument("--max-lifetimes", type=int, default=R.MAX_LIFETIMES)
            q.add_argument("--se-target", type=float, default=R.SE_TARGET)
            q.add_argument("--reads", type=int, default=R.READS_PER_ARENA)
    args = p.parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
