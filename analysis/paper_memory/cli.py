"""The ``pm`` command (runbook §11).

    scripts/pm <group> ...          # or: python -m analysis.paper_memory.cli <group> ...

Each command group belongs to one module, which builds its own subcommands in
a function ``register(subparsers)``. This file only routes, so builders working
in parallel never edit it: a module that exists is loaded, and a group whose
module is not built yet says so instead of failing at import.

A group's handler is whatever its ``register`` sets with
``parser.set_defaults(func=...)``; it takes the parsed arguments and returns an
exit code (``None`` counts as 0).
"""
from __future__ import annotations

import argparse
import importlib
import importlib.util
import sys

# group -> (module under analysis.paper_memory, build id that owns it)
GROUPS: dict[str, tuple[str, str]] = {
    "stream": ("stream", "B2"),
    "testset": ("testsets", "B3"),
    "contract": ("contract", "B4"),
    "validate": ("store", "B5"),
    "index": ("store", "B5"),
    "score": ("score", "B5"),
    "plan": ("launcher", "B7"),
    "launch": ("launcher", "B7"),
    "worker": ("launcher", "B7"),
    "status": ("watchdog", "B8"),
    "ledger": ("watchdog", "B8"),
    "xi": ("xi_tables", "B18"),
    "results-sync": ("results_sync", "B20"),
    "grid": ("grid_tables", "B23"),
}

PKG = "analysis.paper_memory"


def _module(name: str):
    if importlib.util.find_spec(f"{PKG}.{name}") is None:
        return None
    return importlib.import_module(f"{PKG}.{name}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="pm", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="group", metavar="<group>")
    registered: set[str] = set()
    for group, (mod_name, build) in GROUPS.items():
        mod = _module(mod_name)
        if mod is None:
            p = sub.add_parser(group, help=f"(not built yet: {build}, {mod_name}.py)")
            p.set_defaults(func=lambda args, b=build, m=mod_name: _not_built(b, m))
            continue
        if mod_name in registered:
            continue
        mod.register(sub)
        registered.add(mod_name)
    return parser


def _not_built(build: str, mod_name: str) -> int:
    print(f"pm: this group belongs to build {build} "
          f"(analysis/paper_memory/{mod_name}.py), which does not exist yet",
          file=sys.stderr)
    return 2


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "func", None):
        parser.print_help()
        return 2
    rc = args.func(args)
    return 0 if rc is None else int(rc)


if __name__ == "__main__":
    sys.exit(main())
