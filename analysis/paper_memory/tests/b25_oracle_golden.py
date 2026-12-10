"""Digests of oracle-mode in-weights protocol runs on the CPU (B25).

B25 added label modes to the in-weights cloning learner and kept the
default, oracle, bit-identical. This script runs every cloning grid
configuration of B11's tests (``GRID_ARGS``) and both PPO learners through
``protocol.run_protocol`` on the fake 8 x 8 arenas with B11's small agent
(3 arenas, 4 store-allowed episodes each), and gives the sha256 of every
record array, of the final weights, of the learner lines and of the final
fingerprint. It imports nothing B25 added, so it runs on the commit before
B25 as on B25's own: run it twice with PYTHONPATH naming each code tree and
compare the two files, or compare one run with the committed golden
(``data/b25_oracle_golden.json``, which ``test_b25_label_modes`` reads).

    PYTHONPATH=<code tree> python <this file> --out digests.json

A CPU run repeats only on hosts with the same CPU capability (B11's
``cpu_record``), so the output records the host's.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys

#: The runs: (name, run-id token, driver args).
PPO_RUNS = (("ppo-naive", "ppo-naive", []),
            ("ppo-ewc", "ppo-ewc", ["--method-args", "lam=100"]))
N_ARENAS = 3
SCHEDULE = 4


def _sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def runs() -> list[tuple[str, str, list]]:
    from analysis.paper_memory.tests.test_b11_inweights_adapter import GRID_ARGS, TOKENS

    out = [(key, TOKENS[key], ["--grid-config", GRID_ARGS[key]]) for key in sorted(GRID_ARGS)]
    return out + [tuple(r) for r in PPO_RUNS]


def digest_one(token: str, args: list) -> dict:
    """One run's digests (B11's small model, seed 0, protocol seed 0)."""
    import numpy as np
    import torch

    from analysis.paper_memory import inweights_adapter as IW
    from analysis.paper_memory import protocol as P
    from analysis.paper_memory.tests.test_b11_inweights_adapter import (
        adapter_for, arenas_for, small_model, spec_for)

    model = small_model()
    spec = spec_for(token, args=args, n_arenas=N_ARENAS)
    ad = adapter_for(model, spec)
    rec = P.run_protocol(ad, arenas_for(model.cfg, N_ARENAS), schedule=SCHEDULE,
                         keys=P.Keys(42, 0))
    arrays = {f"{name}.{k}": _sha(np.ascontiguousarray(v).tobytes()) + f":{v.dtype}:{v.shape}"
              for name in ("per_update", "blockend") for k, v in sorted(rec[name].items())}
    weights = hashlib.sha256()
    for k, v in sorted(ad.policy.state_dict().items()):
        weights.update(k.encode())
        weights.update(v.detach().contiguous().cpu().numpy().tobytes())
    lines = _sha("\n".join(json.dumps(r, sort_keys=True) for r in ad.log).encode())
    return {"arrays": arrays, "weights": weights.hexdigest(), "learner_lines": lines,
            "n_lines": len(ad.log), "fingerprint": ad.fingerprint(),
            "env_steps": int(rec["env_steps"]), "n_stored": int(rec["n_stored"]),
            "spec": _sha(json.dumps(spec, sort_keys=True, default=str).encode()),
            "torch_threads": torch.get_num_threads(), "adapter_version": IW.ADAPTER_VERSION}


def digests() -> dict:
    import torch

    from analysis.paper_memory.inweights_adapter import CPU_THREADS, cpu_record

    threads = torch.get_num_threads()
    torch.set_num_threads(CPU_THREADS)
    try:
        out = {name: digest_one(token, args) for name, token, args in runs()}
    finally:
        torch.set_num_threads(threads)
    return {"cpu": cpu_record(), "torch": torch.__version__, "numpy": __import__(
        "numpy").__version__, "n_arenas": N_ARENAS, "schedule": SCHEDULE, "runs": out}


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    d = digests()
    with open(a.out, "w") as f:
        json.dump(d, f, indent=1, sort_keys=True)
        f.write("\n")
    print(f"wrote {a.out}: {len(d['runs'])} runs, cpu {d['cpu']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
