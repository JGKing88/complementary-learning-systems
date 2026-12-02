"""The contract: every setting the comparison depends on, frozen (runbook §3.4).

    scripts/pm contract check                # verify contract_v1.json, the store's copy, the registry
    scripts/pm contract install              # copy them into the store's contract/ directory
    scripts/pm contract register --stream 42 # add a stream's minted test and tuning sets

The frozen values live in ``contract/contract_v1.json``, beside this file and in
git. ``CONTRACT_V1_SHA256`` below is the sha256 of that file's bytes, so an edit
to the file without a matching edit here fails every check. Changing either is
Jack's decision and makes a new version.

Every training and protocol entry point calls ``check(kind, arm, config)`` at
start and refuses to run on a mismatch; ``ContractError`` lists every mismatch,
not only the first.

Kinds and what ``check`` reads
------------------------------
Trainer kinds (``iw-pretrain``, ``meta-train``, ``ictx-train``,
``ictx-ppo-train``) take a TrainConfig, as the dataclass or as the mapping
``asdict`` makes. They are checked against the environment, reward-input and
input groups, and the budget's ``ckpt_step_targets``; kinds whose
``returns`` flag is set in the contract (``iw-pretrain``, ``ictx-ppo-train``)
also against the PPO-return group.

Protocol kinds (``agenthash-protocol``, ``iw-protocol``, ``meta-protocol``,
``ictx-protocol``) take the protocol run's config, a mapping with these keys:

    goal_radius        1.0
    sampled            True
    store_cap          200    steps, store-allowed episode
    eval_cap           100    steps, per-update and block-end evaluation
    blockend_episodes  20
    ends_on_arrival    True
    start_cells        "testsets.start_cell"
    n_arenas           10 or 30, and at most the test set's n
    schedule           10, 50, 100 or 200 (episodes per arena); "k10pass" for ictx
    stream             the stream whose test set is used (= the training seed)
    testset_hash       a sha256 listed in the registry for that stream
    final              True for a test set, False for a tuning set
    train_config       the TrainConfig of the model under test; checked against
                       the environment, reward-input and input groups
    learner            "cloning" or "ppo" (iw and meta); "ppo" adds the
                       PPO-return group, checked on train_config
    oracle_store_at_goal, lock_store_after_goal   True (agenthash-protocol only)

Test-set hashes
---------------
Test and tuning sets are minted after v1 is frozen, so their hashes cannot be
in it. v1 names a registry file instead (``test_data.registry``), kept in two
copies: the store's (``paths.contract_dir()``) and git's, beside
contract_v1.json. ``register_testsets(stream)`` hashes a stream's minted files
and adds entries to both; it never changes or drops an entry. ``pm contract
check`` requires the two copies to be equal and every listed file to hash to
its entry, so a set minted after the code snapshot was taken, or edited after
it was registered, stops every run that names it.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import re
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import paths

CONTRACT_V1_SHA256 = "0177069240eaf3cbd61752dfeef025ff21e504a66ce8e7ac88f7c9bb14f977a0"

VERSION = 1
HERE = Path(__file__).resolve().parent / "contract"
CONTRACT_PATH = HERE / "contract_v1.json"
CONTRACT_NAME = "contract_v1.json"
HASH_NAME = "contract_v1.sha256"

ARMS = ("noxi", "xi")
_FILE_RE = re.compile(r"^(?P<kind>test|tune)_p(?P<seed>\d+)_n(?P<n>\d+)\.json$")


class ContractError(Exception):
    """A config, or the contract's own files, disagree with the contract."""

    def __init__(self, problems: list[str], what: str = "contract check failed"):
        self.problems = list(problems)
        lines = "\n".join(f"  - {p}" for p in self.problems)
        super().__init__(f"{what} ({len(self.problems)} problem"
                         f"{'' if len(self.problems) == 1 else 's'}):\n{lines}")


@dataclass(frozen=True)
class Mismatch:
    group: str
    key: str
    expected: Any
    actual: Any

    def __str__(self) -> str:
        if self.actual is _MISSING:
            return f"{self.group}: {self.key} is missing (contract: {self.expected!r})"
        return (f"{self.group}: {self.key} = {self.actual!r}, "
                f"contract says {self.expected!r}")


class _Missing:
    def __repr__(self) -> str:
        return "<missing>"


_MISSING = _Missing()


# ---------------------------------------------------------------------------
# The contract's own files
# ---------------------------------------------------------------------------

def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sha256() -> str:
    """The contract's hash, after checking that the file in the tree has it."""
    got = file_sha256(CONTRACT_PATH)
    if got != CONTRACT_V1_SHA256:
        raise ContractError([f"{CONTRACT_PATH} has sha256 {got}, but contract.py "
                             f"freezes {CONTRACT_V1_SHA256}"])
    return CONTRACT_V1_SHA256


def load() -> dict:
    """The frozen contract, refused if the file's hash is not the frozen one."""
    sha256()
    return json.loads(CONTRACT_PATH.read_text())


def installed_path() -> Path:
    return paths.contract_dir() / CONTRACT_NAME


def registry_path() -> Path:
    """The store's copy of the test-set registry."""
    return paths.contract_dir() / load()["test_data"]["registry"]


def repo_registry_path() -> Path:
    """Git's copy of the test-set registry, beside contract_v1.json."""
    return HERE / load()["test_data"]["registry"]


def _installed_problems() -> list[str]:
    inst = installed_path()
    if not inst.exists():
        return [f"{inst} does not exist (run `pm contract install`)"]
    problems = []
    got = file_sha256(inst)
    if got != CONTRACT_V1_SHA256:
        problems.append(f"the store's copy {inst} has sha256 {got}, contract.py "
                        f"freezes {CONTRACT_V1_SHA256}")
    if got != file_sha256(CONTRACT_PATH):
        problems.append(f"the store's copy {inst} differs from {CONTRACT_PATH}")
    hfile = inst.parent / HASH_NAME
    if not hfile.exists() or hfile.read_text().split()[:1] != [CONTRACT_V1_SHA256]:
        problems.append(f"{hfile} does not hold {CONTRACT_V1_SHA256}")
    return problems


def verify() -> list[str]:
    """Every problem with the contract's files and the registry; [] if none.

    The tree's contract_v1.json against CONTRACT_V1_SHA256, the store's
    installed copy and hash file against both, then the test-set registry.
    """
    got = file_sha256(CONTRACT_PATH)
    if got != CONTRACT_V1_SHA256:
        # Nothing below can be trusted without the frozen file.
        return [f"{CONTRACT_PATH} has sha256 {got}, but contract.py freezes "
                f"{CONTRACT_V1_SHA256}: the contract was edited"]
    return _installed_problems() + registry_problems()


def install() -> list[Path]:
    """Copy the contract, its hash and the registry into the store.

    Safe to run twice. Refuses to overwrite a different contract_v1.json in
    the store, since that would replace a frozen version.
    """
    from .store import atomic_write_bytes

    sha256()
    written = []
    inst = installed_path()
    data = CONTRACT_PATH.read_bytes()
    if inst.exists():
        if inst.read_bytes() != data:
            raise ContractError([f"{inst} exists and differs from {CONTRACT_PATH}; "
                                 "a frozen version is never overwritten"])
    else:
        atomic_write_bytes(inst, data)
        written.append(inst)
    hfile = inst.parent / HASH_NAME
    if not hfile.exists() or hfile.read_text().split()[:1] != [CONTRACT_V1_SHA256]:
        atomic_write_bytes(hfile, f"{CONTRACT_V1_SHA256}  {CONTRACT_NAME}\n".encode())
        written.append(hfile)
    reg = registry_path()
    if not reg.exists():
        atomic_write_bytes(reg, repo_registry_path().read_bytes())
        written.append(reg)
    return written


# ---------------------------------------------------------------------------
# The test-set registry
# ---------------------------------------------------------------------------

def load_registry(path: Path | None = None) -> dict:
    p = registry_path() if path is None else Path(path)
    if not p.exists():
        return {"version": VERSION, "entries": []}
    return json.loads(p.read_text())


def _entry_key(e: Mapping) -> tuple:
    return (int(e["stream"]), str(e["kind"]), int(e["protocol_seed"]), int(e["n"]))


def _dump_registry(reg: dict) -> bytes:
    reg = {"version": VERSION,
           "entries": sorted(reg["entries"], key=_entry_key)}
    return (json.dumps(reg, indent=2, sort_keys=True) + "\n").encode()


def _entry_problems(e: Mapping, td: Mapping) -> list[str]:
    name = e.get("file", "?")
    m = _FILE_RE.match(str(name))
    if m is None:
        return [f"registry entry {name!r}: not a test_p<seed>_n<n>.json or "
                "tune_p<seed>_n<n>.json name"]
    problems = []
    if (m["kind"], int(m["seed"]), int(m["n"])) != (
            e.get("kind"), e.get("protocol_seed"), e.get("n")):
        problems.append(f"registry entry {name}: kind/protocol_seed/n "
                        f"{e.get('kind')}/{e.get('protocol_seed')}/{e.get('n')} "
                        "disagree with the file name")
    seed, n = int(m["seed"]), int(m["n"])
    if m["kind"] == "test":
        if seed not in td["test_protocol_seeds"]:
            problems.append(f"registry entry {name}: test protocol seed {seed} is "
                            f"not one of {td['test_protocol_seeds']}")
        if n != td["test_n"]:
            problems.append(f"registry entry {name}: a test set has n {td['test_n']}")
    else:
        if seed < td["tune_protocol_seed_min"]:
            problems.append(f"registry entry {name}: tuning protocol seeds start "
                            f"at {td['tune_protocol_seed_min']}")
        if n != td["tune_n"]:
            problems.append(f"registry entry {name}: a tuning set has n {td['tune_n']}")
    if not re.fullmatch(r"[0-9a-f]{64}", str(e.get("sha256", ""))):
        problems.append(f"registry entry {name}: sha256 {e.get('sha256')!r} is not "
                        "a sha256 hex digest")
    return problems


def registry_problems() -> list[str]:
    """Problems with the registry: copies differ, an entry is malformed, a file
    is missing or no longer hashes to its entry."""
    td = load()["test_data"]
    store_p, repo_p = registry_path(), repo_registry_path()
    if not store_p.exists():
        return [f"{store_p} does not exist (run `pm contract install`)"]
    problems = []
    store_reg = load_registry(store_p)
    repo_reg = load_registry(repo_p)
    if _dump_registry(store_reg) != _dump_registry(repo_reg):
        problems.append(f"the store's registry {store_p} differs from git's {repo_p}: "
                        "commit the registry that `pm contract register` wrote, and "
                        "launch from a snapshot taken after that commit")
    seen: set[tuple] = set()
    shas: set[str] = set()
    for e in store_reg.get("entries", []):
        problems += _entry_problems(e, td)
        try:
            key = _entry_key(e)
        except (KeyError, TypeError, ValueError):
            problems.append(f"registry entry {e!r} lacks stream/kind/protocol_seed/n")
            continue
        if key in seen:
            problems.append(f"registry lists {key} twice")
        if e.get("sha256") in shas:
            # A run names its set by hash, so two sets must never share one.
            problems.append(f"registry lists sha256 {e.get('sha256')} twice")
        seen.add(key)
        shas.add(e.get("sha256"))
        f = paths.testsets_dir(int(e["stream"])) / str(e["file"])
        if not f.exists():
            problems.append(f"registered test set {f} does not exist")
        elif file_sha256(f) != e.get("sha256"):
            problems.append(f"{f} has sha256 {file_sha256(f)}, registered as "
                            f"{e.get('sha256')}")
    return problems


def register_testsets(stream: int, files: list[Path] | None = None) -> list[dict]:
    """Add a stream's minted test and tuning sets to both registry copies.

    ``files`` defaults to every test_p*_n*.json and tune_p*_n*.json in
    ``paths.testsets_dir(stream)``. An entry already registered must hash the
    same; nothing is changed or removed. Returns the new entries. Run it from a
    git worktree and commit the registry beside contract_v1.json.
    """
    from .store import atomic_write_bytes

    td = load()["test_data"]
    d = paths.testsets_dir(stream)
    if files is None:
        files = sorted(p for p in d.glob("*.json") if _FILE_RE.match(p.name))
    store_reg = load_registry(registry_path())
    repo_reg = load_registry(repo_registry_path())
    if _dump_registry(store_reg) != _dump_registry(repo_reg):
        raise ContractError([f"the store's registry {registry_path()} differs from "
                             f"git's {repo_registry_path()}; reconcile them before "
                             "registering more sets"])
    by_key = {_entry_key(e): e for e in store_reg["entries"]}
    shas = {e["sha256"]: e["file"] for e in store_reg["entries"]}
    new, problems = [], []
    for f in files:
        f = Path(f)
        if f.parent.resolve() != d.resolve():
            problems.append(f"{f} is not in {d}")
            continue
        m = _FILE_RE.match(f.name)
        if m is None:
            problems.append(f"{f.name} is not a test or tuning set name")
            continue
        entry = {"stream": int(stream), "kind": m["kind"],
                 "protocol_seed": int(m["seed"]), "n": int(m["n"]),
                 "file": f.name, "sha256": file_sha256(f)}
        problems += _entry_problems(entry, td)
        old = by_key.get(_entry_key(entry))
        if old is not None:
            if old != entry:
                problems.append(f"{f} is registered with sha256 {old['sha256']} and "
                                f"now hashes to {entry['sha256']}; a registered set "
                                "never changes")
            continue
        if entry["sha256"] in shas:
            problems.append(f"{f} has the same sha256 as {shas[entry['sha256']]}; a run "
                            "names its set by hash, so two sets cannot share one")
            continue
        shas[entry["sha256"]] = f.name
        new.append(entry)
    if problems:
        raise ContractError(problems, "test-set registration refused")
    if new:
        store_reg["entries"] = store_reg["entries"] + new
        data = _dump_registry(store_reg)
        atomic_write_bytes(registry_path(), data)
        atomic_write_bytes(repo_registry_path(), data)
    return new


def testset_entry(sha: str) -> dict | None:
    """The registry entry with this sha256, or None."""
    for e in load_registry().get("entries", []):
        if e.get("sha256") == sha:
            return e
    return None


# ---------------------------------------------------------------------------
# check(kind, arm, config)
# ---------------------------------------------------------------------------

def _as_mapping(config: Any) -> Mapping:
    if dataclasses.is_dataclass(config) and not isinstance(config, type):
        return dataclasses.asdict(config)
    if isinstance(config, Mapping):
        return config
    raise TypeError(f"a config is a mapping or a dataclass, not {type(config).__name__}")


def _with_defaults(cfg: Mapping) -> dict:
    """``cfg`` over TrainConfig's defaults, block by block, as cfg_from_checkpoint
    reads an older checkpoint. A field TrainConfig does not have stays absent."""
    from hopfield_nav.config import TrainConfig

    out = dataclasses.asdict(TrainConfig())
    for k, v in cfg.items():
        if isinstance(out.get(k), dict) and isinstance(v, Mapping):
            out[k] = {**out[k], **v}
        else:
            out[k] = v
    return out


def _lookup(cfg: Mapping, name: str) -> list[tuple[str, Any]]:
    """Every (dotted path, value) for field ``name`` at the top level and one
    block down."""
    found = []
    if name in cfg and not isinstance(cfg[name], Mapping):
        found.append((name, cfg[name]))
    for block, sub in cfg.items():
        if isinstance(sub, Mapping) and name in sub:
            found.append((f"{block}.{name}", sub[name]))
    return found


def _same(expected: Any, actual: Any) -> bool:
    if isinstance(expected, bool) or isinstance(actual, bool):
        return type(expected) is type(actual) and expected == actual
    if isinstance(expected, (list, tuple)):
        return (isinstance(actual, (list, tuple)) and len(actual) == len(expected)
                and all(_same(a, b) for a, b in zip(expected, actual)))
    if expected is None or actual is None:
        return expected is actual
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        return expected == actual
    return type(expected) is type(actual) and expected == actual


def _check_fields(group: str, frozen: Mapping, cfg: Mapping) -> list[Mismatch]:
    out = []
    for name, want in frozen.items():
        hits = _lookup(cfg, name)
        if not hits:
            out.append(Mismatch(group, name, want, _MISSING))
        for path, got in hits:
            if not _same(want, got):
                out.append(Mismatch(group, path, want, got))
    return out


def _steps(v: Any) -> int:
    """An environment-step count from 16000000, 16e6, '16M' or '16000k'."""
    if isinstance(v, bool):
        raise ValueError(v)
    if isinstance(v, (int, float)):
        if float(v) != int(v):
            raise ValueError(v)
        return int(v)
    s = str(v).strip().upper()
    mult = {"K": 10**3, "M": 10**6, "G": 10**9}.get(s[-1:], 1)
    num = s[:-1] if mult != 1 else s
    f = float(num) * mult
    if f != int(f):
        raise ValueError(v)
    return int(f)


def _check_budget(budget: Mapping, cfg: Mapping) -> list[Mismatch]:
    key, want = budget["config_key"], list(budget["step_targets"])
    hits = _lookup(cfg, key)
    if not hits:
        return [Mismatch("budget", key, want, _MISSING)]
    out = []
    for path, got in hits:
        raw = got.split(",") if isinstance(got, str) else got
        try:
            steps = sorted(_steps(x) for x in raw)
        except (TypeError, ValueError):
            out.append(Mismatch("budget", path, want, got))
            continue
        if steps != want:
            out.append(Mismatch("budget", path, want, got))
    return out


def _model_groups(c: Mapping, model: str, arm: str, cfg: Mapping,
                  returns: bool) -> list[Mismatch]:
    """The groups every config of ``model`` meets, read from a TrainConfig."""
    cfg = _with_defaults(cfg)
    inp = c["inputs"]
    out = _check_fields("environment", c["environment"]["config"], cfg)
    out += _check_fields("reward_inputs", c["reward_inputs"]["config"], cfg)
    out += _check_fields("inputs", inp["all_models"], cfg)
    out += _check_fields(f"inputs ({arm} arm)", inp["arms"][arm], cfg)
    out += _check_fields("forbidden inputs", inp["forbidden"], cfg)
    mem = c["models"][model]["memory"]
    out += _check_fields(f"memory readout ({model})", inp["memory"][mem], cfg)
    if returns:
        out += _check_fields("ppo_returns", c["ppo_returns"]["config"], cfg)
    return out


def _check_protocol(c: Mapping, model: str, arm: str, cfg: Mapping) -> list[Mismatch]:
    ev = c["evaluation"]
    out = []
    for name, want in ev["protocol"].items():
        got = cfg.get(name, _MISSING)
        if got is _MISSING or not _same(want, got):
            out.append(Mismatch("evaluation", name, want, got))
    if model == "agenthash":
        for name, want in ev["agenthash"].items():
            got = cfg.get(name, _MISSING)
            if got is _MISSING or not _same(want, got):
                out.append(Mismatch("evaluation (agenthash)", name, want, got))
    n = cfg.get("n_arenas", _MISSING)
    n_ok = isinstance(n, int) and not isinstance(n, bool)
    if not n_ok or n not in ev["arena_counts"]:
        out.append(Mismatch("evaluation", "n_arenas", ev["arena_counts"], n))
    schedules = list(ev["schedules"]) + (list(ev["ictx_schedules"])
                                         if model == "ictx" else [])
    sch = cfg.get("schedule", _MISSING)
    if not any(_same(s, sch) for s in schedules):
        out.append(Mismatch("evaluation", "schedule", schedules, sch))

    # Test data: the set must be registered for this stream, and only a run
    # registered as final may read a test set.
    sha = cfg.get("testset_hash", _MISSING)
    entry = testset_entry(sha) if isinstance(sha, str) else None
    if entry is None:
        out.append(Mismatch("test_data", "testset_hash",
                            f"a sha256 in {registry_path()}", sha))
    else:
        stream = cfg.get("stream", _MISSING)
        if stream is _MISSING or isinstance(stream, bool) or stream != entry["stream"]:
            out.append(Mismatch("test_data", "stream", entry["stream"], stream))
        final = cfg.get("final", _MISSING)
        want_final = entry["kind"] == "test"
        if final is _MISSING or not _same(want_final, final):
            out.append(Mismatch("test_data", "final", want_final, final))
        if n_ok and n > entry["n"]:
            out.append(Mismatch("test_data", "n_arenas",
                                f"at most {entry['n']} ({entry['file']})", n))

    learner = cfg.get("learner")
    if model in ("iw", "meta") and learner not in ("cloning", "ppo"):
        out.append(Mismatch("protocol", "learner", ["cloning", "ppo"],
                            cfg.get("learner", _MISSING)))
    tc = cfg.get("train_config", _MISSING)
    if tc is _MISSING:
        out.append(Mismatch("protocol", "train_config",
                            "the TrainConfig of the model under test", _MISSING))
    else:
        out += _model_groups(c, model, arm, _as_mapping(tc),
                             returns=(learner == "ppo"))
    return out


def mismatches(kind: str, arm: str, config: Any) -> list[Mismatch]:
    """Every way ``config`` breaks the contract for ``kind`` and ``arm``."""
    c = load()
    if kind not in c["kinds"]:
        raise ContractError([f"unknown kind {kind!r}; the contract's kinds are "
                             f"{sorted(c['kinds'])}"])
    spec = c["kinds"][kind]
    model = spec["model"]
    if arm not in c["models"][model]["arms"]:
        raise ContractError([f"arm {arm!r} is not one of {model}'s arms "
                             f"{c['models'][model]['arms']}"])
    cfg = _as_mapping(config)
    if spec["stage"] == "train":
        out = _model_groups(c, model, arm, cfg, returns=bool(spec.get("returns")))
        out += _check_budget(c["budget"], _with_defaults(cfg))
        return out
    return _check_protocol(c, model, arm, cfg)


def check(kind: str, arm: str, config: Any) -> str:
    """Raise ContractError listing every mismatch; return the contract's sha256.

    Also refuses if the store's installed copy exists and differs from the
    frozen file. A store without one is reported by ``verify`` and
    ``store.validate``, not here, so a trainer's unit tests need no store.
    """
    sha = sha256()
    inst = installed_path()
    problems = _installed_problems() if inst.exists() else []
    problems += [str(m) for m in mismatches(kind, arm, config)]
    if problems:
        raise ContractError(problems, f"contract v{VERSION} check for {kind} "
                                      f"({arm}) failed")
    return sha


# ---------------------------------------------------------------------------
# pm contract ...
# ---------------------------------------------------------------------------

def _cmd_check(args) -> int:
    problems = verify()
    if problems:
        print(f"contract v{VERSION}: {len(problems)} problem(s)", file=sys.stderr)
        for p in problems:
            print(f"  - {p}", file=sys.stderr)
        return 1
    n = len(load_registry().get("entries", []))
    print(f"contract v{VERSION} OK  sha256 {CONTRACT_V1_SHA256}  "
          f"store copy {installed_path()}  registry {n} set(s)")
    return 0


def _cmd_install(args) -> int:
    try:
        written = install()
    except ContractError as exc:
        print(exc, file=sys.stderr)
        return 1
    for p in written:
        print(f"wrote {p}")
    return _cmd_check(args)


def _cmd_register(args) -> int:
    try:
        new = register_testsets(args.stream)
    except ContractError as exc:
        print(exc, file=sys.stderr)
        return 1
    for e in new:
        print(f"registered s{e['stream']} {e['file']}  {e['sha256']}")
    print(f"{len(new)} new set(s); commit {repo_registry_path()}")
    return 0


def register(subparsers) -> None:
    p = subparsers.add_parser("contract", help="verify or install the frozen contract")
    sub = p.add_subparsers(dest="contract_cmd", metavar="<cmd>", required=True)
    sub.add_parser("check", help="verify contract_v1.json, the store's copy and "
                   "the test-set registry").set_defaults(func=_cmd_check)
    sub.add_parser("install", help="copy the contract and registry into the "
                   "store").set_defaults(func=_cmd_install)
    r = sub.add_parser("register", help="add a stream's minted test and tuning "
                       "sets to the registry")
    r.add_argument("--stream", type=int, required=True)
    r.set_defaults(func=_cmd_register)
