"""The contract: every setting the comparison depends on, frozen (runbook §3.4).

    scripts/pm contract check                # verify contract_v1.json, the store's copy, the registry
    scripts/pm contract install              # copy them into the store's contract/ directory
    scripts/pm contract register --stream 42 # add a stream's minted test and tuning sets
    scripts/pm contract reinstall --reason TEXT [--apply]
                                             # install a changed contract over the store's

The frozen values live in ``contract/contract_v1.json``, beside this file and in
git. ``CONTRACT_V1_SHA256`` below is the sha256 of that file's bytes, so an edit
to the file without a matching edit here fails every check. Changing either is
Jack's decision and makes a new version. ``install`` never overwrites a
different installed copy; ``reinstall`` (``store.reinstall_contract``, a dry
run unless ``--apply``) moves it into ``contract/retired/<old sha>_<UTC>/``,
installs the tree's, re-stamps each run whose config still passes, lists the
runs that need a rerun under the new contract, validates every ended run it
checked again (writing the verdict), and then rebuilds the index. Stop every
worker first: ``--apply`` refuses while a run is running or the launcher's
queue holds a claimed run.

Every training and protocol entry point calls
``check(kind, arm, config, run_model)`` at start and refuses to run on a
mismatch; ``ContractError`` lists every mismatch,
not only the first.

Kinds and what ``check`` reads
------------------------------
Arms are ``noxi`` and ``xi`` (every alternative), ``xi-aided`` and
``grid-aided`` (the in-context agent's aided arm and its labelled fallback),
and ``grid`` (B23, wave 2: the grid code the encoder reads in place of xi,
for the in-weights, meta-learned and in-context agents, the last by DAgger
only); Agent-HaSH has ``noxi`` only.

Trainer kinds (``iw-pretrain``, ``iw-transplant``, ``meta-train``,
``ictx-train``, ``ictx-ppo-train``, ``ictx-ppo-tune``, ``ictx-decode-pretrain``,
``ictx-aided-train``) take a TrainConfig, as the dataclass or as the mapping
``asdict`` makes. ``iw-transplant`` (Agent-HaSH's controller in the in-weights
layout, no training) has no learner, and is read below with the differences
its entry's ``about`` lists: its source checkpoint by path and sha256 in place
of the arena source and the budget. A kind with ``arms`` takes only those
arms: the in-context agent's xi-aided arm trains only as
``ictx-decode-pretrain`` (B15's decode pretraining: its recipe, its seed and
the streams it keeps clear of, no budget) and ``ictx-aided-train`` (the
lifetimes, which name the pretraining's file by path and sha256 under the
kind's ``pretraining`` entry), and the PPO arm (``ictx-ppo-train`` and its
tuning runs, ``ictx-ppo-tune``) takes noxi and xi only. Every one is checked
against the environment, reward-input, input, arm, memory, auxiliary-loss,
input-dropout, oracle, policy-head and network groups, the kind's own entries
(``lifetime_order`` for the in-context kinds; for the PPO arm its schedule,
trial cap, rows, gate, early stop and advantage normalisation), the arena
source (``arena_stream``, ``place_region`` and the other generator flags;
arena_stream must be the store's stream file for the config seed) and the
budget (``ckpt_step_targets`` and ``stop_at_last_step_target``).
Where the arm feeds
xi, or the memory is
Agent-HaSH's, the encoder must be E4 by path and by the file's sha256. Where
the kind's learner is not PPO (cloning, DAgger) the head's initial spread and
the label speed are checked too; where its ``returns`` flag is set
(``iw-pretrain``, ``ictx-ppo-train``, ``ictx-ppo-tune``) the PPO-return
group is. A frozen value ``{"pattern": "..."}`` accepts a string the regular
expression matches whole (the PPO arm's canonical schedule). The kind's
model must be ``run_model``, the model the run id names. The store ties the
rest of the run id (seed, stream, protocol seed, arena count, schedule, grid
point) to the config (``store._id_problems``).

Protocol kinds (``agenthash-protocol``, ``iw-protocol``, ``meta-protocol``,
``ictx-protocol``) take the protocol run's config, a mapping with these keys:

    goal_radius        1.0
    sampled            True
    store_cap          200    steps, store-allowed episode (k10pass: every trial)
    eval_cap           100    steps, per-update and block-end evaluation
    blockend_episodes  20
    ends_on_arrival    True
    start_cells        "testsets.start_cell"
    n_arenas           10 or 30, and at most the test set's n
    schedule           10, 50, 100 or 200 (episodes per arena); "k10pass" for ictx
    stream             the stream whose test set is used (= the training seed)
    testset_hash       a sha256 listed in the registry for that stream
    testset_file       the set file the run reads: the registered file, hashing
                       to testset_hash, listed the same in git's registry copy
                       and in B3's sha256.json
    final              True for a test set, False for a tuning set
    train_config       the TrainConfig of the model under test
    train_kind         iw, meta and ictx: the training kind that made the model
                       (ictx: "ictx-train", "ictx-ppo-train", "ictx-ppo-tune"
                       or "ictx-aided-train"); train_config must pass that
                       kind's whole check, and a tuning kind's model (its
                       ``tuning`` flag, ictx-ppo-tune) reads a tuning set only
    learner            "cloning" or "ppo" (iw and meta); "ppo" adds the
                       PPO-return group, checked on train_config
    learner_config.label_mode
                       absent (oracle), or a mode the kind lists in
                       labels.test_time.modes: iw-protocol takes after_find
                       and self_imitation, meta-protocol after_find; a
                       cloning learner only (B25, ``_check_label_mode``)
    oracle_store_at_goal, lock_store_after_goal   True (agenthash-protocol only)
    trials_per_new_arena 10, pass_over_earlier, carry_state,
    blockend_from_state_copies True                (schedule "k10pass" only)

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

Trained-region sets (B24, plan §5 S5) register the same way, as kind
``test_same`` (``test_same_p<seed>_n30.json``). They are test sets
(``FINAL_SET_KINDS``): v1's test rules for protocol seeds and arena count
apply, and only a final run reads one. contract_v1.json is unchanged, so
its sha256 is too; the code reads the new kind with v1's test values.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import re
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import paths

CONTRACT_V1_SHA256 = "a34e981f289eba757ff6a51841f9aefc943ab5cb460851ca0dd3e0f620359dd6"

VERSION = 1
HERE = Path(__file__).resolve().parent / "contract"
CONTRACT_PATH = HERE / "contract_v1.json"
CONTRACT_NAME = "contract_v1.json"
HASH_NAME = "contract_v1.sha256"

ARMS = ("noxi", "xi", "xi-aided", "grid-aided", "grid")
# Set kinds. ``test_same`` (B24) is a trained-region test set (plan §5 S5):
# arenas at training's own placements, 80 cells apart, with the walls and
# goals of the held-out test set of the same protocol seed. It is a test set
# (FINAL_SET_KINDS): only a run registered as final reads it, and it follows
# the test sets' protocol seeds and arena count. A protocol run reads it only
# under a run id that ends in its suffix (RUN_ID_SET_SUFFIXES, ``--same``),
# so no trained-region run shares an id with a held-out one.
SET_KINDS = ("test", "tune", "test_same")
FINAL_SET_KINDS = ("test", "test_same")
RUN_ID_SET_SUFFIXES = {"same": "test_same"}
# contract_v1.json's test_data.tune_protocol_seed_min (D9), for code that
# names a protocol seed's set without reading the file; a test pins the two
# equal.
TUNE_SEED_MIN = 9001
_FILE_RE = re.compile(r"^(?P<kind>test_same|test|tune)_p(?P<seed>\d+)_n(?P<n>\d+)\.json$")

# B25: the in-weights cloning learner's label modes at test (plan 2.3 and 7
# decision 3). oracle is the default, the rule every run before B25 used, and
# a config records learner_config.label_mode only for another mode.
# contract_v1.json's labels.test_time lists the modes each protocol kind
# allows; a test pins the two equal. LABEL_MODE_TOKENS is the run-id token a
# mode adds after the method token (T2-iw-er-af-pre-xi-s42, T2-iw-er-sil-...).
LABEL_MODES = ("oracle", "after_find", "self_imitation")
LABEL_MODE_TOKENS = {"af": "after_find", "sil": "self_imitation"}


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
    note: str | None = None         # said instead of "key = actual, contract says ..."

    def __str__(self) -> str:
        if self.note is not None:
            return f"{self.group}: {self.note}"
        if self.actual is _MISSING:
            return f"{self.group}: {self.key} is missing (contract: {self.expected!r})"
        return (f"{self.group}: {self.key} = {self.actual!r}, "
                f"contract says {self.expected!r}")


class _Missing:
    def __repr__(self) -> str:
        return "<missing>"


_MISSING = _Missing()


def split_label_mode(token: str) -> tuple[str, str]:
    """A method token's method and label mode (B25): ``er-af`` is ("er",
    "after_find"), ``er-sil`` ("er", "self_imitation"), and a token without a
    mode token at its end is itself and "oracle" (``er``, ``ppo-naive``)."""
    head, sep, last = str(token).rpartition("-")
    if sep and head and last in LABEL_MODE_TOKENS:
        return head, LABEL_MODE_TOKENS[last]
    return str(token), "oracle"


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
        return [f"registry entry {name!r}: not a test_p<seed>_n<n>.json, "
                "test_same_p<seed>_n<n>.json or tune_p<seed>_n<n>.json name"]
    problems = []
    if (m["kind"], int(m["seed"]), int(m["n"])) != (
            e.get("kind"), e.get("protocol_seed"), e.get("n")):
        problems.append(f"registry entry {name}: kind/protocol_seed/n "
                        f"{e.get('kind')}/{e.get('protocol_seed')}/{e.get('n')} "
                        "disagree with the file name")
    seed, n = int(m["seed"]), int(m["n"])
    # A trained-region set follows the test sets' seeds and arena count.
    if m["kind"] in FINAL_SET_KINDS:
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
        problems += _set_file_problems(e)
    return problems


def sha_list(stream: int) -> dict:
    """B3's {file name: sha256} beside a stream's sets; {} if there is none."""
    p = paths.testsets_dir(int(stream)) / load()["test_data"]["sha_list"]
    return dict(json.loads(p.read_text())) if p.exists() else {}


def _set_file_problems(e: Mapping) -> list[str]:
    """A registered set's file must exist, hash to its entry, and be listed
    with the same sha256 in B3's sha256.json beside it."""
    stream, name = int(e["stream"]), str(e["file"])
    f = paths.testsets_dir(stream) / name
    out = []
    if not f.exists():
        out.append(f"registered test set {f} does not exist")
    else:
        got = file_sha256(f)
        if got != e.get("sha256"):
            out.append(f"{f} has sha256 {got}, registered as {e.get('sha256')}")
    listed = sha_list(stream).get(name)
    if listed != e.get("sha256"):
        out.append(f"{f.parent / load()['test_data']['sha_list']} lists {name} as "
                   f"{listed}, registered as {e.get('sha256')}")
    return out


def register_testsets(stream: int, files: list[Path] | None = None) -> list[dict]:
    """Add a stream's minted test and tuning sets to both registry copies.

    ``files`` defaults to every test_p*_n*.json, test_same_p*_n*.json and
    tune_p*_n*.json in ``paths.testsets_dir(stream)``. An entry already registered must hash the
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
    block down. A dotted name (``hopfield.alpha``) names one block's field."""
    if "." in name:
        block, leaf = name.split(".", 1)
        sub = cfg.get(block)
        return [(name, sub[leaf])] if isinstance(sub, Mapping) and leaf in sub else []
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


class _OneOf(tuple):
    def __repr__(self) -> str:
        return f"one of {list(self)!r}"


class _Pattern(str):
    def __repr__(self) -> str:
        return f"a string matching {str(self)!r}"


def _frozen(want: Any) -> Any:
    """A contract value, with {"one_of": [...]} read as the set of values it
    allows and {"pattern": "..."} as the strings the regular expression
    matches whole."""
    if isinstance(want, Mapping) and set(want) == {"one_of"}:
        return _OneOf(want["one_of"])
    if isinstance(want, Mapping) and set(want) == {"pattern"}:
        return _Pattern(want["pattern"])
    return want


def _matches(want: Any, got: Any) -> bool:
    if isinstance(want, _OneOf):
        return any(_same(w, got) for w in want)
    if isinstance(want, _Pattern):
        return isinstance(got, str) and re.fullmatch(want, got) is not None
    return _same(want, got)


def _check_fields(group: str, frozen: Mapping, cfg: Mapping,
                  skip: frozenset | set = frozenset()) -> list[Mismatch]:
    out = []
    for name, want in frozen.items():
        if name in skip:
            continue
        want = _frozen(want)
        hits = _lookup(cfg, name)
        if not hits:
            out.append(Mismatch(group, name, want, _MISSING))
        for path, got in hits:
            if not _matches(want, got):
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
    out = [] if hits else [Mismatch("budget", key, want, _MISSING)]
    for path, got in hits:
        raw = got.split(",") if isinstance(got, str) else got
        try:
            steps = sorted(_steps(x) for x in raw)
        except (TypeError, ValueError):
            out.append(Mismatch("budget", path, want, got))
            continue
        if steps != want:
            out.append(Mismatch("budget", path, want, got))
    return out + _check_fields("budget", budget["config"], cfg)


def stream_path(seed: Any, arenas: Mapping | None = None) -> Path:
    """The store's arena stream file for a training seed, the one
    ``pm stream export --seed`` writes (B2): the contract's stream_file under
    the store root."""
    arenas = arenas if arenas is not None else load()["environment"]["arenas"]
    return paths.root() / arenas["stream_file"].format(seed=seed)


def _check_arenas(arenas: Mapping, cfg: Mapping) -> list[Mismatch]:
    """A training's arena source: the store's stream file for its own seed
    (B2), compared as a resolved path, and the generator flags."""
    key = arenas["stream_key"]
    seed = cfg.get("seed")
    want_path = stream_path(seed, arenas)
    want = f"{want_path}, from `pm stream export --seed {seed}`"
    hits = _lookup(cfg, key)
    out = [] if hits else [Mismatch("arena source", key, want, _MISSING)]
    for path, got in hits:
        if not (isinstance(got, (str, Path)) and str(got).strip()
                and Path(got).resolve() == want_path.resolve()):
            out.append(Mismatch("arena source", path, want, got))
    return out + _check_fields("arena source", arenas["generator"], cfg)


def _check_xi_scaled(inp: Mapping, spec: Mapping, arm: str, cfg: Mapping) -> list[Mismatch]:
    """An arm that leaves xi open (grid-aided) must still scale xi to unit
    variance if it feeds it. Arms that fix xi check the scale in their own group."""
    xi, unit = inp["xi_key"], inp["xi_unit_var_key"]
    if xi in spec["config"] or not any(v is True for _, v in _lookup(cfg, xi)):
        return []
    return _check_fields(f"inputs ({arm} arm feeds xi)", {unit: True}, cfg)


_SHA_CACHE: dict[tuple, str] = {}


def _cached_sha256(path: str) -> str | None:
    """A file's sha256, cached on (path, size, mtime); None if it is not a file."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    key = (os.path.abspath(path), st.st_size, st.st_mtime_ns)
    if key not in _SHA_CACHE:
        _SHA_CACHE[key] = file_sha256(Path(path))
    return _SHA_CACHE[key]


def _check_encoder(enc: Mapping, cfg: Mapping, why: str) -> list[Mismatch]:
    """The encoder whose code is xi (or Agent-HaSH's memory key): E4, by path
    and by the file's sha256, at its own gain."""
    group = f"xi encoder ({why})"
    key, suffix = enc["config_key"], enc["path_suffix"]
    want = f".../{suffix}"
    hits = _lookup(cfg, key)
    out = [] if hits else [Mismatch(group, key, want, _MISSING)]
    for path, got in hits:
        if not (isinstance(got, str) and (got == suffix or got.endswith("/" + suffix))):
            out.append(Mismatch(group, path, want, got))
            continue
        sha = _cached_sha256(got)
        if sha != enc["sha256"]:
            out.append(Mismatch(group, path, enc["sha256"], sha, note=(
                f"{path} = {got!r} is not a readable file" if sha is None else
                f"{path} = {got!r} has sha256 {sha}, E4's is {enc['sha256']}")))
    return out + _check_fields(group, {enc["gain_key"]: enc["gain"]}, cfg)


def _check_labels(labels: Mapping, cfg: Mapping) -> list[Mismatch]:
    """The cloning labels' speed, once a config field carries it (B9)."""
    key = labels["config_key"]
    if not _lookup(cfg, key):
        return []
    return _check_fields("labels", {key: labels["speed_frac"]}, cfg)


def _learner_groups(c: Mapping, learner: str | None, cfg: Mapping) -> list[Mismatch]:
    """The head's initial spread and the label speed, frozen for a learner
    that is not ppo (cloning, DAgger). None (a transplant, which learns
    nothing) checks neither."""
    if learner in (None, "ppo"):
        return []
    return (_check_fields("policy_init", c["policy_init"]["config"], cfg)
            + _check_labels(c["labels"], cfg))


def _check_source(src: Mapping, cfg: Mapping, kind: str) -> list[Mismatch]:
    """A transplant's source checkpoint: the pinned file, by resolved path and
    by the file's sha256, and its seed, which must be the config's (the run
    id's): a transplant from seed 42 cannot run under seed 43's id."""
    group = f"source checkpoint ({kind})"
    key, want = src["config_key"], src["path"]
    hits = _lookup(cfg, key)
    out = [] if hits else [Mismatch(group, key, want, _MISSING)]
    seed = cfg.get("seed", _MISSING)
    if not _same(src["seed"], seed):
        out.append(Mismatch(group, "seed", src["seed"], seed, note=(
            f"seed = {seed!r}, but the pinned source is seed {src['seed']}'s "
            "checkpoint")))
    for path, got in hits:
        if not (isinstance(got, (str, Path)) and str(got).strip()
                and Path(got).resolve() == Path(want).resolve()):
            out.append(Mismatch(group, path, want, got))
            continue
        sha = _cached_sha256(str(got))
        if sha != src["sha256"]:
            out.append(Mismatch(group, path, src["sha256"], sha, note=(
                f"{path} = {got!r} is not a readable file" if sha is None else
                f"{path} = {got!r} has sha256 {sha}, the pinned source's is "
                f"{src['sha256']}")))
    return out


def _model_groups(c: Mapping, model: str, arm: str, cfg: Mapping, *,
                  returns: bool, learner: str | None) -> list[Mismatch]:
    """The groups every config of ``model`` meets, read from a TrainConfig.

    ``learner`` is how the model was trained (cloning, dagger or ppo; None for
    a transplant): the head's initial spread and the label speed are frozen
    only where it is cloning or dagger (``_learner_groups``). ``returns`` adds
    the PPO-return group.
    """
    cfg = _with_defaults(cfg)
    inp, spec = c["inputs"], c["arms"][arm]
    allows = set(spec["allows"])
    net = c["models"][model]["network"]
    mem = c["models"][model]["memory"]
    out = _check_fields("environment", c["environment"]["config"], cfg)
    out += _check_fields("reward_inputs", c["reward_inputs"]["config"], cfg)
    out += _check_fields("inputs", inp["all_models"], cfg)
    out += _check_fields(f"inputs ({arm} arm)", spec["config"], cfg)
    out += _check_xi_scaled(inp, spec, arm, cfg)
    out += _check_fields("forbidden inputs", inp["forbidden"], cfg, skip=allows)
    out += _check_fields(f"memory readout ({model})", inp["memory"][mem], cfg)
    out += _check_fields("aux_losses", c["aux_losses"]["config"], cfg, skip=allows)
    out += _check_fields("input_dropouts", c["input_dropouts"]["config"], cfg)
    out += _check_fields("oracles", c["oracles"]["config"], cfg)
    out += _check_fields("policy_head", c["policy_head"]["config"], cfg)
    out += _check_fields(f"network ({net})", c["networks"][net], cfg)
    xi = inp["xi_key"]
    if spec["config"].get(xi) is True or any(v is True for _, v in _lookup(cfg, xi)):
        out += _check_encoder(c["xi_encoder"], cfg, f"{arm} arm")
    elif mem == "agenthash":
        out += _check_encoder(c["xi_encoder"], cfg, "Agent-HaSH's memory")
    out += _learner_groups(c, learner, cfg)
    if returns:
        out += _check_fields("ppo_returns", c["ppo_returns"]["config"], cfg)
    return out


def seeds_of(kind: str) -> list[int] | None:
    """The training seeds a kind trains at (its ``seeds``: the PPO arm's
    tuning seed for ictx-ppo-tune, its final seeds for ictx-ppo-train), or
    None for a kind that names none. The store ties a run id's seed to
    them (``store._kind_id_problems``)."""
    seeds = load()["kinds"].get(kind, {}).get("seeds")
    return None if seeds is None else list(seeds)


def _check_seeds(spec: Mapping, cfg: Mapping, kind: str) -> list[Mismatch]:
    """A kind with ``seeds`` trains only at those seeds."""
    seed = cfg.get("seed", _MISSING)
    if any(_same(s, seed) for s in spec["seeds"]):
        return []
    return [Mismatch(f"kind ({kind})", "seed", _OneOf(spec["seeds"]), seed, note=(
        f"seed = {seed!r}, but {kind} trains at seed(s) {spec['seeds']} only"))]


def _check_serves(spec: Mapping, cfg: Mapping, kind: str) -> list[Mismatch]:
    """A pretraining shared by several seeds' trainings: its own seed is the
    kind's ``seed``, and it keeps clear of the other served seeds' streams,
    naming exactly their store stream files under ``exclude_streams_key``."""
    group = f"kind ({kind})"
    out = []
    seed = cfg.get("seed", _MISSING)
    if not _same(spec["seed"], seed):
        out.append(Mismatch(group, "seed", spec["seed"], seed, note=(
            f"seed = {seed!r}, but the pretraining that serves seeds "
            f"{spec['serves_seeds']} runs at seed {spec['seed']}")))
    key = spec["exclude_streams_key"]
    want = sorted(str(stream_path(s)) for s in spec["serves_seeds"] if s != spec["seed"])
    hits = _lookup(cfg, key)
    if not hits:
        out.append(Mismatch(group, key, want, _MISSING))
    for path, got in hits:
        ok = (isinstance(got, (list, tuple)) and len(got) == len(want)
              and all(isinstance(x, (str, Path)) and str(x).strip() for x in got)
              and sorted(str(Path(x).resolve()) for x in got)
              == sorted(str(Path(w).resolve()) for w in want))
        if not ok:
            out.append(Mismatch(group, path, want, got, note=(
                f"{path} = {got!r}; it must name exactly the store's stream files of "
                f"the other seeds this pretraining serves ({want})")))
    return out


def _check_pretraining(pre: Mapping, cfg: Mapping, kind: str,
                       kept: Mapping[str, str] | None = None) -> list[Mismatch]:
    """A training forked from a pretraining names its file (``config_key``,
    an absolute path to ``file``) and that file's sha256 (``sha256_key``);
    the file must have it. The store ties the file to the pretraining's own
    record (``store._decode_parent_problems``). ``kept`` maps a file the
    pretraining has since retired (its path, symlinks resolved) to where it
    is kept now (``store._kept_files``, for a superseded run): that file is
    read instead."""
    group = f"pretraining ({kind})"
    key, skey, name = pre["config_key"], pre["sha256_key"], pre["file"]
    want = f"the absolute path of a {pre['kind']} training's {name}"
    hits = _lookup(cfg, key) or [(key, _MISSING)]
    shas = _lookup(cfg, skey) or [(skey, _MISSING)]
    out = []
    for path, got in hits:
        if not (isinstance(got, str) and os.path.isabs(got)
                and os.path.basename(got) == name):
            out.append(Mismatch(group, path, want, got))
            continue
        where = (kept or {}).get(os.path.realpath(got), got)
        sha = _cached_sha256(where)
        at = "" if where == got else f" (retired, kept at {where})"
        for spath, recorded in shas:
            if not (isinstance(recorded, str) and len(recorded) == 64):
                out.append(Mismatch(group, spath, f"the sha256 of {got}", recorded))
            elif sha != recorded:
                out.append(Mismatch(group, spath, recorded, sha, note=(
                    f"{path} = {got!r}{at} is not a readable file" if sha is None else
                    f"{path} = {got!r}{at} has sha256 {sha}, not {recorded}, which "
                    f"{spath} names")))
    return out


def _training_mismatches(c: Mapping, kind: str, arm: str, cfg: Mapping,
                         kept: Mapping[str, str] | None = None) -> list[Mismatch]:
    spec = c["kinds"][kind]
    out = []
    if "arms" in spec and arm not in spec["arms"]:
        out.append(Mismatch(f"kind ({kind})", "arm", spec["arms"], arm, note=(
            f"arm {arm!r} does not train as {kind}, whose arms are {spec['arms']}")))
    out += _model_groups(c, spec["model"], arm, cfg, returns=bool(spec["returns"]),
                         learner=spec["learner"])
    full = _with_defaults(cfg)
    out += _check_fields(f"kind ({kind})", spec.get("config", {}), full)
    if "source" in spec:
        # A transplant trains nothing: its source, not an arena source or a
        # budget; the kind's own entries hold its empty step targets.
        return out + _check_source(spec["source"], full, kind)
    if "seeds" in spec:
        out += _check_seeds(spec, full, kind)
    if "serves_seeds" in spec:
        out += _check_serves(spec, full, kind)
    if "pretraining" in spec:
        out += _check_pretraining(spec["pretraining"], full, kind, kept)
    out += _check_arenas(c["environment"]["arenas"], full)
    if spec.get("budget", True) is not False:
        out += _check_budget(c["budget"], full)
    return out


def _check_keys(group: str, frozen: Mapping, cfg: Mapping) -> list[Mismatch]:
    """Keys of a protocol run's config, read at its top level."""
    out = []
    for name, want in frozen.items():
        if name == "about":
            continue
        got = cfg.get(name, _MISSING)
        if got is _MISSING or not _same(want, got):
            out.append(Mismatch(group, name, want, got))
    return out


def _check_testset_file(td: Mapping, entry: Mapping, sha: str,
                        cfg: Mapping) -> list[Mismatch]:
    """The file a protocol run reads: the registered file for its sha256, in
    git's registry copy as in the store's, and in B3's sha256.json."""
    key = td["file_key"]
    want = paths.testsets_dir(int(entry["stream"])) / entry["file"]
    got = cfg.get(key, _MISSING)
    out = []
    if not isinstance(got, (str, Path)) or Path(got).resolve() != want.resolve():
        out.append(Mismatch("test_data", key, str(want), got))
    elif (h := _cached_sha256(str(got))) != sha:
        out.append(Mismatch("test_data", key, sha, h, note=(
            f"{key} {got} has sha256 {h}, the run names {sha}")))
    repo = {e.get("sha256"): e for e in load_registry(repo_registry_path())
            .get("entries", [])}
    if repo.get(sha) != entry:
        out.append(Mismatch("test_data", "testset_hash", sha, sha, note=(
            f"git's registry {repo_registry_path()} does not hold the store's "
            f"entry for {sha} ({entry['file']})")))
    out += [Mismatch("test_data", "testset_hash", sha, sha, note=p)
            for p in _set_file_problems(entry)]
    return out


def _check_label_mode(c: Mapping, kind: str, learner: Any, cfg: Mapping) -> list[Mismatch]:
    """B25: an in-weights or meta protocol run's label mode,
    ``learner_config.label_mode``. Absent is oracle, which every config
    planned before B25 is. When present it must be a mode other than the
    default that ``labels.test_time.modes`` lists for ``kind``, and the
    learner must be cloning (PPO takes no labels)."""
    tt = c["labels"]["test_time"]
    key, default = tt["config_key"], tt["default"]
    lc = cfg.get("learner_config")
    if not isinstance(lc, Mapping) or key not in lc:
        return []
    got = lc[key]
    group, path = "labels (test time)", f"learner_config.{key}"
    allowed = [m for m in tt["modes"].get(kind, [default]) if m != default]
    if learner != "cloning":
        return [Mismatch(group, path, "absent", got, note=(
            f"{path} = {got!r}, but the learner is {learner!r}; only a cloning learner "
            "takes a label mode"))]
    if got not in allowed:
        return [Mismatch(group, path, _OneOf(allowed), got, note=(
            f"{path} = {got!r}; {kind} takes "
            + (f"one of {allowed!r}, " if allowed else "no mode but the default, ")
            + f"and the default {default!r} is recorded by leaving the key out"))]
    return []


def _check_protocol(c: Mapping, kind: str, model: str, arm: str,
                    cfg: Mapping, kept: Mapping[str, str] | None = None) -> list[Mismatch]:
    ev = c["evaluation"]
    out = _check_keys("evaluation", ev["protocol"], cfg)
    if model == "agenthash":
        out += _check_keys("evaluation (agenthash)", ev["agenthash"], cfg)
    n = cfg.get("n_arenas", _MISSING)
    n_ok = isinstance(n, int) and not isinstance(n, bool)
    if not n_ok or n not in ev["arena_counts"]:
        out.append(Mismatch("evaluation", "n_arenas", ev["arena_counts"], n))
    schedules = list(ev["schedules"]) + (list(ev["ictx_schedules"])
                                         if model == "ictx" else [])
    sch = cfg.get("schedule", _MISSING)
    if not any(_same(s, sch) for s in schedules):
        out.append(Mismatch("evaluation", "schedule", schedules, sch))
    if model == "ictx" and _same("k10pass", sch):
        out += _check_keys("evaluation (k10pass)", ev["k10pass"], cfg)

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
        want_final = entry["kind"] in FINAL_SET_KINDS
        if final is _MISSING or not _same(want_final, final):
            out.append(Mismatch("test_data", "final", want_final, final))
        if n_ok and n > entry["n"]:
            out.append(Mismatch("test_data", "n_arenas",
                                f"at most {entry['n']} ({entry['file']})", n))
        out += _check_testset_file(c["test_data"], entry, sha, cfg)

    learner = cfg.get("learner")
    if model in ("iw", "meta") and learner not in ("cloning", "ppo"):
        out.append(Mismatch("protocol", "learner", ["cloning", "ppo"],
                            cfg.get("learner", _MISSING)))
    if model in ("iw", "meta"):
        out += _check_label_mode(c, kind, learner, cfg)
    # The model under test: Agent-HaSH's own run is checked by the model
    # groups; every other model's training config passes its training kind's
    # whole check, so a model trained outside the contract cannot be tested.
    train_kinds = c["kinds"][kind]["train_kinds"]
    tk = cfg.get("train_kind", _MISSING)
    if train_kinds and tk not in train_kinds:
        out.append(Mismatch("protocol", "train_kind", train_kinds, tk))
    tc = cfg.get("train_config", _MISSING)
    if tc is _MISSING:
        out.append(Mismatch("protocol", "train_config",
                            "the TrainConfig of the model under test", _MISSING))
        return out
    tc = _as_mapping(tc)
    if not train_kinds:
        out += _model_groups(c, model, arm, tc, returns=(learner == "ppo"),
                             learner=c["models"][model]["trained_by"])
    elif tk in train_kinds:
        out += _training_mismatches(c, tk, arm, tc, kept)
        tspec = c["kinds"][tk]
        if tspec.get("tuning") and entry is not None and (
                entry["kind"] in FINAL_SET_KINDS
                or not _same(False, cfg.get("final", _MISSING))):
            out.append(Mismatch("protocol", "testset_hash", "a tuning set", sha, note=(
                f"train_kind {tk} is a tuning run, so its protocol runs read a tuning "
                f"set with final False, not the {entry['kind']} set {entry['file']} "
                f"with final {cfg.get('final', _MISSING)!r}")))
        if learner == "ppo" and not tspec["returns"]:
            out += _check_fields("ppo_returns", c["ppo_returns"]["config"],
                                 _with_defaults(tc))
        if tspec["learner"] is None:
            # A transplant learned nothing, so the test-time learner's own
            # groups are read here.
            out += _learner_groups(c, learner, _with_defaults(tc))
    return out


def model_mismatches(model: str, arm: str, config: Any) -> list[Mismatch]:
    """Every way a training config of ``model`` breaks the groups its model
    meets whatever its kind, as a protocol run of a kind with no train_kinds
    (Agent-HaSH's) checks its train_config: the learner is the model's
    ``trained_by``, and no PPO-return group."""
    c = load()
    if arm not in c["models"][model]["arms"]:
        return [Mismatch("arms", "arm", c["models"][model]["arms"], arm)]
    return _model_groups(c, model, arm, _as_mapping(config), returns=False,
                         learner=c["models"][model].get("trained_by"))


def mismatches(kind: str, arm: str, config: Any, *,
               kept: Mapping[str, str] | None = None) -> list[Mismatch]:
    """Every way ``config`` breaks the contract for ``kind`` and ``arm``.
    ``kept``: see ``_check_pretraining``."""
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
        return _training_mismatches(c, kind, arm, cfg, kept)
    return _check_protocol(c, kind, model, arm, cfg, kept)


def check(kind: str, arm: str, config: Any, run_model: str, *,
          kept: Mapping[str, str] | None = None) -> str:
    """Raise ContractError listing every mismatch; return the contract's sha256.

    ``run_model`` is the model the run id names (``store.model_family``: the
    first token of its model part). It is required and must be the kind's
    model, so an ictx kind cannot check a run whose id names iw.

    Also refuses if the store's installed copy exists and differs from the
    frozen file. A store without one is reported by ``verify`` and
    ``store.validate``, not here, so a trainer's unit tests need no store.
    ``kept``: the store's map of retired files to where they are kept, for
    a superseded run (``_check_pretraining``).
    """
    sha = sha256()
    inst = installed_path()
    problems = _installed_problems() if inst.exists() else []
    kinds = load()["kinds"]
    if kind in kinds and kinds[kind]["model"] != run_model:
        problems.append(f"kind {kind} is a {kinds[kind]['model']} kind, but the "
                        f"run id names model {run_model}")
    problems += [str(m) for m in mismatches(kind, arm, config, kept=kept)]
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


def _cmd_reinstall(args) -> int:
    from . import store

    try:
        rep = store.reinstall_contract(args.reason, apply=args.apply)
    except (store.StoreError, ContractError) as exc:
        print(f"pm contract reinstall: {exc}", file=sys.stderr)
        return 1
    print("pm contract reinstall: " + ("applied" if rep["apply"] else
                                       "dry run, nothing written (--apply writes)"))
    print(f"installed contract {rep['installed_sha256']}, the tree's {rep['new_sha256']}")
    for src, dst in rep["moves"]:
        print(f"move     {src} -> {dst}")
    if rep["install"]:
        print(f"install  {CONTRACT_PATH} -> {installed_path()}")
    for r in rep["restamped"]:
        how = ("its config under its kind" if r["check"] == "kind" else
               "its config against its model's groups")
        print(f"re-stamp {r['run_id']} ({r['status']}, kind {r['kind']}, {how}): "
              f"{r['from']} -> {rep['new_sha256']}")
    for r in rep["unchecked"]:
        print(f"unchecked {r['run_id']} ({r['status']}, kind None): re-stamped "
              f"{r['from']} -> {rep['new_sha256']} without a config check, since the "
              "contract pins nothing of a run with no kind")
    for r in rep["reruns"]:
        more = f" (and {len(r['problems']) - 1} more)" if len(r["problems"]) > 1 else ""
        print(f"rerun    {r['run_id']} ({r['status']}, kind {r['kind']}, under "
              f"{r['from']}): {r['problems'][0]}{more}")
    for r in rep["running"]:
        print(f"running  {r['run_id']}: left alone; --apply refuses while a run is running")
    for q in rep.get("queue_claimed", []):
        print(f"claimed  {q}: a worker's claim in the launcher's queue; --apply refuses "
              "until every worker has stopped")
    for w in rep.get("workers_fresh", []):
        print(f"worker   {w['job']}: its heartbeat is {w['age_s']} s old (state "
              f"{w['state']}); --apply refuses until every worker has stopped")
    for r in rep["skipped"]:
        print(f"skipped  {r['run_id']}: {r['why']}")
    for r in rep["unreadable"]:
        print(f"unreadable {r['run_id']}: {r['why']}")
    print(f"{rep['current']} run(s) already under {rep['new_sha256']}; "
          f"{len(rep['restamped'])} re-stamped, {len(rep['unchecked'])} re-stamped "
          f"unchecked, {len(rep['reruns'])} need a rerun under the new contract")
    for v in rep["validated"]:
        more = f" (and {len(v['problems']) - 1} more)" if len(v["problems"]) > 1 else ""
        print(f"validate {v['run_id']}: "
              + ("valid" if v["valid"] else f"INVALID: {v['problems'][0]}{more}")
              + ("" if v["written"] else "; the manifest changed meanwhile, so the "
                 "verdict was not written"))
    if rep["apply"]:
        bad = sum(not v["valid"] for v in rep["validated"])
        print(f"validate {len(rep['validated'])} ended run(s) validated again, {bad} invalid")
    else:
        print("validate every ended run re-stamped or listed for a rerun, by --apply")
    print(f"index    rebuilt {rep['index']}" if rep["index"] else
          "index    rebuilt by --apply, after the verdicts")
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
    ri = sub.add_parser("reinstall", help="install the tree's contract over another one: "
                        "move the old copy aside, re-stamp the runs it still covers, "
                        "validate them again, rebuild the index (a dry run unless "
                        "--apply). Stop every worker first")
    ri.add_argument("--reason", required=True)
    ri.add_argument("--apply", action="store_true", help="write; without it, only print "
                    "the moves, the re-stamps and the reruns. Stop every worker first: "
                    "--apply refuses while a run is running or the launcher's queue "
                    "holds a claimed run, and a protocol driver's start takes no claim "
                    "it would see")
    ri.set_defaults(func=_cmd_reinstall)
