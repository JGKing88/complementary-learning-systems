"""Equivalence of the in-context adapter with B13's training lifetimes (B14).

The acceptance test of runbook §3.3's in-context column: drive the adapter
through the same arenas, start cells and actions as a training lifetime
(``rollout/lifetime.run_lifetime``) and compare, step by step, what the
policy read and what it output.

``record_lifetime`` runs ``run_lifetime`` as ``train_navigate`` calls it and
records every forward pass of the policy (its input x, the state it read, the
movement distribution's parameters, the value and the next state), every
trial's start cells (from the collector's vec env) and the actions the
collector executed. ``replay`` drives a fresh ``InContextAdapter`` through
the protocol driver's own episode loop (``protocol._play``), one store-allowed
episode per trial, in the lifetime's order (``block_order``), from the
recorded start cells, with the adapter's sampler replaced by the recorded
actions. It records the same quantities and returns a ``Comparison``: per
quantity, the largest absolute difference and how many steps differ in any
bit, plus the trial-boundary checks (the previous reward, action and
displacement inputs zero at every trial's first step, the state read there
equal to the previous trial's final state, and the adapter's state after each
trial equal to the collector's ``h_final``).

With one row per lifetime (``batch_envs`` 1) on one device the comparison is
bitwise: the two paths compute the same float operations on the same values.
With the training batch of 8 rows, a row's forward pass runs inside a batch
of 8, and the batch's matrix products round differently from a batch of 1;
the comparison is then to float tolerance, and the differences are reported.

``eval_copy_check`` checks an evaluation episode from a copy of the state
against a collector rollout started from that state, and that the true state
is unchanged afterwards.

    python -m analysis.paper_memory.ictx_equivalence --checkpoint <navigate_*.pt> \\
        --stream 42 --protocol-seed 9001 --n-arenas 4 --out <json>

runs the comparison on a real checkpoint, on the GPU, with the scaffold field
(``xi_tables.load_field``) as the collector's vectorhash and the set's xi
tables (``xi_tables.load``) as the adapter's, both with batch 1 and with the
checkpoint's own batch.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import dataclasses
import json
import sys
import time
from typing import Any

import numpy as np
import torch

from . import protocol as P

OUT_FIELDS = ("theta", "kappa", "speed_mu", "speed_nu", "value")
PREV_CHANNELS = ("prev_reward", "prev_action", "prev_displacement")


# ---------------------------------------------------------------------------
# Recording a forward pass
# ---------------------------------------------------------------------------

def _outputs(out) -> dict:
    """The movement distribution's parameters and the value of one forward
    pass, per row: numpy arrays of shape (B,)."""
    move, _store, value, _h = out
    B = value.shape[0]
    d = {"value": value.reshape(B, -1)[:, 0].detach().cpu().numpy()}
    for k in ("theta", "kappa", "speed_mu", "speed_nu"):
        v = getattr(move, k, None)
        if v is not None:
            d[k] = v.reshape(B, -1)[:, 0].detach().cpu().numpy()
    if not hasattr(move, "theta"):
        d["mean"] = move.mean.reshape(B, -1).detach().cpu().numpy()
        d["std"] = move.stddev.reshape(B, -1).detach().cpu().numpy()
    return d


@dataclasses.dataclass
class Call:
    """One forward pass of the policy over B rows, on the CPU."""
    x: torch.Tensor                 # (B, D)
    h: torch.Tensor | None          # (L, B, H) or None
    out: dict                       # name -> (B,)
    h_next: torch.Tensor            # (L, B, H)


def _call(x, h, out) -> Call:
    return Call(x=x.detach().reshape(x.shape[0], -1).cpu().clone(),
                h=None if h is None else h.detach().cpu().clone(),
                out=_outputs(out), h_next=out[3].detach().cpu().clone())


@contextlib.contextmanager
def recording_steps(agent, calls: list):
    """Record every forward pass ``get_action_and_value`` makes (the step
    passes); a bare ``agent(...)`` call (the truncation bootstrap) is not a
    step and is not recorded."""
    orig_forward, orig_gaav = agent.forward, agent.get_action_and_value
    cap: dict = {"on": False}

    def forward(x, h=None, *a, **k):
        out = orig_forward(x, h, *a, **k)
        if cap["on"]:
            cap["last"] = (x, h, out)
        return out

    def gaav(x, h=None, *a, **k):
        cap["on"] = True
        try:
            res = orig_gaav(x, h, *a, **k)
        finally:
            cap["on"] = False
        calls.append(_call(*cap.pop("last")))
        return res

    agent.forward, agent.get_action_and_value = forward, gaav
    try:
        yield calls
    finally:
        del agent.forward
        del agent.get_action_and_value


# ---------------------------------------------------------------------------
# A training lifetime
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class Trial:
    env_index: int                  # index into the lifetime's envs
    starts: np.ndarray              # (B, 2) float64, the vec env's reset positions
    calls: list                     # the trial's step passes
    actions: np.ndarray             # (B, T, 2) float32, executed
    n_alive: np.ndarray             # (B,) real steps, the arrival step included
    reached: np.ndarray             # (B,) bool
    h_final: torch.Tensor           # (L, B, H)


@dataclasses.dataclass
class Lifetime:
    order: list
    trials: list
    B: int
    T: int


def record_lifetime(collector, agent, envs, offsets, *, n_envs: int, k: int,
                    epsilon: float = 0.0, teacher_beta: float | None = None,
                    teacher_noise_deg: float = 30.0) -> Lifetime:
    """``run_lifetime`` as ``train_navigate`` calls it for a lifetime stage
    with ``k`` (block order), recording every trial."""
    from hopfield_nav.rollout import collector as collector_mod
    from hopfield_nav.rollout import lifetime

    resets: list = []
    base = collector_mod.ContinuousVecEnv

    class RecordingVecEnv(base):
        def reset_all(self):
            super().reset_all()
            resets.append(self._pos_f.copy())

    calls: list = []
    bounds: list = []
    orig_collect = collector.collect_rollout

    def collect(*a, **kw):
        n0 = len(calls)
        r = orig_collect(*a, **kw)
        bounds.append((n0, len(calls)))
        return r

    collector_mod.ContinuousVecEnv = RecordingVecEnv
    collector.collect_rollout = collect
    try:
        with recording_steps(agent, calls):
            rollouts, order = lifetime.run_lifetime(
                collector, agent, envs, offsets, n_envs=n_envs, iters=None,
                epsilon=epsilon, teacher_beta=teacher_beta,
                teacher_noise_deg=teacher_noise_deg, k=k)
    finally:
        collector_mod.ContinuousVecEnv = base
        del collector.collect_rollout
    if len(resets) != len(order):
        raise RuntimeError(f"{len(resets)} vec env resets for {len(order)} trials")
    trials = []
    for j, r, start, (a, b) in zip(order, rollouts, resets, bounds):
        alive = r.alive_mask.detach().cpu().numpy() > 0
        n_alive = alive.sum(axis=1).astype(np.int64)
        reached = np.array([bool(r.goal_reached[i, n - 1]) if n > 0 else False
                            for i, n in enumerate(n_alive)])
        trials.append(Trial(env_index=int(j), starts=start, calls=calls[a:b],
                            actions=r.move_actions.detach().cpu().numpy().astype(np.float32),
                            n_alive=n_alive, reached=reached,
                            h_final=r.h_final.detach().cpu().clone()))
    return Lifetime(order=list(order), trials=trials, B=int(collector.B),
                    T=int(collector.T))


# ---------------------------------------------------------------------------
# The adapter through the driver
# ---------------------------------------------------------------------------

def replay(adapter, arenas, life: Lifetime, row: int, *, stream: int = 42,
           protocol_seed: int = 0) -> tuple[list, list, list]:
    """Drive ``adapter`` through ``life``'s trials for one row: per trial a
    store-allowed episode through ``protocol._play`` (cap = the collector's
    T) from the recorded start cell, the adapter's sampler replaced by the
    recorded actions. ``arenas[i]`` is the arena of the lifetime's env i.
    Returns per trial the adapter's step passes, the driver's result and the
    adapter's state after the trial."""
    queue: list = []
    calls: list = []

    def sample(move, obs):
        return np.stack([queue.pop(0) for _ in obs]).astype(np.float32)

    orig_forward = adapter._forward

    def forward(x, h):
        out = orig_forward(x, h)
        calls.append(_call(x, h, out))
        return out

    adapter._sample = sample
    adapter._forward = forward
    begun = 0
    out_calls, results, states = [], [], []
    try:
        for i, tr in enumerate(life.trials):
            j = tr.env_index
            while begun <= j:
                adapter.begin_block(begun, arenas[begun])
                begun += 1
            n = int(tr.n_alive[row])
            queue[:] = [tr.actions[row, t].copy() for t in range(n)]
            start = tuple(int(v) for v in np.rint(tr.starts[row]))
            if not np.array_equal(np.asarray(start, np.float64), tr.starts[row]):
                raise RuntimeError(f"trial {i}: start {tr.starts[row]} is not a cell")
            r = P.Row(arena=arenas[j], phase=P.PHASE_STORE, update=i + 1, episode=0,
                      start=start, key=(stream, protocol_seed, P.PHASE_STORE, i + 1,
                                        arenas[j].index, 0))
            n0 = len(calls)
            res = P._play(adapter, [r], life.T, P.STORE, batch=False)[0]
            out_calls.append(calls[n0:])
            results.append(res)
            states.append(adapter.state())
    finally:
        del adapter._sample
        del adapter._forward
    return out_calls, results, states


# ---------------------------------------------------------------------------
# Comparing
# ---------------------------------------------------------------------------

def _host(a) -> torch.Tensor:
    """``a`` as a CPU tensor: the collector records some tensors on the host
    and the adapter keeps its state on the model's device."""
    return a.detach().cpu() if torch.is_tensor(a) else torch.as_tensor(np.asarray(a))


def _maxdiff(a, b) -> float:
    a, b = _host(a).double(), _host(b).double()
    if a.shape != b.shape:
        return float("inf")
    return float((a - b).abs().max()) if a.numel() else 0.0


def _same_bits(a, b) -> bool:
    if a is None or b is None:
        return a is None and b is None
    a, b = _host(a), _host(b)
    return a.shape == b.shape and a.dtype == b.dtype and torch.equal(a, b)


def channel_slices(adapter) -> dict:
    out, at = {}, 0
    for s in adapter.specs:
        out[s.name] = slice(at, at + s.width)
        at += s.width
    return out


def compare(adapter, life: Lifetime, row: int, replayed) -> dict:
    """The comparison of one row of a recorded lifetime with its replay;
    see the module docstring. JSON-serialisable."""
    calls, results, states = replayed
    sl = channel_slices(adapter)
    maxd = {"x": 0.0, "h": 0.0, "h_next": 0.0, "h_final": 0.0,
            **{k: 0.0 for k in OUT_FIELDS}}
    differ = {k: 0 for k in maxd}
    steps = 0
    problems = []
    prev_final = None
    boundary_ok = 0
    for i, (tr, got, res, st) in enumerate(zip(life.trials, calls, results, states)):
        n = int(tr.n_alive[row])
        if len(got) != n:
            problems.append(f"trial {i}: {len(got)} adapter passes, {n} collector steps")
        if bool(res.reached) != bool(tr.reached[row]) or res.steps + int(res.reached) != n:
            problems.append(f"trial {i}: driver reached={res.reached} steps={res.steps}, "
                            f"collector reached={tr.reached[row]} alive={n}")
        for t, c in enumerate(got[:n]):
            ref = tr.calls[t]
            steps += 1
            pairs = {"x": (c.x[0], ref.x[row]),
                     "h": (None if c.h is None else c.h[:, 0],
                           None if ref.h is None else ref.h[:, row]),
                     "h_next": (c.h_next[:, 0], ref.h_next[:, row])}
            for k in OUT_FIELDS:
                if k in ref.out:
                    pairs[k] = (c.out[k][:1], ref.out[k][row:row + 1])
            for k, (a, b) in pairs.items():
                if a is None or b is None:
                    if (a is None) != (b is None):
                        problems.append(f"trial {i} step {t}: {k} None on one side only")
                        differ[k] += 1
                    continue
                if not _same_bits(a, b):
                    differ[k] += 1
                    maxd[k] = max(maxd[k], _maxdiff(a, b))
            if t == 0:
                # the trial boundary: zeroed previous inputs, the carried state
                ok = all(float(c.x[0, sl[ch]].abs().max()) == 0.0 for ch in PREV_CHANNELS
                         if ch in sl)
                want_h = prev_final
                carried = (c.h is None and want_h is None) or (
                    c.h is not None and want_h is not None and _same_bits(c.h[:, 0], want_h))
                if not ok:
                    problems.append(f"trial {i}: a previous-step input is not zero at "
                                    "its first step")
                if not carried:
                    problems.append(f"trial {i}: the first step did not read the previous "
                                    "trial's final state")
                boundary_ok += int(ok and carried)
        ref_final = tr.h_final[:, row]
        if st is None or not _same_bits(st[:, 0], ref_final):
            differ["h_final"] += 1
            maxd["h_final"] = max(maxd["h_final"],
                                  float("inf") if st is None else _maxdiff(st[:, 0], ref_final))
        prev_final = None if st is None else st[:, 0]
    return {"row": int(row), "trials": len(life.trials), "steps": steps,
            "trial_boundaries_ok": boundary_ok, "max_abs_diff": maxd,
            "steps_differing_in_any_bit": differ,
            "reached": int(sum(int(r.reached) for r in results)),
            "bitwise": all(v == 0 for v in differ.values()) and not problems,
            "problems": problems}


# ---------------------------------------------------------------------------
# An evaluation episode from a copy of the state
# ---------------------------------------------------------------------------

def eval_copy_check(adapter, collector, agent, arena, env, offset, start_rng_env=None
                    ) -> dict:
    """One collector rollout (one row, ends on goal, frozen after arrival)
    from ``h_rnn`` = a copy of the adapter's state, replayed as an
    evaluation episode through the driver: the step passes compared bit for
    bit, and the adapter's state and fingerprint unchanged afterwards."""
    if collector.B != 1:
        raise ValueError("the copy check runs one row")
    from hopfield_nav.rollout import collector as collector_mod

    before_state, before_fp = adapter.state(), adapter.fingerprint()
    resets: list = []
    base = collector_mod.ContinuousVecEnv

    class RecordingVecEnv(base):
        def reset_all(self):
            super().reset_all()
            resets.append(self._pos_f.copy())

    calls: list = []
    collector_mod.ContinuousVecEnv = RecordingVecEnv
    was = getattr(env, "goals_active", True)
    env.goals_active = True
    try:
        with recording_steps(agent, calls):
            r = collector.collect_rollout(
                env, agent, [None], allow_store=True,
                h_rnn=None if before_state is None else before_state.clone(),
                env_offset=offset, epsilon_now=0.0, goal_in_memory_init=False,
                ends_on_goal=True, task_mode=True, store_fired_init=None,
                freeze_done_state=True, teacher_beta=None)
    finally:
        collector_mod.ContinuousVecEnv = base
        env.goals_active = was
    alive = r.alive_mask.detach().cpu().numpy()[0] > 0
    n = int(alive.sum())
    tr = Trial(env_index=0, starts=resets[0], calls=calls, n_alive=np.array([n]),
               actions=r.move_actions.detach().cpu().numpy().astype(np.float32),
               reached=np.array([bool(r.goal_reached[0, n - 1])]),
               h_final=r.h_final.detach().cpu().clone())
    queue = [tr.actions[0, t].copy() for t in range(n)]
    got: list = []
    orig_forward = adapter._forward

    def forward(x, h):
        out = orig_forward(x, h)
        got.append(_call(x, h, out))
        return out

    adapter._sample = lambda move, obs: np.stack([queue.pop(0) for _ in obs])
    adapter._forward = forward
    try:
        start = tuple(int(v) for v in np.rint(tr.starts[0]))
        row = P.Row(arena=arena, phase=P.PHASE_UPDATE_EVAL, update=1, episode=0,
                    start=start, key=(42, 0, P.PHASE_UPDATE_EVAL, 1, arena.index, 0))
        res = P.evaluate(adapter, [row], collector.T, batched=False)[0]
    finally:
        del adapter._sample
        del adapter._forward
    differ = sum(int(not (_same_bits(c.x[0], ref.x[0]) and _same_bits(
        c.h_next[:, 0], ref.h_next[:, 0]))) for c, ref in zip(got, calls))
    after_state = adapter.state()
    return {"steps": n, "adapter_passes": len(got), "reached": bool(res.reached),
            "collector_reached": bool(tr.reached[0]),
            "steps_differing_in_any_bit": int(differ),
            "state_unchanged": _same_bits(before_state, after_state),
            "fingerprint_unchanged": adapter.fingerprint() == before_fp}


# ---------------------------------------------------------------------------
# A real checkpoint (GPU job)
# ---------------------------------------------------------------------------

class TableField:
    """The scaffold field, with the collector's xi lookup
    (``get_encoded_state``) answered from a set's xi tables; every other
    attribute is the field's.

    The xi tables are the field's lookup at every cell as B18 built them on
    its GPU. A field computed on another GPU can differ from them by a float
    ulp (job 31622740: up to 3.6e-12 on an RTX PRO 6000), and the collector
    would then read other xi values than the adapter, which reads the tables.
    Fed this, the collector reads the adapter's values, so the adapter's
    bitwise verdict does not depend on the GPU (round 2, S10); the
    field-vs-tables difference is reported on its own."""

    def __init__(self, field, tables, specs):
        self._field = field
        self._tables = tables
        self._arena_at = {(int(s.offset[0]), int(s.offset[1])): j
                          for j, s in enumerate(specs)}
        if len(self._arena_at) != len(specs):
            raise ValueError("two arenas share an offset")

    def __getattr__(self, name):
        if name.startswith("__") or name in ("_field", "_tables", "_arena_at"):
            raise AttributeError(name)
        return getattr(self._field, name)

    def get_encoded_state(self, positions, env_offset):
        from .xi_tables import xi_at

        j = self._arena_at[(int(env_offset[0]), int(env_offset[1]))]
        cells = np.asarray(positions).reshape(-1, 2)
        size = self._tables[j].shape[0]
        if not np.issubdtype(cells.dtype, np.integer) or (cells < 0).any() or (
                cells >= size).any():
            raise ValueError(f"arena {j}: positions {cells.tolist()} are not cells of a "
                             f"{size} x {size} arena")
        return xi_at(self._tables[j], cells)


def field_vs_tables(field, xi, specs, device) -> dict:
    """How the field's lookup differs from the xi tables at every cell."""
    from .xi_tables import arena_table

    n_diff = n_all = 0
    worst = 0.0
    for j, s in enumerate(specs):
        a = arena_table(field, s)
        b = np.asarray(xi[j])
        ne = a != b
        n_diff += int(ne.sum())
        n_all += int(ne.size)
        if ne.any():
            worst = max(worst, float(np.abs(a.astype(np.float64)
                                            - b.astype(np.float64)).max()))
    dev = torch.device(device)
    return {"equal": n_diff == 0, "max_abs_diff": worst, "n_differing": n_diff,
            "n_entries": n_all,
            "gpu": torch.cuda.get_device_name(dev) if dev.type == "cuda" else None}

def _lifetime_args(cfg) -> dict:
    """``run_lifetime``'s epsilon and teacher, and the novelty, as
    ``train_navigate`` sets them for the checkpoint's last lifetime stage
    (``stages.resolve``). Epsilon is the run's starting value, before any
    anneal: the replay takes the executed actions, so a larger epsilon only
    makes more overridden steps to check."""
    from hopfield_nav.training.stages import parse_schedule

    stages = [s for s in parse_schedule(cfg.schedule) if s.kind == "lifetime"]
    if not stages:
        raise ValueError(f"schedule {cfg.schedule!r} has no lifetime stage")
    st = stages[-1]
    sup = bool(st.sup)
    eps = float(st.eps if st.eps is not None else cfg.epsilon_explore)
    return {"epsilon": 0.0 if sup else eps,
            "teacher_beta": (float(st.beta_start or 0.0) if sup else None),
            "teacher_noise_deg": float(cfg.teacher_noise_deg),
            "novelty": float(st.novelty if st.novelty is not None
                             else cfg.hopfield.novelty_reward),
            "k": st.k}


def run_checkpoint(checkpoint: str, *, stream: int, protocol_seed: int, n_arenas: int,
                   k: int, rows: int, field=None, device: str = "cuda",
                   batches=(1, None), tf32_training: bool = True) -> dict:
    """The comparison on a real checkpoint: the scaffold field for the
    collector, the set's xi tables for the adapter, the set's first
    ``n_arenas`` arenas as the lifetime's arenas. ``batches`` lists the
    collector batch sizes (None: the checkpoint's batch_envs); every row up
    to ``rows`` of each is replayed. With ``tf32_training`` the batch-1
    lifetime is also recorded under torch's default cuDNN TF32 setting (the
    training run's numerics) and compared with the protocol's (TF32 off)."""
    from hopfield_nav.rollout.collector import RolloutCollector

    from . import testsets, xi_tables
    from .incontext_adapter import InContextAdapter, InContextModel

    P.set_numerics()
    model = InContextModel.load(checkpoint, device=device)
    cfg = model.cfg
    # The replay plays the lifetime's trials as protocol episodes, so the
    # checkpoint's goal radius and trial length must be the protocol's (S1).
    if float(cfg.env.goal_radius) != float(P.GOAL_RADIUS):
        raise ValueError(f"{checkpoint}: goal radius {cfg.env.goal_radius}, the protocol's "
                         f"is {P.GOAL_RADIUS}")
    if int(cfg.steps_per_rollout) != int(P.STORE_CAP):
        raise ValueError(f"{checkpoint}: trials of {cfg.steps_per_rollout} steps, the "
                         f"protocol's store cap is {P.STORE_CAP}")
    kind = testsets.kind_of(protocol_seed)
    specs = testsets.load(stream, protocol_seed, kind, n_arenas)
    arenas = P.build_arenas(specs, cfg.env, cfg.agent.movement_mode, cfg.env.goal_radius)
    xi = xi_tables.load(stream, kind, protocol_seed, n_arenas) if model.embed_dim else None
    if field is None:
        field, _src = xi_tables.load_field(device)
    largs = _lifetime_args(cfg)
    out: dict = {"checkpoint": checkpoint, "sha256": model.checkpoint_sha256,
                 "meta": model.meta, "hidden": int(cfg.agent.hidden_size),
                 "arm_reads_xi": bool(model.embed_dim), "aided": float(
                     getattr(cfg.agent, "aux_disp_weight", 0.0) or 0.0) > 0,
                 "lifetime_args": largs, "n_arenas": n_arenas, "k": k,
                 "device": str(model.device), "runs": []}
    lookup = field
    if model.embed_dim:
        # The tables equal the field's lookup at every cell (B18's rule) on the
        # GPU that built them; on another GPU they can differ by an ulp, and
        # the collector then reads the tables' values (S10).
        diff = field_vs_tables(field, xi, specs, model.device)
        out["xi_tables_equal_field"] = diff["equal"]
        out["xi_field_vs_tables"] = diff
        if not diff["equal"]:
            lookup = TableField(field, xi, specs)
        out["collector_xi"] = "field" if lookup is field else "xi_tables"
    cfg.hopfield.novelty_reward = largs["novelty"]
    numerics = [("protocol", False)] + ([("training_tf32", True)] if tf32_training else [])
    for B in batches:
        for name, tf32 in numerics:
            if name != "protocol" and B != 1:
                continue
            c = copy.deepcopy(cfg)
            c.batch_envs = int(B or cfg.batch_envs)
            collector = RolloutCollector(lookup, c, model.embed_dim, model.device)
            envs = [copy.deepcopy(a.env) for a in arenas]
            old = torch.backends.cudnn.allow_tf32
            torch.backends.cudnn.allow_tf32 = tf32
            t0 = time.time()
            try:
                life = record_lifetime(collector, model.agent, envs,
                                       [a.offset for a in arenas], n_envs=n_arenas, k=k,
                                       epsilon=largs["epsilon"],
                                       teacher_beta=largs["teacher_beta"],
                                       teacher_noise_deg=largs["teacher_noise_deg"])
            finally:
                torch.backends.cudnn.allow_tf32 = old
            rec_s = time.time() - t0
            P.set_numerics()
            for row in range(min(rows, life.B)):
                ad = InContextAdapter(model, xi=xi)
                cmp = compare(ad, life, row, replay(ad, arenas, life, row, stream=stream,
                                                    protocol_seed=protocol_seed))
                cmp.update(batch=life.B, collector_numerics=name, record_s=round(rec_s, 1))
                out["runs"].append(cmp)
                print(json.dumps({k: cmp[k] for k in ("batch", "collector_numerics", "row",
                                                      "steps", "bitwise",
                                                      "max_abs_diff")}), flush=True)
    # an evaluation episode from a copy of the state, after a replayed lifetime
    c = copy.deepcopy(cfg)
    c.batch_envs = 1
    collector = RolloutCollector(lookup, c, model.embed_dim, model.device)
    envs = [copy.deepcopy(a.env) for a in arenas]
    life = record_lifetime(collector, model.agent, envs, [a.offset for a in arenas],
                           n_envs=n_arenas, k=k, epsilon=largs["epsilon"],
                           teacher_beta=largs["teacher_beta"],
                           teacher_noise_deg=largs["teacher_noise_deg"])
    ad = InContextAdapter(model, xi=xi)
    replay(ad, arenas, life, 0, stream=stream, protocol_seed=protocol_seed)
    out["eval_copies"] = [eval_copy_check(ad, collector, model.agent, arenas[j],
                                          copy.deepcopy(arenas[j].env), arenas[j].offset)
                          for j in range(n_arenas)]
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m analysis.paper_memory.ictx_equivalence")
    p.add_argument("--checkpoint", action="append", required=True)
    p.add_argument("--stream", type=int, default=42)
    p.add_argument("--protocol-seed", type=int, default=9001)
    p.add_argument("--n-arenas", type=int, default=4)
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--rows", type=int, default=8)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    from . import xi_tables

    field, _src = xi_tables.load_field(a.device)
    results = []
    for ck in a.checkpoint:
        t0 = time.time()
        r = run_checkpoint(ck, stream=a.stream, protocol_seed=a.protocol_seed,
                           n_arenas=a.n_arenas, k=a.k, rows=a.rows, field=field,
                           device=a.device)
        r["wall_s"] = round(time.time() - t0, 1)
        results.append(r)
        with open(a.out, "w") as f:
            json.dump({"results": results, "torch": torch.__version__,
                       "gpu": (torch.cuda.get_device_name() if torch.cuda.is_available()
                               else None)}, f, indent=1, default=str)
    return 0


if __name__ == "__main__":
    sys.exit(main())
