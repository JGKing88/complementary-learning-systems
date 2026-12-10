"""The meta-learned in-weights agents (B17, paper memory thread T3).

Plan section 2.5 and runbook section 4.3. The meta-learned agent is the
in-weights agent (Agent-HaSH's controller network, memory off, the polar head)
whose starting weights are meta-trained across lifetimes, so that plain
gradient steps at test interfere less. This module holds the meta-training,
which ``train_navigate`` runs in place of its supervised update when
``--meta_inner_config`` names an inner learner, and the protocol driver that
tests a meta-trained start.

Inner loop
----------
One lifetime is T4's training lifetime (``rollout/lifetime.py``): up to 10
arenas in stream order, block i is k consecutive trials in the new arena i
and then one trial in each earlier arena, 8 rows per lifetime, trials capped
at the collector's T. Two things differ from the in-context agent's
lifetime. The recurrent state resets at the start of every trial. After each
trial in a new arena (``FIRST`` and ``FOLLOW_UP`` trials), each row takes one
cloning step on that trial's labels (D8: the goal-mode teacher's labels, the
labels the in-weights agents get at test). The trials of the pass over
earlier arenas (``RETURN``) take no step.

Which labels the step reads is ``--meta_label_mode`` (round 6). ``oracle``,
the default, is the goal teacher's labels on every new-arena trial.
``after_find`` is plan section 7 decision 3 as changed on 12-10, through
B25's ``label_modes.after_find_mask``: a row's new-arena trials in an arena
have their labels masked until the row's own first arrival at that arena's
goal; the trial of the arrival is labelled in full, and so is every later
new-arena trial there, reached or not. A masked trial gives the row no
labelled step, so it takes no step. The outer loss below reads the oracle's
labels in both modes: it is the meta-training's supervision across arenas,
as the teacher's labels are T2's pretraining's, while the rule governs what
the learner sees inside an arena, which is the inner loop.

Each row has its own copy of the weights. The copies are one stacked tensor
per parameter, of shape (rows, ...), and one forward pass runs every row:
the one-layer ReLU RNN by batched matrix products (``bmm``), the heads by
per-row linear maps, and the polar head's own ``forward`` on the stacked
features. ``torch.func.vmap`` cannot run ``nn.RNN`` (``aten::rnn_relu`` has
no batching rule), which is why the trunk is written out; ``StackedPolicy``
equals ``NavAgent.forward`` row by row (tested to float tolerance).

The inner step is B11's naive cloning learner exactly
(``training.clone_methods.CloneRunner.learn`` with one B10 grid v2
configuration of method none): the loss is the masked mean over the trial's
labelled steps of -(log p(heading) + 0.2 log p(speed)), the row's gradient is
clipped to norm 1.0 over the parameters that get one, and Adam (torch's
defaults: betas 0.9 and 0.999, eps 1e-8) takes one step with moments that
start fresh with the lifetime and carry across its arenas (no reset at
block boundaries). A row whose trial has no labelled step (it started on the
goal) takes no step, and its Adam step count does not move, as
``CloneLearner.learn`` skips such an episode. The store and value heads get
no gradient, as in ``clone_update``. ``RowAdam`` is that Adam, with a step
count per row.

A row whose computation stops being finite has diverged. Plain steps from
a fresh start can grow the recurrent weights until the ReLU state
overflows within a trial (job 31686668: at 10 arenas, from step 35 on).
``RowsAgent`` sets such a row aside when its features, move distribution
or store logits stop being finite, and the inner step does when a row's
new weights are not finite. A row set aside holds the lifetime's starting
weights, acts from zero features for the rest of the lifetime, takes no
more steps, and is left out of the outer gradient and of the update's
mean; the log counts it (``rows_diverged``). An update whose rows were all
set aside takes no outer step (``outer_skipped``), unless the recurrent-
weight penalty below gives it a gradient. The other rows' computation is
unchanged.

Outer loss
----------
At the end of the lifetime, each row's cloning loss on every arena of the
lifetime is taken at its adapted weights, on the trials the lifetime
recorded (the new-arena trials and the pass): per arena, the masked mean
NLL over the labelled steps of all its trials, then the mean over the
arenas, so the oldest arena weighs as much as the newest and forgetting is
in the loss. The update is first-order: the gradient of a row's outer loss
at its adapted weights stands in for the gradient at the starting weights.
An update averages the rows of its lifetimes (two lifetimes of 8 rows, run
one after the other) and takes one step of the trainer's own optimizer
(Adam at ``--lr``), clipped at ``ppo.max_grad_norm``.

A penalty on recurrent weight growth (round 5, off by default) can join the
outer loss: ``c * relu(sigma - --meta_whh_sigma_max)^2``, sigma the largest
singular value of the recurrent matrix. With ``--meta_whh_end_coef`` it is
taken at each row's weights at the lifetime's end and averaged over every
row of the update, so a row set aside, which has no cloning loss, still
counts, at its last finite weights; its first-order gradient steps the
start like the cloning loss's. With ``--meta_whh_start_coef`` it is taken
at the starting weights. Plain inner steps are sign-like and grow the
recurrent matrix along a near-rank-one direction until a trial's ReLU state
overflows, and a row set aside gives no cloning gradient, so without the
penalty the outer step never sees the cost of that growth.

With ``--meta_per_weight_lr`` each adapted weight has its own inner learning
rate alpha (the plastic network's alpha), shared by the rows and
meta-trained beside the starting weights: the inner step is
alpha * (Adam's direction), alpha starts at the inner learner's lr, and its
first-order gradient is -alpha * g * (sum of the row's Adam directions),
taken by its own Adam at ``--lr``. B11's learner has one lr, so a protocol
run cannot test such a start and the driver here refuses one.

The protocol driver
-------------------
A meta-trained checkpoint is tested by B11's in-weights driver
(``inweights_adapter.iw_run``), with the meta-training as parent: run ids
``T3-meta-<method>-pre-<arm>-s<seed>@<ckpt>--<n>x<schedule>--p<seed>``
under contract kind meta-protocol. ``plan_fields`` and ``main`` here add two
checks to B11's: the parent is a meta-training of this module without
per-weight lrs, and a naive test (plain steps) runs the parent's own inner
learner. A naive test with no ``--grid-config`` gets the parent's.
"""
from __future__ import annotations

import argparse
import contextlib
import math
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

from hopfield_nav.policy.agent import NavAgent

from . import method_grid

#: The inner learner when a run names none: the grid's naive reference (B10
#: grid v2 R_none, lr 1.25e-4, one epoch, one minibatch, no reset; the same
#: arguments as A_lr1e-3_rst0_ep1).
DEFAULT_INNER_CONFIG = "R_none"
#: The parameters a row adapts, in ``agent.named_parameters()`` order: every
#: parameter the cloning loss reaches (the trunk, the direction head and the
#: polar head's three spread heads). The store and value heads get no
#: gradient from it.
ADAPTED = ("rnn.weight_ih_l0", "rnn.weight_hh_l0", "rnn.bias_ih_l0", "rnn.bias_hh_l0",
           "movement_mean.weight", "movement_mean.bias",
           "polar_head.log_kappa_head.weight", "polar_head.log_kappa_head.bias",
           "polar_head.speed_mu_head.weight", "polar_head.speed_mu_head.bias",
           "polar_head.speed_nu_head.weight", "polar_head.speed_nu_head.bias")
NOT_ADAPTED = ("store_head.weight", "store_head.bias", "value_head.weight",
               "value_head.bias")
#: Trials per forward pass of the outer loss (memory, not results: the loss
#: and its gradient are sums over trials).
OUTER_CHUNK = 32
#: The grid configuration fields an inner learner must have.
INNER_FIELDS = {"method": "none", "arch": "rnn", "epochs": 1, "n_minibatches": 1,
                "reset_optimizer_each_block": False, "given_arena_id": False}
#: The training kind of a meta-training and the model family of its tests.
FAMILY = "meta"
#: A meta-training fails (FloatingPointError) after this many updates in a
#: row with every row set aside. Such an update takes no outer step, so the
#: next one starts from the same weights: three in a row are 48 rows (two
#: lifetimes of 8 per update) set aside at one start, which happens with
#: probability under 5% for any start whose rows survive 6% of the time or
#: more, and costs at most three updates (about 26 min at 10 arenas on an
#: A100) of a 5.5 h link. Job 31692935 went on from u20 to u25 with no step.
DEAD_UPDATES = 3
#: train_navigate's flags for the supervised update, which a meta-training
#: replaces: it takes one outer step per update and fits no value head, so
#: these would do nothing, and a run that gives one is refused.
SUPERVISED_FLAGS = ("sup_epochs", "sup_value_targets", "sup_accum_chunks")
#: The per-update record of a meta-training, in its save_dir (the store run
#: directory's ckpts/), beside B16's lifetime_ppo.jsonl.
RECORD_NAME = "meta.jsonl"
#: The update's stats that are means over the surviving rows only (rows not
#: set aside), with ``rows_kept`` of ``rows_total`` beside them.
SURVIVOR_MEANS = ("outer_loss_surv", "outer_last_arena_surv", "outer_earlier_arenas_surv",
                  "inner_loss_first_surv", "inner_loss_last_surv", "inner_steps_surv",
                  "inner_grad_norm_surv")
#: The recurrent matrix, whose growth the optional penalty bounds.
WHH = "rnn.weight_hh_l0"
#: The penalty's TrainConfig fields (round 5), all 0.0 (off) by default.
PENALTY_FIELDS = ("meta_whh_end_coef", "meta_whh_start_coef", "meta_whh_sigma_max")
#: The update's recurrent-matrix stats (round 5), logged with or without the
#: penalty. The end values are over every row of the update, a row set aside
#: at its last finite weights; the start value is the start before the step.
WHH_STATS = ("whh_sigma_start", "whh_sigma_end_mean", "whh_sigma_end_max", "whh_penalty")
#: The inner loop's label modes (round 6): ``oracle``, the goal teacher's
#: labels on every new-arena trial, and ``after_find`` (plan section 7
#: decision 3 as changed on 12-10), B25's ``label_modes.after_find_mask``:
#: the oracle's labels only from the row's own first arrival at the goal in
#: each arena. The outer loss reads the oracle's labels in both.
LABEL_MODES = ("oracle", "after_find")


# ---------------------------------------------------------------------------
# The inner learner
# ---------------------------------------------------------------------------

def _adam_defaults() -> dict:
    """torch's Adam defaults, which CloneRunner's ``Adam(params, lr=lr)``
    uses."""
    d = torch.optim.Adam([torch.zeros(1, requires_grad=True)], lr=1.0).defaults
    return {"betas": [float(b) for b in d["betas"]], "eps": float(d["eps"])}


def inner_learner(config_id: str, grid_path=None) -> dict:
    """The inner learner a grid configuration names, as a run records it:
    its id, lr, clip, speed weight, Adam's constants and the grid record
    (``method_grid.grid_record``: the grid file, version, sha256 and id).
    Refuses a configuration that is not one plain cloning step per episode
    with moments carried across arenas (``INNER_FIELDS``)."""
    from hopfield_nav.continual.policy_io import SPEED_WEIGHT

    grid = method_grid.load(grid_path or method_grid.GRID_PATH)
    hits = [c for c in grid["configs"] if c["id"] == config_id]
    if len(hits) != 1:
        raise ValueError(f"inner config {config_id!r}: {len(hits)} configurations of "
                         f"{grid['name']} have that id")
    c = hits[0]
    bad = [f"{k} {c.get(k)!r} (not {v!r})" for k, v in INNER_FIELDS.items()
           if c.get(k) != v]
    if not c.get("ported"):
        bad.append("not ported")
    if bad:
        raise ValueError(f"inner config {config_id!r} is not one plain cloning step per "
                         "trial with moments kept across arenas: " + "; ".join(bad))
    return {"config_id": c["id"], "lr": float(c["lr"]),
            "max_grad_norm": float(grid["fixed"]["max_grad_norm"]),
            "speed_weight": float(SPEED_WEIGHT), **_adam_defaults(),
            "grid": method_grid.grid_record(grid, c["id"])}


# ---------------------------------------------------------------------------
# The penalty on recurrent weight growth (round 5)
# ---------------------------------------------------------------------------

@torch.no_grad()
def top_singular(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The largest singular value of each matrix of ``w`` (..., H, H) and its
    left and right singular vectors: ``(sigma (...), u (..., H), v (...,
    H))``. For a simple largest value, d sigma / d w = u v^T."""
    U, S, Vh = torch.linalg.svd(w, full_matrices=False)
    return S[..., 0], U[..., :, 0], Vh[..., 0, :]


@torch.no_grad()
def whh_penalty(w: torch.Tensor, coef: float, sigma_max: float):
    """``coef * relu(sigma - sigma_max)^2`` for each matrix of ``w`` (..., H,
    H), and its gradient: ``(penalty (...), grad (..., H, H), sigma (...))``.
    With ``coef`` 0 only sigma is computed, and penalty and grad are zeros.
    A matrix that is not finite gets sigma NaN, penalty 0 and a zero
    gradient (it carries no direction)."""
    fin = torch.isfinite(w).flatten(-2).all(-1)
    safe = torch.where(fin[..., None, None], w, torch.zeros_like(w))
    if coef == 0.0:
        sigma = torch.linalg.matrix_norm(safe, ord=2)
        zero = torch.zeros_like(sigma)
        return zero, torch.zeros_like(w), torch.where(fin, sigma, torch.full_like(sigma,
                                                                                  math.nan))
    sigma, u, v = top_singular(safe)
    excess = torch.where(fin, (sigma - sigma_max).clamp_min(0.0), torch.zeros_like(sigma))
    pen = coef * excess * excess
    grad = (2.0 * coef * excess)[..., None, None] * u[..., :, None] * v[..., None, :]
    return pen, grad, torch.where(fin, sigma, torch.full_like(sigma, math.nan))


# ---------------------------------------------------------------------------
# What a meta-training must be
# ---------------------------------------------------------------------------

def problems(cfg, stages) -> list[str]:
    """Why ``cfg`` and ``stages`` cannot be meta-trained here; [] if they
    can. The inner loop runs the contract's controller (one ReLU RNN layer,
    the polar head with a state-dependent spread, no memory, no auxiliary
    head) on T4's supervised lifetimes with the goal teacher, student
    driving."""
    from hopfield_nav.memory import backend as memory_backend

    out = []
    a = cfg.agent
    want = {"movement_mode": "continuous", "action_polar": True,
            "state_dependent_std": True, "freeze_log_std": False,
            "freeze_speed": None, "rnn_cell": "rnn", "rnn_nonlinearity": "relu",
            "num_rnn_layers": 1, "head_mlp_layers": 0, "aux_visited_weight": 0.0,
            "aux_goal_weight": 0.0, "aux_disp_weight": 0.0, "freeze_trunk": False,
            "trainable_memory": False, "recurrent_memory_checkpoint": ""}
    for k, v in want.items():
        have = getattr(a, k, v)
        if have != v and not (v in ("", 0, 0.0, None, False) and not have):
            out.append(f"agent.{k} is {have!r}, the meta-trained controller has {v!r}")
    if not memory_backend.is_none(cfg):
        out.append(f"agent.memory_backend is {a.memory_backend!r}, not 'none'")
    if len(stages) != 1:
        out.append(f"the schedule has {len(stages)} stages; a meta-training is one "
                   "lifetime stage")
    for st in stages:
        if st.kind != "lifetime":
            out.append(f"a {st.kind} stage; the inner loop runs lifetimes")
            continue
        if not st.sup:
            out.append("a lifetime stage without sup=1; the inner loop learns from the "
                       "teacher's labels")
        betas = [b for b in (st.beta_start, st.beta_end) if b is not None]
        if any(float(b) != 0.0 for b in betas):
            out.append(f"beta={st.beta_start}->{st.beta_end}; the student drives (beta=0)")
        if not st.k:
            out.append("a lifetime stage without k; the inner loop runs block order "
                       "(k trials in each new arena, then the pass)")
        if not st.envs:
            out.append("a lifetime stage without envs")
    if getattr(cfg, "teacher_mode", None) != "goal":
        out.append(f"teacher_mode {getattr(cfg, 'teacher_mode', None)!r}; the labels are "
                   "the goal teacher's (D8)")
    if getattr(cfg, "lifetime_order", None) != "stream":
        out.append(f"lifetime_order {getattr(cfg, 'lifetime_order', None)!r}; T4's "
                   "lifetimes are in stream order")
    for k in ("obs_dropout", "ewc_lambda", "prior_kl_coef", "synth_rehearsal_steps"):
        if float(getattr(cfg, k, 0.0) or 0.0) != 0.0:
            out.append(f"{k} {getattr(cfg, k)}; the inner and outer losses would not see "
                       "it")
    for k in ("place_dropout", "heading_dropout"):
        if float(getattr(cfg.hopfield, k, 0.0) or 0.0) != 0.0:
            out.append(f"hopfield.{k} {getattr(cfg.hopfield, k)}; the inner and outer "
                       "losses would not see it")
    from hopfield_nav.config import TrainConfig
    default = TrainConfig()
    for k in SUPERVISED_FLAGS:
        if getattr(cfg, k, getattr(default, k)) != getattr(default, k):
            out.append(f"{k} {getattr(cfg, k)!r}; the meta-training replaces the "
                       "supervised update (one outer step per update, no value head)")
    if getattr(cfg, "warm_start_only", None):
        out.append("--warm_start_only trains nothing")
    for k in PENALTY_FIELDS:
        v = float(getattr(cfg, k, 0.0) or 0.0)
        if not (math.isfinite(v) and v >= 0.0):
            out.append(f"{k} {v!r}; the recurrent-weight penalty takes a finite value "
                       ">= 0")
    coefs = [float(getattr(cfg, k, 0.0) or 0.0)
             for k in ("meta_whh_end_coef", "meta_whh_start_coef")]
    sigma_max = float(getattr(cfg, "meta_whh_sigma_max", 0.0) or 0.0)
    if sigma_max != 0.0 and not any(c != 0.0 for c in coefs):
        out.append(f"meta_whh_sigma_max {sigma_max!r} with both penalty coefficients 0; "
                   "the threshold would do nothing")
    mode = getattr(cfg, "meta_label_mode", "oracle") or "oracle"
    if mode not in LABEL_MODES:
        out.append(f"meta_label_mode {mode!r}; the inner loop's label modes are "
                   f"{', '.join(LABEL_MODES)}")
    if getattr(cfg, "meta_per_weight_lr", False) and any(
            float(getattr(cfg, k, 0.0) or 0.0) > 0.0
            for k in ("meta_whh_end_coef", "meta_whh_start_coef")):
        out.append("--meta_per_weight_lr with a recurrent-weight penalty; the penalty's "
                   "gradient would reach the start but not log alpha")
    try:
        inner_learner(cfg.meta_inner_config)
    except (ValueError, KeyError, OSError) as exc:
        out.append(str(exc))
    return out


def check(cfg, stages, fail, typed=(), forking: bool = False) -> None:
    """``train_navigate``'s check of a meta-training (``--meta_inner_config``
    set): every problem in one message. ``typed``, the flags given on the
    command line, refuses a supervised-update flag given at its default
    value too, except in a fork (``forking``, --load_checkpoint), which
    inherits the parent's values: there the default value resets the
    parent's (T2's pretraining has ``--sup_value_targets ppo``)."""
    bad = problems(cfg, stages)
    if forking:
        from hopfield_nav.config import TrainConfig
        default = TrainConfig()
        hinted = []
        for b in bad:
            k = next((f for f in SUPERVISED_FLAGS if b.startswith(f"{f} ")), None)
            if k is not None:
                b += (f"; a fork inherits it from --load_checkpoint, so pass --{k} "
                      f"{getattr(default, k)}")
            hinted.append(b)
        bad = hinted
    else:
        bad += [f"--{k} was given; the meta-training replaces the supervised update, "
                "so it would do nothing" for k in SUPERVISED_FLAGS
                if k in typed and not any(b.startswith(f"{k} ") for b in bad)]
    if bad:
        fail("--meta_inner_config: this run cannot be meta-trained:\n  "
             + "\n  ".join(bad))


# ---------------------------------------------------------------------------
# One stacked copy of the weights per row
# ---------------------------------------------------------------------------

@contextlib.contextmanager
def _unvalidated():
    """torch.distributions without argument checks, so a row's NaN reaches
    ``RowsAgent``'s finiteness check instead of raising for every row."""
    from torch.distributions import Distribution

    prev = Distribution._validate_args
    Distribution.set_default_validate_args(False)
    try:
        yield
    finally:
        Distribution.set_default_validate_args(prev)


def _rowlin(w: torch.Tensor, b: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
    """Per-row linear map: ``w`` (R, O, H), ``b`` (R, O), ``f`` (R, ..., H)
    gives (R, ..., O)."""
    R, H = f.shape[0], f.shape[-1]
    out = torch.baddbmm(b.unsqueeze(1), f.reshape(R, -1, H), w.transpose(1, 2))
    return out.reshape(*f.shape[:-1], w.shape[1])


class StackedPolicy:
    """The agent's forward pass over R stacked copies of the adapted weights.

    ``params`` maps each name in ``ADAPTED`` to a tensor of shape (R, ...);
    the store and value heads and the xi scale buffer are the agent's own,
    shared by the rows. Inputs are (R, N, T, D): N sequences per row, each
    from a zero state."""

    def __init__(self, agent):
        trainable = [n for n, p in agent.named_parameters() if p.requires_grad]
        # train_navigate freezes the store head (--freeze_store); B11's learner
        # leaves it trainable. Neither gives it a gradient.
        if not (set(ADAPTED) <= set(trainable) <= set(ADAPTED) | set(NOT_ADAPTED)):
            raise ValueError(f"the agent's trainable parameters {trainable} are not the "
                             f"meta-trained controller's {list(ADAPTED + NOT_ADAPTED)}")
        rnn = agent.rnn
        if not (type(rnn).__name__ == "RNN" and rnn.num_layers == 1 and rnn.batch_first
                and rnn.nonlinearity == "relu" and rnn.bias
                and not rnn.bidirectional):
            raise ValueError("the stacked forward runs a one-layer batch-first ReLU RNN "
                             f"with biases, not {rnn}")
        if agent.polar_head is None or agent.head_mlp is not None:
            raise ValueError("the stacked forward runs the polar head with no head MLP")
        self.agent = agent
        self.hidden = int(rnn.hidden_size)

    def params0(self) -> dict:
        named = dict(self.agent.named_parameters())
        return {n: named[n] for n in ADAPTED}

    def stack(self, rows: int, dtype=None) -> dict:
        """R detached copies of the agent's adapted weights."""
        out = {}
        for n, p in self.params0().items():
            q = p.detach() if dtype is None else p.detach().to(dtype)
            out[n] = q.unsqueeze(0).repeat(rows, *([1] * q.dim())).contiguous()
        return out

    def _inputs(self, x: torch.Tensor, dtype) -> torch.Tensor:
        x = x.to(dtype)
        sl = getattr(self.agent, "_xi_slice", None)
        if sl is not None:
            a, b = sl
            scale = self.agent.encoded_state_scale.to(x.device, dtype)
            x = torch.cat([x[..., :a], x[..., a:b] * scale, x[..., b:]], dim=-1)
        return x

    def trunk(self, params: dict, x: torch.Tensor, h0: torch.Tensor | None = None,
              alive: torch.Tensor | None = None):
        """``(features (R, N, T, H), h_last (R, N, H))``. With ``alive`` (R,
        N, T) bool, a sequence's state stops changing after its last alive
        step, as the collector's ``freeze_done_state`` keeps it: a finished
        trial's padding (its at-goal input repeated, or zeros) would
        otherwise drive a ReLU network's state to inf, and the masked loss
        would read 0 * inf. The alive steps are unchanged."""
        w_ih, w_hh = params["rnn.weight_ih_l0"], params["rnn.weight_hh_l0"]
        b_ih, b_hh = params["rnn.bias_ih_l0"], params["rnn.bias_hh_l0"]
        x = self._inputs(x, w_ih.dtype)
        R, N, T, D = x.shape
        H = self.hidden
        gi = torch.baddbmm(b_ih.unsqueeze(1), x.reshape(R, N * T, D),
                           w_ih.transpose(1, 2)).view(R, N, T, H)
        h = x.new_zeros(R, N, H) if h0 is None else h0.to(w_ih.dtype)
        w_hh_t, b_hh1 = w_hh.transpose(1, 2), b_hh.unsqueeze(1)
        outs = []
        for t in range(T):
            # nn.RNN's cell: relu(linear_hh(h) + linear_ih(x)).
            h_new = torch.relu(torch.baddbmm(b_hh1, h, w_hh_t) + gi[:, :, t])
            h = h_new if alive is None else torch.where(alive[:, :, t, None], h_new, h)
            outs.append(h)
        return torch.stack(outs, dim=2), h

    def move(self, params: dict, feats: torch.Tensor):
        """The polar head's distribution on (R, ..., H) features: the agent's
        ``PolarHead.forward`` with per-row heads in place of its Linears."""
        from hopfield_nav.policy.polar_head import PolarHead

        ph = self.agent.polar_head

        def head(name):
            return lambda f: _rowlin(params[f"polar_head.{name}.weight"],
                                     params[f"polar_head.{name}.bias"], f)

        proxy = SimpleNamespace(
            dir_soft=ph.dir_soft, log_kappa_min=ph.log_kappa_min,
            # read at every forward, as PolarHead reads its own (train_navigate
            # may ramp it)
            log_kappa_max=ph.log_kappa_max, mu_eps=ph.mu_eps, nu_min=ph.nu_min,
            nu_max=ph.nu_max, lo=ph.lo, hi=ph.hi, speed_const=ph.speed_const,
            log_kappa=None, speed_mu=None, speed_nu=None,
            log_kappa_head=head("log_kappa_head"), speed_mu_head=head("speed_mu_head"),
            speed_nu_head=head("speed_nu_head"), _read=PolarHead._read)
        direction = _rowlin(params["movement_mean.weight"], params["movement_mean.bias"],
                            feats)
        return PolarHead.forward(proxy, feats, direction)

    def store_value(self, feats: torch.Tensor):
        """The shared store logits and values on (R, ..., H) features."""
        a = self.agent
        dt = feats.dtype
        store = F.linear(feats, a.store_head.weight.to(dt), a.store_head.bias.to(dt))
        value = F.linear(feats, a.value_head.weight.to(dt), a.value_head.bias.to(dt))
        return store.squeeze(-1), value.squeeze(-1)

    def nll_sums(self, params: dict, obs, labels, mask, speed_weight: float,
                 alive: torch.Tensor | None = None):
        """Per row and sequence, the sum over steps of mask * -(log
        p(heading) + speed_weight log p(speed)): (R, N). ``alive`` as in
        ``trunk``."""
        from hopfield_nav.continual.policy_io import step_logp

        feats, _ = self.trunk(params, obs, alive=alive)
        dist = self.move(params, feats)
        dt = feats.dtype
        lp = step_logp(dist, labels.to(dt), speed_weight)
        return -(lp * mask.to(dt)).sum(-1)


class RowsAgent:
    """What the collector drives: R rows, each acting with its own weights.

    It reads like a ``NavAgent`` of batch R (``get_action_and_value`` is
    NavAgent's own, on this forward), so ``collect_rollout`` runs a lifetime
    trial unchanged with one row per weight copy.

    A row whose features, move distribution or store logits stop being
    finite has diverged (plain steps from a fresh start can grow the
    recurrent weights until the ReLU state overflows). ``set_aside`` gives
    it the lifetime's starting weights ``theta0`` and marks it in
    ``diverged``; from then on its features and state are zeros, so it
    acts from the heads' biases and the trial goes on for the other rows,
    whose computation is unchanged."""

    has_trainable_memory = False

    def __init__(self, policy: StackedPolicy, params: dict, theta0: dict | None = None):
        self.policy = policy
        self.params = params
        self.theta0 = theta0
        self.cfg = policy.agent.cfg
        self.rnn = policy.agent.rnn
        p0 = next(iter(params.values()))
        self.diverged = torch.zeros(p0.shape[0], dtype=torch.bool, device=p0.device)
        # Each row's recurrent matrix when it was set aside (its last finite
        # weights), for the recurrent-weight penalty; None until a row is.
        self.whh_last: torch.Tensor | None = None

    @property
    def obs_dim(self) -> int:
        return int(self.rnn.input_size)

    def eval(self):
        return self

    def train(self, mode: bool = True):
        return self

    def set_aside(self, bad: torch.Tensor) -> None:
        """Mark rows ``bad`` (R,) diverged and give them the starting weights.
        A row newly set aside keeps its recurrent matrix as it was in
        ``whh_last`` (the caller passes finite weights: the inner step's
        divergence gives the row its weights before the step first)."""
        if self.theta0 is None:
            raise FloatingPointError(f"rows {torch.nonzero(bad).flatten().tolist()} "
                                     "diverged, and there are no starting weights to "
                                     "give them")
        bad = bad.to(self.diverged.device)
        new = bad & ~self.diverged
        if bool(new.any()):
            w = self.params[WHH].detach()
            self.whh_last = (w.clone() if self.whh_last is None
                             else torch.where(new.view(-1, 1, 1), w, self.whh_last))
        self.diverged = self.diverged | bad
        self.params = {n: torch.where(bad.view(-1, *([1] * (v.dim() - 1))), self.theta0[n], v)
                       for n, v in self.params.items()}

    def _step(self, x: torch.Tensor, h0):
        """The forward pass, without validating the distributions, and which
        rows came out finite: (move, store logits, values, h_last, ok)."""
        feats, h_last = self.policy.trunk(self.params, x.unsqueeze(1), h0)
        feats = feats[:, 0]
        R = feats.shape[0]
        if bool(self.diverged.any()):
            off = self.diverged.view(R, 1, 1)
            feats = torch.where(off, torch.zeros_like(feats), feats)
            h_last = torch.where(off, torch.zeros_like(h_last), h_last)
        with _unvalidated():
            move = self.policy.move(self.params, feats)
        store, value = self.policy.store_value(feats)
        ok = (torch.isfinite(feats).reshape(R, -1).all(1)
              & torch.isfinite(store).reshape(R, -1).all(1))
        for t in (move.theta, move.kappa, move.speed_mu, move.speed_nu):
            if t is not None:
                ok = ok & torch.isfinite(t).reshape(R, -1).all(1)
        return move, store, value, h_last, ok

    def forward(self, x: torch.Tensor, h: torch.Tensor | None = None):
        """x (R, T, D), h (1, R, H) or None, as NavAgent's forward with B = R."""
        from torch.distributions import Bernoulli

        R = x.shape[0]
        n_rows = next(iter(self.params.values())).shape[0]
        if R != n_rows:
            raise ValueError(f"{R} rows of input for {n_rows} weight copies")
        h0 = None if h is None else h[0].unsqueeze(1)
        move, store, value, h_last, ok = self._step(x, h0)
        if not bool(ok.all()):
            self.set_aside(~ok)
            move, store, value, h_last, ok = self._step(x, h0)
            if not bool(ok.all()):
                raise FloatingPointError(
                    f"rows {torch.nonzero(~ok).flatten().tolist()} are not finite even "
                    "set aside, at the lifetime's starting weights")
        return move, Bernoulli(logits=store), value, h_last[:, 0].unsqueeze(0)

    __call__ = forward
    get_action_and_value = NavAgent.get_action_and_value


# ---------------------------------------------------------------------------
# Adam with one step count per row
# ---------------------------------------------------------------------------

class RowAdam:
    """CloneRunner's clip and Adam step, for R rows at once.

    Each row is its own optimizer: its gradient is clipped to
    ``max_grad_norm`` over every adapted parameter (``clip_grad_norm_``'s
    rule: coefficient max_norm / (total norm + 1e-6), at most 1), and its
    moments and step count move only on a step it takes. ``alpha`` (per
    parameter, shared by the rows) replaces the lr: the step is alpha times
    Adam's direction m_hat / (sqrt(v_hat) + eps), and ``dir_sum`` adds up
    each row's directions for alpha's first-order gradient."""

    def __init__(self, theta: dict, *, lr: float, betas, eps: float,
                 max_grad_norm: float, alpha: dict | None = None):
        self.lr, self.eps, self.max_grad_norm = float(lr), float(eps), float(max_grad_norm)
        self.b1, self.b2 = float(betas[0]), float(betas[1])
        self.m = {n: torch.zeros_like(t) for n, t in theta.items()}
        self.v = {n: torch.zeros_like(t) for n, t in theta.items()}
        R = next(iter(theta.values())).shape[0]
        self.steps = np.zeros(R, dtype=np.int64)
        self.alpha = alpha
        self.dir_sum = ({n: torch.zeros_like(t) for n, t in theta.items()}
                        if alpha is not None else None)

    @torch.no_grad()
    def clip(self, grads: dict) -> tuple[dict, torch.Tensor]:
        """The clipped gradients and each row's norm before the clip."""
        g0 = next(iter(grads.values()))
        R = g0.shape[0]
        norms = torch.stack([g.reshape(R, -1).norm(dim=1) for g in grads.values()], dim=1)
        total = norms.norm(dim=1)
        coef = (self.max_grad_norm / (total + 1e-6)).clamp(max=1.0)
        out = {n: g * coef.view(R, *([1] * (g.dim() - 1))) for n, g in grads.items()}
        return out, total

    @torch.no_grad()
    def step(self, theta: dict, grads: dict, active: torch.Tensor) -> tuple[dict, torch.Tensor]:
        """New weights after one step of every active row; inactive rows keep
        their weights, moments and step count. Returns (theta, grad norms)."""
        grads, norms = self.clip(grads)
        act = active.detach().cpu().numpy().astype(bool)
        self.steps[act] += 1
        s = np.maximum(self.steps, 1).astype(np.float64)
        dev = next(iter(theta.values())).device
        out = {}
        for n, p in theta.items():
            g = grads[n]
            shape = (p.shape[0],) + (1,) * (p.dim() - 1)
            a = active.to(dev).view(shape)
            bc1 = torch.as_tensor(1.0 - self.b1 ** s, dtype=p.dtype, device=dev).view(shape)
            bc2 = torch.as_tensor(np.sqrt(1.0 - self.b2 ** s), dtype=p.dtype,
                                  device=dev).view(shape)
            m = torch.where(a, torch.lerp(self.m[n], g, 1.0 - self.b1), self.m[n])
            v = torch.where(a, self.v[n] * self.b2 + (1.0 - self.b2) * g * g, self.v[n])
            self.m[n], self.v[n] = m, v
            d = (m / bc1) / (v.sqrt() / bc2 + self.eps)
            d = torch.where(a, d, torch.zeros_like(d))
            if self.alpha is None:
                out[n] = p - self.lr * d
            else:
                out[n] = p - self.alpha[n].to(p.dtype) * d
                self.dir_sum[n] += d
        return out, norms


# ---------------------------------------------------------------------------
# The meta-training
# ---------------------------------------------------------------------------

def _trial(r):
    """``(obs (R, L, D), labels (R, L, 2), mask (R, L), n_alive (R,))`` of a
    collector rollout, cut to its last alive step (obs and labels are views,
    not copies). ``mask`` is the teacher's label mask times the alive mask
    (``as_clone_batch``'s); ``n_alive`` counts each row's alive steps, the
    arrival step included, which is the length of B11's batch for the row."""
    alive = r.alive_mask.float()
    live = alive.sum(0) > 0
    L = int(torch.nonzero(live).max().item()) + 1 if bool(live.any()) else 1
    mask = (r.move_label_mask.float() * alive)[:, :L]
    return (r.obs[:, :L], r.teacher_move_action[:, :L], mask,
            alive.sum(1).to(torch.int64))


def _after_find(r, tr, found):
    """B25's after_find rule (``label_modes.after_find_mask``) on one new-arena
    trial of rollout ``r``, ``tr`` its ``_trial`` tuple: returns the tuple
    with each row's mask zeroed until the row's own first arrival at this
    arena's goal, and the rows that have arrived by the end of the trial.
    ``reached`` is the row's ``goal_reached`` on an alive step (the trial
    ends on arrival); ``found`` holds the arena's earlier new-arena trials'
    arrivals (None in the arena's first trial)."""
    from .label_modes import after_find_mask

    mask = tr[2]
    kept, found_after = after_find_mask(mask, _reached(r).to(mask.device), found)
    return (tr[0], tr[1], kept, tr[3]), found_after


def _reached(r) -> torch.Tensor:
    """(R,) bool: whether each row of rollout ``r`` arrived at the goal,
    its ``goal_reached`` on an alive step (a trial ends on arrival)."""
    return ((r.goal_reached > 0) & (r.alive_mask > 0)).any(1)


def inner_trials(record: dict) -> list:
    """A lifetime record's trials as its inner steps read them: under
    after_find each trial's mask is the kept one (``inner_masks``); the
    record's ``trials`` hold the oracle's, which the outer loss reads."""
    masks = record.get("inner_masks")
    if masks is None:
        return record["trials"]
    return [(o, lab, m, n) for (o, lab, _, n), m in zip(record["trials"], masks)]


def _alive(n_alive: torch.Tensor, length: int) -> torch.Tensor:
    """(R, length) bool: step t of row r is alive when t < n_alive[r] (a
    trial's alive steps are a prefix: it ends on arrival or at the cap)."""
    t = torch.arange(length, device=n_alive.device)
    return t.unsqueeze(0) < n_alive.unsqueeze(1)


class MetaTrainer:
    """First-order meta-training of the agent's starting weights.

    ``run_lifetime`` has ``lifetime.run_lifetime``'s signature and returns
    its ``(rollouts, order)``, so ``train_navigate`` counts steps, scores
    the trials and feeds the curriculum gate from them as it does for T4.
    It also adds the lifetime's outer gradient to the update's sum.
    ``outer_step`` then steps the starting weights once on the mean over the
    update's rows. ``records`` (a list, None by default) keeps each
    lifetime's starting and adapted weights and trials, for gate G1."""

    def __init__(self, cfg, agent, *, inner: dict | None = None):
        self.cfg = cfg
        self.inner = dict(inner) if inner is not None else inner_learner(
            cfg.meta_inner_config)
        self.policy = StackedPolicy(agent)
        self.per_weight = bool(getattr(cfg, "meta_per_weight_lr", False))
        self.max_grad_norm = float(cfg.ppo.max_grad_norm)
        self.log_alpha = None
        self.alpha_opt = None
        if self.per_weight:
            self.log_alpha = {
                n: torch.full((1, *p.shape), math.log(self.inner["lr"]), dtype=p.dtype,
                              device=p.device, requires_grad=True)
                for n, p in self.policy.params0().items()}
            self.alpha_opt = torch.optim.Adam(list(self.log_alpha.values()),
                                              lr=float(cfg.ppo.lr))
        self.records: list | None = None
        # updates in a row with every row set aside (no outer step)
        self.dead_updates = 0
        self.dead_limit = DEAD_UPDATES
        # the penalty on recurrent weight growth (round 5); 0.0 is off
        self.whh_end_coef = float(getattr(cfg, "meta_whh_end_coef", 0.0) or 0.0)
        self.whh_start_coef = float(getattr(cfg, "meta_whh_start_coef", 0.0) or 0.0)
        self.whh_sigma_max = float(getattr(cfg, "meta_whh_sigma_max", 0.0) or 0.0)
        # the inner loop's labels (round 6); the outer loss reads the oracle's
        self.label_mode = getattr(cfg, "meta_label_mode", "oracle") or "oracle"
        if self.label_mode not in LABEL_MODES:
            raise ValueError(f"meta_label_mode {self.label_mode!r}, not one of {LABEL_MODES}")
        self.after_find = self.label_mode == "after_find"
        self._reset()

    def _reset(self) -> None:
        self.acc = None
        self.alpha_acc = None
        self.rows = 0
        self.rows_total = 0
        self.lifetimes = 0
        # the end penalty's gradient summed over every row run, and its rows
        self.pen_acc = None
        self.pen_rows = 0
        self.stats: dict[str, list] = {"outer": [], "outer_last": [], "outer_earlier": [],
                                       "inner_first": [], "inner_last": [],
                                       "inner_steps": [], "inner_skipped": [],
                                       "inner_grad_norm": [], "rows_diverged": [],
                                       "whh_end": [], "pen_end": [], "arenas_found": []}

    def describe(self) -> str:
        i = self.inner
        pen = "off"
        if self.whh_end_coef or self.whh_start_coef:
            pen = (f"{self.whh_end_coef:g} at the lifetime's end and {self.whh_start_coef:g} "
                   f"at the start, times relu(sigma - {self.whh_sigma_max:g})^2")
        return (f"meta-training: inner {i['config_id']} (lr {i['lr']:g}, clip "
                f"{i['max_grad_norm']:g}, Adam betas {i['betas']} eps {i['eps']:g}, "
                f"grid {i['grid']['name']} v{i['grid']['version']}), outer Adam at lr "
                f"{self.cfg.ppo.lr:g} clip {self.max_grad_norm:g}, first-order, "
                f"per-weight lr {'on' if self.per_weight else 'off'}, recurrent-weight "
                f"penalty {pen}, inner labels {self.label_mode}")

    # -- the inner loop ------------------------------------------------------

    def alpha(self) -> dict | None:
        if self.log_alpha is None:
            return None
        return {n: t.detach().exp() for n, t in self.log_alpha.items()}

    def new_optimizer(self, theta: dict) -> RowAdam:
        i = self.inner
        return RowAdam(theta, lr=i["lr"], betas=i["betas"], eps=i["eps"],
                       max_grad_norm=i["max_grad_norm"], alpha=self.alpha())

    def inner_step(self, theta: dict, opt: RowAdam, trial,
                   skip: torch.Tensor | None = None) -> tuple[dict, dict]:
        """One cloning step of every row that has a labelled step in
        ``trial`` (``_trial``'s tuple) and is not in ``skip`` (rows set
        aside). Returns the new weights and the step's per-row loss, grad
        norm, which rows stepped, and which came out of the step with
        weights that are not finite (``diverged``)."""
        obs, labels, mask, n_alive = trial[:4]
        msum = mask.sum(1)
        active = msum > 0
        if skip is not None:
            active = active & ~skip.to(active.device)
        leaves = {n: t.detach().requires_grad_(True) for n, t in theta.items()}
        # Unvalidated: a skipped row's weights may not be finite, and rows are
        # separate in the forward, the clip and the step.
        with _unvalidated():
            sums = self.policy.nll_sums(leaves, obs.unsqueeze(1), labels.unsqueeze(1),
                                        mask.unsqueeze(1), self.inner["speed_weight"],
                                        alive=_alive(n_alive, obs.shape[1]).unsqueeze(1))[:, 0]
        loss = sums / msum.to(sums.dtype).clamp_min(1.0)
        if not bool(active.any()):
            return theta, {"loss": loss.detach(), "active": active,
                           "grad_norm": torch.zeros_like(loss),
                           "diverged": torch.zeros_like(active)}
        grads = torch.autograd.grad(loss.sum(), [leaves[n] for n in ADAPTED])
        new, norms = opt.step(theta, dict(zip(ADAPTED, grads)), active)
        R = active.shape[0]
        fin = torch.ones_like(active)
        for v in new.values():
            fin = fin & torch.isfinite(v).reshape(R, -1).all(1)
        return new, {"loss": loss.detach(), "active": active, "grad_norm": norms,
                     "diverged": ~fin}

    def run_inner(self, theta: dict, trials: list, kinds, opt: RowAdam | None = None):
        """The inner loop on recorded trials: a step after each FIRST and
        FOLLOW_UP trial. Returns the adapted weights and the steps' stats."""
        from hopfield_nav.rollout.lifetime import RETURN

        opt = opt or self.new_optimizer(theta)
        steps = []
        for tr, kind in zip(trials, kinds):
            if int(kind) == RETURN:
                continue
            theta, st = self.inner_step(theta, opt, tr)
            steps.append(st)
        return theta, steps, opt

    def run_lifetime(self, collector, agent, envs, offsets, *, n_envs: int, iters,
                     epsilon: float, update_idx: int = 0, h0=None,
                     teacher_beta: float | None = None, teacher_noise_deg: float = 30.0,
                     k: int | None = None):
        """One lifetime of R rows (the collector's batch) over
        ``envs[:n_envs]`` in block order, with the inner steps; then the
        outer gradient at the adapted weights. See the module docstring."""
        from hopfield_nav.rollout.lifetime import RETURN, block_order, trial_kinds

        if agent is not self.policy.agent:
            raise ValueError("run_lifetime drives the agent this trainer was built on")
        if h0 is not None:
            raise ValueError("the meta-trained agent's state resets every trial")
        if not k:
            raise ValueError("the inner loop runs block order (k trials per new arena)")
        if len(envs) < n_envs:
            raise ValueError(f"a lifetime of {n_envs} arenas needs as many envs, got "
                             f"{len(envs)}")
        R = int(collector.B)
        order = block_order(n_envs, k)
        kinds = trial_kinds(order)
        theta0 = self.policy.stack(R)
        theta = theta0
        opt = self.new_optimizer(theta)
        rows_agent = RowsAgent(self.policy, theta, theta0=theta0)
        fired = [None] * n_envs
        # after_find (round 6): whether each row has arrived at arena j's goal
        # in one of its new-arena trials, kept beside fired[j]
        found = [None] * n_envs
        rollouts, trials, steps, inner_masks = [], [], [], []
        for t, j in enumerate(order):
            env = envs[j]
            was_active = getattr(env, "goals_active", True)
            env.goals_active = True
            try:
                r = collector.collect_rollout(
                    env, rows_agent, [None] * R, allow_store=True, h_rnn=None,
                    env_offset=offsets[j], update_idx=update_idx, epsilon_now=epsilon,
                    goal_in_memory_init=False, ends_on_goal=True, task_mode=True,
                    store_fired_init=fired[j], freeze_done_state=True,
                    teacher_beta=teacher_beta, teacher_noise_deg=teacher_noise_deg)
            finally:
                env.goals_active = was_active
            fired[j] = r.store_fired_final
            rollouts.append(r)
            tr = _trial(r)
            # The outer loss reads the oracle's mask (``trials``); under
            # after_find the inner step reads B25's kept mask, which zeroes a
            # row until its own first arrival in the arena. A RETURN trial
            # takes no step, so it neither masks nor finds.
            inner_tr = tr
            if self.after_find and int(kinds[t]) != RETURN:
                inner_tr, found[j] = _after_find(r, tr, found[j])
            trials.append(tr)
            inner_masks.append(inner_tr[2])
            # A row set aside during the trial holds the starting weights.
            theta = rows_agent.params
            if int(kinds[t]) != RETURN:
                prev = theta
                theta, st = self.inner_step(theta, opt, inner_tr, skip=rows_agent.diverged)
                bad = st["diverged"]
                if bool(bad.any()):
                    # The rows' last finite weights, which set_aside keeps for
                    # the penalty before it gives them the starting weights.
                    theta = {n: torch.where(bad.view(-1, *([1] * (v.dim() - 1))), prev[n], v)
                             for n, v in theta.items()}
                rows_agent.params = theta
                if bool(bad.any()):
                    rows_agent.set_aside(bad)
                    theta = rows_agent.params
                steps.append(st)
        keep = ~rows_agent.diverged
        outer = self.outer_gradient(theta, trials, order, opt, keep=keep)
        self._note(steps, outer, keep)
        if self.after_find:
            # each row's share of the lifetime's arenas it found, over the
            # rows not set aside
            got = torch.stack([f.to(torch.bool) if f is not None
                               else torch.zeros(R, dtype=torch.bool, device=keep.device)
                               for f in found], dim=1).float().mean(1)
            self.stats["arenas_found"].extend(got[keep.to(got.device)].cpu().tolist())
        # Every row's recurrent matrix at the lifetime's end; a row set aside
        # at its last finite weights.
        w_end = theta[WHH].detach()
        if rows_agent.whh_last is not None:
            w_end = torch.where(rows_agent.diverged.view(-1, 1, 1), rows_agent.whh_last, w_end)
        sigma_end = self.end_penalty(w_end)
        if self.records is not None:
            self.records.append({
                "order": list(order), "diverged": rows_agent.diverged.cpu(),
                "theta0": {n: v.detach().cpu() for n, v in theta0.items()},
                "theta": {n: v.detach().cpu() for n, v in theta.items()},
                "trials": [tuple(x.detach().cpu() for x in tr) for tr in trials],
                # the masks the inner steps read (after_find: B25's kept ones)
                "inner_masks": [m.detach().cpu() for m in inner_masks],
                "steps": [{k2: v.detach().cpu() for k2, v in st.items()} for st in steps],
                "outer": {k2: (v.detach().cpu() if torch.is_tensor(v) else v)
                          for k2, v in outer.items() if k2 != "grads"},
                "whh_end": w_end.cpu(), "whh_sigma_end": sigma_end.cpu()})
        return rollouts, order

    def end_penalty(self, w_end: torch.Tensor) -> torch.Tensor:
        """The end penalty of one lifetime: each row's recurrent matrix at
        the lifetime's end ``w_end`` (R, H, H), a row set aside at its last
        finite weights. Adds each row's gradient (taken at ``w_end``, so
        first-order for the start) to the update's sum over every row run,
        and its sigma and penalty to the stats; returns sigma (R,). With the
        coefficient 0, only sigma is computed."""
        pen, grad, sigma = whh_penalty(w_end, self.whh_end_coef, self.whh_sigma_max)
        if self.whh_end_coef:
            g = grad.double().sum(0)
            self.pen_acc = g if self.pen_acc is None else self.pen_acc + g
        self.pen_rows += int(w_end.shape[0])
        self.stats["whh_end"].extend(sigma.cpu().tolist())
        self.stats["pen_end"].extend(pen.cpu().tolist())
        return sigma

    # -- the outer loss ------------------------------------------------------

    @staticmethod
    def arena_weights(trials: list, order) -> torch.Tensor:
        """(R, n_trials): the weight of each trial's sum of masked NLL in a
        row's outer loss, the mean over arenas of each arena's masked mean
        over its trials. An arena with no labelled step in any of a row's
        trials drops out of that row's mean."""
        order = [int(j) for j in order]
        msum = torch.stack([tr[2].sum(1) for tr in trials], dim=1).double()   # (R, n)
        arenas = sorted(set(order))
        R, n = msum.shape
        w = torch.zeros(R, n, dtype=torch.float64, device=msum.device)
        per = []
        for a in arenas:
            cols = [t for t, j in enumerate(order) if j == a]
            per.append(msum[:, cols].sum(1))
        per = torch.stack(per, dim=1)                                          # (R, A)
        n_ok = (per > 0).sum(1).clamp_min(1).double()
        for ai, a in enumerate(arenas):
            cols = [t for t, j in enumerate(order) if j == a]
            den = per[:, ai]
            wa = torch.where(den > 0, 1.0 / (den.clamp_min(1.0) * n_ok),
                             torch.zeros_like(den))
            w[:, cols] = wa.unsqueeze(1)
        return w

    def outer_gradient(self, theta: dict, trials: list, order, opt: RowAdam,
                       keep: torch.Tensor | None = None) -> dict:
        """Each row's outer loss at its adapted weights and its gradient,
        added to the update's sum over rows. Rows outside ``keep`` (rows
        set aside) are left out of both, and so is a row whose outer loss or
        gradient is not finite (its adapted weights blow up on an earlier
        trial's replay): ``dropped`` counts those. Returns the losses of the
        rows that count."""
        dev = next(iter(theta.values())).device
        dt = next(iter(theta.values())).dtype
        self.lifetimes += 1
        rows_run = int(next(iter(theta.values())).shape[0])
        self.rows_total += rows_run
        n_arenas = len(set(int(j) for j in order))
        dir_sum = opt.dir_sum
        if keep is not None and not bool(keep.all()):
            idx = torch.nonzero(keep).flatten()
            theta = {n: v[idx.to(v.device)] for n, v in theta.items()}
            trials = [tuple(x[idx.to(x.device)] for x in tr) for tr in trials]
            if dir_sum is not None:
                dir_sum = {n: v[idx.to(v.device)] for n, v in dir_sum.items()}
            if not idx.numel():
                empty = torch.zeros(0, dtype=torch.float64, device=dev)
                return {"loss": empty, "loss_last": empty, "n_arenas": n_arenas,
                        "dropped": 0, "rows_run": rows_run}
        w = self.arena_weights(trials, order).to(dev)
        last = max(int(j) for j in order)
        leaves = {n: t.detach().requires_grad_(True) for n, t in theta.items()}
        acc = {n: torch.zeros_like(t) for n, t in theta.items()}
        R = w.shape[0]
        loss = torch.zeros(R, dtype=torch.float64, device=dev)
        loss_last = torch.zeros_like(loss)
        for c0 in range(0, len(trials), OUTER_CHUNK):
            chunk = trials[c0:c0 + OUTER_CHUNK]
            L = max(int(tr[0].shape[1]) for tr in chunk)
            D = int(chunk[0][0].shape[2])
            obs = torch.zeros(R, len(chunk), L, D, dtype=chunk[0][0].dtype, device=dev)
            labels = torch.zeros(R, len(chunk), L, 2, dtype=chunk[0][1].dtype, device=dev)
            mask = torch.zeros(R, len(chunk), L, dtype=chunk[0][2].dtype, device=dev)
            alive = torch.zeros(R, len(chunk), L, dtype=torch.bool, device=dev)
            for i, (o, lab, m, n_alive) in enumerate(chunk):
                n = o.shape[1]
                obs[:, i, :n] = o
                labels[:, i, :n] = lab
                mask[:, i, :n] = m
                alive[:, i] = _alive(n_alive, L)
            with _unvalidated():
                sums = self.policy.nll_sums(leaves, obs, labels, mask,
                                            self.inner["speed_weight"], alive=alive)
            wc = w[:, c0:c0 + len(chunk)].to(sums.dtype)
            part = (sums * wc).sum(1)
            grads = torch.autograd.grad(part.sum(), [leaves[n] for n in ADAPTED])
            for n, g in zip(ADAPTED, grads):
                acc[n] += g
            loss += part.detach().double()
            in_last = torch.tensor([int(order[c0 + i]) == last for i in range(len(chunk))],
                                   device=dev)
            loss_last += (sums.detach() * wc.detach() * in_last).sum(1).double()
        # Rows are separate in every computation above, so a row that is not
        # finite leaves the others untouched and can be dropped here.
        fin = torch.isfinite(loss)
        for n in ADAPTED:
            fin = fin & torch.isfinite(acc[n]).reshape(R, -1).all(1)
        if not bool(fin.all()):
            acc = {n: v[fin] for n, v in acc.items()}
            loss, loss_last = loss[fin], loss_last[fin]
            if dir_sum is not None:
                dir_sum = {n: v[fin.to(v.device)] for n, v in dir_sum.items()}
        # Update sums over rows (mean taken in outer_step).
        if self.acc is None:
            self.acc = {n: torch.zeros_like(t[0], dtype=torch.float64) for n, t in theta.items()}
        for n in ADAPTED:
            self.acc[n] += acc[n].double().sum(0)
        if self.per_weight:
            if self.alpha_acc is None:
                # log alpha's own shape, (1, ...): one alpha shared by the rows
                self.alpha_acc = {n: torch.zeros_like(self.log_alpha[n], dtype=torch.float64)
                                  for n in ADAPTED}
            alpha = self.alpha()
            for n in ADAPTED:
                ga = -(acc[n] * alpha[n].to(dt) * dir_sum[n])
                self.alpha_acc[n] += ga.double().sum(0, keepdim=True)
        self.rows += int(fin.sum())
        return {"loss": loss, "loss_last": loss_last, "n_arenas": n_arenas,
                "dropped": int((~fin).sum()), "rows_run": rows_run}

    def _note(self, steps: list, outer: dict, keep: torch.Tensor | None = None) -> None:
        """The lifetime's stats, over the rows in ``keep`` (``outer`` holds
        those rows only)."""
        kept = None if keep is None else keep.cpu()
        self.stats["rows_diverged"].append(
            (0 if kept is None else int((~kept).sum())) + int(outer.get("dropped", 0)))
        loss = outer["loss"]
        n_ar = max(int(outer["n_arenas"]), 1)
        self.stats["outer"].extend(loss.cpu().tolist())
        # loss_last carries 1/n_arenas of the last arena's mean; the earlier
        # arenas share the rest.
        last = (outer["loss_last"] * n_ar).cpu()
        self.stats["outer_last"].extend(last.tolist())
        if n_ar > 1:
            earlier = ((loss - outer["loss_last"]) * n_ar / (n_ar - 1)).cpu()
            self.stats["outer_earlier"].extend(earlier.tolist())
        if steps:
            act = torch.stack([s["active"].cpu() for s in steps], 1)          # (R, S)
            losses = torch.stack([s["loss"].cpu() for s in steps], 1)
            norms = torch.stack([s["grad_norm"].cpu() for s in steps], 1)
            if kept is not None:
                act, losses, norms = act[kept], losses[kept], norms[kept]
        if steps and act.shape[0] and self.after_find:
            # Under after_find a row steps only from its first find on, so its
            # first active slot still holds the start: the first and last
            # losses are at the row's first and last active slots, over the
            # rows that stepped (a masked slot's loss is 0, not a loss).
            S = act.shape[1]
            slot = torch.arange(S).expand_as(act)
            first = torch.where(act, slot, torch.full_like(slot, S)).min(1).values
            last = torch.where(act, slot, torch.full_like(slot, -1)).max(1).values
            rows_ = torch.nonzero(act.any(1)).flatten()
            self.stats["inner_first"].extend(losses[rows_, first[rows_]].tolist())
            self.stats["inner_last"].extend(losses[rows_, last[rows_]].tolist())
        elif steps and act.shape[0]:
            self.stats["inner_first"].extend(losses[:, 0].tolist())
            self.stats["inner_last"].extend(losses[:, -1].tolist())
        if steps and act.shape[0]:
            self.stats["inner_steps"].extend(act.sum(1).tolist())
            self.stats["inner_skipped"].append(int((~act).sum()))
            self.stats["inner_grad_norm"].extend(norms[act].tolist())

    def outer_step(self, optimizer) -> dict:
        """One step of the starting weights on the mean over the update's
        surviving rows of their outer gradients; returns the update's stats
        for the log. The losses, inner steps and grad norms are means over
        the surviving rows (``SURVIVOR_MEANS``, named ``*_surv``), reported
        beside ``rows_kept`` of ``rows_total``. ``inner_loss_first_surv`` is
        each row's loss at its first inner step (the starting weights on its
        first new-arena trial) and ``inner_loss_last_surv`` its loss at its
        last step slot, computed before that step is applied (with k = 10 at
        2 arenas: the weights after 19 steps, on trial 20). Under after_find
        both are at the row's first and last active slots, over the rows
        that stepped: a row's first active slot is its first find's trial,
        still at the starting weights. ``arenas_found_surv`` (after_find
        only) is the mean share of a lifetime's arenas whose goal a row found
        in a new-arena trial, over the rows not set aside.
        ``inner_skipped_surv`` is not a mean: it is the number of step slots
        the surviving rows did not step, summed over them (the logged name
        stays); under after_find a masked slot counts. An update with no surviving
        row counts in ``dead_updates``, the updates in a row with every row
        set aside, which ``raise_if_dead`` reads; without the recurrent-weight
        penalty it takes no step (``outer_skipped``).

        The penalty (round 5, off by default) adds to the outer gradient of
        the recurrent matrix: ``meta_whh_end_coef`` times the mean over every
        row run in the update (rows set aside included, at their last finite
        weights) of the gradient of relu(sigma - sigma_max)^2 at the row's
        end weights, and ``meta_whh_start_coef`` times the same gradient at
        the start. Both enter before the clip. An update with no surviving
        row then steps only the recurrent matrix, on the penalty's gradient
        (through the outer Adam, so with that matrix's stored momentum), if
        that gradient is not zero; the other weights get no gradient and do
        not move. ``WHH_STATS`` are logged with or without the penalty."""
        if not self.lifetimes:
            raise RuntimeError("outer_step before any lifetime of this update")
        out = {}
        pen_grad, whh = self._penalty_grad()
        skipped = not self.rows and pen_grad is None
        if skipped:
            # every row of the update was set aside and no penalty: no step
            gn = torch.zeros(())
        else:
            gn = self._step_start(optimizer, pen_grad)
        if self.rows:
            self.dead_updates = 0
        else:
            self.dead_updates += 1
        if self.per_weight and self.rows:
            la = [self.log_alpha[n] for n in ADAPTED]
            for n, t in zip(ADAPTED, la):
                t.grad = (self.alpha_acc[n] / self.rows).to(t.dtype)
            out["alpha_grad_norm"] = float(torch.nn.utils.clip_grad_norm_(
                la, self.max_grad_norm))
            self.alpha_opt.step()
            self.alpha_opt.zero_grad(set_to_none=True)
            with torch.no_grad():
                out["log_alpha_mean"] = float(torch.cat(
                    [t.reshape(-1) for t in la]).mean())

        def mean(xs):
            return float(np.mean(xs)) if len(xs) else float("nan")

        s = self.stats
        out = {"rows_total": float(self.rows_total), "rows_kept": float(self.rows),
               "rows_diverged": float(sum(s["rows_diverged"])),
               "outer_skipped": float(skipped), "dead_updates": float(self.dead_updates),
               "outer_loss_surv": mean(s["outer"]),
               "outer_last_arena_surv": mean(s["outer_last"]),
               "outer_earlier_arenas_surv": mean(s["outer_earlier"]),
               "inner_loss_first_surv": mean(s["inner_first"]),
               "inner_loss_last_surv": mean(s["inner_last"]),
               "inner_steps_surv": mean(s["inner_steps"]),
               "inner_skipped_surv": float(sum(s["inner_skipped"])),
               "inner_grad_norm_surv": mean(s["inner_grad_norm"]),
               "grad_norm": float(gn), **whh, **out}
        if self.after_find:
            # round 6: each surviving row's share of its lifetime's arenas
            # whose goal it found in a new-arena trial, the update's mean
            out["arenas_found_surv"] = mean(s["arenas_found"])
        self._reset()
        return out

    def _penalty_grad(self) -> tuple[torch.Tensor | None, dict]:
        """The penalty's gradient on the start's recurrent matrix (None when
        the penalty is off or its gradient is zero) and ``WHH_STATS``."""
        w0 = dict(self.policy.agent.named_parameters())[WHH].detach()
        pen0, g0, s0 = whh_penalty(w0, self.whh_start_coef, self.whh_sigma_max)
        ends = [x for x in self.stats["whh_end"] if math.isfinite(x)]
        pen_end = float(np.mean(self.stats["pen_end"])) if self.stats["pen_end"] else 0.0
        stats = {"whh_sigma_start": float(s0),
                 "whh_sigma_end_mean": float(np.mean(ends)) if ends else float("nan"),
                 "whh_sigma_end_max": float(np.max(ends)) if ends else float("nan"),
                 "whh_penalty": pen_end + float(pen0)}
        grad = None
        if self.whh_end_coef and self.pen_acc is not None and self.pen_rows:
            grad = self.pen_acc / self.pen_rows
        if self.whh_start_coef:
            g0 = g0.double()
            grad = g0 if grad is None else grad + g0
        if grad is not None and not bool(grad.abs().sum() > 0):
            grad = None
        return grad, stats

    def _step_start(self, optimizer, pen_grad: torch.Tensor | None = None) -> torch.Tensor:
        """One step of the starting weights on the mean of the outer
        gradients over the update's surviving rows (``self.rows``, the rows
        kept), plus the penalty's gradient on the recurrent matrix
        (``pen_grad``) if any, clipped; returns the norm before the clip.
        The penalty enters before the clip, so the clip bounds the sum.
        With no surviving row only the recurrent matrix gets a gradient, the
        penalty's: every other weight keeps ``grad`` None, so Adam leaves
        it, and its moments, as they were (a zero gradient would still move
        it on its stored momentum)."""
        named = dict(self.policy.agent.named_parameters())
        for n, p in named.items():
            p.grad = None
        params = [named[n] for n in ADAPTED]
        for n, p in zip(ADAPTED, params):
            if self.rows:
                g = self.acc[n] / self.rows
            elif n == WHH and pen_grad is not None:
                g = torch.zeros_like(p, dtype=torch.float64)
            else:
                continue
            if n == WHH and pen_grad is not None:
                g = g + pen_grad.to(g.device)
            p.grad = g.to(p.dtype)
        gn = torch.nn.utils.clip_grad_norm_(params, self.max_grad_norm)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        return gn

    def end_update(self, save_dir: str, *, update: int, cum_env_steps: int, env_steps: int,
                   arenas: int, losses: dict) -> dict:
        """``train_navigate``'s report of an update: the line (every
        update), the record in ``<save_dir>/meta.jsonl``, and the extras the
        heartbeat carries (``heartbeat``)."""
        rec = record(update=update, cum_env_steps=cum_env_steps, env_steps=env_steps,
                     arenas=arenas, losses=losses)
        print(format_line(rec), flush=True)
        append(save_dir, rec)
        return heartbeat(rec)

    def raise_if_dead(self) -> None:
        """Fail the run (FloatingPointError, which the store records as the
        run's failure) once ``dead_limit`` updates in a row had every row set
        aside. Without the recurrent-weight penalty such an update takes no
        outer step, so the starting weights stay as they were and every later
        lifetime starts where these diverged; with it, the penalty's steps
        alone did not bring a row back."""
        if self.dead_updates >= self.dead_limit:
            penalty = bool(self.whh_end_coef or self.whh_start_coef)
            what = ("only the recurrent-weight penalty stepped the start, and no row "
                    "survived" if penalty else
                    "so no outer step was taken and the starting weights did not change")
            raise FloatingPointError(
                f"meta-training: every row of the last {self.dead_updates} updates was "
                f"set aside (its state, inner step or outer loss stopped being finite), "
                f"{what}; the run stops after {self.dead_limit} such updates in a row "
                "(analysis/paper_memory/meta.py, DEAD_UPDATES)")

    # -- resume --------------------------------------------------------------

    def state_dict(self) -> dict:
        """What a checkpoint and the resume point keep: the inner learner's
        record, the updates in a row without an outer step, and with
        per-weight lrs, log alpha and its optimizer."""
        out = {"inner": dict(self.inner), "per_weight_lr": self.per_weight,
               "dead_updates": int(self.dead_updates)}
        if self.per_weight:
            out["log_alpha"] = {n: t.detach().cpu() for n, t in self.log_alpha.items()}
            out["alpha_opt"] = self.alpha_opt.state_dict()
        return out

    def load_state_dict(self, state: dict) -> None:
        if state.get("inner") != self.inner:
            raise ValueError(f"the saved meta-training's inner learner is "
                             f"{state.get('inner')}, this run's {self.inner}")
        if bool(state.get("per_weight_lr")) != self.per_weight:
            raise ValueError("the saved meta-training and this run disagree on "
                             "--meta_per_weight_lr")
        self.dead_updates = int(state.get("dead_updates", 0))
        if self.per_weight:
            with torch.no_grad():
                for n, t in self.log_alpha.items():
                    t.copy_(state["log_alpha"][n].to(t.device))
            self.alpha_opt.load_state_dict(state["alpha_opt"])


# ---------------------------------------------------------------------------
# The per-update record
# ---------------------------------------------------------------------------

def record(*, update: int, cum_env_steps: int, env_steps: int, arenas: int,
           losses: dict) -> dict:
    """One update of a meta-training for ``<save_dir>/meta.jsonl``: the
    update's counters, the arenas per lifetime, and ``outer_step``'s stats
    (with the trainer's lr)."""
    return {"update": int(update), "cum_env_steps": int(cum_env_steps),
            "env_steps": int(env_steps), "n_arenas": int(arenas),
            **{k: float(v) for k, v in losses.items()}}


def format_line(rec: dict) -> str:
    """The record on one line, printed every update: the surviving rows
    first, then the means over them."""
    kept, total = int(rec["rows_kept"]), int(rec["rows_total"])
    if rec["outer_skipped"]:
        step = "SKIPPED, no row left"
        if rec["dead_updates"] > 1:
            step += f" ({int(rec['dead_updates'])} updates in a row)"
    else:
        step = f"grad_norm={rec['grad_norm']:.3f}"
    surv = " ".join(f"{k[:-len('_surv')]}={rec[k]:.3f}" for k in SURVIVOR_MEANS)
    whh = ""
    if "whh_sigma_start" in rec:
        whh = (f" | W_hh sigma: start={rec['whh_sigma_start']:.3f} end over all {total} "
               f"rows mean={rec['whh_sigma_end_mean']:.3f} max={rec['whh_sigma_end_max']:.3f}"
               f" penalty={rec['whh_penalty']:.4g}")
    if "arenas_found_surv" in rec:
        whh += f" | after_find: arenas found={rec['arenas_found_surv']:.3f}"
    return (f"  u{rec['update']} meta: arenas={rec['n_arenas']} rows kept {kept} of {total} "
            f"(set aside {int(rec['rows_diverged'])}) | outer step: {step} | means over "
            f"the {kept} surviving rows: {surv}{whh}")


def append(save_dir: str, rec: dict) -> str:
    """Append ``rec`` as one JSON line to ``<save_dir>/meta.jsonl``."""
    import json
    import os

    os.makedirs(save_dir, exist_ok=True)
    path = os.path.join(save_dir, RECORD_NAME)
    with open(path, "a") as fh:
        fh.write(json.dumps(rec, sort_keys=True) + "\n")
    return path


def read(path) -> list[dict]:
    """The records of a ``meta.jsonl`` in update order, the last one written
    for each update. A link that starts from a resume point runs the updates
    after it again and appends their records again, so the file can hold an
    update more than once; the last record is the one the run went on from
    (as B16's ``lifetime_ppo.read``). A record a link wrote after its last
    resume point, for an update the run never reached again (it ended
    sooner, by a person's finish or a stop), stays in the result: its
    update is past the run's final one, and the run did not go on from it."""
    import json

    by_update: dict[int, dict] = {}
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if line:
                rec = json.loads(line)
                by_update[int(rec["update"])] = rec
    return [by_update[u] for u in sorted(by_update)]


def heartbeat(rec: dict) -> dict:
    """What a meta-training adds to its heartbeat (the store's
    heartbeat.json, beside ``n_arenas``): the update's surviving rows and
    rows set aside, whether its outer step was skipped, and how many updates
    in a row were."""
    return {"meta_rows_kept": int(rec["rows_kept"]),
            "meta_rows_total": int(rec["rows_total"]),
            "meta_rows_diverged": int(rec["rows_diverged"]),
            "meta_outer_skipped": int(rec["outer_skipped"]),
            "meta_dead_updates": int(rec["dead_updates"])}


# ---------------------------------------------------------------------------
# Gate G1: the inner loop against B11's learner
# ---------------------------------------------------------------------------

def row_batches(record: dict, row: int) -> list[tuple[int, object]]:
    """One row's inner-step batches from a lifetime record, as B11's adapter
    builds them (``CloneBatch`` of one sequence cut to the row's own alive
    steps), with the arena of each: [(arena, CloneBatch)] in trial order,
    the new-arena trials only, with the masks the inner steps read
    (``inner_trials``)."""
    from hopfield_nav.continual.policy_io import CloneBatch
    from hopfield_nav.rollout.lifetime import RETURN, trial_kinds

    out = []
    kinds = trial_kinds(record["order"])
    for (obs, labels, mask, n_alive), j, kind in zip(inner_trials(record), record["order"],
                                                     kinds):
        if int(kind) == RETURN:
            continue
        n = max(int(n_alive[row]), 1)
        out.append((int(j), CloneBatch(obs=obs[row:row + 1, :n].clone(),
                                       teacher_move_action=labels[row:row + 1, :n].clone(),
                                       move_label_mask=mask[row:row + 1, :n].clone(),
                                       initial_h=None)))
    return out


def b11_adapted(agent, inner: dict, batches: list, *, theta0_row: dict,
                dtype=torch.float64, device="cpu", method_seed: int = 0,
                n_tasks: int = 10) -> dict:
    """The weights B11's learner ends at on one row's batches: a copy of
    ``agent`` with the row's starting weights, in ``dtype``, through
    ``method_grid.runner_for`` (the grid configuration ``inner`` records)
    and ``CloneLearner``'s rule (no update on a batch without a labelled
    step), with block_start at each new arena."""
    import copy

    from analysis.paper_memory.inweights_adapter import flatten_rnns

    from pathlib import Path

    f = Path(inner["grid"]["file"])
    grid = method_grid.load(f if f.is_absolute() else method_grid.REPO / f)
    if method_grid.grid_record(grid, inner["config_id"]) != inner["grid"]:
        raise ValueError("the grid file changed since the inner learner was recorded")
    config = next(c for c in grid["configs"] if c["id"] == inner["config_id"])
    a = copy.deepcopy(agent).to(device=device, dtype=dtype)
    with torch.no_grad():
        named = dict(a.named_parameters())
        for n, v in theta0_row.items():
            named[n].copy_(v.to(device=device, dtype=dtype))
    policy, runner = method_grid.runner_for(config, a, seed=method_seed, n_tasks=n_tasks,
                                            grid=grid)
    flatten_rnns(policy)
    policy.eval()
    block = None
    for j, b in batches:
        if j != block:
            if block is not None:
                runner.block_end(block)
            runner.block_start(j)
            block = j
        if float(b.move_label_mask.sum()) == 0.0:
            continue
        b = b.to(device)
        b.obs = b.obs.to(dtype)
        b.teacher_move_action = b.teacher_move_action.to(dtype)
        b.move_label_mask = b.move_label_mask.to(dtype)
        runner.learn(b, j)
    named = dict(policy.named_parameters())
    return {n: named[n].detach().clone() for n in ADAPTED}


def compare_weights(a: dict, b: dict, lr: float) -> dict:
    """Largest absolute difference over the adapted weights, its ratio to
    one step's size (the lr), the share of entries that differ at all and by
    more than 1% of the lr, and the difference's L2 norm over all of them."""
    worst, n_diff, n_pct, n_all, sq = 0.0, 0, 0, 0, 0.0
    for n in ADAPTED:
        x, y = a[n].detach().double().cpu(), b[n].detach().double().cpu()
        d = (x - y).abs()
        worst = max(worst, float(d.max()))
        n_diff += int((d > 0).sum())
        n_pct += int((d > 0.01 * float(lr)).sum())
        n_all += d.numel()
        sq += float((d * d).sum())
    return {"max_abs": worst, "max_over_lr": worst / float(lr),
            "frac_differing": n_diff / max(n_all, 1),
            "frac_over_pct_lr": n_pct / max(n_all, 1), "l2": sq ** 0.5}


def g1_rows(trainer: MetaTrainer, record: dict, *, dtype=torch.float64,
            device="cpu") -> list[dict]:
    """Gate G1 on one recorded lifetime, per row: the inner loop replayed
    from the record in ``dtype`` (``run_inner`` on the recorded trials)
    against B11's learner in ``dtype`` on the same batches, both from the
    row's starting weights. Also the live run's adapted weights (the
    trainer's own dtype) against B11's learner in that dtype and against the
    replay, and, as the yardstick for those, B11's learner in the live dtype
    against itself in ``dtype``: how far rounding alone moves one learner."""
    from hopfield_nav.rollout.lifetime import trial_kinds

    agent = trainer.policy.agent
    inner = trainer.inner
    R = next(iter(record["theta0"].values())).shape[0]
    kinds = trial_kinds(record["order"])
    theta0 = {n: v.to(device=device, dtype=dtype) for n, v in record["theta0"].items()}
    trials = [tuple(x.to(device) for x in tr) for tr in inner_trials(record)]
    # The stacked forward computes in the weights' dtype (inputs are cast),
    # so the trainer's own policy replays in float64 from float64 weights.
    theta_rep, _, _ = trainer.run_inner(theta0, trials, kinds)
    live_dtype = next(iter(record["theta"].values())).dtype
    out = []
    for r in range(R):
        batches = row_batches(record, r)
        t0r = {n: v[r] for n, v in record["theta0"].items()}
        ref = b11_adapted(agent, inner, batches, theta0_row=t0r, dtype=dtype, device=device)
        ref_live = b11_adapted(agent, inner, batches, theta0_row=t0r, dtype=live_dtype,
                               device=device)
        out.append({
            "row": r,
            "steps": sum(1 for _, b in batches if float(b.move_label_mask.sum()) > 0),
            "replay_vs_b11": compare_weights({n: v[r] for n, v in theta_rep.items()}, ref,
                                             inner["lr"]),
            "live_vs_b11": compare_weights({n: v[r] for n, v in record["theta"].items()},
                                           ref_live, inner["lr"]),
            "live_vs_replay": compare_weights({n: v[r] for n, v in record["theta"].items()},
                                              {n: v[r] for n, v in theta_rep.items()},
                                              inner["lr"]),
            "b11_live_vs_b11": compare_weights(ref_live, ref, inner["lr"]),
            "moved": compare_weights({n: v[r] for n, v in record["theta"].items()}, t0r,
                                     inner["lr"])})
    return out


# ---------------------------------------------------------------------------
# The meta-protocol driver: B11's in-weights driver on a meta-trained start
# ---------------------------------------------------------------------------

def _parent_config(pretraining: str | None, run_id: str, checkpoint: str | None):
    from . import protocol as P

    if pretraining is None:
        raise P.ProtocolError(f"{run_id}: a meta-protocol test names its parent: "
                              "--pretraining <training id>@<label>")
    parent = P.resolve_parent(run_id, pretraining=pretraining, checkpoint=checkpoint)
    tc = parent.manifest.get("config")
    if not isinstance(tc, dict):
        raise P.ProtocolError(f"{run_id}: the parent {parent.training}'s manifest holds no "
                              "config")
    return parent, tc


def driver_args_for(run_id: str, *, checkpoint: str | None, pretraining: str | None,
                    driver_args=()) -> list[str]:
    """``driver_args`` checked for a meta-protocol run and completed: the
    parent must be a meta-training of this module without per-weight lrs,
    and a naive test runs the parent's inner learner (filled in when no
    ``--grid-config`` is given; any other naive configuration is refused)."""
    from . import protocol as P
    from . import store

    rid = store.parse_run_id(run_id)
    if store.model_family(rid.model) != FAMILY:
        raise P.ProtocolError(f"{run_id}: this driver runs the meta-learned agent, not "
                              f"{store.model_family(rid.model)!r}")
    parent, tc = _parent_config(pretraining, run_id, checkpoint)
    inner_id = tc.get("meta_inner_config") or ""
    if not inner_id:
        raise P.ProtocolError(f"{run_id}: the parent {parent.training} was not meta-trained "
                              "(its config has no meta_inner_config)")
    if tc.get("meta_per_weight_lr"):
        raise P.ProtocolError(f"{run_id}: the parent {parent.training} meta-trained "
                              "per-weight inner lrs, which B11's learner cannot run")
    args = list(driver_args)
    token = rid.model.split("-")[1] if "-" in rid.model else ""
    if token == "naive":
        given = None
        for i, a in enumerate(args):
            if a == "--grid-config" and i + 1 < len(args):
                given = args[i + 1]
            elif a.startswith("--grid-config="):
                given = a.split("=", 1)[1]
        if rid.grid is not None:
            raise P.ProtocolError(f"{run_id}: a naive test of a meta-trained start runs the "
                                  f"parent's inner learner {inner_id}, not a grid point")
        if given is None:
            args += ["--grid-config", inner_id]
        elif given != inner_id:
            raise P.ProtocolError(f"{run_id}: --grid-config {given}, but the parent "
                                  f"meta-trained with {inner_id}; plain steps at test are "
                                  "the inner learner's")
        # Round 6: the labels too. The method token sits between the family
        # and the parent's name (naive, or naive-af under B25's after_find).
        from . import contract
        name = store.parse_run_id(parent.training).model.split("-")[1:]
        parts = rid.model.split("-")
        method = "-".join(parts[1:len(parts) - len(name)])
        mode = contract.split_label_mode(method)[1]
        want = tc.get("meta_label_mode") or "oracle"
        if mode != want:
            raise P.ProtocolError(f"{run_id}: the method {method!r} tests with label mode "
                                  f"{mode!r}, but the parent {parent.training} meta-trained "
                                  f"its inner loop under {want!r}; plain steps at test are "
                                  "the inner learner's")
    return args


def plan_fields(run_id: str, *, checkpoint: str | None = None,
                pretraining: str | None = None, stream: int, protocol_seed: int,
                n_arenas: int, episodes: int, driver_args=()) -> dict:
    """The launcher's plan of a meta-protocol run: B11's ``plan_fields``
    with ``driver_args_for``'s checks and default."""
    from . import inweights_adapter as IW

    args = driver_args_for(run_id, checkpoint=checkpoint, pretraining=pretraining,
                           driver_args=driver_args)
    return IW.plan_fields(run_id, checkpoint=checkpoint, pretraining=pretraining,
                          stream=stream, protocol_seed=protocol_seed, n_arenas=n_arenas,
                          episodes=episodes, driver_args=args)


def main(argv: list[str] | None = None) -> int:
    """``python -m analysis.paper_memory.meta``: B11's driver command line
    (``inweights_adapter.main``) for a meta-protocol run."""
    from . import inweights_adapter as IW
    from . import paths

    argv = list(sys.argv[1:] if argv is None else argv)
    args, _ = IW.build_parser().parse_known_args(argv)
    fixed = {"--run-id", "--checkpoint", "--pretraining", "--stream", "--protocol-seed",
             "--n-arenas", "--episodes", "--log"}
    driver_args, i = [], 0
    while i < len(argv):
        a = argv[i]
        if a.split("=", 1)[0] in fixed:
            i += 1 if "=" in a else 2
            continue
        driver_args.append(a)
        i += 1
    driver_args = driver_args_for(args.run_id, checkpoint=args.checkpoint,
                                  pretraining=args.pretraining, driver_args=driver_args)
    t0 = time.time()
    m = IW.iw_run(args.run_id, checkpoint=args.checkpoint, pretraining=args.pretraining,
                  stream=args.stream, protocol_seed=args.protocol_seed,
                  n_arenas=args.n_arenas, episodes=args.episodes, driver_args=driver_args,
                  log=args.log)
    print(f"[meta] {m['run_id']}  {m['status']}  env_steps={m['env_steps']}  "
          f"wall={time.time() - t0:.1f}s  dir={paths.run_dir(m['run_id'])}", flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    from . import inweights_adapter as IW
    p = IW.build_parser()
    p.prog = "python -m analysis.paper_memory.meta"
    return p


__all__ = ["ADAPTED", "DEAD_UPDATES", "DEFAULT_INNER_CONFIG", "FAMILY", "LABEL_MODES",
           "MetaTrainer", "NOT_ADAPTED", "RECORD_NAME", "RowAdam", "RowsAgent",
           "SUPERVISED_FLAGS", "SURVIVOR_MEANS", "StackedPolicy", "append", "b11_adapted",
           "check", "compare_weights", "driver_args_for", "format_line", "g1_rows",
           "heartbeat", "inner_learner", "inner_trials", "main", "plan_fields", "problems",
           "read", "record", "row_batches"]

if __name__ == "__main__":
    sys.exit(main())
