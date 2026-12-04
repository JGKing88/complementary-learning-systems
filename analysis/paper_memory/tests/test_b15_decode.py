"""B15: the aided arm's decode pretraining on xi, its handoff to the lifetimes
stage, and the --load_checkpoint fork onto --arena_stream (paper memory
runbook D6 and section 4.4).

The fast tests run on CPU without a scaffold: the synthetic input against the
collector's layout and the agent's xi slice, the draws, the handoff of the
pretrained weights at hidden 512 and 2048, the validator and the fork's
union check. The slow tests run tiny models end to end through
``train_navigate`` on CPU: a fork onto a stream builds the world a fresh
stream run builds, decode pretraining writes a zero-update checkpoint that
the lifetimes stage loads without reinitialising anything, and a pretraining
cut by a link exit continues bit for bit.
"""
from __future__ import annotations

import copy
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from analysis.paper_memory.tests.fixtures_b4b5 import repo_contract  # noqa: F401
from hopfield_nav.config import TrainConfig
from hopfield_nav.memory import backend as mb
from hopfield_nav.policy import channels
from hopfield_nav.policy.agent import compute_input_dim
from hopfield_nav.policy.memory_agent import build_agent
from hopfield_nav.tests.fixtures import make_stub_cfg
from hopfield_nav.training import decode_pretrain as dp
from hopfield_nav.training.stages import parse_schedule
from hopfield_nav.training.synth_decode import Synth
from hopfield_nav.training.world_setup import (SYNTHETIC_DOMAIN_KEY,
                                               inherited_synthetic_domain,
                                               stream_fork_absorb)
from hopfield_nav.world import generate
from hopfield_nav.world.domains import AnyCells, Rect
from hopfield_nav.world.spec import GeneratedSplit

REPO_ROOT = Path(__file__).resolve().parents[3]
CPU = torch.device("cpu")
LAMBDAS = [7, 9]
NPOS = 63
SIZE = 8
SUP = parse_schedule("lifetime:10,envs=10,k=10,sup=1,beta=0")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _cfg(*, xi=True, xi_last=False, grid=False, D=24, hidden=16, obs=None):
    """The in-context agent's inputs (view, current and previous reward,
    previous action and displacement, xi), a three-layer GRU and the
    displacement head, on a 63 x 63 stub scaffold."""
    cfg = make_stub_cfg(movement_mode="continuous", input_hopfield_signal=False,
                        input_prev_reward=True, input_prev_action=True,
                        input_sensory=True)
    cfg.vectorhash.lambdas = list(LAMBDAS)
    cfg.vectorhash.Npos = NPOS
    if obs is not None:
        cfg.env.observation_size = obs
    cfg.env.size = SIZE
    cfg.env.goal_radius = 1.0
    a = cfg.agent
    a.memory_backend = "none"
    a.input_prev_displacement = True
    a.input_encoded_state = xi
    a.encoded_state_unit_var = xi
    a.encoded_state_last = xi_last
    a.encoded_state_dim = D if xi else 0
    if grid:
        a.input_grid_code = True
        a.grid_code_dim = mb.grid_code_dim(cfg)
        a.grid_lambdas = list(LAMBDAS)
    a.hidden_size = hidden
    a.num_rnn_layers = 3
    a.rnn_cell = "gru"
    a.aux_disp_weight = 2.0
    return cfg


def _field(D, seed=0):
    rng = np.random.default_rng(seed)
    return SimpleNamespace(
        Npos=NPOS, encoded_Phi=rng.standard_normal((NPOS, NPOS, D)).astype(np.float32))


FULL = (0, 0, NPOS - SIZE, NPOS - SIZE)


def _offset(specs, name):
    o = 0
    for s in specs:
        if s.name == name:
            return o
        o += s.width
    raise KeyError(name)


class _Refused(Exception):
    pass


def _refuse(msg):
    raise _Refused(msg)


def _pre_cfg():
    """A decode pretraining config the validator accepts."""
    cfg = TrainConfig()
    cfg.agent.memory_backend = "none"
    cfg.agent.aux_disp_weight = 2.0
    cfg.agent.input_encoded_state = True
    cfg.env_generator = True
    cfg.place_region = "rect:0,0,858,1716"
    cfg.decode_pretrain_steps = 10
    return cfg


def _old_batch(s, B, T, noise_lo=30.0, noise_hi=120.0):
    """``Synth.batch`` as it was before B15 (worktree-pm-wave1 at 1771f63)."""
    d, S = s.device, s.size
    off = torch.randint(0, s.npos - S, (B, 2), device=d)
    goal = torch.randint(0, S, (B, 2), device=d).float()
    pos = torch.rand(B, 2, device=d) * (S - 1)
    sigma = (torch.rand(B, device=d) * (noise_hi - noise_lo) + noise_lo) * math.pi / 180
    prev_r = torch.zeros(B, device=d)
    prev_a = torch.zeros(B, 2, device=d)
    prev_d = torch.zeros(B, 2, device=d)
    known = torch.zeros(B, dtype=torch.bool, device=d)
    first = torch.zeros(B, dtype=torch.bool, device=d)
    D = sum(sp.width for sp in s.specs)
    obs = torch.zeros(B, T, D, device=d)
    tgt = torch.zeros(B, T, 2, device=d)
    msk = torch.zeros(B, T, device=d)
    fst = torch.zeros(B, T, device=d)
    for t in range(T):
        if t > 0 and t % s.visit == 0:
            pos = torch.rand(B, 2, device=d) * (S - 1)
            prev_r.zero_(); prev_a.zero_(); prev_d.zero_()
            first = known.clone()
        cell = torch.round(pos).long().clamp(0, S - 1)
        at = (pos - goal).norm(dim=-1) <= s.radius
        cur_r = torch.where(at, torch.full_like(prev_r, s.goal_reward),
                            torch.full_like(prev_r, -s.time_pen))
        vals = {"current_reward": cur_r[:, None], "prev_reward": prev_r[:, None],
                "prev_action": prev_a, "prev_displacement": prev_d,
                "grid_code": s.code(off[:, 0] + cell[:, 0], off[:, 1] + cell[:, 1])}
        o = 0
        for sp in s.specs:
            if sp.name in vals:
                obs[:, t, o:o + sp.width] = vals[sp.name]
            o += sp.width
        tgt[:, t] = (goal - pos) / 10.0
        msk[:, t] = known.float()
        fst[:, t] = (first & known).float()
        first = torch.zeros_like(first)
        to = goal - pos
        ang = torch.atan2(to[:, 1], to[:, 0]) + torch.randn(B, device=d) * sigma
        a = 0.9 * torch.stack([torch.cos(ang), torch.sin(ang)], -1)
        new = (pos + a).clamp(0, S - 1)
        moved = torch.where(at[:, None], torch.zeros_like(a), new - pos)
        tele = torch.rand(B, 2, device=d) * (S - 1)
        pos = torch.where(at[:, None], tele, new)
        first = at & known | at
        known = known | at
        prev_r, prev_a, prev_d = cur_r, a, moved
    return obs, tgt, msk, fst


# ---------------------------------------------------------------------------
# The synthetic input's layout
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("xi,xi_last,grid", [
    (True, False, False),    # the aided arm: xi where the main arm has it
    (True, True, False),     # xi last (B9's placement)
    (True, False, True),     # xi and the grid code
    (False, False, True),    # the grid fallback (D6)
])
def test_synth_input_is_the_collectors_layout(xi, xi_last, grid):
    """Every synthetic step is what ``channels.build_policy_input`` assembles
    from the same values with a zero view, at the widths the collector and the
    trainer use, and xi is the scaffold's raw code at the agent's cell, in the
    columns the agent scales."""
    D = 24
    cfg = _cfg(xi=xi, xi_last=xi_last, grid=grid, D=D)
    field = _field(D)
    synth = Synth(cfg, CPU, size=SIZE, visit=10, place_bounds=FULL,
                  xi=dp.xi_table(field, FULL, SIZE, CPU) if xi else None)
    obs_w = cfg.env.observation_size
    specs = channels.channel_specs(cfg.agent, D, obs_w)   # the collector's call
    assert synth.specs == specs
    width = compute_input_dim(cfg.agent, D, obs_w)       # the trainer's
    assert sum(s.width for s in synth.specs) == width
    seen = []
    values = synth._values

    def spy(*args):
        v = values(*args)
        seen.append(({k: x.clone() for k, x in v.items()},
                     args[4].clone(), args[5].clone()))
        return v

    synth._values = spy
    B, T = 3, 25
    obs, tgt, msk, fst = synth.batch(B, T, generator=torch.Generator().manual_seed(0))
    assert obs.shape == (B, T, width) and len(seen) == T
    for t, (v, gx, gy) in enumerate(seen):
        full = dict(v, sensory=torch.zeros(B, obs_w))
        assert torch.equal(obs[:, t], channels.build_policy_input(specs, full)), t
        if xi:
            want = torch.from_numpy(field.encoded_Phi[gx.numpy(), gy.numpy()])
            assert torch.equal(v["encoded_state"], want), t
    agent = build_agent(cfg, width, specs=specs)
    if xi:
        a = _offset(specs, "encoded_state")
        assert agent._xi_slice == (a, a + D)
        assert (a == width - D) == xi_last
    _, _, _, _, feats = agent(obs, return_features=True)
    assert agent.goal_disp_head(feats).shape == (B, T, 2)


@pytest.mark.parametrize("hidden", [512, 2048])
def test_pretrained_weights_load_strictly_into_the_lifetimes_agent(hidden):
    """At the real widths (xi 1024, view 60): the pretraining's agent and the
    lifetimes stage's agent have the same tensors, so the fork's strict load
    leaves none missing, none unused and none at its initial value; the view
    columns stay zero."""
    D, obs_w = 1024, 60
    cfg = _cfg(xi=True, D=D, hidden=hidden, obs=obs_w)
    synth = Synth(cfg, CPU, size=SIZE, visit=10, place_bounds=FULL,
                  xi=dp.xi_table(_field(D), FULL, SIZE, CPU))
    specs = channels.channel_specs(cfg.agent, D, obs_w)
    width = compute_input_dim(cfg.agent, D, obs_w)
    assert width == 1 + 1 + D + 2 + 2 + obs_w == 1090
    torch.manual_seed(0)
    pre = build_agent(cfg, width, specs=specs)
    with torch.no_grad():
        pre.encoded_state_scale.fill_(0.5)      # stands in for the trainer's scale
    opt = torch.optim.Adam(pre.parameters(), lr=1e-2)
    obs, tgt, _, _ = synth.batch(2, 6, generator=torch.Generator().manual_seed(0))
    _, _, _, _, feats = pre(obs, return_features=True)
    ((pre.goal_disp_head(feats) - tgt) ** 2).mean().backward()
    opt.step()
    cols = dp.zero_view_columns(pre, specs)
    assert cols == (1 + 1 + D + 2 + 2, width)
    sd = pre.state_dict()
    assert float(sd["rnn.weight_ih_l0"][:, cols[0]:cols[1]].abs().sum()) == 0.0
    life_cfg = copy.deepcopy(cfg)
    torch.manual_seed(1)
    life = build_agent(life_cfg, width, specs=specs)
    differs = [k for k, v in life.state_dict().items() if not torch.equal(v, sd[k])]
    assert "rnn.weight_hh_l2" in differs and "goal_disp_head.weight" in differs
    res = life.load_state_dict(sd, strict=True)
    assert not res.missing_keys and not res.unexpected_keys
    for k, v in life.state_dict().items():
        assert torch.equal(v, sd[k]), k
    assert (life.rnn.hidden_size, life.rnn.num_layers, life.rnn.input_size) == (
        hidden, 3, width)
    assert life.goal_disp_head is not None


def test_synth_refusals():
    D = 24
    xi = dp.xi_table(_field(D), FULL, SIZE, CPU)
    with pytest.raises(ValueError, match="needs xi's table"):
        Synth(_cfg(D=D), CPU, size=SIZE)
    with pytest.raises(ValueError, match="encoded_state_dim is 32"):
        Synth(_cfg(D=32), CPU, size=SIZE, xi=xi, place_bounds=FULL)
    cfg = _cfg(D=D)
    cfg.agent.input_hopfield_signal = True
    with pytest.raises(ValueError, match="hopfield_signal"):
        Synth(cfg, CPU, size=SIZE, xi=xi, place_bounds=FULL)
    cfg = _cfg(D=D)
    cfg.agent.movement_mode = "discrete"
    with pytest.raises(ValueError, match="discrete"):
        Synth(cfg, CPU, size=SIZE, xi=xi, place_bounds=FULL)
    small = dp.xi_table(_field(D), (0, 0, 10, 10), SIZE, CPU)
    with pytest.raises(ValueError, match="reach beyond"):
        Synth(_cfg(D=D), CPU, size=SIZE, xi=small, place_bounds=(0, 0, 20, 10))
    with pytest.raises(ValueError, match="no goal cells"):
        Synth(_cfg(D=D), CPU, size=SIZE, xi=xi, place_bounds=FULL, goal_cells=[])


def test_synth_draws_keep_to_bounds_goal_cells_margin_and_speed():
    D = 8
    bounds = (0, 0, 40, NPOS - SIZE)
    avoid = [((20, 20), SIZE), ((50, 5), SIZE), ((10, 60), SIZE)]   # the last wraps
    goal_cells = [(1, 1), (2, 5), (6, 6)]
    margin = 3
    synth = Synth(_cfg(D=D), CPU, size=SIZE, visit=20,
                  xi=dp.xi_table(_field(D), bounds, SIZE, CPU), place_bounds=bounds,
                  goal_cells=goal_cells, avoid=avoid, margin=margin, period=NPOS,
                  speed=(0.5, 1.0))
    gen = torch.Generator().manual_seed(1)
    off = synth._offsets((3000,), gen)
    assert int(off[:, 0].min()) >= 0 and int(off[:, 0].max()) <= 40
    assert int(off[:, 1].min()) >= 0 and int(off[:, 1].max()) <= NPOS - SIZE
    for o in off.tolist():
        for bo, bs in avoid:
            assert generate.toroidal_gap(tuple(o), SIZE, bo, bs, NPOS) >= margin
    # The vectorised check is the generator's toroidal_gap.
    raw = torch.stack([torch.randint(0, 41, (2000,), generator=gen),
                       torch.randint(0, NPOS - SIZE + 1, (2000,), generator=gen)], -1)
    want = [any(generate.toroidal_gap(tuple(o), SIZE, bo, bs, NPOS) < margin
                for bo, bs in avoid) for o in raw.tolist()]
    assert synth._too_close(raw).tolist() == want
    assert 0 < sum(want) < len(want)
    goals = synth._goals((500,), gen)
    assert {tuple(int(v) for v in g) for g in goals.tolist()} == set(goal_cells)
    obs, tgt, msk, fst = synth.batch(64, 60, generator=gen)
    a = _offset(synth.specs, "prev_action")
    n = obs[..., a:a + 2].norm(dim=-1)
    n = n[n > 0]
    assert float(n.min()) >= 0.5 - 1e-5 and float(n.max()) <= 1.0 + 1e-5
    assert float(n.min()) < 0.6 and float(n.max()) > 0.9


def test_synth_without_the_new_arguments_draws_what_it_drew_before():
    """The grid-code callers (idea 3's pretraining and rehearsal) pass none of
    B15's arguments and get the same sequences from the same global seed."""
    synth = Synth(_cfg(xi=False, grid=True), CPU, size=SIZE, visit=10)
    torch.manual_seed(3)
    want = _old_batch(synth, 4, 30)
    torch.manual_seed(3)
    got = synth.batch(4, 30)
    for w, g in zip(want, got):
        assert torch.equal(w, g)


def test_synth_batch_with_a_generator_is_reproducible_and_leaves_the_global_stream():
    synth = Synth(_cfg(D=8), CPU, size=SIZE, visit=10, place_bounds=FULL,
                  xi=dp.xi_table(_field(8), FULL, SIZE, CPU), avoid=[((20, 20), SIZE)],
                  margin=2, speed=(0.5, 1.0))
    state = torch.get_rng_state()
    a = synth.batch(4, 30, generator=torch.Generator().manual_seed(5))
    b = synth.batch(4, 30, generator=torch.Generator().manual_seed(5))
    assert torch.equal(torch.get_rng_state(), state)
    for x, y in zip(a, b):
        assert torch.equal(x, y)


def test_evaluate_scores_one_fixed_batch():
    D = 8
    cfg = _cfg(D=D)
    synth = Synth(cfg, CPU, size=SIZE, visit=20, place_bounds=FULL,
                  xi=dp.xi_table(_field(D), FULL, SIZE, CPU), speed=(0.5, 1.0))
    specs = channels.channel_specs(cfg.agent, D, cfg.env.observation_size)
    agent = build_agent(cfg, compute_input_dim(cfg.agent, D, cfg.env.observation_size),
                        specs=specs)
    agent.train()
    state = torch.get_rng_state()
    a = dp.evaluate(agent, synth, 16, 60, seed=0)
    b = dp.evaluate(agent, synth, 16, 60, seed=0)
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    assert agent.training and torch.equal(torch.get_rng_state(), state)
    assert set(a) == {"all", "first_step"}
    assert a["all"]["n"] > a["first_step"]["n"] > 0
    assert set(a["all"]) == {"r2", "mse_cells2", "dir_err_deg", "dir_err_median_deg",
                             "n", "n_far"}


# ---------------------------------------------------------------------------
# The validator
# ---------------------------------------------------------------------------

def test_check_accepts_the_aided_arms_pretraining():
    dp.check(_pre_cfg(), SUP, _refuse)
    cfg = _pre_cfg()
    cfg.agent.input_encoded_state = False
    cfg.agent.input_grid_code = True                # the fallback (D6)
    dp.check(cfg, SUP, _refuse)


@pytest.mark.parametrize("breaks,needle", [
    (lambda c: setattr(c.agent, "aux_disp_weight", 0.0), "--aux_disp_weight > 0"),
    (lambda c: setattr(c.agent, "memory_backend", "hopfield"), "no memory module"),
    (lambda c: setattr(c.agent, "input_encoded_state", False), "position code"),
    (lambda c: setattr(c, "warm_start_controller", "x.pt"), "two different starts"),
    (lambda c: setattr(c, "ckpt_step_targets", [1000]), "--ckpt_step_targets"),
    (lambda c: setattr(c, "stop_at_last_step_target", True),
     "--stop_at_last_step_target"),
    (lambda c: setattr(c, "env_generator", False), "--env_generator"),
    (lambda c: setattr(c, "place_region", "anywhere"), "rect:X0,Y0,W,H"),
    (lambda c: setattr(c, "decode_pretrain_batch", 0),
     "--decode_pretrain_batch must be at least 1"),
    (lambda c: setattr(c, "decode_pretrain_lr", 0.0), "positive"),
    (lambda c: setattr(c, "decode_pretrain_exclude_streams",
                       ["/nonexistent/stream_9.jsonl.gz"]), "no sidecar"),
])
def test_check_refuses(breaks, needle):
    cfg = _pre_cfg()
    breaks(cfg)
    with pytest.raises(_Refused, match=re.escape(needle)):
        dp.check(cfg, SUP, _refuse)


def test_check_refuses_knobs_without_a_pretraining():
    dp.check(TrainConfig(), SUP, _refuse)
    cfg = TrainConfig()
    cfg.decode_pretrain_batch = 128
    with pytest.raises(_Refused, match="act only with"):
        dp.check(cfg, SUP, _refuse)


def test_check_on_a_fork_resets_inherited_knobs_and_refuses_typed_ones():
    cfg = _pre_cfg()
    cfg.decode_pretrain_batch = 64
    dp.check(cfg, SUP, _refuse, load_checkpoint="parent.pt", typed={"lr"})
    assert not dp.active(cfg)
    for k, v in dp.DEFAULTS.items():
        assert getattr(cfg, k) == v, k
    with pytest.raises(_Refused, match="--decode_pretrain_steps start a fresh"):
        dp.check(_pre_cfg(), SUP, _refuse, load_checkpoint="parent.pt",
                 typed={"decode_pretrain_steps"})


# ---------------------------------------------------------------------------
# The parent a fork names
# ---------------------------------------------------------------------------

def test_note_parent_names_the_file_a_symlink_resolves_to(tmp_path):
    from hopfield_nav.training import inweights
    real = tmp_path / "pre" / "navigate_final.pt"
    real.parent.mkdir()
    real.write_bytes(b"pretrained")
    link = tmp_path / "parent.pt"
    link.symlink_to(real)
    cfg = TrainConfig()
    assert dp.note_parent(cfg, {dp.RECORD_KEY: {}}, str(link)) is True
    assert cfg.decode_pretrain_parent == os.path.realpath(real)
    assert cfg.decode_pretrain_parent_sha256 == inweights.file_sha256(str(real))
    other = TrainConfig()
    assert dp.note_parent(other, {}, str(link)) is False
    assert other.decode_pretrain_parent is None


def test_a_fork_of_a_checkpoint_that_is_no_pretraining_clears_the_inherited_parent(
        pm_root, repo_contract):
    """The reviewer's case: the s43 aided run launched with --load_checkpoint
    at the s42 aided run's navigate_final.pt. That parent's config names the
    real pretraining with a matching sha256; the fork loaded trained aided
    weights, so it names no pretraining, and the contract refuses it as an
    aided training."""
    from dataclasses import asdict
    from analysis.paper_memory import contract
    from analysis.paper_memory.tests.fixtures_b4b5 import train_config
    from hopfield_nav.evaluation.checkpoint_io import cfg_from_checkpoint
    aided_s42 = train_config("ictx", "xi-aided")
    keys = {m.key for m in contract.mismatches("ictx-aided-train", "xi-aided", aided_s42)}
    assert "decode_pretrain_parent" not in keys
    assert "decode_pretrain_parent_sha256" not in keys
    cfg = cfg_from_checkpoint(copy.deepcopy(aided_s42))
    assert cfg.decode_pretrain_parent == aided_s42["decode_pretrain_parent"]
    parent = {"config": aided_s42, "agent_state_dict": {}}       # no decode record
    path = "/store/T4-ictx-gru512-xi-aided-s42/ckpts/navigate_final.pt"
    assert dp.note_parent(cfg, parent, path) is False
    assert (cfg.decode_pretrain_parent, cfg.decode_pretrain_parent_sha256) == (None, None)
    keys = {m.key for m in contract.mismatches("ictx-aided-train", "xi-aided", asdict(cfg))}
    assert "decode_pretrain_parent" in keys


def _store_parent(tmp_path, status="complete", record=True, sha=None):
    """A decode pretraining's file and a hand-written store manifest for it."""
    from analysis.paper_memory import store
    from hopfield_nav.training import inweights
    run = tmp_path / "runs" / "smoke--T0-dec-xi-aided-s7"
    real = run / "ckpts" / "navigate_final.pt"
    real.parent.mkdir(parents=True)
    real.write_bytes(b"pretrained")
    cks = {}
    if record:
        cks["navigate_final.pt"] = {"path": str(real), "update": 0,
                                    "sha256": sha or inweights.file_sha256(str(real))}
    (run / store.MANIFEST).write_text(json.dumps(
        {"run_id": run.name, "status": status, "checkpoints": cks}))
    cfg = TrainConfig()
    dp.note_parent(cfg, {dp.RECORD_KEY: {}}, str(real))
    return cfg, {"pm_run_dir": str(run)}, real


@pytest.mark.parametrize("over,needle", [
    ({}, None),
    ({"status": "running"}, "is running, not complete"),
    ({"status": "failed"}, "is failed, not complete"),
    ({"record": False}, "recorded no sha256 for navigate_final.pt"),
    ({"sha": "0" * 64}, "which the decode pretraining's store run"),
])
def test_a_fork_reads_a_store_pretraining_only_through_its_recorded_file(
        tmp_path, over, needle):
    import hopfield_nav.train_navigate as tn
    cfg, parent_cfg, _ = _store_parent(tmp_path, **over)
    got = tn._decode_parent_problems(cfg, parent_cfg)
    if needle is None:
        assert got == []
    else:
        assert len(got) == 1 and needle in got[0], got


def test_a_fork_refuses_a_copy_of_the_recorded_file(tmp_path):
    import shutil
    import hopfield_nav.train_navigate as tn
    cfg, parent_cfg, real = _store_parent(tmp_path)
    copy = tmp_path / "copy" / "navigate_final.pt"
    copy.parent.mkdir()
    shutil.copyfile(real, copy)
    dp.note_parent(cfg, {dp.RECORD_KEY: {}}, str(copy))
    got = tn._decode_parent_problems(cfg, parent_cfg)
    assert len(got) == 1 and "is not the file the decode pretraining's store run" in got[0]


def test_a_retired_parent_fails_through_the_parser_naming_the_store_state(
        pm_root, tmp_path, capsys):
    """The store renamed the pretraining's navigate_final.pt aside when the
    pretraining started again; a fork of the old path stops with p.error
    naming the retirement, the run's status and the command to run again,
    not with torch.load's traceback."""
    from analysis.paper_memory import store
    import hopfield_nav.train_navigate as tn
    run = store.run_path("smoke--T0-dec-xi-aided-s7")
    final = run / "ckpts" / "navigate_final.pt"
    final.parent.mkdir(parents=True)
    kept = Path(f"{final}.retired.20261203T120000Z")
    kept.write_bytes(b"the old pretraining")
    (run / store.MANIFEST).write_text(json.dumps({
        "run_id": run.name, "status": "running", "checkpoints": {},
        "retired_checkpoints": [{
            "name": "navigate_final.pt", "path": str(final), "sha256": "a" * 64,
            "update": 0, "retired": "2026-12-03T12:00:00+00:00",
            "why": "a fresh start writes it again", "retired_path": str(kept)}]}))
    msg = tn._missing_parent_message(str(final), str(tmp_path / "smoke--T0-life-xi-aided-s7"))
    assert msg.startswith(f"{final} does not exist: the results store's training "
                          f"{run.name} retired it at 2026-12-03T12:00:00+00:00 "
                          f"(a fresh start writes it again), kept at {kept}.")
    assert f"{run.name} is running now." in msg
    assert "`pm plan --rerun smoke--T0-life-xi-aided-s7 --reason TEXT`" in msg
    with pytest.raises(SystemExit) as exc:
        tn.build_run(["--load_checkpoint", str(final), "--save_dir", str(tmp_path / "s")])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert f"--load_checkpoint {final} does not exist: the results store's training" in err
    assert "Traceback" not in err
    # Renamed aside with no store record, and simply missing.
    (run / store.MANIFEST).unlink()
    assert tn._missing_parent_message(str(final), None) == (
        f"{final} does not exist; it was renamed aside as {kept}, as the results store "
        "retires a checkpoint, but no store training records the retirement")
    gone = tmp_path / "gone" / "navigate_final.pt"
    assert tn._missing_parent_message(str(gone), None) == f"{gone} does not exist"


def test_a_store_fork_of_a_retired_pretraining_is_told_to_take_a_new_run_id(
        pm_root, tmp_path):
    """The store refuses `pm plan --rerun` for an aided fork whose parent
    pretraining was retired: its config names the old file's sha256, and a
    new one changes its config hash. The message says so and names a new
    model token for the new lineage; outside the store it says to run the
    command again."""
    from analysis.paper_memory import store
    import hopfield_nav.train_navigate as tn
    run = store.run_path("T4-ictx-gru512-dpre-xi-aided-s42")
    final = run / "ckpts" / "navigate_final.pt"
    final.parent.mkdir(parents=True)
    (run / store.MANIFEST).write_text(json.dumps({
        "run_id": run.name, "status": "running", "checkpoints": {},
        "contract": {"kind": "ictx-decode-pretrain"},
        "retired_checkpoints": [{
            "name": "navigate_final.pt", "path": str(final), "sha256": "a" * 64,
            "update": 0, "retired": "2026-12-03T12:00:00+00:00",
            "why": "a fresh start writes it again", "retired_path": None,
            "retired_path_note": "test"}]}))
    me = "T4-ictx-gru512-xi-aided-s43"
    msg = tn._missing_parent_message(str(final), str(tmp_path / me))
    assert msg.startswith(f"{final} does not exist: the results store's training "
                          f"{run.name} retired it")
    assert (f"{me} cannot run again under its run id: its config names the retired "
            "file's sha256") in msg
    assert f"the store refuses `pm plan --rerun {me}`" in msg
    assert "for example T4-ictx-gru512r2-dpre-xi-aided-s42" in msg
    assert "--reason TEXT" not in msg
    assert "run this command again" in tn._missing_parent_message(str(final), None)


def test_a_pretraining_fork_loads_the_bytes_it_hashed(pm_root, tmp_path):
    """The recorded sha256 is the sha256 of the weights that train: with
    decode_pretrain_parent_sha256 set, the fork reads the parent once,
    compares the hash and loads from those bytes. A file changed since
    build_run, or renamed aside, stops the run with a message."""
    import hopfield_nav.train_navigate as tn
    from hopfield_nav.training import inweights
    f = tmp_path / "pre" / "navigate_final.pt"
    f.parent.mkdir()
    torch.save({"agent_state_dict": {"w": torch.ones(2)}, dp.RECORD_KEY: {}}, f)
    cfg = TrainConfig()
    assert torch.equal(tn._load_fork_parent(str(f), cfg, "cpu")["agent_state_dict"]["w"],
                       torch.ones(2))                 # no sha256 recorded: a plain load
    cfg.decode_pretrain_parent = str(f)
    cfg.decode_pretrain_parent_sha256 = inweights.file_sha256(str(f))
    ck = tn._load_fork_parent(str(f), cfg, "cpu")
    assert torch.equal(ck["agent_state_dict"]["w"], torch.ones(2))
    torch.save({"agent_state_dict": {"w": torch.zeros(2)}, dp.RECORD_KEY: {}}, f)
    with pytest.raises(SystemExit, match="changed between the check and the load") as exc:
        tn._load_fork_parent(str(f), cfg, "cpu")
    assert cfg.decode_pretrain_parent_sha256 in str(exc.value)
    kept = Path(f"{f}.retired.20261203T120000Z")
    f.rename(kept)
    with pytest.raises(SystemExit, match=re.escape(
            f"--load_checkpoint {f} does not exist; it was renamed aside as {kept}")):
        tn._load_fork_parent(str(f), cfg, "cpu")


def test_a_pretraining_outside_the_store_has_nothing_to_check(tmp_path):
    """The store refuses one for a paper aided run at plan time; a smoke store
    run may fork it. A store pretraining without a manifest is refused."""
    import hopfield_nav.train_navigate as tn
    cfg, _, _ = _store_parent(tmp_path)
    assert tn._decode_parent_problems(cfg, {"pm_run_dir": None}) == []
    cfg.pm_run_dir = str(tmp_path / "runs" / "smoke--T0-dec-life-xi-aided-s7")
    assert tn._decode_parent_problems(cfg, {"pm_run_dir": None}) == []
    got = tn._decode_parent_problems(cfg, {"pm_run_dir": str(tmp_path / "nowhere")})
    assert len(got) == 1 and "has no readable manifest" in got[0]


def _sidecar(tmp_path, seed, **gen):
    p = tmp_path / f"stream_{seed}.jsonl.gz"
    p.write_bytes(b"")
    meta = {"base_val": [{"offset": [300, 400], "size": 20, "wall_seed": 5,
                          "goal": [7, 7]}],
            "goal_cells_val": [[7, 7]],
            "generator": {"place_region": "rect:0,0,858,1716", "env.size": 20, **gen}}
    (tmp_path / f"stream_{seed}.meta.json").write_text(json.dumps(meta))
    return str(p)


def test_check_reads_the_excluded_streams_sidecars(tmp_path):
    cfg = _pre_cfg()
    cfg.env.size = 20
    cfg.decode_pretrain_exclude_streams = [_sidecar(tmp_path, 9)]
    dp.check(cfg, SUP, _refuse)
    cfg.decode_pretrain_exclude_streams = [
        _sidecar(tmp_path, 8, place_region="rect:858,0,858,1716")]
    with pytest.raises(_Refused, match="place region"):
        dp.check(cfg, SUP, _refuse)
    cfg.decode_pretrain_exclude_streams = [_sidecar(tmp_path, 7, **{"env.size": 30})]
    with pytest.raises(_Refused, match="arena size 30"):
        dp.check(cfg, SUP, _refuse)


def test_the_displacement_target_is_the_goal_vector_only_under_sup_stages():
    cfg = _pre_cfg()
    assert dp.disp_target_is_goal_vector(cfg, SUP)
    assert not dp.disp_target_is_goal_vector(cfg, SUP + parse_schedule("explore:5"))
    cfg.agent.memory_backend = "hopfield"
    assert not dp.disp_target_is_goal_vector(cfg, SUP)


def test_exclusions_hold_out_every_named_validation_set(tmp_path):
    split = SimpleNamespace(
        domains=SimpleNamespace(place=Rect(0, 0, 858, 1716), goal=AnyCells()),
        Npos=1716, margin=80, period=1716,
        base_val=[SimpleNamespace(offset=(100, 200), size=20)],
        goal_cells_val=frozenset({(0, 0), (5, 5)}))
    cfg = _pre_cfg()
    cfg.env.size = 20
    other = _sidecar(tmp_path, 9)
    cfg.decode_pretrain_exclude_streams = [other]
    ex = dp.exclusions(cfg, split)
    assert ex["place_bounds"] == (0, 0, 838, 1696)
    assert ex["avoid"] == [((100, 200), 20), ((300, 400), 20)]
    assert ex["goal_cells_excluded"] == [(0, 0), (5, 5), (7, 7)]
    assert len(ex["goal_cells"]) == 400 - 3
    assert not set(ex["goal_cells"]) & {(0, 0), (5, 5), (7, 7)}
    assert (ex["margin"], ex["period"]) == (80, 1716)
    assert ex["sources"] == ["this run's split", os.path.abspath(other)]


def test_the_synthetic_domain_names_the_rectangle_the_decode_read(tmp_path):
    """world.json's record of the pretraining: the cells whose xi the
    sequences could read (offset bounds plus the arena size, as the xi table
    holds them), the validation arenas they kept clear of, and the recipe."""
    split = SimpleNamespace(
        domains=SimpleNamespace(place=Rect(0, 0, 858, 1716), goal=AnyCells()),
        Npos=1716, margin=80, period=1716,
        base_val=[SimpleNamespace(offset=(100, 200), size=20)],
        goal_cells_val=frozenset({(0, 0)}))
    cfg = _pre_cfg()
    cfg.env.size = 20
    cfg.save_dir = str(tmp_path / "pre")
    ex = dp.exclusions(cfg, split)
    ex["xi"] = {"origin": [0, 0], "shape": [858, 1716, 1024]}
    d = dp.synthetic_domain(cfg, ex)
    assert d["xi_cells"] == {"x": [0, 858], "y": [0, 1716]}
    assert d["place_bounds"] == [0, 0, 838, 1696] and d["arena_size"] == 20
    assert d["avoid"] == [[100, 200, 20]] and d["margin"] == 80
    assert d["goal_cells_excluded"] == [[0, 0]] and d["goal_cells"] == 399
    assert (d["code"], d["run"]) == ("xi", os.path.realpath(tmp_path / "pre"))
    assert (d["steps"], d["batch"], d["seq"], d["visit"]) == (10, 256, 400, 200)
    json.dumps(d)                                   # world.json can hold it
    cfg.agent.input_encoded_state = False           # the grid-code fallback
    ex["xi"] = None
    d = dp.synthetic_domain(cfg, ex)
    assert d["code"] == "grid" and d["xi_cells"] == {"x": [0, 858], "y": [0, 1716]}


def test_run_records_the_synthetic_domain_before_it_writes_world_json(
        monkeypatch, tmp_path):
    """The fast guard on the world.json wiring: decode_pretrain.run empties
    the used union and puts the synthetic domain in the run world's extra
    before it calls record_world, and RunWorld.record hands that extra to
    world.json's diagnostics."""
    from hopfield_nav.training import world_setup as ws
    split = SimpleNamespace(
        domains=SimpleNamespace(place=Rect(0, 0, 858, 1716), goal=AnyCells()),
        Npos=1716, margin=80, period=1716,
        base_val=[SimpleNamespace(offset=(100, 200), size=20)],
        goal_cells_val=frozenset({(0, 0)}), used={"place": {((0, 0), 20)}})
    cfg = _pre_cfg()
    cfg.env.size = 20
    cfg.save_dir = str(tmp_path / "pre")
    ex = dp.exclusions(cfg, split)
    ex.update(xi={"origin": [0, 0], "shape": [858, 1716, 1024]}, speed_range=[0.5, 1.0])
    monkeypatch.setattr(dp, "build_synth", lambda *a, **k: (
        SimpleNamespace(specs=[SimpleNamespace(width=3)]), ex))
    extra, seen = {}, []

    def record():
        seen.append((dict(split.used), copy.deepcopy(extra)))
        return {}

    agent = SimpleNamespace(rnn=SimpleNamespace(input_size=4))   # stops run() after it
    with pytest.raises(ValueError, match="3 wide but the agent's trunk reads 4"):
        dp.run(cfg, agent, None, split, "cpu", record_world=record, refresher=None,
               world_extra=extra)
    dom = dp.synthetic_domain(cfg, ex)
    assert seen == [({}, {SYNTHETIC_DOMAIN_KEY: dom})]
    got = {}

    def write(*args, extra=None, **kw):
        got["extra"] = extra
        return SimpleNamespace(summary=lambda path: {"path": path}), "world.json"

    monkeypatch.setattr(ws, "write_world_spec", write)
    rw = ws.RunWorld(worlds=[], eval_world=None, split=None, field=None, kind="declared",
                     refresher=None, preflight=None, cfg=cfg, encoder_ident={},
                     extra={SYNTHETIC_DOMAIN_KEY: dom})
    assert rw.record() == {"path": "world.json"}
    assert got["extra"] == {SYNTHETIC_DOMAIN_KEY: dom}


def test_a_descendant_inherits_the_synthetic_domain_from_its_parents_world(tmp_path):
    parent = tmp_path / "pre"
    parent.mkdir()
    dom = {"run": str(parent), "xi_cells": {"x": [0, 858], "y": [0, 1716]}}
    (parent / "world.json").write_text(json.dumps(
        {"split": {"diagnostics": {SYNTHETIC_DOMAIN_KEY: dom}}}))
    assert inherited_synthetic_domain(str(parent / "navigate_final.pt")) == dom
    assert inherited_synthetic_domain(str(parent)) == dom
    (parent / "world.json").write_text(json.dumps({"split": {"diagnostics": {}}}))
    assert inherited_synthetic_domain(str(parent / "navigate_final.pt")) is None
    assert inherited_synthetic_domain(str(tmp_path / "none" / "x.pt")) is None
    assert inherited_synthetic_domain(None) is None


# ---------------------------------------------------------------------------
# The fork onto a stream: the parent's union goes in after the draw
# ---------------------------------------------------------------------------

def _val_split():
    s = SimpleNamespace(margin=10, period=100,
                        base_val=[SimpleNamespace(offset=(50, 50), size=4, wall_seed=7)],
                        goal_cells_val=frozenset({(1, 1)}), used={})
    s.absorb_used = lambda other: GeneratedSplit.absorb_used(s, other)
    return s


def test_stream_fork_absorbs_a_parent_union_clear_of_the_validation_set():
    s = _val_split()
    parent = {"place": {((0, 0), 4), ((20, 0), 4)}, "wall": {3}, "goal": {(2, 2)},
              "size": {4}}
    stream_fork_absorb(s, parent, "p.pt")
    assert s.used["place"] == parent["place"] and s.used["goal"] == {(2, 2)}
    assert s.base_val[0].offset == (50, 50) and s.goal_cells_val == {(1, 1)}


@pytest.mark.parametrize("bad,needle", [
    ({"place": {((40, 50), 4)}}, "within margin 10"),
    ({"place": {((0, 0), 4)}, "wall": {7}}, "validation wall seeds [7]"),
    ({"goal": {(1, 1)}}, "validation goal cells [(1, 1)]"),
])
def test_stream_fork_refuses_a_parent_that_trained_on_the_validation_set(bad, needle):
    s = _val_split()
    with pytest.raises(ValueError, match=re.escape(needle)):
        stream_fork_absorb(s, bad, "p.pt")
    assert s.used == {}


# ---------------------------------------------------------------------------
# End to end (slow, CPU)
# ---------------------------------------------------------------------------

GRU3 = ["--rnn_cell", "gru", "--num_rnn_layers", "3"]


def _run(args, env, timeout=1200):
    proc = subprocess.run([sys.executable, "-m", *args], cwd=REPO_ROOT, env=env,
                          capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        pytest.fail(f"`{' '.join(args[:1])}` exited {proc.returncode}\n"
                    f"{proc.stdout[-4000:]}\n{proc.stderr[-4000:]}")
    return proc


def _refused(args, env):
    return subprocess.run([sys.executable, "-m", *args], cwd=REPO_ROOT, env=env,
                          capture_output=True, text=True, timeout=600)


def _drop(args, flag):
    """Remove ``flag`` and its values from ``args``."""
    args = list(args)
    i = args.index(flag)
    j = i + 1
    while j < len(args) and not args[j].startswith("--"):
        j += 1
    return args[:i] + args[j:]


def _ck(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def _world(run_dir):
    from hopfield_nav.world.spec import WorldSpec
    return WorldSpec.from_json(json.loads((Path(run_dir) / "world.json").read_text()))


@pytest.fixture(scope="module")
def b15_runs(tmp_path_factory):
    """A drawn run and its stream; a fresh stream run and a fork of it onto
    the stream; a decode pretraining, the same cut by a link exit and
    continued, and two lifetimes forks of it (one at lr 0)."""
    from analysis.paper_memory.stream import export, stream_path
    from analysis.paper_memory.tests.test_b13_lifetimes import _set, _stream_args
    root = tmp_path_factory.mktemp("b15")
    env = dict(os.environ, CLS_RUNS=str(root), WANDB_MODE="disabled",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               PYTHONPATH=str(REPO_ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    enc = root / "enc.pt"
    _run(["encoder_training.save_untrained_encoder", "--encoder-type", "mlp",
          "--out-dim", "8", "--hidden-dim", "32", "--num-hidden-layers", "2",
          "--gain", "5.0", "--lambdas", "11", "12", "--seed", "0", "--out", str(enc)],
         env)
    sched = "lifetime:{},envs=2,k=2,sup=1,beta=0"

    def args(save, n=2, schedule=None):
        return _stream_args(enc, schedule or sched.format(n), save) + GRU3

    _run(args(root / "drawn", 3), env)
    export(7, root / "streams", run_dir=root / "drawn", n_updates=3)
    path = str(stream_path(7, root / "streams"))
    # Seed 8's stream: the other seed the pretraining serves, whose validation
    # set it keeps clear of besides its own split's.
    _run(_set(args(root / "drawn8", 3), "--seed", "8"), env)
    export(8, root / "streams", run_dir=root / "drawn8", n_updates=3)
    other = str(stream_path(8, root / "streams"))
    stream = ["--arena_stream", path]
    out = {"root": root, "stream": path, "other": other, "env": env, "args": args}
    out["fresh"] = _run(args(root / "fresh") + stream, env)
    out["fork"] = _run(args(root / "fork") + stream
                       + ["--load_checkpoint", str(root / "fresh" / "navigate_final.pt")],
                       env)
    dec = ["--aux_disp_weight", "2", "--decode_pretrain_steps", "6",
           "--decode_pretrain_batch", "4", "--decode_pretrain_seq", "30",
           "--decode_pretrain_visit", "10", "--decode_pretrain_eval_every", "3",
           "--decode_pretrain_resume_every", "2",
           "--decode_pretrain_exclude_streams", other]

    def pre_args(save):
        return _drop(args(save), "--ckpt_step_targets") + stream + dec

    out["pre_args"] = pre_args
    out["pre"] = _run(pre_args(root / "pre"), env)
    # A link whose job ends in a minute, inside the 5 minute margin: it stops
    # after decode step 1.
    near = dict(env, SLURM_JOB_END_TIME=str(int(time.time()) + 60))
    out["pre_link1"] = _run(pre_args(root / "pre_link")
                            + ["--exit_before_slurm_end_min", "5"], near)
    out["pre_link1_files"] = sorted(p.name for p in (root / "pre_link").iterdir())
    far = dict(env, SLURM_JOB_END_TIME=str(int(time.time()) + 10 ** 6))
    out["pre_link2"] = _run(["hopfield_nav.train_navigate", "--continue_from",
                             str(root / "pre_link" / "resume" / "latest.pt")], far)
    parent = str(root / "pre" / "navigate_final.pt")
    fork = stream + ["--aux_disp_weight", "2", "--load_checkpoint", parent]
    out["aided0"] = _run(args(root / "aided0",
                              schedule="lifetime:1,envs=2,k=2,sup=1,beta=0,lr=0") + fork,
                         env)
    out["aided"] = _run(args(root / "aided") + fork, env)
    # Refused: decode pretraining with step targets; a fork typing a knob.
    out["bad_targets"] = _refused(args(root / "bad_targets") + stream + dec, env)
    out["bad_fork"] = _refused(args(root / "bad_fork") + fork
                               + ["--decode_pretrain_steps", "3"], env)
    return out


@pytest.mark.slow
def test_e2e_a_fork_onto_the_stream_builds_the_fresh_stream_runs_world(b15_runs):
    """The B9 failure (jobs 31420521, 31419048): a fork drew its split around
    the parent's union and so moved the validation arenas. Now it keeps the
    fresh run's split, trains on the same arenas, and records the parent's
    union."""
    from hopfield_nav.world.arena_stream import ARENA_HASHES_NAME, read_hash_log
    r = b15_runs
    root = r["root"]
    assert "stream fork: the split is the fresh stream run's" in r["fork"].stdout
    fresh, fork = _world(root / "fresh").split, _world(root / "fork").split
    assert fork.base_val == fresh.base_val and fork.train == fresh.train
    assert fork.goal_cells_val == fresh.goal_cells_val
    assert fork.goal_cells_train == fresh.goal_cells_train
    assert fork.used == fresh.used        # its own union is the parent's
    a = read_hash_log(root / "fresh" / ARENA_HASHES_NAME)
    b = read_hash_log(root / "fork" / ARENA_HASHES_NAME)
    assert sorted(a) == sorted(b) == [1, 2]
    for u in a:
        assert a[u]["hash"] == b[u]["hash"], u


@pytest.mark.slow
def test_e2e_decode_pretraining_writes_a_zero_update_checkpoint(b15_runs):
    r = b15_runs
    root = r["root"]
    out = r["pre"].stdout
    assert "TRAINING_DONE reason=decode_pretrain u=0 cum_env_steps=0 decode_steps=6" in out
    assert "stream lifetimes" not in out           # no update of the schedule ran
    ck = _ck(root / "pre" / "navigate_final.pt")
    assert (ck["update"], ck["cum_env_steps"], ck["cum_episodes"]) == (0, 0, 0)
    assert ck["config"]["decode_pretrain_steps"] == 6
    rec = ck["decode_pretrain"]
    assert rec["steps"] == 6 and [h["step"] for h in rec["history"]] == [3, 6]
    for h in rec["history"]:
        assert math.isfinite(h["loss"]) and h["all"]["n"] > 0
    sd = ck["agent_state_dict"]
    w = sd["rnn.weight_ih_l0"]
    c0, c1 = rec["view_columns_zeroed"]
    assert rec["input_dim"] == w.shape[1] and c1 > c0
    assert float(w[:, c0:c1].abs().sum()) == 0.0 and float(w[:, :c0].abs().sum()) > 0
    assert "encoded_state_scale" in sd and "goal_disp_head.weight" in sd
    # It trained on no arena, and its arenas kept clear of both validation
    # sets: its own split's and seed 8's stream's, which differ.
    from hopfield_nav.world.arena_stream import meta_path
    split = _world(root / "pre").split
    assert not any(split.used.values())
    val = {(tuple(v.offset), int(v.size)) for v in split.base_val}
    meta = json.loads(Path(meta_path(r["other"])).read_text())
    val8 = {(tuple(b["offset"]), int(b["size"])) for b in meta["base_val"]}
    assert val8 - val, "seed 8's validation arenas are seed 7's"
    assert {((a[0], a[1]), a[2]) for a in rec["avoid"]} == val | val8
    own = {tuple(c) for c in split.goal_cells_val}
    goal8 = {tuple(c) for c in meta["goal_cells_val"]}
    excluded = {tuple(c) for c in rec["goal_cells_excluded"]}
    assert own <= excluded and excluded <= own | goal8 and excluded - own
    assert rec["sources"] == ["this run's split", os.path.abspath(r["other"])]
    assert json.loads((root / "pre" / dp.SUMMARY_NAME).read_text())["steps"] == 6
    # world.json names the synthetic domain in place of the empty union, and
    # every descendant (the forks, the continued link) carries it.
    dom = split.diagnostics[SYNTHETIC_DOMAIN_KEY]
    (x0, y0), (nx, ny) = rec["xi"]["origin"], rec["xi"]["shape"][:2]
    assert dom["xi_cells"] == {"x": [x0, x0 + nx], "y": [y0, y0 + ny]}
    assert dom["place_bounds"] == list(rec["place_bounds"])
    assert dom["avoid"] == rec["avoid"]
    assert dom["run"] == os.path.realpath(root / "pre") and dom["steps"] == 6
    for d in ("pre_link", "aided0", "aided"):
        assert _world(root / d).split.diagnostics[SYNTHETIC_DOMAIN_KEY]["xi_cells"] \
            == dom["xi_cells"], d
    assert _world(root / "aided").split.diagnostics[SYNTHETIC_DOMAIN_KEY] == dom
    assert SYNTHETIC_DOMAIN_KEY not in _world(root / "fresh").split.diagnostics


@pytest.mark.slow
def test_e2e_decode_pretraining_link_exit_and_continue_are_bit_identical(b15_runs):
    r = b15_runs
    root = r["root"]
    first = r["pre_link1"].stdout
    assert "LINK_DONE decode_step=1 of 6" in first and "TRAINING_DONE" not in first
    assert "navigate_final.pt" not in r["pre_link1_files"]
    second = r["pre_link2"].stdout
    assert "Decode pretraining continues after step 1 of 6" in second
    assert "TRAINING_DONE reason=decode_pretrain" in second
    a, b = _ck(root / "pre" / "navigate_final.pt"), _ck(root / "pre_link" / "navigate_final.pt")
    assert a["agent_state_dict"].keys() == b["agent_state_dict"].keys()
    for k in a["agent_state_dict"]:
        assert torch.equal(a["agent_state_dict"][k], b["agent_state_dict"][k]), k

    def hist(ck):
        return [{k: v for k, v in h.items()
                 if k not in ("seconds_per_step", "max_gpu_mem_gib")}
                for h in ck["decode_pretrain"]["history"]]

    assert json.dumps(hist(a)) == json.dumps(hist(b))


@pytest.mark.slow
def test_e2e_the_lifetimes_stage_loads_the_pretraining_without_reinitialising(b15_runs):
    """At lr 0 the lifetimes fork's first checkpoint holds exactly the
    pretrained tensors, every one of them; its config names the parent and
    has the pretraining knobs back at their defaults."""
    from hopfield_nav.training import inweights
    r = b15_runs
    root = r["root"]
    parent = root / "pre" / "navigate_final.pt"
    pre = _ck(parent)["agent_state_dict"]
    u1 = _ck(root / "aided0" / "navigate_u1.pt")
    assert u1["agent_state_dict"].keys() == pre.keys()
    for k in pre:
        assert torch.equal(u1["agent_state_dict"][k], pre[k]), k
    cfg = u1["config"]
    for k, v in dp.DEFAULTS.items():
        assert cfg[k] == v, k
    assert cfg["decode_pretrain_parent"] == os.path.realpath(parent)
    assert cfg["decode_pretrain_parent_sha256"] == inweights.file_sha256(str(parent))
    assert cfg["agent"]["aux_disp_weight"] == 2.0
    out = r["aided0"].stdout
    assert f"Loaded agent state from {parent}" in out
    assert "return to their defaults" in out and "forking the decode pretraining" in out


@pytest.mark.slow
def test_e2e_a_fork_of_the_aided_run_names_no_pretraining(b15_runs, capsys):
    """A fork of the aided run's trained weights (not of the pretraining)
    clears the decode_pretrain_parent its parent's config holds."""
    import hopfield_nav.train_navigate as tn
    r = b15_runs
    root = r["root"]
    aided = root / "aided" / "navigate_final.pt"
    pre = os.path.realpath(root / "pre" / "navigate_final.pt")
    assert _ck(aided)["config"]["decode_pretrain_parent"] == pre
    capsys.readouterr()
    cfg = tn.build_run(r["args"](root / "refork")[1:]
                       + ["--arena_stream", r["stream"], "--aux_disp_weight", "2",
                          "--load_checkpoint", str(aided)])[0]
    assert (cfg.decode_pretrain_parent, cfg.decode_pretrain_parent_sha256) == (None, None)
    assert f"decode_pretrain_parent is cleared (the parent's config named {pre})" \
        in capsys.readouterr().out


@pytest.mark.slow
def test_e2e_the_aided_lifetimes_train_the_displacement_head_on_the_stream(b15_runs):
    from hopfield_nav.world.arena_stream import ARENA_HASHES_NAME, read_hash_log
    r = b15_runs
    root = r["root"]
    vals = [float(v) for v in re.findall(r"disp_loss=([-0-9.e+]+)", r["aided"].stdout)]
    assert vals and all(math.isfinite(v) for v in vals) and max(vals) > 0, \
        r["aided"].stdout[-3000:]
    a = read_hash_log(root / "fresh" / ARENA_HASHES_NAME)
    b = read_hash_log(root / "aided" / ARENA_HASHES_NAME)
    for u in (1, 2):
        assert a[u]["hash"] == b[u]["hash"], u
    assert _world(root / "aided").split.base_val == _world(root / "fresh").split.base_val


@pytest.mark.slow
def test_e2e_refusals(b15_runs):
    bad = b15_runs["bad_targets"]
    assert bad.returncode == 2, bad.stdout[-2000:] + bad.stderr[-2000:]
    assert "--ckpt_step_targets and --stop_at_last_step_target would never act" in bad.stderr
    bad = b15_runs["bad_fork"]
    assert bad.returncode == 2, bad.stdout[-2000:] + bad.stderr[-2000:]
    assert "start a fresh decode pretraining run" in bad.stderr


# ---------------------------------------------------------------------------
# Through the results store (--pm_run_dir)
# ---------------------------------------------------------------------------

# train_navigate in a child whose store counts 0 environment steps as a
# complete training's. A smoke run names no contract kind, and the store
# allows 0 only for a kind that trains nothing (store._trains_nothing), such
# as ictx-decode-pretrain. That kind pins the paper recipe (20000 steps of 256
# sequences x 400 on the 1716 scaffold), which a CPU test cannot train; the
# test after this one plans B15's paper command under it.
_ZERO_STEPS_CHILD = (
    "import runpy, sys\n"
    "import analysis.paper_memory.store as s\n"
    "s._trains_nothing = lambda kind: True\n"
    "runpy.run_module('hopfield_nav.train_navigate', run_name='__main__', "
    "alter_sys=True)\n")


@pytest.fixture
def _writable_store(pm_root):
    yield
    for dirpath, _dirs, _files in os.walk(pm_root):
        os.chmod(dirpath, os.stat(dirpath).st_mode | 0o200)


@pytest.mark.slow
def test_e2e_a_store_pretraining_ends_complete_and_a_store_fork_reads_its_file(
        b15_runs, pm_root, repo_contract, tmp_path, monkeypatch, capsys,
        _writable_store):
    """The pretraining as a store training: it starts, beats, records its
    navigate_final.pt and ends complete at 0 environment steps. A lifetimes
    fork that is itself a store run names the recorded file (through a
    symlink too) and trains to completion; a copy of the file is refused,
    and a pretraining outside the store is not checked."""
    import shutil
    from dataclasses import asdict
    import hopfield_nav.train_navigate as tn
    from analysis.paper_memory import contract, store
    r = b15_runs
    env = {k: v for k, v in r["env"].items() if not k.startswith("SLURM_")}
    env.update(PM_ROOT=str(pm_root), SLURM_JOB_ID="777")
    contract.install()

    rid = "smoke--T0-dec-xi-aided-s7"
    d = store.run_path(rid)
    argv = r["pre_args"](d / "ckpts")[1:] + ["--pm_run_dir", str(d)]
    store.plan_run(rid, "smoke", {"config": asdict(tn.build_run(argv)[0])})
    proc = subprocess.run([sys.executable, "-c", _ZERO_STEPS_CHILD, *argv],
                          cwd=REPO_ROOT, env=env, capture_output=True, text=True,
                          timeout=1200)
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    assert "TRAINING_DONE reason=decode_pretrain u=0 cum_env_steps=0" in proc.stdout
    m = store.read_manifest(rid)
    assert (m["status"], m["env_steps"]) == ("complete", 0)
    assert [h["status"] for h in m["history"]] == ["planned", "running", "complete"]
    assert m["slurm_jobs"] == ["777"]
    hb = json.loads((d / store.HEARTBEAT).read_text())
    assert (hb["state"], hb["update"], hb["env_steps"]) == ("complete", 0, 0)
    # B4/B5 round 15 item 3: the decode step, the watchdog's progress count.
    assert hb["decode_step"] == 6
    final = d / "ckpts" / "navigate_final.pt"
    rec = m["checkpoints"]["navigate_final.pt"]
    assert (rec["path"], rec["sha256"], rec["update"]) == (
        os.path.realpath(final), contract.file_sha256(final), 0)
    assert sorted(m["checkpoints"]) == ["navigate_final.pt"]
    with monkeypatch.context() as mp:
        mp.setattr(store, "_trains_nothing", lambda kind: True)
        v = store.validate(rid)
    assert v.valid, v.problems

    # The same pretraining in two links: the first, whose job ends in a minute
    # inside a 5 minute margin, stops after decode step 1 and leaves the run
    # running; the next link, another job, continues it to complete.
    lrid = "smoke--T0-dec-link-xi-aided-s7"
    ld = store.run_path(lrid)
    largv = (r["pre_args"](ld / "ckpts")[1:]
             + ["--pm_run_dir", str(ld), "--exit_before_slurm_end_min", "5"])
    store.plan_run(lrid, "smoke", {"config": asdict(tn.build_run(largv)[0])})
    proc = subprocess.run([sys.executable, "-c", _ZERO_STEPS_CHILD, *largv],
                          cwd=REPO_ROOT, capture_output=True, text=True, timeout=1200,
                          env=dict(env, SLURM_JOB_END_TIME=str(int(time.time()) + 60)))
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    assert "LINK_DONE decode_step=1 of 6" in proc.stdout
    lm = store.read_manifest(lrid)
    hb = json.loads((ld / store.HEARTBEAT).read_text())
    assert (lm["status"], lm["slurm_jobs"]) == ("running", ["777"])
    assert (hb["state"], hb["update"], hb["env_steps"]) == ("link_done", 0, 0)
    assert hb["decode_step"] == 1
    assert not (ld / "ckpts" / "navigate_final.pt").exists()
    proc = subprocess.run(
        [sys.executable, "-c", _ZERO_STEPS_CHILD, "--continue_from",
         str(ld / "ckpts" / "resume" / "latest.pt")], cwd=REPO_ROOT,
        capture_output=True, text=True, timeout=1200,
        env=dict(env, SLURM_JOB_ID="778", SLURM_JOB_END_TIME=str(int(time.time()) + 10 ** 6)))
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    assert "Decode pretraining continues after step 1 of 6" in proc.stdout
    lm = store.read_manifest(lrid)
    hb = json.loads((ld / store.HEARTBEAT).read_text())
    assert [h["status"] for h in lm["history"]] == ["planned", "running", "running",
                                                    "complete"]
    assert (lm["env_steps"], lm["slurm_jobs"]) == (0, ["777", "778"])
    assert (hb["state"], hb["update"], hb["env_steps"]) == ("complete", 0, 0)
    lfinal = ld / "ckpts" / "navigate_final.pt"
    assert lm["checkpoints"]["navigate_final.pt"]["sha256"] == contract.file_sha256(lfinal)
    a, b = _ck(final)["agent_state_dict"], _ck(lfinal)["agent_state_dict"]
    assert a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)

    fork_rid = "smoke--T0-dec-life-xi-aided-s7"
    fd = store.run_path(fork_rid)
    link = tmp_path / "parent.pt"
    link.symlink_to(final)

    def fork_argv(parent, pm=True):
        return (r["args"](fd / "ckpts")[1:]
                + ["--arena_stream", r["stream"], "--aux_disp_weight", "2",
                   "--load_checkpoint", str(parent)]
                + (["--pm_run_dir", str(fd)] if pm else []))

    cfg = tn.build_run(fork_argv(link))[0]
    assert cfg.decode_pretrain_parent == os.path.realpath(final)
    assert cfg.decode_pretrain_parent_sha256 == rec["sha256"]
    store.plan_run(fork_rid, "smoke", {"config": asdict(cfg)})
    proc = subprocess.run([sys.executable, "-m", "hopfield_nav.train_navigate",
                           *fork_argv(link)], cwd=REPO_ROOT, env=env,
                          capture_output=True, text=True, timeout=1200)
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    fm = store.read_manifest(fork_rid)
    assert fm["status"] == "complete" and fm["env_steps"] > 0
    assert fm["config"]["decode_pretrain_parent"] == os.path.realpath(final)

    # A copy of the recorded file is refused; a pretraining outside the store
    # has nothing to check (the store's plan refuses one for a paper run).
    copy = tmp_path / "copy" / "navigate_final.pt"
    copy.parent.mkdir()
    shutil.copyfile(final, copy)
    outside = tmp_path / "outside" / "navigate_final.pt"
    outside.parent.mkdir()
    ck = _ck(final)
    ck["config"]["pm_run_dir"] = None
    torch.save(ck, outside)
    capsys.readouterr()
    with pytest.raises(SystemExit) as exc:
        tn.build_run(fork_argv(copy))
    assert exc.value.code == 2
    assert "is not the file the decode pretraining's store run" in capsys.readouterr().err
    for pm in (True, False):
        assert tn.build_run(fork_argv(outside, pm=pm))[0].decode_pretrain_parent \
            == os.path.realpath(outside)


# B15's paper pretraining command: the aided lifetimes' flags of the B15
# smokes (cls_runs/smoke/pm_build/B15/common_flags.sh) at width 512, the
# contract's recipe, seed 43's stream held out. The encoder and the stream
# are the real store's; the test copies the streams into its own store.
REAL_STREAMS = Path("/orcd/pool/003/jackking/cls_runs/paper_memory/streams")
PAPER_FLAGS = [
    "--device", "cuda", "--encoder_gain", "100", "--fwhm_ratio", "0.25",
    "--lambdas", "11", "12", "13", "--Np", "400", "--static-vectorhash",
    "--size", "20", "--observation_size", "60", "--distal_amp", "1.0",
    "--wall_resolution", "4", "--movement_mode", "continuous",
    "--hopfield_mode", "continuous", "--goal_reward", "2.0", "--goal_radius", "1.0",
    "--time_penalty", "0.05", "--no-continuous_normalize", "--max_action_norm", "1.0",
    "--min_action_norm", "0.5", "--no-reset_state_on_teleport",
    "--init_log_std", "-1.8", "--no-freeze_log_std", "--no-action_squash",
    "--state_dependent_std", "--action_polar", "--init_log_kappa", "1.85",
    "--log_kappa_max", "2.5", "--init_speed_mu", "0.5", "--init_speed_nu", "3.0",
    "--novelty_reward", "0.3", "--no-novelty_anneal", "--novelty_scale_remaining",
    "--novelty_scale_cap", "10", "--revisit_penalty", "0", "--wall_penalty", "0.1",
    "--persistence_bonus", "0.20", "--no-persistence_realized", "--env_generator",
    "--place_region", "rect:0,0,858,1716", "--wall_seeds", "0,10000000",
    "--place_margin", "80", "--goal_val_frac", "0.2", "--refresh_place", "1",
    "--refresh_wall", "1", "--refresh_goal", "1",
    "--memory_backend", "none", "--no-input_hopfield_signal",
    "--no-input_goal_in_memory", "--input_sensory", "--input_prev_reward",
    "--input_prev_action", "--input_prev_displacement", "--input_encoded_state",
    "--encoded_state_unit_var", "--num_rnn_layers", "3", "--rnn_cell", "gru",
    "--aux_disp_weight", "2.0", "--batch_envs", "8", "--n_minibatches", "1",
    "--sup_epochs", "2", "--steps_per_rollout", "200", "--lr", "3e-4",
    "--num_worlds", "1", "--envs_per_world", "20", "--env_repeats", "1",
    "--schedule", "lifetime:5000,envs=10,k=10,sup=1,beta=0",
    "--lifetime_order", "stream", "--lifetime_gate", "0.9",
    "--lifetime_gate_window", "200", "--lifetime_gate_start", "2", "--ckpt_every", "0",
    "--resume_every", "2", "--exit_before_slurm_end_min", "15",
    "--stop_at_gate_n", "10", "--eval_every", "25", "--eval_scope", "navexpl",
    "--eval_max_steps", "200", "--num_val_envs", "6", "--n_val_trials", "16",
    "--val_distractors", "0", "--seed", "42", "--print_every", "1",
    "--hidden_size", "512", "--sup_accum_chunks", "1",
    "--decode_pretrain_steps", "20000", "--decode_pretrain_batch", "256",
    "--decode_pretrain_seq", "400", "--decode_pretrain_visit", "200",
    "--decode_pretrain_lr", "1e-3", "--decode_pretrain_eval_every", "500",
    "--decode_pretrain_resume_every", "1000"]


def test_b15s_paper_pretraining_plans_under_the_real_kind(pm_root, repo_contract):
    """The config train_navigate builds from B15's paper command plans under
    ictx-decode-pretrain itself, with nothing patched. The kind refuses the
    command that held out seed 44's stream as well (as the pre512 smoke did),
    and the tiny recipe a CPU test could train, so no CPU test can run a
    pretraining the kind accepts to completion and validate it."""
    from dataclasses import asdict
    import hopfield_nav.train_navigate as tn
    from analysis.paper_memory import contract, paths, store
    from analysis.paper_memory.tests.fixtures_b4b5 import agenthash_config
    enc = agenthash_config()["encoder_checkpoint"]
    names = [f"stream_{s}{x}" for s in (42, 43, 44) for x in (".jsonl.gz", ".meta.json")]
    if not os.path.isfile(enc) or not all((REAL_STREAMS / n).is_file() for n in names):
        pytest.skip("needs the real encoder and the real store's streams 42 to 44")
    paths.streams_dir().mkdir(parents=True, exist_ok=True)
    for n in names:
        shutil.copyfile(REAL_STREAMS / n, paths.streams_dir() / n)
    contract.install()
    rid = "T4-ictx-gru512-dpre-xi-aided-s42"
    d = paths.run_dir(rid)

    def fields(*extra, held=(43,)):
        argv = (["--encoder_checkpoint", enc, "--arena_stream",
                 str(contract.stream_path(42))] + PAPER_FLAGS
                + ["--decode_pretrain_exclude_streams",
                   *[str(contract.stream_path(s)) for s in held]]
                + ["--save_dir", str(d / "ckpts"), "--pm_run_dir", str(d), *extra])
        return {"config": asdict(tn.build_run(argv)[0]),
                "contract_kind": "ictx-decode-pretrain"}

    with pytest.raises(contract.ContractError, match="decode_pretrain_exclude_streams"):
        store.plan_run(rid, "training", fields(held=(43, 44)))
    with pytest.raises(contract.ContractError, match="decode_pretrain_steps"):
        store.plan_run(rid, "training", fields("--decode_pretrain_steps", "6"))
    store.plan_run(rid, "training", fields())
    m = store.read_manifest(rid)
    assert m["status"] == "planned" and m["contract"]["kind"] == "ictx-decode-pretrain"
    assert m["config"]["decode_pretrain_parent"] is None
