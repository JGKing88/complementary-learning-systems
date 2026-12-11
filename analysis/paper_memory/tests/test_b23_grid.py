"""B23: the grid-code arm (plan section 6, wave 2 priority 1).

The fast tests run on the CPU and build no scaffold field: the grid code is
a function of a cell's phases (``memory/grid_code.py``), so the real code on
lambdas 11, 12 and 13 at Npos 1716 costs a few small tables.

- The vector: ``SmoothedGridCode`` equals the rows
  ``VectorHash.precompute_encoded_phi`` hands the encoder (an identity
  encoder records them), bit for bit, and the closed form of the plan.
- The scale: ``grid_scale.unit_var_scale`` is ``xi_scale.unit_var_scale``
  run on the code, and gives unit variance per element over the region.
- The agent: the grid slice and buffer, and a forward that equals a twin
  without the flag fed the scaled input, bit for bit. noxi and xi agents
  are unchanged.
- The tables: built by the collector's lookup, equal to it bit for bit,
  refused when stale.
- The three models: the in-context adapter reads and outputs what a
  training lifetime does bit for bit (B14's harness), the meta-learned
  agent's stacked forward and inner loop match NavAgent and B11's learner
  (B17's harness), and B11's adapter ends a lifetime at the meta loop's
  weights (B17's harness, with the grid tables).
- The contract, the run ids and the transplant.

The slow test (``PM_B23_FULL=1``, about 30 GB of memory, a Slurm CPU job)
builds the real 1716 x 1716 scaffold through ``precompute_encoded_phi`` and
compares the encoder's input with the code at every cell of 600 arenas'
worth of cells, the scaffold's corners included, and reports the scale's
statistics over the training region.
"""
from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import os
import re

import numpy as np
import pytest
import torch

from analysis.paper_memory import contract, store
from analysis.paper_memory import grid_tables as GT
from analysis.paper_memory import incontext_adapter as IC
from analysis.paper_memory import inweights_adapter as IW
from analysis.paper_memory import meta as M
from analysis.paper_memory import protocol as P
from analysis.paper_memory import testsets as ts
from analysis.paper_memory import xi_tables as xt
from analysis.paper_memory.tests.fixtures_b4b5 import (  # noqa: F401 (fixture)
    iw_config, ppo_config, repo_contract, train_config)
from hopfield_nav.world.arena_stream import ArenaSpec

LAMBDAS = [11, 12, 13]
NPOS = 1716
NG = 434
FWHM = 0.25
STREAM = 42


def _code(lambdas=LAMBDAS, fwhm=FWHM, npos=NPOS):
    from hopfield_nav.memory.grid_code import SmoothedGridCode
    return SmoothedGridCode(list(lambdas), fwhm, npos)


def _closed_form(gx: int, gy: int, lambdas=LAMBDAS, fwhm=FWHM) -> np.ndarray:
    """The plan's definition, written out: per module a wrapped Gaussian bump
    of peak 1 at the phase (gx mod l, gy mod l), element i * l + j."""
    out = []
    for l in lambdas:
        sigma = l * fwhm / (2 * np.sqrt(2 * np.log(2)))
        i = np.arange(l)
        di = np.minimum(np.abs(i - gx % l), l - np.abs(i - gx % l))
        dj = np.minimum(np.abs(i - gy % l), l - np.abs(i - gy % l))
        out.append(np.exp(-0.5 * ((di[:, None] / sigma) ** 2
                                  + (dj[None, :] / sigma) ** 2)).ravel())
    return np.concatenate(out).astype(np.float32)


def _encoder_rows(lambdas, npos, fwhm=FWHM) -> np.ndarray:
    """What ``precompute_encoded_phi`` hands the encoder, as (Npos, Npos, Ng):
    the field's own code path with an identity encoder."""
    from hopfield_nav.config import VectorHashConfig
    from hopfield_nav.world.scaffold import VectorHash

    vh = VectorHash(VectorHashConfig(lambdas=list(lambdas), Npos=int(npos),
                                     static_vectorhash=True))
    vh.build_scaffold()
    vh.precompute_encoded_phi(torch.nn.Identity(), fwhm, device="cpu")
    del vh.gbook
    return vh.encoded_Phi


# ---------------------------------------------------------------------------
# The vector
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("lambdas,npos", [([3, 4, 5], 60), (LAMBDAS, 150)])
def test_the_grid_code_is_what_the_encoder_reads_bit_for_bit(lambdas, npos):
    """At every cell of the scaffold, SmoothedGridCode (the collector's
    grid_code channel) equals the row precompute_encoded_phi hands the
    encoder, float32, bit for bit; the run's lambdas at a smaller Npos run
    the same code path the 1716 x 1716 scaffold does."""
    rows = _encoder_rows(lambdas, npos)
    gx, gy = np.meshgrid(np.arange(npos), np.arange(npos), indexing="ij")
    code = _code(lambdas, FWHM, npos).at(gx, gy)
    assert code.dtype == rows.dtype == np.float32
    assert code.shape == rows.shape == (npos, npos, sum(l * l for l in lambdas))
    assert code.tobytes() == rows.tobytes()


@pytest.mark.parametrize("cell", [(0, 0), (1715, 1715), (0, 1715), (1715, 0), (5, 7),
                                  (858, 1000), (132, 156), (11 * 12 * 13 - 1, 3)])
def test_known_cells_match_the_closed_form(cell):
    """The code at a cell is the plan's closed form (float64 then float32),
    peak 1 at each module's phase."""
    g = _code().at(np.array([cell[0]]), np.array([cell[1]]))[0]
    want = _closed_form(*cell)
    assert g.shape == (NG,) and g.dtype == np.float32
    assert np.max(np.abs(g - want)) <= 3e-7      # a few float32 ulps
    off = 0
    for l in LAMBDAS:
        assert g[off + (cell[0] % l) * l + cell[1] % l] == 1.0
        off += l * l


def test_the_channel_is_the_cell_plus_offset_clipped():
    """at_local adds the arena's offset and clips to the scaffold, as
    VectorHash.get_encoded_state does."""
    code = _code()
    cells = np.array([[0, 0], [19, 19], [3, 17]])
    for off in [(0, 0), (1000, 37), (NPOS - 20, NPOS - 20), (NPOS - 10, 0)]:
        got = code.at_local(cells, off)
        want = code.at(np.clip(cells[:, 0] + off[0], 0, NPOS - 1),
                       np.clip(cells[:, 1] + off[1], 0, NPOS - 1))
        assert got.tobytes() == want.tobytes()


@pytest.mark.skipif(os.environ.get("PM_B23_FULL") != "1",
                    reason="builds the 1716 x 1716 scaffold (about 30 GB); set PM_B23_FULL=1")
def test_full_scaffold_encoder_rows_equal_the_grid_code_and_scale_stats(capsys):
    """The real scaffold: precompute_encoded_phi's encoder input at 240,000
    cells (600 random 20 x 20 arenas, the four corners' arenas among them)
    equals SmoothedGridCode bit for bit; then the scale over the training
    region (rect:0,0,858,1716) and the variance it gives."""
    from types import SimpleNamespace

    from hopfield_nav.policy import grid_scale, xi_scale

    rows = _encoder_rows(LAMBDAS, NPOS)
    code = _code()
    rng = np.random.default_rng(0)
    offs = [(0, 0), (0, NPOS - 20), (NPOS - 20, 0), (NPOS - 20, NPOS - 20)]
    offs += [tuple(int(v) for v in rng.integers(0, NPOS - 19, size=2)) for _ in range(596)]
    gx, gy = np.meshgrid(np.arange(20), np.arange(20), indexing="ij")
    n_bad = 0
    for ox, oy in offs:
        want = rows[ox:ox + 20, oy:oy + 20]
        got = code.at(gx + ox, gy + oy)
        n_bad += int(got.tobytes() != np.ascontiguousarray(want).tobytes())
    assert n_bad == 0
    del rows
    cfg = SimpleNamespace(vectorhash=SimpleNamespace(lambdas=LAMBDAS, Npos=None),
                          fwhm_ratio=FWHM, place_region="rect:0,0,858,1716")
    scale, info = grid_scale.unit_var_scale(cfg)
    st = xi_scale.element_stats(grid_scale.GridCodeField(code), info["box"])
    scaled_std = st["std"] * scale.double().numpy()
    with capsys.disabled():
        print("\n[b23-full]", json.dumps({
            "cells_compared": 400 * len(offs), "arenas": len(offs),
            "describe": grid_scale.describe(info),
            "mean_min": float(st["mean"].min()), "mean_max": float(st["mean"].max()),
            "std_min": info["std_min"], "std_max": info["std_max"],
            "scale_min": info["scale_min"], "scale_max": info["scale_max"],
            "scaled_mean_max": float((st["mean"] * scale.double().numpy()).max()),
            "scaled_std_dev_max": float(np.abs(scaled_std - 1).max()),
            "n_floored": info["n_floored"]}), flush=True)
    assert info["n_floored"] == 0
    assert np.abs(scaled_std - 1).max() < 1e-6


# ---------------------------------------------------------------------------
# The scale
# ---------------------------------------------------------------------------

def _small_cfg(region="rect:0,0,30,60"):
    from types import SimpleNamespace
    return SimpleNamespace(vectorhash=SimpleNamespace(lambdas=[3, 4, 5], Npos=60),
                           fwhm_ratio=FWHM, place_region=region)


def test_the_grid_scale_is_xis_rule_run_on_the_code():
    """unit_var_scale through the lazy view equals xi_scale.unit_var_scale on
    the materialised code, bit for bit, and scales every element of the code
    to unit variance over the region; no centring."""
    from hopfield_nav.policy import grid_scale, xi_scale

    cfg = _small_cfg()
    scale, info = grid_scale.unit_var_scale(cfg)
    code = _code([3, 4, 5], FWHM, 60)
    gx, gy = np.meshgrid(np.arange(60), np.arange(60), indexing="ij")
    full = code.at(gx, gy)
    want, winfo = xi_scale.unit_var_scale(full, cfg.place_region)
    assert torch.equal(scale, want) and scale.dtype == torch.float32
    assert {k: info[k] for k in winfo} == winfo
    assert info["box"] == (0, 30, 0, 60) and info["lambdas"] == [3, 4, 5]
    region = full[:30].reshape(-1, full.shape[-1]).astype(np.float64)
    std = (region * scale.double().numpy()).std(0)
    assert np.abs(std - 1).max() < 1e-6
    assert (region.mean(0) > 0).all()                 # the code's mean stays
    assert grid_scale.describe(info).startswith("grid code unit-variance scale")


def test_the_grid_scale_refuses_a_region_that_is_not_a_rect():
    from hopfield_nav.policy import grid_scale
    with pytest.raises(ValueError, match="not a rect"):
        grid_scale.unit_var_scale(_small_cfg("anywhere"))


def test_the_lazy_view_returns_the_code_rows():
    from hopfield_nav.policy import grid_scale
    code = _code([3, 4, 5], FWHM, 60)
    v = grid_scale.GridCodeField(code)
    assert v.shape == (60, 60, 50)
    gx, gy = np.meshgrid(np.arange(4, 9), np.arange(50, 60), indexing="ij")
    assert v[4:9, 50:60].tobytes() == code.at(gx, gy).tobytes()
    with pytest.raises(TypeError):
        v[0:10:2, 0:5]
    with pytest.raises(TypeError):
        v[3]


# ---------------------------------------------------------------------------
# The agent
# ---------------------------------------------------------------------------

def _agent_cfg(arm: str, obs: int = 12, hidden: int = 16):
    from hopfield_nav.evaluation.checkpoint_io import cfg_from_checkpoint
    cfg = cfg_from_checkpoint(iw_config(arm))
    cfg.env = dataclasses.replace(cfg.env, observation_size=obs)
    cfg.agent = dataclasses.replace(cfg.agent, hidden_size=hidden)
    if arm == "xi":
        cfg.agent = dataclasses.replace(cfg.agent, encoded_state_dim=8,
                                        encoded_state_last=True)
    return cfg


def _agent(cfg, seed=0):
    from hopfield_nav.evaluation.checkpoint_io import load_agent
    torch.manual_seed(seed)
    embed = int(cfg.agent.encoded_state_dim or 0) if cfg.agent.input_encoded_state else 0
    return load_agent(cfg, None, embed, torch.device("cpu"))


def _dist_outputs(agent, x, h=None):
    with torch.no_grad():
        md, sd, v, hn = agent(x, h)
    return [md.theta, md.kappa, md.speed_mu, md.speed_nu, sd.logits, v, hn]


def test_the_grid_arm_agent_scales_its_grid_slice_in_forward():
    """The slice is the grid_code channel's (the last 434 columns), the
    buffer is in the state dict, and the forward equals that of a twin
    without the flag fed the scaled input, bit for bit."""
    from hopfield_nav.policy import channels

    cfg = _agent_cfg("grid")
    agent = _agent(cfg)
    specs = channels.channel_specs(cfg.agent, 0, cfg.env.observation_size)
    assert specs[-1].name == "grid_code" and specs[-1].width == NG
    D = sum(s.width for s in specs)
    assert agent._grid_slice == (D - NG, D) and agent._xi_slice is None
    assert "grid_code_scale" in agent.state_dict()
    scale = torch.linspace(0.5, 7.0, NG)
    with torch.no_grad():
        agent.grid_code_scale.copy_(scale)
    twin_cfg = copy.deepcopy(cfg)
    twin_cfg.agent.grid_code_unit_var = False
    twin = _agent(twin_cfg, seed=1)
    sd = {k: v for k, v in agent.state_dict().items() if k != "grid_code_scale"}
    twin.load_state_dict(sd)
    x = torch.randn(3, 5, D, generator=torch.Generator().manual_seed(2))
    xs = x.clone()
    xs[..., D - NG:] = xs[..., D - NG:] * scale
    for a, b in zip(_dist_outputs(agent, x), _dist_outputs(twin, xs)):
        assert torch.equal(a, b)


@pytest.mark.parametrize("arm", ["noxi", "xi"])
def test_noxi_and_xi_agents_hold_no_grid_scale(arm):
    agent = _agent(_agent_cfg(arm))
    assert agent._grid_slice is None
    assert "grid_code_scale" not in agent.state_dict()


def test_the_grid_flag_needs_the_grid_code():
    from hopfield_nav.policy.agent import NavAgent
    cfg = _agent_cfg("noxi")
    cfg.agent.grid_code_unit_var = True
    with pytest.raises(ValueError, match="needs input_grid_code"):
        NavAgent(cfg.agent, 100, action_bounds=(0.5, 1.0))


def test_train_navigate_refuses_the_grid_scale_without_its_input_or_a_rect():
    from hopfield_nav import train_navigate as TN
    from hopfield_nav.config import TrainConfig

    class Fail(Exception):
        pass

    def fail(msg):
        raise Fail(msg)

    cfg = TrainConfig()
    cfg.agent.input_encoded_state = False         # the default reads xi
    cfg.agent.grid_code_unit_var = True
    cfg.place_region = "rect:0,0,858,1716"
    with pytest.raises(Fail, match="needs --input_grid_code"):
        TN._check_b13(cfg, [], fail)
    cfg.agent.input_grid_code = True
    cfg.place_region = "anywhere"
    with pytest.raises(Fail, match="must be rect"):
        TN._check_b13(cfg, [], fail)
    cfg.place_region = "rect:0,0,858,1716"
    TN._check_b13(cfg, [], fail)
    # the grid arm reads no xi and trains no auxiliary loss (contract arm grid)
    cfg.agent.input_encoded_state = True
    with pytest.raises(Fail, match="drop --input_encoded_state"):
        TN._check_b13(cfg, [], fail)
    cfg.agent.input_encoded_state = False
    for k in ("aux_goal_weight", "aux_disp_weight", "aux_visited_weight"):
        setattr(cfg.agent, k, 0.5)
        with pytest.raises(Fail, match=re.escape(f"trains no auxiliary loss; got "
                                                 f"{{'{k}': 0.5}}")):
            TN._check_b13(cfg, [], fail)
        setattr(cfg.agent, k, 0.0)
    TN._check_b13(cfg, [], fail)
    # D6's grid-aided fallback (the code unscaled, beside xi and an auxiliary
    # loss) is not the grid arm and still passes
    cfg.agent.grid_code_unit_var = False
    cfg.agent.input_encoded_state = cfg.agent.encoded_state_unit_var = True
    cfg.agent.aux_disp_weight = 0.5
    TN._check_b13(cfg, [], fail)


#: Runs train_navigate.main with grid_scale.unit_var_scale replaced by a
#: constant scale (argv[1]) that announces itself, so a run never makes the
#: pass over the region and its output shows whether the trainer asked.
_PATCHED_TRAIN = '''\
import sys

import torch

from hopfield_nav import train_navigate
from hopfield_nav.policy import grid_scale

value = float(sys.argv[1])


def constant_scale(cfg):
    n = int(cfg.agent.grid_code_dim)
    print(f"PATCHED unit_var_scale {value}", flush=True)
    info = {"box": (0, 1, 0, 1), "n_cells": 1, "dim": n, "std_min": 1.0,
            "std_median": 1.0, "std_max": 1.0, "mean_abs_max": 0.0, "n_floored": 0,
            "scale_min": value, "scale_max": value}
    return torch.full((n,), value), info


grid_scale.unit_var_scale = constant_scale
train_navigate.main(sys.argv[2:])
'''


def test_a_fork_or_a_continuation_loads_the_grid_scale_and_never_recomputes_it(tmp_path):
    """A fresh grid run fills grid_code_scale (here a constant 2, in place
    of the pass over the region). A fork (--load_checkpoint) of its final
    checkpoint and a continuation (--continue_from) of its resume point load
    that buffer and never call unit_var_scale: their stand-in returns 3, and
    neither run prints the stand-in's line or the scale line, and each ends
    holding 2. A trainer that recomputed after the load would hold 3; one
    that recomputed before the load would print both lines. The runs are
    test_continue's 4-cell runs with the grid arm's flags, on the CPU."""
    import subprocess
    import sys
    from pathlib import Path

    from hopfield_nav.training import resume as resume_io

    repo = Path(__file__).resolve().parents[3]
    env = dict(os.environ, CLS_RUNS=str(tmp_path / "runs"), WANDB_MODE="disabled",
               PYTHONPATH=str(repo) + os.pathsep + os.environ.get("PYTHONPATH", ""))

    def run(argv, what):
        proc = subprocess.run([sys.executable, *argv], cwd=repo, env=env,
                              capture_output=True, text=True, timeout=900)
        assert proc.returncode == 0, (f"{what} exited {proc.returncode}\n"
                                      f"{proc.stdout[-3000:]}\n{proc.stderr[-3000:]}")
        return proc.stdout

    enc = tmp_path / "enc.pt"
    run(["-m", "encoder_training.save_untrained_encoder", "--encoder-type", "mlp",
         "--out-dim", "8", "--hidden-dim", "32", "--num-hidden-layers", "2",
         "--gain", "5.0", "--lambdas", "3", "4", "--out", str(enc)], "encoder")
    train = tmp_path / "patched_train.py"
    train.write_text(_PATCHED_TRAIN)

    def args(save):
        return ["--encoder_checkpoint", str(enc), "--lambdas", "3", "4", "--Np", "40",
                "--size", "4", "--observation_size", "16", "--batch_envs", "2",
                "--steps_per_rollout", "8", "--envs_per_world", "1", "--num_worlds", "1",
                "--num_val_envs", "1", "--eval_every", "1000", "--ckpt_every", "1",
                "--device", "cpu", "--static-vectorhash", "--schedule", "interleave:1",
                "--no-input_encoded_state", "--input_grid_code", "--grid_code_unit_var",
                "--place_region", "rect:0,0,20,40", "--save_dir", str(save)]

    def scale_of(path):
        return torch.load(path, map_location="cpu",
                          weights_only=False)["agent_state_dict"]["grid_code_scale"]

    scale_line = "grid code unit-variance scale"
    out = run([str(train), "2.0", *args(tmp_path / "fresh")], "fresh run")
    assert "PATCHED unit_var_scale 2.0" in out and scale_line in out
    parent = scale_of(tmp_path / "fresh" / "navigate_final.pt")
    assert parent.shape == (3 * 3 + 4 * 4,) and bool((parent == 2.0).all())

    out = run([str(train), "3.0", *args(tmp_path / "fork"), "--load_checkpoint",
               str(tmp_path / "fresh" / "navigate_final.pt")], "fork")
    assert "PATCHED" not in out and scale_line not in out
    assert torch.equal(scale_of(tmp_path / "fork" / "navigate_final.pt"), parent)

    out = run([str(train), "3.0", "--continue_from",
               str(tmp_path / "fresh" / resume_io.RESUME_FILE),
               "--schedule", "interleave:2"], "continuation")
    assert "PATCHED" not in out and scale_line not in out
    assert "Continuing" in out
    assert torch.equal(scale_of(tmp_path / "fresh" / "navigate_final.pt"), parent)


def test_the_transplant_adds_the_grid_columns_at_zero_and_keeps_the_controller():
    """B12 for the grid arm: Agent-HaSH's controller, its memory readouts
    dropped, the grid code's columns added at zero as the last columns, so
    its outputs are bit-identical; the grid scale is the agent's own."""
    from analysis.paper_memory.tests.test_b9_inweights import (
        EMBED, _build, _hash_cfg, _in_weights, _inputs, _max_abs_diff, _randomise)
    from hopfield_nav.policy import controller_transplant as ct

    src_cfg = _hash_cfg()
    src = _build(src_cfg)
    _randomise(src)
    tgt_cfg = _in_weights(src_cfg, False)
    a = tgt_cfg.agent
    a.input_grid_code, a.grid_code_unit_var, a.grid_code_dim = True, True, NG
    a.grid_lambdas = list(LAMBDAS)
    tgt = _build(tgt_cfg)
    scale = torch.linspace(0.5, 4.0, NG)
    with torch.no_grad():
        tgt.grid_code_scale.copy_(scale)
    rep = ct.transplant(tgt, tgt_cfg, src_cfg, src.state_dict(), embed_dim=EMBED)
    xs, xtg = _inputs(src_cfg, tgt_cfg, EMBED)
    d = _max_abs_diff(src, tgt, xs, xtg)
    assert all(v == 0.0 for v in d.values()), d
    w = tgt.state_dict()[ct.INPUT_WEIGHT]
    assert [x["channel"] for x in rep["added_at_zero"]] == ["grid_code"]
    assert tuple(rep["added_at_zero"][0]["columns"]) == (w.shape[1] - NG, w.shape[1])
    assert torch.equal(w[:, -NG:], torch.zeros_like(w[:, -NG:]))
    assert torch.equal(tgt.grid_code_scale, scale)
    assert rep["kept_own"] == ["grid_code_scale"]


# ---------------------------------------------------------------------------
# The tables
# ---------------------------------------------------------------------------

def _arenas(n: int, seed: int = 0, size: int = 20) -> list[ArenaSpec]:
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        off = (int(rng.integers(0, NPOS - size + 1)), int(rng.integers(0, NPOS - size + 1)))
        goal = (int(rng.integers(0, size)), int(rng.integers(0, size)))
        out.append(ArenaSpec(1000 + 7 * i + seed, size, off, goal, 4, 1.0))
    out[-1] = ArenaSpec(out[-1].wall_seed, size, (NPOS - size, NPOS - size), out[-1].goal,
                        4, 1.0)
    out[0] = ArenaSpec(out[0].wall_seed, size, (0, 0), out[0].goal, 4, 1.0)
    return out


def _write_set(stream: int, kind: str, p: int, arenas) -> str:
    record = {"format_version": ts.FORMAT_VERSION, "kind": kind,
              "stream": int(stream), "protocol_seed": int(p), "n": len(arenas),
              "arenas": [a.to_json() for a in arenas]}
    data = ts._dumps(record)
    path = ts.testset_path(stream, p, kind)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    shas = ts.sha256_list(stream)
    shas[path.name] = hashlib.sha256(data).hexdigest()
    (path.parent / ts.SHA_FILE).write_bytes(ts._dumps(shas))
    return shas[path.name]


def _source() -> dict:
    return {"scaffold": dict(GT.SCAFFOLD), "vectorhash": {"lambdas": LAMBDAS},
            "config_source": {"run_json": "synthetic", "run_json_sha256": "0", "seed": 42},
            "stream_run": None}


@pytest.fixture
def grid_sets():
    test = _arenas(ts.KIND_N["test"], seed=0)
    tune = _arenas(ts.KIND_N["tune"], seed=1)
    _write_set(STREAM, "test", 0, test)
    _write_set(STREAM, "tune", 9001, tune)
    for kind, p in (("test", 0), ("tune", 9001)):
        GT.build(STREAM, kind, p, source=_source())
    return {"test": test, "tune": tune}


def test_tables_equal_the_collectors_lookup_bit_for_bit(grid_sets):
    """Every cell of every arena of both sets: the table is what the
    collector's grid_code channel computes for the grid arm's config
    (memory_backend.grid_code_for(cfg).at_local on the cell and offset)."""
    from hopfield_nav.evaluation.checkpoint_io import cfg_from_checkpoint
    from hopfield_nav.memory import backend as memory_backend

    cfg = cfg_from_checkpoint(iw_config("grid"))
    code = memory_backend.grid_code_for(cfg)
    gx, gy = np.meshgrid(np.arange(20), np.arange(20), indexing="ij")
    cells = np.stack([gx.ravel(), gy.ravel()], 1)
    for kind, p in (("test", 0), ("tune", 9001)):
        t = GT.load(STREAM, kind, p)
        assert t.grid.shape == (ts.KIND_N[kind], 20, 20, NG) and t.grid.dtype == np.float32
        assert list(t.arenas) == grid_sets[kind]
        for j, a in enumerate(t.arenas):
            want = code.at_local(cells, a.offset).reshape(20, 20, NG)
            assert t[j].tobytes() == want.tobytes(), (kind, j)
        m = t.meta
        assert m["scaffold"] == GT.SCAFFOLD and m["code"]["Ng"] == NG
        assert m["build"]["device"] == "cpu" and "unit_variance" in m
    assert len(GT.load(STREAM, "test", 0, n=10)) == 10


def test_the_lookup_is_xis_snapping_rule(grid_sets):
    t = GT.load(STREAM, "tune", 9001)
    assert np.array_equal(t.at(2, (0.5, 1.5)), t[2][0, 2])        # half to even
    assert np.array_equal(t.at(2, (2.5, 3.49)), t[2][2, 3])
    assert np.array_equal(t.at(2, np.array([[19.0, 0.0], [3.6, 4.4]])),
                          np.stack([t[2][19, 0], t[2][4, 4]]))
    with pytest.raises(ValueError, match="outside the arena"):
        t.at(2, (20.0, 0.0))


def test_check_passes_and_catches_a_changed_value(grid_sets):
    rows = GT.check(STREAM, _source())
    assert all(ok for _, ok, _ in rows), rows
    path = GT.table_path(STREAM, "tune", 9001)
    with np.load(path) as z:
        meta, grid = json.loads(z["meta"].item()), z["grid"].copy()
    grid[3, 4, 5, 6] += 0.5
    xt.write_atomic(path, {"grid": grid}, meta)
    bad = [r for r in GT.check(STREAM, _source()) if not r[1]]
    assert len(bad) == 1 and "differ from the code" in bad[0][2]


def test_load_refuses_a_changed_set_or_another_scaffold(grid_sets):
    path = GT.table_path(STREAM, "test", 0)
    with np.load(path) as z:
        meta, grid = json.loads(z["meta"].item()), z["grid"].copy()
    xt.write_atomic(path, {"grid": grid}, dict(meta, scaffold=dict(meta["scaffold"],
                                                                    fwhm_ratio=0.3)))
    with pytest.raises(GT.GridTableError, match="scaffold"):
        GT.load(STREAM, "test", 0)
    _write_set(STREAM, "tune", 9001, _arenas(ts.KIND_N["tune"], seed=5))
    with pytest.raises(GT.GridTableError, match="rebuild the table"):
        GT.load(STREAM, "tune", 9001)


def test_the_scaffold_check_compares_every_key(grid_sets):
    from hopfield_nav.evaluation.checkpoint_io import cfg_from_checkpoint
    cfg = cfg_from_checkpoint(iw_config("grid"))
    t = GT.load(STREAM, "test", 0)
    GT.check_grid_scaffold(cfg, t)
    cfg.fwhm_ratio = 0.3
    with pytest.raises(P.ProtocolError, match="fwhm_ratio"):
        GT.check_grid_scaffold(cfg, t)
    with pytest.raises(P.ProtocolError, match="record no scaffold"):
        GT.check_grid_scaffold(cfg, GT.GridTables(t.grid, t.arenas, {}))


def test_pm_grid_build_and_check(monkeypatch, capsys):
    from analysis.paper_memory import cli
    _write_set(STREAM, "tune", 9001, _arenas(ts.KIND_N["tune"], seed=1))
    monkeypatch.setattr(GT, "source_settings", lambda seed=42: _source())
    monkeypatch.setattr(GT, "check_stream_run", lambda stream, source: None)
    assert cli.main(["grid", "build", "--stream", "42", "--kind", "tune",
                     "--protocol-seeds", "9001"]) == 0
    assert cli.main(["grid", "build", "--stream", "42", "--kind", "tune",
                     "--protocol-seeds", "9001"]) == 0
    assert "unchanged" in capsys.readouterr().out
    assert cli.main(["grid", "check", "--stream", "42"]) == 0


# ---------------------------------------------------------------------------
# The in-context agent (B14's harness)
# ---------------------------------------------------------------------------

def _grid_tables_for(specs, cfg):
    from hopfield_nav.memory import backend as memory_backend
    code = memory_backend.grid_code_for(cfg)
    return GT.GridTables(grid=np.stack([GT.arena_table(code, s) for s in specs]),
                         arenas=tuple(specs), meta={"stub": True,
                                                    "scaffold": GT.scaffold_of(cfg)})


def _ictx_grid_model(seed=0):
    from analysis.paper_memory.tests import test_b14_incontext as B14
    model = B14.small_model("grid", "ictx-train", seed)
    with torch.no_grad():
        model.agent.grid_code_scale.copy_(torch.linspace(0.5, 7.0, NG))
    model.weights_sha256 = IC.weights_digest(model.agent)
    return model


@pytest.mark.parametrize("seed", [0, 1])
def test_the_ictx_grid_arm_reads_and_outputs_what_a_training_lifetime_does(seed):
    """B14's acceptance test for the grid arm: through the driver, every
    input (the grid code from the tables), state read, distribution, value
    and next state equal the collector's (the grid code computed live) bit
    for bit over a 3-arena lifetime."""
    from analysis.paper_memory import ictx_equivalence as EQ
    from analysis.paper_memory.tests import test_b14_incontext as B14

    model = _ictx_grid_model(seed)
    assert IC.reads_grid(model.cfg) and not IC.reads_xi(model.cfg)
    arenas = B14.arenas_for(model.cfg, 3, seed)
    life = B14.lifetime_for(model, arenas, seed=seed)
    ad = IC.InContextAdapter(model, grid=_grid_tables_for([a.spec for a in arenas],
                                                          model.cfg))
    assert "grid_code" in EQ.channel_slices(ad)
    cmp = EQ.compare(ad, life, 0, EQ.replay(ad, arenas, life, 0))
    assert cmp["problems"] == [] and cmp["bitwise"], cmp
    assert cmp["trial_boundaries_ok"] == len(life.trials) == 9


def test_the_ictx_grid_arm_needs_tables_of_its_arenas():
    from analysis.paper_memory.tests import test_b14_incontext as B14
    model = _ictx_grid_model()
    with pytest.raises(P.ProtocolError, match="needs its grid tables"):
        IC.InContextAdapter(model)
    arenas = B14.arenas_for(model.cfg, 3, 0)
    other = B14.arenas_for(model.cfg, 3, 1)
    ad = IC.InContextAdapter(model, grid=_grid_tables_for([a.spec for a in other],
                                                          model.cfg))
    with pytest.raises(P.ProtocolError, match="grid table holds another arena"):
        ad.begin_block(0, arenas[0])


def test_the_ictx_arm_checks_and_describe_records():
    from analysis.paper_memory.tests import test_b14_incontext as B14
    grid, noxi, xi = (B14.small_cfg(a) for a in ("grid", "noxi", "xi"))
    IC.check_supported(grid)
    IC.check_arm(grid, "grid")
    with pytest.raises(P.ProtocolError, match="does not read the grid code"):
        IC.check_arm(noxi, "grid")
    with pytest.raises(P.ProtocolError, match="reads the grid code"):
        IC.check_arm(grid, "noxi")
    aided = copy.deepcopy(grid)
    aided.agent.aux_disp_weight = 1.0
    with pytest.raises(ValueError, match="grid-aided fallback"):
        IC.check_supported(aided)
    # the grid code beside xi is no arm this adapter runs either
    both = copy.deepcopy(grid)
    both.agent.input_encoded_state = True
    both.agent.encoded_state_dim = 8
    with pytest.raises(ValueError, match="grid-aided fallback"):
        IC.check_supported(both)
    d = IC.describe_model(dataclasses.asdict(grid), "ck")
    assert d["grid_source"].startswith("grid_tables (B23)")
    assert d["input_rule"] == IC.INPUT_RULE_GRID and "grid_code" in d["inputs"]
    for cfg in (noxi, xi):
        d = IC.describe_model(dataclasses.asdict(cfg), "ck")
        assert "grid_source" not in d and d["input_rule"] == IC.INPUT_RULE
    # the grid arm reads the code at unit variance: an unscaled grid
    # checkpoint is refused by both checks
    unscaled = copy.deepcopy(grid)
    unscaled.agent.grid_code_unit_var = False
    with pytest.raises(ValueError, match="input_grid_code without grid_code_unit_var"):
        IC.check_supported(unscaled)
    with pytest.raises(P.ProtocolError, match="without its unit-variance scale"):
        IC.check_arm(unscaled, "grid")


@pytest.mark.usefixtures("repo_contract")
def test_the_probe_and_the_goal_decoder_refuse_the_grid_arm_before_the_store():
    """The arena-identity probe and the goal decoder build no grid-code
    input. A grid id is refused before a model is loaded or a run planned,
    so the store holds no failed manifest for it."""
    from analysis.paper_memory import goal_decode as GD
    from analysis.paper_memory import ictx_probe as PR
    from analysis.paper_memory import paths

    for rid in ("T4-ictx-gru512-grid-s42@final--probe-arenaid-2-p0",
                "smoke--T4-ictx-gru512-grid-s42@final--probe-arenaid-2"):
        with pytest.raises(PR.ProbeError, match="does not run the grid arm"):
            PR.probe_run(rid, schedule=2, protocol_seeds=(0,), n_arenas=10,
                         device="cpu")
        assert not paths.run_dir(rid).exists()
    with pytest.raises(GD.DecodeError, match="does not run the grid arm"):
        GD.run("T4-ictx-gru512-grid-s42", "final", "tune", device="cpu")
    assert not GD.out_dir_for("T4-ictx-gru512-grid-s42", "final", "tune").exists()


# ---------------------------------------------------------------------------
# The meta-learned and in-weights agents (B17's harness)
# ---------------------------------------------------------------------------

def _meta_grid(rows=4):
    from analysis.paper_memory.tests import test_b17_meta as B17
    cfg = B17.small_cfg("grid", rows)
    agent = B17.small_agent(cfg)
    with torch.no_grad():
        agent.grid_code_scale.copy_(torch.linspace(0.5, 7.0, NG))
    t = M.MetaTrainer(cfg, agent)
    t.records = []
    return cfg, agent, t


def test_the_stacked_forward_scales_the_grid_code_as_navagent_does():
    """Each row's movement distribution and final state equal a NavAgent
    holding that row's weights. The grid scale here runs to 7, so the values
    compared are large and float32 rounding reaches 1e-5 in absolute terms:
    under 1e-5 on 4 CPUs (job 32468456), 1.3e-5 on 8 CPUs of the same node
    (job 32469301). The comparison is relative to 1 + |value|. A missing
    scale moves the trunk by far more (checked below)."""
    from analysis.paper_memory.tests import test_b17_meta as B17
    cfg, agent, _ = _meta_grid()
    pol = M.StackedPolicy(agent)
    theta = B17.perturbed(pol, 3)
    D = agent.rnn.input_size
    x = torch.randn(3, 2, 7, D, generator=torch.Generator().manual_seed(1))

    def rel(a, b):
        return float(((a - b).abs() / (1 + b.abs())).max())

    with torch.no_grad():
        feats, h = pol.trunk(theta, x)
        mv = pol.move(theta, feats)
        worst = 0.0
        for r in range(3):
            a = B17.with_row(agent, theta, r)
            for n in range(2):
                md, _, v, hn = a(x[r, n:n + 1])
                worst = max(worst, rel(md.theta[0], mv.theta[r, n]),
                            rel(md.kappa[0], mv.kappa[r, n]), rel(hn[0, 0], h[r, n]))
    assert worst < 1e-5, worst
    # and the scale matters: without it the trunk reads another input
    agent2 = copy.deepcopy(agent)
    with torch.no_grad():
        agent2.grid_code_scale.fill_(1.0)
        f2, _ = M.StackedPolicy(agent2).trunk(theta, x)
    assert float((f2 - feats).abs().max()) > 1e-3


def _b10_grid_agent(seed: int = 0):
    """B10's small in-weights agent with the grid arm's input: the grid code
    last, at a scale from 0.5 to 7 so a skipped scale shows."""
    from analysis.paper_memory.tests import test_b10_methods as B10
    from hopfield_nav.policy.action_head import action_bounds_from
    from hopfield_nav.policy.agent import NavAgent, compute_input_dim

    cfg = B10._cfg(False)
    a = cfg.agent
    a.input_grid_code, a.grid_code_unit_var, a.grid_code_dim = True, True, NG
    dim = compute_input_dim(a, B10.EMBED, cfg.env.observation_size)
    torch.manual_seed(seed)
    agent = NavAgent(a, dim, action_bounds=action_bounds_from(cfg.env))
    with torch.no_grad():
        agent.grid_code_scale.copy_(torch.linspace(0.5, 7.0, NG))
    return agent


@pytest.mark.parametrize("arch", ["multihead", "xdg"])
def test_the_isolation_wrappers_scale_the_grid_code_as_the_agent_does(arch):
    """The multi-head and XdG wrappers run the trunk themselves, so they must
    apply the grid scale as NavAgent.forward does (``_scale_inputs``, which
    is ``agent.scale_inputs``). At construction each equals the agent it
    wraps: multi-head bit for bit, as B10 pins it for noxi and xi; XdG with
    every unit active to float32 rounding, on both its fused path and its
    step loop. XdG's bound is relative to 1 + |value| because the scale runs
    to 7, and absolute rounding then passes 1e-5. A wrapper that skipped the
    scale would give the agent's outputs on the unscaled code, which the
    test first checks are far from the agent's."""
    from analysis.paper_memory.tests import test_b10_methods as B10
    from hopfield_nav.policy import isolate

    def rel(a, b):
        return float(((a - b).abs() / (1 + b.abs())).max())

    agent = _b10_grid_agent()
    x = torch.randn(2, 9, int(agent.rnn.input_size),
                    generator=torch.Generator().manual_seed(3))
    ref = B10._outputs(agent, x)
    unscaled = copy.deepcopy(agent)
    with torch.no_grad():
        unscaled.grid_code_scale.fill_(1.0)
    skipped = B10._outputs(unscaled, x)
    assert max(rel(skipped[n], ref[n]) for n in ref) > 1e-2
    if arch == "multihead":
        w = isolate.MultiHeadNavAgent(agent, 2)
        for task in (0, 1):
            w.set_task(task)
            got = B10._outputs(w, x)
            assert all(torch.equal(got[n], ref[n]) for n in ref), task
    else:
        w = isolate.XdGNavAgent(agent, 2, gating=0.0, seed=0)
        assert w.fused and float(w.masks.min()) == 1.0
        for task in (1, [0, 1]):                     # the fused path, the step loop
            w.set_task(task)
            got = B10._outputs(w, x)
            worst = max(rel(got[n], ref[n]) for n in ref)
            assert worst < 1e-5, (task, worst)
    # isolate_nav builds the same wrappers around a copy (XdG with every
    # unit active, so it is still the agent)
    built = isolate.isolate_nav(agent, arch, 2, gating=0.0)
    built.set_task(1)
    got = B10._outputs(built, x)
    assert max(rel(got[n], ref[n]) for n in ref) < 1e-5


def test_g1_the_grid_arms_inner_loop_ends_where_b11s_learner_does():
    from analysis.paper_memory.tests import test_b17_meta as B17
    cfg, agent, t = _meta_grid()
    B17.run_lifetime(t, cfg, n=2, k=3)
    rows = M.g1_rows(t, t.records[0])
    for r in rows:
        assert r["steps"] >= 3
        assert r["replay_vs_b11"]["max_over_lr"] < 1e-6, r
        assert r["live_vs_b11"]["max_over_lr"] < 5e-2, r
        assert r["moved"]["max_over_lr"] > 1.0, r


def test_b11s_adapter_on_grid_tables_ends_where_the_meta_loop_does(monkeypatch):
    """B11's adapter, fed the grid code from the tables, driven along each
    row's new-arena trials, ends at the row's adapted weights (1% of a
    step), as B17's xi test does with xi tables."""
    from analysis.paper_memory.tests import test_b17_meta as B17
    from analysis.paper_memory.tests.test_b11_inweights_adapter import _ReplayRng
    from hopfield_nav.rollout.lifetime import RETURN, trial_kinds

    cfg, agent, t = _meta_grid(rows=3)
    starts = []
    real = t.run_lifetime

    def keep(*a, **kw):
        rs, order = real(*a, **kw)
        t._rollouts = rs
        return rs, order

    t.run_lifetime = keep
    arenas, _, order = B17.run_lifetime(t, cfg, n=2, k=3, starts=starts)
    rec = t.records[0]
    grid = _grid_tables_for([a.spec for a in arenas], cfg)
    for row in range(3):
        start_agent = B17.with_row(agent, rec["theta0"], row)
        model = IW.InWeightsModel(cfg=cfg, agent=start_agent, device="cpu",
                                  raw_config=dataclasses.asdict(cfg), checkpoint="stub")
        spec = IW.learner_spec("smoke--T2-iw-naive-pre-grid-s42@final--2x2--p0",
                               dataclasses.asdict(cfg), protocol_seed=0, n_arenas=2,
                               driver_args=["--grid-config", M.DEFAULT_INNER_CONFIG],
                               parent_name=("pre",))
        assert spec["arm"] == "grid"
        ad = IW.InWeightsAdapter(model, spec, stream=42, protocol_seed=0, grid=grid)
        polar = start_agent.polar_head
        current = {}
        monkeypatch.setattr(P, "episode_rng", lambda *k: current["rng"])
        begun = -1
        for i, (j, kd) in enumerate(zip(order, trial_kinds(order))):
            if int(kd) == RETURN:
                continue
            if j != begun:
                ad.begin_block(j, arenas[j])
                begun = j
            n = int(rec["trials"][i][3][row])
            acts = t._rollouts[i].move_actions[row, :n].numpy()
            current["rng"] = _ReplayRng(list(acts), float(polar.lo),
                                        float(polar.hi - polar.lo))
            start = tuple(int(v) for v in np.rint(starts[i][row]))
            prow = P.Row(arena=arenas[j], phase=P.PHASE_STORE, update=i + 1, episode=0,
                         start=start, key=(42, 0, P.PHASE_STORE, i + 1, arenas[j].index, 0))
            res = P._play(ad, [prow], B17.T_TRIAL, P.STORE, batch=False)[0]
            assert res.steps + int(res.reached) == n, i
        named = dict(ad.policy.named_parameters())
        got = {nm: named[nm].detach().clone() for nm in M.ADAPTED}
        live = {n: v[row] for n, v in rec["theta"].items()}
        cmp = M.compare_weights(got, live, B17.LR)
        assert cmp["max_over_lr"] < 1e-2, (row, cmp)
        assert "grid_tables" in ad.run_record()
        ad.close()


def test_the_iw_arms_and_describe_records():
    cfgs = {a: _agent_cfg(a) for a in ("noxi", "xi", "grid")}
    assert {a: IW._arm_of(c) for a, c in cfgs.items()} == {"noxi": "noxi", "xi": "xi",
                                                            "grid": "grid"}
    both = copy.deepcopy(cfgs["xi"])
    both.agent.input_grid_code = True
    assert IW._arm_of(both) == "xi+grid"
    spec = {"arm": "grid", "learner": "cloning", "method_token": "naive", "grid_point": None}
    d = IW.describe_model(dataclasses.asdict(cfgs["grid"]), "ck", spec)
    assert d["grid_source"].startswith("grid_tables (B23)") and "grid_code" in d["inputs"]
    for a in ("noxi", "xi"):
        d = IW.describe_model(dataclasses.asdict(cfgs[a]), "ck", dict(spec, arm=a))
        assert "grid_source" not in d
    IW.check_supported(cfgs["grid"])
    unscaled = copy.deepcopy(cfgs["grid"])
    unscaled.agent.grid_code_unit_var = False
    with pytest.raises(ValueError, match="input_grid_code without grid_code_unit_var"):
        IW.check_supported(unscaled)


# ---------------------------------------------------------------------------
# The contract and the run ids
# ---------------------------------------------------------------------------

def _check(kind, arm, cfg):
    model = contract.load()["kinds"][kind]["model"]
    return contract.check(kind, arm, cfg, model)


@pytest.mark.usefixtures("repo_contract")
def test_the_contract_takes_the_grid_arm_where_the_plan_runs_it():
    for kind, model in (("iw-pretrain", "iw"), ("meta-train", "meta"),
                        ("ictx-train", "ictx")):
        assert _check(kind, "grid", train_config(model, "grid")) \
            == contract.CONTRACT_V1_SHA256
    for kind in ("ictx-ppo-train", "ictx-ppo-tune", "ictx-decode-pretrain",
                 "ictx-aided-train"):
        ms = contract.mismatches(kind, "grid", train_config("ictx", "grid"))
        assert ms and ms[0].key == "arm" and "does not train as" in str(ms[0]), kind
    with pytest.raises(contract.ContractError, match="arm 'grid' is not one of agenthash"):
        contract.mismatches("agenthash-protocol", "grid", {})


@pytest.mark.usefixtures("repo_contract")
@pytest.mark.parametrize("change,key", [
    (lambda a, c: a.update(grid_code_unit_var=False), "grid_code_unit_var"),
    (lambda a, c: a.update(input_encoded_state=True, encoded_state_unit_var=True),
     "input_encoded_state"),
    (lambda a, c: a.update(input_grid_code=False), "input_grid_code"),
    (lambda a, c: a.update(aux_disp_weight=1.0), "aux_disp_weight"),
    (lambda a, c: c.update(fwhm_ratio=0.3), "fwhm_ratio"),
    (lambda a, c: c["vectorhash"].update(lambdas=[11, 12]), "vectorhash.lambdas"),
    (lambda a, c: c["vectorhash"].update(Npos=1000), "vectorhash.Npos"),
])
def test_the_grid_arm_pins_its_input(change, key):
    cfg = train_config("iw", "grid")
    change(cfg["agent"], cfg)
    keys = {m.key for m in contract.mismatches("iw-pretrain", "grid", cfg)}
    assert any(k.endswith(key) for k in keys), keys


@pytest.mark.usefixtures("repo_contract")
def test_the_other_arms_still_forbid_the_grid_code():
    for arm in ("noxi", "xi"):
        cfg = train_config("iw", arm)
        cfg["agent"].update(input_grid_code=True, grid_code_dim=NG)
        keys = {m.key for m in contract.mismatches("iw-pretrain", arm, cfg)}
        assert "agent.input_grid_code" in keys, (arm, keys)


@pytest.mark.parametrize("run_id,arm,model", [
    ("T2-iw-pre-grid-s42", "grid", "iw-pre"),
    ("T2-iw-ahc-grid-s42", "grid", "iw-ahc"),
    ("T3-meta-pre-grid-s43", "grid", "meta-pre"),
    ("T4-ictx-gru512-grid-s42", "grid", "ictx-gru512"),
    ("T4-ictx-gru512-grid-aided-s42", "grid-aided", "ictx-gru512"),
    ("T2-iw-er-pre-grid-s42@final--30x200--p3", "grid", "iw-er-pre"),
    ("T2-iw-ppo-ewc-pre-grid-s42@final--10x100--p9001--g03", "grid", "iw-ppo-ewc-pre"),
    ("T3-meta-naive-pre-grid-s42@final--10x10--p0", "grid", "meta-naive-pre"),
    ("T4-ictx-gru512-grid-s42@16M--30x200--p3", "grid", "ictx-gru512"),
    ("T4-ictx-gru512-grid-s42@final--30xk10pass--p0", "grid", "ictx-gru512"),
    ("smoke--T2-iw-naive-pre-grid-s42@final--2x10--p9001", "grid", "iw-naive-pre"),
])
def test_grid_run_ids_parse(run_id, arm, model):
    r = store.parse_run_id(run_id)
    assert (r.arm, r.model) == (arm, model)
    assert "grid" in store.ARMS and store.ARMS == contract.ARMS


def test_a_model_part_may_not_hold_the_grid_token():
    with pytest.raises(store.StoreError, match="token of an arm name"):
        store.parse_run_id("T2-iw-grid-pre-noxi-s42")


def test_the_registered_field_reads_absent_as_off():
    assert store.ADDED_CONFIG_FIELDS["agent.grid_code_unit_var"] is False
    cfg = iw_config("noxi")
    with_field = copy.deepcopy(cfg)
    with_field["agent"]["grid_code_unit_var"] = False
    cfg["agent"].pop("grid_code_unit_var", None)
    assert store.config_hash(cfg) == store.config_hash(with_field)
