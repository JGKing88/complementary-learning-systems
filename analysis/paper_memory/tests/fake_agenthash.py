"""A tiny Agent-HaSH stand-in for CPU tests of the protocol driver (B6).

Agent-HaSH's own config (run.json of seed 42) shrunk: 8 x 8 arenas, 12 rays,
a controller of width 32 with random weights, and a random 60 x 60 scaffold of
16-dimensional patterns in place of the 12 GB one. Every channel and memory
read of the real run is present, so the adapter runs its real code paths.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import torch

from analysis.paper_memory.protocol import Adapter
from analysis.paper_memory.tests.fixtures_b4b5 import agenthash_config

SIZE = 8
OBS = 12
HIDDEN = 32
EMBED = 16
LAMBDAS = [3, 4, 5]          # Npos 60


def fake_cfg(goal_radius: float = 1.0):
    from hopfield_nav.evaluation.checkpoint_io import cfg_from_checkpoint

    cfg = cfg_from_checkpoint(agenthash_config())
    cfg.env = dataclasses.replace(cfg.env, size=SIZE, observation_size=OBS,
                                  goal_radius=goal_radius)
    cfg.agent = dataclasses.replace(cfg.agent, hidden_size=HIDDEN)
    cfg.vectorhash = dataclasses.replace(cfg.vectorhash, lambdas=list(LAMBDAS),
                                         Npos=None, static_vectorhash=True)
    cfg.hopfield.beta = 5.0
    cfg.device = "cpu"
    return cfg


def fake_model(seed: int = 0, goal_radius: float = 1.0):
    from analysis.paper_memory.agenthash_adapter import AgentHashModel
    from hopfield_nav.evaluation.checkpoint_io import load_agent
    from hopfield_nav.world.scaffold import VectorHash

    cfg = fake_cfg(goal_radius)
    rng = np.random.RandomState(seed)
    vh = VectorHash(cfg.vectorhash)
    vh.encoded_Phi = np.abs(rng.randn(vh.Npos, vh.Npos, EMBED)).astype(np.float32)
    torch.manual_seed(seed)
    agent = load_agent(cfg, None, EMBED, torch.device("cpu"))
    return AgentHashModel(cfg=cfg, agent=agent, vh=vh, device="cpu",
                          raw_config=dataclasses.asdict(cfg), checkpoint="fake")


class RandomWalkAdapter(Adapter):
    """A second model for driver tests: random headings at speed 0.75, no
    state, nothing stored. Every draw comes from the episode's stream."""

    name = "random_walk"
    supports_batch = True

    def describe(self):
        return {"name": self.name}

    def begin_block(self, k, arena):
        pass

    def begin_episode(self, arena, start, mode):
        pass

    def act(self, obs):
        th = obs.rng.uniform(-np.pi, np.pi)
        return np.array([0.75 * np.cos(th), 0.75 * np.sin(th)], dtype=np.float32)

    def end_episode(self, mode, result):
        return False

    def block_boundary(self, k):
        pass

    def fingerprint(self):
        return "stateless"

    def begin_eval_batch(self, arenas, starts):
        pass

    def act_batch(self, obs, rows):
        return np.stack([self.act(o) for o in obs])

    def end_eval_batch(self, results):
        pass


def fake_specs(n: int = 3, seed: int = 0):
    """``n`` arenas on the fake scaffold, 12 cells apart."""
    from hopfield_nav.world.arena_stream import ArenaSpec

    rng = np.random.RandomState(1000 + seed)
    out = []
    for i in range(n):
        off = (int(2 + 12 * (i % 4)), int(2 + 12 * (i // 4)))
        goal = (int(rng.randint(SIZE)), int(rng.randint(SIZE)))
        out.append(ArenaSpec(int(rng.randint(0, 10_000_000)), SIZE, off, goal, 4, 1.0))
    return out
