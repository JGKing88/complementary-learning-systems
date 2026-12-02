"""The three keys and Agent-HaSH's store rule (B19).

Each key is computed by the code Agent-HaSH's run uses, from the run's own
config (``run.json``), never from command-line defaults.

- ``xi``: the encoded state, ``VectorHash.get_encoded_state(cells, offset)``,
  a row of ``encoded_Phi``: the encoder (``encoder_io.load_encoder`` with the
  run's ``--encoder_gain``) applied to the smoothed grid code
  (``VectorHash.precompute_encoded_phi``). It is what the agent's memory
  stores and is cued with (``rollout/collector.py``).
- ``view``: the agent's sensory input at a cell and heading,
  ``GridEnv.obs_at(cell, psi)`` on the env the arena spec builds with the run's
  env config (60 rays over a 120 degree cone, wall resolution 4, panorama
  weight ``distal_amp`` 1.0), placed by each ray's absolute direction on the
  180-slot canvas of ``hopfield_nav.memory.plastic.canvas``. The key is the
  canvas's value half (180 numbers), zero in the slots the cone does not
  cover.
- ``view_mask``: the plan's view key (plan §3.4): the whole canvas, values and
  the mask of the directions the cone covers (360 numbers), as
  ``plastic.canvas`` returns it and as ``analysis/idea4/gpu_views.GpuPool.canvas``
  builds it (a torch port of ``raycast_codes`` plus ``plastic.canvas``). The
  mask half is the same for every arena; it adds to every read a term that
  grows with the overlap of the read's cone and the stored cone, so a read
  whose values overlap no stored view is still not empty unless the cones
  are disjoint. ``view`` drops it to show the values alone; both are scored.
- ``grid``: the smoothed grid code the encoder reads,
  ``hopfield_nav.memory.grid_code.SmoothedGridCode(lambdas, fwhm_ratio,
  Npos).at(gx, gy)`` (434 numbers at lambdas 11, 12, 13), bit-identical to the
  smoothed codebook column ``precompute_encoded_phi`` encodes.

**Store rule.** At goal radius 1 a search's first arrival can be a neighbour of
the goal. Agent-HaSH's run has ``allow_offcell_store`` False, so its store
writes the goal cell's xi, not the neighbour's (``VectorHash.get_store_patterns``
and ``train_navigate``'s ``--allow_offcell_store`` help). ``write_cell`` applies
the same rule to every key: the key is read at the goal cell (with the heading
the search arrived with), and the value is ``get_store_patterns``' output.
"""
from __future__ import annotations

from collections import OrderedDict

import numpy as np

from hopfield_nav.memory.grid_code import SmoothedGridCode
from hopfield_nav.memory.plastic import canvas
from hopfield_nav.world.env import PANORAMA_BINS
from hopfield_nav.world.generate import build_envs

KEYS = ("xi", "view", "view_mask", "grid")
VIEW_KEYS = ("view", "view_mask")
ENV_CACHE = 1024          # envs kept; each holds a 384 KB cardinal-view table


def write_cell(arrival, goal, allow_offcell: bool) -> tuple[int, int]:
    """The cell whose key and value a store at ``arrival`` writes.

    ``arrival`` is a first arrival within the goal radius. With
    ``allow_offcell`` False (Agent-HaSH's run) that is the goal cell wherever
    the arrival was; with True it is the arrival cell.
    """
    a = (int(arrival[0]), int(arrival[1]))
    return a if allow_offcell else (int(goal[0]), int(goal[1]))


def store_value(field, arrival, goal, offset, allow_offcell: bool) -> np.ndarray:
    """The pattern Agent-HaSH's store writes for an arrival, (D,) float32."""
    return field.get_store_patterns(
        np.array([arrival], dtype=np.int64), tuple(offset),
        at_goal_mask=np.array([True]), goal=(int(goal[0]), int(goal[1])),
        allow_offcell=bool(allow_offcell))[0].astype(np.float32)


def view_canvas(views: np.ndarray, psi: np.ndarray) -> np.ndarray:
    """(B, n) views cast at headings (B,) -> (B, 2 * PANORAMA_BINS) canvas,
    values then mask (``plastic.canvas``)."""
    return canvas(views, psi)


def view_key(name: str, full_canvas: np.ndarray) -> np.ndarray:
    """A view key from a whole canvas: ``view`` is the value half,
    ``view_mask`` the canvas."""
    if name == "view":
        return full_canvas[:, :PANORAMA_BINS]
    if name == "view_mask":
        return full_canvas
    raise ValueError(f"{name!r} is not a view key; view keys are {VIEW_KEYS}")


class KeyMaker:
    """Keys at local cells of one arena at a time, from the run's config."""

    def __init__(self, field, cfg) -> None:
        self.field = field
        self.cfg = cfg
        self.grid_code = SmoothedGridCode(cfg.vectorhash.lambdas, cfg.fwhm_ratio,
                                          field.Npos)
        self._envs: OrderedDict = OrderedDict()

    def env(self, spec):
        """The arena's env, built as training builds it (``build_envs``)."""
        k = (spec.wall_seed, spec.size, spec.wall_resolution, spec.distal_amp)
        if k in self._envs:
            self._envs.move_to_end(k)
            return self._envs[k]
        env = build_envs([spec.to_env_spec()], spec.env_config(self.cfg.env),
                         self.cfg.agent.movement_mode)[0]
        self._envs[k] = env
        if len(self._envs) > ENV_CACHE:
            self._envs.popitem(last=False)
        return env

    def xi(self, spec, cells) -> np.ndarray:
        return np.asarray(self.field.get_encoded_state(
            np.asarray(cells, dtype=np.int64).reshape(-1, 2), spec.offset),
            dtype=np.float32)

    def grid(self, spec, cells) -> np.ndarray:
        c = np.asarray(cells, dtype=np.int64).reshape(-1, 2)
        return self.grid_code.at(c[:, 0] + spec.offset[0], c[:, 1] + spec.offset[1])

    def canvas(self, spec, cells, psi) -> np.ndarray:
        """The whole canvas (values, mask) of the views at ``cells`` facing
        ``psi`` in the arena's env. It depends on the walls and panorama, not
        on where the arena sits on the scaffold."""
        env = self.env(spec)
        c = np.asarray(cells, dtype=np.int64).reshape(-1, 2)
        psi = np.asarray(psi, dtype=np.float64).reshape(-1)
        views = np.stack([env.obs_at((int(x), int(y)), float(p))
                          for (x, y), p in zip(c, psi)])
        return view_canvas(views, psi)

    def view(self, spec, cells, psi) -> np.ndarray:
        return view_key("view", self.canvas(spec, cells, psi))

    def view_mask(self, spec, cells, psi) -> np.ndarray:
        return view_key("view_mask", self.canvas(spec, cells, psi))

    def key(self, name: str, spec, cells, psi) -> np.ndarray:
        if name == "xi":
            return self.xi(spec, cells)
        if name == "grid":
            return self.grid(spec, cells)
        if name in VIEW_KEYS:
            return view_key(name, self.canvas(spec, cells, psi))
        raise ValueError(f"unknown key {name!r}; keys are {KEYS}")

    def key_dim(self, name: str) -> int:
        return {"xi": int(self.field.encoded_Phi.shape[-1]),
                "grid": int(self.grid_code.Ng), "view": PANORAMA_BINS,
                "view_mask": 2 * PANORAMA_BINS}[name]


__all__ = ["KEYS", "KeyMaker", "VIEW_KEYS", "store_value", "view_canvas",
           "view_key", "write_cell"]
