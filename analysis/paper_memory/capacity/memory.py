"""Agent-HaSH's Hebbian memory, read the way the agent reads it (B19).

Agent-HaSH stores one pattern per goal in ``hopfield.Hopfield`` (storage rule
``hebb``: ``W += (1/D) z z^T`` on the unit-normalised pattern, diagonal
zeroed) and feeds its policy ``q``, the recalled displacement projected onto
the encoder's local chart, after one recall step and after two
(``--input_hopfield_raw --input_hopfield_multistep 2``). One step is

    x <- normalize((1 - alpha) x + alpha tanh(beta W x)),   x_0 = xi(cell),

and ``q = B_cell (x_t - xi(cell))`` with ``B_cell`` the Gram-Schmidt basis of
the two neighbour displacements (``rollout/signal.py``,
``VectorHash.gram_schmidt_projection``). ``xi_read`` calls exactly that code:
``signal.hopfield_signal_at`` for the first step and ``signal.multistep_q``
for the second, with one shared ``Hopfield`` holding every stored goal.

**Other keys.** ``Hopfield`` is autoassociative: the key it reads with is the
pattern it stores. The view and grid keys pair a key with the value xi(s), so
they need ``W += scale v k^T`` with v = xi(s) and k the key at the store.
``HebbianKV`` is that outer-product rule with Agent-HaSH's normalisation and
scale (1/D, D the value width), and its first recall step is Agent-HaSH's step
with the read ``W k(cell)`` in place of ``W x_0``:

    x_1 = normalize((1 - alpha) xi(cell) + alpha tanh(beta W k_hat(cell))).

The read key is unit-normalised, as every stored key is, so a key as similar
to its stored key as xi(cell) is to xi(s) gives a read of the same size. With
``auto=True`` the key is the value, the diagonal is zeroed and the read takes
the raw cue, and ``HebbianKV`` is ``Hopfield``: ``parity`` checks this on the
same writes and reads, and the capacity run requires the difference to be
exactly 0. A second recall step feeds x_1 back through ``W``, which a memory
whose keys and values live in different spaces cannot do without reading the
current cell's xi again, so ``HebbianKV`` refuses it for hetero keys.

Reads never change ``W`` (a Hebbian read is a matrix product), so reading every
arena from one memory after the last write is reading from copies of it;
``fingerprint`` lets the caller check that.
"""
from __future__ import annotations

import hashlib

import numpy as np
import torch
import torch.nn.functional as F

from hopfield import Hopfield
from hopfield_nav.rollout import signal


def fingerprint(W: torch.Tensor) -> str:
    """sha256 of a weight matrix's bytes."""
    return hashlib.sha256(W.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


class HebbianKV:
    """Outer-product memory ``W (value_dim, key_dim)`` with Agent-HaSH's recall step.

    ``write(value, key)``: ``W += scale * normalize(value) normalize(key)^T``.
    ``auto=True``: key and value are one pattern (``write(value)``), the
    diagonal is zeroed after each write and reads take the raw cue, which is
    ``hopfield.Hopfield.input_memory`` and ``recall_batch`` exactly.
    """

    def __init__(self, value_dim: int, key_dim: int, *, beta: float, alpha: float,
                 scale: float | None = None, auto: bool = False,
                 device: torch.device | str = "cpu") -> None:
        if auto and key_dim != value_dim:
            raise ValueError("an autoassociative memory needs key_dim == value_dim")
        self.value_dim, self.key_dim = int(value_dim), int(key_dim)
        self.beta, self.alpha = float(beta), float(alpha)
        self.scale = 1.0 / value_dim if scale is None else float(scale)
        self.auto = bool(auto)
        self.device = torch.device(device)
        self.W = torch.zeros(value_dim, key_dim, device=self.device)
        self.num_memories = 0

    def write(self, value: torch.Tensor, key: torch.Tensor | None = None) -> None:
        z = F.normalize(value.to(self.device).view(-1), dim=0)
        if z.numel() != self.value_dim:
            raise ValueError(f"value width {z.numel()} != {self.value_dim}")
        if self.auto:
            if key is not None:
                raise ValueError("an autoassociative memory stores the value as its key")
            k = z
        else:
            k = F.normalize(key.to(self.device).view(-1), dim=0)
            if k.numel() != self.key_dim:
                raise ValueError(f"key width {k.numel()} != {self.key_dim}")
        self.W.addmm_(z.unsqueeze(1), k.unsqueeze(0), alpha=self.scale)
        if self.auto:
            self.W.fill_diagonal_(0.0)
        self.num_memories += 1

    def read(self, keys: torch.Tensor) -> torch.Tensor:
        """``(B, key_dim) -> (B, value_dim)``: ``W k`` for each row."""
        k = keys.to(self.device)
        if not self.auto:
            k = F.normalize(k, dim=-1)
        return k @ self.W.T

    def step(self, x: torch.Tensor, H: torch.Tensor) -> torch.Tensor:
        """One recall step from state ``x`` given the read ``H`` (``Hopfield``'s
        update, same operations in the same order)."""
        delta = torch.tanh(self.beta * H)
        x = (1 - self.alpha) * x + self.alpha * delta
        return F.normalize(x, dim=-1)

    def recall(self, x0: torch.Tensor, keys: torch.Tensor | None = None,
               steps: int = 1) -> dict[int, torch.Tensor]:
        """States after 1..``steps`` recall steps, ``{t: (B, value_dim)}``.

        ``x0`` is xi(cell). Hetero keys allow one step only (module docstring).
        """
        if self.auto:
            if keys is not None:
                raise ValueError("an autoassociative memory reads with x0")
        elif steps != 1:
            raise ValueError("a hetero-associative memory has no second recall "
                             "step without reading xi(cell) again")
        x = x0.to(self.device).clone()
        out = {}
        for t in range(1, int(steps) + 1):
            H = self.read(x if self.auto else keys)
            x = self.step(x, H)
            out[t] = x
        return out


def q_steps(cfg) -> list[int]:
    """The recall steps whose q the agent reads: ``cfg.hopfield.steps`` and
    each of ``cfg.agent.input_hopfield_multistep``."""
    return sorted({int(cfg.hopfield.steps)}
                  | {int(s) for s in (cfg.agent.input_hopfield_multistep or [])})


def new_xi_memory(cfg, embed_dim: int, device) -> Hopfield:
    """The memory Agent-HaSH's trainer builds (``world_setup.make_hops``)."""
    return Hopfield(embed_dim, beta=cfg.hopfield.beta,
                    storage_rule=cfg.hopfield.storage_rule, device=str(device))


def xi_read(field, cfg, hop: Hopfield, emb_np: np.ndarray, positions: np.ndarray,
            env_offset, device) -> dict:
    """Agent-HaSH's own readout from ``hop`` at cells ``positions``.

    ``emb_np`` (B, D) is xi at the cells, ``positions`` (B, 2) the cells in the
    frame ``env_offset`` refers to. Returns ``{"q": {step: (B, 2)},
    "read_norm": (B,)}`` where ``read_norm`` is ``||W xi(cell)||``.
    """
    steps = q_steps(cfg)
    if steps[0] != int(cfg.hopfield.steps):
        raise ValueError("the first q is read after cfg.hopfield.steps steps")
    emb_t = torch.from_numpy(np.ascontiguousarray(emb_np)).float().to(device)
    _, q1, mask, Wgs = signal.hopfield_signal_at(
        field, cfg, emb_np, emb_t, positions, env_offset, hop, True, device,
        emb_np.shape[1])
    if not bool(mask.all()):
        raise RuntimeError("the memory is empty")
    out = {int(cfg.hopfield.steps): np.asarray(q1, dtype=np.float32)}
    more = [s for s in steps if s != int(cfg.hopfield.steps)]
    if more:
        ms = signal.multistep_q(field, cfg, emb_np, emb_t, hop, True, Wgs, more,
                                emb_np.shape[1], device)
        out.update({int(s): np.asarray(v, dtype=np.float32) for s, v in ms.items()})
    read_norm = (emb_t @ hop.W.T).norm(dim=-1).cpu().numpy()
    return {"q": out, "read_norm": read_norm}


def kv_read(field, cfg, mem: HebbianKV, emb_np: np.ndarray, keys: np.ndarray,
            positions: np.ndarray, env_offset) -> dict:
    """One recall step of a hetero-associative memory, projected as Agent-HaSH
    projects its own (``signal.project_to_signal``). Returns ``{"q": {1: (B,
    2)}, "read_norm": (B,), "empty": (B,) bool}``; a read is empty when no
    stored key overlaps the read key (``W k == 0`` exactly)."""
    x0 = torch.from_numpy(np.ascontiguousarray(emb_np)).float().to(mem.device)
    k = torch.from_numpy(np.ascontiguousarray(keys)).float().to(mem.device)
    H = mem.read(k)
    x1 = mem.step(x0, H)
    _, q, _ = signal.project_to_signal(field, emb_np, x1.cpu().numpy(), positions,
                                       env_offset, cfg.agent)
    norm = H.norm(dim=-1).cpu().numpy()
    return {"q": {1: np.asarray(q, dtype=np.float32)}, "read_norm": norm,
            "empty": norm == 0.0}


def parity(field, cfg, patterns: np.ndarray, emb_np: np.ndarray,
           positions: np.ndarray, env_offset, device) -> dict:
    """``HebbianKV(auto=True)`` against ``Hopfield`` on the same writes and reads.

    ``patterns`` (N, D) are written to both; ``emb_np`` (B, D) at ``positions``
    are read from both. Returns the largest absolute differences of ``W``, of
    the recalled state after each step and of ``q`` after each step.
    """
    D = emb_np.shape[1]
    hop = new_xi_memory(cfg, D, device)
    kv = HebbianKV(D, D, beta=cfg.hopfield.beta, alpha=cfg.hopfield.alpha,
                   scale=hop.scale, auto=True, device=device)
    if cfg.hopfield.storage_rule != "hebb" or not hop.zero_diag:
        raise ValueError("HebbianKV is the hebb rule with a zeroed diagonal")
    for z in patterns:
        zt = torch.from_numpy(np.ascontiguousarray(z)).float()
        hop.input_memory(zt)
        kv.write(zt)
    steps = q_steps(cfg)
    emb_t = torch.from_numpy(np.ascontiguousarray(emb_np)).float().to(device)
    ref = xi_read(field, cfg, hop, emb_np, positions, env_offset, device)
    traj_ref = hop.recall_batch_trajectory(emb_t, steps, beta=cfg.hopfield.beta,
                                           alpha=cfg.hopfield.alpha)
    mine = kv.recall(emb_t, steps=max(steps))
    _, _, Wgs = signal.project_to_signal(field, emb_np, mine[steps[0]].cpu().numpy(),
                                         positions, env_offset, cfg.agent)
    out = {"n_patterns": int(len(patterns)), "n_reads": int(len(emb_np)),
           "W_max_abs_diff": float((hop.W - kv.W).abs().max()),
           "steps": steps, "state": {}, "q": {}}
    for s in steps:
        q_mine = field.project_displacement(emb_np, mine[s].cpu().numpy(), Wgs)
        out["state"][str(s)] = float((traj_ref[s] - mine[s]).abs().max())
        out["q"][str(s)] = float(np.abs(ref["q"][s] - q_mine).max())
    out["read_norm_max_abs_diff"] = float(np.abs(
        ref["read_norm"] - kv.read(emb_t).norm(dim=-1).cpu().numpy()).max())
    out["max_abs_diff"] = max([out["W_max_abs_diff"], out["read_norm_max_abs_diff"]]
                              + list(out["state"].values()) + list(out["q"].values()))
    return out


__all__ = ["HebbianKV", "fingerprint", "kv_read", "new_xi_memory", "parity",
           "q_steps", "xi_read"]
