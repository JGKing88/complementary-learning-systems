"""Synthetic sequences for idea 3's supervised training (GRID_MLP_NAV_PLAN §7.6).

Built on the GPU from table lookups, with the input layout the collector gives
the agent: ``channels.channel_specs`` of the agent's own config, at xi's real
width. The sequences fill the current and previous reward, the previous action
and displacement, the grid code at the agent's cell and, for an agent that
reads xi (``input_encoded_state``), xi at the agent's cell from a table of the
scaffold's codes. Xi goes in raw, as the collector feeds it; the agent applies
its own unit-variance scale. Views are zero, and any other enabled channel is
refused. ``batch`` is stage 1 (one arena, noisy goal pursuit, a teleport at
each touch, new visits every ``visit`` steps); ``lifetime`` is stage 2 (short
continual protocols over several arenas, packed). Used to pretrain by
``analysis/idea3/pretrain_decode.py`` and ``training/decode_pretrain.py``
(B15), and by the trainer to rehearse during the real-task stages
(``--synth_rehearsal_steps``).

Before B15 the layout held xi one column wide, which is wrong for any agent
that reads xi (paper memory runbook D6). An agent with xi now needs the table
(``xi=``). Arenas and goals can be kept to a training region and to training
goal cells, clear of given validation arenas (``place_bounds=``,
``goal_cells=``, ``avoid=``). Without those arguments every draw is the one
the code made before.
"""
from __future__ import annotations

import math

import numpy as np
import torch

from ..memory.grid_code import SmoothedGridCode
from ..policy import channels


class Synth:
    """Batched synthetic lifetimes on the GPU.

    ``xi``: ``(table, (x0, y0))``, the raw encoded state of scaffold cells
    ``x0 .. x0 + W - 1`` by ``y0 .. y0 + H - 1`` as a ``(W, H, D)`` tensor on
    ``device``. Required when the agent reads xi; its ``D`` sets xi's width.

    ``place_bounds``: ``(x_lo, y_lo, x_hi, y_hi)``, inclusive bounds on an
    arena's offset (``PlaceDomain.bounds``). Default: the old draw over
    ``0 .. Npos - size - 1``.

    ``goal_cells``: the arena cells a goal may sit on, ``(K, 2)``. Default:
    any cell.

    ``avoid``: ``(offset, size)`` footprints an arena keeps at least
    ``margin`` cells from, on a torus of ``period`` cells (the generator's
    ``toroidal_gap``). Offsets that break it are drawn again.

    ``speed``: ``(lo, hi)``, each move's length, uniform in that range. The
    default ``(0.9, 0.9)`` is the old fixed step.
    """

    # Channels the sequences fill, and the one they leave at zero (the view).
    FILLED = ("current_reward", "prev_reward", "prev_action", "prev_displacement",
              "grid_code", "encoded_state")
    ZERO = ("sensory",)

    def __init__(self, cfg, device, size=20, visit=200, *, xi=None,
                 place_bounds=None, goal_cells=None, avoid=(), margin=0,
                 period=None, speed=(0.9, 0.9)):
        lam = [int(l) for l in cfg.vectorhash.lambdas]
        self.npos = int(cfg.vectorhash.Npos or np.prod(lam))
        g = SmoothedGridCode(lam, float(cfg.fwhm_ratio), self.npos)
        self.lam = lam
        self.tables = [torch.from_numpy(t).float().to(device) for t in g._tables]
        self.size, self.visit, self.device = size, visit, device
        self.goal_reward = float(cfg.env.goal_reward)
        self.time_pen = float(cfg.env.time_penalty)
        self.radius = float(cfg.env.goal_radius)
        if getattr(cfg.agent, "movement_mode", "continuous") == "discrete":
            raise ValueError("synthetic sequences move continuously; a discrete "
                             "agent's previous action is a one-hot of 4")
        reads_xi = bool(getattr(cfg.agent, "input_encoded_state", False))
        if reads_xi and xi is None:
            raise ValueError(
                "this agent reads xi (input_encoded_state), so the synthetic "
                "input needs xi's table (Synth(..., xi=(table, origin))); "
                "without it the layout would hold xi one column wide")
        self.xi_table, self.xi_origin = xi if xi is not None else (None, (0, 0))
        embed_dim = int(self.xi_table.shape[-1]) if self.xi_table is not None else 1
        want = int(getattr(cfg.agent, "encoded_state_dim", 0) or 0)
        if reads_xi and want and want != embed_dim:
            raise ValueError(f"xi's table is {embed_dim} wide but the agent's "
                             f"encoded_state_dim is {want}")
        self.specs = channels.channel_specs(cfg.agent, embed_dim,
                                            cfg.env.observation_size)
        unknown = [s.name for s in self.specs
                   if s.name not in self.FILLED + self.ZERO]
        if unknown:
            raise ValueError(f"synthetic sequences cannot fill the input "
                             f"channel(s) {unknown}")
        self.place_bounds = (tuple(int(v) for v in place_bounds)
                             if place_bounds is not None else None)
        self.goal_cells = (torch.as_tensor(goal_cells, device=device).long().reshape(-1, 2)
                           if goal_cells is not None else None)
        if self.goal_cells is not None and len(self.goal_cells) == 0:
            raise ValueError("no goal cells to draw from")
        self.avoid = [((int(o[0]), int(o[1])), int(s)) for o, s in avoid]
        self.margin = int(margin)
        self.period = int(period) if period is not None else self.npos
        self.speed = (float(speed[0]), float(speed[1]))
        if self.xi_table is not None:
            x_lo, y_lo, x_hi, y_hi = self._bounds()
            x0, y0 = self.xi_origin
            W, H = self.xi_table.shape[:2]
            if (x_lo < x0 or y_lo < y0 or x_hi + size > x0 + W
                    or y_hi + size > y0 + H):
                raise ValueError(
                    f"xi's table covers cells x {x0}..{x0 + W - 1}, y "
                    f"{y0}..{y0 + H - 1}, but arenas of size {size} at offsets "
                    f"x {x_lo}..{x_hi}, y {y_lo}..{y_hi} reach beyond it")

    def _bounds(self):
        if self.place_bounds is not None:
            return self.place_bounds
        return (0, 0, self.npos - self.size - 1, self.npos - self.size - 1)

    def _offsets(self, shape, gen=None):
        """Arena offsets, ``shape + (2,)``, inside the bounds and clear of
        ``avoid``. With no bounds and nothing to avoid, the old single draw."""
        d, S = self.device, self.size
        if self.place_bounds is None and not self.avoid:
            return torch.randint(0, self.npos - S, (*shape, 2), device=d,
                                 generator=gen)
        x_lo, y_lo, x_hi, y_hi = self._bounds()
        off = torch.stack([
            torch.randint(x_lo, x_hi + 1, shape, device=d, generator=gen),
            torch.randint(y_lo, y_hi + 1, shape, device=d, generator=gen)], -1)
        for _ in range(1000):
            bad = self._too_close(off)
            if not bool(bad.any()):
                return off
            n = int(bad.sum())
            off[bad] = torch.stack([
                torch.randint(x_lo, x_hi + 1, (n,), device=d, generator=gen),
                torch.randint(y_lo, y_hi + 1, (n,), device=d, generator=gen)], -1)
        raise RuntimeError("could not place synthetic arenas clear of the "
                           "footprints to avoid after 1000 redraws")

    def _too_close(self, off):
        """True where an arena at ``off`` is under ``margin`` from an avoided
        footprint: ``generate.toroidal_gap``, vectorised."""
        bad = torch.zeros(off.shape[:-1], dtype=torch.bool, device=off.device)
        S, P = self.size, self.period
        for (bx, by), bs in self.avoid:
            gaps = []
            for a, b in ((off[..., 0], bx), (off[..., 1], by)):
                delta = torch.remainder(b - a, P)
                gaps.append(torch.minimum(delta - S, (P - delta) - bs))
            bad |= torch.maximum(gaps[0], gaps[1]) < self.margin
        return bad

    def _goals(self, shape, gen=None):
        """Goal cells as floats, ``shape + (2,)``, from ``goal_cells`` if set."""
        d, S = self.device, self.size
        if self.goal_cells is None:
            return torch.randint(0, S, (*shape, 2), device=d, generator=gen).float()
        k = torch.randint(0, len(self.goal_cells), shape, device=d, generator=gen)
        return self.goal_cells[k].float()

    def _step_len(self, B, gen=None):
        """Each row's move length: the fixed step, or uniform in ``speed``."""
        lo, hi = self.speed
        if lo == hi:
            return lo
        return (lo + (hi - lo) * torch.rand(B, device=self.device,
                                            generator=gen))[:, None]

    def xi_at(self, gx, gy):
        """Raw xi at scaffold cells ``(gx, gy)``, ``(B, D)``."""
        x0, y0 = self.xi_origin
        return self.xi_table[gx - x0, gy - y0]

    def _values(self, cur_r, prev_r, prev_a, prev_d, gx, gy):
        names = {s.name for s in self.specs}
        vals = {"current_reward": cur_r[:, None], "prev_reward": prev_r[:, None],
                "prev_action": prev_a, "prev_displacement": prev_d}
        if "grid_code" in names:
            vals["grid_code"] = self.code(gx, gy)
        if "encoded_state" in names:
            vals["encoded_state"] = self.xi_at(gx, gy)
        return vals

    def code(self, gx, gy):
        return torch.cat([t[gx % l, gy % l] for l, t in zip(self.lam, self.tables)], -1)

    def batch(self, B, T, noise_lo=30.0, noise_hi=120.0, generator=None):
        """Stage 1: ``B`` sequences of ``T`` steps, one arena each. Draws come
        from ``generator`` (a ``torch.Generator`` on the device) if given,
        else from the global stream. Returns (obs, displacement target,
        displacement mask, first-step-after-a-teleport mask)."""
        d, S, gen = self.device, self.size, generator
        off = self._offsets((B,), gen)
        goal = self._goals((B,), gen)
        pos = torch.rand(B, 2, device=d, generator=gen) * (S - 1)
        sigma = (torch.rand(B, device=d, generator=gen) * (noise_hi - noise_lo)
                 + noise_lo) * math.pi / 180
        prev_r = torch.zeros(B, device=d)
        prev_a = torch.zeros(B, 2, device=d)
        prev_d = torch.zeros(B, 2, device=d)
        known = torch.zeros(B, dtype=torch.bool, device=d)
        first = torch.zeros(B, dtype=torch.bool, device=d)
        D = sum(s.width for s in self.specs)
        obs = torch.zeros(B, T, D, device=d)
        tgt = torch.zeros(B, T, 2, device=d)
        msk = torch.zeros(B, T, device=d)
        fst = torch.zeros(B, T, device=d)
        for t in range(T):
            if t > 0 and t % self.visit == 0:
                # A new visit: fresh start, no previous step, state carried.
                pos = torch.rand(B, 2, device=d, generator=gen) * (S - 1)
                prev_r.zero_(); prev_a.zero_(); prev_d.zero_()
                first = known.clone()
            cell = torch.round(pos).long().clamp(0, S - 1)
            at = (pos - goal).norm(dim=-1) <= self.radius
            cur_r = torch.where(at, torch.full_like(prev_r, self.goal_reward),
                                torch.full_like(prev_r, -self.time_pen))
            vals = self._values(cur_r, prev_r, prev_a, prev_d,
                                off[:, 0] + cell[:, 0], off[:, 1] + cell[:, 1])
            o = 0
            for s in self.specs:
                if s.name in vals:
                    obs[:, t, o:o + s.width] = vals[s.name]
                o += s.width
            tgt[:, t] = (goal - pos) / 10.0
            msk[:, t] = known.float()
            fst[:, t] = (first & known).float()
            first = torch.zeros_like(first)
            # The move: toward the goal with heavy heading noise.
            to = goal - pos
            ang = (torch.atan2(to[:, 1], to[:, 0])
                   + torch.randn(B, device=d, generator=gen) * sigma)
            a = self._step_len(B, gen) * torch.stack([torch.cos(ang), torch.sin(ang)], -1)
            new = (pos + a).clamp(0, S - 1)
            moved = torch.where(at[:, None], torch.zeros_like(a), new - pos)
            # At the goal the move is discarded and the agent is teleported.
            tele = torch.rand(B, 2, device=d, generator=gen) * (S - 1)
            pos = torch.where(at[:, None], tele, new)
            first = at & known | at          # the step after a teleport
            known = known | at
            prev_r, prev_a, prev_d = cur_r, a, moved
        return obs, tgt, msk, fst

    def lifetime(self, B, n_envs, iters, cap=50, noise_lo=30.0, noise_hi=120.0,
                 offsets=None, goals=None, return_arena=False, prefind="pursue",
                 pursue_known=True):
        """A short continual protocol per row, packed (stage 2, §7.6).

        ``n_envs`` arenas at random scaffold places, each with a goal; trials
        in the protocol's order (block i: ``iters`` passes over arenas 0..i).
        A trial starts at a random cell with no previous step and ends at the
        goal or after ``cap`` steps; a finished row waits. In an arena whose
        goal this row has not reached yet the walker first wanders (a random
        number of steps), then heads for the goal. That pursuit does give an
        unseen goal away: the moves and the grid-code path point at it before
        the find (GRID_MLP_NAV_PLAN s7.6). ``prefind="random"`` keeps the walker
        on its random walk until it touches the goal by chance, so only the
        find itself can tell the state where the goal is. ``pursue_known`` is
        the chance that a trial in a found arena heads for the goal (True = 1,
        False = 0); otherwise the walker random-walks there too, so that trial
        does not refresh the state from its own moves and the goal has to
        survive from the write at the find. Returns packed (obs,
        disp target, disp mask, known, trial-start-in-a-known-arena mask,
        alive), all (B, L, ...).
        """
        if prefind not in ("pursue", "random"):
            raise ValueError(f"prefind must be 'pursue' or 'random', got {prefind!r}")
        from ..rollout.lifetime import protocol_order
        d, S = self.device, self.size
        order = protocol_order(n_envs, iters)
        # Fixed arenas (``offsets``, ``goals``: (n_envs, 2)) for diagnostics,
        # e.g. a run's held-out arenas; otherwise fresh draws per row.
        off = (torch.as_tensor(offsets, device=d).long()[None].expand(B, -1, -1)
               if offsets is not None else self._offsets((B, n_envs)))
        goal = (torch.as_tensor(goals, device=d).float()[None].expand(B, -1, -1)
                if goals is not None else self._goals((B, n_envs)))
        known = torch.zeros(B, n_envs, dtype=torch.bool, device=d)
        sigma = (torch.rand(B, device=d) * (noise_hi - noise_lo) + noise_lo) * math.pi / 180
        D = sum(s.width for s in self.specs)
        rows = torch.arange(B, device=d)
        chunks = []
        for j in order:
            pos = torch.rand(B, 2, device=d) * (S - 1)
            prev_r = torch.zeros(B, device=d)
            prev_a = torch.zeros(B, 2, device=d)
            prev_d = torch.zeros(B, 2, device=d)
            heading = torch.rand(B, device=d) * 2 * math.pi
            unseen = (torch.full((B,), float(cap), device=d) if prefind == "random"
                      else torch.randint(0, 30, (B,), device=d).float())
            p_pursue = float(pursue_known)
            seen = torch.where(torch.rand(B, device=d) < p_pursue,
                               torch.zeros(B, device=d),
                               torch.full((B,), float(cap), device=d))
            wander = torch.where(known[:, j], seen, unseen)
            done = torch.zeros(B, dtype=torch.bool, device=d)
            g = goal[:, j]
            o_j = off[:, j]
            k_j = known[:, j].clone()
            obs = torch.zeros(B, cap, D, device=d)
            tgt = torch.zeros(B, cap, 2, device=d)
            msk = torch.zeros(B, cap, device=d)
            kn = torch.zeros(B, cap, device=d)
            fst = torch.zeros(B, cap, device=d)
            alive = torch.zeros(B, cap, device=d)
            for t in range(cap):
                if bool(done.all()):
                    break
                cell = torch.round(pos).long().clamp(0, S - 1)
                at = (pos - g).norm(dim=-1) <= self.radius
                cur_r = torch.where(at, torch.full_like(prev_r, self.goal_reward),
                                    torch.full_like(prev_r, -self.time_pen))
                vals = self._values(cur_r, prev_r, prev_a, prev_d,
                                    o_j[:, 0] + cell[:, 0], o_j[:, 1] + cell[:, 1])
                oo = 0
                for s in self.specs:
                    if s.name in vals:
                        obs[:, t, oo:oo + s.width] = vals[s.name]
                    oo += s.width
                live = (~done).float()
                tgt[:, t] = (g - pos) / 10.0
                msk[:, t] = k_j.float() * live
                kn[:, t] = k_j.float()
                fst[:, t] = (k_j & (t == 0)).float() * live
                alive[:, t] = live
                to = g - pos
                pursue = torch.atan2(to[:, 1], to[:, 0]) + torch.randn(B, device=d) * sigma
                heading = heading + torch.randn(B, device=d) * 0.5
                ang = torch.where(wander > t, heading, pursue)
                a = self._step_len(B) * torch.stack([torch.cos(ang), torch.sin(ang)], -1)
                new = (pos + a).clamp(0, S - 1)
                moved = torch.where(at[:, None], torch.zeros_like(a), new - pos)
                pos = torch.where(done[:, None] | at[:, None], pos, new)
                # The at-goal step is the trial's last real one.
                k_j = k_j | (at & ~done)
                done = done | at
                prev_r, prev_a, prev_d = cur_r, a, moved
            known[:, j] = k_j
            chunks.append((obs, tgt, msk, kn, fst, alive,
                           torch.full((B, cap), float(j), device=d)))
        cat = [torch.cat([c[i] for c in chunks], 1) for i in range(7)]
        alive = cat[5]
        Ltot = alive.shape[1]
        L = int(alive.sum(1).max().item())
        key = (1.0 - alive) * Ltot + torch.arange(Ltot, device=d).float()
        idx = torch.argsort(key, dim=1)[:, :L]
        keep = torch.gather(alive, 1, idx)
        out = []
        for x in cat:
            ix = idx.view(B, L, *([1] * (x.dim() - 2))).expand(B, L, *x.shape[2:])
            out.append(torch.gather(x, 1, ix) * keep.view(B, L, *([1] * (x.dim() - 2))))
        # The 7th, the arena index of each step, only on request.
        return tuple(out) if return_arena else tuple(out[:6])


def rehearse(agent, synth, optimizer, *, steps: int, batch: int,
             max_envs: int = 6, weight: float = 1.0, max_grad_norm: float = 1.0,
             iters_choices=(2,), tbptt: int = 0, balance: bool = False,
             cap: int = 50, prefind: str = "pursue", pursue_known: float = 1.0) -> float:
    """``steps`` optimizer steps on synthetic lifetimes (displacement to the
    current arena's goal when known), so the real-task stages do not wear down
    what pretraining taught. Returns the mean loss.

    Each lifetime has ``iters`` passes per block, drawn from ``iters_choices``.
    With ``tbptt`` > 0 the lifetime runs in windows of that many steps, the
    state carried detached between them and each window's gradient added to
    the last, so a long lifetime fits in memory and still costs one optimizer
    step.

    With ``balance`` each arena position carries the same total weight. In
    protocol order the first arena has many times the trials of the last, and
    recall falls with the position a goal arrives in (GRID_MLP_NAV_PLAN §7.6).

    ``cap``, ``prefind`` and ``pursue_known`` set the walker
    (``Synth.lifetime``). The default walker pursues found goals on every
    trial, which lets the state re-read a goal instead of holding it."""
    choices = [int(k) for k in iters_choices] or [2]
    tot = 0.0
    for _ in range(int(steps)):
        E = int(torch.randint(1, max_envs + 1, ()).item())
        K = choices[int(torch.randint(len(choices), ()).item())]
        obs, tgt, msk, _, _, alive, arena = synth.lifetime(
            batch, E, K, return_arena=True, cap=cap, prefind=prefind,
            pursue_known=pursue_known)
        if balance:
            cnt = torch.stack([(msk * (arena == j)).sum() for j in range(E)])
            w = (cnt.sum() / E) / cnt.clamp_min(1.0)
            msk = msk * w[arena.long().clamp(0, E - 1)]
        L = obs.shape[1]
        W = int(tbptt) if int(tbptt) > 0 else L
        denom = msk.sum().clamp_min(1.0)
        optimizer.zero_grad(set_to_none=True)
        h, loss_sum = None, 0.0
        for s0 in range(0, L, W):
            sl = slice(s0, s0 + W)
            if alive[:, sl].sum() == 0:
                break
            _, _, _, h_next, feats = agent(obs[:, sl], h, return_features=True)
            err = ((agent.goal_disp_head(feats) - tgt[:, sl]) ** 2).sum(-1)
            loss = weight * (err * msk[:, sl]).sum() / denom
            loss.backward()
            loss_sum += float(loss.detach())
            h = h_next.detach()
        torch.nn.utils.clip_grad_norm_(agent.parameters(), max_grad_norm)
        optimizer.step()
        tot += loss_sum
    return tot / max(int(steps), 1)


__all__ = ["Synth", "rehearse"]
