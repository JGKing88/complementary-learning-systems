"""The Agent-HaSH adapter for the protocol driver (B6; runbook §3.3, plan §2.3).

Agent-HaSH at test: its controller is frozen, its controller state resets at
every episode, and one Hopfield memory runs through the whole protocol. In a
store-allowed episode the oracle stores the goal at the first arrival in that
arena, and stores in that arena then lock (``--oracle_store_at_goal
--lock_store_after_goal``; the store head was frozen in training, so the agent's
own store head never writes: ``--oracle_lock_store_not_at_goal``). Evaluation
episodes never store. With ``allow_offcell_store`` off (the run's setting) the
write is the goal cell's pattern even when the agent arrives on a neighbour.

Each step builds the policy input the way ``evaluation.metrics.agent_step``
does for this run's configuration, for a batch of rows in different arenas:
current and previous reward, previous action and previous displacement, the
view, and the memory read twice (q after one recall step, raw, and after two).
The scaffold lookups take one offset per row (``VectorHash.get_encoded_state``
and ``gram_schmidt_projection`` broadcast over arrays of offsets). Channels
this file does not build raise in ``channels.build_policy_input``, and
configurations it does not implement raise in ``check_supported``.

Actions are sampled from the policy's own distribution with the episode's
random stream (``Obs.rng``): for the polar head, heading from a von Mises
(``Generator.vonmises``) and speed from lo + (hi - lo) Beta(mu nu, (1 - mu)
nu) (``Generator.beta``), the distributions ``PolarMove.sample`` draws from
with torch's global generator.

The fingerprint hashes everything that could carry learning across an
evaluation batch: the memory matrix and its scalars (count, beta, scale,
storage rule, zero diagonal, projection epsilon), the locked arenas, the
controller's parameters, buffers, gradients and requires-grad flags, its
train/eval mode, and the config. The scaffold is a read-only memory map, and
the controller's state resets every episode, so neither is hashed. The
memory and the controller go through ``TensorDigest``, which compares them
bit for bit with the copy it last hashed and rehashes only when one changed,
so the fingerprint always equals the full hash at a comparison's cost.

The view, the reward and the inputs carried from the step before (previous
reward, action and displacement) come from the driver's ``Obs``; the driver
zeroes the carried ones at every episode start.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path

import numpy as np
import torch

from .protocol import EVAL, STORE, Adapter, Arena, EpisodeResult, Obs

ADAPTER_VERSION = 1


def scaffold_cache_dir(cfg, cache_root=None) -> Path:
    """The ``prep_scaffold --cache_root`` directory for this config's scaffold.

    The content-addressed key of ``analysis/continual/prep_scaffold.py``
    (lambdas, fwhm ratio, Npos, encoder path). The protocol never builds the
    scaffold: a missing cache is an error that names the command to build it.
    """
    from analysis.continual.prep_scaffold import cache_is_valid, scaffold_hash
    from cls_paths import scaffold_cache_dir as _root

    lambdas = [int(x) for x in cfg.vectorhash.lambdas]
    npos = (cfg.vectorhash.Npos if cfg.vectorhash.Npos is not None
            else int(np.prod(lambdas)))
    root = Path(cache_root) if cache_root else _root()
    d = root / scaffold_hash(lambdas, float(cfg.fwhm_ratio), npos,
                             cfg.encoder_checkpoint)
    if not cache_is_valid(str(d), lambdas, float(cfg.fwhm_ratio), npos,
                          cfg.encoder_checkpoint):
        raise FileNotFoundError(
            f"no valid scaffold cache at {d}; build it in a GPU job with "
            "`python -m analysis.continual.prep_scaffold --ckpt <ckpt> "
            "--cache_root $CLS_SCAFFOLD_CACHE --static_vectorhash`")
    return d


def scaffold_cache_meta(cache_dir, cfg) -> dict:
    """The prep_scaffold cache's ``meta.json``, refused unless the cache is
    this config's scaffold: the lambdas, Npos, fwhm ratio and encoder path
    that prep_scaffold's own cache check compares (``cache_is_valid``). A
    cache given by hand (``--scaffold-cache``) is checked as the
    content-addressed one is, so a scaffold of another encoder is never read.
    """
    from analysis.continual.prep_scaffold import cache_is_valid

    lambdas = [int(x) for x in cfg.vectorhash.lambdas]
    npos = (cfg.vectorhash.Npos if cfg.vectorhash.Npos is not None
            else int(np.prod(lambdas)))
    meta_path = Path(cache_dir) / "meta.json"
    try:
        meta = json.loads(meta_path.read_text())
    except (OSError, ValueError) as exc:
        raise FileNotFoundError(f"scaffold cache {cache_dir}: cannot read {meta_path} "
                                f"({exc})") from None
    if not cache_is_valid(str(cache_dir), lambdas, float(cfg.fwhm_ratio), npos,
                          cfg.encoder_checkpoint):
        want = {"lambdas": lambdas, "Npos": int(npos), "fwhm_ratio": float(cfg.fwhm_ratio),
                "encoder_path": str(cfg.encoder_checkpoint)}
        got = {k: meta.get(k) for k in want}
        raise ValueError(f"the scaffold cache {cache_dir} is not this checkpoint's "
                         f"scaffold: its meta.json holds {got}, the config needs {want}")
    return meta


def check_supported(cfg) -> None:
    """Refuse a configuration whose step this adapter does not reproduce."""
    from hopfield_nav.memory import backend as memory_backend

    problems = []
    if memory_backend.is_kv(cfg) or memory_backend.is_none(cfg):
        problems.append(f"memory_backend {cfg.agent.memory_backend!r} (only the "
                        "Hopfield memory)")
    if getattr(cfg.agent, "trainable_memory", False) or \
            getattr(cfg.agent, "recurrent_memory_checkpoint", ""):
        problems.append("a trained recurrent memory")
    if getattr(cfg, "hopfield_oracle", False) or getattr(cfg, "action_oracle", False):
        problems.append("hopfield_oracle / action_oracle")
    if cfg.agent.movement_mode != "continuous":
        problems.append(f"movement_mode {cfg.agent.movement_mode!r}")
    if getattr(cfg.agent, "rnn_cell", "gru") not in ("rnn", "gru"):
        problems.append(f"rnn_cell {cfg.agent.rnn_cell!r} (state is one tensor)")
    if problems:
        raise ValueError("the Agent-HaSH adapter does not implement: "
                         + "; ".join(problems))


def _description(cfg, checkpoint) -> dict:
    """The adapter's entry in the run's config (``AgentHashAdapter.describe``)."""
    return {"name": AgentHashAdapter.name, "version": ADAPTER_VERSION,
            "checkpoint": str(checkpoint),
            "memory": "Hopfield, one per protocol run, never reset",
            "storage_rule": cfg.hopfield.storage_rule,
            "allow_offcell_store": bool(getattr(cfg.env, "allow_offcell_store", True)),
            "controller_state": "reset to zeros at every episode",
            "sampling": "numpy Generator.vonmises / .beta per episode stream",
            "config_keys": {"oracle_store_at_goal": True,
                            "lock_store_after_goal": True,
                            "oracle_lock_store_not_at_goal": True}}


def describe_model(train_config: dict, checkpoint) -> dict:
    """What ``AgentHashAdapter(AgentHashModel.load(checkpoint)).describe()``
    gives for a checkpoint whose config is ``train_config``, without the
    scaffold, the weights or a GPU, so the launcher can plan the run
    (``protocol.plan_fields``). Refuses a configuration the adapter does not
    implement (``check_supported``)."""
    import copy

    from hopfield_nav.evaluation.checkpoint_io import cfg_from_checkpoint

    cfg = cfg_from_checkpoint(copy.deepcopy(dict(train_config)))
    check_supported(cfg)
    return _description(cfg, checkpoint)


class AgentHashModel:
    """A loaded Agent-HaSH checkpoint: config, frozen controller, scaffold."""

    def __init__(self, *, cfg, agent, vh, device, raw_config=None, checkpoint=""):
        check_supported(cfg)
        self.cfg = cfg
        self.agent = agent.eval()
        for p in self.agent.parameters():
            p.requires_grad_(False)
        self.vh = vh
        self.device = torch.device(device)
        self.raw_config = raw_config
        self.checkpoint = str(checkpoint)
        # The sha256 of the bytes the weights came from (``load`` sets it);
        # the driver compares it with the file the run's move to running
        # records (protocol.execute's ``loaded_sha256``).
        self.checkpoint_sha256: str | None = None
        self.embed_dim = int(vh.encoded_Phi.shape[2])

    @classmethod
    def load(cls, checkpoint, device: str = "cuda", scaffold_cache=None) -> "AgentHashModel":
        """The checkpoint as ``analysis/continual/agenthash.py`` loads it, with
        the scaffold from the prep_scaffold cache, memory-mapped. The file is
        read once, and ``checkpoint_sha256`` is the sha256 of exactly the
        bytes the weights came from."""
        from analysis.continual.agenthash import load_scaffold_cache
        from hopfield_nav.evaluation.checkpoint_io import cfg_from_checkpoint, load_agent
        from hopfield_nav.world.scaffold import VectorHash

        dev = torch.device(device if torch.cuda.is_available() else "cpu")
        data = Path(checkpoint).read_bytes()
        ck = torch.load(io.BytesIO(data), map_location=dev, weights_only=False)
        cfg = cfg_from_checkpoint(ck["config"])
        cfg.vectorhash.static_vectorhash = True
        cache = Path(scaffold_cache) if scaffold_cache else scaffold_cache_dir(cfg)
        meta = scaffold_cache_meta(cache, cfg)
        vh = VectorHash(cfg.vectorhash)
        load_scaffold_cache(vh, str(cache), cfg, mmap=True)
        embed_dim = int(vh.encoded_Phi.shape[2])
        if cfg.hopfield.beta is None:
            from hopfield_nav.encoder_io import load_encoder
            _, _, gain = load_encoder(cfg.encoder_checkpoint, str(dev))
            cfg.hopfield.beta = float(gain)
        agent = load_agent(cfg, ck["agent_state_dict"], embed_dim, dev)
        model = cls(cfg=cfg, agent=agent, vh=vh, device=dev, raw_config=ck["config"],
                    checkpoint=checkpoint)
        model.scaffold_cache = str(cache)
        model.scaffold_meta = meta
        model.checkpoint_sha256 = hashlib.sha256(data).hexdigest()
        return model


def sample_actions(move_dist, rngs) -> np.ndarray:
    """One action per row from the policy's distribution, row n drawing only
    from ``rngs[n]``. Returns float32 (n, 2)."""
    from torch.distributions import Normal

    from hopfield_nav.policy.polar_head import PolarMove

    n = len(rngs)
    out = np.empty((n, 2), dtype=np.float64)
    if isinstance(move_dist, PolarMove):
        theta = move_dist.theta.reshape(n, -1)[:, 0].double().cpu().numpy()
        kappa = move_dist.kappa.reshape(n, -1)[:, 0].double().cpu().numpy()
        if move_dist.speed_const is None:
            mu, nu = move_dist.speed_mu, move_dist.speed_nu
            a = (mu * nu).reshape(n, -1)[:, 0].double().cpu().numpy()
            b = ((1.0 - mu) * nu).reshape(n, -1)[:, 0].double().cpu().numpy()
        for i, rng in enumerate(rngs):
            th = rng.vonmises(theta[i], kappa[i])
            if move_dist.speed_const is None:
                r = move_dist.lo + move_dist.span * rng.beta(a[i], b[i])
            else:
                r = float(move_dist.speed_const)
            out[i] = (r * np.cos(th), r * np.sin(th))
    elif isinstance(move_dist, Normal):
        mean = move_dist.mean.reshape(n, -1)[:, :2].double().cpu().numpy()
        std = move_dist.stddev.reshape(n, -1)[:, :2].double().cpu().numpy()
        for i, rng in enumerate(rngs):
            out[i] = mean[i] + std[i] * rng.standard_normal(2)
    else:
        raise TypeError(f"cannot sample a {type(move_dist).__name__} movement head")
    return out.astype(np.float32)


def _bytes(t: torch.Tensor) -> torch.Tensor:
    return t.detach().contiguous().reshape(-1).view(torch.uint8)


class TensorDigest:
    """The blake2b digest of named tensors, rehashed only when one changed.

    Each call compares every tensor, as raw bytes, with the copy kept when it
    was last hashed, on the tensor's own device, and rehashes when a name,
    dtype, shape, device or byte differs (``None``, an absent ``.grad``, is a
    value too). The result therefore always equals hashing every byte now. A
    tensor's ``_version`` counter would be cheaper but misses writes through
    ``.data`` or a shared numpy view, so it is not used.
    """

    def __init__(self):
        self._copies: list | None = None
        self._digest = ""

    def __call__(self, named) -> str:
        named = [(str(n), None if t is None else t.detach()) for n, t in named]
        if self._copies is not None and self._unchanged(named):
            return self._digest
        h = hashlib.blake2b(digest_size=32)
        for n, t in named:
            h.update(n.encode() + b"\x00")
            if t is None:
                h.update(b"None")
            else:
                h.update(f"{t.dtype}|{tuple(t.shape)}|".encode())
                h.update(_bytes(t).cpu().numpy().tobytes())
        self._copies = [(n, None if t is None else t.clone()) for n, t in named]
        self._digest = h.hexdigest()
        return self._digest

    def _unchanged(self, named) -> bool:
        if len(named) != len(self._copies):
            return False
        for (n, t), (m, c) in zip(named, self._copies):
            if n != m or (t is None) != (c is None):
                return False
            if t is None:
                continue
            if t.dtype != c.dtype or t.shape != c.shape or t.device != c.device:
                return False
            if not torch.equal(_bytes(t), _bytes(c)):
                return False
        return True


class AgentHashAdapter(Adapter):
    """One protocol run of Agent-HaSH: a fresh memory, the model's frozen
    controller. See the module docstring."""

    name = "agenthash"

    def __init__(self, model: AgentHashModel):
        from hopfield import Hopfield
        from hopfield_nav.policy import channels

        self.model = model
        cfg = model.cfg
        self.cfg = cfg
        self.memory = Hopfield(model.embed_dim, beta=cfg.hopfield.beta,
                               storage_rule=cfg.hopfield.storage_rule,
                               device=str(model.device))
        self.stored: dict[int, bool] = {}      # arena index -> goal stored (locked)
        self.n_layers = int(cfg.agent.num_rnn_layers)
        self.hidden = int(cfg.agent.hidden_size)
        self.prev_action_dim = channels.prev_action_width(cfg.agent)
        self.signal_dim = 4 if cfg.agent.hopfield_mode == "discrete" else 2
        self.specs = channels.channel_specs(cfg.agent, model.embed_dim,
                                            cfg.env.observation_size)
        self._single = None
        self._episode_arena = None
        self._batch = None
        self._memory_digest = TensorDigest()
        self._controller_digest = TensorDigest()

    # -- what the run records -------------------------------------------

    def describe(self) -> dict:
        return _description(self.cfg, self.model.checkpoint)

    def run_record(self) -> dict:
        """The scaffold cache this process read and its meta.json
        (``scaffold_cache_meta`` checked it against the config)."""
        return {"checkpoint": self.model.checkpoint,
                "scaffold_cache": getattr(self.model, "scaffold_cache", None),
                "scaffold_meta": getattr(self.model, "scaffold_meta", None)}

    def fingerprint(self) -> str:
        """See the module docstring."""
        m, agent = self.memory, self.model.agent
        params = list(agent.named_parameters())
        scalars = {"num_units": m.num_units, "num_memories": m.num_memories,
                   "beta": m.beta, "scale": m.scale, "storage_rule": m.storage_rule,
                   "zero_diag": m.zero_diag, "proj_eps": m.proj_eps,
                   "locked": sorted(k for k, v in self.stored.items() if v),
                   "training": agent.training,
                   "requires_grad": [p.requires_grad for _, p in params]}
        h = hashlib.blake2b(digest_size=32)
        h.update(repr(scalars).encode())
        h.update(repr(self.cfg).encode())
        h.update(self._memory_digest([("W", m.W)]).encode())
        h.update(self._controller_digest(
            list(agent.state_dict(keep_vars=True).items())
            + [(f"{n}.grad", p.grad) for n, p in params]).encode())
        return h.hexdigest()

    # -- state ----------------------------------------------------------

    def _zeros(self, B: int) -> dict:
        return {"h": torch.zeros(self.n_layers, B, self.hidden, device=self.model.device)}

    # -- the step -------------------------------------------------------

    def policy_input(self, obs: list[Obs]) -> torch.Tensor:
        """x, (B, 1, input_dim): what ``agent_step`` builds for one row, for
        rows in different arenas, from the driver's ``Obs``."""
        from hopfield_nav.policy import channels
        from hopfield_nav.rollout import signal as signal_ops

        cfg, vh, dev = self.cfg, self.model.vh, self.model.device
        B = len(obs)
        pos = np.array([o.env.current_location for o in obs], dtype=np.int32).reshape(B, 2)
        off = (np.array([o.arena.offset[0] for o in obs], dtype=np.int64),
               np.array([o.arena.offset[1] for o in obs], dtype=np.int64))
        f32 = torch.float32
        emb_np = vh.get_encoded_state(pos, off)
        emb = torch.from_numpy(emb_np).float().to(dev)
        D = emb.shape[1]
        hop = self.memory
        W = None
        if cfg.agent.input_hopfield_signal and hop.num_memories > 0:
            sig_t, q, _mask, W = signal_ops.hopfield_signal_at(
                vh, cfg, emb_np, emb, pos, off, hop, True, dev, D)
            if cfg.agent.input_hopfield_raw and cfg.agent.hopfield_mode != "discrete":
                hop_signal = torch.from_numpy(q.astype(np.float32)).to(dev)
            else:
                hop_signal = sig_t
        else:
            hop_signal = torch.zeros(B, self.signal_dim, device=dev)
        disp = np.stack([np.asarray(o.prev_displacement, dtype=np.float32) for o in obs])
        prev_action = np.stack([np.asarray(o.prev_action, dtype=np.float32) for o in obs])
        if prev_action.shape != (B, self.prev_action_dim):
            raise ValueError(f"prev_action has shape {prev_action.shape}, the policy "
                             f"reads {(B, self.prev_action_dim)}")
        values = {
            "current_reward": torch.tensor([[o.reward] for o in obs], device=dev, dtype=f32),
            "prev_reward": torch.tensor([[o.prev_reward] for o in obs], device=dev, dtype=f32),
            "encoded_state": emb,
            "hopfield_signal": hop_signal,
            "prev_action": torch.from_numpy(prev_action).to(dev),
            "prev_displacement": torch.from_numpy(disp).view(B, 2).to(dev),
            "goal_in_memory": torch.tensor(
                [[1.0 if self.stored.get(o.arena.index, False) else 0.0] for o in obs],
                device=dev),
        }
        if cfg.agent.input_sensory:
            values["sensory"] = torch.from_numpy(
                np.stack([o.view for o in obs])).float().to(dev)
        if cfg.agent.input_hopfield_multistep and cfg.agent.hopfield_mode == "continuous":
            if hop.num_memories > 0 and W is None:
                W = vh.gram_schmidt_projection(pos, off)
            msq = signal_ops.multistep_q(
                vh, cfg, emb_np, emb, hop, True, W if hop.num_memories > 0 else None,
                cfg.agent.input_hopfield_multistep, D, dev)
            for s, q_s in msq.items():
                values[channels.multistep_name(s)] = torch.from_numpy(
                    q_s.astype(np.float32)).to(dev)
        return channels.build_policy_input(self.specs, values, batch_size=B).unsqueeze(1)

    @torch.no_grad()
    def _step(self, obs: list[Obs], state: dict, rows: torch.Tensor) -> np.ndarray:
        h = state["h"][:, rows].contiguous()
        move_dist, _store, _value, h_next = self.model.agent.forward(self.policy_input(obs), h)
        acts = sample_actions(move_dist, [o.rng for o in obs])
        state["h"][:, rows] = h_next
        return acts

    # -- one episode at a time --------------------------------------------

    def begin_episode(self, arena: Arena, start, mode: str) -> None:
        self._single = self._zeros(1)
        self._episode_arena = arena

    def act(self, obs: Obs) -> np.ndarray:
        rows = torch.zeros(1, dtype=torch.long, device=self.model.device)
        return self._step([obs], self._single, rows)[0]

    def store_pattern(self, cell, arena: Arena) -> torch.Tensor:
        """The pattern a store at ``cell`` writes (``agent_step``'s
        ``store_embedding``): the goal cell's when off-cell stores are off."""
        pos = np.array([cell], dtype=np.int32)
        allow = getattr(self.cfg.env, "allow_offcell_store", True)
        pat = self.model.vh.get_store_patterns(
            pos, arena.offset, at_goal_mask=np.array([True]), goal=arena.goal,
            allow_offcell=allow)
        return torch.from_numpy(np.asarray(pat)).float().to(self.model.device)[0]

    def end_episode(self, mode: str, result: EpisodeResult) -> bool:
        """Store-allowed and reached: the oracle store at the arrival, unless
        this arena's goal is already stored (the lock). Otherwise nothing."""
        arena, self._single, self._episode_arena = self._episode_arena, None, None
        if mode != STORE or not result.reached or self.stored.get(result.arena, False):
            return False
        if arena is None or arena.index != result.arena:
            raise RuntimeError("a store for an arena the episode did not run in")
        self.memory.input_memory(self.store_pattern(result.final_cell, arena))
        self.stored[result.arena] = True
        return True

    # -- batched evaluation ---------------------------------------------

    def begin_eval_batch(self, arenas, starts) -> None:
        self._batch = self._zeros(len(arenas))

    def act_batch(self, obs: list[Obs], rows: np.ndarray) -> np.ndarray:
        idx = torch.as_tensor(rows, dtype=torch.long, device=self.model.device)
        return self._step(obs, self._batch, idx)

    def end_eval_batch(self, results) -> None:
        self._batch = None
