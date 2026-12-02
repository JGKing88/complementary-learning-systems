"""RolloutCollector: orchestrates env + vectorhash + encoder + hopfield per step.

Per timestep:
  1. raw_obs from VecEnv
  2. VectorHash recall → g_hot → decode to position
  3. Look up encoded_Phi[position] → embedding
  4. Hopfield recall (per-batch) → signal
  5. Build RNN input → agent forward → actions
  6. If store: hopfield.input_memory(embedding)
  7. VecEnv.step_batch(move_action)
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from ..policy import channels
from . import signal
from . import visited as visited_mod
from .diagnostics import RegimeDiagnostics, on_perimeter
from .task_stats import TaskTracker
from ..world import episode
from ..config import TrainConfig
from hopfield import Hopfield, recall_per_env_batch, recall_per_env_batch_trajectory
from ..world.scaffold import VectorHash
from ..world.vec_env import VecEnv, ContinuousVecEnv, obs_psi
from ..memory import backend as memory_backend
from ..world.env import GridEnv, at_goal
from ..policy.agent import NavAgent
from .types import RolloutBatch
from ..utils import classify_direction_batch, direction_to_onehot
from .oracles import novelty_action_batch_discrete, novelty_action_batch_continuous


class RolloutCollector:
    """Collects batched rollouts for one world."""

    def __init__(
        self,
        vectorhash: VectorHash,
        cfg: TrainConfig,
        embed_dim: int,
        device: torch.device,
    ) -> None:
        self.vectorhash = vectorhash
        self.cfg = cfg
        self.embed_dim = embed_dim
        self.device = device
        self.B = cfg.batch_envs
        self.T = cfg.steps_per_rollout
        # Goal memory backend (docs/GRID_MLP_NAV_PLAN.md). None = Hopfield, and
        # every Hopfield line below runs exactly as before.
        memory_backend.validate(cfg)
        self.memory_readout = (memory_backend.readout_for(cfg)
                               if memory_backend.is_kv(cfg) else None)
        # Idea 3 (GRID_MLP_NAV_PLAN §7): no memory at all. The task regime's
        # first-touch "store" still flips the goal-found flag (it ends the
        # search shaping), but nothing is written and nothing is read.
        self.no_memory = memory_backend.is_none(cfg)
        self.grid_code = (memory_backend.grid_code_for(cfg)
                          if getattr(cfg.agent, "input_grid_code", False) else None)

    def collect_rollout(
        self,
        env: GridEnv,
        agent: NavAgent,
        hopfields: list[Hopfield] | Hopfield,
        *,
        allow_store: bool,
        h_rnn: torch.Tensor | None = None,
        env_offset: tuple[int, int] = (0, 0),
        update_idx: int = 0,
        aux_scale: float = 1.0,
        epsilon_now: float = 0.0,
        goal_in_memory_init: bool = False,
        ends_on_goal: bool = False,
        task_mode: bool = False,
        store_fired_init: np.ndarray | None = None,
        freeze_done_state: bool = False,
        teacher_beta: float | None = None,
        teacher_noise_deg: float = 30.0,
    ) -> RolloutBatch:
        """Collect one rollout of T steps across B parallel episodes in one env.

        Args:
            env: The base environment (VecEnv created internally).
            agent: Policy network (eval mode).
            hopfields: List of B Hopfield instances, or single shared instance.
            allow_store: May the agent's store action write to memory? Required,
                with no default, so every caller states its intent. Until 2026-08
                this was inferred from `isinstance(hopfields, list)`, which made
                the type of the object silently carry a policy decision -- and
                made `train_navigate`'s store head inert for reasons no single
                file recorded.
            h_rnn: Initial RNN hidden state or None.
            env_offset: (C_X, C_Y) global offset for this env in the VectorHash grid.
            update_idx: Current training update (1-indexed). Used for auto_store_warmup gating.
            task_mode: The task-faithful regime (docs/TASK_FAITHFUL_PLAN.md):
                an oracle writes the goal at each trajectory's FIRST touch and
                never again, the agent's store head never writes, novelty /
                revisit shaping and epsilon apply only before that write, and
                per-trajectory task statistics are returned. Needs a list of
                B Hopfields (allow_store=True).
            store_fired_init: (B,) bool -- task_mode visits > 1: which
                trajectories arrive with the goal already in their memory.
            aux_scale: Scalar in [0, 1] applied to store_bonus this rollout (for linear annealing).
            freeze_done_state: with ``ends_on_goal``, a finished row's
                recurrent state stops changing (it would otherwise keep
                stepping on its frozen at-goal input), and the rollout stops
                once every row has finished, its remaining steps marked not
                alive. Idea 3's lifetimes (training/lifetime.py) carry that
                state into the next trial, so it must be the state right
                after the row's last real step.
            teacher_beta: idea 3's supervised training (GRID_MLP_NAV_PLAN
                §7.6). None = no teacher, and nothing below changes. Otherwise
                every step is labelled with the teacher's move -- toward the
                nearest unvisited cell until this row has touched the goal
                (``novelty_action_batch_continuous``), straight at the goal
                after; under ``TrainConfig.teacher_mode`` "goal" (B9), straight
                at the goal from the first step -- at ``label_speed_frac`` of
                the step range, and with probability ``teacher_beta`` per row and
                step the teacher's move, turned by Gaussian noise of
                ``teacher_noise_deg``, is the one executed. The label is the
                clean move, so the previous action does not give the next one
                away. Also records the vector to the goal and whether the goal
                was known before each step (``goal_disp``, ``goal_known``).

        Returns:
            RolloutBatch with all tensors on self.device.
        """
        cfg = self.cfg
        B, T = self.B, self.T
        # `shared_hopfield` keeps only its structural job: whether to index
        # `hopfields[b]` or use one object for the whole batch. Whether a write
        # is *permitted* is `allow_store`, declared by the caller.
        shared_hopfield = not isinstance(hopfields, list)
        # Idea 4 trained by RL (policy/memory_agent.py): the memory is inside
        # the agent; the collector only feeds it (memory_input channel).
        trainable_memory = bool(getattr(agent, "has_trainable_memory", False))
        if allow_store and shared_hopfield:
            raise ValueError(
                "allow_store=True needs one Hopfield per trajectory: with a "
                "single shared instance all B trajectories would write into the "
                "same memory and contaminate each other. Pass a list of B."
            )
        auto_store_active = (
            allow_store                     # auto-store forces a *write*
            and cfg.hopfield.auto_store_warmup > 0
            and update_idx <= cfg.hopfield.auto_store_warmup
        )
        teacher_on = teacher_beta is not None
        if teacher_on and (cfg.agent.movement_mode != "continuous" or not task_mode):
            raise ValueError("the supervised teacher runs continuous task-mode rollouts")
        if freeze_done_state and not ends_on_goal:
            raise ValueError("freeze_done_state needs ends_on_goal")
        if (self.memory_readout is not None or self.no_memory) and not task_mode:
            raise NotImplementedError(
                f"memory_backend={cfg.agent.memory_backend!r} runs the task "
                "regime only (GRID_MLP_NAV_PLAN stage 1)")
        if task_mode:
            if not allow_store:
                raise ValueError("task_mode needs allow_store=True (the oracle "
                                 "write at the first goal touch)")
            # The write is the protocol, not a warm-up device.
            auto_store_active = True
        auto_nav_active = (
            cfg.hopfield.auto_nav_warmup > 0
            and update_idx <= cfg.hopfield.auto_nav_warmup
        )
        effective_bonus = cfg.hopfield.store_bonus * aux_scale

        # DAgger BC mode: record teacher labels, but let the student act on
        # its own sample. When collect_teacher is True, auto_nav teacher-
        # forcing is suppressed so the student visits its own distribution.
        collect_teacher = (cfg.training_mode == "bc")
        # The teacher only trusts the Hopfield-direction reading when a
        # **goal** pattern is known to be in memory. We track per env whether
        # a store fired *while at goal* this rollout — that's the only way
        # the agent can plant a trustworthy memory. Store-firings at non-goal
        # cells (common early in training) would populate the Hopfield with
        # nonsense and make a naive `has_memory` gate steer the student toward
        # junk. With pre-populated distractors, `has_memory` is True from step
        # zero but no goal-memory exists until the agent stores at goal.
        # When `goal_in_memory_init=True` (caller-declared: pre_stored
        # rollouts where the goal pattern was loaded into the Hopfield
        # before the rollout started), initialize all B trajectories' bit
        # to True. This matches eval-time semantics for evaluate_navigation
        # (which hardcodes goal_in_memory=True since the eval pre-loads goal).
        agent_goal_store_fired = np.full(B, goal_in_memory_init, dtype=bool)
        if store_fired_init is not None:
            agent_goal_store_fired = np.asarray(store_fired_init, dtype=bool).copy()
            if agent_goal_store_fired.shape != (B,):
                raise ValueError(f"store_fired_init must be ({B},), got "
                                 f"{agent_goal_store_fired.shape}")
        # Task statistics (docs/TASK_FAITHFUL_PLAN.md §4): which trajectories
        # arrived with the goal stored, when each first touched it, how much
        # it had covered by then, and how the later touches are spaced.
        _task = TaskTracker(agent_goal_store_fired) if task_mode else None

        if cfg.agent.movement_mode == "continuous":
            vec = ContinuousVecEnv(
                env, batch_size=B,
                scale=cfg.env.continuous_scale,
                normalize=cfg.env.continuous_normalize,
                max_action_norm=cfg.env.max_action_norm,
                min_action_norm=cfg.env.min_action_norm,
            )
        else:
            vec = VecEnv(env, batch_size=B)
        vec.reset_all()

        # The at-goal contract this rollout runs under, stated rather than
        # inherited from whichever env class was constructed. When goals_active
        # is False the env reports no at-goal rows at all, so the contract has
        # nothing to act on and behavior is unchanged.
        goal_contract = episode.contract_for(
            "training_rollout",
            reset_state=cfg.env.reset_state_on_teleport)
        if ends_on_goal:
            # Reaching the goal ends the trajectory, so there is nothing to
            # teleport to and no next segment whose state would need clearing.
            # Stating it here keeps the contract the single description of what
            # an at-goal step does.
            goal_contract = episode.with_overrides(
                goal_contract, teleport=False, reset_state=False)

        # Per-row episode end. A row that reaches the goal is frozen for the
        # rest of the rollout: not stepped, not teleported, and masked out of
        # every loss. Per row rather than per rollout because B trajectories
        # share one env and one codebook -- they finish at different steps, and
        # cutting the whole rollout at the first arrival would throw away the
        # others' remaining experience.
        done = np.zeros(B, dtype=bool)

        # Determine input dimensions for signal
        signal_dim = channels.signal_width(cfg.agent)
        prev_action_dim = channels.prev_action_width(cfg.agent)
        # The policy input layout, resolved once: both assembly sites below
        # (per-step and truncation bootstrap) build against this same list.
        input_specs = channels.channel_specs(
            cfg.agent, self.embed_dim, cfg.env.observation_size,
        )

        # Enrichment buffers: prev_reward and prev_action feed step t's input
        # based on step t-1's outcomes. Initialized to zero at rollout start;
        # reset to zero for envs that just teleported (post-goal-reach).
        prev_reward_t = torch.zeros(B, 1, device=self.device)
        prev_action_t = torch.zeros(B, prev_action_dim, device=self.device)
        # The displacement the env actually produced, which is not the action:
        # the norm clamp rescales it and the arena clip truncates it at a wall.
        prev_disp_t = torch.zeros(B, 2, device=self.device)
        # A SECOND copy of the same quantity, for the persistence bonus under
        # `persistence_realized`. Separate from prev_disp_t because the shaping
        # cosine is computed numpy-side while prev_disp_t is a device tensor
        # feeding the observation -- not because their reset behaviour differs.
        # Both are zeroed together in the teleport block below.
        prev_disp_shaping = np.zeros((B, 2), dtype=np.float32)

        # Auxiliary visitation targets (§24.2 lever B). For each of 8 compass
        # directions at `aux_visited_radius`, had the agent already visited that
        # cell when it acted? Recorded only when the head exists, so a run
        # without it pays nothing and its RolloutBatch carries None.
        # One probe, two consumers: the auxiliary head's target (§24.2 lever B)
        # and the diagnostic input channel (§27.5). Shared so the diagnostic
        # tests exactly what the head was trained on. See rollout/visited.py.
        vis_probe = visited_mod.probe_for(cfg, B)
        vis_channel_on = getattr(cfg.agent, "input_visited", False)
        abs_pos_on = getattr(cfg.agent, "input_abs_position", False)
        aux_head_on = getattr(cfg.agent, "aux_visited_weight", 0.0) > 0
        all_visited_targets = (
            torch.zeros(B, T, visited_mod.N_DIR, device=self.device)
            if aux_head_on else None)
        # Defensive: the bootstrap reads this, and the loop always sets it, but
        # an empty rollout would otherwise leave it unbound.
        _last_vis = torch.zeros(B, visited_mod.N_DIR, device=self.device)

        # Buffers
        all_obs = torch.zeros(B, T, getattr(agent, "obs_dim", agent.rnn.input_size),
                              device=self.device)
        if cfg.agent.movement_mode == "discrete":
            all_move_actions = torch.zeros(B, T, dtype=torch.long, device=self.device)
        else:
            all_move_actions = torch.zeros(B, T, 2, device=self.device)
        all_store_actions = torch.zeros(B, T, device=self.device)
        all_move_lp = torch.zeros(B, T, device=self.device)
        all_store_lp = torch.zeros(B, T, device=self.device)
        all_values = torch.zeros(B, T, device=self.device)
        all_rewards = torch.zeros(B, T, device=self.device)
        all_goal_reached = torch.zeros(B, T, device=self.device)  # 1 if agent is at goal this step
        all_explore_mask = torch.zeros(B, T, device=self.device)
        # 1 where the executed action came from the policy sample, 0 where it
        # was replaced by an off-policy override (ε-explore or auto-nav teacher
        # forcing). PPO move_loss masks these out — those steps were env
        # exploration, not policy gradient signal, and including them blows
        # up the importance ratio under narrow / unfrozen std.
        all_policy_action_mask = torch.ones(B, T, device=self.device)
        # 1 while row b's episode was still running. Only populated under
        # `ends_on_goal`; left None otherwise so PPO keeps its old reduction
        # rather than multiplying by a mask of ones.
        all_alive_mask = torch.ones(B, T, device=self.device)

        # Per-update rollout diagnostics (docs/DUAL_TRAINING.md §7). Continuous
        # only: `cos(a, q)` needs an action vector, and every phase-2 run is
        # continuous. Costs one dot product and four norms per step.
        _diag = (RegimeDiagnostics(B)
                 if cfg.agent.movement_mode == "continuous" else None)
        # task_mode splits the same statistics by phase: `_diag` takes the
        # steps before a trajectory's goal was stored (its cos_aq is chase_q),
        # `_diag_post` the steps after (follow_q).
        _diag_post = (RegimeDiagnostics(B)
                      if (task_mode and _diag is not None) else None)

        # §7.7.2's channel: the fraction of the 1024-dim recall the local 2-D
        # chart explains. Resolved once so the two input-assembly sites and
        # the signal call cannot disagree about whether it is on.
        chart_on = getattr(cfg.agent, "input_chart_frac", False)

        # Novelty bonus: track per-rollout visited cells (B, size, size) bool.
        # +novelty_reward on first visit during the explore phase; revisits get 0.
        # BC mode also needs this buffer for the novelty-action teacher.
        novelty_on = cfg.hopfield.novelty_reward > 0
        revisit_on = cfg.hopfield.revisit_penalty > 0
        wall_on = cfg.hopfield.wall_penalty > 0
        persistence_on = cfg.hopfield.persistence_bonus > 0
        # visited_cells is needed for novelty + revisit shaping (and BC novelty
        # teacher). Wall + persistence shaping only need positional / action
        # info, not visited_cells.
        need_visited = novelty_on or revisit_on or collect_teacher or teacher_on
        if need_visited:
            visited_cells = np.zeros((B, cfg.env.size, cfg.env.size), dtype=bool)
            # Mark initial positions as visited so first step doesn't award novelty for starting cell
            init_pos = vec.positions()
            visited_cells[np.arange(B), init_pos[:, 0], init_pos[:, 1]] = True

        # BC teacher-label buffers (populated only in collect_teacher mode).
        if collect_teacher:
            if cfg.agent.movement_mode == "discrete":
                teacher_move = torch.zeros(B, T, dtype=torch.long, device=self.device)
            else:
                teacher_move = torch.zeros(B, T, 2, device=self.device)
            teacher_store = torch.zeros(B, T, device=self.device)
            move_label_mask = torch.zeros(B, T, device=self.device)
            store_label_mask = torch.zeros(B, T, device=self.device)
            trust_hop_mask = torch.zeros(B, T, device=self.device)

        # Idea 3's supervised teacher (see the docstring). Its own RNG, seeded
        # from numpy's global stream, so the env's streams are untouched.
        if teacher_on:
            teacher_rng = np.random.RandomState(np.random.randint(2 ** 31 - 1))
            # Inside the speed Beta's support: the label must have a finite
            # likelihood under the polar head.
            _lo = float(cfg.env.min_action_norm or 0.0)
            _hi = float(cfg.env.max_action_norm or 1.0)
            # B9: TrainConfig.label_speed_frac (0.9, the speed this teacher
            # has always used) and teacher_mode ("goal": straight at the goal
            # from the first step, the in-weights agents' labels).
            teacher_speed = _lo + float(getattr(cfg, "label_speed_frac", 0.9)) * (_hi - _lo)
            teacher_goal_only = getattr(cfg, "teacher_mode", "search_then_goal") == "goal"
            teacher_lbl = torch.zeros(B, T, 2, device=self.device)
            teacher_lmask = torch.zeros(B, T, device=self.device)
            goal_disp_buf = torch.zeros(B, T, 2, device=self.device)
            goal_known_buf = torch.zeros(B, T, device=self.device)

        # Caching for the Gram-Schmidt basis. We invalidate the cache for an
        # env on (a) the very first step (cached_W=None forces full recompute),
        # (b) every recompute_interval steps, and (c) the step right after a
        # teleport (the cached W was computed at a now-stale position).
        cached_W: np.ndarray | None = None
        invalidated_envs = np.zeros(B, dtype=bool)

        agent.eval()
        with torch.no_grad():
            for t in range(T):
                # 1. Positions → embeddings
                positions = vec.positions()  # (B, 2) int

                # 2. Current reward from current position (before acting)
                at_goal_mask = at_goal(vec)
                # The flag as it stood when this step's action is chosen; the
                # store below may flip it for the at-goal rows.
                fired_pre = agent_goal_store_fired.copy()
                if _task is not None:
                    _task.observe(
                        t, at_goal_mask,
                        visited_cells.sum(axis=(1, 2)) if need_visited else None)
                if vec.goals_active:
                    current_reward = np.where(
                        at_goal_mask, cfg.env.goal_reward, -cfg.env.time_penalty
                    ).astype(np.float32)
                else:
                    current_reward = np.full(at_goal_mask.shape, -cfg.env.time_penalty, dtype=np.float32)
                current_reward_t = torch.from_numpy(current_reward).to(self.device).unsqueeze(1)  # (B, 1)

                # 3. Look up embeddings from encoded_Phi
                embeddings_np = self.vectorhash.get_encoded_state(
                    visited_mod.alias_positions(
                        positions, getattr(cfg.hopfield, 'alias_mod', 0)),
                    env_offset)
                embeddings = torch.from_numpy(embeddings_np).float().to(self.device)

                # 3b. Raw sensory observations from env codebook (if agent uses them)
                if cfg.agent.input_sensory:
                    sensory_np = vec.obs_batch()
                    sensory = torch.from_numpy(sensory_np).float().to(self.device)
                    # Training-only regulariser (TrainConfig.obs_dropout):
                    # the dropped observation is what goes into `all_obs`,
                    # so PPO trains on exactly what the policy acted on.
                    _od = float(getattr(cfg, "obs_dropout", 0.0) or 0.0)
                    if _od > 0.0:
                        sensory = sensory * (torch.rand_like(sensory) >= _od)
                else:
                    sensory = None

                # 4. Hopfield signal (and raw projected displacement q for teacher forcing).
                # Build per-env recompute mask: full recompute on first step, every
                # recompute_interval steps, or for any env that just teleported.
                if cached_W is None or (t % cfg.recompute_interval == 0):
                    recompute_mask = np.ones(B, dtype=bool)
                else:
                    recompute_mask = invalidated_envs.copy()
                invalidated_envs[:] = False

                if trainable_memory:
                    # Idea 4 trained by RL (policy/memory_agent.py): the agent
                    # runs its own memory on the memory_input channel and fills
                    # d and c itself, so those slots are placeholders here. The
                    # oracle store flag goes in with this step, by step 7's rule.
                    in_explore_pre = cfg.explore_steps is None or t < cfg.explore_steps
                    store_now = ((auto_store_active & at_goal_mask) & ~agent_goal_store_fired
                                 if (allow_store and in_explore_pre)
                                 else np.zeros(B, dtype=bool))
                    mem_input_np = self._memory_input(vec, positions, env_offset, store_now)
                    q_full = np.zeros((B, 2), dtype=np.float32)
                    memory_mask = np.zeros(B, dtype=bool)
                    memory_conf = np.zeros(B, dtype=np.float32)
                    hopfield_signal = torch.zeros(B, signal_dim, device=self.device)
                    new_W, chart_np, multistep_q = None, None, {}
                elif self.no_memory:
                    # Nothing to read. q is zero so the diagnostics' cos(a, q)
                    # stays undefined rather than inventing a direction.
                    q_full = np.zeros((B, 2), dtype=np.float32)
                    memory_mask = np.zeros(B, dtype=bool)
                    hopfield_signal = torch.zeros(B, signal_dim, device=self.device)
                    new_W, chart_np, multistep_q = None, None, {}
                elif self.memory_readout is not None and getattr(
                        hopfields, "is_recurrent_goal_bank", False):
                    # Idea 4's recurrent memory (memory/recurrent_goal.py):
                    # the oracle write happens inside this read, so its flag
                    # is set first, by the rule step 7 applies to the table.
                    # Rows that finished their trial are not stepped.
                    in_explore_pre = cfg.explore_steps is None or t < cfg.explore_steps
                    store_now = ((auto_store_active & at_goal_mask) & ~agent_goal_store_fired
                                 if (allow_store and in_explore_pre)
                                 else np.zeros(B, dtype=bool))
                    hopfields.set_store_flags(store_now)
                    _d, q_full, memory_mask, memory_conf = hopfields.signal(
                        self.memory_readout, vec.obs_batch(), obs_psi(vec, None),
                        positions, env_offset, active=~done)
                    hopfield_signal = torch.from_numpy(_d).float().to(self.device)
                    new_W, chart_np, multistep_q = None, None, {}
                elif self.memory_readout is not None:
                    # Sensory-keyed recall + grid MLP: d rides the q slot,
                    # c goes on memory_conf. Queried with the view the agent
                    # actually saw (before obs_dropout), at its heading.
                    _d, q_full, memory_mask, memory_conf = self.memory_readout.signal(
                        hopfields, vec.obs_batch(), obs_psi(vec, None),
                        positions, env_offset)
                    hopfield_signal = torch.from_numpy(_d).float().to(self.device)
                    new_W, chart_np, multistep_q = None, None, {}
                else:
                    _sig_out = self._hopfield_signal_at(
                        embeddings_np, embeddings, positions, env_offset,
                        hopfields, shared_hopfield, signal_dim,
                        cached_W=cached_W, recompute_mask=recompute_mask,
                        return_chart=chart_on,
                    )
                    if chart_on:
                        hopfield_signal, q_full, memory_mask, new_W, chart_np = \
                            _sig_out
                    else:
                        hopfield_signal, q_full, memory_mask, new_W = _sig_out
                        chart_np = None
                    multistep_q = self._compute_multistep_q(
                        embeddings_np, embeddings, hopfields, shared_hopfield,
                        cached_W if new_W is None else new_W,
                        cfg.agent.input_hopfield_multistep,
                    )
                if new_W is not None:
                    cached_W = new_W

                # 4b. Teacher action (auto-nav warmup): override move_action for any env
                # that has a stored memory with the Hopfield-suggested direction.
                # Re-scoring log_prob under the current policy is handled inside the agent.
                # DAgger BC mode records labels instead of overriding actions — the
                # student must visit its own state distribution, so the override is
                # suppressed. Labels are attached further down.
                # Compose epsilon-explore + auto-nav overrides. Both write into
                # the agent's move_action_override slot; if naively assigned in
                # sequence, the second one clobbers the first. We resolve with
                # epsilon precedence on its mask, auto_nav filling memory_mask
                # elsewhere. Both branches re-score log_prob inside
                # get_action_and_value so PPO's ratio stays well-defined.
                move_action_override = None
                move_override_mask = None
                eps_action: torch.Tensor | None = None
                eps_mask: torch.Tensor | None = None
                if epsilon_now > 0 and not collect_teacher:
                    eps_roll = torch.rand(B, device=self.device)
                    candidate_mask = eps_roll < epsilon_now
                    if task_mode:
                        # Epsilon is a search device: off once the goal is
                        # in this trajectory's memory.
                        candidate_mask &= torch.from_numpy(
                            ~fired_pre).to(self.device)
                    if candidate_mask.any():
                        if cfg.agent.movement_mode == "continuous":
                            theta = torch.rand(B, device=self.device) * (2 * math.pi)
                            rand_vec = torch.stack(
                                [torch.cos(theta), torch.sin(theta)], dim=-1,
                            )
                            eps_action = rand_vec.unsqueeze(1)  # (B, 1, 2)
                        else:
                            rand_idx = torch.randint(
                                0, 4, (B,), device=self.device, dtype=torch.long,
                            )
                            eps_action = rand_idx.unsqueeze(1)  # (B, 1)
                        eps_mask = candidate_mask

                nav_action: torch.Tensor | None = None
                nav_mask: torch.Tensor | None = None
                if auto_nav_active and memory_mask.any() and not collect_teacher:
                    if cfg.agent.movement_mode == "discrete":
                        teacher_idx = classify_direction_batch(q_full)
                        nav_action = torch.from_numpy(
                            teacher_idx.astype(np.int64)
                        ).to(self.device).unsqueeze(1)  # (B, 1)
                    else:
                        mag = np.linalg.norm(q_full, axis=-1, keepdims=True).clip(1e-8)
                        teacher_vec = (q_full / mag).astype(np.float32)
                        nav_action = torch.from_numpy(
                            teacher_vec
                        ).to(self.device).unsqueeze(1)  # (B, 1, 2)
                    nav_mask = memory_mask

                if eps_action is not None and nav_action is not None:
                    # Both fire: epsilon wins on its mask, nav fills the rest of memory_mask.
                    if cfg.agent.movement_mode == "continuous":
                        move_action_override = torch.where(
                            eps_mask.view(-1, 1, 1), eps_action, nav_action,
                        )
                    else:
                        move_action_override = torch.where(
                            eps_mask.view(-1, 1), eps_action, nav_action,
                        )
                    move_override_mask = eps_mask | nav_mask
                elif eps_action is not None:
                    move_action_override = eps_action
                    move_override_mask = eps_mask
                elif nav_action is not None:
                    move_action_override = nav_action
                    move_override_mask = nav_mask

                if teacher_on:
                    # The labels, every step; the executed move on a beta
                    # fraction of rows (epsilon is off in supervised stages).
                    pos_c = vec.positions_continuous()
                    to_goal = np.asarray(vec._goal, dtype=np.float32)[None, :] - pos_c
                    g_unit = to_goal / np.maximum(
                        np.linalg.norm(to_goal, axis=1, keepdims=True), 1e-6)
                    if teacher_goal_only:
                        # B9: no search; the arena is an open square and the
                        # goal lies inside it, so the straight line never
                        # meets a wall.
                        clean = g_unit.astype(np.float32)
                    else:
                        nov = novelty_action_batch_continuous(
                            pos_c, visited_cells, cfg.env.size, teacher_rng)
                        clean = np.where(fired_pre[:, None], g_unit, nov).astype(np.float32)
                    ang = np.arctan2(clean[:, 1], clean[:, 0]) + teacher_rng.normal(
                        0.0, np.deg2rad(teacher_noise_deg), B)
                    noisy = np.stack([np.cos(ang), np.sin(ang)], 1).astype(np.float32)
                    teacher_lbl[:, t] = torch.from_numpy(clean * teacher_speed).to(self.device)
                    goal_disp_buf[:, t] = torch.from_numpy(to_goal.astype(np.float32)).to(self.device)
                    goal_known_buf[:, t] = torch.from_numpy(
                        fired_pre.astype(np.float32)).to(self.device)
                    # An at-goal step's move is discarded, so it is not a label.
                    teacher_lmask[:, t] = torch.from_numpy(
                        (~at_goal_mask).astype(np.float32)).to(self.device)
                    take = torch.from_numpy(
                        teacher_rng.rand(B) < float(teacher_beta)).to(self.device)
                    if take.any():
                        t_act = torch.from_numpy(noisy * teacher_speed).to(
                            self.device).unsqueeze(1)
                        if move_action_override is None:
                            move_action_override, move_override_mask = t_act, take
                        else:
                            move_action_override = torch.where(
                                take.view(-1, 1, 1), t_act, move_action_override)
                            move_override_mask = move_override_mask | take

                # 4c. BC teacher-label computation. Movement label:
                #   has_memory=True  -> Hopfield-derived direction (student
                #                       learns to reproduce its own input).
                #   has_memory=False -> novelty action (first-visit neighbor).
                # Store label: 1 at goal else 0.
                # Masks: skip movement label at goal (env about to teleport);
                # optionally skip pre-memory nav labels when supervise_explore=False.
                if collect_teacher:
                    has_memory_np = memory_mask.cpu().numpy()
                    # Trust Hopfield-as-goal-direction only when (a) memory is
                    # populated AND (b) the agent has stored while *at goal*
                    # this rollout. Mid-training the agent can also fire store
                    # at non-goal cells — treating such memories as reliable
                    # would teach the student to follow junk recalls. With
                    # distractors pre-populated, has_memory is True from step 0
                    # but no goal pattern is present until the agent stores at
                    # goal — this gate handles both cases uniformly.
                    trust_hop = has_memory_np & agent_goal_store_fired
                    if cfg.agent.movement_mode == "discrete":
                        hop_idx = classify_direction_batch(q_full)                 # (B,) int
                        nov_idx = novelty_action_batch_discrete(
                            positions, visited_cells, cfg.env.size, vec._rng,
                            fallback=cfg.bc.novelty_fallback,
                        )
                        tm_t = np.where(trust_hop, hop_idx, nov_idx).astype(np.int64)
                        teacher_move[:, t] = torch.from_numpy(tm_t).to(self.device)
                    else:
                        mag = np.linalg.norm(q_full, axis=-1, keepdims=True).clip(1e-8)
                        hop_vec = (q_full / mag).astype(np.float32)                # (B, 2)
                        pos_cont = (
                            vec.positions_continuous()
                            if hasattr(vec, "positions_continuous")
                            else positions.astype(np.float32)
                        )
                        nov_vec = novelty_action_batch_continuous(
                            pos_cont, visited_cells, cfg.env.size, vec._rng,
                        )
                        tm_t = np.where(trust_hop[:, None], hop_vec, nov_vec).astype(np.float32)
                        teacher_move[:, t] = torch.from_numpy(tm_t).to(self.device)

                    teacher_store[:, t] = torch.from_numpy(
                        at_goal_mask.astype(np.float32)
                    ).to(self.device)

                    move_valid = ~at_goal_mask
                    if not cfg.bc.supervise_explore:
                        # `supervise_explore=False` means only supervise trusted
                        # post-memory nav — gate on trust_hop, not raw has_memory.
                        move_valid = move_valid & trust_hop
                    move_label_mask[:, t] = torch.from_numpy(
                        move_valid.astype(np.float32)
                    ).to(self.device)
                    # trust_hop_mask: 1 wherever the teacher's move label is a
                    # Hopfield-direction (post-store-at-goal) label AND the step
                    # is non-at-goal (i.e., move_valid AND trust_hop). Used to
                    # upweight nav labels in the BC loss.
                    trust_hop_mask[:, t] = torch.from_numpy(
                        ((~at_goal_mask) & trust_hop).astype(np.float32)
                    ).to(self.device)
                    store_label_mask[:, t] = 1.0

                # 5. Build RNN input. Two extra enrichment channels (gated by
                # config flags) carry information the RNN would otherwise have
                # to reconstruct from hidden state alone: prev_reward (did my
                # last step land on goal?) and prev_action. Raw hopfield
                # feeds the unnormalized q so magnitude encodes memory presence
                # + signal confidence — the agent reads "is there a memory" off
                # ‖q‖ instead of a ground-truth flag.
                if (cfg.agent.input_hopfield_raw
                        and cfg.agent.hopfield_mode == "continuous"):
                    sig_for_rnn = torch.from_numpy(q_full).float().to(self.device)
                else:
                    sig_for_rnn = hopfield_signal

                values = {
                    "current_reward": current_reward_t,
                    "prev_reward": prev_reward_t,
                    "encoded_state": embeddings,
                    "hopfield_signal": sig_for_rnn,
                    "prev_action": prev_action_t,
                    "prev_displacement": prev_disp_t,
                    "goal_in_memory": torch.from_numpy(
                        agent_goal_store_fired.astype(np.float32)
                    ).to(self.device).unsqueeze(-1),
                }
                # CHANNEL DROPOUT, training rollouts only -- evaluation always
                # sees the full input. The point is not to handicap the agent
                # at test time but to stop the position and heading channels
                # from being reliable enough to be the whole policy. Masked
                # per-env per-step, so within one rollout the agent sometimes
                # has the channel and sometimes does not.
                _pdrop = float(getattr(cfg.hopfield, "place_dropout", 0.0))
                if _pdrop > 0.0:
                    keep = torch.from_numpy(
                        (np.random.rand(B) >= _pdrop).astype(np.float32)
                    ).to(self.device).unsqueeze(-1)
                    values["encoded_state"] = values["encoded_state"] * keep
                _hdrop = float(getattr(cfg.hopfield, "heading_dropout", 0.0))
                if _hdrop > 0.0:
                    keep = torch.from_numpy(
                        (np.random.rand(B) >= _hdrop).astype(np.float32)
                    ).to(self.device).unsqueeze(-1)
                    values["prev_action"] = values["prev_action"] * keep
                    values["prev_displacement"] = (
                        values["prev_displacement"] * keep)
                if cfg.agent.input_sensory:
                    values["sensory"] = sensory
                if self.memory_readout is not None:
                    values["memory_conf"] = torch.from_numpy(
                        memory_conf).float().to(self.device).unsqueeze(-1)
                if trainable_memory:
                    values["memory_input"] = torch.from_numpy(mem_input_np).to(self.device)
                if self.grid_code is not None:
                    values["grid_code"] = torch.from_numpy(
                        self.grid_code.at_local(positions, env_offset)).to(self.device)
                if getattr(cfg.agent, "input_q_magnitude", False):
                    values["q_magnitude"] = torch.from_numpy(
                        signal.q_magnitude(q_full)).to(self.device)
                for s, q_s in multistep_q.items():
                    values[channels.multistep_name(s)] = (
                        torch.from_numpy(q_s).float().to(self.device))

                if abs_pos_on:
                    values["abs_position"] = torch.from_numpy(
                        visited_mod.abs_position_channel(
                            vec, cfg.env.size)).to(self.device)
                if vis_probe is not None:
                    _vt = torch.from_numpy(
                        vis_probe.read(vec.positions())).to(self.device)
                    if all_visited_targets is not None:
                        all_visited_targets[:, t] = _vt
                    if vis_channel_on:
                        # The SAME vector the head is asked to predict, handed
                        # straight to the policy instead. §27.5.
                        values["visited"] = _vt
                    _last_vis = _vt
                if chart_on:
                    values["chart_frac"] = torch.from_numpy(
                        chart_np).float().to(self.device).unsqueeze(-1)
                    _last_chart = values["chart_frac"]

                rnn_input = channels.build_policy_input(
                    input_specs, values, batch_size=B,
                ).unsqueeze(1)  # (B, 1, input_dim)

                # 6. Agent forward
                result = agent.get_action_and_value(
                    rnn_input, h_rnn,
                    move_action_override=move_action_override,
                    move_override_mask=move_override_mask,
                )
                if freeze_done_state and done.any() and h_rnn is not None:
                    # `done` is still the state before this step: rows that
                    # finished earlier keep their state; a row on its at-goal
                    # step takes it in (that step is its last real one).
                    keep = torch.from_numpy(done).to(self.device).view(1, -1, 1)
                    h_rnn = torch.where(keep, h_rnn, result["h_next"])
                else:
                    h_rnn = result["h_next"]

                # Store in buffers
                all_obs[:, t] = rnn_input.squeeze(1)
                all_move_actions[:, t] = result["move_action"]
                all_store_actions[:, t] = result["store_action"]
                all_move_lp[:, t] = result["move_log_prob"]
                all_store_lp[:, t] = result["store_log_prob"]
                all_values[:, t] = result["value"]
                all_goal_reached[:, t] = torch.from_numpy(
                    at_goal_mask.astype(np.float32)).to(self.device)

                in_explore = cfg.explore_steps is None or t < cfg.explore_steps
                all_explore_mask[:, t] = float(in_explore)
                # move_loss may only see steps whose action actually moved the
                # agent. Two kinds do not:
                #   - ε / auto-nav overrides, which replaced the policy sample;
                #   - at-goal steps, where the contract discards the move.
                # The second is the subtler one. That action is inert, so the
                # advantage is identical whichever action was sampled: the
                # expected gradient is zero and the sample gradient is pure
                # variance -- injected at precisely the highest-|advantage|
                # steps in the buffer, since those are the ones that collect
                # goal_reward. These steps stay in the store loss (store IS
                # causal at the goal) and in the value loss (the return is
                # real); only the movement surrogate drops them.
                move_ignored = (
                    at_goal_mask & vec.goals_active & goal_contract.move_ignored
                )
                policy_chose = torch.from_numpy(~move_ignored).to(self.device)
                if move_override_mask is not None:
                    policy_chose &= ~move_override_mask
                all_policy_action_mask[:, t] = policy_chose.float()
                agent_store = (result["store_action"] > 0.5).cpu().numpy()
                if task_mode:
                    # The head never writes; the only write is the oracle's,
                    # at the first touch.
                    agent_store = np.zeros(B, dtype=bool)

                # 7. Apply stores BEFORE the env step. Under the new vec_env semantics,
                #    the agent observably sits at the goal for one step before teleport,
                #    so `at_goal_mask` here is True precisely when the agent is at goal and
                #    embeddings[b] is the goal embedding — so auto_store and agent_store
                #    can both just store embeddings[b] directly.
                effective_store = agent_store | (auto_store_active & at_goal_mask)
                if task_mode:
                    effective_store &= ~agent_goal_store_fired
                # Update agent_goal_store_fired for the BC teacher's trust gate
                # (BC mode) AND for the agent's input bit (PPO + BC modes when
                # cfg.agent.input_goal_in_memory is True). Only count stores
                # that fire *at goal* — those are the only events that plant a
                # trustworthy goal pattern in memory. Gated by in_explore so the
                # bit cannot flip True during the exploit phase, when the
                # input_memory() call below is suppressed (otherwise the bit
                # would claim "goal in memory" without actually storing it).
                if allow_store and in_explore:
                    agent_goal_store_fired |= (effective_store & at_goal_mask)
                    if (self.memory_readout is not None and not trainable_memory
                            and not getattr(hopfields, "is_recurrent_goal_bank", False)):
                        # The oracle store: (four-heading view at the goal,
                        # the goal's grid code) -- the goal CELL, as the
                        # Hopfield path's allow_offcell_store=False does.
                        # (Idea 4's memory wrote inside the read above.)
                        for b in np.flatnonzero(effective_store):
                            self.memory_readout.write_goal(
                                hopfields[b], env, vec._goal, env_offset)
                    # With goal_radius > 0.5 the at-goal ball can extend onto
                    # neighbouring cells, so `embeddings[b]` is not necessarily
                    # the goal cell's pattern. cfg.env.allow_offcell_store
                    # decides which one a store writes; the default (True)
                    # returns `embeddings` unchanged.
                    if self.memory_readout is not None or self.no_memory:
                        pass
                    elif cfg.env.allow_offcell_store:
                        store_patterns = embeddings
                    else:
                        store_patterns = torch.from_numpy(
                            self.vectorhash.get_store_patterns(
                                positions, env_offset,
                                at_goal_mask=at_goal_mask,
                                goal=tuple(vec._goal),
                                allow_offcell=False,
                            )
                        ).float().to(self.device)
                    for b in range(B):
                        if (effective_store[b] and self.memory_readout is None
                                and not self.no_memory):
                            hopfields[b].input_memory(store_patterns[b])

                # 8. Step environment — teleports envs that were at goal this step.
                if cfg.agent.movement_mode == "discrete":
                    actions = result["move_action"].cpu().numpy().astype(int)
                else:
                    actions = result["move_action"].cpu().numpy()

                # Recorded before `done` is updated, so the at-goal step
                # itself is alive: it is the terminal transition and carries
                # the goal reward the agent has to learn from.
                all_alive_mask[:, t] = torch.from_numpy(
                    (~done).astype(np.float32)).to(self.device)

                if ends_on_goal and done.any():
                    # Frozen rows are not stepped at all -- no move, no reward,
                    # no teleport. Stepping them and masking afterwards would
                    # still advance the env, and the next rollout's novelty and
                    # position would silently depend on it.
                    live = np.where(~done)[0]
                    rewards = np.zeros(B, dtype=np.float32)
                    goal_reached = np.zeros(B, dtype=bool)
                    if len(live) > 0:
                        r_live, g_live, _ = vec.step_batch(
                            actions[live], indices=live, contract=goal_contract)
                        rewards[live] = r_live
                        goal_reached[live] = g_live
                else:
                    rewards, goal_reached, _ = vec.step_batch(
                        actions, contract=goal_contract)

                if _diag is not None:
                    # Read BEFORE `done` is updated below, so `alive` means
                    # "was stepped this iteration". Teleporting rows are
                    # excluded for the same reason the shaping excludes them
                    # via `moved`: their realized displacement is a teleport
                    # jump, not a move, and averaging it in would inflate
                    # realized_mag exactly where the agent is succeeding.
                    _alive = ~done & ~at_goal_mask
                    _diag.observe(
                        q=q_full,
                        action=actions,
                        realized=vec.last_displacement(),
                        at_edge=on_perimeter(vec.positions(), cfg.env.size),
                        alive=(_alive & ~fired_pre) if _diag_post is not None
                        else _alive,
                        from_policy=policy_chose.cpu().numpy(),
                    )
                    if _diag_post is not None:
                        _diag_post.observe(
                            q=q_full,
                            action=actions,
                            realized=vec.last_displacement(),
                            at_edge=on_perimeter(vec.positions(), cfg.env.size),
                            alive=_alive & fired_pre,
                            from_policy=policy_chose.cpu().numpy(),
                        )

                if ends_on_goal:
                    # After this step, whoever was at the goal is finished.
                    done = done | goal_reached

                # Store cost: metabolic penalty on the agent's own store action.
                if cfg.hopfield.store_cost > 0 and in_explore:
                    rewards -= cfg.hopfield.store_cost * agent_store.astype(np.float32)

                # Store bonus: agent fired store on the at-goal step.
                if effective_bonus > 0 and in_explore:
                    rewards += effective_bonus * (agent_store & at_goal_mask).astype(np.float32)

                # Novelty bonus: reward first-visit to a snapped cell during explore.
                # In BC mode we still track visits to drive the novelty teacher,
                # but only the PPO-mode reward path fires when novelty_on.
                # Gated by ~at_goal_mask so the post-step position used for shaping
                # is the actual move outcome, not a teleport target (envs that
                # were at-goal pre-step were teleported by step_batch).
                # Explore-phase reward shaping. Each shaping component fires
                # independently of the others — earlier code coupled them all
                # under `need_visited`, which silently disabled wall_penalty
                # and revisit_penalty when novelty=0.
                if in_explore and (need_visited or wall_on or persistence_on):
                    new_pos = vec.positions()  # (B, 2) post-step snapped ints
                    xs, ys = new_pos[:, 0], new_pos[:, 1]
                    moved = (~at_goal_mask).astype(np.float32)  # zero out teleport rows
                    # task_mode: novelty and revisit are search shaping --
                    # they stop for a trajectory once its goal is stored.
                    # Wall, persistence and time run on, as they do in both
                    # regimes of the interleaved schedule.
                    searching = (
                        (~agent_goal_store_fired).astype(np.float32)
                        if (task_mode
                            and not getattr(cfg, "task_novelty_after_store", False))
                        else np.ones(B, dtype=np.float32))

                    if need_visited:
                        not_visited = ~visited_cells[np.arange(B), xs, ys]
                        if novelty_on:
                            if cfg.hopfield.novelty_scale_remaining:
                                # Per-env scale: each new visit pays
                                # base * (total / n_remaining), capped.
                                # n_remaining computed pre-update.
                                total_cells = float(cfg.env.size * cfg.env.size)
                                n_visited_pre = visited_cells.sum(axis=(1, 2)).astype(np.float32)
                                n_remaining = np.maximum(1.0, total_cells - n_visited_pre)
                                scale = np.minimum(
                                    cfg.hopfield.novelty_scale_cap,
                                    total_cells / n_remaining,
                                ).astype(np.float32)
                                rewards += (cfg.hopfield.novelty_reward
                                            * not_visited.astype(np.float32)
                                            * scale
                                            * moved * searching)
                            else:
                                rewards += (cfg.hopfield.novelty_reward
                                            * not_visited.astype(np.float32)
                                            * moved * searching)
                        if revisit_on:
                            rewards -= (cfg.hopfield.revisit_penalty
                                        * (~not_visited).astype(np.float32)
                                        * moved * searching)
                        # Mark post-step positions as visited (including
                        # teleport targets) so a future deliberate visit
                        # doesn't re-claim novelty for that cell.
                        visited_cells[np.arange(B), xs, ys] = True

                    if wall_on:
                        at_edge = on_perimeter(new_pos, cfg.env.size)
                        rewards -= (cfg.hopfield.wall_penalty
                                    * at_edge.astype(np.float32)
                                    * moved)
                    if persistence_on:
                        # cos(action_t, action_{t-1}). prev_action_t was
                        # set at end of previous iteration (or zeros at
                        # rollout start / post-teleport). Continuous: raw
                        # 2D vectors, normalize. Discrete: one-hot codes,
                        # dot product == 1 if same direction else 0.
                        if cfg.hopfield.persistence_realized:
                            # Score the motion the env actually produced. A
                            # wall-pinned agent commands one steady heading
                            # and realizes ~0.09 of it, so on the COMMANDED
                            # action it banks the full ballistic bonus for
                            # standing still (§18.7-18.8). On the realized
                            # displacement its cosine collapses toward the
                            # clip-truncated residual, while an unobstructed
                            # policy is unchanged -- realized == commanded
                            # whenever neither the norm clamp nor the arena
                            # clip bites.
                            cur = vec.last_displacement().astype(np.float32)
                            cn = np.linalg.norm(cur, axis=-1, keepdims=True)
                            pn = np.linalg.norm(prev_disp_shaping, axis=-1,
                                                keepdims=True)
                            cos_np = np.sum(
                                (cur / np.maximum(cn, 1e-8))
                                * (prev_disp_shaping / np.maximum(pn, 1e-8)),
                                axis=-1)
                            # A step that produced no motion at all scores 0,
                            # not the 1.0 that a zero/zero cosine would give.
                            cos_np = np.where(
                                (cn[:, 0] < 1e-6) | (pn[:, 0] < 1e-6),
                                0.0, cos_np).astype(np.float32)
                            cos_sim = torch.from_numpy(cos_np).to(self.device)
                        elif cfg.agent.movement_mode == "discrete":
                            a_t = F.one_hot(
                                result["move_action"].long(), num_classes=4
                            ).float()
                            cos_sim = (a_t * prev_action_t).sum(-1)
                        else:
                            a_t = result["move_action"].float()
                            a_norm = a_t.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                            p_norm = prev_action_t.norm(dim=-1, keepdim=True).clamp_min(1e-8)
                            cos_sim = ((a_t / a_norm) * (prev_action_t / p_norm)).sum(-1)
                        cos_np_r = cos_sim.cpu().numpy().astype(np.float32)
                        if getattr(cfg.hopfield, "persistence_one_sided",
                                   False):
                            # Reward smooth motion without penalising the turn.
                            # Two-sided, a 180 deg reversal costs 2*bonus, so
                            # the wall turn a lawnmower needs is priced above
                            # the novelty of the row it opens up.
                            cos_np_r = np.maximum(cos_np_r, 0.0)
                        rewards += (cfg.hopfield.persistence_bonus
                                    * cos_np_r
                                    * moved)

                all_rewards[:, t] = torch.from_numpy(rewards).to(self.device)

                # Advance enrichment buffers for next step. prev_reward is the
                # reward the agent *just observed* at its decision position
                # this step. prev_action is what the agent actually committed
                # (post teacher-forcing override, post sampling).
                prev_reward_t = current_reward_t
                if cfg.agent.movement_mode == "discrete":
                    prev_action_t = F.one_hot(
                        result["move_action"].long(), num_classes=4
                    ).float()
                else:
                    prev_action_t = result["move_action"].float()
                # Read off the env rather than recomputed here, so training and
                # every eval path agree by construction.
                prev_disp_t = torch.from_numpy(
                    vec.last_displacement()).float().to(self.device)
                prev_disp_shaping = vec.last_displacement().astype(np.float32)

                # The teleport itself always invalidates the cached
                # Gram-Schmidt basis -- that is about the agent's *position*
                # being stale, not about its recurrence, so it happens whatever
                # C5 says.
                if goal_reached.any():
                    invalidated_envs |= goal_reached

                # Zeroing the recurrent state is C5, and it is the contract's
                # call, not this loop's. Deriving the mask here from
                # `goal_reached` was a second copy of the rule that happened to
                # agree with `TRAINING` -- and would have silently ignored
                # --reset_state_on_teleport.
                reset = episode.reset_rows(goal_reached, goal_contract)
                if reset.any():
                    reset_idx = torch.from_numpy(np.where(reset)[0]).to(
                        self.device)
                    if h_rnn is not None:
                        h_rnn[:, reset_idx, :] = 0.0
                    # Enrichment buffers go with it: a post-teleport agent whose
                    # hidden state was cleared has no valid "previous step"
                    # either. Carrying one while the recurrence restarts would
                    # be a state neither regime produces.
                    prev_reward_t[reset_idx] = 0.0
                    prev_action_t[reset_idx] = 0.0
                    prev_disp_t[reset_idx] = 0.0
                    # prev_disp_t belongs to the same set and was missing from
                    # it. Unreachable while reset_state_on_teleport is False
                    # (this whole block is), so adding it changes nothing any
                    # run has done -- but with the switch ON it was the one
                    # enrichment buffer that survived a teleport it should not
                    # have, feeding the policy a displacement made from a
                    # position it no longer occupies.
                    # Same rule for the persistence-shaping copy: no valid
                    # "previous step" survives a teleport, and a stale one
                    # would pay a bonus for a displacement the agent did not
                    # make from where it now stands.
                    prev_disp_shaping[np.where(reset)[0]] = 0.0

                if freeze_done_state and done.all():
                    # Every row has finished: nothing left to collect. The
                    # unrun steps are not transitions.
                    all_alive_mask[:, t + 1:] = 0.0
                    break

            # Bootstrap value at truncation
            pos_final = vec.positions()
            at_goal_final = at_goal(vec)
            if vec.goals_active:
                boot_reward = np.where(
                    at_goal_final, cfg.env.goal_reward, -cfg.env.time_penalty
                ).astype(np.float32)
            else:
                boot_reward = np.full(at_goal_final.shape, -cfg.env.time_penalty, dtype=np.float32)
            boot_reward_t = torch.from_numpy(boot_reward).to(self.device).unsqueeze(1)

            # Real Hopfield signal at the bootstrap state (was zeros). Without
            # this the value head sees "no memory" at horizon regardless of the
            # actual Hopfield content, biasing the truncation bootstrap.
            emb_final_np = self.vectorhash.get_encoded_state(
                visited_mod.alias_positions(
                    pos_final, getattr(cfg.hopfield, 'alias_mod', 0)),
                env_offset)
            emb_final = torch.from_numpy(emb_final_np).float().to(self.device)
            if trainable_memory:
                q_final = np.zeros((B, 2), dtype=np.float32)
                sig_final = torch.zeros(B, signal_dim, device=self.device)
                conf_final = np.zeros(B, dtype=np.float32)
                multistep_q_final = {}
            elif self.no_memory:
                q_final = np.zeros((B, 2), dtype=np.float32)
                sig_final = torch.zeros(B, signal_dim, device=self.device)
                multistep_q_final = {}
            elif self.memory_readout is not None and getattr(
                    hopfields, "is_recurrent_goal_bank", False):
                # Read without stepping: the next rollout starts elsewhere.
                _d_final, q_final, _, conf_final = hopfields.signal(
                    self.memory_readout, vec.obs_batch(), obs_psi(vec, None),
                    pos_final, env_offset, advance=False)
                sig_final = torch.from_numpy(_d_final).float().to(self.device)
                multistep_q_final = {}
            elif self.memory_readout is not None:
                _d_final, q_final, _, conf_final = self.memory_readout.signal(
                    hopfields, vec.obs_batch(), obs_psi(vec, None),
                    pos_final, env_offset)
                sig_final = torch.from_numpy(_d_final).float().to(self.device)
                multistep_q_final = {}
            else:
                sig_final, q_final, _, W_final = self._hopfield_signal_at(
                    emb_final_np, emb_final, pos_final, env_offset,
                    hopfields, shared_hopfield, signal_dim,
                    cached_W=None, recompute_mask=None,
                )
                multistep_q_final = self._compute_multistep_q(
                    emb_final_np, emb_final, hopfields, shared_hopfield,
                    W_final, cfg.agent.input_hopfield_multistep,
                )
            if cfg.agent.input_hopfield_raw and cfg.agent.hopfield_mode == "continuous":
                sig_for_rnn_final = torch.from_numpy(q_final).float().to(self.device)
            else:
                sig_for_rnn_final = sig_final

            values_final = {
                "current_reward": boot_reward_t,
                "prev_reward": prev_reward_t,
                "encoded_state": emb_final,
                "hopfield_signal": sig_for_rnn_final,
                "prev_action": prev_action_t,
                "prev_displacement": prev_disp_t,
                "goal_in_memory": torch.from_numpy(
                    agent_goal_store_fired.astype(np.float32)
                ).to(self.device).unsqueeze(-1),
            }
            if cfg.agent.input_sensory:
                values_final["sensory"] = torch.from_numpy(
                    vec.obs_batch()).float().to(self.device)
            if self.memory_readout is not None:
                values_final["memory_conf"] = torch.from_numpy(
                    conf_final).float().to(self.device).unsqueeze(-1)
            if trainable_memory:
                # Only for the bootstrap value; the state this forward returns
                # is discarded, so the memory does not step.
                values_final["memory_input"] = torch.from_numpy(self._memory_input(
                    vec, pos_final, env_offset, np.zeros(B, dtype=bool))).to(self.device)
            if self.grid_code is not None:
                values_final["grid_code"] = torch.from_numpy(
                    self.grid_code.at_local(pos_final, env_offset)).to(self.device)
            if getattr(cfg.agent, "input_q_magnitude", False):
                values_final["q_magnitude"] = torch.from_numpy(
                    signal.q_magnitude(q_final)).to(self.device)
            for s, q_s in multistep_q_final.items():
                values_final[channels.multistep_name(s)] = (
                    torch.from_numpy(q_s).float().to(self.device))

            if abs_pos_on:
                values_final["abs_position"] = torch.from_numpy(
                    visited_mod.abs_position_channel(
                        vec, cfg.env.size)).to(self.device)
            if vis_channel_on:
                # The bootstrap value is read at the truncation state; the
                # last computed vector is the right one for it.
                values_final["visited"] = _last_vis
            if chart_on:
                _, _, _, _, _cf = self._hopfield_signal_at(
                    embeddings_np, embeddings, positions, env_offset,
                    hopfields, shared_hopfield, signal_dim,
                    cached_W=cached_W, return_chart=True,
                )
                values_final["chart_frac"] = torch.from_numpy(
                    _cf).float().to(self.device).unsqueeze(-1)
            final_input = channels.build_policy_input(
                input_specs, values_final, batch_size=B,
            ).unsqueeze(1)
            _, _, bootstrap_val, _ = agent(final_input, h_rnn)
            bootstrap_value = bootstrap_val.squeeze(1)
            if ends_on_goal and done.any():
                # A row that already finished has no future to bootstrap: its
                # episode ended at the goal, so the return past that point is
                # zero, not V(wherever it happens to be frozen). `compute_gae`
                # also cuts the tail via `alive`; zeroing here means the two
                # cannot disagree about what a finished row is worth.
                bootstrap_value = bootstrap_value * torch.from_numpy(
                    (~done).astype(np.float32)).to(self.device)

        return RolloutBatch(
            obs=all_obs,
            move_actions=all_move_actions,
            store_actions=all_store_actions,
            move_log_probs=all_move_lp,
            store_log_probs=all_store_lp,
            values=all_values,
            rewards=all_rewards,
            bootstrap_value=bootstrap_value,
            goal_reached=all_goal_reached,
            explore_mask=all_explore_mask,
            policy_action_mask=all_policy_action_mask,
            alive_mask=all_alive_mask if ends_on_goal else None,
            visited_targets=all_visited_targets,
            trust_hop_mask=trust_hop_mask if collect_teacher else None,
            teacher_move_action=(teacher_lbl if teacher_on else
                                 teacher_move if collect_teacher else None),
            teacher_store_action=teacher_store if collect_teacher else None,
            move_label_mask=(teacher_lmask if teacher_on else
                             move_label_mask if collect_teacher else None),
            store_label_mask=store_label_mask if collect_teacher else None,
            diag=_diag.summary() if _diag is not None else None,
            diag_post=_diag_post.summary() if _diag_post is not None else None,
            task=_task.arrays() if _task is not None else None,
            store_fired_final=(agent_goal_store_fired.copy()
                               if task_mode else None),
            h_final=None if h_rnn is None else h_rnn.detach().clone(),
            goal_disp=goal_disp_buf if teacher_on else None,
            goal_known=goal_known_buf if teacher_on else None,
        )

    # The three helpers below moved to signal.py so that eval.agent_step runs
    # the same code instead of its own B=1 reimplementation. They stay as thin
    # methods because the call sites read better with the collector's state
    # (cfg, vectorhash, device, embed_dim) supplied implicitly.

    def _memory_input(self, vec, positions, env_offset, store_flag) -> np.ndarray:
        """Idea 4's memory input (policy/memory_agent.py), (B, 373) float32:
        the view on the direction-aligned canvas at the heading it was cast
        at, the agent's own grid phases, and the oracle store flag."""
        from ..memory.plastic import canvas, goal_phases
        positions = np.asarray(positions).reshape(-1, 2)
        own = goal_phases(positions[:, 0] + int(env_offset[0]),
                          positions[:, 1] + int(env_offset[1]),
                          self.cfg.vectorhash.lambdas)
        canv = canvas(vec.obs_batch(), obs_psi(vec, None))
        flag = np.asarray(store_flag, dtype=np.float32).reshape(-1, 1)
        return np.concatenate([canv, own, flag], axis=1).astype(np.float32)

    def _hopfield_signal_at(
        self,
        embeddings_np: np.ndarray,
        embeddings: torch.Tensor,
        positions: np.ndarray,
        env_offset: tuple[int, int],
        hopfields,
        shared_hopfield: bool,
        signal_dim: int,
        cached_W: np.ndarray | None = None,
        recompute_mask: np.ndarray | None = None,
        return_chart: bool = False,
    ) -> tuple:
        """Recall + Gram-Schmidt projection for a batch of states.

        ``signal_dim`` is accepted for call-site symmetry and derived from the
        config inside; see :func:`signal.hopfield_signal_at`.
        """
        return signal.hopfield_signal_at(
            self.vectorhash, self.cfg, embeddings_np, embeddings, positions,
            env_offset, hopfields, shared_hopfield, self.device,
            self.embed_dim, cached_W=cached_W, recompute_mask=recompute_mask,
            return_chart=return_chart,
        )

    def _compute_multistep_q(
        self,
        embeddings_np: np.ndarray,
        embeddings: torch.Tensor,
        hopfields,
        shared_hopfield: bool,
        cached_W: np.ndarray | None,
        multistep_steps: list[int],
    ) -> dict[int, np.ndarray]:
        """See :func:`signal.multistep_q`."""
        return signal.multistep_q(
            self.vectorhash, self.cfg, embeddings_np, embeddings, hopfields,
            shared_hopfield, cached_W, multistep_steps, self.embed_dim,
            self.device,
        )

    def _compute_signal(
        self,
        embeddings_np: np.ndarray,
        recalled_np: np.ndarray,
        positions: np.ndarray,
        env_offset: tuple[int, int],
        cached_W: np.ndarray | None,
        recompute_mask: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """See :func:`signal.project_to_signal`."""
        return signal.project_to_signal(
            self.vectorhash, embeddings_np, recalled_np, positions, env_offset,
            self.cfg.agent, cached_W, recompute_mask,
        )

