"""Configuration dataclasses for hopfield_nav."""
from __future__ import annotations

from dataclasses import dataclass, field

# The recurrent trunk's vocabulary. Here rather than beside the factory in
# `policy/recurrent.py` because these are the legal values of two fields on
# this module's dataclasses, and this module is a layer-0 leaf -- reaching up
# into `policy` to validate its own fields would be the one import that stops
# `config` being importable on its own.
RNN_CELLS = ("gru", "rnn")
RNN_NONLINEARITIES = ("tanh", "relu", "softplus")


def validate_recurrent_core(cell: str, nonlinearity: str) -> None:
    """Reject the combinations that would otherwise fail silently or late.

    Called from `validate_train_config` for the CLIs that build a
    `TrainConfig`, and again from `build_recurrent_core` so that an invalid
    core is unconstructible whichever entry point asked for it -- `train_rnn`
    builds an `RNNTrainConfig`, which no `validate_train_config` ever sees.
    """
    if cell not in RNN_CELLS:
        raise ValueError(f"rnn_cell={cell!r} is not one of {RNN_CELLS}.")
    if nonlinearity not in RNN_NONLINEARITIES:
        raise ValueError(
            f"rnn_nonlinearity={nonlinearity!r} is not one of "
            f"{RNN_NONLINEARITIES}.")
    if cell == "gru" and nonlinearity != "tanh":
        raise ValueError(
            f"rnn_cell='gru' has no selectable nonlinearity -- a GRU's gates "
            f"are sigmoid and its candidate is tanh by construction, so "
            f"rnn_nonlinearity={nonlinearity!r} would be silently ignored. "
            f"Pass --rnn_cell rnn to choose a nonlinearity.")


def validate_train_config(cfg: "TrainConfig") -> None:
    """Cross-field checks on a TrainConfig that the dataclass alone can't catch.

    Raises ValueError on any silent-no-op combination so the user gets a clear
    failure instead of a quiet misconfiguration.
    """
    validate_recurrent_core(cfg.agent.rnn_cell, cfg.agent.rnn_nonlinearity)

    h = cfg.hopfield
    if not h.allow_store and h.auto_store_warmup > 0:
        raise ValueError(
            "auto_store_warmup > 0 has no effect when allow_store is False: "
            "auto-store forces a *write*, and writes are off. Set "
            "allow_store=True or auto_store_warmup=0."
        )


@dataclass
class EnvConfig:
    size: int = 8
    speed: int = 1
    observation_size: int = 60
    time_penalty: float = 0.01
    movement_mode: str = "discrete"         # "discrete" | "continuous"
    continuous_scale: float = 1.0
    # When True, each (dx, dy) action is L2-normalized to a unit vector before
    # * continuous_scale, so step magnitude is fixed at continuous_scale. Both
    # ContinuousVecEnv (training) and ContinuousGridEnv.step (single-env eval)
    # honor this. Default False so the policy mean directly controls step size.
    continuous_normalize: bool = False
    # If set, env clips L2(action) to this max value before applying scale.
    # Soft cap on action magnitude. Only applies when continuous_normalize=False.
    max_action_norm: float | None = None
    # If set, env scales action UP to this min L2 value (direction preserved)
    # when ‖action‖ < min. Forces a minimum step size. Combined with
    # max_action_norm, action L2 is clamped to [min, max]. Only applies
    # when continuous_normalize=False.
    min_action_norm: float | None = None
    goals_active: bool = True               # When False: no +1 goal reward, no teleport on goal-reach. For pure-explore Phase A.
    # C5 of the at-goal contract (world/episode.py). False -- the default
    # since 2026-08-12 -- carries the RNN hidden state and prev_reward /
    # prev_action across a post-goal teleport, so recurrence spans the
    # whole rollout rather than restarting at each goal. True restores the
    # historical behaviour of zeroing them. One switch for training and
    # evaluation both: an answer that differed between them would make the
    # two incomparable.
    reset_state_on_teleport: bool = False
    goal_reward: float = 1.0                # +reward at goal cell when goals_active. Bumping >1 strengthens follow PPO updates vs explore reward signals (novelty + revisit).
    goal_radius: float = 0.5                # Euclidean radius around goal that counts as "at goal". Default 0.5 reproduces snap-equality on integer-snapped positions. Larger values fuzz the goal region; e.g. 1.0 includes 4-connected neighbor cells.
    # What a store writes when the agent is at goal but standing on a different
    # cell. Only reachable when goal_radius > 0.5 in continuous mode: at_goal
    # tests the float position while embeddings are read at the *snapped* cell,
    # so at radius 1.0 the agent can be at goal on a 4-connected neighbour and a
    # store there would write the NEIGHBOUR's embedding as the goal memory.
    # False (default) substitutes the goal cell's embedding instead, so the
    # stored pattern is the one navigation will later recall. True restores the
    # pre-2026-08 behavior, in which such a store wrote the neighbour; setup
    # warns when that is combined with goal_radius > 0.5. At goal_radius <= 0.5
    # the two are identical -- every at-goal position snaps to the goal cell.
    allow_offcell_store: bool = False
    # Whether the agent's foveal cone turns with it. True (default): heading is
    # a continuous angle that follows the direction the agent actually moved,
    # and the sensory vector is ray-cast at that angle -- so the same cell looks
    # different depending on how the agent arrived. False pins every observation
    # to North, which is what the cone was hard-wired to before headings were
    # wired up, and reproduces every pre-2026-08 run bit-for-bit.
    #
    # Sensory input is the ONLY thing heading affects. Actions stay world-frame,
    # the policy gets no extra channel, and the sensory channel keeps its width
    # -- so this changes what the agent sees, never the shape of anything.
    egocentric_heading: bool = True
    # How many ±1 wall segments span one grid cell, so the wall code is
    # (4, size * wall_resolution). 1 (default) is one segment per cell, which is
    # what the walls have always been.
    #
    # Above 1 a stripe boundary can fall *inside* a cell instead of only on its
    # edge, which is the only way a ray can report where within a cell it is
    # looking from. At 1, every ray landing anywhere in a cell reads the same
    # value, and that is measurably lossy: ~9-14% of cells then share a
    # bit-identical observation with some other cell, which no amount of
    # learning can undo. 8 drives that to ~0 and is roughly independent of env
    # size -- a cone sees a fixed extent of wall, so this is a property of the
    # sensor, not the room. See analysis/scaffold_experiments/.
    #
    # Changing this changes env identity, so a split's wall-Hamming margins are
    # computed against it (world/generate.py) and checkpoints from a different
    # value describe a different world.
    wall_resolution: int = 1
    # Distal panorama: a per-env skyline at infinity. The full 360 degrees of
    # absolute direction is cut into 2-degree slices (world/env.PANORAMA_BINS),
    # each a random ±1 drawn once per env from its own seed stream; every ray
    # reads the slice its *absolute* angle points into and adds
    # ``distal_amp`` x that value to the near-wall code, so views stay the same
    # width. It reads the same from every cell, so the four-heading view
    # identifies the env from anywhere (the near walls, which decorrelate
    # within one cell step, cannot), while the near walls still carry
    # position. It also gives a single egocentric view a compass. 0 (default)
    # is no panorama, bit-identical to before. 1.0 is what the offline
    # sensory-key test needed (analysis/sensory_key/): own-env goal key 0.50
    # vs best other-env key 0.20, argmax correct at N=100 from every cell.
    # Changes what every env looks like, so checkpoints are tied to it.
    distal_amp: float = 0.0


@dataclass
class VectorHashConfig:
    lambdas: list[int] = field(default_factory=lambda: [11, 12])
    Np: int = 1600
    Npos: int | None = None                 # None = prod(lambdas)
    thresh: float = 2.0
    c: float = 0.5
    # If True: build gbook + sbook (+ encoded_Phi after precompute); skip pbook, Wgp, Wps, self-test.
    static_vectorhash: bool = False


@dataclass
class HopfieldConfig:
    beta: float | None = None               # None = use encoder_gain at train startup
    alpha: float = 1.0
    steps: int = 1
    init_mode: str = "empty"                # "empty" | "pre_stored"
    # Hopfield storage rule (hopfield/core.py): "hebb" (default, every run
    # before 2026-10-02) or "proj", the projection rule -- W is the projector
    # onto span(stored patterns), so each stored pattern is an exact fixed
    # point and stored patterns do not cross-talk. Passed to every Hopfield
    # the trainers and evaluators build. GRID_MLP_NAV_PLAN §9.6.
    storage_rule: str = "hebb"
    # May the agent's store action write to the Hopfield? Read by `train.py`,
    # which passes it to `collect_rollout(allow_store=...)`. The other
    # trainers decide per rollout instead: `train_navigate` off the regime's
    # RolloutSpec, `train_phased` off its phase role.
    #
    # Named `agent_can_store` until 2026-08. The old name was read by exactly
    # one trainer while looking global, so it read as a live switch that did
    # nothing in three of four entry points.
    allow_store: bool = True
    store_cost: float = 0.0               # reward penalty per store action
    store_bonus: float = 0.0              # reward bonus for storing at goal
    auto_store_warmup: int = 0            # updates during which at-goal forces a store regardless of agent action
    auto_nav_warmup: int = 0              # updates during which movement is force-copied from the Hopfield suggestion whenever that env has any stored memory (teacher forcing for navigation)
    aux_anneal_updates: int = 0           # linearly decay store_bonus + store_bc_weight from full→0 over these many updates (0 = no decay)
    novelty_reward: float = 0.0           # +reward for first-visit to a snapped cell during explore phase (per-rollout visit count)
    revisit_penalty: float = 0.0          # -reward applied each step the agent occupies an already-visited cell (per-rollout visit count). Densifies the coverage gradient: novelty alone goes silent on revisits, this keeps signal alive late in a rollout.
    wall_penalty: float = 0.0             # -reward each step the agent occupies a grid edge cell (x or y in {0, size-1}). Counters the "perimeter-walk basin" learned when novelty rewards walking along edges (high coverage from wall-clip). Applied during the explore phase, alongside novelty.
    persistence_bonus: float = 0.0        # +reward × cos(action_t, action_{t-1}) per step, encouraging straight-line motion. Stateless dense alternative to revisit_penalty for explore-phase shaping. Applied during the explore phase only.
    persistence_realized: bool = False    # If True, score persistence on the REALIZED displacement instead of the commanded action. Default False preserves every run up to P20. See EXPERIMENTS_NAV_P2 §18.8: a wall-pinned agent commands a rock-steady heading (straightness 0.981) while realizing ~0.09 of it, so on the commanded action it collects the full ballistic bonus (+0.196/step) for not moving — 2.1× what wall_penalty charges it. On the realized displacement the pin's cosine collapses and the bonus stops paying, while a genuinely ballistic policy is unaffected (realized ≈ commanded when nothing clips). Same commanded-vs-realized confusion §9.1 caught in strategy_efficiency.
    revisit_anneal_updates: int = 0       # Ramp revisit_penalty LINEARLY from 0 to its configured value over this many updates (0 = constant from the start). §34.3 measured why a constant penalty is self-defeating: positive reward needs coverage rate > rp/(0.3+rp), the agent starts pinned at ~0.10, so the penalty raises the bar it must clear BEFORE reward turns positive while making the pin more punishing. Annealing lets it escape the pin first, then applies the pressure. The point of the pressure is credit assignment -- avoiding a revisit otherwise pays only diffusely, over later steps, while persistence pays immediately and certainly.
    alias_mod: int = 0                    # Fold positions modulo this before encoding, so distinct places emit IDENTICAL place codes: at size//2 the four quadrants are indistinguishable. Makes position INSUFFICIENT, which is what makes history necessary rather than optional -- §35 found every input/reward lever moved what the state contains and never what the policy does with it. Applies at training AND evaluation, unlike place_dropout.
    place_dropout: float = 0.0            # Per-step probability of zeroing the encoded_state (place code) channel during TRAINING rollouts only. §30-§33 measured the policy reading position from 2 of 1024 state directions at ~7x a size-matched random subspace, and position's SHARE of the state's causal effect predicts orbit depth monotonically across five arms. This makes position intermittently unavailable so the policy cannot depend on it every step.
    heading_dropout: float = 0.0          # Same, for prev_action and prev_displacement together. The other half of "a function of position and heading" -- dropped as a pair because either alone still carries the direction of travel.
    persistence_one_sided: bool = False   # If True, persistence pays max(0, cos) instead of cos. The two-sided form does not merely reward going straight, it PAYS THE AGENT NOT TO TURN AROUND: a 180 deg turn swings 2*bonus while a fresh cell pays novelty_reward, so at bonus=0.2 and novelty=0.3 ploughing straight over covered ground (0.20) beats the lawnmower's wall turn onto new ground (0.10).
    novelty_scale_remaining: bool = False # If True, scale novelty by total_cells / n_remaining_unvisited. Late-game cells (rare) pay more than early-game cells, keeping gradient alive as coverage saturates.
    novelty_scale_cap: float = 10.0       # Upper bound on the remaining-scale multiplier, to avoid value-head instability from rare-cell jackpots.
    n_train_distractors: int = 0          # if >0, pre-populate each training env's per-env Hopfield with this many distractor patterns (from outside that env's region) at rollout start. Matches eval-time distractor setup so the training/eval distributions align.
    n_train_distractors_min: int = 0      # If n_train_distractors_max > 0, distractor count per rollout is sampled uniformly from [min, max]. Overrides the fixed n_train_distractors knob when max>0.
    n_train_distractors_max: int = 0      # See n_train_distractors_min. Set max>0 to enable variable-count distractors during training (count is uniform[min, max] per parallel rollout).
    epsilon_explore: float = 0.0          # per-step probability of replacing the sampled movement action with a uniform-random direction. Injected as an override; the agent re-scores log_prob under the current policy so PPO's importance ratio stays well-defined.
    epsilon_anneal_updates: int = 0       # linearly decay epsilon_explore from full→0 over this many updates (0 = constant)
    refresh_envs_each_update: bool = False  # if True, re-sample env_offsets at the start of every PPO update so each rollout buffer covers a different patch of the global scaffold. Variance-reduction trick: damps the seed-lottery on which scaffold positions the policy ever sees.
    # embed_dim derived from encoder checkpoint at startup


@dataclass
class AgentConfig:
    hidden_size: int = 128
    num_rnn_layers: int = 1
    dropout: float = 0.0
    # What the RNN sees (configurable)
    input_encoded_state: bool = True
    input_hopfield_signal: bool = True
    input_prev_action: bool = False
    # The REALIZED displacement of the previous step, as a separate 2-D
    # channel. Not redundant with input_prev_action: the two differ
    # whenever the norm clamp or the arena clip bites, and the difference
    # is itself information (a clip means a wall is there). The regime
    # cues in EXPERIMENTS_NAV_P2 §7.2 need the realized one. Continuous
    # movement only.
    input_prev_displacement: bool = False
    input_prev_reward: bool = False         # Phase-2 enrichment: add prev step's reward as input channel
    input_sensory: bool = False
    input_hopfield_raw: bool = False        # Phase-2 enrichment: feed raw (unnormalized) q in continuous mode
    input_hopfield_multistep: list[int] = field(default_factory=list)  # If non-empty, project recall at these Hopfield iteration counts and pass each as 2-D extra input. Lets the policy read recall-convergence dynamics. Continuous mode only.
    input_abs_position: bool = False         # DIAGNOSTIC ONLY (P2 doc §29.4). Feeds the agent's ABSOLUTE (x, y) in the arena, normalised to [-1, 1], as a 2-dim channel. A boustrophedon is memoryless but position-DEPENDENT -- east on even rows, west on odd -- so it needs to know which row it is in, which relative self-motion cannot supply. Coverage jumping toward ~0.9 means localization was the blocker; unchanged means optimization. An oracle at test time and NOT shippable, but a fairer one than input_visited: position is derivable in principle from the wall code (that is what wall_resolution=4 is for), so this tests 'if localization were solved, would it help' without solving it.
    # ||q|| as its own channel (width 1; 0 when memory is empty). With
    # --no-input_hopfield_raw the q slot is then unit, so the policy sees
    # direction and magnitude apart -- the Hopfield analog of the sensory_kv
    # backend's (d, c). GRID_MLP_NAV_PLAN §9.3.
    input_q_magnitude: bool = False
    input_chart_frac: bool = False           # Feed ||q|| / ||recall - x||, the fraction of the recalled 1024-dim displacement that the local 2-D chart explains. §7.7.2: AUC 0.974/0.988 at ten distractors against ||q||'s 0.698/0.930 -- +0.276 on the encoder §7 was measured on -- and it BEATS the env-fitted 64-dim basis while needing no fit at all. The policy currently receives only the 2-D projection, so 1022 dimensions of every recall are discarded; this is the one scalar that recovers them. NOT an oracle: computed from things the rollout already has.
    input_visited: bool = False              # DIAGNOSTIC ONLY (P2 doc §27.5). Feeds the 8-direction visitation vector to the policy as an INPUT CHANNEL, collapsing 'use memory' from 'learn to read your own hidden state' down to 'learn to weight an input'. This is an ORACLE at test time and is NOT a shippable configuration -- it exists to split two hypotheses after §27: does the policy fail to USE visitation, or fail to EXTRACT it? Uses `aux_visited_radius` for the probe distance.
    aux_visited_weight: float = 0.0          # BCE weight on an AUXILIARY head predicting, from the RNN features, which of 8 surrounding cells at `aux_visited_radius` the agent has ALREADY VISITED this episode. 0 = off, which is every run before 2026-09-01. Purpose (P2 doc §24.2, lever B): §22 measured that the policy replays on a state repeat -- it is a fixed (position, heading) vector field and does not consult where it has been. This forces the hidden state to encode visitation so the policy head CAN use it. Training-time oracle only: the target comes from the collector's visited_cells and nothing is added to the observation, the reward, or deployment.
    aux_visited_radius: float = 3.0          # how far out the 8 probed cells sit
    input_goal_in_memory: bool = False      # Add 1-bit input indicating that the agent has stored at goal during this rollout (i.e., Hopfield content is trustworthy goal-direction). Lets policy distinguish explore (bit=0) from nav (bit=1) cleanly.
    # Linked to movement_mode
    hopfield_mode: str = "discrete"         # "discrete" (4-d) | "continuous" (2-d)
    movement_mode: str = "discrete"         # "discrete" (Categorical 4) | "continuous" (Gaussian 2)
    init_log_std: float = 0.0               # continuous policy: initial log std (default std=1.0)
    freeze_log_std: bool = False            # When True, movement_log_std is held at its initial value (no gradient). For Phase A: pin variance low so PPO loss directly pressures the policy mean instead of letting samples "hide" the mean.
    # --- action parameterization (phase 2 section 8.2) ----------------------
    # Radial tanh squash on the policy MEAN: ||mu|| is mapped smoothly into
    # [min_action_norm, max_action_norm] instead of being hard-clamped by the
    # env. Squashing the mean rather than the sample keeps the distribution
    # Gaussian, so no Jacobian correction is needed anywhere.
    #
    # Why: with the hard clamp the gradient on ||mu|| past the cap is zero in
    # one direction only, so the commanded magnitude drifts unboundedly -- it
    # was measured at 8.18 against a cap of 2.0. That collapses the effective
    # angular noise sigma/||mu|| to ~3.5 degrees, and nothing in the objective
    # can see it because Gaussian entropy depends on sigma alone.
    action_squash: bool = False
    # A per-state log_std head instead of one global parameter. All four
    # phase-2 arms modulate their angular noise ~2x between zero and ten
    # distractors, and with a global sigma the ONLY channel for that is
    # ||mu|| -- so the policy buys state-dependent exploration by paying in
    # speed. This gives it a proper channel.
    state_dependent_std: bool = False
    # Range the log_std head is clamped to. A state-dependent sigma can
    # collapse SELECTIVELY -- to zero exactly where exploitation pays, near
    # the goal -- which is harder to notice than a global collapse.
    log_std_min: float = -2.5
    log_std_max: float = 0.5
    # --- polar action parameterization (phase 2 section 10) ----------------
    # Heading and speed as SEPARATE distributions instead of one isotropic
    # Cartesian Gaussian, so directional exploration cannot be bought by
    # changing speed. Section 9.3 measured the sigma head displacing nothing:
    # ||mu|| modulated 1.234x without it and 1.220x with it, so the magnitude
    # channel was doing the exploration work regardless. See polar_head.py.
    #
    # Under this flag `state_dependent_std` and `freeze_log_std` govern kappa
    # and nu -- which ARE the spreads here -- rather than a Gaussian sigma.
    # The speed MEAN stays learnable either way.
    action_polar: bool = False
    # kappa = 6.34 matches the Cartesian init (sigma = exp(-0.7)) at mid-speed
    # 1.25: both give ~23.8 degrees of directional noise.
    init_log_kappa: float = 1.85
    # [-1, 5] -> kappa in [0.37, 148] -> circular sd from 106 down to 4.7 deg.
    log_kappa_min: float = -1.0
    log_kappa_max: float = 5.0
    log_kappa_max_end: float | None = None   # If set, log_kappa_max ramps LINEARLY from its start value to this over `log_kappa_anneal_updates`. The cap is a TRAINING-TIME device: kappa does not affect a deterministic action at all (P2 doc §20.1, measured), so it shapes what is learned rather than what is deployed. §17.9 needed the cap ON early for exploit's policy-space exploration; §24 wants it OFF late so the MEAN policy is optimized nearer the deployed deterministic regime. None = constant, i.e. every run before 2026-09-01.
    log_kappa_anneal_updates: int = 0        # updates over which to ramp log_kappa_max -> log_kappa_max_end (0 = no ramp)
    init_speed_mu: float = 0.5              # NORMALIZED: 0.5 -> speed 1.25, the billiard peak
    init_speed_nu: float = 3.0              # -> speed sd 0.375
    # nu >= 2 forbids a U-shaped speed density for EVERY mu (a U-shape needs
    # nu < min(1/mu, 1/(1-mu)) <= 2), which is what lets nu be a single
    # freezable scalar with no coupled restriction on mu.
    speed_nu_min: float = 2.0
    speed_nu_max: float = 200.0
    speed_mu_eps: float = 0.05              # keeps mu off the boundary where Beta's gradient blows up
    # The direction head's MAGNITUDE is a gauge freedom -- atan2 is
    # scale-invariant, so nothing pressures ||v|| and it random-walks, while
    # the heading gradient goes as kappa/||v||. Softening it makes a short
    # direction vector mean a LOW concentration rather than an exploding
    # gradient. Measured: at ||v||=0.24 one sample in 48 hit an importance
    # ratio of 2.34 after a single 1e-3 step without this.
    #
    # 0.01, not 0.05: this is meant to be a BACKSTOP, not a live participant.
    # The real 1024-unit trunk emits ||v|| ~ 0.071 at init, where 0.05 cut
    # kappa by a third (6.36 -> 4.25, i.e. 23.8 -> 29.9 degrees) and silently
    # broke the calibration against the p9 arms. 0.01 costs 1% there, less as
    # ||v|| grows, and still caps the gradient at ~318 against unbounded.
    dir_soft: float = 0.01
    # Constant speed in GRID CELLS, or None to learn it. Set, the speed factor
    # is deleted outright rather than driven to a degenerate limit -- see
    # PolarMove. Not expressible under the Cartesian head at any parameter.
    freeze_speed: float | None = None
    # Recurrent trunk. Defaults reproduce the historical GRU exactly.
    rnn_cell: str = "gru"                   # "gru" | "rnn" (vanilla Elman)
    rnn_nonlinearity: str = "tanh"          # "tanh" | "relu" | "softplus"; rnn_cell="rnn" only
    # Goal memory (docs/GRID_MLP_NAV_PLAN.md). "hopfield" (default) is
    # Agent-HaSH, unchanged. "sensory_kv" is idea 1: a sensory-keyed argmax
    # store of goal grid codes, read every step; the frozen grid MLP turns
    # (current grid code, recalled one) into a unit direction d, which rides
    # the hopfield_signal channel, and the recall similarity c gets its own
    # memory_conf channel. See hopfield_nav/memory/backend.py for what it
    # supports (task training path; needs --distal_amp > 0).
    memory_backend: str = "hopfield"
    grid_mlp_checkpoint: str | None = None  # sensory_kv: the Phase-1 grid MLP (pairs_final.pt)
    # sensory_kv: feed c * d instead of d on hopfield_signal. Off by default;
    # the Agent-HaSH-parity variant (its raw q carries magnitude). c is fed on
    # memory_conf either way.
    scale_q_by_c: bool = False
    # sensory_kv: feed c on its own memory_conf channel (default). Off, with
    # scale_q_by_c, the policy gets only c * d -- magnitude folded into the
    # direction, the analog of Agent-HaSH's raw q. GRID_MLP_NAV_PLAN §9.6.
    input_memory_conf: bool = True
    # Idea 4 (GRID_MLP_NAV_PLAN §7b.15): a trained recurrent memory (a
    # memory.pt from analysis/idea4/train_protocol.py) in place of idea 1's
    # table, under memory_backend "sensory_kv" so d and c reach the policy on
    # the same channels. Frozen; it steps once per env step on the live view,
    # the agent's own grid phases and the oracle store flag
    # (memory/recurrent_goal.py). c = sigmoid(logit) * recurrent_c_scale.
    recurrent_memory_checkpoint: str = ""
    recurrent_c_scale: float = 0.5
    # Idea 4 trained by RL (§7b.15 arms 3 and 4): the recurrent memory inside
    # the policy (policy/memory_agent.py), trained by PPO through the agent's
    # own lifetimes with no supervised memory loss. It reads the memory_input
    # channel (view canvas, own grid phases, oracle store flag) and fills idea
    # 1's d and c slots, so it needs memory_backend "sensory_kv" and lifetime
    # stages. trainable_memory_init: a memory.pt to start from (arm 4); empty
    # = random weights (arm 3).
    trainable_memory: bool = False
    trainable_memory_init: str = ""
    trainable_memory_hidden: int = 1024
    # The memory's Adam lr as a multiple of the PPO lr (its own param group).
    # Adam moves every weight by about lr per step, and a controller that
    # follows d (idea 1's, arm 5) turns that into a large policy change.
    trainable_memory_lr_scale: float = 1.0
    # memory_backend "none" is idea 3 (GRID_MLP_NAV_PLAN §7): no memory
    # module, so the GRU's hidden state is the only place a goal can live, and
    # every path that would keep a memory across visits keeps the hidden
    # state instead. input_grid_code feeds the smoothed grid code at the
    # agent's cell (sum of lambda^2 numbers, 434 at 11/12/13) on its own
    # channel; grid_code_dim is that width, filled in at startup from the
    # scaffold's lambdas so the channel layout can be rebuilt from a
    # checkpoint's agent config alone.
    input_grid_code: bool = False
    grid_code_dim: int = 0
    # Idea 3 diagnostic: weight of an AUXILIARY loss in which a linear head on
    # the recurrent features predicts the grid code the agent saw at its last
    # rewarded step (squared error summed over the code). The target is the
    # agent's own input at that moment, so nothing privileged enters, and the
    # head is never read by the policy or at evaluation. It rewards storing
    # the goal directly, where PPO rewards it only once the policy already
    # steers by it. 0 = off.
    aux_goal_weight: float = 0.0
    # Idea 3 diagnostic: weight of a second auxiliary loss in which a head
    # predicts the displacement from the agent's cell to the cell of its last
    # reward (in units of 10 cells), worked out from the two grid codes -- the
    # pairing of codes with displacement the Phase-1 grid MLP was trained on.
    # grid_lambdas (filled at startup with grid_code_dim) lets the update
    # invert a code to its phases.
    aux_disp_weight: float = 0.0
    grid_lambdas: list[int] = field(default_factory=list)
    # Idea 3: a feedforward MLP between the recurrent trunk and every head,
    # reading the trunk's output and the step's input, ReLU, hidden_size wide,
    # this many layers. 0 = none (the heads read the trunk directly). One GRU
    # step combines its input with its held state through a single tanh
    # layer, and comparing the current grid code with a held goal code needs
    # more depth (the Phase-1 grid MLP that does it has 5 layers); the GRU
    # can hold the goal and the MLP compare, as in idea 1's split.
    head_mlp_layers: int = 0
    # Idea 3: the recurrent trunk's weights are fixed (requires_grad off), so
    # training reaches only the heads. For real-task stages after synthetic
    # pretraining, which otherwise wear down the goal memory (§7.6); the view
    # input weights pretraining zeroed then stay zero.
    freeze_trunk: bool = False
    # Idea 3: hold the trunk's input weights from the view (the sensory
    # channel) where they are -- zero, after synthetic pretraining -- while
    # the rest of the trunk trains. Growing view weights change the trunk's
    # dynamics on real inputs in a way synthetic rehearsal (no views) cannot
    # constrain (§7.6).
    freeze_view_input: bool = False
    # --- B13 (paper memory wave 1): xi at unit variance ---------------------
    # Scale the encoded-state input (xi, `input_encoded_state`) to unit
    # variance per element before the trunk reads it. The scale is computed
    # once at the start of a fresh run from the scaffold's codes over the
    # training region (`policy/xi_scale.py`), held fixed, and saved as the
    # agent buffer `encoded_state_scale`, so every checkpoint carries it and
    # no batch statistic is ever used. The agent applies it in `forward`, so
    # the collector, the evaluators and the protocol all feed raw xi and get
    # the same scaled input. `encoded_state_dim` is xi's width, filled in at
    # startup from the encoder, so an agent rebuilt from a checkpoint's
    # config has the buffer's shape.
    encoded_state_unit_var: bool = False
    encoded_state_dim: int = 0
    # --- B9 and B12 (paper memory wave 1): the in-weights agent's layout -----
    # Put the encoded-state channel (xi) after every other channel instead of
    # third (policy/channels.py). The in-weights agents' xi arms use it, so
    # the arm started from Agent-HaSH's controller (B12) appends xi's columns,
    # at zero, after the controller's own: the first layer then sums the
    # controller's terms in the same order as before, and with xi's weights at
    # zero its outputs equal the controller's bit for bit. With xi third,
    # the same weights differ by about 2e-7 from float rounding, because the
    # controller's terms land in other blocks of the matrix product.
    encoded_state_last: bool = False
    # --- B23 (paper memory wave 2): the grid code at unit variance ----------
    # Scale the grid-code input (`input_grid_code`, the smoothed grid code at
    # the agent's cell, which is what the scaffold encoder reads) to unit
    # variance per element before the trunk reads it, by the rule xi uses:
    # computed once at the start of a fresh run from the code over the
    # training region (`policy/grid_scale.py`, which runs
    # `policy/xi_scale.unit_var_scale`), held fixed, and saved as the agent
    # buffer `grid_code_scale`. The agent applies it in `forward`, so every
    # caller feeds the raw code. The grid arm of the paper's part 1 uses it.
    grid_code_unit_var: bool = False


@dataclass
class PPOConfig:
    lr: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.01
    store_ent_coef: float = 0.05            # separate entropy bonus for store action
    store_bc_weight: float = 0.0            # auxiliary BCE loss weight: BCE(store_logits, at_goal)
    bce_detach_trunk: bool = False          # When True, BCE routes through store_head(features.detach())
                                            # so its gradient does NOT flow through the RNN trunk.
                                            # Runs 2/8/10 in Phase 1 suffered because BCE on shared
                                            # logits distorted the trunk and killed exploration.
    bce_pos_weight_cap: float = 0.0         # If > 0, cap BCE pos_weight at this value. Prevents the
                                            # fire@off pathology in Phase B (raw n_neg/n_pos ≈ 19
                                            # drove false-fire to 0.31-0.68 in V3 Phase B). Reasonable
                                            # cap is 5. 0 disables the cap (use raw imbalance ratio).
    max_grad_norm: float = 1.0
    ppo_epochs: int = 4
    n_minibatches: int = 4                  # minibatches per epoch over the pooled rollout buffer
    # Early-stop the epoch loop when the approximate KL(old||new), averaged
    # over a minibatch's policy steps, exceeds this. None = never (historical
    # behaviour). Makes a high ppo_epochs setting safe: the loop runs as many
    # passes as the clip region allows and no more.
    target_kl: float | None = None
    # Linear warmup of lr from lr * lr_warmup_start_frac to lr over the first
    # lr_warmup_updates updates (0 = none). Measured 2026-09-13: from a fresh
    # init one 3e-4 Adam step is approx-KL 0.4-1.5, thirty to a hundred times
    # the steady-state step, so the first ~100 updates of every run were a
    # random walk PPO's clip could not govern.
    lr_warmup_updates: int = 0
    lr_warmup_start_frac: float = 0.1
    # KL-adaptive lr (rl_games style): after each update, if kl_final (mean
    # approx-KL over the last epoch, vs the rollout policy) exceeds
    # 2 x adaptive_kl the lr is divided by adaptive_kl_factor; below
    # adaptive_kl / 2 it is multiplied; bounded to [adaptive_lr_min,
    # adaptive_lr_max]. None = off. A stage's `lr=` override and the warmup
    # both act on the BASE lr; the adaptive multiplier sits on top.
    adaptive_kl: float | None = None
    adaptive_kl_factor: float = 1.5
    adaptive_lr_min: float = 1e-6
    adaptive_lr_max: float = 1e-3
    # Paper memory B16: normalise the advantages over the alive steps only.
    # Off, the mean and sd run over the whole pool, and a pool of packed
    # lifetimes (rows padded to the longest) counts its padding as zeros.
    # Without padding the two rules give the same numbers.
    adv_norm_real_steps: bool = False
    # Paper memory B11: subtract the advantages' mean before dividing by
    # their sd. Off, the advantages keep their mean and are divided by the
    # sd alone. An update on one episode (the in-weights agent's test-time
    # PPO) loses with the mean whether the episode went better or worse
    # than the critic expected: a 2-step episode gets +0.707 and -0.707
    # whatever its returns.
    adv_center: bool = True


@dataclass
class BCConfig:
    """DAgger-style behavior cloning against a state-dependent oracle.

    Only active when TrainConfig.training_mode == "bc". Oracle:
      - Pre-memory (no stored pattern): novelty action (neighbor to unvisited cell).
      - At goal: store = 1.
      - Post-memory (off-goal): movement = Hopfield-derived direction (q_full).
    Student samples its own action (DAgger); loss is computed against the oracle.
    """
    lr: float = 3e-4
    store_weight: float = 1.0        # weight on store-head BCE vs. movement CE
    move_ent_coef: float = 0.0       # optional entropy bonus on movement logits
    epochs: int = 1                  # gradient epochs per rollout buffer
    n_minibatches: int = 4
    max_grad_norm: float = 1.0
    bce_pos_weight_cap: float = 0.0  # If > 0, cap pos_weight on the store BCE.
                                     # Mirrors PPOConfig.bce_pos_weight_cap so
                                     # at-goal events being rare doesn't blow up
                                     # pos_weight early in BC training.
    supervise_explore: bool = True   # False = mask out pre-memory nav labels
    novelty_fallback: str = "random" # when all neighbors visited: "random" | "stay"
    nav_weight: float = 1.0          # Per-step weight on trust_hop (post-store-at-goal Hopfield-direction) move labels. >1 upweights nav-following relative to abundant novelty labels — fights the dilution that lets the policy ignore the small q_full input channel.


@dataclass
class TrainConfig:
    env: EnvConfig = field(default_factory=EnvConfig)
    vectorhash: VectorHashConfig = field(default_factory=VectorHashConfig)
    hopfield: HopfieldConfig = field(default_factory=HopfieldConfig)
    agent: AgentConfig = field(default_factory=AgentConfig)
    ppo: PPOConfig = field(default_factory=PPOConfig)
    bc: BCConfig = field(default_factory=BCConfig)
    # Training mode: "ppo" (default, unchanged behavior) | "bc" (DAgger supervised).
    training_mode: str = "ppo"
    # Encoder
    encoder_checkpoint: str = ""
    encoder_gain: float | None = None
    fwhm_ratio: float = 0.25
    # World structure
    num_worlds: int = 1
    envs_per_world: int = 4
    # Eval: a single eval world with its own VectorHash scaffold, decoupled from
    # num_worlds. Built once at startup and reused for every eval pass.
    num_val_envs: int = 2
    n_val_trials: int = 32
    val_n_distractors_list: list[int] = field(default_factory=lambda: [0])
    union_cov_trials: int = 0           # DEPRECATED 2026-08-06, no longer read. evaluate_union_coverage was absorbed into evaluate_exploration, which now computes the union over its own rollouts -- so the union is taken over n_val_trials, not over a separate budget. Kept because checkpoints are keyed by field name and 309 run dirs carry it.
    # Realistic end-of-training eval: one Hopfield accumulates across envs
    # sequentially. Set 0 to skip. Only runs at the end of training.
    realistic_steps_per_env: int = 1000
    # Rollout
    batch_envs: int = 16
    steps_per_rollout: int = 64
    explore_steps: int | None = None        # None = single-phase; set to enable two-phase rollout
    # Checkpoint loading
    load_checkpoint: str | None = None
    # Training
    n_updates: int = 1000
    eval_every: int = 50
    print_every: int = 10                   # per-update stats line cadence (u1 always prints)
    # Which evaluators an in-training eval runs. "all" is the three-evaluator
    # pass every phased trainer has always done. "expl" runs exploration only,
    # for runs where navigation and goal-discovery are not merely uninteresting
    # but undefined: under a pure-explore schedule with explore_goals_off the
    # policy is never trained to reach or store a goal, so nav/disc measure
    # nothing -- and they are two thirds of the eval cost, which on a short run
    # is a large fraction of the whole run.
    # "all" runs all three evaluators. "expl" runs exploration only, for
    # pure-explore runs where nav and discovery are undefined. "navexpl" drops
    # only goal discovery -- the one evaluator that measures the store head,
    # which `train_navigate` never trains, and the only unbatched one, so it
    # costs ~73 s against ~5 s for the other two together.
    eval_scope: str = "all"                 # "all" | "navexpl" | "expl" | "task"
    # Step budget for in-training evals. None keeps the historical behavior of
    # following steps_per_rollout. They need to come apart whenever rollout
    # length is itself the variable: mean_coverage is cells / grid-cells, so a
    # run trained on 100-step rollouts would report it over 100 steps and a
    # 400-step run over 400, and the two numbers are not the same measurement.
    # Pinning this makes coverage comparable across a rollout-length sweep --
    # at the cost of an eval whose price no longer scales down with the run.
    eval_max_steps: int | None = None
    # Checkpoint cadence for the phased trainers, independent of eval_every.
    # None = follow eval_every, which is what they did unconditionally until
    # 2026-08: the per-update save sat inside the eval branch, so raising
    # eval_every to make a long run affordable also thinned the checkpoints
    # that analysis.trajectories draws its rows from. `hopfield_nav.train` has
    # always had its own save_every below and is unaffected.
    ckpt_every: int | None = None
    save_every: int = 100
    save_dir: str | None = None  # default resolved in train() from wandb name or timestamp
    # --- B5, the paper memory results store (analysis/paper_memory/store.py) --
    # A run directory of the store, runs/<run_id>/, whose manifest the launcher
    # has already written. With it, train_navigate writes heartbeat.json there
    # at most every 2 minutes and moves manifest.json to running, then complete
    # or failed, with environment steps. None (default) touches nothing. Like
    # save_dir, a --load_checkpoint fork never inherits it.
    pm_run_dir: str | None = None
    seed: int = 0
    device: str = "cuda"
    recompute_interval: int = 1
    # Eval: replace Hopfield recall with the oracle direction in embedding
    # tangent space (same projection as the real signal) when the goal pattern
    # is in memory, to separate policy error from readout error. See eval.agent_step.
    hopfield_oracle: bool = False
    # Eval: when the goal is in memory, replace the policy's movement with a
    # greedy best step toward the goal (discrete) or a unit step in that
    # direction (continuous). Isolates policy error from other components.
    action_oracle: bool = False
    # Logging
    use_wandb: bool = False
    wandb_project: str = "hopfield-nav"

    # --- train_navigate's schedule -----------------------------------------
    # Read only by `hopfield_nav.train_navigate`; harmless defaults everywhere
    # else. They live on TrainConfig rather than as bare function arguments so
    # that `asdict(cfg)` -- which is what the checkpoint and `run.json` record --
    # says what regime the run actually trained under. Before this they reached
    # the manifest only as raw `argv`, which meant a run could not describe
    # itself and a child run could not inherit its parent's recipe.
    #
    # `schedule` is the stage list; see hopfield_nav/training/stages.py for the
    # grammar. Everything below it is a run-wide default that a stage may
    # override.
    # --- env generator (phase 3) ------------------------------------------
    # Domains reach the config as compact strings so `asdict(cfg)` stays
    # JSON-native and the checkpoint carries them intact -- same shape as
    # `schedule` above. Parsed at startup by world/domains.py.
    # Whether the store head learns. False lets it train; True pins it and --
    # via `store_trainable` in updates/ppo.py -- drops its entire objective
    # from the loss, so a frozen head cannot steer the shared trunk either.
    # On TrainConfig rather than as a bare argument to `set_phase_freeze` so
    # that `asdict(cfg)` records it: before this, a checkpoint could not say
    # whether its store head had been learning.
    freeze_store: bool = True
    env_generator: bool = False             # draw envs from declared domains instead of the historical placement path
    place_region: str = "anywhere"          # 'anywhere' | 'rect:X0,Y0,W,H'
    goal_region: str = "any"                # 'any' | 'ring:W' | 'interior:W' | 'quadrant:Q'
    wall_seeds: str = "0,10000000"          # 'LO,HI' -- the range training draws wall seeds from
    place_margin: int | None = None         # edge-to-edge train/val clearance; None derives it from the scaffold's own cosine curve
    goal_val_frac: float = 0.2              # share of goal cells reserved for validation when goals refresh
    # Per-trait train-env refresh, in updates; None = never. Each trait draws
    # from its declared domain on its own derived stream, so one cadence cannot
    # move another trait's values. Requires env_generator -- the legacy path
    # declares no domains to re-draw from. Validation never refreshes.
    refresh_place: int | None = None
    refresh_wall: int | None = None
    refresh_goal: int | None = None
    refresh_size: int | None = None
    # --- B2, paper memory wave 1: the shared arena stream -------------------
    # A file from `pm stream export` (hopfield_nav/world/arena_stream.py).
    # When set, update u trains on the file's line ((u-1) mod n)+1 instead of
    # drawn arenas (training/refresh.py StreamRefresher). None draws as before.
    arena_stream: str | None = None
    schedule: str | None = None
    # Which envs take the exploit regime on an update, given how many do.
    # "index" (default, and what every run before 2026-08-14 did) takes the
    # first n_pre in order, so at a fixed empty_frac an env keeps its regime
    # for the whole run -- letting the policy gate on env identity rather than
    # on the recall signal, which does not transfer to a held-out env.
    # "shuffle" re-draws the assignment every update.
    regime_assignment: str = "index"    # "index" | "shuffle"
    # Rollouts per train env per update, each its own regime slot. The regime
    # assignment above is over ENVS, so a one-env run under empty_frac=0.5
    # rounds to zero explore slots and never interleaves. With K repeats the
    # assignment is over envs x K slots -- the same env is collected K times
    # in one update, some slots exploit and some explore -- and the two
    # regimes meet in the same PPO update exactly as they do across 20 envs.
    # 1 (default) is the historical loop.
    env_repeats: int = 1
    # Re-draw each train env's goal cell before every rollout (both regimes).
    # The historical loop holds one goal per env for the whole run, so the
    # exploit half of a ONE-env run sees a single goal cell; this draws a
    # fresh one from the env's own RNG per rollout slot. The legacy placement
    # path has no held-out goal cells to protect (val is a different env),
    # which is what made `--randomize_goal_per_rollout` wrong under the env
    # generator and is why this is a separate, legacy-path-only knob.
    redraw_goal_per_rollout: bool = False
    # Idea 3, supervised stages (sup=1; GRID_MLP_NAV_PLAN §7.6): SD in degrees
    # of the Gaussian turn on the teacher's executed moves (its labels stay
    # clean), and passes of the supervised update over each update's data.
    teacher_noise_deg: float = 30.0
    sup_epochs: int = 2
    # Idea 3: optimizer steps per update on synthetic lifetimes
    # (training/synth_decode.py: displacement to the current arena's goal),
    # so the real-task stages keep what synthetic pretraining taught. 0 = off.
    synth_rehearsal_steps: int = 0
    synth_rehearsal_batch: int = 64
    # Passes per block of each rehearsed lifetime, drawn uniformly from this
    # list, and the truncated-BPTT window in steps (0 = the whole lifetime).
    # (2,) rehearses only short lifetimes, and the view-held fork lost the
    # 2-to-40-pass recall that long-block pretraining had given it (§7.6).
    synth_rehearsal_iters: tuple = (2,)
    synth_rehearsal_tbptt: int = 0
    # Weight each arena position equally in the rehearsal loss (§7.6).
    synth_rehearsal_balance: bool = False
    # The rehearsal walker: steps per trial, walk before a find ("pursue"
    # leaks the goal, "random" does not), and the chance a trial in a found
    # arena pursues the goal. Below 1 the goal must survive trials that do
    # not refresh it, as in the protocol (§7.6).
    synth_rehearsal_cap: int = 50
    synth_rehearsal_prefind: str = "pursue"
    synth_rehearsal_pursue_known: float = 1.0
    # Task regime only (docs/TASK_FAITHFUL_PLAN.md, wave 2): keep the novelty
    # / revisit shaping running after a trajectory's goal is stored instead of
    # switching to goal-reward-only. Wave 1 showed why: with novelty
    # remaining-scaled to 3.0 a cell late in a rollout against 2.0 a touch,
    # and a touch switching novelty OFF, PPO learned to sweep and -- on a
    # fixed-goal arena -- to sweep around the goal it knew (train found 77%
    # -> 14% over 80 updates while reward per step rose monotonically). With
    # this on there is one reward rule for the whole rollout and a touch
    # never costs anything.
    task_novelty_after_store: bool = False
    # Training-only dropout on the sensory (raycast wall-code) channel: each
    # of the 60 +-1 entries is zeroed with this probability, per step and per
    # trajectory, in the ROLLOUT (what PPO then trains on); evaluation sees
    # the clean observation. A regulariser against reading the wall barcode
    # as a landmark map, which a ONE-env run can do and a held-out env
    # defeats -- the surviving rays still carry the run-length structure
    # (adjacent rays on the same segment) that distance-to-wall is read from.
    obs_dropout: float = 0.0
    # Regime-specific overrides of the two input dropouts, applied to EXPLOIT
    # rollouts only (None = use the run-wide value). The fixed-goal finding
    # (EXPERIMENTS_SAMPLE_EFF §7.10): with few (env, goal) pairs the exploit
    # half learns "position -> heading to the goal cell" off the wall code and
    # path integration and never follows `q`. Making those channels unreliable
    # in exploit rollouts leaves `q` as the one dependable route to the goal,
    # while explore rollouts keep clean inputs for sweeping.
    exploit_obs_dropout: float | None = None
    exploit_heading_dropout: float | None = None
    # The explorer prior (training/prior.py, docs/EXPLORE_FIRST_PLAN.md §4):
    # for a run forked from an explorer with --load_checkpoint, keep the
    # policy near it without collecting explore rollouts. `ewc_lambda` is a
    # quadratic penalty in weight space with a diagonal Fisher estimated once
    # on the first update's search steps; `prior_kl_coef` is
    # KL(explorer || policy) on the search steps of every rollout. 0 = off.
    ewc_lambda: float = 0.0
    prior_kl_coef: float = 0.0
    fisher_trajectories: int = 256
    # Re-open the heading spread at a fork: re-initialise the polar head's
    # log-kappa head (zero weight, bias = init_log_kappa) after
    # --load_checkpoint. The explore specialist sits AT the kappa cap
    # (EXPERIMENTS_EXPLORE_FIRST §3.4), which leaves PPO ~4x less angular
    # noise than a fresh policy has to discover q-following with.
    reset_kappa_head: bool = False
    # Evaluate nav= / expl= with the policy mean (True, the historical
    # default) or sampled. task= always samples (it runs the training
    # collector). Mirrors RNNTrainConfig.eval_deterministic.
    eval_deterministic: bool = True
    novelty_anneal: bool = False            # linearly scale novelty_reward -> 0 across the whole run
    epsilon_explore: float = 0.0            # per-step chance of a uniform-random move, explore regime only
    epsilon_anneal_updates: int = 0         # linearly scale epsilon_explore -> 0 over this many updates; 0 = constant
    explore_goals_off: bool = False         # explore-regime envs emit no goal reward and never teleport
    # Explore rollouts end when the agent reaches the goal, instead of
    # teleporting and continuing. Only meaningful when the goal is active --
    # with --explore_goals_off there is no goal event to end on. Note this
    # truncates novelty accrual: an agent that finds the goal early collects
    # fewer coverage steps, which is the point if a found goal ends the
    # episode and a confound if novelty is what you are measuring.
    explore_ends_on_goal: bool = True
    n_train_distractors_min: int = 0        # non-goal patterns preloaded per exploit rollout
    n_train_distractors_max: int = 0
    n_train_emp_distractors_min: int = 0    # ditto per explore rollout (no goal among them)
    n_train_emp_distractors_max: int = 0
    n_train_distractors_max_end: int | None = None      # curriculum target for the two maxima
    n_train_emp_distractors_max_end: int | None = None
    distractor_curriculum_updates: int = 0  # updates over which the maxima ramp start -> end; 0 = no ramp
    log_std_anneal_start_update: int = 0    # window over which movement_log_std is driven to its target
    log_std_anneal_end_update: int = 0
    log_std_anneal_target: float | None = None
    # --- B13 (paper memory wave 1): lifetimes and step-target checkpoints ---
    # Checkpoints at environment-step targets, for any stage: the first time
    # cum_env_steps reaches a target the trainer writes navigate_s<label>.pt
    # (the 16M target writes navigate_s16M.pt). Empty = none. With
    # stop_at_last_step_target the run ends at the update that reaches the
    # largest target (the budget cap).
    ckpt_step_targets: list[int] = field(default_factory=list)
    stop_at_last_step_target: bool = False
    # Lifetime stages: which train envs form each lifetime. "random" draws a
    # fresh permutation per lifetime (two lifetimes may share arenas);
    # "stream" takes the update's train envs in index order, cut into
    # consecutive disjoint blocks of the stage's `envs` (20 envs and envs=10
    # give arenas 0-9 and 10-19).
    lifetime_order: str = "random"
    # The curriculum gate on arenas per lifetime (None = off). It starts at
    # lifetime_gate_start arenas and moves from n to n + 1, up to the stage's
    # `envs`, when revisit success on found goals (lifetime.summarise's
    # known_reached, pooled) over the last lifetime_gate_window lifetimes at
    # the current n reaches this value. One lifetime is one row of a block
    # (16 per update at 2 blocks of 8 rows). Every checkpoint and the
    # resume point save its state (training/lifetime_gate.py).
    lifetime_gate: float | None = None
    lifetime_gate_window: int = 200
    lifetime_gate_start: int = 2
    # Supervised updates: split each minibatch's sequences into this many
    # chunks and accumulate their gradients into its one optimizer step (the
    # same step up to summation order), when backpropagation through whole
    # lifetimes does not fit in GPU memory (runbook gate G2). 1 = off.
    sup_accum_chunks: int = 1
    # Chained Slurm links (runbook section 8.2, training/link.py). Write the
    # resume point every resume_every updates, independent of ckpt_every
    # (None = with each periodic checkpoint, as before). With
    # exit_before_slurm_end_min set, end the link once the job has fewer
    # minutes left than this at the end of an update: write the resume
    # point, print LINK_DONE, exit 0. stop_at_gate_n ends training once the
    # curriculum gate has reached that many arenas and held it for one full
    # window.
    resume_every: int | None = None
    exit_before_slurm_end_min: float | None = None
    stop_at_gate_n: int | None = None
    # --- B9 and B12 (paper memory wave 1): the in-weights agents ------------
    # The supervised teacher's labels (sup=1 stages, rollout/collector.py).
    # "search_then_goal" heads for the nearest unvisited cell until the row
    # has touched the goal, then straight at it (idea 3, the in-context agent).
    # "goal" heads straight at the goal from the first step: the in-weights
    # agents' labels (plan section 2.5, runbook D8).
    teacher_mode: str = "search_then_goal"
    # The labels' speed as a fraction of the step range: lo + frac (hi - lo),
    # 0.95 cells at Agent-HaSH's 0.5 to 1 (runbook D8). 0.9 is the speed the
    # teacher has always used, so the default changes no run.
    label_speed_frac: float = 0.9
    # The value head's targets in sup=1 stages. "mc" (default, every run so
    # far): the discounted return with lambda 1 over each packed sequence,
    # whose end is treated as terminal. "ppo": PPO's own returns (GAE with
    # ppo.gamma and ppo.gae_lambda, bootstrapped where a trial ran out of
    # steps), so a later PPO fine-tune starts from a critic of the returns it
    # will train on. "ppo" needs every sup=1 stage to be a lifetime of one
    # arena and one trial, the only case where a packed sequence ends where
    # its trial ends.
    sup_value_targets: str = "mc"
    # B12: start from another run's controller (an Agent-HaSH checkpoint).
    # policy/controller_transplant.py copies every weight, drops the input
    # columns of its memory readouts (equivalent to zeroing them, since this
    # agent's readouts would be zero), adds xi's columns at zero in a xi arm,
    # and refuses any other difference. None = a fresh agent.
    warm_start_controller: str | None = None
    # B12: end a warm-started run before any update, its navigate_final.pt
    # the transplanted controller as a zero-update checkpoint.
    warm_start_only: bool = False
    # --- B15 (paper memory wave 1): decode pretraining for the aided arm ----
    # Above 0, the run is the in-context agent's decode pretraining
    # (training/decode_pretrain.py, plan section 2.5, runbook D6): this many
    # Adam steps on synthetic single-arena sequences (GRID_MLP_NAV_PLAN 7.6,
    # stage 1) that train the trunk and the displacement head to output the
    # vector to the goal from xi or the grid code. The agent is the one the
    # run's other flags build, so the lifetimes stage forks it with
    # --load_checkpoint. The run ends with a zero-update navigate_final.pt
    # and runs no update of its schedule. A fork resets these to the
    # defaults. batch x seq steps per Adam step, a new visit every visit
    # steps, eval and resume cadences in Adam steps.
    decode_pretrain_steps: int = 0
    decode_pretrain_batch: int = 256
    decode_pretrain_seq: int = 400
    decode_pretrain_visit: int = 200
    decode_pretrain_lr: float = 1e-3
    decode_pretrain_eval_every: int = 500
    decode_pretrain_resume_every: int = 1000
    # Stream files whose validation arenas and validation goal cells the
    # synthetic arenas also keep clear of, besides this run's own split: one
    # pretraining shared by the lifetimes of several seeds names the other
    # seeds' streams.
    decode_pretrain_exclude_streams: list[str] = field(default_factory=list)
    # Set on a fork whose parent checkpoint is a decode pretraining run's: the
    # file the parent path resolves to (symlinks followed) and its sha256, so
    # the aided arm's config names the pretraining it started from. A fork of
    # any other checkpoint clears them: they name what this run loaded, never
    # what its parent's config inherited. Not a flag.
    decode_pretrain_parent: str | None = None
    decode_pretrain_parent_sha256: str | None = None
    # --- B16 (paper memory wave 1): the in-context agent's PPO arm --------
    # A tuning run's budget: end training at the first update whose
    # cum_env_steps reaches this many environment steps, which must be one
    # of ckpt_step_targets, so the step-target checkpoint at the budget is
    # the run's last. None = no budget, every run so far. A tuning run keeps
    # the final runs' step targets and stop_at_last_step_target; the
    # contract's ictx-ppo-tune kind pins this at 16M and ictx-ppo-train at
    # None, so one config cannot pass both.
    stop_at_env_steps: int | None = None
    # --- B17 (paper memory wave 1): the meta-learned in-weights agents ----
    # The inner learner of a meta-training, a B10 grid v2 configuration id
    # (analysis/paper_memory/meta.py). Set, the lifetime stage's supervised
    # update is replaced by first-order meta-training of the starting
    # weights: each row adapts its own copy by one cloning step after each
    # trial in a new arena, and the cloning loss on every arena at the end
    # of the lifetime updates the start. "" = off, every run so far.
    meta_inner_config: str = ""
    # Meta-train a per-weight inner learning rate (the plastic network's
    # alpha) beside the starting weights. Off in the first runs; B11's
    # learner cannot test such a start.
    meta_per_weight_lr: bool = False
    # A penalty on recurrent weight growth in the meta-training's outer
    # objective (B17 round 5): coef * relu(sigma - meta_whh_sigma_max)^2,
    # where sigma is the largest singular value of the recurrent matrix.
    # meta_whh_end_coef takes sigma at each row's adapted weights at the
    # lifetime's end (a row set aside: its last finite weights), and its
    # first-order gradient steps the start; meta_whh_start_coef takes sigma
    # at the starting weights. 0.0 = off, every run so far.
    meta_whh_end_coef: float = 0.0
    meta_whh_start_coef: float = 0.0
    meta_whh_sigma_max: float = 0.0
    # The labels the meta-training's inner loop steps on (B17 round 6):
    # "oracle", the goal teacher's on every new-arena trial, or "after_find"
    # (plan §7 decision 3 as changed on 12-10, B25's label_modes rule), the
    # oracle's labels only from the row's own first arrival at the goal in
    # each arena. The outer loss reads the oracle's labels either way.
    meta_label_mode: str = "oracle"


@dataclass
class RNNAgentConfig:
    """Vanilla RNN policy: GRU + single move head. No store, no value, no Hopfield.

    Used by ``train_rnn.py`` as the no-memory control baseline.
    """
    hidden_size: int = 128
    num_rnn_layers: int = 1
    dropout: float = 0.0
    movement_mode: str = "discrete"         # "discrete" (Categorical 4) | "continuous" (Normal 2)
    init_log_std: float = 0.0               # continuous policy: initial log std
    freeze_log_std: bool = False
    action_squash: bool = False              # radial tanh on ||mu||; see the other copy
    state_dependent_std: bool = False        # per-state log_std head
    log_std_min: float = -2.5
    log_std_max: float = 0.5
    # Polar action parameterization; see AgentConfig for the same block.
    action_polar: bool = False
    init_log_kappa: float = 1.85
    log_kappa_min: float = -1.0
    log_kappa_max: float = 5.0
    log_kappa_max_end: float | None = None   # If set, log_kappa_max ramps LINEARLY from its start value to this over `log_kappa_anneal_updates`. The cap is a TRAINING-TIME device: kappa does not affect a deterministic action at all (P2 doc §20.1, measured), so it shapes what is learned rather than what is deployed. §17.9 needed the cap ON early for exploit's policy-space exploration; §24 wants it OFF late so the MEAN policy is optimized nearer the deployed deterministic regime. None = constant, i.e. every run before 2026-09-01.
    log_kappa_anneal_updates: int = 0        # updates over which to ramp log_kappa_max -> log_kappa_max_end (0 = no ramp)
    init_speed_mu: float = 0.5
    init_speed_nu: float = 3.0
    speed_nu_min: float = 2.0
    speed_nu_max: float = 200.0
    speed_mu_eps: float = 0.05
    dir_soft: float = 0.01
    freeze_speed: float | None = None
    # Recurrent trunk; see AgentConfig for the same two knobs.
    rnn_cell: str = "gru"                   # "gru" | "rnn" (vanilla Elman)
    rnn_nonlinearity: str = "tanh"          # "tanh" | "relu" | "softplus"; rnn_cell="rnn" only
    # Optional auxiliary input channels (sensory codebook vector is always on).
    input_prev_action: bool = False
    # The REALIZED displacement of the previous step, as a separate 2-D
    # channel. Not redundant with input_prev_action: the two differ
    # whenever the norm clamp or the arena clip bites, and the difference
    # is itself information (a clip means a wall is there). The regime
    # cues in EXPERIMENTS_NAV_P2 §7.2 need the realized one. Continuous
    # movement only.
    input_prev_displacement: bool = False
    input_prev_reward: bool = False
    input_grid_state: bool = False          # current (x, y) cell normalized to [0, 1]^2
    # An ORACLE channel: the goal, which the agent normally never observes.
    # Only ever used to establish a ceiling for the in-context control (plan
    # section 5.2), which is uninterpretable without one -- a flat curve means
    # nothing until you know what a policy that was simply *given* the answer
    # would score.
    #
    #   "none"  the real setting. The goal is unobservable.
    #   "abs"   the goal's (x, y) normalised to [0, 1]^2. The agent still has to
    #           work out where *it* is from the barcode ray-cast, so this is the
    #           ceiling in-context memory could actually reach: remembering
    #           where the goal is does not tell you where you are.
    #   "rel"   the goal minus the agent's position, normalised. Follow the
    #           arrow. Not a realistic ceiling -- it is the architecture sanity
    #           check, and a policy that cannot do this cannot do anything.
    goal_channel: str = "none"
    # How many episodes of a lifetime the oracle goal channel is shown for.
    # -1 (default) means always. Set to 1 and the goal is visible during the
    # first episode and withheld afterwards, so the network must carry it
    # across an episode boundary -- the architecture-level positive control for
    # the in-context measurement, which distinguishes "cannot carry a fact"
    # from "cannot discover one".
    goal_visible_episodes: int = -1


GOAL_CHANNELS: tuple[str, ...] = ("none", "abs", "rel")


@dataclass
class RNNBCConfig:
    """BC update for the vanilla RNN: CE on move action only (no store BCE)."""
    lr: float = 1e-3
    move_ent_coef: float = 0.0
    epochs: int = 4
    n_minibatches: int = 4
    max_grad_norm: float = 1.0
    only_train_on_reached: bool = False     # drop trajectories whose rollout never reached goal


@dataclass
class RNNTrainConfig:
    """Top-level config for the vanilla-RNN BC continual-learning baseline.

    Independent from TrainConfig: no encoder, no VectorHash, no Hopfield, no
    world abstraction. The continual unit is a single GridEnv (each instance
    has its own codebook + goal).
    """
    env: EnvConfig = field(default_factory=EnvConfig)
    agent: RNNAgentConfig = field(default_factory=RNNAgentConfig)
    bc: RNNBCConfig = field(default_factory=RNNBCConfig)
    # Mode: "sequential" trains envs one-by-one (continual). "mixed" pools
    # rollouts from all envs each update (pretraining). "finetune" loads a
    # checkpoint and runs sequential.
    mode: str = "sequential"
    n_envs: int = 4
    updates_per_env: int = 100              # sequential / finetune mode
    n_updates: int = 1000                   # mixed mode only
    batch_envs: int = 16                    # parallel rollouts per env
    steps_per_rollout: int = 64
    eval_every: int = 25                    # within-env training log cadence
    n_eval_trials: int = 32                 # parallel eval trials per env
    eval_max_steps: int = 64
    # In-context regime (plan section 5.2). With this on, a rollout is a
    # *lifetime* rather than an episode: an env that reaches its goal is
    # teleported to a fresh start and the hidden state is kept, so the only
    # thing linking consecutive episodes is recurrent activity. Used to train
    # the zero-weight-update control.
    carry_across_episodes: bool = False
    # Draw a fresh set of environments every N updates (mixed mode only).
    # 0 keeps one fixed pool for the whole run, which is what every run to date
    # did -- and which let the in-context pretraining memorise its 32
    # environments rather than learn a strategy: 0.80 on the pool against 0.10
    # held out, below the 0.21 a random walker scores. With this at 1 the pool
    # is never seen twice, so memorising it is not an available solution.
    # Under `carry_across_episodes` this is BOTH the lifetime length in updates
    # and the environment-resampling cadence, because they are the same
    # boundary: a lifetime is a stretch of rollouts on one environment with the
    # hidden state carried across them, and it ends when the environment
    # changes. steps_per_rollout * resample_envs_every is the lifetime in
    # steps, and it should match what the evaluator measures
    # (n_episodes * max_steps) or the run is trained on one horizon and scored
    # on another.
    resample_envs_every: int = 0
    # Steps after which an episode ends even if the goal was never found.
    # None keeps the historical behaviour: episodes end only on a goal-reach,
    # so a row that never finds it spends the whole rollout in one episode and
    # never crosses a boundary -- which is the common case on a fresh
    # environment and left the cross-episode regime barely represented in its
    # own training data. The evaluator has always timed episodes out.
    episode_max_steps: int | None = None
    # A fixed set of environments the run never trains on, evaluated on the
    # same cadence as the training pool. Without one the only number a
    # pretraining run reports is performance on the environments it is looking
    # at, and a network that has memorised its pool is indistinguishable from
    # one that has learned the task.
    n_holdout_envs: int = 0
    # Whether the per-update evaluation acts on the policy mean or samples from
    # it. True is what every recorded history used, and is right for a
    # confident policy. It is NOT right for an uncertain one: a Gaussian head
    # fitted to a multimodal action distribution puts its mean near zero, so
    # taking that mean scores a policy that barely moves. Measured on the
    # in-context arms, sampling was worth 2.2-4.0x on every uncertain policy
    # and exactly 1.00x on the one confident policy -- which is the signature
    # of the artefact rather than of a real difference.
    #
    # This matters for retention specifically: an environment the network has
    # *forgotten* is one it is now uncertain about, and if forgetting shows up
    # as uncertainty rather than as confident error, deterministic evaluation
    # understates what was retained.
    eval_deterministic: bool = True
    seed: int = 0
    device: str = "cuda"
    save_dir: str | None = None
    load_checkpoint: str | None = None
    use_wandb: bool = False
    wandb_project: str = "hopfield-nav-rnn"
    plot_smooth_window: int = 1             # rolling-mean window for forgetting/steps_to_goal plots; 1 = no smoothing
    fwhm_ratio: float = 0.25                # spatial smoothing for gbook lookup (only used when input_grid_state)
    lambdas: list[int] = field(default_factory=lambda: [11, 12])  # VectorHash module periods (only used when input_grid_state)
    # The same declared-domain surface TrainConfig has, so a baseline run and an
    # agent-hash run can be handed one world.json instead of being matched by a
    # draw-order convention. `place_margin` has no default here: deriving one
    # needs an encoder, and this stack has none.
    env_generator: bool = False
    place_region: str = "anywhere"
    goal_region: str = "any"
    wall_seeds: str = "0,10000000"
    place_margin: int | None = None
    goal_val_frac: float = 0.2
    n_val_envs: int = 2                     # held-out envs recorded alongside the train set


@dataclass
class PhasedConfig:
    """Per-phase overrides for train_phased.py.

    Each phase gets its own update budget and a narrow set of overrides that
    switch: (a) which heads are frozen, (b) the Hopfield init_mode (empty vs
    pre_stored), (c) aux schedule flags (auto_store_warmup, auto_nav_warmup).
    Everything else inherits from TrainConfig.
    """
    # Phase 1: store head pretraining (BCE only, trunk detached, move frozen).
    phase1_updates: int = 20
    phase1_lr: float = 3e-4
    phase1_bce_weight: float = 1.0          # Weight on BCE loss (only loss in phase 1)
    phase1_force_store_at_goal: bool = True # Always force-store at goal during phase 1

    # Phase 2: follow pretraining (pre_stored goal, auto_nav teacher forces move head).
    phase2_updates: int = 100
    phase2_auto_nav_warmup: int = 30        # First N updates of phase 2 use teacher forcing
    phase2_freeze_store: bool = True        # Don't update store head during phase 2

    # Phase 3: explore pretraining (empty Hopfield, store frozen).
    phase3_updates: int = 200
    phase3_init_log_std: float = -0.5       # Tight Gaussian for directional walks
    phase3_freeze_store: bool = True

    # Phase 4: compose (all heads unfrozen, small permanent BCE).
    phase4_updates: int = 300
    phase4_lr: float = 1e-4                 # Smaller LR to preserve what phases 1-3 taught
    phase4_bce_weight: float = 0.1          # Small permanent BCE as stability anchor
    phase4_bce_detach_trunk: bool = True    # BCE gradient isolated to store head
