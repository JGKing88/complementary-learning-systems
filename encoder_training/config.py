"""Configuration dataclasses for binary-method encoder training."""
from __future__ import annotations

from dataclasses import dataclass, field

from cls_paths import encoders_dir


@dataclass
class EncoderModelConfig:
    """Architecture config for the grid cell encoder."""
    encoder_type: str = "mlp"           # "mlp", "cnn" or "equivariant"
    lambdas: list[int] = field(default_factory=lambda: [11, 12, 13])
    out_dim: int = 256
    nonlinearity: str = "gelu"
    output_nonlinearity: str = "tanh"
    gain: float = 5.0
    # relu_sparse only: the fraction of output units active at each input. The output is
    # relu(standardise(z) - Phi^-1(1 - sparse_active)), then unit norm (models.GridEncoder).
    sparse_active: float = 0.1
    # relu_sparse / relu_rank / relu_rank_homeo: subtract each code's mean across units before
    # the unit norm (uniform inhibition; ideal_threshold's "- m_theta"). models.GridEncoder.
    output_center: bool = False
    # MLP-specific (also sigma_pi: hidden_dim = number of product units)
    hidden_dim: int = 1024
    num_hidden_layers: int = 4
    # CNN-specific
    hidden_channels: int = 128
    num_conv_layers: int = 3
    kernel_size: int = 5
    # equivariant-specific (§8.1). The character table fixes out_dim, so
    # `out_dim`, `hidden_dim` and `gain` do not apply -- the only capacity knobs
    # are how many characters are admitted. char_p_max bounds each module's
    # integer frequency; char_m_max bounds the induced position frequency in
    # units of 1/prod(lambdas). Learnable parameters = (number of characters)^2,
    # and out_dim is twice that.
    char_p_max: int = 2
    char_m_max: int = 120
    # ideal_net-specific (docs/EXPERIMENTS_IDEAL_ENCODER.md): fixed phase
    # readout + atan2, trainable 6 -> ideal_n_freq harmonic layer, cos/sin out.
    # out_dim is 2 * ideal_n_freq; gain and the output nonlinearity do not apply.
    ideal_r: float = 16.0
    ideal_n_freq: int = 512
    ideal_seed: int = 0
    ideal_init: str = "random"          # "integer" | "noisy" | "random"
    # ideal_threshold-specific (analysis/hopfield_probe/ideal_threshold.py):
    # the ideal code at ideal_r, a Haar rotation drawn from ideal_rot_seed,
    # then a threshold at ideal_theta standard deviations, mean rate removed.
    # No trainable parameters.
    ideal_theta: float = 0.0
    ideal_rot_seed: int = 0

    @property
    def in_dim(self) -> int:
        return sum(l * l for l in self.lambdas)


@dataclass
class LossConfig:
    """Binary-method loss configuration.

    Primary loss: `mse_contrastive` — attracts near pairs (cos sim → 1),
    repels far pairs (cos sim → 0). Within-env target = 1 if dist < radius,
    else 0. With single-env batches there are no cross-env pairs by
    construction.

    `uniformity_lambda` is usually 0 for the MSE method — included for
    ablation. `cka` mode retained for baseline comparison.
    """
    mode: str = "mse_contrastive"       # "mse_contrastive" or "cka"
    attract_lambda: float = 2.0         # weight on near-pair MSE (target 1)
    repel_weight: float = 5.0           # weight on far-pair MSE (target 0)
    uniformity_lambda: float = 0.0      # uniformity regularizer weight (end value)
    uniformity_anneal_epochs: int = 25  # epochs to ramp uniformity from 0 to end
    uniformity_t: float = 2.0           # temperature in logsumexp(-t * d^2)
    # Which pairs the uniformity term acts on.
    #   "all"     — every off-diagonal pair. Asks nothing about environments,
    #               so it is the only spread term still available when the
    #               cross-environment pairs are withheld. Also the reason it
    #               fights `attract`: logsumexp is dominated by the closest
    #               pairs, which are the near pairs.
    #   "nonnear" — drops the near pairs. Cheap and effective, but "not near"
    #               includes every cross-environment pair, so this quietly
    #               restores the supervision `exclude_cross_env_pairs` removed.
    #               Report it as a loophole, not as a result under the flag.
    uniformity_scope: str = "all"       # "all" | "nonnear"
    centered: bool = True               # centered CKA (only used if mode="cka")

    # VICReg-style spread. Both are batch statistics rather than pair terms, so
    # they cannot concentrate on the closest pairs the way uniformity does.
    var_lambda: float = 0.0             # hinge on per-coordinate std
    cov_lambda: float = 0.0             # off-diagonal covariance penalty
    var_gamma: float = 1.0              # std target, in units of 1/sqrt(out_dim)
    rate_lambda: float = 0.0            # MCR^2 log-det coding rate
    rate_eps: float = 0.5
    # Codes from earlier steps that the rate term also sees, as a FIFO of up
    # to this many detached rows. 0 is off. With single_env_batch a step holds
    # one env, so without this the rate term can only spread codes within that
    # env (participation ratio 8-9 against mixed batches' 429, probe doc
    # §10.21). The queue delivers the same second-moment statistic across
    # time. It holds no labelled pair; gradient flows only through the current
    # batch.
    rate_queue: int = 0
    # DIAGNOSTIC. Store the queue's point indices and re-encode them with the
    # current weights each step (no gradient), so the queue is never stale.
    # This replays past inputs, which a one-env-at-a-time learner storing codes
    # would not have; it measures how much staleness costs the plain queue.
    rate_queue_fresh: bool = False
    # Rows of each step's batch pushed into the queue, chosen at random; 0
    # pushes all of them. With one env per step a full push fills a 40k queue
    # from only 16 envs; pushing 340 rows spreads the same 40k over all 118,
    # which is the per-env makeup of a mixed batch.
    rate_queue_push: int = 0
    # Weight each queued row by exp(-age / tau), age in optimizer steps, so a
    # long queue can cover many envs while old codes count less (w67-w69: any
    # queue reaching back an epoch failed). The weighted covariance is
    # normalised by the total weight W, and the term is scaled by
    # W / batch_size, which gives each current row a batch_size mixed batch's
    # per-row push. With no decay that is exactly w66's manual rescale, so
    # rate_lambda stays at the mixed-batch value. 0 is off.
    rate_queue_tau: float = 0.0
    # Density floor for relu outputs: penalise codes with fewer than
    # `density_k` effective active units, k_eff = ||z||_1^2 for unit-norm z.
    # The repel term (far cos -> 0) and the raw-gram rate term both reward
    # disjoint support, which drove w64_relu_out to ~5 of 1024 units active.
    density_lambda: float = 0.0
    density_k: float = 0.0

    # Distance-graded pair target: target = exp(-d^2 / (2 sigma^2)) instead of
    # the binary 1-on-near / 0-on-far. 0 keeps the binary targets.
    #
    # OUT OF SCOPE for the §4 campaign, by instruction, and left here only so
    # the runs already in the log can be reproduced. Handing the network the
    # whole desired similarity matrix is what `mode="cka"` does -- that fits a
    # kernel by centered alignment and this fits one by MSE, but both replace
    # the contrastive near/far split with a target kernel, and the brief
    # excludes that family. It worked (r_min 13/11 against a binary baseline of
    # 6/3, see docs/EXPERIMENTS_UNIQUE_RADIUS.md §4.4) which is exactly why the
    # exclusion has to be written down next to the knob rather than only in the
    # log.
    graded_sigma: float = 0.0
    # The same, with the target taken from a named kernel instead of a Gaussian:
    # "threshold:r=7.5,theta=0.64" is the thresholded ideal code E4's expected similarity
    # (threshold_kernel.KernelTable), "gauss:r=.." the plain Gaussian. Distances are wrapped
    # on the 1716 torus. Like graded_sigma it hands the network a target kernel, so it is the
    # upper-bound arm of the learn-E4 line, never its claim (docs/EXPERIMENTS_LEARN_E4.md).
    graded_kernel: str = ""

    # LOOPHOLE, label it as one. Repel pairs whose *input* grid codes are
    # dissimilar, regardless of environment. Env-blind and available to an agent
    # that only ever sees observations — but the smoothed code decorrelates
    # within ~5 cells, so "input-dissimilar" is very nearly "far apart
    # anywhere", and that puts the cross-environment repulsion back in.
    input_far_tau: float = -1.0         # <0 → off

    # Withhold cross-environment pairs from the repel term. There is no
    # dedicated cross-env term: any pair that is not "near" is repelled, so in
    # a mixed batch every cross-env pair is pushed toward cosine 0. Setting
    # this reproduces what `single_env_batch=True` does to the *loss* while
    # still drawing each gradient step from many environments — the two are
    # confounded otherwise, and this is what separates them.
    exclude_cross_env_pairs: bool = False


@dataclass
class PatchConfig:
    """Spatial-patch setup for training."""
    # Fixed-size patches: sample `nenv` patches of `npos × npos`.
    nenv: int = 25
    npos: int = 100
    # Alternative: explicit list of patch sizes (overrides nenv & npos).
    npos_list: list[int] | None = None

    # Where the patches sit. "random" is uniform rejection sampling and is what
    # everything through §4 used; "stratified" is a jittered lattice, one patch
    # per cell of a coarse grid. Only expected to matter at low coverage, where
    # the holes rejection sampling leaves are large (§5.4 step 3).
    patch_placement: str = "random"

    # Confine the patches to the ``[0, patch_arena)^2`` corner of the scaffold;
    # 0 places them over the whole ``full_Npos x full_Npos`` arena. The codes
    # are unchanged (a patch at (y0, x0) is the same patch either way) -- only
    # where the training set is allowed to sit moves. It exists to ask how an
    # encoder that never saw a position outside one corner behaves outside it:
    # 500 holds a hundred 50-cell patches as an exact 10x10 tiling under
    # ``stratified`` placement, 250k points against production's 295k, so the
    # comparison is contiguous-versus-scattered at a matched budget.
    patch_arena: int = 0

    # OUT OF BRIEF -- DIAGNOSTIC ONLY, NEVER PART OF A HEADLINE (§5.6k).
    #
    # Fraction of batch_size in extra positions drawn uniformly from the *whole
    # arena* each step, fed to the spread terms only -- never to attract, repel
    # or any pair term. It exists to size one number: §5.6j measured 95.5% of
    # the aliases that set r_min living in arena the loss never evaluates, and
    # this is what those aliases would cost if the loss could see them.
    #
    # It plainly violates the coverage constraint: at frac > 0 the encoder is
    # evaluated everywhere, so the run is not a 10%-coverage run. Report it as
    # a bound on the mechanism, never as an encoder that met the brief.
    spread_arena_frac: float = 0.0

    # Radius defining "near" within each env:
    #   - If `per_env_radius_frac > 0`: radius = frac * env_size (per env).
    #   - Else: `local_radius` is used (fixed across envs). 0 → full same-env.
    per_env_radius_frac: float = 0.1
    local_radius: float = 10.0

    # Batching:
    #   - single_env_batch=True: each batch is from one env only.
    #   - single_env_batch=False: mixed batches from all envs.
    single_env_batch: bool = True


@dataclass
class NavEvalConfig:
    """Navigation-eval settings (run on val envs placed outside training patches)."""
    env_size: int = 20
    n_train_envs: int = 5
    n_val_envs: int = 5
    num_hopfields: int = 20
    n_starts_per_env: int = 100
    max_steps_mult: int = 3
    scale: float = 1.0
    normalize: bool = True
    platform_radius: float = 1.0
    recompute_interval: int = 1
    hopfield_alpha: float = 0.8


@dataclass
class UniqueRadiusConfig:
    """Unique-coding-radius eval (encoder_training.eval_unique_radius).

    Scored on the full Npos x Npos arena rather than on patches, so unlike the
    nav eval it says how far a position stays identifiable *globally*. Costs
    roughly 15 s at lambdas (11,12,13), which is why ``every`` defaults to a
    multiple of the nav eval rather than every epoch.
    """
    enabled: bool = True
    every: int = 100                    # epochs between evals (0 = off)
    n_refs: int = 20
    border: int = 100                   # keep refs this far from any edge
    seed: int = 0                       # shared across runs: paired comparison
    batch_size: int = 16384


@dataclass
class TrainConfig:
    """Full training configuration."""
    model: EncoderModelConfig = field(default_factory=EncoderModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    patches: PatchConfig = field(default_factory=PatchConfig)
    nav_eval: NavEvalConfig = field(default_factory=NavEvalConfig)
    unique_radius: UniqueRadiusConfig = field(
        default_factory=UniqueRadiusConfig)

    fwhm_ratio: float = 0.25            # Gaussian smoothing of grid codes

    # Training
    lr: float = 2.48e-4
    weight_decay: float = 1e-4
    epochs: int = 600
    batch_size: int = 4096
    seed: int = 42
    device: str = "cuda"
    grad_clip: float = 1.0

    # Gain annealing (linear over ALL epochs)
    gain_start: float = 1.0
    gain_end: float = 5.0

    # Input perturbation (ablation): randomly permute grid codes across positions
    shuffle_inputs: bool = False

    # Build each patch's codes directly instead of slicing the full codebook.
    # Same values (tests/test_lazy_patch_codes.py) at ~1 GB instead of ~20 GB of
    # host memory, which is what lets several runs share a node. Only possible
    # when the Hopfield nav eval is off, since that eval needs the full grid.
    # The two builders group the Gaussian factors differently, so the codes
    # agree to float32 rounding rather than bit-for-bit: within a wave every run
    # takes the same path, but a seed-for-seed replay of an older run needs this
    # off.
    lazy_codes: bool = False

    # Checkpointing
    save_dir: str = str(encoders_dir())
    run_name: str = ""                  # empty → auto timestamp
    eval_every: int = 50                # epochs between nav evals (0 = off)
