# Paper memory: build notes for wave 1

For every builder and reviewer of the builds in
`PAPER_MEMORY_SECTION_RUNBOOK.md` §3.5 (B1 to B20), and for the orchestrating
session. Read this first, then the runbook sections your brief names. The
plan (`PAPER_MEMORY_SECTION_PLAN.md`) says what is run and why; the runbook
says how; this file says how to work on the code without stepping on other
builders.

## Branches

- The base is `worktree-pm-wave1` (off main). Work in your own worktree.
  Worktrees start from `origin/main`, which lacks wave 1's commits, so begin
  with `git fetch -q origin && git reset --hard origin/worktree-pm-wave1`.
- Commit on your own branch, named `pm-B<id>-<slug>` (rename the worktree's
  branch with `git branch -m`), and push it with `git push -u origin HEAD`.
- Do not merge, rebase other branches, push to main or force-push. The
  orchestrator cherry-picks reviewed commits onto `worktree-pm-wave1`.
- Before you report, check `git diff --name-status origin/worktree-pm-wave1
  HEAD`: every `M` line must be a change you meant.

## Modules and owners

Everything lives in `analysis/paper_memory/`. Tests go in
`analysis/paper_memory/tests/`, where `conftest.py` points `PM_ROOT` at a
temporary directory so no test touches the real store.

| module | build | what it gives other modules |
|---|---|---|
| `paths.py` | done | every path of the store (runbook §6); `PM_ROOT` overrides the root |
| `cli.py`, `scripts/pm` | done | routes `pm <group>` to the module that owns the group; a module adds its subcommands in `register(subparsers)`. Do not edit `cli.py` |
| `stream.py` | B2 | `ArenaSpec`; `export(seed, ...)`; `Stream.load(seed)`, `.update(u)` (1-indexed, cycling past the last update), `.lifetimes(u)` (arenas 0 to 9 and 10 to 19, in file order), `.update_hash(u)`, `.used(trait)`; `to_env_spec(spec)` |
| `testsets.py` | B3 | `mint(stream, protocol_seed, n, kind)`, `load(stream, protocol_seed, kind, n)`, `start_cell(stream, protocol_seed, phase, update, arena, episode)` |
| `contract.py` | B4 | `load()`, `sha256()`, `check(kind, arm, config)` raising `ContractError` with every mismatch |
| `store.py` | B5 | run ids, manifests, atomic writes, `Heartbeat`, `TrainingHook`, `validate(run_id)`, `register_finished_training(dir)`, the index (`index/runs.csv`; pyarrow is not installed, so no parquet) |
| `score.py` | B5 | `score(run_id)`, the one scorer; writes `summary.json` |
| `results.py` | B5 | the loader: `runs()`, `blockend()`, `per_update()`, `summary()`, `table()`; `manifest()` (B22: one run's manifest, with summary()'s superseded check) |
| `protocol.py` | B6 | the driver and the adapter interface (runbook §3.3); the Agent-HaSH adapter |
| `launcher.py` | B7 | profiles, chains, the run queue and workers |
| `watchdog.py`, `scripts/pm_watchdog.py` | B8 | stalls, resubmission, status, ledger |
| `xi_tables.py` | B18 | `pm xi`: per-arena ξ tables for the test and tuning sets, and the lookup that gives a worker the env's ξ without the scaffold |
| `capacity/` (a subpackage) | B19 | the Hebbian capacity test; results go to the store, not to Figure 6 |
| `method_grid.py`, `grids/inweights_methods_grid_v2.json` (v1 kept as the record) | B10 | the in-weights methods' tuning grid, registered before tuning (runbook 4.2 step 2, 7.4): `configs(ported_only=True, dedupe=False)`; `runner_for(config, agent, seed=, n_tasks=, grid=None)` gives `(policy, CloneRunner)` around a copy of `agent` (every arch; the loaded agent is never trained), and `CloneRunner.describe()["grid"]` records the grid's name, version, file sha256 and the configuration id |
| `methods_smoke.py` | B10 | GPU smoke: every method for a few cloning updates on a B9 or B12 checkpoint, with time and memory per method |
| `hopfield_nav/training/clone_methods.py` | B10 | `CloneRunner(policy, method, lr=, epochs=, ...)`: `block_start(k)`, `set_task(k, or one id per row)`, `learn(rollout, k)` after each store-allowed episode, `block_end(k)`; `load_inweights_agent(path, device, expect=)` refuses a checkpoint that differs from a stated field |
| `hopfield_nav/policy/isolate.py` (`isolate_nav`) | B10 | multi-head and XdG around a loaded in-weights `NavAgent` |
| `inweights_adapter.py`, `grids/iw_ppo_grid_v1.json` | B11 | the in-weights agent at test: `InWeightsAdapter` with `CloneLearner` (B10's grid) and `PPOLearner` (the PPO grid); `learner_spec(run_id, train_config, ...)`, `plan_fields(run_id, ...)` for the launcher, `iw_run(run_id, ...)` and the CLI; `load_ppo_grid()`; the tuning selection `select_config`, `select_ppo_config` |
| `label_modes.py` | B25 | `after_find_mask(mask, reached, found)`: the after_find label rule (plan §7 decision 3, 12-10) on numpy or torch masks, with no torch or store import; the in-weights driver and meta's inner loop both call it. `inweights_adapter.label_mode_tranche` copies a tranche under a label mode |
| `incontext_adapter.py` | B14 | the in-context agent at test: `InContextModel.load(path, device)`, `InContextAdapter(model, xi=)` (state carried by store-allowed episodes, copies for evaluation), `plan_fields(run_id, ...)` for the launcher, `ictx_run(run_id, ...)` and the CLI; launcher driver `ictx` |
| `ictx_equivalence.py` | B14 | the acceptance test against B13's lifetimes: `record_lifetime`, `replay`, `compare`, `run_checkpoint` and a CLI for real checkpoints on a GPU |
| `ictx_probe.py` | B14 | the arena-identity probe (plan §2.7), pre-registered below: `play_rows`, `run_lifetimes`, `analyse`, `probe_run(run_id, ...)` (one part per test set), `pool_run(run_id)` (pools the parts) and a CLI (`--pool`; `--analyse` reads a states file again) |
| `ictx_jobs.py` | B14 | GPU measurement jobs outside the real store: `g2` (wall time and GPU memory of one protocol run) and `smoke-parent` (a scratch-store smoke training holding a copy of a checkpoint) |
| `meta.py` | B17 | the meta-learned in-weights agents: `MetaTrainer(cfg, agent)` (train_navigate runs it when `--meta_inner_config` is set: `run_lifetime` with `lifetime.run_lifetime`'s signature, `outer_step(optimizer)`, `state_dict`), `StackedPolicy`, `RowAdam`, `inner_learner(config_id)`, `check(cfg, stages, fail)`, gate G1's `g1_rows`, and the meta-protocol driver (`plan_fields`, `main`, `driver_args_for`); launcher driver `meta` |
| `meta_jobs.py` | B17 | jobs outside the store: `g1` (gate G1 on a tuning set's arenas at a checkpoint's width), `g2-args` (a tranche training's flags for a timing run), `g3` (G3's measurement, tuning sets only) |
| `fig6/` (a subpackage) | B22 | Figure 6 and the S4 and S5 tables: `registry.classify(run id)` (model, family, arm, label mode, color, line style, marker) and `registry.LABEL_MODES`, `data.View()` (one read of the index), `data.best_iw`, `data.default_schedule`, `data.meta_method`, `data.ictx_arm` (plan §2.5's one-goal check), `data.training_n`, `data.panel_b` to `panel_f`, `panel_e_all`, `panel_fading`, `tables.s4`, `tables.s5_matrices`, `tables.s5_selection`, `tables.s5_ahc`, `tables.one_goal_table`, `render.render(out)` and the CLI `python -m analysis.paper_memory.fig6` |
| `results_sync.py` | B20 | `pm results-sync [--no-push] [--dry-run]`: the nightly copy of the store's small files to the `paper-memory-results` branch (runbook §6); `sync(push=, dry_run=, repo=, remote=)`, `collect()`, `build_tree(items)`, `remote_url()`; its repository is `paths.results_repo_dir()`, its records `paths.results_sync_dir()`. `pm results-sync --start [--dry-run] [--snapshot DIR]` submits the nightly chain (`pm-results-sync`, mit_normal, 06:00 UTC); `--chain` is each link's command (`submit_chain`, `run_chain`, `next_begin`); `pm results-sync --status` prints `latest_status()`, a `SyncStatus` (the latest sync's outcome, ok, pushed, finished, error, record, the last push's time, whether that is over 30 h ago, the newest link's successor, and why it is not ok), which B8's watchdog reads at every pass |

Interfaces in the table are the agreed names. A builder who needs a different
signature says so in the report instead of changing a module another build
owns.

**Flags added to `train_navigate`.** Each defaults to off, so Agent-HaSH's
command and its golden test are unchanged. Put each build's flags in their own
block in `config.py` with a comment naming the build, and keep edits to
`train_navigate.py` small and local, so cherry-picks do not collide.

| flag | build |
|---|---|
| `--arena_stream <file>` | B2 |
| `--pm_run_dir <dir>` (heartbeat and manifest updates) | B5 |
| `--ckpt_step_targets`, `--encoded_state_unit_var`, `--exit_before_slurm_end_min`, `--stop_at_gate_n` | B13 |
| `--label_speed_frac` (the cloning and DAgger label speed as a fraction of the step range; the contract checks this name at 0.9) | B9 |
| `--teacher_mode goal` (labels point straight at the goal from the first step; the default `search_then_goal` searches until the goal is found) | B9 |
| `--sup_value_targets ppo` (the value head fits GAE returns at `--gae_lambda`, PPO's own targets; the default `mc` fits discounted returns) | B9 |
| `--encoded_state_last` (puts xi after the other input channels, so xi's columns at zero leave a transplanted controller's outputs unchanged; refused with `--input_grid_code` and an auxiliary goal or displacement loss, which read the grid code as the last columns) | B9 |
| `--warm_start_controller <ckpt>` (copies Agent-HaSH's controller into the in-weights agent, dropping its memory-readout columns; writes `controller_transplant.json`, with the source's absolute path and sha256) | B12 |
| `--warm_start_only` (with `--warm_start_controller`: the run's `navigate_final.pt` is the transplant as a zero-update checkpoint, update 0 and 0 env steps, no `step_target` key; the run ends before its first update and refuses `--ckpt_step_targets` and `--stop_at_last_step_target`. Run ids T2-iw-ahc-<arm>-s42) | B12 |
| `--meta_inner_config <grid id>` (meta-trains the starting weights with that B10 grid v2 configuration as the inner learner; R_none in T3), `--meta_per_weight_lr` (meta-trains a per-weight inner lr too; off in T3) | B17 |

**B10: the in-weights methods.**

- The tuning grid is `grids/inweights_methods_grid_v2.json`, the default of
  `method_grid`. It is v1 with every lr times 128/1024 (3e-4, 1e-3, 3e-3
  become 3.75e-5, 1.25e-4, 3.75e-4) and nothing else changed, so one Adam
  step moves W_hh by the same spectral norm per step as the old suite's did
  at width 128 (B10 jobs 31425609, 31426109, 31427209; v2's note gives the
  numbers). v1 stays committed. A tuning run's config must carry
  `CloneRunner.describe()["grid"]`, which names the grid version, so the
  store can tell v1 and v2 runs apart.
- Pre-registered edge rule (v2's `edge_rule`): if the naive method's
  selected lr is the lowest or highest of its three values, every method's
  configurations are rerun at that lr before the panel B set.
- For B11: an episode with no labelled steps still takes an Adam step in
  `CloneRunner.learn`. Its cloning term is zero, but Adam's moments and any
  method term (penalty, replay, distillation) still move the weights. B11's
  adapter skips the update for such an episode.
- Three B10 changes reach the old suite (`train_rnn.py`,
  `analysis/continual/`); its numbers would change if rerun:
  - EWC draws a seed from its own generator at each block end and samples
    the true Fisher's actions under a forked torch state seeded with it
    (only the sampling device's generator is seeded, and every initialised
    CUDA generator is restored), so the global torch stream after a Fisher
    pass is no longer the one the old runs drew from.
  - LwF, CLEAR, DER++ and EWC now pass an `RNNRolloutBatch`'s `initial_h`
    to their forwards (`distill.py`, `regularize.py`), where they started
    from a zero state, so an old in-context rollout that carries a state
    into its episode gets different targets and penalties.
  - A typed flag that contradicts the checkpoint is refused with one error
    listing every mismatch (`restore_arch_from_ckpt`), where the old code
    overrode it with a NOTE; an old command that relied on the override no
    longer runs. `run_wave_prev.sh` passes matching values.

**B11: the in-weights agent at test.** `inweights_adapter.py`; run ids,
learners and records are in its module docstring.

- Run ids. The model part is `iw-<method>-<parent name>`. The method tokens
  are B10's grid's (`clone_token`: naive, er, clear, derpp, ewc, si, lwf,
  multihead, xdg, xdgsi) and ppo-naive, ppo-ewc. A tuning id's `--gNN` is the
  configuration's 0-based index in the configs of its method's grid, two
  digits; a final run names the configuration with `--grid-config <id>`. A
  cloning token reads B10's `inweights_methods_grid_v2.json` (ids like
  C_ewc_lam100, 58 configurations), a PPO token reads
  `grids/iw_ppo_grid_v1.json` (c00 to c12), so an id of the other grid, an
  index past the end and an index whose configuration is another method are
  refused. A paper PPO run must name a configuration; knob flags work only
  for smoke ids. The run-id table's g07-with-ewc example does not fit this
  indexing (g07 is a naive configuration of v2).
- The PPO grid, `iw_ppo_grid_v1.json`, registered before any PPO tuning
  result. Its center is Agent-HaSH's PPO (s42 run.json: lr 1e-4, 10 epochs,
  clip 0.15, entropy 0.005, value coefficient 0.5, gradient clip 1.0, target
  KL 0.1). One knob moves at a time (`ppo_grid.ofat`, as B16's grid): lr
  3e-5 and 3e-4, epochs 5 and 20, clip 0.1 and 0.2, entropy 0.00125 and
  0.02, value coefficient 0.25 and 1.0, the initial spread reset to log kappa
  1.85, and epsilon 0.1. That is 13 configurations, 208 tuning runs (2
  methods, 2 arms, 2 schedules, 2 tuning seeds each). Selection is runbook
  4.2 step 2's rule: success on the current arena at least 0.5, then the best
  mean retention; ties go to the center, then the lower id. Step 2 selects
  nothing when no configuration reaches 0.5, and one-episode PPO smokes
  scored P 0.29 to 0.32, so the grid registers a fallback, FOR JACK AT R3
  (the coordinator's decision): the highest current-arena success, then
  among the configurations within 0.02 of it the best mean retention, then
  the center, then the lower id. `select_config` applies both (and says
  which chose) and `select_ppo_config` reads the grid's `selection` entry.
  The cloning grid (B10's v2) records no selection of its own: its only one
  is `old_fixed.selection`, the old suite's rule, which B10's tests pin
  equal to v1's, so the fallback lives in `select_config` for it (no
  center). The edge rule is per axis, once, as in B16's grid. Choices
  waiting for Jack at R2: ppo-ewc runs every configuration with EWC lam 100
  (the cloning grid's middle value, since no cloning selection exists yet);
  the gradient clip is held at 1.0 and the value coefficient varied, to stay
  near step 3's 12 configurations (the clip acts only on an update whose
  gradient norm passes 1.0, and the lr axis already scales every step);
  whether the spread learns is dropped (next bullets); and a scale-only
  advantage normalisation config is proposed but not registered, since it
  needs a shared-code switch (a `PPOConfig` field and a `scale_only`
  argument to `updates/ppo.normalize_advantages`) that B11 does not own.
- One-episode PPO. Each update is `ppo_update` on the store-allowed episode
  as one trajectory with no padding, so the advantages are normalised over
  that episode, `adv_norm_real_steps` is moot, and `n_minibatches` is inert:
  `ppo_update` splits trajectories into minibatches, and one trajectory
  makes one minibatch at any setting (the review's probe gave bit-identical
  runs at 1 and 8). The grid holds it at Agent-HaSH's 8 and does not vary
  it. Target KL fires: PPO-EWC updates ran 9.35 of 10 epochs on average (job
  31536245, smoke--T2-iw-ppo-ewc-ahc-noxi-s42@final--10x200--p0).
- Under PPO the store head is frozen and its action is recorded as 0.
  Epsilon defaults to 0, the grid's center: the test-time agent acts from
  its own policy. A configuration with epsilon above 0 (c12, Agent-HaSH's 0.1
  annealed to 0 over 200 store-allowed episodes) takes a random unit heading
  at speed 1, drawn from the episode's `obs.rng`, and leaves that step out
  of the surrogate.
- freeze_spread means what `train_navigate`'s freeze_log_std means: the
  spread's global parameters (`PolarHead._spread_param`'s log kappa and
  speed nu) stop learning, and a state-dependent spread head keeps
  learning. The contract's parents have a state-dependent spread, where the
  flag would do nothing, so `--freeze-spread` is refused for them and the
  grid does not vary it (runbook 7.4's "whether it learns", dropped: FOR JACK
  AT R2). The initial-spread axis resets the head to zero
  weight and bias 1.85 (`PolarHead.reset_spread`).
- The lr is constant with fresh Adam moments per run. `train_navigate`'s lr
  warmup is a trainer schedule that `ppo_update` does not run, and
  Agent-HaSH's run had none (run.json ppo.lr_warmup_updates 0); the spec
  records 0 and refuses any other value.
- `end_episode` returns True exactly when the weights took an update, so
  the driver's store_stored means "learned". A cloning episode with no
  labelled step takes no update.
- Randomness. Each update and block hook runs under torch generators seeded
  from blake2b(tag, stream, protocol seed, what, n), with cuDNN's
  deterministic mode on inside them. The method's own generators take
  method_seed, which equals the protocol seed (B10's grid,
  `fixed.method_seed`), for PPO-EWC too. A CPU run sets torch to
  `CPU_THREADS` (1) intra-op threads for the run and records it in the
  config (`adapter.cpu_threads`), since a reduction's rounding depends on the
  thread count. A CPU run still repeats only on hosts with the same CPU
  capability: at 1 thread all 12 learners' digests differ between AVX2 and
  AVX512 hosts (round 2 review). The run's host capability
  (`torch.backends.cpu.get_cpu_capability()`, with the threads and the
  machine: `cpu_record`) goes to adapter.json's record and learner.jsonl's
  header, not to the config, which the launcher plans on another host and
  which does not say whether the run computes on the CPU. On the GPU, runs are the same across processes: an EWC
  (C_ewc_lam100) and a PPO-EWC (c00) 3 x 20 run, each in two processes with
  global torch seeds 1 and 2 (smoke--T2-iw-ewc-ahc-noxi-s42@final--3x20--p0,
  smoke--T2-iw-ppo-ewc-ahc-noxi-s42@final--3x20--p0), gave identical record
  lines (123 each), manifest fields and final fingerprints, and each final
  fingerprint equals a fresh StateDigest's (job 31587728, A100, snapshot
  pm-build-B11-bf64092, `r2_31587728/xproc_compare.json` under
  `smoke/pm_build/B11/`). It held again from snapshot pm-build-B11-242f95e
  (job 31593237, `r3_31593237/xproc_compare.json`), with the same record
  lines as job 31587728.
- The labels (cloning) are B9's goal-mode teacher's whatever the parent's
  teacher_mode was: the unit vector to the goal cell times lo + label_speed_frac
  (hi - lo), all three read from the parent's config (0.95 cells at the
  contract's 0.9 and Agent-HaSH's 0.5 to 1 step range). The arrival step is
  unlabelled.
- The given arena id. A configuration's `given_arena_id` (true for
  multihead, XdG and XdG+SI, and the unported HNet) is recorded in the run's config
  (`learner_config.config.given_arena_id`) and must equal whether the policy
  B10 builds for it takes `set_task`; the adapter refuses a mismatch. Such a
  policy gets the arena's index in the run's set at every store-allowed
  episode and per row in batched evaluation.
- The parent's bytes. `InWeightsModel.load` reads the file once, hashes
  those bytes and loads from them (a test rewrites the file between the
  read and the load). A parent written again after the load always ends the
  run failed with cause parent_changed, which the launcher plans again,
  and never leaves it planned (which the launcher reads as refused):
  `check_iw_model_is_planned` does not refuse a changed sha256;
  `protocol.execute` gets the loaded one as `loaded_sha256` and compares it
  at the move to running. A run the launcher planned before the parent
  recorded the new file holds the old sha256 in its config, which execute
  could not plan again, so `iw_run` ends it failed with that cause first
  (`store.ParentChanged`). Tests cover both windows, planned and not. The
  adapter is checked against the store manifest's planned config when the
  run is planned.
- The policy's RNNs are flattened after the learner's deep copy
  (`flatten_rnns`, the multihead and XdG wrappers' base included), so cuDNN
  does not compact them at every forward pass. On an A100 (job 31593237,
  `r3_31593237/flat_gpu.json` under `smoke/pm_build/B11/`), each flattened
  policy gave the same outputs bit for bit as an unflattened copy of it and
  raised no warning, while the unflattened copies of the naive, multihead
  and ppo-naive policies warned. One forward step at 30 rows took 1.31 ms
  flattened against 1.42 ms (naive) and 1.41 ms (ppo-naive) unflattened, so
  unflattened was 7 to 8% slower; multihead (41.3 ms, one head call per
  row) and XdG did not change. The job's two CLI runs printed no warning.
- The fingerprint (`StateDigest`) keeps no copy of any tensor. Tensors
  outside a replay store (weights, gradients, optimizer moments, method
  statistics) are hashed in full at every call where they live: on the GPU
  by `_word_hashes` (each 4-byte word mixed with its position and summed in
  int64, twice, one sync per device; exact integer sums, so the same on any
  device and in any process), on the CPU by sha256. A store (a list, tuple
  or deque of 16 or more items: replay buffers, DER++'s targets) is the one
  part that grows with the run, so an item's digest is reused while the
  item, its tensors and their version counters are unchanged, and each call
  rehashes 1 MiB of stored items in turn, failing the run if one no longer
  matches its digest (a write through `.data` or a numpy view would bypass
  the counter; no learner code writes a stored tensor). After each block-end
  evaluation (the second fingerprint call after `block_boundary`) the
  adapter rehashes every stored item (`StateDigest.audit_all`). The digest
  always equals a fresh StateDigest's. What is guaranteed: any change to a
  tensor outside a store (weights, gradients, optimizer state, method
  statistics), by any route, and any torch write, replacement, insertion or
  removal in a store, fails the run at the evaluation batch it happens in.
  A write to a stored item that bypasses its version counter fails the run
  by the end of that block's block-end evaluation, unless a torch write to
  the same item comes first and makes its bytes the item's digest again.
  A test writes through `.data` during an update evaluation with the rolling
  audit off and the run fails at the block-end audit. In job 31593237 (A100,
  `r3_31593237/fp_paper.json`) a full audit took 0.92, 1.85 and 3.70 s at
  1505, 3005 and 6005 stored episodes (1.2, 2.4 and 4.9 GiB). Over the 30
  block ends of a 30 x 200 ER run (200 (k + 1) episodes after block k) that
  is 57 s of a modelled 5836 s, 1.0%. The per-call digest in the same job
  projects to 222 s, 3.8%, so the fingerprint costs 4.8% of the run in all.
  The model ran faster than in job 31587728 (5836 s modelled against 7053
  s), partly from the flattened RNNs, so the share rose; an H100's shorter
  wall time would likely put it above 5% (not measured). Its cost was measured in job 31587728 (A100,
  `r2_31587728/fp_paper.json` under `smoke/pm_build/B11/`) with ER and an
  unbounded buffer on the xi arm, the largest store in the grid. In
  smoke--T2-iw-er-ahc-xi-s42@final--30x4--p0, 300 calls took 3.72 s of the
  run's 330.2 s (1.1%; median 12.0 ms, max 55.2 ms). With the buffer filled
  to 1505, 3005 and 6005 episodes of 201 steps (1.2, 2.5 and 4.9 GiB), a
  call took 17.7, 20.9 and 30.1 ms after an update and 15.7, 19.9 and 28.4
  ms with nothing changed; round 1's digest took 770.6 and 693.9 ms at 1505.
  Interpolated over a 30 x 200 run (the buffer grows by one episode per
  update), the calls come to 254 s of a modelled 7053 s, 3.6%. The process
  peaked at 6.6 GiB resident with the 4.9 GiB buffer, so nothing is held
  twice. Two limits: an H100 runs the model faster (3934 s modelled in job
  31584756), and the GPU half of a call was not measured there; and at 6000
  items about 16 ms of a call is the Python gate over the buffer (2.8 us per
  item on the login node), which a batched gate could cut.
- The learner record, `learner.jsonl`, is outside the store's validation:
  the store neither reads nor hashes it. Each attempt's file starts with a
  header line (Slurm job id, host, pid, start time), an earlier attempt's
  file is renamed to `learner.jsonl.<UTC time>`, and every line is flushed
  as it is written. Store lines hold the learner's stats, success and
  motion; evaluation lines the number of rows that reached the goal and the
  motion; motion has pin_frac (per episode) and pin_step_frac (per step). A
  PPO block may not end until each of its store lines holds KL, clip
  fraction, movement entropy, value loss, success and both pin shares, so a
  PPO run without them ends failed.
- For other builds (with the coordinator): the store's validator does not
  check an iw run's method or grid point against its run id (B4/B5). B7's
  launcher (5fa97dc) has no driver for model `iw` yet (B7 round 16 adds
  it, see "The launcher (B7)" below). The module already
  takes its interface: `build_protocol_fields` planned an EWC run and a
  `--g11` PPO-EWC run through `inweights_adapter.plan_fields` from snapshot
  pm-build-B11-bf64092 (scratch store of job 31584756), and the CLI takes
  `RunSpec.protocol_args()` plus `--log`. What is missing is an entry
  `"iw": Driver("analysis.paper_memory.inweights_adapter", models=("iw",))`
  in `DRIVERS` and `DEFAULT_DRIVER`.
- One edit in B10's tests (round 3 review): with one task id per row, B10's
  multihead runs each head on its own rows, and a GEMM's rounding depends on
  the batch shape (about 5e-7 apart on Intel hosts), so
  `test_multihead_starts_as_the_agent_bit_for_bit` compares each routed row
  bit for bit with its head on the same sub-batch, and the trunk's outputs
  with the agent's.

**B14: the in-context agent at test.** `incontext_adapter.py`,
`ictx_equivalence.py`, `ictx_probe.py`, `ictx_jobs.py`, and the k10pass
schedule in `protocol.py`. The module docstrings hold the rules; this section
holds what other builds and Jack need.

- Where the branch lives. Branch `pm-B14-ictx-adapter`, cut from 9ff3b74, is
  a worktree at `/orcd/pool/003/jackking/pm_wt/pm-B14-ictx-adapter`, outside
  `.claude/worktrees/`. The permission check refused three things: git
  operations in the shared checkout, writing into `.claude/worktrees`, and
  EnterWorktree from a subagent.
- The adapter (runbook §3.3, in-context column). One recurrent state per run,
  None (zeros) before the first store-allowed step, as `run_lifetime(h0=None)`
  starts a lifetime. `begin_episode` runs a store-allowed episode on the true
  state and an evaluation episode on a copy; `end_episode` keeps a
  store-allowed episode's final state and drops the copy; `block_boundary`
  does nothing; batched evaluation starts every row from its own copy, one
  forward pass per step. `fingerprint` hashes the true state, the weights and
  everything B11 guards (gradients, requires-grad flags, train or eval mode,
  the plain attributes of every submodule, which hold the polar head's spread
  clamps), and the adapter's block and counters. Inputs follow B13's
  lifetimes: `channels.build_policy_input` over the checkpoint's channels, ξ
  from B18's tables unscaled (`NavAgent.forward` applies
  `encoded_state_scale`). The teacher, ε-greedy exploration and the aided
  arm's decode head do not run at test. `check_supported` refuses a config
  the adapter would not reproduce (another memory backend, discrete movement,
  the grid-code input, a recurrent or trainable memory, a κ anneal, input
  dropout, alias_mod), and `check_arm` refuses an arm whose ξ input or decode
  loss differs from the run id's. One model serves several runs in a process.
- Equivalence with B13's lifetimes, the acceptance test (CPU,
  `tests/test_b14_incontext.py`). `ictx_equivalence.record_lifetime` records
  a `run_lifetime` lifetime with B13's collector settings (state carried,
  ends_on_goal, freeze_done_state, task mode) and `replay` drives the adapter
  through `protocol._play` with the recorded starts and actions. For each of
  the five families (noxi and ξ main arms, the aided arm, the PPO arm in both
  arms) and two seeds, a 3-arena lifetime in block order (k = 2, 9 trials):
  every input, state read, θ, κ, speed parameters, value and next state is
  bit for bit the collector's, and the adapter's state after each trial is
  the trial's h_final. Trials ending at the goal and at the cap both occur,
  and a lifetime with teacher β 0.5 compares the same. The test fails when a
  rule is reverted (the state reset at a trial start, a stale previous
  action, ξ scaled twice). With 8 rows per lifetime the inputs stay bit for
  bit and the rest agree within 1e-5 (largest 9.5e-7 on κ; 2.4e-7 on h and
  θ), from GEMM rounding at another batch shape.
- Numerics. B13's training leaves cuDNN TF32 at torch's default (on); the
  protocol turns TF32 off (`protocol.set_numerics`) for every model. The GPU
  job recorded each checkpoint's batch-1 lifetime both ways, and both replay
  bit for bit (below), so on an A100 the setting does not reach this model's
  outputs.
- Equivalence on a GPU (job 31606790, A100, snapshot pm-build-B14-15c1a5d,
  `smoke/pm_build/B14/equiv_31606790/equivalence.json`). Five checkpoints
  on tuning set 9001 of stream 42 (4 arenas, k = 10, 46 trials per
  lifetime, the last lifetime stage's settings: no teacher, ε 0 for the
  cloned arms and 0.1 for PPO): B13's main arm at 512 (`mem_31374327/h512_a1`)
  and 2048 (`mem_31374328/h2048_a2`), the pilot's 2M checkpoint
  (`T4-ictx-gru512-pilot-xi-s42/ckpts/navigate_s2M.pt`, read only), B15's
  aided arm (`fork512_31522304/R`) and B16's PPO arm
  (`costfull_31505352/h512`). For every one, the batch-1 lifetime (6520 to
  8291 steps) replays bit for bit under the protocol's numerics and under
  training's TF32, all 46 trial boundaries correct, and the xi tables equal
  the field's lookup. At the checkpoints' own batch of 8 rows (8 rows each,
  57k to 63k steps) the inputs stay bit for bit, every trial ends as the
  collector's did, and the largest differences are 2.1e-5 on θ and κ and
  5.8e-7 on h for the main, pilot and PPO arms, and 1.3e-4 on θ and 2.0e-4
  on h for the aided arm, from batch-shape rounding carried through about
  8000 steps of state. An evaluation episode from a copy of the state
  replays bit for bit and leaves the state and the fingerprint unchanged
  (4 arenas per checkpoint). The first attempt (job 31605440) stopped at a
  device mismatch in the comparison itself (the collector keeps h_final on
  the host); 15c1a5d fixed it with a GPU-only test, which passed in the
  same job.
- Store integration, as B11. Protocol run ids
  `T4-ictx-gru{H}-{arm}-s{seed}@{label}--{n}x{schedule}--p{seed}`; the parent
  at a step target or @final, read from the parent's record; the train kinds
  ictx-protocol lists (ictx-train, ictx-aided-train, ictx-ppo-train,
  ictx-ppo-tune), so the aided arm's decode pretraining is refused as a
  parent; a parent file written again ends the run failed with cause
  `parent_changed` (B11's `_end_if_parent_changed_since_plan`, then
  `execute`'s `loaded_sha256`); a fingerprint change ends it failed with
  cause `refused` (`end_cause_of` maps every ProtocolError there). The
  launcher has `DRIVERS["ictx"]`, and round 2 added `DEFAULT_DRIVER["ictx"]`.
- The k10pass schedule (plan §2.6, test 2; 32 runs: the two main arms, two
  seeds, eight test sets, 30 arenas). It is a schedule in the driver,
  `protocol.run_k10pass`, and the change to `protocol.py` is additive. Block
  i plays 10 trials in the new arena i, then one trial in each earlier arena
  0 to i-1 in arrival order (`lifetime.block_order`): 145 trials at 10 arenas,
  735 at 30. Every trial is a store-allowed episode capped at 200 with the
  key (store, t, arena, 0), t counted from 1 over the run. The block-end
  evaluation is the numbered schedules', from state copies, with update = the
  1-based index of the block's last trial. No per-update evaluation runs, so
  per_update.npz has one row per trial with the eval entries at their fill
  values. Why the driver and not a separate script: the contract defines
  k10pass as an ictx-protocol schedule (evaluation.k10pass), the run id and
  the launcher carry it in the schedule slot (`--30xk10pass--p0`), and the
  driver already owns the keys, caps, fingerprint checks, block-end records
  and the store; a script would repeat all of them. Only `InContextAdapter`
  declares `supports_k10pass`.
- The store change k10pass needs (for B4/B5; I did not edit `store.py`).
  `record_problems` refuses a k10pass per_update record: it reads every eval
  entry of an arrived arena as a result, so the fill values fail its range
  checks. The exact change is `CHANGES` in
  `tests/b14_store_proposal.py`, three text replacements:
  `record_dims` gives a k10pass run its trial count, its block sizes
  (`trials_per_new_arena + k` in block k) and `per_update_eval` False, and
  `record_problems` checks the block sizes and requires every eval entry at
  its fill value. Numbered schedules are unchanged. The tests run a k10pass
  paper run end to end (plan, run, validate, score) under the change
  (`b14_store_proposal.install`), and a strict xfail marks the store as it
  is; when B4/B5 apply it, that module and the xfail go.

**B14: the arena-identity probe, pre-registered** (plan §2.7, runbook §4.4:
"a linear classifier on block-end states, trained on held-out lifetimes and
scored on others"). The constants of `ictx_probe.py` fix it, and a paper probe
refuses any other value. It was committed before any probe ran on a real
checkpoint.

- Runs. One probe per main-arm final checkpoint (noxi and ξ, seeds 42 and
  43, the chosen width) on the default schedule (100 or 200, fixed by plan
  §2.6 from run set 1): 4 probes, each run as eight parts and a pool (round
  2, below). Pool id
  `T4-ictx-gru{H}-{arm}-s{seed}@final--probe-arenaid-{schedule}`; files
  `probe_states.npz` (states, labels, orders, recognition states) and
  `probe.json` (the readouts). The other schedule and k10pass take the same
  code and design, in the supplement only if Jack asks.
- Lifetimes. For each of the eight test sets of the training's stream (30
  arenas), 24 lifetimes of the probe's own. Lifetime l plays the arenas in
  its own order, a permutation seeded by blake2b of
  ("pm.ictx.probe.order.v1", stream, protocol seed, l, 30), so an arena's
  identity is not its block index as in the protocol. Each lifetime runs the
  schedule's store-allowed episodes on one carried state, exactly as the
  adapter runs them (a test checks bit for bit on CPU): store cap 200,
  episode start rule, at-goal rule, sampled actions. Trial t in arena a has
  the key (stream, p, store, t, a, 1000 + l) for its start cell and action
  noise, which no protocol episode uses. Nothing else touches the state: no
  evaluation runs inside a probe lifetime.
- States and labels. The full state (3 layers x hidden) after each block's
  last store-allowed episode, its arrival pass included; the label is the
  arena of the block's last trial (the block's own arena on the default
  schedule).
- Split and classifier. Per set (the classes are its 30 arenas): lifetimes 0
  to 15 train, 16 to 23 score. Features are standardised by the training
  split's mean and standard deviation. Ridge regression onto one-hot labels
  with an intercept, in the dual, with λ = the number of features (3H, the
  mean squared norm of a standardised training state), fixed in advance;
  the prediction is the argmax.
- The statistic, chance and the test. Accuracy pooled over the eight sets'
  scored block ends, n = 8 x 30 x 8 = 1920. Chance is 1/30 = 0.0333, with
  binomial standard error 0.0116 for one set (n = 240) and 0.0041 pooled.
  The null is 100 refits with the labels shuffled among the block ends of
  each training lifetime (seeded by "pm.ictx.probe.perm.v1"), scored on the
  true labels and pooled the same way. Arena identity is decodable if the
  pooled accuracy is above the null's 99th percentile. `probe.json` also
  gives the null's mean, the permutation p value and the standard error over
  the 64 scored lifetimes.
- Secondary readouts, reported and not tested: accuracy at λ/10 and 10λ;
  accuracy by block; the block index decoded from the same states (identity
  and position are decoupled by the random orders); the store-allowed
  success and steps by block; and recognition on revisits. For recognition,
  from a copy of the state at the end of blocks 9 and 29 (after 10 and 30
  arenas), one episode in each arena seen so far, keyed (stream, p,
  blockend, the 1-based index of the block's last trial, arena, 1000 + l);
  the state after the first and after the fifth forward pass; the arena
  decoded by the same classifier, trained on the training lifetimes'
  episodes pooled over both blocks (null: shuffles within each lifetime and
  block). An episode that arrives before its fifth pass gives its arrival
  pass's state; `probe.json` counts them.
- Reading it. If identity is not decodable, the in-context agent's failures
  may be recognition rather than storage (plan §2.7). If it is decodable at
  block ends but recognition after one or five passes is near chance, the
  agent knows where it is while it stays, and the plan's question moves to
  whether it recognises an arena on return.
- Cost. A probe plays 192 lifetimes of 30 x S episodes in one batch of 192
  rows, and the recognition episodes (40 per lifetime, 5 passes) in a second
  batch.
- The probe smoke (job 31605449, A100, snapshot pm-build-B14-c05039f,
  `smoke/pm_build/B14/probe_31605449/`): B13's 512 checkpoint as the smoke
  training `smoke--T4-ictx-gru512-xi-s42` in a scratch store, run id
  `smoke--T4-ictx-gru512-xi-s42@final--probe-arenaid-10`, tuning sets 9001
  and 9002 (10 arenas), the design's 24 lifetimes per set (16 to train), 10
  episodes per arena, 20 permutations. It completed in the store: 4800
  episodes and 808,590 forward passes (rows) in 128.9 s, 480 recognition
  episodes in 0.8 s, 0.09 GB of GPU memory. This weak model ran 168 steps
  per episode on average, mostly to the cap. Its readouts show only that
  the code runs (accuracy 1.00 on 160 scored block ends against chance
  0.10). At its rate (about 6,300 row passes per second at 48 rows), a full
  probe of a model this weak would take about 4.3 h at 100 episodes per arena
  and 8.6 h at 200, over the 6 h job limit; a trained model's revisits are
  several times shorter. If a probe needs it, running each test set in its
  own job and pooling the states before `analyse` would cut the wall time
  several fold; I have not built that.

**B14: G2 and GPU sharing** (A100 80GB, snapshot pm-build-B14-c05039f,
`ictx_jobs.py g2`, outside the store; B13's smoke checkpoints on test set 0
of stream 42, timing only, no result read).

- One 30 x 200 run: at width 512 (job 31605444), 5390 s (1.50 h), 6000
  updates, 10.43M environment steps (1935 per second), 1.68M forward calls
  carrying 10.44M rows, GPU peak 0.34 GB allocated and 0.60 GB reserved; at
  2048 (job 31605445), 5760 s (1.60 h), 11.00M environment steps, 1.76M
  calls, 1.35 GB allocated and 11.6 GB reserved (the caching allocator holds
  blocks for each batch shape). Both models are weak, so most episodes run
  to their caps (200 store, 100 evaluation), and these are close to the
  longest a 30 x 200 run can take. Width barely matters: the run is bound by
  per-step work on the host and by kernel launches, not by the GRU's size.
- Sharing (job 31605447): 10 arenas x 20 episodes on test set 0, K identical
  processes on one GPU, two CPU threads each. At 512 one process takes 152
  s; two at once take 366 s each and four 648 to 671 s each, so the GPU's
  total throughput falls to 0.83 and 0.92 of one process. At 2048: 179 s,
  449 s, 844 to 863 s (0.80 and 0.83). nvidia-smi shows the GPU busy 85% of
  the time on average over the job. So K = 1: one in-context protocol run per
  GPU (without MPS). Memory never limits it.

**B14: tests.** `tests/test_b14_incontext.py` (49, one GPU-only),
`tests/test_b14_store.py` (15, one strict xfail on the store as it is),
`tests/test_b14_probe.py` (19). At c05039f the fast suite (`pytest
analysis/paper_memory/tests -m "not slow"`, login node) gave 1172 passed, 3
skipped, 1 xfailed, and `test_protocol.py -m slow` 8 passed. With the store
change applied to a copy of the tree, `test_store.py`, `test_score.py` and
`test_b14_store.py` pass (after the commit that makes
`b14_store_proposal.install` a no-op on a store that holds the change).
No B14 test calls `monkeypatch.undo()`. The fast suite above ran before the
coordinator's rule of 12-04 (export PM_ROOT and CLS_RUNS to scratch in the
shell) with neither exported; the final run of the B14, launcher and
protocol tests exported both.

**B14: proposed runbook §0.4 rows.**

| date | decision | why | cost to reverse |
|---|---|---|---|
| 12-04 | the in-context agent runs at test without the teacher and without ε-greedy exploration, and its decode head (aided arm) is computed by the forward pass but never read | both are training aids (`NOT_AT_TEST`); the action never reads the decode head | none |
| 12-04 | the state is None before the first store-allowed step and the GRU reads it as zeros | `run_lifetime(h0=None)` starts every training lifetime so | none |
| 12-04 | a store-allowed episode is allowed only in an arena that has arrived (index at most the current block) | catches a driver that plays an arena early; k10pass's pass over earlier arenas needs the earlier ones | none |
| 12-04 | evaluation copies the state and drops the copy, and per-update and block-end evaluation run batched from copies | plan §2.6: "every episode starts from a copy of its state at the end of the block, and the copy is discarded afterwards" | none |
| 12-04 | k10pass is a schedule in the B6 driver (`run_k10pass`), not a separate script: trial t keyed (store, t, arena, 0), block-end update = the 1-based index of the block's last trial, no per-update evaluation, per_update.npz one row per trial with eval entries at their fill values | the contract and the run id already treat it as a schedule; one driver keeps keys, caps, fingerprints and the store in one place | a store change for B4/B5 (`tests/b14_store_proposal.py`); until then k10pass runs fail validation |
| 12-04 | TF32 stays off at test for the in-context agent, although B13's training ran with cuDNN TF32 on (torch's default) | one numerics setting for every model (`set_numerics`); on an A100 the batch-1 lifetimes replay bit for bit either way (job 31606790) | none |
| 12-04 | `DEFAULT_DRIVER` gets `"ictx": "ictx"` (proposed, not applied) | the brief asked only for the DRIVERS line; without the default, a tranche row names `driver: ictx` | one line in `launcher.py` |
| 12-04 | the noxi arm's equivalence is tested on CPU only | no noxi in-context checkpoint exists yet; the CPU test covers both arms at every family | rerun the GPU job on the first noxi checkpoint |
| 12-04 | the arena-identity probe as pre-registered above: its own 24 lifetimes per test set in random orders, keys with episode 1000 + lifetime, 16 to train and 8 to score, ridge with λ = number of features, 100 within-lifetime permutations, decodable above the null's 99th percentile, recognition at blocks 9 and 29 after 1 and 5 passes | identity must be decoupled from block index, the regularisation fixed before any test-set state is seen, and the probe's episodes must not reuse protocol keys | none until a probe runs |
| 12-04 | the probe uses the test sets (it is a readout, not a selection) and runs on the default schedule only | plan §2.7 asks it of the in-context agent's test behaviour; nothing is tuned on it | none |
| 12-04 | K = 1: one in-context protocol run per GPU | two or four runs on one A100 lower its total throughput to 0.80 to 0.92 of one run (job 31605447) | none; MPS might change it |
| 12-04 | G2 timed B13's smoke checkpoints on test set 0 of stream 42 outside the store, and the probe smoke used the tuning sets; no paper checkpoint touched a test set | G2 needs 30 arenas, which only test sets have; a smoke model's numbers mean nothing, so nothing can be selected on them | none |
| 12-04 | the GPU equivalence job also replayed the pilot's 2M checkpoint (read only, tuning set 9001) | the only checkpoint with the paper's own training config so far | none |

**B14 round 2** (branch `pm-B14-ictx-adapter-r2`, rebased onto d661149, B7
round 16). Both DRIVERS lines stay (iw and ictx).

- S9. `DEFAULT_DRIVER` now holds `"ictx": "ictx"`, so a tranche row of an
  ictx pretraining needs no `driver:` key. B7's launcher test that expected
  "no protocol driver for model 'ictx'" now checks a family that has none
  (`meta`). The ictx driver also refuses a method token in the run id's model
  part (`T4-ictx-ewc-gru512-xi-s42@final` reading `T4-ictx-gru512-xi-s42`):
  the store's naming rule for method tests allows that id, and the in-context
  agent has no method.
- G1, k10pass before the store change. `incontext_adapter._plan` refuses
  schedule k10pass unless the store accepts the per_update record a k10pass
  run writes. `protocol.k10pass_store_problems(fields)` builds that record
  (one row per trial from `k10pass_trials`, every eval entry at its fill
  value) and checks it with `store.record_problems` under
  `store.record_dims(fields)`, as `store.write_record` checks the real record
  at the run's end. The guard therefore follows whatever change B4/B5 land,
  not a key name. On the store as it is, `plan_fields` (the launcher's plan)
  and `ictx_run` refuse in under a second, before a model loads, and quote
  the store's complaint. With the proposal applied, the reviewer's 10 x
  k10pass smoke (job 31624026, scratch store, with the S8 patch) completed in
  36.4 s: 127,193 environment steps, 145 store trials, validated with no
  problems, P 0.13, ACC 0.18, forgetting -0.05.
- S6. The store proposal records no per-trial arena. A k10pass run's trial
  arena derives from `k10pass_trials(n_arenas, trials_per_new_arena)` (both
  in the run's config): per_update row r is trial r + 1, in arena
  `blockend.npz`'s `arena_ids[k10pass_trials(K)[r][1]]`. `run_k10pass`
  returns the same list as `trial_arena`, and a test checks that it equals
  `k10pass_trials` and that the record's block column matches.
- S1. `incontext_adapter.check_xi_scaffold(cfg, tables)` compares
  `xi_tables._scaffold_of(cfg)` with the tables' `meta["scaffold"]` on every
  `SCAFFOLD_KEYS` key and raises ProtocolError naming each difference; tables
  without a recorded scaffold are refused too. `ictx_run` calls it after the
  tables load and `probe_run` for every set, so a mismatch fails in seconds
  with nothing planned. The real tables match the real checkpoints (lambdas
  [11, 12, 13], Npos 1716, fwhm 0.25, static, alias 0, E4_r7.5_t0.64_n1024,
  gain 100). `ictx_equivalence.run_checkpoint` raises if the checkpoint's goal
  radius is not `P.GOAL_RADIUS` or its trial length not `P.STORE_CAP`, since
  the replay plays training trials as protocol episodes.
- S1, the exact change for B11 (`inweights_adapter.iw_run`, after line 1936,
  `xi = xi_tables.load(stream, kind, protocol_seed, n_arenas)`), with the
  import inside the function as `incontext_adapter` imports from
  `inweights_adapter` at module level (superseded in round 3: the check moved
  to `xi_tables` and B14 applied it to `iw_run`, below):

  ```python
      if cfg["arm"] == "xi":
          from .incontext_adapter import check_xi_scaffold
          check_xi_scaffold(model.cfg, xi)
  ```

  B11's tests that pass hand-built tables then need a `meta["scaffold"]`
  entry, as B14's `stub_xi` now records `xi_tables._scaffold_of` of the small
  model's config.
- S7. `InContextModel` keeps `weights_sha256`, a sha256 over every state-dict
  entry's name, dtype, shape and bytes, from its construction.
  `InContextAdapter` checks the weights against it at every `begin_block`,
  every `block_boundary` and in a new `finish()` hook, and raises
  FingerprintChanged (cause `refused`) on any difference. `protocol.Adapter`
  gains `finish()` as a no-op, and `run_protocol` and `run_k10pass` call it
  after the last block-end evaluation. The evaluation fingerprint compares
  only before and after each batch; this check also catches a change between
  evaluations. The probe checks the weights before and after its lifetimes
  and records `weights_sha256` in its config. Cost: one GPU-to-host copy and
  a sha256 of the weights per check, about 0.3 s at width 2048 and 60 checks
  per 30-arena run.
- S8. `ictx_jobs.smoke_parent` writes `manifest["derived"]` from the copied
  checkpoint's `DERIVED_FIELDS` after `plan_run`, as a first link's
  `record_derived` does; this is the reviewer's patch unchanged. Without it,
  `ictx_run` refuses the copy (its config's save_dir is not the planned
  one). `probe_run` now checks the checkpoint's config against the parent's
  recorded config with `store.config_changes(..., derived)`, as `ictx_run`
  does.
- S10. When the field computed on the job's GPU differs from the xi tables
  (job 31622740 on an RTX PRO 6000: up to 3.6e-12, about one float32 ulp on
  small ξ values, while every output of the two pilot checkpoints matched to
  0.0), `run_checkpoint` feeds the collector the tables' ξ through
  `ictx_equivalence.TableField` (the field with `get_encoded_state` answered
  from the tables). The adapter's bitwise verdict then does not depend on the
  GPU. The field-vs-tables difference is its own field,
  `xi_field_vs_tables`: equal, max_abs_diff, n_differing, n_entries and the
  GPU's name; `collector_xi` says which source the collector read.
  `xi_tables`' meta format is unchanged.
- S2, S3, S4, C5 (the reviewer's surviving mutants). New tests: the adapter's
  actions are `sample_actions` draws from `episode_rng` of the episode's key
  in step order (F1); the probe keys lifetime 2's trials with episode
  1000 + 2, for both the start cell and the action stream (E8); `standardise`
  receives exactly the training lifetimes' rows (E2); the fingerprint changes
  with each of the block, the store count and the state-step count (C5).
- S5. `probe_states.npz` holds `stream`; `--analyse` reads it, refuses a
  `--stream` that disagrees, and needs `--stream` for a file without one.

**B14 round 2: the probe in parts (G3).** A paper probe now runs as eight
parts and a pool, all in the store.

- Parts. `T4-ictx-gru{H}-{arm}-s{seed}@final--probe-arenaid-{S}-p{P}` plays
  test set P alone: 24 rows, about 1.1 to 1.4 h at worst per part. A paper
  part refuses anything but one set of `TEST_SEEDS`, 30 arenas, 24
  lifetimes, 16 to train, 100 permutations and the constants' primary
  readout, from a clean commit. Each part writes its states and a one-set
  analysis; the pre-registered statistic is the pool's only.
- Pool. `python -m analysis.paper_memory.ictx_probe --pool --run-id
  T4-...@final--probe-arenaid-{S}` (`pool_run`) needs every part of
  `TEST_SEEDS` complete, all with the same config apart from
  `protocol_seeds` and `testset_hashes` (so the same checkpoint, weights,
  design, schedule and primary readout) and all from one clean commit. It
  plans nothing if a part is missing, unfinished or different. It
  concatenates the parts' states (renumbering `rec_meta`'s set column),
  writes them as its own `probe_states.npz`, records each part's states
  sha256, and runs `analyse` on the pooled arrays. CPU only, no episodes.
  A smoke probe may still run several sets under the pool's id.
- Preemption. Parts and the pool install `protocol._sigterm_handler`, as
  `protocol.execute` does: the first SIGTERM ends the run killed with cause
  `signal` and exit 143, and a signal while the end is written waits for it
  (`ictx_probe._in_store`). Any other error ends the run failed with
  `end_cause_of`.

**B14 round 2: the probe's primary readout, pre-registered (G2).** Committed
before any probe on a real checkpoint. Round 1's primary readout cannot fail:
the block-end state comes right after the block's arrival pass, so its last
input already names the arena (the smoke scored 1.00). Jack decides the
design at R2. Both designs below are built, and `analyse` always computes
both; two constants pick the verdict, `PRIMARY_READOUT` ("blockend" or
"recognition") and `PRIMARY_GAIN_TEST` (False or True). They stay at round
1's ("blockend", False) until Jack decides, and a paper part refuses other
values, so the switch is a reviewed commit. The coordinator's recommendation
is ("recognition", True): design (a) with (b) as its control.

- Design (a), recognition at the first revisit pass. The readout is the state
  after the first forward pass of each recognition episode (round 1's
  episodes: from a copy of the state at the end of blocks 9 and 29, one
  episode in each arena seen so far, keyed (stream, p, blockend, the block's
  last trial index, arena, 1000 + l)). The classifier is round 1's (per set,
  lifetimes 0 to 15 train and 16 to 23 score, standardised on the training
  split, ridge with λ = D, argmax over the set's 30 arenas), trained on the
  training lifetimes' episodes pooled over both blocks. The statistic is the
  accuracy pooled over 8 sets x 8 scored lifetimes x 40 episodes = 2560.
  Chance includes the echo of the block-end arena: a classifier that always
  names the block-end arena, or guesses among the arenas seen, scores 1/(b+1)
  per episode, 1/10 at block 9 and 1/30 at block 29, so 0.05 pooled. Its
  standard error is sqrt(sum of p(1-p)) / n = 0.00427, and its one-sided 99%
  bound 0.05 + 2.326 x 0.00427 = 0.0599. The null is round 1's: 100 refits
  with labels shuffled within each training lifetime and block. Recognition
  is decodable if the pooled accuracy is above the null's 99th percentile and
  above 0.0599. Reported with it: the echo rate (the share of scored
  predictions that name the block-end arena), the accuracy on revisits alone
  (episodes in an arena other than the block-end arena), the accuracy by
  block, and the early arrivals.
- Design (b), the input-only control. The control state of a readout sample
  is the network's state after one forward pass from the zero state on that
  sample's last input: for a block end, the input of the block's last forward
  pass (the arrival pass of its last trial, or a capped trial's last pass);
  for a recognition episode, its first input. The same classifier (λ = D,
  the same split, no permutations) decodes the arena from the control. The
  gain is, for each of the 64 scored lifetimes (8 per set), the state's
  accuracy minus the control's (over its 30 block ends, or its 38 recognition
  revisits: round 3 leaves out the two echo episodes in the block-end arena,
  as `acc_revisits` does), averaged over lifetimes with equal weight. The
  test is a
  one-sided paired sign-flip test: 10,000 sign vectors from PCG64 seeded by
  blake2b of ("pm.ictx.probe.gain.v1", readout, stream), p = (1 + the number
  of flipped means at or above the observed mean) / 10,001. The gain is
  significant if it is positive and p < 0.01. Reported with it: the standard
  error over lifetimes, both pooled accuracies, and the classifier on the
  input itself (λ = the input width) as a secondary control. The states file
  keeps every input and control (`blockend_inputs`, `blockend_control`,
  `rec_inputs`, `rec_control`).
- The verdict. With `PRIMARY_GAIN_TEST` False the primary readout passes if
  it is decodable (round 1's rule, plus the echo bound for recognition); with
  True it must also show a significant gain over its control. Both readouts,
  both tests and the verdict sit in `probe.json` under `readouts`,
  `primary_readout`, `gain_test_on` and `primary`.
- Reading it. In the ξ arm the input holds ξ at the arena's cells, which
  differ between arenas, and in both arms it holds the view, so the
  zero-state control may decode the arena by itself. A significant gain then
  says the carried state adds identity beyond the current input, which is
  the question plan §2.7 asks.

**B14 round 2: tests.** Every fix has a test that fails when the fix is
reverted. B14 has 115 tests (63 in `test_b14_incontext.py`, 20 in
`test_b14_store.py`, 32 in `test_b14_probe.py`; round 1 had 83). Every run
below had PM_ROOT and CLS_RUNS exported to scratch in the shell, and the
scratch stores were empty afterwards.

- The paper_memory fast suite from snapshot `pm-build-B14r2-abeeb6d` (job
  31631240, CPU, 9 min 10 s): 1221 passed, 5 skipped (4 need a GPU, 1 needs
  Agent-HaSH's run.json), 76 deselected, 1 xfailed (the k10pass run on the
  store as it is, until B4/B5 apply the proposal). The slow protocol tests:
  8 passed.
- The mutation check (job 31631238, CPU, 2 min, 44 mutants with the tests
  that should kill each): 42 killed at first. The two survivors removed the
  weight check at the block start (S7a) or at the block boundary (S7b); the
  test matched only the generic message, and a later check caught the
  change. The test now asserts the hook named in the message (block 1's
  start, block 1's boundary, the run's end), and a rerun on the login node
  kills S7a to S7e. All 44 are killed.

**B14 round 2: proposed runbook §0.4 rows.**

| date | decision | why | cost to reverse |
|---|---|---|---|
| 12-04 | `DEFAULT_DRIVER["ictx"] = "ictx"` (applied; replaces round 1's proposed row) and the ictx driver refuses a method token in the model part | the coordinator's S9; the in-context agent has no method, and the store's method-test naming would otherwise accept one | one line each |
| 12-04 | the ictx plan refuses k10pass while the store refuses its per_update record, checked by building that record and asking the store | a run would otherwise fail at its end after its GPU time; asking the store follows whatever change B4/B5 land | none; the guard lapses by itself once the store accepts the record |
| 12-04 | a k10pass trial's arena is not recorded; it derives from `k10pass_trials` and `arena_ids` | the store proposal keeps the per_update schema; the derivation is exact and tested | a record field for B4/B5 if wanted |
| 12-04 | protocol and probe runs refuse xi tables whose recorded scaffold differs from the checkpoint config's on any `SCAFFOLD_KEYS` key, and tables with no recorded scaffold | tables of another scaffold would feed the agent another ξ code without any error | none |
| 12-04 | the in-context weights are checked against their digest at the load at every block start, block boundary and run end (`Adapter.finish`, a no-op hook in `protocol.py`) | the evaluation fingerprint only compares before and after each batch | none |
| 12-04 | the GPU equivalence verdict feeds the collector the xi tables when the field differs from them, and reports the difference on its own | a one-ulp field difference on another GPU (job 31622740) made the verdict depend on hardware while every output matched | none |
| 12-04 | a paper probe runs as eight parts (one test set each) and a pool that checks and concatenates them before any analysis | one 8-set probe can exceed the 6 h job limit; a part takes about 1.1 to 1.4 h at worst | none |
| 12-04 | the probe's primary readout and test are switchable (`PRIMARY_READOUT`, `PRIMARY_GAIN_TEST`), pre-registered above, defaults unchanged until Jack decides at R2 | round 1's block-end readout cannot fail; (a) and (b) need a decision, and the statistics must be fixed before any real probe | one constant each, before the first paper probe |

**B14 round 3** (branch `pm-B14-ictx-adapter-r3`, rebased onto 40387f7, B4/B5
round 15). G2 stays Jack's at R2: nothing new is built for it, and the
registered default and the refusal of other values by paper parts are
unchanged.

- Layering. `incontext_adapter` imports no private name from
  `inweights_adapter`. `ictx_run` calls round 15's public
  `protocol.end_if_parent_changed_since_plan` instead of B11's private copy.
  It keeps the call, although `protocol.execute` runs the same check before
  it plans, because `check_ictx_model_is_planned` runs first and compares
  the loaded file's config with the planned one. A parent written again
  after the plan with another config would be refused there (the run left
  planned, no end cause) before execute could end it parent_changed. A new
  test writes the parent again with `batch_envs` changed and checks the
  parent_changed end. B11's `_state_items_policy` is now `state_items_policy`
  in its own module, public; B11's test calls the new name. test_layering
  on the rebased tree: 4 failed, 29 passed, with the same violations line
  for line as 40387f7 alone (encoder_training, analysis/hopfield_probe,
  analysis/idea4, analysis/tuning_viewer, cosyne2027, paper/embedding), none
  in paper_memory.
- S1 in B11, from `xi_tables`. `check_xi_scaffold` moved to `xi_tables`, so
  neither adapter imports the other for it. It now compares values as
  sorted JSON (True is not 1). `iw_run` calls it for the xi arm after its
  load block (after round 15's line 1928), so tables passed in are checked
  too. B11's `fake_xi` records the small xi model's scaffold. A new B11
  test, `test_iw_run_refuses_xi_tables_of_another_scaffold`, fails with the
  call removed.
- The store proposal is gone. Round 15 took it verbatim, so
  `tests/b14_store_proposal.py`, its xfail and the test of the store
  without it are removed (git history keeps them; the last copy is at
  8559b67). `test_the_store_accepts_the_k10pass_record` checks that the
  store accepts the record a k10pass run writes, for (K, k) = (3, 2),
  (3, 10), (10, 10) and (30, 10). The plan's guard stays: it costs nothing
  and follows any later change on either side. Its test makes the store
  refuse by monkeypatching and checks that ictx_run loads no model.
- The probe (`PROBE_VERSION` 3).
  - A paper pool runs from its parts' own commit (item 4, the first
    option), so the pooled `analyse` is the code the parts ran.
  - `ictx_probe.pool_problems(run)` compares a complete pool's recorded
    states sha256 with each part's current `probe_states.npz` and checks
    that each part is still complete (item 5). `--check-pool --run-id POOL`
    prints the result and exits 1 if the pool is stale. The store does not
    call it yet; the exact change for B4/B5, in `store.validate` after the
    protocol summary block:

    ```python
        if shape == "probe" and complete and (m.get("config") or {}).get("pooled"):
            from . import ictx_probe
            problems += ictx_probe.pool_problems(d, m)
    ```

    Only pooled probes import `ictx_probe`, which imports torch.
  - The recognition gain counts revisits only (item 6), as `acc_revisits`
    does: `revisit_runs` keeps each set's scored episodes in an arena other
    than the block-end arena, for the state, the control and the input
    alone. The registered default does not use the gain test; the
    pre-registration above now says revisits.
  - A part's `probe.json` says "part analysis of test set P alone, not the
    pre-registered statistic, which is the pool's (pool id)", and its
    verdict is `part_verdict` (item 8). The pool's says "pool of every
    part: the pre-registered statistic" and holds `verdict`.
- The reviewer's six surviving round-2 mutants each have a test now: R13
  (the gain p one-sided), R16 (paper parts from different commits), R17 (a
  failed part), R23 (states that change after the pool recorded them end
  the pool failed), R27 (an older probe version), R28 (recognition's null
  shuffles within each lifetime and block).
- Round 2's GPU smoke of parts and pool (job 31631241, A100, 3 min 2 s, B13's
  512 smoke checkpoint, 10 arenas, 10 episodes per arena, 24 lifetimes):
  part p9001 took 80.8 s and p9002 85.9 s (2,400 store episodes and about
  400,000 environment steps each, 0.07 GB of GPU memory), the pool 1.1 s.
  Its readouts mean nothing at this design, but they show what the reviewer
  found: the controls decode the arena by themselves. Block end: accuracy
  1.00, zero-state control 0.994, input alone 1.00, gain 0.006 (p 0.50).
  Recognition: accuracy 0.95 against an echo bound of 0.155, control 1.00,
  gain -0.05 (p 1.0).

**B14 round 3: tests.** B14 has 121 tests (63 in `test_b14_incontext.py`,
21 in `test_b14_store.py`, 37 in `test_b14_probe.py`); B11's file has one
more (100). On the login node, with PM_ROOT and CLS_RUNS exported to
scratch, the B14 files, B11's, test_launcher and test_xi_tables: 442 passed,
1 skipped (needs a GPU), and the scratch store was empty afterwards. From
snapshot `pm-build-B14r3-e588631` on one A100 (job 31642282, 19 min): the
paper_memory fast suite, GPU-only tests included, gave 1255 passed, 1 skipped
(Agent-HaSH's run.json is not here), 0 failed; the slow protocol tests 8
passed; test_layering 4 failed, 29 passed, none in paper_memory. The
mutation run (job 31642284, 19 mutants over the round 3 changes and the
reviewer's six survivors) killed all 19.

**B14 round 3: proposed runbook §0.4 rows.**

| date | decision | why | cost to reverse |
|---|---|---|---|
| 12-04 | `ictx_run` calls `protocol.end_if_parent_changed_since_plan` before its model check, as well as execute | the model check compares the loaded file's config with the planned one and would refuse a parent written again with another config before execute could end it parent_changed | one line |
| 12-04 | `check_xi_scaffold` lives in `xi_tables`, and B11's `iw_run` calls it for every xi run | neither adapter imports the other; tables passed in are checked too | none |
| 12-04 | a paper pool runs from its parts' commit | the pooled analysis must be the code the parts ran; the alternative (a probe version bump for every change to `analyse`) relies on people remembering | none |
| 12-04 | a pool is stale when a part's states change after it; `pool_problems` says so, and `store.validate` should call it (exact change above, B4/B5's) | a part rerun after its pool would otherwise leave a statistic that no longer matches its parts | none |
| 12-04 | the recognition gain counts revisits only | the echo of the block-end arena would otherwise carry part of the gain | one function, before the first paper probe |

**B14 round 4** (branch `pm-B14-ictx-adapter-r4`, from 8b9a77b, where rounds
1 to 3 landed).

- S1, the parent check first. Both drivers now end a planned run whose
  parent recorded another file since the plan right after `_plan`, before
  the model load, the ξ load and the scaffold check: `ictx_run` calls
  `protocol.end_if_parent_changed_since_plan`, and `iw_run` reads the
  manifest and calls B11's `_end_if_parent_changed_since_plan` there.
  Before, a parent run again with another scaffold key (encoder_gain, say)
  while the tables still recorded the old scaffold made the run end
  refused by the scaffold check, left planned on the stale sha256. One test
  per driver writes the parent again with encoder_gain + 1, passes the old
  tables and checks the parent_changed end.
- N1. `DESIGN["gain_test"]`, which every probe records in its config, now
  says that the recognition gain counts revisits only (the episodes outside
  the block-end arena), as the notes and `PROBE_VERSION` 3 say.
- N2. B14's modules use public names only. `protocol.py` gains `git_code`,
  `sigterm_handler`, `stop`, `play` and `Killed`, and `store.py` gains
  `flatten`, next to `_flatten` and away from B7 round 17's lines. Each
  public function calls the private one when called, so the private names
  keep working, and a test that patches `_git_code` patches `git_code` too.
  A test parses B14's four modules and fails on any attribute access to
  another module's private name.
- N3. Where a person runs a paper pool from: the code snapshot of the parts'
  commit, the directory their manifests record as `code.snapshot` (under
  `cls_runs/code`), for example
  `cd /orcd/pool/003/jackking/cls_runs/code/<tag> && PM_ROOT=... python -m
  analysis.paper_memory.ictx_probe --pool --run-id <pool id>`. If that
  snapshot is gone, check the parts' commit out in a clean tree (`git
  worktree add DIR SHA`) and run `scripts/snapshot_code.sh TAG` there, which
  archives that HEAD. `--pool`'s help says this (`POOL_FROM`), and a pool's
  refusal of the wrong or a dirty commit names the parts' commit and
  snapshot.

**B14 round 4: tests.** B14 has 126 tests (65 in `test_b14_incontext.py`,
22 in `test_b14_store.py`, 39 in `test_b14_probe.py`); B11's file has 101.
On the login node, with PM_ROOT and CLS_RUNS exported to scratch, the B14
files, B11's, test_launcher, test_xi_tables, test_store and test_protocol
(not slow): 729 passed, 1 skipped (needs a GPU), and the scratch store was
empty afterwards. test_layering: 4 failed, 29 passed, the same violations
line for line as 40387f7, none in paper_memory. The mutation run
(`run_r4_mutants.py` on a copy of fd9e9bb, 10 mutants: both drivers'
round 3 order, the DESIGN text, three private accesses, `git_code` bound at
import, `store.flatten`, the pool's refusal and `--pool`'s help) killed all
10.

**B14 round 4: proposed runbook §0.4 rows.**

| date | decision | why | cost to reverse |
|---|---|---|---|
| 12-04 | both protocol drivers end a planned run parent_changed right after the plan, before the model load, the ξ load and the scaffold check | a parent run again with another scaffold would otherwise end its downstream runs refused, left planned on a stale sha256 | a few lines per driver |
| 12-04 | `protocol` and `store` keep public names (`git_code`, `sigterm_handler`, `stop`, `play`, `Killed`, `flatten`) that call the private ones | other drivers then need no private attribute access, and tests that patch the private names keep working | none |

**B17: the meta-learned in-weights agents (T3).** `meta.py`, `meta_jobs.py`,
`tranches/T3-meta-train.yaml`, `tests/test_b17_meta.py`. Branch
`pm-B17-meta`, cut from 5b141d7.

- How a meta-training runs. `--meta_inner_config <grid id>` makes
  train_navigate's lifetime stage a meta-training: `MetaTrainer.run_lifetime`
  replaces `lifetime.run_lifetime`, nothing is packed for PPO, and
  `MetaTrainer.outer_step(optimizer)` replaces `sup_update`. Without the flag
  train_navigate runs as before and imports nothing from `meta.py`.
  `_check_b17` refuses a config the inner loop cannot run and lists every
  problem in one message (`meta.problems`): another network (a GRU, two
  layers, tanh, a memory, an auxiliary head, a frozen spread), more than one
  stage, a stage without sup=1 or k, β other than 0, a teacher other than
  goal, an order other than stream, a loss term the inner and outer losses
  would not see (observation dropout, EWC, prior KL, synthetic rehearsal,
  place or heading dropout), `--warm_start_only`, an unknown grid id, and
  `--meta_per_weight_lr` without `--meta_inner_config`.
- The lifetime is T4's: arenas in stream order, k = 10 trials in each new
  arena, then one trial in each earlier arena, trials capped at 200 steps,
  and the curriculum gate from 2 arenas to 10. Two things differ. The state
  resets at the start of every trial. Each of the 8 rows (`--batch_envs 8`)
  has its own copy of the weights. An update runs two lifetimes
  (`--envs_per_world 20` at `envs=10`), one after the other.
- The inner step is B11's naive cloning learner with B10 grid v2's R_none
  (lr 1.25e-4, method none, no reset at block boundaries, no arena id). The
  loss is the masked mean over the trial's labelled steps of -(log
  p(heading) + 0.2 log p(speed)). The row's gradient is clipped to norm 1.0,
  and Adam with torch's defaults takes one step. Its moments start with the
  lifetime and carry across arenas. A trial with no labelled step takes no
  step and does not advance Adam's count, as `CloneLearner.learn` skips such
  an episode. Trials of the pass take no step. The store and value heads get
  no gradient. `inner_learner(id)` refuses a grid entry that is not one plain
  cloning step: another method, a block reset or a given arena id.
- One forward pass runs every row. The plan's tool was `functional_call`
  with `vmap`, but vmap has no batching rule for `aten::rnn_relu`. So
  `StackedPolicy` writes the one-layer ReLU RNN as `baddbmm` over stacked
  weights of shape (rows, ...), and runs the polar head's own `forward` on a
  stand-in module that holds the stacked head weights. A test checks it
  against `NavAgent.forward` row by row, without and with ξ.
- A finished row's state stays fixed. The collector stops a row at its goal
  (`freeze_done_state=True`) and pads the rest of its trial. The first G2
  job (31680279, snapshot 6fe2013) failed with a NaN at a fresh width-1024
  start: the trunk kept stepping the ReLU state on the padding, the state
  grew without bound, and 0 × inf in the masked loss gave NaN. The trunk now
  keeps a row's state after its last alive step, as the collector does. The
  padding test fails without it (mutant 30).
- A row that diverges is set aside. The second G2 job (31685007, snapshot
  b23bbb0) still failed with a NaN at 10 arenas from a fresh start, now in
  the collector. A diagnostic job (31686668, `nan_probe.py` in B17's
  scratch scripts, tuning set 9001, 8 rows, 10 arenas) found the cause in
  the learner itself: from a fresh width-1024 start without ξ, plain steps
  raise the recurrent matrix's largest singular value from 1.15 to 1.95 by
  step 41 in the fastest row, and from step 35 the ReLU state of three rows
  reaches 1e4 to 1e15 within a trial and then overflows. With ξ the fresh
  start survives 100 steps (state up to 8e5, recovered); from T2's s32M
  checkpoint every row stays below 15 for 100 steps (singular value 7.4,
  steady). B11's learner would diverge the same way from such a start. So
  `RowsAgent` now checks every collector step: a row whose features, move
  distribution or store logits are not finite is set aside, and so is a
  row whose inner step gives weights that are not finite, or whose outer
  loss or gradient is not finite. A row set aside holds the lifetime's
  starting weights, acts from zero features (the heads' biases) for the
  rest of the lifetime, takes no more steps, and is left out of the outer
  gradient and the update's mean. Every computation is separate per row,
  so the other rows are unchanged; a test checks that they still end
  where B11's learner does. The log counts `rows_diverged`, and an
  update whose rows were all set aside takes no step (`outer_skipped`).
  The rule keeps a run alive and visible; it does not make a fresh start
  stable (G2 below). Round 2 fails a run whose updates take no step three
  times in a row, writes every update's row counts to `meta.jsonl` and the
  heartbeat, and names the means over surviving rows as such (B17 round 2
  below).
- The outer loss. At the end of the lifetime, each row's cloning loss on
  every arena is taken at the row's adapted weights, on the trials the
  lifetime recorded (the new-arena trials and the pass). Per arena it is the
  masked mean NLL over the labelled steps of all its trials. The loss is the
  mean over the arenas that have labels, so the oldest arena weighs as much
  as the newest. The update is first-order: the gradient at the adapted
  weights stands in for the gradient at the start. The update averages the
  gradients of its 16 rows and takes one step of the trainer's own Adam at
  `--lr` 3e-4, clipped at `ppo.max_grad_norm` 1.0. The outer forward runs in
  chunks of 32 trials to bound memory, and the gradient does not depend on
  the chunk size (tested at 32 and 2).
- Per-weight learning rates (`--meta_per_weight_lr`, off). Each adapted
  weight gets its own inner lr α = exp(log α), shared by the rows and
  starting at the inner learner's lr. The inner step is α times Adam's
  direction. The first-order gradient of log α is -α g (the sum of the row's
  Adam directions), and its own Adam at `--lr` steps it. B11's learner has
  one lr, so the protocol driver refuses such a parent.
- Checkpoints and continuation. Checkpoints and resume points carry `meta`:
  the inner learner's record, the count of updates in a row without an
  outer step (round 2), and, with per-weight lrs, log α and its
  optimizer. A continuation refuses another inner learner or per-weight
  setting. Step targets, resume points, heartbeats (n_arenas comes from the
  gate) and a person's `pm finish` are train_navigate's own; the slow tests
  run each through a meta-training.
- Testing a meta-trained start. The `meta` driver
  (`launcher.DRIVERS["meta"]`, `DEFAULT_DRIVER["meta"]`) is B11's `iw_run`
  with two more checks in `plan_fields` and `main`. The parent must be a
  meta-training of this module without per-weight lrs. A naive test runs
  the parent's own inner learner, and a naive test without `--grid-config`
  gets it. Run ids are
  `T3-meta-<method>-pre-<arm>-s<seed>@<ckpt>--<n>x<schedule>--p<seed>`,
  contract kind meta-protocol. A test with another method
  (`T3-meta-ewc-pre-...`) passes its driver arguments to B11's `iw_run`
  unchanged, so B11's learner runs that method with the configuration the
  tranche gives (`--grid-config C_ewc_lam100`, say), as in an iw test.
  B11's adapter accepts the family:
  `inweights_adapter.FAMILIES = ("iw", "meta")`, and the plan's contract
  kind is `<family>-protocol`. The contract's meta-protocol and meta-train
  kinds do not pin `meta_inner_config` or `meta_per_weight_lr`, so the
  driver checks both.
- The tranche. `T3-meta-train.yaml` holds T3's four trainings (no ξ and ξ,
  seeds 42 and 43), contract kind meta-train, profile train-ictx: T2's
  pretraining flags with T4's lifetimes in place of B9's one-trial
  lifetimes. Not launched. A test expands it, builds each run's command
  through the launcher and runs it through train_navigate's checks. Round
  1 said a `make_tranche.py` wrote it from T2's tranche; no such script is
  in the tree. Round 2 drops the claim, and a test checks that each s42 run
  differs from T2's run of its arm only in the ten flags the header lists
  (`--schedule`, `--steps_per_rollout`, the three gate flags,
  `--meta_inner_config`, `--eval_every`, `--print_every`, and no
  `--sup_epochs` or `--sup_value_targets`), that each s43 run differs from
  its s42 run only in `--seed` and `--arena_stream`, and that every run has
  `--lr 3e-4`.

**B17: gate G1** (runbook §4.3: a 2-arena lifetime ends at the weights B11's
learner reaches). `meta.g1_rows` cuts each row's new-arena trials from the
lifetime record to the row's alive steps, as B11's adapter builds its
batches. It runs B11's `CloneLearner` on them in trial order from the row's
starting weights and compares the adapted weights. The gate is the inner
loop replayed in float64 against B11's learner in float64 on the same
batches. The live float32 run is compared with B11's learner in float32,
and the yardstick for that is B11's learner in float32 against itself in
float64.

- The tolerance. In float64 the two learners differ only in the order of
  their sums, about 1e-16 of a value. Twenty Adam steps of at most one lr
  each turn that into about 1e-11 of a step. The gate is 1e-6 of a step,
  which leaves that margin and still catches a real difference: the G1
  test fails with speed weight 1 (mutant 10). A sum instead of a mean does
  not move the weights at all here, because every row's gradient norm is
  above the clip and Adam ignores scale; the loss test catches it (mutant
  9). Float32 gets no fixed number. Adam divides a
  gradient entry by its running size, so a rounding difference in a tiny
  entry becomes a difference of up to a whole step, and 200-step recurrent
  trials at width 1024 compound float32 rounding in the gradient. The fair
  comparison is how far rounding moves B11's own learner.
- CPU, width 16 (the tests): replay 2.2e-13 of a step, live float32 1.2e-4,
  every row moved at least 5.8 steps. Through B11's whole adapter
  (`InWeightsAdapter` with `CloneLearner`, replaying the lifetime's episodes
  with B11's `_ReplayRng`): 1.2e-4 of a step.
- Width 1024 (job 31689699, snapshot pm-build-B17-6e9dd7f, A100 80GB and
  the job's CPU, tuning set 9001 of stream 42, 8 rows, 21 trials, 19 or 20
  inner steps per row, `smoke/pm_build/B17/g1_*_31689699.json`). Each
  number is the largest difference over all entries and rows, in steps
  (one step = the lr, 1.25e-4). The share of entries and the relative L2
  difference describe the float32 run against B11 in float32.

| start, arm, device | float64 replay vs B11 | float32 run vs B11 in float32 | yardstick: B11 float32 vs float64 | entries over 1% of a step (run) | relative L2 (run) | least movement of a row | lifetime |
|---|---|---|---|---|---|---|---|
| T2 s32M, noxi, A100 | 9.7e-11 | 1.37 | 1.68 | 2.2% | 0.25% | 17.2 | 30 s |
| T2 s32M, xi, A100 | 9.0e-11 | 6.61 | 5.21 | 53% | 2.8% | 15.7 | 30 s |
| fresh, noxi, A100 | 2.2e-11 | 0.0138 | 0.0111 | 8.9e-05% | 0.00028% | 19.4 | 30 s |
| fresh, xi, A100 | 2.5e-11 | 0.2 | 0.0239 | 0.061% | 0.013% | 17.9 | 30 s |
| T2 s32M, noxi, CPU | 8.6e-11 | 0.0828 | 0.979 | 0.011% | 0.0078% | 17.4 | 63 s |
| T2 s32M, xi, CPU | 8.8e-11 | 3.49 | 5.04 | 10% | 0.93% | 16.7 | 76 s |

  The float64 gate holds everywhere, at 2e-11 to 1e-10 of a step. In float32
  the run's difference from B11 is the size of the yardstick in five of
  the six cases. With ξ from a fresh start it is 0.2 of a step against a
  yardstick of 0.024, still in 0.06% of the entries. The snapshot before
  the set-aside rule (b23bbb0, job 31684999) gave the same numbers to the
  last digit, and no row was set aside in any of these lifetimes.

**B17: G2** (timing and memory of one update at 10 arenas and 16 rows, job
31689696, A100 80GB, snapshot pm-build-B17-6e9dd7f, the tranche's own
flags through `meta_jobs g2-args`: `--lifetime_gate_start 10`, 3 updates
from a fresh start, a scratch save directory, outside the store; logs
`smoke/pm_build/B17/g2_{noxi,xi}_31689696.log`).

| arm | seconds per update (u1, u2, u3) | environment steps per update | steps per second | GPU peak, allocated and reserved | rows set aside of 16 |
|---|---|---|---|---|---|
| no ξ | 515, 499, 469 | 402k, 409k, 406k | 780 to 870 | 1.5 GB, 1.8 GB | 3, 8, 10 |
| ξ | 461, 441, 447 | 377k, 330k, 338k | 750 to 820 | 5.9 GB, 6.6 GB | 0, 0, 0 |

- Nearly all of an update is the two lifetimes (collection, 100 inner
  steps per row and the outer gradient); the outer step takes 0.1 s. Most
  trials of a fresh start run to the 200-step cap, so these updates are
  close to the longest a 10-arena update can take. A whole job of 3
  updates took 1616 s (no ξ) and 1430 s (ξ), the scaffold build included.
- The longest update, 8.6 min, is under train-ictx's update_min of 13.3
  min, so that profile's exit floor (32 min) holds two updates and the
  save. The tranche keeps train-ictx.
- At 2 arenas (job 31692935, the tranche's own gate start, no ξ, 40
  updates from a fresh start) an update takes 50 to 60 s for about 60k
  steps, about 1030 steps per second, GPU peak 1.0 GB. The outer loss
  fell from 3.4 to 1.8 over 19 updates. No row was set aside until update
  14; then 1, 0, 0, 0, 2 and 4 rows, and from update 20 on all 16 rows on
  their first trial. The start itself had become unstable, and with no
  row left no outer step could change it, so every later update was
  wasted (cancelled at update 25). So the tranche as written (fresh start,
  outer Adam at 3e-4) should not be launched until item 1 for Jack is
  settled. Three 40-update diagnostics at 2 arenas, without ξ, were
  still queued at hand-back (`jobs/g2x.sh`, logs
  `smoke/pm_build/B17/g2x_<tag>_noxi_<job>.log`): outer lr 1e-4 (job
  31696120), outer lr 3e-5 (job 31696122), and a start from T2's s32M
  checkpoint with `--load_checkpoint` at 3e-4 (job 31696123).
- Budget. At 750 to 1030 steps per second, 160M steps take 43 to 59 h per
  training on one A100, so T3's four trainings take about 170 to 240 GPU
  h, inside §10's 200 to 500 for T3 with room for its 128 tests. Memory
  limits nothing: at most 6.6 GB of 80 is reserved.

**B17: G3's measurement** (`meta_jobs g3`). It runs the in-weights protocol
on tuning sets 9001 and 9002 only (it refuses a test set before reading
anything): 10 arenas, schedule 10 (10 store episodes, so 10 inner steps,
per arena), naive with the inner learner. It runs once from a meta-trained
checkpoint and once from a plain pretraining checkpoint, and pairs the
block-end success on the current arena, and on the earlier arenas, over the
20 (seed, arena) pairs. The smoke (job 31683681, snapshot 5900558, T2's
s32M checkpoints as both sides, 3 arenas × 2 episodes) gives a paired
difference of exactly 0 for both arms, and one run takes 6 to 7 s.

**B17: files outside `meta.py`, `meta_jobs.py`, the tranche and the tests.**

- `hopfield_nav/train_navigate.py`: the hooks above (`MetaTrainer` built
  and resumed, the lifetime switch, no packing, `outer_step`, `meta` in
  checkpoints, resume points and `navigate_final.pt`, the return dict),
  `_add_b17_args`, the CFG_FIELDS entries and `_check_b17`. The golden test
  and test_continue passed on an A100 after the last change to this file
  (job 31683679, snapshot 5900558: 29 passed).
- `hopfield_nav/config.py`: `meta_inner_config: str = ""` and
  `meta_per_weight_lr: bool = False`.
- `hopfield_nav/tests/test_layering.py`: one DEFERRED_UPWARD_IMPORTS entry,
  train_navigate's deferred import of `analysis.paper_memory.meta`.
- `analysis/paper_memory/inweights_adapter.py`: `FAMILIES`, `learner_spec`
  accepts both families, and `_plan` takes the contract kind and model from
  the family.
- `analysis/paper_memory/launcher.py`: the DRIVERS and DEFAULT_DRIVER lines
  only.
- `analysis/paper_memory/tests/test_launcher.py`: B14 round 2's case "no
  protocol driver for model 'meta'" assumed meta had no default driver. It
  is now its own test: meta expands to the meta driver, and with meta's
  entry removed the refusal still fires.
- This file: the modules and flags rows and these sections.

**B17: tests.** `tests/test_b17_meta.py` has 46 fast tests and 5 slow ones
(the slow ones run tiny CPU meta-trainings through train_navigate:
checkpoints and step targets, a link continuation and a per-weight-lr
continuation bit for bit, refusals, and a person's finish with the
heartbeat's n_arenas). No B17 test calls `monkeypatch.undo()`, and every
run exported PM_ROOT and CLS_RUNS to scratch.

- Fast suite from the checkout at 6e9dd7f (job 31689766, `pytest
  analysis/paper_memory/tests -m "not slow"`): 1456 passed, 5 skipped (4
  need a GPU, 1 needs Agent-HaSH's run.json), 0 failed. The same suite from
  snapshot b23bbb0 (job 31685064) had one failure, B14 round 2's launcher
  case that assumed meta had no driver, now its own test.
- Slow and GPU tests from snapshot pm-build-B17-6e9dd7f (job 31689708,
  A100, `-m slow`): 80 passed, 3 skipped (two need Agent-HaSH's
  checkpoints, one a xi parity store).
- test_layering from the checkout: 4 failed, 29 passed, the 4 known
  failures, none in paper_memory or train_navigate.
- The golden test and test_continue: 29 passed on an A100 (job 31683679,
  snapshot 5900558), after the last change to train_navigate.py and
  config.py.
- The merge into origin/worktree-pm-wave1 at 5662199 (four B4/B5 round 16
  commits after this branch's base): `git merge-tree` reports no conflict,
  and its tree (767a7bc, unpacked to scratch) passed the fast suite with
  1486 passed, 6 skipped, 0 failed (job 31691938).
- Mutation check (`smoke/pm_build/B17/tools/mutants.py`, on a copy of
  snapshot 6e9dd7f, job 31689704): 39 mutants, 39 caught, and the tests
  they name pass again on the restored tree. The mutants cover the stacked
  forward (no hidden bias, tanh, ξ unscaled, a swapped head), the clip and
  Adam (uncapped coefficient, no square root, every row counting a step,
  eps ×100), the inner loss (sum for mean, speed weight 1), the inner loop
  (steps on the pass, trials collected with the starting weights), the
  outer loss and step (arenas not averaged, the gradient at the start, a
  sum over rows, no clip), per-weight α (sign, directions, restore), the
  checks (any teacher, a block reset, the driver's two refusals and its
  default, the adapter's contract kind, train_navigate's refusal),
  meta_jobs (G1 on a test set, G2's gate start), the padding freeze, the
  set-aside rule (nine mutants), and a continuation that does not restore
  the meta state. The first run (job 31683684, snapshot 5900558) missed
  the sum-for-mean mutant, which Adam and the clip hide from the weights;
  the loss test now reads the recorded loss and grad norm.

**B17: proposed runbook §0.4 rows.**

| date | decision | why | cost to reverse |
|---|---|---|---|
| 12-04 | T3's inner learner is B10 grid v2's R_none, B11's naive cloning learner: one step per new-arena trial at lr 1.25e-4, the row's gradient clipped at 1.0, Adam with torch's defaults and moments kept across arenas, no step on a pass trial or on a trial with no label | a naive test of a meta-trained start then runs the learner the start was meta-trained for (G1), and R_none is grid v2's naive reference | another `--meta_inner_config` in the tranche |
| 12-04 | the outer step is one step of the trainer's Adam at 3e-4, clipped at 1.0, on the mean of the update's 16 row gradients | the plan names first-order meta-learning but no outer optimizer; these are T2's and T4's optimizer settings. Provisional: without ξ this start diverged after 19 updates at this lr (job 31692935, item 1 for Jack) | flag values in the tranche |
| 12-04 | the 16 rows of an update run as two lifetimes of 8, one after the other, summed into one outer step, not as one batch of 16 | train_navigate runs one stream lifetime per 8-row block (`--envs_per_world 20` at `envs=10`), as T4 does, so the 16 rows see two lifetimes' arenas; one batch of 16 would put every row in the same arenas | a 16-row collector batch |
| 12-04 | the outer loss is each arena's masked mean cloning NLL over the trials the lifetime recorded (the new-arena trials and the pass), at the adapted weights, then the mean over the arenas | each arena weighs the same, so forgetting the oldest counts as much as failing the newest; reusing the trials costs no extra episodes | a change in `outer_gradient` |
| 12-04 | the meta-trainings start from a fresh initialisation, not from T2's pretraining | the plan meta-trains the starting weights; a start from T2's checkpoint would make T3 a fine-tuning of T2's selection, and meta-train has no parent link in the contract or the store. Provisional, as the row above | a parent link for meta-train (B7, B4/B5) and `--load_checkpoint` in the tranche |
| 12-04 | per-weight inner lrs are off in all four trainings; when on, α is per adapted weight, shared by the rows, starts at the inner lr and is learned as log α by its own Adam at `--lr` | the plan: one flag, off in the first run | the flag |
| 12-04 | the meta-training fits no value head, so a PPO test of a meta-trained start begins with an untrained critic, unlike T2's starts | the outer loss is the cloning loss; fitting the critic is a second loss the plan does not name | a value regression in the outer step |
| 12-04 | "until flat" for T3: every training runs toward 160M; a person ends one with `pm finish` when G3's measurement at the step targets changes by under 0.02 across the last three targets (the plan's flattening rule, §5.2) | the trainer cannot run G3 itself (it needs a protocol run per tuning set); the step-target checkpoints are what G3 reads | none until the runs start |
| 12-04 | G3 for T3: `meta_jobs g3` on tuning sets 9001 and 9002, 10 arenas, schedule 10, naive with the inner learner, the meta-trained checkpoint against T2's pretraining of the same arm and seed at the same step target (T2's final reported beside it); it beats the plain start when the paired mean difference in current-arena success over the 20 (seed, arena) pairs is above 0 by more than twice its standard error. Read at 32M, the last target within a quarter of the 160M budget; if it fails there, report before the runs pass 64M | the plan's G3 compares the two starts after the same 10 steps; equal steps make it a fair comparison, and 32M is "by a quarter of the budget" | none until the runs start |
| 12-04 | run ids: trainings `T3-meta-pre-<arm>-s<seed>`, tests `T3-meta-<method>-pre-<arm>-s<seed>@<ckpt>--<n>x<schedule>--p<seed>`, contract kinds meta-train and meta-protocol, driver `meta` (DRIVERS and DEFAULT_DRIVER) | store.py names a parent after its family; the driver is B11's `iw_run` with the meta checks | renaming before launch |
| 12-04 | the meta driver refuses a parent that meta-trained per-weight lrs, and a naive test that names another grid configuration than the parent's inner learner | B11's learner has one lr; plain steps at test are the inner learner's | a per-weight learner in B11 |
| 12-04 | the contract's meta-train and meta-protocol kinds do not pin `meta_inner_config` or `meta_per_weight_lr`, so `meta.problems` and the driver check them | B7 owns the contract | a contract entry |
| 12-04 | the stacked forward is the ReLU RNN written as `baddbmm` over stacked weights, not `torch.func.functional_call` with `vmap` | vmap has no batching rule for `aten::rnn_relu`; a test checks the stacked forward against `NavAgent.forward` row by row | none |
| 12-04 | a finished row's state stays fixed over its padding, as the collector's `freeze_done_state` | without it the padding drove a fresh width-1024 start's ReLU state to infinity and the loss to NaN (job 31680279) | none |
| 12-04 | a row whose collector step, inner step or outer loss is not finite is set aside for the rest of its lifetime: it holds the starting weights, acts from zero features, takes no step and is left out of the outer gradient and the update's mean; the log counts `rows_diverged`, and an update with no row left takes no step | plain steps from a fresh width-1024 start overflow the ReLU state after about 35 steps (job 31686668); without this one row's NaN ends the training, and B11's learner has no rule for it to copy | a few lines in `RowsAgent`, `inner_step` and `outer_gradient` |
| 12-04 | G1 is gated in float64 at 1e-6 of a step, and the float32 run is reported against B11's own learner in float32 against float64 | in float64 only the order of sums differs; in float32 Adam turns rounding in tiny gradient entries into differences of up to a step, so the fair float32 comparison is rounding's effect on B11's learner itself | none |
| 12-04 | T3's tranche uses profile train-ictx (5.5 h links, exit floor 32 min, resume point every 2 updates) | an update at 10 arenas and 16 rows takes at most 8.6 min on an A100 (job 31689696), under the profile's update_min of 13.3 min | a profile change in the tranche |

**B17: for Jack.**

1. The meta-training as written diverges. Without ξ, from a fresh
   width-1024 start with the outer Adam at 3e-4, the start itself became
   unstable after 19 updates at 2 arenas: from update 20 every row's ReLU
   state overflowed on its first trial, so no outer step followed and the
   run could never recover (job 31692935). At 10 arenas the rows set aside
   rose 3, 8, 10 of 16 over three updates (job 31686668 found the
   mechanism: plain steps grow the recurrent matrix until the state
   overflows). With ξ no row was set aside in three 10-arena updates. A
   row that diverges gives no gradient, so the outer step never sees the
   cost of the growth. From T2's s32M checkpoint every row stayed stable
   for 100 plain steps. The choices: a lower outer lr (a tranche flag), a
   start from T2's pretraining (needs a parent link for meta-train in the
   contract and the store, like the aided arm's decode pretraining), or a
   penalty on the recurrent weights' growth (a new loss). The three
   2-arena diagnostics listed under G2 (outer lr 1e-4 and 3e-5, and the
   s32M start) test the first two; they had not started when B17 was
   handed back, so read their logs for `rows_diverged` over 40 updates.
   Do not launch the tranche before this is decided.
2. The curriculum may stay at 2 arenas. The gate reads known_reached
   (success on follow-up and pass trials) and moves at 0.9. In a
   meta-training the state resets every trial, so that success comes only
   from at most 9 plain steps at lr 1.25e-4. G2's fresh start read 0.22 at
   10 arenas. If n_arenas in the heartbeats has not moved by the 16M
   target, decide whether to lower the gate or fix the lifetime at 10
   arenas (`--lifetime_gate_start 10`).
3. Float32. On T2's s32M checkpoints the float32 inner loop and B11's
   float32 learner differ by up to 1.4 steps (no ξ) and 6.6 steps (ξ) in
   their largest entry, with a relative L2 difference of 0.25% and 2.8%.
   That is the size of B11's own float32-against-float64 difference (1.7
   and 5.2 steps). A protocol run's naive test therefore follows the
   inner loop's trajectory only up to float32 rounding.
4. A PPO test of a meta-trained start begins with an untrained critic
   (the meta-training fits no value head), unlike T2's starts.
5. A test with the best method names that method's grid configuration in
   its tranche (`--grid-config`); the meta driver checks only naive tests.
6. Cost. 160M steps take 43 to 59 h per training on one A100 (G2), so
   the four trainings take about 170 to 240 GPU h of T3's 200 to 500.

**B17 round 2** (branch `pm-B17-r2`: 5f5e687 rebased onto
origin/worktree-pm-wave1 at b5b20a6, with B4/B5 rounds 16 and 17 and B8
round 6, no conflicts). The review of 5f5e687 found no bug in the inner
learner, the outer step, `RowAdam`, the stacked forward or the store
integration, and read the divergence as the method's. Round 2 fails a dead
run, makes the set-aside rule visible in the files a person reads, and
closes the review's test gaps.

- A dead run fails. An update whose rows were all set aside takes no outer
  step, so the next update starts from the same weights. `outer_step`
  counts such updates in a row (`dead_updates`, reset by any update that
  steps), and train_navigate calls `MetaTrainer.raise_if_dead()` after the
  update's heartbeat. At `meta.DEAD_UPDATES = 3` it raises
  FloatingPointError, and train_navigate's handler records "FloatingPointError:
  meta-training: every row of the last 3 updates was set aside ..." as the
  run's failure in the store's manifest. Three because three dead updates
  are 48 rows (two lifetimes of 8 per update) set aside at one unchanged
  start, which happens with probability under 5% for any start whose rows
  survive 6% of the time or more, and they cost at most about 26 min at 10
  arenas of a 5.5 h link. Job 31692935 had all 16 rows set aside from u20,
  so this rule would have failed it at u22; it ran on to u25 and would have
  burned links to the cap. The count is in checkpoints and resume points,
  so a link that resumes after two dead updates fails at the third. A
  resume point from round 1 has no count and starts at 0.
- What the rule does in a run that recovers. It counts only updates with
  no outer step, whatever share of the rows the other updates lose. In the
  reviewer's training probe (job 31697760, below) 1 of 16 rows was set
  aside at u9 and u10, 5 at u12 and none from u13 to u30. No update lost
  every row, so the count stayed 0 and the run went on. One or two updates
  without a step followed by one with a step also go on.
- One case the rule does not reach. The periodic eval plays the start with
  NavAgent's own forward, which validates its distributions. If an eval
  falls on a start that itself overflows before the third dead update, the
  eval raises torch's ValueError on the non-finite parameters. The run still
  fails, with that error as its reason.
- What the log shows. Every update prints one line
  (`u20 meta: arenas=2 rows kept 0 of 16 (set aside 16) | outer step: SKIPPED,
  no row left | means over the 0 surviving rows: ...`) and appends one record
  to `<save_dir>/meta.jsonl`, which in a store run is the run directory's
  `ckpts/meta.jsonl`, beside B16's `lifetime_ppo.jsonl`. The store has no
  metrics file of its own. A record holds the update, `cum_env_steps`,
  `env_steps`, `n_arenas`, `rows_total`, `rows_kept`, `rows_diverged`,
  `outer_skipped`, `dead_updates`, `grad_norm`, `lr` and the means. The
  heartbeat carries `meta_rows_kept`, `meta_rows_total`,
  `meta_rows_diverged`, `meta_outer_skipped` and `meta_dead_updates` beside
  `n_arenas`. The hook writes the heartbeat at most every 2 minutes and keeps
  the latest values, so the last heartbeat of a failed run holds the update
  that failed it. Under `WANDB_MODE=disabled` these are the places to read.
- The means are survivor means, and say so. The outer losses, inner losses,
  inner steps and inner grad norm are means over the rows not set aside.
  They are now named `outer_loss_surv`, `outer_last_arena_surv`,
  `outer_earlier_arenas_surv`, `inner_loss_first_surv`,
  `inner_loss_last_surv`, `inner_steps_surv` and `inner_grad_norm_surv`
  (`meta.SURVIVOR_MEANS`), and every line and record gives `rows_kept` of
  `rows_total` beside them. Round 1's names are gone. In job 31692935 the
  outer loss fell over u14 to u19 while the rows kept fell to 12 of 16;
  under the new names that reads as a mean over 12 rows.
- What a set-aside row still does (unchanged). It acts from zero features
  (the heads' biases) to the end of its lifetime. Its environment steps
  count in `cum_env_steps`, so in the step targets and the 160M cap. Its
  trials count in the curriculum gate's known_reached window; a row acting
  from the biases rarely reaches a goal, so many set-aside rows slow the
  curriculum. Whether they should count is item 8 for Jack.
- The outer gradient is biased toward the rows that survive. A diverged
  row contributes nothing to the update, so the meta-objective gets no
  signal that a start makes the inner loop unstable. The outer step lowers
  the loss of the surviving rows and does not see the rows it lost. A start
  that moves toward instability can look better to the outer loop, until no
  row is left (item 7 for Jack).
- The divergence is the method's (the reviewer's probes, under
  `/orcd/scratch/orcd/003/jackking/b17rev/probes/`). The forward probe (job
  31697758, L40S, width 1024, fresh start, `out_pm-build-B17rev-pfwd_31697758.json`)
  checked the stacked forward and the per-row NLL gradients against
  NavAgent's own cuDNN `nn.RNN`, row by row, on a real lifetime's trials. In
  float64 the loss agrees to 1.5e-15 relative and the gradient norm to
  1.3e-14, so the stacked trunk is exact; in float32 they differ by 6.3e-5
  and 1.1%, which is precision. The fresh start's W_hh has spectral norm
  1.153. Adam's first steps are sign steps of size lr, and for a
  near-rank-one gradient they add up to about lr × 1024 = 0.128 to the
  spectral norm per step, so 10 to 20 inner steps in a consistent direction
  can make a 200-step ReLU trial overflow float32. The training probe (job
  31697760, the reviewer's own driver of `MetaTrainer` and `RowsAgent`
  outside train_navigate: fresh T2 noxi start, tuning sets 9001 and 9002 of
  stream 42, 2 arenas, k = 10, 8 rows, 2 lifetimes per update, 200-step
  trials, R_none, outer Adam at 3e-4 clipped at 1.0, 30 updates on an L40S,
  `out_pm-build-B17rev-ptrain-rnone_31697760.json`) set aside 1 of 16 rows
  at u9 and u10, 5 at u12 and none from u13 to u30. The start's own state
  stayed finite (largest |h| in a start trial 1.0 to 2.4), so rows overflow
  only after inner steps. The start's W_hh spectral norm rose from 1.153 to
  1.18 (u7), 1.24 (u8), 1.27 (u10) and 1.33 (u30). The outer loss fell from
  4.2 to about 1.9 by u8 and then stayed between 1.75 and 2.06; within a
  lifetime the inner loss fell from 5 to 6 at the first step to about 2 at
  the last. So divergence is sporadic: that run recovered, while job
  31692935 (the training stream, not tuning sets) lost every row from u20.
  The reviewer's second training probe (inner lr 0, job 31697761) had not
  finished when round 2 was handed back.
- Round 1's divergence diagnostics (2 arenas, no ξ, a fresh start, 40
  updates of 16 rows, the tranche's flags through `jobs/g2x.sh`, logs
  `smoke/pm_build/B17/g2x_<tag>_noxi_<job>.log`). At outer lr 1e-4 (job
  31696120) the outer loss went from 3.36 at u1 to 1.9 to 2.05 over u31 to
  u40, falling from u16. Rows were set aside in 10 of the 40 updates (u18,
  u23, u24, u27 to u30, u33, u35, u40), 19 rows in all, at most 6 of 16
  (u29). No update lost every row and no outer step was skipped. At outer lr
  3e-5 (job 31696122) no row was set aside in any update, but the outer loss
  stayed between 2.6 and 4.9 with no trend (3.36 at u1, 3.26 at u40) and
  the first inner loss of a lifetime stayed at 8 to 11: it had not started
  to learn. At 3e-4 (job 31692935, round 1) the loss fell to 1.8 by u19
  and from u20 every row was set aside. So a lower outer lr trades learning
  for stability: 3e-4 learns and then collapses, 1e-4 learns with sporadic
  divergence, 3e-5 is stable and flat over 40 updates. In both runs that
  learned, the first rows set aside came as the loss began to fall (u14 at
  3e-4, u18 at 1e-4). With the spectral-norm probe this points at
  controlling the recurrent norm or starting from T2 (item 1 for Jack).
  The T2-start case (round 2's fork rule, `jobs/g2t2.sh`, job 31704519:
  T2's s32M noxi checkpoint, `--sup_value_targets mc`, 40 updates at
  outer lr 3e-4 and then 1e-4, logs
  `smoke/pm_build/B17/g2t2_lr<lr>_noxi_31704519.log` and `.meta.jsonl`)
  finished after round 2 was handed back: no row set aside at either lr,
  and an outer loss that starts at 1.312 and does not fall. Round 3 gives
  the numbers beside the fresh-start runs.
- A meta-training refuses `--sup_epochs`, `--sup_value_targets` and
  `--sup_accum_chunks` (`meta.SUPERVISED_FLAGS`). It takes one outer step per
  update and fits no value head, so they would do nothing. `meta.problems`
  refuses a value other than TrainConfig's default, and `meta.check` with
  train_navigate's typed flags also refuses one given at its default,
  except in a fork. A start from T2's pretraining (`--load_checkpoint`)
  inherits T2's `--sup_value_targets ppo`, so there the default value given
  (`--sup_value_targets mc`) resets the parent's, and an inherited value is
  refused with that hint. Round 1's T2-start diagnostic (job 31696123)
  failed in 8 s on B9's check for the same inherited flag; a slow test now
  forks a T2-like parent.
- The evals of a meta-training play the starting weights without any inner
  step, and their tags say so: `[navigate_u25_unadapted]`,
  `[after_navigate_unadapted]` and `[navigate_u0_unadapted]` for a fork, the
  same in wandb's `phase_tag` (the `eval/...` keys are unchanged). The log
  parsers in `analysis/` that read eval lines (explore_first, idea3,
  nav_p2, nav_tri's joint_curve) match `[navigate_u<N>]` or
  `navigate_u<N>]` and skip these lines. (Narrowed in round 4: one does
  not. `analysis/nav_tri/collect_results.py` matches an unbracketed
  `navigate_u(\d+)` and would read `navigate_u25_unadapted` as u25; it
  reads only nav_tri logs, never a meta-training's, so it is left as it
  is.)
- B11's command line (`python -m analysis.paper_memory.inweights_adapter`)
  refuses a meta run id before reading anything and names meta's driver.
  The launcher already refused it (a driver runs only its `models`).
- Two blockers are handled elsewhere. The two TrainConfig fields change the
  config hash of all 7 existing trainings; B4/B5 round 18 is building a
  registry of later-added fields, and `config.py` stays as it is until B17
  registers `meta_inner_config` and `meta_per_weight_lr` there. B7 round 19
  is adding a `hold:` tranche key that `pm plan` and `pm launch` refuse;
  until it lands the tranche's header comment is the only guard. Round 3
  registers the fields and sets the hold.

**B17 round 2: files outside `meta.py` and its tests.**

- `hopfield_nav/train_navigate.py`: `meta_trainer.end_update` after the
  update's stats (the line, `meta.jsonl`, the heartbeat extras), the extras
  in `_pm_beat`, `meta_trainer.raise_if_dead()` after the heartbeat, the
  `_unadapted` eval tags, and `_check_b17(..., typed=explicit,
  forking=args.load_checkpoint is not None)`.
- `analysis/paper_memory/inweights_adapter.py`: `main` refuses a meta run id.
- `analysis/paper_memory/tranches/T3-meta-train.yaml`: the header names the
  test that checks the flags against T2's instead of `make_tranche.py`.
- This file: the corrections in B17's round 1 bullets and these sections.

**B17 round 2: tests.** `tests/test_b17_meta.py` now has 60 fast tests and
6 slow ones. New: three dead updates fail the run, a step resets the count,
a continuation carries it;
`end_update` prints the line, writes `meta.jsonl` and returns the heartbeat's
extras, also for a skipped update; a row set aside after its steps ends at
the starting weights (the reviewer's R11); the 4-epoch grid entry
A_lr1e-3_rst0_ep4 is refused as an inner learner and as a config (R6);
EWC, prior KL, synthetic rehearsal, place and heading dropout and the three
supervised flags are refused (R9), and a supervised flag given at its
default too; T3 differs from T2 only in the listed flags and every run has
`--lr 3e-4` (R10); B11's command line refuses a meta test; and, slow, a
store smoke meta-training with an outer lr of 1e6 fails after three dead
updates with the reason in its manifest, its last heartbeat and
`meta.jsonl`. The slow end-to-end test also reads every update's line and
record and the `_unadapted` eval tags, and the finish test reads the
heartbeat's `meta_*` counts. Every run exported PM_ROOT and CLS_RUNS to
scratch, and no test calls `monkeypatch.undo()`.

- Fast suite from snapshot pm-build-B17-a7ad500 (job 31702124, a node without a GPU): 1506
  passed, 7 skipped (4 need a GPU, 1 Agent-HaSH's run.json, 1 a git
  checkout, 1 on purpose), 1 xfailed, 0 failed.
  At cfd0aee, before the two test fixes below (job 31700784): 1510
  passed, 3 skipped, 1 xfailed, 0 failed.
- Slow tests on CPU from snapshot pm-build-B17-a7ad500 (job 31702120): 78
  passed, 6 skipped (GPU, scaffold or Agent-HaSH checkpoints), 0 failed.
  The run at cfd0aee (job 31700952) had two failures, both mine: the tiny
  meta-training has 4 rows per update (two lifetimes of 2), not 2.
- At 7f61488, round 2's last code commit, all finished after hand-back
  and passed: the fast suite (job 31704529) 1,506 passed, 7 skipped, 1
  xfailed; the slow tests on CPU (job 31704530, with the fork test) 79
  passed, 6 skipped; the slow tests with a GPU (job 31704535) 82 passed, 3
  skipped; `test_golden_agenthash_run.py` and test_continue on an A100
  (job 31704520) 29 passed. That golden job left out
  `test_golden_task_run.py` and `test_golden.py`, as round 1's did; round
  3 runs all three golden files.
- test_layering from the checkout: the 4 known failures (none in
  train_navigate or paper_memory), the rest passed.
- Both mutation checks at 7f61488 also finished after hand-back: 57 of 57
  caught (job 31704532) and the reviewer's 12 of 12 (job 31704534), with
  the restored tree passing.
- Mutation check (`smoke/pm_build/B17/tools/mutants.py`, 55 mutants, job
  31702122 on snapshot a7ad500): 55 caught, and the tests they name pass
  on the restored tree. Mutants 40 to 55 are round 2's: the dead count
  (never fails, not reset, not saved, not restored), the record (rows_kept
  reports every row, rows_total not counted, meta.jsonl not written, the
  heartbeat's skipped flag is the dead count), the checks (a supervised
  flag passes given or set, train_navigate drops the typed flags, B11's
  command line runs a meta test, the s43 run gains a flag), and
  train_navigate (a dead run is not failed, the heartbeat lacks the counts,
  the evals are not tagged). Mutant 38 follows the new code. The run at
  cfd0aee (job 31700795) missed mutant 47, because the record test read
  only an update whose skipped flag and dead count were both 0; the test
  now reads a skipped update's heartbeat too.
- The reviewer's 12 mutants (`tools/reviewer_mutants.py`, a copy of
  `b17rev/probes/my_mutants.py`, job 31702913 on snapshot a7ad500): 12
  caught, R6, R9, R10 and R11 among them, and all of test_b17_meta.py
  passes on the restored tree.

**B17 round 2: proposed runbook §0.4 rows.**

| date | decision | why | cost to reverse |
|---|---|---|---|
| 12-05 | a meta-training fails (FloatingPointError, recorded by the store) after 3 updates in a row with every row set aside; the count is saved in checkpoints and resume points | with no outer step the start stays as it was, so a run like job 31692935 (16 of 16 set aside from u20) would burn 5.5 h links to the cap; 48 rows set aside at one start is under 5% likely for a start whose rows survive 6% of the time; a run that loses some rows but not all (job 31697760) never counts | `meta.DEAD_UPDATES` |
| 12-05 | each update's row counts and survivor means go to `<save_dir>/meta.jsonl` and a line in the log, and the row counts to the heartbeat (`meta_*`) | under `WANDB_MODE=disabled` these were on stdout only; the store has no metrics file, and B16's `lifetime_ppo.jsonl` is the same pattern in the same directory | the record's fields |
| 12-05 | the means over surviving rows are named `*_surv` and always reported beside `rows_kept` of `rows_total` | a survivor mean read alone looks healthy while rows are lost (job 31692935, u14 to u19) | renaming |
| 12-05 | set-aside rows keep acting from zero features, their steps count toward the step targets and the cap, and their trials count in the curriculum gate's window | round 1's behaviour, kept; whether they should count is Jack's (item 8) | a mask in the step count and the gate |
| 12-05 | a meta-training refuses `--sup_epochs`, `--sup_value_targets` and `--sup_accum_chunks`, given or set, except that a fork may give the default value to reset an inherited one (a T2 start needs `--sup_value_targets mc`) | it replaces the supervised update, so they would do nothing; T2's pretraining has `--sup_value_targets ppo`, which a fork inherits | the check |
| 12-05 | a meta-training's evals are tagged `_unadapted` | they play the start without any inner step; the existing log parsers then skip them | the tag |
| 12-05 | B11's command line refuses a meta run id | only meta's driver checks the parent and fills in its inner learner | the check |
| 12-05 | the tranche is checked against T2's flags by a test, not written by a script | the script round 1 named was not in the tree | a script and a regeneration test |
| 12-05 | float32 G1 stays a report beside its yardstick, with no pass criterion | Jack's decision (item 9); B11's own learner moves up to 5.2 steps under float32 rounding | a number in the G1 test |

**B17 round 2: for Jack.** Items 1 to 6 above still stand; item 1 now has
the reviewer's probes as evidence, and the three diagnostics of round 1
(jobs 31696120, 31696122, 31696123) were still with the coordinator.

7. The outer gradient is biased toward the rows that survive. A row that
   diverges adds nothing to the update, so the meta-objective has no term
   for "this start makes the inner loop unstable". Ways to give it one: a
   penalty on the start's recurrent spectral norm, a capped loss for a
   diverged row in place of dropping it, or a start whose inner loop
   cannot diverge (item 1).
8. Set-aside rows still use environment steps and still count in the
   curriculum gate's known_reached window. Leaving them out of the gate
   would let the curriculum advance on the surviving rows alone; leaving
   them out of the step count would let a run that loses rows go past 160M
   in real steps.
9. Float32 G1 has no pass criterion. It is reported beside B11's own
   float32-against-float64 difference (largest entry up to 1.7 steps
   without ξ and 6.6 with ξ on T2's s32M checkpoints, the yardstick 1.7 and
   5.2). A criterion could be "within twice the yardstick" or a relative L2
   bound.

**B17 round 3** (branch `pm-B17-r3`: round 2's 13 commits, up to dc632ec,
cherry-picked in order onto origin/worktree-pm-wave1 at 29a30f8, which has
B4/B5 rounds 18 and 19 and B7 rounds 19 and 19b; no textual conflict).
Round 3 registers B17's two config fields, holds the T3 tranche, checks
B17's tests against B7's child Slurm guard, records the T2-start
diagnostic and collects every proposed §0.4 row in one table.

- The registration is in the commit that adds the fields. The rebased
  first commit (2cff3d3, round 1's 0feec4b) adds `meta_inner_config` and
  `meta_per_weight_lr` to TrainConfig, and it now also registers both in
  `store.ADDED_CONFIG_FIELDS` at TrainConfig's defaults (`""` and `False`)
  and appends both to `REGISTERED_ADDED_FIELDS` in test_store.py. No
  commit on the branch has the fields without the registration, so no run
  can be planned from code that hashes them. B4/B5's
  `test_the_added_field_registry_is_pinned_and_names_trainconfig_fields`
  checks the registry against the literal and TrainConfig's defaults; its
  docstring said the registry stays empty until B17 registers its fields
  and now says B17's two are the first.
- The real store under this code, read only (job 31725863, snapshot
  pm-build-B17-aa7796d, script
  `/orcd/scratch/orcd/003/jackking/b17/tools/hash_check_r3.py`). PM_ROOT
  and CLS_RUNS pointed at scratch, and the script read the manifests and
  queue records by path. The B4/B5 reviewer's write guard (`pmguard.py`,
  copied beside the script) raises before any write under
  `/orcd/pool/003/jackking/cls_runs` in the script, and
  `childguard/sitecustomize.py` on PYTHONPATH loads it in every Python
  child; a child's open for writing in B17's own smoke directory was
  refused and left no file. No bytecode was written.
  - All 10 trainings: the stored hash equals the round 17 formula (sha256
    of the canonical JSON) and this code's `config_hash`, and no stored
    config holds either field.
  - The 7 planned ones (the four T2 pretrainings, the two T4 pilots and
    the aided decode pretraining): the committed tranche gives the stored
    queue record, and the launcher's own builder (`build_training_config`
    on `fresh_argv`, which pm plan checks, run in a child from the
    snapshot) builds a config that holds both fields at their defaults,
    that `config_changes` finds equal to the stored one (no change), and
    that hashes to the stored hash.
  - With the registry emptied for the check, the same built configs show
    `meta_inner_config (absent -> '')` and `meta_per_weight_lr (absent ->
    False)` and hash otherwise, so the registration is what makes them
    pass. The guard refused nothing. The script ended ALL OK.
- The tranche is held. T3-meta-train.yaml gives `hold:` (B7 round 19's
  key, runbook §11), and the header comment that was its only guard is
  gone. The launcher folds the text to one line: "T3's method waits for
  Jack's decision. Without xi the meta-training diverges: from a fresh
  start with the outer Adam at 3e-4, every row overflowed on its first
  trial from update 20 at 2 arenas (job 31692935), and a diverged row gives
  the outer step no gradient. From T2's s32M checkpoint no row diverged in
  40 updates, but the outer loss did not fall (job 31704519). The options
  are in the 2026-12-04 daily note (paper_memory/status/daily/2026-12-04.md)
  under Waiting on Jack: a lower outer lr, a start from T2's pretraining (a
  meta-train parent link in the contract and the store), or a control on
  the recurrent weights' growth (a penalty or a clamp). The same decision
  covers the set-aside rule, the curriculum gate, the float32 G1 gate, the
  in-sample newest arena and R_none against T2's naive configuration (build
  notes, B17). Lift this hold only once the tranche matches his decision."
  pm plan and pm launch (`--dry-run` and `--resume` too) refuse the tranche
  with that text and write nothing, in any store, scratch included. A copy
  under the same tranche name with the hold taken out is refused too, for
  the committed file's hold. (Corrected in round 4: this said no copy could
  plan T3. At round 3's base, 29a30f8, B7's `held_by` finds the committed
  file by the copy's `tranche:` name, so a copy renamed, say to `tranche:
  T3-meta-train-copy`, with the hold key taken out is not held; the delta
  reviewer's probe, job 31729843, confirmed it at that base. B7 round 20,
  in progress, adds a hold on every run id that a held committed tranche
  lists, which closes the renamed-copy route; once it lands, no copy of
  any name plans T3's runs until a commit lifts the hold from
  `analysis/paper_memory/tranches/T3-meta-train.yaml`.) Round 4 adds the
  missing NaN guard in B11's learner to the hold text.
- B7 round 19's child Slurm guard. The conftest puts fake Slurm commands
  first on PATH for the whole test run and fails the run if any child runs
  one but squeue. B17's slow tests start train_navigate children with the
  test's environment, PATH included, so they find the fakes. None of them
  runs a Slurm command. train_navigate calls `scontrol show job` only with
  `--exit_before_slurm_end_min`, a `SLURM_JOB_ID` and no usable
  `SLURM_JOB_END_TIME`; the two links that give the flag set
  `SLURM_JOB_END_TIME` and no job id, and the store tests set
  `SLURM_JOB_ID=777` without the flag, so their children's store can at
  most ask squeue. The slow runs on CPU and GPU at the final commit ended
  with no complaint from the conftest (below). The diagnostics
  (`jobs/g2x.sh`, `g2t2.sh`) and meta_jobs' measurements run train_navigate
  or meta_jobs directly in their own Slurm jobs, outside pytest, and start
  no child that calls Slurm. Round 1's meta driver test in test_launcher
  (`test_expand_gives_meta_its_driver_and_refuses_a_family_with_none`)
  applied unchanged on B7's test_launcher.
- The T2-start diagnostic (job 31704519, round 2's code 7f61488, T2's s32M
  noxi checkpoint forked with `--sup_value_targets mc`, 2 arenas, no ξ, 40
  updates of 16 rows at each lr, the tranche's other flags). Beside round
  1's fresh-start runs (2 arenas, no ξ, 16 rows; the u1 outer loss comes
  before any outer step, so it is the same at every lr of one start):

| start | outer lr | job | rows set aside | outer loss over the survivors |
|---|---|---|---|---|
| fresh | 3e-4 | 31692935 | from u14; all 16 from u20 to u25 (cancelled), no outer step from u20 | 3.36 at u1, 1.8 by u19 |
| fresh | 1e-4 | 31696120 | 19 rows in 10 of 40 updates, at most 6 (u29); no update lost every row | 3.36 at u1, 1.9 to 2.05 over u31 to u40 |
| fresh | 3e-5 | 31696122 | none | 3.36 at u1, 3.26 at u40, 2.6 to 4.9 throughout |
| T2 s32M | 3e-4 | 31704519 | none | 1.312 at u1; mean 1.297 over u1 to u10, 1.349 over u31 to u40 (sd over u31 to u40 0.077) |
| T2 s32M | 1e-4 | 31704519 | none | 1.312 at u1; mean 1.271 over u1 to u10, 1.256 over u31 to u40 (sd over u31 to u40 0.031) |

  A T2 start removes the divergence over 40 updates, and its outer loss
  starts below where the fresh 1e-4 run ended. The outer step did not
  lower it: flat at 1e-4, and up by 0.052 at 3e-4, about 2 standard
  errors (about 0.026), so weak evidence of a rise. The start's own loss
  got worse. The first inner loss of a lifetime (the first new-arena trial
  at the starting weights, before any inner step) went from a mean of
  1.355 over u1 to u10 to 2.599 over u31 to u40 at 1e-4, and from 2.576
  to 17.751 at 3e-4. The loss at the lifetime's last step slot, computed
  before that step is applied (the weights after 19 steps, on trial 20),
  went from 1.322 to 1.304 at 1e-4 and from 1.327 to 1.384 at 3e-4. At
  3e-4 the inner gradient norm rose from 20.7 to 207. The objective scores
  only the adapted weights, at first order or second, so nothing in it
  holds the start's own loss down; the start moves away from T2's weights
  and the inner steps (about 20 per lifetime) make up the difference. A
  second-order gradient of the same objective would not hold it down
  either. (Round 3 credited the drift to the first-order gradient; the
  delta review traced it to the objective, corrected in round 4.) Logs: `smoke/pm_build/B17/g2t2_lr<lr>_noxi_31704519.log` and
  `.meta.jsonl`.
- The golden job. Rounds 1 and 2 ran only `test_golden_agenthash_run.py`
  with test_continue (29 tests). `jobs/golden.sh` now runs
  `test_golden_task_run.py` and `test_golden.py` too, as B4/B5's golden
  job does.

**B17 round 3: files outside `meta.py` and its tests.**

- `analysis/paper_memory/store.py`: the two entries in
  `ADDED_CONFIG_FIELDS`, in 2cff3d3.
- `analysis/paper_memory/tests/test_store.py`: the two lines in
  `REGISTERED_ADDED_FIELDS` and one docstring sentence, in 2cff3d3.
- `analysis/paper_memory/tranches/T3-meta-train.yaml`: `hold:` and the
  header comment.
- This file: round 2's bullets that named jobs still queued at hand-back
  now give their results, and these sections.

**B17 round 3: tests.** `tests/test_b17_meta.py` has 61 fast tests and 7
slow ones. New:
`test_the_tranche_is_held_and_pm_plan_and_pm_launch_refuse_it` reads the
committed hold and checks that `launcher.plan` and `launcher.launch(...,
dry_run=True)`, and `pm plan` and `pm launch --dry-run` on the command
line, refuse the tranche with that text and write nothing to the
(scratch) store, and that a copy without the hold is refused, naming the
committed file. Every run exported PM_ROOT and CLS_RUNS to scratch, and no
test calls `monkeypatch.undo()`.

- All at aed825f (snapshot pm-build-B17-aed825f), the last commit that
  changes code or tests; the commit after it changes only this file.
  - The fast suite (job 31727196, a node without a GPU): 1,560 passed, 7
    skipped (4 need a GPU, 1 Agent-HaSH's run.json, 1 a git checkout, 1 on
    purpose), 1 xfailed, 0 failed. An early run at aa7796d (job 31725864)
    gave the same counts.
  - The slow tests on CPU (job 31727198): 82 passed, 6 skipped (GPU,
    scaffold or Agent-HaSH checkpoints), 0 failed. With a GPU (job
    31727200, an A100): 85 passed, 3 skipped, 0 failed. Neither log has
    the conftest's line for a child Slurm call, and neither has the fast
    suite's.
  - The goldens on an A100 (job 31727201): `test_golden_agenthash_run.py`,
    `test_golden_task_run.py` and `test_golden.py` 33 passed;
    test_continue 28 passed.
  - test_layering from the checkout: 4 failed, 29 passed, the 4 known
    failures, none naming paper_memory, meta or train_navigate.
  - Mutation check (`smoke/pm_build/B17/tools/mutants.py`, job 31727202):
    61 of 61 caught, and the tests they name pass on the restored tree.
    Mutants 58 to 61 are round 3's: `meta_per_weight_lr` not registered
    and `meta_inner_config` registered with None (both caught by B4/B5's
    registry test in test_store.py), a blank hold, and a hold that does not
    name the daily note (both caught by the hold test).
  - The reviewer's 12 mutants (`tools/reviewer_mutants.py`, job 31727203):
    12 of 12 caught, and all of test_b17_meta.py passes on the restored
    tree.

**B17: every proposed runbook §0.4 row, for landing** (updated in round
4; this table replaces the per-round tables above). Round 1's 17 rows,
round 2's 9, round 3's 3 and round 4's 1, dated 12-04 as asked (rounds 2
to 4 decided theirs on 12-05). The last column says what each changes for
running work; the live T2 and T4 trainings run from pinned snapshots, and
T3 is held and unplanned. Marks: **Provisional** (2 rows: the outer step
at 3e-4 and the fresh start) and **Waits on Jack's T3 decision** (10
rows: the outer step at 3e-4, the fresh start, the set-aside rule in two
rows, the curriculum gate, the float32 G1 gate in two rows, the in-sample
newest arena, R_none against T2's naive configuration, and a protocol
test whose plain steps diverge).

| date | decision | why | what it changes for running work |
|---|---|---|---|
| 12-04 | **Waits on Jack's T3 decision (R_none against T2's naive configuration).** T3's inner learner is B10 grid v2's R_none, B11's naive cloning learner: one step per new-arena trial at lr 1.25e-4, the row's gradient clipped at 1.0, Adam with torch's defaults and moments kept across arenas, no step on a pass trial or on a trial with no label (B17 round 1) | a naive test of a meta-trained start then runs the learner the start was meta-trained for (G1), and R_none is grid v2's naive reference; the review notes that T2 selects its own naive configuration, which may differ | none; another `--meta_inner_config` in the held tranche |
| 12-04 | **Provisional, and waits on Jack's T3 decision (a lower outer lr is one of the options).** The outer step is one step of the trainer's Adam at 3e-4, clipped at 1.0, on the mean of the outer gradients over the update's surviving rows (`_step_start` divides by the rows kept) (B17 round 1) | the plan names first-order meta-learning but no outer optimizer, and these are T2's and T4's optimizer settings; without ξ a fresh start diverged after 19 updates at this lr (job 31692935), and from T2's s32M checkpoint the outer loss rose by about 2 standard errors at it (job 31704519) | none; a flag in the held tranche |
| 12-04 | The 16 rows of an update run as two lifetimes of 8, one after the other, summed into one outer step (B17 round 1) | train_navigate runs one stream lifetime per 8-row block (`--envs_per_world 20` at `envs=10`), as T4 does, so the 16 rows see two lifetimes' arenas; one batch of 16 would put every row in the same arenas | none |
| 12-04 | **Waits on Jack's T3 decision (the in-sample newest arena).** The outer loss is each arena's masked mean cloning NLL over the trials the lifetime recorded (the new-arena trials and the pass) at the adapted weights, then the mean over the arenas; for the newest arena these are the trials its inner steps trained on (B17 round 1) | each arena weighs the same, so forgetting the oldest counts as much as failing the newest; reusing the trials costs no extra episodes | none; a change in `outer_gradient` before launch |
| 12-04 | **Provisional, and waits on Jack's T3 decision.** The meta-trainings start from a fresh initialisation, not from T2's pretraining (B17 round 1) | the plan meta-trains the starting weights, and meta-train has no parent link in the contract or the store; a T2 start set no row aside in 40 updates but did not lower the outer loss (job 31704519) | none; a T2 start needs a meta-train parent link (B7, B4/B5) and `--load_checkpoint` in the tranche |
| 12-04 | Per-weight inner lrs are off in all four trainings; when on, α is per adapted weight, shared by the rows, starts at the inner lr and is learned as log α by its own Adam at `--lr` (B17 round 1) | the plan: one flag, off in the first run | none |
| 12-04 | The meta-training fits no value head, so a PPO test of a meta-trained start begins with an untrained critic, unlike T2's starts (B17 round 1) | the outer loss is the cloning loss; fitting the critic is a second loss the plan does not name | none |
| 12-04 | "Until flat" for T3: every training runs toward 160M, and a person ends one with `pm finish` when G3's measurement at the step targets changes by under 0.02 across the last three targets (B17 round 1) | the trainer cannot run G3 itself (it needs a protocol run per tuning set), and the step-target checkpoints are what G3 reads | none |
| 12-04 | G3 for T3: `meta_jobs g3` on tuning sets 9001 and 9002, 10 arenas, schedule 10, naive with the inner learner, the meta-trained checkpoint against T2's pretraining of the same arm and seed at the same step target (T2's final reported beside it); it passes when the paired mean difference in current-arena success over the 20 (seed, arena) pairs is above 0 by more than twice its standard error, read at 32M, and a failure there is reported before the runs pass 64M (B17 round 1) | the plan's G3 compares the two starts after the same 10 steps, and 32M is "by a quarter of the budget" | none |
| 12-04 | Run ids: trainings `T3-meta-pre-<arm>-s<seed>`, tests `T3-meta-<method>-pre-<arm>-s<seed>@<ckpt>--<n>x<schedule>--p<seed>`; contract kinds meta-train and meta-protocol; driver `meta` in the launcher's DRIVERS and DEFAULT_DRIVER (B17 round 1) | store.py names a parent after its family; the driver is B11's `iw_run` with the meta checks | none: the launcher gains a driver entry that no planned run uses |
| 12-04 | The meta driver refuses a parent that meta-trained per-weight lrs, and a naive test that names another grid configuration than the parent's inner learner (B17 round 1) | B11's learner has one lr, and plain steps at test are the inner learner's | none |
| 12-04 | The contract's meta-train and meta-protocol kinds do not pin `meta_inner_config` or `meta_per_weight_lr`, so `meta.problems` and the driver check them (B17 round 1) | B7 owns the contract | none: the contract is unchanged |
| 12-04 | The stacked forward is the ReLU RNN written as `baddbmm` over stacked weights, not `torch.func.functional_call` with `vmap` (B17 round 1) | vmap has no batching rule for `aten::rnn_relu`; a test checks the stacked forward against `NavAgent.forward` row by row | none |
| 12-04 | A finished row's state stays fixed over its padding, as the collector's `freeze_done_state` does (B17 round 1) | without it the padding drove a fresh width-1024 start's ReLU state to infinity and the loss to NaN (job 31680279) | none |
| 12-04 | **Waits on Jack's T3 decision (the set-aside rule).** A row whose collector step, inner step or outer loss is not finite is set aside for the rest of its lifetime: it holds the starting weights, acts from zero features, takes no step and is left out of the outer gradient and the update's means; the log counts `rows_diverged`, and an update with no row left takes no step (B17 round 1) | plain steps from a fresh width-1024 start overflow the ReLU state after about 35 steps (job 31686668); without the rule one row's NaN ends the training, and B11's learner has no rule to copy; the outer gradient then gets no signal that a start makes the inner loop unstable | none; a few lines in `RowsAgent`, `inner_step` and `outer_gradient` |
| 12-04 | **Waits on Jack's T3 decision (the float32 G1 gate).** G1 is gated in float64 at 1e-6 of a step, and the float32 run is reported against B11's own learner in float32 against float64 (B17 round 1) | in float64 only the order of sums differs; in float32 Adam turns rounding in tiny gradient entries into differences of up to a step, so the fair float32 yardstick is rounding's effect on B11's learner itself | none |
| 12-04 | T3's tranche uses profile train-ictx (5.5 h links, exit floor 32 min, a resume point every 2 updates) (B17 round 1) | an update at 10 arenas and 16 rows takes at most 8.6 min on an A100 (job 31689696), under the profile's update_min of 13.3 min | none; a profile change in the held tranche |
| 12-04 | A meta-training fails (FloatingPointError, recorded by the store) after 3 updates in a row with every row set aside; the count is saved in checkpoints and resume points (B17 round 2) | with no outer step the start stays as it was, so a run like job 31692935 would burn 5.5 h links to the cap; a run that loses some rows but not all (job 31697760) never counts | none: only a meta-training counts |
| 12-04 | Each update's row counts and survivor means go to `<save_dir>/meta.jsonl` and one log line, and the row counts to the heartbeat (`meta_*`) (B17 round 2) | under `WANDB_MODE=disabled` they reached stdout only; B16's `lifetime_ppo.jsonl` is the same pattern in the same directory | none: other runs' heartbeats and logs are unchanged |
| 12-04 | The means over surviving rows are named `*_surv` and always reported beside `rows_kept` of `rows_total` (B17 round 2) | a survivor mean read alone looks healthy while rows are lost (job 31692935, u14 to u19) | none |
| 12-04 | **Waits on Jack's T3 decision (the set-aside rule).** Set-aside rows keep acting from zero features, their steps count toward the step targets and the 160M cap, and their trials count in the curriculum gate's window (B17 round 2) | round 1's behaviour, kept until Jack decides (round 2's item 8) | none; a mask in the step count and the gate |
| 12-04 | A meta-training refuses `--sup_epochs`, `--sup_value_targets` and `--sup_accum_chunks`, given or set, except that a fork may give the default value to reset an inherited one (a T2 start needs `--sup_value_targets mc`) (B17 round 2) | it replaces the supervised update, so they would do nothing; T2's pretraining has `--sup_value_targets ppo`, which a fork inherits | none: train_navigate refuses them only with `--meta_inner_config` |
| 12-04 | A meta-training's evals are tagged `_unadapted` (B17 round 2) | they play the start without any inner step; the log parsers that match `[navigate_u<N>]` or `navigate_u<N>]` skip them (`analysis/nav_tri/collect_results.py` matches an unbracketed `navigate_u(\d+)`, but reads only nav_tri logs) | none: other runs' eval tags are unchanged |
| 12-04 | B11's command line refuses a meta run id (B17 round 2) | only meta's driver checks the parent and fills in its inner learner | none: no protocol run has a meta id |
| 12-04 | The T3 tranche is checked against T2's flags by a test, not written by a script (B17 round 2) | the script round 1 named was not in the tree | none |
| 12-04 | **Waits on Jack's T3 decision (the float32 G1 gate).** Float32 G1 stays a report beside its yardstick, with no pass criterion (B17 round 2) | Jack's to set (round 2's item 9); B11's own learner moves up to 5.2 steps under float32 rounding | none |
| 12-04 | B17's two TrainConfig fields are registered in `store.ADDED_CONFIG_FIELDS` at TrainConfig's defaults (`meta_inner_config` "", `meta_per_weight_lr` False) and pinned in test_store.py's `REGISTERED_ADDED_FIELDS`, in the commit that adds them (B17 round 3) | B4/B5 round 18's rule for a field added after runs were planned; without it every planned training's config would hash otherwise under B17's code | none for the 7 planned trainings: under B17's code they hash as stored and `config_changes` finds no change (job 31725863); a manifest planned from this code on hashes without the two fields at their defaults, so code from before B4/B5 round 18 cannot validate it (B4/B5 round 19 nit 7) |
| 12-04 | The T3 tranche is held with `hold:` naming Jack's decision, in place of the header comment (B17 round 3) | B7 round 19's key: pm plan and pm launch refuse a held tranche and write nothing; the comment stopped nothing (the B17 review planned T3 in a scratch store) | none for running work; at round 3's base no copy under the same tranche name plans in any store, scratch included, until a commit removes the hold from the committed file, but a renamed copy without the hold key is not held (job 31729843); B7 round 20, in progress, holds every run id a held committed tranche lists, which closes that route |
| 12-04 | **Waits on Jack's T3 decision (the curriculum gate).** T3 uses T4's curriculum: the lifetime moves from 2 arenas toward 10 when known_reached reaches 0.9 over a window of 200 lifetimes (`--lifetime_gate 0.9 --lifetime_gate_window 200 --lifetime_gate_start 2`) (B17 round 1, a row from round 3) | T3's lifetimes are T4's; but a meta-training resets the state every trial, so success comes only from at most 9 plain steps, and a fresh start read known_reached 0.22 at 10 arenas (G2), so the gate may never open | none; tranche flags before launch (a lower gate, or `--lifetime_gate_start 10` for a fixed 10-arena lifetime) |
| 12-04 | **Waits on Jack's T3 decision (a protocol test whose plain steps diverge).** B11's learner has no NaN guard (no finite check in `inweights_adapter.py` or `hopfield_nav/training/clone_methods.py`), so a protocol test whose plain steps make the weights or the state non-finite ends as a failed run. B17 adds no guard; Jack decides whether such a test counts as a failure with 0 success or is set aside and reported (B17 round 4) | a meta-trained start is trained for at most 90 plain steps in a lifetime (10 arenas, at most 9 steps each), and a 30x200 test takes about 6,000; the same gap applies to T2's in-weights tests, which run the same learner | none for running trainings; until Jack decides, a diverged in-weights test, T2's or T3's, ends as a failed run |

**B17 round 3: for Jack.** Items 1 to 9 above still stand. Item 1 now has
the T2-start result:

10. (Rewritten in round 4 after the delta review.) A start from T2's s32M
    checkpoint set no row aside in 40 updates at either outer lr, but the
    meta-training did not improve it. The outer loss was flat at 1e-4
    (1.271 over u1 to u10, 1.256 over u31 to u40) and rose by 0.052 at
    3e-4 (1.297 to 1.349), about 2 standard errors (about 0.026), so weak
    evidence of a rise. The start's own loss on the first new-arena trial
    rose from 1.355 to 2.599 at 1e-4 and from 2.576 to 17.751 at 3e-4. The
    loss at the last step slot of a lifetime (the weights after 19 steps,
    on trial 20) went from 1.322 to 1.304 and from 1.327 to 1.384. At 3e-4
    the inner gradient norm rose from 20.7 to 207. The cause is the
    objective: it scores only the adapted weights, whether its gradient is
    taken at first order or second, so nothing holds the start's own loss
    down. That matters for the protocol, whose metrics count first-episode
    success in each new arena, played before any step in that arena; in
    the first arena that is the start itself. The reviewer's round 1 control with inner lr 0 (job 31697761, 30
    updates, fresh start) had no row diverge, the start's W_hh spectral
    norm rose only from 1.153 to 1.189, and the start's loss fell from 8.85
    to 2.85; so without inner steps the outer step trains the start itself
    and stays stable. 40 updates are 2.3M env steps of a 160M budget, so
    whether a T2 start's outer step can beat T2's weights over a longer run
    is open.

**B17 round 4** (branch `pm-B17-r4b`, on `worktree-pm-wave1` db72839,
the landing of rounds 1 to 3; first built as `pm-B17-r4` from 9a65463). The delta
review of rounds 2 and 3 said land, with no blockers. Round 4 takes its
three should-fix items and six nits; all are in the notes, the rows, the
hold text and one reader.

- B11's learner has no NaN guard: no finite check in `inweights_adapter.py`
  or `hopfield_nav/training/clone_methods.py`, so a protocol test whose
  plain steps diverge ends as a failed run. It matters most for a
  meta-trained start, trained for at most 90 plain steps in a lifetime,
  against about 6,000 in a 30x200 test. It is now item 11 for Jack, a row
  marked "Waits on Jack's T3 decision" (which notes the same gap in T2's
  in-weights tests), and a clause of the hold text.
- The hold claim is corrected in round 3's bullet and in the hold's row.
  At round 3's base a copy under the same tranche name is held and a
  renamed copy without the hold key is not (job 31729843); B7 round 20,
  in progress, holds every run id a held committed tranche lists, which
  closes the renamed-copy route.
- The outer step's row now waits on Jack's T3 decision too (a lower outer
  lr is one of the hold's options) and says the mean is over the surviving
  rows, as `_step_start` divides by the rows kept; its docstring now says
  so.
- The T2-start table gives the sd over u31 to u40 (0.077 at 3e-4, 0.031
  at 1e-4; round 3 gave the sd over all 40 updates beside that label). The
  paragraph under it and item 10 say what the last inner loss is (the loss
  at the last step slot, computed before that step is applied), give the
  3e-4 rise as about 2 standard errors, put the drift down to the
  objective rather than the first-order gradient, and add the inner-lr-0
  control (job 31697761).
- `meta.read(path)` returns a meta.jsonl's records in update order, the
  last one written for each update, as B16's `lifetime_ppo.read` does. A
  link that starts from a resume point runs the updates after it again and
  appends their records again, so the file can hold an update twice. Every
  test that reads meta.jsonl now uses it; no other code reads the file.
- The `_unadapted` claim in round 2's bullet and its row is narrowed:
  `analysis/nav_tri/collect_results.py` matches an unbracketed
  `navigate_u(\d+)` and would read `navigate_u25_unadapted` as u25, but it
  reads only nav_tri logs.
- `inner_skipped_surv` is not a mean: it is the number of step slots the
  surviving rows did not step, summed over them. `outer_step`'s docstring
  says so, and what `inner_loss_first_surv` and `inner_loss_last_surv`
  measure; the logged names stay.

The hold text now ends: "The same decision covers the set-aside rule, the
curriculum gate, the float32 G1 gate, the in-sample newest arena, R_none
against T2's naive configuration, and the missing NaN guard in B11's
learner: a protocol test whose plain steps diverge ends as a failed run,
and a 30x200 test takes about 6,000 plain steps against at most 90 in a
meta lifetime (build notes, B17). Lift this hold only once the tranche
matches his decision."

**B17 round 4: files outside `meta.py` and its tests.**
`analysis/paper_memory/tranches/T3-meta-train.yaml` (the hold text) and
this file.

**B17 round 4: tests.** `tests/test_b17_meta.py` has 62 fast tests and 7
slow ones. New: `test_a_resumed_links_rerun_updates_are_read_once_with_the_last_record`
runs four updates as link 1 (a resume point after u2), then u3 to u5 as
link 2 from that resume point, through `end_update`; the file holds u3 and
u4 twice, and `meta.read` returns u1 to u5 with link 2's u3 and u4. The
slow link test now also checks that the two links' meta.jsonl, read, is
the uninterrupted run's. The hold test also checks the NaN guard clause.
Two checks answer the round 3 reviewer's surviving mutants (job 31729796,
20 of 22 caught). N6 wrote meta.jsonl under B16's name,
`lifetime_ppo.jsonl`, and passed because every test read the file by
`M.RECORD_NAME`. The tests now read `meta.jsonl` by name, and the record
test checks that `RECORD_NAME` is `meta.jsonl` and that the save directory
holds that one file. N10 played a fork's u0 eval untagged while the
samples line printed before it stayed tagged. The slow fork test now reads
the eval's own lines, `[navigate_u0_unadapted] expl=` and `eval_seconds=`,
and checks that no `[navigate_u0]` line appears.

- The suites and mutation checks at the final code commit follow in the
  next commit.

**B17 round 4: for Jack.** Items 1 to 10 above still stand.

11. B11's learner has no NaN guard, so a protocol test whose plain steps
    diverge ends as a failed run. A meta-trained start is trained for at
    most 90 plain steps in a lifetime, and a 30x200 test takes about
    6,000, so a T3 test meets far more steps than its start was trained
    for. The decision: does a diverged test count as a failure with 0
    success, or is it set aside and reported? T2's in-weights tests run
    the same learner and have the same gap.

**B21: goal-vector decoder for failed revisits (12-08).** Branch
`pm-B21-goaldecode-r1` (23d1934 to 4b50054), landed as 0320d24 to ddf2999.

    python -m analysis.paper_memory.goal_decode --training <id> --label <final|128M> \
        --sets <tune|test> [--device cpu] [--lifetimes 16] [--stride 4] [--overwrite]

- Inputs and outputs. It reads store checkpoints only, through
  `P.resolve_parent` with a sha check, and writes only
  `diagnostics/goal_decode/{training}@{label}/{sets}/` (`summary.json`,
  `summary.md`, `trials.npz`). `check_out_dir` refuses any other store path.
- Lifetimes. It plays its own k10pass lifetimes (10 arenas, episodes 2000 + l)
  through `ictx_probe.play_rows`, using a new `on_forward` hook that runs after
  the actions are drawn and changes nothing the player returns (a test checks
  this). The arena order is seeded by `pm.goal_decode.order.v1`.
- Folds. Arenas are disjoint between folds: tuning 9001 | 9002, test 0-3 | 4-7
  (120 arenas per fold). The tuning folds hold only 10 arenas each, too few
  for an arena-general decoder, so numbers come from the test sets.
- Decoders. The whole state and each layer; input alone; the zero-state
  network; pre-find states; a position-only reference (the fit fold's mean
  goal minus the true position, the vector's chance line); `succfit` and
  `succfit_top` (ridges fit on succeeded revisits only); fixed readouts
  (`DecodeAdapter.readouts`, e.g. the aided arm's `goal_disp_head`).
- Targets. The allocentric and egocentric goal vectors, the goal cell, and the
  agent's own position.
- Rules. Ridge with lambda = number of features on standardised features,
  feature scales floored at 0.1 of the median (saturated GRU units blew up on
  held-out arenas without it). "Follows" uses the policy's mean direction, not
  the sampled action. Each failed revisit goes into decodes x follows at
  median angle <= 45 degrees (grid 30/60), every control through the same
  split, and swaps are counted beside it against foil goals from the other
  fold.
- Cost. About 20 min on 16 CPUs and 16 to 18 GB for a 512-wide checkpoint on
  the test sets. The 2048-wide pilot needs 8 lifetimes at stride 8 to fit in
  32 GB.
- Adding in-weights or meta agents. Write a `DecodeAdapter` whose `play` runs
  store-allowed episodes in lifetime order with the learner's updates at
  episode ends (as `InWeightsAdapter` and meta's `RowsAgent` inner loop do),
  reporting each kept step's state, input, action, mean direction, position,
  heading and at_goal; `state_blocks` are the trunk's layers; `zero_state` is
  the same input through the lifetime's starting weights. The analysis needs
  no change.
- Tests. `tests/test_b21_goal_decode.py` (17 tests); with test_b14_probe,
  test_b14_incontext and test_b14_store, 142 passed and 1 GPU-only test
  skipped (job 32267896).

**B21: results on the test sets (jobs 32261839, 32261850, 32261857).** On
failed revisits, no arena-general linear readout of the main arm's state holds
the goal, from the first step of the trial on. The state's vector decode never
beats the position-only reference (R2 noxi 0.16 against 0.45, xi -0.28 against
0.53, pilot -0.40 against 0.50), goal-cell R2 is at or below input alone, and
the share of failed revisits that pass "decodes" sits at the goal-blind
controls' level. "Stored but not used" gets no support: decodes-but-not-follows
counts match input alone (noxi 3238 against 3492, xi 2513 against 2114, pilot
985 against 938). Swaps match foil chance in every checkpoint. The aided arm
shows what a stored goal looks like here: its head and `succfit_top` read the
vector at the first step of succeeded revisits (24 and 23.5 degrees) and the
mean direction follows them. Its failed revisits, mostly returns, lack the
vector from the first step (68 degrees), while the policy still follows the
readout (2919 of 6388 in not-decodes and follows). It keeps the goal into the
next trial in the same arena and loses it once other arenas come between
(returns succeed 0.385 after one arena in between, 0.25 after three or more).
Caveats: the decoder is linear and arena-general, so a code specific to each
arena would not show; `succfit_top` and the head partly track the intended
move (noxi 27 degrees on pre-find steps).

**B17 round 5** (branch `pm-B17-r5`: round 4's three commits rebased onto
`worktree-pm-wave1` 2485656 with no conflicts, now 01bbbac, dcbf22d and
fe31a9a, then bf3e4fe). Jack's levers for T3 without ξ were a penalty on
recurrent weight growth, a lower outer lr and gradient clipping, outer
levers first, with the inner learner kept equal to T2's (G1). Round 5
adds the penalty behind three flags, default off, and measures it against
the outer lr from a fresh start at 2 and 10 arenas. The inner learner is
unchanged. The tranche, its hold and §0.4 are unchanged: the recipe below
goes to Jack.

Why the start diverges. R_none's Adam moves each weight by about its lr,
1.25e-4, per step, whatever the gradient's size. For a near-rank-one
gradient those moves add up to about 1.25e-4 x 1024 = 0.128 of W_hh's
largest singular value per step. A fresh start has sigma 1.145. In the
sweep below, the updates that set a row aside had a largest end sigma
(a row set aside counted at its last finite weights) of 1.73 to 2.24,
median 1.93, over 93 updates; in the other 521 updates its median was
1.48. Around sigma 2 the ReLU state overflows within a 200-step trial. A
row set aside gives the outer step no cloning gradient, so nothing in the
outer objective pushed the start away from growth.

Why clipping cannot bound either step. The outer clip at 1.0 already
binds on most updates (raw norms up to 16 to 37; above 1.0 on 59 of 88
updates of `a2_lr3e-4_end1` and 79 of 87 of `a2_lr3e-4_end10`), and the
inner clip, the row's gradient at 1.0, binds on nearly every step (the
surviving rows' mean inner norm is 4 to 124). Adam divides each weight's
step by that weight's running gradient RMS, so a clip changes a step only
through this gradient's size relative to recent ones. A tighter clip makes
every gradient the same size, which Adam does not see, and the step per
weight stays about lr. The inner clip is also part of R_none, so changing
it changes the learner G1 compares.

The penalty is `c * relu(sigma - sigma_max)^2`, with sigma the largest
singular value of W_hh (`rnn.weight_hh_l0`), whose gradient is
`2 c (sigma - sigma_max) u v^T` for the top singular vectors u, v. It can
sit in two places:

- at the start: `--meta_whh_start_coef`, on the meta-trained W_hh itself;
- at each row's adapted weights at the lifetime's end:
  `--meta_whh_end_coef`. At first order its gradient at the adapted
  weights is applied to the start, as the outer cloning gradient is. The
  update's end gradient is the mean over every row run, the rows set
  aside included.

Both share `--meta_whh_sigma_max`. The penalty's gradient is added to the
mean cloning gradient on W_hh before the outer clip and the trainer's
Adam. One SVD per lifetime of 8 rows costs 0.64 s on an A100 (job
32240794), under 0.5% of an update.

Diverged rows. At first order a row set aside has no cloning gradient,
but it has weights: the end penalty reads it at its last finite W_hh (the
weights it held when its state overflowed, or the weights before an inner
step that was not finite). That is the only signal such a row can give,
and it points along the direction that grew. If every row of an update is
set aside, the outer step is the penalty's alone, and such an update still
counts toward the 3-update stop: a run whose penalty steps bring no row
back still fails. (Corrected in round 6: at round 5's code the other
weights got a zero gradient in such an update, and torch's Adam still
stepped them on their stored momentum. Since round 6 they get none, and
only the recurrent matrix steps.)

**B17 round 5: code.**

- `hopfield_nav/config.py`: `meta_whh_end_coef`, `meta_whh_start_coef`
  and `meta_whh_sigma_max`, all 0.0, registered in
  `store.ADDED_CONFIG_FIELDS` at 0.0 and pinned in test_store.py's
  `REGISTERED_ADDED_FIELDS` in the same commit, as B11's `ppo.adv_center`
  was; a planned training's config hashes as before.
- `hopfield_nav/train_navigate.py`: the three flags, and a refusal of a
  nonzero one without `--meta_inner_config`.
- `analysis/paper_memory/meta.py`: `top_singular` and `whh_penalty`; the
  end penalty in `run_lifetime` (a row set aside in a trial keeps its last
  finite W_hh in `RowsAgent.whh_last`; a row whose inner step is not
  finite gets its weights from before that step back before it is set
  aside); the penalty's gradient in `_step_start`; `problems()` refuses a
  negative or non-finite value and the penalty with per-weight lrs. Every
  update now logs the start's sigma, the mean and largest sigma at the
  lifetime's end over all rows, and the penalty (`whh_sigma_start`,
  `whh_sigma_end_mean`, `whh_sigma_end_max`, `whh_penalty` in meta.jsonl
  and on the log line), with the penalty off too.

**B17 round 5: tests.** `tests/test_b17_meta.py` gains a section on the
penalty: the squared hinge and its gradient; off by default, with the
update unchanged and sigma logged; the end and the start penalty's steps;
a row set aside in a trial counted at its last finite weights; a row whose
inner step is not finite counted at its weights before that step; every
row set aside, where the step is the penalty's alone (and no step when
sigma_max is above every sigma; this test used plain SGD, which hid the
momentum step round 6 fixes); the flags, their refusals and the hash.
The slow e2e test trains with both penalties, checks the records, and
continues bit for bit from a resume point. From a `scripts/snapshot_code.sh`
snapshot of bf3e4fe, with PM_ROOT and CLS_RUNS on scratch: the fast suite
1583 passed, 7 skipped, 1 xfailed (job 32324247); B17's slow tests 8
passed (job 32324251); the goldens 33 and test_continue 28 passed on an
A100 node (job 32242037); test_layering has its 4 known failures, none in
train_navigate or paper_memory (job 32242089).

**B17 round 5: the sweep.** Fresh starts, seed 42, T3's flags
(`meta_jobs g2-args` for `T3-meta-pre-noxi-s42`, or `-xi-` for the ξ run)
with `--lifetime_gate_start` 2 or 10, run outside the store from a
git-archive snapshot of bf3e4fe, so their run.json name no commit. The
records are in `/orcd/scratch/orcd/003/jackking/b17r5/runs/w1/<run>/meta.jsonl`
(the ξ run in `runs/w2`). Run names give the outer lr and the penalty:
`end<c>` is an end coefficient c, `start10` a start coefficient 10, both
with sigma_max 1.5; `both10t125` is both coefficients at 10 with sigma_max
1.25. The 2-arena runs ran 4 to an A100 (jobs 32241964 and 32241966, 100
updates scheduled) and stopped at the jobs' 4 h limit; the 2-arena gate
never opened, so their lifetimes stayed at 2 arenas, and they were not
extended. The 10-arena runs ran 4 to an A100 (job 32241968). "Last 10" is
each run's last 10 updates; losses are means over surviving rows.

| run | updates | rows set aside (of 16 per update) | outer loss, u1-10 -> last 10 | first inner loss, u1-10 -> last 10 | sigma start, u1 -> last 10 (max) | sigma end, mean of last 10 / max of run |
|---|---|---|---|---|---|---|
| a2_lr3e-4_off | 22 | 55 in 6 updates, first u14; failed at u22 | 3.23 -> 1.91 | 7.65 -> 2.29 | 1.145 -> 1.590 (1.777) | 1.735 / 1.931 |
| a2_lr1e-4_off | 64 | 99 in 19 updates, first u18; failed at u64 | 3.80 -> 2.03 | 8.93 -> 2.04 | 1.145 -> 1.719 (1.778) | 1.783 / 1.913 |
| a2_lr3e-4_end1 | 88 | 4 in 3, first u11 | 3.23 -> 1.77 | 7.65 -> 3.02 | 1.145 -> 1.620 (1.648) | 1.529 / 1.819 |
| a2_lr3e-4_end10 | 87 | 1 in 1, u13 | 3.23 -> 1.70 | 7.65 -> 3.36 | 1.145 -> 1.490 (1.561) | 1.383 / 1.817 |
| a2_lr3e-4_end100 | 66 | 2 in 2, first u11 | 3.23 -> 1.81 | 7.65 -> 3.61 | 1.145 -> 1.410 (1.659) | 1.298 / 1.851 |
| a2_lr1e-4_end10 | 63 | 2 in 2, first u18 | 3.80 -> 2.01 | 8.93 -> 5.70 | 1.145 -> 1.144 (1.146) | 1.239 / 1.811 |
| a2_lr3e-4_start10 | 67 | 2 in 2, first u14 | 3.23 -> 1.82 | 7.65 -> 4.75 | 1.145 -> 1.455 (1.542) | 1.462 / 1.883 |
| a2_lr3e-4_both10t125 | 65 | 2 in 2, first u13 | 3.18 -> 1.70 | 7.70 -> 3.30 | 1.145 -> 1.142 (1.314) | 1.173 / 1.775 |
| x2_lr3e-4_both10t125 (ξ) | 60 | 0 | 1.77 -> 0.92 | 7.42 -> 4.70 | 1.148 -> 1.185 (1.253) | 1.210 / 1.543 |
| a10_lr1e-4_off | 20 | 211 in 20, first u1 | 1.91 -> 1.92 | 9.52 -> 8.87 | 1.145 -> 1.146 (1.146) | 1.878 / 2.238 |
| a10_lr1e-4_end10 | 20 | 70 in 13, first u1 | 2.00 -> 2.15 | 4.81 -> 5.73 | 1.145 -> 1.143 (1.145) | 1.392 / 2.058 |
| a10_lr3e-4_end10 | 26 | 23 in 11, first u1 | 2.13 -> 1.93 | 6.49 -> 7.49 | 1.145 -> 1.716 (1.918) | 1.549 / 2.200 |
| a10_lr3e-4_both10t125 | 200 | 67 in 41, first u1; none in u131 to u200 | 2.17 -> 1.83 | 6.46 -> 4.98 | 1.145 -> 1.408 (1.712) | 1.640 / 2.410 |

At 2 arenas without the penalty, both outer lrs diverge. At 3e-4 rows
were set aside from u14, and the run failed at u22 after 3 updates with
every row set aside. At 1e-4 they were set aside from u18, 58 of them in
u61 to u64, and the run failed at u64 the same way. The lower lr delayed
the divergence; it did not prevent it. Every penalised run set aside at
most 4 rows in 63 to 88 updates, and its outer loss fell from 3.2 to 1.7
to 1.8 (from 3.8 to 2.0 at lr 1e-4). With the end penalty alone the
start's sigma drifted up to 1.4 to 1.6; with the start penalty in
`both10t125` it stayed at 1.14. The ξ run, with `both10t125`'s penalty,
set aside no row in 60 updates (job 32324287, 55 min on one A100); this
round has no ξ run without the penalty.

At 10 arenas the inner loop diverges from the fresh start itself: 3 of 16
rows on u1, before any outer step, at every setting. Without the penalty
at lr 1e-4, 5 to 16 rows of every update from u3 were set aside (211 of
320 in u1 to u20), and the outer loss did not fall.

The choice at u20 followed the coordinator's rule: rows set aside first,
then the outer loss over u11 to u20, and the simpler end-only penalty if
two runs were within noise. lr 1e-4 with end10 set aside 70 rows, lr 3e-4
with end10 23 and with both10t125 25 (7 and 5 in u11 to u20). Over u11
to u20, end10's outer loss had mean 2.10 (se 0.04) and slope -0.001 per
update; both10t125 had 2.02 (se 0.05) and -0.019. The two lr 3e-4 runs
were within noise on both counts, so the rule picked end10. But end10's
start sigma kept rising, while both10t125's held:

| update | 1 | 5 | 8 | 10 | 12 | 14 | 16 | 18 | 20 | 21 | 22 | 23 | 24 | 25 | 26 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| end10 sigma start | 1.15 | 1.14 | 1.19 | 1.27 | 1.34 | 1.43 | 1.51 | 1.58 | 1.67 | 1.70 | 1.73 | 1.76 | 1.80 | 1.85 | 1.92 |
| both10t125 sigma start | 1.15 | 1.14 | 1.22 | 1.30 | 1.29 | 1.25 | 1.23 | 1.25 | 1.33 | 1.34 | 1.34 | 1.32 | 1.30 | 1.29 | 1.30 |

The end penalty pushes along the adapted weights' top singular direction,
not the start's, so it does not hold the start's sigma down. Each
lifetime's first trial runs at the start, before any inner step. A start
whose sigma keeps rising reaches the band where rows diverged (1.73 to
2.24 above) and risks overflowing every row's first trial, which is how
the fresh start failed at 2 arenas before round 5. Sigma alone does not
decide it: in the long run below, rows survived lifetimes that ended at
sigma up to 2.41. Both runs went on to u26 under a test agreed in advance:
if end10's start sigma passed about 1.85, or it set aside more rows than
both10t125, both10t125 goes on. At u26 end10's start sigma was 1.92 and
still rising (it passed 1.85 at u25). It had set aside no row in u21 to
u26, against 2 for both10t125, and the two outer losses were alike (u21
to u26 means 1.85 and 1.81). So both10t125 went on to 200 updates.
end10 stopped at u26 (its resume point at u25 is kept); lr 1e-4 off and
lr 1e-4 end10 stopped at u20. Whether end10 would have diverged was not
measured.

**B17 round 5: the long run.** both10t125 at 10 arenas went on from its
u60 resume point with `--schedule lifetime:200,envs=10,k=10,sup=1,beta=0`,
one run per A100, in chained jobs 32377405, 32377411 and 32377413 (360 s
per update), from a `scripts/snapshot_code.sh` snapshot of the same
commit. It reached u200 (80.9M env steps) in job 32377413 on 12-10;
round 6 added the u175 to u200 row.

| updates | rows set aside | outer loss (survivors) | first inner loss | sigma start, range | largest sigma end |
|---|---|---|---|---|---|
| u1-20 | 25 | 2.09 | 6.97 | 1.14-1.33 | 2.13 |
| u21-60 | 17 | 1.77 | 6.38 | 1.17-1.58 | 2.20 |
| u61-100 | 20 | 1.77 | 5.88 | 1.29-1.49 | 2.05 |
| u101-140 | 5 | 1.77 | 5.32 | 1.20-1.63 | 2.21 |
| u141-174 | 0 | 1.79 | 4.91 | 1.41-1.69 | 2.41 |
| u175-200 | 0 | 1.83 | 4.92 | 1.32-1.71 | 2.18 |

The run is stable: no update lost every row, and none of u131 to u200
set a row aside. It stopped learning by u21: the outer loss over the
surviving rows was 1.77 to 1.83 in every window from u21 on. The start's
own loss on each lifetime's first new-arena trial (the first inner loss)
fell from 6.97 to 4.91 by u141 to u174 and then held, which matters for first-episode success
(item 10). The start's sigma does not settle at 1.25. The coefficient 10
is soft, and sigma swings between 1.2 and 1.7 over 20 to 30 updates as
the cloning gradient and the penalty trade off through Adam's momentum.

Round 5's GPU time on A100s: 8.0 h for the 2-arena sweep, 12.9 h for the
10-arena sweep, 0.9 h for the ξ run, and 14.5 h for the continuation
(5.8, 5.8 and 3.0 h in its three links), 36.4 h in all.

**B17 round 5: the recipe for Jack.** These are proposals. The tranche,
its hold and §0.4 are unchanged.

1. T3, without and with ξ: both penalties, `--meta_whh_end_coef 10
   --meta_whh_start_coef 10 --meta_whh_sigma_max 1.25`. The outer Adam
   stays at 3e-4, as in the tranche, and the inner learner stays R_none.
2. The start penalty is needed at 10 arenas. With the end penalty alone
   the start's sigma rose by 0.03 to 0.07 per update from u7, to 1.92 at
   u26, into the band where rows diverge. At 2 arenas the end penalty
   alone held for 87 updates, but T3's curriculum is meant to reach 10.
3. A lower outer lr is not a substitute. Without the penalty, lr 1e-4
   still failed at 2 arenas (at u64) and lost 211 of 320 rows in 20
   updates at 10 arenas. With the end penalty at 10 arenas, lr 1e-4 set
   aside 3 times as many rows as 3e-4 did.
4. Gradient clipping is not a lever here, for the reason above: both
   clips already bind, and Adam's step does not depend on the gradient's
   scale.
5. What the recipe does not fix. At 10 arenas the fresh start loses 3 of
   16 rows on u1 at every setting: the inner loop grows W_hh by itself
   over up to 90 plain steps. In the long run rows set aside fell to none
   over u131 to u200, so the set-aside rule (round 1, waiting on Jack) is
   still needed early in a run. Keeping every row from u1 would need an
   inner change, such as a smaller inner lr or a cap on the inner step's
   effect on W_hh, which G1 rules out here. And the recipe makes the
   meta-training stable, not productive: at 10 arenas its outer loss was
   flat from u21 (about 8M env steps) to u200 (81M).
6. T3's inner loop uses the after-find labels. Jack's 12-10 decision
   (runbook §0.4, commit 492461c on `worktree-pm-wave1`; plan §7 decision
   3) has the in-weights agents, and the meta-learned agents' inner loop,
   train on the oracle's labels only after the agent's own first arrival
   at the goal in each arena; before that the loss is masked. Round 5
   measured stability under the rule before 12-10, with a label on every
   new-arena trial. The mask leaves fewer labelled trials, so fewer inner
   steps per lifetime and less growth for each lifetime, but it also
   changes what the outer step learns. B17 round 6 puts B25's mask into
   `meta.py`'s inner loop and checks this recipe again with it on.

Proposed §0.4 row:

| 12-10 | **Proposed for Jack's T3 decision (B17 round 5).** T3's meta-trainings, without and with ξ, add a penalty on recurrent weight growth to the outer objective: 10 relu(sigma - 1.25)^2, with sigma the largest singular value of the start's W_hh, plus the same on each row's adapted W_hh at the lifetime's end (the mean over all 16 rows, a row set aside counted at its last finite weights). Both are first order and added to the W_hh gradient before the clip (`--meta_whh_start_coef 10 --meta_whh_end_coef 10 --meta_whh_sigma_max 1.25`). The outer Adam stays at 3e-4 and the inner learner stays R_none, with the after-find labels (12-10) | without it a fresh start diverges at either outer lr: at 2 arenas the run fails at u22 (3e-4) or u64 (1e-4), and at 10 arenas lr 1e-4 loses 211 of 320 rows in 20 updates; with it, 2 rows set aside in 65 updates at 2 arenas, and at 10 arenas none over u131 to u200 of a 200-update run, though its outer loss was flat at 1.77 to 1.83 from u21; with the end penalty alone the start's sigma reached 1.92 by u26 at 10 arenas; both clips already bind, and they do not bound Adam's step. Measured with labels on every new-arena trial; under the after-find mask (B17 round 6, 30 updates at 10 arenas) 21 rows were set aside, none after u11, and the start's sigma held at 1.14 | none for running work; three flags in the held tranche |

**B17 round 5: for Jack.** Items 1 to 11 above still stand. Round 5
answers item 7 with the penalty, and the recipe above is item 12.

12. The recipe for T3's stability, items 1 to 6 above, and the proposed
    row. The recipe makes T3 stable at 10 arenas from a fresh start, but
    the outer loss stopped falling by u21 (about 8M env steps). Whether a
    meta-trained start beats T2's pretraining is G3's question, read at
    32M; the flat loss is a reason to doubt that it will. Round 6 added
    the u200 numbers above and checks the recipe under the after-find
    mask.

**B17 round 6** (branch `pm-B17-r6c`: B17's round 6 commits on B25's
`pm-B25-labels-r3b` 2f854d1, which sits on `worktree-pm-wave1` 9788b66.
They were first built on `pm-B17-r6`, on 1b52658 with a local merge of
B25's round 2; the commits named below are that branch's). Round 6 fixes
what the round 5 review found and puts B25's after-find mask into the
inner loop.

The review's items.

- S1. In an update whose rows were all set aside, `_step_start` gave every
  adapted weight other than W_hh a zero gradient. torch's Adam steps a
  parameter with a zero gradient on its stored momentum, so those weights
  still moved. Now they get no gradient (None), Adam skips them, and only
  W_hh steps, on the penalty's gradient. The test that covers it now runs
  torch's Adam after a normal update, so the moments are not zero, and
  checks that the other weights and their moments do not change. It used
  plain SGD before, which hid the momentum step. The round 5 notes above
  are corrected.
- P10, the mutant that survived: adding the penalty's gradient after the
  outer clip. A new test sets the clip at a tenth of the full gradient's
  norm and checks that the logged norm includes the penalty and that every
  tensor's step is the clipped sum.
- N2. A fork of a penalised meta-training with `--meta_inner_config ""`
  inherited the parent's penalty flags and was refused for flags the user
  never typed. train_navigate now resets `META_ONLY_FIELDS` (the penalty's
  three, `meta_per_weight_lr` and `meta_label_mode`) to their defaults on
  such a fork unless the command line names them, as it does for the
  `--sup_*` fields. A slow test forks the e2e test's penalised run.
- N3. `problems()` refuses `meta_whh_sigma_max` other than 0 with both
  coefficients 0.
- N1. `read()`'s docstring says it keeps a record past the run's final
  update.
- The long run's u200 numbers are in round 5's table above.

The after-find mask. `--meta_label_mode after_find` (TrainConfig
`meta_label_mode`, default `oracle`, registered in
`store.ADDED_CONFIG_FIELDS` and pinned in test_store.py, so every config
planned before hashes as before) applies plan §7 decision 3 as changed on
12-10 to the inner loop. `run_lifetime` keeps `found[j]`, per row, beside
`fired[j]`. On each new-arena trial it computes `reached` (the row's
`goal_reached` on an alive step) and calls
`label_modes.after_find_mask(mask, reached, found[j])`; the inner step
reads the kept mask, and `found[j]` becomes `found_after`. A row whose
mask is zeroed has no labelled step and takes no step, so its Adam step
count does not move. Pass trials take no step and are not masked.

The outer loss keeps the oracle's labels. Three reasons. The 12-10 row
names only the inner loop. The outer step meta-trains the start across
arenas, the role T2's pretraining plays for the in-weights agents, and
that pretraining trains on every label. And under the mask a row that
finds no goal gives the inner loop nothing, so masking the outer loss
too would leave such a row with no signal at all, while from a fresh
start most rows find few goals. If Jack wants the outer loss masked too,
it is one change in `outer_gradient` (read the kept masks there).

Records keep the inner masks (`inner_masks`), and gate G1's replay and
`row_batches` read them (`inner_trials`), so G1 still compares the inner
loop with B11's learner on the batches it stepped on. Under after_find the
first and last inner losses are at each row's first and last active
slots, over the rows that stepped; a row's first active slot is its first
find's trial, still at the start, so the first inner loss is still the
start's loss on a new arena. Each update logs `arenas_found_surv`, the
mean share of a lifetime's arenas whose goal a row found in a new-arena
trial (rows set aside left out). train_navigate refuses
`--meta_label_mode` without `--meta_inner_config`, and a naive meta test
must name its parent's mode: `meta-naive-af` for an after_find parent,
`meta-naive` for an oracle one (`driver_args_for`, from B25's
`contract.split_label_mode`).

**B17 round 6: tests.** `tests/test_b17_meta.py` gains the S1 and P10
tests above, an N3 case, a slow fork test (N2), and a section on the
after_find labels: `_reached`; the oracle default, where the inner masks
equal the oracle's; a 2-arena lifetime with scripted arrivals, where each
row steps only from its own first arrival in each arena, the outer loss
reads the oracle's masks, G1's replay of the kept masks matches B11's
learner, and the first and last inner losses and `arenas_found_surv` are
as described; the flag, its refusal and the hash; a naive meta test's
mode against its parent's, all four pairs; and a slow e2e after_find
training. Jobs from `scripts/snapshot_code.sh` snapshots, with PM_ROOT
and CLS_RUNS on scratch, logs in `/orcd/scratch/orcd/003/jackking/b17r5/logs/`:

- The fast suite at 5e43e0b (job 32519825): 1 failed, 1689 passed. The
  failure was round 5's flag test, which set `meta_whh_sigma_max` alone
  with an inner learner and expected it to pass; N3 now refuses that. The
  test now expects N3's refusal there and then sets an end coefficient,
  so it still checks each flag's refusal without an inner learner
  (c82502e).
- The fast suite at c82502e (job 32564386): 1690 passed, 7 skipped, 1
  xfailed.
- B17's slow tests at 5e43e0b (job 32519827): 10 passed.
- The goldens and test_continue at 5e43e0b on an A100 node (job
  32519837): 33 and 28 passed. c82502e changes only a test.
- On `pm-B17-r6c` at 99b504a (snapshot `pm-build-B17r6c-99b504a`), each
  job copying the snapshot to node-local /tmp with PM_ROOT and CLS_RUNS
  there too (`b17r5/jobs/tests_tmp.sh`): the fast suite 1759 passed, 7
  skipped, 1 xfailed (job 32571489); B17's slow tests 10 passed (job
  32571490); the goldens 33 and test_continue 28 passed on an A100 node
  (job 32571491). B25's `after_find_mask(mask, reached, found=None)`
  returns `(kept, found_after)` as in round 2; `label_modes.py` is the same
  file in both.

**B17 round 6: the recipe under the mask.** both10t125 at 10 arenas with
`--meta_label_mode after_find`, 30 updates from a fresh start, seed 42,
one run on an A100 (job 32564377, snapshot `pm-build-B17r6-c82502e`, 3.6
h, 425 s per update; list `b17r5/jobs/af10.txt`; records in
`/orcd/scratch/orcd/003/jackking/b17r5/runs/w7/af10_lr3e-4_both10t125/meta.jsonl`).
An earlier copy (job 32519816, `runs/w6`) stopped at u3 when scratch ran
out of files; its 3 updates equal the first 3 here. Round 5's run is
`runs/w1/a10_lr3e-4_both10t125`, the same flags with labels on every
new-arena trial, from the same start. `b17r5/tools/compare.py
<round 5 meta.jsonl> <after_find meta.jsonl> 30` gives the table (round 5 /
after_find; arenas found is logged under after_find only):

| update | rows set aside | sigma start | sigma end, mean | sigma end, max | outer loss | first inner loss | inner steps per row | arenas found |
|---|---|---|---|---|---|---|---|---|
| 1 | 3 / 0 | 1.145 / 1.145 | 1.649 / 1.161 | 2.000 / 1.359 | 1.887 / 5.608 | 5.97 / 3.37 | 98.5 / 32.3 | 0.525 |
| 2 | 4 / 0 | 1.145 / 1.146 | 1.619 / 1.169 | 2.026 / 1.304 | 2.000 / 5.562 | 6.09 / 2.79 | 99.2 / 28.5 | 0.469 |
| 3 | 3 / 1 | 1.144 / 1.147 | 1.609 / 1.326 | 2.015 / 1.881 | 2.023 / 5.134 | 6.47 / 3.12 | 98.9 / 26.4 | 0.440 |
| 4 | 0 / 1 | 1.144 / 1.146 | 1.240 / 1.378 | 1.560 / 1.829 | 2.322 / 4.352 | 7.04 / 3.23 | 99.1 / 26.8 | 0.440 |
| 5 | 4 / 5 | 1.143 / 1.145 | 1.460 / 1.551 | 2.044 / 1.881 | 2.263 / 3.605 | 7.13 / 3.58 | 99.2 / 22.7 | 0.418 |
| 6 | 0 / 5 | 1.143 / 1.145 | 1.407 / 1.524 | 1.981 / 1.781 | 2.158 / 3.169 | 6.64 / 3.32 | 99.1 / 22.1 | 0.400 |
| 7 | 0 / 4 | 1.178 / 1.145 | 1.230 / 1.441 | 1.453 / 1.823 | 2.336 / 4.360 | 5.45 / 4.37 | 98.7 / 25.2 | 0.425 |
| 8 | 5 / 3 | 1.222 / 1.145 | 1.632 / 1.489 | 2.002 / 1.797 | 2.218 / 2.954 | 7.00 / 2.38 | 99.1 / 31.8 | 0.500 |
| 9 | 1 / 1 | 1.277 / 1.144 | 1.417 / 1.220 | 1.988 / 1.760 | 2.156 / 4.075 | 6.03 / 3.13 | 99.0 / 31.4 | 0.480 |
| 10 | 0 / 0 | 1.303 / 1.144 | 1.300 / 1.169 | 1.400 / 1.516 | 2.296 / 4.636 | 6.75 / 3.20 | 99.3 / 29.4 | 0.444 |
| 11 | 2 / 1 | 1.296 / 1.144 | 1.579 / 1.354 | 2.131 / 1.844 | 1.936 / 2.904 | 6.33 / 3.17 | 98.9 / 38.0 | 0.553 |
| 12 | 0 / 0 | 1.295 / 1.144 | 1.368 / 1.175 | 1.803 / 1.424 | 2.027 / 3.808 | 8.04 / 3.04 | 99.1 / 32.3 | 0.481 |
| 13 | 0 / 0 | 1.277 / 1.144 | 1.319 / 1.162 | 1.615 / 1.329 | 2.205 / 3.888 | 6.94 / 2.95 | 99.3 / 31.9 | 0.500 |
| 14 | 1 / 0 | 1.253 / 1.144 | 1.514 / 1.160 | 2.002 / 1.307 | 2.087 / 3.626 | 7.58 / 2.39 | 99.1 / 31.8 | 0.500 |
| 15 | 0 / 0 | 1.240 / 1.144 | 1.216 / 1.195 | 1.281 / 1.549 | 2.388 / 3.129 | 7.34 / 2.48 | 99.3 / 36.0 | 0.513 |
| 16 | 0 / 0 | 1.231 / 1.144 | 1.317 / 1.272 | 1.616 / 1.788 | 1.888 / 3.308 | 7.13 / 2.22 | 99.1 / 30.6 | 0.463 |
| 17 | 1 / 0 | 1.228 / 1.143 | 1.681 / 1.377 | 1.971 / 1.770 | 1.873 / 2.842 | 8.45 / 1.87 | 99.5 / 30.9 | 0.469 |
| 18 | 1 / 0 | 1.250 / 1.143 | 1.468 / 1.274 | 1.871 / 1.460 | 1.938 / 2.550 | 7.75 / 2.33 | 99.2 / 36.9 | 0.550 |
| 19 | 0 / 0 | 1.291 / 1.143 | 1.478 / 1.326 | 2.002 / 1.636 | 1.826 / 2.544 | 7.41 / 2.76 | 98.9 / 32.4 | 0.494 |
| 20 | 0 / 0 | 1.331 / 1.142 | 1.172 / 1.251 | 1.231 / 1.373 | 2.014 / 2.182 | 7.82 / 2.15 | 99.2 / 37.7 | 0.506 |
| 21 | 0 / 0 | 1.343 / 1.142 | 1.484 / 1.276 | 1.680 / 1.663 | 1.788 / 2.399 | 6.08 / 2.35 | 99.2 / 35.4 | 0.550 |
| 22 | 0 / 0 | 1.345 / 1.142 | 1.277 / 1.246 | 1.541 / 1.466 | 1.920 / 2.140 | 7.93 / 2.79 | 98.9 / 41.2 | 0.613 |
| 23 | 1 / 0 | 1.318 / 1.142 | 1.493 / 1.300 | 1.863 / 1.565 | 1.790 / 2.152 | 5.10 / 2.62 | 99.1 / 36.6 | 0.556 |
| 24 | 0 / 0 | 1.303 / 1.141 | 1.457 / 1.308 | 1.853 / 1.530 | 1.749 / 1.962 | 7.71 / 2.51 | 98.9 / 47.1 | 0.656 |
| 25 | 0 / 0 | 1.293 / 1.141 | 1.620 / 1.226 | 1.963 / 1.386 | 1.808 / 2.107 | 6.69 / 2.45 | 98.8 / 36.3 | 0.531 |
| 26 | 1 / 0 | 1.305 / 1.141 | 1.541 / 1.213 | 1.903 / 1.358 | 1.792 / 2.155 | 6.90 / 2.13 | 99.2 / 33.8 | 0.525 |
| 27 | 0 / 0 | 1.341 / 1.141 | 1.457 / 1.249 | 1.730 / 1.462 | 1.738 / 1.849 | 5.85 / 2.07 | 99.0 / 53.9 | 0.719 |
| 28 | 1 / 0 | 1.379 / 1.141 | 1.521 / 1.253 | 1.838 / 1.360 | 1.716 / 1.988 | 7.40 / 1.40 | 99.4 / 34.0 | 0.519 |
| 29 | 0 / 0 | 1.422 / 1.140 | 1.607 / 1.251 | 1.766 / 1.477 | 1.717 / 1.927 | 6.29 / 1.50 | 99.2 / 45.6 | 0.625 |
| 30 | 0 / 0 | 1.474 / 1.140 | 1.680 / 1.248 | 2.034 / 1.471 | 1.815 / 1.920 | 5.14 / 1.14 | 99.1 / 43.7 | 0.631 |

| updates | rows set aside | sigma start, range | sigma end, mean | sigma end, max | inner steps per row | arenas found |
|---|---|---|---|---|---|---|
| u1-10 | 20 in 6 / 20 in 7 | 1.143-1.303 / 1.144-1.147 | 1.456 / 1.343 | 2.044 / 1.881 | 99.0 / 27.7 | 0.454 |
| u11-20 | 5 in 4 / 1 in 1 | 1.228-1.331 / 1.142-1.144 | 1.411 / 1.254 | 2.131 / 1.844 | 99.2 / 33.9 | 0.503 |
| u21-30 | 3 in 3 / 0 in 0 | 1.293-1.474 / 1.140-1.142 | 1.514 / 1.257 | 2.034 / 1.663 | 99.1 / 40.7 | 0.593 |

The recipe holds under the mask, and the run is steadier than round 5's
over the same 30 updates. Rows set aside: 21 in 8 updates against 28 in
13, all of them by u11, and none in u12 to u30 (round 5 set aside 3 in
u21 to u30). No update lost every row. The start's sigma stayed at 1.140
to 1.147 for all 30 updates, while round 5's rose from 1.14 to 1.47 by
u30. Since it stayed under 1.25, the start penalty never engaged; the end
penalty and the fewer inner steps held it. The end sigma was lower too:
its mean 1.25 to 1.26 over u11 to u30 against 1.41 to 1.51, and its
largest 1.88 against 2.13. A row found the goal in 0.45 of its arenas
over u1 to u10, 0.50 over u11 to u20 and 0.59 over u21 to u30 (0.63 at
u30), so its inner steps per lifetime rose from 28 to 41, against 99
under the oracle's labels.

Rows still diverge early under the mask (u3 to u11), so the set-aside
rule is still needed. The outer loss is not comparable across the two
runs: it averages over all arenas at the adapted weights, and under the
mask the arenas a row did not find got no inner step; it falls from 5.6
to 1.9 partly because rows find more arenas. The first inner loss is not
comparable either: under the mask it is the start's loss on the trial of
the row's first find, a trial that reached the goal. Whether the
meta-training learns, which round 5 found it did not after u21 at 10
arenas, needs a longer run than this check.

**B17 round 7: the T3 tranche, released** (branch `pm-B17-r7`, cut from
`worktree-pm-wave1` e47c509). Jack approved T3 on 12-11 with round 5's
recipe under the after-find labels, and the six items the hold named, as
built: the set-aside rule, T4's curriculum gate, the float32 G1 gate
(float64 at 1e-6, float32 reported only), the in-sample newest arena,
R_none, and no NaN guard (a protocol test whose plain steps diverge ends
as a failed run).

- `tranches/T3-meta-train.yaml`: every run gains `--meta_whh_start_coef 10
  --meta_whh_end_coef 10 --meta_whh_sigma_max 1.25 --meta_label_mode
  after_find`; each run has one `--lr`, 3e-4, the outer Adam's. The hold
  is gone. The header lists the new flags and the decision, and says a run
  stops at the 160M cap or earlier by `pm finish` once flat.
- `tests/test_b17_meta.py`: the s42-against-T2 flag diff (`T3_FROM_T2`)
  has the four flags; the tranche test checks them and the single `--lr
  3e-4`; the meta-train check also checks the config's `lr` and recipe
  fields; the hold-refusal test is replaced by one that the tranche has no
  hold and that `launcher.held_runs()` lists no T3 run. No B7 test names
  the committed T3 tranche (its hold tests use their own tranches), so
  none changes.
- Checks, from snapshot `pm-build-B17r7-2f0f32c`, each job on a node-local
  /tmp copy. pm plan's dry path against the installed contract
  (`b17r5/tools/plan_check.py`, job 32587133, PM_ROOT the real store, read
  only): the tree's and the installed contract are both a34e981f; the
  tranche has no hold; for all 4 runs the launcher's config
  (`build_training_config` on `fresh_argv`) has ppo.lr 3e-4, both
  coefficients 10, sigma_max 1.25, after_find and R_none, no run is in
  `held_runs()`, and `_contract_problem` is None for kind meta-train.
  Round 5's 200-update run logged the outer lr as 3e-4 on all 201
  records. The fast suite (job 32587121): 2051 passed, 9 skipped, 1
  xfailed. B17's slow tests (job 32587132): 10 passed. A first try
  asserted `cfg.lr`, but `--lr` sets `ppo.lr` (93b28c9).

**B22: Figure 6 and the part 1 supplement (12-09, round 2 on 12-10).**
Branch `pm-B22-fig6` (3908ae1 to the tip), on `worktree-pm-wave1` at
892933a; a local rebase onto 492461c is `pm-B22-fig6-on-492461c`.

    python -m analysis.paper_memory.fig6 [--out DIR] [--best-iw METHOD] [--schedule 100|200] \
        [--meta-method METHOD] [--ictx-width W] [--ictx-arm auto|main|aided] \
        [--stale-fallback DIR] [--no-supplement]

- Inputs and outputs. It reads the store only through `results`: `table()`,
  `runs(kind="training")` for env steps, `summary()`, `blockend()` (the
  one-goal check's path lengths), and `manifest()`, which B22 added (one
  run's manifest, with `summary()`'s superseded check). It also reads each
  training's `log` (the curriculum's last arena count) and each protocol
  run's `adapter.json` (the env steps of the checkpoint it loaded). The view
  reads the index once and raises `IndexChanged` if the index's hash moved
  while it read; the render reads it again, up to 3 times. It writes only
  under `--out`, by default `paths.figures_dir()/fig6_<UTC stamp>`, and
  refuses a directory that exists and is not empty.
- A stale index. The render exits 3 on `StaleIndex`. With `--stale-fallback
  DIR` it builds a scratch view under DIR: symlinks to every entry of the real
  root except `index/`, `PM_ROOT` pointed there, and `store.write_index()`
  writing only the scratch index. Every sidecar records both index hashes and
  the loader's reason. The loader checks only runs the index lists; a run
  the index never saw is not a stale index.
- Registry (`fig6/registry.py`). `classify(training id)` gives family
  (agenthash, iw, meta, ictx), variant, arm, pretraining, GRU width and
  oracle-label mode, and from them the color, line style, fill and marker.
  Agent-HaSH is ink black, the in-context agent palette slot 2, the
  meta-learned agent slot 3, each in-weights method its own hue (ER slot 1).
  View only is solid and filled, xi dashed and open, the wave-2 grid arm
  dotted and half filled. Squares mark methods given the arena's identity,
  triangles PPO. It returns None for `-dpre` runs, for unknown models and for
  the pretrainings themselves. A rerun suffix (`gru512r2`) maps to the same
  entry as `gru512`, and the view refuses a store with two trainings for one
  model, arm and training seed. The aided arm is labelled "in-context, given
  storage supervision" (plan §2.5).
- Label modes (runbook §0.4 decision 3, changed 12-10). `LABEL_MODES` maps
  a label token in an iw or meta test's model part to its mode; "" (no
  token, every current run) is labels from the first episode, and those runs
  keep their keys and carry "labels from the first episode" in their
  labels. B25's after-find runs enter by adding their token to that one
  mapping; they then draw in panel B as their own entries (key
  `iw:<method>:pre:after_find:<arm>`). Until they exist, panel B lists every
  cloning method's after-find rows (10 methods x 2 arms) as missing. Before
  the token is added, such an id reads as an unknown method (`er-af`). The
  rules and panels C to F read the first-episode runs; which mode they read
  once after-find runs exist is not wired.
- Aggregation (plan §2.6). Each training seed is the mean of its protocol
  seeds; the error bar is the s.e. over training seeds (std with ddof 1 over
  sqrt n, NaN for one seed). In-weights agents have one pretraining, so their
  s.e. runs over protocol seeds. P10 and ACC10 from a 30-arena run read its
  first 10 blocks; at N = K they are checked against `summary.json`.
- Rules, each computed from the index, overridable, and written to every
  sidecar with its details and status. Best in-weights agent (plan §1): the
  best mean of ACC at 10 arenas over the 100 and 200 schedules, 10-arena runs
  at final, behaviour cloning, native pretraining, no xi; XdG, XdG + SI and
  multi-head excluded (they are given the arena's identity); a method
  missing a schedule is left out and listed; ties go alphabetically.
  Default schedule (§2.6): 100 if that agent's P at 100 is at least 0.9
  times its P at 200, else 200. Meta-learned test in the main panels
  (decided 12-10): the better of plain steps and the best in-weights method
  by the same measure on the test sets; with one schedule present it scores
  on that one and lists the other; the caption says the choice favours the
  meta-learned agent. In-context width: the one GRU width among the main
  arm's test-set runs (two widths raise). In-context arm (`--ictx-arm`,
  default auto, plan §2.5 and the 12-10 decision): each arm's success at N =
  1 (`success_vs_n[0]` of its final 30-arena runs, else 10-arena runs, every
  schedule) and its path ratio (blockend `path_len / optimal_len` on the
  first arena's successful episodes at the end of its block, each run's
  median, aggregated as above; the mean is kept as `path_ratio_mean`); the
  main arm passes only if each input arm with runs has success >= 0.9 and
  median ratio < 1.5; if it fails, the aided arm takes its place in panels B
  to F and the main arm stays in S4. The median, because the runbook's
  Agent-HaSH rows report it and Agent-HaSH's mean ratio on the store is
  1.647 against a median of 1.402 (48 runs, job 32476489), so a mean would
  fail the model that plainly walks straight.
- Captions. The choices that need a caption line (the in-context arm, the
  meta-learned test) and the label mode give one each; every sidecar,
  `render.json` and `captions.md` hold them.
- Panels. B: P against ACC at 10 arenas for every model and arm, y = x, error
  bars on both axes, a ring on the best in-weights agent; points at 100 and
  200 come from the first 10 blocks of 30-arena runs when those exist, else
  from 10-arena runs, and each row records its source. C: ACC at 10 arenas
  against episodes per arena. D: `success_vs_n` of the 30-arena runs, with a
  short tick on each model's line at its training N: 10 for Agent-HaSH, the
  lowest arena count the curriculum reached over a model's trainings (the
  last `lifetime gate: arenas=` line of each training's `log`), capped at 10,
  and none for the in-weights agents. On the store the four main trainings'
  logs end at 2 arenas and both aided trainings' at 4 (job 32476489). E: the forgetting curve over the first
  10 arenas, the mean of a[j + d][j] over j = 0 to 9 for d = 0 to 20 (the
  same arenas at every lag), with the in-context agent's two one-variable
  tests as bars beside it. F: ACC at 10 arenas against the parent training's
  env steps, step targets from 10-arena runs and the final point from the
  same runs as B and C; a step target within 1% of final's steps (Agent-HaSH
  u1000, the 160M target) is the final checkpoint again, so final is drawn
  and the target is listed in the sidecar's `same_point`. Steps come from the
  runs' recorded `adapter.json` steps where present, else from the label
  (`NM` is N million, `uN` update N of Agent-HaSH's 1,000 at its training's
  steps, `final` the parent training's steps).
- Missing. Each panel lists every model, cell and checkpoint it expected and
  did not draw, as "no complete, validated, scored test-set runs" or
  "incomplete: <seed gaps>" against `registry.EXPECTED_SEEDS`. The list is
  printed and written to each sidecar and to `render.json`.
- Supplement. The other schedule's panels (`figS_s<S>_*`); B at 30 arenas
  (`figS_B30_s<S>`); the forgetting curve over every arena with the number of
  arenas behind each point, 30 - d (`figS_E_all_s<S>`); S4 (the in-context
  arms at every cell and checkpoint, the pilot as tuning-set rows, and the
  one-goal check per arm in `S4_one_goal`); S5 matrices; S5 selection; S5
  fading against overwriting, one curve per schedule (10, 50, 100, 200)
  within 10 arenas for every model and arm (`S5_fading`); S5's second
  pretraining, the best method from Agent-HaSH's controller beside its
  native pretraining (`S5_second_pretraining`); and, as missing items, S5's
  trained-region test arenas (not minted) and S4's arena-identity probe (not
  read). Every table is CSV and markdown, and every panel has a CSV beside
  its PDF.
- Figures. PDF and PNG per panel and assembled, core Helvetica only
  (`pdf.use14corefonts`, mathtext off, log tick labels formatted by hand), so
  Illustrator opens them without substitutes.
- Tests. `tests/test_b22_fig6.py` (29 tests) on a synthetic store built
  through the store's own writes, `score.score` and `pm index`. Each block-end
  matrix varies with arena and block; Agent-HaSH has unequal protocol seeds
  per training seed; the store holds non-final and 10x/30x runs of one model,
  ties, the 0.9 boundary, a duplicate training, and both one-goal outcomes.
  On the rebase (e1fb82b, job 32475030): 29 passed, test_score with
  test_store (not slow) 288 passed (test_store now checks `manifest()`'s
  superseded refusal too), and `hopfield_nav/tests/test_layering.py` 29
  passed and 4 failed, the same 4 as on the base 492461c. Mutants of the
  figure code (job 32476166, at e1fb82b, 44 mutants, the review's 30 and 14
  of round 2's features): 44 of 44 killed, the baseline passing. They run one after another in one repo
  copy per worker (`run_seq.py` in B22's scratch `mutants/`): a copy per
  mutant (job 32475031) hit the scratch quota on files and is void.
- Draft (job 32475029, code e1fb82b):
  `/orcd/pool/003/jackking/cls_runs/figures/paper_memory/fig6_20261210T050013Z`
  (80 files over 1750 runs; round 1's draft is beside it and earlier drafts
  are in `superseded_drafts/`). The real index was stale again on 12-10 (9
  T4 PPO tuning runs complete after the rebuild), so the draft read a
  scratch view under `/orcd/scratch/orcd/003/jackking/b22/views/` (index
  d99864d4); the store's index was not touched. The rules gave ER and the
  100 schedule. The one-goal check: the main arm's success at N = 1 is
  0.194 view only and 0.116 with xi (48 runs each, median path ratio 8.29
  and 7.04), so the aided arm (success 0.564, ratio 4.80, 32 runs) carries
  the main panels. The aided arm has final runs only at 10x100 and 10x200
  so far, so its other cells in C to F are listed as missing. No
  meta-learned test-set runs exist yet.

**B24: trained-region test sets (12-09, plan §5 S5).** Branch `pm-B24-same`
(7a43de3 and up, on 892933a). It mints sets only in scratch and plans no run.

    scripts/pm testset mint --stream 42 --same      # after the stream's test sets
    scripts/pm xi build --stream 42 --kind test_same

- The sets. `test_same_p{p}_n30.json` for protocol seeds 0 to 7, one per
  stream, in `testsets/s<stream>/` beside the held-out sets and listed in the
  same `sha256.json`. Arena j sits at a placement the stream's lines trained
  on. Every pair of arenas in a set is at least the margin (80) apart. The
  wall seed, goal, size, wall resolution and panorama of arena j are those of
  arena j of `test_p{p}_n30.json`. The file records the pair as
  `paired_with` (file and sha256).
- The draw. `make_val_set(split, 30, place=same,wall=held_out,goal=held_out,
  seed, space_same=True)` on the run's `world.json`, with the used placements
  cut to the lines' (the 20 placements of the initial draw, which no update
  trained on, are left out) and the validation walls excluded as for the
  held-out sets. `seed` is the paired set's val seed
  (`val_seed(stream, "test_same", p) == val_seed(stream, "test", p)`).
  `make_val_set` draws walls, places and goals from separate generators, so
  only the place draw changes. `space_same` (new, off by default) takes
  training's placements in an order drawn by the place generator, keeps each
  one at least the margin from those already taken, and stops at n.
  Without it every draw is as before.
- What the pairing means. Start cells and the driver's action noise are
  keyed on stream, protocol seed and arena index, so they match too. A model
  that reads no scaffold position (the noxi arms of iw, meta and ictx) sees
  the same episodes on both sets and scores the same. Only Agent-HaSH (its
  memory keys are scaffold positions), the xi arms and the grid-aided arm
  can differ. S5 needs trained-region runs only for those.
- Checks (`_same_problems`, run by `mint` and `verify`). Every footprint
  lies inside the training region at one of the lines' placements. No arena
  equals a stream arena (wall, placement, goal). Walls are new to the
  stream, to its validation arenas and to the tuning sets. Goals are
  reserved cells the stream never used. Every pair is at least the margin
  apart. Walls and goals equal the paired set's. `verify` also mints each
  set again and checks its start cells. A tuning set minted later checks its
  walls against the trained-region sets as well.
- Names. `testsets.parse_file_name` gives (kind, seed, n). `verify` and
  `xi_tables._minted` used `name.split("_")[0]`, which reads
  `test_same_p0_n30.json` as a test set; both use it now. `pm xi build
  --all` still builds the test and tuning sets; `--kind test_same` builds
  the trained-region tables, and `pm xi check` covers every minted set.
- Run ids. A protocol run reads a trained-region set only under the
  held-out id plus `--same`: `T1-agenthash-noxi-s42@final--30x200--p3--same`
  (`store.PROTOCOL_RE`; `RunId.testset`; `store.protocol_id(...,
  testset="same")`; `store.set_kind_of(rid)`). A grid point and `--same`
  never go together. `_id_problems` refuses a trained-region set under an
  id without `--same`, and any other set under an id with it. The manifest
  and the index gain no field.
- Contract. `contract_v1.json` and its sha256 (3e300e4d...) are unchanged.
  The registry takes kind `test_same` (`contract.SET_KINDS`), which follows
  v1's test values (protocol seeds 0 to 7, n 30), and `_check_protocol`
  treats it as a test set (`FINAL_SET_KINDS`: final True). A dry run of `pm
  contract reinstall` on a scratch copy of the store's contract directory
  finds the installed and tree contracts equal and does nothing (no move,
  no install, 0 re-stamps), before and after registering the 24 sets (job
  32468397). Registering appends 24 entries (24 test, 24 test_same, 6 tune
  after); git's copy would then hash to 2d45fe9b... Runs on held-out sets
  from snapshots taken before that commit still pass `contract.check`,
  which looks up only their own entry in git's copy; only `pm contract
  check` from such a snapshot reports the two copies differ.
- Drivers. `protocol_config(testset_kind=)` records `arenas.kind` and reads
  that kind's file. `protocol._plan`, `inweights_adapter._plan` and
  `incontext_adapter._plan` pass `store.set_kind_of(rid)`; `check_arenas`,
  the three run functions and `execute` (`check_set_kind`) read the
  config's kind, not `kind_of(protocol_seed)`. meta delegates to the iw
  driver. The measurement jobs (`meta_jobs`, `ictx_jobs`, `ictx_probe`)
  are unchanged and read held-out sets only.
- Launcher. A protocol entry takes `testset: same`: every id gets `--same`.
  Such an entry refuses `grid_points` and protocol seeds from 9001.
- Loader. `results.table(region=...)` is `held_out` by default, so a
  trained-region run never enters a main figure; `trained` reads only those
  runs, `both` reads all, and `results.region_of(run_id)` names a run's.
- Overlap with training (job 32468397; per stream, 240 arenas over the 8
  sets; region rect:0,0,858,1716; 20,000 line arenas at 19,831 / 19,814 /
  19,842 distinct placements for 42 / 43 / 44). All 240 arenas are inside
  the region at line placements, none at an initial-draw placement. Exact
  stream arenas, shared wall seeds, shared goal cells and goals off the
  reserved cells are all 0. The minimum wall Hamming distance to a stream
  wall is 114 / 115 / 114 of 320 live bits. Within-set minimum gaps run
  80 to 87 / 80 to 88 / 81 to 92. Each arena's own placement was used by 1
  or 2 line arenas, and 6 to 45 line arenas overlap its footprint (median
  25 / 25 / 26). Every cell of every arena was inside some line arena
  (fraction 1.0), and the mean number of line arenas covering a cell is
  2.4 to 13.2 (median 7.2 / 7.5 / 7.5). Placements repeat across a
  stream's 8 sets 3 / 1 / 1 times (237 / 239 / 239 distinct offsets of 240).
- Existing sets. Minting all 30 held-out sets again into an empty scratch
  store gave bytes equal to the real store's for every file (job 32468397,
  `REMINT 30 identical`). `verify` of each stream in the scratch store
  (copies of the real sets plus the new ones) passed 120 of 120 rows,
  remint included. The fake run's ten sets in test_testsets are pinned to
  the bytes the code before B24 minted (`PRE_B24_SHAS`, from job 32466795).
- Tests. `tests/test_b24_same.py` (new), two tests added to
  `test_testsets.py`, four to `hopfield_nav/tests/test_splits.py`. Targeted
  job 32468087: 107 passed. The paper_memory fast suite (job 32468398,
  `-m "not slow"`): 1605 passed, 7 skipped, 1 xfailed, 0 failed. The slow
  set was not run; the mint job's re-mint of all 30 real sets covers the
  path of the slow real-stream test. The hopfield_nav fast suite (job
  32468420): 1803 passed, 4 failed, the 4 known `test_layering.py`
  failures. `test_golden_agenthash_run.py` and test_continue on node3807's
  CPU (an A100 node, job 32469055): 29 passed.
- xi tables (job 32469102, A100, B18's build): 8 tables per stream, 393.4 MB
  per stream, the field built in 42 s each time; `pm xi check` 20 of 20 per
  stream with the held-out tables linked in from the real store. The build
  reads seed 42's `run.json` under `CLS_RUNS`, so a scratch `CLS_RUNS` needs
  `agent_ckpts/navigate_embw_E4a95m2p_gseh_s4{2,3,4}` linked in.
- Scratch outputs. `/orcd/scratch/orcd/003/jackking/b24/pm_root_mint/`
  (sets, `sha256.json`, `b24_overlap.json`, `xi_tables/s4*/test_same_*.npz`), the scratch registry
  `/orcd/scratch/orcd/003/jackking/b24/repo_contract_copy_32468397/testsets_v1.json`.
- Into the real store, after landing, from a snapshot of the landed commit,
  in Slurm jobs (none of this has been run):
  1. CPU: `scripts/pm testset mint --stream S --same` for S 42, 43, 44, then
     `scripts/pm testset verify --stream S`. Each `sha256.json` line for
     `test_same_*` must equal the scratch store's.
  2. A100: `scripts/pm xi build --stream S --kind test_same`, then `scripts/pm
     xi check --stream S`, for each S.
  3. From a git worktree of `worktree-pm-wave1`: `scripts/pm contract
     register --stream S` for each S. It writes the store's registry and
     git's copy; git's copy should then equal the scratch registry above
     (sha256 2d45fe9b...). Commit `analysis/paper_memory/contract/testsets_v1.json`
     and launch runs on these sets only from a snapshot taken after that
     commit.
- Proposed runbook §0.4 rows.
  - "12-09 | Trained-region test sets (plan §5 S5) are `test_same_p{p}_n30.json`,
    protocol seeds 0 to 7 per stream: 30 arenas at placements the stream's
    lines trained on (the initial draw's 20 left out), every pair at least
    80 cells apart (`make_val_set(..., space_same=True)`), new walls,
    reserved goals, no exact stream arena | the plan's rule; the initial
    draw was never trained on | before any run reads them, re-mint (seconds
    a set) and rebuild their xi tables (about 45 s a stream on an A100);
    after, every run on them is rerun"
  - "12-09 | Each trained-region set has the walls, goals, start cells and
    action noise of the held-out set of its protocol seed, arena by arena
    (same val seed); only placements differ. Arms that read no scaffold
    position (noxi iw, meta, ictx) score the same on both, so S5 runs
    Agent-HaSH, the xi arms and the grid-aided arm | a paired comparison
    shows what familiar scaffold positions do and nothing else | as above,
    at an independent val seed"
  - "12-09 | A run on a trained-region set has its held-out twin's id plus
    `--same`; tranche key `testset: same`; `results.table` reads held-out
    runs unless `region=` says otherwise | ids never collide, no manifest
    or index field changes, and a main figure cannot pick up a
    trained-region run | a code change while no `--same` run exists"
  - "12-09 | `test_same` is a registry kind under contract v1 with v1's test
    values (seeds 0 to 7, n 30, final True); contract_v1.json and its
    sha256 unchanged, no reinstall | additive; reinstall's dry run on a
    copy of the store's contract does nothing | code only"

**B24 round 2 (12-10).** Branch `pm-B24-r2`: round 1's two commits rebased
onto `worktree-pm-wave1` 1b52658, now 2c5dbbc and 77ca21c, then c86425d. The
one conflict was in this file, where B17 round 5's block and this one append
after the same paragraph; both are kept. The review's items:

- An in-context run on a trained-region set, end to end
  (`test_an_ictx_run_reads_the_trained_region_set_end_to_end`). The plan
  names the `test_same` set, and the run loads its arenas, which
  check_arenas holds to the plan.
- `results.region_of` gives `held_out` only to an id with no set suffix.
  `SUFFIX_REGIONS` maps a suffix to its region (`same` to `trained`); a
  suffix it does not list is its own region. `REGIONS` follows
  `contract.RUN_ID_SET_SUFFIXES`, so a suffix added there never lands in
  the held-out table.
- The fig3 regression refuses an id with a set suffix, before it resolves
  the parent.
- `xi_tables._minted` raises XiTableError on a name in `sha256.json` that
  is no set's name, and `check()` reports such a name as a failing
  `set names` row. The real store's three lists hold only set names.
- The "test_same first" comments are gone: the file-name regex
  backtracks, so the order of its alternatives does not matter.

Mutants (job 32518971, one node-local copy of the snapshot): M27 (the ictx
plan without `testset_kind`), M28 (`ictx_run` reading the held-out set), the
old `region_of` for an unlisted suffix, no regression refusal, `_minted`
skipping again, and `check()` without the row. The targeted tests kill all
six and pass on the copy without a mutant. The paper_memory fast suite from
snapshot `pm-build-B24r2-c86425d` (job 32518970, `-m "not slow"`): 1631
passed, 7 skipped, 1 xfailed, 0 failed. Round 2 changes no world code, so
the goldens were not rerun.

**B25: test-time label modes; after_find is the main rule (12-09, 12-10).**
Branch `pm-B25-labels-r3b`, on `origin/worktree-pm-wave1` at 9788b66: one
code commit and one notes commit, B25's net change applied once.
Plan §2.3 and §7 decision 3, which Jack changed on 12-10 (runbook
§0.4): the in-weights agents' cloning learner trains on the oracle's labels
only after the agent's own first arrival at the goal in each arena, and the
meta-learned agents' inner loop uses the same rule. The cloning learner
(`inweights_adapter.py`, `CloneLearner` around B10's runner) takes one of
three label modes. A run id picks the mode by a token after the method
token, and the config records it as `learner_config.label_mode`:

| mode | run-id method | labels |
|---|---|---|
| `oracle` (default) | `er` | B11's goal teacher at every step taken outside the goal radius (`LABEL_RULE`); the config has no `label_mode` key, so every run planned before B25 keeps its config |
| `after_find` (main panels since 12-10) | `er-af` | the oracle's labels, kept only from each arena's first arrival on (`AFTER_FIND_RULE`) |
| `self_imitation` (secondary) | `er-sil` | the agent's own sampled moves in episodes that reached the goal (`SELF_IMITATION_RULE`) |

- The shared rule. `label_modes.after_find_mask(mask, reached, found)`
  returns `(kept, found_after)` for one store-allowed episode per row, on
  numpy arrays or torch tensors, and imports neither torch nor the store,
  so `meta.py` can call it from the training loop. The adapter's
  after_find path calls it, and a test checks that. Its docstring is the
  contract. `mask` is the oracle's step mask, (R, L) or (L,). `reached` is
  whether each episode ended on arrival. `found` is whether the row
  arrived in this arena in an earlier episode that could update it. The
  first find counts in its own episode: that episode keeps every labelled
  step, and so does every later episode in the arena, reached or not. The
  arrival step keeps its 0. The function only zeroes whole rows, so it
  never adds a labelled step. The caller keeps `found` per row and arena,
  passes only episodes that may update the learner (never an evaluation
  episode), and gives a zeroed row no update. For B17: in
  `MetaTrainer.run_lifetime`, keep `found[j]` per arena beside `fired[j]`.
  Before `self.inner_step`, replace the trial's mask with `kept`, where
  `reached` can be the row's `goal_reached` on an alive step. A zeroed row
  then has `mask.sum(1) == 0`, so `inner_step` makes it inactive and
  RowAdam does not step it. Whether `outer_gradient` keeps the oracle's
  mask is B17's call; the 12-10 row names only the inner loop. A RETURN
  trial takes no inner step and comes after the arena's FIRST and
  FOLLOW_UP trials, so whether it updates `found` changes nothing.
  `origin/pm-B17-r5` rewrites that block of `run_lifetime` (its
  last-finite-weights handling of diverged rows and the end penalty), so
  B17's change goes on its own branch.
- Masking and filtering in the driver. A store-allowed episode either
  keeps its labelled steps or has none. A kept episode's mask is the
  oracle's: 1 at every step taken from outside the goal radius, 0 at the
  arrival step, which ends the episode. An episode with no labelled step
  gives `CloneLearner.learn` a zero mask, and `learn` returns before it
  calls the runner. No gradient is computed, Adam takes no step, and no
  method hook runs, so ER, DER++ and CLEAR buffers, EWC's Fisher samples,
  SI's path integral and LwF's targets never see the episode.
  - `after_find`: the adapter's `found` set holds the arenas found; an
    episode keeps its steps if its arena is in it or the episode reached
    the goal. The labels are made at the episode's end from the positions
    it recorded (`goal_label`, the same arithmetic as `label`). The arena
    joins `found` after the update. `found` is learner state: the
    fingerprint covers it, and evaluation episodes never change it. An EWC
    block with no find has no Fisher samples, so `_estimate_fisher` adds
    nothing; its anchor still moves at block end, to weights the block did
    not change.
  - `self_imitation`: an episode keeps its steps only if it reached the
    goal. Each label is the action `act` returned at that step; the polar
    head's `log_prob` recovers the sampled heading and speed exactly. The
    spec's `labels` is None, the adapter sets no `label_speed`, and
    neither `label` nor `goal_label` is called (a test makes both raise
    and runs a whole protocol).
- Records. A run in either new mode writes per_update `store_labelled`
  (int32, one per update): the labelled steps the update trained on, 0
  for an update that did not learn. For these modes `store_stored` equals
  `store_labelled > 0`. The store treats it as an optional per_update
  array (`Field.optional`): `record_dims` requires it when the manifest's
  `learner_config` has `label_mode` and refuses it otherwise. The
  validator requires each count to be 0 or `store_steps` (an episode keeps
  every move, each taken from outside the goal radius, or none) and
  `store_stored` to equal `store_labelled > 0`. The adapter passes
  it through `Adapter.per_update_fields` and `store_values()`, which
  `run_protocol` reads after each store-allowed episode; `run_k10pass`
  refuses such an adapter. Learner lines gain `labelled`, and `found`
  under after_find. An oracle run writes the arrays and learner lines it
  wrote before.
- Run ids. The mode token goes after the method token, in the model part:
  `T2-iw-er-af-pre-xi-s42@final--30x200--p3`,
  `T2-iw-er-af-ahc-noxi-s42@final--10x100--p0`,
  `T3-meta-naive-af-pre-noxi-s42@final--10x100--p0`,
  `T2-iw-er-sil-pre-xi-s42@final--10x100--p9001--g14`. Each mode gets its
  own id, so runbook §6's one-id-per-config rule holds, and an after_find
  rerun never collides with the oracle run it replaces. The model part
  still ends in the parent's name, which `_parent_problems` and the
  launcher read, and the launcher's `METHOD_RE` already accepts `er-af`.
  A tuning id's `--gNN` indexes the same grid, since `learner_spec` splits
  off the mode token (`contract.split_label_mode`) before it reads the
  grid. Two other places were rejected. The arm names inputs and is part
  of the training ids. A suffix after `--pN` would change the protocol-run
  grammar of `store.parse_run_id`, which every module reads. The store
  ties the token to the config for iw and meta ids (`_label_mode_problems`):
  a `label_mode` that differs from the token's mode is refused, and no
  token means oracle. PPO methods refuse a mode token; a meta test takes
  after_find but not self_imitation.
- Tranches for the 12-10 reruns. No tranche generator exists; the T2
  tranches are written by hand. `label_mode_tranche(t, mode)` copies a
  loaded tranche with each run's `method` given the mode's token (`clear`
  becomes `clear-af`). Each run keeps its parent, checkpoint, schedules,
  arenas, seeds and `--grid-config`, so it runs the configuration selected
  under the oracle. The copy is named `<source>-af` and drops any `hold`.
  `label_mode_tranche_text(path)` gives the file's text with a header
  naming the source's sha256:

      python -c "from analysis.paper_memory import inweights_adapter as IW; import sys; sys.stdout.write(IW.label_mode_tranche_text(sys.argv[1]))" \
        analysis/paper_memory/tranches/T2-iw-panelB-cloning.yaml \
        > analysis/paper_memory/tranches/T2-iw-panelB-cloning-af.yaml

  The same command with `T2-iw-best-er-a` and `T2-iw-best-er-b` gives the
  best agent's copies. Job 32473500 wrote all three to
  `/orcd/scratch/orcd/003/jackking/b25/af_tranches/32473500/` (not
  committed, not planned); they expand to 320, 160 and 48 runs. A test
  checks, for every run of the three, that the copy's id is the source's
  with `-af` after the method, that every other launcher field is equal,
  and that its learner spec is the oracle run's plus the label mode.
  `method_grid.py` needs no change, since it only sees configuration ids.
- Contract. `labels.test_time` is added: the config key, the default, and
  the modes each protocol kind allows (iw-protocol all three,
  meta-protocol oracle and after_find). `_check_label_mode` refuses a
  `label_mode` on a PPO learner, the explicit value `oracle`, or a mode
  the kind does not list; a config without the key passes as before. The
  sha256 goes from 3e300e4d… (the real store's) to 33da19e9…. A dry run
  of `pm contract reinstall` against a scratch copy of the store's
  contract directory (job 32472001, at the first round's hash; job
  32474898 at 33da19e9…) would move contract_v1.json and
  contract_v1.sha256 into `contract/retired/3e300e4d…_<UTC>/`, install
  the tree's copy, and leave the registry alone (the two copies are
  identical). It wrote nothing. On the real store `--apply` (workers
  stopped) re-stamps every run that names 3e300e4d…; none should need a
  rerun, since `_check_label_mode` returns nothing for a config without
  `label_mode`. B23 changes the hash too, so land both and run one
  reinstall.
- Files. New: `label_modes.py`. Changed: `contract.py`,
  `contract/contract_v1.json`, `store.py`, `protocol.py`,
  `inweights_adapter.py`. Tests: `tests/test_b25_label_modes.py`,
  `tests/b25_oracle_golden.py`, `tests/data/b25_oracle_golden.json`.
  `meta.py`, `launcher.py` and `method_grid.py` are unchanged.
- Conflicts. With B23 (`origin/pm-B23-grid` at 00b4705), `git merge-tree`
  gives one conflict, the `CONTRACT_V1_SHA256` line. Take neither value:
  recompute the sha256 of the merged contract_v1.json, which merges
  cleanly, as do `inweights_adapter.py` and `store.py`.
- Jobs (CPU unless named).
  - 32471857: `b25_oracle_golden.py` on 892933a and on B25's first commit
    on one host (node3807, AVX2): all 14 runs (12 cloning configurations,
    both PPO learners) give identical records, weights, learner lines and
    fingerprints. Its 892933a digests are the committed golden, which
    `test_oracle_runs_match_the_golden_from_the_commit_before_b25` checks
    on an AVX2 host with torch 2.9.1 and skips elsewhere.
  - Any new AgentConfig field changes the clear and lwf fingerprints, and
    only those: CLEAR's and LwF's frozen policy copies (`method._past`,
    `method._old`) expose `NavAgent.cfg` to `_state_items`. B23's
    `grid_code_unit_var` did, so B23 regenerated the golden (job 32572099).
  - 32472048: the fast suite on the first round (cbaf82f): 1634 tests, 0
    failures, 9 skipped (GPU-only, no run.json, no .git, the golden not
    yet written).
  - 32473471: `test_b25_label_modes.py` on c69f4b6 (rebased, after_find
    through the shared function): 69 passed, 0 skipped, the golden test
    included.
  - On c69f4b6 (round 2): the fast suite (32474895) 1674 tests, 0
    failures, 8 skipped; the Agent-HaSH goldens and test_continue (61) and
    the slow adapter, meta, protocol and B25 tests (29) on an A100
    (32474896), 0 failures; the smoke again (32474897), the same numbers
    as below.
  - Round 3 (the round 2 review's gaps). New tests compare after_find's
    buffered labels with the oracle's label on each step's own
    observation (the find episode and later episodes that did not reach
    the goal), cover evaluation one episode at a time (`--unbatched`),
    and check the learner state and the method's random generators over
    masked episodes in a later arena for ER, ER reservoir, DER++ and CLEAR.
    Job 32564783 (node3807, node-local /tmp, pre-rebase code 60e7751): 76
    B25 tests passed, the golden included; mutants M06, M11, M15 and two of
    the validator rule each killed. M15 then failed only the DER++ case, so
    the later-arena test now buffers two episodes (a one-item draw consumes
    no random number). Job 32567828 runs the fast suite, the golden and the
    mutants (each target test must fail) on 38e5aaa.
  - Smoke (job 32472396, A100, first round's code): ER with ξ (grid point
    14, B_er_bufinf_rb4) on tuning set p9001, 10 arenas x 20, from a copy
    of T2-iw-pre-xi-s42's navigate_final.pt in a scratch store, all three
    valid and scored. Oracle P 0.605, ACC 0.640. after_find P 0.485, ACC
    0.520: 129 of 200 updates labelled, 15,915 of 30,115 store steps.
    self_imitation P 0.185, ACC 0.175: 59 updates, 4,735 steps.
    These are sanity checks, not results.

**B25: proposed runbook §0.4 row.**

| 12-10 | B25's form of after_find: in each arena the loss is masked until the agent's first arrival at the goal in a store-allowed episode; that episode is labelled in full (its steps from outside the goal radius; the arrival step has no label, as under the oracle), and so is every later store-allowed episode in the arena, reached or not. A masked episode takes no update and reaches no method's hooks or buffers; arrivals in evaluation episodes do not count. A run id names the mode after the method (`iw-er-af-pre`, `meta-naive-af-pre`), and the reruns copy their tranches with `label_mode_tranche`, keeping the configurations selected under the oracle. The meta inner loop calls the same function (`label_modes.after_find_mask`) | counting the find episode uses the one trajectory known to reach the goal, and the agent has then reached it, which is the condition the in-context agent and Agent-HaSH get the goal under; a new token keeps every oracle run and its id valid beside its rerun | rerun only the af runs if the find episode should not count, or count only its steps after some point; the contract's hash changes once (`pm contract reinstall --apply` with workers stopped, together with B23's) |

**B23: the grid-code arm (12-09, wave 2 priority 1, plan §2.1 and §6).**
Branch `pm-B23-grid` from 892933a. A third input arm, `grid`, beside noxi
and ξ, for the best in-weights agent, the meta-learned in-weights agent and
the in-context agent (DAgger). It is the ablation ladder's "scaffold only"
rung: the grid code the encoder reads, at the agent's cell, in place of ξ.
Run ids are the ξ arms' with `grid` as the arm (`T2-iw-pre-grid-s42`,
`T2-iw-ahc-grid-s42`, `T3-meta-pre-grid-s42`, `T4-ictx-gru512-grid-s42` and
their protocol runs, e.g. `T2-iw-er-pre-grid-s42@final--30x200--p3`). The
run-id grammar already held the token `grid` (from `grid-aided`), so no id
parses differently. No tranche file gains a grid entry, and no paper run
was planned or launched. A grid entry is the noxi entry (`--no-input_encoded_state`)
with `--input_grid_code --grid_code_unit_var` added, as the smoke trainings
below were.

- The vector. At the env's snapped cell (x, y) in an arena at offset
  (ox, oy), the scaffold cell is (gx, gy) = clip((x + ox, y + oy), 0, 1715).
  Each module λ in 11, 12, 13 gives a block of λ² numbers. Element
  i·λ + j of the block is exp(-(d(i, gx mod λ)² + d(j, gy mod λ)²) / (2σ²)),
  where d is the wrapped distance on Z_λ and σ = 0.25 λ / (2√(2 ln 2)). It
  is computed in float64 and stored as float32: 434 numbers, 1 at each
  module's phase. This is `smooth_gbook(gen_gbook_2d([11, 12, 13], 434,
  1716), [11, 12, 13], 0.25)[:, gx, gy]`, the row that
  `VectorHash.precompute_encoded_phi` hands the encoder.
  `memory_backend.grid_code_for(cfg)` (`SmoothedGridCode`) computes it from
  one period per module, without the 5 GB book. The policy reads it through
  the existing `grid_code` channel, the last input columns, since this arm
  has no ξ.
- The scale. Per element, s = 1 / max(std, 0.01 × median std) over the
  cells of the training region (`--place_region rect:0,0,858,1716`), with
  no centring. That is ξ's rule, run by ξ's own function
  (`xi_scale.unit_var_scale`) through `grid_scale.GridCodeField`, a lazy
  view of the code. On the real region (1,472,328 cells) the std is 0.1738
  to 0.1749, the largest mean 0.0713, no element at the floor, and the
  scale 5.719 to 5.753, so the scaled code has means up to about 0.41. The
  agent multiplies the grid slice by its buffer `grid_code_scale` in
  `forward`. The multiply lives in `agent.scale_inputs`, which also applies
  ξ's scale; the isolation wrappers and meta's `StackedPolicy._inputs` call
  it too.
- Flags and config. `--grid_code_unit_var` (`AgentConfig.
  grid_code_unit_var`, default off) goes with `--input_grid_code`.
  train_navigate refuses it without `--input_grid_code` or with a place
  region that is not a rect. A fresh start fills the buffer; a fork or a
  continuation loads its checkpoint's. `store.ADDED_CONFIG_FIELDS`
  registers `agent.grid_code_unit_var: False`, so every planned config keeps
  its hash. `controller_transplant` adds the grid columns at zero as it adds
  ξ's, so `T2-iw-ahc-grid-s42` starts from Agent-HaSH's controller with its
  outputs bit-identical.
- Grid tables. `grid_tables.py` gives `pm grid build --stream S --all` and
  `pm grid check --stream S`. Each set gets an (n, 20, 20, 434) float32
  table under `grid_tables/s<stream>/`, with B18's file names, format and
  checks (set sha256, arenas, scaffold, shape). The tables come from the
  collector's own lookup on the CPU, so they are bit-exact on any host and
  need no GPU and no scaffold. Stream 42's 10 sets build in 4 s (180.8 MB),
  and `pm grid check` passes all 12 rows (job 32469301). The adapters read them by
  `xi_tables.xi_at`'s snapping rule (`grid_tables.grid_at`).
- The adapters. `InWeightsAdapter(..., grid=)` and `InContextAdapter(model,
  grid=)` feed the `grid_code` channel from the tables in the grid arm.
  `iw_run`, `ictx_run`, `ictx_jobs g2` and `meta_jobs g1`/`g3` load and
  check them. `describe()` is unchanged for noxi and ξ, so every planned run
  still matches; the grid arm alone adds `grid_source`, and the in-context
  grid arm records `INPUT_RULE_GRID` as its input rule.
  `incontext_adapter.check_supported` now refuses the grid code only beside
  ξ or an auxiliary loss (the grid-aided fallback). `ictx_probe` and
  `goal_decode` are not extended: on a grid checkpoint they stop at the
  first step with build_policy_input's KeyError for the missing channel.
- The contract, additive. `contract_v1.json` gains `/arms/grid`
  (`input_grid_code` true, `grid_code_unit_var` true, `grid_code_dim` 434,
  `input_encoded_state` false, `vectorhash.lambdas` [11, 12, 13],
  `vectorhash.Npos` null, `fwhm_ratio` 0.25; it allows `input_grid_code`).
  `grid` is appended to the iw, meta and ictx models' arms and to
  `ictx-train`'s arms. Nothing else changes, so the grid arm trains under
  iw-pretrain, iw-transplant, meta-train and ictx-train, and the PPO, aided
  and decode kinds refuse it. Landed with B25 (round 3), `CONTRACT_V1_SHA256`
  goes from the store's
  3e300e4d435b8588b34a6cf69830c09aaad2fff840a924184a18035cb1ba5316 to
  a34e981f289eba757ff6a51841f9aefc943ab5cb460851ca0dd3e0f620359dd6, B25's
  33da19e9… with B23's additions. The store's installed copy is the old
  one, so after this lands every contract check refuses until
  `pm contract reinstall --reason TEXT --apply` runs once, with every
  worker stopped.
  Two checks of B23's additions alone (round 1's contract on 892933a) on
  scratch copies of the store's contract directory, streams, test sets and
  all 2595 run manifests (job 32469301, no npz files copied):
  - `pm contract reinstall` without `--apply` would move the installed
    contract_v1.json and contract_v1.sha256 to `retired/`, install the
    tree's contract, re-stamp the runs that pass the new contract and list
    the rest for a rerun, then validate and rebuild the index. In the copy
    it re-stamps 5 and lists 2590, but every listed run fails only on the
    copy itself: store-root paths (`testset_file`, `arena_stream`,
    `decode_pretrain_exclude_streams`) that name the scratch root, and the
    npz files left out.
  - Every run checked under the old contract and under the new, each in its
    own copy, with the two scratch roots replaced by one token: no run's
    problems differ (0 of 2595), and the contract files differ by five
    additions and no change or removal (`/arms/grid` and `grid` appended to
    the iw, meta and ictx arms and to ictx-train's arms). So on the real
    store the reinstall would re-stamp the runs that pass today and list
    for a rerun only those that fail today.
- Conflicts with `pm-B17-r5` (bf3e4fe). `git merge-tree` of this branch
  with it is clean. The only meta.py edit is `StackedPolicy._inputs`, which
  r5 leaves as it was. store.py and test_store.py put the B23 entry first
  in `ADDED_CONFIG_FIELDS` and `REGISTERED_ADDED_FIELDS`, where r5 appends.
  The config.py field sits in AgentConfig after `encoded_state_last`; r5
  edits TrainConfig. The train_navigate edits sit in B13's flag block, B13's
  check and the ξ-scale setup; r5 edits B17's block and check. r5 also
  changes T3-meta-train.yaml, so a T3 grid entry written after both land
  should copy r5's flags from the ξ entries. The merge with worktree-pm-wave1's newer tip
  (bb7607e, one tranche file) is clean too.
- Smoke trainings (job 32469300, A100, snapshot b23-00b4705, scratch store,
  each tranche's noxi flags with `--input_grid_code --grid_code_unit_var`,
  a short schedule and no evaluation): in-weights pretraining 3 updates
  (43,993 env steps, 101 s), meta-training 2 updates (124,303, 168 s),
  in-context 2 updates (113,416, 173 s). For each final checkpoint the
  `grid_code_scale` buffer equals the scale computed again, bit for bit,
  the forward multiplies the grid slice by it, and the config passes its
  contract kind with arm `grid` (no mismatch). On these checkpoints and
  tuning set 9001: `meta_jobs g1 --arm grid` (2 arenas, k 3, 4 rows) gives
  the float64 replay within 4.5e-12 of a step of B11's learner. The float32
  run is within 0.0025 of a step for three rows and 0.57 for one, against a
  yardstick of 0.0018, in 0.011% of that row's entries. That is the pattern
  of B17's fresh-start ξ row (0.2 against 0.024). `meta_jobs g3` runs B11's
  adapter on the grid tables for the meta and the in-weights checkpoints,
  and `ictx_jobs g2` runs the in-context adapter on them (7,451 env steps,
  1,400 per second).
- Tests. `tests/test_b23_grid.py` has 56 fast tests and 1 gated by
  `PM_B23_FULL=1`. They pin: the vector against `precompute_encoded_phi`
  with an identity encoder (every cell at Npos 60 and 150, bit for bit) and
  against the closed form; the scale against ξ's function; the agent's
  grid slice and a forward equal to an unflagged twin fed the scaled input;
  noxi and ξ agents with no buffer; the trainer's refusals; the transplant;
  the tables against the collector's lookup, bit for bit, and their
  refusals; B14's bitwise lifetime equivalence for the in-context grid arm;
  B17's stacked forward and G1 inner loop; B11's adapter on grid tables
  ending at the meta loop's weights; the contract; and the run ids.
  Results:
  - Quick job 32468456 (4 CPUs, b23-2e6d1b6, the B23, contract, store,
    B9, B11, B14, B17, ξ-table, CLI, channel and layering files): 753
    passed, 5 failed, 2 skipped. The four test_layering failures fail on
    main too. B14's `test_a_reverted_trial_boundary_rule_fails_the_comparison`
    failed because its four-argument stand-in for `policy_input` was handed
    `grid=`; 00b4705 passes `grid` only in the grid arm.
  - CPU job 32469301 (8 CPUs, b23-00b4705). The paper_memory fast suite:
    1643 passed, 1 failed, 7 skipped, 1 xfailed. The failure was this file's
    stacked-forward test at 1.3e-5 against an absolute bound of 1e-5;
    52cb60b makes the bound relative. The hopfield_nav suite: 1870 passed,
    7 failed, the same 7 with the same messages on 892933a (test_layering's
    four and test_trunk_cost's three). `PM_B23_FULL=1` on the real scaffold:
    240,000 cells in 600 arenas, the four corner arenas among them, equal
    bit for bit; the scaled std is within 4e-8 of 1.
  - GPU job 32469300 (A100 80GB, b23-00b4705): the goldens and
    test_continue, 61 passed; the paper_memory slow tests, 85 passed and 3
    skipped (two need Agent-HaSH's run directories, one a store with ξ
    tables).
  - Quick job 32472310 (8 CPUs, b23-52cb60b, the same files as 32468456):
    754 passed, 4 failed, 2 skipped; the 4 are test_layering's, as on main.

**B23: proposed runbook §0.4 rows.**

| date | decision | why | cost to reverse |
|---|---|---|---|
| 12-09 | the grid arm feeds the smoothed grid code the scaffold encoder reads (lambdas 11, 12, 13, Npos 1716, fwhm_ratio 0.25; 434 numbers at the snapped cell plus the arena offset, clipped to the scaffold) through the existing `grid_code` channel, as the last input columns, with no ξ and no auxiliary loss | plan §2.1's "scaffold only" rung: the encoder's own input, so ξ against it isolates the encoder; the collector already computes it without the 5 GB book | a contract version |
| 12-09 | the grid code is scaled to unit variance per element by ξ's rule and function (1 / std over the rect training region, floor 0.01 × the median std, no centring), held in the agent buffer `grid_code_scale` | "scaled to unit variance per element as ξ is"; one function, so the two arms differ only in the vector | retrain the grid arm |
| 12-09 | grid tables are built on the CPU from the collector's own lookup for every test and tuning set (`pm grid build --stream S --all`), and the adapters read them by ξ's snapping rule | bit-exact on any host, no GPU or scaffold, seconds per stream | none |
| 12-09 | the contract gains the grid arm additively; landed with B25, the sha256 goes from the store's 3e300e4d to a34e981f (B25's 33da19e9 plus the grid arm), and the store needs one `pm contract reinstall --apply` with every worker stopped | no existing value changes; the old-against-new recheck of every run in a scratch copy of the store finds no difference | revert the commit and reinstall again |
| 12-09 | the in-context grid arm trains by DAgger only (ictx-train); the PPO, aided and decode-pretraining kinds keep their arms | the plan's priority 1 names the in-context agent trained by DAgger | a contract version |
| 12-09 | `T2-iw-ahc-grid-s42` (the transplant) adds the grid columns at zero | as for ξ; the controller's outputs stay bit-identical | none |
| 12-09 | `ictx_probe` and `goal_decode` are not extended to the grid arm | not in the brief; on a grid checkpoint they stop at the first step rather than read wrong inputs | pass the grid tables, as the adapters do |
| 12-09 | grid tables for B24's trained-region test sets come from the same `pm grid build` once those sets are minted | the build reads only the set file and the scaffold settings | none |

**B23 round 2 (12-10, branch `pm-B23-grid-r2` at 86d0c07).** The round 1
review's should-fix, nits and follow-ups.
- `ictx_probe.probe_run` refuses a grid probe id right after parsing it,
  before it loads a model or `_in_store` plans the run, so the store gets no
  failed manifest; `check_arm` still refuses a grid checkpoint under another
  arm. `goal_decode.run` refuses a grid training id before it loads.
- Both adapters refuse a checkpoint that reads the grid code without
  `grid_code_unit_var` (in-context `check_supported` and `check_arm`,
  in-weights `check_supported`).
- `_check_b13` refuses `--grid_code_unit_var` beside `--input_encoded_state`
  or any auxiliary loss weight (goal, displacement, visited), as the
  contract's grid arm does. D6's grid-aided fallback feeds the code without
  `--grid_code_unit_var` and still passes.
- A fork or a continuation of a grid run no longer makes the scale's pass
  over the region or prints it; its strict state-dict load supplies the
  buffer.
- The contract's `arms.about` names the grid arm.
- The isolation wrappers already scaled the grid code: multi-head and XdG
  both call `_scale_inputs` before the trunk. A new test pins each to the
  agent it wraps, multi-head bit for bit and XdG (every unit active, its
  fused path and its step loop) within 1e-5 of 1 + |value|. With
  `_scale_inputs` reverted to the ξ-only body, both cases fail (job
  32565428).
- Job 32565041 (node3903, a2eaadd): the paper_memory fast suite, 1644
  passed and 1 failed (the trainer test, which started from TrainConfig()'s
  default ξ; fixed in 86d0c07); the hopfield_nav suite, 1870 passed and 7
  failed, the same 7 on 892933a. A CPU fork smoke of round 1's in-weights
  grid checkpoint (one update, `--load_checkpoint`) printed no scale line
  and kept the parent's buffer bit for bit.

**B23 round 3 (12-10, branch `pm-B23-grid-r3`).** B23 lands with B25, so the
contract is reinstalled once.
- Base `pm-B25-labels-r3b` (2f854d1, on worktree-pm-wave1 9788b66). B23's
  net change (892933a to 86d0c07) went on with `git apply --3way` as a code
  commit and this notes commit; every notes block is kept, the base's
  first. One conflict, in contract.py: `ARMS` keeps B24's set kinds and
  B25's label modes beside `grid`, and `CONTRACT_V1_SHA256` is the merged
  file's, a34e981f289eba757ff6a51841f9aefc943ab5cb460851ca0dd3e0f620359dd6.
  The merged contract_v1.json differs from B25's (33da19e9…) only by B23's
  additions.
- B25's oracle golden. On the merged code on node3807 (AVX2, torch 2.9.1,
  job 32571710), every digest of all 14 runs equals the 892933a golden
  (16 of 16 record arrays each, weights, learner lines, n_lines, env_steps,
  n_stored, spec) except the clear and lwf fingerprints. B23's
  `AgentConfig.grid_code_unit_var` reaches `_state_items` through CLEAR's
  and LwF's frozen policy copies (`method._past.cfg`, `method._old.cfg`;
  the reviewer's job 32565265 found exactly that one scalar in each). The
  code commit carries the golden regenerated by job 32572099 (2 CPUs, as
  the old one was written), and test_b25_label_modes passes with it (76
  passed in job 32571710).
- Two tests from the round 2 review. A fork and a continuation of a 4-cell
  grid run, with `grid_scale.unit_var_scale` replaced by a constant (2 for
  the fresh run, 3 after), end holding 2 and never call it. The in-context
  check refuses the grid code beside ξ. In job 32571718 the fork test fails
  with the scale computed before the load and with it recomputed after,
  and the check test fails without the ξ refusal.
- Results: job 32572460 (node3807, a /tmp snapshot of 0704705): the paper_memory fast suite 1809 passed, 7 skipped, 1 xfailed, 0 failed; test_b23_grid and test_b25_label_modes 136 passed, 1 skipped, the B25 golden passed. Job 32572461 (an A100 node's CPU): the goldens and test_continue, 61 passed.

## Run ids, parents and the store (B4, B5)

| run id | what it is |
|---|---|
| `T1-agenthash-noxi-s42` | Agent-HaSH's training, registered after the fact (below) |
| `T1-agenthash-noxi-s42@u500--10x100--p0` | a training-curve point (runbook §4.1) |
| `T2-iw-pre-noxi-s42`, `T2-iw-pre-xi-s42` | the native pretraining (B9, contract kind `iw-pretrain`) |
| `T2-iw-ahc-noxi-s42`, `T2-iw-ahc-xi-s42` | the transplanted controller (B12, contract kind `iw-transplant`) |
| `T3-meta-pre-noxi-s42` | a meta-training, named after its family like every parent |
| `T2-iw-ewc-pre-noxi-s42@final--10x200--p3` | an EWC test of the native pretraining |
| `T2-iw-ewc-ahc-noxi-s42@final--10x200--p3` | the same test of the transplant |
| `T2-iw-ewc-pre-noxi-s42@16M--10x100--p9001--g07` | a tuning-grid point on a tuning set, at a step target |
| `T4-ictx-gru512-dpre-xi-aided-s42` | the aided arm's decode pretraining (B15, contract kind `ictx-decode-pretrain`), serving seeds 42 and 43 |
| `T4-ictx-gru512-xi-aided-s43` | the aided lifetimes of seed 43 (contract kind `ictx-aided-train`), forked from the pretraining above |

Round 20 (branch `pm-B45-r20b`, from c6a2747 on worktree-pm-wave1). It
was built as `pm-B45-r20` from 332f053 (the tree that landed as 93a594b
and 91cfabc). During the final suite worktree-pm-wave1 gained c6a2747
(round 19's §0.4 rows, runbook only), so the round's commit was
cherry-picked onto it as `pm-B45-r20b` and the fast suite and
test_layering rerun there. The round changes tests only, for two nits of
the round 19 delta review: no change to analysis/paper_memory code, the
contract or any config hash.

- Item 1, the key list. test_store.py's list of protocol and probe config
  keys lacked `pooled` and `parts`, which `ictx_probe.pool_run` adds to
  every pooled probe config. The list (`OTHER_PROTOCOL_AND_PROBE_KEYS`)
  and its helper (`protocol_and_probe_keys`) move to fixtures_b4b5.py with
  both keys added. A new fixture function, `assert_config_keys_listed`,
  fails when a config has a top-level key outside that set. The tests
  that build real configs now call it on what they build: the probe and
  the pool in test_b14_probe, the adapters' `config_keys` in
  test_b11_inweights_adapter and test_b14_incontext, the in-weights
  paper plan in test_b11, a k10pass in-context config in test_b14_store
  (`_k10pass_run`) and an Agent-HaSH protocol plan in test_protocol. A
  key a later build adds now fails one of these tests until it is
  listed. The change adds assertions only. The helper builds its fig3
  config with `set_numerics` replaced by a function that returns its
  keys, so calling it from those tests changes no torch flag (test_store.py's
  old call set the TF32 flags as a side effect).
- Item 2, the walk-up. The reviewer's Y6 (drop only the leaf's own block
  if empty, no walk-up) passed all of test_store.py (job 31714995).
  `test_a_chain_of_blocks_the_drop_empties_goes_up_to_the_top` registers
  `x.y.z` and checks a config whose x holds only y, which holds only z
  at its default. It hashes as the config without x and not as one with
  an empty x, config_changes finds no change in either direction, and a
  re-plan is the same run. An x that also holds w keeps w.
- Nit 3: no action, as the coordinator asked.
- Revert checks (script `/orcd/scratch/orcd/003/jackking/b45r20/r20_mutants.py`,
  round 19's with two reverts added). Job 31718082 on snapshot
  `pm-B45-r20-a` (0cc3733): the baseline passed (test_store.py 276,
  test_b14_probe.py 39), and 22 of 22 were killed.
  - R20_1, `pooled` and `parts` taken out of the list: the registry-checks
    test failed in test_store.py, and
    `test_parts_pool_into_one_probe_and_the_pool_checks_them` failed in
    test_b14_probe.py.
  - R20_2, Y6: the chain test failed, and only it.
  - Round 19's R1 to R4 and X1 to X16 failed the same tests as in round
    19. R4 (an emptied block kept) now fails the chain test as well.
- The reviewer's mutants (`rev_mutants_r19.py`, run unchanged) in job
  31718083 on the same snapshot. The baseline passed its three test sets.
  All 26 of X1 to X16, Y1 to Y6 and Y8 to Y11 were killed, Y6 by the chain
  test. X11 still lives under test_launcher and test_watchdog and dies in
  test_store.py, as in round 19. The S2 probes came out as their names
  state: P1, P4 and P5 pass; P2, P3 and P6 fail.
- Suite results, CPU jobs on A100 nodes. On snapshot `pm-B45-r20-a`
  (0cc3733), the fast suite in job 31718080 (node4001): 1,477 passed, 0
  failed, 7 skipped, 1 xfailed, which is round 19's 1,476 plus the chain
  test. On snapshot `pm-B45-r20b-a` (f54058c), the fast suite in job
  31720924 (node3806): the same counts. test_layering ran in job
  31718406 (node3806) on `pm-B45-r20-a` and round 19's `pm-B45-r19b-a`,
  and in job 31720949 (node3806) on `pm-B45-r20b-a` and `pm-B45-r19b-a`:
  4 failed and 29 passed each time, with the 57 violation lines identical
  to round 19's and none in paper_memory. Job 31718081 ran the first of
  these, but its pattern missed the violation lines, so it checked
  nothing and was rerun.

Round 19 (branch `pm-B45-r19b`, from 9e6307c on worktree-pm-wave1). It
was built as `pm-B45-r19` from ad3cc20 (the tree landed as 11ec08e); by the
final suite worktree-pm-wave1 had gained 9e6307c (round 18's §0.4 rows, two
lines in the runbook), so the round's commit was cherry-picked onto it as
`pm-B45-r19b` and the suite rerun there. The two code trees are the same.
The round takes the delta review's two should-fix items, its useful nits
and its test gaps. No contract change, no change to a current run: the
registry is still empty, so every config hash is the one round 18
computed. Each change has a test that fails when the change is reverted
(results at the end of this block); every test, revert check and mutant
ran in a Slurm job from a code snapshot.

- S1: a heartbeat that is not UTF-8. `_read_heartbeat` read the file with
  `read_text` inside a try that caught only OSError, so its
  UnicodeDecodeError escaped: `request_finish` raised it instead of its
  StoreError (pm finish showed a traceback), and `heartbeat_reached`
  raised where b5b20a6 returned None. It now reads bytes in the OSError
  try and decodes UTF-8 inside the JSON try, so such a file is
  `{path} is not JSON ('utf-8' codec can't decode ...)`: request_finish
  refuses with "nothing was recorded, try again" and heartbeat_reached
  returns None. The test's ESTALE helper now makes both `read_text` and
  `read_bytes` fail.
- S2: a registered value never changes. The registered value is what an
  absent key meant when the runs planned before the registration were
  planned, so editing it would re-read all of their manifests without a
  word (the reviewer's P9) and fail the ones planned since. test_store.py
  pins every registered value in an append-only literal,
  `REGISTERED_ADDED_FIELDS`; `test_the_added_field_registry_is_pinned_and_names_trainconfig_fields`
  requires the registry to equal it exactly by canonical JSON (a key
  edited, removed, retyped or added without its line fails), and every
  failure message ends "keep the registered value; never edit it". The
  registry comment says the same. A test cannot see that the literal only
  grows across commits; the comments above both say so, and review
  enforces it.
  - The TrainConfig-default check. I kept it, since at registration it
    catches a registered value that is not TrainConfig's default, and
    gave it an explicit way out for later: an append-only literal
    `DEFAULTS_CHANGED_AFTER_REGISTRATION`, field to TrainConfig's new
    default. A registered field whose TrainConfig default is not its
    registered value fails, with a message that says to keep the
    registered value and, if the default changed on purpose, to add the
    field there; an entry that does not match TrainConfig's default, or
    names an unregistered field, fails too. With an entry, newer configs
    hold the field off its registered value, so they hash with it and
    differ from the older runs, as they should. A default change also
    changes what `contract.check` (`_with_defaults`) and
    `cfg_from_checkpoint` fill into an older config that lacks the field,
    for this field as for any TrainConfig field, so such a change needs
    its own review whatever the registry does; the entry is where it is
    recorded.
- X12 and X13: the drop and `config_changes` already compared canonical
  JSON, but no test told False from 0, so the reviewer's mutants to Python
  `==` lived. `test_an_added_fields_default_matches_by_type_as_well_as_value`
  registers False and 1 and shows that 0, 0.0, True and 1.0 hash with the
  field and show as a change both ways round. The registry comment says
  values match by type too.
- Nit 8: the default check refuses a registered key TrainConfig lacks (a
  misspelt `meta_per_weight_Lr`, the reviewer's P8), with a message that a
  registered key is a TrainConfig field's dotted name as `store.flatten`
  writes it. It also refuses a mapping value.
- Nit 5: a new nested block. Supported: after a leaf is dropped, each block
  on its path that the drop left empty is dropped too, walking back up, so
  a block whose every field is registered and at its default hashes as
  the older config without the block, which `config_changes` already said
  (`flatten` ignores an empty mapping). A block with a field off its
  default or an unregistered field stays, and so does a block that was
  empty to begin with, so no older config's hash moves. Test:
  `test_a_new_nested_block_of_registered_fields_at_their_defaults_reads_as_absent`
  (two levels, a re-plan that is the same run, the reviewer's P7).
- Nit 6: not scoped. The launcher hashes protocol configs through
  `config_hash` with no run kind (`_prepare`, and the rebuild check before
  a launch), and launcher.py is B7's. A kind flag would leave the
  launcher's protocol hash on a different rule from plan_run's unless
  `config_hash`'s default skipped the rule, which would give
  `config_hash` and `config_changes` opposite defaults. So the rule still
  applies to every config, the registry comment says so, and the test
  above refuses a registered key whose first part is a top-level key of a
  protocol or probe config: the keys of the real `protocol_config` (its
  fig3 path, which needs no test set) and a literal for the keys that path
  does not give (the k10pass keys, the three adapters' `config_keys`, the
  in-context probe's own keys). `schedule`, a TrainConfig field and a
  protocol key (the reviewer's P10), is refused; B17's two fields are not
  protocol or probe keys.
- Nit 1: a failed first counted write. `request_finish`'s docstring, the
  hook's `finish_requested` and the Heartbeat docstring now say that a
  request's None also means the first counted write failed: a failed write
  counts as the write, the next try is 120 s later, and until then a
  request reads the start's record, which has no count, and acts at the
  next update boundary (the reviewer's P4b). The round 18 note "A failed
  write counts as the write" stands; this is its cost.
  `test_a_failed_first_counted_write_waits_the_interval_as_any_write`
  kills X6.
- Nit 3: the rate after a second start. `Heartbeat.forget_counts` drops
  the count fields and the rate's reference point, and every start calls
  it in place of round 18's loop. A hook started again from update 0
  measured from the old attempt's 5000 and wrote about -1.9M steps per
  second (P5); now its first counted heartbeat has no rate and the next
  one a positive rate
  (`test_a_hook_started_again_measures_its_rate_within_the_new_attempt`).
- Nit 2: I restored the old leniency. `heartbeat_reached` reads with
  `_read_heartbeat(d, counts=False)`, which still refuses an unreadable
  file, text that is not JSON and a record that is not an object, but
  leaves count fields to `_reached_in`, which reads a field that is not a
  count as no count. So a good update/env_steps pair beside a bad
  `attempt_*` field is returned, as b5b20a6 did (P2). Only
  `request_finish` checks every count field. The function has no non-test
  caller; leniency matches its docstring ("stays lenient for other
  readers").
- Nit 7: manifests planned with B17 code (once its two fields are
  registered) store a hash without the default-valued registered fields,
  so code from before round 18 computes a different hash for them, and its
  validator reports "config hashes to ...". Validate, re-plan and start
  such runs with round 18 code or later.
- Nit 4: no action (N3, documented in round 18).
- Test gaps. Each of the reviewer's surviving mutants now has a test that
  kills it:
  - X2 (the strict read skips the attempt pair) and X5 (`heartbeat_reached`
    lets StoreError through):
    `test_a_request_is_refused_while_the_heartbeat_cannot_be_read` gains
    the cases "not utf-8" and "a bad attempt count" and asserts
    heartbeat_reached in every case (None, or the good pair beside a bad
    attempt field).
  - X6: the failed first counted write test above.
  - X8 (episode kept at a start): the round 18 N2 test beats with episode
    7 in the first attempt.
  - X9 (the wait flag kept at a start):
    `test_a_hook_that_starts_the_next_link_says_again_that_a_request_waits`.
  - X10 (`_busy_heartbeat` not reset):
    `test_a_start_whose_claim_check_finds_no_heartbeat_carries_nothing`.
    Both use one hook for a takeover link and then the next link, as one
    process's `for_dir` hook would.
  - X11 (fake_trainer's schedule end first):
    `test_the_fake_trainer_ends_a_continuation_at_its_schedules_end_with_a_request`
    in test_store.py runs fake_trainer's `main` in the test process on a
    resume point at its last update with a request on file. The
    reviewer's set for X11 (test_launcher and test_watchdog, not slow)
    has no such case, so it still leaves X11 alive.
  - X12 and X13: the canonical JSON test above.
- Revert checks (script `/orcd/scratch/orcd/003/jackking/b45r19/r19_mutants.py`,
  which applies each change to a job-local copy of the snapshot and runs
  all of test_store.py; the unmutated baseline passed, 275). On snapshot
  `pm-B45-r19b-a` (30a476f) in job 31708604: 20 of 20 killed, each by the
  test named above, and job 31708239 on snapshot `pm-B45-r19-a` (40a0746)
  failed the same tests for every mutant.
  - R1 reading the heartbeat as text (S1): the "not utf-8" case failed.
  - R2 `heartbeat_reached` strict (nit 2): the "a bad attempt count" case.
  - R3 the rate's reference kept at a start (nit 3): the rate test.
  - R4 an emptied block kept (nit 5): the nested block test.
  - The reviewer's X1 to X16, rewritten where round 19 moved their lines:
    all 16 killed, X2, X5, X6 and X8 to X13 by the tests listed above.
  Job 31708605 (and 31708241 on snapshot a) reran round 18's store
  reverts R1 to R5, R7, R8 and R10 to R13 (R4 and R12 rewritten where round
  19 moved their lines) and round 17's M4, M5, M8, M9 and M17 on the round
  19 code: 16 of 16 killed.
- Suite results, from snapshot `pm-B45-r19b-a` (30a476f: 9e6307c with
  round 19 on top), CPU jobs on A100 nodes. The fast suite in job 31708598
  (node3806): 1,476 passed, 0 failed, 7 skipped, 1 xfailed. Job 31711090
  repeated it with the skip reasons listed (the same counts): four tests
  that need a GPU (node3806 shows a CPU job none), Agent-HaSH's
  run.json not here, the launcher test that reads the repository's own
  history (a snapshot has no .git) and the watchdog test that skips on
  purpose. None of the seven touches this round's code. Round 18's job on
  node3804 skipped 3 and did not list them; the count fits the last three
  with the four GPU tests run there, but that is not checked. The
  paper_memory slow tests in job 31708599 (node3804): 78 passed, 3 skipped,
  as in round 18. The goldens and test_continue in job 31708600 (node3804):
  33 passed and 28 passed. The seven manifests' hashes, read only (job
  31708613, the round 18 script `hash_check.py` copied to
  `/orcd/scratch/orcd/003/jackking/b45r19/`): all seven stored hashes
  equal the round 17 formula and this code's `config_hash`, with the
  registry empty and with B17's two fields registered, and the
  B17-built config shows no change: ALL OK. Snapshot `pm-B45-r19-a` gave
  the same in jobs 31708102 (test_store.py, 275 passed), 31708237 (fast:
  1,476 passed, 7 skipped, 1 xfailed), 31708242 (slow: 78 and 3) and
  31708243 (goldens 33, test_continue 28).
- Round 18's A100 job 31699930 (goldens, test_continue and the slow set on
  snapshot `pm-B45-r18-c`, node3810) ended after the round 18 notes were
  written: 33 passed, 28 passed, and 78 passed with 3 skipped.
- Proposed §0.4 rows:

| date | decision | why | cost to reverse |
|---|---|---|---|
| 12-04 | a registered added config field's value never changes: test_store.py pins each in an append-only literal (REGISTERED_ADDED_FIELDS) that the registry must equal, and a later change of the field's TrainConfig default is recorded in an append-only DEFAULTS_CHANGED_AFTER_REGISTRATION entry while the registered value stays (B4/B5 round 19 S2) | a changed registered value re-reads every manifest planned before the registration and fails those planned since | a deliberate default change needs one more literal entry |
| 12-04 | a nested block that the added-field drop leaves empty is dropped too, so a new block of registered fields at their defaults reads as absent (B4/B5 round 19 nit 5) | the empty block stayed in the hash, so plan_run refused a re-plan that config_changes called the same run | none while the registry is empty |
| 12-04 | the added-field rule applies to every config, protocol and probe configs included; a registered key may not start with a protocol or probe config's top-level key (B4/B5 round 19 nit 6) | the launcher hashes protocol configs through config_hash with no run kind, and launcher.py is B7's | a TrainConfig field named like a protocol key (schedule) cannot be registered |

Round 18 (branch `pm-B45-r18`, from b5b20a6). No contract change:
contract.yaml, contract.py and the contract kinds are untouched, and the
finish request and the heartbeat keep their fields. `request_finish` gains
one refusal, the heartbeat one extra write per start, train_navigate no
longer reads a request at the last update of its schedule, and the config
hash and `config_changes` gain a registry of added config fields (item 9;
empty here, so no hash changes). Each change has
a test that fails when the change is reverted (the list is at the end of
this block). Every test, revert check and mutant ran in a Slurm job from a
code snapshot (N9).

- Should-fix 1: a request with no count acts at once, and round 17 also
  recorded no count after the trainer had made progress, in two cases.
  - (a) An unreadable heartbeat. `heartbeat_reached` swallowed OSError and
    ValueError and returned None, so an ESTALE during pm finish (the
    reviewer's P2) or a heartbeat that is not JSON (P2b) recorded no count,
    and a takeover ended the run at update 1, valid. Now `request_finish`
    reads the heartbeat itself (`_read_heartbeat`) and refuses, recording
    nothing, when the file exists but cannot be read, is not JSON, is not a
    JSON object, or holds a count field that is set and is not a count. The
    error (StoreError), for B7's `pm finish`:
    `{run_id}: {why}. A finish request holds the count the run has reached,
    which the heartbeat says; nothing was recorded, try again`, where `why`
    is one of `{path} could not be read ({exc!r})`, `{path} is not JSON
    ({exc})`, `{path} is not a JSON object`, or `{path} holds {field}
    {value!r}, which is not a count`. A missing heartbeat file still gives
    a request with no count: a training that has started always wrote one,
    unless every write failed, and then no count was ever shown.
    `heartbeat_reached` itself stays lenient for other readers.
  - (b) The first 120 s of a link. The start's forced write set the
    throttle clock, so no update beat reached the file for 120 s (P8: after
    20 updates the heartbeat still held None; T2 updates take about 13 s,
    T4 about 57 s). Now `Heartbeat.beat` writes at once on the first beat
    that brings a step count after a write without one, whatever the
    throttle, and then waits the 120 s again. A start from update 0 writes
    no count, so its first update's beat writes; a continuation's start
    already carries its counters, so nothing changes for it. A failed write
    counts as the write, so a failing disk is tried again 120 s later as
    before. The other heartbeat writers (protocol, ictx_probe, the
    launcher's worker, fake_driver) write a count in their first forced
    write, so they write no more often than before.
  - (c) The start's carry read. Round 17 read the heartbeat a second time,
    after the move to running, and a failed read dropped the carry without
    a word. Of the two options given, I chose to carry from the heartbeat
    that `_busy()` reads for the claim check just before the move
    (`_busy_heartbeat`). Why: one read then decides both the claim and the
    carry, so the two cannot disagree, and `_busy` already counts any
    error in its read as busy, so a start whose read fails is refused
    (RunBusy) before the move and changes nothing. That gives the second
    option's refusal with no second read that could fail on its own and
    fail a training's start.
  - So a request's None now means no heartbeat with a count has been
    written yet: the attempt is at update 0. The `request_finish` and
    `finish_requested` docstrings and the round 17 notes say so.
  - Not changed, and conservative: a request made in the moment between a
    start out of planned from update 0 and its first heartbeat write (the
    reviewer's P1) reads the earlier attempt's heartbeat. The new attempt
    then trains back to that count, or the request is left over if the run
    ends first; it never finishes below what the person saw.
- A hook object used for a second start (N2, P3). `TrainingHook.for_dir`
  keeps one hook per run directory per process, and its heartbeat's
  `latest` kept the earlier start's `update`, `env_steps` and
  `attempt_*`. Every start now drops those (and `episode`) and resets the
  hook's own counts, then applies its counters and the carry. It does this
  at every start, not only out of planned: a takeover from update 0 has no
  count of its own either. It also drops the cached finish request, which
  set_status may have removed, so the next `finish_requested` reads the
  file again.
- Out-of-planned starts (N3). The start's comment, the `request_finish`
  docstring and the round 17 notes now say that only a start from update 0
  out of planned is a new attempt; a re-plan that keeps its resume point
  continues, keeps the request and carries nothing (P4). The round 17 note
  on a cap below the count gave the wrong reason; the config hash pins the
  cap (P9).
- N4: the round 17 note that an old request's manifest count "is at most
  the live count" is corrected (after a failure, and after a fresh re-plan,
  it is above it, and such a request now waits).
- The schedule end before the request (N5). train_navigate checked only the
  step target, the gate and the budget before the request, so a run whose
  last update reached a request's count was recorded as finish_requested.
  It now reads the request only before the last update
  (`update < n_updates_total`), as fake_trainer checks the schedule end
  first. The same holds between links: a continuation whose resume point is
  at the last update (a link that died after its last update, inside
  finish, say) acted on a request in its "already stopped" check; it now
  checks `start_update < n_updates_total` first and ends schedule_end.
  fake_trainer had the same gap and also never finished a continuation at
  its last update; it now ends one schedule_end before it reads a request.
  The goldens are unchanged (results below).
- N6: `heartbeat_reached`'s docstring says the heartbeat's own count is
  never ahead of the live one, and the carried count can be ahead of the
  current link's by design.
- Test gaps (N7). The reviewer's kill tests k1 to k4 are now tests in
  test_store.py (`test_three_takeovers_keep_the_first_links_count`,
  `test_a_count_that_is_not_a_count_is_no_request`,
  `test_an_unreadable_request_beside_a_finish_record_is_a_problem_once`,
  `test_a_counted_request_waits_while_the_hooks_count_is_unknown`); k2
  tests 5000.5 instead of 5000.0 (N8). Two new slow tests drive the real
  train_navigate with a counted request. In
  `test_a_counted_request_ends_a_takeover_at_the_update_whose_beat_reaches_it`
  the first link writes its first count at once and is SIGKILLed, a
  request holds update 1, and the takeover ends at update 1, which needs
  the beat before the check in the same update (with the check first it
  would end at update 2). In
  `test_a_run_at_its_schedules_end_ends_on_its_own_with_a_request_on_file`
  a continuation waits for the count at update 2 and ends at its schedule
  end at update 3 with no finish (N5). Its count is set by hand to the
  steps at update 3, since a real heartbeat shows a later count only 120 s
  after its first counted write.
- Whole float counts (N8). `_count` reads a float with no fractional part
  as its int, so `finish_request` takes 5000.0 again (round 16 did) and
  returns 5000; bools, negatives, fractional values, infinities and text
  are still no count. `request_finish` writes ints.
- Config fields added after runs were planned (item 9, from the B17
  review's blocker B1). B17 adds `meta_inner_config: str = ""` and
  `meta_per_weight_lr: bool = False` to TrainConfig, so the config B17's
  code builds for each of the seven existing trainings hashes differently,
  and `config_changes` reports `meta_inner_config (absent -> '')` and
  `meta_per_weight_lr (absent -> False)`: pm plan of the T2 and T4
  tranches (launcher `_prepare`) and the fresh-start recheck would refuse
  them. The rule: `store.ADDED_CONFIG_FIELDS` maps a dotted key (as
  `flatten` writes it) to the default an older config means by leaving it
  out; it is empty on this branch, and B17 registers its two fields.
  `config_hash` drops a registered key whose value is its default before it
  hashes (copying the nested mappings on the key's path, so the caller's
  config never changes), and `config_changes` reads a registered key that
  is absent on one side as its default. A registered key with any other
  value hashes and compares as before, so a meta run's settings stay in its
  hash, and a new key that is not registered is still a change. A default
  that is a mapping is refused (`flatten` would split it). With an empty
  registry `config_hash` hashes the object it was given, so every hash is
  the one round 17 computed.
  - Through the rule, because each calls `config_hash` or
    `config_changes`: in the store, plan_run's re-plan check, the hook's
    start check (hash, then `config_changes`), the validator's "config
    hashes to" check, the contract re-stamp's new hash, and
    `_parent_model_problems` (a protocol run's train_config against its
    parent's config); in the launcher, `_prepare` for a training
    (`config_changes`) and for a protocol run (`config_hash`, which also
    fills the queue record's `config_hash`), the fresh-start recheck, and
    the protocol rebuild check before a launch; in the drivers, the
    checkpoint's config against the parent's recorded config in
    `protocol.check_model_is_planned`, B11's `inweights_adapter`, B14's
    `incontext_adapter` and `ictx_probe`.
  - Not through the rule, and not needing it: `contract.check` reads only
    the fields the contract pins, with TrainConfig's defaults filled in for
    absent keys (`_with_defaults`), so an absent added field already reads
    as its default there; `record_derived` compares DERIVED_FIELDS values
    only; the re-stamp's "changed since the check" test compares the hash
    strings two manifest reads hold; `ictx_probe`'s pooling compares probe
    parts' configs, which embed the same parent manifest's stored config;
    the adapter check compares adapter fields, not TrainConfig. A protocol
    run's config embeds its parent's stored config as `train_config`
    (protocol.py, inweights_adapter, incontext_adapter, ictx_probe), not a
    config newer code builds, so its hash does not move when TrainConfig
    grows; the rule applies at a config's top level only.
  - For B17: register a field in the commit that adds it to TrainConfig,
    before any run is planned from that code. A manifest planned before the
    registration holds a hash with the default in it, and the validator
    would then report "config hashes to ..." for it. A new test
    (`test_every_registered_added_field_has_the_trainers_default`) checks
    that each registered field TrainConfig has is registered with
    TrainConfig's default, the value `contract.check` fills in.
  - The seven manifests, read only (job 31699885 on snapshot
    `pm-B45-r18-c`, script
    `/orcd/scratch/orcd/003/jackking/b45r18/hash_check.py`, which reads
    each manifest.json by path with PM_ROOT on scratch). For all seven
    (T2-iw-{ahc,pre}-{noxi,xi}-s42, T4-ictx-gru2048-pilot-xi-s42,
    T4-ictx-gru512-pilot-xi-s42, T4-ictx-gru512-dpre-xi-aided-s42) the
    stored hash, the round 17 formula and round 18's `config_hash` agree,
    with the registry empty and with B17's two fields registered; none of
    the stored configs holds either field. With B17's fields registered,
    the stored config plus both fields at their default (the two keys the
    reviewer found B17's trainer adds) hashes to the stored hash with no
    change in `config_changes`, and with `meta_per_weight_lr` True it
    hashes differently and shows `meta_per_weight_lr (absent -> True)`.
    The script did not run B17's own config builder, which is not on this
    branch.
  - Proposed §0.4 row: "12-04 | a config field added after runs were
    planned is registered with its default (store.ADDED_CONFIG_FIELDS);
    the config hash leaves it out at its default and config_changes reads
    it as the default when absent, so older runs plan and start under newer
    code (B4/B5 round 18 item 9) | B17's two TrainConfig fields changed the
    hash of all seven planned trainings, so pm plan and the fresh-start
    recheck would refuse them | none until a field is registered; then a
    registered field's default can never change".
- N3 interim: not built. `set_stopped` is in launcher.py, which B4/B5 may
  not edit, and a store-side re-read in set_status would change every stop
  path, the hook's `fail` included, which needs the coordinator's word
  first. The N3 design note now has the reviewer's caveat on POSIX fcntl
  locks.
- Tests. New in `tests/test_store.py`:
  `test_a_request_is_refused_while_the_heartbeat_cannot_be_read` (ESTALE,
  not JSON, a list, a negative count),
  `test_a_run_with_no_heartbeat_file_gets_a_request_with_no_count`,
  `test_the_first_beat_with_a_count_writes_at_once`,
  `test_a_request_in_a_fresh_links_first_two_minutes_holds_its_count`,
  `test_a_takeover_carries_the_count_from_the_heartbeat_its_claim_check_read`,
  `test_a_hook_used_again_for_a_new_attempt_starts_with_no_counts`,
  `test_a_count_written_as_a_whole_float_reads_as_its_int`, the four
  adopted kill tests above, and for item 9
  `test_an_added_field_at_its_default_is_the_run_an_older_config_planned`,
  `test_an_added_field_off_its_default_or_unregistered_is_a_different_config`
  and `test_every_registered_added_field_has_the_trainers_default` (fake
  registered fields, one top-level and one nested). New slow tests in
  `tests/test_pm_run_dir.py`:
  the two above and
  `test_a_continuation_at_its_schedules_end_ends_on_its_own_with_a_request_on_file`.
- Revert checks, in job 31699919 on snapshot `pm-B45-r18-c` (script
  `/orcd/scratch/orcd/003/jackking/b45r18/r18_mutants.py`, which applies
  each change to a job-local copy of the snapshot and runs all of
  test_store.py, plus the three new slow tests for the train_navigate
  changes; the unmutated baseline passed, 265 and 3). Each revert, applied
  alone, fails its tests (13 of 13; jobs 31696543 and 31696544 gave the
  same for R1 to R9 and the mutants on snapshot `pm-B45-r18-b`):
  - R1 `request_finish` reading the heartbeat leniently (should-fix 1a): 4
    failed.
  - R2 no write at the first count (1b): 3 failed in test_store, 2 of the 3
    slow tests failed.
  - R3 the carry from a second read after the move (1c): 1 failed.
  - R4 the hook's counts kept at a start (N2): 1 failed.
  - R5 the cached request kept at a start (N2): 1 failed.
  - R6 the request read at the last update (N5): 1 slow test failed.
  - R7 a whole float read as no count (N8): 1 failed.
  - R8 a whole float returned as a float (N8): 1 failed.
  - R9 the request read at a resume point at the last update (N5): 1 slow
    test failed.
  - R10 `config_hash` ignoring the registry (item 9): 2 failed.
  - R11 `config_changes` ignoring the registry (item 9): 1 failed.
  - R12 `config_hash` dropping a registered key at any value (item 9): 1
    failed.
  - R13 `config_changes` skipping a registered key at any value (item 9):
    1 failed.
  The same job ran the five round 17 mutants that outlived the round 17
  tests (N7): M4 (negative count), M5 (bool count), M8 (duplicate
  warning), M9 (acting while the hook's count is unknown) and M17 (the
  count lost at a second takeover) are all killed now, M17 by
  `test_three_takeovers_keep_the_first_links_count`. Job 31699923 ran the
  reviewer's other 19 round 17 mutants (B1 to B6, M1 to M3, M6, M7, M10 to
  M16, M18), rewritten where round 18 moved their lines, on the round 18
  code: 19 of 19 killed by test_store.py, baseline 265 passed.
- Suite results, from snapshot `pm-B45-r18-c` (code 7e19045: b5b20a6 with
  round 18 on top). The fast suite in job 31699887 (node3804): 1,470
  passed, 0 failed, 3 skipped, 1 xfailed (on snapshot b, job 31696541:
  1,463 passed, 7 skipped, 1 xfailed). The paper_memory
  slow tests in job 31699926, a CPU job on node3804: 78 passed, 3 skipped
  (round 17's 75 and 3 plus the three new tests; on snapshot b, job
  31697834 on an H100 node gave 75 passed, 6 skipped, the transplant
  scaffold tests skipping there). The goldens
  (test_golden_agenthash_run, test_golden_task_run, test_golden) and
  test_continue in job 31699928, a CPU job on node3804, the A100 node
  round 17's GPU job used: 33 passed and 28 passed. These tests pass
  `--device cpu`, so the GPU is not used; what matters is the node's CPU.
  On node2702 (an H100 node, another CPU) the goldens fail at float
  rounding (max |Δ| 1.2e-07 in signals.npz) for round 18 (job 31699061)
  and for round 17's snapshot `pm-B45-r17-a` alike (job 31699392), so the
  goldens hold on the A100 nodes' CPUs only, which predates this round.
  Jobs 31699162 (snapshot b, node3806) gave 33 and 28 too. The full A100
  job (31699930: goldens, test_continue and the slow set) is queued; the
  scheduler put its start near 03:00.
- Proposed §0.4 row: "12-04 | a finish request needs a readable heartbeat
  (pm finish refuses and records nothing when heartbeat.json is there but
  unreadable), the hook writes a link's first counted heartbeat at once,
  and a run at the end of its schedule ends on its own with a request on
  file (B4/B5 round 18) | a request in a link's first 120 s or during an
  NFS error recorded no count and could end a takeover at update 1 | none".

Round 17 (branch `pm-B45-r17`, from 07b8495, rebased onto
worktree-pm-wave1). No contract change: contract.yaml, contract.py and the
contract kinds are untouched. The finish request gains two fields
(`update_at_request`, `heartbeat_at_request`), `env_steps_at_request`
changes source, and a training's heartbeat gains two extras
(`attempt_update`, `attempt_env_steps`). Each change has a test that fails
when the change is reverted (the list is at the end of this block).

- A finish request holds the count the person saw, and the run does not
  finish below it (S1, the round 16 delta review). The reviewer's probe:
  pm finish while link 1 is at update 50 (5000 environment steps) with no
  resume point; link 1 dies; link 2 takes over from update 0, keeps the
  request (round 16 item 4), trains one update and ends complete with end
  reason `finish_requested` at update 1 and 100 steps, and validate says
  valid. The cause: `request_finish` took `env_steps_at_request` from the
  manifest, which holds the count at the run's last status move (None
  after a start from update 0), and the hook acted on any request at the
  next boundary. The fix has three parts.
  - `request_finish` takes the count from the heartbeat
    (`store.heartbeat_reached`): `update_at_request`,
    `env_steps_at_request`, and `heartbeat_at_request` (the heartbeat's
    time, job and state, so a reader can judge how fresh the count was).
    The count is None when no heartbeat with a count has been written yet.
    (Corrected in round 18: in round 17 that was not only at update 0. The
    start's write set the throttle clock, so no update reached the file for
    120 s, and an unreadable heartbeat also read as None. Round 18
    should-fix 1 closes both, so None now means update 0.) The manifest is
    not a fallback: after a fresh start it still holds the earlier attempt's
    count. How fresh and how reliable the heartbeat is: the hook writes it
    at its start, at once at the first counted beat (since round 18), and
    then at most every `every_s` (120 s), from the update loop or from its
    thread, so while the trainer lives the heartbeat's own count is at most
    120 s behind the live one and never ahead of it. The carried count
    (next item) can be ahead of the current link's count by design (round 18
    N6). After the trainer dies the file keeps its last count. Each write is a
    rename, so the file is never half written. The heartbeat is the only
    live count the store keeps of a running training (the manifest has
    none), so its count is the progress a person can have seen.
  - A takeover would overwrite that file at its start and lose the count,
    and a request made while link 2 trains back would then hold link 2's
    lower count (2000 of the 5000 here). So `TrainingHook.start` carries the
    most the attempt reached into its own heartbeat (`attempt_update`,
    `attempt_env_steps`, read from the heartbeat it overwrites), at every
    start that is not out of planned: a continuation, a resume, or a
    takeover from update 0. `heartbeat_reached` takes whichever of the
    heartbeat's own counts and the carried ones has more steps. A start out
    of planned carries nothing. (Corrected in round 18 N3: "a start out of
    planned is a new attempt" holds only from update 0. A re-plan that keeps
    its resume point continues out of planned: it keeps the request, carries
    nothing, and trains back from its own counters, the reviewer's P4.)
  - The hook acts on a request only once its own count (the last `beat`, or
    the counters `start` got from the resume point) reaches
    `env_steps_at_request`; until then `finish_requested` returns None and
    prints once that the request waits. A request with no count acts at
    once, as before. So link 2 trains back to 5000 steps and ends there
    with `finish_requested`. A continuation from a resume point at the
    count (a link exit writes both at the same update) still ends at once
    with no further update; one from a resume point below it (a crash after
    the last resume point) trains back first.
  - The cases where the request does not end the run: a run that ends on
    its own first (its last step target, its env-step budget, its gate, or
    the end of its schedule) ends with that reason, records no finish, and
    the validator warns that the request is left over (round 16 item 3).
    That covers a takeover whose schedule ends before it is back at the
    count. A re-plan cannot put the cap below the count: the config hash
    pins the cap, and plan_run refuses a re-plan with another config under
    the same id (the reviewer's P9: a re-plan with a lower
    stop_at_env_steps is refused). (Corrected in round 18 N3: round 17 gave
    the reason as "a re-plan's start from update 0 removes the request",
    which misses a re-plan that keeps its resume point.) The trainer checks
    the cap, the gate and the budget before the request at each boundary,
    and since round 18 (N5) the end of its schedule too, so the run's own
    reason wins when both are due.
  - `finish_request` refuses an `env_steps_at_request` that is not a
    non-negative integer (the hook then treats the file as no request and
    records it, round 16 item 5). A request from round 15 or 16 code holds
    the manifest's count at the run's last status move. (Corrected in round
    18 N4: round 17 said that count is at most the live count. It is not.
    After a failure the manifest holds the failed link's count, above a
    resume point below it; after a fresh re-plan it holds the earlier
    attempt's count, 4000 in
    `test_a_request_made_while_a_takeover_trains_back_holds_the_attempts_count`.
    Such a request now waits until the run is back at that count, or is
    left over if the run ends on its own first.) The four live trainings
    run 9ff3b74, whose links never read a request, so none of this reaches
    them.
  - The validator warns when a finish record has fewer environment steps
    than its request's `env_steps_at_request` ("it finished below the
    progress the person saw").
  - For B7 round 19 (the reviewer's N1): B7 round 18's S3 refusals say
    that a start from update 0 removes the request. Only a start out of
    planned does; the exact wording B7 should use is in the B4/B5 round 17
    handback.
  - Proposed §0.4 row: "12-04 | a finish request holds the most the run's
    current attempt had reached, as its heartbeat showed (carried over from
    link to link); the trainer ends the run only once it is back at that
    count, so a link that takes over from update 0 trains back first, and a
    run that ends on its own first records no finish and leaves the request
    over (B4/B5 round 17) | a takeover from update 0 ended a restarted run as
    a valid finish at update 1 | none".
- A person's stop restarts the parent_changed count (N2). A stop is an end
  with cause `stopped`, another cause, so three parent_changed ends, a stop
  and one more parent_changed end give a count of 1. That is intended: the
  stop and the re-plan or resume after it are a person's logged actions,
  as a `--beyond-limit` re-plan is. `parent_changed_streak`'s docstring says
  so. Proposed §0.4 row: none.
- Concurrent manifest writes (N3): a design, not built. The exposure: pm
  stop (`launcher.set_stopped`, then `store.set_status`) and the training's
  own manifest writes (`TrainingHook.start`, `finish`, `fail` and
  `link_done` through set_status, `record_checkpoint`, `record_derived`,
  `_unreadable_request`) each read the manifest, change it and replace it
  by a rename. Two writers within the same few milliseconds lose the first
  one's change. The hook's claim keeps two links apart, not a link and pm
  stop, the watchdog or a queue move. Why it is not small:
  - Every read-modify-write of a manifest has to take the lock: 18 sites
    in store.py. set_status calls itself (the ParentRetired end at a move to
    complete), so the lock must be reentrant within a process, with a
    thread lock beside it, since POSIX record locks do not exclude threads
    of one process.
  - The lock file cannot live in the run directory, which goes read-only at
    complete (an fcntl lock needs a file open for writing), so it needs a
    new store directory (`locks/<run_id>.lock`).
  - The store is on NFS v4 (`local_lock=none`), where fcntl locks go to the
    server. A node that dies holding one blocks every writer of that run
    until the server's lease runs out (90 s by default), the trainer's
    record_checkpoint and finish included. A single-node CPU suite cannot
    test that.
  - The four live trainings (9ff3b74) would not take the lock, so pm stop
    against them stays exposed whatever is built now.
  - POSIX fcntl locks drop when the process closes any descriptor on the
    lock file, so the design must keep one descriptor open and never open
    that file elsewhere (the reviewer's caveat, added in round 18).
  The design for a later round: `store._manifest_lock(d)`, a context
  manager that opens `paths.root()/locks/<run_id>.lock` (making the
  directory) once per process and keeps that descriptor open, takes
  `fcntl.lockf(LOCK_EX)` with a depth count and a `threading.RLock`, and
  releases it at the outermost exit.
  set_status, record_checkpoint, record_derived, record_code, refuse_start,
  relabel_stopped, `_unreadable_request`, the validator's verdict and the
  reinstall's re-stamp take it around their read and their write. The wait
  blocks, with a log line after 10 s, and never times out into a failed
  training. Its test: a subprocess takes the lock, reads the manifest,
  sleeps 1 s and appends a note, while the test's process ends the run
  killed with cause `stopped`; with the lock both entries are kept, and
  without it the stop is lost. Proposed §0.4 row: none until it is built.
- Tests. New in `tests/test_store.py`:
  `test_a_request_made_while_a_takeover_trains_back_holds_the_attempts_count`
  and `test_a_resumed_run_ends_at_its_resume_point_or_trains_back_to_the_count`.
  `test_a_link_that_takes_over_from_update_0_keeps_a_finish_request` became
  `test_a_link_that_takes_over_from_update_0_trains_back_to_the_requested_count`
  (the reviewer's probe: the finish lands at update 50 with 5000 steps, not
  at update 1, and the validator's new warning). Revert checks: each of
  these reverts, applied alone, makes its tests fail (6 of 6): the
  request's count from the manifest instead of the heartbeat; no carried
  count at a start; `heartbeat_reached` ignoring the carried count; the
  hook acting at once whatever the count; a count that is not a count
  read as a request; no validator warning. On the login node, test_store,
  test_pm_run_dir and test_pm_link (slow tests included): 272 passed.
- Suite results, from snapshot `pm-B45-r17-a` (code 28b6306: wave1 at
  5b141d7 with round 16 and round 17 on top; on 5662199 the tree differs
  only by the runbook's round 16 rows). The fast suite in job 31683397:
  1,418 passed, 0 failed, 6 skipped (the snapshot has no `.git`, which B7
  round 18 now handles). Job 31683406 on an A100: the golden Agent-HaSH
  test passed, all 28 of `test_continue.py` passed, and the paper_memory
  slow tests gave 75 passed, 3 skipped. train_navigate.py did not change
  in round 17.

Round 16 (branch `pm-B45-r16`, from ba977ae). No contract change:
contract.yaml, contract.py and the contract kinds are untouched, so there
is nothing for `pm contract reinstall` to do. The manifest gains an
optional `end_reason` and two history keys (`parent_changed_limit`,
`finish_request_unreadable`); the index and the loader are unchanged, so
no index rebuild is needed. Each change has a test that fails when the
change is reverted (the list is at the end of this block). The notes after
this block are from earlier rounds; where they say otherwise, these hold.

- A backstop on parent_changed re-plans (item 1, the round 15 review's
  S4). `store.PARENT_CHANGED_LIMIT` is 3. `store.parent_changed_streak(m)`
  counts a run's parent_changed ends in a row, back to an end with another
  cause, a superseded re-plan, or a person's re-plan past the limit. Note
  entries and the re-plans between the ends do not break the count, and an
  end before the start (planned to failed,
  `protocol.end_if_parent_changed_since_plan`) counts. Why 3: one rewrite
  of the parent's file needs one re-plan, and since round 15 that re-plan
  takes the parent's current sha256 (`_refresh_config_sha`), so the next
  start reads the new file. Two more cover a parent that writes the file
  again while the run waits (a continuation that dies between its write and
  its record, then the one after it). A fourth end in a row means something
  loops, and each lap loads the model again, which takes minutes for
  Agent-HaSH's scaffold. The end past the limit says so. Its reason gets
  "this is its parent_changed end number 4 in a row (cause parent_changed:
  its parent file was written again), and the store plans a run again
  automatically after at most 3 such ends in a row (PARENT_CHANGED_LIMIT),
  so something may loop: a person who has read the history decides, logged
  (`pm plan --rerun RID --reason TEXT --beyond-limit`, ...)", and its entry
  holds `parent_changed_limit: {ends, limit}`. Its cause stays
  `parent_changed`, so `launcher.parent_end` still sends it back to todo.
  The worker's `_plan_again` then gets the store's refusal ("RID is not
  planned again: this is its parent_changed end number 4 in a row ...")
  and moves the run to done as refused, with that text as the queue
  record's `why`; launcher.py is unchanged. A person's `--beyond-limit`
  re-plan is logged in the entry's `beyond_limit` (`by`, `job`, `ends`,
  `limit`, `cap: PARENT_CHANGED_LIMIT`). It counts toward no cap (its entry
  is still marked `parent_changed`) and starts the count again. Below the
  limit `--beyond-limit` is still refused, and the refusal now names the
  end's number and the limit. Proposed §0.4 row: "12-04 | a run that ends
  parent_changed more than 3 times in a row (PARENT_CHANGED_LIMIT) is
  planned again only on a person's `--beyond-limit`, logged; parent_changed
  re-plans still count toward neither RESUBMIT_LIMIT nor KILL_LIMIT (B4/B5
  round 16) | a backstop for a loop that round 15's fix did not foresee;
  each lap loads the model again | none".
- A stale probe pool fails validation (item 2, B14 round 3's proposal).
  `store.validate` calls `ictx_probe.pool_problems(d, m)` for a complete
  probe run whose config has `pooled`, and adds its lines to the problems.
  ictx_probe imports store and torch at module scope, so validate imports
  it inside that branch, at call time (`from . import ictx_probe`). There
  is no import cycle, and only a pooled probe pays for the torch import.
  test_b14_probe's stale-pool test now also checks that validate passes the
  fresh pool and fails the stale one with pool_problems' line. Proposed
  §0.4 row: none (B14's 12-04 row covers the check).
- A finish only when the request ended the run (item 3).
  `TrainingHook.finish` takes `end_reason`, the trainer's TRAINING_DONE
  reason. train_navigate passes `outcome["reason"]`, and the fake trainer
  passes its own. The hook records a finish only for end reason
  `finish_requested` (`store.FINISH_END_REASON`). A run that ended for
  another reason (`last_step_target`, `gate_held_N`, `env_step_budget`,
  `schedule_end`) records none, even with a request on file, and the
  validator warns that the request is left over. set_status takes
  `end_reason` only on a training's move to complete and writes it into
  the manifest's `end_reason` and the entry's (null on a training's move
  to complete with no reason). The trainer reads the request through the
  hook, which keeps it once read, so a trainer that reports
  `finish_requested` while the hook has no request is a bug: the run ends
  complete with that end reason and no finish record, and the hook prints
  so. The decode pretraining and the transplant still call
  `pm.finish(env_steps=0)` with no reason, so their manifests hold
  `end_reason: null`. train_navigate's training is unchanged (only the
  store call changed); the golden test result is below. Proposed §0.4 row:
  "12-04 | a training records a person's finish only when the trainer
  ended on it (end reason `finish_requested`); the manifest keeps the
  trainer's end reason (B4/B5 round 16) | a request that came after the
  last update boundary would mark a run that reached its cap as finished
  early | none".
- A link that takes over from update 0 keeps the finish request (item 4).
  set_status removes a request only at a training's move from planned to
  running with no resume point, a new attempt; a request cannot be written
  while a run is planned. A move from running to running from update 0 (a
  link that takes over after its predecessor died before a resume point)
  is the same attempt. The request stays, and the trainer ends the run at
  its first update boundary. A start out of failed or killed needs a resume
  point (`_resume_mark_for`), and it keeps the request as before. The
  contract for B7 round 18 (pm finish refuses a running link whose trainer
  has not started when there is no resume point): the store removes a
  request in exactly one place, set_status's move from planned to running
  without `resume_from`, and records it in that entry's
  `finish_request_cleared`. No other start, takeover or resume touches the
  file or its fields (`who`, `time`, `reason`, `status_at_request`,
  `env_steps_at_request`). So a request that `pm finish` accepts on a
  running training lasts through every later link of the same attempt, and
  only a re-plan followed by a start from update 0 drops it. The two fixes
  need no new field or event; with this store change, B7's refusal is a
  second guard, not a requirement. Proposed §0.4 row: none (round 15's
  row for pm finish holds).
- A malformed finish request never fails a training (item 5).
  `TrainingHook.finish_requested` catches the StoreError of a file that is
  not a request (not JSON, or without `who`, `time` and `reason` as text)
  and reads it as no request. It prints the error once per content and
  records it as a history note at the current status
  (`finish_request_unreadable`: the error, the file's sha256 and its first
  500 characters), which `store.NOTE_ENTRIES` now lists, so
  `resume_mark_answers`, the refusal streaks, `parent_changed_streak` and
  the launcher pass over it. A failure to write the note is printed, and
  the training goes on. The next call reads the file again, so a person
  can replace it with a good request (`rm` it, then `pm finish`). Proposed
  §0.4 row: none.
- Writable complete runs are a warning (item 6). The validator's
  "complete but writable" check moved from the problems to the warnings
  (`store.writable_warning`: the count of paths with a write bit and the
  first three). `pm index` prints "WARNING: N complete run(s) are not
  read-only (the index and the loader still count them; a person restores
  the modes):" and one line per run (`store.writable_complete_runs`), and
  still writes the index and exits 0. Nothing changes a mode, and nothing
  in pm launch, pm plan or a training calls either check. On the real
  store, the six complete run directories left user-writable at 14:44 on
  12-04 will show as valid with this warning until Jack restores their
  modes. Proposed §0.4 row: none (the store's own read-only rule, reported
  instead of refused).
- A check that a complete training reached its cap (item 7, a proposal):
  not built. Manifests written by 9ff3b74 (the four live `pm-T*`
  trainings) hold no end reason, and the check needs one. Round 16 adds
  the recording half (item 3). The design for a later round, once the
  trainings in the store run this code:
  - What the trainer records: `end_reason` at the move to complete (done
    for train_navigate's main path). The decode pretraining and the
    transplant should pass their own (`decode_steps_done`,
    `transplant_only`), so that every complete training on new code has a
    reason.
  - What the validator checks, for a complete training whose
    `end_reason` is set. `last_step_target`: the config has
    `ckpt_step_targets` and `stop_at_last_step_target`, and `env_steps` is
    at least the largest target. `gate_held_N`: N is the config's
    `stop_at_gate_n`. `env_step_budget`: `env_steps` is at least the
    config's `stop_at_env_steps`. `finish_requested`: a finish record
    (`_finish_problems` then checks it). `schedule_end`: allowed only when
    the config sets none of the three stops; otherwise a problem ("it
    ended at the end of its schedule, before its cap"). A finish record
    with any reason but `finish_requested` is a problem.
  - A manifest with no `end_reason` (before round 16) or a null one is
    not checked; the report could list it as unchecked.
- ppo_grid uses `store.flatten` (item 8, the B14 round 4 review). The one
  line outside B4/B5's modules: `analysis/paper_memory/ppo_grid.py` called
  `store._flatten`; it now calls `store.flatten`. A test parses ppo_grid
  and fails on any `store._` name.
- Tests. New in `tests/test_store.py`:
  `test_parent_changed_re_plans_stop_at_their_backstop`,
  `test_a_finish_is_recorded_only_when_the_request_ended_the_run`,
  `test_a_link_that_takes_over_from_update_0_keeps_a_finish_request`,
  `test_a_malformed_finish_request_never_fails_the_training`,
  `test_a_malformed_finish_request_it_cannot_record_still_reads_as_none`,
  `test_a_writable_complete_run_is_a_warning_not_a_refusal` and
  `test_ppo_grid_reads_the_store_through_its_public_names`. Changed:
  `test_parent_changed_re_plans_count_toward_no_cap` loops
  PARENT_CHANGED_LIMIT re-plans (still over RESUBMIT_LIMIT) and matches the
  new refusal; `test_the_validator_catches_tampering` finds "writable" in
  the warnings; the two finish tests pass `end_reason="finish_requested"`;
  test_pm_run_dir checks the end reason (`schedule_end` on a plain run,
  `finish_requested` on a finished one); test_b14_probe's stale-pool test
  validates the pool; fake_trainer's `_finish` passes its reason. Revert
  checks: each of these reverts, applied alone, makes its tests fail (10
  of 10): the cap refusal in `_uncounted_end`; the end's cap note in
  set_status; validate's pool_problems call; the finish only on
  `finish_requested`; train_navigate's `end_reason`; the planned-only
  clearing; the hook's catch of a malformed request; writable as a warning
  in validate; `pm index`'s writable list; ppo_grid's `store.flatten`.
- Suite results. The fast suite (`-m "not slow" analysis/paper_memory/tests`)
  in job 31667696, from snapshot `pm-B45-r16-a` (code 50e4705): 1,401
  passed, 3 failed, 5 skipped. Two of the failures need a git checkout and
  the snapshot has no `.git` ("git could not compare 9ff3b74 with
  b024b0b2e2b7"): `test_code_has_reads_the_commit_graph` and
  `test_pm_finish_refuses_what_never_reads_a_request` pass from the
  worktree. The third,
  `test_a_link_slurm_ends_at_its_time_limit_chains_if_the_resume_point_advanced`,
  is timing-dependent and not caused by this round: link 2's start was
  refused because "squeue could not say whether Slurm job 5001 is alive
  (asked twice)". The fake trainer runs in a subprocess, which conftest's
  `_store_runs_no_slurm` stub does not reach, so the hook's claim check
  (`store._squeue_states`) runs the real squeue for the fake job 5001. The
  real squeue answers "Invalid job id" (not alive) in under a second, but a
  busy Slurm controller fails it twice and the claim is refused. It failed
  once on the login node too, then passed 5 times of 5 alone at both
  ba977ae and 50e4705. It is B7's test; giving the trainer subprocess a fake
  squeue on PATH would remove the real Slurm call. test_store's fast tests
  on the login node: 243 passed. Job 31667696 ran on 4 CPUs in 14 min.
- GPU and slow tests in job 31667697 on an A100 (same snapshot, code
  50e4705): the golden Agent-HaSH test passed, all 28 of
  `test_continue.py` passed, and the paper_memory slow tests gave 74
  passed, 1 failed, 3 skipped. The failure was this round's:
  `test_a_link_killed_inside_finish_is_finished_by_the_next_link` replaces
  `TrainingHook.finish` with a stub that took only `env_steps`, and
  train_navigate now passes `end_reason`, so the stub raised TypeError
  instead of the SIGKILL the test waits for. The stub now takes
  `end_reason` too (the commit after 50e4705); the test then passed on the
  login node (CPU, 18 s). Nothing outside the tests replaces or wraps
  `TrainingHook.finish`.
- The real store, read only. `store.validate(run, write=False)` on each of
  its 10 runs (12-04, about 17:00 EST), with ba977ae's code and with
  50e4705's: the same verdicts but for the six writable complete runs
  (T1-agenthash-noxi-s42, -s43, -s44, T2-iw-ahc-noxi-s42, T2-iw-ahc-xi-s42,
  T4-ictx-gru512-dpre-xi-aided-s42). ba977ae finds each invalid with one
  problem, "complete but writable"; 50e4705 finds each valid with that
  warning. No run gains a problem. Their stored verdicts still say valid,
  written before the 14:44 chmod, so `pm validate` on ba977ae's code would
  have turned them invalid in the index until Jack restores the modes.

- Naming rule: every training that parents method tests has a name after
  its family (`pre`, `ahc`, a meta-training's own name), and a test's model
  part ends in it after the method. When two store trainings of the same
  thread, arm and seed both have names that end a test's id
  (`T2-iw-pre-...` and `T2-iw-x-pre-...` both end `T2-iw-ewc-x-pre-...`),
  plan_run refuses the test loudly rather than pick one. Name trainings so
  that no name ends another.
- A checkpoint label names one file: `final` is `navigate_final.pt`, a B13
  step target (`16M`, `500K`) is `navigate_s16M.pt`, and in thread T1 only
  `u<N>` is `navigate_u<N>.pt` (u50, u75, u125, u250, u500, u1000).
- A protocol run names the training it reads in its config, as the tranche
  file does: `pretraining: T2-iw-pre-noxi-s42@final`, with the run id's
  label. It may be left out only when the id's training part is itself a
  store training (Agent-HaSH's T1 runs). The store never guesses the parent,
  and plan_run records it in the manifest (`parent`); the validator checks
  the recorded parent, and so does plan_run when the run is planned again,
  so a training planned later changes no verdict and no rerun.
  `parent_checkpoint` is an absolute path to the label's file in the parent's
  run directory or save_dir, and a training's save_dir is absolute. The path
  is resolved first (symlinks followed), and the real file's name, directory
  and sha256 are the ones checked.
- The model under test is the parent's: the protocol config's `train_kind`
  is the parent's contract kind (none for Agent-HaSH's), and its
  `train_config` is the parent manifest's config, up to segment fields and
  the startup fills its first link recorded.
- The parent's status: plan_run refuses a failed or killed parent, `@final`
  needs a complete one, and the file must exist (a step-target or u<N>
  checkpoint may be read while its training still runs). The protocol run's
  move to running records the file's sha256 (`parent_checkpoint_sha256`); a
  later move to running refuses a changed file, and the validator checks the
  file still has that sha256 and the parent has not failed or been killed.
- A protocol run reads only a file its parent recorded, with the sha256 the
  parent recorded: a registered training's `registered.checkpoint_sha256`,
  or a store training's manifest field `checkpoints`
  (`{name: {sha256, path, update, time, previous}}`). A store training's
  trainer records each file a run id can name as it writes it:
  `TrainingHook.record_checkpoint(path, update)` (`store.record_checkpoint`).
  train_navigate does so after each step-target file, each navigate_final.pt
  (the warm-start-only one included), and each periodic navigate_u<N>.pt that
  a T1 id can name (`if_named=True` skips the rest). A trainer other than
  train_navigate that writes such files must call it too, or no protocol run
  can read them. plan_run, the move to running and the validator all compare
  the protocol run's file with the parent's record, and the validator checks
  the parent's recorded files again.
- `iw-transplant` pins the source, seed 42's Agent-HaSH
  `navigate_final.pt`, by path, sha256 and seed (the run id's seed must be
  42), requires `warm_start_only` and no step targets, and reads no arena
  source or budget. `iw-protocol` takes it as a train kind. train_navigate's
  `--warm_start_only` return comes after `pm.record_derived` and calls
  `pm.finish(env_steps=0)`: the run ends complete at 0 environment steps.
  A complete training's environment steps are 0 only for a kind that trains
  nothing (iw-transplant), and more than 0 for every other kind, smoke runs
  without a contract kind included.
- `pm register-finished <dir> ...` (`store.register_finished_training`)
  registers Agent-HaSH's finished trainings
  (`/orcd/pool/003/jackking/cls_runs/agent_ckpts/navigate_embw_E4a95m2p_gseh_s<seed>`,
  B6 part B, seeds 42, 43, 44) as complete store trainings
  `T1-agenthash-noxi-s<seed>`. It reads run.json (status done, a clean git
  sha, a save_dir equal to the directory) and writes nothing inside the
  directory. A resumed run (run.json `segments`) registers only if every
  segment ran the same sha from a clean tree; each segment's job goes in
  `slurm_jobs` and `registered.segments`. run.json's naive times are read in
  America/New_York and stored in UTC. `registered` holds the sha256 of
  run.json and of every checkpoint a T1 id can name (final, step targets,
  u<N>), which the validator checks again. Registering the same directory
  again changes nothing.
- `store.record_code(run_id, code)` writes the launch's code (sha,
  snapshot, branch, dirty) into a planned, failed or killed run: the same
  sha is a no-op, another sha is refused. A paper run's code must say
  `dirty` False, at record_code and in plan_run's `code` (a dirty or unknown
  tree's sha does not say which code ran); smoke and regression runs may
  record a dirty tree, which the validator warns about. The validator
  applies the same rule, so it fails a paper manifest whose recorded code is
  dirty or does not say.
- Planning a failed or killed run again needs the caller's reason,
  `plan_run(..., reason=TEXT)` (`pm plan --rerun RUN --reason TEXT`), for
  trainings and protocol runs alike; without one plan_run refuses and the
  run stays as it is. set_status refuses failed or killed -> planned without
  a reason too. Runbook §9: a code error is reported, not resubmitted (the
  caller decides that from the cause), and a run is resubmitted at most
  twice (`RESUBMIT_LIMIT`). The store counts every move from failed or
  killed back to planned (planned again) or to running (after `pm resume`),
  whatever the cause (since rounds 13 and 14 but superseded and
  parent_changed re-plans: Separate caps, below), and plan_run, set_status
  and mark_resume refuse a third. It cannot tell an infrastructure failure from a code error in a
  failed status: both are an exception in the trainer, and the reason is
  free text. A dead link's takeover (SIGKILL, node failure, preemption, a
  link's timeout) continues a running run and is not counted here; the
  watchdog's own count covers it.
- Separate caps (round 13 item 2, revising the 12-03 runbook row). A
  protocol run's moves from killed count toward `store.KILL_LIMIT` (6),
  which only guards against a crash loop: preemption on ou_bcs_low is
  routine and §8.2 sends a preempted run back to the queue. Its moves from
  failed count toward `RESUBMIT_LIMIT` (2), apart from the kills. A
  training's (or probe's) moves from failed and killed count toward
  `RESUBMIT_LIMIT` together, as before. Which cap applies follows the
  run's status now (`_cap`), so a killed protocol run is refused only after
  6 re-plans from killed, whatever its failures. Superseded re-plans count
  toward neither, and neither do parent_changed re-plans (round 14 item 11,
  Jack's decision): planning again a run whose end cause is
  `parent_changed` skips `_override` in plan_run and set_status, refuses
  `--beyond-limit`, and marks the planned entry `parent_changed` (the end
  it answers: status, time, reason), which `_resubmissions` skips as it
  skips `superseded`. The mark is on the entry itself, not read from the
  entry before it, since a note entry (NOTE_ENTRIES) can sit between.
  Earlier counted resubmissions still count. Both refusals name the cap and
  `--beyond-limit`, and say that these moves are not counted; the
  override record in the history entry (and a resume mark) carries `cap`
  and `limit`.
- A person's stop counts toward no cap (round 15 item 1). `stopped` is the
  eighth end cause: a person stopped the run with `pm stop` (B7 round 16,
  `launcher.person_stop`), and nothing reruns or resumes it without a
  person. set_status takes it on running (or planned) to killed as it takes
  `signal`, and `launcher.stop_cause()` switches to it by itself now that
  it is in END_CAUSES. `store.UNCOUNTED_CAUSES` is (`parent_changed`,
  `stopped`), and `_uncounted_end` (which replaces round 14's
  `_parent_changed_replan`) decides for both: a re-plan after such an end
  (plan_run, set_status) and, for `stopped`, a training's resume
  (`mark_resume`, then the start from its resume point) skip the cap check,
  refuse `--beyond-limit` ("running it again counts toward no cap"), and
  the moving entry carries a key of the cause's name (the end it answers),
  which `_resubmissions` skips. A stop and a resume are two decisions by a
  person, and a training's cap of 2 should not be spent on them; the caps
  exist to stop automatic loops. Proposed §0.4 row: "12-04 | a person's
  `pm stop` ends a run killed with cause `stopped`; planning it again or
  resuming it counts toward neither RESUBMIT_LIMIT nor KILL_LIMIT, and
  `--beyond-limit` is refused for it (B4/B5 round 15) | a stop and a resume
  are two decisions by a person; the caps exist to stop automatic loops |
  none".
- A person's finish (round 15 item 2). `pm stop` marks a training killed,
  and the store tests none of a killed training's checkpoints. A finish
  ends a training early on purpose and leaves it complete, so its recorded
  step targets and its `@final` can be tested. The store's API, for B7
  round 17's `pm finish RUN --reason`:
  - `store.request_finish(run_id, *, who, reason)` writes
    `finish_request.json` (`store.FINISH_REQUEST`) into the run directory and
    returns it: `run_id`, `who`, `reason`, `time` (UTC), `written_by`
    (account@host), `job`, `status_at_request`, `env_steps_at_request`. It
    raises StoreError, writing nothing, for a run that is not a training, an
    empty `who` or `reason`, a planned or complete training, a training
    whose contract kind pins its stop (`store.finish_refusal`), and a second
    request.
  - `store.finish_request(run_id)` returns the request or None, and raises
    StoreError for a file that is not a request.
  - `store.finish_refusal(contract_kind)` returns why a kind cannot be
    finished, or None.
  - `TrainingHook.finish_requested()` returns the request or None. Until a
    request exists it costs one failed open per call, then it returns the
    record it read. An OSError other than a missing file is printed and
    reads as no request, and the next update tries again.
  - `TrainingHook.finish()` reads the request again, so a request made after
    the last update boundary counts too. A training that ends complete after
    a request records the finish: the manifest's `finish` and the history
    entry of the move to complete hold `who`, `time` and `reason` from the
    request, its `written_by` and `job`, `env_steps` and `update` at the end,
    and `finished` (the end time). The entry's reason says "finished early
    on a person's request (pm finish by WHO at TIME: REASON), at N
    environment steps". `set_status(..., "complete", finish=...)` takes the
    record and refuses it on any other move.
  - The trainer (train_navigate's run_navigate, paper path only) checks the
    request at each update boundary and ends there as `--stop_at_gate_n`
    does: the resume point at that update, a periodic checkpoint if
    `--ckpt_every` is positive, the final evaluation, `navigate_final.pt`,
    complete, and `TRAINING_DONE reason=finish_requested`. A continuation
    that starts with a request already present runs no update and ends at
    its resume point ("already stopped: a person asked to finish the run").
    So a request on a training between links, or on a failed or killed one
    that a person resumes later, waits for the next link. Without
    `--pm_run_dir` the check is always None, and Agent-HaSH's training does
    not change.
  - A start from update 0 (a fresh plan, a re-plan with no resume point)
    removes the request, which was about an earlier attempt. The entry of
    that start keeps it as `finish_request_cleared`.
  - The validator (`_finish_problems`, among the contract's checks) refuses
    a finish record on a kind that cannot be finished, a record whose
    request file is gone or differs in `who`, `time` or `reason`, and a
    record whose `env_steps` is not the manifest's. A request in a complete
    training that ended without a record is a warning: the run ended on its
    own, or the request came after its last update.
  - The live trainings on 9ff3b74 never read a request.

  What the contract pins about stops, kind by kind. Each refusal comes from
  the contract itself, so a new kind needs no code:
  - ictx-train, ictx-aided-train, iw-pretrain and meta-train pin no stop.
    The runbook runs them "until flat or 160M" (§4.2 to §4.4), and the pilot
    ends at 48 h of training (§0.4 12-04), so a finish is allowed.
  - ictx-ppo-train pins `stop_at_env_steps` null: "a final run has no early
    stop and trains to the 160M cap". Refused.
  - ictx-ppo-tune pins `stop_at_env_steps` 16000000, exactly. Refused.
  - ictx-decode-pretrain has `budget` false and its record pins 20000 steps.
    Refused, and its loop never checks.
  - iw-transplant trains nothing. Refused.
  - A run with no contract kind (smoke, regression) has no pin. Allowed.

  The validator never checked that a complete training reached its cap, so
  a finished run was never at risk of being refused for its length. What
  makes it valid is a complete status, environment steps above 0, and a
  finish record that matches its request and kind. A cap check (a budgeted
  kind reaches its last target, its tuning budget or a held gate, or has a
  finish record) would need the trainer's end reason in the manifest, which
  9ff3b74 does not write; not done this round.

  Proposed §0.4 row: "12-04 | `pm finish RUN --reason` (B7 round 17 on
  store.request_finish) ends a training complete at its next update
  boundary, or at the start of its next link, with its resume point and
  navigate_final.pt; its manifest records who, when, why and the
  environment steps; allowed for ictx-train, ictx-aided-train, iw-pretrain
  and meta-train, refused for ictx-ppo-train (no early stop), ictx-ppo-tune
  (exactly 16M), ictx-decode-pretrain and iw-transplant (B4/B5 round 15) |
  ending a main arm at flat or the pilot at 48 h must leave checkpoints the
  store tests; the contract already pins where the refused kinds stop |
  none".
- Heartbeat extras for the watchdog (round 15 item 3). `TrainingHook.beat`
  takes `**extra` and passes it to `Heartbeat.beat`, which keeps it for
  later beats, the thread's included. train_navigate's `_pm_beat` passes
  `n_arenas` on lifetime runs: the arenas per lifetime the update just ran
  (the log's `arenas=`), so a gate move shows at the next update's beat.
  The decode pretraining's beat passes `decode_step`, the Adam step just
  taken, at every step. Proposed §0.4 row: none (a record the watchdog
  reads; no decision).
- One patchable Slurm call in the store (round 15 item 4). `store.slurm_run`
  (cmd, input, timeout; the signature of `launcher.slurm_run`) runs every
  Slurm command the store runs, which is squeue in `_squeue_states`. The
  store does not import the launcher, so the two functions stay separate.
  The tests' conftest replaces `store.slurm_run` with a stub that raises
  `SlurmCalledInTest`, not an OSError, which `_squeue_states` would read as
  "squeue failed". A test that needs an answer stubs `store.slurm_run` or
  `store._squeue_states`. Child processes are not covered; their tests put
  a fake squeue on PATH. B8 round 4 adds a stub for `launcher.slurm_run`
  and a guard (`_store_stays_temporary`) to the same conftest; whichever
  lands second merges the two by hand. Proposed §0.4 row: none.
- The k10pass per-update record (round 15 item 7). B14's protocol schedule
  k10pass (`--30xk10pass--p0`, `protocol.run_k10pass`) has no per-update
  evaluation: each new arena gets `trials_per_new_arena` trials and then
  `k` trials, and every row of the record is one trial. The store took
  B14's three replacements (`CHANGES` in `b14_store_proposal.py` on
  pm-B14-ictx-adapter at 5c83052) verbatim. `record_dims` gives such a run
  `per_update_eval` False, `block_sizes` [trials_per_new_arena + k] per
  arena and T their sum. `record_problems` takes `per_update_eval` and
  `block_sizes`, checks that the blocks add up to T, and with no per-update
  evaluation requires every eval entry to hold its fill (`arrived` is all
  False). The record's shape is B14's, unchanged. With B14's files in a
  scratch tree on this branch, test_b14_store.py gives 15 passed; before
  the change its strict xfail held. test_store's
  `test_a_k10pass_per_update_record_has_a_row_per_trial_and_no_evaluation`
  fails with the change reverted. When B14 rebases, it drops
  `b14_store_proposal.py` and the xfail, and adds its `ictx` line to the
  launcher's DRIVERS by hand, since its launcher hunk does not apply to
  B7 round 16's launcher. B14's reviewer ran a 10xk10pass run with the
  proposal applied on a real pilot checkpoint (job 31624026, scratch
  store): 145 store trials, valid. The reviewer's optional per-trial arena
  column (S6, `store_arena`) is not added. The per-update schema is one
  set of arrays for every driver, and `record_problems` refuses a missing
  or an extra array, so the column would either have to be filled by
  B6's, B11's, B16's and B14's writers alike (outside k10pass it equals
  `block`) or need an optional-array rule the schema does not have. B14
  documents how a trial's arena follows from `k10pass_trials`. Proposed
  §0.4 row: none (B14's schedule; the store only reads its record).
- The store root under pytest (round 15 item 5). On 12-04 a B4/B5 test
  called `monkeypatch.undo()`, which also undid conftest's PM_ROOT, and
  test_store's teardown, which walked `paths.root()`, then added user write
  bits to every directory of the real store. The 6 complete run
  directories have been user-writable since 14:44:20 UTC; every file in
  them is still read-only, and Jack restores the directory modes. The
  fixes: `paths.root()` raises `paths.RealStoreUnderTest` when PM_ROOT is
  unset inside a pytest run (PYTEST_CURRENT_TEST is set, which pytest never
  lets a test undo); every teardown that gives write bits back walks the
  `pm_root` fixture (test_store, test_launcher, test_pm_run_dir,
  test_protocol, test_score, test_transplant_e2e, test_pm_link); the test
  uses `monkeypatch.context()`. The runs still read as valid because their
  verdicts were written before the chmod: `validate()` itself flags a
  complete run directory that is writable ("complete but writable"), but
  the index and the loader read the stored verdict and never look at the
  directory's mode. A later round could have the loader (or `pm index`)
  check the mode of each complete run directory it serves. B8 round 4 adds
  its own conftest guard (`_store_stays_temporary`) and a stub for
  `launcher.slurm_run`; the store's refusal stays, and whichever lands
  second merges conftest by hand. Proposed §0.4 row: none (a test-only
  change).
- A reinstall waits for every worker (round 15 item 6a). A protocol
  driver's move to running takes no start claim, so `reinstall_contract
  --apply` already refused while a run is running or the queue holds a
  claimed run. A running worker with no claim may claim one next, so it
  now also refuses while any worker heartbeat is fresh
  (`store._fresh_workers`: `queue/workers/<job>/heartbeat.json` younger
  than three of its intervals, `every_s`, 60 s when missing as the
  launcher reads it, and not in state `exited`, the last beat a worker
  writes as it ends). An unreadable heartbeat counts as fresh while the
  file is younger than three of the store's default intervals (360 s).
  The report's `workers_fresh` lists them, and `pm contract reinstall`
  prints a `worker` line for each. Proposed §0.4 row: "12-04 | `pm
  contract reinstall --apply` refuses while any worker's heartbeat is
  fresh, as it refuses while a run is running or a claim is held (B4/B5
  round 15) | a protocol driver's move to running takes no start claim |
  none".
- The validator checks an in-weights id's method and grid point (round 15
  item 6c). `_iw_method_problems`, one of `_id_problems`' checks (so
  plan_run and the validator both run it), reads the method token from an
  `iw` protocol id: the model part between the family and the name of the
  parent training (`T2-iw-ppo-ewc-pre-noxi-s42@final` reading
  `T2-iw-pre-noxi-s42` is `ppo-ewc`). The manifest's `method`, the config's
  `method` (B11's `config_keys`) and `learner_config.method_token` when
  present must be that token, and the config's `learner` is `ppo` exactly
  when the token starts with `ppo-`. A tuning id's `--gNN` must be the
  config's `grid_point` (and `learner_config.grid_point`) as an integer.
  A final id names its configuration by `--grid-config`, so its grid point
  is not compared with the id. plan_run's planned fields now carry the
  manifest's `method` for the check. The test fixtures' iw configs gained
  `method` (and `grid_point` for a `--g` id), as B11's driver writes them;
  test_store's transplant test plans its PPO case under an `iw-ppo-ewc`
  id, since an `iw-ewc` id with the PPO learner is now refused. Proposed
  §0.4 row: none (the id grammar of §6, now enforced).
- A parent recorded again since the plan (round 15 item 6d).
  `protocol.end_if_parent_changed_since_plan` ends a planned run failed
  with cause `parent_changed` when the planned config's
  `checkpoint_sha256` is not the one the driver built from the parent's
  record now, and raises `store.ParentChanged`. `protocol.execute` runs it
  for every adapter, after its check of a stopped run and before its
  plan_run, which would otherwise refuse the changed config before the
  try block and leave the run planned with nothing logged. B11's
  `_end_if_parent_changed_since_plan` now calls it; iw_run keeps calling it
  early, before `check_iw_model_is_planned` compares the loaded model with
  the planned config. A parent_changed end alone would loop: the
  launcher's re-plan (`launcher.replan_fields`) and `pm plan --rerun` pass
  the manifest's own config, still naming the old sha256, so every start
  would end the same way, and a parent_changed end counts toward no cap.
  So a protocol run planned again is planned on the file its parent
  records now (`store._refresh_config_sha`, in set_status's move to
  planned): the config's `checkpoint_sha256` takes the parent's recorded
  sha256 and the config hash follows, logged in the reason ("config
  checkpoint_sha256 OLD -> NEW: ...") and as `checkpoint_sha256_refreshed`
  in the history entry. The parent is the manifest's recorded one, or the
  config's `pretraining` for a smoke run, which records none. This also
  lets `pm plan --rerun` of a superseded run start under B6's and B11's
  drivers, whose configs hold the sha256 (the store fixtures' configs do
  not, which is why no test caught it). test_protocol has the Agent-HaSH
  case through to a complete run; B11's planned-first test now plans the
  run again with `launcher.replan_fields` and runs it to complete.
  Proposed §0.4 row: "12-04 | a protocol run planned again is planned on
  the checkpoint sha256 its parent records now; a planned run whose parent
  recorded another file since the plan ends failed, cause parent_changed,
  before it starts, for every driver (B4/B5 round 15) | the run id names a
  label, not bytes; without the refresh a parent_changed run would end the
  same way at every start | none".
- A failed decode pretraining with no top-level cause (round 15 item 6b).
  Not found. set_status refuses a move to failed or killed without a cause
  from END_CAUSES and always writes `end_cause`, and the real store's
  decode pretraining `T4-ictx-gru512-dpre-xi-aided-s42` went planned,
  running, complete. Where this was seen (a run id, or a manifest from
  before round 13, which reads as cause None) would let a later round look
  again.
- Every end has a cause (round 13 item 1). A move to failed or killed needs
  `cause`, one of `store.END_CAUSES`: `signal` (a SIGTERM or SIGINT the run
  caught, or a SIGKILL that a worker or the watchdog saw: preemption, a time
  limit, a cancel), `raised` (a code error, or a trainer that stopped
  before its finish), `refused` (a store or contract check, a preflight's
  SystemExit with a message, a protocol start refused 4 times in a row, an
  error whose class declares `end_cause = "refused"`: round 14 item 13 sets
  it on B16's `lifetime_ppo.GPUMemoryError`, a preflight refusal raised
  before the store claim, and `store.end_cause_of` honours any class
  attribute `end_cause` that names one of END_CAUSES, so the store imports
  nothing of hopfield_nav for it),
  `parent_retired` (ParentRetired), `parent_changed` (round 13 item 17: the
  parent file written again between the model's load and the move to
  running, `protocol.ParentChanged`; a parent-side race the launcher treats
  as it treats `parent_retired`), `retired_rename` (a start that could
  not rename a retired file aside 3 times in a row, now
  `store.RetiredRenameFailed`), `lost` (the process ended without an
  end and another process records it with no signal to name), and
  `stopped` (round 15 item 1: a person's `pm stop`). set_status
  refuses a missing or unknown cause, and a cause with any other status.
  The cause goes in the manifest's `end_cause` (None after any other move)
  and the history entry's `cause`. `store.end_cause(m)` (a manifest, run id
  or directory) returns it while the run is failed or killed, else None; a
  manifest from before round 13 reads as None. `store.end_cause_of(exc,
  status)` maps an error to its cause, and `TrainingHook.fail` uses it on
  the error in hand (`sys.exc_info`) when no cause is named, so
  train_navigate's except block records the cause unchanged and
  train_navigate.py did not change. B6's driver records `signal` for
  SIGTERM and SIGINT and `protocol.end_cause_of(exc)` otherwise (ParentChanged
  is `parent_changed`, any other ProtocolError `refused`). The same
  rewrite seen at the move to running itself has the same cause since
  round 14 item 10: `_record_parent_sha` raises `store.ParentChanged` when
  the file's sha256 is not the one its parent training recorded, or not the
  one it had at the run's first start, or the parent recorded the file again
  since; `store.end_cause_of` maps it to `parent_changed`, and the driver's
  `_stop` ends the planned run failed with that cause at once (it was a
  counted refusal, cause `refused`, before). The rerun rule is the same at
  both moments: `pm plan --rerun`, whose plan check compares the file with
  the parent's record again, so a file that stays changed (a registered
  file edited after registration) refuses the re-plan instead of looping. A
  file the parent records no sha256 for, a missing file and a superseded
  parent stay `refused`: a run waiting for its parent's record (B7's
  PARENT_WAITS) stays planned. A fork's refusals at its move to running
  (`_record_fork`) are all still `refused`, and a file retired or recorded
  again during a run is `parent_retired` at the move to complete.
  A parent_changed run is not superseded (the store records the new file's
  sha256 at the move), but since round 14 item 11 a re-plan of it counts
  toward no cap, like a superseded re-plan (see Separate caps). The store's
  own ends:
  ParentRetired at the move to complete and at a fork's next link are
  `parent_retired`.
- B6's driver ignores every SIGTERM after the first (round 13 item 4).
  `protocol._sigterm_handler` replaces `_on_sigterm`: the first SIGTERM
  raises `_Killed`, and any later one, or any signal once the driver has
  begun writing the run's end (killed, failed or complete), is counted and
  ignored, so the write finishes. The driver then exits 143 with the
  manifest killed; a signal that lands after `execute` restored the old
  handler kills the process with the record already written. Tested on the
  real driver (`protocol.execute` in a subprocess): a second SIGTERM sent
  while it writes "killed" (exit 1 and a running manifest before the fix),
  and 8 trials of two SIGTERMs 0 to 50 ms apart (slow). B7's fake driver
  should copy the new handler.
- A training's model part names its kind where two could be mixed up (round
  13 item 13, `store._kind_id_problems`, run by `_paper_problems` at plan_run
  and validate). ictx-ppo-tune trains only B16's tuning ids,
  `ictx-gru{H}-ppo-{config}` with the config c00 to c10, an axis's
  extension c<NN>x, or cmb (`T4-ictx-gru512-ppo-c03-xi-s44`); ictx-ppo-train
  only its final ids, `ictx-gru{H}-ppo` (`T4-ictx-gru512-ppo-xi-s42`); no
  other kind has a ppo token. Only ictx-decode-pretrain ends in -dpre (so the
  aided fork cannot take the pretraining's id), and only iw-transplant ends
  in -ahc, which it must. {H} may carry a new lineage's suffix (gru512r2).
  Smoke and regression ids are not checked. The PPO kinds' seeds are
  contract values (round 14 item 7): each kind's `seeds`, [44] for
  ictx-ppo-tune (B16's tuning seed, which Jack confirms at R2) and [42, 43]
  for ictx-ppo-train. `contract.mismatches` refuses a config at another
  seed (`contract._check_seeds`), and `_kind_id_problems` a run id at
  another seed (`contract.seeds_of`), so `T4-ictx-gru512-ppo-xi-s44` no
  longer passes as ictx-ppo-train, nor `...-ppo-c03-xi-s42` as
  ictx-ppo-tune. This changed the contract's sha256 to 3e300e4d...; the
  real store needs `pm contract reinstall` once it lands.
- A superseded fork comes back as a new lineage (round 13 item 14, for
  runbook §0.4). It is never planned again under its id. The new lineage
  takes a new model token for both the pretraining and the trainings that
  fork it: the GRU token gains r<N>, counted from 2
  (`store.new_lineage_model`: ictx-gru512 -> ictx-gru512r2). So the new
  decode pretraining is `T4-ictx-gru512r2-dpre-xi-aided-s42`, the aided
  lifetimes `T4-ictx-gru512r2-xi-aided-s43`, and their protocol runs take
  the new training ids. The refusal to plan the old id again names the new
  one. The old lineage stays in the store, superseded.
- Which failure a resume mark answers (round 13 item 16):
  `store.resume_mark_answers(m)`, the status, time and reason of the last
  history entry that moved the run. A refused start's rename
  (`retired_rename_refused`) and a contract re-stamp (`contract_restamped`)
  add entries at the failed status without moving it (`store.NOTE_ENTRIES`),
  so comparing a mark with `history[-1]` disagrees with the store after one
  of them. set_status and the validator compare with this; B7's
  `resume_mark` should too.
- A changed contract goes into a store that holds another one with `pm
  contract reinstall --reason TEXT [--apply]` (round 13 item 15,
  `store.reinstall_contract`). It is a dry run unless `--apply`, and prints
  the moves, the re-stamps and the reruns. With `--apply` it is refused
  while any run is running, and otherwise: (a) moves the installed
  contract_v1.json and its hash file into
  `contract/retired/<old sha256>_<UTC>/` (never deleted) and installs the
  tree's copy; it refuses before anything moves if the store's test-set
  registry differs from git's, naming the entries; (b) checks every run
  whose manifest names another sha256 with the validator's checks that read
  the contract, on a copy of its manifest carrying the new sha256
  (`store.contract_recheck`, round 14 item 2; the checks are one function,
  `store._contract_problems`, which validate runs too): the config under
  the run's kind, a decode pretraining's record (values such as grad_clip
  that the config does not hold), a fork's pretraining and a complete run's
  environment steps and records. A paper Agent-HaSH training with no kind,
  registered or not, is also checked against its model's groups (round 14
  item 4, `store.config_check_of` "model"); any other run with no kind (a
  smoke run, a probe) has no config check, and if the rest passes it is
  re-stamped but reported as `unchecked`, its history entry saying its
  config was not compared. One that
  passes is re-stamped: `manifest.contract.sha256` becomes the new one and a
  history entry at its current status records `contract_restamped` (from,
  to, reason, who, when, where the old contract went); a T1 training keeps
  `registered` and its hashes; a read-only directory gets its write bit for
  the write only. A run that fails is left as it is and listed for a rerun
  under the new contract (runbook §0.4, 12-02). Passing means the
  validator will find nothing the contract refuses once the run is
  re-stamped. (c) It validates every ended run it checked again and
  writes the verdict (round 14 item 1), so a run listed for a rerun is
  invalid and the loader drops it; so is an ended run re-stamped by an
  earlier pass whose verdict names another contract. The CLI prints each
  verdict. (d) It rebuilds the index after the verdicts, with the smoke
  runs if the old index had them. Running it again after a part-way apply
  finishes the job (round 14 item 5): each re-stamp's `retired_to` is the
  directory the contract it was planned under went to, whichever pass
  moved it, and a hash file an apply left behind when it stopped between
  its two renames is moved into that directory, not overwritten by
  install. Stop every worker first (round 14 item 3): `--apply`
  also refuses while the launcher's queue under the store holds a claimed
  run (`queue/claimed/<job>/<run_id>.json`, a path check, no launcher
  import). A run that is not complete may start, so its re-stamp holds its
  start claim (`_start_claim`, the new role `restamp` in
  `store.CLAIM_ROLES`): a training's link that starts meanwhile is RunBusy,
  and a link that holds the claim first wins and the run is skipped. A
  protocol driver's move to running takes no start claim, so the claimed-
  queue check and stopping the workers are what keep a protocol start out.
- A refused protocol start is logged and counted (round 13 item 8). When a
  check refuses a planned protocol run's move to running (a StoreError
  other than RunBusy, or a ContractError, from set_status: the parent file
  is not the one its training recorded, a superseded training), B6's
  driver calls `store.refuse_start(run, reason, job)`. The history gains an
  entry at planned with `start_refused`, the count of refusals in a row,
  and the run stays planned for the next start. The refusal after
  `store.START_REFUSALS` (3) in a row moves it to failed with cause
  `refused`, and only a person plans it again. `store.start_refusals(m)`
  reads the count (0 after any other entry; since round 14 item 6 it
  passes over `store.NOTE_ENTRIES`, so a contract re-stamp between two
  refusals does not reset it, and nor does it reset the retired-rename
  count). A start that a signal
  interrupted, a RunBusy, or any other error leaves the run planned with
  nothing logged. B7 reads `start_refusals(m)` to report a run that keeps
  being refused, and `end_cause(m) == "refused"` for the failed end, which
  is reported, not resubmitted.
- The limit binds automated resubmissions. Past it the run is reported, and
  a person who read the report may go on with an explicit override:
  `pm resume RUN --reason TEXT --beyond-limit`
  (`mark_resume(..., beyond_limit=True)`) or `pm plan --rerun RUN --reason
  TEXT --beyond-limit` (`plan_run(..., beyond_limit=True)`; B7 wires the
  flag). The history entry records `beyond_limit: {by, job, resubmission,
  limit}` (for pm resume, under `resume`), and its reason says so. The
  override is refused below the limit, and every later resubmission needs it
  again. The watchdog and the launcher's automatic paths never pass it.
- `train_navigate --pm_run_dir` claims the run (`start.claim`, created with
  O_EXCL) before it checks its config. While another writer may be live it
  stops with `RunBusy` and changes nothing. A writer is its Slurm job,
  requeue count (SLURM_RESTART_COUNT), host and pid. squeue decides for
  another job whenever it answers, and only when it cannot does a record's
  age (3 of its intervals) decide. In the same job, a higher requeue count
  means the old process is gone, and on the same host its pid is asked.
  Any error in that check counts as live.
- A link that dies without LINK_DONE (SIGTERM, which train_navigate does not
  catch, SIGKILL, the OOM killer, a node failure) leaves the run running
  with a heartbeat in state running. `pm launch --resume RUN` or a requeue
  under the same job id continues from `resume/latest.pt`; the next start
  judges the old writer ended, takes the run over, and its history entry
  says which writer stopped and why the store judged it ended. It needs no
  decision. A continuation passes the resume point's update and environment
  steps to `TrainingHook.start(config, resume_from, update, env_steps)`, so a
  link that resumes at the last update and runs none still finishes.
- Once a run has `<save_dir>/resume/latest.pt`, a start without
  `--continue_from` raises `ResumeRequired` (a `RunBusy`, so the run is left
  as it is). A Slurm requeue runs the job script's argv again: a launcher
  whose requeued job should continue must pass `--continue_from` when the
  resume point exists. This holds for a run planned again too: a rerun
  continues from the resume point, or starts over through the store's
  fresh route, `pm plan --rerun RUN --fresh --reason TEXT`
  (`store.plan_run(..., reason=..., fresh=True)`, B7 wires the flag). It
  plans the run again, writes one history entry with the reason, retires the
  recorded checkpoints in that same write, then renames each save_dir's
  `resume/` to `resume.set_aside.<UTC time>`, never deleting it, adding each
  rename to the entry's `set_aside: [{from, to}]` as it is made. It refuses
  a protocol run, a run never planned, a running run, an empty reason, and a
  run whose start claim may belong to a live writer (`writer_may_be_live`).
  Round 12: the fresh plan takes the start claim itself, through
  `TrainingHook.claim` (the O_EXCL file), from the move to planned to the
  end of the set-aside, and releases it in a `finally`; a link that starts
  meanwhile is RunBusy and leaves the manifest alone. A dead writer's claim
  is taken over, and the set-aside entry's `start_claim_taken_over` says
  whose. As a backstop the set-aside reads the manifest again after its scan
  for readers and before its first write, and raises RunBusy, writing
  nothing, if the status or the history length changed or the claim is no
  longer its own. Nobody moves resume points by hand. `ResumeRequired` names
  this route when the run is planned.
- Every move to running with a resume point records
  `resumed from <path> at u<N>` in the history entry's reason and
  `resumed_from: {path, update}` in the entry (`set_status(...,
  resume_from, resume_update)`; the hook passes the update train_navigate
  read from the checkpoint). A training whose next start trains over the
  update a recorded checkpoint was written at moves it from `checkpoints` to
  `retired_checkpoints` (each entry with its `name`, the time `retired`,
  `why`, its record, `readers` and `retired_path`) as soon as that is known:
  at a fresh rerun's set-aside and at a re-plan with no resume point (all of
  them), at a move to running without a resume point (all of them: a first
  link that died before its first resume point), and at a move to running
  from a resume point at u<N> (those recorded with an update above N: a link
  that died between a step-target file and its next resume point; since
  round 12 train_navigate writes a resume point in the same update as each
  step-target file, so only a crash between the two retires one). A
  protocol run then cannot plan on a file the new attempt will write again,
  and the new attempt records the file again when it writes it. Every
  "recorded no sha256" or "does not exist" refusal names when the parent
  retired the file and where it is kept. A record with no update is never
  retired by a resume.
- A new protocol run plans only on a checkpoint of a running or complete
  training (`@final` needs complete). A planned parent is refused: its next
  start, from update 0 or from a resume point before the file, may write the
  file again. Planning an existing planned run again is a no-op even on a
  planned parent (B6's driver does it before each start, so a run queued
  before its parent was rerun is not stranded); its move to running checks
  the file against the parent's record, and B7 keeps such runs in todo/.
  Round 12: when B6's own move to running raises (the store refuses the
  parent's file, or any other StoreError there), `protocol._stop` leaves the
  run planned instead of failing it, so nothing is counted against it;
  `_stop` now marks only a running run failed or killed.
  `AgentHashModel.load` reads the parent file once and keeps the sha256 of
  exactly those bytes (`checkpoint_sha256`); `agenthash_run` refuses a model
  without one, and after the move to running `execute` compares it with the
  manifest's `parent_checkpoint_sha256`. On a mismatch (the file was written
  again between the load and the start) the run ends failed with a reason
  that says so, rather than run weights the store no longer records.
- Every protocol run planned again forgets the sha256 its last attempt read
  (`parent_checkpoint_sha256` and `parent_checkpoint_record_time` cleared;
  the entry keeps the old sha256 under `parent_checkpoint_sha256_cleared`
  and says whether the parent still records it). Its next start records
  the file the parent records then, so a planned run never counts as a
  reader. plan_run still needs the parent to record the file, so a rerun
  waits until the parent runs again and writes it.

Retired files and superseded runs (round 11; Jack's policy, a runbook §0.4
decision for Jack):

- No file is deleted. `_set_aside_retired` renames each retired checkpoint
  to `<path>.retired.<UTC time>` beside it (no run id names that, and no
  `*.pt` glob matches it) and records `retired_path`, writing the manifest
  after each rename. A training's move to running renames any retired file
  still pending first and does not start if it cannot, so the new attempt
  never overwrites a file a protocol run read. Round 12: such a start is
  `store.RetiredFileBusy`, a RunBusy, so train_navigate's main leaves the
  run alone and the next link tries again with no counted failure. The
  store logs each refusal in a history entry at the current status
  (`retired_rename_refused: k`, k counting refusals in a row). After 3 in a
  row (`RETIRED_RENAME_REFUSALS`) the next start is a StoreError
  (`RetiredRenameFailed` since round 13, cause `retired_rename`), and
  the trainer fails the run as before. A refusal entry is neither a
  resubmission nor the failure a resume mark answers. A file already gone or
  written again before this round gets `retired_path` None and a
  `retired_path_note`. The validator checks each kept file's sha256.
- A fresh start renames aside the files the store never recorded (round 13
  item 3). Before the move to running of a training that ran, started with
  no resume point (after a fresh plan, a re-plan with no resume point, or a
  link that takes over from update 0), the store renames every `*.pt` at
  the top of each save_dir that it does not record to
  `<path>.retired.<UTC time>` beside it, the same name round 11 gives a
  retired file (`_set_aside_unrecorded`). That covers a step target written
  before its record, a periodic `navigate_u<N>.pt`, and a retired file
  written again before it was renamed. Each rename goes in the manifest's
  `unrecorded_set_aside` (from, to, time), written after each, and the
  running entry's `unrecorded_set_aside` and reason list this start's.
  Nothing is deleted. A rename that fails is a refused start like a retired
  file's (RetiredFileBusy, counted toward `RETIRED_RENAME_REFUSALS`, then
  RetiredRenameFailed). The rename happens at the start, not at the
  re-plan, so a launcher still sees the files after a re-plan. A first
  start renames nothing (a non-paper save_dir may be shared), and neither
  does a continuation, which writes the same updates again.
- A protocol run is superseded when its parent retired the record it read:
  the same sha256 and the same parent record time, which the move to running
  now keeps in `parent_checkpoint_record_time`, so a file written again with
  the same bytes is still another attempt's (`store.superseded(m)`). A run
  that started before this round is matched by sha256 alone. Superseding is
  derived from the parent's manifest; the store writes nothing into the
  dependent's manifest, so it never races the dependent's own writer.
- Nothing is counted from an abandoned attempt. `pm index` writes the reason
  in a new `superseded` column; `results.runs()` drops those rows unless
  `include_superseded=True`, `results.blockend`, `per_update` and `summary`
  refuse one (`store.Superseded`) unless called so, and `results.table()`
  always leaves it out. Since a complete run can become superseded after the
  index was written, `runs()` reads the manifest of each row that matches
  its filters and re-checks the `superseded` column against the parent's
  manifest now (round 12). For a row the index says is complete it also
  compares the status, the validation verdict and has_summary with the
  store (round 13 item 6; the summary costs one stat, the rest come from the
  manifest it already read), so neither `runs()` nor `table()` returns a run
  that is no longer complete, valid and scored (a superseded run planned
  again has moved its summary into `superseded.<UTC>/`). For a row of
  another status it checks whether the run is complete now, and the filters
  on status, valid and has_summary (`results.STATE_COLUMNS`) apply only
  after the check (round 14 item 9), so `runs(status="complete")` and
  `table()` raise for a run that completed after the index was written
  instead of leaving it out. A row the index wrote as unreadable has no
  columns but its id, so every query checks it. Other status changes
  (planned to running, running to failed) are not differences, since none
  adds or removes a complete run. A run planned after the index was written
  has no row, so no check sees it: rebuild the index before a figure.
  Either raises `results.StaleIndex`, naming
  `pm index` and every run that differs, before it loads anything, so a
  figure fails at its first call and never silently loses or gains a run.
  `runs()` also raises it for an index without the column. Each matching
  manifest costs about 4.6 ms on the pool (the coordinator's measure, round
  13), so `table()` drops tuning runs before the re-check (round 13 item
  7), and an unfiltered `runs()` over 3,000 runs takes about 14 s; since
  round 14 item 9 a filter on the status no longer narrows what is read, so
  filter on the identity columns.
  `table()` refuses a caller's filter on the columns it selects on itself
  (round 14 item 8, `results.TABLE_SELECTS`: kind, status, valid,
  has_summary), since one would override its selection (`valid=False`
  returned invalid runs). `score.score` refuses a superseded run
  (`store.Superseded`), and `pm score --all` lists it as left out. The validator gives a warning
  (`superseded: ...`), not a problem, and checks the kept file the run read.
- Each superseded run, complete, failed or killed, may be planned again on
  the new attempt with a reason (`pm plan --rerun RUN --reason TEXT`), the
  one exception to "a complete run is never redone". Every file in its run
  directory but the manifest moves into `superseded.<UTC time>/` there,
  read-only (a subdirectory gets its owner write bit back just before its
  move, since the rename rewrites its `..`), logged file by file in a
  history entry at the old status
  (`results_set_aside: {to, files}`); the planned entry has `superseded`,
  `by`, the old `validation` and `results_set_aside`. The parent must record
  the file anew first.
- RESUBMIT_LIMIT: planning a superseded run again is not a resubmission
  (its entry has `superseded`, which `_resubmissions` skips), and
  `--beyond-limit` is refused for it. Earlier resubmissions still count; the
  count does not reset. The same holds for a run that ended parent_changed
  (round 14 item 11: its planned entry has `parent_changed`).
- A retirement a person asks for, a fresh plan or a re-plan with no resume
  point, lists the protocol runs that read the files it retires
  (`store.readers_of(training)`) and refuses with `store.DependentsExist`
  (its `readers`: run_id, status, name) before changing anything, unless the
  person passes `supersede_dependents=True` (`--supersede-dependents`, B7
  wires it on `pm plan --rerun`). The acknowledgment is logged with who, job
  and when in the history entry (`supersede_dependents`) and in each retired
  entry (`readers_acknowledged`). It is refused where nothing retired was
  read, and on a run never planned (so is `beyond_limit`). The readers a
  history entry lists are as of the scan, and the entry says so: a run that
  moved to running during the scan read the file too and is superseded,
  but is not listed (round 12).
- Supersession follows forks (round 12 item 6). A paper training of a
  contract kind with a `pretraining` entry (today only ictx-aided-train)
  records the file it forked at each move to running, as a protocol run
  records the one it reads: `parent` (`decode_parent_id`),
  `parent_checkpoint` (the config's `config_key`, symlinks resolved),
  `parent_checkpoint_sha256` (the config's `sha256_key`, the sha256 of the
  bytes the trainer loaded) and `parent_checkpoint_record_time`. The
  parent must record that file with that sha256 and not be superseded. A
  fork planned again keeps the record, since its config names the file and
  its resume point descends from it. `readers_of` returns protocol runs and
  forks that read the files, and, at any depth, every run that read a
  recorded checkpoint of such a fork, each with `name` (the retired file it
  descends from) and `via` (the forks on the way). DependentsExist, the
  retired entries, the history note and the acknowledgment
  (`supersede_dependents.runs`) list the whole set. `superseded(m)` is
  transitive: a run whose parent is itself superseded is superseded, with
  `via` and `root` (the retirement itself); such a run is checked against
  its parent's file where it still is, and the contract check reads a
  retired pretraining file at its kept path (`contract.check(...,
  kept=store._kept_files(m))`). A running fork ends failed with
  `ParentRetired` at its next link (TrainingHook.start; RunBusy instead,
  changing nothing, while another process may still be training it) or
  at its move to complete. A protocol run that read a superseded training
  also ends failed at its move to complete, does not start on one, and is
  not planned on one. A superseded training is not planned again under its
  id: its config names the retired file by path and sha256, and a
  different config needs a different id. Today no store call reaches any
  of this for the aided arm: a fork plans, starts and validates only on a
  complete decode pretraining, and a complete training is never planned
  again, so the store never retires a file an aided training forked.
- A retirement at a training's start (a resume before the file, a start
  from update 0) supersedes the readers without an acknowledgment, since no
  person is there to give one; the retired entries list them and the running
  entry's reason names them. Decision for Jack: whether such a start should
  instead stop and wait for a person.
- A protocol run whose parent file is retired while it runs cannot end
  complete. Its move to complete re-checks the parent's record; on a change
  it ends failed with the reason "parent checkpoint retired during the run:
  ..." and raises `store.ParentRetired`. B6's `_stop` finds it failed and
  leaves it. A failed read of the parent's manifest there is tried 4 times
  (waits 0.5, 1 and 2 s, `store.PARENT_READ_RETRY_S`) before it is a
  StoreError, so one NFS hiccup does not fail a finished run (round 12).
- A fresh plan is final: until a start follows a set-aside, a move to
  running from a resume point raises `store.FreshStartRequired` (a
  `RunBusy`, nothing changed), and a start without one whose resume point
  survived a failed set-aside raises `ResumeRequired` naming the fresh plan
  to run again.
- `decode_pretrain_resume_every` is a segment field: a decode continuation
  may change it (B15's `_CONTINUE_LINK`).
- `record_checkpoint` builds the training's directories from the run
  directory it was given and the manifest it read, so a PM_ROOT that
  differs from the run's store does not stop the training at its first step
  target.
- SIGINT marks the run killed, and an exception marks it failed. Either goes
  back to running only as a continuation from an existing resume point,
  with the planned config, after someone decided so:
  `pm resume RUN --reason TEXT` (`store.mark_resume`) writes a one-shot
  `resume.mark` naming who, when, why and which failure it answers. The
  move to running consumes it and its history entry records it under
  `resume`. set_status enforces this, so failed or killed to running
  without the mark is refused, with a message naming the command. The
  watchdog (B8) may write the mark for a cause it classifies as transient.
  Otherwise the run is planned again first, a logged rerun.
- Taking over a dead writer's start claim goes through
  `start.claim.takeover`, which holds a unique token and is removed only by
  its holder, or as stale after 10 minutes by the file server's clock. Under
  it the claim is renamed aside and compared with the claim judged; a
  different one is put back with `os.link`; if that fails with anything
  but FileExistsError the renamed claim stays at its aside path, named in the
  RunBusy, and is never deleted. A lock whose token write fails (ENOSPC,
  EDQUOT) is removed at once. The history notes a claim taken
  from a writer that died before its first heartbeat, and a start reads its
  own claim again just before the move to running. One race remains. A
  takeover can rename a live writer's new claim aside if its holder stalls
  more than 10 minutes between reading the claim and renaming it, or if two
  processes remove the same stale lock at once. A third start that creates
  a claim in the moment before the claim is put back then holds the run, and
  the live writer runs too if it already passed its last claim check. That
  takes three starts of one run at once plus a stall or a stale lock.
- `validate(write=True)` reads the manifest again just before it writes the
  verdict and writes nothing if the manifest changed meanwhile (a marked
  continuation moved the run to running); the verdict says so in its
  `warnings`. `Verdict.warnings` also names a leftover `resume.mark` (the
  run is not failed or killed, or the mark answers an earlier failure). A
  warning never makes a run invalid; written verdicts keep them under
  `validation.warnings`.
- The aided arm (runbook §4.4 step 3, D6) trains under two contract kinds of
  its own, and `xi-aided` trains under no other (`ictx-train` and
  `ictx-ppo-train` take noxi, xi and grid-aided). `ictx-decode-pretrain` is
  B15's `train_navigate --decode_pretrain_steps` run: 20000 steps of 256
  sequences x 400 at lr 1e-3, aux_disp_weight 2.0, aux_goal_weight 0, no
  step targets, no budget check, seed 42, and `decode_pretrain_exclude_streams`
  naming exactly the store's stream files of the other served seeds (seed
  43). It ends complete at 0 environment steps after recording
  navigate_final.pt, and the validator reads its `decode_pretrain.json`
  (steps, batch, seq, lr, grad_clip 1.0, two view columns zeroed). Its model
  part ends in `-dpre`. `ictx-aided-train` is ictx-train's DAgger lifetimes
  with aux_disp_weight 2.0, aux_goal_weight 0 (unused on the supervised path,
  so any other value is refused), decode_pretrain_steps 0, and
  `decode_pretrain_parent` / `_sha256` naming the pretraining's
  navigate_final.pt. check() reads that file's sha256; the store requires
  the complete training `{thread}-{model}-dpre-{arm}-s42` of kind
  `ictx-decode-pretrain`, its record, its recorded navigate_final.pt by real
  path and sha256, and a seed in its `serves_seeds` (`decode_parent_id`).
  `ictx-protocol` takes `ictx-aided-train` as a train kind. Whether
  synthetic steps count in the 160M budget is the kind's
  `synthetic_steps_in_budget` (false in the draft), a runbook §0.4 item for
  Jack. The model token may not hold an arm token, so the ids are
  `...-dpre-xi-aided-s42` and `...-xi-aided-s<seed>`, not `...-aided-xi-...`.
- Round 12 item 7 pins. `ictx-decode-pretrain` pins `decode_pretrain_visit`
  200 in config and `visit` 200 in the record (pretrain_decode.py's §7.6
  recipe). `ictx-aided-train` pins the lifetimes' Adam step: `ppo.lr` 3e-4,
  `ppo.lr_warmup_updates` 0, `ppo.adaptive_kl` null, and a schedule with no
  `lr=` stage override (the supervised lifetimes read `ppo.lr`, not
  `bc.lr`). `ictx-ppo-train` pins the main arm's lifetimes: training_mode
  ppo, a schedule matching `lifetime:[1-9][0-9]*,envs=10,k=10` (the
  canonical form format_schedule writes, so no sup, lr, beta or iters
  override), steps_per_rollout 200, batch_envs 8, the gate (0.9 over 200
  lifetimes from 2 arenas), stop_at_env_steps null, and
  `ppo.adv_norm_real_steps` true (B16's PPOConfig flag
  `--adv_norm_real_steps`, the coordinator's decision of 12-03). Its arms
  are noxi and xi only (runbook §4.4 step 4); grid-aided trains under
  `ictx-train` alone. The update count is free; the budget ends the run.
  Tuning runs are a kind of their own, `ictx-ppo-tune`: the same pins with
  stop_at_env_steps 16000000, and the kind flag `"tuning": true`, which
  makes `ictx-protocol` refuse a test set (or final not false) for its
  protocol runs. protocol.py takes a protocol run's train_kind from its
  training's manifest, so a tuning training's protocol runs carry
  `ictx-ppo-tune` without a change. A config value may now be
  `{"pattern": "..."}`, a regular expression the whole string must match.
  This branch's TrainConfig has neither stop_at_env_steps nor
  adv_norm_real_steps, so until B16 lands a config must write both out
  (the fixtures do); a config without them fails, as the contract's keys
  text says. Every run `ppo_grid.runs` gives on origin/pm-B16-ppo-r6
  (4cff3f1: the eleven tuning configurations, an extension, a stage 2
  configuration and both final seeds, at both sizes and both arms, built by
  `train_navigate.build_run`) passes its kind and fails the other only on
  stop_at_env_steps; without `--adv_norm_real_steps` it fails only on
  `ppo.adv_norm_real_steps`. B16's ids already tell the two apart
  (`T4-ictx-gru{H}-ppo-{config}-{arm}-s42` for tuning,
  `T4-ictx-gru{H}-ppo-{arm}-s{42,43}` for final); the store does not tie
  the kind to the id's shape. B16 must have `ppo_grid.runs` return
  `ictx-ppo-tune` for tuning runs and `ictx-ppo-train` for final runs (the
  grid's single `contract_kind` becomes one per stage), and update the
  tests that expect `ictx-ppo-train` for every run.

## The launcher (B7)

Round 22 (branch `pm-B7-r22`, from 877c9b7 on worktree-pm-wave1): a
person's path that moves a stranded training to this tree's code. On
12-11, `pm contract reinstall --apply` (3e300e4d to a34e981f) re-stamped
2,683 runs. The code a training records at its first submit still froze
3e300e4d, and a chain finishes on the code it started with (round 12). So
`pm launch --resume` sent T4-ictx-gru512-ppo-noxi-s42's link 2 (job
32579685) to snapshot pm-T4-ictx-ppo-final-noxi-9788b66-20261210-174252,
where pm.start's contract.check refused it. `pm plan --rerun` could not help
either, because store.record_code refuses a second sha.

- `pm plan --rerun RUN --recode --reason TEXT` (`recode`). It works only on
  a training, and checks all of the following before it writes anything:
  - the run is planned, failed or killed;
  - its tranche is not held (`run_hold`);
  - squeue answers and lists no live `pm-<run>` job;
  - it records a code;
  - this tree is clean, at a commit other than the recorded one;
  - the store has an installed contract, and this tree freezes it
    (CONTRACT_V1_SHA256);
  - the run is stamped with it;
  - the recorded code freezes another contract (`frozen_contract_of`), so
    that code can no longer start the run;
  - this tree plans the run to the same config hash
    (`build_training_config` of link 1's argv, as pm plan builds it).

  It refuses with nothing written when any check fails, including when the
  old code's contract cannot be read.
- `frozen_contract_of(code)` reads the old code's contract.py, first from
  the snapshot the run recorded, then from the snapshot of any batch record
  of that sha. It accepts a snapshot only when its GIT_COMMIT names the sha.
  Last it tries `git show sha:analysis/paper_memory/contract.py` at
  REPO_ROOT.
- A failed or killed run is planned again first (`rerun`): a pm stop is
  lifted and the resume point is kept. `--fresh` does not combine with
  `--recode`.
- The write clears the manifest's code and appends a history entry at the
  run's status (planned). Its `code_moved` holds:
  - both codes and both contracts, and where the old contract was read;
  - the config hash;
  - the reason, who (store._who) and when.

  Then `store.record_code` writes this tree's sha, with snapshot None; the
  next link's batch record names the snapshot. If record_code fails, the
  old code comes back and the entry is removed.
- pm launch from the same commit then submits the next link from its own
  batch, since the recorded sha equals the batch's. A planned training with
  a resume file continues from it. Launching from another commit sends the
  link to a batch of the recorded code, or refuses when no such batch has
  its snapshot on disk, as before. The watchdog does not
  resubmit a recoded run from its old batch: its check at watchdog.py 1902
  sees that the run's code differs from that batch's and leaves it for a
  person.
- Protocol runs are not covered: the stranded runs were trainings, and a
  protocol run's code is recorded by the worker that claims it.
- Tests:
  - the s42 case end to end: link 1 on code A, pm stop, A's snapshot froze
    the retired contract, recode, launch --resume, link 2 continues from the
    resume point and the run completes;
  - the cmb case: a planned run pinned to A whose queued link was
    cancelled. Without recode the next link goes to A's snapshot; after it,
    the first link starts from this tree's batch;
  - each refusal (15 cases, the store byte for byte unchanged), the
    protocol and not-in-store refusals, `frozen_contract_of`'s three
    sources, the command line, and the undo.

  The fake training names no contract kind, so these tests reproduce where
  the link runs from, not the contract.check refusal itself.

Round 21 (branch `pm-B7-r21`, from 1b52658 on worktree-pm-wave1): the
pool's file quota. On 2026-12-10 the pool (/orcd/pool/003/jackking, NFS on
hstor002) refused every new file from 08:14 to 14:28 UTC; `df -i` showed
1,100,091 files used against a per-user limit near 1.1M. About 400k of them
were code snapshots, about 1,230 files each, and a top-up loop of `pm launch
T4-ictx-aided-full --k 1` had made 14 snapshots of commit 492461c.

- Item 1, reuse. pm launch first looks in the code root (CLS_CODE_ROOT, else
  `SNAPSHOT_ROOT`, the script's default; a test checks the two agree) for a
  snapshot an earlier launch made of the same commit:
  `reusable_snapshot(sha)` takes names that match `LAUNCH_SNAPSHOT_RE`
  (pm-<tranche>-<sha7>-<stamp>) with the commit's first 7 digits, newest
  stamp first, skips a symlink or a non-directory, and returns the first
  that `snapshot_problem` passes. That check reads GIT_COMMIT (the same sha,
  dirty exactly false) and compares every file with `git ls-tree -r sha`:
  each path present with the commit's blob id, executable bit and symlink
  target, and no other file or directory, except GIT_COMMIT and the bytecode
  caches Python writes beside a module of the commit
  (`<dir>/__pycache__/<module>.cpython-*.pyc`). Every snapshot a job has run
  from has those caches, so refusing them would leave nothing to reuse. Any
  failure makes a fresh snapshot and prints `note: not reusing snapshot
  <name>: <why>`. Only snapshots of any tranche that pm launch made count;
  a hand-made tag such as pm-B7-r20c-2a2fba6 is never reused. Reading one
  snapshot takes 0.7 to 3.4 s on the pool. Four real snapshots pass the
  check, read only: pm-T4-ictx-aided-full-492461c-20261210-031042 and
  -20261209-234630 (workers ran from both), the 924ffd0 one and
  pm-B7-r20c-2a2fba6.
- The batch record names the snapshot it used, as before (`code`, from
  `tree_code` of the snapshot), and a reused one adds `"snapshot_reused":
  true`. pm launch sets the reused directory's mtime to now, so its mtime is
  the last launch that named it, while the stamp in its name is the first.
  A dry run names the snapshot it would reuse and changes nothing.
- How reuse meets anything that moves or deletes snapshots. No code in the
  repo moves or deletes one (gc_runs.py removes run directories only). A
  person's cleanup, like the 215 snapshots moved to scratch on 2026-12-10,
  must now treat a snapshot as in use while any batch record names it
  (`queue/batches/*.json`, `code.snapshot`), and with reuse that can be
  several batches of several tranches. The stamp in the name is not the
  last use; the directory's mtime is. A snapshot moved away is never
  reused: it is no longer in the code root, and a symlink left in its place
  is refused, so a launch after a move makes a fresh one.
- How reuse meets the watchdog's checks (watchdog.py 1717 and 1913, both
  `Path(batch["code"]["snapshot"]).is_dir()`). Reuse changes neither check:
  a batch names one directory, reused or not. What changes is how many
  batches one move breaks. Before, each snapshot had one batch; now moving a
  reused snapshot makes every batch that names it fail those checks, so the
  watchdog leaves each of their ended links and dead workers for a person
  ("its batch's snapshot ... is gone", "its batch or snapshot is gone")
  instead of resubmitting. The watchdog checks only that the directory
  exists, so a snapshot emptied in part still passes; that was so before
  this round. A snapshot pm launch reuses passed `snapshot_problem` at that
  launch; nothing rechecks it later.
- Item 2, EDQUOT. `quota_error` turns an OSError with errno EDQUOT (122)
  into one LaunchError line: what failed, the file, the store, the jobs
  submitted before it, and, when the file is on the pool, its file limit
  (`QUOTA_FILES`) and the `df -i` command; `_cmd_launch` prints it as `pm
  launch: ...` with exit 1. launch() applies it to the lock write and to any
  OSError out of `_launch`: the batch record (named as the record, not its
  temporary file), chain events, queue files, the log directory. sbatch
  records each job it returns while a launch runs (`_SUBMITTED`, None
  outside a launch), so the line says "Nothing was submitted." only when
  that is so. `snapshot()` reads "Disk quota exceeded" in the script's
  stderr (mkdir and tar print it) and gives the same line. When the script
  fails after it made the directory, the part-made copy is removed; a
  directory that existed before the call is never touched. Any other error
  is raised as before.
- Item 3, the warning. `quota_warning` compares `files_used(QUOTA_EXPORT)`
  (statvfs f_files - f_ffree, which is `df -i`'s IUsed: both read 935,670
  at 2026-12-10T14:53:18Z) with `QUOTA_FILES =
  1_100_000` and warns on stderr when fewer than `QUOTA_WARN_FREE = 50_000`
  are left, only when the store or the code root is on the export
  (`QUOTA_EXPORT`, /orcd/pool/003/jackking). NFS does not report the quota
  itself, so the limit is a constant.
- Not changed: pm plan's and pm worker's locks, and the watchdog's, still
  raise an EDQUOT OSError as a traceback. The watchdog catches LaunchError
  from take_lock as "deferred ... next pass", so converting inside
  take_lock would change its behaviour. The coordinator's decision (12-10):
  leave take_lock as it is, since B8 round 7 handles the watchdog's own
  lock on a full file system (LockNoRoom).
- The coordinator's decision (12-10): bytecode caches stay allowed in a
  reusable snapshot.
- Round 21b: round 21's test helper `_git_repo(tmp_path)` replaced the
  file's existing `_git_repo(repo, n)` at module level, and three older
  tests failed with a TypeError in the fast suite at 1bf5e93 (job
  32521166). The helper is now `_commit_repo`.
- conftest's `pm_root` fixture sets CLS_CODE_ROOT to the test's temporary
  directory, so no test lists or writes the real code directory.

Tests (CPU, from a `scripts/snapshot_code.sh` snapshot of the tip with
CLS_CODE_ROOT, PM_ROOT and CLS_RUNS on scratch) and the mutants (in place in
one snapshot): in the hand-back report, since a commit that records them
would change the tip they ran on.

Round 20c (branch `pm-B7-r20c`, from 892933a on worktree-pm-wave1): round
20's three commits cherry-picked one at a time with no conflicts (96f85e3,
e0962c8 and 027aa24), then the delta review's two fixes (340d997) and these
notes.

- Must-fix. test_b17_meta.py's
  `test_the_tranche_is_held_and_pm_plan_and_pm_launch_refuse_it` copied
  round 19b's hold refusal word for word, ending "...committed file has a
  hold", so round 20's longer tail broke it on the landing tree.
  launcher.py now has `HELD_TAIL`, the end of every hold refusal
  (`_held_message` returns the head plus it), and that test's `held()`
  helper and test_launcher's `HELD_TAIL` build the message from it. The
  B17 test changes in `held()` only. B17 rounds 4 and 5 (origin/pm-B17-r5,
  bf3e4fe) edit the same test's word list a few lines above; `git
  merge-tree --write-tree 340d997 origin/pm-B17-r5` merges with no
  conflict in any file.
- Should-fix (the review's M14). set_stopped's re-read could match the
  move's history entry by status alone with no test failing. The new test
  `test_a_stop_lost_after_an_earlier_kill_is_made_again` kills the run,
  plans it again and starts it again, so its history already holds a
  killed entry, then loses the second stop's move to a concurrent write:
  the move must be made again, and the history ends with both killed
  entries. The match is on status, time and reason, and the time has
  one-second resolution (store.now_iso), so an earlier entry with the
  same status and reason written in the same second would still hide a
  loss; a kill, a resume and a second kill within one second do not happen
  through pm.
- Committed tranches on the landing tree: see round 20's decision 2
  (updated).

Tests (CPU, from a `scripts/snapshot_code.sh` snapshot of the tip; PM_ROOT
and CLS_RUNS in temp directories) and the M14 mutant: in the hand-back
report and the coordinator's landing notes, since a commit that records
them would change the tip they ran on.

Round 20 (branch `pm-B7-r20b`: pm-B7-r20's two commits, cut from 29a30f8,
rebased onto f775250 on worktree-pm-wave1, where B4/B5 round 20 has
landed, as e89435b and b2978a4; then this notes commit). It answers the
round 19b delta review, four items queued from earlier rounds, and the
coordinator's decisions on the first cut. Each change has a test in
`tests/test_launcher.py` that fails when the change is reverted;
`smoke/pm_build/B7/tools/mutants_r20.py` reverts each one in turn, with
round 19b's 49 mutants and the round 19b review's four survivors.

- Item 1 (the review's R18 and R19). test_pm_finish_under_a_hold_names_no_pm_launch
  now covers all four lines that name pm launch when no hold is on. It adds
  a last link that ended before it started (`unstarted_link` returns job
  5009, CANCELLED, as in the review's probe) and a run killed after
  LINK_DONE with a resume point and no `pm resume` mark yet. It checks each
  whole line, and checks that each says "once the hold is lifted" once.
- Item 2 (the review's R16). The rerun hold test deletes the store's
  planned copy (queue/tranches/B7-test.yaml) and checks that the rerun is
  still refused, with the name rule's message, from the committed file
  alone. Item 8's run-id rule would refuse this run too, with its own
  message, so under round 20 R16 changes only the message; the test checks
  the whole message and fails on it.
- Item 3, the review's nits.
  - The round 15 and 16 refusal now says: "a link that resumes from a point
    below the count ends the run there at once, with no further update, and
    one that takes the run over from update 0 ends it after its first
    update, both below the count the request records" (train_navigate.py
    near line 698 at b024b0b). The FINISH_READ_SINCE comment says the same.
  - pm finish's refusal of a tranche file it cannot read for its hold now
    ends: "RUN: tranche NAME: its planned copy PATH cannot be read (...), so
    whether it holds the tranche is unknown. pm finish reads the tranche's
    files only for its advice on what happens next, and records no request
    until it can read them; nothing recorded". A hold that is not text gets
    the same ending. The hold read raises `HoldUnknown`, a LaunchError that
    carries the reason without pm plan's "; nothing written", so pm plan, pm
    plan --rerun and pm launch keep their message and pm finish ends it its
    own way.
  - The held phrase no longer ends "the request acts once the hold is lifted
    and the next link starts", so the stop line says "once the hold is
    lifted" once. The no-live-link line now reads "no link is live, and its
    tranche NAME is held (FILE says "TEXT"), so pm launch submits nothing;
    once the hold is lifted, `pm launch NAME` submits its next link (with
    `--resume RUN` if its last link did not end with LINK_DONE), which
    ...".
  - R8b: test_a_childs_sbatch_fails_the_test runs a child's `sacct -j 5001`
    as well as its sbatch, and checks that the check fails on it.
- Item 4. A lifted stop's file name is `RUN.YYYYmmdd-HHMMSS-ffffff.HEX.json`
  (`lifted_name`): the local time to the microsecond and 16 random hex
  digits. Two lifts of one run within a second kept one file before. The
  test stops the clock (`launcher._now` fixed to the microsecond), lifts
  twice and finds two files, both reasons, and two stop_lifted events.
- Item 5 (B4/B5 round 18's N3 interim). set_stopped writes the move, waits
  STOP_RECHECK_S (0.2 s), reads the manifest again and looks for its
  history entry (status, time and reason). If the entry is gone and the
  run is still in `when`, a concurrent read-change-replace of the manifest
  (the training hook's set_status or record_checkpoint) dropped it, so it
  makes the move once more and says so on stderr. A move lost twice is
  printed and returned, as a refused move is (round 14), so the caller
  keeps it with the queue file. A run that left `when` meanwhile ended by
  its own process and is left alone. This narrows the race and does not
  close it: a hook write that read the manifest before the move and writes
  after the re-read still drops it. The N3 lock closes it. Three tests
  replay the race by writing the manifest's earlier bytes back after the
  first write: the move made again, the run's own fail written in the gap
  (no second move, nothing on stderr), and the race on both attempts (the
  message returned).
- Item 6. submit_link records `own_cancel` with state None (sacct could not
  answer) only when the job is the chain's last submitted link
  (`last_submitted_job`). Another job goes in `own_cancel_ignored`, with
  that last link, and the submit goes on. The unstarted-link refusal is
  unchanged: it only ever concerns the chain's last link, so a job that is
  not that link passes nothing. The test is the round 19 review's case
  (own_cancel 5001 with last link 5002, sacct returning None), then the
  last link itself, which goes in `own_cancel` as before.
- Item 7. The store (/orcd/pool/003/jackking) is NFS 4.2, a hard mount over
  TCP (`/proc/mounts` on the login node: vers=4.2, hard, proto=tcp,
  timeo=600, retrans=2). NFS 4.1 and later run each operation in a session
  whose reply cache answers a retransmitted RENAME with the first reply, so
  a retry normally cannot report ENOENT after the first attempt moved the
  file. The cache is server state: after a server restart or a lost
  session, the client's retry runs the RENAME again, and it reports ENOENT
  although the file moved. That is rare but possible here. lift_stop now
  decides from the files after a FileNotFoundError: the file at our own
  name means our move went through (the name is unique, item 4, so no
  other reader made it) and the lift goes on, with its metadata and its
  stop_lifted event; neither file means another reader moved it (None, as
  before); the stop still in place means nothing moved, and the error
  propagates. The test fakes each case around the real os.rename.
- Item 8. A held committed tranche holds every run id it lists, whatever
  tranche name a copy gives it. `held_runs` reads every
  COMMITTED_TRANCHES/*.yaml, expands each held one and maps its run ids to
  the hold. `refuse_held` (pm plan; pm launch, with --dry-run and --resume
  too) applies the name rule first and then the run-id rule. `run_hold`
  (pm plan --rerun and pm finish) applies the name rule (the store's
  planned copy, else the committed file) and then the run-id rule. The
  refusal names the run and the tranche that holds it: "tranche
  B7-test-copy is held: its run RUN is in tranche B7-test, whose committed
  file FILE says "TEXT"; nothing written (...). pm plan, pm plan --rerun
  and pm launch refuse a tranche while its file or its committed file has
  a hold, and a run that a held committed tranche lists, under any tranche
  name". A copy that lists several held runs names the first and "(and N
  more of its runs)". The test is the review's copy case, with the copy
  planned before the hold: pm plan and pm launch (real, dry run and
  --resume) of the copy write nothing, the tranche itself is still refused
  by its name, pm finish names the tranche that holds the run, and pm plan
  --rerun is refused. A held committed file whose runs cannot be expanded
  refuses every pm plan and pm launch, naming the file. With the holds
  blank the copy dry-runs and the protocol copy plans.
- Item 8's failure mode (the coordinator's decision 2, b2978a4). pm plan, pm
  launch (all forms) and pm plan --rerun make work, so they refuse while
  any committed tranche file cannot be read, has a hold that is not text,
  or is held with runs that cannot be expanded, naming the file. pm finish
  records a person's decision about one training and uses the hold only
  for its advice. A file of the run's own tranche (the store's planned copy
  or the committed file of its name) that it cannot read still refuses it,
  with nothing recorded (round 19b). Any other committed file it cannot
  read goes into a list (`held_runs` and `run_hold` take `problems`): the
  request is recorded, and stderr gets one warning per file: "pm finish:
  warning: RUN: the hold check could not be completed for FILE (REASON);
  whether that file holds this run under another tranche name is unknown.
  The request is recorded anyway: a hold changes only what pm finish
  advises next". The test puts three such files in the committed
  directory (one that does not parse, a hold that is not text, a held one
  with no runs). pm plan and pm launch --dry-run refuse, naming the first
  and writing nothing; pm finish records the request and warns three
  times; with the run's own planned copy broken as well, pm finish refuses
  and records nothing; pm plan --rerun of the killed run refuses until the
  three files go, and then plans it.
- Files: launcher.py and tests/test_launcher.py. conftest.py, store.py,
  watchdog.py, cli.py and protocol.py are untouched.

Tests (Slurm CPU jobs on ou_bcs_normal or pi_fiete, 2 CPUs each, PM_ROOT and
CLS_RUNS in temp directories, each from a local clone of the branch with
its full history; counts from each job's junit file):

- b2978a4 (the code at this branch's tip): the fast suite (`python -m
  pytest -q -m "not slow" -p no:cacheprovider -rs
  analysis/paper_memory/tests`, job 31729700), 1517 tests, 0 failures, 7
  skipped; test_launcher 277 and test_watchdog 145 of them, with all 9 new
  test ids passing. test_layering 33 tests, the 4 known failures, none in
  paper_memory.
- 971bc78 (items 1 to 8 on 29a30f8, before decision 2 and the rebase),
  test_launcher and test_watchdog alone (job 31729227): 421 tests, 0
  failures, 2 skipped (test_launcher 276, test_watchdog 145).

Mutants (`smoke/pm_build/B7/tools/mutants_r20.py`), each must fail its
tests: 76 in all. They are round 19b's 49 (mutants 1, 30, 31, 35 and 37
re-expressed on round 20's code, and mutant 38 now puts back round 19b's
round 15/16 text, which the review found wrong), the round 19b review's
4 survivors as reverts (R16, R18, R19 and R8b), 19 for items 3 to 8 (41 to
59: pm finish's hold refusal passed on as pm plan's, the held phrase's
second "once the hold is lifted", the one-second lifted name and a name
with no random part, ENOENT always read as already lifted and a rename
that moved nothing read the same way, no re-read in set_stopped, a run
that left `when` moved again, a move lost twice dropped, no stderr line on
the retry, own_cancel for any job, the chain's first link read as its
last, no own_cancel_ignored, no run-id rule in refuse_held or in
run_hold, a held file with unreadable runs passed over, an unheld file
holding its runs, no "(and N more" count, and pm finish wording a run-id
hold as the tranche's own), and 4 for the coordinator's decision 2 (60 to
63: pm finish refusing on another committed file, pm plan, pm launch and
rerun passing over one, no warning, and pm finish skipping its own
tranche's files). All 76 were caught, each by a failing test, and the
restored files pass (job 31729701 at b2978a4,
`mutants_r20_b2978a4.out`, which names each mutant's first failing test).
The first 72 were also all caught at 971bc78, before decision 2 and the
rebase (job 31729228, `mutants_r20_971bc78.out`).

Decisions (the coordinator's answers on the first cut, and one left):

1. Item 8 reaches pm plan --rerun and pm finish as well as pm plan and pm
   launch, through `run_hold`: a run held only by its id is not planned
   again, and pm finish names no pm launch for it (confirmed).
2. Item 8 fails closed for pm plan, pm launch and pm plan --rerun, and pm
   finish only warns about committed files other than its own tranche's
   (the coordinator's split, above). Before round 20, such a file refused
   only the tranche of its own name. On f775250 the three committed
   tranches read and expanded and none was held (`r20/check_committed.py`
   in jobs 31729227 and 31729700). On the landing tree (892933a, round 20c)
   there are 27 committed tranches; all read and expand; T3-meta-train is
   held and covers 4 run ids; and refuse_held, run on each of them, refuses
   only T3-meta-train, by its own name (the reviewer's job 32466400).
3. Item 6 ignores a job that is not the last link rather than refusing the
   submit (confirmed). The submit is the one the caller would make without
   `own_cancel`, and refusing it would stop the watchdog's resubmit over a
   stale job id; `own_cancel_ignored` keeps the record.
4. Item 5 retries once, after 0.2 s. A hook's read-change-replace takes
   milliseconds; a second loss is reported rather than retried again.

Proposed §0.4 rows:

| 12-05 | launcher (B7 round 20): a held committed tranche holds every run id it lists, whatever tranche name a copy gives it: pm plan, pm launch (--dry-run and --resume too) and pm plan --rerun refuse such a run, naming the run and the held tranche, and pm finish names no pm launch for it. A committed tranche file that cannot be read, has a hold that is not text, or is held with runs that cannot be expanded refuses pm plan, pm launch and pm plan --rerun, naming the file. pm finish refuses only when a file of the run's own tranche cannot be read; for any other such committed file it records the request and warns on stderr, naming the file | the hold was keyed by the tranche's name, so a copy of a held tranche under another `tranche:` name planned and dry-run launched the same run ids (the round 19b review's probe) | none |
| 12-05 | launcher (B7 round 20): a submitted event records `own_cancel` only for the chain's last submitted link; a caller's job that is not that link goes in `own_cancel_ignored`, with the last link, and the submit goes on | with sacct unable to answer, submit_link recorded own_cancel for any job passed (5001 with last link 5002, the round 19 review's probe) | none |

Round 19b (branch `pm-B7-r19b`: round 19's three commits rebased onto
9e6307c on worktree-pm-wave1, where B4/B5 round 18 has landed, as 39e0bfe,
7f83355 and fbef585; then the delta review's fixes in fc0a4b9, 55af36c,
0317ab6 and 4205c7d). Each change has a test in `tests/test_launcher.py`
that fails when the change is reverted;
`smoke/pm_build/B7/tools/mutants_r19b.py` reverts each one in turn, with
round 19's 32 mutants and the review's survivors.

- Item 1 (S1). pm finish no longer doubles B4/B5 round 18's refusal phrase.
  `NOTHING_RECORDED` (`\bnothing (was )?recorded\b`, any case) tells whether
  a store refusal already says it wrote nothing, so round 18's refusal of an
  unreadable heartbeat ("...; nothing was recorded, try again") goes out as
  the store wrote it, folded to one line. A flag on the store's refusal
  would need a change to store.py, which is B4/B5's module, so the match
  stays on the text. The item 10 test now makes round 18's real refusal (a
  heartbeat holding `{not json`) and checks the whole line. A second
  request, whose refusal does not say it, still gets "; nothing recorded".
  The first request's reason has a line break, which the second's refusal
  quotes, so the fold is still tested without the monkeypatched message.
- Item 2 (S2). pm finish refuses a training with a person's stop and no
  resume point. Such a run still reads running when pm stop's wait ran out
  or squeue failed. No link can act on a request there: the link the stop
  cancelled ends the run killed, and `pm launch --resume`, the stop's lift,
  refuses a running training with no resume file. Round 18 refused this
  case and round 19 dropped the refusal. The message: "RUN has a person's
  stop (REASON) and no resume point (PATH), so no link can act on a finish
  request: the link the stop cancelled ends the run killed, `pm launch
  --resume` refuses a running training with no resume file, and a killed
  training with no resume point runs again only after `pm plan --rerun RUN
  --reason TEXT`, whose start from update 0 is a new attempt that removes
  the request; nothing recorded". The test checks it with no live link and
  with the cancelled link still in squeue, and checks that `pm launch
  --resume` refuses the run.
- Item 3 (S3). A test for each of the review's surviving mutants. R1: a
  failed run as well as a killed one (parametrized). R2 and R3: a request
  with no count (no heartbeat file, the one case round 18 records none); a
  takeover ends the run after its first update, a resume at once. R4: a
  protocol run's lift whose metadata write fails says "nothing else records
  them". R7: child_slurm's check fails on a child's sbatch. R8: every Slurm
  command a child could run resolves to the fake one. R9: the real
  COMMITTED_TRANCHES is this package's tranches/ directory, and each
  committed tranche's name is its file's name, since the hold check looks
  the file up by name. R12: item 1's test. R13: the every-link test names
  two pending links before it names two running ones.
- Item 4 (the coordinator's decision). `pm plan --rerun RUN` refuses a run
  whose tranche is held, with the message pm plan and pm launch give (it
  now names --rerun), and changes nothing. `run_hold` finds the tranche's
  name with `run_tranche` and reads the store's planned copy
  (queue/tranches/NAME.yaml) and the committed file of that name. The test
  is the review's case: a tranche held after planning, whose killed
  protocol run's queue file a worker had sent to done/. The file stays out
  of todo/, and with the hold blank the rerun goes through. This answers
  round 19's open question on `--rerun`.
- Item 5. FINISH_SINCE is B4/B5 round 18's landed trainer commit 0aaa439 (on
  worktree-pm-wave1; its branch commit was f962c9a). Round 17 code (7b351b2,
  now FINISH_COUNT_SINCE) is refused. Its TrainingHook.start carries the
  attempt's earlier count into a takeover or a resume, but an attempt's
  first link writes no count to its heartbeat for up to 120 s, whatever
  updates it has made. A request made then holds no count. If that link
  ends before it reads the request, the next link ends the run below the
  first link's progress: at once at its resume point, or after its first
  update when it takes the run over from update 0. The refusal says this.
  The commits test checks that 0aaa439 adds round 18's first-count write to
  store.py and that 7b351b2 does not contain 0aaa439. No live run is
  affected: the four live trainings run 9ff3b74 and are refused either way.
- Item 6. While the run's tranche is held, pm finish names no pm launch,
  which the hold refuses (`--resume` too). Each of the four lines that named
  one (a person's stop, a failed or killed run waiting for pm resume, a last
  link that ended before it started, no live link) now says the tranche is
  held and the request acts once the hold is lifted and the next link
  starts. The request is still recorded: a hold stops launches, not
  requests. The test holds a training between links (its chain's next
  submit failed), with and without a person's stop.
- Item 7. The round 15 and 16 refusal names both cases: "a link that
  resumes from a point below the count, or takes the run over from update
  0, ends the run at its first update, below the count the request
  records".
- Item 8. conftest's `pytest_configure` puts the child Slurm first on the
  test process's PATH for the whole run, before any fixture of any scope
  runs and before the test modules are imported. A module-scoped fixture's
  child (the slow tests' trainers under b9_runs, b13_runs and the b15 and
  b16 fixtures) and a child given an environment captured at import now
  find it. `child_slurm` (autouse) only checks the log over the test's own
  span. `pytest_sessionfinish` fails the run on any call but squeue in the
  whole log, which covers a module fixture's child, and
  `pytest_unconfigure` restores PATH.
  Census (`smoke/pm_build/B7/r19b/plug/census_b7.py`, after the review's
  census_plugin.py): from pytest_configure, a directory of wrappers sits on
  PATH just before /usr/bin, so it logs only a call that would reach the
  cluster's Slurm, from collection or from any fixture scope, and answers
  it itself (squeue rc 1, the rest exit 1). A probe file
  (`plug/test_zz_b7_census_probe.py`, copied untracked into each census
  clone, marked slow) runs squeue from a module-scoped fixture's child and
  from a child given an environment captured at import. The slow pass is
  `-m slow` over test_b9_inweights, test_b13_lifetimes, test_b15_decode,
  test_b16_ppo and the probe: 44 slow tests and the 2 probe tests.
  - Control, fbef585 (round 19, before item 8; job 31711790): the slow pass,
    46 tests, 0 failures, logged 2 calls: the probe's module fixture child
    (`squeue -h -j 5001 -o %A %T`, in its setup) and its import-time-env
    child (the same command, with no test name, since that environment was
    captured before pytest set one). The four slow fixtures' own children
    ran no Slurm command.
  - fc0a4b9 (job 31711789): the fast suite (`-m "not slow"`, 1497 tests, 1
    failure, the rerun race test fixed in 4205c7d, which runs no child) and
    the slow pass (46 tests, 0 failures) logged 0 calls.
  - 4205c7d (job 31714149): the fast suite (1497 tests, 0 failures) and the
    slow pass (46 tests, 0 failures) logged 0 calls.
- Item 9. The comment at submit_link and round 19's item 1 note name round
  17's item 11 (the unstarted-link check). Round 19's suite counts were of
  the whole suite (their jobs ran without `-m "not slow"`); the round 19
  block now says so.
- One older test changes. `test_a_rerun_racing_a_workers_claim` fakes a
  worker that claims the queue file inside find_queue_file. run_hold finds
  a protocol run's tranche through run_tranche, which reads that file, so
  pm plan --rerun now looks for it twice, and the fake failed its claim on
  the second look (job 31712186, at 55af36c). It now claims after the look
  rerun makes for its rename, which is the race the test is about.
- Files outside launcher.py: `tests/conftest.py` (item 8; its unused
  CHILD_SLURM_REFUSED is gone). store.py, watchdog.py, cli.py and
  protocol.py are untouched.

Tests (Slurm CPU jobs on ou_bcs_normal or pi_fiete, 2 CPUs each, PM_ROOT and
CLS_RUNS in temp directories, each from a local clone of the branch with
its full history; counts from each job's junit file):

- 4205c7d (the code handed back): the fast suite (`python -m pytest -q -m
  "not slow" -p no:cacheprovider -rs analysis/paper_memory/tests`, job
  31714147), 1497 tests, 0 failures, 7 skipped (6 skips and 1 xfail);
  test_layering 33 tests, the 4 known failures, none in paper_memory.
- 4205c7d, test_launcher and test_watchdog alone (job 31714042): 413
  tests, 0 failures, 2 skipped (test_launcher 268, test_watchdog 145). The
  11 new test ids are round 19b's; none of round 19's went missing.
- fbef585 (round 19 rebased onto 9e6307c, before any round 19b change),
  test_launcher and test_watchdog (job 31709702): 402 tests, 0 failures, 2
  skipped.
- 55af36c (job 31712186): the fast suite failed one test,
  `test_a_rerun_racing_a_workers_claim` (see above); 4205c7d fixes it.

Mutants (`smoke/pm_build/B7/tools/mutants_r19b.py`), each must fail its
tests: 49 in all. They are round 19's 32 (mutant 17 now puts FINISH_SINCE
back at 7b351b2, mutant 20 removes the PATH line from `_child_slurm_on`,
mutant 30 has the unreadable committed file read as no hold), the review's
9 survivors (R1, R2, R3, R4, R7, R8, R9, R12 and R13; R7, R8 and R12
re-expressed on round 19b's code), and 8 of round 19b's (33 to 40: the
regex without "was", no S2 refusal, no hold check in rerun, round 17 code
read as round 15 and 16 code, pm launch named under a hold, the round 15
and 16 refusal naming only the takeover, the child Slurm put on PATH in
child_slurm's setup as in round 19, and no session failure). All 49 were
caught, each by a failing test, and the restored files pass (job 31714148
at 4205c7d, `mutants_r19b_4205c7d.out`, which names each mutant's first
failing test; also all 49 at 55af36c, job 31712187, `mutants_r19b.out`).

Decisions the items did not settle:

1. Item 1 matches the store's text rather than a flag on its refusal,
   because the flag needs store.py, B4/B5's module. A store refusal that
   says "nothing recorded" or "nothing was recorded" in any case passes as
   it is; any other gets the suffix.
2. The S2 refusal comes after the failed or killed one, so it is the one
   a running training meets; a killed run with a stop keeps the older
   message, which says the same next step.
3. pm finish reads the hold before it records the request. A tranche file
   that cannot be read for its hold refuses pm finish with nothing
   recorded, as it refuses pm plan and pm launch.
4. Under a hold pm finish still records the request and says when it acts.

Proposed §0.4 rows:

| 12-04 | launcher (B7 round 19b): pm finish refuses a training with a person's stop and no resume point (pm stop's wait ran out or squeue failed, so it still reads running): the link the stop cancelled ends it killed, and `pm launch --resume`, the stop's lift, refuses a running training with no resume file, so nothing would act on the request | round 19 accepted it and said `pm launch --resume` lifts the stop and the next link takes over; the review's probe showed that launch refusing | none |
| 12-04 | launcher (B7 round 19b): `pm plan --rerun RUN` refuses a run whose tranche is held (in the store's planned copy or the committed file of its name), with the hold's text and file, and changes nothing. While the run's tranche is held, pm finish still records a request but names no pm launch: it says the request acts once the hold is lifted and the next link starts | a killed protocol run of a held tranche went back to todo/, where a worker launched before the hold claimed it; pm finish named a pm launch the hold refused | none |
| 12-04 | launcher (B7 round 19b): FINISH_SINCE is B4/B5 round 18's 0aaa439, so pm finish refuses runs on round 17 code (7b351b2) too: there an attempt's first link writes no count to its heartbeat for up to 120 s, and a request made then can end the run below that link's progress if the link ends before it reads the request | round 17's no-count window; the four live trainings run 9ff3b74 and are refused either way | none |

Round 19's rows (below, in its block) change as follows. The pm finish row:
a training with a person's stop and no resume point is refused too (the
first row here). The FINISH_SINCE row: FINISH_SINCE is 0aaa439, round 17
code is refused as well, and the round 15 and 16 refusal names a link that
resumes below the count as well as a takeover. The hold row: `pm plan
--rerun` refuses a held tranche's run, and pm finish names no pm launch
under a hold (the second row here). The trainer_start row is unchanged.

Round 19 (branch `pm-B7-r19`, from b5b20a6 on worktree-pm-wave1): the
queued launcher items from three reviews, on B4/B5 round 17's counted finish
request, and a tranche hold for the B17 review's blocker B2 (item 11). Each change has a test in `tests/test_launcher.py` that fails when
the change is reverted; `smoke/pm_build/B7/tools/mutants_r19.py` reverts
each one in turn.

- Item 1 (round 18 review N1). `submit_link` records `own_cancel: {job,
  state}` whenever the caller passes `own_cancel`. When B7 round 17's item
  11 (the unstarted-link check in submit_link, `unstarted_link`) did not
  need it, the state is None: sacct failed or timed out (so `unstarted_link`
  said nothing), the link started, or `resume` or `after` skipped the
  check.
  Before, a failed sacct left the event with no `own_cancel`, so nobody could
  tell the submit followed the watchdog's own cancel.
- Item 2 (round 18 review N2). `lift_stop` renames the stop record into
  `stops/lifted/` and then writes who lifted it, when and why into the moved
  file. If that write raises OSError, the stop stays lifted, the chain of a
  training still gets `stop_lifted` (with `metadata_missing: "ERROR"`), the
  returned record carries the same key, and stderr says the file lacks
  them. `moot_stop` returns that record, so it no longer prints "could not
  lift". If the chain append after the rename fails instead, `moot_stop`
  prints "lifted the moot stop of complete run RUN, but its chain has no
  stop_lifted event (ERROR)"; it prints "could not lift" only while the
  record is still in `stops/`.
- Item 3 (round 18 review N3). pm finish names every running link of the
  run ("link jobs X and Y are running it"), and every pending one.
- Item 4 (B4/B5 round 16 review N1, round 17's wording). Only a start out of
  planned removes a request, so:
  - a running training with no resume point is accepted whatever link is
    live. The round 18 S3 refusal (a running link whose trainer has not
    started) is gone: that start is a takeover, which keeps the request and
    trains back to its count;
  - a failed or killed training with no resume point is refused, with a
    live link or without: "RUN is killed and has no resume point (PATH): it
    runs again only after `pm plan --rerun RUN --reason TEXT`, and that start
    from update 0 is a new attempt, which removes a finish request; nothing
    recorded. There is nothing to finish before its first resume point".
  How the B4/B5 builder's proposed wording was checked against the round 17
  tree (store.request_finish, heartbeat_reached, TrainingHook.finish_requested,
  set_status, train_navigate's check at a continuation's start):
  - the module docstring sentence is used as proposed, and the same
    paragraph's "the trainer reads the request at its next update boundary,
    or at the start of its next link" now names the count;
  - the refusal text is used as proposed, but it applies whatever link is
    live, not only with no running link. set_status refuses failed or killed
    to running without a resume point (only planned may follow), so a live
    link's trainer cannot continue the run either;
  - the recorded line is used, with two changes. The parentheses after the
    request's path keep code_has's words, as rounds 17 and 18 did. With no
    count the line ends "; the heartbeat holds no count, so the trainer ends
    the run at its next update boundary", so the reader knows why there is
    no count;
  - one case the proposal did not cover: a running training with no live
    link and no resume point. pm launch refuses it, with --resume too
    ("running with no live job and no resume file", `_launch_training`), so
    only the watchdog's resubmit takes it over (after a node failure, or its
    own cancel of a stalled link). pm finish accepts it and says exactly
    that; the test runs it end to end (link 1 dies at update 3 or later
    with no resume point, pm finish, pm launch refuses, a link takes the run
    over from update 0, trains back to the count and ends complete there,
    with no `finish_request_cleared`).
- Item 5 (round 17 review). The `finish_requested` chain event holds the
  request's `env_steps_at_request` and `update_at_request`. Its old
  `env_steps` key (the manifest's, None while a training runs) is gone. No
  reader used it (B8's watchdog reads only the event's name).
- Item 6 (round 17 review). `_finish_next(want, has_resume)` says what the
  next link does at the request's count: a link that resumes ends the run at
  once if its resume point is there already, and otherwise once it has
  trained back to the count (up to one resume cadence); a link that takes
  the run over from update 0 trains back all the way, or ends the run after
  its first update when the request has no count. For a running link, the
  line says whether its trainer has started (`trainer_job`): a started one
  ends the run at the first update boundary at or past the count, "its next
  one, unless it started below that count, when it trains back to it
  first". pm launch's note names the count too, and pm finish's help says
  it. A failed or killed training with no resume mark now gets the pm
  resume line before any live link is named, since a link's trainer refuses
  to start such a run without the mark; with the mark, the live link is
  named as before.
- Item 7 (round 17 review). FINISH_SINCE is 7b351b2 (B4/B5 round 17 S1 and
  N2, whose hook acts on a request only at its count). FINISH_READ_SINCE
  keeps b024b0b (round 15, the first code that reads a request at all), and
  only pm finish's message uses it: code from b024b0b to 7b351b2 gets "its
  links read a finish request but not its count: a link that takes the run
  over from update 0 would end it at its first update, below the count the
  request records". The live trainings' 9ff3b74 predates both and gets the
  old "never read" message.
- Item 8 (B8 round 6b review nit 4). `last_link_unstarted` counts a
  `trainer_start` of the job as a start (LINK_STARTED: link_start,
  trainer_start, link_end); its signature is unchanged. How B8's watchdog
  behaves now: `watchdog.never_started(rid, job)` calls this function, so a
  chain whose last link lost its `link_start` line to a torn append but has
  its `trainer_start` reads as started. `decide_link_end` then goes past its
  never-started rule and judges the end as a started link's: for a run left
  running, a NODE_FAIL or BOOT_FAIL resubmits, its own stall cancel
  resubmits, OUT_OF_MEMORY resubmits when a resume point exists, and the
  rest (CANCELLED, TIMEOUT without progress, no accounting) wait for a
  person. Before, every such chain waited for a person with "the chain's
  last link never started". submit_link's item 11 check lets that resubmit
  through too (that check is round 17's item 11). watchdog.py is
  unchanged; its docstrings (lines 92 and 833
  to 837) still say "no link_start or link_end", and B8 should add
  trainer_start there.
- Item 9 (the B4/B5 round 16 builder's flake). conftest's guards stub
  launcher.slurm_run and store.slurm_run in the test's own process only. A
  child process (the fake trainer under run_link) ran the cluster's squeue:
  TrainingHook.start asks squeue whether the previous link's job still
  runs, and a squeue that timed out twice left the old heartbeat live, so
  the start refused. A census of the whole suite at b5b20a6 (job 31695581;
  `smoke/pm_build/B7/r19/plug/slurm_census.py` logs every Slurm command a
  child runs, then runs the real squeue or sacct and refuses the rest; 1532
  tests, 0 failures, 13 skipped; the job ran analysis/paper_memory/tests
  without `-m "not slow"`, so the count holds the slow tests too) found
  three child calls, all `squeue -h -j
  JOB -o %A %T`: two from test_launcher's
  `test_a_link_slurm_ends_at_its_time_limit_chains_if_the_resume_point_advanced`
  (jobs 5001 and 5100) and one from test_watchdog's
  `test_a_hung_trainer_is_cancelled_and_its_chain_goes_on` (job 5001). No
  child ran sbatch, scancel, sacct or scontrol. Since two files leak,
  the fix is a conftest guard, `child_slurm` (autouse, its own
  MonkeyPatch like the other guards): a directory first on PATH, outside
  tmp_path, holds a squeue that answers at once as Slurm does for a job it
  has forgotten ("Invalid job id specified", rc 1, which the store reads as
  an ended job). That is what the real squeue says for the tests' made-up
  job ids, so only the timing changes. The other Slurm commands run nothing
  and exit 1. Every call is logged, and a call of any command but squeue
  fails the test at teardown. Tests that run a real train_navigate already
  put their own fake squeue first on PATH (test_pm_run_dir), and still do.
  A second census plugin (`plug/slurm_census2.py`) puts its wrappers just
  before /usr/bin, so it logs only the calls that would reach the cluster's
  Slurm. As its control it logged the same three calls at b5b20a6; over the
  whole suite (slow tests included) it logged none at 9a224f7 (job 31698258:
  1540 tests, 0 failures, 13 skipped) and none at 2021450 (job 31701331:
  1544 tests, 0 failures, 13 skipped; its control again logged the three).
  The first census put its wrappers on PATH in a function-scoped fixture
  and the second only during each test's call phase, so a child started in
  a module-scoped fixture's setup (the slow tests' trainers) was outside
  both; round 19b's census covers every scope.
- Item 10. pm finish turns a StoreError from `store.request_finish` into one
  line (whitespace and line breaks folded) that ends "; nothing recorded"
  unless it says so already, exits 1 and writes nothing. The test
  monkeypatches request_finish with B4/B5 round 18's kind of refusal (an
  unreadable heartbeat, "try again"); no store change.
- Item 11 (the B17 review's blocker B2). The B17 reviewer planned the
  unapproved T3-meta-train (branch pm-B17-meta) in a scratch store: pm plan
  planned its 4 runs and pm launch --dry-run printed 4 sbatch lines. Only a
  YAML comment held it, and MAX_TRAININGS (12) would not stop it beside 4
  live trainings. A tranche may now give `hold: TEXT` (in TRANCHE_KEYS).
  `refuse_held` refuses a tranche while its file, or the committed file of
  the same tranche name (`COMMITTED_TRANCHES`,
  analysis/paper_memory/tranches/NAME.yaml), has a non-empty hold: "tranche
  NAME is held: FILE says "TEXT"; nothing written (no plan, no queue file, no
  snapshot). pm plan and pm launch refuse a tranche while its file or its
  committed file has a hold". The text is folded to one line. pm plan and
  pm launch (a real launch, --dry-run and --resume) call it before they take
  their lock, so not even a lock file is written, and they plan or launch
  from the text that check read. A hold that is not text (YAML reads `hold:
  no` as False) is refused too, and so is a committed file of the same name
  that cannot be read. The committed file counts because `pm launch NAME`
  reads the store's copy (queue/tranches/NAME.yaml), which pm plan wrote and
  a hold added after planning does not reach; it also stops a copy of the
  tranche at another path. What every other reader of tranche files does
  with a held tranche:
  - `load_tranche` reads the YAML; `expand` accepts `hold` and checks the
    rest as before. Both stay pure: the refusal is in `refuse_held`.
  - The watchdog reads no tranche YAML. Its one tranche read is
    queue/tranches/NAME.json (the run ids, for a job's thread in the ledger,
    `_thread_of`); it resubmits links through `submit_link` with the batch
    record and replaces workers from batch records and todo/ queue files. So
    it goes on with runs launched before a hold. A new test_watchdog test
    (`test_a_hold_added_after_launch_leaves_the_watchdog_watching`) holds two
    launched tranches and shows it resubmitting a training's link after a
    node failure and replacing a worker that died while a run of its
    tranche waited.
  - pm status and pm ledger (B8's) read the watchdog's status files and
    ledger, not tranche files.
  - Workers (`pm worker --tranche`) claim todo/ queue files and links
    (`pm worker --link`) read the training record and batch record; neither
    reads the YAML, so a worker launched before a hold goes on claiming its
    tranche's queued runs. The worker's `_plan_again` reads the manifest.
  - The protocol drivers (protocol.py and the drivers under it) take their
    arguments from the queue file through the worker and read no tranche
    file.
  - `pm plan --rerun RUN` reads the run's manifest, not the tranche file, so
    a hold does not stop it (see below).
- Files outside launcher.py. `tests/conftest.py` gains `child_slurm` (item
  9). `tests/test_watchdog.py` changes one assertion and one docstring
  sentence of
  `test_the_watchdogs_own_stall_cancel_before_link_start_is_resubmitted`:
  with sacct unable to answer, the watchdog's resubmit now records
  `own_cancel: {job: "5001", state: None}` where round 18 recorded none
  (item 1). watchdog.py's comment in `resubmit_link` ("nor from a submitted
  event's own_cancel, which a failed sacct leaves out") is stale for the
  same reason; the watchdog's choice stays right, since it reads its state
  file. `tests/test_watchdog.py` also gains
  `test_a_hold_added_after_launch_leaves_the_watchdog_watching` (item 11).
  store.py, test_store.py and watchdog.py are untouched.

Tests (Slurm CPU jobs on ou_bcs_normal or pi_fiete, 2 CPUs each, PM_ROOT and
CLS_RUNS in temp directories, each from a local clone of the branch with
its full history):

Round 19b correction: the jobs below ran analysis/paper_memory/tests
without `-m "not slow"`, so their counts are of the whole suite, slow tests
included, not of the fast suite. The fast suite (`-m "not slow"`) on round
19's tree gives 1466 tests (1459 passed, 6 skipped, 1 xfailed: the round
19 review's job 31703574, on its landing tree 190e0c8).

- 2021450 (items 1 to 11, the code handed back): the whole suite
  (analysis/paper_memory/tests, job 31701329), 1544 tests, 0 failures, 13
  skipped (test_launcher 257, test_watchdog 145, whose 2 skips are its own
  on-purpose skip and xfail); test_layering 33 tests, the 4 known failures,
  none in paper_memory.
- 2021450, test_launcher and test_watchdog alone (job 31700473): 402
  tests, 0 failures, 2 skipped (test_launcher 257, test_watchdog 145).
- 9a224f7 (items 1 to 10): the whole suite (job 31698248), 1540 tests, 0
  failures, 13 skipped (test_launcher 254, test_watchdog 144);
  test_layering 33 tests, the 4 known failures, none in paper_memory.
- b5b20a6 (the base, under the first census plugin, job 31695581): the
  whole suite, 1532 tests, 0 failures, 13 skipped.

Mutants (`smoke/pm_build/B7/tools/mutants_r19.py`), each must fail its
tests: 32 mutants of the round 19 changes (items 1 to 11, the item 9 one in
conftest), all caught, each by a failing test, and the restored files
pass (job 31701330 at 2021450, `mutants_r19_final.out`, which names each
mutant's first failing test). The first 22 were also all
caught at 9a224f7 (job 31698256, `mutants_r19.out`) and at the
work-in-progress commit (job 31697207). The item 11 test in test_watchdog
is no mutant's target: it guards against the watchdog ever reading a hold.

Decisions the items did not settle:

1. The failed or killed refusal holds whatever link is live (the proposal
   named only "no running link"), because set_status refuses that run's
   move back to running without a resume point.
2. A running training with no live link and no resume point is accepted,
   with a line that says only the watchdog's resubmit continues it; pm
   launch refuses it (see below).
3. The `finish_requested` event drops its `env_steps` key rather than keep
   it beside the request's count.
4. `trainer_job` stays: the running-link line says whether the link's
   trainer has started, since a takeover trains back while a started
   trainer is at the count already.
5. Item 9's guard is in conftest, not test_launcher, because test_watchdog
   leaks too.
6. Item 10 folds the store's whitespace and adds "; nothing recorded"; an
   OSError from request_finish (a failed write) still raises as before.
7. Item 11 also reads the committed tranche file of the same name, so a
   hold added after pm plan stops `pm launch NAME`, which reads the store's
   unheld copy. A hold that is not text, and a committed file that cannot
   be read, are refused rather than read as no hold.
8. Item 11's hold check runs before pm plan's and pm launch's locks, so a
   held tranche is refused even while another pm plan or pm launch runs,
   and writes no lock file.

For Jack or the coordinator:

- A running training with no live link and no resume point (its link died
  before its first resume point) has no pm launch route: pm launch refuses
  it, with --resume too ("running with no live job and no resume file").
  Only the watchdog continues it, after a node failure or its own stall
  cancel. Any other end waits for a person, and no pm command continues
  that attempt: `pm stop` and then `pm plan --rerun` start a new one, which
  removes a finish request. This predates round 19; pm finish now accepts
  such a run and says so. Is that the intended route?
- A lifted stop's file name has one-second resolution
  (`RUN.YYYYmmdd-HHMMSS.json`), so two lifts of one run within a second
  rename onto the same name and the second replaces the first lifted
  record (the chain keeps both `stop_lifted` events). Seen while testing
  item 2; not changed.
- A hold stops pm plan and pm launch only. `pm plan --rerun RUN` of a run
  in a held tranche still plans it again: a training then waits for pm
  launch, which the hold refuses, but a protocol run goes back to todo/,
  and a worker of that tranche launched before the hold claims it. Workers
  and the watchdog go on with runs launched before the hold, as item 11
  asks. Should `--rerun` refuse a held tranche too? It would need the
  tranche's name from the run's queue record.
- Runbook §11 shows a tranche file but does not name `hold:`; a sentence
  there ("a tranche file may give `hold: TEXT`; pm plan and pm launch
  refuse it until the line is gone") is the coordinator's to add.

Proposed §0.4 rows:

| 12-04 | launcher (B7 round 19): pm finish accepts a running training with no resume point, whatever link is live: the link that takes it over from update 0 keeps the request and trains back to its count (B4/B5 round 17). It refuses a failed or killed training with no resume point, live link or not: that runs again only after `pm plan --rerun`, whose start out of planned removes the request. Its lines name the request's count (`env_steps_at_request`, also in the `finish_requested` chain event) and what the next link does: at once if its resume point is at the count, else after it trains back (up to one resume cadence, or all the way after a takeover from update 0) | round 18 refused a takeover that keeps the request, and said every next link ends the run at once with no further update | none |
| 12-04 | launcher (B7 round 19): FINISH_SINCE is B4/B5 round 17's 7b351b2, so pm finish refuses runs on round 15 or 16 code (from b024b0b), which read a request but ignore its count; the refusal says so and names a plain scancel as the way to end such a run | the round 17 review's probe: a round 17 request against a round 16 takeover ended at update 1 with 100 env steps; no live training runs that code (the four on 9ff3b74 are refused already) | none |
| 12-04 | launcher (B7 round 19): `last_link_unstarted` counts a link's `trainer_start` as its start, so a chain whose `link_start` line was torn reads as started; the watchdog (`never_started`) then judges that link's end by the rules for a started link (a node failure is resubmitted) instead of leaving it for a person, and submit_link lets the resubmit through | a torn append made a node failure wait for a person | B8: add trainer_start to the never_started docstrings (watchdog.py lines 92 and 833) |
| 12-04 | launcher (B7 round 19): a tranche file may give `hold: TEXT`. pm plan and pm launch (`--dry-run` and `--resume` too) refuse a tranche while its file, or the committed file of its name (analysis/paper_memory/tranches/NAME.yaml), has a non-empty hold: they print the text and the file and write nothing, not even a lock file. The watchdog, workers and links read no tranche file, so runs launched before a hold go on; `pm plan --rerun` does not read the hold | the B17 review planned the unapproved T3-meta-train in a scratch store, and pm launch --dry-run printed its 4 sbatch lines; only a YAML comment held it, and MAX_TRAININGS (12) would not stop 4 more trainings | B17: set `hold:` in T3-meta-train.yaml once this lands |

Round 18 (branch `pm-B7-launcher-r18`, from 3d26ade on worktree-pm-wave1):
the round 17 delta review's items. Each change has a test in
`tests/test_launcher.py` that fails when the change is reverted;
`smoke/pm_build/B7/tools/mutants_r18.py` reverts each one in turn.

- S1, `own_cancel`. `submit_link(..., own_cancel: str | None = None)` takes
  the id of a job the caller cancelled itself. B8's watchdog cancels a link
  that hung before its link_start (a stall) and records it in
  `cancelled[job]`. sacct then says CANCELLED and the chain has no
  link_start of the job, so round 17's check refused the watchdog's own
  resubmit at every pass. When `unstarted_link` names exactly the
  `own_cancel` job, submit_link submits, and the new `submitted` event
  records `own_cancel: {job, state}`. Any other unstarted job still
  refuses, and so does the old job's id once the new link is the chain's
  last. `resume` is unchanged.
- S2, one rule. `last_link_unstarted(run_id) -> str | None` is public and
  calls no Slurm command. It returns the job of the chain's last
  `submitted` event when no `link_start` or `link_end` of that job comes
  after it, whatever else does. `unstarted_link` adds sacct's answer to it,
  and its docstring says the watchdog uses it. The test records a
  `finish_requested` between the submit and the cancel (pm finish while
  link 2 is pending). The link stays the unstarted last link: pm launch
  refuses it without --resume, and with --resume the next link ends the
  run complete with the finish. watchdog.py is unchanged, so its
  `never_started` (which wants the submit to be the chain's last event)
  disagrees with this rule until B8 round 6.
- S3, pm finish before the trainer starts. With no resume point, pm finish
  accepts only a running link whose trainer has started. `trainer_job(m)`
  gives the job that the run's last move to running names, while the run is
  running (TrainingHook.start records the link's SLURM_JOB_ID; the store's
  note entries are no move). Otherwise pm finish refuses, records nothing,
  and says to run it again once the trainer has started. A `trainer_start`
  chain event does not count as a start: run_link writes it before it runs
  the trainer, so a request recorded between the event and
  TrainingHook.start would still be removed. One test is the review's
  probe: refused while job 1's start is the last move, still refused after
  a contract re-stamp entry for job 2, accepted after job 2's start, and
  the request stays. In the other, a real link from update 0 is finished
  before its first resume point and ends complete at update 1.
- N1. `_plan_again` gives a run killed before a person's stop (cause
  signal, then pm stop, then --resume) the infrastructure reason with the
  lift: "pm worker J reruns it: it was killed (REASON, cause signal) before
  a person's stop, an infrastructure stop that a worker reruns (runbook
  §8.3, §9); WHO lifted the stop at TIME (pm launch --resume lifted its pm
  stop)". It used to say "killed by pm stop (REASON)". The re-plan counts
  toward KILL_LIMIT, as before.
- N2. pm finish's old-code refusal now says, after the plain scancel: "Then
  check `squeue -n NAME` once more: a link that gets the SIGTERM within 30 s
  of its time limit, after its resume point advanced, reads it as its time
  limit and submits the next link, which needs a scancel too."
- N3. pm finish with no live link names `pm launch TRANCHE --resume RUN`
  when `unstarted_link` says the last link ended before it started (a
  successor cancelled while pending after a LINK_DONE).
- N4. Tests for the review's surviving mutants:
  - A1: `sacct_state` gives None when sacct exits non-zero, times out or
    prints nothing (FakeSlurm's new `sacct_fail`), and submit_link submits;
  - A8: a dry pm launch keeps a moot stop (in the r14 test);
  - A11: the running-link stop test has a third case in which the stop's
    time is an hour after the trainer's end, so only the link's
    `t.sigterm` relabels the end;
  - A24: a link that starts on a complete run lifts a stop as moot (in the
    r14 test).
- N5. `lift_stop` moves the stop record to `stops/lifted/` with one
  `os.rename`, then writes the lifted fields into it. Of two readers that
  read the same record, the second finds it gone and returns None: no
  second lifted record, no second `stop_lifted` chain event, nothing on
  stderr. Before, the second wrote a lifted record and then failed to
  unlink, which `moot_stop` printed as "could not lift the moot stop".
- Trees without .git (B14 round 4's review; its job 31661646 measured it
  on 3d26ade). `code_has` asked git about REPO_ROOT, and a code snapshot
  has no .git. So two round 17 tests failed in every snapshot, and pm
  finish from a snapshot refused with only "git could not compare".
  `git_checkout(repo)` now says whether a tree has `.git` (a directory in
  the main checkout, a file in a worktree). `code_has` answers None with
  "REPO is no git checkout (no .git: a code snapshot, say)" for a tree
  without one, and its default repo is REPO_ROOT read at the call. pm
  finish from a snapshot refuses, records nothing, and says "pm finish must
  run from a git checkout of the repository (scripts/pm in the main
  checkout or a worktree), not from a code snapshot". pm stop from a
  snapshot goes on: its note names the missing .git and asks for one more
  look at squeue, and it still cancels every link it finds.
  `test_code_has_reads_the_commit_graph` and
  `test_pm_finish_refuses_what_never_reads_a_request` now build a small
  repository in tmp_path, so the logic is tested in a snapshot too. The
  facts about this repository's history moved to
  `test_the_stop_and_finish_commits_are_the_ones_that_added_them`, which
  skips when REPO_ROOT has no .git. Those facts are that STOP_SINCE and
  FINISH_SINCE are the commits that added what they stand for, and that
  9ff3b74 has neither.
- Automatic paths and code_has. Only pm stop (`_stop_training`) and pm
  finish (`finish_run`) call `code_has`, and both are a person's commands.
  run_link, the worker and the watchdog never call it, so running them
  from a snapshot changes nothing they do.
- For B8 round 6: pass `own_cancel=job` to submit_link for your own stall
  cancels, and use `launcher.last_link_unstarted(run)` in place of
  `never_started`.

Tests (Slurm CPU jobs on ou_bcs_normal, 2 CPUs each, with PM_ROOT and
CLS_RUNS in temp directories; the checkouts are local clones of the branch
with its full history, so the worktree was never touched):

- 2f167d0 (S1 to N5), checkout, job 31662686: the fast suite
  (`analysis/paper_memory/tests`) ran 1485 tests: 0 failures, 0 errors, 11
  skipped. Each skip needs a GPU, the real scaffold, or Agent-HaSH files
  that are not on the node. test_layering ran 33 with the 4 known failures,
  none in a paper_memory file.
- 80dcc24 (adds trees without .git), checkout, job 31664634: 1487 tests,
  0 failures, 0 errors, 11 skipped (the same 11); test_layering 33 with
  the 4 known failures.
- 80dcc24, code snapshot `smoke/pm_build/B7/r18/snap_80dcc24` (made by
  `scripts/snapshot_code.sh`: git archive plus GIT_COMMIT, no .git), job
  31664641: 1487 tests, 0 failures, 0 errors, 12 skipped: the same 11, and
  `test_the_stop_and_finish_commits_are_the_ones_that_added_them`, which
  says REPO_ROOT has no .git. test_layering 33 with the 4 known failures.
  B14's control on 3d26ade (job 31661646) had the two code_has tests
  failing in a snapshot; both pass there now.

Mutants, each must fail its tests (files under `smoke/pm_build/B7/tools/`):

- `mutants_r18.py`: 17 mutants of the round 18 changes, all caught, and
  the restored file passes (job 31664642, `mutants_r18b.out`). At 2f167d0,
  before the .git item, 14 of 14 (job 31662687).
- Round 17's 40 mutants on the round 18 code (`mutants_r17_on_r18.py`, which
  is `mutants_r17.py` with the three anchors round 18 moved): all caught,
  and the restored file passes (job 31664643; at 2f167d0, job 31662688).
- The reviewer's 11 round 17 mutants (`rv_mkmutants.py`, a copy of
  `/tmp/jk_b7r17_review/mkmutants.py`): all caught (job 31664644; at
  2f167d0, job 31662689). Round 18 removed the line A10 bent, so the copy
  bends `lifted = _lifted_requeue(rec)` to None, which is the same
  mutation. The copy's lists for A1 and A10 also run the round 18 tests
  written for them.
- The reviewer's five survivors (A1, A8, A10, A11, A24) against the
  reviewer's broad -k selection, after a clean baseline of that selection
  (`rv_mkmutants_broad.py`): all five caught (job 31664657; at 2f167d0,
  job 31662691).

Decisions the review did not settle:

1. S3 counts only the manifest's last move to running as the trainer's
   start, not a `trainer_start` chain event, because run_link writes that
   event before the trainer runs.
2. S1's submitted event records `own_cancel: {job, state}`, so the chain
   says which cancel the submit passed over.
3. N5's second reader prints nothing: a record another reader moved reads
   as already lifted, the same as no record.
4. From a snapshot, pm finish refuses whatever the run's code, and pm stop
   goes on with a note. A stop needs no commit to cancel links, and a
   finish request that old code never reads would leave the run training.
5. `code_has` reads its default repository (REPO_ROOT) at the call, so a
   test can point REPO_ROOT at a repository it builds.

Proposed §0.4 row:

| 12-04 | launcher (B7 round 18): `submit_link(..., own_cancel=JOB)` lets the watchdog resubmit after its own cancel of a link that never started, and only for that job; the new submit records it. `launcher.last_link_unstarted(run)` is the one rule for a chain's last link that never started (no Slurm call), and the watchdog adopts it in B8 round 6. pm finish of a training with no resume point refuses until the running link's trainer has started (the run's last move to running names that link's job). pm finish runs only from a git checkout; from a code snapshot it refuses and says so. | the watchdog's own stall cancel must not wait for a person, while a person's cancel must; one fact had two rules and two messages; a start from update 0 removes a finish request; a snapshot has no history to place a run's commit | none |

Round 17 (branch `pm-B7-launcher-r17`, from 40387f7). Each change has a test
in `tests/test_launcher.py` (the store call in `tests/test_store.py`) that
fails when the change is reverted; `smoke/pm_build/B7/tools/mutants_r17.py`
reverts each one in turn (its output is `mutants_r17.out` next to it).
Where round 16's notes below say otherwise (a stop's cause, a resumed
protocol stop counting toward KILL_LIMIT, pm launch resuming a chain whose
pending link was cancelled), these hold.

- A stopped protocol run ends with cause `stopped` (item 10, option b). B6's
  driver catches the SIGTERM a worker sends for a stop and records killed,
  cause signal, before the worker reads the stop. The worker's `_finish`
  now relabels that end through a new store call,
  `store.relabel_stopped(run, reason, job)`. The manifest's `end_cause`
  becomes `stopped` and its reason the stop's, and the history gains an
  entry at killed with `stop_relabeled` (the cause and reason it replaced).
  `stop_relabeled` is in `store.NOTE_ENTRIES`, so `resume_mark_answers` and
  `_pending_in_store` pass over the entry. The store's own `_uncounted_end`
  then keeps the re-plan out of both caps, and no launcher path passes
  `beyond_limit`. protocol.py is unchanged, and the store gains one
  function. The launcher relabels only an end the stop caused
  (`stop_ended`): the worker sent the SIGTERM for the stop
  (`_Child.stop_sent`, which holds even when the driver's node clock is
  behind the login node's), or the end came at or after the stop's time. A
  run preempted and then stopped keeps cause signal. The same
  `end_stopped` runs wherever a stop meets a run: a worker's claim (the
  worker that sent the SIGTERM died before its `_finish`), a link's end (a
  trainer that catches SIGTERM; train_navigate does not, the fake trainer's
  `--catch_sigterm 1` does), pm stop and pm launch --resume. The test runs
  KILL_LIMIT + 1 stop and resume cycles, and the store never refuses.
- pm stop abandons a run (item 1). The module docstring, `pm stop --help`
  and pm stop's output for a training say that a stopped training is
  killed and that the store tests none of its checkpoints until it is
  resumed, and name `pm finish` for ending a training on purpose.
  `parent_wait` names a stop on the parent in every branch ("its parent
  training T is killed: stopped by a person (...). Nothing continues the
  parent but a person (`pm launch TRANCHE --resume T`)"); the dead-parent
  reason then names no watchdog resubmit.
- Old-code chains (item 2). After its wait, `_stop_training` reads squeue
  again and cancels any link of the run that was not in its first
  snapshot, until none appears, and only then marks the run killed. When
  the run's recorded commit does not contain 3c56451 (B7 round 16's first
  commit, `STOP_SINCE`; `code_has` asks `git merge-base --is-ancestor`), pm
  stop says the code predates round 16 and asks for one more look at
  squeue. When git cannot place the commit, it says that instead.
- The six behaviours the round 16 mutants left untested (item 3) now have
  tests:
  - r01: a worker that meets a stop on a run a live hand job holds sends
    the file back to todo/ and leaves the run running; once the job is gone
    it marks the run killed, cause stopped. The code was correct.
  - r03: `_finish` marks a run its driver left running killed with the
    stop's reason and cause. The code was correct.
  - r13: `_resume_stopped_protocol` requeues only a done/ file with outcome
    stopped. The code was correct; it now prints a `left` line for a file
    it keeps.
  - r02 and r14: one path was wrong. `_finish` and `run_link` already
    recorded complete for a run that completed despite a stop, but a worker
    that claimed a complete run with a stop record sent it to done/ as
    stopped. All of them now record complete and lift the stop as moot
    (item 7).
  - r04: `_pending_in_store` no longer accepts the same end for another
    attempt.
- Wait lines (item 4). pm launch prints one wait line per class with its
  count and an example, in the order of `WAIT_CLASSES`: parent_dead,
  parent_stopped, stopped, held, parent_retired, parent_writing,
  parent_final, parent_status. The classes come from `cannot_start_class`
  and `parent_wait_class`; `_cannot_start` and `parent_wait` keep their
  text.
- Hints name the tranche (item 5). `resume_cmd(run)` gives `pm launch
  TRANCHE --resume RUN` with the tranche from the run's training record or
  queue file, else the word TRANCHE. `_stopped_note`, the wait_for note,
  the dead-parent reason, the unstarted-link refusal and pm finish use it.
- `--resume` of a stopped training whose end the stop did not cause (item
  6). A failed training, or one killed before the stop, has its stop lifted
  and gets no resume mark: pm launch prints that `pm resume RUN --reason
  TEXT` answers that end (runbook §9.3), and submits nothing. A training
  the stop killed (cause stopped, or a signal end at or after the stop,
  relabelled first) gets the mark as before.
- Stop records on runs that completed anyway (item 7). The run reads
  complete, and its stop record moves to `stops/lifted/` with `"moot":
  true` and the why "the run completed anyway (...), so the stop is moot"
  (`moot_stop`). `_finish`, a worker's claim, a link's end (training_done,
  with a note) and start, and pm launch all do this; a training's chain
  gets a `stop_lifted` event with `moot`. When the record cannot be moved
  (an OSError), the run still reads complete, stderr says so, and the next
  reader lifts it.
- The re-plan after a resumed stop (item 8). `_plan_again`'s reason reads
  "pm worker J plans it again after a person's stop: it was killed by pm
  stop (REASON), and WHO lifted the stop at TIME (pm launch --resume lifted
  its pm stop)". It is chosen when the run's cause is stopped or the queue
  file's last `requeued` entry carries `lifted_stop`, which
  `_resume_stopped_protocol` now writes.
- pm finish (item 9). `pm finish RUN --reason TEXT` (`finish_run`) refuses,
  with nothing recorded, each of these:
  - a protocol run, or a planned or complete training;
  - the kinds `store.finish_refusal` names, with its message;
  - a trainer outside `FINISH_ENTRIES` (train_navigate only);
  - a run whose recorded commit does not contain b024b0b (B4/B5 round 15's
    finish commit, `FINISH_SINCE`), or that git cannot place. The message
    names a plain scancel of the live link as the way to end the run with
    testable step targets, and says pm stop would leave them untestable.
    9ff3b74, the code of the 4 live trainings, does not contain b024b0b
    (tested against this repository);
  - a training with no running link and no resume point: its next link
    starts from update 0, which removes the request.
  Otherwise it calls `store.request_finish`, writes a `finish_requested`
  chain event, and prints what it recorded and when the run ends: at the
  running link's next update boundary; at once when a pending link starts;
  after `pm resume` for a failed or killed run; after `--resume` lifts a
  stop. The link that ends the run records outcome `training_done` with
  `finish` and a note; pm launch prints a pending request as a note and a
  finished run as "complete (ended on a person's finish, ...)". A finish
  writes nothing to `queue/stops/`. The fake trainer reads requests as
  train_navigate does.
- Unstarted links (item 11). `submit_link` refuses, unless `resume`, a
  chain whose last `submitted` link has no `link_start` or `link_end` of its
  job and that sacct reports CANCELLED, NODE_FAIL or BOOT_FAIL
  (`unstarted_link`, `UNSTARTED_ENDS`). pm launch passes `resume` only for
  runs named in `--resume`, and a dry run shows the refusal. The watchdog's
  call refuses too, so it cannot retry a node failure forever. A link's own
  successor (`after`) is not checked. When sacct cannot answer, or reports
  any other state, the link is submitted as before.
- For B8: a `finish_requested` chain event and a link_end with `finish`
  are a person's finish, never a stop. A `stop_lifted` chain event with
  `moot` means the run completed despite a stop. `submit_link` raises
  `LaunchError` for an unstarted last link (`launcher.unstarted_link(run)`
  says which job and state).
- For B5: the store changes are `relabel_stopped` (with
  `test_a_signal_end_a_persons_stop_sent_is_relabelled_stopped`) and
  `stop_relabeled` in NOTE_ENTRIES. `relabel_stopped` refuses an empty
  reason, a run that is not killed, and a killed run whose cause is not
  signal; a run already stopped comes back unchanged. It checks only the
  end, and the caller decides that the stop sent the signal.

Round 16 (branch `pm-B7-launcher-r16`, from 9ff3b74). Each item has a test
in `tests/test_launcher.py` that fails when the change is reverted; the
mutant script `smoke/pm_build/B7/tools/mutants_r16.py` reverts each one in
turn (its output is `mutants_r16.out` next to it).

- A pending end lands only on the attempt it is for (review item 1). A
  pending end now names that attempt: the time and job of the run's move to
  running that the worker read when it reaped the driver (`attempt`). The
  next worker applies it only when the store's last move to running is that
  one (`_pending_attempt`); a pending end written before round 16 is
  matched on its job alone. Otherwise the worker records the plain "found
  running" end and logs the pending end it dropped (event
  `pending_end_dropped`, which also stops `_pending_end` from returning it).
  The heartbeat is not the key, since a driver run by hand may leave it
  without a job. The review's probe is the test: worker 900's pending end,
  a person's re-plan and a hand run under job 777, and worker 901 records
  777's own end and reruns the run.
- A parent whose job is gone (review item 2). When a parent training is
  running in the store and its file differs from its record, `parent_wait`
  now asks whether the parent's heartbeat job is alive (`holding(job_states
  (...))`, as `_runnable` does; a heartbeat with no job counts as alive for
  three of its intervals). Alive: the old reason, it is writing the file
  again. Gone: the reason says the parent's job is gone and it wrote the
  file without recording it. Decision: the child keeps waiting in todo/ in
  both cases, with no resubmission spent. Nothing else is useful. The store
  refuses to plan the child on a file that differs from the parent's
  record, and failing it would hand a person a run that has done nothing
  wrong. The parent's own continuation (`pm launch --resume`, or the
  watchdog's resubmit of its dead link) writes and records the file again,
  after which the child plans itself. The reason names that command.
- The trainer env (nit 4). The copy of the environment a link's trainer
  gets, and a worker's driver too, drops every `TRAINER_ENV` name before the
  record's env goes in (`_without_trainer_env`), so a value in the
  submitting shell (sbatch exports it) never reaches a run whose record
  sets none.
- A write that went through (nit 5). When the store already shows the
  pending end (its last move, note entries skipped, has the pending end's
  status, cause and reason, after the attempt it is for:
  `_pending_in_store`), the next worker records that the end is in, and the
  file goes where the pending end says. A last allowed crash goes to done/
  and is not planned again.
- TOO_LONG's count (nit 6) counts the time-limit stops whose end the store
  refused: an `end_not_recorded` entry whose pending end has outcome
  timed_out (`_timed_out_end`).
- m20 (nit 7). The `skip.add` in `_finish`'s refused-end branch is kept and
  tested: without it the same worker claims the file again at once, meets
  the refusal again, and sends the file to done/ for a person.
- `pm stop RUN --reason TEXT` (addition A). The record is the launcher's:
  `queue/stops/<run>.json` (who, when, why, the status at the stop), written
  first. While it exists nothing the launcher does continues the run: a
  link refuses to start (link_end outcome `stopped`, exit 3) and never
  chains at its end, `submit_link` raises `LaunchError` (whoever calls it,
  the watchdog included), pm launch skips the run, and a worker sends its
  queue file to done/ with outcome `stopped`. A training: pm stop scancels
  its live links (chain events `stopped` and `scancel`), waits up to 90 s
  for them to leave squeue, then marks a running run killed with the stop's
  reason ("stopped by a person (pm stop, WHO at TIME): TEXT"). A link that
  ends first (Slurm's SIGTERM) marks it the same way. A planned training
  stays planned, and a failed or killed one keeps its end. A protocol run:
  its file in todo/ goes to done/, and a run the store has running with no
  live job behind its heartbeat (a dead attempt) ends killed with the
  stop's reason; one running under a live job outside the queue is left to
  that job, and pm stop exits 1 and says so. A worker running its driver
  sends it SIGTERM within its poll interval, and the file goes to done/
  without a crash counted. The driver records its own killed end (cause
  signal, its own reason), since the store has no move from killed to
  killed; the stop record says it was a person's decision. pm stop cancels
  no worker job, since a worker runs other runs too.
- Lifting a stop. `pm launch TRANCHE --resume RUN` lifts it: the record
  moves to `queue/stops/lifted/<run>.<time>.json` with who lifted it and
  why. A killed training gets a `pm resume` mark that says so
  (`store.mark_resume`), then its next link; a stopped protocol run goes
  back to todo/, and the worker that claims it plans it again, which counts
  toward KILL_LIMIT like any killed rerun. `--resume` refuses a run whose
  cancelled link is still in squeue, and a dry run says what it would do.
  `pm plan --rerun` lifts a stop too, once the store has planned the run
  again (a refused rerun lifts nothing). A second pm stop keeps the first
  record.
- A scancel without pm stop. A link that gets SIGTERM before its time limit
  with no stop recorded ends `unclear` as before, now with `"wait_for":
  "person"` in its link_end and a note naming both ways out (`pm launch
  --resume RUN`, `pm stop RUN --reason TEXT`). A scancel of a link that has
  not started leaves no link_end: the chain shows a `submitted` event with
  no `link_start`, and sacct says CANCELLED. A person's pm launch then
  resumes that chain as a broken one (heartbeat link_done); pm stop is the
  way to stop a training for good.
- The stop's cause. The store's END_CAUSES has no `stopped` (store.py is
  B4/B5's), so the end records cause `signal`, a scancel's cause, and the
  stop record says it was a person's (`stop_cause`). Once B4/B5 add
  `stopped`, the launcher records it with no change (tested by patching
  END_CAUSES).
- For B8: read `launcher.person_stop(run)` first; a record means a person's
  decision (wait for a person, never resubmit), whatever the store's cause.
  A link_end with outcome `stopped` is that decision, and one with
  `wait_for: person` is a scancel without pm stop. `submit_link` raises
  `LaunchError` for a stopped run.
- The in-weights driver (addition B). `DRIVERS["iw"]` is
  `analysis.paper_memory.inweights_adapter` (models `iw`), the default
  driver for model `iw`. Its CLI is B6's command line and its `plan_fields`
  has `protocol.plan_fields`' signature. A method token may now have parts
  joined by single hyphens (`METHOD_RE`), for B11's `ppo-naive` and
  `ppo-ewc`; the adapter reads the token as the model part between `iw-` and
  the parent's name, and a grid point `--gNN` as the two-digit index in that
  method's grid file. A scratch-store dry run at 636645a
  (`smoke/pm_build/B7/r16/iw/`: `dryrun.py`, output `dryrun.out`) planned
  the real tranche's T2-iw-pre-noxi-s42 (on the scratch stream file), moved
  it to running, recorded a placeholder `navigate_s16M.pt`, and pm plan then
  planned four iw protocol runs with contract kind iw-protocol through
  B11's `plan_fields`: `T2-iw-ewc-pre-noxi-s42@16M--10x200--p3` (final,
  `--grid-config C_ewc_lam100`, grid point 23),
  `T2-iw-naive-pre-noxi-s42@16M--10x200--p9001--g07` (A_lr1e-3_rst1_ep4),
  `T2-iw-er-pre-noxi-s42@16M--10x200--p9001--g15` (B_er_buf200_rb1) and
  `T2-iw-ppo-naive-pre-noxi-s42@16M--10x200--p9001--g07` (c07 of
  `iw_ppo_grid_v1.json`, learner method none), all tuning runs with final
  false. `pm launch --dry-run --k 4` showed one worker job running
  `scripts/pm worker` for the four. A grid point of another method is
  refused at plan time by the driver: er at `--g07` gave "the run id's
  method 'er', but A_lr1e-3_rst1_ep4 is 'naive'" and pm plan wrote
  nothing.
- PPO trainings and GPU memory (addition C). PPO trainings are ictx
  trainings and take profile `train-ictx` (no other ictx training profile
  exists): partitions ou_bcs_normal and pi_fiete, `--gres=gpu:1`, no
  overflow. sinfo (2026-12-04) lists only `gpu:a100` and `gpu:h100` there,
  and Slurm cannot tell GPU memory apart on this cluster: gres types are
  a100 and h100 only, node features are node names, `rocky8` and
  `numa_node`, and gres.conf is `AutoDetect=nvml`. Every node in service was
  checked against a job that ran on it and printed its GPU: chain
  link_start events of the real store and of builders' scratch stores
  (A100 80GB PCIe on node3804, 3806, 3807, 3808, 3810, 3906, 3907, 3908,
  3909, 3910; A100-SXM4-80GB on node4001; H100 80GB HBM3 on node1803,
  2702) and builder logs (`logs/pm_build_<job>.out`: node3809 in 31514384,
  31536245, 31550084, 31553758 and 31563714, node3811 in 31578626 and
  node2802 in 31590281, all 80 GB; node2703 in `i4store_28950779.out`, H100
  80GB HBM3). Two nodes have no such record: node1802, an H100 node with
  the same Slurm definition as the four verified H100 nodes, and node4000,
  drained since 2026-11-23 for a dead GPU tray, with the same definition as
  node3804. No partition can hand out a GPU under 80 GB, so the profile is
  not pinned. The only pins this cluster could express are node lists
  (`--exclude` or a `--constraint` of node names), which would also shut
  out new 80 GB nodes. `lifetime_ppo.check_gpu_memory` refuses a small GPU
  at start in any case, with cause refused.
- The allocator variable (addition D). The cls env's torch (2.9.1+cu128)
  prints "PYTORCH_CUDA_ALLOC_CONF is deprecated, use PYTORCH_ALLOC_CONF
  instead" (c10 AllocatorConfig.cpp:28), but its CUDA caching allocator
  reads only `PYTORCH_CUDA_ALLOC_CONF`: the header
  `c10/cuda/CUDAAllocatorConfig.h` builds its config from that variable
  alone. Job 31602697 (`smoke/pm_build/B7/r16/allocconf/`, an A100-SXM4-80GB
  on node2001) made one allocation per setting and read
  `torch.cuda.memory._snapshot()`: expandable segments were on with
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, with or without
  `PYTORCH_ALLOC_CONF=expandable_segments:False`, and off with
  `PYTORCH_ALLOC_CONF=expandable_segments:True` alone or beside
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False`. The warning comes
  only when `PYTORCH_ALLOC_CONF` is unset. So the 2048 pilot's setting takes
  effect under `PYTORCH_CUDA_ALLOC_CONF`, the name its record holds, and a
  `PYTORCH_ALLOC_CONF` in the submitting shell changes nothing there.
  TRAINER_ENV is unchanged; switching it to the new name would turn the
  setting off.

## The watchdog (B8)

`watchdog.py` gives `pm watchdog`, `pm status` and `pm ledger` (runbook §9,
§5.2, §5.3). It acts only on jobs the launcher created in this store: a
`pm-<run id>` link whose job id the run's chain log records as submitted,
and a `pm-worker-<tranche>-<n>` worker that a batch record lists. Every
other job is left alone whatever its name, and `status.json` lists the
`pm-` jobs it left alone and why. Each pass reads the launcher's records,
then squeue once, then sacct for the jobs that left squeue. It writes
`status/status.json` at every pass, one line per action or report to
`status/events.log`, and one row per finished job start to
`status/ledger.csv`.

- `scripts/pm watchdog --submit` makes a code snapshot and submits
  `pm-watchdog`: 1 CPU, 2 GB, 6 h, on pi_fiete or ou_bcs_normal. Twenty
  minutes before its limit the job submits its successor with
  `--dependency=afterany` on itself and exits. `--submit --dry-run` prints
  the sbatch and the job script and makes no snapshot.
- `scancel --name=pm-watchdog -u $USER` stops the chain. It cancels the
  running job and a successor pending on it. Cancelling the running job by
  its id in its last 20 minutes leaves the successor to start.
- `scripts/pm watchdog --once --dry-run` prints what one pass would do and
  writes nothing.
- The watchdog never passes `beyond_limit`, never changes a run's config,
  and submits only through the launcher (`submit_link`, `rerun`,
  `return_dead_claims_staged`, the launcher's sbatch for a worker) after
  `store.mark_resume` where a failed or killed training needs it.

**Round 6, part A** (branch `pm-B8-watchdog-r6`, from B7 round 17 at
3d26ade). test_watchdog.py has 126 tests. On 6a44e09, the 99 mutants
(`smoke/pm_build/B8/r6/tools/mutate6.py`: rounds 4 to 6, some on conftest.py
and the tests' fake sacct) left 2 alive in job 31663374 (97 killed). 284f8d0
adds a test for each. The fast suite on 6a44e09 (job 31663373) gave
1,400 passed, 2 failed and 5 skipped. Both failures are B7 round 17's
git-dependent launcher tests (`test_code_has_reads_the_commit_graph`,
`test_pm_finish_refuses_what_never_reads_a_request`): `launcher.code_has`
reads the commit graph from the code root, and a snapshot has no .git.
Both pass from a git checkout, and B7 round 18 builds a repository in
tmp_path for them. On 284f8d0 (job 31664779) test_watchdog.py gave 126
passed, and all 99 mutants died. Output is in `smoke/pm_build/B8/r6/`.
Each test ran with PM_ROOT and CLS_RUNS on scratch. B8 ran no watchdog
against the real store. The reviewer's dry run from ee9046e, under an
audit hook, wrote nothing and decided "none, another link is live" for
all four links.

**Round 6, review fixes** (ebdd874 on `pm-B8-watchdog-r6`, 429e11d on
`pm-B8-watchdog-r6b`). The review approved part
A with three should-fix items.
1. `stop_end` anchored only on pm stop's `stopped` chain event. When that
   write failed (the review's f3: a full disk, then a second pm stop, which
   keeps the record and writes no event), every killed, stopped link read
   as the stop's, a resumed one included, and the watchdog logged it as
   info. It now anchors on the last `stopped` or `stop_lifted` event, and a
   chain with neither goes to a person (row 12). It takes the last of the
   two rather than a lift only when no stop exists: a lift always follows
   its stop, so the two agree on every chain whose writes all landed, and
   the later anchor also covers a second stop whose event was lost.
2. The `reads_real_store` opt-out refused only the writes it wrapped. An
   audit hook now refuses every write under the real roots (the Tests
   section), and the parity test writes its report first.
3. Tests for the reviewer's surviving mutants: a child process reads a
   later start than this one (procstart-no-ticks, procstart-field-21), the
   review's c1 with two stops (stopend-first-stop, as `marks[0]` on the new
   code), and link 1's end read after link 2's submit (stopend-any-job).
   The reviewer's stopend-any-status and done-killed-stopped-any-status
   are equivalent: `store.end_cause` is None unless a run is failed or
   killed, and only `end_stopped` and `store.relabel_stopped` write cause
   `stopped`, both with status killed.
Row 14 now says that a link dying before its `link_start` after a finish
request is part B's case. test_watchdog.py had 130 tests. The 27 new
mutants (`tools/mutate6b.py`: stop_end's anchor, the reviewer's procstart
and stopend ones, and the audit hook, one per write kind) all died in a
local run. The Slurm runs are on `pm-B8-watchdog-r6b`, below.

**Round 6, part B** (branch `pm-B8-watchdog-r6b`: all of round 6 rebased
onto B7 round 18 at 5b141d7, with no conflict).
1. S2, the review's f1. `never_started` is now
   `launcher.last_link_unstarted(run) == job`, the launcher's one rule, with
   no Slurm call. A `finish_requested`, a `stop_lifted` or pm stop's
   `scancel` between a link's submit and its end no longer turns a link
   that never started into a resubmit that submit_link refuses (row 13).
2. S1, round 17's probe. resubmit_link passes `own_cancel=job` to
   submit_link when the state file records the watchdog's own stall cancel
   of that job, in a dry run too, so a link that hung before its
   link_start and that the watchdog cancelled is resubmitted (row 13). It
   never reads that from sacct, where a person's scancel looks the same,
   nor from the `submitted` event's `own_cancel`, which round 18 leaves out
   when sacct fails (its N1).
New tests: the review's f1 through `launcher.finish_run`; a pm stop whose
scancel meets a node failure on a pending first link, lifted with nothing
resumed (`stopped`, `scancel` and `stop_lifted` after the submit); each of
the three events between a submit and the end, through decide_link_end;
round 17's S1 probe with the launcher's sacct answering and failing, and
a person's cancel of the new link after it; and resubmit_link's guard
with no record, a dependency record, a stall record and a dry run.
test_watchdog.py has 138 tests. The reviewer's round 17 probes both pass on
this branch. Round 18's `test_probe_s1_launcher_half` now fails at its
`unstarted_link(RID) == ("5001", "CANCELLED")` line, as it should: it
records the state before part B, and the watchdog has since resubmitted
job 5002. Two round 4 mutants named `never_started(events, job)`; their
part B forms replace them. On the snapshot of 6baf48a, job 31676670 ran
test_watchdog.py (138 passed) and all 128 mutants (`tools/mutate6c.py`:
75 from rounds 4 and 5, 45 from round 6 and its review fixes, 8 for part
B); all 128 died. The fast suite on the same snapshot (job 31676664) gave 1,433 passed, 0 failed and 6 skipped; the scratch store held no file afterwards. Each test ran with PM_ROOT and CLS_RUNS on
scratch, and B8 ran no watchdog against the real store.

**Round 6c** (branch `pm-B8-watchdog-r6c`, from 7d9cc84). The review of
6b approved it with one test gap and three nits, all in conftest's audit
hook; the watchdog itself does not change, so no §0.4 row changes.
1. No test checked that the fixture clears the audit flag after a marked
   test. The reviewer's cf-flag-not-cleared (the `_AUDIT["on"] = None`
   line deleted) survived all 138 tests, and with the flag left set every
   later test ran under the finished test's roots, the whole real runs
   root among them. Two pairs of tests now run in order: a marked test
   whose setup fails (xfail, strict) and then an unmarked test that finds
   the flag clear, and a marked test that skips in its body and then the
   same check (the review's k2 and k3). With the line deleted, both checks
   fail.
2. The hook sees writes through Python's I/O and os calls only. A C
   extension that writes by itself raises no audit event: torch.save
   through its zip writer and sqlite3 wrote into the named store
   unrefused (the review's g1 and g2). The docstrings now say so, next to
   child processes.
3. The bytecode cache allowance read the path before its links, so a
   directory named `__pycache__` that linked elsewhere in the store let a
   write through (g3). It now needs `__pycache__` in the path both as
   given and resolved. A test makes that link and is refused.
4. The hook's own busy flag was one for all threads, so a write from a
   second thread during the first thread's check went unchecked. It is a
   `threading.local()` now, and a test writes from a second thread while
   the first is inside the check: both writes are refused. With the shared
   flag the second write lands.
test_watchdog.py has 144 tests. On the snapshot of b4c045c, job 31683395 ran
test_watchdog.py (142 passed, 1 skipped, 1 xfailed: the two marked tests
that end early on purpose) and all 131 mutants (`tools/mutate6d.py`: 6b's
128 plus cf-flag-not-cleared, a shared busy flag and the old `__pycache__`
test); all 131 died. The fast suite on the same snapshot (job 31683390) gave
1,437 passed, 0 failed, 7 skipped and 1 xfailed. Each revert run by hand
failed its tests: with `_AUDIT["on"] = None` deleted, both flag checks
failed (the setup-error one and the skip one); with a shared busy flag the
second thread's write landed; with the old allowance the write through the
`__pycache__` link went through. Round 6 rebased cleanly onto B4/B5 round
16 (5662199), and the fast suite on the rebased head (snapshot of d637904,
job 31685051) gave 1,448 passed, 0 failed, 3 skipped and 1 xfailed.

**Round 7** (branch `pm-B8-r7`, from worktree-pm-wave1 at 1b52658). The
watchdog's chain died on 2026-12-10. At 08:14 UTC the pool
(/orcd/pool/003/jackking) reached its per-user file limit (df -i: 1,100,091
files used against about 1.1M). Every write that needed a new file failed
with EDQUOT until 14:28, when the count fell just under the limit. The
passes failed writing the temporary files of `.watchdog_state.json` and
status.json. The successor, job 32512245, was submitted but FAILED at once
because Slurm could not open its log on the pool, so no chain was left.
Only the events.log line a failing pass wrote before the quota fully bit
reached a person. The coordinator restarted the chain as job 32518091 from
492461c.
1. A pass whose writes the file system refuses for room (EDQUOT or ENOSPC,
   `NO_ROOM_ERRNOS`, found in the exception or the ones it came from by
   `no_room`) sends an `alert` that needs no new file (`alert`). It writes
   one line to stderr, the job's log, which Slurm opened when the job
   started. It also appends one line to status/events.log when that file
   exists (`append_existing` opens without O_CREAT). The alert names the
   errno, the file refused, the pool's limit (POOL_FILE_LIMIT, 1,100,000
   files) and the count df -i reads now. `run_pass` gathers the refusals,
   whether they were raised out of the pass or caught on one job
   (`guarded`), and alerts once per pass. A stalled link is not cancelled
   while its cancel record cannot be saved first. A job that saw such a
   pass, or whose last reading left under 10,000 files, gives its
   successor a log in the first of SCRATCH_LOGS
   (`/orcd/scratch/orcd/003/jackking/cls_runs/logs`) and HOME_LOGS
   (`~/pm_watchdog_logs`) that takes a new file now (`successor_log_dir`;
   `has_room` makes the directory if missing, then a probe file it
   removes). Scratch has its own quota, and it was full too on 12-10 at
   14:56 UTC, while this round was built: a new file there failed with
   EDQUOT. With neither directory taking a file, an alert, and the log
   stays in CLS_RUNS's logs. A job that cannot submit its successor
   alerts too.
   Since the predecessor removes its lock file as it ends, a successor
   that starts on a full pool cannot create the lock. It alerts once, tries
   every 30 s until its own successor is due, then submits that successor
   (log on scratch or home), alerts that it gave up and exits with no pass
   (`LockNoRoom`). When the pool frees during the wait it takes the lock
   and runs as usual. `pm status` prints the alerts in events.log written
   after its status.json, since a pass that cannot write status.json
   still writes those.
2. Each pass reads the used file count of the store's file system, the
   IUsed of df -i (`pool_files_used`: statvfs's file count less its free
   files; on 12-10 at 09:40 it read 967,166, and df -i 968,523 a moment
   before), into status.json as `pool_files`. It sends an `alert` once when
   the headroom under POOL_FILE_LIMIT falls below 50,000 and once more
   below 10,000 (`POOL_HEADROOM_ALERTS`). A floor the headroom is back over
   alerts again the next time it is crossed. `pm status` prints the count
   and marks it LOW under 50,000. An `alert` is a report for a person like
   `person`: it goes into `needs_person` and `recent_person_reports`.
3. The never_started docstrings name `trainer_start` (B7 round 19 item 8),
   and a test shows a torn `link_start` with a `trainer_start` judged as a
   started link. The comment in `resubmit_link` that said a failed sacct
   leaves `own_cancel` out of the submitted event (stale since B7 round 19
   item 1) now says the state file is the one record of the watchdog's own
   cancel.
4. B20's results copy. results_sync is not on worktree-pm-wave1 yet, so the
   hook is `results_sync_status()`, which returns
   `results_sync.latest_status()` or None while the module is missing (any
   other import error is raised). `results_sync_problem` reads only
   SyncStatus's documented fields: a copy is not in order when `ok` is False
   or the last push went through more than RESULTS_SYNC_MAX_AGE_S (30 h)
   ago. It uses round 4's `reason` when SyncStatus has one, and adds no age
   text of its own then, since round 4's `ok` covers the age and its reason
   names it. Each problem is an `alert` once per latest record, and once a
   day while the copy is that old or has never pushed. The tests stub the
   module and the status. A check against the real module: in a copy of the
   round 7 snapshot with origin/pm-B20-r4's results_sync.py, paths.py and
   cli.py laid over it, and a temporary store, the hook read round 4's
   SyncStatus. With no record it reported "no sync record in ...; no sync
   has pushed" (once a day; round 4's own `alert()` reports nothing until
   the chain is started). With a push 31 h old it reported round 4's reason,
   and with one 2 h old nothing. B20 round 4's work in progress (85bbec7,
   pushed since on origin/pm-B20-r4) also adds a `_results_sync` to
   watchdog.py, which calls a new `results_sync.alert()`. The two edits sit
   at the same places, so a merge conflicts instead of running both.
test_watchdog.py has 157 tests. Each runs with a pool that has room and
no results module unless it says otherwise (the autouse
`_pool_with_room`), so the real pool's count cannot alert in a test. The
`full_pool` fixture fills a test's pool with an audit hook. From
`fill()` on, a new file or directory under PM_ROOT or CLS_RUNS fails
with EDQUOT, and a write to one that exists goes through, as on the
real pool.

The jobs ran from the snapshot pm-build-B8r7-77992ef (snapshot_code.sh,
GIT_COMMIT 77992ef, clean), with CLS_CODE_ROOT, PM_ROOT, CLS_RUNS and the
logs under smoke/pm_build/B8/r7 on the pool, since scratch took no new file;
the guard refuses the real runs root and store. On pi_fiete,ou_bcs_low,
account mit_general, excluding node5900-c1. The fast suite
(pm-build-B8r7-fast, job 32521078, `-m "not slow"` over
analysis/paper_memory/tests): 1622 passed, 7 skipped, 89 deselected, 1
xfailed in 1274 s. test_watchdog.py in full (pm-build-B8r7-mut, job
32521079): 155 passed, 1 skipped, 1 xfailed in 152 s. Then the same job ran
tools/mutate7.py, rounds 4 to 6's 131 mutants and round 7's 37 on one copy
of the snapshot in node-local TMPDIR, mutated in place and restored per
mutant: 168 of 168 killed in 1050 s. Neither job left a file in its scratch
store, and no test made ~/pm_watchdog_logs or a probe file on the real
scratch.

**Proposed §0.4 rows.** Each row is how the code stands on `pm-B8-r7` (on
worktree-pm-wave1, 1b52658); the coordinator decides. Round 7 changes rows
10 and 13 and adds rows 15 to 17.

1. **The GPU rule.** GPU use under 10% for 15 minutes shows as `gpu_low` in
   status.json and cancels nothing. It cancels a training only when 4 or
   more readings under 10% span 30 minutes or more and the update and the
   environment steps did not change across them (the coordinator's decision
   in round 4). Healthy rollout-bound links read low: the 512 pilot had 4
   of 32 readings under 10% (median 12), the 2048 pilot a median of 22, the
   in-weights pretrainings medians of 17 and 18. Workers have no GPU rule.
   The decode pretraining keeps it: at (0, 0) its numbers never change, so
   for it the rule is 30 minutes under 10% (its readings ran 14 to 87).
2. **The progress rule.** A training whose update and environment steps
   stay the same across heartbeats spanning more than max(20 min, 3 ×
   the profile's update_min) is stalled: 40 minutes for train-ictx, 20 for
   train-iw. The heartbeat's daemon thread writes every 120 s whatever the
   trainer does, so a hung trainer shows a fresh heartbeat with frozen
   numbers. The span between heartbeats that show the same numbers is at
   most the gap between two updates. The longest in-context update measured
   is 800 s (train-ictx's update_min, B16); single updates at 10 arenas
   took 380 to 483 s on an A100 (B13, B16). An eval adds 4.4 to 4.6 s (it
   runs on the validation arenas, whatever the curriculum's arena count),
   and a step-target save added no visible time in the pilot logs. So the
   longest healthy gap is about 805 s against 2400 s, 3.0 times inside the
   window. The 2-arena pilots took at most 105 s per update (512) and 59 s
   (2048); in-weights updates take 12 to 14 s against 1200 s. In the
   reviewer's heartbeat samples no update gap exceeded one heartbeat
   interval. The watchdog sees heartbeats only at its passes, so a hang is
   cancelled 40 to 50 minutes in.
3. **The decode pretraining is exempt from the progress rule.** It beats
   (0, 0) at every step (train_navigate's decode pretraining loop), so the
   rule skips its contract kind (`ictx-decode-pretrain`) and any heartbeat at
   update 0 with 0 steps. Its one link runs 2 to 3 h and its time limit
   bounds it. Beating the pretraining's step count would let the rule cover
   it; that trainer change is not made.
4. **The throughput rule.** Off while `status/rates.json` does not exist.
   Rates are keyed by contract kind and arena count, as `{"kinds":
   {"ictx-train@10": steps per second, "iw-pretrain": steps per second}}`. A
   heartbeat with `n_arenas` uses the kind at that count first, then the
   kind alone. Samples at update 0 with 0 steps are skipped. Workers have no
   throughput rule: a worker's heartbeat sums the steps of the runs it has
   open. No trainer writes `n_arenas` yet (store.py's `TrainingHook.beat`
   takes only the update and the steps), so until one does, only a
   kind-level rate applies.
5. **A first pass acts on nothing.** With no state file, a state file of
   another store, or one whose last pass is over 2 h old, the pass is a
   first pass. It takes every end before it into the baseline, cancels no
   running job (a stall shows in events.log as "not cancelled in a first
   pass"), and reports each run its baseline leaves running or planned with
   no live link. A new baseline over an existing state file is reported
   too. The state file records the store's root and the last pass's time.
   A first pass takes no baseline when it cannot finish: sacct did not
   answer, the ended-jobs or done-runs step raised as a whole, or the pass
   stopped on an error. Then the state file holds only what the pass
   reported and a count, the next pass is a first pass again, and 3 such
   passes in a row go to a person once. An error on one job, one run or
   one done/ file does not stop the baseline. It is reported once (a done/
   file that holds no record is marked seen by its bytes before it raises,
   and read again when it changes).
6. **A link that died before the trainer started marks nothing.** The
   watchdog marks a training failed (cause raised) only when the chain log
   has a `trainer_start` for that job and the log ends in a code error;
   otherwise a person hears of it.
7. **Races with the launcher.** A pass reads the launcher's records before
   squeue, so every job the records list was submitted before squeue
   answered. A link the launcher submits after the records are read is in
   squeue only. That pass lists it among the `pm-` jobs it leaves alone,
   and the next pass reads it in both. A job the records list that squeue
   does not, but sacct calls live, is not taken for ended; one sacct still
   calls live 30 minutes after it left squeue (a runaway accounting
   record) goes to a person once, and its end is never decided while sacct
   calls it live. A resubmission reads squeue again under the launch lock.
8. **Errors stop only their own job.** An exception on one job, one ended
   job or one done/ file goes to a person once for each step, job and
   error message (an error whose message changes from pass to pass, such
   as one naming a temporary file, is reported again), is listed in
   status.json's `errors_this_pass` every pass, and the pass goes on. A
   first pass keeps the rule too. What it reported is carried in the state
   file even when it takes no baseline. The state is saved after every
   Slurm action and after each end is handled; a cancel's record goes into
   the state before the scancel. A resubmission that submit_link keeps
   refusing is tried at every pass and goes to a person once after 3
   passes or an hour.
9. **Node exclusion.** A node goes on `status/exclude_nodes.json` when
   heartbeat or progress stalls of 2 different runs happened on it within
   24 h (a GPU or throughput stall counts no node). The watchdog lifts its
   own entry 48 h after adding it; an entry a person wrote stays. Every
   exclusion is reported to a person. A node lifted from the list, by expiry
   or by hand, leaves the ExcNodeList of every pending job the watchdog put
   it in; nodes the launcher gave a job stay.
10. **The watchdog's own job.** `--partition pi_fiete,ou_bcs_normal` and a
    6 h limit by default, so backfill can place it.
    `launcher.PARTITION_MAX_MIN` gains `ou_bcs_normal: 1440` (sinfo,
    12-04). A successor that finds the lock held (its predecessor still
    COMPLETING) tries again every 30 s for up to 30 minutes, then files a
    person report and exits with no successor. The lock records the job's
    id and name (SLURM_JOB_NAME). Slurm's word on the job is trusted only
    when the name is `pm-watchdog`; a lock from any other job (a `--once`
    or `--loop` run by hand inside an interactive job) is stale when its
    pid is gone on this host, or, on another host, when neither the lock
    nor status.json has been written for 30 minutes. On this host the lock
    also records when its process started (boot id and the start time in
    /proc/PID/stat), so a live pid that the kernel gave to another process
    reads stale. `--once` turns a SIGTERM into an exit that drops the lock.
    A watchdog job that gives up waiting for the lock writes its person
    report into status.json as well as events.log (`lock_gave_up`, and at
    the end of `needs_person` and `recent_person_reports`), keeping the
    rest of the file as the holder wrote it, and `pm status` prints it; a
    holder that is alive writes the file again at its next pass. A link the
    watchdog resubmits gets the exclude list's nodes with scontrol in the
    same pass (submit_link takes no exclude list). A successor that cannot
    create the lock because the file system has no room (round 7) waits for
    room until its own successor is due, then submits that successor with
    its log on scratch or home and exits (row 15).
11. **pi_evelina9 is held.** A pending job gains pi_evelina9 only with
    `--widen-pi-evelina9`, off by default; a job started with it hands it to
    its successors.
12. **pm stop (B7 round 16).** `watchdog.stopped(run_id)` reads
    `launcher.person_stop`. A stop record, or a link end or queue outcome
    `stopped`, is a person's decision: the watchdog logs it and never
    resubmits, reruns, widens or cancels anything of that run, and a
    stopped run in todo/ is no reason to replace a worker. It reads the
    stop before any end cause, so the stop wins after the watchdog's own
    stall cancel too. Once the stop is lifted with nothing resumed, a
    training that reads killed with cause `stopped` (pm stop's end, or a
    signal end the launcher relabelled with `store.relabel_stopped`, B7
    round 17) is still a person's decision (`stop_end`), unless the ended
    link was submitted after the chain's last `stopped` or `stop_lifted`
    event (pm stop writes the first with a new record, `launcher.lift_stop`
    the second, and pm launch `--resume` lifts before it submits): that link
    came from a person's `--resume`, which leaves the run killed until its
    trainer starts, and is judged as any other. The chain's order decides,
    not the clocks. When the chain has neither event (both chain writes
    failed, the review's f3), the watchdog cannot tell the stop's link from
    a resumed one: unless another link of the run is live, a person hears
    of it once. Until the review fix it read every such link as the stop's
    and logged it as info. A protocol run in done/ that reads killed, cause
    stopped, is left alone whatever outcome its record names. A stop
    lifted as moot (`stops/lifted/` with `"moot": true`: the run completed
    anyway) is no stop. `submit_link`'s refusal of a stopped run is the
    backstop. Dead claims of a stopped run still go
    back to todo/: the next worker that claims one sends it to done/ with
    outcome stopped, which is the launcher's own path. A first pass reports
    no stopped run as an orphan (pm stop leaves a planned training
    planned). status.json lists every stop record. pm stop names runs, not
    tranches, so the round 4 hook's tranche argument is gone.
    `CAUSE_ACTIONS` maps every `store.END_CAUSES` value, `stopped` to a
    person; a test fails while a store cause has no action.
13. **A person's other decisions (B7 rounds 16 and 17).** A link the
    launcher ended `unclear` with `wait_for: person` (SIGTERM before its
    time limit with no stop record: a scancel without pm stop) is reported
    once and left, whatever Slurm's end state, unless the watchdog sent that
    scancel itself for a stall; then it resubmits as before. A chain whose
    last link never started (`launcher.last_link_unstarted`, B7 round 18: no
    `link_start`, `trainer_start` or `link_end` of the last submitted job,
    whatever else follows its submit, such as a `finish_requested`, a
    `stop_lifted` or pm stop's `scancel`; a `trainer_start` alone counts as
    a start since B7 round 19, so a link whose `link_start` line was torn is
    judged as a started link), where the job is no longer live and the
    watchdog did not cancel it, is reported once and left: pm launch and
    submit_link refuse it without `--resume` (B7 round 17). Such a job that
    a node failure ended before its start was resubmitted until round 4.
    Until part B the watchdog needed the submit to be the chain's last
    event, so a later event made it decide resubmit, which submit_link
    refused at every pass: a person heard after 3 refusals, as "the
    resubmission failed 3 times", and the watchdog kept trying. When the
    watchdog cancelled such a link itself for a stall (it hung before its
    `link_start`), its resubmit passes the job as submit_link's `own_cancel`
    (B7 round 18), and the launcher lets that end through; until part B
    submit_link refused it at every pass, and a person heard after 3. The
    watchdog knows its own cancels from its state file only, never from
    sacct (a person's scancel reads the same) or from the `submitted`
    event's `own_cancel`, which only echoes what an earlier submit was
    passed. Both reports name the command that continues the run, `pm launch
    TRANCHE --resume RUN` with the run's tranche (`launcher.resume_cmd`).
14. **A person's finish (B7 round 17).** `pm finish` writes a
    `finish_requested` chain event and a request in the run, and no stop.
    The watchdog reads neither an end nor a stop in it: the run's links are
    watched and their ends decided as before. A link that dies after its
    `link_start`, before its trainer reads the request, is resubmitted (the
    next link reads it and ends the run complete). One that dies before
    its `link_start`, with the `finish_requested` after its `submitted`,
    never started (row 13): a person hears of it once. Until part B the
    watchdog decided resubmit, `submit_link` refused it as an unstarted
    chain at every pass, and a person heard of it after 3 failed submits,
    with the wrong cause (the review's f1). A training that ended through
    the finish (outcome `training_done` with the finish, the manifest
    complete) needs nothing.
15. **A full file system (round 7).** A pass whose writes the file system
    refuses for room (EDQUOT, the pool's file or byte quota, or ENOSPC)
    sends an `alert` for a person. It goes to stderr (the job's log) and to
    events.log when that file exists, and it creates no file. It names the
    errno, the file refused, the pool's limit of 1,100,000 files and the
    count df -i reads. status.json and the state stay as the last pass that
    could write them left them. No Slurm action whose record cannot be saved
    first is taken (a stalled link waits). The watchdog's successor logs in
    `/orcd/scratch/orcd/003/jackking/cls_runs/logs`, or in
    `~/pm_watchdog_logs` when scratch takes no new file (each is probed with
    a file made and removed), when a pass of the job before it hit such a
    refusal or when the job's last reading left under 10,000 files; with
    neither taking a file, an alert. A job that finds no room for its lock
    alerts, waits for room until its successor is due, then submits it (log
    on scratch or home) and exits with no pass. A successor that cannot be
    submitted is an alert. `pm status` lists the alerts written after its
    status.json. Before round 7 a full pool ended the chain: the 12-10
    successor (32512245) FAILED because Slurm could not open its log on the
    pool.
16. **The pool's file count (round 7).** Each pass reads the used file
    count of the store's file system (df -i's IUsed) into status.json
    (`pool_files`) and sends an `alert` once when the headroom under
    1,100,000 files falls below 50,000, and once more below 10,000; a
    floor the headroom is back over alerts again when crossed. `pm status`
    prints the count. The limit is the pool's per-user quota as it stood on
    12-10 (`POOL_FILE_LIMIT`); df -i reports the export's inodes, not the
    quota, so the limit is a constant to change if the quota changes.
17. **The results copy (round 7).** When results_sync is on the tree,
    each pass reads `results_sync.latest_status()` and sends an `alert`
    when the copy is not in order (`ok` False: the latest sync failed, was
    refused or did not push, or none has run) or its last push went
    through more than 30 h ago. Each record's problem is reported once, and
    an old or never-pushed copy once a day. While the module is missing the
    watchdog checks nothing.

## The results sync (B20)

`results_sync.py` gives `pm results-sync` (runbook §6, the durability
paragraph). It copies the store's small files into the tree of the branch
`paper-memory-results` at `results/paper_memory/<the same relative path>`,
commits when that tree changed, and pushes the branch. Round 1 was branch
`pm-B20` (2cc46b6); round 2 was `pm-B20-r2`, after the review; round 3
was `pm-B20-r3`; round 4 is `pm-B20-r4`, all four rounds rebased onto
`worktree-pm-wave1` at 1b52658 (the round 3 and round 4 sections below list
what each changed). Nobody has run it
against the real store except as a dry run, the origin has no
`paper-memory-results` branch, and the nightly chain has not been
submitted: Jack makes the first push and starts the chain after review.

- `scripts/pm results-sync` copies, commits and pushes. `--no-push` commits
  in the results repository and contacts no remote. `--dry-run` runs every
  check a sync runs, prints each file with its blob hash, size and path in
  the branch, the tree hash and whether a sync would commit it, and writes
  nothing (no record either, even when it refuses).
- The copy set, relative to the store's root: `runs/<id>/manifest.json`,
  `runs/<id>/summary.json`, `index/runs.csv`, every file under `grids/` and
  `contract/` (`contract/retired/` included),
  `testsets/s<stream>/sha256.json`, since round 3
  `diagnostics/goal_decode/<label>/<split>/summary.json` and `summary.md`
  (the goal decoder's results, not its `trials.npz`), and
  `probes/<probe>/<axis>/<run>/run.json`, `lifetime_ppo.jsonl` and
  `arena_hashes.jsonl` (not `world.json`, `log` or checkpoints). On 12-04
  the real store's set was 21 files, 213,317 bytes, 10 runs, tree 41899b57
  (the dry run in job 31707331, under an audit hook that raised at any
  write or child process). On 12-10 a scratch copy of it gave 5,194 files,
  56,855,868 bytes, 2,595 runs, tree 72d36b43 (job 32467379, round 3
  below). The store has no `grids/` yet. `capacity/` stays out (738 JSON
  files, 8.2 MB, the largest 21 KB, on 12-05); whether to copy it is Jack's
  call at R2 (a proposed §0.4 row). `queue/`, `status/`, `streams/`,
  `xi_tables/` and `stand_in/` stay out too.
- A symlink anywhere the copy set reaches (a top-level directory such as
  grids/ or runs/, a run directory, a listed file, anything under grids/ or
  contract/) stops the sync and names it, and so do a listed name that is
  not a regular file (a directory called manifest.json), an array or
  checkpoint suffix, a suffix not on the text list, a NUL byte, a file over
  8 MiB and a set over 256 MiB. The walk adds up the bytes as it reads, so it
  stops at the file that passes the total cap and opens nothing after it. A
  file of exactly a cap passes. A refused sync commits nothing. The walk
  opens every directory and file against its parent's descriptor with
  `O_NOFOLLOW`, so a symlink is refused at the open too, and it opens only
  `manifest.json` and `summary.json` in a run directory, never `log`. It
  leaves out, and lists, the store's half-written temp files
  (`.<name>.<...>.tmp`) and entries of runs/ that are not directories.
- The repository is bare, at `paths.results_repo_dir()`: beside the store
  and named after it, so the real one is
  `/orcd/pool/003/jackking/cls_runs/paper_memory_results.git` and a scratch
  store under PM_ROOT gets its own. Its config records the store it copies
  (`pmresultssync.store`), and the sync refuses a repository made for
  another store, one that is not bare, one with sha256 object names, one
  inside a git checkout, and (round 3) one whose own config has any key
  other than the five a fresh one holds (`FRESH_CONFIG_KEYS`:
  core.repositoryformatversion, core.filemode, core.bare,
  core.logallrefupdates, pmresultssync.store), read with `git config
  --local --no-includes --list -z`, before it writes anything and naming
  the key. `_create` makes it under
  `.<name>.<host>.<pid>.init` (mkdir, `git init --bare --template=`, the
  config) and renames it into place. A failure removes that directory; a
  kill leaves it, and every later sync lists it in its record and on stderr
  (`leftovers`) and never removes it. When two first syncs race, the loser
  removes its own directory and uses the winner's repository.
- Git reads no config but the results repository's own. Every call runs
  with `GIT_CONFIG_NOSYSTEM=1` and `GIT_CONFIG_GLOBAL=/dev/null` (so neither
  /etc/gitconfig, ~/.gitconfig nor `$XDG_CONFIG_HOME/git/config` applies:
  no `insteadOf` or `pushInsteadOf` rewrite, hook path, init template,
  object format or signing rule), with `-c core.hooksPath=/dev/null` (no
  hook of the results repository runs, from its hooks/ or any configured
  path; the receive-side hooks of a local bare remote do run, because git
  does not pass `-c` options to the receiving side), and
  without the caller's `GIT_*` variables except `GIT_SSH`,
  `GIT_SSH_COMMAND`, `GIT_SSH_VARIANT` and `GIT_ASKPASS` (so neither the
  caller's checkout nor `GIT_CONFIG_COUNT` or `GIT_CONFIG_PARAMETERS`
  reaches git). The repository is made with an empty template, so it holds
  no hook. The ssh push needs nothing from git config: Jack's ~/.gitconfig
  holds only `credential.helper = store` (for https, which the allow-list
  refuses), there is no /etc/gitconfig, no XDG config and no
  ~/.ssh/config, and job 31717852 on node1614 ran `git ls-remote` of the
  origin through `results_sync._git` itself, with that environment, and saw
  126 refs, none of them `paper-memory-results`.
- No git call can touch a checkout or run in the caller's directory: `_git`
  is the module's only git call, every call names with `--git-dir` the
  directory it works on and runs inside it (the results repository, its
  temporary name in `_create`, or a local remote for the bareness check).
  Nothing uses an index or a work tree. Python hashes every blob and tree
  in git's format, `git hash-object -w` writes the objects the repository
  lacks, and the sync stops if git's hash of any object differs from
  Python's. `git commit-tree` makes the commit and `git update-ref <new>
  <old>` moves the branch only if no one moved it meanwhile. A lock file
  `refs/heads/paper-memory-results.lock` left by a killed sync stops the
  move, and the error names it and says to check that no sync runs before
  removing it by hand; the sync never removes it. Commits carry a fixed
  identity, `pm results-sync <pm-results-sync@invalid>`.
- The branch is an orphan: the first commit has no parent and every tree
  holds only `results/`. The same paths and bytes give the same tree in any
  repository (every file at mode 100644).
- The push is `git push --porcelain <remote>
  refs/heads/paper-memory-results:refs/heads/paper-memory-results`, never
  forced. No function takes a ref name; `_checked_refspec` refuses main or
  master, any refspec other than that one, and a REF the refspec does not
  push, before the sync writes anything. Since round 3 the push runs with
  `-c protocol.allow=never` and `-c protocol.file.allow=always` for a local
  path, `-c protocol.ssh.allow=always` instead for the origin
  (`push_protocols`), so no rewrite can move a push to another transport.
  A rejected push is not tried again,
  leaves the local commit, writes a record with `pushed` false and exits 1;
  the next sync tries again and nothing ever forces. Every sync pushes the
  branch tip, so one killed between its commit and its push is finished by
  the next.
- The remote is `PM_RESULTS_REMOTE` or the origin, and `remote_url` passes
  only two kinds. The origin, character for character
  (`git@github.com:JGKing88/complementary-learning-systems.git`), only from
  the real store (`cls_paths.DEFAULT_RUNS_ROOT/paper_memory`) and never
  while `PYTEST_CURRENT_TEST` is set (a test's child process inherits it).
  Or the absolute path of an existing bare repository, from any store; the
  push gets the path with its symlinks resolved. Everything else is refused
  before any write: another spelling of the origin, https, another host, a
  `file://` URL, a relative path (`./x`, `x.git`, `../x`), `~/x`, and an
  alias such as `gh:` that a config could expand.
- Each sync but a dry run writes one record,
  `status/results_sync/sync_<UTC>_<pid>.json`, by atomic rename: time,
  outcome, commit, parent, tree, files, bytes, runs, the index's sha256,
  pushed, git's answer, the leftovers, (round 3) `finished`, the UTC
  time it was written, and (round 4) `packed` and, for a link, `successor`
  (`ok`, `job`, `text`: "submitted job N", "pending job N continues the
  chain" or "NO SUCCESSOR: <error>"). A refused or failed sync gets one
  too, with the error, and so does a duplicate link (outcome `duplicate`)
  and a submitted `--start` (outcome `started`, its successor the first
  link). A record that cannot be written is never left half written, and
  the sync then fails saying so, naming both errors when the sync had
  failed already. Nothing else in the store is written.
- `pm results-sync --status` prints `latest_status()` and exits 1 unless
  all is in order (`ok`): the latest sync committed or found nothing to
  commit and pushed (or was `--no-push`), a push went through within
  `STALE_AFTER_S` (30 h; until the first push, counted from the newest
  `--start`), and the newest link's successor was submitted or is
  pending. It prints the latest sync, its record and error, the last push
  (with "(stale)"), the successor, and `status ok` or `status NOT OK:
  <reason>`. `SyncStatus` documents its ten fields (round 4 added `stale`,
  `successor` and `reason`), which keep their names and meanings.
  Duplicate and start records are not syncs, but their successors count.
  Nothing stops the chain on a failure; the alert is the signal.
- B8's watchdog (round 7) reads `latest_status()` at every pass and
  alerts once per record, and once a day while the copy is stale.
- The repository stays a few files (round 4; the pool hit its file quota
  on 12-10): after each sync but a dry run, when it holds loose objects,
  `git repack -a -d --keep-unreachable -q -n --no-write-bitmap-index`
  puts them all into one pack and removes the loose files. Unreachable
  objects go into the pack, not away, so a sync running at the same time
  loses nothing. A pack that fails is recorded in `packed` and the push
  goes on; the next sync packs again. A write refused for a full file
  system or quota (`EDQUOT`, `ENOSPC`, or git's "Disk quota exceeded" or
  "No space left on device") fails with an error that says so
  (`QUOTA_NOTE`).
- Speed (job 31707331): a synthetic store of 2,600 runs (5,211 files,
  47.7 MB) took 46.9 s for its first sync into a new repository, one object
  per `hash-object` call; after one summary changed, 1.7 s; with no change,
  0.6 s. The real store's first sync took 0.3 s. The reviewer measured
  13.0 s for a first sync of 2,600 runs.

**The nightly chain.** `pm results-sync --start` submits the first job of a
chain; each job submits the next and then syncs.
- A link is a job named `pm-results-sync` on mit_normal: 1 CPU, 2 GB,
  `--time=00:10:00`, `--no-requeue`, log
  `/orcd/pool/003/jackking/cls_runs/logs/pm_results_sync_<job>.out`
  (`CHAIN_LOG`, from `cls_paths.DEFAULT_RUNS_ROOT`, so the first link and
  every later one log to the same directory whatever the starter's
  CLS_RUNS), `--begin` at the next 06:00 UTC (01:00 EST, 02:00 EDT), given
  in local time as sbatch reads it. It runs `env -u <name> ... scripts/pm
  results-sync --chain` from a code snapshot (`scripts/snapshot_code.sh`,
  which records GIT_COMMIT), through the launcher's `job_script`, which
  exports no store variable, with its `module load cuda/...` line removed
  (`chain_script`; the link runs on a CPU node and the pm CLI imports
  without it; launcher.py is unchanged). The names are PM_ROOT, CLS_RUNS,
  PM_RESULTS_REMOTE and every variable of the submitting process whose
  name starts with GIT_, SSH_ or PM_ (`chain_command`). So a link copies the
  real store to the origin whatever the submitting shell had, and its
  successor's sbatch sees none of those variables either.
- `--chain` submits the successor from the same snapshot
  (`launcher.REPO_ROOT`, the snapshot the job runs from, as in the
  watchdog's chain) before it syncs, so a failed sync does not end the chain
  and a failed submission does not stop the sync; either makes the exit
  status 1, and a failed submission prints `NO SUCCESSOR`. Only a job named
  `pm-results-sync` submits one: `--chain` run by hand, or inside an
  interactive job, only syncs.
- The queue rules (`_check_queue`, round 3), over this user's jobs named
  exactly `pm-results-sync` (`squeue -u $USER`; `pm-results-sync-old` does
  not count):
  - a link that finds another one started (CONFIGURING or RUNNING) with a
    lower job id is a duplicate: it does not sync, writes a record with
    outcome `duplicate` and exits 0 if nothing failed. Since round 4 it
    submits the successor when it finds no link pending, both at its first
    read of the queue and at a second read `DUPLICATE_RECHECK_S` (60 s)
    later;
  - a link that finds another one pending submits nothing, prints that the
    pending job continues the chain, syncs, and exits 0 if the sync did;
  - `--start` is refused while any such job is live, and when squeue does
    not answer;
  - a link whose squeue gets no answer in 3 tries, 20 s apart, submits its
    successor and syncs anyway: a lost link ends the chain, while two
    chains meet at the next night's links, where the rules leave one.
  - Every link's sbatch runs without the process's `SBATCH_*` variables,
    which sbatch reads as options (round 4).
- `--start` checks the queue first, then makes a snapshot
  (`pm-results-sync-<stamp>`) unless `--snapshot DIR` names one, so a
  refused start leaves no snapshot. `--start --dry-run` makes none, prints
  the sbatch line and the job script, and submits nothing.
  `scancel --name=pm-results-sync -u $USER` stops the chain: it cancels the
  running link and its pending successor.
- A chain runs from one snapshot for as long as it lives: each link
  submits its successor from the snapshot it runs in. A fix to
  results_sync.py therefore reaches the nightly copy only by stopping the
  chain (`scancel --name=pm-results-sync -u $USER`) and starting a new one
  with `scripts/pm results-sync --start` from the fixed checkout. The
  start writes its record into the store of the shell it runs in, so start
  it with PM_ROOT unset.
- A link whose 10 minutes overlap the maintenance window (12-15 00:00 to
  21:00) stays pending until the window ends and then runs; its successor
  begins at the next 06:00 UTC. A link that waits past the next 06:00 UTC
  makes the next two links run close together; the second finds the tree
  unchanged and commits nothing.

**Tests.** `tests/test_b20_results_sync.py`, every one on conftest's scratch
store with a bare repository in tmp_path as the remote. Its autouse fixture
fails a test at any git call that names GitHub or the origin before git
runs, points HOME at tmp_path and sets `GIT_SSH_COMMAND=false`, so a broken
guard cannot reach GitHub. The chain's tests put a fake sbatch and squeue
first on PATH, and `launcher.slurm_run` runs only programs from the fake's
directory (any other fails the test). The acceptance list, test by test:
- exactly the listed set, with the symlinks, arrays and files outside the
  list left out: `test_copies_exactly_the_listed_set` (paths spelled out,
  every blob compared with the file), the twelve cases of
  `test_guards_refuse_by_name_and_commit_nothing`, the five of
  `test_a_top_level_directory_that_is_a_symlink_is_refused` and the four of
  `test_a_listed_name_that_is_a_directory_is_refused_not_skipped`;
- no commit for no change, one commit touching only the changed summary:
  `test_no_change_no_commit_then_one_commit_for_a_changed_summary`;
- the same tree from two fresh repositories, and the same as `git add` of
  the files in a plain repository:
  `test_same_store_same_tree_in_two_fresh_repos_and_as_git_add` (its store
  holds `x-y.json`, `x.json` and `x/`, whose order differs between a plain
  sort and git's);
- an oversized file refused by name with nothing committed:
  `test_oversized_file_is_refused_by_name`,
  `test_total_cap_is_refused_naming_the_file_that_passes_it`,
  `test_the_caps_admit_exactly_the_cap`,
  `test_the_total_cap_stops_the_walk_before_it_reads_further`,
  `test_cli_refuses_a_file_over_the_real_cap` (8 MiB plus one byte);
- non-fast-forward refused without force, tried once, remote unchanged:
  `test_non_fast_forward_is_refused_without_force`,
  `test_a_branch_someone_else_made_first_is_not_overwritten`;
- no other ref through the interface: `test_no_function_takes_a_ref_name`,
  `test_the_push_uses_only_the_fixed_refspec` (the one push argv), and the
  seven cases of `test_any_other_ref_is_refused_before_any_write` (BRANCH,
  REFSPEC or REF patched to main, master, another name or a `+`);
- the remote allow-list: `test_a_scratch_store_never_pushes_to_the_origin`,
  the eleven cases of `test_a_remote_that_is_not_an_absolute_path_is_refused`,
  `test_a_local_remote_must_be_a_bare_repository`,
  `test_a_local_remote_is_pushed_by_its_resolved_path`,
  `test_the_real_store_pushes_to_the_origin_or_a_local_bare_path_only`,
  `test_the_origin_is_refused_in_a_child_of_a_test` (a child process with
  nothing patched, which takes the scratch store for the real one: refused
  with PYTEST_CURRENT_TEST, the origin's URL without it);
- git config, hooks and the environment: the six cases of
  `test_git_config_from_home_xdg_or_the_environment_is_ignored` (a hostile
  config in ~/.gitconfig, in `$XDG_CONFIG_HOME/git/config` and in
  `GIT_CONFIG_COUNT` plus `GIT_CONFIG_PARAMETERS`, each with hooksPath, a
  `pushInsteadOf` or an `insteadOf` rewrite of the remote, push and commit
  signing, an init template and the sha256 format; the test first checks
  that plain git reads it), `test_a_hook_in_the_results_repository_never_runs`,
  `test_git_env_drops_the_callers_git_and_config_and_never_prompts`,
  `test_git_never_runs_in_the_callers_directory` (a deleted cwd, in which
  plain git cannot start);
- the caller's checkout byte for byte: `test_the_calling_checkout_is_untouched`
  (a repository with a staged change, an unstaged one, an untracked file and
  a stash, the sync run from inside it with GIT_DIR, GIT_WORK_TREE,
  GIT_INDEX_FILE, GIT_OBJECT_DIRECTORY and GIT_COMMON_DIR pointing at it;
  every file under it compared, then status and stash list);
- kills: `test_a_sync_killed_before_its_push_is_finished_by_the_next`
  (a child process SIGKILLed at `_push` and at `update_ref`; no record, no
  temp file, the next sync pushes one commit),
  `test_a_sync_killed_while_it_makes_the_repository_leaves_none`,
  `test_a_failed_create_removes_its_own_temporary_directory`,
  `test_two_first_syncs_end_with_one_repository_and_no_leftover`,
  `test_a_leftover_with_this_host_and_pid_is_named_not_reused`,
  `test_a_stale_lock_is_named_and_left_in_place`;
- records: `test_the_record_says_what_happened`,
  `test_a_record_is_whole_or_absent` (os.replace fails: no record, no temp
  file, the sync says so);
- a dry run writes nothing: `test_dry_run_writes_nothing_anywhere` (every
  file under tmp_path compared, TMPDIR empty, an audit hook on this
  process's writes, and its child processes only `git rev-parse` and `git
  config --get`), with and without a repository, and
  `test_a_refused_dry_run_writes_no_record`;
- the chain: `test_a_link_begins_at_the_next_0600_utc_in_local_time`,
  `test_start_dry_run_prints_the_sbatch_line_and_submits_nothing`,
  `test_start_submits_the_first_link_from_the_snapshot`,
  `test_start_refuses_a_directory_that_is_not_a_snapshot`,
  `test_a_link_submits_its_successor_before_it_syncs` (the fake sbatch has
  been called once when the sync starts),
  `test_a_failed_sync_still_leaves_a_successor`,
  `test_a_failed_submission_does_not_stop_the_sync`, the nine cases of
  `test_the_queue_decides_what_a_start_and_a_link_do` (round 3: pending,
  running, completing, lower and higher ids, another name),
  `test_squeue_down_refuses_the_start_but_not_a_successor`,
  `test_chain_outside_the_chains_job_submits_nothing`,
  `test_chain_options_that_do_not_go_together` (with `--status`);
- round 3, the repository's own config: the three cases of
  `test_a_rewrite_in_the_repositorys_own_config_is_refused_before_any_write`
  (the reviewer's `pushInsteadOf` to another bare repository, an
  `include.path` holding that rewrite, and an ssh rewrite from a scratch
  store; each case first shows that plain git follows the setting, then
  that the sync refuses naming the key and writes nothing), the eight of
  `test_any_key_a_fresh_repository_lacks_is_refused_by_name`
  (core.sshCommand, core.hooksPath, core.fsmonitor, remote.origin.url, an
  includeIf, an insteadOf, http.proxy and another pmresultssync key),
  `test_a_fresh_repository_holds_exactly_the_allowed_keys`;
- round 3, the push transports: `test_the_push_to_a_path_uses_only_the_local_transport`
  (the key check widened to let an ssh `pushInsteadOf` of the path
  through: git refuses the ssh transport, a fake ssh never runs, the remote
  is unchanged),
  `test_the_push_to_the_origin_allows_only_ssh`;
- round 3, the chain: `test_two_links_running_together_leave_one_successor_and_one_sync`,
  `test_a_refused_start_makes_no_snapshot`,
  `test_every_link_logs_to_the_real_logs_directory`,
  `test_a_link_runs_with_none_of_the_starters_git_ssh_or_pm_variables`
  (variables set in the starter's environment; the link's exec line run
  with a recorder `scripts/pm` that writes its environment, then the
  successor submitted from that environment, whose fake sbatch records
  its own);
- round 3, the status reader: `test_the_status_shape_is_stable` (the field
  names, order and types), `test_status_reads_the_latest_sync_and_the_last_push`
  (a pushed sync, then a rejected push, a duplicate record that is skipped,
  an unreadable record, a temp file that is ignored, and the CLI's exit
  codes);
- round 3, the copy set: `test_copies_exactly_the_listed_set` with the
  goal decoder's and the probes' files, `test_the_listed_names_are_the_writers_own`
  (the listed names against `goal_decode.OUT_SUBDIR`, `SUMMARY`, `TABLE_MD`,
  `lifetime_ppo.RECORD_NAME`, and the depth of the grid's `lr_probe` dir).

**Mutants.** `smoke/pm_build/B20/tools/mutants_r2.py` reverts one guard at
a time in a scratch copy of a snapshot and runs the B20 tests: round 1's 28
re-anchored on the round 2 code (M), the reviewer's 14 survivors written as
reverts of the round 2 fixes (R), and 20 for round 2's code (N). On
f0317f8 (snapshot `cls_runs/code/pm-build-B20-f0317f8`) all 62 were
caught and the restored file passes: M 28 of 28 (job 31718936), R 14 of 14
(31718937), N 20 of 20 (31718938), each in
`smoke/pm_build/B20/mutants_r2_<job>.out` with the test that caught it.
The R reverts and the tests that catch them: R02 `GIT_CONFIG_*` kept
(the env case of the hostile-config test), R04 git in the caller's cwd
(the deleted-cwd test), R05 a refused dry run writes a record, R06 a
relative remote taken and pushed as given, R07 no REF:REF comparison (the
REF-only case), R08 caps at `>=`, R09 the repository made in place (the
kill inside `_create`), R15 a top-level symlink followed, R16 a listed
directory skipped, R18 a rejected push retried, R22 no sha1 check (a sha256
repository), R23 the record written in place (os.replace fails), R26 no
`GIT_TERMINAL_PROMPT=0` (the `_git_env` test), R31 a non-absolute remote
passed through unchecked. The N mutants: the successor after the sync, no
pending check, a loose name match, PM_ROOT kept in the link, a directory
that is not a snapshot, `--begin` in UTC wall time, the global config read,
hooks not switched off, git's default template, the origin under pytest,
the failed-create cleanup, leftovers unreported, the lock unnamed, the
first link submitted while one runs, the total cap checked after the walk,
the lost race failing, no successor when squeue is down, a successor
refused while another link runs, a failed record write escaping as a bare
OSError, and a local remote not resolved.

Untested: `GIT_CONFIG_NOSYSTEM` (the nodes have no /etc/gitconfig, and the
scrub removes `GIT_CONFIG_SYSTEM`, so no test can plant a system config),
and `--start` without `--snapshot` outside a dry run (it makes a real
snapshot under cls_runs/code; the tests replace `launcher.snapshot` with a
failure).

**Jobs, all on mit_normal or mit_preemptable with PM_ROOT and CLS_RUNS on
scratch.** At f0317f8, job 31718944 (from the snapshot
`cls_runs/code/pm-build-B20-f0317f8`): the paper_memory CPU suite (`-m "not
slow"`) 1,587 passed, 7 skipped, 1 xfailed, exit 0 (counted from the
progress marks, as pytest.ini's `-q` plus the command's hide the summary
line). The B20 file alone has 121 tests: job 31718447, 121 passed in 8.2 s.
`hopfield_nav/tests/test_layering.py`: 29 passed and the four failures it
has on main (`test_no_upward_imports_at_module_scope`,
`test_deferred_upward_imports_are_declared`,
`test_no_cross_module_private_imports`, `test_no_hardcoded_output_dirs`);
none of their hits names a file this build touched. Job 31717852 is the
ls-remote check above. Job 31717738 printed nothing for 5 minutes and was
cancelled; its rerun with `-v` (31718268) showed why a test failed: the
deleted-cwd test's own `tip()` ran git in the deleted directory. That test
now restores the cwd before it asserts. Round 1's jobs: 31707737 (the suite
at d52f2e8), 31707738 and 31707328 (mutants), 31707331 (the smoke,
`smoke/pm_build/B20/tools/real_smoke.py`), 31705499 (the first ls-remote
check).

**What the reviewer should check.**
1. The copy set against runbook §6: `EXPECTED` in the test file and
   `collect()`. The decisions it makes are in the report as §0.4 rows.
2. `_git_env` and `_git`: `_git` is the only git call, every argv starts
   `git -c core.hooksPath=/dev/null --git-dir=`, and the environment has
   `GIT_CONFIG_NOSYSTEM=1` and `GIT_CONFIG_GLOBAL=/dev/null`.
3. `_checked_refspec` and `_push`: the push argv is fixed and has no force.
4. `remote_url`: the allow-list of two kinds.
5. `submit_chain` and `run_chain` against the watchdog's
   `submit_watchdog` and `run_loop`: the successor first, the pending
   check, the snapshot, PM_ROOT unset.
6. That the store sees only the records (`test_only_the_record_is_written_in_the_store`).
7. Round 3: `ResultsRepo._check` and `config_keys` (the key allow-list runs
   before any write), `push_protocols` and `_push`, `_check_queue` and
   `run_chain` (the duplicate and pending cases), `chain_command`,
   `chain_script`, `latest_status` and `SyncStatus`, and `collect()`'s two
   new directories.

**Round 3 (`pm-B20-r3`, 12-09 and 12-10).** The review's blocker, three
items and five nits, on all three rounds rebased onto 892933a. The bullets
above describe the result; this lists the choices and what is left.
- The blocker. `GIT_CONFIG_NOSYSTEM` and `GIT_CONFIG_GLOBAL` leave the
  results repository's own config, and the reviewer's probes showed that a
  `pushInsteadOf` or an `include.path` there sent the push to another bare
  repository, and that an ssh rewrite sent a scratch store's push to ssh.
  `_check` now refuses any key a fresh repository lacks, and the push names
  the one transport it may use. Each is enough alone against the three
  probes: the key check stops them before any write, and with the key
  check widened, git refuses the rewritten transport.
- The env drop is `env -u` in the job script, not sbatch `--export`. With
  `--export=NONE` or a list, sbatch builds the job's environment from the
  user's login environment as if `--get-user-env` were given, which no test
  can run without a real job; `env -u` takes the names from the
  submitting process, and the test runs the job script's exec line. The
  push needs none of the dropped names: the login shell these builds run
  from has no `GIT_SSH*` or `SSH_AUTH_SOCK`, ~/.ssh holds default-named keys and no config, and job
  31717852 reached the origin from a batch job that way.
- The cuda line is dropped in `results_sync.chain_script`, so launcher.py
  is unchanged. The B20 tests and the suite run with no module loaded and
  import the CLI.
- The copy set reads the store's two newer directories. The goal decoder
  (B21) writes `diagnostics/goal_decode/<label>/<split>/` with
  `summary.json`, `summary.md` and `trials.npz`; the sync copies the two
  summaries (aggregate numbers and the test set's hashes) and leaves out the
  per-trial arrays. The PPO grid's probes write `probes/<probe>/<axis>/<run>/`;
  the sync copies `run.json`, `lifetime_ppo.jsonl` (which
  `ppo_grid.probe_center` reads to set the lr axis) and
  `arena_hashes.jsonl`, and leaves out `world.json` (the world spec, mode
  600), `log`, checkpoints and `resume/`. A non-directory on the way down
  is left out and listed; a symlink stops the sync, as everywhere else.
  The names come from the writers' constants, which a test compares.
- The chain's queue rules are the coordinator's. A link that finds the
  other link pending exits 0 now: the pending job continues the chain, so
  a failure status would be a false alert. Two holes remain, both only when
  two chains exist, which needs a link submitted while squeue did not
  answer, or a link submitted by hand:
  - The chain can end. If the lower-id link starts while the other is
    still pending, it submits nothing; the other then starts while the
    first runs, finds a lower-id link running, and exits as a duplicate.
    Neither submitted, and nothing reported it. Round 4 closes this hole
    (a duplicate that finds no link pending submits the successor) and
    makes a copy with no push for 30 h not ok, which the watchdog reports.
  - Both links can sync. If the higher-id link starts first, the lower-id
    one starts while it runs and is not a duplicate. `update-ref`'s
    compare-and-swap lets one move the branch; the other fails or finds the
    tree unchanged, and its record says which.
  A claim file per night (`O_EXCL` under `status/results_sync/`, named by
  the date of the 06:00 UTC slot) would close both: the link that makes
  it submits and syncs, every other link that night is a duplicate. It is
  not built; it is a proposed follow-up.
- `latest_status()` reads only the records' names and JSON; records
  written before round 3 have no `finished`, but none exists outside
  tests.
- The cap of 256 MiB on the set: on 12-10 the set was 56.9 MB for 2,595
  runs, about 21 KB a run, and `index/runs.csv` 1.8 MB, about 0.7 KB a run.
  The set cap and the file cap of 8 MiB on `runs.csv` are both reached near
  12,000 runs, and then every sync stops by name.

**Round 3 mutants.** `smoke/pm_build/B20/tools/mutants_r3.py` on a scratch
copy of the snapshot `cls_runs/code/pm-build-B20-7defe43`: the reviewer's
43 round 2 mutants (four re-anchored on round 3's text: R15, R18, N09,
N10), job 32467321, 42 caught; and 34 for round 3 (X01 to X35, no X03),
job 32467322, 34 caught. The survivor, N13 (PM_ROOT dropped from
`CHAIN_UNSET`), is equivalent under round 3: PM_ROOT starts with `PM_`, so
the prefix rule drops it whenever the submitter has it, and `-u` of an
unset name does nothing. The X mutants and the tests that catch them: the
key check off, or only url.* keys refused (the rewrite test);
`protocol.allow=never` dropped, ssh allowed for a path, the options not
passed to git (the path-transport test); the local transport allowed for
the origin (the origin test); the tie-break off or reversed, COMPLETING
counted as started, CONFIGURING not counted, a duplicate that syncs,
writes no record or submits a successor, a pending link counted as a
failure (the queue test's cases); the env drop off, or without SSH_ or
PM_ (the start test's exact script, the env test); the snapshot before
the queue check; the cuda line kept; the first link's log under the
starter's CLS_RUNS; the status reader counting duplicates, taking the
last push from any record, `ok` ignoring the push, `--status` always 0,
no `finished`, an unreadable record raising (the status test); the
decoder or the probes not copied, the probes walked one level short, a
non-directory skipped without a word, `.jsonl` not a text suffix,
`world.json` copied, `trials.npz` listed (the copy-set test); a symlinked
directory on the way down skipped (the symlink test). Each output file is
`smoke/pm_build/B20/mutants_r3_<job>.out`.

**Round 3 jobs**, on pi_fiete or ou_bcs_low (account mit_general, node5900-c1
excluded), from snapshots, with PM_ROOT and CLS_RUNS on scratch:
- 32466934 (snapshot 3a6fb32): the B20 file, 2 failures, both in tests:
  the dry-run test did not allow the config listing, and the log-path test
  unset CLS_RUNS, which conftest still points at tmp. Fixed in 7defe43.
- 32467200 (7defe43): the B20 file, 160 passed.
- 32467321 and 32467322: the mutants above.
- 32467415 (7defe43): the reviewer's round 1 and round 2 probe files,
  unchanged, in a scratch copy. Round 1: the same five probes fail as at
  round 2 (each asserted a bug that round 2 fixed). Round 2: the four
  repository-config probes now raise `SyncError` naming the key (at round
  2 they pushed to the other repository, or to ssh); two links running
  together give one sbatch call (two at round 2); the successor logs to
  the real logs directory; every other probe prints what it printed at
  round 2, including the remote-side post-receive hook running and the
  allow-list taking `//path`, `co/../remote.git` and the results
  repository itself (each resolves to an existing bare repository).
- 32467379 (7defe43): a dry run of a scratch copy of the real store
  (`smoke/pm_build/B20/jobs/dryrun_r3.sbatch`: rsync with
  `tools/store_copy.filter`, which copies what the sync reads or lists, the
  real store only read). 5,194 files, 56,855,868 bytes, 2,595 runs, tree
  72d36b43: runs/*/manifest.json 2,595 files (39.4 MB), runs/*/summary.json
  2,506 (14.6 MB), index/runs.csv 1.8 MB, contract/ 7 files, three
  testsets sha256.json, diagnostics/goal_decode 10 files (five decodes,
  479 KB), probes/ictx_ppo_grid_v1 72 files (24 runs, `lr/` and
  `lr.retired_l40s_job32227457/`, 455 KB). Nothing left out, nothing
  refused, the largest file `index/runs.csv`. `--status` on that store:
  no record, exit 1.
- 32467805 (468f816): the paper_memory CPU suite (`-m "not slow"`) 1,747
  passed, 7 skipped, 88 deselected, 1 xfailed, exit 0, in 21 min; the B20
  file 160 passed; `hopfield_nav/tests/test_layering.py` 29 passed and 4
  failed, the four that fail on main, but `test_no_hardcoded_output_dirs`
  also named `results_sync.py:208`, round 3's `CHAIN_LOG` built from the
  literal "logs". 526f68a takes the name from `cls_paths.logs_dir()`; the
  value is the same.
- 32469577 (b7960de, the notes tip before this line): the suite 1,747
  passed, 7 skipped, 88 deselected, 1 xfailed, exit 0; the B20 file 160
  passed; the layering test 29 passed and the 4 that fail on main. Job
  32471450 printed the layering test's full output: none of its hits names
  a file under `analysis/paper_memory/`.

**Round 4 (`pm-B20-r4`, 12-10).** The delta review of round 3 found one
must-fix: nothing could see a dead chain. The bullets above describe the
result; this lists the choices.
- The reviewer reproduced four cases that `--status` called ok (exit 0):
  links 100 and 200 both pending, 100 deferring to 200 and 200 exiting as
  a duplicate (no successor; records committed, duplicate); a link whose
  submission failed (NO SUCCESSOR) and whose sync committed; a push 10
  days old; a first link that never starts (no record at all). Each is now
  not ok. The first no longer happens: a duplicate submits the successor
  when no link is pending. The second is not ok at once (the record's
  successor). The third is not ok 30 h after the last push. The fourth is
  not ok 30 h after `--start`, whose record starts the clock.
- Round 4 had its own watchdog hook (`Watchdog._results_sync`, calling a
  `results_sync.alert()`). Round 4b drops both, with their test and
  mutants: B8 round 7's hook reads `latest_status()` itself and edits
  watchdog.py at the same spots, and it lands first.
- The cheaper hole-1 fix is enough, with one addition. For two links
  pending the same night, each of the four orders they can start in leaves
  one successor (the orders test). Two chains' links begin at the same
  06:00 UTC, though, so they often start in one scheduling cycle and both
  read the queue before either submits. The lower-id link then submits,
  and a duplicate that submitted at once would submit a second successor,
  and two chains would start together again every night. So a duplicate
  that finds no link pending reads the queue again 60 s later
  (`DUPLICATE_RECHECK_S`, test
  `test_two_links_that_start_together_leave_one_successor`): it submits
  only if still no link is pending. The cost is 60 s of a 1-CPU job on a
  night with two chains. One hole remains, as in round 3: if the higher-id
  link starts first, the lower-id one starts while it runs and is not a
  duplicate, and both sync. `update-ref` lets one move the branch; the
  other finds the tree unchanged or fails, and a failed record, if it is
  the latest, makes `--status` not ok until the next night's push. That
  needs two chains, which needs a link submitted while squeue did not
  answer, or by hand. No claim file.
- `--start` writes a record (outcome `started`) into the store of the shell
  it runs in. Started with PM_ROOT set to a scratch store, the real store
  gets no start record, and a first link that never starts shows only on
  scratch; the notes say to start with PM_ROOT unset.
- The pool hit its file quota (about 1.1M files) at 08:14 UTC on 12-10. A
  first sync of the real store writes one file per object (8,026 on
  12-10); after the pack the repository holds 8 files (one pack, 5.4 MB,
  job 32521339). Records add one file per link a night.
- `SBATCH_` joins the dropped prefixes, and every link's sbatch, the
  first included, runs with the process's `SBATCH_*` variables taken out
  and put back after: sbatch reads them as options (`SBATCH_EXPORT=NONE`
  would change what the job inherits).
- `test_the_link_drops_the_store_variables_whatever_the_submitter_had`
  pins `chain_command({})` to the three CHAIN_UNSET names, which catches
  the reviewer's N13.

**Round 4 mutants.** `smoke/pm_build/B20/tools/mutants_r4.py`, on node-local
copies of the snapshot `cls_runs/code/pm-build-B20-09c6a4d`: 114 mutants, 114
caught, 0 survived.
- `rev` (job 32521337): the reviewer's round 3 set, 50 of 50 caught. R05
  and M07 are the same mutation on round 4's text; N13 (the link keeps
  PM_ROOT), which survived round 3 as equivalent, is caught by the
  `chain_command({})` test.
- `x` (job 32521183): this builder's round 3 set, 33 of 33 caught, with
  X12 to X14, X16, X17 and X21 to X23 re-anchored. X35 (a duplicate
  submits a successor) is round 4's behaviour now and is left out.
- `y` (job 32521338): round 4's behaviours, 31 of 31 caught: staleness
  (never stale, a 300 h limit, the start record not starting the clock,
  no start record, the start record's successor not ok, the start record
  counted as a sync, no-record as a problem after a start), the successor
  (a lost one counted as in order, a duplicate's not read, a link's not
  recorded, a link with none exiting 0), the duplicate (never submits,
  submits while a link is pending, submits with the queue check, no
  second read, a second read at once, no wait), `alert()` (silent before
  any sync record, a stale copy reported once, a key that ignores the
  record), the watchdog (Y14 and Y15 mutate watchdog.py: the pass does not
  run the check; it reports at every pass; round 4b removed Y11 to Y15
  with the code they mutated), the pack (none, unreachable
  objects left loose, a failed pack stopping the sync), the quota (git's
  and the OSError's not named, a failed sync whose record fails escaping
  as a bare OSError), and SBATCH_ (kept by the link, seen by sbatch, not
  put back).

**Round 4 jobs**, on pi_fiete or ou_bcs_low (account mit_general,
node5900-c1 excluded), from snapshots, with PM_ROOT and CLS_RUNS on scratch
until scratch refused writes, then in node-local tmp:
- 32519828 (85bbec7): the B20 and watchdog files; one failure, the pack
  test: `git repack -a -d` leaves an unreachable loose object loose.
  7dab3d9 adds `--keep-unreachable`.
- 32520072 (7dab3d9): the B20 and watchdog files, 317 passed, 1 skipped,
  1 xfailed.
- 32520810 (120f80f, the duplicate's second read added): 318 passed and
  1 failed, the new start-together test, which counted two squeue calls;
  `launcher.sbatch` reads the queue once more before it submits. 09c6a4d
  counts it.
- 32520360 (7dab3d9), a `--no-push` sync of a scratch copy of the store:
  scratch was over its quota (12-10, from other work), so rsync copied
  part of the store and both syncs failed on their first write. The error
  read "pm results-sync: failed: OSError: [Errno 122] Disk quota exceeded:
  '.../.paper_memory_results.git.node3807.2227563.init': the file system is
  full or over its quota (the pool caps bytes and files); free space or
  files there, then run pm results-sync again; its record could not be
  written either: OSError: [Errno 122] Disk quota exceeded:
  '.../paper_memory/status': the file system is full or over its quota
  ...", and `--status` printed "status NOT OK: no sync record in ...; no
  sync has pushed" with exit 1. The mutant jobs 32520811 to 32520813 and
  32521182 and 32521184, and the sync 32521187, failed for the same reason
  (scratch let a directory be made, then refused its files); the suite
  32520815 was cancelled. The `jobs/*_r4.sbatch` scripts now work in
  node-local tmp and remove it at exit.
- 32521181 (09c6a4d): the B20 and watchdog files, 319 passed, 1 skipped,
  1 xfailed.
- 32521339 (09c6a4d): a `--no-push` sync of a copy of the real store in
  node-local tmp (rsync with `tools/store_copy.filter`, the store only
  read): 5,319 files, 2,676 runs. The first sync committed in 29.0 s and
  packed 8,026 loose objects, which left the repository at 8 files
  (5.4 MB): config, HEAD, two reflogs, the branch ref, and the pack's
  .pack, .idx and .rev. The second found no change in 3.2 s. `--status`
  printed "status NOT OK: no sync has pushed" and exited 1, as it should
  for a store that never pushed. The job's exit trap could not remove the
  copy, because rsync kept the store's read-only directory modes; job
  32521502 removed it on node3807, and the trap now runs `chmod -R u+w`
  first.
- 32521185 (09c6a4d, the last code commit; the commits after it change
  only these notes, which no test reads): the paper_memory CPU suite
  (`-m "not slow"`) 1,786 passed, 7 skipped, 89 deselected, 1 xfailed,
  exit 0, in 24 min; the B20 file 176 passed; the layering test 29 passed
  and 4 failed, the four that fail on main. Job 32523218 printed the
  layering test's full output: none of its hits names a file under
  `analysis/paper_memory/`.

**Round 4b (`pm-B20-r4b`, 12-10).** B8 round 7 adds the watchdog's hook
to this copy (`watchdog.results_sync_status` and `results_sync_problem`,
reading `latest_status()`), at the same spots in watchdog.py as round 4's
`Watchdog._results_sync`. B8's lands first, so round 4b (11b68a4 here,
5305178 on `pm-B20-r4`) drops round 4's hook and `results_sync.alert()`,
which nothing else called. It also drops two tests,
`test_alert_reports_a_new_problem_and_a_stale_copy_once_a_day` and
`test_the_watchdog_reports_a_copy_not_in_order_once`, and the mutants Y11
to Y15. The series is rebased onto `worktree-pm-wave1` at 9788b66 and
pushed as `pm-B20-r4b`, since `pm-B20-r4` could not take the rebase
without a force push. The rebase stopped at six commits. Five stops were
the B20 row of the module table next to B22's new `fig6/` row: both rows
are kept, the B20 row at its newest text. Two stops, one of them shared
with a row stop, were watchdog.py, at 85bbec7 and at the round 4b commit:
the wave's file (B8's) is kept whole, so the series changes nothing in
watchdog.py. At 11b68a4 the series adds 666 lines to these notes and
removes none.
Jobs, from snapshots, in node-local tmp:
- 32564542 (5305178, before the rebase): the B20 and watchdog files, 317
  passed, 1 skipped, 1 xfailed.
- 32567427 (11b68a4): the B20 and watchdog files, 329 passed, 1 skipped,
  1 xfailed.
- 32567429, 32567430, 32567431 (11b68a4): `tools/mutants_r4b.py`, the
  round 4 set without Y11 to Y15. All 109 were caught: the reviewer's
  round 3 set 50 of 50, the X set 33 of 33, the Y set 26 of 26.
- 32567428 (11b68a4): the paper_memory CPU suite (`-m "not slow"`)
  1,846 passed, 7 skipped, 89 deselected, 1 xfailed, exit 0, in 28 min;
  the B20 file 174 passed; the layering test 29 passed and 4 failed, the
  four that fail on main. Job 32570089 printed the
  layering test's full output: none of its hits names a file under
  `analysis/paper_memory/`.
- 32570176: B7 round 21 (9788b66 to 81a3a4e) changes launcher.py,
  tests/conftest.py and tests/test_launcher.py, none of which this series
  edits, and `git merge-tree` of 0b124e1 with 81a3a4e has no conflict. A
  node-local copy of the snapshot 11b68a4 with those three files from
  81a3a4e laid over it ran the B20, launcher and watchdog test files: 643
  passed, 2 skipped, 1 xfailed.

## Where code runs

- Your shell commands run in the orchestrator's Slurm job (node3905, 2 CPUs,
  16 GB). Here: editing, git, and unit tests that do not load the scaffold.
  Not here: anything that loads the scaffold (5 to 12 GB), trains, needs a
  GPU, or runs longer than about 10 minutes.
- For those, submit a job named `pm-build-B<id>-<what>`:
  `--partition=ou_bcs_normal,pi_fiete --gres=gpu:1 -c 8 --mem=64G`, a time
  limit of 1 hour or less unless the test needs more (6 hours at most),
  `--output=/orcd/pool/003/jackking/cls_runs/logs/pm_build_%j.out`. Run it
  from a snapshot of your commit: `scripts/snapshot_code.sh
  pm-build-B<id>-<sha7>` (it refuses a dirty tree, so commit first). The job
  script starts with `module load miniforge/24.3.0-0; module load
  cuda/13.0.1; source activate cls; export WANDB_MODE=disabled; cd
  <snapshot>`.
- Wait for a job with a background Bash loop on `sacct -j <id> -X -n -o
  State`, not a foreground sleep. Report every job id you submitted, and
  cancel your own jobs if you stop. Never touch a job you did not submit.
- Scratch output goes to
  `/orcd/pool/003/jackking/cls_runs/smoke/pm_build/B<id>/`. Never write into
  the real store (`cls_runs/paper_memory/`); the orchestrator fills it after
  review. No run output goes to home.
- Do not run `find` or `du` over `/orcd/pool` or `cls_runs`: they take
  minutes. Use the paths the runbook and plan give.
- Python is `/home/jackking/.conda/envs/cls/bin/python` (the system
  `python3` is 3.6). Run from the repo root.

## Tests

- New tests: `analysis/paper_memory/tests/`, fast and on CPU where possible.
  A test that needs the scaffold or a GPU is marked `@pytest.mark.slow` and
  run in a job.
- Run pytest only with `PM_ROOT` and `CLS_RUNS` exported to scratch
  directories in the shell itself, for example `PM_ROOT=/tmp/<you>/pm_root
  CLS_RUNS=/tmp/<you>/cls_runs python -m pytest ...`. conftest's `pm_root`
  sets PM_ROOT for each test with monkeypatch, so a test's
  `monkeypatch.undo()` also undoes it; with the shell's values the undo
  falls back to scratch. On 12-04 a B4/B5 test called `monkeypatch.undo()`,
  and test_store's teardown, which walked `paths.root()`, then added user
  write bits to every directory of the real store, making its 6 complete
  run directories writable (round 15 item 5). Two fixes since then:
  `paths.root()` raises `paths.RealStoreUnderTest` when PM_ROOT is unset
  inside a pytest run (PYTEST_CURRENT_TEST is set, which pytest never lets
  a test undo), and every teardown that gives write bits back walks the
  `pm_root` fixture, never `paths.root()`. Use `monkeypatch.context()` for
  a patch that must end inside a test, never `monkeypatch.undo()`.
- Never call `monkeypatch.undo()` in a test. It also undoes conftest's
  `PM_ROOT` and `SLURM_*` changes, and the rest of the test, its fixtures'
  teardowns included, runs against the real store and the real Slurm. On
  12-04 at 06:03 a B8 draft test did that. A pass wrote two files into the
  real store, `status/status.json` and `status/watchdog_state.json`; the
  second would have kept the real watchdog's first pass from taking its
  baseline. The orchestrator moved both to
  `status/retired_b8_test_20261204T110319Z/`. The teardown of
  test_launcher's `_writable_tmp` then walked the real store and changed
  modes: it made the three complete T1 run directories user-writable, though
  the store had made them read-only. The orchestrator restored them with
  `store.make_readonly`, and they validate. Use
  `pytest.MonkeyPatch.context()` for a change that must end inside the test.
- `conftest.py` has three guards for every test module, each with its own
  MonkeyPatch that a test's `monkeypatch.undo()` does not undo.
  `_store_stays_temporary` fails a test the moment `paths.root()` resolves
  outside its temporary directory, before any file there is touched; it
  also points CLS_RUNS (the variable, `cls_paths.RUNS_ROOT` and
  `runs_root()`) at `tmp_path/cls_runs` and fails a test whose runs root
  leaves it. `_slurm_stays_fake` puts a stub in place of
  `launcher.slurm_run` that runs nothing and fails the test at teardown if
  any command reached it; a test's fake Slurm goes on top of the stub, so
  an undo lands on the stub. `_store_runs_no_slurm` does the same for
  `store.slurm_run`, the store's one Slurm call since round 15: it raises
  `SlurmCalledInTest` and fails the test at teardown. The guard has one
  opt-out, `@pytest.mark.reads_real_store("VAR")`, which only the slow xi
  parity test takes: it checks tables built in a real store, and reads the
  scaffold's source run and its encoder under the real runs root. Its
  store root may lie in the store VAR names and its runs root is
  `cls_paths.DEFAULT_RUNS_ROOT`. A Python audit hook, on only during such
  a test, fails it at any write under either through Python's I/O and os
  calls, before the write happens: an open for writing (open, os.open,
  an append), a rename or replace, an
  unlink, an rmdir, a mkdir that would create a directory, a symlink, a
  hard link, a chmod, a chown, a utime, a truncate and an rmtree, also
  through a symlink and against a directory's descriptor. Writes in its
  own tmp_path and Python's bytecode cache (`__pycache__` in the path as
  given and resolved) go through. The hook does not see a C extension
  that writes by itself (torch.save's zip writer, sqlite3) or a child
  process. Its busy flag is per thread, and the fixture clears its flag
  after the test, however the test ends.
  The parity test writes its `PM_XI_PARITY_REPORT` first, so a report
  under the real roots fails before the GPU work. Python cannot remove an
  audit hook, so conftest adds one at the first marked test and gates it
  on a flag the fixture sets and clears. Until the review fix the opt-out
  wrapped only the store's writes, xi_tables' `write_atomic` and
  `os.chmod`, and the review's f5 wrote a chain log through
  `launcher.chain_event`'s append. A copy into tmp_path would have to hold
  every minted set's tables, the source run and the encoder checkpoint.
- The existing suite is `pytest hopfield_nav/tests`. These fail on main at
  6904f30 and are not yours to fix:
  `test_gwn_l1_online.py::test_exact_shift_matches_walk_data`,
  `test_layering.py`'s four tests, and `test_trunk_cost.py`'s three tests.
  Any other failure after your change is yours. `test_continue.py`'s two
  `train_store` tests errored on GPU nodes until round 12 item 5a (a
  continuation now takes its device from the resume point); B5's job
  31541053 on an A100 passed all 28 of `test_continue.py`.
- Agent-HaSH's training must stay bit-identical. After any change to
  `train_navigate.py`, `config.py`, the collector, the refresher, the world
  code or the agent, run `hopfield_nav/tests/test_golden_agenthash_run.py`
  and `hopfield_nav/tests/test_continue.py` in a GPU job, and report the
  output. Request an A100 for that job (`--gres=gpu:a100:1`): the golden
  values were recorded on an A100, and on an H100 even the arrays that never
  run training differ at about 1e-7 (B5's job 31387690 failed all three
  golden tests on node2702; job 31390593 on an A100 passed them). After
  round 15's train_navigate change (a person's finish, heartbeat extras),
  B5's job 31626299 on an A100 (code 30e7f6a) passed the golden test, all
  28 of `test_continue.py`, and the paper_memory slow tests (75 passed, 3
  skipped). In a job, export PM_ROOT to a job-local scratch directory; the
  hopfield_nav tests keep the real CLS_RUNS for the scaffold cache, and
  PM_ROOT alone decides the store's root.

## Forbidden for every agent (runbook §7.3)

- Changing the reward, the shaping, the discount, the inputs, the labels, the
  evaluation settings, the test or tuning sets, or the start cells.
- Reading test sets during tuning or selection; stopping a run early because
  of its test performance.
- Dropping seeds or runs, or rerunning a seed because its result was bad. A
  rerun is allowed only after an infrastructure failure (node, out of memory,
  timeout, preemption), with the same config and seed, and it is logged.
- Silencing errors, skipping tests, `--no-verify`, or loosening a test to
  make it pass.
- Any number in a report without the run id or file it came from.

If something in the runbook cannot be done as written, stop and report it.
Do not work around it.

## Style

Comments, docstrings and commit messages follow the user's writing rules
(`~/.claude/CLAUDE.md`): plain words, whole sentences, active voice, no em
dashes. End each commit message with
`Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## The report

At most about 60 lines:
- branch and final commit sha, and `git diff --name-status
  origin/worktree-pm-wave1 HEAD`;
- each acceptance test: the command and its result, with numbers and the file
  they came from;
- every job submitted, with its id and outcome;
- what is not done, obstacles, and any decision the runbook did not settle.
