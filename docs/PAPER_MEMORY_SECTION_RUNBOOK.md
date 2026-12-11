# Paper memory section: runbook for wave 1

Revision 2, 2026-12-02. How to build, run, check and store wave 1 of
`PAPER_MEMORY_SECTION_PLAN.md`. The plan says what to run and why; this
document says how. Where the two disagree, the plan holds until Jack approves
a change (§12 lists the changes this document proposes).

Facts about the code and the cluster come from three read-only surveys on
2026-12-02 (the in-weights controls code, the in-context agent's code, and
Slurm, launching and storage). File references are to commit 78cb61b unless
another branch is named.

## Contents

0. Decisions and details for Jack
1. Threads and order
2. Code base
3. Foundation (thread 0) and the build list
4. Thread specs
5. Progress checks and gates
6. Results storage
7. Subagents
8. GPUs, partitions and launching
9. Stalls, waits and the watchdog
10. Run list, budget and calendar
11. Commands
12. Plan changes proposed here

---

## 0. Decisions and details for Jack

### 0.1 Decisions needed before building

Jack approved all twelve on 2026-12-02, with D1 changed to merging
everything to main, and started wave 1 the same day.

| | decision | recommendation | why |
|---|---|---|---|
| D1 | where the code lives | settled (Jack, 2026-12-02): everything merged to main (`worktree-embedding-paper-section` at 78cb61b and `worktree-sensory-key-retrieval`, main at ed82364 and later); every build goes on a branch off main | the in-context agent's lifetime trainer, the state-carrying `agenthash.py`, `scripts/snapshot_code.sh` and the `run_manifest` sha fallback exist only on `worktree-sensory-key-retrieval`. The merge conflicts in three files (§2). `worktree-embedding-paper-section` stays the record of Agent-HaSH's training and is not built on |
| D2 | what the in-weights agents are built on | Agent-HaSH's own controller code (`NavAgent` with the memory channels off), with the continual-learning methods ported onto it | the old controls' `RNNAgent` stack lacks the current-reward and previous-displacement channels, wall resolution, the panorama, the generator, the polar step bounds, PPO, and any way to start from Agent-HaSH's weights. `NavAgent` has all of these. The methods are written as six hooks that take the agent as an argument (`hopfield_nav/continual/base.py`), so porting them means adapting the rollout format |
| D3 | methods given the arena's identity | run XdG + SI and multi-head, show them in panel B marked "given arena ID", and leave them out of the choice of best in-weights agent (multi-head settled by Jack, 2026-12-02). Optional wave 2 arm: XdG + SI with the arena inferred from a stored panorama per arena, labelled as carrying an explicit arena index | XdG does give each arena a random set of active units (`isolate.py:225-228`), but `forward` applies `masks[self.task]`, so evaluating an old arena needs that arena's mask and therefore its identity; `set_task` raises rather than guess. No version in the code infers it. Inferring it means storing a signature per arena, written once and looked up by nearest match: a separate memory, which is the prior this part asks about. XdG + SI was the best old method (0.739 retained), so the choice matters |
| D4 | HNET at width 1024 | not run, and said so in the methods | its hypernetwork would have to output the controller's ~1M weights for each arena; it has never been sized at this width |
| D5 | the in-context agent's cell | a three-layer GRU; build an LSTM only if the pilot at width 2048 points to it | the code has no LSTM: the state is a single tensor in the collector, the protocols and the synthetic pretraining. The LSTM's edge in the exact-keys test held only at width 2048 (17.5 goals against 15.2); at 1024 the GRU held more (14.1 against 13.7). Every earlier in-context run used a GRU |
| D6 | the aided arm's input | build decode pretraining on ξ; if it fails, fall back to the grid code, labelled | decode pretraining fills only the grid-code input (views zeroed) and has never run on ξ; with ξ its input layout is wrong today (`synth_decode.py` builds it with embed_dim 1) |
| D7 | the known exploit in the PPO reward | keep Agent-HaSH's reward exactly, and report a wall-pinning measure for every PPO run | the run scores persistence on the commanded action (`--no-persistence_realized`), so pushing into a wall nets about +0.196 − 0.093 per step (`EXPERIMENTS_NAV_P2.md` §18.8). Any change would give the alternatives a different reward from Agent-HaSH's |
| D8 | the speed in cloning labels | 0.9 of the step range (lo + 0.9 (hi − lo)), for every cloned model | unit-length labels drive the polar head's speed to the edge of its range, where its likelihood is clamped (`polar_head.py:204-208`). The in-context teacher already uses 0.9 of the range |
| D9 | the tuning stream | tuning arenas from the held-out half, with protocol seeds 9001 and up and wall seeds disjoint from every test set | the old suite chose configurations on the same seeds it reported; no tuning stream was ever built. Tuning in the held-out half keeps tuning arenas like test arenas without reusing any |
| D10 | where the orchestrating session runs | settled (Jack, 2026-12-02): a new session of at least 4 days, 7 if possible, plus the watchdog job of §9. Its end must fall before 2026-12-15 00:00 or the job will not start, so a 7-day job has to start by 12-08 | the planning session ran in interactive job 30950193, which ends 2026-12-03 09:01, and `scrontab` is disabled on the cluster. Wave 1's orchestrating session is job 31352433 on `pi_evelina9` (2 CPUs, 16 GB), which ends 2026-12-09 11:55 |
| D11 | disk | keep at least 80 GB free on the pool through wave 1; keep only step-target checkpoints and the latest resume file; Jack reviews `scripts/gc_runs.py`'s list before anything is deleted. On home, keep at least 50k files of headroom | after Jack's cleanup on 2026-12-02 the pool has 508 GB free (51% full) and home is at about 484k files (it had 165 GB free and 956k files before). Wave 1 writes about 50 GB if the in-context agent is width 2048 and about 15 GB at width 512 (§6); 80 GB leaves margin for reruns. Home is at 956k of 1,000k files; wave 1 adds about 10 to 15k there (builder worktrees, about 1,000 files each), and no run output goes there |
| D12 | seed 44's provenance | launch it from a detached worktree at 78cb61b, as seeds 42 and 43 were launched from a live worktree. Done 2026-12-02: job 31369081 from `cls_runs/code/pm_t1_agenthash_s44_wt78cb61b` (a detached worktree on the pool, which nothing builds on); its `run.json` records 78cb61b with a clean tree, and its argv and config match seed 42's apart from the seed and save directory. A first launch from a snapshot (job 31368831) was cancelled after a minute because its `run.json` had no sha; its directory is kept as `navigate_embw_E4a95m2p_gseh_s44_cancelled_31368831` | a snapshot of 78cb61b would record an empty `git` field in `run.json`, because the sha fallback is not in 78cb61b |

### 0.2 Details that change numbers in the plan

- The in-context agent's trials average about 100 steps per row (measured on
  the last lifetime run), not 41. An update is then about 230k steps, not
  96k: 16M steps come at about update 70 and the 160M cap at about update 700.
- At the measured 900 to 1,400 environment steps per second (three-layer GRU
  of width 512), the 160M cap takes 32 to 50 hours per run; width 2048 will
  be slower. Backpropagation through whole lifetimes at width 2048, three
  layers and 16 sequences may need 35 to 70 GB of GPU memory (an estimate,
  not a measurement); the pilot measures it.
- Measured by B13 on 2026-12-02 (A100 80 GB, 10 arenas forced, untrained
  student, `cls_runs/smoke/pm_build/B13/`):

  | width | steps per update | time per update | GPU memory |
  |---|---|---|---|
  | 512 | about 435k | about 390 s | 48.5 GB |
  | 2048, two accumulated passes of 8 | about 431k | about 400 s | 66 GB; the full batch of 16 needs more than 80 GB |

  Most trials hit the 200-step cap, so trials will shorten as the student
  learns. Both widths need an 80 GB GPU. Rollouts dominate the time, so the
  160M cap takes about 40 to 45 hours at either width.
- Agent-HaSH's arena stream is not saved: `world.json` holds only the last
  update's 20 arenas. The stream has to be replayed from the seed and the
  generator flags (§3.1). After update 1,000 the refresher draws new arenas
  instead of cycling; a build fixes that.
- The lifetime trainer draws arenas in random order, and two lifetimes can
  share arenas. Stream order and disjoint lifetimes are builds.
- The in-context trainer refuses supervised stages without the auxiliary
  displacement loss and the grid-code input (`train_navigate.py:2069-2088` on
  `worktree-sensory-key-retrieval`). The main arm needs neither, so a build
  relaxes the check.
- In the plan's lifetimes, arena 0 gets 19 trials and arena 9 gets 10. Recall
  fell with arrival order before, so success by arrival order (plan §2.7)
  matters.
- There is more capacity than the plan's "8 GPUs": up to 16 GPUs on
  `ou_bcs_normal`, 2 on `pi_fiete`, and up to 64 preemptible GPUs on
  `ou_bcs_low` for short, restartable work (§8).
- The monthly maintenance runs 2026-12-15 00:00 to 21:00 on every node. No
  job may cross it.
- W&B runs offline (the key was rejected on 2026-11-24). Every record this
  runbook needs is on disk.

### 0.3 Corrections to the plan's recipe lessons

Listed in §12; approved and applied to the plan (revision 11) on 2026-12-02.

### 0.4 Decisions made while building, for Jack at R1

Small choices the plan and runbook did not settle, made by the orchestrator
before any result existed, so that no choice could follow a result. Each
applies to every model alike. Jack can reverse any of them at R1; the cost of
doing so is noted.

| date | decision | why | cost to reverse |
|---|---|---|---|
| 12-02 | seed 44 relaunched from a detached worktree on the pool after a first launch from a snapshot | D12: a snapshot of 78cb61b records no sha in `run.json` | none |
| 12-02 | the stream holds no exploit/explore regimes; its sidecar keeps the refresher's initial draw, which no update trained on | only Agent-HaSH's own training used regimes; test sets must still exclude the initial draw's walls | none |
| 12-02 | the per-update arena check also hashes the built walls and panorama, not only the spec fields | a loader that built different walls from the same seed would otherwise pass | none |
| 12-02 | start cells exclude cells within the goal radius (at radius 1, the goal and its 4 neighbours) | a start inside the radius succeeds at step 0 and gives SPL a zero-length path; at Fig 3's radius 0.5 the rule equals the old one | re-mint nothing; rerun any protocol run made before the change |
| 12-02 | the test and tuning sets' val seed is derived from the stream, the kind and the protocol seed, not the bare protocol seed | with the bare seed, streams 42 and 43 shared walls at the same protocol seed, so error bars over training seeds would understate test-set variance | re-mint the sets (seconds) and rerun protocol runs made before |
| 12-02 | the curriculum gate counts each row (each of the 16 sequences per update) as one lifetime, so its window of 200 fills in 12.5 updates; the window clears after each move | counting each 8-row block as one lifetime would take at least 800 updates, 90 to 134M of the 160M budget, just to climb from 2 to 10 arenas; the 200 sets the sample size of the success estimate, and each row is an independent rollout | retrain any in-context run started before |
| 12-02 | the in-context trainer writes a resume file every few updates and saves and exits cleanly before a link's Slurm limit; periodic checkpoints are off, leaving step-target checkpoints and the resume file | at about 400 s per update, a resume file every 25 updates would lose up to 2.7 h per 5.5-hour link; D11 keeps only step targets and the resume file | none |
| 12-02 | contract v1's draft values where the plan was silent: training runs must name the arena stream; the polar head (log kappa cap 2.5, state-dependent spread) frozen for every model, its initial spread tunable only for PPO arms; in-weights and meta-learned agents a one-layer ReLU RNN of width 1024, the in-context agent a three-layer GRU of 512 or 2048; every memory-imposing auxiliary loss off in the in-context main arm, allowed only in a labelled aided arm; input dropouts at Agent-HaSH's values; the 9 step targets and the stop at 160M required; the training structure run out to 30 arenas keeps training's 200-step trials and adds the protocol's block-end evaluations; SPL reported at the final block (with ACC) and at each arena's own block (with P); smoke and regression runs get their own kinds, never counted as results | the contract must check every setting the comparison depends on, and these follow from the plan's text (same controller as Agent-HaSH, no storage supervision in the main arm, §7.4's tunable knobs) | edit the contract before any final run; a run made under the draft is rerun if a value it used changes |
| 12-02 | the policy-head settings the plan did not list are frozen for every model at seed 42's values (from its `run.json`): direction softening 0.05, log kappa floor -1.0, log std range -2.5 to 0.5 with no anneal, speed prior mu 0.5 and nu 3.0 (nu range 2 to 200, mu margin 0.05), dropout 0 (including between the GRU's layers), store-head BCE weight 0, both oracles off; the in-context trainer's lifetime order is pinned to the stream's | the comparison claims the same controller head for every model; `dir_soft`'s dataclass default is 0.01 but `train_navigate`'s command-line default, which Agent-HaSH ran, is 0.05 | edit the contract before any final run |
| 12-02 | a chained in-context link that exits before its Slurm limit leaves the run's status as running; only the end of training marks it complete | marking a run complete at a link exit made the store read-only mid-training | none |
| 12-02 | **Jack to confirm.** The curriculum gate pools every trial on a found goal, as the plan's text says ("success on revisits of found goals"): the k - 1 follow-up trials in the arena just found and the return trials of the pass. With k = 10 the follow-ups dominate. At n = 2 and 3 the gate moves even if every return trial fails (18/19 and 27/30 known trials succeed); at n = 10 it needs return success of 0.70 or more ((90 + 45r)/135 >= 0.9). The trainer logs follow-up and return success separately, so the pilot shows both | a returns-only gate would be the stricter test of holding goals across arenas (plan lesson 6), but choosing it changes the plan's rule; the pilot picks its size by success at 10 arenas on the tuning sets, not by the gate, so its outcome does not depend on this choice | changing the gate retrains every in-context run started before; decide at R2 at the latest, before the main arms |
| 12-02 | the protocol driver turns cuDNN's TF32 off for every model it evaluates and writes both TF32 flags into each run record | with TF32 on (torch's default for cuDNN, which runs the recurrent controllers), batch 3 and batch 1 differ by 1e-3 in the first action, so sampled trajectories diverge: 21 of 210 episodes changed step count and per-episode success differed; with it off, 1 of 210 changed step count and success was equal (B6, jobs 31391811 and 31387344). Evaluation is CPU-bound (99% of one core), so it costs no time | none; trainings keep torch's default |
| 12-02 | every protocol episode starts facing north with the previous displacement, action and reward zeroed, for every model; the driver sets these inputs, not the adapter; the old protocol carried the last move over | the driver resets each episode's inputs the same way for every model, so no model starts an episode with a hint from the last one | none before final runs |
| 12-02 | **Jack to review at R1.** The Fig 3 regression (§3.3 acceptance 1, job 31384570, 8 protocol seeds against `cosyne_hash_31281724`) agrees within one standard error on P (0.9744 against 0.9750, SE 0.025) and ACC (0.9750 against 0.9738), but not on F (-0.0006 against 0.0013; difference 1.9 times its SE of 0.0010). The F gap is three single episodes: the reference lost 2 final-block episodes, the driver 1 own-block episode. Per-seed P and ACC are identical on 6 of 8 seeds. The criterion stays as written; the regression reruns on the final driver (TF32 off, contract v1) and both runs are reported. B6's reviewer: post-store failure rates over the whole per-update record are equal (16 of 22,814 episodes against 14 of 22,877), and the seeds share arenas, so the paired SE of the F difference is 0.0013 (1.4 SE). It also found a small shift (median path ratio on successes 0.038 lower in the driver, success 0.003 higher, mostly faster first finds); an old-protocol run with the previous displacement zeroed at each start tests whether the zeroed start explains it | the criterion was set before the result; F's standard error is tiny because F is near zero, so one episode moves it by about one SE | if Jack reads it as a driver fault, Agent-HaSH protocol runs wait until it is found |
| 12-02 | T5 (B19): the view key is run two ways, the plan's canvas with its mask (`view_mask`) and the canvas alone (`view`); view and grid keys use a hetero-associative memory with Agent-HaSH's rule (value xi(goal), write normalisation, tanh and alpha step), which has a one-step readout only, so every comparison across keys uses q after one step; the lattice for N up to 100 is the largest legal 80-cell lattice of the held-out half (119 arenas); the crowding curve is N = 30 and 100 at spacings 80 to 0 with walls, goals and draws shared across spacings | the mask depends on heading alone, so in a Hebbian read it adds crosstalk from every stored goal whose view cone overlaps; dropping it favours view keys, so both are reported | none |
| 12-02 | noted, no change: the scaffold is periodic (1716 = 11 x 12 x 13), so x = 1715 and x = 0 are neighbours in code space. B3's test-set rule measures clearance from the training rectangle without the wrap, so a test arena can sit within 80 code-space cells of the rectangle's edge across the seam, though at least 80 from every training arena; 646 of 1,152,909 legal offsets (0.06%). B19's lattice uses the wrap-aware rule | found by B19's reviewer | re-mint the test sets with the wrap-aware rule if Jack wants it, and rerun protocol runs made before |
| 12-02 | **Jack to review at R1.** B6's attribution of the driver's shift against the Fig 3 reference (job 31396280, the old protocol rerun on 8 seeds with each start carried over and with it zeroed). The carried-start rerun reproduces job 31281724 bit for bit. Zeroing the start alone moves the median path ratio by -0.039 (SE 0.014) of the driver's -0.050. It does not explain the success shift: driver minus the zeroed old protocol is +0.0045 (3.2 paired SE), and first find is 2.8 updates earlier (paired SE 0.9). The success shift matches the first-find gap (2.8 updates × 5 arenas / 3,000 evaluations is about 0.005). The median first find is 3 in all four runs, so the gap is in the tail | answers the open question in the Fig 3 regression row above | none; the regression reruns on the final driver as stated there |
| 12-02 | ξ trainings and protocol runs are not pinned to A100s; only the golden tests and the ξ-table parity checks are. Each ξ table records the GPU model it was built on (A100, as Agent-HaSH trained on one) | an H100 build of the ξ field differs from the A100 build in 28 of 213M elements, by at most 9.3e-10 (B18, jobs 31391583 and 31391589), far below anything a unit-variance input can resolve; pinning would leave only the A100 queue | if Jack wants bit-identical ξ across GPU models, pin ξ runs to A100s and accept longer queues |
| 12-02 | in-weights agents (B9, B12): native pretraining episodes are capped at 100 steps (Agent-HaSH's `steps_per_rollout`); its optimizer is lr 3e-4 with one minibatch and 2 epochs per update, as in the in-context trainer (Agent-HaSH's own `bc` config is lr 3e-4, 1 epoch, 4 minibatches); the second pretraining is the transplanted controller with no further training; native pretraining's flatness is judged by protocol jobs on each step-target checkpoint once the test-time learner exists (§5.2), not by the training loss | the plan says "pretraining is identical" for the second pretraining; in B9's 100-update check (job 31396218) the cloning loss went flat at about log 2π by 300k steps, because the goal is not an input and no arena repeats until the 1,000-line stream starts over (about 15M steps), so a loss rule would stop before anything about goals can be learned. In that check the heading error was above 90 degrees (114 overall, 111 on interior steps; job 31419201). No frame error was found: the policy's kappa sits at its floor, its mean heading keeps the net direction of travel, and episodes heading toward the goal end early, so later steps come from episodes whose goal lies behind (82 degrees at step 0, 128 after step 50). With one fixed arena and goal, the same pipeline brought the error to 40 degrees | a different optimizer setting retrains both native pretrainings |
| 12-02 | **Jack to confirm before T2 tuning (§4.2 step 2).** The cloning methods' tuning grid scales every learning rate by 128/1024 (grid v2): 1e-3 becomes 1.25e-4, 3e-4 becomes 3.75e-5, 3e-3 becomes 3.75e-4; nothing else changes, and v1 (the old 58 configurations verbatim) stays committed. Pre-registered with it: if the naive method's selected rate is the lowest or highest of its three, every method's configurations are rerun at that rate before the panel B set | 50 of the 58 old configurations fix lr at 1e-3, chosen for the old suite's width-128 network. At width 1024 one Adam step moves the recurrent weights' spectral norm by 0.72 to 0.79 × lr × width, against about 1.0 × lr × width at 128 (B10, jobs 31425609, 31426109, 31427209). At 1e-3, every method except XdG and XdG + SI diverged within 8 cloning updates without ξ; at 3e-3 every method diverged; at 3e-4 all survived but one. Verbatim, nearly every method's whole grid would sit at a diverging rate. The scale keeps each step's effect on the recurrent weights what it was in the old suite; the edge rule keeps any method from being left at a grid edge if the scale is off. At v2's rates, 51 of 54 configurations survive 12 cloning updates without ξ and 53 of 54 with ξ; the ones that diverge are naive configurations at the two highest rates (B10, jobs 31430144 and 31430145; grid v2 sha256 b4fd178c) | none before tuning starts; after, the tuning runs |
| 12-02 | training links (in-context and in-weights) request any GPU (`gpu:1`), not A100s; each link records its GPU model and host in the chain log. Only golden-test and ξ-parity build jobs pin A100s | resume restores weights, Adam state and RNG states independent of the GPU model; the H100s on ou_bcs_normal have 80 GB; pinning A100s caps concurrent links at about 10 and leaves Jack's H100s idle. A chained run that moves between models is not bit-identical to an uninterrupted one, which nothing requires (see the ξ row above) | pin A100s in the launcher profiles and accept longer queues |
| 12-03 | **Jack to review at R1.** The Fig 3 regression on the final driver (B6 at f456b45, TF32 off, contract v1; job 31516469, 8 protocol seeds) agrees within one standard error on P (0.9750 against 0.9750, identical on all 8 seeds) and ACC (0.9750 against 0.9738), but not on F (0.0000 against 0.0013; paired difference -0.0013, paired SE 0.0008). The F gap is two single episodes: the reference lost one final-block episode in each of seeds 5 and 6, and the driver lost none. Median path ratio on successes 1.536 against 1.582. The other acceptance items pass: batched and unbatched evaluation give the same success on a 3-arena run (0.700 per update, 0.683 at block ends; only path lengths differ slightly), two adapters get identical arenas and start cells, and a deliberately broken adapter is caught. A 10-arena run at 200 per arena takes 10 min 39 s on an A100 with 4.5 GB of GPU memory | this is the final-driver run the 12-02 row asked for; the criterion stays as written | if Jack reads the F gap as a driver fault, Agent-HaSH protocol runs wait until it is found |
| 12-03 | the aided arm's decode pretraining stays on ξ; D6's fallback to the grid code is not used. On ξ at width 512 (B15, job 31502150, 20k steps, 1.75 h on an A100) the decode reaches R2 0.993 and a direction error of 3.5 degrees (median 2.5) on all steps and 3.8 degrees on the step after a teleport, with no plateau (16 degrees at step 500, 9.6 at 1k, 5.0 at 6k). §7.6's grid-code reference is R2 0.998, 1.7 and 2.2 degrees, after a plateau near 47 degrees until step 3k to 6k | D6 falls back only if pretraining on ξ fails; it does not, though its direction error is about twice the grid code's | train the decode on the grid code instead (one 2-hour pretraining) and rerun the aided arm |
| 12-03 | B15's settings for the aided arm: one decode pretraining at seed 42 serves the aided arm's seeds 42 and 43 (it excludes seed 43's validation arenas as well as its own), as runbook §4.4 step 3 lists one pretraining; synthetic pretraining steps do not count toward the 160M environment-step budget (contract value `synthetic_steps_in_budget` false); the plan's "auxiliary goal-vector loss" is the supervised update's goal-displacement loss at weight 2.0 (`aux_disp_weight`, §7.6 stage 2), with `aux_goal_weight` 0; lifetimes lr 3e-4 (§7.6 stage 2); synthetic move length drawn uniformly over the env's step range rather than fixed at 0.9 | these follow §7.6's recipe where it speaks; counting synthetic steps would charge the aided arm for steps no other arm can take in the environment | a second pretraining (2 h) per seed, or a budget cut of the aided lifetimes by the synthetic steps |
| 12-03 | the store's resubmission limit (runbook §9: at most twice) counts every move from failed or killed back to running or planned, whatever the cause, because a failed status cannot tell an infrastructure fault from a code error, except two re-plans that answer the parent, not the run: a superseded run planned again (B4/B5 round 11) and a run that ended because its parent file was written again (cause parent_changed, B4/B5 round 14); a person can go past it with an explicit, logged `--beyond-limit` reason (B4/B5 round 10). Chained links that exit before their Slurm limit and takeovers of a dead link are not counted | §9 makes the limit a watchdog rule and says the run is then reported to a person | none |
| 12-03 | a protocol result read from an abandoned training attempt never counts. When a training is rerun fresh, or resumed from a point before a recorded step target, the checkpoints it will rewrite are retired (renamed aside, never deleted); protocol runs that read them are marked superseded, excluded from the index and figures, and may be planned again on the new attempt; a fresh rerun with dependent protocol runs needs an explicit acknowledgment (B4/B5 round 11; since round 12 a training that forked a checkpoint counts as its reader, so supersession follows forks) | a curve point or test from an attempt that was thrown away does not describe the training the paper reports, and silently invalid runs would block their own ids for good | none before any rerun happens |
| 12-03 | **Jack to confirm at R1. Revises the row above on the resubmission limit.** A killed protocol run (ended by a signal: preemption, a worker's time limit, a cancel) counts toward its own cap of 6 re-plans; a failed protocol run keeps the limit of 2; trainings keep 2 for failed and killed together. Superseded re-plans and re-plans after a parent_changed end (the parent file written again before or after the run's move to running) count toward neither, and `--beyond-limit` is refused for both (B4/B5 rounds 13 and 14). | §8.2 sends a preempted worker's runs back to the queue, and preemption on `ou_bcs_low` is routine, so a cap of 2 would strand protocol runs that did nothing wrong; the cap of 6 only guards against a crash loop | none before protocol runs start |
| 12-03 | a superseded run with no result (killed, or failed because its parent retired or rewrote the checkpoint during the run) is planned again automatically once the parent records the file again; a complete superseded run, and any other failed run, waits for a person (B7 round 12) | the person's acknowledgment already happened at the retirement, and neither run produced a result | none |
| 12-03 | launcher: a chained training resumes from its own code's snapshot, with the current profile's checked link settings; until the watchdog exists, workers go to `ou_bcs_low,mit_preemptable,mit_normal_gpu` in one partition list; each training type's link exit margin is at least twice its longest measured update plus 5 minutes (train-ictx 32 minutes); a link Slurm ends at its time limit, judged by start time plus time limit, chains if its resume point advanced during the link, and otherwise waits for a person (B7 rounds 12 and 13) | a chain must finish on the code it started with; a margin shorter than an update turns every link end into a kill; a plain scancel moves Slurm's end time to the cancel time, so the end time cannot tell a cancel from a time limit | none |
| 12-03 | a fresh start renames checkpoint files the store never recorded aside, as round 11 does recorded ones; nothing in a run directory is deleted or overwritten (B4/B5 round 13, building) | an abandoned attempt's files stay readable for diagnosis, and the same rule covers every file | none |
| 12-03 | the aided lifetimes learn at a constant lr of 3e-4 (no warmup, no adaptive KL, no lr override in the schedule) and the decode pretraining's visit interval is 200, both pinned in the contract (B4/B5 round 12). The width-2048 aided arm runs at gradient accumulation 2 with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, the same batch as one pass (largest parameter difference 5.4e-7 against a step of 6.0e-4), and needs its own width-2048 pretraining | §7.6 stage 2 and `analysis/idea3/pretrain_decode.py`; at 2048 one pass does not fit in 80 GB, and accumulation 2 peaks at 69.9 GB (B15, job 31522307) | none |
| 12-03 | a fork of a trained parent onto another seed's stream is refused at startup (B15's stream-fork change; no planned run does that, and the aided seed-43 fork reads the pretraining, which trained on no stream arena). A superseded fork of a decode pretraining takes a new lineage: a new model token for both the pretraining and its lifetimes, e.g. `T4-ictx-gru512r2-dpre-xi-aided-s42` | a fork's config holds its parent's sha256, so it cannot run again under its id; refusing at startup beats drawing a different split | none |
| 12-03 | **Jack to confirm at R2, before tuning.** **Confirmed by Jack, 12-08: run as planned.** The PPO arm's tuning (B16 rounds 6 to 8): each arm (noxi, ξ) runs the grid and selects its own configuration; one axis at a time (lr, entropy, minibatches, ε, initial spread), with the lr center set per arm at the chosen width by a pre-registered KL probe of four updates from the fresh init at each candidate (the largest lr in 1e-6 to 3e-4 at which updates 2 to 4 each finish one full epoch before the KL stop; update 1, Adam's first step, is not judged; if no candidate passes, or only 1e-6, a person decides; levels a third, one and three times the center); the edge rule once per axis (the plan flags a selection left at an edge whose extension never ran because the axis was extended from its other edge); then one combined configuration of each axis's winner. Ties go to ACC, then P, then the mean of success_vs_n over N = 1 to 10 on the tuning sets (each within 0.02), then the lowest wall-pinned share, then the center. Tuning runs use seed 44's stream and tuning sets; the finals stay at 42 and 43. Training links take any GPU | at the old center one Adam step already passed the KL target (0.11 to 0.49 at 512 with ξ, about 2 at 2048), so each update trained on 4 of its 16 rows and the other axes would be compared at that lr; the combined configuration catches interactions one axis at a time misses; on one GPU model the seed-42 final would otherwise repeat the winning tuning run step for step and carry its seed luck; Jack asked for PPO controls as strong as possible | none before tuning starts; about 34 trainings at most |
| 12-03 | a PPO lifetime run refuses, before its store claim, a GPU with less memory than its measured need plus 10% (`lifetime_ppo.GPU_NEED_MIB`: width 2048 at 2, 4, 8 and 16 minibatches needs 66.0, 37.9, 23.5 and 17.1 GB; width 512 at 8 needs 13.8 GB) (B16 round 8) | a run that runs out of memory mid-update fails after its claim and counts toward the resubmit limit; every GPU on the PPO partitions has 80 GB, so the guard does not fire there | none |
| 12-04 | the contract pins each PPO kind's seeds (ictx-ppo-tune: 44; ictx-ppo-train: 42 and 43), so a tuning run at a final seed, or a final at the tuning seed, is refused at planning; `pm contract reinstall --apply` refuses while the launcher's queue holds a claim, so every worker stops before a contract changes; the guard's refusal ends a run with cause refused (B4/B5 round 14) | the seed rule in the PPO tuning row above was a convention until now; a reinstall that re-stamps a run a live worker is starting would lose the start | none |
| 12-04 | the in-weights test-time learner (B11): cloning labels every store-allowed step taken outside the goal radius with the unit vector to the goal cell at 0.95 (0.9 of the 0.5 to 1.0 speed range), the arrival step unlabelled, evaluation never labelled; the test-time teacher uses goal mode whatever the parent's teacher mode; PPO starts at Agent-HaSH's settings (lr 1e-4, clip 0.15, 10 epochs, target KL 0.1, entropy 0.005, value 0.5, gradient clip 1.0, lr warmup 0, ε 0), with γ and λ the parent's; each update sees one store episode, so minibatches do nothing and advantages are normalised over that episode; the learner's randomness is seeded per update from the run's identity; run ids name the method and `--gNN` (a 0-based index into the method's grid); the arena identity given to multi-head and XdG is recorded and checked against the policy | §4.2's "Agent-HaSH's PPO update on the episode" and D8; one-episode PPO is weaker than Agent-HaSH's pooled update, which the grid's knobs can partly offset | none before tuning |
| 12-04 | **Jack to confirm at R2, before in-weights PPO tuning.** The in-weights PPO grid (`iw_ppo_grid_v1.json`, B11): 13 configurations, one axis at a time around Agent-HaSH's settings (lr, epochs, clip, entropy, value coefficient, initial spread, ε), 208 tuning runs against §4.2's about 190; minibatches held (inert on one episode), the gradient clip and ε anneal held, and whether the spread learns dropped (freeze_log_std does nothing for a state-dependent spread); ppo-ewc runs every configuration at EWC λ 100. A configuration that only scales advantages by the episode's std, without subtracting its mean, is NOT registered: it needs an edit to Agent-HaSH's PPO code (`hopfield_nav/updates/ppo.py`, `config.py`) that the builder's permission check refused | §7.4's knobs; on one episode, subtracting the mean erases whether the episode beat the critic | about 16 runs if the scale-only configuration is added |
| 12-04 | **Jack to confirm at R3, before T2 tuning.** When no configuration reaches success 0.5 on the current arena, selection takes the highest current-arena success, then the best mean retention within 0.02 of it, then the center (the PPO grid's c00; cloning has no center), then the lower id; the same rule for the cloning and PPO grids (B11 round 3, `select_config`) | step 2's suite rule selects nothing in that case (`cosyne2027/cl_results.py:166-167`), and one-episode PPO smokes scored P 0.29 to 0.32 | none |
| 12-04 | the in-weights adapter guards learner state against evaluation: parameters, optimizer state and the EWC Fisher are hashed in full at every evaluation call, replay items by version counter with a rolling 1 MiB re-hash and a full audit at each block end (4.8% of a modelled 30 × 200 ER run on an A100); `learner.jsonl` (per-episode KL, clip fraction, entropy, value loss, success, pin share) lives beside the store's records, an earlier attempt's file is renamed aside, and a PPO block cannot end without it; a parent file written again after the plan ends the run failed with cause parent_changed before it starts (B11 round 3; B6's Agent-HaSH path has the same gap, whose parent never changes) | §7.4 requires the PPO statistics for every PPO run; a refusal before the run starts would leave it planned for a person | none |
| 12-04 | launcher (B7 round 15): a worker that cannot record a run's end in the store (a refused move, such as a transient NFS error) sends the queue file back to the queue with the end it meant to record, and the next worker records that end once the first worker's job is gone; a second refusal leaves the file for a person. A protocol run that reaches a worker's time limit on its last allowed stop (TOO_LONG) ends with cause refused, not signal, so a watchdog resubmitting by cause leaves it alone. A training's tranche entry may set environment variables for its trainer, only `PYTORCH_CUDA_ALLOC_CONF`, which changes how the run uses memory and not what it computes; the queue record holds them, so a tranche that changes them no longer matches its record. `pm plan` makes the contract's check before it writes anything. Tranche files are tracked in `analysis/paper_memory/tranches/` | a transient store error used to strand a finished run for a person; cause signal marks a preemption, which a watchdog resubmits, and a run too long for any worker would loop; a refusal found only while writing left the earlier runs of a tranche planned (B7's G1) | none |
| 12-04 | T4's pilot runs under its own ids (`T4-ictx-gru512-pilot-xi-s42`, `T4-ictx-gru2048-pilot-xi-s42`), not as the main arm's seed-42 ξ trainings. It stops when the curriculum gate has held at 10 arenas for a window of 200 lifetimes (`--stop_at_gate_n 10`, about 85 min of training after the gate first reaches 10) or at 160M env steps. The plan's "48 hours" reads as 48 h of training, not wall time with queue waits between links. By B13's rates the 160M cap comes first (40 to 45 h); measured in the first link, width 2048 matches B13 (0.94 ms per env step, about 42 h), but width 512 ran 1.4 times slower on its node (1.28 ms, about 57 h), and at that rate it reaches 48 h of training near 135M steps. If the gate has not stopped it by 48 h of training, a person cancels its live link with a plain scancel: the pilots run 9ff3b74 code, which has no finish request, and a plain scancel leaves the run running at its resume point, so its recorded step targets stay testable. `pm stop` is not used for this: it marks a training killed, and the store tests none of a killed training's checkpoints. Trainings launched on later code end early with `pm finish` (B7 round 17 and B4/B5 round 15, building), which completes them with a navigate_final.pt. **Jack at R2:** if one pilot ends at 160M and the other is cancelled near 135M, compare the widths at the last step target both reached (128M), not at unequal budgets. Every width-2048 training runs with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. The aided arm's decode pretraining excludes seed 43's stream file alone, as the contract requires (B15's smoke command also named seed 44's) | the plan counts "2 + 4 trainings" and §10 "2 pilots; 4 main"; the stop flag is a config field, so a main run could not continue a pilot under one id; B15's aided arm at width 2048 ran out of memory at u2 from fragmentation without the setting (job 31502149) and peaked at 69.9 GB with it (job 31522307) | if Jack reads 48 h as wall time, a person stops the pilot at 48 h after its first link starts; a main run can start from a pilot checkpoint only as a fork with its own id |
| 12-04 | **Jack to review at R2.** **Approved by Jack, 12-08.** Gates G1 and G2 for the first launches. G1: iw-pretrain, iw-transplant and ictx-train at width 2048 (with the env setting and accumulation 2) ran through the real launcher and trainers in a scratch store (jobs 31594573, 31594580, 31594584, 31595256 and 31595290; the 2048 smoke peaked at 9.9 GB at 2 arenas, 35 s per update on an H100 and 84 s on an A100). The decode pretraining's G1 is its real run: a shortened smoke cannot complete, since the contract pins 20,000 steps, and the gate is met when the run completes, validates and loads as the aided arm's parent. G2 comes from the build measurements instead of new 1 to 2 h timing runs: T4 from B13 (jobs 31374327 and 31374328), B15 (31522307) and B16 (31551244); T2 pretraining from B9 (31393415 and 31393417); T2 protocol runs from B11 (1,650 s per 10 × 200 run on an A100). Each first link is still checked against §10, and the 2048 pilot's memory at u2 | the builds already timed each run type on the same code and GPUs for longer than a G2 run would; a separate timing run would delay the 40-hour trainings by a day for numbers already in hand | a 1 to 2 h timing run per type before the next tranche |
| 12-04 | the watchdog's GPU rule (§9: utilisation under 10% for 15 minutes) cancels a link only when its update and env-step counts are also unchanged across the whole low run (at least 4 readings over 30 minutes); otherwise utilisation is reported in status only. A no-progress rule is added: update and env steps unchanged for more than max(20 min, 3 times the profile's longest update), 40 min for in-context trainings. A node goes on the exclude list only after stalls of two different runs within 24 h, and leaves it after 48 h. The watchdog never widens a job onto pi_evelina9 unless a person turns that on (B8 round 4) | the trainers are rollout-bound and their heartbeats read single utilisation samples: the 512 pilot read a median of 12% with 4 of 31 readings under 10 in one hour, so the rule as written would cancel a healthy pilot with roughly a 35 to 40% chance per run; a hung main thread keeps a fresh heartbeat (its thread beats every 120 s), so progress is the stall signal (B8 review, 12-04) | none |
| 12-04 | launcher (B7 round 16): `pm stop RUN --reason` records a person's decision in `queue/stops/` and cancels the run's live links. While the record exists nothing continues the run: links refuse to start or chain, `submit_link` refuses (the watchdog included), pm launch skips it, workers send it to done/. Only `pm launch --resume` or `pm plan --rerun` lifts it. A stopped training is killed, so the store tests none of its checkpoints until it resumes: `pm stop` abandons a run, and ending a training early on purpose (the pilot at 48 h, a main arm at flat) takes `pm finish` (round 17), which ends it complete with a navigate_final.pt. pm launch will refuse, without `--resume`, a chain whose last link never started (a cancelled pending link reads as a person's decision). A person's stop and resume will not count toward the resubmission caps once the store has a `stopped` cause (B4/B5 round 15). Links of the 5 trainings launched on 9ff3b74 run round 15 code and do not read stop records | a person's stop must hold against every automatic path; the caps exist to stop automatic loops, and a stop and resume is two actions by a person (a training's cap is 2) | none |
| 12-04 | store (B4/B5 round 15): a person's `pm stop` ends a training killed with cause `stopped`; planning it again or resuming it counts toward neither RESUBMIT_LIMIT nor KILL_LIMIT, and `--beyond-limit` is refused for it. A stop never resets the caps of a run that keeps failing (the round 15 review checked two counted failures, three stops, then a refused re-plan). A stopped protocol run still ends with cause `signal`, because its driver records the SIGTERM before the launcher reads the stop record, so each stop of a protocol run counts toward KILL_LIMIT (6); B4/B5 round 16 and B7 round 17 fix it | a stop and a resume are two decisions by a person; the caps exist to stop automatic loops | none |
| 12-04 | store (B4/B5 round 15): `pm finish RUN --reason` (B7 round 17, on store.request_finish) ends a training complete at its next update boundary, or at the start of its next link, with its resume point and navigate_final.pt, as a gate stop does. The manifest records who, when, why, the env steps and the update. Allowed for ictx-train, ictx-aided-train, iw-pretrain and meta-train; refused for ictx-ppo-train (no early stop), ictx-ppo-tune (exactly 16M), ictx-decode-pretrain and iw-transplant. Trainings on 9ff3b74 never read a request, so the live pilots' 48 h fallback stays a plain scancel | ending a main arm at flat, or a pilot at 48 h, must leave checkpoints the store tests; the contract already pins where the refused kinds stop | none |
| 12-04 | store (B4/B5 round 15): `pm contract reinstall --apply` refuses while any worker's heartbeat is fresh (younger than three heartbeat intervals and not exited), as it refuses while a run is running or a claim is held | a protocol driver's move to running takes no start claim | none |
| 12-04 | store (B4/B5 round 15): a protocol run planned again is planned on the checkpoint sha256 its parent records now (logged as `checkpoint_sha256_refreshed`; the run id is unchanged), and a planned run whose parent recorded another file since the plan ends failed, cause parent_changed, before it starts, for every driver. The refresh only happens on a move back to planned, so it never changes the file under a run that has records | the run id names a label, not bytes; without the refresh a parent_changed run would end the same way at every start, and that cause counts toward no cap | none |
| 12-04 | watchdog (B8 round 5): the decode pretraining (contract kind `ictx-decode-pretrain`, or any heartbeat at update 0 with 0 steps) is exempt from the progress rule and keeps the plain GPU rule of 30 minutes under 10%. The throughput rule is off until `status/rates.json` exists; its rates are keyed by contract kind, or by kind and arena count for a heartbeat that carries `n_arenas`. Workers get neither rule | the pretraining beats (0, 0) at every step, so the progress rule would cancel it at 40 minutes; its utilisation read 14 to 87%, and its one link of 2 to 3 h ends at its time limit anyway. A worker's heartbeat sums the steps of every run it has open | the trainer beats the pretraining's step count, and the progress rule then covers it |
| 12-04 | watchdog (B8 round 5): a first pass acts on nothing. A pass is a first pass when there is no state file, the state file names another store, or the last pass is over 2 h old. It takes every earlier end into its baseline, cancels nothing (a stall is logged as not cancelled), and reports each running or planned run with no live link. It takes no baseline when sacct did not answer, a whole step raised, or the pass stopped on an error; the next pass is then a first pass again, and after 3 such passes in a row a person hears once | a watchdog started on a store with history must not resubmit or mark ends it did not see happen, and a baseline from a pass that did not finish would hide those ends for good | none |
| 12-04 | watchdog (B8 round 5): an error stays with its own job. An exception on one job, one ended job or one done/ file goes to a person once per step, job and message, is listed in status.json at every pass, and the pass goes on. State is saved after every Slurm action, and a cancel is recorded before its scancel. A link that died before its trainer started (no `trainer_start` in the chain log) goes to a person and marks nothing failed. A resubmission that `submit_link` keeps refusing goes to a person after 3 passes or an hour. A job the launcher's records list but squeue does not is not taken for ended while sacct calls it live, and after 30 minutes like that a person hears once. The watchdog lifts a node it excluded after 48 h; an entry a person wrote stays | one bad file or job must not stop the watchdog for every other run, and a pass killed midway must not repeat a Slurm action. A pass reads the launcher's records before squeue, so a listed job missing from squeue has left the queue unless sacct says otherwise | none |
| 12-04 | the watchdog's own job (B8 round 5): `pm watchdog --submit` runs it on `pi_fiete,ou_bcs_normal` with a 6 h limit and a pass every 600 s, and it submits its successor 20 minutes before its limit; `scancel --name=pm-watchdog -u $USER` stops the chain. A successor that finds the lock held retries every 30 s for 30 minutes, then reports to a person and exits with no successor. Slurm's word on a lock's holder counts only for a job named exactly `pm-watchdog`; any other holder's lock is stale once its pid is gone on this host, or once neither the lock nor status.json has been written for 30 minutes. `launcher.PARTITION_MAX_MIN` gains `ou_bcs_normal: 1440`. The first chain started 12-04 at about 20:08 UTC as job 31654674, from snapshot pm-watchdog-20261204-150841 (8b9a77b) | a 6 h job backfills within hours where a 24 h one can wait days; a `--once` run by hand inside an interactive job must not hold a successor for that job's whole time limit | none |
| 12-04 | watchdog (B8 round 5): a person's decisions win over its rules. For a run with a stop record, or a link end or queue outcome `stopped`, it never resubmits, reruns, widens or cancels anything, and it reads the stop before any end cause. A link the launcher ended `unclear` with `wait_for: person` (a scancel without pm stop) is reported once and left, unless the watchdog sent that scancel itself for a stall. A chain whose last event is the `submitted` of a job that never started and is gone is reported once and left. A test fails while a store end cause has no watchdog action | a person's stop must outlast every automatic rule; before B7 round 17 a stopped training could end with cause signal, so the stop record is read first | none |
| 12-04 | in-context adapter (B14): at test the agent runs without the teacher and without ε-greedy exploration (`NOT_AT_TEST`), and the aided arm's decode head is computed but never read. The state is None, read as zeros, until the first store-allowed step. A store-allowed episode may run only in an arena that has arrived. Evaluation runs batched from copies of the state and drops the copies (plan §2.6). TF32 stays off at test (`set_numerics`), although B13 trained with cuDNN TF32 on. One in-context protocol run per GPU | both aids are for training only; `run_lifetime(h0=None)` starts every training lifetime that way; batch-1 lifetimes replay bit for bit on an A100 with TF32 on or off (job 31606790); two or four runs on one A100 give 0.80 to 0.92 of one run's total throughput (job 31605447) | none; MPS might change the run count per GPU |
| 12-04 | k10pass is a schedule in the B6 driver (`run_k10pass`), not its own script. Trial t is keyed (store, t, arena, 0); a block-end update is the 1-based index of the block's last trial; there is no per-update evaluation; per_update.npz has one row per trial, with evaluation entries at their fill values. A trial's arena is derived from `k10pass_trials` and `arena_ids`, not recorded. The ictx plan refuses k10pass while the store refuses that record, by building the record and asking the store; B4/B5 round 15 accepts it, so the guard no longer refuses (B14) | one driver keeps keys, caps, fingerprints and store calls in one place, and a run must not fail validation at its end after its GPU time | a record field for the arena, if wanted |
| 12-04 | ictx driver and checks (B14): `DEFAULT_DRIVER["ictx"] = "ictx"`, and the driver refuses a method token in the run id's model part. Both protocol drivers (`ictx_run`, `iw_run`) end a planned run parent_changed right after the plan, before the model load, the ξ load and the scaffold check (B14 round 4). Protocol, probe and in-weights runs refuse xi tables whose recorded scaffold differs from the checkpoint config's on any `SCAFFOLD_KEYS` key, or that record none (`xi_tables.check_xi_scaffold`). The in-context weights are checked against their digest at the load, at every block start and boundary, and at the run's end (`Adapter.finish`). `protocol` and `store` keep public names (`git_code`, `sigterm_handler`, `stop`, `play`, `Killed`, `flatten`) that call the private ones at call time, and B14's modules use no other module's private names | the in-context agent has no method; a parent trained again with another scaffold would otherwise end its downstream runs refused, left planned on a stale sha256; tables of another scaffold would feed the agent another ξ code with no error; the evaluation fingerprint only compares each batch's before and after; tests that patch the private names keep working | none |
| 12-04 | B14's equivalence and timing runs: the noxi arm's equivalence is tested on CPU only. The GPU verdict feeds the collector the xi tables when the field differs from them, and reports the difference on its own. The GPU job also replayed the pilot's 2M checkpoint (read only, tuning set 9001). Gate G2's timing used B13's smoke checkpoints on test set 0 of stream 42, outside the store; no paper checkpoint has touched a test set | no noxi in-context checkpoint exists yet; a one-ulp field difference on another GPU (job 31622740) made the verdict depend on hardware while every output matched; G2 needs 30 arenas, which only test sets have, and nothing is selected on a smoke model | rerun the GPU job on the first noxi checkpoint |
| 12-04 | the arena-identity probe (plan §2.7) as pre-registered in the build notes (B14 rounds 1 to 3): its own 24 lifetimes per test set in random orders, keys at episode 1000 + lifetime, 16 lifetimes to train and 8 to score, ridge with λ = number of features, 100 within-lifetime permutations, recognition at blocks 9 and 29, the gain counted on revisits only, default schedule only. A paper probe runs as eight parts (one test set each, at worst about 1.1 to 1.4 h) and a pool that checks and concatenates them. The pool runs from its parts' commit and is stale when a part's states change after it (`pool_problems`; the `store.validate` hook is queued for B4/B5 round 16) | identity must not follow block index, λ is fixed before any test-set state is seen, and probe keys must not reuse protocol keys; one 8-set probe can pass the 6 h job limit; the pooled analysis must be the code the parts ran | none until a probe runs |
| 12-04 | **Jack to decide at R2. No paper probe runs until then.** The probe's primary readout and test are switchable (`PRIMARY_READOUT`, `PRIMARY_GAIN_TEST`) and stay at round 1's ("blockend", False); a paper part refuses other values, so a switch is a reviewed commit. Neither built readout can tell recognition failure from storage failure, with or without the zero-state control. Three designs could answer plan §2.7: (1) match the change one pass makes to a revisit's state against the same lifetime's own earlier states, with no training on the test arenas (smoke pilot 0.56 against chance 0.10, but ξ alone matched at 0.74); (2) split the protocol's own failed revisits into swaps, which head for another seen arena's goal (recognition failed), and searches, which approach no goal (storage failed), with no classifier at all; (3) report the probe as description only and drop the inference | the classifier trains on the test arenas, so the input alone names the arena: on smoke states at the first revisit pass, the full input, ξ alone and the north-facing view alone each score 1.000 (each arena sits in its own scaffold region, and every episode starts facing north). So block-end decoding cannot fail, and a gain over a control at ceiling cannot pass (B14 round 2 review, smoke job 31631241) | one constant each for the built readouts; designs 1 and 2 are new code |
| 12-04 | launcher (B7 round 17): `pm finish RUN --reason` refuses a training whose recorded commit lacks b024b0b (the trainer's finish read), a protocol run, a planned or complete training, the kinds `store.finish_refusal` names, and a training with no running link and no resume point; the four live trainings on 9ff3b74 are refused and still end with a plain scancel. A stopped protocol run is relabelled from killed, cause signal, to cause `stopped` (`store.relabel_stopped`) when the stop sent the SIGTERM or the end came at or after the stop; a run preempted and then stopped keeps cause signal. `submit_link` refuses a chain whose last submitted job has no `link_start` and that sacct shows CANCELLED, NODE_FAIL or BOOT_FAIL, unless `pm launch --resume` names the run. A stop on a run that completed anyway moves to `stops/lifted/` with `"moot": true`. The delta review's three should-fix items go to B7 round 18 and B8 round 6: the watchdog's own stall cancel of a link that never started would be refused (a `submit_link` keyword for the job the caller cancelled), the launcher and the watchdog must share one rule for an unstarted last link, and `pm finish` must not trust a running link whose trainer has not started when there is no resume point | a finish the trainer never reads leaves the run training to its cap; a person's stop must count toward neither cap; a chain whose next link a person cancelled while pending, or that a node failure ended before its start, must not restart by itself. The running watchdog's snapshot (8b9a77b) has round 16's `submit_link`, so the first should-fix item cannot reach it | none |
| 12-04 | launcher (B7 round 18): `submit_link(..., own_cancel=JOB)` lets the watchdog resubmit after its own cancel of a link that never started, for that job only, and the new `submitted` event records it; the watchdog must take JOB from its own cancel record, never from sacct, because a person's scancel of the same job looks the same there. `launcher.last_link_unstarted(run)` is the one rule for a chain's last link that never started (no Slurm call; other events after the submit do not matter), and B8 round 6 part B adopts it. With no resume point, pm finish refuses until the running link's trainer has started (the run's last move to running names that link's job). pm finish runs only from a git checkout and refuses from a code snapshot; pm stop from a snapshot still cancels links | the watchdog's own stall cancel must not wait for a person, while a person's cancel must; one fact had two rules and two messages; a start from update 0 removes a finish request; a snapshot has no history to place a run's commit in | none |
| 12-04 | store (B4/B5 round 16): a run that ends parent_changed more than 3 times in a row (`store.PARENT_CHANGED_LIMIT`) is planned again only on a person's `pm plan --rerun RID --reason TEXT --beyond-limit`, which its history entry logs and which starts the count again. parent_changed re-plans still count toward neither RESUBMIT_LIMIT nor KILL_LIMIT | since round 15 a re-plan takes the parent's current sha256, so one rewrite of the parent's file needs one re-plan, and two more cover a parent that writes the file again while the run waits. A fourth end in a row means a loop, and each lap loads the model again (minutes for Agent-HaSH's scaffold) | none |
| 12-04 | store (B4/B5 round 16): a training records a person's finish only when the trainer ended on it (end reason `finish_requested`), and the manifest and history entry keep the trainer's end reason. A run that ended for another reason records no finish, and the validator warns that the request is left over. Manifests from 9ff3b74 (the four live trainings) have no end reason | a request written after the last update boundary would otherwise mark a run that reached its cap as finished early | none |
| 12-04 | store (B4/B5 round 16): a complete run with writable paths is a validator warning, not a problem. `pm index` lists such runs, still writes the index and exits 0. Nothing in the store, the launcher or a training changes a mode | the six complete run directories left user-writable at 14:44 on 12-04 would otherwise fail validation until a person restores their modes; the restore waits for Jack | none |
| 12-04 | watchdog (B8 round 6, refining round 5's row on a person's decisions): once a stop is lifted, a training that reads killed with cause `stopped` stays a person's decision unless its ended link was submitted after the chain's last `stopped` or `stop_lifted` event; such a link came from a person's `--resume` and is judged like any other. With neither event in the chain, a person hears once. A link that never started is `launcher.last_link_unstarted` (whatever events follow its submit, such as a `finish_requested`), and a person hears once, except after the watchdog's own stall cancel as its state file records it: then it resubmits with `own_cancel`. A run with a finish request is watched as before. The lock records its process's boot id and start time, so a reused pid reads stale. A test that reads the real store runs under an audit hook that refuses writes through Python's I/O and os calls there | the chain's order, not the clocks, separates a stop's link from a resumed one; the watchdog must not wait for a person after its own cancel, and a person's scancel looks the same in sacct; round 5 sent a finish-requested link that never started to 3 refused submits with the wrong cause | none |
| 12-04 | store (B4/B5 round 17): a finish request records the most the run's current attempt had reached, from its heartbeat (`env_steps_at_request`, `update_at_request`); the heartbeat carries that count from link to link within an attempt (`attempt_env_steps`, `attempt_update`), and a start out of planned carries nothing. The trainer ends the run on the request only at the first update boundary at or past that count, so a link that takes over from update 0 trains back first. A run that ends on its own first records no finish and the validator warns that the request is left over; the validator also warns when a finish has fewer env steps than its request. A request with no count acts at the next boundary; the review found two cases where the trainer has progressed but the count is missing (an unreadable heartbeat, and a fresh link's first 120 s before its first counted beat), which B4/B5 round 18 closes. The manifest write race between the hook and pm stop is a written design, not built | a takeover from update 0 ended a restarted run as a valid finish at update 1; the race fix needs locks on 18 write sites and an NFS lease of about 90 s per dead node, and the live trainings would not take the lock | none |
| 12-04 | store (B4/B5 round 18): pm finish refuses and records nothing when heartbeat.json exists but cannot be read or holds a count field that is not a count; a missing heartbeat still gives a request with no count. The hook writes a link's first counted heartbeat at once, and a takeover carries the attempt's count from the same heartbeat read that decides its claim (a failed read refuses the start). A run at the end of its schedule ends schedule_end with a request on file, in train_navigate and the fake trainer alike. A whole float count reads as its int | a request during an NFS error or in a link's first 120 s recorded no count and could end a takeover at update 1; the schedule end is a reason that wins over a request | none |
| 12-04 | store (B4/B5 round 18 item 9): a config field added after runs were planned is registered with its default in `store.ADDED_CONFIG_FIELDS`. The config hash leaves a registered field out at its default, and config_changes reads it as its default when absent, so older runs plan and start under newer code; a non-default value, or an unregistered new field, still changes the hash. A field must be registered in the commit that adds it, before any run is planned from that code, and a registered default can never change | B17's two TrainConfig fields changed the hash of all seven planned trainings, so pm plan and the fresh-start recheck would have refused them | none until a field is registered |
| 12-04 | store (B4/B5 round 19 S2): a registered added config field's value never changes. test_store.py pins each in an append-only literal (`REGISTERED_ADDED_FIELDS`) that the registry must equal; a later change of the field's TrainConfig default goes in an append-only `DEFAULTS_CHANGED_AFTER_REGISTRATION` entry while the registered value stays. A build that registers a field adds it to the literal in the same commit | a changed registered value re-reads every manifest planned before the registration and fails those planned since | none; a deliberate default change needs one more literal entry |
| 12-04 | store (B4/B5 round 19 nit 5): a nested block that the added-field drop leaves empty is dropped too, so a new block of registered fields at their defaults reads as absent; a block empty from the start stays | the empty block stayed in the hash, so plan_run refused a re-plan that config_changes called the same run | none while the registry is empty |
| 12-04 | store (B4/B5 round 19 nit 6): the added-field rule applies to every config, protocol and probe configs included, and a registered key may not start with a protocol or probe config's top-level key | the launcher hashes protocol configs through config_hash with no run kind, so scoping the rule would split the launcher's protocol hash from plan_run's | a TrainConfig field named like a protocol key (`schedule`) cannot be registered |
| 12-04 | launcher (B7 rounds 19 and 19b): pm finish accepts a running training with no resume point whatever link is live, since a link that takes over keeps the request and trains back to its count. It refuses a failed or killed training with no resume point, which runs again only after `pm plan --rerun` (a new attempt, which removes a request), and a running training with a person's stop and no resume point, since no link can start to take that request over. Its lines and the `finish_requested` chain event name the request's `env_steps_at_request`. `FINISH_SINCE` is 0aaa439 (round 18's trainer), so pm finish refuses code from B4/B5 rounds 15 to 17: rounds 15 and 16 read a request but ignore its count (a takeover, or a link that resumes below the count, ends the run there), and round 17's trainer has a window of up to 120 s with no count at an attempt's first link | round 17 made a takeover keep the request, so the old refusal guarded nothing and its text was wrong; a round 17 request against a round 16 takeover ended the run at update 1; the stopped case was accepted with a promise that `pm launch --resume` refuses | none: the four live trainings run 9ff3b74 code and are refused either way |
| 12-04 | launcher (B7 round 19): `last_link_unstarted` counts a job's `trainer_start` as a start, so the watchdog resubmits a node failure of a link whose `link_start` line was lost instead of waiting for a person. Every child process in the tests gets a fake Slurm first on PATH, set for the whole run from pytest_configure, and the run fails on any child Slurm call other than squeue | a torn append could otherwise send a started link to a person; a fake-trainer test called the real squeue, and module-scoped fixtures' children could reach it | none |
| 12-04 | launcher (B7 rounds 19 and 19b): a tranche file key `hold: TEXT` makes pm plan (`--rerun` included), pm launch (a real launch, `--dry-run` and `--resume`) refuse that tranche, printing TEXT, while the file read or the store's committed copy of the same name has a non-empty hold; they write nothing. Under a hold pm finish still records a request and says it acts once the hold is lifted and the next link starts; it reads the hold first, so an unreadable tranche file refuses it with nothing recorded. Runs launched before a hold go on: the watchdog, workers and links do not read the tranche file | the B17 review planned and dry-run launched T3-meta-train.yaml in a scratch store while its only guard was a YAML comment, with T3's method still undecided; a rerun of a held tranche's protocol run went back to todo/ and a worker claimed it | none |
| 12-05 | **Jack's decision.** Agent-HaSH's protocol and training-curve runs (384) launch with the Fig 3 regression's F gap read as noise in the reference: on the final driver P and ACC match, and the gap is the reference losing 2 final-block episodes where the driver lost none. They go out as T1-agenthash-protocol-p0 (protocol seed 0 of every configuration, 48 runs, the G4 first tranche) and then T1-agenthash-protocol-p1-7 (336) | GPUs were idle and these runs are cheap and restartable; §4.1's gate read strictly would hold them for an F difference of two single episodes in the driver's favour | if Jack later reads the gap as a driver fault, the 384 runs are redone (about 100 GPU-hours) |
| 12-05 | **Jack's decision.** The aided arm's lifetimes (T4-ictx-gru512-xi-aided-s42 and -s43, kind ictx-aided-train) start at width 512 from the complete width-512 decode pretraining, before the pilot picks a width; plan §6's "chosen size" is not waited for | both width pilots were at 2 arenas with revisit success 0.2 to 0.37 and no trend, so the width choice could take days while GPUs sit idle | if the pilot picks 2048: a width-2048 decode pretraining (about 2 h) and two width-2048 lifetimes under a new model token |
| 12-05 | **Jack's decision.** T4's main arm (T4-ictx-gru512-noxi-s42, -s43, -xi-s42, -xi-s43, tranche T4-ictx-main-512) also starts at width 512 before the pilot picks a width: the pilot's width-512 recipe without its stop at 10 arenas, each seed on its own stream, to the 160M cap. The PPO arm's tuning waits for the width choice | as for the aided arm, the width choice could take days while GPUs sit idle | if the pilot picks 2048: four width-2048 trainings (about 45 h each) |
| 12-07 | **For Jack at R3.** T2's tuning selection read "success on the current arena" as the suite's code computes it (`cosyne2027/cl_results.py` summarise: the last arena after the last block, a[N-1][N-1]), not as the summary's P (the diagonal mean). The two readings choose the same configuration in 39 of the 40 cloning cells. In lwf noxi at 100 per arena the code's reading picks G_lwf_a10 (index 45) and P picks G_lwf_a0.1 (index 43). Panel B's cloning tranche (T2-iw-panelB-cloning) uses 45; reading P would redo those 16 runs. The PPO cells: no configuration of iw_ppo_grid_v1 reaches 0.5 for either method or arm (the best P is about 0.12, the best last-arena success 0.33), so all four use the registered fallback, which is Jack's at R3. Under the code's reading the fallback picks c00 (ppo-ewc noxi), c00 (ppo-ewc xi), c10 (ppo-naive noxi) and c05 (ppo-naive xi); under P it picks c00, c08, c04 and c01. PPO's panel B runs (64) wait for that decision, and for whether PPO enters panel B at all at these numbers. **Jack's decision, 12-08:** keep the code's reading (lwf noxi 100 stays G_lwf_a10); PPO enters panel B at the fallback picks under that reading (T2-iw-panelB-ppo, 64 runs); and the std-only advantage scaling configuration is approved for B11's grid (the shared-code edit to ppo.py), to be tuned before panel B's PPO cells are final. |
| 12-07 | **For Jack at R3.** Plan §2.6's rule on panel B's cloning runs (320, all valid) picks ER as the best in-weights agent: final success at 10 arenas, averaged over 100 and 200 per arena, without xi, 0.518. D3 lists XdG + SI and multi-head as given the arena's identity; its reason (the forward pass applies the current arena's mask) covers plain XdG too. Read literally, plain XdG is eligible and runner-up at 0.517; excluded, CLEAR is runner-up at 0.493. ER wins either way. The default schedule by the rule is 100: ER's plasticity at 100 is 0.768 against 0.9 x 0.844 = 0.760 at 200, a thin margin. ER's runs that do not depend on the default (30 arenas at 100 and 200, and curve points at 1M to 64M; 160 runs, T2-iw-best-er-a) were launched ahead of R3 on the fixed rule and are redone if R3 changes the agent. The 10- and 50-episode runs and the arm started from Agent-HaSH's controller follow the default schedule; on 12-08, with GPUs idle, they were launched on the rule's default of 100 (48 runs, T2-iw-best-er-b, ER's configuration selected at 100 for each arm) and are redone if R3 changes the agent or the default. **Jack's decision, 12-08:** plain XdG is excluded as given the arena's identity (runner-up CLEAR), and the default schedule stays 100. |
| 12-08 | the std-only advantage configuration (B11; Jack approved the shared-code edit on 12-08, the 12-07 row) is c13 of a new grid file, `iw_ppo_grid_v2.json`: v1's 13 configurations unchanged plus one axis, `adv_center` (true, the old normalisation; false, divide by the episode's sd and keep its mean, `PPOConfig.adv_center`). It was added after c00 to c12 ran, because B11's builder was refused the shared-code edit at the time (the 12-04 grid row). v1 is unchanged, so its 208 tuning runs and panel B's 64 PPO runs keep their recorded sha256. v2 names v1 by file and sha256, and the loader checks that v2's c00 to c12 are v1's with adv_center true. A spec records adv_center only when off, and `ppo.adv_center: True` is registered in `store.ADDED_CONFIG_FIELDS`, so every config planned before hashes as before (1,032 iw protocol runs and 10 trainings checked in a scratch store). c13's 16 tuning runs are tranche T2-iw-tune-stdadv (`--g13`, `--grid` v2), and `select_ppo_config` (now v2 by default) takes c13 beside c00 to c12 under the same rule. Tests: fast suite 1,571 passed; goldens 33 and test_continue 28 passed on an A100 node's CPU (job 32236417) | on one episode, subtracting the mean erases whether the episode beat the critic; v1's best P was about 0.12 | 16 tuning runs; if c13 is selected for a cell, that cell's 16 panel B PPO runs are planned again with `--grid` v2 `--grid-config c13` |
| 12-08 | B21's goal decoder (`analysis/paper_memory/goal_decode.py`) diagnoses failed revisits on its own k10pass lifetimes: 10 arenas, 16 per test set, episodes 2000 + l, sets 0-3 / 4-7 with 120 arenas per fold. Ridge (lambda = features, scales floored at 0.1 of the median) is fit and scored on arena-disjoint folds. Controls: input alone, zero-state, pre-find states, a position-only reference (the vector's chance line), a decoder fit on succeeded revisits only, and the aided arm's `goal_disp_head` applied as trained. Failed revisits are split decodes x follows (the policy's mean direction) at median angle <= 45 degrees (grid 30/60), each control through the same split, with swaps counted beside against foil goals | the arena-identity probe trained and scored on the same arenas, so the input alone named the arena; goals are drawn per arena, so on unseen arenas the input cannot name the goal; the sampled action carries the policy's spread (successful revisits 53 to 74 degrees off at the median, mean direction 32 to 59); swaps carved out first matched foil chance | none; a readout, nothing selected on it |
| 12-05 | launcher (B7 round 20): a held committed tranche holds every run id it lists, whatever tranche name a copy gives it: pm plan, pm launch (--dry-run and --resume too) and pm plan --rerun refuse such a run, naming the run and the held tranche, and pm finish names no pm launch for it. A committed tranche file that cannot be read, has a hold that is not text, or is held with runs that cannot be expanded refuses pm plan, pm launch and pm plan --rerun, naming the file. pm finish refuses only when a file of the run's own tranche cannot be read; for any other such committed file it records the request and warns on stderr, naming the file | the hold was keyed by the tranche's name, so a copy of a held tranche under another `tranche:` name planned and dry-run launched the same run ids (the round 19b review's probe) | none |
| 12-05 | launcher (B7 round 20): a submitted event records `own_cancel` only for the chain's last submitted link; a caller's job that is not that link goes in `own_cancel_ignored`, with the last link, and the submit goes on | with sacct unable to answer, submit_link recorded own_cancel for any job passed (5001 with last link 5002, the round 19 review's probe) | none |
| 12-10 | **Decided by Jack, 12-10.** Plan §2.5's one-goal rule is applied to the in-context agent: the main arm's success at N = 1 on the protocol is 0.113 (ξ) and 0.188 (no ξ) on 30x100 and 0.116 and 0.169 on k10pass (16 runs each), against the 0.9 the check needs, so its results are not read as memory results; the aided arm takes the in-context agent's place in Figure 6, labelled "given storage supervision", and the main arm moves to S4 with the check's numbers. The aided arm's own success at N = 1 is 0.556 (10x100) and 0.572 (10x200). Its remaining final cells (30 arenas at 100 and 200, 10 arenas at 10 and 50, k10pass; 80 runs, tranche T4-ictx-aided-full) run so it can fill panels C to E. B22's `--ictx-arm auto` computes the check from the store | the pre-registered rule; all four main trainings ended with their curriculum at 2-arena lifetimes (known_reached about 0.27), the aided arm at 4 | 80 protocol runs |
| 12-10 | **Decided by Jack, 12-10 (changes plan §7 decision 3).** The in-weights agents' cloning learner trains on the oracle's labels only after the agent's own first arrival at the goal in each arena (`after_find`, B25); before that the loss is masked, and no masked step enters a replay buffer. This replaces labels from the first episode in the main panels. The meta-learned agents' inner loop uses the same rule, before any meta-training launches. Panel B's cloning sets and the best agent's runs are rerun under it, with the configurations selected under the oracle's labels | ER with ξ reached ACC 1.0 from its 1M and 4M checkpoints with labels from the first episode: every gradient step wrote the goal before the agent had found it, while the in-context agent and Agent-HaSH get the goal only when they reach it | retuning each method under `after_find` (about 650 tuning runs) instead of reusing the oracle-label selections |
| 12-10 | **Decided by Jack, 12-10.** The meta-learned agent's main-panel test is the better of plain gradient steps and the best in-weights method, chosen on the test sets; the caption says the choice favours the meta-learned agent | plan silent; the bias runs in the conservative direction | none |
| 12-10 | **Decided by Jack, 12-10.** The trained-region test sets (S5, B24) are paired with the held-out set of the same protocol seed: same walls, goals, start cells and action noise; only placements differ | a paired comparison shows what familiar scaffold positions do and nothing else | none |
| 12-10 | **Decided by Jack, 12-10 (T3 recipe, from B17 round 5).** T3's four meta-trainings, without and with ξ, add a penalty on recurrent weight growth to the outer objective: 10 relu(sigma - 1.25)^2, with sigma the largest singular value of the start's W_hh, plus the same on each row's adapted W_hh at the lifetime's end (the mean over all 16 rows, a row set aside counted at its last finite weights), both first order and added to the W_hh gradient before the clip (`--meta_whh_start_coef 10 --meta_whh_end_coef 10 --meta_whh_sigma_max 1.25`). The outer Adam stays at 3e-4 and the inner learner stays R_none, with the after-find labels. Each training stops by the flat-or-capped rule, so a plateau ends it early. B17 round 6 confirmed the recipe under the after-find mask (`--meta_label_mode after_find`; the outer loss keeps the oracle's labels): over 30 updates at 10 arenas 21 rows were set aside, none after u11, against 28 in round 5, and the start's sigma held at 1.14, under the threshold; rows found 0.45 to 0.59 of their arenas | without it a fresh start diverges at either outer lr: at 2 arenas the run fails at u22 (3e-4) or u64 (1e-4), and at 10 arenas lr 1e-4 loses 211 of 320 rows in 20 updates; with it, 2 rows set aside in 65 updates at 2 arenas, and at 10 arenas none over u131 to u174 of a 200-update run, though its outer loss was flat at about 1.78 from u21 (8M to 70M env steps); with the end penalty alone the start's sigma reached 1.92 by u26; both clips already bind and do not bound Adam's step. The review of rounds 4 and 5 found defaults bit-identical to before on CPU and an A100 and the penalty's gradient correct against finite differences | three flags in the held tranche; about 40 A100-hours per training at the cap |
| 12-04 | **Decided with the T3 recipe, 12-10 (R_none).** T3's inner learner is B10 grid v2's R_none, B11's naive cloning learner: one step per new-arena trial at lr 1.25e-4, the row's gradient clipped at 1.0, Adam with torch's defaults and moments kept across arenas, no step on a pass trial or on a trial with no label (B17 round 1) | a naive test of a meta-trained start then runs the learner the start was meta-trained for (G1), and R_none is grid v2's naive reference; the review notes that T2 selects its own naive configuration, which may differ | none; another `--meta_inner_config` in the held tranche |
| 12-04 | **Decided with the T3 recipe, 12-10 (outer lr 3e-4).** The outer step is one step of the trainer's Adam at 3e-4, clipped at 1.0, on the mean of the outer gradients over the update's surviving rows (`_step_start` divides by the rows kept) (B17 round 1) | the plan names first-order meta-learning but no outer optimizer, and these are T2's and T4's optimizer settings; without ξ a fresh start diverged after 19 updates at this lr (job 31692935), and from T2's s32M checkpoint the outer loss rose by about 2 standard errors at it (job 31704519) | none; a flag in the held tranche |
| 12-04 | The 16 rows of an update run as two lifetimes of 8, one after the other, summed into one outer step (B17 round 1) | train_navigate runs one stream lifetime per 8-row block (`--envs_per_world 20` at `envs=10`), as T4 does, so the 16 rows see two lifetimes' arenas; one batch of 16 would put every row in the same arenas | none |
| 12-04 | **Decided by Jack, 12-11 (the in-sample newest arena): approved as built, with the T3 recipe.** The outer loss is each arena's masked mean cloning NLL over the trials the lifetime recorded (the new-arena trials and the pass) at the adapted weights, then the mean over the arenas; for the newest arena these are the trials its inner steps trained on (B17 round 1) | each arena weighs the same, so forgetting the oldest counts as much as failing the newest; reusing the trials costs no extra episodes | none; a change in `outer_gradient` before launch |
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
| 12-04 | **Decided by Jack, 12-11 (the set-aside rule): approved as built, with the T3 recipe.** A row whose collector step, inner step or outer loss is not finite is set aside for the rest of its lifetime: it holds the starting weights, acts from zero features, takes no step and is left out of the outer gradient and the update's means; the log counts `rows_diverged`, and an update with no row left takes no step (B17 round 1) | plain steps from a fresh width-1024 start overflow the ReLU state after about 35 steps (job 31686668); without the rule one row's NaN ends the training, and B11's learner has no rule to copy; the outer gradient then gets no signal that a start makes the inner loop unstable | none; a few lines in `RowsAgent`, `inner_step` and `outer_gradient` |
| 12-04 | **Decided by Jack, 12-11 (the float32 G1 gate): approved as built, with the T3 recipe.** G1 is gated in float64 at 1e-6 of a step, and the float32 run is reported against B11's own learner in float32 against float64 (B17 round 1) | in float64 only the order of sums differs; in float32 Adam turns rounding in tiny gradient entries into differences of up to a step, so the fair float32 yardstick is rounding's effect on B11's learner itself | none |
| 12-04 | T3's tranche uses profile train-ictx (5.5 h links, exit floor 32 min, a resume point every 2 updates) (B17 round 1) | an update at 10 arenas and 16 rows takes at most 8.6 min on an A100 (job 31689696), under the profile's update_min of 13.3 min | none; a profile change in the held tranche |
| 12-04 | A meta-training fails (FloatingPointError, recorded by the store) after 3 updates in a row with every row set aside; the count is saved in checkpoints and resume points (B17 round 2) | with no outer step the start stays as it was, so a run like job 31692935 would burn 5.5 h links to the cap; a run that loses some rows but not all (job 31697760) never counts | none: only a meta-training counts |
| 12-04 | Each update's row counts and survivor means go to `<save_dir>/meta.jsonl` and one log line, and the row counts to the heartbeat (`meta_*`) (B17 round 2) | under `WANDB_MODE=disabled` they reached stdout only; B16's `lifetime_ppo.jsonl` is the same pattern in the same directory | none: other runs' heartbeats and logs are unchanged |
| 12-04 | The means over surviving rows are named `*_surv` and always reported beside `rows_kept` of `rows_total` (B17 round 2) | a survivor mean read alone looks healthy while rows are lost (job 31692935, u14 to u19) | none |
| 12-04 | **Decided by Jack, 12-11 (the set-aside rule): approved as built, with the T3 recipe.** Set-aside rows keep acting from zero features, their steps count toward the step targets and the 160M cap, and their trials count in the curriculum gate's window (B17 round 2) | round 1's behaviour, kept until Jack decides (round 2's item 8) | none; a mask in the step count and the gate |
| 12-04 | A meta-training refuses `--sup_epochs`, `--sup_value_targets` and `--sup_accum_chunks`, given or set, except that a fork may give the default value to reset an inherited one (a T2 start needs `--sup_value_targets mc`) (B17 round 2) | it replaces the supervised update, so they would do nothing; T2's pretraining has `--sup_value_targets ppo`, which a fork inherits | none: train_navigate refuses them only with `--meta_inner_config` |
| 12-04 | A meta-training's evals are tagged `_unadapted` (B17 round 2) | they play the start without any inner step; the log parsers that match `[navigate_u<N>]` or `navigate_u<N>]` skip them (`analysis/nav_tri/collect_results.py` matches an unbracketed `navigate_u(\d+)`, but reads only nav_tri logs) | none: other runs' eval tags are unchanged |
| 12-04 | B11's command line refuses a meta run id (B17 round 2) | only meta's driver checks the parent and fills in its inner learner | none: no protocol run has a meta id |
| 12-04 | The T3 tranche is checked against T2's flags by a test, not written by a script (B17 round 2) | the script round 1 named was not in the tree | none |
| 12-04 | **Decided by Jack, 12-11 (the float32 G1 gate): approved as built, with the T3 recipe.** Float32 G1 stays a report beside its yardstick, with no pass criterion (B17 round 2) | Jack's to set (round 2's item 9); B11's own learner moves up to 5.2 steps under float32 rounding | none |
| 12-04 | B17's two TrainConfig fields are registered in `store.ADDED_CONFIG_FIELDS` at TrainConfig's defaults (`meta_inner_config` "", `meta_per_weight_lr` False) and pinned in test_store.py's `REGISTERED_ADDED_FIELDS`, in the commit that adds them (B17 round 3) | B4/B5 round 18's rule for a field added after runs were planned; without it every planned training's config would hash otherwise under B17's code | none for the 7 planned trainings: under B17's code they hash as stored and `config_changes` finds no change (job 31725863); a manifest planned from this code on hashes without the two fields at their defaults, so code from before B4/B5 round 18 cannot validate it (B4/B5 round 19 nit 7) |
| 12-04 | The T3 tranche is held with `hold:` naming Jack's decision, in place of the header comment (B17 round 3) | B7 round 19's key: pm plan and pm launch refuse a held tranche and write nothing; the comment stopped nothing (the B17 review planned T3 in a scratch store) | none for running work; at round 3's base no copy under the same tranche name plans in any store, scratch included, until a commit removes the hold from the committed file, but a renamed copy without the hold key is not held (job 31729843); B7 round 20, in progress, holds every run id a held committed tranche lists, which closes that route |
| 12-04 | **Decided by Jack, 12-11 (the curriculum gate): approved as built, with the T3 recipe.** T3 uses T4's curriculum: the lifetime moves from 2 arenas toward 10 when known_reached reaches 0.9 over a window of 200 lifetimes (`--lifetime_gate 0.9 --lifetime_gate_window 200 --lifetime_gate_start 2`) (B17 round 1, a row from round 3) | T3's lifetimes are T4's; but a meta-training resets the state every trial, so success comes only from at most 9 plain steps, and a fresh start read known_reached 0.22 at 10 arenas (G2), so the gate may never open | none; tranche flags before launch (a lower gate, or `--lifetime_gate_start 10` for a fixed 10-arena lifetime) |
| 12-04 | **Decided by Jack, 12-11 (a protocol test whose plain steps diverge): approved as built, with the T3 recipe.** B11's learner has no NaN guard (no finite check in `inweights_adapter.py` or `hopfield_nav/training/clone_methods.py`), so a protocol test whose plain steps make the weights or the state non-finite ends as a failed run. B17 adds no guard; Jack decides whether such a test counts as a failure with 0 success or is set aside and reported (B17 round 4) | a meta-trained start is trained for at most 90 plain steps in a lifetime (10 arenas, at most 9 steps each), and a 30x200 test takes about 6,000; the same gap applies to T2's in-weights tests, which run the same learner | none for running trainings; until Jack decides, a diverged in-weights test, T2's or T3's, ends as a failed run |
| 12-10 | Figure 6's panels B and C at schedules 100 and 200 use the first 10 blocks of the 30-arena runs where they exist, else the 10-arena runs; each row records its source (B22) | one source per cell, and the 30-arena runs are the larger sample | rerender |
| 12-10 | The best in-weights agent is chosen on 10-arena runs at final; PPO, ahc and the methods given the arena's identity are excluded; a method missing a schedule is left out and listed; ties go alphabetically (B22) | the rule must be fixed before the numbers are read | rerender |
| 12-10 | The default schedule follows plan §2.6's rule, with a `--schedule` override (B22) | the plan's rule; P100 0.7675 against 0.9 × P200 0.760 picks 100 | rerender |
| 12-10 | The meta-learned agent's main-panel test is the better of its two tests (decided 12-10); if only one schedule has runs it scores on that one and lists the other; every sidecar, `render.json` and `captions.md` say the choice favours it (B22) | Jack's 12-10 decision | rerender |
| 12-10 | Panel E's forgetting curve is the mean of a[j+d][j] over j = 0 to 9 for d = 0 to 20; the supplement curve uses every arena, with 30 − d arenas behind each point (B22) | a fixed set of arenas behind every main-panel point | rerender |
| 12-10 | Steps on panel F come from each checkpoint's recorded `cum_env_steps` where present, else the label rule; F's final point comes from B and C's runs; a step target within 1% of final's steps is not drawn and is listed in `same_point` (B22) | one point per training state; Agent-HaSH u1000 and final differ by 0.0036 in ACC | rerender |
| 12-10 | S5's matrices come from summary.json's `a`; ahc appears in S5's second-pretraining table (10-arena runs at final, against pre at the same cell); the pilot appears in S4 (B22) | the stored per-block matrix is the scored one | rerender |
| 12-10 | Panel D's training-N tick per model is the curriculum's last gate value from each training's log, the lowest over seeds, capped at 10; Agent-HaSH's tick is at 10; in-weights agents get none (B22) | N is where the curriculum stopped; the in-weights agents have no curriculum | rerender |
| 12-10 | The one-goal check reads `success_vs_n[0]` of the final 30-arena runs (every schedule, k10pass included), else the 10-arena runs; the path ratio is each run's median over successful episodes at blockend [0, 0], aggregated as in §2.6; the main arm passes only if every input arm with runs passes. The median replaces the mean (B22 round 2) | Agent-HaSH's mean ratio is 1.647, over the 1.5 limit, while its median is 1.402, and the runbook's Agent-HaSH rows report medians; the mean stays in the output as `path_ratio_mean`. On 12-10: main view only 0.194 and ξ 0.116 at N = 1, aided 0.564, so `--ictx-arm auto` shows the aided arm | rerender |
| 12-10 | Label modes: the figure's one mapping is `registry.LABEL_MODES` (label token to mode); runs without a token are labelled "labels from the first episode"; the after-find rows are listed as missing until B25's `-af` token is added there; the best-agent rule and panels C to F read the first-episode runs until the after-find reruns exist (B22 round 2) | Jack's 12-10 decision 3; how to treat partial after-find coverage is left for when the runs exist | add the token, rerender |
| 12-10 | S5 fading has one curve per schedule within 10 arenas, from the 30-arena runs' first 10 blocks at 100 and 200 where they exist; S5's trained-region rows and S4's probe are listed as missing until their runs exist (B22 round 2) | as panels B and C | rerender |
| 12-09 | trained-region test sets (S5, B24) are `test_same_p{p}_n30.json`, protocol seeds 0 to 7 per stream: 30 arenas at placements the stream's lines trained on (the initial draw's 20 left out), every pair at least 80 cells apart (`make_val_set(..., space_same=True)`), new walls, reserved goals, no exact stream arena | the plan's rule; the initial draw was never trained on | before any run reads them, re-mint (seconds a set) and rebuild their xi tables (about 45 s a stream on an A100); after, every run on them is rerun |
| 12-09 | a run on a trained-region set has its held-out twin's id plus `--same`; tranche key `testset: same`; `results.table` reads held-out runs unless `region=` says otherwise, and `results.region_of` gives `held_out` only to an id with no set suffix (B24 round 2) | ids never collide, no manifest or index field changes, and a main figure cannot pick up a trained-region run | a code change while no `--same` run exists |
| 12-09 | `test_same` is a registry kind under contract v1 with v1's test values (seeds 0 to 7, n 30, final True); contract_v1.json and its sha256 unchanged, no reinstall | additive; reinstall's dry run on a copy of the store's contract does nothing | code only |
| 12-10 | watchdog (B8 round 7): a pass whose writes the file system refuses for room (EDQUOT or ENOSPC) sends an `alert` for a person that creates no file (stderr, and an append to events.log if it exists) naming the errno, the file, the pool's 1,100,000-file limit and df -i's count; no Slurm action whose record cannot be saved first is taken. The successor logs to scratch, or to ~/pm_watchdog_logs when scratch takes no new file, after such a pass or under 10,000 files of headroom. A job that cannot create its lock waits for room until its successor is due, submits it with an off-pool log, and exits with no pass. `alert` counts as a person report | on 12-10 the pool's per-user file quota stopped the store from 08:14 to 14:28 UTC and the watchdog's successor 32512245 FAILED at start because Slurm could not open its log on the pool | none |
| 12-10 | watchdog (B8 round 7): each pass records the pool's used file count (df -i's IUsed) in status.json as `pool_files` and alerts once when the headroom under 1,100,000 falls below 50,000 and once more below 10,000; `pm status` prints the count, LOW under 50,000. The limit is a constant (`POOL_FILE_LIMIT`) because NFS does not report the user quota | the same incident; the quota cannot be read | none |
| 12-10 | watchdog (B8 round 7): when results_sync is on the tree, each pass reads `results_sync.latest_status()` and alerts when the copy is not ok or its last push is over 30 h old, once per record and once a day while stale. B20's own watchdog hook is dropped for this one | the nightly copy must not fail unseen | none |
| 12-10 | launcher (B7 round 21): pm launch reuses the newest snapshot an earlier launch made of the same commit when its GIT_COMMIT records that sha with dirty false and its files are exactly git archive's (bytecode caches of the commit's modules aside); the batch record names it and adds `snapshot_reused` | the pool refused every new file from 08:14 to 14:28 UTC at its per-user quota (about 1.1M); about 400k files were snapshots, 14 of commit 492461c from a top-up loop | a moved or deleted snapshot now breaks every batch that names it, so clean up by batch record, not by the stamp in the name |
| 12-10 | launcher (B7 round 21): in pm launch a write refused with EDQUOT is one line naming the file, the store, the pool's limit and any jobs already submitted; a part-made snapshot is removed; pm launch warns below 50,000 free files under a fixed 1.1M limit, by df -i's used count. take_lock (pm plan, pm worker, the watchdog) is unchanged | launches and the watchdog's successor failed with tracebacks; NFS does not report the user quota; B8 round 7 handles the watchdog's own lock | none |
| 12-05, rev. 12-10 | results sync (B20): anything unexpected where the copy set reaches stops the whole sync and names the file. That means a symlink (a top-level directory such as grids/ included, and any directory on the way down diagnostics/goal_decode/ or probes/), a listed name that is not a regular file, an array or non-text suffix, a NUL byte, a file over 8 MiB, or a set over 256 MiB (checked as files are read). A file of exactly a cap passes. Only the store's temp files and the non-directories in runs/, diagnostics/goal_decode/ and probes/ are left out, and they are listed | a nightly record that silently skipped a file would look complete | a night's copy waits until a person moves the file aside; at the 12-10 growth rate the set cap and the runs.csv cap both stop every sync near 12,000 runs, so a cap must be raised before then |
| 12-05 | results sync (B20): a rejected push keeps the local commit, records pushed false and exits 1. It is not retried, and nothing fetches, merges or forces; a person reconciles | a non-fast-forward means someone else wrote the branch | pushes stop until a person resolves it |
| 12-05 | results sync (B20): the remote is an allow-list. It is either the origin `git@github.com:JGKing88/complementary-learning-systems.git` exactly, only from the real store and never while PYTEST_CURRENT_TEST is set, or the absolute path of an existing local bare repository, symlinks resolved. Everything else is refused before any write | no test or scratch store can reach GitHub, and no config alias can redirect the push | none |
| 12-05, rev. 12-10 | results sync (B20): git reads only the results repository's own config (GIT_CONFIG_NOSYSTEM=1, GIT_CONFIG_GLOBAL=/dev/null, the caller's GIT_* removed except the four ssh ones). That config may hold only the five keys a fresh repository has (core.repositoryformatversion, core.filemode, core.bare, core.logallrefupdates, pmresultssync.store, read with --no-includes); any other key stops the sync before any write, by name. The push runs with protocol.allow=never plus protocol.file.allow=always to a path, or protocol.ssh.allow=always to the origin. No hook of the results repository runs (core.hooksPath=/dev/null, empty template); a local bare remote's own receive hooks do run | in the reviews' probes, a url rewrite or hook in ~/.gitconfig, and a pushInsteadOf, include.path or ssh rewrite in the repository's own config, redirected or blocked the push | Jack's credential helper no longer applies to the sync (it served only https); any setting a person adds to the results repository's config stops the sync until removed |
| 12-05 | results sync (B20): a stale branch lock and the .init directories of killed first syncs are named in the record and on stderr, never removed by the sync | an automatic removal could break a sync that is running | a killed sync can block later syncs until a person removes its lock |
| 12-05, rev. 12-10 | results sync (B20): the branch is an orphan holding only results/paper_memory/, in a bare repository beside the store, cls_runs/paper_memory_results.git. The copy set is runs/*/manifest.json and summary.json (smoke and regression runs included), index/runs.csv, grids/, every file under contract/ (retired included), only sha256.json under testsets/s<stream>/, diagnostics/goal_decode/<label>/<split>/summary.json and summary.md, and probes/<probe>/<axis>/<run>/run.json, lifetime_ppo.jsonl and arena_hashes.jsonl | it never merges into main and needs none of the code's history; retired contracts record what earlier runs ran under; the decoder summaries and probe records are results (lifetime_ppo.jsonl sets the grid's lr axis), while trials.npz, world.json (mode 600), logs and checkpoints are arrays, inputs or bulk | the 12-10 set is 5,194 files, 56.9 MB, 2,595 runs (job 32467379) |
| 12-05, rev. 12-10 | results sync (B20): these stay out of the copy set until Jack decides at R2: capacity/ (T5's scores, 738 JSON files, 8.2 MB on 12-05), daily notes, the ledger, the events log, test-set provenance, stream metadata, superseded summaries, tranche files as launched (queue/), xi_tables/ (arrays), stand_in/ (a checkpoint), the decoder's trials.npz, and the probes' world.json, logs and checkpoints | the spec's list names none of them | none until decided; adding one is a line in collect() |
| 12-05, rev. 12-10 | results sync (B20): the nightly chain is a self-resubmitting `pm-results-sync` job on mit_normal (1 CPU, 2 GB, 10 minutes, 06:00 UTC), run from one code snapshot and logging to cls_runs/logs/pm_results_sync_<job>.out. Each link submits its successor before it syncs, unless another `pm-results-sync` job is pending (that job continues the chain) or a started one has a lower job id. A link that sees a started lower-id link is a duplicate: it does not sync, writes a `duplicate` record, and submits the successor if no link is pending both at once and 60 s later (DUPLICATE_RECHECK_S). A link that sees a pending one syncs. `--start` checks the queue before it makes its snapshot and writes a `started` record. Every sbatch call runs without the process's SBATCH_* variables. A code fix reaches the chain only through `scancel --name=pm-results-sync -u $USER` and a new `--start` | a failed night must not end the chain; with two chains, a duplicate that submitted nothing could end both (the round 3 review's reproduction), and one that submitted at once would keep two chains whose links start together | one 10-minute mit_normal job a night; start it with PM_ROOT unset so the start record lands in the real store |
| 12-10 | results sync (B20): `pm results-sync --status` and `latest_status()` return a SyncStatus (record, outcome, ok, pushed, finished, error, last_pushed, stale, successor, reason; documented, names and meanings fixed). ok needs the newest sync committed or unchanged and pushed (or --no-push), a push within 30 h (until the first push, counted from the newest --start), and the newest link's successor submitted or pending; --status exits 1 otherwise. B8's watchdog reads `latest_status()` at every pass and alerts once per record, and once a day while the copy is stale. Nothing stops the chain on a failure | the round 3 review showed four broken states that read ok; an auto-stop would lose every night after it | before the first --start the watchdog alerts once a day (no record); the orchestrator starts the chain when B20 lands, so it does not fire |
| 12-10 | results sync (B20): a link runs with none of the submitter's GIT_*, SSH_*, PM_* or SBATCH_* variables (nor CLS_RUNS); `env -u` in the job script removes them, with names taken from the submitting process. sbatch itself runs with SBATCH_* taken out and put back | --export=NONE loads the login environment, which no test can check; sbatch reads SBATCH_* as options | an SBATCH_ACCOUNT or SBATCH_EXPORT in the starter's shell no longer reaches the chain |
| 12-10 | results sync (B20): one chain hole is kept. With two chains (a link submitted while squeue was down, or by hand), if the higher-id link starts first and the lower-id one starts while it runs, both sync; update-ref lets one move the branch, and the other records unchanged or failed (a failed one, if newest, makes the status not ok until the next push). The round 3 hole where the chain could end is closed. No per-night claim file | the cheaper fix suffices; the remaining hole needs two chains and costs at most one night's false alert | none |
| 12-10 | results sync (B20): the copy set goes past §6's list. Besides runs' manifests and summaries, the index, grids, contracts and test-set hashes, it copies records §6 does not name: diagnostics/goal_decode/<label>/<split>/summary.json and summary.md, and the probes' run.json, lifetime_ppo.jsonl (which sets the grid's lr axis) and arena_hashes.jsonl | they are results or the records results are read from; §6's list predates the decoder and the probes | 12-10: 5,319 files and 2,676 runs in the set |
| 12-10 | results sync (B20): the results repository stays a few files. After each sync that is not a dry run, `git repack -a -d --keep-unreachable` packs any loose objects; a failed pack is recorded and the push goes on. A write refused for a full file system or quota fails with an error that says so, and names both errors when the record write also fails | the pool hit its file quota on 12-10 and store writes failed for six hours; a first sync writes 8,026 loose objects | 8 files (5.4 MB) after a first sync of the 12-10 store; one record file per link a night |
| 12-10 | label modes (B25): B25's form of after_find: in each arena the loss is masked until the agent's first arrival at the goal in a store-allowed episode; that episode is labelled in full (its steps from outside the goal radius; the arrival step has no label, as under the oracle), and so is every later store-allowed episode in the arena, reached or not. A masked episode takes no update and reaches no method's hooks or buffers; arrivals in evaluation episodes do not count. A run id names the mode after the method (`iw-er-af-pre`, `meta-naive-af-pre`), and the reruns copy their tranches with `label_mode_tranche`, keeping the configurations selected under the oracle. The meta inner loop calls the same function (`label_modes.after_find_mask`) | counting the find episode uses the one trajectory known to reach the goal, and the agent has then reached it, which is the condition the in-context agent and Agent-HaSH get the goal under; a new token keeps every oracle run and its id valid beside its rerun | rerun only the af runs if the find episode should not count, or count only its steps after some point; the contract's hash changes once (`pm contract reinstall --apply` with workers stopped, together with B23's) |
| 12-09 | grid arm (B23): the grid arm feeds the smoothed grid code the scaffold encoder reads (lambdas 11, 12, 13, Npos 1716, fwhm_ratio 0.25; 434 numbers at the snapped cell plus the arena offset, clipped to the scaffold) through the existing `grid_code` channel, as the last input columns, with no ξ and no auxiliary loss | plan §2.1's "scaffold only" rung: the encoder's own input, so ξ against it isolates the encoder; the collector already computes it without the 5 GB book | a contract version |
| 12-09 | grid arm (B23): the grid code is scaled to unit variance per element by ξ's rule and function (1 / std over the rect training region, floor 0.01 × the median std, no centring), held in the agent buffer `grid_code_scale` | "scaled to unit variance per element as ξ is"; one function, so the two arms differ only in the vector | retrain the grid arm |
| 12-09 | grid arm (B23): grid tables are built on the CPU from the collector's own lookup for every test and tuning set (`pm grid build --stream S --all`), and the adapters read them by ξ's snapping rule | bit-exact on any host, no GPU or scaffold, seconds per stream | none |
| 12-09 | grid arm (B23): the contract gains the grid arm additively; landed with B25, the sha256 goes from the store's 3e300e4d to a34e981f (B25's 33da19e9 plus the grid arm), and the store needs one `pm contract reinstall --apply` with every worker stopped | no existing value changes; the old-against-new recheck of every run in a scratch copy of the store finds no difference | revert the commit and reinstall again |
| 12-09 | grid arm (B23): the in-context grid arm trains by DAgger only (ictx-train); the PPO, aided and decode-pretraining kinds keep their arms | the plan's priority 1 names the in-context agent trained by DAgger | a contract version |
| 12-09 | grid arm (B23): `T2-iw-ahc-grid-s42` (the transplant) adds the grid columns at zero | as for ξ; the controller's outputs stay bit-identical | none |
| 12-09 | grid arm (B23): `ictx_probe` and `goal_decode` are not extended to the grid arm | not in the brief; on a grid id they refuse before planning or loading (B23 round 2), so nothing reaches the store | pass the grid tables, as the adapters do |
| 12-09 | grid arm (B23): grid tables for B24's trained-region test sets come from the same `pm grid build` once those sets are minted | the build reads only the set file and the scaffold settings | none |
| 12-11 | launcher (B7 round 22): after a contract reinstall, a person may move a stopped training to the current code (`pm plan --rerun RUN --recode --reason TEXT`) once its old code can no longer start it: its recorded code freezes a contract other than the store's installed one, and this clean tree freezes the installed one. The config must hash the same. The move is logged in the run's history with both shas, both contracts, the reason, who and when; pm launch from the same commit then continues it from its resume point | the 12-11 reinstall (3e300e4d to a34e981f) left three T4 trainings pinned to code whose contract.check refuses every link (job 32579685); a chain finishes on the code it started with, and the store refuses a second sha | none; the history entry records the old code, and the resume point is kept |
| 12-03 | the PPO arm normalises advantages over real steps only (`--adv_norm_real_steps`, pinned in both PPO kinds) | it is exactly Agent-HaSH's normalisation on pools without padding, which every Agent-HaSH pool is (padded share 0.000, job 31543270); lifetime pools are about 4% padding untrained and 10 to 67% once rows end at found goals (job 31542165), where normalising over the padding biases the arm more as it learns | none before tuning |
| 12-03 | the PPO arm's tuning runs are their own contract kind, `ictx-ppo-tune` (stop at exactly 16M; their protocol runs may use tuning sets only); final runs are `ictx-ppo-train`, with no early stop. Both PPO kinds take the noxi and ξ arms only and pin the trial cap of 200, 8 environments, the main arm's gate and the PPO lifetime schedule with no supervised stage (B4/B5 round 12) | one kind cannot pin two budgets, and a tuning run must not be able to read a test set | none |
| 12-03 | the store's index readers (`runs()`, `table()`) refuse an index the store has moved past (StaleIndex, naming `pm index`) rather than drop or keep a changed run silently (B4/B5 rounds 12 and 13) | a figure then fails at its first call instead of quietly losing or gaining a run | none |

---

## 1. Threads and order

Seven threads. T0 blocks the rest; T1, T2, T4 and T5 then run in parallel;
T3 needs code from T2 and T4; T6 reads everything.

| thread | what | depends on | output |
|---|---|---|---|
| T0 foundation | code branch, stream files, test and tuning sets, contract, protocol driver, results store, launcher, watchdog | D1, D2, D9 | the shared machinery every run uses |
| T1 Agent-HaSH | seed 44; protocol runs; training-curve points | T0 | Agent-HaSH's points in every panel |
| T2 in-weights agents | rebuild on `NavAgent`; two pretrainings; tuning; the panel B set; PPO; the choice of best agent and default schedule; its 30-arena and short-schedule runs; the arm started from Agent-HaSH; training-curve points | T0 | panel B; the best agent in panels C to F |
| T3 meta-learned in-weights agents | the meta-learning loop; 4 meta-trainings; tests | T0; T2's agent and learner; T4's lifetime builder | its points in panels B to F |
| T4 in-context agent | trainer builds; pilot; main, aided and PPO arms; protocol runs; one-variable tests; identity probe | T0 | its points in panels B to F, and S4 |
| T5 Hebbian capacity test | the keys experiment's capacity curve | T0's test sets | the keys experiment, earlier in the paper |
| T6 analysis | scorer, loader, figures | T0's store, then every thread | Figure 6 and the supplement |

```
T0 foundation
 |-- T1 Agent-HaSH: seed 44, protocol runs ---------------------+
 |-- T5 Hebbian capacity (keys experiment)                      |
 |-- T2 in-weights: build, pretrain, tune, panel B set          |
 |       |-- best agent and default schedule (review R3) -------+-- 30-arena,
 |-- T4 in-context: build, pilot (R2), trainings ---------------+   short-schedule
 |-- T3 meta-learned: needs T2's learner and T4's lifetimes ----+   and curve runs
                                                                       |
                                                                  T6 figures
```

The order of work. Each step starts when the one before passes its gate (§5).

1. T0 builds. Seed 44's training (T1) starts at once, since it needs none of
   them. T5 runs as soon as the test sets exist.
2. Timing runs for every run type (gate G2), then the pilots: T2's
   pretrainings, T4's pilot, and a T3 smoke run.
3. T2's tuning and panel B set (the plan's run set 1). It picks the best
   in-weights agent and the default schedule.
4. T4's main, aided and PPO trainings. They are the longest, so they start
   as soon as the pilot passes and run alongside step 3.
5. T3's meta-trainings, once the best in-weights method is known.
6. The 30-arena and short-schedule runs for every model, then the
   training-curve points.
7. T6's figures.

If GPUs run short, the priority is T0, then T1 (cheap, and it checks the
protocol driver), then T4's trainings (longest), then T2, then T3.

---

## 2. Code base

**The base is main** (D1). Done 2026-12-02 on branch
`worktree-paper-memory-merge` and fast-forwarded into main by Jack: main
holds `worktree-embedding-paper-section` (78cb61b) and
`worktree-sensory-key-retrieval` merged (0c50850 and 88fbeec), a merge fix
(7454179) and a refreshed golden (ed82364). The steps below are the record of
how it was done and checked.
1. Merge `worktree-embedding-paper-section` at 78cb61b.
2. Merge `worktree-sensory-key-retrieval`. Three files conflict, each where
   both sides added code next to each other (merge base b8670f0):
   - `hopfield_nav/evaluation/protocols.py`: keep both sides. 78cb61b adds
     `EpisodeRecord.start_xy`; the other side adds `h_init`, `h_final`,
     `fresh_prev_displacement`, `memory_store_flag` and guards for a missing
     Hopfield memory.
   - `hopfield_nav/train_navigate.py`: take the other side's flag block.
     78cb61b's side of the conflict is empty, and `--distal_amp` is identical
     on both.
   - `analysis/continual/agenthash.py`: keep both argument blocks. 78cb61b's
     `run_sequential_heldout` ignores the state carry; the protocol driver
     (§3.3) replaces it, so nothing more is needed here.
3. Run the tests (`pytest hopfield_nav/tests`, including the golden
   observation tensors and `test_continue.py`) on a GPU node, not on a login
   node or the orchestrator's job.
4. Check that the merge leaves Agent-HaSH's training unchanged: its command,
   run for 5 updates on the merged branch, gives the same weights as on
   78cb61b, bit for bit.

**Every build** goes on a branch off main. Wave 1's working branch is
`worktree-pm-wave1`; builders work on it or on branches off it, and Jack
merges to main after review (§7). Seed 44 is the exception (D12).

**Every launch** runs from a snapshot (`scripts/snapshot_code.sh`, which
arrives with the merge), never from a live worktree. The snapshot's sha goes
into every manifest. Before merging anything back to `main`, every `M` line in
`git diff --name-status main HEAD` must be an intended change.

---

## 3. Foundation (thread 0) and the build list

Each build has acceptance tests and merges only when they pass.

### 3.1 Stream files

`pm stream export --seed s` replays Agent-HaSH's refresher with the run's
generator flags and seed, and writes `streams/stream_s.jsonl.gz`: one line per
update, holding that update's 20 arena specs (placement offset, wall seed,
goal cell, regime). Every model reads its arenas from this file and nothing
else.
- Lines are numbered 1 to 1,000, like the updates. Update u past 1,000 reads
  line ((u − 1) mod 1,000) + 1, the cycling rule of the plan's §2.5.
- The stream holds only what each update trained on. The refresher's
  initial draw is never trained on (cadence 1 redraws before update 1's
  rollouts) but is in `world.json`'s used set, so the stream's sidecar keeps
  it, and test sets exclude its wall seeds too. Arena regimes (exploit or
  explore) come from the training RNG and are not in the stream; only
  Agent-HaSH's own training used them.
- Lifetimes take the update's 20 arenas in file order: two disjoint
  lifetimes of 10.
- Acceptance: line 1,000 equals the last update's specs in the `world.json`
  of seeds 42 and 43; each model's loader rebuilds identical arenas (walls,
  panorama, goal) from the specs, checked by a hash per update that every
  training run writes to its manifest.

Seed 44's stream is exported once its run exists. If the replay cannot
reproduce `world.json` exactly, stop and report, since everything else
depends on it.

### 3.2 Test sets, tuning sets and start cells

`pm testset mint --stream s --protocol-seeds 0-7 --n 30` writes one file per
stream and protocol seed: 30 arenas in the held-out half at the 80-cell
spacing, walls from wall seeds the stream never used, and goals in the
stream's reserved cells (`--split place=ood,wall=held_out,goal=held_out`,
with the val seed derived from the stream, the kind and the protocol seed,
so that streams do not share walls). Runs with 10 arenas use the first 10.
Minting needs no scaffold. One `pm testset mint` command takes about a
minute, mostly reloading the stream and its 20,020 wall codes.

Tuning sets (D9) are minted the same way, with protocol seeds 9001 and 9002,
10 arenas, and wall seeds disjoint from every test set of that stream.

Every episode's start cell comes from one function,
`start_cell(stream, protocol_seed, phase, update, arena, episode)`. It is a
counter-based random generator keyed on those values, where `phase` is the
store-allowed episode, the per-update evaluation or the block-end
evaluation. Every model in a comparison then starts each episode at the same
cell. It draws uniformly over the arena's cells outside the goal radius (at
radius 1, every cell but the goal and its 4 neighbours; at radius 0.5, every
cell but the goal, the old protocol's rule).

Acceptance:
- no test or tuning arena lies in the training half;
- no test or tuning wall seed appears in the stream;
- every goal is in a reserved cell;
- arenas are at least 80 cells apart;
- no tuning wall seed appears in a test set;
- every file has a sha256 hash, which the contract records.

### 3.3 The protocol driver

One implementation of the plan's §2.6, `analysis/paper_memory/protocol.py`,
with one adapter per model. The driver owns arena order, start cells, step
caps, scoring and the records. An adapter only acts.

| adapter method | Agent-HaSH | in-weights and meta-learned agents | in-context agent |
|---|---|---|---|
| `begin_episode(arena, start, mode)` | reset the controller's state; the memory is kept | reset the state | carry the state (store-allowed episodes) or take a copy (evaluation episodes) |
| `act(obs)` | sampled action | sampled action | sampled action |
| `end_episode(mode)` | store-allowed: the oracle stores at the first arrival, then locks | store-allowed: one learning update (cloning or PPO, with the method's hooks) | store-allowed: keep the final state; evaluation: discard the copy |
| `block_boundary(k)` | nothing | the method's block hooks | nothing |
| `fingerprint()` | hash of the memory matrix | hash of the weights | hash of the state |

The driver runs:
- per update, one store-allowed episode (cap 200), then one evaluation
  episode in every arena seen so far (cap 100), batched across the arenas in
  one forward pass;
- after each block, 20 evaluation episodes in every seen arena, batched;
- every evaluation episode with learning and storing off, checked by
  `fingerprint()` before and after: if they differ, the run fails.

Batching matters for cost. The old held-out evaluation took 7 to 9 minutes
per protocol seed at 5 arenas, stepping one episode at a time; a 30-arena run
at 200 per arena has about 31 times as many evaluation episodes.

Acceptance:
1. Regression: the Agent-HaSH adapter at Cosyne Fig 3's settings (5 arenas,
   200 per arena, goal radius 0.5, the `--env_seed` arenas) agrees with
   `cosyne_hash_31281724`'s scores for seed 42 within one standard error over
   8 protocol seeds. Exact equality is not expected, because the start cells
   come from a different generator.
2. The fingerprint check fails a deliberately broken adapter that learns
   during evaluation.
3. Two adapters given the same test set get identical arenas and start cells,
   logged per episode.
4. Batched and unbatched evaluation give the same success on a 3-arena run
   with fixed seeds.

### 3.4 The contract

`analysis/paper_memory/contract.py` freezes every setting the comparison
depends on, in one file with a hash (`contract/contract_v1.json`). Every
training and protocol entry point calls `contract.check(kind, arm, config)`
at start, refuses to run on a mismatch, and writes the contract's hash into
its manifest. Changing the contract is Jack's decision and makes a new
version.

| group | frozen values |
|---|---|
| environment | Agent-HaSH's generator flags (plan §1): size 20, 60 rays, wall resolution 4, panorama amplitude 1, goal radius 1, polar steps of 0.5 to 1 cell |
| reward inputs | the current- and previous-reward inputs carry goal 2.0 and time −0.05 only |
| PPO returns | Agent-HaSH's shaped reward exactly: novelty 0.3 scaled by cells remaining and capped at 10, wall 0.1, persistence 0.2 scored on the commanded action; the discount and GAE λ of its run |
| inputs, per model and arm | the view, current and previous reward, previous action and previous displacement; the ξ arms add ξ at unit variance. Forbidden: goal-in-memory, visited, absolute position, chart fraction, the grid code (wave 2), any memory readout outside Agent-HaSH |
| labels | in-weights and meta-learned agents: straight to the goal from the first step at 0.9 of the step range (D8), none on the goal. In-context agent: toward the nearest unvisited cell until the goal is found, then straight to it |
| evaluation | sampled actions; store-allowed cap 200, evaluation cap 100; 20 block-end episodes; trials end on arrival; starts from `start_cell` |
| test data | the hashes of every test and tuning set; test sets are readable only by protocol runs registered as final (§6) |
| budget | at most 160M environment steps for every alternative's training; checkpoints at 1, 2, 4, 8, 16, 32, 64, 128 and 160M |

### 3.5 Build list

Every build in wave 1, with its thread, what it needs first, and a rough size
(S under a day of builder work, M one to two days, L more).

| id | build | thread | needs | size |
|---|---|---|---|---|
| B1 | the branch and merge (§2) | T0 | D1 | S |
| B2 | stream export and a stream-order reader (§3.1) | T0 | B1 | M |
| B3 | test sets, tuning sets and `start_cell` (§3.2) | T0 | B2 | M |
| B4 | the contract and its checks (§3.4) | T0 | B1 | S |
| B5 | the results store: run ids, manifests, heartbeats, validator, scorer, loader, index (§6) | T0 | B4 | M |
| B6 | the protocol driver, the Agent-HaSH adapter and the regression test (§3.3) | T0 | B3, B5 | L |
| B7 | the launcher: profiles, chains, the run queue and workers (§8.3) | T0 | B5 | M |
| B8 | the watchdog (§9) | T0 | B7 | M |
| B9 | the in-weights agent on `NavAgent`: memory channels off, the goal-directed teacher, ξ at unit variance, the pretraining stage, step-target checkpoints (§4.2) | T2 | B2 | M |
| B10 | the continual-learning methods ported, each with a gradient test and a seeding test | T2 | B9 | L |
| B11 | the in-weights adapter, with cloning and PPO learners | T2 | B6, B10 | M |
| B12 | starting from Agent-HaSH's controller, its memory-readout columns zeroed | T2 | B9 | S |
| B13 | lifetimes: stream order, k consecutive trials then a pass, the curriculum gate, the relaxed check, one optimizer batch, step-target checkpoints (§4.4) | T4 | B2 | M |
| B14 | the in-context adapter with state copies, and the arena-identity probe | T4 | B6, B13 | M |
| B15 | decode pretraining on ξ (D6) | T4 | B13 | M |
| B16 | the lifetime PPO arm on the stream | T4 | B13 | S |
| B17 | the meta-learning loop (§4.3) | T3 | B11, B13 | L |
| B18 | per-arena ξ tables for the protocol, so workers do not each load the 12 GB scaffold | T2, T3, T4 | B3 | S |
| B19 | the Hebbian capacity test on the shared test sets | T5 | B3 | S |
| B20 | the nightly copy of small results to a git branch (§6) | T0 | B5 | S |

---

## 4. Thread specs

### 4.1 T1, Agent-HaSH

**Seed 44** (D12). Launched 2026-12-02 as job 31369081 from a detached
worktree at 78cb61b on the pool (`cls_runs/code/pm_t1_agenthash_s44_wt78cb61b`),
with seed 42's launcher settings (`run_embed_width.sh` with
`RECIPE=se_b8_lr1_h100 GEN=1 UPDATES=1000 ALPHA=0.95 MULTISTEP=2 PANORAMA=1.0
WIDTHS=E4:7.5 SEEDS=44 NO_HELDOUT=1`), on `--partition=ou_bcs_normal,pi_fiete`
with 6 hours (A100s took 4.4 to 5.9 hours, H100s 3.0 to 3.3). Acceptance,
passed at start: its `run.json` differs from seed 42's only in seed, save
directory, times, host and job ids. Nobody edits that worktree; it is removed
after the run.

Done 2026-12-02: job 31369081 COMPLETED in 4 h 24 min on an A100 (node3807).
In-training success at u950 and u975 was 1.0 at goal distances 0 and 10 for
all three seeds; at u1000 seed 44 had 95/96 at distance 0 and 96/96 at 10,
mean steps 14.4 and 14.8 (seed 42: 14.9, 16.3; seed 43: 15.3, 18.2), so the
gate holds (logs `nav_p2_31281722`, `nav_p2_31281725`, `nav_p2_31369081`).
The store was filled the same evening (job 31414646, code cc62945): streams
42, 43 and 44 exported, each passing the final world check (line 1000 equals
the run's last training arenas) and byte-identical to B2's reviewed scratch
exports; sha256 `fb020030…` (42), `e910870d…` (43), `89e778d4…` (44). Test sets
p0 to p7 (n = 30) and tuning sets p9001 and p9002 (n = 10) minted for all three
streams; `pm testset verify` passed all 189 checks. The detached worktree is
kept until Jack confirms its removal.

**Protocol runs.** The final checkpoint of each seed; the oracle store at the
first arrival, locked after (`--oracle_store_at_goal
--lock_store_after_goal`); sampled actions. Per training seed: 30 arenas at
100 and 200 per arena, and 10 arenas at 10 and 50, each with 8 protocol
seeds, so 32 runs per seed and 96 in all.

**Training-curve points.** Agent-HaSH saves every 25 updates (400k steps).
The 1M target falls between u50 and u75, so both are scored; then u125 (2M),
u250 (4M), u500 (8M) and u1000 (16M). Each at 10 arenas, 100 and 200 per
arena, 8 protocol seeds: 288 short runs.

**Gates.** The regression test (§3.3) passes before any Agent-HaSH protocol
run. Seed 44's in-training success at update 1,000 lies within the range of
seeds 42 and 43.

### 4.2 T2, in-weights agents

**Build** (D2), on `worktree-pm-wave1`.
- The agent: `NavAgent` with `--memory_backend none`, no Hopfield signal and
  no multi-step readout, and the run's other inputs (`--input_sensory
  --input_prev_reward --input_prev_action --input_prev_displacement`). The
  same network as Agent-HaSH's controller: ReLU RNN of width 1024,
  state-dependent standard deviation, the polar head with its bounds. The ξ
  arm adds `--input_encoded_state`, scaled to unit variance (no scaling
  exists today).
- Native pretraining: `train_navigate`'s supervised stages with
  single-arena episodes, the state reset every episode, labels straight to
  the goal from the first step (a new teacher mode), the student driving, 20
  arenas per update from the stream and 8 rows per arena as in Agent-HaSH's
  run, checkpoints at the step targets, until flat or 160M. The supervised
  update also trains the value head; check that its targets are returns
  under Agent-HaSH's reward, so PPO at test starts from a usable critic.
- The second pretraining: load Agent-HaSH's controller, zero the input
  columns of its four memory-readout numbers, and in the ξ arm add ξ's input
  columns at zero. No path exists today (`warm_start` loads strictly).
- The test-time learner, as the adapter of §3.3. After each store-allowed
  episode, one learning update. Cloning: the method's loss on the episode's
  labelled steps, with its hooks (`extra_batches`, `penalty`, `aux_loss`,
  `after_update` and the block hooks). PPO, for naive and EWC: Agent-HaSH's
  PPO update on the episode, with EWC's penalty from `penalty()`.
- The methods ported: none (naive), ER, CLEAR, DER++, online EWC, SI, LwF,
  multi-head, XdG, XdG + SI. Each gets a test that its extra loss has a
  nonzero gradient on the agent's weights (DER++ once trained nothing
  because its loss was detached), and a test that a seeded run repeats
  exactly (EWC's sampler was once unseeded). The old pitfall where
  `restore_arch_from_ckpt` silently overrode command-line architecture flags
  gets a test too.

**Runs, in order.**
1. Pretraining without and with ξ, seed 42, until flat: 2 trainings.
2. Tuning: each method's old grid (58 configurations,
   `analysis/continual/run_wave_prev.sh` lines 101-185), at 10 arenas, 100
   and 200 per arena, without and with ξ, 2 tuning seeds, on the tuning sets:
   about 464 runs. The grids are committed before any tuning result exists
   (§7.4). Selection by the suite's own rule: among configurations whose
   success on the current arena is at least 0.5, the best mean retention on
   the earlier arenas (`cosyne2027/cl_results.py:152-169`).
3. PPO tuning, naive and EWC: a pre-registered grid of about 12
   configurations over the knobs §7.4 allows, without and with ξ, both
   schedules, 2 tuning seeds: about 190 runs.
4. The panel B set: every method at its selected configuration, without and
   with ξ, 100 and 200 per arena, 8 protocol seeds, on the test sets: about
   320 cloning runs and 64 PPO runs.
5. The choice of best in-weights agent (D3's methods excluded) and of the
   default schedule, by the plan's rule (§2.6). Review R3 with Jack.
6. The best agent: 30 arenas at 100 and 200 and 10 arenas at 10 and 50,
   without and with ξ, 8 protocol seeds (64 runs); started from Agent-HaSH's
   controller, 10 arenas, default schedule (16 runs); training-curve points
   from its pretraining checkpoints at 1, 4, 16, 64 and 160M, both arms, both
   schedules, 8 protocol seeds (160 runs).

**Gates.**
- G2: the time of one 10-arena run at 200 per arena on one GPU slot, and how
  many fit on one GPU, before step 2.
- G3 for the pretraining: after a 100-episode stay in one new held-out
  arena, success there is at least 0.5 (the suite's threshold for a usable
  current arena). A pretraining that cannot learn one arena makes everything
  after it meaningless.

### 4.3 T3, meta-learned in-weights agents

**Build:** `analysis/paper_memory/meta.py`.
- Inner loop: T4's lifetime builder (stream order, up to 10 arenas, a
  curriculum from 2 to 10, k = 10, 8 rows per lifetime). Each row has its own
  copy of the weights, held as one stacked tensor and run with
  `torch.func.functional_call`, so the 16 rows of an update run in parallel.
  After each trial in a new arena, one cloning step on that trial's labels
  (D8). The pass over earlier arenas takes no step.
- Outer loss: the cloning loss on every arena of the lifetime, measured at
  its end with the adapted weights. First-order: the gradient of the outer
  loss at the adapted weights updates the starting weights.
- Optional per-weight inner learning rates (the plastic-network memory's
  α): one flag, off in the first run.
- Checkpoints at the step targets; until flat or 160M.

**Runs.** Meta-training without and with ξ, seeds 42 and 43 (4 trainings).
Tests with plain steps and with the best in-weights method: 30 arenas at 100
and 200, 10 arenas at 10 and 50, 4 protocol seeds per training seed (128
runs).

**Gates.**
- G1: a 2-arena lifetime of the inner loop gives the same adapted weights as
  the same steps run through T2's learner. The two must agree, or the test
  measures a different learner from the one meta-trained.
- G3: after 10 inner steps, success on a held-out arena beats the plain
  pretraining's after the same 10 steps. If it does not by a quarter of the
  budget, report before spending the rest.

### 4.4 T4, in-context agent

**Build**, on `worktree-pm-wave1`.
- Lifetimes in stream order from the stream file, two disjoint lifetimes of
  10 per update. Block i is k consecutive trials in the new arena, then one
  pass over the earlier ones. This is new: `rollout/lifetime.py`'s
  `protocol_order` gives `iters` passes over arenas 0 to i.
- The curriculum gate: move from n to n + 1 arenas when revisit success on
  found goals reaches 0.9 over the last 200 lifetimes (`lifetime.summarise`
  already returns `known_reached`).
- Supervised stages without the auxiliary loss and without the grid code
  (relax the check; `sup.py` already handles weight 0). The teacher's
  visited set resets at the start of every trial (`collector.py:330-334`),
  so its search in a new trial does not remember cells from earlier trials.
- One optimizer batch per update (`--n_minibatches 1`; past runs used 8),
  `--sup_epochs 2`, trials capped at 200 steps.
- ξ at unit variance (shared with B9); checkpoints at the step targets
  (`cum_env_steps` is already in every checkpoint).
- The cell (D5). The aided arm's decode pretraining on ξ (D6).
- The PPO arm: lifetime PPO (`lifetime.py` packs a lifetime into one episode
  with returns across trials; built for this agent, never launched for it),
  Agent-HaSH's reward and PPO code.
- The protocol adapter with state copies (§3.3), and the arena-identity
  probe: a linear classifier on block-end states, trained on held-out
  lifetimes and scored on others.

**Runs.**
1. Pilot: hidden 512 and 2048, with ξ, seed 42, until the curriculum reaches
   10 arenas or 48 hours pass. It measures GPU memory and throughput, runs
   the one-goal pass check (revisit success at N = 1 at least 0.9, path ratio
   under 1.5), and picks the size by final success at 10 arenas averaged over
   100 and 200 per arena, on the tuning sets. Review R2 with Jack.
2. Main arms: the chosen size, without and with ξ, seeds 42 and 43, until
   flat (4 trainings).
3. Aided arm: decode pretraining, then the lifetimes with the auxiliary
   goal-vector loss, with ξ, seeds 42 and 43 (1 pretraining, 2 trainings).
4. PPO arm: after a short PPO tuning run on the tuning sets (§7.4), the
   chosen size, without and with ξ, seeds 42 and 43, to the cap (4
   trainings).
5. Protocol runs, 8 protocol seeds each:
   - main arms, per training seed and arm: 30 arenas at 100 and 200, 10
     arenas at 10 and 50 (2 arms × 2 seeds × 4 × 8 = 128 runs);
   - the training structure run out to 30 arenas (32 runs);
   - the aided arm at 10 arenas, both schedules (32 runs);
   - the PPO arm at 10 arenas, both schedules (64 runs);
   - training-curve points at all 9 targets, 10 arenas, both schedules (576
     short runs; if cost requires, 4 protocol seeds at the cheap targets,
     said so in the caption).

**Gates.**
- G2: a 2-hour timing run at each size. If an update at 2048 does not fit in
  GPU memory, split the 16 sequences into two passes of 8 with gradient
  accumulation (the same batch), and record that.
- The one-goal pass check before any multi-arena failure is read as a memory
  failure (the plan's pre-registered rule, §2.5).
- Flat or capped, by the plan's rule. A curve still rising at the cap is
  reported as such.

### 4.5 T5, Hebbian capacity test

`eval_many.py` with the Hebbian memory on ξ, view and grid keys: writes by
`motion.py` searches, reads at random cells and headings from copies of the
state, N from 1 to about 100 in the held-out half, from T0's test sets. A few
GPU-minutes. Its results go to the keys experiment and the main Agent-HaSH
section (plan §8), not to Figure 6.

Room: `make_val_set`'s random greedy packing fills the held-out half after
67 to 76 arenas at the 80-cell spacing (B3, `smoke/pm_build/B3/capacity.txt`),
against about 119 for a regular lattice. The 30-arena test sets fit easily,
but a capacity curve to about 100 needs its own arenas: a lattice packing of
the held-out half at 80 cells, built for this test, or the closer-spacing
crowding curve. The builder of B19 decides which and reports it.

**Done 2026-12-02** (B19 at 1706654, job 31416482 on an A100, 35 minutes for
all three streams, 0.6 GPU-hours). For each of streams 42, 43 and 44 the run
minted the lattice (119 arenas) and crowd sets, passed the parity check
(HebbianKV with ξ keys equals Agent-HaSH's `Hopfield` exactly in W, both
states, both q and the read norm; the hetero path within 6e-8; the grid key
equals the encoder's code exactly), then wrote every curve to
`capacity/s<stream>/`. Each row has 64 lifetimes and an SE under 0.02. The
three streams agree within a few hundredths. Fraction of reads with q after
one step within 45 degrees of the goal, on the test sets, for streams 42, 43
and 44:

| key | N = 1 | N = 10 | N = 30 | N = 100 (lattice) |
|---|---|---|---|---|
| ξ | 0.94, 0.94, 0.94 | 0.89, 0.88, 0.91 | 0.85, 0.85, 0.87 | 0.80, 0.79, 0.82 |
| view | 0.59, 0.59, 0.57 | 0.64, 0.63, 0.64 | 0.59, 0.58, 0.58 | 0.50, 0.48, 0.50 |
| view_mask | 0.61, 0.62, 0.60 | 0.60, 0.58, 0.59 | 0.50, 0.49, 0.49 | 0.39, 0.37, 0.38 |
| grid | 0.93, 0.95, 0.94 | 0.49, 0.47, 0.46 | 0.39, 0.37, 0.36 | 0.31, 0.29, 0.30 |

View keys score low at N = 1 because a third of reads (0.33 to 0.38) see no
stored key in their view cone; reads that do score 0.90 to 0.96. Crowding at
N = 30 with ξ keys falls from 0.85 to 0.87 at the 80-cell spacing to 0.65 to
0.68 at spacing 0; view keys change by under 0.015, and view_mask and grid
keys fall by 0.03 to 0.05. The
log is `cls_runs/logs/pm_build_31416482.out`; `python -m
analysis.paper_memory.capacity table --stream 42` prints every row.

---

## 5. Progress checks and gates

Three things keep GPU time from being wasted: gates before spending, checks
while running, and a ledger of hours against allocations.

### 5.1 Gates before spending

Every run type passes G0 to G2 before its batch. Each thread's science gate
G3 comes before its large runs, and batches go out in tranches (G4).

| gate | what | cost | checked by |
|---|---|---|---|
| G0 | unit tests and contract checks pass | minutes, CPU | builder, then reviewer |
| G1 | a smoke run through the real launcher (a 2-arena protocol run or a 5-update training) writes a manifest and records that the validator accepts and the loader reads | 15 minutes on 1 GPU | orchestrator |
| G2 | a timing run at full size for 1 to 2 hours measures steps per second, GPU memory, CPU and RAM, and disk per run. The cost table (§10) is updated from it; if the projected cost is more than 1.5 times this runbook's estimate, stop and report | 1 to 2 GPU-hours per run type | orchestrator |
| G3 | the thread's science gate (§4): the pretraining learns one arena; the in-context agent passes the one-goal check; the meta-learned start beats the plain start after 10 steps; the protocol regression test passes | per thread | orchestrator, reviewed by Jack at R2 |
| G4 | the first tranche of a batch (10%, every arm represented) passes the validator, and its summaries are in range (no NaN, success between 0 and 1, plasticity at least the single-arena level) before the rest goes out | 10% of the batch | orchestrator |

### 5.2 Checks while running

- Training curves. At each step target the trainer runs a short protocol
  evaluation (10 arenas, 100 per arena, 2 protocol seeds, on the tuning sets)
  and writes it into its manifest. The plan's flattening rule (a change under
  0.02 across the last three targets) stops a run. A run still rising at the
  cap is marked so.
- Kill rules, applied by the watchdog (§9): a NaN or infinite loss; a
  heartbeat older than 20 minutes; throughput under half the run type's
  measured rate for 30 minutes.
- An early warning rather than a kill: a training whose curve has not risen
  across its first three targets is reported to Jack before the fourth.

### 5.3 The ledger

`status/ledger.csv` has one row per finished job, from `sacct`: job, thread,
partition, GPU type, elapsed time, GPU-hours, end state. Each thread has an
allocation (§10). A thread that reaches 60% of its allocation without
passing its gate stops, and the orchestrator reports.

### 5.4 Review points with Jack

| point | when | what Jack sees |
|---|---|---|
| R0 | now | decisions D1 to D12 (D10 settled, D3 and D11 answered in part) and the corrections of §12 |
| R1 | T0 done | the stream reproduced, the protocol regression test, the contract, one G1 record end to end |
| R2 | timings and pilots done | the measured cost table; the in-context agent's size and one-goal check; the pretraining gate; the meta-learning smoke run |
| R3 | panel B set done | the best in-weights agent, the default schedule, the selection tables |
| R4 | before the 30-arena batch | cost and calendar to the end |
| R5 | trainings flat or capped | the panel F curves, before the curve evaluations |

A one-page daily note (`status/daily/YYYY-MM-DD.md`) lists runs finished,
failed and pending, GPU-hours by thread against allocation, gates passed, and
anything waiting on Jack.

---

## 6. Results storage

**Root.** `$CLS_RUNS/paper_memory/`, that is
`/orcd/pool/003/jackking/cls_runs/paper_memory/`. Nothing goes to home.

```
paper_memory/
  README.md              this section, as the store's schema
  contract/              contract_v1.json and its hash
  streams/               stream_42.jsonl.gz, stream_43..., stream_44...
  testsets/s42/          test_p0..p7_n30.json, tune_p9001..p9002_n10.json, sha256 list
  grids/                 pre-registered tuning grids and selection rules
  queue/                 todo/, claimed/, done/: one file per protocol or tuning run
  runs/<run_id>/         one directory per run, training or protocol
    manifest.json        identity, config, code, contract hash, status
    heartbeat.json       liveness, while running
    ckpts/               trainings: step-target checkpoints, resume/latest.pt
    blockend.npz         protocol runs: 20 episodes per seen arena per block
    per_update.npz       protocol runs: the full per-update record
    summary.json         protocol runs: scores from the one scorer
    log                  symlink to the Slurm log
  index/runs.csv         rebuilt from the manifests by `pm index` (CSV: no pyarrow)
  status/                watchdog status, events log, ledger, daily notes
  xi_tables/s42/         per-arena xi tables for the test and tuning sets (B18)
  capacity/              T5, the Hebbian capacity test (B19)
```

Figures go to `cls_paths.figures_dir()/paper_memory/`, each with a sidecar of
the index hash and run ids. They sit outside the store because `cls_paths`
owns every output directory name (`test_layering.py` rule 6).

**Run ids.** They are deterministic and readable, so the same run cannot go
out twice under different names.
- Trainings: `{thread}-{model}-{arm}-s{seed}`, for example
  `T4-ictx-gru2048-xi-s42`.
- Protocol runs: `{training id}@{checkpoint}--{n}x{episodes}--p{protocol
  seed}`, for example `T2-iw-ewc-pre-noxi-s42@final--10x200--p3`. When the
  model part names a test-time method, it ends in the parent training's name
  (`pre` for native pretraining, `ahc` for the transplant from Agent-HaSH's
  controller), so tests of two pretrainings never share an id; the config's
  `pretraining:` field names the parent (B5 round 6).

The launcher refuses an id that already exists as complete, and refuses an
existing id whose config hash differs. A rerun after an infrastructure failure
reuses the id.

**Manifest fields.** Run id; kind (training, protocol, probe); thread, model,
arm, method; training seed, stream, protocol seed, schedule, arena count; the
config and its hash; the contract hash; code sha and snapshot path; the
parent checkpoint (protocol runs); Slurm job ids, one per segment; host and
GPU; start, end and environment steps; status (planned, running, complete,
failed, killed) with a reason; the hash of the test or tuning set used; the
validator's verdict.

**Record schemas.**
- `blockend.npz`: `reached[k, j, e]` for block k, arena j up to k and episode
  e of 20, with `steps`, `path_len`, `optimal_len` (for SPL), `start_cell`
  and the arena ids.
- `per_update.npz`: per update t, the block, the store-allowed episode
  (reached, steps, stored), and the evaluation episode in each seen arena
  (reached, steps, path length, optimal length).
- `summary.json`: P, ACC, forgetting, SPL, success by arrival order, success
  against N. Only `pm score` writes it.

**Integrity.**
- Every file is written under a temporary name and renamed, so a killed job
  never leaves a half-written record.
- A complete run's directory is made read-only.
- `pm validate` checks a run against its manifest, the contract and the
  schemas. Only validated runs enter the index as valid.
- Failed and killed runs stay in the index with their reasons. Nothing is
  deleted to make a table look cleaner.

**Durability.** The pool is not under git. Each night the orchestrator copies
the small files (manifests, summaries, the index, grids, the contract, the
test-set hashes) to `results/paper_memory/` on a `paper-memory-results`
branch and pushes it, so the record of what ran and what it scored is
versioned. Large arrays and checkpoints stay on the pool.

**Size.** About 50 GB in all if the in-context agent runs at width 2048,
about 15 GB at width 512. Keep at least 80 GB free on the pool through wave 1.
- In-context checkpoints dominate: a three-layer GRU of width 2048 has about
  77M parameters, about 310 MB per checkpoint. Ten trainings at the chosen
  size, 9 step targets each, come to about 28 GB, plus about 0.9 GB of resume
  file (weights and Adam's two moments) per training. At width 512 all of it
  is about 16 times smaller.
- The in-weights and meta-learned controllers are about 3.4M parameters,
  14 MB per checkpoint: under 2 GB in all.
- Protocol records: about 2,600 runs at under 1 MB each, about 2.6 GB.
- Per-arena ξ tables: 1.6 MB per arena, about 1.5 GB for every test and
  tuning arena of three streams.

Only the step-target checkpoints and the latest resume file are kept.

**Access.** One loader, `analysis/paper_memory/results.py`:
- `runs(**filters)` returns the index as a table;
- `blockend(run_id)`, `per_update(run_id)` and `summary(run_id)` read one
  run;
- `table(model=..., arm=..., schedule=..., n=...)` returns tidy rows for a
  figure.

Figures read only through the loader, and each figure's sidecar records the
index hash and run ids it used.

---

## 7. Subagents

Use subagents for builds and reviews, and keep orchestration in one main
session. The builds are many, mostly independent and specified with
acceptance tests (§3.5), which suits isolated builders. Launching, killing,
choosing, and anything that touches the contract stay with the orchestrator
and Jack.

### 7.1 Roles

| role | does | does not |
|---|---|---|
| orchestrator (the main session, with Jack) | owns the plan, this runbook, the contract, merges, launches, gates, the ledger and the daily note; asks Jack at review points | write the large builds itself |
| builder (one per build item, in its own worktree) | implements one item of §3.5 with its acceptance tests; may run a smoke job of 15 minutes or less through the launcher's smoke mode | launch batches; change the contract, grids or test sets; merge |
| reviewer (a fresh agent per build) | reads the diff, the contract and the acceptance list, not the builder's summary; runs the tests; checks the forbidden list below; reports blocking issues | fix things itself |
| tuner (T2's methods and the PPO arms) | runs a pre-registered grid on the tuning sets; proposes an extension only under the edge rule (§7.4) | read test sets; change grids after seeing results |
| analyst (T6) | builds figures from the index | rescore raw records outside `pm score` |

At most four builders run at once, so reviews keep up. Each builder's
worktree costs about 1,000 files of home's file quota and is removed after
its merge.

### 7.2 Briefs and reports

Every brief names the goal; the files to read first (the plan section, this
runbook's section, the code); the acceptance tests; what is already ruled
out; and the forbidden list. A builder's report lists what it changed, the
tests it ran with their output, and anything it could not do. A builder that
hits an obstacle reports it instead of working around it.

### 7.3 Forbidden for every agent

- Changing the reward, the shaping, the discount, the inputs, the labels, the
  evaluation settings, the test or tuning sets, or the start cells.
- Reading test sets during tuning or selection; stopping a run early because
  of its test performance.
- Dropping seeds or runs, or rerunning a seed because its result was bad. A
  rerun is allowed only after an infrastructure failure (node, out of memory,
  timeout, preemption), with the same config and seed, and it is logged.
- Silencing errors, skipping tests, `--no-verify`, or loosening a test to
  make it pass.
- Any number in a report without the run id and file it came from.

The contract (§3.4) enforces the first item in code; the reviewer checks the
rest.

### 7.4 Strong alternatives without cheating

Each alternative gets real tuning, with equal effort across methods, and
nothing that the comparison depends on changes.

- The same implementation as Agent-HaSH's where one exists: the PPO arms use
  Agent-HaSH's PPO code.
- Equal tuning effort: every method has a pre-registered grid with 2 tuning
  seeds per configuration. The grids are committed, which timestamps them,
  before any tuning result exists.
- The edge rule: if a method's selected value sits at the edge of its grid on
  one axis, that axis is extended by one step, once. The rule applies to every
  method it happens to.
- PPO's tunable knobs: learning rate, epochs per update, clip, entropy
  coefficient, minibatches, value coefficient, gradient clip, the initial log
  standard deviation and whether it learns, ε and its anneal. Starting points
  come from Agent-HaSH's run and earlier PPO work: learning rate 1e-4, clip
  0.15, 10 epochs, 8 minibatches, target KL 0.1 (`run_nav_p2.sh`), and the
  earlier finding that one Adam step at 3e-4 already spans the clip region.
- PPO's frozen settings: the reward and shaping (the contract), the discount
  and GAE λ (Agent-HaSH's), the inputs.
- Recorded for every PPO run: KL, clip fraction, entropy, value loss,
  success, and the fraction of steps spent pinned against a wall (D7). A PPO
  arm that falls into the wall-pinning basin is reported as such; the tuner
  may move it out only with the tunable knobs.

---

## 8. GPUs, partitions and launching

### 8.1 What is available

Waits are the last 30 days of Jack's jobs, measured from when a job became
eligible to start.

| partition | GPUs | time limit | Jack's cap | wait for jobs of 6 h or less | used for |
|---|---|---|---|---|---|
| `ou_bcs_normal` | 94 A100, 20 H100 | 24 h | 16 GPUs (8 A100, 8 H100) | median 3 min, 90% within 37 min | trainings, timing runs |
| `pi_fiete` | 8 A100 on node3807 | 7 days | 2 A100 and 48 CPUs, shared by the group | median 1 min | trainings; the orchestrator's and watchdog's jobs |
| `ou_bcs_low` | 132 A100, 36 H100 | 24 h | 64 GPUs; preemptible, requeued | not measured | packed protocol and tuning workers |
| `mit_normal_gpu` | L40S, H200, B200 | 6 h | 2 GPUs | median 4 min | overflow |
| `mit_preemptable` | about 1,100 mixed | 48 h | 4 GPUs; preemptible | not measured | overflow for workers |
| `pi_evelina9` | 8 A100 on node3905 | 7 days | none, but most of its CPUs are taken | median 3 min | only when CPUs are free |

On `ou_bcs_normal`, jobs asking for 6 to 12 hours had a 90th-percentile wait
of 4.3 hours, against 0.6 hours for 6 hours or less, and the worst wait in the
last week was 8.5 hours. Every job asks for 6 hours or less.

### 8.2 Routing

- Trainings (seed 44, the pretrainings, meta-trainings and in-context arms)
  run as chains of 5.5-hour links. Each link resumes with `--continue_from
  <run>/ckpts/resume/latest.pt`, which restores Adam, the counters and every
  random stream exactly (`test_continue.py` checks bit-identical weights).
  They go to `--partition=ou_bcs_normal,pi_fiete`, so whichever starts first
  takes the link. Both are non-preemptible, so a link runs to its end.
- Protocol, tuning and curve runs go to packed workers. A worker job holds
  one GPU and 8 to 16 CPUs for up to 4 hours, takes run specs from the queue
  (§8.3) and runs K at once, with K from G2. Each run is short and
  restartable, so workers go to `ou_bcs_low` first, with `mit_preemptable` and
  `mit_normal_gpu` as overflow. A preempted run goes back to the queue.
- Concurrency: up to 12 trainings at once on the non-preemptible partitions,
  which leaves room for timing and smoke runs; workers scale on the
  preemptible partitions.
- Maintenance: the launcher shortens or holds any job whose time limit would
  cross 2026-12-15 00:00, and resumes the chains after 21:00 that day.

### 8.3 The launcher

`pm` (§11) owns submission. It:
- snapshots the code once per launch batch and records the sha;
- writes each run's manifest, as planned, before submitting;
- builds the sbatch call from the run type's profile (partition list, time,
  GPUs, CPUs, memory, all from G2);
- names every job `pm-<run_id>`, so the watchdog and the ledger see only this
  work and never touch other jobs;
- for a training link, passes `--continue_from` when a resume file exists,
  and refuses to start a fresh run in a directory that already has
  checkpoints (today a requeued job would overwrite its own directory);
- submits workers with `--requeue` on preemptible partitions;
- keeps one file per protocol or tuning run under `queue/todo/`. A worker
  claims a run by an atomic rename into `queue/claimed/<job>/`, so two workers
  never take the same run; claims of a dead or requeued worker go back to
  `todo`.

Profiles start from measured numbers. Agent-HaSH's training took 16.3 s per
update on an A100 (10.6 to 11.6 on an H100), 28 GB of RAM and one busy CPU.
The old held-out evaluation took 7 to 9 minutes per protocol seed at 5
arenas, before batching.

### 8.4 Memory on the nodes

The scaffold's encoded table is about 12 GB. Packed workers read it through
the shared cache with memory mapping (`--scaffold_cache --mmap`), so each node
holds one copy, or read the per-arena ξ tables (B18). Nothing that loads the
scaffold runs on a login node or in the orchestrator's job (2 CPUs, 16 GB).

---

## 9. Stalls, waits and the watchdog

`scripts/pm_watchdog.py` runs as a 1-CPU, 2 GB job on `pi_fiete`, with a time
limit that ends before the maintenance window; it is resubmitted after the
window. Every 10 minutes it does four things.

1. **Pending jobs.**
   - A `pm-` job pending more than 1 hour for Priority or Resources gets more
     partitions added: any non-preemptible partition for a training, any
     partition for a worker.
   - `ReqNodeNotAvail` or `Reserved` means the time limit crosses the
     maintenance window, so the job is shortened to fit.
   - `QOSMaxGRESPerUser` is the cap and needs nothing.
   - A job whose dependency can no longer be met is cancelled and reported.
2. **Running jobs.** A job is marked stalled if its heartbeat is older than
   20 minutes, its throughput stays under half its type's rate for 30
   minutes, or its GPU utilisation stays under 10% for 15 minutes. The
   watchdog cancels a stalled job and resubmits it: a training resumes, and a
   worker's claims return to the queue. A node with two stalls goes on an
   exclude list.
3. **Ended jobs.** It reads the log's tail.
   - An infrastructure failure (node failure, preemption, a link's timeout,
     out of memory on a config that ran before) is resubmitted
     automatically, at most twice per run.
   - A code error marks the run failed and is reported, not resubmitted.
4. **Records.** It writes `status/status.json` (every `pm-` job with its
   state, age, heartbeat and throughput), appends to `status/events.log`, and
   updates the ledger.

The watchdog never changes a run's config, never resubmits a run more than
twice, and never acts on a job whose name lacks the `pm-` prefix.

**Heartbeats.** Every trainer and worker writes `heartbeat.json` at least
every 2 minutes: the time, update or episode, environment steps, steps per
second, GPU memory and utilisation. Today the only signs of life are log and
checkpoint times, so heartbeats are part of B5.

**The orchestrator** watches `status/events.log` while a session is alive,
filtered to stalls, failures and gate lines, not per-update progress. A new
session starts by reading `status/status.json` and the latest daily note. The
orchestrator reports every finished or failed job; Jack should not have to
find them.

---

## 10. Run list, budget and calendar

Estimates in GPU-hours, from the measured rates of §0.2 and §8.3. G2 replaces
them with measurements. A packed run counts its share of a GPU.

| thread | runs | GPU-hours | allocation |
|---|---|---|---|
| T0 | smoke and timing runs | 20 to 40 | 60 |
| T1 Agent-HaSH | seed 44; 96 protocol runs; 288 curve runs | 25 to 80 | 100 |
| T2 in-weights | 2 pretrainings to at most 160M; about 650 tuning runs; 384 panel B runs; 80 best-agent runs; 160 curve runs | 150 to 450 | 500 |
| T3 meta-learned | 4 meta-trainings to at most 160M; 128 tests | 200 to 500 | 550 |
| T4 in-context | 2 pilots; 4 main, 2 aided (plus a pretraining) and 4 PPO trainings to at most 160M; about 830 protocol and curve runs | 600 to 1,300 | 1,400 |
| T5 Hebbian | capacity curves | under 5 | 10 |
| total | | about 1,000 to 2,400 | |

A thread that reaches 60% of its allocation without passing its gate stops
(§5.3). The total sits inside the plan's estimate (1,250 to 4,150). The
in-context agent's trainings dominate: 12 trainings of 32 to 50 hours each at
width 512, more at 2048, if they run to the cap.

**Calendar** from 2026-12-02, assuming the decisions come back within a day:

| dates | work |
|---|---|
| 12-02 to 12-03 | decisions (R0); branch and merge; seed 44 starts |
| 12-03 to 12-07 | T0 builds and R1; T2 and T4 builds; T5 runs |
| 12-06 to 12-09 | timing runs (G2); pretrainings; the in-context pilot; R2 |
| 12-08 to 12-14 | in-context trainings, chained; T2's tuning and panel B set; R3; meta-training starts |
| 12-15 | maintenance; nothing runs |
| 12-15 to 12-20 | trainings continue to flat or cap; 30-arena and short-schedule runs; R4 and R5 |
| 12-20 to 12-23 | training-curve evaluations; figures |

---

## 11. Commands

The `pm` tool, `analysis/paper_memory/cli.py`, is built in T0 (B5, B7). Every
subcommand is safe to run twice.

```
pm stream export --seed 42                         # §3.1
pm testset mint --stream 42 --protocol-seeds 0-7 --n 30
pm testset mint --stream 42 --tuning --protocol-seeds 9001-9002 --n 10
pm contract check                                  # verify contract_v1.json and its hash
pm plan <tranche.yaml>                             # write planned manifests and queue entries
pm launch <tranche> [--smoke]                      # submit a tranche's trainings or workers
pm status                                          # summary of status/status.json
pm validate <run_id> | --all
pm score <run_id> | --all                          # summary.json from blockend.npz
pm index                                           # rebuild index/runs.csv
pm ledger                                          # GPU-hours by thread against allocation
```

A tranche file lists its runs and the profile they use:

```yaml
tranche: T2-panelB-first
profile: worker-10arena
runs:
  - model: iw
    method: ewc
    arm: noxi
    pretraining: T2-iw-pre-noxi-s42@final
    schedules: [100, 200]
    n_arenas: 10
    protocol_seeds: [0]
```

A tranche file may also carry `hold: TEXT`. While the file in the repository
or the store's committed copy of the same name holds a non-empty hold, pm plan
(`--rerun` included) and pm launch (a real launch, `--dry-run` and `--resume`)
refuse the tranche, print TEXT and write nothing. Runs launched before the
hold go on, since the watchdog, workers and links do not read the tranche
file. To release a tranche, remove the key in a commit (§0.4, B7 rounds 19
and 19b).

---

## 12. Plan changes proposed here

Approved by Jack on 2026-12-02 and applied in the plan's revision 11, with
change 1 following D1 as settled (branches off main).

1. §1, code: builds go on branches off main (D1), not on
   `worktree-embedding-paper-section`.
2. §1 (experience per arena) and §2.5 (batch): trials average about 100
   steps per row, so an update is about 230k steps; 16M steps come at about
   update 70 and the cap at about update 700.
3. §2.5, the in-context agent: a three-layer GRU (D5). The LSTM's edge held
   only at width 2048 (17.5 goals against 15.2); at 1024 the GRU held more.
4. §2.5, lesson 2: random starts and moves after a goal touch are untested as
   the fix. The tested fix was a synthetic walker that does not pursue found
   goals, and real-task training still wore that memory down.
5. §2.5, lesson 5: balanced pretraining halved the later positions' error; a
   7 to 25° position effect remained. "Fixed" overstates it.
6. §2.5, lesson 6: the evidence comes from the activity memory's offline
   tests, where each further goal cost 2 to 3 times the training.
7. §2.5, lesson 8: the earlier "two seeds" were protocol seeds; several
   training seeds were never run.
8. §1 and §2.2: XdG + SI and multi-head are "given arena ID" and cannot be
   the best in-weights agent (D3); HNET is not run (D4).
9. §2.5: the in-weights agents' labels and the meta-learned inner loop use a
   speed of 0.9 of the step range (D8).
10. §2.5 and §2.6: the tuning stream (D9).
11. §6: capacity is 16 non-preemptible GPUs plus preemptible workers, not 8;
    the cost range becomes §10's.
